"""Checkpoint selection on a task metric has to actually produce that metric.

metric_for_best_model was set to eval_classification_accuracy because eval_loss
plateaus within about ten steps and then varies by ~0.01 with no trend, making
selection among later checkpoints arbitrary. But task metrics were computed only
before train() and after it returned, never during. The Trainer looks the metric
up in the dict its own evaluation loop produces, so it was never there and a
1500-step run died at its first checkpoint evaluation (step 250) with:

    KeyError: 'eval_classification_accuracy'

after an hour of correct training. These pin the contract that makes selection
possible: the metric is renamed into the namespace the Trainer searches, and it
lands in the very dict object the Trainer later reads.
"""

import pytest

from tabgym.post_training.task_metric_callback import (
    build_task_metric_callback,
    to_trainer_metric_names,
)


def test_evaluation_namespace_is_renamed_to_the_one_the_trainer_searches():
    renamed = to_trainer_metric_names({
        "evaluation/classification_accuracy": 0.7,
        "evaluation/regression_mae": 12.0,
    })
    assert renamed == {
        "eval_classification_accuracy": 0.7,
        "eval_regression_mae": 12.0,
    }


def test_already_prefixed_names_are_left_alone():
    assert to_trainer_metric_names({"eval_loss": 1.0}) == {"eval_loss": 1.0}


def test_unprefixed_names_gain_the_prefix():
    # HuggingFace only treats eval_-prefixed keys as evaluation metrics.
    assert to_trainer_metric_names({"accuracy": 0.5}) == {"eval_accuracy": 0.5}


def test_callback_is_absent_when_there_is_nothing_to_evaluate():
    assert build_task_metric_callback(
        examples=(), tokenizer=object(), evaluator=lambda *a: ({}, []),
    ) is None


def _callback(metrics_out, logged=None):
    return build_task_metric_callback(
        examples=[object()],
        tokenizer=object(),
        evaluator=lambda model, tok, ex: (metrics_out, []),
        tracking_run=logged,
    )


def test_metrics_are_added_to_the_dict_the_trainer_will_read():
    pytest.importorskip("transformers")
    cb = _callback({"evaluation/classification_accuracy": 0.81})
    metrics = {"eval_loss": 0.5}

    class _State: global_step = 250

    cb.on_evaluate(None, _State(), None, metrics=metrics, model=object())
    # Mutated in place: Trainer._determine_best_metric reads this same object
    # after on_evaluate returns, so a copy would not be seen.
    assert metrics["eval_classification_accuracy"] == 0.81
    assert metrics["eval_loss"] == 0.5


def test_metrics_reach_the_tracker_since_trainer_logging_already_fired():
    pytest.importorskip("transformers")

    class _Run:
        def __init__(self): self.calls = []
        def log(self, payload, step=None): self.calls.append((payload, step))

    run = _Run()
    cb = _callback({"evaluation/classification_accuracy": 0.42}, logged=run)

    class _State: global_step = 500

    cb.on_evaluate(None, _State(), None, metrics={}, model=object())
    assert run.calls == [({
        "eval_classification_accuracy": 0.42,
        "train/global_step": 500,
    }, None)]


@pytest.mark.parametrize("bad", [None])
def test_evaluation_without_metrics_is_a_no_op(bad):
    pytest.importorskip("transformers")
    cb = _callback({"evaluation/classification_accuracy": 0.1})
    # Must not raise: some evaluation calls report no metrics at all.
    assert cb.on_evaluate(None, object(), "ctl", metrics=bad, model=object()) == "ctl"


def test_runner_passes_the_callback_to_both_trainers():
    import inspect

    from tabgym.post_training import runner

    source = inspect.getsource(runner)
    assert source.count("callbacks=callbacks,") == 2, (
        "both the SFT and GRPO trainers must receive the callback"
    )


def test_metrics_are_recorded_into_the_persisted_history():
    pytest.importorskip("transformers")
    cb = _callback({"evaluation/classification_accuracy": 0.9})

    class _State:
        global_step = 300
        # Trainer.log appended this entry before on_evaluate was called.
        log_history = [{"eval_loss": 0.5, "step": 300}]

    state = _State()
    cb.on_evaluate(None, state, None, metrics={"eval_loss": 0.5}, model=object())
    # trainer_metric_history.json is built from log_history. Without this the
    # artifact records eval_loss, which decided nothing, and omits the metric
    # that actually selected the exported checkpoint.
    assert state.log_history[-1]["eval_classification_accuracy"] == 0.9
    assert state.log_history[-1]["eval_loss"] == 0.5


def test_history_is_left_alone_when_the_last_entry_is_not_an_evaluation():
    pytest.importorskip("transformers")
    cb = _callback({"evaluation/classification_accuracy": 0.9})

    class _State:
        global_step = 10
        log_history = [{"loss": 1.0, "step": 10}]   # a training log, not an eval

    state = _State()
    cb.on_evaluate(None, state, None, metrics={}, model=object())
    assert state.log_history[-1] == {"loss": 1.0, "step": 10}


def test_missing_history_does_not_break_evaluation():
    pytest.importorskip("transformers")
    cb = _callback({"evaluation/classification_accuracy": 0.9})

    class _State:
        global_step = 10

    metrics = {}
    cb.on_evaluate(None, _State(), None, metrics=metrics, model=object())
    assert metrics["eval_classification_accuracy"] == 0.9


def test_save_trigger_scores_the_task_at_each_checkpoint_without_a_trainer_eval():
    """GRPO runs without TRL's evaluation loop.

    That loop generates every eval prompt through vLLM, which cost 35 minutes an
    evaluation and crashed the interpreter inside a C extension after a thousand
    generate calls. Task metrics are therefore computed when a checkpoint is
    saved, with plain HF inference, and land in log_history and the tracker.
    """

    pytest.importorskip("transformers")

    class _Run:
        def __init__(self): self.calls = []
        def log(self, payload, step=None): self.calls.append(payload)

    run = _Run()
    cb = build_task_metric_callback(
        examples=[object()], tokenizer=object(),
        evaluator=lambda model, tok, ex: ({"evaluation/classification_accuracy": 0.61}, []),
        tracking_run=run, trigger="save",
    )

    class _State:
        global_step = 40
        log_history = [{"loss": 0.2, "step": 40}]

    state = _State()
    cb.on_save(None, state, "ctl", model=object())
    assert state.log_history[-1] == {"eval_classification_accuracy": 0.61, "step": 40}
    assert run.calls == [{"eval_classification_accuracy": 0.61, "train/global_step": 40}]
    # The evaluate hook stays inert under the save trigger.
    metrics = {}
    cb.on_evaluate(None, state, "ctl", metrics=metrics, model=object())
    assert metrics == {}


def test_constants_ride_along_in_every_tracker_row_but_stay_out_of_the_trainer():
    """Reference-pool lines are drawn beside the curve, never selected on."""

    class _Run:
        def __init__(self): self.calls = []
        def log(self, payload, step=None): self.calls.append(payload)

    run = _Run()
    cb = build_task_metric_callback(
        examples=[object()], tokenizer=object(),
        evaluator=lambda model, tok, ex: ({"evaluation/rating_elo": 1200.0}, []),
        tracking_run=run,
        constants={"evaluation/rating_elo_ref_lightgbm": 1050.0},
    )
    for step in (0, 10):
        state = type("State", (), {
            "global_step": step, "log_history": [{"eval_loss": 1.0, "step": step}],
        })()
        metrics = {"eval_loss": 1.0}
        cb.on_evaluate(None, state, "ctl", metrics=metrics, model=object())
        assert "eval_rating_elo_ref_lightgbm" not in metrics
        assert "eval_rating_elo_ref_lightgbm" not in state.log_history[-1]
    assert run.calls == [
        {"eval_rating_elo_ref_lightgbm": 1050.0, "eval_rating_elo": 1200.0, "train/global_step": 0},
        {"eval_rating_elo_ref_lightgbm": 1050.0, "eval_rating_elo": 1200.0, "train/global_step": 10},
    ]


def test_task_metric_callback_scores_on_every_rank_and_takes_the_metrics_of_rank_zero(monkeypatch):
    pytest.importorskip("transformers")
    import torch

    import tabgym.post_training.task_metric_callback as module

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    broadcast = []

    def fake_broadcast(value):
        broadcast.append(value)
        return {"evaluation/classification_accuracy": 0.75}, []

    monkeypatch.setattr(module, "broadcast_object", fake_broadcast)
    calls = []

    def evaluator(model, tok, ex):
        # A sharded forward is collective, so rank 1 runs the evaluator too.
        calls.append(model)
        return {"evaluation/classification_accuracy": 0.25}, []

    logged = []

    class _Run:
        def log(self, row):
            logged.append(row)

    model = torch.nn.Linear(1, 1)
    cb = build_task_metric_callback(
        examples=[object()], tokenizer=object(), evaluator=evaluator, tracking_run=_Run(),
    )
    metrics = {"eval_loss": 0.5}

    class _State: global_step = 10

    cb.on_evaluate(None, _State(), None, metrics=metrics, model=model)
    assert calls == [model]
    assert broadcast == [({"evaluation/classification_accuracy": 0.25}, [])]
    # Every rank selects the checkpoint on the metric value of rank 0.
    assert metrics["eval_classification_accuracy"] == 0.75
    assert logged[0]["eval_classification_accuracy"] == 0.75


def test_task_metric_callback_main_rank_broadcasts_its_own_score(monkeypatch):
    pytest.importorskip("transformers")
    import torch

    import tabgym.post_training.task_metric_callback as module

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    broadcast = []
    monkeypatch.setattr(module, "broadcast_object", lambda v: broadcast.append(v) or v)
    cb = build_task_metric_callback(
        examples=[object()], tokenizer=object(),
        evaluator=lambda model, tok, ex: ({"evaluation/classification_accuracy": 0.5}, []),
    )
    metrics = {}

    class _State: global_step = 10

    cb.on_evaluate(None, _State(), None, metrics=metrics, model=torch.nn.Linear(1, 1))
    assert broadcast == [({"evaluation/classification_accuracy": 0.5}, [])]
    # The scoring of the step is kept for the final scoring of the same weights.
    assert cb.last_scoring == (10, {"evaluation/classification_accuracy": 0.5}, [])
    assert metrics["eval_classification_accuracy"] == 0.5


def test_scoring_model_gives_a_model_without_fsdp_back_unchanged():
    pytest.importorskip("torch")
    import torch

    from tabgym.post_training.task_metric_callback import scoring_model

    model = torch.nn.Linear(1, 1)
    with scoring_model(model) as scored:
        assert scored is model
