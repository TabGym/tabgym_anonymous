from types import SimpleNamespace

import numpy as np
import pytest

import tabgym.benchmark.task_metrics as evaluation
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.inference import CandidateScoringResult
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample


def _classification(query_target="yes"):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="cls", source_family_id="cls",
        task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target=query_target,
        target_protocol_id="class-v1", class_choices=["no", "yes"],
        label_to_symbol=[("no", "A"), ("yes", "B")],
        support_targets=["no"],
    )
    return RenderedTrainingExample(source, "render-v1", "prompt", "Answer: B")


def _regression(target="10", fallback=8.0, scale=2.0):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="reg", source_family_id="reg",
        task_type=TaskType.REGRESSION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target=target,
        target_protocol_id="reg-v1", regression_scale=scale,
        regression_fallback=fallback,
        support_targets=["8"],
    )
    return RenderedTrainingExample(source, "render-v1", "prompt", f"Answer: {target}")


class _Model:
    def eval(self):
        return self

    def parameters(self):
        return iter(())


def test_task_metrics_cover_classification_and_regression_fallback(monkeypatch):
    monkeypatch.setattr(
        evaluation, "score_values_with_metadata",
        lambda *args, **kwargs: CandidateScoringResult(np.array([0.1, 0.9]), 12, 2, 1, 0.25),
    )
    monkeypatch.setattr(
        evaluation, "_generate_number",
        lambda *args, **kwargs: (None, "nonsense", {
            "prompt_token_count": 10, "generated_token_count": 1,
            "inference_seconds": 0.5, "inference_forward_passes": 1,
        }),
    )
    metrics, rows = evaluation.evaluate_rendered_examples(
        _Model(), SimpleNamespace(), [_classification(), _regression()]
    )
    assert metrics["evaluation/classification_accuracy"] == 1.0
    assert metrics["evaluation/regression_parse_rate"] == 0.0
    assert metrics["evaluation/regression_mae"] == 2.0
    assert rows[0]["table_id"] == "cls"
    assert rows[0]["support_class_counts"] == {"no": 1, "yes": 0}
    assert rows[0]["missing_classes"] == ["yes"]
    assert rows[0]["inference_forward_passes"] == 1
    assert rows[0]["prompt_token_count"] == 12
    assert rows[1]["effective_prediction"] == 8.0
    assert rows[1]["generated_token_count"] == 1


def test_parse_number_requires_number_immediately_after_answer_marker():
    assert evaluation.parse_number("Answer: -1.25e2") == -125.0
    assert evaluation.parse_number("reasoning Answer: 3.5 trailing") == 3.5
    assert evaluation.parse_number("Answer: approximately 3") is None
    # A generated answer may open with a blank line; the number is still first.
    assert evaluation.parse_number("\n\n47\n\n**Reasoning:**\nbecause") == 47.0
    assert evaluation.parse_number("\n\n-0.40426\n") == -0.40426
    assert evaluation.parse_number("\n\nThe answer is 15.") is None
    # A closed think block is the model's own reasoning; the number follows it.
    assert evaluation.parse_number("\n\n<think>\nrows suggest 40\n</think>\n\n42") == 42.0
    assert evaluation.parse_number("<think>\nstill reasoning") is None


def _auc_rows(family, splits, ranked_correctly):
    """Per-split tables whose ROC AUC is exactly 1.0 or 0.0."""
    rows = []
    for split in range(splits):
        for gold in ("no", "yes"):
            yes_probability = (
                (0.9 if gold == "yes" else 0.1) if ranked_correctly
                else (0.1 if gold == "yes" else 0.9)
            )
            rows.append({
                "table_id": f"{family}-s{split}",
                "source_family_id": family,
                "task_type": "classification",
                "gold_label": gold,
                "gold": gold,
                "predicted_label": gold,
                "prediction": gold,
                "probabilities_by_label": {"no": 1.0 - yes_probability, "yes": yes_probability},
                "probabilities": {"no": 1.0 - yes_probability, "yes": yes_probability},
            })
    return rows


def test_monitoring_roc_auc_weights_datasets_equally_not_splits():
    # Per-table averaging fixes row weighting but not split weighting: a dataset
    # evaluated over four splits still lands four values in the mean.
    rows = _auc_rows("many-splits", splits=4, ranked_correctly=True)
    rows += _auc_rows("one-split", splits=1, ranked_correctly=False)
    metrics = evaluation.aggregate_prediction_rows(rows)
    assert metrics["evaluation/classification_roc_auc_tables"] == 5.0
    assert metrics["evaluation/classification_roc_auc_datasets"] == 2.0
    assert metrics["evaluation/classification_roc_auc"] == 0.5


from tabgym.prompting.prompt_format import PLAIN_FORMATTER, build_prompt_formatter
from tabgym.benchmark import task_metrics


def test_predict_rendered_examples_forwards_formatter(monkeypatch):
    seen = {}

    def fake_score(model, tokenizer, prompt, values, device, formatter=PLAIN_FORMATTER, **kwargs):
        seen["prompt"] = prompt
        seen["formatter"] = formatter
        return CandidateScoringResult(
            probabilities=np.array([1.0] + [0.0] * (len(values) - 1)),
            prompt_token_count=1, candidate_token_count=len(values), forward_passes=1,
            elapsed_seconds=0.0, option_mass=1.0,
        )

    monkeypatch.setattr(task_metrics, "score_values_with_metadata", fake_score)
    example = _classification()
    formatter = build_prompt_formatter("chat", SimpleNamespace(
        chat_template="fake",
        apply_chat_template=lambda messages, **kw: "<U>" + messages[-1]["content"] + "</><A>\n",
    ))
    task_metrics.predict_rendered_examples(
        SimpleNamespace(eval=lambda: None, parameters=lambda: iter([])),
        object(), [example], formatter=formatter,
    )
    assert seen["formatter"] is formatter
    assert seen["prompt"] == example.prompt   # wrapping happens inside the scorer, not before


def test_reasoning_prediction_refuses_chat_formatter():
    example = _classification()
    formatter = build_prompt_formatter("chat", SimpleNamespace(
        chat_template="fake",
        apply_chat_template=lambda messages, **kw: "<U>" + messages[-1]["content"] + "</><A>\n",
    ))
    with pytest.raises(ValueError, match="plain prompt format"):
        task_metrics._reasoning_classification_prediction(
            model=object(), tokenizer=object(), example=example,
            generated=("because\nAnswer: A", {
                "truncated": False, "generated_token_count": 3, "inference_forward_passes": 1,
                "inference_seconds": 0.0,
            }),
            device=None, formatter=formatter,
        )


def test_oom_recovery_retries_in_one_process(monkeypatch):
    from tabgym.benchmark.task_metrics import _recover_from_oom

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Returns, so the caller retries one prompt at a time.
    assert _recover_from_oom(RuntimeError("CUDA out of memory. Tried to allocate")) is None


def test_oom_recovery_reraises_under_more_than_one_process(monkeypatch):
    import pytest

    from tabgym.benchmark.task_metrics import _recover_from_oom

    monkeypatch.setenv("WORLD_SIZE", "2")
    error = RuntimeError("CUDA out of memory. Tried to allocate")
    # A retry on one rank only would change its count of collective forwards.
    with pytest.raises(RuntimeError) as raised:
        _recover_from_oom(error)
    assert raised.value is error


def test_oom_recovery_retries_an_unwrapped_model_under_more_than_one_process(monkeypatch):
    import torch

    from tabgym.benchmark.task_metrics import _recover_from_oom

    monkeypatch.setenv("WORLD_SIZE", "2")
    # The step-0 evaluation runs on rank 0 alone, before the FSDP wrap.
    model = torch.nn.Linear(2, 2)
    assert _recover_from_oom(RuntimeError("CUDA out of memory. Tried to allocate"), model) is None


def test_oom_recovery_reraises_for_an_fsdp_model_under_more_than_one_process(monkeypatch):
    import pytest
    import torch

    from tabgym.benchmark import task_metrics
    from tabgym.post_training import distributed

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(distributed, "holds_fsdp", lambda model: True)
    error = RuntimeError("CUDA out of memory. Tried to allocate")
    with pytest.raises(RuntimeError) as raised:
        task_metrics._recover_from_oom(error, torch.nn.Linear(2, 2))
    assert raised.value is error
