"""The expected-bin readout of the in-training task evaluation (transformers engine)."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tabgym.benchmark import reference_pool
from tabgym.benchmark.regression_decoding import RegressionDecoding
from tabgym.benchmark.task_metrics import BIN_STRINGS, predict_rendered_examples
from tabgym.core.inference import score_token_sequences
from tabgym.core.targets import TaskType, bin_centres
from tabgym.post_training.job import TrainingJobConfig


class _Tokenizer:
    """One token per character."""

    eos_token_id = 0
    pad_token_id = None

    def __call__(self, text, add_special_tokens=False, **_):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _Formatter:
    add_special_tokens = False
    format = "plain"

    def wrap(self, prompt):
        return prompt

    def continuation(self, answer):
        return answer


def _model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=128, n_positions=64)).eval()


def _joint_by_full_passes(model, prompt, sequences):
    scores = []
    for sequence in sequences:
        ids = torch.tensor([prompt + list(sequence)])
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0].double(), dim=-1)
        scores.append(sum(float(logp[len(prompt) - 1 + i, token]) for i, token in enumerate(sequence)))
    return np.array(scores)


def _example(answer_transform="bins100"):
    source = SimpleNamespace(
        episode_id="r1", table_id="t2", source_family_id="f2",
        task_type=TaskType.REGRESSION, query_row_id="q2", support_row_ids=["s1"],
        query_target="2.5", regression_fallback=1.0, regression_scale=3.0,
    )
    return SimpleNamespace(source_episode=source, prompt="row Answer:", answer_transform=answer_transform)


@pytest.mark.parametrize("reuse_cache", [True, False])
def test_two_token_sequences_get_their_joint_probability(reuse_cache):
    model = _model()
    prompt = [ord(c) for c in "row Answer:"]
    sequences = [tuple(ord(c) for c in text) for text in BIN_STRINGS]
    result = score_token_sequences(model, prompt, sequences, torch.device("cpu"), reuse_cache=reuse_cache)
    joint = _joint_by_full_passes(model, prompt, sequences)
    expected = np.exp(joint - joint.max())
    assert result.probabilities == pytest.approx(expected / expected.sum(), rel=1e-4)
    assert result.option_mass == pytest.approx(float(np.exp(joint).sum()), rel=1e-4)
    # The end of the prompt, and then each of the ten first digits.
    assert result.forward_passes == 11


def test_one_token_sequences_need_one_forward_pass():
    model = _model()
    prompt = [ord(c) for c in "row Answer:"]
    sequences = [(ord(c),) for c in "0123456789"]
    result = score_token_sequences(model, prompt, sequences, torch.device("cpu"))
    joint = _joint_by_full_passes(model, prompt, sequences)
    assert result.forward_passes == 1
    assert result.probabilities == pytest.approx(np.exp(joint) / np.exp(joint).sum(), rel=1e-4)


def test_a_sequence_that_is_a_prefix_of_another_is_refused():
    with pytest.raises(ValueError, match="prefix"):
        score_token_sequences(_model(), [1, 2], [(5,), (5, 6)], torch.device("cpu"))


def test_the_predictor_reads_the_expectation_of_the_bin_centres():
    model = _model()
    [row] = predict_rendered_examples(
        model, _Tokenizer(), [_example()], formatter=_Formatter(),
        regression_decoding=RegressionDecoding("expected_bin"),
    )
    prompt = [ord(c) for c in "row Answer:"]
    joint = _joint_by_full_passes(model, prompt, [tuple(ord(c) for c in text) for text in BIN_STRINGS])
    probabilities = np.exp(joint - joint.max())
    probabilities /= probabilities.sum()
    expected_z = float(np.dot(probabilities, bin_centres()))
    assert row["decoding"] == "expected_bin"
    assert row["expected_z"] == pytest.approx(expected_z, rel=1e-4)
    assert row["prediction"] == pytest.approx(1.0 + 3.0 * expected_z, rel=1e-4)
    assert row["mode_prediction"] == pytest.approx(1.0 + 3.0 * bin_centres()[int(probabilities.argmax())])
    assert row["raw_completion"] == BIN_STRINGS[int(probabilities.argmax())]
    assert len(row["bin_probabilities"]) == 100


def test_an_example_without_bins_keeps_the_greedy_answer(monkeypatch):
    from tabgym.benchmark import task_metrics

    monkeypatch.setattr(task_metrics, "_generate_number", lambda *a, **k: (2.0, "2.0", {"truncated": False}))
    [row] = predict_rendered_examples(
        _model(), _Tokenizer(), [_example("")], formatter=_Formatter(),
        regression_decoding=RegressionDecoding("expected_bin"),
    )
    assert row["prediction"] == 2.0
    assert "mode_prediction" not in row


def test_a_sampled_readout_is_refused_on_the_transformers_engine():
    with pytest.raises(ValueError, match="vLLM"):
        predict_rendered_examples(
            _model(), _Tokenizer(), [_example()], formatter=_Formatter(),
            regression_decoding=RegressionDecoding("sample_median"),
        )


def test_the_rating_of_the_mode_bin_is_logged_beside_the_rating(monkeypatch):
    seen = []

    def fake_rating(rows, pool, **_):
        seen.append([row["effective_prediction"] for row in rows])
        return {"evaluation/rating_elo": float(len(seen))}

    monkeypatch.setattr(reference_pool, "rating_metrics", fake_rating)
    rows = [{"effective_prediction": 1.0, "prediction": 1.0, "mode_prediction": 4.0}]
    rated = reference_pool.with_rating_metrics(lambda *a, **k: ({}, rows), pool=None)
    metrics, _ = rated(None, None, [])
    assert seen == [[1.0], [4.0]]
    assert metrics == {"evaluation/rating_elo": 1.0, "evaluation/rating_elo_mode_bin": 2.0}


def _with_runtime(config, **fields):
    sft = dataclasses.replace(config.sft, runtime=dataclasses.replace(config.sft.runtime, **fields))
    return dataclasses.replace(config, sft=sft)


def test_the_readout_keeps_the_identity_of_a_run_that_exports_its_last_step():
    config = TrainingJobConfig.from_json(
        "configs/post_training/qwen35_9b_regression_tail100_kmix128_nested_wsds_bins100_chat.json"
    )
    assert config.sft.runtime.load_best_model_at_end is False
    greedy = _with_runtime(config, task_eval_regression_decoding="greedy")
    expected = _with_runtime(config, task_eval_regression_decoding="expected_bin")
    assert greedy.job_id == expected.job_id == "training-45db9a6835fbb5985b6d"


def test_the_readout_enters_the_identity_of_a_run_that_loads_its_best_checkpoint():
    config = TrainingJobConfig.from_json(
        "configs/post_training/qwen35_9b_regression_tail100_kmix128_nested_wsds_bins100_chat.json"
    )
    runtime = config.sft.runtime
    best = dict(load_best_model_at_end=True, save_steps=runtime.eval_steps)
    greedy = _with_runtime(config, task_eval_regression_decoding="greedy", **best)
    expected = _with_runtime(config, task_eval_regression_decoding="expected_bin", **best)
    assert greedy.job_id != expected.job_id


def test_an_unknown_readout_is_refused():
    config = TrainingJobConfig.from_json(
        "configs/post_training/qwen35_9b_regression_tail100_kmix128_nested_wsds_bins100_chat.json"
    )
    with pytest.raises(ValueError, match="task_eval_regression_decoding"):
        _with_runtime(config, task_eval_regression_decoding="sample_median").validate()
