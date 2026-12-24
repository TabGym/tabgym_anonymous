"""The regression readout axis: identity, the sampled median and the expected bin."""

import json
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tabgym.benchmark.episode_llm import load_partial_records, to_episode_baseline_record
from tabgym.benchmark.job import EvaluationJobConfig
from tabgym.benchmark.regression_decoding import (
    RegressionDecoding, combine_samples, sample_seed,
)
from tabgym.benchmark.vllm_scoring import VllmScorer
from tabgym.core.targets import TaskType, bin_centres


def test_greedy_is_the_default_and_adds_nothing_to_an_identity():
    assert RegressionDecoding().identity() == {}
    sampled = RegressionDecoding("sample_median", 8, 0.7)
    assert sampled.identity() == {
        "regression_decoding": "sample_median", "regression_samples": 8,
        "regression_temperature": 0.7,
    }
    assert RegressionDecoding("expected_bin").identity() == {"regression_decoding": "expected_bin"}
    assert RegressionDecoding.from_record(sampled.record()) == sampled
    for bad in (("ranks",), ("sample_median", 0), ("sample_median", 4, 0.0)):
        with pytest.raises(ValueError):
            RegressionDecoding(*bad)


def test_median_of_the_parsed_samples_with_the_fallback_left_to_the_caller():
    value, stats = combine_samples([3.0, None, 1.0, 2.0, float("nan")])
    assert value == 2.0
    assert stats == {"sample_count": 5, "samples_parsed": 3, "sample_iqr": 1.0}
    assert combine_samples([None, None]) == (None, {"sample_count": 2, "samples_parsed": 0,
                                                    "sample_iqr": None})
    assert sample_seed("episode-a") != sample_seed("episode-b")
    assert 0 <= sample_seed("x") < 2 ** 31 - 1


def _config(**fields):
    base = dict(training_config_path="c.json", training_job_id="training-1",
                eval_artifact_dir="eval", eval_manifest_id="manifest-1", output_dir="out")
    return EvaluationJobConfig(**{**base, **fields})


def test_a_sampled_readout_enters_the_evaluation_id_and_needs_vllm():
    greedy = _config(engine="vllm")
    sampled = _config(engine="vllm", regression_decoding="sample_median")
    assert sampled.evaluation_id != greedy.evaluation_id
    assert _config(engine="vllm", regression_decoding="sample_median",
                   regression_samples=32).evaluation_id != sampled.evaluation_id
    assert _config(engine="vllm", regression_decoding="expected_bin").evaluation_id not in {
        greedy.evaluation_id, sampled.evaluation_id,
    }
    with pytest.raises(ValueError, match="vllm"):
        _config(regression_decoding="sample_median").validate()
    # A config written before the field existed keeps its identity.
    legacy = _config().to_dict()
    for key in ("regression_decoding", "regression_samples", "regression_temperature"):
        legacy.pop(key)
    assert EvaluationJobConfig.from_dict(legacy).evaluation_id == _config().evaluation_id


class _Tokenizer:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, list):
            return SimpleNamespace(input_ids=[[ord(c) for c in one] for one in text])
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _Formatter:
    add_special_tokens = False

    def wrap(self, prompt):
        return prompt

    def continuation(self, answer):
        return answer


def _regression_example(answer_transform=""):
    source = SimpleNamespace(
        episode_id="r1", table_id="t2", source_family_id="f2",
        task_type=TaskType.REGRESSION, query_row_id="q2", support_row_ids=["s1"],
        query_target="2.5", regression_fallback=1.0, regression_scale=3.0,
    )
    return SimpleNamespace(source_episode=source, prompt="row Answer:",
                           answer_transform=answer_transform)


def _fake_vllm(monkeypatch, *, samples=None, distributions=None):
    """A vLLM whose generate returns the given sample texts, or the given
    next-token distributions (one per request, in request order)."""

    vllm = ModuleType("vllm")
    vllm.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: prompt_token_ids
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    calls = []

    def generate(prompts, params, use_tqdm, lora_request=None):
        calls.append((prompts, params))
        if samples is not None:
            outputs = [SimpleNamespace(token_ids=[ord(c) for c in text] + [0]) for text in samples]
            return [SimpleNamespace(outputs=outputs)] * len(prompts)
        result = []
        for prompt in prompts:
            distribution = distributions[len(result) + sum(len(c[0]) for c in calls[:-1])]
            token_ids, logprobs = list(distribution), list(distribution.values())
            flat = SimpleNamespace(start_indices=[0], end_indices=[len(token_ids)],
                                   token_ids=token_ids, logprobs=logprobs)
            result.append(SimpleNamespace(outputs=[SimpleNamespace(logprobs=flat, token_ids=[])]))
        return result

    scorer = object.__new__(VllmScorer)
    scorer.lora_request = None
    scorer.stop_token_ids = [0]
    scorer.llm = SimpleNamespace(generate=generate)
    return scorer, calls


def test_sample_median_takes_the_median_of_the_samples_in_answer_space(monkeypatch):
    scorer, calls = _fake_vllm(monkeypatch, samples=[" 3.0", " 1.0", "junk", " 2.0"])
    decoding = RegressionDecoding("sample_median", 4, 1.0)
    [row] = scorer.predict(_Tokenizer(), [_regression_example("zscore")], _Formatter(),
                           decoding=decoding)
    [(prompts, params)] = calls
    assert params[0].n == 4 and params[0].temperature == 1.0
    assert params[0].seed == sample_seed("r1")
    # Median 2.0 in support units, inverted with the episode's own statistics.
    assert row["transformed_prediction"] == 2.0
    assert row["prediction"] == pytest.approx(1.0 + 2.0 * 3.0)
    assert row["parsed"] is True
    assert row["decoding"] == "sample_median"
    assert row["samples_parsed"] == 3 and row["sample_count"] == 4
    assert row["sample_completions"] == [" 3.0", " 1.0", "junk", " 2.0"]
    record = to_episode_baseline_record(row, "m")
    assert record["decoding"] == "sample_median" and record["answer_transform"] == "zscore"
    assert record["prediction"] == row["prediction"]


def test_sample_median_falls_back_to_the_support_median_when_nothing_parses(monkeypatch):
    scorer, _ = _fake_vllm(monkeypatch, samples=["a", "b"])
    [row] = scorer.predict(_Tokenizer(), [_regression_example()], _Formatter(),
                           decoding=RegressionDecoding("sample_median", 2, 1.0))
    assert row["prediction"] is None and row["effective_prediction"] == 1.0
    assert row["parsed"] is False


def test_expected_bin_reads_the_two_digit_distribution_and_takes_the_expectation(monkeypatch):
    # First digit: "6" with 0.6 and "0" with 0.4; second digit after "6": "8"
    # alone; after "0": "1" alone. Mass on bins 68 and 01, expected centre
    # 0.6 c[68] + 0.4 c[1].
    first = {ord("6"): math.log(0.6), ord("0"): math.log(0.4)}
    sure = lambda digit: {ord(digit): 0.0}  # noqa: E731
    firsts = sorted({ord(d) for d in "0123456789"})
    seconds = [sure("1") if f == ord("0") else sure("8") if f == ord("6") else {ord("x"): -50.0}
               for f in firsts]
    scorer, calls = _fake_vllm(monkeypatch, distributions=[first] + seconds)
    [row] = scorer.predict(_Tokenizer(), [_regression_example("bins100")], _Formatter(),
                           decoding=RegressionDecoding("expected_bin"))
    centres = bin_centres()
    expected_z = 0.6 * centres[68] + 0.4 * centres[1]
    assert row["expected_z"] == pytest.approx(expected_z, rel=1e-6)
    assert row["prediction"] == pytest.approx(1.0 + expected_z * 3.0, rel=1e-6)
    assert row["option_mass"] == pytest.approx(1.0, rel=1e-6)
    assert row["decoding"] == "expected_bin"
    # One call: the first-digit request, then the ten second-digit requests
    # of the same episode next to it, so they reuse its prefix cache.
    assert len(calls) == 1 and len(calls[0][0]) == 11
    with pytest.raises(ValueError, match="bins100"):
        scorer.predict(_Tokenizer(), [_regression_example("zscore")], _Formatter(),
                       decoding=RegressionDecoding("expected_bin"))


class _PairTokenizer(_Tokenizer):
    """Each two-digit string is one token, as on OLMo 3 and Llama 3."""

    def encode(self, text, add_special_tokens=False):
        if len(text) == 2 and text.isdigit():
            return [1000 + int(text)]
        return super().encode(text, add_special_tokens)


def test_expected_bin_reads_one_step_when_each_bin_string_is_one_token(monkeypatch):
    first = {1068: math.log(0.6), 1001: math.log(0.3), 1050: math.log(0.1)}
    scorer, calls = _fake_vllm(monkeypatch, distributions=[first])
    [row] = scorer.predict(_PairTokenizer(), [_regression_example("bins100")], _Formatter(),
                           decoding=RegressionDecoding("expected_bin"))
    centres = bin_centres()
    expected_z = 0.6 * centres[68] + 0.3 * centres[1] + 0.1 * centres[50]
    assert row["expected_z"] == pytest.approx(expected_z, rel=1e-6)
    assert row["prediction"] == pytest.approx(1.0 + expected_z * 3.0, rel=1e-6)
    assert row["option_mass"] == pytest.approx(1.0, rel=1e-6)
    assert row["inference_forward_passes"] == 1
    [(prompts, params)] = calls
    assert len(prompts) == 1
    assert params[0].logprob_token_ids == [1000 + index for index in range(100)]


def test_a_partial_of_another_readout_is_refused(tmp_path):
    examples = [SimpleNamespace(source_episode=SimpleNamespace(episode_id="e1"))]
    path = tmp_path / "partial.jsonl"
    path.write_text(json.dumps({"episode_id": "e1", "model": "m", "task_type": "regression",
                                "engine": "vllm"}) + "\n")
    assert len(load_partial_records(path, examples, "m", engine="vllm")) == 1
    with pytest.raises(ValueError, match="decoded with greedy"):
        load_partial_records(path, examples, "m", engine="vllm", decoding="sample_median")


def test_truncation_is_reported_beside_the_parse_rate_and_never_inside_the_error():
    from tabgym.benchmark.aggregate import _regression_metrics
    from tabgym.benchmark.task_metrics import _regression_monitoring_metrics, table_normalized_rmse

    rows = [
        {"table_id": "t", "gold": 0.0, "effective_prediction": 1.0, "regression_scale": 1.0,
         "parsed": True, "truncated": True},
        {"table_id": "t", "gold": 0.0, "effective_prediction": 1.0, "regression_scale": 2.0,
         "parsed": True, "truncated": False},
        {"table_id": "t", "gold": 0.0, "effective_prediction": 0.0, "regression_scale": 1.0,
         "parsed": False},
    ]
    per_row = math.sqrt((1.0 + 0.25 + 0.0) / 3)
    assert table_normalized_rmse(rows) == pytest.approx(per_row)
    aggregated = _regression_metrics(rows)
    assert aggregated["normalized_rmse"] == pytest.approx(per_row)
    assert aggregated["truncation_rate"] == pytest.approx(1 / 3)
    assert aggregated["parse_failure_rate"] == pytest.approx(1 / 3)
    monitored = _regression_monitoring_metrics(rows, "m")
    assert monitored["m/regression_truncation_rate"] == pytest.approx(1 / 3)
    assert monitored["m/regression_normalized_rmse"] == pytest.approx(per_row)
