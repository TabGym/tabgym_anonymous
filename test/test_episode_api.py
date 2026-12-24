import json

import pytest

from tabgym.benchmark import episode_api
from tabgym.benchmark.episode_api import (
    parse_probability_vector,
    probability_prompt,
    request_probabilities,
)


def test_probability_prompt_replaces_terminal_answer_marker():
    prompt = probability_prompt("Question\nAnswer:", ["B", "A"])
    assert "Question\n\nProbability forecast:" in prompt
    assert '["B","A"]' in prompt
    assert not prompt.endswith("Answer:")


def test_parse_probability_vector_normalizes_rounding_drift():
    values, reported_sum = parse_probability_vector(json.dumps([0.2, 0.3, 0.49]), 3)
    assert reported_sum == pytest.approx(0.99)
    assert sum(values) == pytest.approx(1.0)
    assert values[2] == pytest.approx(0.49 / 0.99)


def test_parse_probability_vector_accepts_fenced_or_prefaced_json():
    fenced, _ = parse_probability_vector("```json\n[0.25,0.75]\n```", 2)
    prefaced, _ = parse_probability_vector("Forecast: [0.25,0.75]", 2)
    assert fenced == prefaced == [0.25, 0.75]


@pytest.mark.parametrize("text", ["{}", "[0, 0]", "[1.2, -0.2]", "[true, false]"])
def test_parse_probability_vector_rejects_invalid_forecasts(text):
    with pytest.raises(ValueError):
        parse_probability_vector(text, 2)


def test_request_probabilities_increases_budget_after_truncation(monkeypatch):
    class Response:
        status_code = 200
        headers = {}

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class Session:
        def __init__(self):
            self.budgets = []

        def post(self, _endpoint, *, json, **_kwargs):
            self.budgets.append(json["generationConfig"]["maxOutputTokens"])
            if len(self.budgets) == 1:
                return Response({
                    "candidates": [{
                        "content": {"parts": [{"text": "[0.7"}]},
                        "finishReason": "MAX_TOKENS",
                    }],
                })
            return Response({
                "candidates": [{
                    "content": {"parts": [{"text": "[0.7,0.3]"}]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {},
                "modelVersion": "test-model",
            })

    session = Session()
    monkeypatch.setattr(episode_api, "_session", lambda: session)
    monkeypatch.setattr(episode_api.time, "sleep", lambda _seconds: None)
    result = request_probabilities(
        prompt="Question\nAnswer:", answer_choices=["A", "B"], model="test-model",
        base_url="https://example.test", api_key="secret", timeout=1, max_attempts=2,
    )
    assert session.budgets == [512, 1024]
    assert result["probabilities"] == [0.7, 0.3]


def test_value_prompt_replaces_terminal_answer_marker():
    prompt = episode_api.value_prompt("Question\nAnswer:")
    assert "Question\n\nValue forecast:" in prompt
    assert not prompt.endswith("Answer:")
    with pytest.raises(ValueError):
        episode_api.value_prompt("Question\nReasoning:")


@pytest.mark.parametrize("text, expected", [("19.99", 19.99), ("```json\n-3\n```", -3.0), (" 1e3 ", 1000.0)])
def test_parse_value_accepts_one_finite_number(text, expected):
    assert episode_api.parse_value(text) == expected


@pytest.mark.parametrize("text", ["[1.0]", "true", "NaN", "about 20", ""])
def test_parse_value_rejects_non_numbers(text):
    with pytest.raises(ValueError):
        episode_api.parse_value(text)


def _regression_session(texts):
    class Response:
        status_code = 200
        headers = {}

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class Session:
        def __init__(self):
            self.bodies = []

        def post(self, _endpoint, *, json, **_kwargs):
            self.bodies.append(json)
            text = texts[min(len(self.bodies), len(texts)) - 1]
            return Response({
                "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "usageMetadata": {},
                "modelVersion": "test-model",
            })

    return Session()


def test_request_probabilities_regression_returns_the_number(monkeypatch):
    session = _regression_session(["42.5"])
    monkeypatch.setattr(episode_api, "_session", lambda: session)
    result = request_probabilities(
        prompt="Question\nAnswer:", answer_choices=[], model="test-model",
        base_url="https://example.test", api_key="secret", timeout=1, max_attempts=2,
        task_type="regression",
    )
    assert result["value"] == 42.5
    assert "probabilities" not in result
    assert session.bodies[0]["generationConfig"]["responseJsonSchema"] == {"type": "number"}


def test_request_probabilities_regression_falls_back_after_unparseable_answers(monkeypatch):
    session = _regression_session(["roughly 40"])
    monkeypatch.setattr(episode_api, "_session", lambda: session)
    monkeypatch.setattr(episode_api.time, "sleep", lambda _seconds: None)
    result = request_probabilities(
        prompt="Question\nAnswer:", answer_choices=[], model="test-model",
        base_url="https://example.test", api_key="secret", timeout=1, max_attempts=3,
        task_type="regression",
    )
    assert result["value"] is None
    assert "not valid JSON" in result["parse_error"]
    assert len(session.bodies) == 3


def test_regression_record_scores_the_fallback_when_unparsed():
    from types import SimpleNamespace

    source = SimpleNamespace(
        episode_id="e1", table_id="t1", support_row_ids=[1, 2, 3], query_target="7.5",
        regression_scale=2.0, regression_fallback=5.0,
    )
    example = SimpleNamespace(source_episode=source)
    parsed = episode_api.regression_record(example, {"value": 6.0, "raw_completion": "6"}, "m")
    assert parsed["prediction"] == 6.0 and parsed["parsed"] and parsed["gold"] == 7.5
    fallback = episode_api.regression_record(example, {"value": None, "raw_completion": "?"}, "m")
    assert fallback["prediction"] == 5.0 and fallback["raw_prediction"] is None
    assert not fallback["parsed"] and fallback["probability_method"] == "generated_number"
    assert parsed["task_type"] == "regression"


class _OpenAIResponse:
    status_code = 200
    headers = {}
    text = ""

    def __init__(self, content, finish="stop"):
        self._payload = {
            "id": "r1", "model": "deepseek/deepseek-v4.1-flash:free",
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    def json(self):
        return self._payload


class _Episode:
    def __init__(self, episode_id):
        self.episode_id = episode_id


class _Example:
    def __init__(self, episode_id, prompt, choices=("B", "A")):
        self.source_episode = _Episode(episode_id)
        self.prompt = prompt
        self.answer_choices = list(choices)


def _prompt(body):
    return f"Task.\n\nLabeled examples:\n\n[Labeled example 1]\n- x: 1\nAnswer: A\n\n[Query row]\n- x: {body}\nAnswer:"


def test_split_query_and_batch_prompt_keep_the_prefix_once():
    prefix, body = episode_api.split_query(_prompt(7))
    assert prefix.endswith("Answer: A") and body == "- x: 7"
    text, ids = episode_api.batch_prompt(prefix, [body, "- x: 8"], ["B", "A"])
    assert ids == ["q1", "q2"]
    assert text.count("[Labeled example 1]") == 1
    assert "[Query row q2]\n- x: 8" in text and '["B","A"]' in text


def test_parse_probability_object_drops_only_bad_vectors():
    parsed = episode_api.parse_probability_object(
        '```json\n{"q1": [0.2, 0.8], "q2": [2, 0], "q3": [0.5]}\n```', ["q1", "q2", "q3"], 2)
    assert list(parsed) == ["q1"]
    assert parsed["q1"][0] == pytest.approx([0.2, 0.8])


def test_request_batch_asks_again_for_missing_rows(monkeypatch):
    sent = []

    class Session:
        def post(self, endpoint, *, json, headers, **_kwargs):
            assert endpoint.endswith("/chat/completions")
            assert headers["Authorization"] == "Bearer key"
            sent.append(json["messages"][0]["content"])
            if len(sent) == 1:
                return _OpenAIResponse('{"q1": [0.1, 0.9], "q3": [0.6, 0.4]}')
            return _OpenAIResponse('{"q1": [0.3, 0.7]}')

    monkeypatch.setattr(episode_api, "_session", lambda: Session())
    examples = [_Example(f"e{i}", _prompt(i)) for i in range(3)]
    results = episode_api.request_batch(
        examples=examples, model="m", base_url="https://api.example/v1", api_key="key",
        timeout=1, max_attempts=3, max_output_tokens=64, max_output_cap=1024, api="openai",
    )
    assert len(sent) == 2
    assert "[Query row q1]\n- x: 1" in sent[1] and "q2" not in sent[1]
    assert [r["probabilities"] for r in results] == [
        pytest.approx([0.1, 0.9]), pytest.approx([0.3, 0.7]), pytest.approx([0.6, 0.4])]
    assert results[0]["prompt_token_count"] == 100 and "prompt_token_count" not in results[2]
    assert results[1]["batch_round"] == 1


def test_openai_spending_limit_is_not_retried(monkeypatch):
    class Refused:
        status_code = 402
        headers = {}
        text = '{"error":"API key spending limit exceeded"}'

    calls = []

    class Session:
        def post(self, *_args, **_kwargs):
            calls.append(1)
            return Refused()

    monkeypatch.setattr(episode_api, "_session", lambda: Session())
    with pytest.raises(RuntimeError, match="402"):
        request_probabilities(
            prompt="Q\nAnswer:", answer_choices=["B", "A"], model="m", base_url="u",
            api_key="k", timeout=1, max_attempts=5, api="openai")
    assert calls == [1]


def test_shuffled_group_mixes_classes_and_is_fixed():
    group = [_Example(f"e{i}", _prompt(i)) for i in range(64)]
    first = [e.source_episode.episode_id for e in episode_api.shuffled_group(group)]
    again = [e.source_episode.episode_id for e in episode_api.shuffled_group(list(reversed(group)))]
    assert first == again
    assert first != [f"e{i}" for i in range(64)]
    assert sorted(first) == sorted(f"e{i}" for i in range(64))
