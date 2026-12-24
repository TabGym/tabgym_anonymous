"""VllmScorer scores one request of each shared-prefix group first when TABGYM_VLLM_PREFIX_WARMUP=1."""

from tabgym.benchmark import vllm_scoring
from tabgym.benchmark.vllm_scoring import PREFIX_KEY_TOKENS, VllmScorer, prefix_groups


def _prompts():
    a = [1] * PREFIX_KEY_TOKENS
    b = [2] * PREFIX_KEY_TOKENS
    return [a + [10], b + [11], a + [12], a + [13], b + [14]]


def test_prefix_groups_keep_first_seen_order():
    assert prefix_groups(_prompts()) == [[0, 2, 3], [1, 4]]


def _scorer(calls):
    scorer = VllmScorer.__new__(VllmScorer)
    scorer._generate_once = lambda prompts, params: (calls.append([p[-1] for p in prompts])
                                                       or [(p[-1], q) for p, q in zip(prompts, params)])
    return scorer


def test_warmup_sends_each_group_leader_first(monkeypatch):
    monkeypatch.setenv(vllm_scoring.PREFIX_WARMUP_ENV, "1")
    calls = []
    outputs = _scorer(calls)._generate(_prompts(), ["p0", "p1", "p2", "p3", "p4"])
    assert calls == [[10], [12, 13], [11], [14]]
    assert outputs == [(10, "p0"), (11, "p1"), (12, "p2"), (13, "p3"), (14, "p4")]


def test_without_the_variable_one_call(monkeypatch):
    monkeypatch.delenv(vllm_scoring.PREFIX_WARMUP_ENV, raising=False)
    calls = []
    _scorer(calls)._generate(_prompts(), "same")
    assert calls == [[10, 11, 12, 13, 14]]
