"""Sleep mode of a vLLM scorer (tabgym/benchmark/gpu_sleep.py) with a fake engine."""
import threading
import time
from pathlib import Path

from tabgym.core import safe_stop
from tabgym.benchmark import gpu_sleep


class FakeLLM:
    def __init__(self):
        self.calls = []

    def sleep(self, level):
        self.calls.append(("sleep", level))

    def wake_up(self):
        self.calls.append(("wake_up",))


class FakeScorer:
    def __init__(self, sleep_mode=True):
        self.llm = FakeLLM()
        self.sleep_mode = sleep_mode


def test_no_request_file_no_sleep(tmp_path):
    scorer = FakeScorer()
    assert not gpu_sleep.maybe_sleep(scorer, tmp_path / ".gpu-sleep")
    assert scorer.llm.calls == []


def test_an_engine_without_sleep_mode_does_not_sleep(tmp_path):
    (tmp_path / ".gpu-sleep").touch()
    scorer = FakeScorer(sleep_mode=False)
    assert not gpu_sleep.maybe_sleep(scorer, tmp_path / ".gpu-sleep")
    assert scorer.llm.calls == []


def test_sleep_until_the_file_goes_and_keep_the_claim_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_sleep, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(gpu_sleep, "KEEPALIVE_SECONDS", 0.0)
    monkeypatch.setattr(safe_stop, "_requested", False)
    monkeypatch.setattr(safe_stop, "_watch", None)
    request = tmp_path / ".gpu-sleep"
    request.touch()
    kept = []
    threading.Timer(0.2, request.unlink).start()
    scorer = FakeScorer()
    assert gpu_sleep.maybe_sleep(scorer, request, keepalive=lambda: kept.append(time.monotonic()))
    assert scorer.llm.calls == [("sleep", 1), ("wake_up",)]
    assert len(kept) >= 2


def test_a_safe_stop_during_the_sleep_returns_without_wake_up(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_sleep, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(safe_stop, "_requested", False)
    monkeypatch.setattr(safe_stop, "_watch", None)
    request = tmp_path / ".gpu-sleep"
    request.touch()
    threading.Timer(0.1, safe_stop.request).start()
    scorer = FakeScorer()
    assert gpu_sleep.maybe_sleep(scorer, request)
    assert scorer.llm.calls == [("sleep", 1)]
    assert safe_stop.requested()


def test_the_sleep_file_sits_next_to_the_safe_stop_file():
    assert gpu_sleep.sleep_path(Path("/c/cell/.safe-stop")) == Path("/c/cell/.gpu-sleep")
    assert gpu_sleep.sleep_path(Path("/c/out.json.safe-stop")) == Path("/c/out.json.gpu-sleep")


def test_sleep_mode_is_on_for_box_jobs_and_off_for_slurm_jobs(monkeypatch):
    monkeypatch.delenv("TABGYM_VLLM_SLEEP_MODE", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert gpu_sleep.enabled()
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert not gpu_sleep.enabled()
    monkeypatch.setenv("TABGYM_VLLM_SLEEP_MODE", "1")
    assert gpu_sleep.enabled()
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.setenv("TABGYM_VLLM_SLEEP_MODE", "0")
    assert not gpu_sleep.enabled()
