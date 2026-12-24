"""The e5 disk cache gives the vectors of a new encode and is shared by embedder instances."""

import numpy as np

from tabgym.benchmark import episode_baselines as eb


class _FakeModel:
    def __init__(self, calls):
        self.calls = calls

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        return [np.full(3, len(t), dtype=np.float32) for t in texts]


def _embedder(calls):
    embedder = eb._TextEmbedder()
    embedder.model = _FakeModel(calls)
    return embedder


def test_second_process_reads_the_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(eb.TEXT_EMBEDDING_CACHE_ENV, str(tmp_path / "e5.sqlite"))
    first_calls, second_calls = [], []
    first = _embedder(first_calls).embed(["a", "bb"])
    second = _embedder(second_calls).embed(["bb", "a", "ccc"])
    assert first_calls == [["a", "bb"]]
    assert second_calls == [["ccc"]]
    np.testing.assert_array_equal(second[:2], first[[1, 0]])


def test_without_the_variable_no_file(tmp_path, monkeypatch):
    monkeypatch.delenv(eb.TEXT_EMBEDDING_CACHE_ENV, raising=False)
    calls = []
    _embedder(calls).embed(["a"])
    assert calls == [["a"]] and not list(tmp_path.iterdir())
