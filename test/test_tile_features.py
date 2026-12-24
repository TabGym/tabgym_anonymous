"""TILE features for Causilo from cached cell embeddings (tabgym/benchmark/tile_features.py)."""

import hashlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tile")

from tabgym.benchmark import tile_features as tf  # noqa: E402

HIDDEN = 16


class StubCache:
    """Deterministic cells per (row text, column), as TileCache.lookup returns them."""

    table_id = "stub-table"

    def __init__(self, missing=()):
        self.missing = set(missing)

    def lookup(self, texts, string_columns):
        out = np.empty((len(string_columns), len(texts), HIDDEN), np.float16)
        for i, text in enumerate(texts):
            key = tf.row_key(text)
            if key in self.missing:
                raise KeyError(f"TILE cache of {self.table_id} has no row {key}")
            for j, column in enumerate(string_columns):
                seed = int(hashlib.sha1(f"{key}:{column}".encode()).hexdigest()[:8], 16)
                out[j, i] = np.random.default_rng(seed).standard_normal(HIDDEN)
        return out


def frame(n, seed=0, text=True, repeated=False, constant=False):
    rng = np.random.default_rng(seed)
    data = {"price": rng.normal(size=n)}
    if text:
        data["review"] = (["same words"] * n if constant
                          else [f"review number {i} {rng.integers(1e6)}" for i in range(n)])
    if repeated:
        data["city"] = [["paris", "rome"][i % 2] for i in range(n)]
    return pd.DataFrame(data, index=[f"r{seed}-{i}" for i in range(n)])


def labels(n):
    return pd.Series([["a", "b"][i % 2] for i in range(n)])


def test_widths_follow_support_size():
    for k, limit in ((4, 4), (32, 30)):
        support, query = frame(k, 1), frame(3, 2)
        x_s, x_q, _ = tf.tile_inputs(support, query, labels(k), "classification", StubCache())
        width = sum(c.startswith("review_txt_pca_") for c in x_s.columns)
        assert 1 <= width <= limit
        assert list(x_s.columns) == list(x_q.columns)
        assert len(x_s) == k and len(x_q) == 3


def test_support_rows_use_transform():
    support, query = frame(12, 3), frame(2, 4)
    cache = StubCache()
    x_s, _, _ = tf.tile_inputs(support, query, labels(12), "classification", cache)
    features = tf.LAST_FEATURES["features"]
    texts, _ = tf.serialize_rows(support)
    cells = cache.lookup(texts, features.string_columns_)
    expected = features.reducers_["review"].transform(np.asarray(cells[0], np.float64))
    got = x_s[[c for c in x_s.columns if c.startswith("review_txt_pca_")]].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_target_encoding_default_and_fallback(monkeypatch):
    support, query = frame(8, 5, repeated=True), frame(2, 6, repeated=True)
    y = pd.Series(["a", "a", "a", "a", "a", "a", "a", "b"])
    _, _, info = tf.tile_inputs(support, query, y, "classification", StubCache())
    assert info == {"tile_target_encoding": "default"}

    from tile import features as tile_module

    def broken(self, X, y, task, n_splits=5):
        raise ValueError("too few rows")

    monkeypatch.setattr(tile_module.TargetEncoder, "fit_transform", broken)
    x_s, x_q, info = tf.tile_inputs(support, query, y, "classification", StubCache())
    assert info == {"tile_target_encoding": "dropped"}
    assert not any("_te_" in c for c in x_s.columns)
    assert len(x_q) == 2


def test_no_string_column():
    support, query = frame(6, 7, text=False), frame(2, 8, text=False)
    x_s, x_q, info = tf.tile_inputs(support, query, labels(6), "classification", StubCache())
    assert not any("_txt_pca_" in c for c in x_s.columns)
    assert x_s.shape[1] >= 1 and len(x_q) == 2


def test_constant_text_column():
    support, query = frame(6, 9, constant=True), frame(2, 10, constant=True)
    x_s, x_q, _ = tf.tile_inputs(support, query, pd.Series([1.0, 2, 3, 4, 5, 6]), "regression", StubCache())
    text = [c for c in x_s.columns if "_txt_pca_" in c]
    assert np.isfinite(x_s[text].to_numpy(float)).all() and np.isfinite(x_q[text].to_numpy(float)).all()


def test_cache_miss_raises():
    support, query = frame(6, 11), frame(2, 12)
    texts, _ = tf.serialize_rows(query)
    with pytest.raises(KeyError, match="stub-table"):
        tf.tile_inputs(support, query, labels(6), "classification", StubCache(missing={tf.row_key(texts[0])}))


def test_tile_cache_round_trip(tmp_path):
    cache = tf.TileCache(tmp_path, "st-a/b-f0")
    texts = ["The x is 1.", "The x is 2."]
    cells = np.arange(2 * 2 * 3, dtype=np.float16).reshape(2, 2, 3)  # (rows, columns, hidden)
    cache.write(texts, ["c1", "c2"], cells)
    cache.write(texts[:1], ["c1", "c2"], cells[:1])  # a row already there is kept once
    again = tf.TileCache(tmp_path, "st-a/b-f0")
    got = again.lookup(texts[::-1], ["c2"])
    assert got.shape == (1, 2, 3)
    np.testing.assert_array_equal(got[0, 0], cells[1, 1])
    assert again.keys() == {tf.row_key(t) for t in texts}
    with pytest.raises(KeyError, match="st-a/b-f0"):
        again.lookup(["The x is 3."], ["c1"])


def test_folds_share_one_cache(tmp_path):
    assert tf.cache_name("mt-babies-prices-q4-f0") == tf.cache_name("mt-babies-prices-f3") == "mt-babies-prices"
    assert tf.cache_name("st-some-table-f2") == "st-some-table"
    tf.TileCache(tmp_path, "st-x-f0").write(["The a is 1."], ["c"], np.zeros((1, 1, 2), np.float16))
    assert tf.TileCache(tmp_path, "st-x-f1").keys() == {tf.row_key("The a is 1.")}


def test_row_text_does_not_depend_on_other_rows():
    frame = pd.DataFrame({"start": pd.to_datetime(["2009-09-01 00:00", "2010-01-02 13:30"]),
                          "length": pd.to_timedelta(["1D", "2h"]), "x": [1.5, 2.0]}, index=["a", "b"])
    alone, _ = tf.serialize_rows(frame.loc[["a"]])
    together, _ = tf.serialize_rows(frame)
    assert alone[0] == together[0]
    assert "2009-09-01 00:00:00" in alone[0]
