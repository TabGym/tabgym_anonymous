"""Text columns reach the fitted baselines as e5 embeddings, as in do_benchmark.py."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabgym.benchmark import episode_baselines as eb


def _table(n=200):
    rng = np.random.RandomState(0)
    words = ["red", "green", "blue", "tall", "short", "wide", "old", "new"]
    return pd.DataFrame({
        "review": [" ".join(rng.choice(words, size=6)) + f" item {i}" for i in range(n)],
        "colour": rng.choice(["red", "green", "blue"], size=n),
        "price": rng.rand(n) * 100,
        "code": [str(1000 + i) for i in range(n)],
        "when": pd.date_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
    }, index=[f"r{i}" for i in range(n)])


def test_text_rule_is_the_old_paths_minus_numbers_and_dates():
    frame = _table()
    assert eb.is_text_column(frame["review"])
    assert not eb.is_text_column(frame["colour"])     # 3 levels: categorical
    assert not eb.is_text_column(frame["price"])      # numeric dtype
    assert not eb.is_text_column(frame["code"])       # distinct but numbers
    assert not eb.is_text_column(frame["when"])       # distinct but dates
    assert eb.text_columns_of(frame, list(frame.columns)) == [0]
    few = frame.head(20)
    # 20 distinct of 20 is a ratio of 1.0: text by the ratio rule, as in feat_types.
    assert eb.is_text_column(few["review"])


def test_embedding_replaces_the_text_column_with_pca_features(monkeypatch):
    frame = _table()

    class Fake:
        def embed(self, texts):
            rng = np.random.RandomState(abs(hash(tuple(texts))) % (2 ** 31))
            return rng.rand(len(texts), eb.TEXT_EMBEDDING_DIM).astype(np.float32)

    monkeypatch.setattr(eb, "TEXT_EMBEDDER", Fake())
    ids = list(frame.columns)
    support, query = eb._select_rows(frame, ids, [f"r{i}" for i in range(40)], ["r100", "r101"])
    query.loc["r101", "f0"] = None
    out_s, out_q = eb.embed_text_columns(support, query, [0], ids)
    assert "f0" not in out_s.columns and "f0" not in out_q.columns
    e5 = [c for c in out_s.columns if c.startswith("f0_e5_")]
    assert len(e5) == eb.TEXT_PCA_COMPONENTS and list(out_q.columns) == list(out_s.columns)
    assert out_q.loc[["r100", "r101"], e5].notna().all().all()
    assert out_s["f1"].tolist() == support["f1"].tolist()
    # k=4: as many components as fit rows, never more.
    tiny_s, tiny_q = eb.embed_text_columns(support.head(4), query, [0], ids)
    assert len([c for c in tiny_s.columns if c.startswith("f0_e5_")]) == 4
    # Upstream's input format: the column name in the passage, a missing cell "nan".
    assert eb.text_passages("review", query["f0"]) == ["passage: review: " + frame.loc["r100", "review"],
                                                        "passage: review: nan"]


def test_gbdt_and_tabpfn_inputs_carry_the_embeddings(monkeypatch):
    frame = _table()

    class Fake:
        def embed(self, texts):
            return np.tile(np.linspace(0, 1, eb.TEXT_EMBEDDING_DIM, dtype=np.float32), (len(texts), 1)) \
                + np.arange(len(texts), dtype=np.float32)[:, None]

    monkeypatch.setattr(eb, "TEXT_EMBEDDER", Fake())
    ids = list(frame.columns)
    for model in ("xgb", "cat", "tabpfnv3p5", "tabfm"):
        support, query = eb.features_for(model, frame, ids, [f"r{i}" for i in range(8)], "r150")
        assert any(c.startswith("f0_e5_") for c in support.columns), model
        assert "f0" not in support.columns
    support, _ = eb.features_for("ctx", frame, ids, [f"r{i}" for i in range(8)], "r150")
    assert "f0" in support.columns and not any(c.startswith("f0_e5_") for c in support.columns)
    support, _ = eb.features_for("xgb", frame, ids, [f"r{i}" for i in range(8)], "r150")
    assert str(support["f1"].dtype) == "category"
