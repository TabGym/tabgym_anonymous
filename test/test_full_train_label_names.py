"""Full-train cells keep one set of class names for a table whose names were corrected.

The frozen MulTaBench episodes resolve `mt-product-sentiment` with the upstream
names, while the corrected sidecar and the cache use the corrected names. On
2026-12-10 the Causilo full-split cells mixed the two (gold upstream, prediction
corrected). These tests hold the rules of `score_full_train`.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import tabgym.benchmark.episode_baselines as eb
from tabgym.data.label_corrections import CORRECTION_VERSION
from tabgym.data.tables import NormalizedTable
from tabgym.core.targets import TaskType

FAMILY = "mt-product-sentiment"
TABLE = "mt-product-sentiment-f0"


class Largest:
    """Predicts the largest class of its fit labels with probability 1."""

    def fit(self, x, y):
        codes = np.asarray(y)
        self.classes_ = np.unique(codes)
        self.top = int(pd.Series(codes).value_counts().idxmax())
        return self

    def predict_proba(self, x):
        out = np.zeros((len(x), len(self.classes_)))
        out[:, list(self.classes_).index(self.top)] = 1.0
        return out


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(eb, "build_model", lambda *a, **k: Largest())
    monkeypatch.setattr(eb, "fit_and_pin_weights", lambda name, model, x, y, task: model.fit(x, y))
    monkeypatch.setattr(eb, "features_for",
                        lambda name, frame, cols, train, query, **k: (frame.loc[train, cols], frame.loc[query, cols]))
    monkeypatch.setattr(eb, "ensure_model_supports_task", lambda *a: None)
    monkeypatch.setattr(eb, "execution_version", lambda name: "test")


def table(names):
    """Two query rows (gold `Positive` under the given names) and a pool."""

    labels = ["Positive", "Positive", "No Sentiment"]
    if names == "upstream":
        labels = [{"Positive": "No Sentiment", "No Sentiment": "Positive"}[v] for v in labels]
    ids = ["r0", "r1", "r2"]
    return NormalizedTable(
        table_id=TABLE, source_family_id=FAMILY, task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"x": [0.0, 1.0, 2.0]}, index=ids),
        target=pd.Series(labels, index=ids), row_ids=tuple(ids), target_name="target")


def sidecar():
    """The corrected train split: "No Sentiment" is the largest class."""

    ids = [f"f{i}" for i in range(5)]
    target = pd.Series(["No Sentiment"] * 3 + ["Positive"] * 2, index=ids)
    return pd.DataFrame({"x": np.arange(5.0)}, index=ids), target


def episodes():
    return [SimpleNamespace(episode_id=f"e{i}", table_id=TABLE, query_row_id=f"r{i}",
                            task_type=TaskType.CLASSIFICATION, feature_ids=("x",), support_row_ids=("r2",),
                            regression_scale=None) for i in range(2)]


def score(names, cache, upstream, marker=CORRECTION_VERSION):
    return eb.score_full_train(
        episodes(), {TABLE: table(names)}, {TABLE: (["r2"], ["r0", "r1"])}, model_name="m", max_rows=10,
        cache=cache, cache_out=None, shard=None, sidecar_loader=lambda t: sidecar(),
        preprocessing="full-train-split-v1", upstream_tables=frozenset(upstream),
        corpus_label_names=marker)


def test_upstream_episodes_get_upstream_predictions(fake_model):
    cache = {}
    rows = score("upstream", cache, {TABLE})
    # The fit predicts corrected "No Sentiment"; the gold under upstream names is "Positive" for
    # that class, and the prediction must use the same names as the gold.
    assert [r["gold"] for r in rows] == ["No Sentiment", "No Sentiment"]
    assert [r["prediction"] for r in rows] == ["Positive", "Positive"]
    assert all(entry["prediction"] == "No Sentiment" for entry in cache.values())
    assert all(entry["label_names"] == CORRECTION_VERSION for entry in cache.values())


def test_corrected_episodes_reuse_marked_cache(fake_model):
    cache = {}
    score("upstream", cache, {TABLE})
    rows = score("corrected", cache, set())
    assert [r["prediction"] for r in rows] == ["No Sentiment", "No Sentiment"]
    assert [r["correct"] for r in rows] == [False, False]


def test_unmarked_cache_entry_is_fitted_again(fake_model):
    stale = {"prediction": "Positive", "probabilities": {"Positive": 1.0}, "support_classes": ["Positive"],
             "table_id": TABLE, "execution_version": "test"}
    cache = {(TABLE, "r0"): dict(stale, query_row_id="r0"), (TABLE, "r1"): dict(stale, query_row_id="r1")}
    rows = score("corrected", cache, set())
    assert [r["prediction"] for r in rows] == ["No Sentiment", "No Sentiment"]


def test_corpus_without_marker_is_an_error(fake_model):
    rows = score("corrected", {}, set(), marker=None)
    assert all("do not declare the class names" in r["error"] for r in rows)
