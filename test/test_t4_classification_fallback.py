"""The classification target fallback of the T4 scan retries ineligible tables on
the scorer's next-ranked column that is an eligible class target, and only when
enabled."""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.t4 import select_corpus as sc


class _RankedSelector:
    """Stands in for the xgboost scorer with a fixed column ranking."""

    def __init__(self, ranking):
        self.ranking = list(ranking)

    def score_columns(self, frame):
        return pd.Series({c: float(len(self.ranking) - i) for i, c in enumerate(self.ranking)})

    def __call__(self, frame):
        return self.ranking[0], []


@pytest.fixture
def frame():
    rng = np.random.RandomState(0)
    rows = 200
    return pd.DataFrame({
        "row_id": np.arange(rows),                               # identifier-like
        "city": rng.choice([f"c{i}" for i in range(40)], rows),  # too many classes
        "price": np.round(rng.normal(size=rows) * 10),           # numeric, ~60 distinct values
        "rare": ["x"] * 199 + ["y"],                              # a class too small
        "churned": rng.choice(["yes", "no"], rows),               # an eligible class target
    })


def _scan(monkeypatch, tmp_path, frame, ranking, classification=True, regression=False):
    path = tmp_path / "t.parquet"
    frame.to_parquet(path)
    monkeypatch.setattr(sc, "_SELECTOR", _RankedSelector(ranking))
    for env, enabled in ((sc.CLASSIFICATION_TARGET_FALLBACK_ENV, classification),
                         (sc.REGRESSION_TARGET_FALLBACK_ENV, regression)):
        if enabled:
            monkeypatch.setenv(env, "1")
        else:
            monkeypatch.delenv(env, raising=False)
    return sc.inspect(str(path))


def test_disabled_scan_rejects_as_before(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["city", "churned"], classification=False)
    assert record["reason"] == "too_many_classes"


def test_fallback_takes_the_next_ranked_class_target(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["city", "row_id", "price", "rare", "churned"])
    assert record["reason"] is None
    assert record["task_type"] == "classification"
    assert record["target"] == "churned"
    assert record["n_classes"] == 2
    assert record["bin_edges"] is None
    assert record["task_origin"] == sc.FALLBACK_CLASS_TARGET_ORIGIN
    assert record["target_rank"] == 4
    assert record["primary_target"] == "city"
    assert record["primary_rejection"] == "too_many_classes"
    assert record["column_sketches"]


def test_fallback_after_an_identifier(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["row_id", "churned", "city"])
    assert record["target"] == "churned" and record["primary_rejection"] == "identifier_like_target"


def test_fallback_without_a_class_column_still_rejects(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame.drop(columns=["churned"]), ["city", "row_id", "price", "rare"])
    assert record["reason"] == "too_many_classes"


def test_scorer_first_class_target_is_native(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["churned", "city"])
    assert record["target"] == "churned" and "task_origin" not in record


def test_scorer_first_regression_target_is_not_replaced(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["price", "churned"])
    assert record["task_type"] == "regression" and record["target"] == "price"


def test_both_fallbacks_take_the_higher_ranked_column(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["city", "price", "churned"], regression=True)
    assert record["target"] == "price" and record["task_origin"] == sc.FALLBACK_TARGET_ORIGIN
    record = _scan(monkeypatch, tmp_path, frame, ["city", "churned", "price"], regression=True)
    assert record["target"] == "churned" and record["task_origin"] == sc.FALLBACK_CLASS_TARGET_ORIGIN
