"""The regression target fallback of the T4 scan retries ineligible tables on the
scorer's next-ranked numeric column, and only when enabled."""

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
        "row_id": np.arange(rows),                          # identifier-like
        "city": rng.choice([f"c{i}" for i in range(40)], rows),  # too many classes
        "price": np.round(rng.normal(size=rows) * 10),       # a real regression target, ~60 distinct values
        "flag": rng.choice(["a", "b"], rows),
    })


def _scan(monkeypatch, tmp_path, frame, ranking, enabled):
    path = tmp_path / "t.parquet"
    frame.to_parquet(path)
    monkeypatch.setattr(sc, "_SELECTOR", _RankedSelector(ranking))
    if enabled:
        monkeypatch.setenv(sc.REGRESSION_TARGET_FALLBACK_ENV, "1")
    else:
        monkeypatch.delenv(sc.REGRESSION_TARGET_FALLBACK_ENV, raising=False)
    return sc.inspect(str(path))


def test_disabled_scan_rejects_as_before(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["row_id", "city", "price", "flag"], enabled=False)
    assert record["reason"] == "identifier_like_target"


def test_fallback_takes_the_next_ranked_numeric_target(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["row_id", "city", "price", "flag"], enabled=True)
    assert record["reason"] is None
    assert record["task_type"] == "regression"
    assert record["target"] == "price"
    assert record["task_origin"] == sc.FALLBACK_TARGET_ORIGIN
    assert record["target_rank"] == 2
    assert record["primary_target"] == "row_id"
    assert record["primary_rejection"] == "identifier_like_target"
    assert record["bin_edges"] and len(record["bin_edges"]) == sc.BIN_COUNT - 1
    assert record["column_sketches"]


def test_fallback_skips_identifiers_and_categoricals(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["city", "row_id", "flag", "price"], enabled=True)
    assert record["target"] == "price" and record["primary_rejection"] == "too_many_classes"


def test_fallback_without_a_numeric_column_still_rejects(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame.drop(columns=["price"]), ["city", "row_id", "flag"], enabled=True)
    assert record["reason"] == "too_many_classes"


def test_scorer_first_regression_target_is_native(monkeypatch, tmp_path, frame):
    record = _scan(monkeypatch, tmp_path, frame, ["price", "row_id", "city", "flag"], enabled=True)
    assert record["target"] == "price" and "task_origin" not in record
