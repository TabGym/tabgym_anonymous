import pandas as pd
import pytest

from tabgym.benchmark import table_scales
from tabgym.leaderboard.explorer_data import TIDY_COLUMNS


def test_target_scale_prefers_iqr_then_std():
    assert table_scales.target_scale([1, 2, 3, 4, 5]) == (2.0, "iqr")
    scale, kind = table_scales.target_scale([0] * 9 + [10])
    assert kind == "std" and scale == pytest.approx(3.0)
    assert table_scales.target_scale([7, 7, 7]) is None


def _row(model, metric, value, dataset="st-x-f0"):
    return {"benchmark": "strable-budget64k", "task_type": "regression", "class_kind": "regression",
            "model": model, "dataset": dataset, "fold": None, "shot": 4, "seed": None,
            "metric": metric, "value": value, "source": "tabgym", "dataset_group": "st-x"}


def test_rescale_uses_table_rmse_over_table_scale(monkeypatch):
    monkeypatch.setattr(table_scales, "table_scales", lambda: {"st-x-f0": 2.0})
    frame = pd.DataFrame([
        _row("a", "rmse", 3.0), _row("a", "normalized_rmse", 1e10),
        _row("a", "protocol_root_mean_squared_error", 1e10),
        _row("b", "normalized_rmse", 5.0),  # no rmse row: dropped
        _row("c", "normalized_rmse", 0.7, dataset="other"),  # no scale: kept
    ], columns=TIDY_COLUMNS)
    out = table_scales.rescale_normalized_rmse(frame)
    values = {(r.model, r.metric): r.value for r in out.itertuples()}
    assert values[("a", "normalized_rmse")] == 1.5
    assert values[("a", "protocol_root_mean_squared_error")] == 1.5
    assert values[("a", "rmse")] == 3.0
    assert ("b", "normalized_rmse") not in values
    assert values[("c", "normalized_rmse")] == 0.7


def test_shipped_scales_cover_every_regression_task():
    scales = table_scales.table_scales()
    assert len(scales) == 416
    assert all(value > 0 for value in scales.values())
