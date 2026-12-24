"""STRABLE transform proxy: a raw-scale answer goes onto the target's scale, and only then."""

import json
import math

import pandas as pd

from tabgym.benchmark import transform_proxy as tp

TABLE = "st-financial-management-f1"  # asinh target


def test_a_raw_scale_answer_moves_onto_the_target_scale():
    low, high = tp.ranges()[TABLE]
    value, changed = tp.proxy_prediction(TABLE, 4.7e7)
    assert changed and low <= value <= high and math.isclose(value, math.asinh(4.7e7))


def test_an_answer_in_range_and_a_raw_table_stay():
    assert tp.proxy_prediction(TABLE, 15.0) == (15.0, False)
    assert tp.proxy_prediction("st-terms-cc-plans-f0", 1e9) == (1e9, False)
    assert tp.proxy_prediction("ba-diamonds-s0", 1e9) == (1e9, False)


def test_an_answer_that_the_transform_cannot_bring_into_range_stays():
    # log of a negative number is undefined; the prediction keeps its error.
    table = next(t for t in tp.ranges() if tp.transforms()[tp.family_of(t)] == "log")
    assert tp.proxy_prediction(table, -1e9) == (-1e9, False)


def test_every_transformed_table_has_three_fold_ranges():
    assert len(tp.transforms()) == 61
    assert {tp.family_of(t) for t in tp.ranges()} == set(tp.transforms())
    assert len(tp.ranges()) == 183


def test_table_proxy_counts_the_corrected_rows():
    records = [{"table_id": TABLE, "task_type": "regression", "prediction": p, "gold": 17.0}
               for p in (4.7e7, 16.0)]
    out = tp.table_proxy(records)[TABLE]
    assert out["corrected"] == 1 and out["rows"] == 2 and out["rmse"] < 2.0


def test_apply_proxy_replaces_only_strable_rmse_rows():
    base = {"benchmark": "strable-budget64k", "task_type": "regression", "class_kind": "regression",
            "model": "m", "fold": None, "shot": 4, "seed": None, "source": "tabgym", "dataset_group": "g"}
    frame = pd.DataFrame([
        {**base, "dataset": TABLE, "metric": "rmse", "value": 1e7},
        {**base, "dataset": TABLE, "metric": tp.PROXY_METRIC, "value": 1.5},
        {**base, "dataset": "ba-diamonds-s0", "metric": "rmse", "value": 9.0},
    ])
    out = tp.apply_proxy(frame)
    assert out.loc[0, "value"] == 1.5 and out.loc[2, "value"] == 9.0


def test_the_aggregation_loader_reads_the_sidecar(tmp_path):
    from tabgym.leaderboard.explorer_data import load_tabgym_aggregations

    agg = tmp_path / "aggregation"
    agg.mkdir()
    (agg / "aggregation.json").write_text(json.dumps({
        "config": {"benchmark": "strable-budget64k", "model_label": "m", "support_size": 4},
        "table_metrics": [{"table_id": TABLE, "task_type": "regression", "source_family_id": "st-financial-management",
                           "metrics": {"rmse": 1e7}}]}))
    (agg / tp.SIDECAR_NAME).write_text(json.dumps({"rule": tp.RULE_VERSION,
                                                   "proxy_tables": {TABLE: {"rmse": 1.5, "corrected": 1, "rows": 2}}}))
    frame = load_tabgym_aggregations([agg / "aggregation.json", agg / tp.SIDECAR_NAME])
    values = dict(zip(frame["metric"], frame["value"]))
    assert values == {"rmse": 1e7, tp.PROXY_METRIC: 1.5}
