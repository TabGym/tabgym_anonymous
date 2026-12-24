"""pool_suites pools a (model, shot) cell per task type."""

import pandas as pd

from tabgym.leaderboard.aggregate_suites import pool_suites

METRIC = {"binary": "roc_auc", "regression": "normalized_rmse"}


def rows(model, suite, shot, task):
    kind = "binary" if task == "classification" else "regression"
    return {"model": model, "benchmark": suite, "shot": shot, "task_type": task, "class_kind": kind,
            "metric": METRIC[kind], "value": 0.5, "dataset": f"{suite}-d", "dataset_group": f"{suite}-d"}


def pooled(frame):
    out = pool_suites(pd.DataFrame(frame))
    return out[out["benchmark"].eq("aggregate")]


def test_regression_cells_do_not_complete_a_classification_cell():
    frame = [rows("m", "strable", 16, "classification"),
             rows("m", "beyondarena", 16, "regression"),
             rows("m", "multabench", 16, "regression"),
             rows("m", "strable", 16, "regression")]
    out = pooled(frame)
    assert set(out["task_type"]) == {"regression"}
    assert len(out) == 3


def test_complete_classification_cell_is_pooled():
    frame = [rows("m", suite, 4, "classification") for suite in ("beyondarena", "strable", "multabench")]
    assert len(pooled(frame)) == 3
