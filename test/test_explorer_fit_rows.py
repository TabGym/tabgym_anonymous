"""The trimmed frames of the explorer export keep what the fits and the cell rules read."""

import pandas as pd

from tools.export_model_explorer import FIT_METRICS, board_rows, fit_rows
from tabgym.benchmark.protocols import AGGREGATE


def _frame():
    rows = []
    for benchmark, model, shot, task, metrics in (
        ("beyondarena", "a", 4, "classification", ("roc_auc", "accuracy", "macro_f1")),
        ("beyondarena-budget64k", "a", 4, "classification", ("log_loss", "num_queries")),
        ("strable", "b", 8, "regression", ("normalized_rmse", "r2", "rmse")),
        # A cell with no metric that the export reads keeps its rows.
        ("multabench", "c", 4, "classification", ("accuracy", "num_queries")),
        ("multabench-image", "c", 4, None, ("accuracy",)),
        (f"{AGGREGATE}-budget64k", "a", 4, "classification", ("roc_auc",)),
        ("strable-budget64k-wide-full-k", "a", 4, "classification", ("roc_auc",)),
        ("beyondarena-wide-full-k", "a", 4, "classification", ("roc_auc",)),
    ):
        rows += [{"benchmark": benchmark, "model": model, "shot": shot, "task_type": task, "metric": metric,
                  "value": 0.5} for metric in metrics]
    return pd.DataFrame(rows)


def test_fit_rows_keep_the_read_metrics_and_every_cell():
    frame = _frame()
    kept = fit_rows(frame)
    cells = ["benchmark", "model", "shot", "task_type"]
    as_set = lambda rows: set(map(tuple, rows[cells].astype(object).where(rows[cells].notna(), None).to_numpy()))
    assert as_set(kept) == as_set(frame)
    read = frame[frame["metric"].isin(FIT_METRICS)]
    assert kept[kept["metric"].isin(FIT_METRICS)].equals(read)
    # Only the cells with no read metric keep other metrics.
    assert set(kept.loc[~kept["metric"].isin(FIT_METRICS), "benchmark"]) == {"multabench", "multabench-image"}
    assert list(kept.index) == sorted(kept.index)


def test_board_rows_hold_the_label_its_arms_and_the_wide_rows_of_the_pooled_label():
    frame = _frame()
    assert set(board_rows(frame, "beyondarena")["benchmark"]) == {
        "beyondarena", "beyondarena-budget64k", "beyondarena-wide-full-k"}
    assert set(board_rows(frame, "multabench")["benchmark"]) == {"multabench", "multabench-image"}
    assert set(board_rows(frame, AGGREGATE)["benchmark"]) == {
        f"{AGGREGATE}-budget64k", "strable-budget64k-wide-full-k", "beyondarena-wide-full-k"}
    assert board_rows(frame, "strable").index.is_monotonic_increasing
