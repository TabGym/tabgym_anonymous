"""The players of the explorer fit over classification and regression tables together."""

import pandas as pd

from tools.export_model_explorer import both_task_types, paired_models, task_pairs


def test_checkpoints_pair_by_table_count_and_the_last_one_takes_the_final_model():
    run, final = next(iter(task_pairs().items()))
    early = final.replace("-256000-tables-", "-16000-tables-").replace("-128000-tables-", "-16000-tables-")
    assert early != final
    regression = {f"{run}-step16000", f"{run}-step64000", "another-regression-run"}
    pairs = paired_models({final, early}, regression)
    assert pairs == {f"{run}-step16000": [early], f"{run}-step64000": [final]}


def test_final_regression_adapter_is_the_last_checkpoint():
    run, final = next(iter(task_pairs().items()))
    pairs = paired_models({final}, {run, f"{run}-step64000"})
    assert pairs == {run: [final]}


def test_only_points_with_both_task_types_stay():
    frame = pd.DataFrame({
        "model": ["a", "a", "a", "b", "c"],
        "shot": [4, 4, 8, 4, 4],
        "class_kind": ["binary", "regression", "binary", "regression", "multiclass"],
    })
    assert both_task_types(frame, {"a": "model-a", "b": "model-b"}) == {("model-a", 4)}
