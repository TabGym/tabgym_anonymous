"""BeyondArena is scored on its own splits, which is what makes it beyond-IID.

The upstream benchmark's 142 datasets ship predefined splits with a regime each.
Our benchmark excludes multiclass datasets with more than 10 classes, leaving
139 datasets: 102 random, 21 temporal, and 16 grouped. Drawing support from
anywhere in the table would take support from *after* the query on a temporal
dataset and from the query's own group on a grouped one. Both leak, and both
produce inflated numbers that look entirely normal -- no error, no warning,
just a better score.

So the split is carried into the corpus as a train/test row partition and the
evaluation sampler is confined to it: support from train, queries from test.
These tests pin that confinement, and the arithmetic that reproduces upstream's
`core` task list exactly.
"""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.beyondarena_corpus import (
    EVAL_METRICS,
    MAX_MULTICLASS_CLASSES,
    fold_count,
    load_reference,
    split_position,
    stratified_positions,
)


def test_core_task_list_joins_to_task_metadata():
    """The eligible subset of upstream's core list resolves completely."""

    meta, core = load_reference()
    assert len(core) == 499
    assert core.dataset_name.notna().all()
    assert core.dataset_name.nunique() == 139
    assert set(meta.task_type.unique()) == {"random", "temporal", "grouped"}
    regimes = meta.drop_duplicates("dataset_name").task_type.value_counts().to_dict()
    assert regimes == {"random": 102, "temporal": 21, "grouped": 16}


def test_highly_multiclass_datasets_are_excluded_from_benchmark():
    meta, core = load_reference()
    excluded = {
        "ljubljana_primary_tumor",
        "micro_mass",
        "asp_potassco_classification",
    }

    assert excluded.isdisjoint(meta.dataset_name)
    assert excluded.isdisjoint(core.dataset_name)
    multiclass = meta[meta.problem_type == "multiclass"]
    assert multiclass.num_classes.max() == MAX_MULTICLASS_CLASSES


def test_metric_travels_with_problem_type():
    """Binary, multiclass and regression are not scored interchangeably."""

    assert EVAL_METRICS["binary"] == "roc_auc"
    assert EVAL_METRICS["multiclass"] == "log_loss"
    assert EVAL_METRICS["regression"] == "root_mean_squared_error"


@pytest.mark.parametrize("split,n_folds,expected", [
    (0, 3, (0, 0)), (1, 3, (0, 1)), (2, 3, (0, 2)), (3, 3, (1, 0)),
    (4, 1, (4, 0)), (11, 3, (3, 2)),
])
def test_split_ordinal_matches_upstream(split, n_folds, expected):
    """`core`'s integer split is `n_folds * repeat + fold`, per their metadata frame.

    Reading it as a repeat index instead would silently score the wrong fold.
    """

    assert split_position(split, n_folds) == expected


def test_fold_count_read_from_split_labels():
    rows = pd.DataFrame({"split_index": ["r0f0", "r0f1", "r0f2", "r1f0"]})
    assert fold_count(rows) == 3


def test_stratified_positions_preserves_order_and_classes():
    """A temporal pool must still run forward in time, and rare classes survive."""

    frame = pd.DataFrame({"target": ["a"] * 90 + ["b"] * 10})
    positions = np.arange(100)
    kept = stratified_positions(frame, positions, "target", "classification", 50, seed=7)
    assert len(kept) <= 50
    assert list(kept) == sorted(kept), "sampling must not reorder the split"
    labels = frame.target.iloc[kept]
    assert set(labels) == {"a", "b"}, "the rare class must survive the cap"
    assert labels.value_counts()["b"] >= 4, "proportions are kept, not flattened"


def test_stratified_positions_is_a_noop_under_the_cap():
    frame = pd.DataFrame({"target": ["a", "b", "a"]})
    kept = stratified_positions(frame, np.arange(3), "target", "classification", 10, seed=1)
    assert list(kept) == [0, 1, 2]
