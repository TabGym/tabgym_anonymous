"""STRABLE is scored on its own 3-fold protocol with its own metrics.

Upstream splits every table with `RepeatedStratifiedKFold(n_splits=3,
n_repeats=1, random_state=1234)` (plain `RepeatedKFold` for regression) and
scores binary by ROC AUC, multiclass by macro OVR ROC AUC and regression by R².
The corpus carries each fold as a train/test partition so support comes from
the fold's train side and queries from its test side.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder

from tabgym.data.strable_corpus import (
    CV_SEED,
    EVAL_METRICS,
    N_FOLDS,
    PROBLEM_OF_TASK,
    fold_positions,
    load_reference,
)


def test_reference_lists_the_published_task_mix():
    tasks = load_reference()
    assert len(tasks) == 108
    counts = tasks.problem_type.value_counts().to_dict()
    assert counts == {"binary": 13, "multiclass": 19, "regression": 76}
    assert set(tasks.columns) >= {"dataset", "target_name", "task", "problem_type", "n_rows",
                                  "n_features", "n_classes", "eligible", "exclusion_reason"}
    ineligible = tasks[~tasks.eligible]
    assert (ineligible.problem_type == "multiclass").all()
    assert (ineligible.n_classes > 10).all()
    assert ineligible.exclusion_reason.str.len().gt(0).all()


def test_task_strings_map_to_problem_types_and_metrics():
    assert PROBLEM_OF_TASK == {"classification": "binary", "m-classification": "multiclass",
                               "regression": "regression"}
    assert EVAL_METRICS == {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"}


def test_fold_positions_reproduce_upstream_splitters():
    rng = np.random.RandomState(0)
    frame = pd.DataFrame({"x": rng.rand(90), "y": rng.choice(["a", "b", "c"], size=90)})
    for fold in range(N_FOLDS):
        train, test = fold_positions(frame, "y", "multiclass", fold)
        cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
        expected = list(cv.split(frame.drop(columns="y"), np.array(frame["y"])))[fold]
        assert np.array_equal(train, expected[0]) and np.array_equal(test, expected[1])
    frame["y"] = rng.rand(90)
    train, test = fold_positions(frame, "y", "regression", 1)
    cv = RepeatedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
    expected = list(cv.split(frame.drop(columns="y"), np.array(frame["y"])))[1]
    assert np.array_equal(train, expected[0]) and np.array_equal(test, expected[1])
    assert set(train) | set(test) == set(range(90)) and not set(train) & set(test)


def test_fold_positions_label_encodes_float_classification_targets():
    """Mirrors upstream's `embed_table`, which LabelEncoders the target before
    `set_split_cv`. Without that step a float half-star target (Yelp-style
    ratings) makes RepeatedStratifiedKFold raise, since sklearn's
    type_of_target calls a raw float array "continuous"."""

    rng = np.random.RandomState(0)
    frame = pd.DataFrame({
        "x": rng.rand(90),
        "y": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], size=90),
    })
    with pytest.raises(ValueError):
        list(RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
             .split(frame.drop(columns="y"), np.array(frame["y"])))

    for fold in range(N_FOLDS):
        train, test = fold_positions(frame, "y", "multiclass", fold)
        cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=1, random_state=CV_SEED)
        encoded = LabelEncoder().fit_transform(frame["y"].to_numpy())
        expected = list(cv.split(frame.drop(columns="y"), encoded))[fold]
        assert np.array_equal(train, expected[0]) and np.array_equal(test, expected[1])
