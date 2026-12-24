"""MulTaBench's text half, on the benchmark's own split and metrics.

Upstream subsamples a dataset to 10,000 training rows plus a test side of
min(10 %, 2,000) rows with `do_split(seed=42+fold)`, then splits with the same
function. The identical `do_split` lives in tabgym, so a fold is reproduced
from our own code. Metrics are ROC AUC (binary and macro OVR multiclass) and R².
"""

import numpy as np
import pandas as pd

from tabgym.data.multabench_corpus import (
    EVAL_METRICS,
    MAX_TEST_SIZE,
    N_FOLDS,
    TEST_RATIO,
    TEXT_SLUGS,
    TRAIN_EXAMPLES,
    fold_positions,
    load_reference,
)


def test_text_slugs_are_the_twenty_core_text_datasets():
    assert len(TEXT_SLUGS) == 20
    assert all(slug.startswith("multabench-") for slug in TEXT_SLUGS)
    assert "multabench-spotify-genres" in TEXT_SLUGS


def test_reference_excludes_the_two_highly_multiclass_datasets():
    tasks = load_reference()
    assert len(tasks) == 20
    ineligible = tasks[~tasks.eligible]
    assert set(ineligible.slug) == {"multabench-spotify-genres", "multabench-wine-review"}
    assert (ineligible.num_classes > 10).all()
    assert set(tasks.problem_type) == {"binary", "multiclass", "regression"}
    assert tasks.dataset_id.str.match(r"^(BIN|MUL|REG)_TEXT_").all()


def test_metrics():
    assert EVAL_METRICS == {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"}
    assert (N_FOLDS, TRAIN_EXAMPLES, TEST_RATIO, MAX_TEST_SIZE) == (5, 10_000, 0.1, 2000)


def test_fold_positions_follow_upstream_sizes_and_are_disjoint():
    # do_split's binary path (_split_for_binary_classification) reserves one
    # row per class (2, for a binary target) straight into the test side
    # before the stratified split runs, so those 2 rows never reach train.
    # For the 30,000-row frame, fold_positions makes two do_split calls: the
    # first subsamples to TRAIN_EXAMPLES + MAX_TEST_SIZE rows and loses 2 of
    # them to its own reserve, and the second recomputes its test_size from
    # that already-reduced pool, so the shortfall lands on train (9998 =
    # TRAIN_EXAMPLES - 2) while test still comes out at MAX_TEST_SIZE. For
    # the 5,000-row frame there is only one do_split call, so the same 2-row
    # reserve lands on test instead (502 = int(5000 * TEST_RATIO) + 2) and
    # train is whatever remains.
    rng = np.random.RandomState(1)
    n = 30_000
    frame = pd.DataFrame({"x": rng.rand(n), "y": rng.choice(["a", "b"], size=n)})
    train, test = fold_positions(frame, "y", True, fold=0)
    assert len(train) == TRAIN_EXAMPLES - 2
    assert len(test) == MAX_TEST_SIZE
    assert not set(train) & set(test)
    other_train, other_test = fold_positions(frame, "y", True, fold=1)
    assert set(other_test) != set(test)
    small = frame.iloc[:5000].copy()
    train, test = fold_positions(small, "y", True, fold=0)
    assert len(test) == int(5000 * TEST_RATIO) + 2 and len(train) == 5000 - len(test)


def test_every_text_slug_pins_a_kaggle_version():
    """The corpus is attributable to a version of each Kaggle dataset.

    The owner can upload a new version of a slug at any time, so an unpinned
    download would silently rebuild the corpus from different tables.
    """

    from tabgym.data.multabench_corpus import KAGGLE_VERSIONS, TEXT_SLUGS

    assert set(KAGGLE_VERSIONS) == set(TEXT_SLUGS)
    for slug, version in KAGGLE_VERSIONS.items():
        assert isinstance(version, int) and version >= 1, slug


def test_the_vendored_task_list_records_the_pinned_versions():
    import pandas as pd

    from tabgym.data.multabench_corpus import KAGGLE_VERSIONS, TASKS_CSV

    tasks = pd.read_csv(TASKS_CSV)
    assert dict(zip(tasks["slug"], tasks["kaggle_version"].astype(int))) == KAGGLE_VERSIONS


def test_download_refuses_an_unpinned_slug():
    import pytest

    from tabgym.data.multabench_corpus import _download

    with pytest.raises(ValueError, match="no pinned Kaggle version"):
        _download("multabench-not-a-slug")


def test_quantile_edges_give_balanced_bins_from_train_values():
    import numpy as np
    import pandas as pd

    from tabgym.data.multabench_corpus import apply_bins, bin_labels, quantile_edges

    values = pd.Series(np.arange(1, 101, dtype=float))
    edges = quantile_edges(values, 4)
    assert len(edges) == 3
    binned = apply_bins(values, edges)
    assert binned.value_counts().tolist() == [25, 25, 25, 25]
    labels = bin_labels(edges)
    assert labels[0].startswith("<= ") and labels[-1].startswith("> ")
    # A value above the train maximum goes in the top bin.
    assert apply_bins(pd.Series([1e9]), edges).iloc[0] == labels[-1]


def test_tied_quantiles_merge_and_never_leave_an_empty_top_bin():
    import pandas as pd

    from tabgym.data.multabench_corpus import apply_bins, quantile_edges

    values = pd.Series([0.01] * 60 + [0.02] * 30 + [5.0] * 10)
    edges = quantile_edges(values, 4)
    assert edges == [0.01, 0.02]
    assert apply_bins(values, edges).nunique() == 3


def test_bin_labels_add_digits_until_the_edges_differ():
    from tabgym.data.multabench_corpus import bin_labels

    labels = bin_labels([123456.0, 123457.0])
    assert labels == ["<= 123456", "(123456, 123457]", "> 123457"]


def test_full_multabench_label_splits_native_and_binned_tables():
    from tabgym.leaderboard.explorer_data import resolve_full_multabench

    assert resolve_full_multabench("multabench-full-budget64k", "mt-us-accidents-f2") == "multabench-budget64k"
    assert resolve_full_multabench("multabench-full-budget64k", "mt-book-price-q4-f0") == "multabench-binned-budget64k"
    assert resolve_full_multabench("multabench-full", "mt-book-price-q4-f0") == "multabench-binned"
    assert resolve_full_multabench("multabench-budget64k", "mt-book-price-f0") == "multabench-budget64k"


def test_pooled_label_joins_native_classification_and_binned_rows():
    from tabgym.leaderboard.aggregate_suites import pool_multabench_binned

    def row(benchmark, task_type, model, shot, dataset):
        return {"benchmark": benchmark, "task_type": task_type, "model": model, "shot": shot,
                "dataset": dataset, "metric": "roc_auc", "value": 0.7}

    frame = pd.DataFrame([
        row("multabench-budget64k", "classification", "a", 4, "mt-us-accidents-f0"),
        row("multabench-budget64k", "regression", "a", 4, "mt-book-price-f0"),
        row("multabench-binned-budget64k", "classification", "a", 4, "mt-book-price-q4-f0"),
        # Model b has no binned cell, so it stays out of the pooled label.
        row("multabench-budget64k", "classification", "b", 4, "mt-us-accidents-f0"),
    ])
    pooled = pool_multabench_binned(frame)
    rows = pooled[pooled["benchmark"].eq("multabench-cls-binned-budget64k")]
    assert sorted(rows["dataset"]) == ["mt-book-price-q4-f0", "mt-us-accidents-f0"]
    assert set(rows["model"]) == {"a"}
    assert len(pooled) == len(frame) + 2
