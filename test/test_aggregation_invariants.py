"""One dataset, one vote — however many splits it contributes.

BeyondArena gives small datasets the most splits: 19 for a 195-row table against
1 for a 33k one. Averaging over tables would hand datasets under 1k rows most of
the mean, so the headline number would be reporting dataset size rather than
model quality. Averaging within a dataset first removes that.

The same correlation governs the interval. Nineteen splits of one dataset are
nineteen correlated views, not nineteen independent draws, so resampling tables
would report a confidence interval far too narrow — which matters most for the
paired contrasts that decide whether one run actually beat another.
"""

from tabgym.benchmark.aggregate import _summarize_tables


def _row(family, value, metric="roc_auc"):
    return {"source_family_id": family, "metrics": {metric: value}}


def test_duplicating_a_tables_rows_does_not_move_the_mean():
    """The invariant that makes the headline robust to split counts."""

    base = [_row("ds-a", 0.9), _row("ds-b", 0.5)]
    duplicated = base + [_row("ds-a", 0.9)] * 10
    assert _summarize_tables(base, "roc_auc")["mean"] == (
        _summarize_tables(duplicated, "roc_auc")["mean"]
    )


def test_a_dataset_with_many_splits_does_not_outvote_one_with_few():
    """Nineteen splits of one dataset are one dataset's worth of evidence."""

    lopsided = [_row("small", 1.0) for _ in range(19)] + [_row("large", 0.0)]
    summary = _summarize_tables(lopsided, "roc_auc")
    assert summary["mean"] == 0.5, "split count leaked into the weighting"
    assert summary["dataset_count"] == 2
    assert summary["table_count"] == 20


def test_within_dataset_splits_are_averaged_not_dropped():
    summary = _summarize_tables(
        [_row("ds", 0.4), _row("ds", 0.6), _row("other", 1.0)], "roc_auc"
    )
    # ds averages to 0.5, then the two datasets average to 0.75.
    assert summary["mean"] == 0.75


def test_undefined_metrics_are_excluded_rather_than_counted_as_zero():
    """A table with no defined metric must not drag the mean toward zero."""

    summary = _summarize_tables([_row("a", 0.8), _row("b", None)], "roc_auc")
    assert summary["mean"] == 0.8
    assert summary["dataset_count"] == 1
    assert summary["finite_table_count"] == 1


def test_non_finite_metrics_are_excluded():
    summary = _summarize_tables(
        [_row("a", 0.8), _row("b", float("nan")), _row("c", float("inf"))], "roc_auc"
    )
    assert summary["mean"] == 0.8
    assert summary["dataset_count"] == 1


def test_the_bootstrap_resamples_datasets_not_tables():
    """Correlated splits must not narrow the interval.

    Nineteen identical splits of one dataset carry no more information than one,
    so adding them must not shrink the reported uncertainty.
    """

    few = [_row("a", 0.9), _row("b", 0.5), _row("c", 0.7)]
    many = few + [_row("a", 0.9)] * 18 + [_row("b", 0.5)] * 18
    narrow = _summarize_tables(few, "roc_auc", bootstrap_replicates=200, bootstrap_seed=1)
    padded = _summarize_tables(many, "roc_auc", bootstrap_replicates=200, bootstrap_seed=1)
    assert narrow["ci_95"] == padded["ci_95"], "duplicated splits narrowed the interval"


def test_an_empty_selection_reports_no_mean_rather_than_zero():
    summary = _summarize_tables([], "roc_auc")
    assert summary["mean"] is None
    assert summary["ci_95"] is None
