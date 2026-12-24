"""The declared metric contract must actually be computed.

The research plan names a set of diagnostics; a metric that is promised and not
emitted is worse than one never promised, because the analysis is written
assuming it exists. Four were missing: per-class recall, the unreachable-gold
rate, option mass, and normalized RMSE -- the last of which BeyondArena's
regression tables are scored on, so without it those tables cannot be aggregated
on their own metric.
"""

from tabgym.benchmark.aggregate import _classification_metrics, _regression_metrics

CHOICES = ["no", "yes"]


def _cls_row(gold, predicted, p_yes, option_mass=None, choices=None):
    row = {
        "class_choices": list(choices or CHOICES),
        "gold_label": gold,
        "predicted_label": predicted,
        "probabilities_by_label": {"no": 1.0 - p_yes, "yes": p_yes},
    }
    if option_mass is not None:
        row["option_mass"] = option_mass
    return row


def _reg_row(gold, prediction, scale=1.0, parsed=True):
    return {
        "gold": gold, "effective_prediction": prediction,
        "regression_scale": scale, "parsed": parsed,
    }


def test_per_class_recall_is_reported_for_every_class():
    """A macro average hides a class the model never predicts."""

    rows = [_cls_row("yes", "no", 0.4) for _ in range(8)]
    rows += [_cls_row("no", "no", 0.1) for _ in range(8)]
    metrics = _classification_metrics(rows)
    recall = metrics["per_class_recall"]
    assert set(recall) == set(CHOICES)
    assert recall["no"] == 1.0
    assert recall["yes"] == 0.0, "a never-predicted class must be visible"


def test_unreachable_gold_is_counted():
    """No prediction could have been right; the score is invalid, not low."""

    rows = [_cls_row("yes", "yes", 0.9) for _ in range(3)]
    rows.append(_cls_row("maybe", "yes", 0.9))
    metrics = _classification_metrics(rows)
    assert metrics["unreachable_gold_rate"] == 0.25
    # The answerable episodes are still scored; only the impossible one is held out.
    assert metrics["num_queries"] == 3
    assert metrics["scored_queries"] == 3


def test_an_unreachable_gold_does_not_destroy_the_aggregation():
    """It used to raise ValueError, taking the whole run's results with it."""

    rows = [_cls_row("maybe", "yes", 0.9)]
    metrics = _classification_metrics(rows)
    assert metrics["unreachable_gold_rate"] == 1.0
    assert metrics["scored_queries"] == 0


def test_unreachable_gold_is_zero_on_a_clean_table():
    rows = [_cls_row("yes", "yes", 0.9), _cls_row("no", "no", 0.1)]
    assert _classification_metrics(rows)["unreachable_gold_rate"] == 0.0


def test_option_mass_is_reported_when_present():
    """Low mass means the answer was mostly spent outside the offered options."""

    rows = [_cls_row("yes", "yes", 0.9, option_mass=0.5),
            _cls_row("no", "no", 0.1, option_mass=0.7)]
    assert _classification_metrics(rows)["mean_option_mass"] == 0.6


def test_option_mass_is_absent_rather_than_zero_when_unavailable():
    rows = [_cls_row("yes", "yes", 0.9), _cls_row("no", "no", 0.1)]
    assert "mean_option_mass" not in _classification_metrics(rows)


def test_normalized_rmse_exists_for_beyondarena_regression():
    rows = [_reg_row(0.0, 2.0, scale=2.0), _reg_row(0.0, -2.0, scale=2.0)]
    metrics = _regression_metrics(rows)
    assert metrics["normalized_rmse"] == 1.0


def test_normalized_rmse_is_scale_free():
    """Two tables in different units must land on the same number."""

    small = [_reg_row(0.0, 1.0, scale=1.0)] * 4
    large = [_reg_row(0.0, 1000.0, scale=1000.0)] * 4
    assert (
        _regression_metrics(small)["normalized_rmse"]
        == _regression_metrics(large)["normalized_rmse"]
    )


def test_the_promised_classification_metrics_are_all_present():
    rows = [_cls_row("yes", "yes", 0.9, option_mass=0.9),
            _cls_row("no", "no", 0.1, option_mass=0.9)]
    metrics = _classification_metrics(rows)
    for name in (
        "accuracy", "balanced_accuracy", "macro_f1", "log_loss", "roc_auc",
        "pr_auc", "per_class_recall", "unreachable_gold_rate",
        "mean_option_mass", "num_queries",
    ):
        assert name in metrics, f"{name} is promised but not emitted"


def test_the_promised_regression_metrics_are_all_present():
    metrics = _regression_metrics([_reg_row(0.0, 1.0), _reg_row(1.0, 1.5)])
    for name in ("mae", "rmse", "normalized_mae", "normalized_rmse", "r2",
                 "parse_failure_rate", "truncation_rate", "num_queries"):
        assert name in metrics, f"{name} is promised but not emitted"
