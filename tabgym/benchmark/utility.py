"""One orientation convention, so a positive difference always means better.

ROC AUC is higher-is-better; log loss and RMSE are lower-is-better. Rather than
carrying a `higher_is_better` flag through every plot, rank and interaction
term, lower-is-better metrics are negated once here, so
`candidate_utility - reference_utility > 0` means improvement for every metric.

Raw metrics stay in the tables (a log loss of -0.61 is not a reportable number).
The utility is for comparisons: paired contrasts, interactions, forest plots and
rank summaries.
"""

from __future__ import annotations

#: Whether each benchmark metric is higher-is-better in its raw form. This is the
#: single place that knowledge lives.
METRIC_IS_HIGHER_BETTER = {
    "roc_auc": True,
    "balanced_accuracy": True,
    "accuracy": True,
    "macro_f1": True,
    # Side-analysis readings of the same argmax rule under a reweighted
    # decision boundary; see tools/f1_threshold_diagnostic.py.
    "macro_f1_prior": True,
    "macro_f1_oracle": True,
    "log_loss": False,
    "root_mean_squared_error": False,
    "normalized_mae": False,
    "normalized_rmse": False,
    "r2": True,
}


def is_higher_better(metric: str) -> bool:
    try:
        return METRIC_IS_HIGHER_BETTER[metric]
    except KeyError:
        raise ValueError(
            f"unknown metric {metric!r}; add its orientation to "
            f"METRIC_IS_HIGHER_BETTER rather than assuming a direction"
        ) from None


def oriented_utility(metric: str, value: float | None) -> float | None:
    """Convert a raw metric to a utility where larger is always better."""

    if value is None:
        return None
    return float(value) if is_higher_better(metric) else -float(value)


def contrast(metric: str, candidate: float | None, reference: float | None) -> float | None:
    """Candidate minus reference, in utility space.

    Positive means the candidate is better, whatever the metric. This is the only
    subtraction the analysis should perform on two metric values.
    """

    left = oriented_utility(metric, candidate)
    right = oriented_utility(metric, reference)
    if left is None or right is None:
        return None
    return left - right


def oriented_difference(metric: str, raw_difference: float | None) -> float | None:
    """Orient an already-computed candidate-minus-reference difference.

    Equivalent to `contrast` on the two values, since `(-c) - (-r) == -(c - r)`.
    For callers such as `compare_prediction_artifacts` that already hold the
    raw difference, so they never write `-x if lower_is_better else x`.
    """

    if raw_difference is None:
        return None
    return float(raw_difference) if is_higher_better(metric) else -float(raw_difference)


def oriented_interval(
    metric: str, interval: list[float] | tuple[float, float] | None
) -> list[float] | None:
    """Orient a confidence interval, reversing its endpoints when negated.

    Negating swaps which endpoint is the lower bound. Returning `[-lo, -hi]`
    unreversed would produce an interval whose bounds are backwards, which most
    plotting code renders without complaint.
    """

    if interval is None:
        return None
    low, high = (float(value) for value in interval)
    if is_higher_better(metric):
        return [low, high]
    return [-high, -low]
