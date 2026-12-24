"""BeyondArena's three metrics are not interchangeable.

It scores binary by ROC AUC, multiclass by log loss and regression by RMSE.
Reporting accuracy where the benchmark asks for log loss, or ROC AUC where it
asks for RMSE, silently reports a different benchmark -- so the metric travels
with the task and the dispatcher refuses anything it does not recognise.
"""

import pytest

from tabgym.benchmark.task_metrics import (
    TABLE_METRICS,
    table_log_loss,
    table_metric,
    table_normalized_rmse,
    table_r2,
)
from tabgym.benchmark.utility import is_higher_better


def _cls(gold, probs):
    return [{"gold_label": g, "probabilities_by_label": p} for g, p in zip(gold, probs)]


def test_log_loss_rewards_confident_correct_answers():
    confident = table_log_loss(_cls(["a", "b"], [{"a": 0.99, "b": 0.01}, {"a": 0.01, "b": 0.99}]))
    unsure = table_log_loss(_cls(["a", "b"], [{"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}]))
    assert confident < unsure


def test_log_loss_survives_a_class_with_one_row():
    """The case ROC AUC cannot score, and the reason multiclass uses log loss.

    Temporal and grouped splits shift the class mix by design, so single-row
    classes in a test split are ordinary rather than exceptional.
    """

    rows = _cls(["a"] * 5 + ["c"], [{"a": 0.8, "b": 0.1, "c": 0.1}] * 5 + [{"a": 0.1, "b": 0.1, "c": 0.8}])
    assert table_log_loss(rows) is not None


def test_log_loss_renormalizes_over_declared_labels():
    """The scorer's mass sits on the options before renormalization.

    A label missing from the map is absence of evidence, not certainty, so it
    must not be read as probability zero and produce an infinite loss.
    """

    rows = _cls(["a", "b"], [{"a": 0.4}, {"b": 0.4}])
    score = table_log_loss(rows)
    assert score is not None and score < 0.1


def test_log_loss_needs_two_labels():
    assert table_log_loss(_cls(["a"], [{"a": 1.0}])) is None


def test_normalized_rmse_divides_by_the_frozen_scale():
    """Two tables of different units must land on the same number."""

    small = [{"gold": 0.0, "effective_prediction": 1.0, "regression_scale": 1.0}] * 4
    large = [{"gold": 0.0, "effective_prediction": 1000.0, "regression_scale": 1000.0}] * 4
    assert table_normalized_rmse(small) == pytest.approx(table_normalized_rmse(large))


def test_normalized_rmse_scores_unparsed_answers_against_the_fallback():
    """One unparsed query must not null the whole table's score."""

    rows = [
        {"gold": 0.0, "prediction": None, "effective_prediction": 2.0, "regression_scale": 1.0},
        {"gold": 0.0, "prediction": 0.0, "effective_prediction": 0.0, "regression_scale": 1.0},
    ]
    assert table_normalized_rmse(rows) == pytest.approx(2.0 ** 0.5)


def test_degenerate_scale_is_refused():
    rows = [{"gold": 0.0, "effective_prediction": 1.0, "regression_scale": 0.0}]
    assert table_normalized_rmse(rows) is None


def test_dispatcher_covers_every_beyondarena_metric():
    from tabgym.data.beyondarena_corpus import EVAL_METRICS

    assert set(EVAL_METRICS.values()) | {"r2"} <= set(TABLE_METRICS)


def test_dispatcher_refuses_an_unknown_metric():
    with pytest.raises(ValueError, match="unknown evaluation metric"):
        table_metric([], "accuracy")


def _reg(prediction, gold):
    return {"effective_prediction": prediction, "gold": gold, "regression_scale": 1.0}


def test_r2_is_one_for_perfect_predictions_and_zero_for_the_mean():
    rows = [_reg(1.0, 1.0), _reg(2.0, 2.0), _reg(3.0, 3.0)]
    assert table_r2(rows) == pytest.approx(1.0)
    assert table_r2([_reg(2.0, 1.0), _reg(2.0, 2.0), _reg(2.0, 3.0)]) == pytest.approx(0.0)


def test_r2_is_undefined_on_a_constant_gold():
    assert table_r2([_reg(1.0, 5.0), _reg(2.0, 5.0)]) is None
    assert table_r2([]) is None


def test_r2_is_higher_better_and_dispatched():
    assert is_higher_better("r2") is True
    assert table_metric([_reg(1.0, 1.0), _reg(2.0, 2.0)], "r2") == pytest.approx(1.0)
