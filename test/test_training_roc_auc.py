"""Training must log the metric the benchmarks are reported on.

Every evaluation suite reports ROC AUC -- it is the objective for 70 of
BeyondArena's 142 tasks and the headline column for TabArena and LLMTabBench --
but the training evaluator logged only accuracy, balanced accuracy and log loss.
A run therefore optimised for and selected checkpoints on one quantity while
being reported on another.

AUC is pooled within a table and averaged across tables, never pooled across
them: the answer symbols are permuted per episode, so probabilities only become
comparable once mapped back to labels, and a query row from a different table is
a different problem.
"""

import numpy as np
import pytest

from tabgym.benchmark.task_metrics import aggregate_prediction_rows, table_roc_auc


def _row(table, gold, p_positive, label_a="no", label_b="yes"):
    return {
        "table_id": table, "task_type": "classification",
        "gold_label": gold, "predicted_label": label_b if p_positive > 0.5 else label_a,
        "gold": "A", "prediction": "A",
        "probabilities_by_label": {label_a: 1 - p_positive, label_b: p_positive},
        # Symbol-keyed view, which the aggregate also reads. Permuted per episode
        # in real data, which is exactly why AUC must use the label view.
        "probabilities": {"A": 1 - p_positive, "B": p_positive},
        "support_label_metadata_available": False,
    }


def test_a_perfect_ranking_scores_one():
    rows = [_row("t", "yes", 0.9), _row("t", "yes", 0.8),
            _row("t", "no", 0.2), _row("t", "no", 0.1)]
    assert table_roc_auc(rows) == pytest.approx(1.0)


def test_an_inverted_ranking_scores_zero():
    # Not flipped to 0.5 or 1.0: a backwards ranking is a real outcome and must
    # be visible, not silently corrected.
    rows = [_row("t", "yes", 0.1), _row("t", "no", 0.9)]
    assert table_roc_auc(rows) == pytest.approx(0.0)


def test_a_single_gold_class_has_no_auc():
    rows = [_row("t", "yes", 0.9), _row("t", "yes", 0.4)]
    assert table_roc_auc(rows) is None


def test_missing_probabilities_yield_none():
    rows = [_row("t", "yes", 0.9), {"table_id": "t", "gold_label": "no"}]
    assert table_roc_auc(rows) is None


def test_multiclass_uses_macro_one_vs_rest():
    rows = []
    for gold, probs in (("a", {"a": .7, "b": .2, "c": .1}),
                        ("b", {"a": .2, "b": .7, "c": .1}),
                        ("c", {"a": .1, "b": .2, "c": .7})):
        rows.append({"table_id": "t", "task_type": "classification", "gold_label": gold,
                     "predicted_label": gold, "gold": "A", "prediction": "A",
                     "probabilities_by_label": probs,
                     "probabilities": {"A": probs["a"], "B": probs["b"], "C": probs["c"]},
                     "support_label_metadata_available": False})
    assert table_roc_auc(rows) == pytest.approx(1.0)


def test_the_aggregate_reports_auc_averaged_over_tables():
    # One perfect table and one inverted one average to 0.5. Pooling their rows
    # instead would give a different, meaningless number.
    rows = [_row("good", "yes", 0.9), _row("good", "no", 0.1),
            _row("bad", "yes", 0.1), _row("bad", "no", 0.9)]
    metrics = aggregate_prediction_rows(rows, metric_prefix="evaluation")
    assert metrics["evaluation/classification_roc_auc"] == pytest.approx(0.5)
    assert metrics["evaluation/classification_roc_auc_tables"] == 2


def test_balanced_checkpoint_score_gives_classification_and_regression_equal_weight():
    rows = [_row("cls", "yes", 0.9), _row("cls", "no", 0.1)]
    rows += [
        {
            "table_id": "reg", "task_type": "regression", "gold": 0.0,
            "effective_prediction": prediction, "regression_scale": 2.0,
            "parsed": True,
        }
        for prediction in (2.0, -2.0)
    ]
    metrics = aggregate_prediction_rows(rows, metric_prefix="evaluation")
    assert metrics["evaluation/classification_roc_auc"] == pytest.approx(1.0)
    assert metrics["evaluation/regression_normalized_rmse"] == pytest.approx(1.0)
    assert metrics["evaluation/regression_skill"] == pytest.approx(0.5)
    assert metrics["evaluation/task_balanced_score"] == pytest.approx(0.75)


def test_tables_without_a_defined_auc_are_excluded_not_counted_as_chance():
    rows = [_row("good", "yes", 0.9), _row("good", "no", 0.1),
            _row("single", "yes", 0.6), _row("single", "yes", 0.4)]
    metrics = aggregate_prediction_rows(rows, metric_prefix="evaluation")
    # Only the scoreable table contributes; the other is dropped, not scored 0.5.
    assert metrics["evaluation/classification_roc_auc"] == pytest.approx(1.0)
    assert metrics["evaluation/classification_roc_auc_tables"] == 1


def test_a_class_never_seen_as_gold_does_not_poison_the_macro_average():
    """The second NaN source, reported as an UndefinedMetricWarning.

    One-vs-rest is undefined for a class absent from y_true, and sklearn returns
    NaN for that sub-score, so the macro average becomes NaN. With adaptive query
    counts a rare class can be offered as an option yet never appear among the
    golds, which made this reachable in normal operation.
    """
    rows = []
    for gold, probs in (("a", {"a": .7, "b": .2, "c": .1}),
                        ("b", {"a": .2, "b": .7, "c": .1}),
                        ("a", {"a": .6, "b": .3, "c": .1})):
        rows.append({"table_id": "t", "task_type": "classification", "gold_label": gold,
                     "predicted_label": gold, "gold": "A", "prediction": "A",
                     "probabilities_by_label": probs,
                     "probabilities": {"A": probs["a"], "B": probs["b"], "C": probs["c"]},
                     "support_label_metadata_available": False})
    score = table_roc_auc(rows)
    # 'c' is offered but never gold; scoring proceeds over a and b.
    assert score is not None
    assert score == score, "NaN escaped as a number"
    assert 0.0 <= score <= 1.0


def test_fewer_than_two_present_classes_is_undefined_not_nan():
    rows = [{"table_id": "t", "task_type": "classification", "gold_label": "a",
             "predicted_label": "a", "gold": "A", "prediction": "A",
             "probabilities_by_label": {"a": .6, "b": .3, "c": .1},
             "probabilities": {"A": .6, "B": .3, "C": .1},
             "support_label_metadata_available": False} for _ in range(3)]
    assert table_roc_auc(rows) is None


def test_a_nan_never_reaches_the_aggregate():
    # A NaN mean propagates into checkpoint selection, where transformers
    # compares it against a float and the run dies. Four rungs died this way.

    rows = [_row("t", "yes", 0.9), _row("t", "no", 0.1)]
    metrics = aggregate_prediction_rows(rows, metric_prefix="evaluation")
    value = metrics.get("evaluation/classification_roc_auc")
    assert value is None or not np.isnan(value)
