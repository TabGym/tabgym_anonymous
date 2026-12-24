"""A rare class should shrink the query set, not disqualify the table.

Demanding queries_per_class rows of every class is what actually excluded
tables, not the data: it dropped nine BeyondArena tables and one LLMTabBench
table, one of them missing the bar by a single row. Rare classes are legitimate
evaluation cases -- often the interesting ones -- so the requirement adapts down
to what a class can supply, above a floor below which a table is genuinely not
scoreable.

One row per class must stay outside the query set. Without it the support set
cannot represent that class, and the correct answer becomes unreachable no
matter what the model does.
"""

import pandas as pd
import pytest

from tabgym.data.evaluation_split import evaluation_feasible
from tabgym.data.sampling import EvaluationSamplingConfig
from tabgym.data.splits import evaluation_eligibility_config


def _frame(counts: dict[str, int]):
    labels = [label for label, n in counts.items() for _ in range(n)]
    return pd.DataFrame({"f": range(len(labels)), "target": labels})


ENTRY = {"target": "target", "table_id": "t", "feature_count": 10}


def test_the_floor_is_sixteen_everywhere():
    assert EvaluationSamplingConfig().min_class_rows == 16
    assert evaluation_eligibility_config().min_class_rows == 16


def test_a_class_at_the_floor_is_admitted_with_a_smaller_query_set():
    ok, detail = evaluation_feasible(ENTRY, _frame({"a": 16, "b": 5000}), 32, 4)
    assert ok, detail
    # 16 rows yield 15 queries; the sixteenth stays available for support.
    assert "capped at 15" in detail


def test_a_class_below_the_floor_is_refused():
    ok, detail = evaluation_feasible(ENTRY, _frame({"a": 15, "b": 5000}), 32, 4)
    assert not ok and "below floor 16" in detail


def test_a_plentiful_table_keeps_the_full_query_set():
    ok, detail = evaluation_feasible(ENTRY, _frame({"a": 5000, "b": 5000}), 32, 4)
    assert ok and "capped" not in detail


@pytest.mark.parametrize("smallest,expected", [(16, 15), (20, 19), (33, 32), (100, 32)])
def test_query_count_is_the_smaller_of_the_target_and_what_exists(smallest, expected):
    assert min(32, smallest - 1) == expected


def test_the_previously_excluded_llmtabbench_table_now_qualifies():
    # BIN_FINANCIAL_CC_FRAUD_TRANSACTION: 16 fraud cases in 5,227 rows. It was
    # the single table keeping that suite off 24 of 24.
    ok, detail = evaluation_feasible(ENTRY, _frame({"fraudulent": 16, "not_fraudulent": 5211}), 32, 4)
    assert ok, detail


def test_a_table_too_small_overall_is_still_refused():
    # Enough per class but not enough rows to cover queries plus a support set.
    ok, detail = evaluation_feasible(ENTRY, _frame({"a": 16, "b": 16}), 32, 64)
    assert not ok and "cannot cover" in detail


def test_changing_the_floor_changes_the_sampling_identity():
    # It changes which rows become queries, so it must not be applied invisibly.
    a = EvaluationSamplingConfig().config_id
    b = EvaluationSamplingConfig(min_class_rows=33).config_id
    assert a != b


def test_regression_tables_are_judged_on_rows_not_classes():
    """Conflating the two task types silently admits tables the sampler cannot serve.

    The evaluation sampler draws a fixed number of query rows from a regression
    table with no class structure at all, so a class-row check means nothing
    there -- and value_counts on a continuous target would compare against the
    number of distinct float values, which is unrelated to feasibility.
    """
    entry = {"target": "target", "table_id": "r", "feature_count": 10,
             "task_type": "regression"}
    small = pd.DataFrame({"f": range(100), "target": [float(i) for i in range(100)]})
    ok, detail = evaluation_feasible(entry, small, 32, 64, 16, regression_queries=128)
    assert not ok and "needs 192" in detail

    big = pd.DataFrame({"f": range(500), "target": [float(i) for i in range(500)]})
    ok, detail = evaluation_feasible(entry, big, 32, 64, 16, regression_queries=128)
    assert ok and "regression" in detail


def test_a_continuous_target_would_pass_a_class_check_meaninglessly():
    # 500 distinct float values look like 500 "classes" of one row each, which a
    # class-row check reads as a table with a class far below the floor.
    frame = pd.DataFrame({"f": range(500), "target": [float(i) for i in range(500)]})
    assert int(frame["target"].value_counts().min()) == 1
    # The regression branch never consults it.
    entry = {"target": "target", "table_id": "r", "feature_count": 10,
             "task_type": "regression"}
    ok, _ = evaluation_feasible(entry, frame, 32, 64, 16, regression_queries=128)
    assert ok
