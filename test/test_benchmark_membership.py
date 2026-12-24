"""A table belongs to suites; it is not partitioned between them -- and
membership is verified identity, never the decontamination blocklist.

Registered tables claimed by more than one suite were evaluated twice, on
different episodes, producing two non-comparable results for the same data --
and the explorer then offered to average across them. Assigning each shared
table to exactly one suite would fix the duplication by shrinking the other.
Membership as a property keeps both suites whole while the table is evaluated
once.

The second half matters just as much. The LLMTabBench blocklist is deliberately
over-inclusive: it carries precautionary fraud exclusions, a JM1/kc1 near-miss,
and original multiclass tasks whose LLMTabBench cell is a different binary
problem. Those must never train, but crediting them as suite members would
report LLMTabBench on 24 tables when 14 are verified -- results on tables the
benchmark does not contain.
"""

from tabgym.data.contamination import (
    benchmark_memberships,
    llmtabbench_excluded_table_ids,
    llmtabbench_suite_table_ids,
    shared_evaluation_tables,
    tabarena_excluded_table_ids,
)


def test_llmtabbench_membership_is_the_verified_suite():
    observed = {
        table for table, suites in benchmark_memberships().items()
        if "llmtabbench" in suites
    }
    assert observed == set(llmtabbench_suite_table_ids())


def test_the_blocklist_stays_a_strict_superset_of_the_suite():
    """Both sets are needed, and they are not the same set."""

    suite = set(llmtabbench_suite_table_ids())
    blocked = set(llmtabbench_excluded_table_ids())
    assert suite < blocked, "the blocklist must remain strictly more inclusive"


def test_conservatively_blocked_tables_are_not_suite_members():
    """Each of these is blocked for a different reason, none of them membership.

    Fraud tables are precautionary; JM1 is a near-miss against kc1; TAE and steel
    plates are original multiclass tasks whose LLMTabBench cell is a different
    binary problem; the Portugal table is a regression task.
    """

    members = set(llmtabbench_suite_table_ids())
    for table in (
        "BIN_FINANCIAL_CC_FRAUD",
        "BIN_FINANCIAL_CC_FRAUD_TRANSACTION",
        "BIN_COMPUTERS_JM1_CODE_DEFECTIONS",
        "MUL_PROFESSIONAL_TEACHER_ASSISTANT_EVALUATION_TAE",
        "MUL_INDUSTRIAL_STEEL_PLATES_FAULT",
        "REG_PROFESSIONAL_STUDENT_PERFORMANCE_PORTUGAL",
    ):
        assert table in llmtabbench_excluded_table_ids(), f"{table} must stay blocked"
        assert table not in members, f"{table} must not be reported as a suite member"


def test_every_verified_member_has_a_membership():
    memberships = benchmark_memberships()
    for table in llmtabbench_suite_table_ids():
        assert "llmtabbench" in memberships[table]
    for table in tabarena_excluded_table_ids():
        assert "tabarena" in memberships[table]


def test_shared_tables_belong_to_both_suites():
    shared = set(shared_evaluation_tables())
    expected = set(tabarena_excluded_table_ids()) & set(llmtabbench_suite_table_ids())
    assert shared == expected
    for table in shared:
        assert benchmark_memberships()[table] == ("llmtabbench", "tabarena")


def test_no_table_is_lost_by_deduplicating():
    memberships = benchmark_memberships()
    union = set(tabarena_excluded_table_ids()) | set(llmtabbench_suite_table_ids())
    assert set(memberships) == union


def test_membership_is_sorted_and_deterministic():
    assert benchmark_memberships() == benchmark_memberships()
    for suites in benchmark_memberships().values():
        assert list(suites) == sorted(suites)
        assert len(set(suites)) == len(suites)


def test_suite_sizes_are_what_the_reporting_expects():
    memberships = benchmark_memberships()
    assert sum("llmtabbench" in s for s in memberships.values()) == 14
    assert sum("tabarena" in s for s in memberships.values()) == 48
