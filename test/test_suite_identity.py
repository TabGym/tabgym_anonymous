"""Suite membership and the contamination blocklist answer different questions.

llmtabbench_excluded_table_ids is a blocklist: over-inclusive on purpose, because
wrongly excluding a training table costs one table while wrongly including one
leaks a benchmark. That bias is right for deciding what not to train on.

Reusing it as the definition of the benchmark is wrong in the opposite
direction: it puts tables in the suite that are not the upstream datasets. The
upstream `fraud` table carries 615 positives and draws 32 for a support set,
while BIN_FINANCIAL_CC_FRAUD_TRANSACTION has 16 positives in total -- excluded
from training as a precaution, but not the same data and not a suite member.
"""

import pytest

from tabgym.data.contamination import (
    LLMTABBENCH_REAL_DATASETS,
    PAPER_METADATA,
    POST_CUTOFF_SUITE,
    upstream_suite_of,
    SUITE_IDENTITY,
    SUITE_MEMBER_GRADES,
    llmtabbench_excluded_table_ids,
    llmtabbench_identity_review,
    llmtabbench_suite_table_ids,
)


def test_the_suite_is_a_subset_of_the_blocklist():
    # Anything we evaluate on must also be barred from training. The reverse does
    # not hold, and conflating the two is the bug this guards.
    assert set(llmtabbench_suite_table_ids()) <= set(llmtabbench_excluded_table_ids())


def test_the_blocklist_stays_broader_than_the_suite():
    extra = set(llmtabbench_excluded_table_ids()) - set(llmtabbench_suite_table_ids())
    assert extra, "a conservative blocklist that equals the suite is not conservative"


@pytest.mark.parametrize("table", [
    "BIN_FINANCIAL_CC_FRAUD",
    "BIN_FINANCIAL_CC_FRAUD_TRANSACTION",
])
def test_conservatively_blocked_fraud_tables_are_not_suite_members(table):
    assert table in llmtabbench_excluded_table_ids()
    assert table not in llmtabbench_suite_table_ids()


def test_a_different_prediction_task_is_not_a_suite_member():
    # Upstream student_famsup predicts family support; the registered table is a
    # regression on the same rows. Same data, different question.
    assert SUITE_IDENTITY["student_famsup"][1] == "other_task"
    assert "REG_PROFESSIONAL_STUDENT_PERFORMANCE_PORTUGAL" not in llmtabbench_suite_table_ids()
    # JM1 and KC1 are distinct tables inside the NASA MDP family.
    assert SUITE_IDENTITY["kc1"][1] == "other_task"
    assert "BIN_COMPUTERS_JM1_CODE_DEFECTIONS" not in llmtabbench_suite_table_ids()


def test_every_upstream_dataset_has_an_identity_verdict():
    # No dataset may be silently unclassified; that is how a wrong list forms.
    assert {d.name for d in LLMTABBENCH_REAL_DATASETS} == set(SUITE_IDENTITY)


def test_suite_members_are_unique_and_graded():
    members = llmtabbench_suite_table_ids()
    assert len(members) == len(set(members))
    for table, grade in SUITE_IDENTITY.values():
        if table in members:
            assert grade in SUITE_MEMBER_GRADES


def test_review_list_covers_exactly_the_non_members():
    review = llmtabbench_identity_review()
    assert set(review) == {
        name for name, (_, grade) in SUITE_IDENTITY.items()
        if grade not in SUITE_MEMBER_GRADES
    }
    assert "fraud" in review and "stars" in review


def test_the_two_published_suites_are_recorded():
    # 24 main datasets plus 8 published after October 2024. The post-cutoff suite
    # is the contamination control: a result that holds only on the main suite is
    # consistent with memorization, one that holds on the post-cutoff suite is not.
    names = {d.name for d in LLMTABBENCH_REAL_DATASETS}
    assert len(names) == 32
    assert len(POST_CUTOFF_SUITE) == 8
    assert POST_CUTOFF_SUITE <= names
    assert sum(upstream_suite_of(n) == "main" for n in names) == 24


def test_a_binarized_target_is_not_the_same_task():
    # The paper binarizes tae (3 classes), steel (7) and san_francisco_crimes
    # (~39). The registered tables hold the multiclass originals, so scoring them
    # measures a different task -- invisible if identity is judged by data source.
    for name in ("tae", "steel"):
        assert SUITE_IDENTITY[name][1] == "other_task"
        assert SUITE_IDENTITY[name][0] not in llmtabbench_suite_table_ids()
    assert PAPER_METADATA["tae"][2] == 2
    assert PAPER_METADATA["steel"][2] == 2


def test_every_paper_dataset_has_recorded_metadata():
    # Metadata is what makes the identity check reproducible rather than a
    # one-off script; a member without it cannot be re-verified.
    for name, (table, grade) in SUITE_IDENTITY.items():
        if grade in SUITE_MEMBER_GRADES:
            assert name in PAPER_METADATA, f"{name} is a member with no paper metadata"


def test_paper_metadata_targets_are_binary():
    # Every LLMTabBench task is binary; a non-binary entry means the row was
    # transcribed from the wrong column.
    for name, (_, _, classes, _) in PAPER_METADATA.items():
        assert classes == 2, name
