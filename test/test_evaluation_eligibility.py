"""Test-suite membership must be decided differently from training curation.

DatasetEligibilityConfig answers "is this table convenient to train on".
Applying it to a benchmark silently redefines that benchmark: max_features=30
removed 14 of TabArena's 48 tables and 4 of LLMTabBench's 24, though
LLMTabBench's paper describes its datasets as spanning 4 to 41 features. Every
such rule excludes on grounds correlated with difficulty -- wide tables, rare
classes, large files -- so the filtered suite reports better numbers than the
benchmark warrants.
"""

import numpy as np
import pandas as pd

from tabgym.data.splits import (
    DatasetEligibilityConfig,
    EVALUATION_ROW_CAP,
    evaluation_eligibility_config,
)
from tabgym.data.tables import subsample_rows
from tabgym.core.targets import TaskType


def test_feature_count_never_excludes_an_evaluation_table():
    cfg = evaluation_eligibility_config()
    # The widest LLMTabBench table (biodeg, 42 in our registry) and TabArena's
    # widest realistic ones must all survive; the token budget is the real limit.
    for feature_count in (31, 37, 38, 42, 112, 1618):
        assert feature_count <= cfg.max_features


def test_training_policy_would_have_excluded_them():
    # Guards the premise, so this test fails if the training default ever changes.
    assert DatasetEligibilityConfig().max_features == 30


def test_rare_classes_are_kept():
    cfg = evaluation_eligibility_config()
    # A 0.3% minority class is a legitimate test case; training curation cut it.
    assert cfg.min_class_prevalence < 0.003
    assert DatasetEligibilityConfig().min_class_prevalence > 0.003


def test_rows_per_class_is_a_floor_not_a_function_of_the_query_target():
    # Superseded rule: min_class_rows used to be queries_per_class + 1, which
    # excluded any table whose rarest class could not supply 32 query rows. The
    # sampler now adapts its query count down to what a class has, so this is a
    # floor below which a table is genuinely unscoreable -- and the query target
    # no longer moves it.
    assert evaluation_eligibility_config(queries_per_class=32).min_class_rows == 16
    assert evaluation_eligibility_config(queries_per_class=8).min_class_rows == 16
    assert evaluation_eligibility_config(min_class_rows=33).min_class_rows == 33


def test_row_count_is_a_subsample_cap_not_an_exclusion():
    cfg = evaluation_eligibility_config()
    # A two-million-row benchmark dataset must not be excluded for its size.
    assert 2_215_023 <= cfg.max_rows
    assert EVALUATION_ROW_CAP == 250_000


def _classification_frame(n, minority_fraction):
    minority = max(1, int(n * minority_fraction))
    labels = ["rare"] * minority + ["common"] * (n - minority)
    return (
        pd.DataFrame({"f": np.arange(n), "g": np.arange(n) % 7}),
        pd.Series(labels),
    )


def test_subsample_is_deterministic():
    x, y = _classification_frame(50_000, 0.01)
    a, _ = subsample_rows(x, y, max_rows=1000, seed=7, task_type=TaskType.CLASSIFICATION)
    b, _ = subsample_rows(x, y, max_rows=1000, seed=7, task_type=TaskType.CLASSIFICATION)
    assert list(a.index) == list(b.index)


def test_subsample_preserves_a_rare_class():
    x, y = _classification_frame(100_000, 0.003)
    _, ys = subsample_rows(x, y, max_rows=10_000, seed=1, task_type=TaskType.CLASSIFICATION)
    # Proportional allocation must keep the rare class present, not sample it away.
    assert "rare" in set(ys)
    share = (ys == "rare").mean()
    assert 0.001 < share < 0.01


def test_subsample_respects_the_cap():
    x, y = _classification_frame(100_000, 0.05)
    xs, ys = subsample_rows(x, y, max_rows=5_000, seed=1, task_type=TaskType.CLASSIFICATION)
    assert len(xs) <= 5_000 and len(xs) == len(ys)


def test_small_tables_pass_through_untouched():
    x, y = _classification_frame(100, 0.2)
    xs, ys = subsample_rows(x, y, max_rows=5_000, seed=1, task_type=TaskType.CLASSIFICATION)
    assert xs is x and ys is y


def test_regression_subsample_is_deterministic_and_capped():
    x = pd.DataFrame({"f": np.arange(20_000)})
    y = pd.Series(np.arange(20_000, dtype=float))
    a, ay = subsample_rows(x, y, max_rows=500, seed=3, task_type=TaskType.REGRESSION)
    b, _ = subsample_rows(x, y, max_rows=500, seed=3, task_type=TaskType.REGRESSION)
    assert len(a) == 500 and list(a.index) == list(b.index)
    assert len(ay) == 500


def test_manifest_carries_the_cap_so_loading_is_reproducible():
    from tabgym.core.manifests import TableRecord, TableSplitManifest

    record = TableRecord(
        table_id="t", source_family_id="t", task_type=TaskType.CLASSIFICATION,
        split="evaluation", row_count=10, feature_count=3, class_count=2,
    )
    uncapped = TableSplitManifest.build([record], seed=1)
    capped = TableSplitManifest.build([record], seed=1, row_subsample_cap=250_000)
    assert uncapped.row_subsample_cap is None
    # The cap changes which rows load, so it must change identity.
    assert uncapped.manifest_id != capped.manifest_id
    assert TableSplitManifest.from_dict(capped.to_dict()).row_subsample_cap == 250_000


def test_manifests_frozen_before_subsampling_keep_their_identity():
    from tabgym.core.manifests import TableRecord, TableSplitManifest

    record = TableRecord(
        table_id="t", source_family_id="t", task_type=TaskType.CLASSIFICATION,
        split="train", row_count=10, feature_count=3, class_count=2,
    )
    manifest = TableSplitManifest.build([record], seed=1)
    payload = manifest.to_dict()
    payload.pop("row_subsample_cap")          # as written before the field existed
    assert TableSplitManifest.from_dict(payload).manifest_id == manifest.manifest_id
