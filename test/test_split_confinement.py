"""Support may only come from train, queries only from test.

This is the guarantee that makes BeyondArena's temporal and grouped tasks
scoreable at all. Without it the sampler draws support from the whole table,
which on a temporal task means support from after the query and on a grouped
task means support from the query's own group. Neither raises; both just score
better than they should, which is the worst possible failure mode for a
benchmark.
"""

import pandas as pd
import pytest

from tabgym.data.sampling import EvaluationSamplingConfig, sample_evaluation_corpus
from tabgym.data.tables import NormalizedTable
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType

TRAIN = [f"r{i}" for i in range(60)]
TEST = [f"r{i}" for i in range(60, 120)]


def _table():
    row_ids = tuple(f"r{i}" for i in range(120))
    labels = ["a" if i % 2 else "b" for i in range(120)]
    return NormalizedTable(
        table_id="ba-x-s0", source_family_id="ba-x", task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"f": range(120)}, index=list(row_ids)),
        target=pd.Series(labels, index=list(row_ids)), row_ids=row_ids, target_name="y",
    )


def _manifest(table):
    return TableSplitManifest.build([TableRecord(
        table_id=table.table_id, source_family_id=table.source_family_id,
        task_type=TaskType.CLASSIFICATION, split="evaluation",
        row_count=120, feature_count=1, class_count=2,
    )], seed=0, generation_version="test-v1")


def _config(**kw):
    return EvaluationSamplingConfig(
        queries_per_class=8, support_size=8, min_class_rows=4, **kw
    )


def test_support_and_queries_stay_on_their_own_side():
    table = _table()
    episodes = sample_evaluation_corpus(
        [table], _manifest(table), _config(), row_partitions={table.table_id: (TRAIN, TEST)},
    )
    assert episodes
    for episode in episodes:
        assert episode.query_row_id in set(TEST), "a query escaped the test split"
        assert set(episode.support_row_ids) <= set(TRAIN), "support leaked in from the test split"


def test_without_a_partition_the_table_is_treated_as_exchangeable():
    """The original behaviour survives for corpora with no predefined split."""

    table = _table()
    episodes = sample_evaluation_corpus([table], _manifest(table), _config())
    assert episodes
    assert any(episode.query_row_id in set(TRAIN) for episode in episodes)


def test_overlapping_partition_is_refused():
    """An overlap is a silent leak, so it must fail loudly instead."""

    table = _table()
    with pytest.raises(ValueError, match="shares"):
        sample_evaluation_corpus(
            [table], _manifest(table), _config(),
            row_partitions={table.table_id: (TRAIN, TRAIN[:10] + TEST)},
        )


def test_partition_naming_unknown_rows_is_refused():
    table = _table()
    with pytest.raises(ValueError, match="absent"):
        sample_evaluation_corpus(
            [table], _manifest(table), _config(),
            row_partitions={table.table_id: (TRAIN + ["r999"], TEST)},
        )


def test_train_side_too_small_to_support_an_episode_is_refused():
    table = _table()
    with pytest.raises(ValueError, match="below support_size"):
        sample_evaluation_corpus(
            [table], _manifest(table), _config(),
            row_partitions={table.table_id: (TRAIN[:3], TEST)},
        )


def test_partitioned_query_pool_is_spent_in_full():
    """A class need not hold a row back when support comes from the other side."""

    table = _table()
    episodes = sample_evaluation_corpus(
        [table], _manifest(table), EvaluationSamplingConfig(
            queries_per_class=30, support_size=8, min_class_rows=4,
        ),
        row_partitions={table.table_id: (TRAIN, TEST)},
    )
    # 30 test rows per class, all usable because support lives in train.
    assert len(episodes) == 60


def test_a_rare_test_class_does_not_reject_a_partitioned_table():
    """The split builder admits these, so the sampler must too.

    Temporal and grouped splits shift the class mix by design. Applying the
    per-class floor to a partitioned table rejected real BeyondArena tasks the
    split manifest had already accepted, which fails at materialization time --
    long after the corpus looked complete.
    """

    row_ids = tuple(f"r{i}" for i in range(120))
    # One test row carries the rare class; the train side represents it.
    labels = ["a"] * 59 + ["rare"] + ["a"] * 59 + ["rare"]
    table = NormalizedTable(
        table_id="ba-y-s0", source_family_id="ba-y", task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"f": range(120)}, index=list(row_ids)),
        target=pd.Series(labels, index=list(row_ids)), row_ids=row_ids, target_name="y",
    )
    episodes = sample_evaluation_corpus(
        [table], _manifest(table), _config(), row_partitions={table.table_id: (TRAIN, TEST)},
    )
    golds = {str(table.target.loc[e.query_row_id]) for e in episodes}
    assert "rare" in golds, "the rare class must still be asked about"


def test_a_partitioned_query_pool_below_the_floor_is_still_refused():
    table = _table()
    with pytest.raises(ValueError, match="below min_class_rows"):
        sample_evaluation_corpus(
            [table], _manifest(table), _config(),
            row_partitions={table.table_id: (TRAIN, TEST[:3])},
        )
