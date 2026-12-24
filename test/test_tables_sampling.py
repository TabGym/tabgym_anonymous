import numpy as np
import pandas as pd
import pytest

from tabgym.data.sampling import (
    EpisodeSamplingConfig, EvaluationSamplingConfig, sample_evaluation_corpus,
    sample_source_corpus, sample_table_episode, _classification_support,
)
from tabgym.data.tables import normalize_table
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType, regression_reference


def _classification(table_id="cls"):
    x = pd.DataFrame({
        "city": ["Paris", "Rome", "Paris", "Lyon", "Rome", "Lyon"],
        "age": [20, 30, 40, 50, 60, 70],
    })
    y = pd.Series(["no", "yes", "no", "yes", "no", "yes"], name="subscribed")
    return normalize_table(
        table_id=table_id, source_family_id=f"family-{table_id}",
        task_type=TaskType.CLASSIFICATION, features=x, target=y,
    )


def _regression(table_id="reg"):
    x = pd.DataFrame({"area": [50, 60, 70, 80, 90, 100], "city": ["A", "B"] * 3})
    y = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], name="price")
    return normalize_table(
        table_id=table_id, source_family_id=f"family-{table_id}",
        task_type=TaskType.REGRESSION, features=x, target=y,
    )


def test_normalization_is_invariant_to_storage_row_and_column_order():
    original = _classification()
    x = original.features.reset_index(drop=True)[["city", "age"]].iloc[::-1].reset_index(drop=True)
    y = original.target.reset_index(drop=True).iloc[::-1].reset_index(drop=True)
    reordered = normalize_table(
        table_id="cls", source_family_id="family-cls", task_type=TaskType.CLASSIFICATION,
        features=x, target=y.rename("subscribed"),
    )
    assert reordered.row_ids == original.row_ids
    assert reordered.data_id == original.data_id
    assert list(reordered.features.columns) == ["age", "city"]


def test_exact_duplicate_rows_receive_stable_occurrence_ids():
    x = pd.DataFrame({"x": [1, 1, 2]})
    y = pd.Series(["a", "a", "b"], name="y")
    table = normalize_table(
        table_id="dup", source_family_id="dup", task_type=TaskType.CLASSIFICATION,
        features=x, target=y,
    )
    duplicate_ids = [row_id for row_id in table.row_ids if row_id.endswith(("-0000", "-0001"))]
    assert len(duplicate_ids) == 3
    assert len(set(table.row_ids)) == 3


def test_source_sampling_is_deterministic_disjoint_and_task_balanced():
    cls, reg = _classification(), _regression()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "family-cls", TaskType.CLASSIFICATION, "train", 6, 2, 2),
        TableRecord("reg", "family-reg", TaskType.REGRESSION, "train", 6, 2),
    ], seed=0)
    config = EpisodeSamplingConfig(total_episodes=7, support_size=3, global_seed=42)
    first = sample_source_corpus([cls, reg], manifest, config)
    second = sample_source_corpus([reg, cls], manifest, config)
    assert first == second
    assert sum(ep.task_type == TaskType.CLASSIFICATION for ep in first) == 4
    assert sum(ep.task_type == TaskType.REGRESSION for ep in first) == 3
    assert all(ep.query_row_id not in ep.support_row_ids for ep in first)
    assert all(len(ep.support_row_ids) == 3 for ep in first)


def test_vectorized_class_support_preserves_legacy_rng_and_row_order():
    table = _classification()
    candidates = list(table.row_ids)[1:]

    def legacy(rng):
        by_class = {}
        for row_id in candidates:
            by_class.setdefault(str(table.target.loc[row_id]), []).append(row_id)
        for rows in by_class.values():
            rng.shuffle(rows)
        selected = []
        while len(selected) < 4:
            for label in sorted(by_class):
                if by_class[label]:
                    selected.append(by_class[label].pop())
                    if len(selected) == 4:
                        break
        return selected

    assert _classification_support(
        table, candidates, 4, np.random.RandomState(9182)
    ) == legacy(np.random.RandomState(9182))


def test_source_sampling_mixes_support_sizes_deterministically_per_task():
    cls, reg = _classification(), _regression()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "family-cls", TaskType.CLASSIFICATION, "train", 6, 2, 2),
        TableRecord("reg", "family-reg", TaskType.REGRESSION, "train", 6, 2),
    ], seed=0)
    config = EpisodeSamplingConfig(
        total_episodes=16, support_sizes=(1, 2, 3, 4), global_seed=42
    )

    first = sample_source_corpus([cls, reg], manifest, config)
    second = sample_source_corpus([reg, cls], manifest, config)

    assert first == second
    for task_type in (TaskType.CLASSIFICATION, TaskType.REGRESSION):
        sizes = [len(ep.support_row_ids) for ep in first if ep.task_type == task_type]
        counts = {size: sizes.count(size) for size in (1, 2, 3, 4)}
        assert max(counts.values()) - min(counts.values()) <= 1
    assert {len(ep.support_row_ids) for ep in first} == {1, 2, 3, 4}


def test_source_sampling_without_replacement_uses_each_table_once():
    tables = [
        _classification("cls-a"),
        _classification("cls-b"),
        _regression("reg-a"),
        _regression("reg-b"),
    ]
    manifest = TableSplitManifest.build([
        TableRecord(
            table.table_id, table.source_family_id, table.task_type, "train",
            len(table.row_ids), len(table.features.columns),
            len(set(table.target)) if table.task_type == TaskType.CLASSIFICATION else None,
        )
        for table in tables
    ], seed=0)
    config = EpisodeSamplingConfig(
        total_episodes=4, support_sizes=(1, 2), global_seed=42,
        sample_tables_without_replacement=True,
    )

    first = sample_source_corpus(tables, manifest, config)
    second = sample_source_corpus(list(reversed(tables)), manifest, config)

    assert first == second
    assert len({episode.table_id for episode in first}) == len(tables)
    assert {episode.table_id for episode in first} == {table.table_id for table in tables}
    for task_type in (TaskType.CLASSIFICATION, TaskType.REGRESSION):
        assert {
            len(episode.support_row_ids)
            for episode in first if episode.task_type == task_type
        } == {1, 2}


def test_source_sampling_without_replacement_rejects_oversampling():
    table = _classification()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "family-cls", TaskType.CLASSIFICATION, "train", 6, 2, 2),
    ], seed=0)
    config = EpisodeSamplingConfig(
        total_episodes=2, support_size=1, sample_tables_without_replacement=True
    )

    with pytest.raises(ValueError, match="exceeds eligible tables"):
        sample_source_corpus([table], manifest, config)


def test_source_sampling_falls_back_to_a_declared_feasible_support_size():
    table = _classification()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "family-cls", TaskType.CLASSIFICATION, "train", 6, 2, 2),
    ], seed=0)
    config = EpisodeSamplingConfig(
        total_episodes=1, support_sizes=(2, 4, 8), global_seed=1,
        sample_tables_without_replacement=True,
    )

    episode = sample_source_corpus([table], manifest, config)[0]

    assert len(episode.support_row_ids) in config.support_sizes
    assert len(episode.support_row_ids) == 4


def test_table_episode_rejects_silent_support_truncation():
    table = _classification()

    with pytest.raises(ValueError, match="exceeds the 5 rows available"):
        sample_table_episode(
            table, split_manifest_id="split",
            config=EpisodeSamplingConfig(1, support_size=8), episode_index=0,
        )


@pytest.mark.parametrize("sizes,message", [
    ((4, 0), "positive"),
    ((4, 4), "duplicates"),
])
def test_mixed_support_sizes_are_validated(sizes, message):
    with pytest.raises(ValueError, match=message):
        EpisodeSamplingConfig(total_episodes=1, support_sizes=sizes).validate()


def test_regression_reference_uses_selected_support_only():
    table = _regression()
    episode = sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=0,
    )
    expected = regression_reference(float(table.target.loc[row]) for row in episode.support_row_ids)
    assert episode.regression_scale == expected.scale
    assert episode.regression_fallback == expected.median
    assert episode.query_row_id not in episode.support_row_ids


def test_sampling_rejects_table_manifest_metadata_mismatch():
    table = _classification()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "wrong-family", TaskType.CLASSIFICATION, "train", 6, 2, 2),
    ], seed=0)
    with pytest.raises(ValueError, match="metadata mismatch"):
        sample_source_corpus([table], manifest, EpisodeSamplingConfig(1))


def test_evaluation_sampling_has_fixed_nonrepeated_queries_per_class():
    table = _classification()
    manifest = TableSplitManifest.build([
        TableRecord("cls", "family-cls", TaskType.CLASSIFICATION, "evaluation", 6, 2, 2),
    ], seed=0)
    # min_class_rows is a production policy (16); this fixture exercises the
    # sampler's mechanics on a toy table, so it opts out explicitly.
    config = EvaluationSamplingConfig(queries_per_class=2, regression_queries_per_table=2,
                                      support_size=2, min_class_rows=2)
    first = sample_evaluation_corpus([table], manifest, config)
    second = sample_evaluation_corpus([table], manifest, config)
    assert first == second
    assert len(first) == 4
    assert len({episode.query_row_id for episode in first}) == 4
    assert {episode.query_target for episode in first} == {"no", "yes"}
    assert all(episode.query_row_id not in episode.support_row_ids for episode in first)
    query_ids = {episode.query_row_id for episode in first}
    assert all(query_ids.isdisjoint(episode.support_row_ids) for episode in first)
