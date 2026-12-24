
import pytest

from tabgym.data.materialize import (
    iter_source_episodes,
    load_episode_manifest,
    materialize_source_episodes,
)
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.targets import TaskType


def _classification(index=0):
    return SourceEpisode.build(
        split_manifest_id="split-abc",
        table_id="table-cls",
        source_family_id="family-cls",
        task_type=TaskType.CLASSIFICATION,
        support_row_ids=[f"r{index}-a", f"r{index}-b"],
        query_row_id=f"r{index}-q",
        feature_ids=["age", "city"],
        episode_seed=index,
        query_target="yes",
        target_protocol_id="class-symbol-v1",
        class_choices=["no", "yes"],
        label_to_symbol=[("no", "A"), ("yes", "B")],
    )


def _regression(index=0):
    return SourceEpisode.build(
        split_manifest_id="split-abc",
        table_id="table-reg",
        source_family_id="family-reg",
        task_type=TaskType.REGRESSION,
        support_row_ids=[f"s{index}-a", f"s{index}-b"],
        query_row_id=f"s{index}-q",
        feature_ids=["area", "city"],
        episode_seed=index,
        query_target="12.5",
        target_protocol_id="numeric-v1",
        regression_scale=3.0,
        regression_fallback=10.0,
    )


def test_source_episode_id_round_trip_and_task_invariants():
    episode = _classification()
    assert SourceEpisode.from_dict(episode.to_dict()) == episode
    with pytest.raises(ValueError, match="query row"):
        SourceEpisode.build(
            split_manifest_id="split-abc", table_id="t", source_family_id="f",
            task_type=TaskType.CLASSIFICATION, support_row_ids=["same"],
            query_row_id="same", feature_ids=["x"], episode_seed=0,
            query_target="a", target_protocol_id="class-v1",
            class_choices=["a", "b"], label_to_symbol=[("a", "A"), ("b", "B")],
        )
    with pytest.raises(ValueError, match="class metadata"):
        SourceEpisode.build(
            split_manifest_id="split-abc", table_id="t", source_family_id="f",
            task_type=TaskType.REGRESSION, support_row_ids=["s"], query_row_id="q",
            feature_ids=["x"], episode_seed=0, query_target="1",
            target_protocol_id="numeric-v1", class_choices=["bad"],
            regression_scale=1, regression_fallback=0,
        )


def test_materialization_is_sharded_verified_and_idempotent(tmp_path):
    episodes = [_classification(0), _regression(0), _classification(1)]
    manifest = materialize_source_episodes(
        episodes, tmp_path / "episodes", split_manifest_id="split-abc",
        episode_config_id="episode-cfg", shard_size=2,
    )
    assert manifest.episode_count == 3
    assert manifest.classification_count == 2
    assert manifest.regression_count == 1
    assert len(manifest.shards) == 2
    assert list(iter_source_episodes(tmp_path / "episodes")) == episodes
    assert load_episode_manifest(tmp_path / "episodes") == manifest
    assert materialize_source_episodes(
        episodes, tmp_path / "episodes", split_manifest_id="split-abc",
        episode_config_id="episode-cfg", shard_size=2,
    ) == manifest


def test_materialization_detects_tampered_shard(tmp_path):
    root = tmp_path / "episodes"
    manifest = materialize_source_episodes(
        [_classification()], root, split_manifest_id="split-abc",
        episode_config_id="episode-cfg", shard_size=2,
    )
    shard = root / manifest.shards[0].relative_path
    shard.write_text(shard.read_text() + "{}\n")
    with pytest.raises(ValueError, match="checksum"):
        list(iter_source_episodes(root))


def test_existing_incompatible_artifact_is_not_overwritten(tmp_path):
    root = tmp_path / "episodes"
    materialize_source_episodes(
        [_classification()], root, split_manifest_id="split-abc",
        episode_config_id="episode-cfg", shard_size=2,
    )
    with pytest.raises(FileExistsError, match="incompatible"):
        materialize_source_episodes(
            [_regression()], root, split_manifest_id="split-abc",
            episode_config_id="different", shard_size=2,
        )
