"""The parallel corpus loader gives the examples and the checks of the serial reader."""

import pytest

from tabgym.post_training import materialize


def _corpus(tmp_path, shard_size=4):
    """A rendered corpus of 12 examples in shards of ``shard_size`` examples."""

    from tabgym.core.targets import TaskType
    from tabgym.post_training.records import RenderedTrainingExample, SourceEpisode

    examples = []
    for index in range(12):
        source = SourceEpisode.build(
            split_manifest_id="split", table_id="table", source_family_id="family",
            task_type=TaskType.CLASSIFICATION, support_row_ids=["s"],
            query_row_id=f"q{index}", feature_ids=["x"], episode_seed=index,
            query_target="yes", target_protocol_id="class-v1",
            class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")],
        )
        examples.append(RenderedTrainingExample(source, "prompt-v1", "p" * (index + 1) + "\nAnswer:", " B", None))
    root = tmp_path / "rendered"
    manifest = materialize.materialize_rendered_examples(
        examples, root, source_episode_manifest_id="episodes-1", rendering_contract_id="prompt-v1",
        shard_size=shard_size,
    )
    assert len(manifest.shards) == 12 // shard_size
    return root, manifest, None


def test_parallel_load_matches_the_serial_reader(tmp_path):
    source, manifest, _ = _corpus(tmp_path)
    serial = list(materialize.iter_rendered_examples(source, manifest))
    parallel = materialize.load_rendered_examples(source, manifest, workers=3)
    assert [e.to_dict() for e in parallel] == [e.to_dict() for e in serial]


def test_parallel_load_refuses_a_changed_shard(tmp_path):
    source, manifest, _ = _corpus(tmp_path)
    shard = source / manifest.shards[0].relative_path
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        materialize.load_rendered_examples(source, manifest, workers=2)
