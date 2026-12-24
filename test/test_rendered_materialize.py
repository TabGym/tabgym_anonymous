import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import iter_rendered_examples, materialize_rendered_examples
from tabgym.post_training.records import RenderedTrainingExample


def _example(index=0, reasoning=True):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="table", source_family_id="family",
        task_type=TaskType.CLASSIFICATION, support_row_ids=[f"s{index}"],
        query_row_id=f"q{index}", feature_ids=["x"], episode_seed=index,
        query_target="yes", target_protocol_id="class-v1",
        class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")],
    )
    return RenderedTrainingExample(
        source, "prompt-v1", f"prompt {index}", "Answer: B",
        "Reasoning.\nAnswer: B" if reasoning else None,
    )


def test_rendered_artifact_round_trip_and_counts(tmp_path):
    examples = [_example(0), _example(1, reasoning=False)]
    root = tmp_path / "rendered"
    manifest = materialize_rendered_examples(
        examples, root, source_episode_manifest_id="episodes-1",
        rendering_contract_id="prompt-v1", trace_manifest_id="traces-1", shard_size=1,
    )
    assert manifest.example_count == 2
    assert manifest.reasoning_count == 1
    assert list(iter_rendered_examples(root)) == examples
    assert materialize_rendered_examples(
        examples, root, source_episode_manifest_id="episodes-1",
        rendering_contract_id="prompt-v1", trace_manifest_id="traces-1", shard_size=1,
    ) == manifest


def test_rendered_artifact_rejects_contract_mismatch(tmp_path):
    with pytest.raises(ValueError, match="contract"):
        materialize_rendered_examples(
            [_example()], tmp_path, source_episode_manifest_id="episodes-1",
            rendering_contract_id="different",
        )


def _embedding_fixture(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from tabgym.data.image_embeddings import embedding_paths
    from tabgym.data.tables import NormalizedTable
    from tabgym.core.manifests import TableRecord, TableSplitManifest

    rows = tuple(f"r{i}" for i in range(12))
    shas = [f"{i:016x}" for i in range(12)]
    corpus = tmp_path / "corpus"
    table_path, sidecar_path = embedding_paths(corpus)
    table_path.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        np.random.default_rng(0).normal(size=(12, 384)).astype(np.float32),
        columns=[f"d{i}" for i in range(384)],
    )
    frame.insert(0, "sha16", shas)
    frame.to_parquet(table_path, index=False)
    sidecar_path.write_text(json.dumps({"model": "m", "revision": "r", "dim": 384, "images": 12}))
    (corpus / "manifest.json").write_text("{}")
    features = pd.DataFrame({"x": np.arange(12.0)}, index=rows)
    features["poster"] = pd.Series([f"<image:{s}>" for s in shas], index=rows, dtype=object)
    target = pd.Series(["a", "b"] * 6, index=rows)
    table = NormalizedTable("t", "t", TaskType.CLASSIFICATION, features, target, rows, "y")
    manifest = TableSplitManifest.build(
        [TableRecord("t", "t", TaskType.CLASSIFICATION, "evaluation", 12, 2, 2)], seed=0
    )
    partitions = {"t": (rows[:8], rows[8:])}
    return corpus, table, manifest, partitions


def _embedding_config(tmp_path, rendering, name, **extra):
    from tabgym.data.pipeline import MaterializationJobConfig
    from tabgym.data.sampling import EvaluationSamplingConfig

    return MaterializationJobConfig(
        split_manifest_path=str(tmp_path / "split.json"), split="evaluation",
        source_output_dir=str(tmp_path / "source"),
        rendered_output_dir=str(tmp_path / name),
        evaluation_sampling=EvaluationSamplingConfig(
            min_class_rows=2, queries_per_class=2, support_size=2, global_seed=3,
        ),
        rendering=rendering, **extra,
    )


def test_materialize_embedding_render_uses_corpus_embeddings(tmp_path):
    from tabgym.data.pipeline import build_episode_artifacts
    from tabgym.prompting.render import RenderingConfig

    corpus, table, manifest, partitions = _embedding_fixture(tmp_path)
    emb = _embedding_config(
        tmp_path, RenderingConfig(image_rendering="embedding", image_embedding_components=2),
        "emb", t4_corpus_manifest=str(corpus / "manifest.json"),
    )
    img = _embedding_config(tmp_path, RenderingConfig(), "img")
    source, rendered = build_episode_artifacts(
        [table], manifest, emb, row_partitions=partitions
    )
    prompts = [e.prompt for e in iter_rendered_examples(emb.rendered_output_dir)]
    assert prompts and all('"poster_e2"' in p and "<image:" not in p for p in prompts)
    other, _ = build_episode_artifacts([table], manifest, img, row_partitions=partitions)
    assert source.manifest_id == other.manifest_id


def test_embedding_render_needs_corpus_manifest(tmp_path):
    from tabgym.prompting.render import RenderingConfig

    config = _embedding_config(
        tmp_path, RenderingConfig(image_rendering="embedding", image_embedding_components=2), "emb"
    )
    with pytest.raises(ValueError, match="needs t4_corpus_manifest"):
        config.validate()
