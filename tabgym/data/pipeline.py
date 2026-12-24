"""End-to-end deterministic table-to-training-artifact materialization."""

from __future__ import annotations

from dataclasses import dataclass
import re
import json
from pathlib import Path
from typing import Any, ClassVar
from collections.abc import Sequence

from tabgym.core.artifacts import load_typed_json
from tabgym.data.materialize import EpisodeManifest, materialize_source_episodes
from tabgym.data.sampling import (
    EpisodeSamplingConfig,
    EvaluationSamplingConfig,
    sample_evaluation_corpus,
    sample_source_corpus,
)
from tabgym.data.tables import NormalizedTable
from tabgym.core.manifests import TableSplitManifest
from tabgym.prompting.render import RenderingConfig, render_training_corpus
from tabgym.post_training.materialize import RenderedExampleManifest, materialize_rendered_examples
from tabgym.core.paths import resolve_path_fields


def build_token_counter(rendering: RenderingConfig):
    """Return a token counter for the configured budget, or None when unbudgeted.

    The tokenizer is loaded once and reused across every episode. Its identity is
    part of the rendering contract, so a corpus cannot silently be budgeted with a
    different tokenizer than the one it records.
    """

    if rendering.max_prompt_tokens is None:
        return None
    if not rendering.budget_tokenizer_name:
        raise ValueError(
            "max_prompt_tokens requires budget_tokenizer_name so the recorded "
            "token counts are reproducible"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        rendering.budget_tokenizer_name,
        revision=rendering.budget_tokenizer_revision or None,
    )

    if rendering.image_rendering != "pixels":
        def count(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        return count

    from tabgym.data.images import IMAGE_PROMPT_TOKENS

    marker = re.compile(r"<image:[0-9a-f]{16}>")

    def count(text: str) -> int:
        # Each marker becomes one picture of IMAGE_PROMPT_TOKENS visual tokens.
        rest, markers = marker.subn("", text)
        return len(tokenizer(rest, add_special_tokens=False)["input_ids"]) + markers * IMAGE_PROMPT_TOKENS

    return count


@dataclass(frozen=True)
class MaterializationJobConfig:
    split_manifest_path: str
    split: str
    source_output_dir: str
    rendered_output_dir: str
    sampling: EpisodeSamplingConfig | None = None
    evaluation_sampling: EvaluationSamplingConfig | None = None
    rendering: RenderingConfig = RenderingConfig()
    shard_size: int = 10_000
    #: Packaged T4 corpus manifest. T4 tables have no registry entry, so when this
    #: is set the tables come from the corpus archive instead of the downloader.
    t4_corpus_manifest: str | None = None

    PATH_FIELDS: ClassVar[tuple[str, ...]] = (
        "split_manifest_path", "source_output_dir", "rendered_output_dir",
        "t4_corpus_manifest",
    )

    def validate(self) -> None:
        if not self.split_manifest_path or not self.source_output_dir or not self.rendered_output_dir:
            raise ValueError("materialization paths must be non-empty")
        if self.split not in {"train", "validation", "evaluation"}:
            raise ValueError("materialization split must be train, validation, or evaluation")
        if Path(self.source_output_dir).resolve() == Path(self.rendered_output_dir).resolve():
            raise ValueError("source and rendered artifacts require different directories")
        if self.shard_size < 1:
            raise ValueError("shard_size must be positive")
        if (self.sampling is None) == (self.evaluation_sampling is None):
            raise ValueError("materialization requires exactly one sampling protocol")
        if self.evaluation_sampling is not None and self.split != "evaluation":
            raise ValueError("fixed evaluation sampling requires the evaluation split")
        (self.sampling or self.evaluation_sampling).validate()
        self.rendering.validate()
        if self.rendering.image_rendering == "embedding" and not self.t4_corpus_manifest:
            raise ValueError("image_rendering 'embedding' needs t4_corpus_manifest")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MaterializationJobConfig:
        data = resolve_path_fields(dict(payload), cls.PATH_FIELDS)
        sampling_payload = data.get("sampling")
        if sampling_payload is not None:
            sampling_payload = dict(sampling_payload)
            sampling_payload["support_sizes"] = tuple(sampling_payload.get("support_sizes", ()))
            sampling_payload["support_size_weights"] = tuple(
                sampling_payload.get("support_size_weights", ())
            )
        data["sampling"] = (
            EpisodeSamplingConfig(**sampling_payload)
            if sampling_payload is not None else None
        )
        data["evaluation_sampling"] = (
            EvaluationSamplingConfig(**data["evaluation_sampling"])
            if data.get("evaluation_sampling") is not None else None
        )
        data["rendering"] = RenderingConfig(**data.get("rendering", {}))
        config = cls(**data)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> MaterializationJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("materialization configuration root must be an object")
        return cls.from_dict(payload)


def build_episode_artifacts(
    tables: Sequence[NormalizedTable],
    split_manifest: TableSplitManifest,
    config: MaterializationJobConfig,
    *,
    row_partitions=None,
) -> tuple[EpisodeManifest, RenderedExampleManifest]:
    config.validate()
    sampling = config.sampling or config.evaluation_sampling
    episodes = (
        sample_evaluation_corpus(
            tables, split_manifest, config.evaluation_sampling, split=config.split,
            row_partitions=row_partitions,
        )
        if config.evaluation_sampling is not None
        else sample_source_corpus(tables, split_manifest, config.sampling, split=config.split)
    )
    source_manifest = materialize_source_episodes(
        episodes,
        config.source_output_dir,
        split_manifest_id=split_manifest.manifest_id,
        episode_config_id=sampling.config_id,
        shard_size=config.shard_size,
    )
    render_tables = tables
    if config.rendering.image_rendering == "embedding":
        # Episodes are sampled from the untouched tables, so the manifest id
        # matches the one of the `img` and `noimg` renders.
        from tabgym.data.image_embeddings import embed_tables_for_render
        from tabgym.core.paths import resolve_artifact_path

        if not row_partitions:
            raise ValueError("the embedding render needs the train/test row partitions")
        corpus_dir = Path(resolve_artifact_path(config.t4_corpus_manifest)).parent
        render_tables = embed_tables_for_render(
            tables, corpus_dir, row_partitions,
            config.rendering.image_embedding_components,
        )
    rendered = render_training_corpus(
        render_tables, episodes, config.rendering,
        token_counter=build_token_counter(config.rendering),
    )
    rendered_manifest = materialize_rendered_examples(
        rendered,
        config.rendered_output_dir,
        source_episode_manifest_id=source_manifest.manifest_id,
        rendering_contract_id=config.rendering.contract_id,
        shard_size=config.shard_size,
    )
    return source_manifest, rendered_manifest


def run_materialization_job(
    config: MaterializationJobConfig,
    *,
    table_loader=None,
) -> tuple[EpisodeManifest, RenderedExampleManifest]:
    """Build the episodes and prompts of one config.

    The tables come from the packaged corpus of `t4_corpus_manifest`. A config
    with no corpus manifest reads its tables from the dataset registry, unless
    the caller gives a `table_loader`.
    """

    config.validate()
    split_manifest = load_typed_json(config.split_manifest_path, TableSplitManifest.from_dict)
    if config.t4_corpus_manifest:
        from tabgym.data.t4.tables import t4_table_loader

        table_loader = t4_table_loader(config.t4_corpus_manifest)
    elif table_loader is None:
        from tabgym.data.registry_tables import load_manifest_tables

        table_loader = load_manifest_tables
    tables = table_loader(split_manifest, split=config.split)
    # Populated by the loader only for a corpus that ships a predefined split.
    partitions = getattr(table_loader, "row_partitions", None) or None
    return build_episode_artifacts(tables, split_manifest, config, row_partitions=partitions)
