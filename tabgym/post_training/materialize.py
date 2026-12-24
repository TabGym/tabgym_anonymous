"""Immutable rendered-example artifacts consumed directly by TRL stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Iterator

from tabgym.core.artifacts import jsonl_lines as _jsonl_lines
from tabgym.core.artifacts import file_sha256, forked_map, load_typed_json, read_shard, write_json_atomic, write_text_atomic
from tabgym.data.materialize import EpisodeShard
from tabgym.core.ids import canonical_json, stable_id
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample


@dataclass(frozen=True)
class RenderedExampleManifest:
    source_episode_manifest_id: str
    rendering_contract_id: str
    trace_manifest_id: str | None
    shards: tuple[EpisodeShard, ...]
    example_count: int
    classification_count: int
    regression_count: int
    reasoning_count: int
    format_version: str = "rendered-examples-v1"
    #: Set on a re-rendering that kept a strict subset of a source episode set:
    #: the id of that full set. The subset's own source id is synthetic, so this
    #: is what lets a reference pool or a trainer built on the full set accept
    #: the corpus, checking episode membership rather than set identity.
    parent_source_episode_manifest_id: str | None = None

    def validate(self) -> None:
        if not self.source_episode_manifest_id or not self.rendering_contract_id:
            raise ValueError("rendered manifest requires source and rendering identities")
        if self.parent_source_episode_manifest_id == self.source_episode_manifest_id:
            raise ValueError("a corpus is not a subset of its own source episode set")
        if not self.shards or self.example_count < 1:
            raise ValueError("rendered manifest cannot be empty")
        if sum(shard.episode_count for shard in self.shards) != self.example_count:
            raise ValueError("rendered shard counts do not match total")
        if self.classification_count + self.regression_count != self.example_count:
            raise ValueError("rendered task counts do not match total")
        if not 0 <= self.reasoning_count <= self.example_count:
            raise ValueError("invalid rendered reasoning count")

    @property
    def manifest_id(self) -> str:
        payload = asdict(self)
        # Absent from the hash at its default so every corpus written before the
        # field existed keeps its id.
        if payload["parent_source_episode_manifest_id"] is None:
            payload.pop("parent_source_episode_manifest_id")
        return stable_id("rendered-corpus", payload)

    def to_dict(self) -> dict[str, Any]:
        payload = {"manifest_id": self.manifest_id, **asdict(self)}
        if payload["parent_source_episode_manifest_id"] is None:
            payload.pop("parent_source_episode_manifest_id")
        return payload

    def covers_source(self, source_episode_manifest_id: str) -> bool:
        """Whether this corpus renders that episode set, or a declared subset of it."""

        return source_episode_manifest_id in (
            self.source_episode_manifest_id, self.parent_source_episode_manifest_id,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RenderedExampleManifest:
        data = dict(payload)
        expected = data.pop("manifest_id", None)
        data.setdefault("parent_source_episode_manifest_id", None)
        data["shards"] = tuple(EpisodeShard(**shard) for shard in data["shards"])
        manifest = cls(**data)
        manifest.validate()
        if expected != manifest.manifest_id:
            raise ValueError("rendered manifest identity mismatch")
        return manifest


def materialize_rendered_examples(
    examples: Iterable[RenderedTrainingExample],
    output_dir: str | Path,
    *,
    source_episode_manifest_id: str,
    rendering_contract_id: str,
    trace_manifest_id: str | None = None,
    shard_size: int = 10_000,
    parent_source_episode_manifest_id: str | None = None,
) -> RenderedExampleManifest:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    records = list(examples)
    if not records:
        raise ValueError("cannot materialize an empty rendered corpus")
    for example in records:
        example.validate()
        if example.rendering_contract_id != rendering_contract_id:
            raise ValueError("example rendering contract does not match artifact contract")
    if len({example.source_episode.episode_id for example in records}) != len(records):
        raise ValueError("rendered corpus contains duplicate source episode IDs")

    payloads: list[tuple[EpisodeShard, str]] = []
    for index, start in enumerate(range(0, len(records), shard_size)):
        batch = records[start:start + shard_size]
        text = "".join(canonical_json(example.to_dict()) + "\n" for example in batch)
        name = f"rendered-{index:05d}.jsonl"
        payloads.append((
            EpisodeShard(name, sha256(text.encode("utf-8")).hexdigest(), len(batch)), text
        ))

    classification_count = sum(
        example.source_episode.task_type == TaskType.CLASSIFICATION for example in records
    )
    manifest = RenderedExampleManifest(
        source_episode_manifest_id=source_episode_manifest_id,
        rendering_contract_id=rendering_contract_id,
        trace_manifest_id=trace_manifest_id,
        parent_source_episode_manifest_id=parent_source_episode_manifest_id,
        shards=tuple(shard for shard, _ in payloads),
        example_count=len(records),
        classification_count=classification_count,
        regression_count=len(records) - classification_count,
        reasoning_count=sum(example.reasoning_completion is not None for example in records),
    )
    manifest.validate()

    root = Path(output_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = load_typed_json(manifest_path, RenderedExampleManifest.from_dict)
        if existing != manifest:
            raise FileExistsError(f"incompatible rendered artifact already exists at {root}")
        # The manifests agree, so the records agree; only the files on disk
        # can differ, and their hashes say so without a parse of every record.
        for shard in existing.shards:
            if file_sha256(root / shard.relative_path) != shard.sha256:
                raise ValueError(f"rendered shard checksum mismatch: {shard.relative_path}")
        return existing

    root.mkdir(parents=True, exist_ok=True)
    for shard, text in payloads:
        write_text_atomic(root / shard.relative_path, text)
    write_json_atomic(manifest_path, manifest.to_dict())
    return manifest


def load_rendered_manifest(output_dir: str | Path) -> RenderedExampleManifest:
    from tabgym.data.label_guard import refuse_uncorrected_render

    manifest = load_typed_json(Path(output_dir) / "manifest.json", RenderedExampleManifest.from_dict)
    refuse_uncorrected_render(manifest.manifest_id, output_dir)
    return manifest


#: The state that the forked shard readers of ``load_rendered_examples`` inherit.
_SHARD_STATE: dict[str, Any] = {}


def _read_rendered_shard(index: int) -> list[RenderedTrainingExample]:
    """The examples of one shard, after the checks of its checksum and its count."""

    root, shard = _SHARD_STATE["root"], _SHARD_STATE["shards"][index]
    content = read_shard(root / shard.relative_path)
    if sha256(content).hexdigest() != shard.sha256:
        raise ValueError(f"rendered shard checksum mismatch: {shard.relative_path}")
    lines = _jsonl_lines(content)
    if len(lines) != shard.episode_count:
        raise ValueError(f"rendered shard count mismatch: {shard.relative_path}")
    return [RenderedTrainingExample.from_dict(json.loads(line)) for line in lines]


def load_rendered_examples(
    output_dir: str | Path,
    manifest: RenderedExampleManifest | None = None,
    workers: int | None = None,
) -> list[RenderedTrainingExample]:
    """Every example of a rendered artifact, in shard order, with the checks of ``iter_rendered_examples``.

    The shards are read and parsed in forked worker processes, one shard per
    task. One process reads about 400 long prompts a second, so the max-k
    corpus of 256,000 prompts took about 25 minutes. TABGYM_LOAD_WORKERS sets
    the worker count (1 reads in this process).

    Each rank of a multi-GPU run reads the corpus, and each worker holds one
    parsed shard (about 3 GB for a max-k shard). The ranks of one node
    together use 32 workers at most: with 26 workers for each of 4 ranks, a
    job with 400 GB lost workers to the memory limit of its node (2026-12-05).
    """

    import os

    root = Path(output_dir)
    resolved = manifest or load_rendered_manifest(root)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1))
    limit = 64 if ranks == 1 else max(1, 32 // ranks)
    workers = workers or int(os.environ.get(
        "TABGYM_LOAD_WORKERS", min(max(1, available // ranks), limit, len(resolved.shards))))
    if workers <= 1 or len(resolved.shards) <= 1:
        return list(iter_rendered_examples(root, resolved))
    _SHARD_STATE.update(root=root, shards=list(resolved.shards))
    examples: list[RenderedTrainingExample] = []
    try:
        for part in forked_map(_read_rendered_shard, range(len(resolved.shards)), workers):
            examples.extend(part)
    finally:
        _SHARD_STATE.clear()
    seen: set[str] = set()
    for example in examples:
        episode_id = example.source_episode.episode_id
        if episode_id in seen:
            raise ValueError(f"duplicate source episode in rendered artifact: {episode_id}")
        seen.add(episode_id)
    if len(examples) != resolved.example_count:
        raise ValueError("loaded rendered count does not match manifest")
    return examples


def iter_rendered_examples(
    output_dir: str | Path,
    manifest: RenderedExampleManifest | None = None,
) -> Iterator[RenderedTrainingExample]:
    root = Path(output_dir)
    resolved = manifest or load_rendered_manifest(root)
    count = 0
    seen: set[str] = set()
    for shard in resolved.shards:
        content = read_shard(root / shard.relative_path)
        if sha256(content).hexdigest() != shard.sha256:
            raise ValueError(f"rendered shard checksum mismatch: {shard.relative_path}")
        lines = _jsonl_lines(content)
        if len(lines) != shard.episode_count:
            raise ValueError(f"rendered shard count mismatch: {shard.relative_path}")
        for line in lines:
            example = RenderedTrainingExample.from_dict(json.loads(line))
            episode_id = example.source_episode.episode_id
            if episode_id in seen:
                raise ValueError(f"duplicate source episode in rendered artifact: {episode_id}")
            seen.add(episode_id)
            count += 1
            yield example
    if count != resolved.example_count:
        raise ValueError("loaded rendered count does not match manifest")
