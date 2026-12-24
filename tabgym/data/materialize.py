"""Atomic, sharded persistence for immutable source episodes."""

from __future__ import annotations

from tabgym.core.artifacts import read_shard

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Iterator

from tabgym.core.artifacts import jsonl_lines as _jsonl_lines
from tabgym.core.artifacts import load_typed_json, write_json_atomic, write_text_atomic
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.ids import canonical_json, stable_id
from tabgym.core.targets import TaskType


@dataclass(frozen=True)
class EpisodeShard:
    relative_path: str
    sha256: str
    episode_count: int


@dataclass(frozen=True)
class EpisodeManifest:
    split_manifest_id: str
    episode_config_id: str
    shards: tuple[EpisodeShard, ...]
    episode_count: int
    classification_count: int
    regression_count: int
    format_version: str = "source-episodes-v1"

    def validate(self) -> None:
        if not self.split_manifest_id or not self.episode_config_id:
            raise ValueError("episode manifest requires split and configuration identities")
        if not self.shards:
            raise ValueError("episode manifest requires at least one shard")
        if len({shard.relative_path for shard in self.shards}) != len(self.shards):
            raise ValueError("episode manifest contains duplicate shard paths")
        if any(shard.episode_count < 1 or len(shard.sha256) != 64 for shard in self.shards):
            raise ValueError("episode manifest contains invalid shard metadata")
        if sum(shard.episode_count for shard in self.shards) != self.episode_count:
            raise ValueError("episode manifest shard counts do not match total")
        if self.classification_count + self.regression_count != self.episode_count:
            raise ValueError("episode manifest task counts do not match total")

    @property
    def manifest_id(self) -> str:
        return stable_id("episodes", asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return {"manifest_id": self.manifest_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EpisodeManifest:
        data = dict(payload)
        expected_id = data.pop("manifest_id", None)
        data["shards"] = tuple(EpisodeShard(**shard) for shard in data["shards"])
        manifest = cls(**data)
        manifest.validate()
        if expected_id != manifest.manifest_id:
            raise ValueError("episode manifest identity mismatch")
        return manifest


def _serialize_shard(episodes: list[SourceEpisode]) -> tuple[str, str]:
    text = "".join(canonical_json(episode.to_dict()) + "\n" for episode in episodes)
    return text, sha256(text.encode("utf-8")).hexdigest()


def materialize_source_episodes(
    episodes: Iterable[SourceEpisode],
    output_dir: str | Path,
    *,
    split_manifest_id: str,
    episode_config_id: str,
    shard_size: int = 10_000,
) -> EpisodeManifest:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    records = list(episodes)
    if not records:
        raise ValueError("cannot materialize an empty episode corpus")
    if len({episode.episode_id for episode in records}) != len(records):
        raise ValueError("episode corpus contains duplicate episode IDs")
    if any(episode.split_manifest_id != split_manifest_id for episode in records):
        raise ValueError("episode split identity does not match the requested manifest")

    root = Path(output_dir)
    shard_payloads: list[tuple[EpisodeShard, str]] = []
    for index, start in enumerate(range(0, len(records), shard_size)):
        batch = records[start:start + shard_size]
        relative_path = f"episodes-{index:05d}.jsonl"
        text, digest = _serialize_shard(batch)
        shard_payloads.append((EpisodeShard(relative_path, digest, len(batch)), text))

    classification_count = sum(ep.task_type == TaskType.CLASSIFICATION for ep in records)
    regression_count = len(records) - classification_count
    manifest = EpisodeManifest(
        split_manifest_id=split_manifest_id,
        episode_config_id=episode_config_id,
        shards=tuple(shard for shard, _ in shard_payloads),
        episode_count=len(records),
        classification_count=classification_count,
        regression_count=regression_count,
    )
    manifest.validate()

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = load_typed_json(manifest_path, EpisodeManifest.from_dict)
        if existing != manifest:
            raise FileExistsError(f"incompatible episode artifact already exists at {root}")
        list(iter_source_episodes(root, existing))  # verify before reuse
        return existing

    root.mkdir(parents=True, exist_ok=True)
    for shard, text in shard_payloads:
        write_text_atomic(root / shard.relative_path, text)
    write_json_atomic(manifest_path, manifest.to_dict())
    return manifest


def load_episode_manifest(output_dir: str | Path) -> EpisodeManifest:
    return load_typed_json(Path(output_dir) / "manifest.json", EpisodeManifest.from_dict)


def iter_source_episodes(
    output_dir: str | Path,
    manifest: EpisodeManifest | None = None,
) -> Iterator[SourceEpisode]:
    root = Path(output_dir)
    resolved = manifest or load_episode_manifest(root)
    seen: set[str] = set()
    count = 0
    task_counts = {TaskType.CLASSIFICATION: 0, TaskType.REGRESSION: 0}
    for shard in resolved.shards:
        path = root / shard.relative_path
        content = read_shard(path)
        if sha256(content).hexdigest() != shard.sha256:
            raise ValueError(f"episode shard checksum mismatch: {shard.relative_path}")
        lines = _jsonl_lines(content)
        if len(lines) != shard.episode_count:
            raise ValueError(f"episode shard count mismatch: {shard.relative_path}")
        for line in lines:
            import json

            episode = SourceEpisode.from_dict(json.loads(line))
            if episode.episode_id in seen:
                raise ValueError(f"duplicate episode ID while reading: {episode.episode_id}")
            seen.add(episode.episode_id)
            count += 1
            task_counts[episode.task_type] += 1
            yield episode
    if count != resolved.episode_count:
        raise ValueError("loaded episode count does not match manifest")
    if task_counts[TaskType.CLASSIFICATION] != resolved.classification_count:
        raise ValueError("loaded classification count does not match manifest")
    if task_counts[TaskType.REGRESSION] != resolved.regression_count:
        raise ValueError("loaded regression count does not match manifest")
