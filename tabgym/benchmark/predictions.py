"""Immutable row-level prediction artifacts, separated from metric aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from collections.abc import Iterable, Iterator

from tabgym.core.artifacts import load_typed_json, write_json_atomic
from tabgym.core.ids import canonical_json, stable_id


@dataclass(frozen=True)
class PredictionManifest:
    evaluation_id: str
    training_job_id: str
    eval_manifest_id: str
    relative_path: str
    sha256: str
    prediction_count: int
    table_count: int
    format_version: str = "prediction-rows-v1"

    def validate(self) -> None:
        if not all((self.evaluation_id, self.training_job_id, self.eval_manifest_id,
                    self.relative_path, self.sha256)):
            raise ValueError("prediction manifest identity fields cannot be empty")
        if self.prediction_count < 1 or self.table_count < 1:
            raise ValueError("prediction artifact cannot be empty")

    @property
    def manifest_id(self) -> str:
        self.validate()
        return stable_id("predictions", asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return {"manifest_id": self.manifest_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PredictionManifest:
        data = dict(payload)
        expected = data.pop("manifest_id", None)
        manifest = cls(**data)
        manifest.validate()
        if expected != manifest.manifest_id:
            raise ValueError("prediction manifest identity mismatch")
        return manifest


def materialize_prediction_rows(
    rows: Iterable[dict[str, Any]], output_dir: str | Path, *,
    evaluation_id: str, training_job_id: str, eval_manifest_id: str,
) -> PredictionManifest:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    episode_ids: set[str] = set()
    table_ids: set[str] = set()
    prediction_count = 0
    descriptor, temporary_name = tempfile.mkstemp(
        dir=root, prefix=".predictions.", suffix=".jsonl.tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            for row in rows:
                episode_id = row.get("episode_id")
                if not episode_id or episode_id in episode_ids:
                    raise ValueError("prediction rows require unique episode IDs")
                table_id = row.get("table_id")
                if not table_id:
                    raise ValueError("prediction rows require table IDs")
                episode_ids.add(str(episode_id))
                table_ids.add(str(table_id))
                encoded = (canonical_json(row) + "\n").encode("utf-8")
                handle.write(encoded)
                digest.update(encoded)
                prediction_count += 1
            handle.flush()
            os.fsync(handle.fileno())
        if prediction_count == 0:
            raise ValueError("cannot materialize an empty prediction artifact")
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    manifest = PredictionManifest(
        evaluation_id=evaluation_id,
        training_job_id=training_job_id,
        eval_manifest_id=eval_manifest_id,
        relative_path="predictions.jsonl",
        sha256=digest.hexdigest(),
        prediction_count=prediction_count,
        table_count=len(table_ids),
    )
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = load_typed_json(manifest_path, PredictionManifest.from_dict)
        if existing != manifest:
            temporary.unlink(missing_ok=True)
            raise FileExistsError(f"incompatible predictions already exist at {root}")
        temporary.unlink(missing_ok=True)
        for _ in iter_prediction_rows(root, existing):
            pass
        return existing
    os.replace(temporary, root / manifest.relative_path)
    write_json_atomic(manifest_path, manifest.to_dict())
    return manifest


def load_prediction_manifest(output_dir: str | Path) -> PredictionManifest:
    return load_typed_json(Path(output_dir) / "manifest.json", PredictionManifest.from_dict)


def iter_prediction_rows(
    output_dir: str | Path, manifest: PredictionManifest | None = None,
) -> Iterator[dict[str, Any]]:
    root = Path(output_dir)
    resolved = manifest or load_prediction_manifest(root)
    prediction_path = root / resolved.relative_path
    digest = sha256()
    with prediction_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != resolved.sha256:
        raise ValueError("prediction artifact checksum mismatch")
    seen: set[str] = set()
    count = 0
    with prediction_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            episode_id = row.get("episode_id")
            if not episode_id or episode_id in seen:
                raise ValueError("prediction artifact contains invalid episode identities")
            seen.add(episode_id)
            count += 1
            yield row
    if count != resolved.prediction_count:
        raise ValueError("prediction artifact row count mismatch")
