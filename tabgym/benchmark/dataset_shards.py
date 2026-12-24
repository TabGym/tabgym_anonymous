"""Datasets of one evaluation cell that a second process scores from the end.

The main evaluation (`run_evaluation_job`) scores the datasets of a cell in
corpus order. A shard process (`run_evaluation_shard`, `tabgym
evaluate-shard`) scores the same cell from the last dataset back, on another
GPU, and writes each finished dataset to `<cell>/shards/`. When the main
evaluation reaches such a dataset, it takes the rows and does not score it.
The two meet in the middle, and the cell completes as one evaluation with
the same identity, resume rules and prediction rows.

Both processes also share the dataset where they meet. Each process writes
the rows of each chunk to its own part file. The main evaluation takes its
chunks from the start of the episodes that are left, and the shard takes its
chunks from the end. Before each chunk, a process reads all part files and
skips the episodes that they hold. Thus no GPU waits while another GPU scores
the last dataset. At most one chunk at the meeting point gets two scores.

Files in `<cell>/shards/` (dataset ids made safe for a file name):

- `<dataset>.<evaluation_id>.rows.jsonl`: the rows of a finished dataset in
  corpus order. The writer renames it into place, so it is whole or absent.
- `<dataset>.<evaluation_id>.<owner>.part.jsonl`: the rows of each chunk that
  `owner` scored, appended after each chunk. A line that a crash cut is skipped.
- `<dataset>.<owner>.claim`: a process scores the dataset now. The process
  touches it after each chunk; a claim older than STALE_CLAIM_SECONDS is dead.

The main evaluation looks at the directory only if it exists, so a cell
without a shard runs as before.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

SHARD_DIR = "shards"
MAIN_OWNER = "main"
#: A claim not touched for this long belongs to a process that stopped.
STALE_CLAIM_SECONDS = 3600.0


def _safe(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", dataset_id)


def shard_dir(output_dir: Path) -> Path:
    return Path(output_dir) / SHARD_DIR


def active(output_dir: Path) -> bool:
    """True when the cell has a shard directory."""

    return shard_dir(output_dir).is_dir()


def rows_path(output_dir: Path, dataset_id: str, evaluation_id: str) -> Path:
    return shard_dir(output_dir) / f"{_safe(dataset_id)}.{evaluation_id}.rows.jsonl"


def claim_path(output_dir: Path, dataset_id: str, owner: str) -> Path:
    return shard_dir(output_dir) / f"{_safe(dataset_id)}.{_safe(owner)}.claim"


def claim(output_dir: Path, dataset_id: str, owner: str) -> Path:
    """Write or refresh the claim of `owner` on a dataset."""

    path = claim_path(output_dir, dataset_id, owner)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def release(output_dir: Path, dataset_id: str, owner: str) -> None:
    claim_path(output_dir, dataset_id, owner).unlink(missing_ok=True)


def live_claims(output_dir: Path, dataset_id: str, *, now: float | None = None) -> list[str]:
    """Owners with a claim on the dataset that is younger than STALE_CLAIM_SECONDS."""

    now = time.time() if now is None else now
    prefix = f"{_safe(dataset_id)}."
    owners = []
    for path in shard_dir(output_dir).glob(f"{prefix}*.claim"):
        try:
            age = now - path.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < STALE_CLAIM_SECONDS:
            owners.append(path.name[len(prefix):-len(".claim")])
    return owners


def read_rows(output_dir: Path, dataset_id: str, evaluation_id: str,
              episode_ids: Sequence[str]) -> list[dict[str, Any]] | None:
    """The finished rows of a dataset, or None if no whole file for these episodes exists."""

    path = rows_path(output_dir, dataset_id, evaluation_id)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if [row.get("episode_id") for row in rows] != list(episode_ids):
        raise ValueError(f"shard rows of {dataset_id} do not match its episodes: {path}")
    return rows


def write_rows(output_dir: Path, dataset_id: str, evaluation_id: str,
               rows: Sequence[dict[str, Any]]) -> Path:
    """Write the rows of a finished dataset in one rename."""

    from tabgym.core.ids import canonical_json

    path = rows_path(output_dir, dataset_id, evaluation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def part_path(output_dir: Path, dataset_id: str, evaluation_id: str, owner: str) -> Path:
    return shard_dir(output_dir) / f"{_safe(dataset_id)}.{evaluation_id}.{_safe(owner)}.part.jsonl"


def append_part(output_dir: Path, dataset_id: str, evaluation_id: str, owner: str,
                rows: Sequence[dict[str, Any]]) -> Path:
    """Append the rows of one chunk to the part file of `owner`."""

    from tabgym.core.ids import canonical_json

    path = part_path(output_dir, dataset_id, evaluation_id, owner)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical_json(row) + "\n" for row in rows)
    with path.open("ab") as handle:
        if handle.tell() > 0:
            with path.open("rb") as tail:
                tail.seek(-1, os.SEEK_END)
                if tail.read(1) != b"\n":
                    # A crash cut the last line; the next row starts on a new line.
                    text = "\n" + text
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return path


def read_parts(output_dir: Path, dataset_id: str, evaluation_id: str, episode_ids: Sequence[str],
               *, exclude_owner: str | None = None) -> dict[str, dict[str, Any]]:
    """The rows in the part files of a dataset, by episode id; the first row of an episode wins."""

    wanted = set(episode_ids)
    excluded = None if exclude_owner is None else part_path(output_dir, dataset_id, evaluation_id,
                                                            exclude_owner).name
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(shard_dir(output_dir).glob(f"{_safe(dataset_id)}.{evaluation_id}.*.part.jsonl")):
        if path.name == excluded:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            episode_id = row.get("episode_id") if isinstance(row, dict) else None
            if episode_id in wanted and episode_id not in rows:
                rows[episode_id] = row
    return rows


def remove_parts(output_dir: Path, dataset_id: str, evaluation_id: str) -> None:
    """Remove the part files of a dataset after its rows are committed."""

    for path in shard_dir(output_dir).glob(f"{_safe(dataset_id)}.{evaluation_id}.*.part.jsonl"):
        path.unlink(missing_ok=True)
