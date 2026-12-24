"""File format for teacher log-probabilities used by answer distillation.

A scoring stage writes the files. The trainer reads them. The module has no
torch import.

A store directory holds `manifest.json` and shard files named
`shard-00000.jsonl`. A shard line has one episode with these keys:
corpus_index, rendered_id, episode_id, candidate_token_ids,
answer_positions and logprobs. `logprobs[p][c]` is the log-softmax over the
candidates at answer position p, at temperature 1.

The module uses only the standard library and runs on Python 3.9, so the
Cluster login node can run it as a script:

    python3 tabgym/post_training/teacher_logprobs.py verify DIR [--state FILE] [--repair]
    python3 tabgym/post_training/teacher_logprobs.py summarize DIR

`verify` compares the sha256 of each registered shard with its manifest
entry. `summarize` writes `corpus-entropy.json` in the store.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path

TEACHER_MANIFEST = "manifest.json"
MANIFEST_LOCK = "manifest.lock"
CORPUS_ENTROPY = "corpus-entropy.json"
#: The temperatures of the entropy summary of `summarize`.
SUMMARY_TEMPERATURES = (1.0, 2.0)
#: The note of `teacher_trained_on_corpus` for the 9B teacher of the 256k corpus.
TEACHER_TRAINED_NOTE = (
    "The 9B teacher trained one epoch on these episodes, so its distribution "
    "on them is a distribution on its own training data."
)


class _Unknown:
    """The value of a manifest field that an older manifest does not have."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return "unknown"


UNKNOWN = _Unknown()
#: The supervision fields. A manifest written before 2026-11-09 has none of them.
SUPERVISION_FIELDS = ("answer_weighting", "loss_mode", "support_loss_sizes", "system_prompt")


@dataclass
class TeacherManifest:
    teacher_job_id: str
    teacher_run: str
    adapter_sha256: str
    corpus_manifest_id: str
    rendering_contract_id: str
    prompt_format: str
    max_length: int
    transformers_version: str
    # Each entry has "path", "start", "end" (exclusive) and "sha256".
    shards: list[dict]
    # The supervision of the student rows that the teacher scored. A field
    # that an older manifest does not have is UNKNOWN, and to_dict leaves it
    # out, so a manifest keeps the keys that it had.
    answer_weighting: object = UNKNOWN
    loss_mode: object = UNKNOWN
    support_loss_sizes: object = UNKNOWN
    system_prompt: object = UNKNOWN
    #: True if the teacher trained on the episodes of the corpus.
    teacher_trained_on_corpus: object = UNKNOWN
    teacher_note: object = UNKNOWN

    def to_dict(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not UNKNOWN}

    @classmethod
    def from_dict(cls, data: dict) -> TeacherManifest:
        names = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"teacher manifest has unknown fields {unknown}")
        return cls(**data)


def write_shard(out_dir: Path, index: int, rows: list[dict]) -> dict:
    """Write one shard file and return its manifest entry.

    The rows must have consecutive corpus indexes in increasing order.
    """
    if not rows:
        raise ValueError("a teacher shard needs at least one row")
    start = rows[0]["corpus_index"]
    for offset, item in enumerate(rows):
        if item["corpus_index"] != start + offset:
            raise ValueError(f"teacher shard rows are not consecutive at {item['corpus_index']}")
    name = f"shard-{index:05d}.jsonl"
    content = "".join(json.dumps(item, sort_keys=True) + "\n" for item in rows).encode()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    # A reader never sees half a shard: the content goes to a temporary file
    # in the same directory, and os.replace is atomic.
    temporary = root / f".{name}.{os.getpid()}.tmp"
    temporary.write_bytes(content)
    os.replace(temporary, root / name)
    return {
        "path": name,
        "start": start,
        "end": start + len(rows),
        "sha256": sha256(content).hexdigest(),
    }


class TeacherStore:
    """Read access to the teacher rows of one store directory."""

    def __init__(self, manifest: TeacherManifest, rows: dict[int, dict], root: Path | None = None) -> None:
        self.manifest = manifest
        self._rows = rows
        self.root = root

    def reopen(self) -> TeacherStore:
        """Return the store opened again from its directory.

        A store without a directory returns itself.
        """
        if self.root is None:
            return self
        return TeacherStore.open(self.root)

    @classmethod
    def open(cls, out_dir: Path) -> TeacherStore:
        root = Path(out_dir)
        manifest = TeacherManifest.from_dict(json.loads((root / TEACHER_MANIFEST).read_text()))
        rows: dict[int, dict] = {}
        for shard in manifest.shards:
            content = (root / shard["path"]).read_bytes()
            if sha256(content).hexdigest() != shard["sha256"]:
                raise ValueError(f"teacher shard checksum mismatch: {shard['path']}")
            lines = [line for line in content.decode().splitlines() if line.strip()]
            if len(lines) != shard["end"] - shard["start"]:
                raise ValueError(f"teacher shard count mismatch: {shard['path']}")
            for line in lines:
                item = json.loads(line)
                rows[item["corpus_index"]] = item
        return cls(manifest, rows, root)

    def coverage(self) -> int:
        """Return the largest end such that [0, end) has no gap."""
        end = 0
        for shard in sorted(self.manifest.shards, key=lambda s: s["start"]):
            if shard["start"] > end:
                break
            end = max(end, shard["end"])
        return end

    def get(self, corpus_index: int) -> dict | None:
        return self._rows.get(corpus_index)

    def require(self, start: int, end: int) -> None:
        """Raise ValueError that names the first index in [start, end) with no row."""
        for index in range(start, end):
            if index not in self._rows:
                raise ValueError(f"teacher log-probabilities are missing corpus index {index}")


def check_manifest(
    store: TeacherStore,
    *,
    teacher_job_id: str,
    corpus_manifest_id: str,
    rendering_contract_id: str,
    prompt_format: str,
    max_length: int,
    supervision: dict | None = None,
) -> None:
    """Raise ValueError if the store does not match the expected training setup.

    `supervision` maps each name of SUPERVISION_FIELDS to the value of the
    job. If the manifest does not have a supervision field, the function
    prints a warning and accepts the store: the manifests of the first teacher
    pass have no supervision fields.
    """
    expected = {
        "teacher_job_id": teacher_job_id,
        "corpus_manifest_id": corpus_manifest_id,
        "rendering_contract_id": rendering_contract_id,
        "prompt_format": prompt_format,
        "max_length": max_length,
    }
    for name, value in expected.items():
        found = getattr(store.manifest, name)
        if found != value:
            raise ValueError(f"teacher store {name} is {found!r}, expected {value!r}")
    for name, value in (supervision or {}).items():
        if name not in SUPERVISION_FIELDS:
            raise ValueError(f"{name} is not a supervision field of the teacher manifest")
        found = getattr(store.manifest, name)
        if found is UNKNOWN:
            print(f"teacher store: WARNING: the manifest does not record {name}; "
                  f"the job has {value!r}", flush=True)
            continue
        if _normal(found) != _normal(value):
            raise ValueError(f"teacher store {name} is {found!r}, expected {value!r}")


def _normal(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def candidate_entropy(rows: Iterable[dict]) -> float:
    """Return the mean entropy in nats of the query-position distribution.

    The query position is the last position of each row.
    """
    total = 0.0
    count = 0
    for item in rows:
        total -= sum(math.exp(lp) * lp for lp in item["logprobs"][-1])
        count += 1
    if count == 0:
        raise ValueError("candidate_entropy needs at least one row")
    return total / count



def _entropy(logprobs: list[float], temperature: float) -> float:
    """Return the entropy in nats of softmax(logprobs / temperature)."""
    scaled = [value / temperature for value in logprobs]
    top = max(scaled)
    weights = [math.exp(value - top) for value in scaled]
    total = sum(weights)
    return -sum((w / total) * math.log(w / total) for w in weights if w > 0)


def _read_manifest(root: Path) -> dict:
    return json.loads((root / TEACHER_MANIFEST).read_text())


def _write_json_atomic(path: Path, data: dict) -> None:
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def manifest_lock(out_dir: Path, *, timeout: float = 600.0, stale: float = 300.0) -> Iterator[None]:
    """Hold the manifest lock of a store directory.

    The lock is a directory, because mkdir is atomic on NFS and flock is not
    reliable across hosts. The function removes a lock older than `stale`
    seconds: a writer holds the lock only while it reads and writes the
    manifest.
    """

    lock = Path(out_dir) / MANIFEST_LOCK
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > stale:
                try:
                    lock.rmdir()
                except OSError:
                    pass
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"teacher store {out_dir}: the manifest lock stays held")
            time.sleep(0.5)
    try:
        yield
    finally:
        try:
            lock.rmdir()
        except FileNotFoundError:
            pass


def verify_store(out_dir: Path, *, state: Path | None = None, repair: bool = False) -> list[str]:
    """Compare the sha256 of each registered shard with its manifest entry.

    The function returns the paths of the bad shards: a shard with a missing
    file or with a different sha256. With `state`, the function reads the
    (path, sha256) pairs that an earlier call verified, checks only the
    other shards and adds the good ones to the state file. With `repair`,
    the function removes the manifest entry of each bad shard under the
    manifest lock, so that a sweep job scores the shard again. It removes an
    entry only if the entry still has the sha256 that the check read.
    """
    root = Path(out_dir)
    verified: dict[str, str] = {}
    if state is not None and Path(state).exists():
        verified = json.loads(Path(state).read_text()).get("verified", {})
    entries = _read_manifest(root)["shards"]
    bad: dict[str, str] = {}
    for entry in entries:
        name, digest = entry["path"], entry["sha256"]
        if verified.get(name) == digest:
            continue
        path = root / name
        if path.exists() and _file_sha256(path) == digest:
            verified[name] = digest
        else:
            bad[name] = digest
            verified.pop(name, None)
    if repair and bad:
        with manifest_lock(root):
            data = _read_manifest(root)
            data["shards"] = [
                entry for entry in data["shards"] if bad.get(entry["path"]) != entry["sha256"]
            ]
            _write_json_atomic(root / TEACHER_MANIFEST, data)
    if state is not None:
        Path(state).parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(Path(state), {"store": str(root), "verified": verified})
    return sorted(bad)


def _coverage(entries: list[dict]) -> int:
    end = 0
    for shard in sorted(entries, key=lambda s: s["start"]):
        if shard["start"] > end:
            break
        end = max(end, shard["end"])
    return end


def summarize_store(out_dir: Path) -> dict:
    """Write `corpus-entropy.json` for the covered range of a store and return it.

    The covered range is [0, coverage). The file has the mean candidate
    entropy at each temperature of SUMMARY_TEMPERATURES, for the query
    position (the last position of each row) and for all positions. The
    function reads one shard at a time and checks the sha256 of each shard.
    """
    root = Path(out_dir)
    manifest = _read_manifest(root)
    coverage = _coverage(manifest["shards"])
    if coverage == 0:
        raise ValueError(f"teacher store {root} covers no corpus index")
    query = {t: 0.0 for t in SUMMARY_TEMPERATURES}
    every = {t: 0.0 for t in SUMMARY_TEMPERATURES}
    rows = 0
    positions = 0
    seen = set()
    for entry in sorted(manifest["shards"], key=lambda s: s["start"]):
        if entry["start"] >= coverage:
            continue
        content = (root / entry["path"]).read_bytes()
        if sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"teacher shard checksum mismatch: {entry['path']}")
        for line in content.decode().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            index = item["corpus_index"]
            if index >= coverage or index in seen:
                continue
            seen.add(index)
            rows += 1
            for temperature in SUMMARY_TEMPERATURES:
                values = [_entropy(lp, temperature) for lp in item["logprobs"]]
                query[temperature] += values[-1]
                every[temperature] += sum(values)
            positions += len(item["logprobs"])
    if rows != coverage:
        raise ValueError(f"teacher store {root} has {rows} rows in [0, {coverage})")
    summary = {
        "covered_range": [0, coverage],
        "rows": rows,
        "positions": positions,
        "teacher_job_id": manifest.get("teacher_job_id"),
        "adapter_sha256": manifest.get("adapter_sha256"),
        "corpus_manifest_id": manifest.get("corpus_manifest_id"),
        "query_entropy": {f"T={t:g}": query[t] / rows for t in SUMMARY_TEMPERATURES},
        "all_positions_entropy": {f"T={t:g}": every[t] / positions for t in SUMMARY_TEMPERATURES},
        "teacher_trained_on_corpus": True,
        "teacher_note": TEACHER_TRAINED_NOTE,
    }
    _write_json_atomic(root / CORPUS_ENTROPY, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="teacher_logprobs")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="compare the shard checksums with the manifest")
    check.add_argument("out_dir")
    check.add_argument("--state", default=None, help="the file of verified (path, sha256) pairs")
    check.add_argument("--repair", action="store_true",
                       help="remove the manifest entry of each bad shard")
    summary = commands.add_parser("summarize", help="write corpus-entropy.json")
    summary.add_argument("out_dir")
    args = parser.parse_args(argv)
    if args.command == "verify":
        bad = verify_store(Path(args.out_dir), state=Path(args.state) if args.state else None,
                           repair=args.repair)
        if bad:
            action = "removed from the manifest" if args.repair else "found"
            print(f"verify_bad {len(bad)} {' '.join(bad)} ({action})", flush=True)
            return 1
        print("verify_ok", flush=True)
        return 0
    print(json.dumps(summarize_store(Path(args.out_dir)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
