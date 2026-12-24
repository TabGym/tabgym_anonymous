"""Index of the results that box-a holds, for the hosts that cannot see them.

box-a is the record of every result. Cluster's checkout has no `results/`
mirror (sparse checkout), and `archive_from_cluster.sh` removes a committed result
from Cluster. A submitter or a scorer on Cluster then finds no output and scores
the cell again. The index closes that gap: box-a writes one line per finished
result, and each host keeps a copy at `$TABGYM_ARTIFACT_ROOT/finished-index.jsonl`.

A line holds the path relative to the artifact root and a header:

- For an episode result (the directories of EPISODE_DIRS), every top-level field except `predictions`, plus the
  prediction count and the first and last episode id. `stub_payload` turns the
  header back into a payload that the completion checks of the scorers accept,
  so a result under an old contract does not block a rescore.
- For an evaluation cell, the `status` and the `evaluation_id` of its
  `evaluation.json`.

This module uses the standard library only, so the Cluster login node can run it.

    python -m tabgym.core.finished_index build --results results --out FILE [--also ARTIFACT_ROOT]
    python -m tabgym.core.finished_index merge --out FILE INDEX [INDEX ...]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

INDEX_NAME = "finished-index.jsonl"
#: Evaluation cells under an artifact root: `<tree>/runs/<run>/evaluations/<benchmark>/<cell>`
#: and the shallower and deeper trees, up to four directories above `evaluations`.
EVALUATION_GLOBS = tuple("*/" * depth + "evaluations/*/*/evaluation.json" for depth in range(1, 5))
#: The episode scorers' output directories, relative to `results/` or an artifact
#: root. The text-interface cells and their shards are scored on several boxes
#: (ops/text_interface_shards_box.sh), so a box must see the others' outputs.
EPISODE_DIRS = ("episode-llm", "episode-baselines", "llmtabbench-baselines",
                "episode-baselines-text-interfaces", "episode-baselines-text-interfaces/shards")


def artifact_root() -> Path:
    return Path(os.environ.get("TABGYM_ARTIFACT_ROOT") or Path.home() / "tabgym-artifacts")


def episode_header(payload: dict) -> dict:
    header = {key: value for key, value in payload.items() if key != "predictions"}
    predictions = payload.get("predictions")
    if isinstance(predictions, list):
        header["prediction_count"] = len(predictions)
        if predictions:
            header["first_episode_id"] = predictions[0].get("episode_id")
            header["last_episode_id"] = predictions[-1].get("episode_id")
    return header


def stub_payload(header: dict) -> dict:
    """A payload with the header fields and placeholder predictions of the same count."""

    payload = {key: value for key, value in header.items()
               if key not in ("prediction_count", "first_episode_id", "last_episode_id")}
    count = header.get("prediction_count")
    if isinstance(count, int):
        predictions = [{} for _ in range(count)]
        if count:
            predictions[0] = {"episode_id": header.get("first_episode_id")}
            predictions[-1] = {"episode_id": header.get("last_episode_id")}
        payload["predictions"] = predictions
    return payload


def build(results: Path, previous: dict[str, dict], extra: tuple[Path, ...] = ()) -> list[dict]:
    """Index the results under `results`; reuse a line whose file has the same size and mtime.

    `extra` are artifact roots whose episode results and evaluation cells also
    count. A box writes its cells to its artifact root, and they reach `results/`
    only at the next sync, so without them the other hosts find no result and
    score the cell again.
    """

    entries, seen = [], set()
    files = [(results, path) for name in EPISODE_DIRS for path in sorted((results / name).glob("*.json"))]
    files += [(results, path) for path in sorted((results / "aggregations").rglob("evaluation.json"))]
    files += [(root, path) for root in extra for name in EPISODE_DIRS for path in sorted((root / name).glob("*.json"))]
    files += [(root, path) for root in extra for pattern in EVALUATION_GLOBS for path in sorted(root.glob(pattern))]
    for base, path in files:
        relative = str(path.relative_to(results / "aggregations")) if base == results and path.name == "evaluation.json" \
            else str(path.relative_to(base))
        if relative in seen:
            continue
        seen.add(relative)
        stat = path.stat()
        old = previous.get(relative)
        if old and old.get("size") == stat.st_size and old.get("mtime") == stat.st_mtime:
            entries.append(old)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if path.name == "evaluation.json":
            if payload.get("status") != "complete":
                continue
            header = {"status": "complete", "evaluation_id": payload.get("evaluation_id")}
        else:
            header = episode_header(payload)
        entries.append({"path": relative, "size": stat.st_size, "mtime": stat.st_mtime, "header": header})
    return entries


def merge(paths: list[Path]) -> list[dict]:
    """The union of several index files; a later file wins for the same path."""

    entries: dict[str, dict] = {}
    for path in paths:
        entries.update(read_index(path))
    return [entries[key] for key in sorted(entries)]


def read_index(path: Path) -> dict[str, dict]:
    entries = {}
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    entry = json.loads(line)
                    entries[entry["path"]] = entry
    except (OSError, ValueError):
        pass
    return entries


_LOADED: dict[Path, dict[str, dict]] = {}


def relative_path(path: str | os.PathLike, root: Path) -> str | None:
    """`path` relative to the artifact root, or None if it is outside the root."""

    path = Path(path)
    for base in (root, root.resolve()):
        for candidate in (path, path.resolve()):
            try:
                return str(candidate.relative_to(base))
            except ValueError:
                pass
    return None


def finished_header(path: str | os.PathLike, root: Path | None = None) -> dict | None:
    """The header that box-a holds for the result at `path`, or None."""

    root = root or artifact_root()
    index = root / INDEX_NAME
    if index not in _LOADED:
        _LOADED[index] = read_index(index)
    relative = relative_path(path, root)
    entry = _LOADED[index].get(relative) if relative else None
    return entry["header"] if entry else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "merge"))
    parser.add_argument("--results", type=Path, help="build: the results/ mirror")
    parser.add_argument("inputs", type=Path, nargs="*", help="merge: index files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--also", type=Path, action="append", default=[],
                        help="build: an artifact root whose episode results and evaluation cells also count (a box's own cells)")
    args = parser.parse_args()
    if args.action == "merge":
        entries = merge(args.inputs)
    else:
        entries = build(args.results, read_index(args.out), tuple(args.also))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    temporary.replace(args.out)
    print(f"{len(entries)} finished results in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
