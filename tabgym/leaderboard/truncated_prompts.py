"""Tables whose 64k-budget prompts lost support rows, per suite and k.

The renderer keeps a prompt inside ``max_prompt_tokens`` by dropping support
rows. At the 64k budget this happens on wide or text-heavy tables at large k,
so the language model reads fewer than k labeled rows, while the fitted
baselines get all k rows of the same episode. A table is truncated at k if one
or more of its episodes in the 64k render drops a support row or is over the
budget.

The model explorer uses the list for its "Untruncated prompts only" fits: each
truncated (table, k) game is left out for every player.

The prompt body of a 64k render does not change with the target-name arm (the
renderer budgets with ``target`` and swaps the name in later), so one render per
task type gives the list: the plain render for classification and the bins100
render (the main regression arm) for regression. The list is vendored at
`tabgym/data/reference/truncated_prompts_budget64k.json`, so it resolves on a box
without the renders. Rebuild it on the machine that holds the renders:

    python -m tabgym.leaderboard.truncated_prompts
"""

from __future__ import annotations

from tabgym.core.artifacts import list_shards, open_shard_text

import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "data" / "reference" / "truncated_prompts_budget64k.json"
SHOTS = (4, 8, 16, 32, 64, 128)
#: (suite, render root, render directory pattern, task type) of each scanned render.
RENDERS = (
    ("beyondarena", "beyondarena-core-budget64k", "k{k}", "classification"),
    ("beyondarena", "beyondarena-core-budget64k", "k{k}-5digit-qwen35-bins100", "regression"),
    ("strable", "strable-core-budget64k", "k{k}", "classification"),
    ("strable", "strable-core-budget64k", "k{k}-5digit-qwen35-bins100", "regression"),
    ("multabench", "multabench-full-budget64k", "k{k}", "classification"),
    ("multabench", "multabench-core-budget64k", "k{k}-5digit-qwen35-bins100", "regression"),
)

_EMPTY_DROPPED = re.compile(r'"dropped_support_row_ids":\s*\[\]')
_OVER_BUDGET = re.compile(r'"exceeds_budget":\s*true')


def _field(line: str, key: str, start: int = 0) -> str | None:
    """The string value of ``"key": "..."`` in ``line`` from ``start``, without a JSON parse of the prompt."""

    match = re.compile(rf'"{key}":\s*"([^"]*)"').search(line, start)
    return match.group(1) if match else None


def scan_file(path: str) -> dict[tuple[str, str], list[int]]:
    """``{(table id, task type): [episodes, truncated episodes]}`` of one rendered shard."""

    out: dict[tuple[str, str], list[int]] = {}
    with open_shard_text(path) as handle:
        for line in handle:
            head = line[:4096]
            dropped = not _EMPTY_DROPPED.search(head)
            over = bool(_OVER_BUDGET.search(head))
            tail = line.rfind('"source_episode"')
            table, task_type = _field(line, "table_id", tail), _field(line, "task_type", tail)
            entry = out.setdefault((table, task_type), [0, 0])
            entry[0] += 1
            entry[1] += int(dropped or over)
    return out


def build(artifact_root: Path, jobs: int = 16) -> dict:
    """``{suite: {task type: {k: [truncated table ids]}}}`` and the table counts, from the renders."""

    work = []
    for suite, root, pattern, task_type in RENDERS:
        for k in SHOTS:
            for path in map(str, list_shards(artifact_root / root / pattern.format(k=k) / "rendered", "*.jsonl")):
                work.append((suite, task_type, k, path))
    truncated: dict = {}
    tables: dict = {}
    with ProcessPoolExecutor(jobs) as pool:
        for (suite, task_type, k, _), counts in zip(work, pool.map(scan_file, [w[3] for w in work])):
            for (table, kind), (episodes, cut) in counts.items():
                if kind != task_type:
                    continue
                seen = tables.setdefault(suite, {}).setdefault(task_type, {}).setdefault(str(k), {})
                seen[table] = seen.get(table, 0) + cut
    for suite, kinds in tables.items():
        for task_type, by_k in kinds.items():
            for k, cut in by_k.items():
                truncated.setdefault(suite, {}).setdefault(task_type, {})[k] = sorted(t for t, n in cut.items() if n)
    counts = {suite: {kind: {k: len(cut) for k, cut in by_k.items()} for kind, by_k in kinds.items()}
              for suite, kinds in tables.items()}
    return {"truncated": truncated, "tables": counts}


@lru_cache(maxsize=1)
def truncated_cells() -> frozenset[tuple[str, int]]:
    """The (table id, k) pairs whose 64k prompts lost support rows, over every suite and task type."""

    data = json.loads(REFERENCE_PATH.read_text())["truncated"]
    return frozenset((table, int(k)) for kinds in data.values() for by_k in kinds.values()
                     for k, ids in by_k.items() for table in ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact-root", type=Path,
                        default=Path(os.environ.get("TABGYM_ARTIFACT_ROOT", "~/tabgym-artifacts")).expanduser())
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    data = build(args.artifact_root, args.jobs)
    args.output.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    for suite, kinds in sorted(data["truncated"].items()):
        for kind, by_k in sorted(kinds.items()):
            text = ", ".join(f"k{k} {len(ids)}/{data['tables'][suite][kind][k]}"
                             for k, ids in sorted(by_k.items(), key=lambda item: int(item[0])))
            print(f"{suite} {kind}: {text}")


if __name__ == "__main__":
    main()
