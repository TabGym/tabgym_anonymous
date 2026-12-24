#!/usr/bin/env python
"""Freeze a train/validation split over a packaged T4 corpus.

T4 feeds both SFT and GRPO, while BeyondArena is the test set. A T4 split has no
evaluation partition at all. Emitting an empty evaluation
partition here would invite someone to evaluate on it later, which the main
thread forbids.

Validation tables are held out to select a checkpoint. Each T4 table is its own
source family (they are unrelated scraped tables), so family-level leakage is not
a concern the way it is for the registry, where alternate uploads of one dataset
must stay together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabgym.core.ids import stable_seed
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType


def build_t4_split(
    corpus: dict,
    *,
    validation_fraction: float,
    seed: int,
    pinned_validation: set[str] | None = None,
) -> TableSplitManifest:
    """Freeze a train/validation split, optionally reusing a fixed validation set.

    The corpus-scale ladder trains on nested corpora of growing size. Taking a
    fraction *within* each corpus would give each rung a different validation
    set, which breaks the comparison twice over: checkpoint-selection metrics
    stop being comparable between rungs, and a table validated on at one size can
    land in training at the next. Pinning holds the validation set fixed so only
    the training portion grows, which is the variable the study is about.
    """

    tables = corpus["tables"]
    # A split manifest must only name tables that load. A target whose name is
    # blank or whitespace does not: column cleaning strips it to empty and the
    # lookup fails, so the loader skips the table while the manifest still
    # demands it, and materialization dies with "missing manifest entries" after
    # the whole corpus has been read. Checked from the manifest so this costs
    # nothing on a 32,000-table corpus.
    unusable = [entry for entry in tables if not str(entry.get("target", "")).strip()]
    if unusable:
        print(f"excluding {len(unusable)} table(s) with a blank target name", flush=True)
        tables = [entry for entry in tables if str(entry.get("target", "")).strip()]
    by_task: dict[str, list[dict]] = {}
    for entry in tables:
        by_task.setdefault(entry["task_type"], []).append(entry)

    records: list[TableRecord] = []
    for task, entries in sorted(by_task.items()):
        # Deterministic order independent of how selection happened to finish.
        ordered = sorted(
            entries,
            key=lambda e: stable_seed(seed, task, str(e.get("table_id") or e["path"])),
        )
        n_validation = max(1, int(round(len(ordered) * validation_fraction)))
        for index, entry in enumerate(ordered):
            table_id = str(entry.get("table_id") or f"t4-{Path(entry['path']).stem}")
            if pinned_validation is None:
                split = "validation" if index < n_validation else "train"
            else:
                # Every table outside the pinned set trains, whatever its rank.
                split = "validation" if table_id in pinned_validation else "train"
            task_type = (
                TaskType.CLASSIFICATION if entry["task_type"] == "classification"
                else TaskType.REGRESSION
            )
            records.append(TableRecord(
                table_id=table_id,
                source_family_id=table_id,
                task_type=task_type,
                split=split,
                row_count=int(entry.get("row_count") or 1),
                feature_count=int(entry.get("feature_count") or 1),
                class_count=(
                    int(entry["n_classes"])
                    if task_type == TaskType.CLASSIFICATION and entry.get("n_classes")
                    else None
                ),
            ))
    return TableSplitManifest.build(
        records, seed=seed, generation_version="t4-training-corpus-v1"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="packaged corpus manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument(
        "--pin-validation", default=None,
        help="Split manifest whose validation tables should stay the validation "
             "set here. Use across a nested corpus ladder so only the training "
             "portion grows and eval metrics stay comparable between rungs.",
    )
    args = parser.parse_args()

    corpus = json.loads(Path(args.corpus).read_text())
    pinned = None
    if args.pin_validation:
        parent = json.loads(Path(args.pin_validation).read_text())
        pinned = {
            r["table_id"] for r in parent["records"] if r["split"] == "validation"
        }
        present = {
            str(e.get("table_id") or f"t4-{Path(e['path']).stem}")
            for e in corpus["tables"]
        }
        missing = pinned - present
        if missing:
            raise SystemExit(
                f"{len(missing)} pinned validation tables are absent from this "
                f"corpus (e.g. {sorted(missing)[0]}); the corpora are not nested "
                f"and a pinned split would silently shrink the validation set"
            )
        print(f"pinning {len(pinned)} validation tables from {args.pin_validation}")
    split = build_t4_split(
        corpus, validation_fraction=args.validation_fraction, seed=args.seed,
        pinned_validation=pinned,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split.to_dict(), indent=2))

    from collections import Counter

    counts = Counter((r.split, r.task_type.value) for r in split.records)
    print(f"manifest: {split.manifest_id}")
    for key in sorted(counts, key=str):
        print(f"  {key[0]:11s} {key[1]:15s} {counts[key]}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
