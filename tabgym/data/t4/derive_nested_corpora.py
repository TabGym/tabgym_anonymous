#!/usr/bin/env python
"""Cut nested training corpora of increasing size from one T4 selection.

The corpus-breadth study compares models trained on 2k, 4k, 10k ... tables. That
comparison is only clean if the subsets are *nested*: every table in the 2k
corpus must appear in the 4k corpus, and so on. Otherwise a size difference is
confounded with a composition difference, and a smaller corpus could win or lose
because it happened to draw easier tables.

Running one selection per size would not give that. This takes a single accepted
set and emits prefixes of a fixed ordering, so nesting holds by construction.

Two properties the ordering has to satisfy:

* deterministic -- the accepted list arrives in completion order from a process
  pool, which varies between runs. Tables are re-sorted by a seeded hash of their
  path, so the same manifest always yields the same subsets.
* task-balanced at every size -- classification and regression are interleaved
  rather than concatenated, so a prefix of any length keeps the mix instead of
  being all classification at the front.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path


def stable_rank(path: str, seed: int) -> str:
    return sha256(f"{seed}:{path}".encode()).hexdigest()


def interleave(classification: list, regression: list) -> list:
    """Alternate the two task types so every prefix stays balanced."""

    ordered = []
    for index in range(max(len(classification), len(regression))):
        if index < len(classification):
            ordered.append(classification[index])
        if index < len(regression):
            ordered.append(regression[index])
    return ordered


def usable_tables(tables: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separate loadable tables from malformed manifest records.

    Older T4 selection manifests contain a handful of targets whose names are
    empty after whitespace normalization. Such records cannot be loaded after
    column-name cleaning and must not consume a requested corpus-size slot.
    Filtering before taking a prefix makes ``--sizes 32000`` mean 32,000 usable
    tables rather than a nominal prefix that later shrinks.
    """

    usable, rejected = [], []
    for table in tables:
        if str(table.get("target", "")).strip():
            usable.append(table)
        else:
            rejected.append(table)
    return usable, rejected


def apply_pin(ordered: list, pin_manifest: str) -> list:
    """Move an already-materialized corpus to the front, preserving its order.

    The pinned tables must all still be present in the pool; a missing one means
    the pinned corpus was built under different eligibility rules and the two are
    not comparable, so this fails loudly rather than quietly dropping it.
    """

    pinned_payload = json.loads(Path(pin_manifest).read_text())
    pinned_paths = [t.get("original_path", t["path"]) for t in pinned_payload["tables"]]
    by_path = {t["path"]: t for t in ordered}
    missing = [p for p in pinned_paths if p not in by_path]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(pinned_paths)} pinned tables are absent from the "
            f"pool (e.g. {missing[0]}); the pinned corpus is not a subset of this "
            f"selection and the ladder cannot be nested"
        )
    head = [by_path[p] for p in pinned_paths]
    pinned_set = set(pinned_paths)
    tail = [t for t in ordered if t["path"] not in pinned_set]
    print(f"pinned {len(head)} tables from {pin_manifest} at the front")
    return head + tail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sizes", default="2000,4000,10000,20000,50000")
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument(
        "--pin", default=None,
        help="Manifest of an already-materialized corpus to place at the front of "
             "the ordering. Nesting is only guaranteed within one derivation from "
             "one accepted set; once a corpus has been materialized and trained on, "
             "re-deriving from a grown pool would silently produce a ladder whose "
             "small rung is not a subset of the large ones. Pinning keeps that "
             "already-spent corpus as the prefix so the ladder stays nested without "
             "discarding the run.",
    )
    args = parser.parse_args()

    source = json.loads(Path(args.manifest).read_text())
    source_tables = source["tables"]
    tables, rejected = usable_tables(source_tables)
    print(f"source corpus: {len(source_tables)} records, mix {source.get('task_mix')}")
    if rejected:
        print(f"excluded {len(rejected)} record(s) with blank target names")
    if not source.get("complete", False):
        print("note: source selection is still running; subsets reflect a checkpoint")

    classification = sorted(
        (t for t in tables if t["task_type"] == "classification"),
        key=lambda t: stable_rank(t["path"], args.seed),
    )
    regression = sorted(
        (t for t in tables if t["task_type"] == "regression"),
        key=lambda t: stable_rank(t["path"], args.seed),
    )
    ordered = interleave(classification, regression)
    if args.pin:
        ordered = apply_pin(ordered, args.pin)
    print(f"ordered {len(ordered)} tables "
          f"({len(classification)} classification, {len(regression)} regression)")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    sizes = sorted(int(s) for s in args.sizes.split(",") if s)
    written = []
    previous: set[str] = set()
    for size in sizes:
        if size > len(ordered):
            print(f"  skip {size}: only {len(ordered)} tables available")
            continue
        subset = ordered[:size]
        paths = {t["path"] for t in subset}
        # Nesting is the whole point, so assert it rather than trust the slice.
        assert previous <= paths, f"corpus of {size} is not a superset of the previous"
        previous = paths
        mix = {"classification": 0, "regression": 0}
        binned = 0
        for table in subset:
            mix[table["task_type"]] = mix.get(table["task_type"], 0) + 1
            if table.get("task_origin") == "binned_regression":
                binned += 1
        payload = {
            "format_version": "t4-nested-corpus-v1",
            "parent_manifest": str(Path(args.manifest).resolve()),
            "parent_accepted": len(tables),
            "seed": args.seed, "size": size, "task_mix": mix,
            "binned_regression_count": binned,
            "eligibility": source.get("eligibility"),
            "evaluation_fingerprint_source": source.get("evaluation_fingerprint_source"),
            "tables": subset,
        }
        path = out / f"t4-corpus-{size}.json"
        path.write_text(json.dumps(payload, indent=2))
        written.append((size, mix, binned))
        print(f"  wrote {path.name}: {size} tables, mix {mix}, binned={binned}")

    print(f"\n{len(written)} nested corpora written to {out}")
    if len(written) > 1:
        print("nesting verified: each corpus is a strict superset of the previous")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
