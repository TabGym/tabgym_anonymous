#!/usr/bin/env python
"""Estimate how many T4 tables survive the frozen eligibility boundary.

T4 is ~4M raw web tables with no marked target column. Before committing to a
corpus size we need the yield: what fraction of tables, after model-based target
selection, land inside the same eligibility boundary the registry corpus uses
(2-5 classes, >=64 rows per class, >=2% minority prevalence, <=30 features,
<=250k rows), or qualify as regression.

Reports the reason every rejected table was rejected, so the boundary can be
argued about with numbers rather than guesses.
"""

from __future__ import annotations

import argparse
import json
import random
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="t4_data/parquet")
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--min-rows", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=250_000)
    parser.add_argument("--max-features", type=int, default=30)
    parser.add_argument("--max-classes", type=int, default=5)
    parser.add_argument("--min-class-rows", type=int, default=64)
    parser.add_argument("--min-class-prevalence", type=float, default=0.02)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import pandas as pd

    from tabgym.data.t4.target_selection import (
        ModelBasedTargetSelector,
        NoTargetCandidatesError,
        TargetConfig,
    )

    root = Path(args.root)
    print(f"enumerating parquet under {root} ...", flush=True)
    paths = sorted(str(p) for p in root.rglob("*.parquet"))
    print(f"found {len(paths):,} tables", flush=True)

    rng = random.Random(args.seed)
    sample = rng.sample(paths, min(args.sample, len(paths)))

    selector = ModelBasedTargetSelector(TargetConfig())
    reasons: Counter[str] = Counter()
    eligible: list[dict] = []
    # T4 contains near-duplicate tables; count distinct content so the yield is
    # not inflated by copies of the same table.
    seen_fingerprints: set[tuple] = set()

    for index, path in enumerate(sample, start=1):
        if index % 250 == 0:
            print(f"  {index}/{len(sample)}  eligible={len(eligible)}", flush=True)
        try:
            frame = pd.read_parquet(path)
        except Exception as error:
            reasons[f"read_error:{type(error).__name__}"] += 1
            continue

        rows, cols = frame.shape
        if rows < args.min_rows:
            reasons["too_few_rows"] += 1
            continue
        if rows > args.max_rows:
            reasons["too_many_rows"] += 1
            continue
        if cols < 2:
            reasons["too_few_columns"] += 1
            continue
        if cols - 1 > args.max_features:
            reasons["too_many_features"] += 1
            continue

        try:
            column, _ = selector(frame)
        except NoTargetCandidatesError:
            reasons["no_target_candidates"] += 1
            continue
        except Exception as error:
            reasons[f"target_error:{type(error).__name__}"] += 1
            continue

        series = frame[column]
        if isinstance(series, pd.DataFrame):
            reasons["duplicate_column_name"] += 1
            continue
        counts = series.value_counts(dropna=True)
        n_classes = len(counts)

        numeric = pd.to_numeric(series, errors="coerce")
        is_regression = numeric.notna().mean() > 0.95 and n_classes > args.max_classes

        if is_regression:
            task = "regression"
        elif n_classes < 2:
            reasons["degenerate_target"] += 1
            continue
        elif n_classes > args.max_classes:
            reasons["too_many_classes"] += 1
            continue
        elif counts.min() < args.min_class_rows:
            reasons["too_few_class_rows"] += 1
            continue
        elif counts.min() / counts.sum() < args.min_class_prevalence:
            reasons["rare_class"] += 1
            continue
        else:
            task = "classification"

        fingerprint = (tuple(sorted(map(str, frame.columns))), rows, str(column))
        if fingerprint in seen_fingerprints:
            reasons["duplicate_table"] += 1
            continue
        seen_fingerprints.add(fingerprint)

        eligible.append({
            "path": path, "target": str(column), "task_type": task,
            "row_count": int(rows), "feature_count": int(cols - 1),
            "n_classes": None if task == "regression" else int(n_classes),
        })
        reasons[f"eligible:{task}"] += 1

    total = len(sample)
    print(f"\nsampled {total} tables from {len(paths):,}")
    print(f"eligible: {len(eligible)} ({100 * len(eligible) / total:.1f}%)")
    for reason, count in reasons.most_common():
        print(f"  {reason:32s} {count:5d}  ({100 * count / total:.1f}%)")

    tasks = Counter(entry["task_type"] for entry in eligible)
    print(f"\ntask mix: {dict(tasks)}")
    if eligible:
        projected = int(len(paths) * len(eligible) / total)
        print(f"projected eligible across all {len(paths):,} tables: ~{projected:,}")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "sampled": total, "found_paths": len(paths),
            "eligible": eligible, "reasons": dict(reasons),
        }, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
