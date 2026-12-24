#!/usr/bin/env python
"""Target tail ratio of every T4 regression table, and the tables over a cap.

The tail ratio of a table is max|y - median| / IQR of its target column (the
standard deviation when the IQR is zero). No regression dataset of BeyondArena,
STRABLE or MulTaBench is above 76; 8.4% of the T4 regression scan is above
100. A table above the cap has an outlier, a sentinel value or a unit error in
its target, so a filtered corpus drops it. The ratio uses only the table's own
target column, never an evaluation table.

    python tools/regression_target_tails.py \
        --scan t4_data/corpus-scale-7-regression/manifest.json \
        --output '${TABGYM_ARTIFACT_ROOT}/scale-end-v1/regression-target-tails.parquet'
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from tabgym.core.paths import resolve_artifact_path

#: The cap: every suite regression dataset is below it.
TAIL_CAP = 100.0


def tail_ratio(values) -> float | None:
    y = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
    y = y[np.isfinite(y)]
    if y.size < 2:
        return None
    q25, q50, q75 = np.percentile(y, [25, 50, 75])
    scale = (q75 - q25) or float(np.std(y))
    return float(np.max(np.abs(y - q50)) / scale) if scale else None


def _row(item: tuple[str, str]) -> tuple[str, float | None, str | None]:
    path, target = item
    table_id = f"t4-{Path(path).stem}"
    try:
        return table_id, tail_ratio(pd.read_parquet(path, columns=[target])[target]), None
    except Exception as error:  # a crashing parquet is recorded, not fatal
        return table_id, None, type(error).__name__


def excluded_tables(tails: Path, cap: float = TAIL_CAP) -> set[str]:
    """Tables over the cap, and tables whose ratio cannot be computed (constant or unreadable)."""

    frame = pd.read_parquet(tails)
    return set(frame.loc[frame["tail_ratio"].isna() | (frame["tail_ratio"] > cap), "table_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scan", required=True, help="T4 corpus scan manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    tables = json.loads(Path(args.scan).read_text())["tables"]
    items = [(t["path"], t["target"]) for t in tables if t["task_type"] == "regression"]
    with Pool(args.workers) as pool:
        rows = pool.map(_row, items, chunksize=256)
    frame = pd.DataFrame(rows, columns=["table_id", "tail_ratio", "error"])
    output = Path(resolve_artifact_path(args.output))
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output)
    over = (frame["tail_ratio"] > TAIL_CAP).sum()
    print(f"{len(frame)} tables, {over} over {TAIL_CAP:g}, {frame['tail_ratio'].isna().sum()} without a ratio -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
