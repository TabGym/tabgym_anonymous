"""Find T4 tables that are copies of each other by their row content.

The selector removes a table only if another table has the same column names
and the same row count (``select_corpus.fingerprint``). That check misses a row
subset of a table, a copy with renamed columns and a copy with reordered
columns. A scan of the 256k classification rung found about 6% of its tables in
such copy groups; one group held 774 slices of one source table.

Each row becomes one 64-bit hash of its sorted cell values, so the hash does
not change when a column is renamed or moved. Two tables are copies when they
share at least ``threshold`` of the distinct rows of the smaller table. Copy
groups are the connected components of that relation.

A copy with one more or one less column has different row hashes, so the
groups are a lower bound on the true copies.

  python -m tabgym.data.t4.row_dedup audit --manifest MANIFEST.json [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

#: Share of the smaller table's distinct rows that two copies must share.
COPY_THRESHOLD = 0.5
#: A row hash that more tables than this share is a constant row (all empty,
#: all zero) and gives no evidence of a copy.
MAX_TABLES_PER_ROW = 5000


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, bytes):
        return repr(value)
    return str(value).strip()


def row_hashes(path: str | Path) -> np.ndarray | None:
    """Sorted distinct row hashes of one parquet table, or None if it cannot be read."""

    import pandas as pd

    try:
        frame = pd.read_parquet(path)
    except Exception:
        return None
    out = set()
    for row in frame.itertuples(index=False, name=None):
        key = "\x1f".join(sorted(_cell(v) for v in row))
        digest = hashlib.blake2b(key.encode("utf-8", "replace"), digest_size=8).digest()
        out.add(int.from_bytes(digest, "little"))
    return np.array(sorted(out), dtype=np.uint64)


def hash_tables(paths: list[str], workers: int = 32) -> list[np.ndarray | None]:
    """Row hashes of each table, in the order of ``paths``."""

    if workers <= 1:
        return [row_hashes(p) for p in paths]
    with Pool(workers) as pool:
        return pool.map(row_hashes, paths, chunksize=64)


def shared_row_pairs(hashes: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of tables (i < j) that share a row, with the count of shared rows."""

    n = len(hashes)
    lengths = [0 if h is None else len(h) for h in hashes]
    if not any(lengths):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    values = np.concatenate([h for h in hashes if h is not None and len(h)])
    owners = np.concatenate([np.full(lengths[i], i, dtype=np.int64)
                             for i, h in enumerate(hashes) if h is not None and len(h)])
    order = np.argsort(values, kind="stable")
    values, owners = values[order], owners[order]
    bounds = np.flatnonzero(np.diff(values)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(values)]
    sizes = ends - starts
    keep = (sizes > 1) & (sizes <= MAX_TABLES_PER_ROW)
    keys = []
    for start, end in zip(starts[keep], ends[keep]):
        tables = np.sort(owners[start:end])
        left, right = np.triu_indices(len(tables), 1)
        keys.append(tables[left] * n + tables[right])
    if not keys:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    pairs, counts = np.unique(np.concatenate(keys), return_counts=True)
    return pairs // n, pairs % n, counts


def copy_groups(hashes: list[np.ndarray | None], threshold: float = COPY_THRESHOLD) -> np.ndarray:
    """One group label per table; tables with the same label are copies.

    A table that cannot be read is a group of its own.
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(hashes)
    left, right, shared = shared_row_pairs(hashes)
    lengths = np.array([0 if h is None else len(h) for h in hashes], dtype=np.int64)
    smaller = np.minimum(lengths[left], lengths[right]) if len(left) else np.zeros(0)
    linked = shared >= threshold * smaller if threshold < 1 else (
        (shared == lengths[left]) & (shared == lengths[right]))
    graph = coo_matrix((np.ones(int(linked.sum())), (left[linked], right[linked])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _target_key(name: str | None) -> str:
    return " ".join(str(name or "").lower().split())


def cap_copies(groups: np.ndarray, targets: list[str | None], fixed: int, cap: int) -> list[int]:
    """Indices of the tables to keep, in input order, at most ``cap`` per copy group.

    The first ``fixed`` tables are already in a corpus: each is kept and counts
    toward its group's cap. The rest are candidates in rank order. Inside one
    group every kept table has a different target name, so a group keeps the
    same rows only as different tasks.
    """

    kept_count: Counter = Counter()
    kept_targets: dict[int, set[str]] = defaultdict(set)
    keep = []
    for index, group in enumerate(groups):
        target = _target_key(targets[index])
        if index >= fixed and (kept_count[group] >= cap or target in kept_targets[group]):
            continue
        kept_count[group] += 1
        kept_targets[group].add(target)
        keep.append(index)
    return keep


def audit(manifest: Path, workers: int) -> dict:
    """Copy counts of one T4 table manifest at several thresholds."""

    tables = json.loads(manifest.read_text())["tables"]
    paths = [str(e["path"]) for e in tables]
    hashes = hash_tables(paths, workers)
    report = {"manifest": str(manifest), "tables": len(tables),
              "unreadable": sum(h is None for h in hashes), "thresholds": {}}
    targets = [e.get("target") for e in tables]
    for threshold in (1.0, 0.8, 0.5, 0.2):
        groups = copy_groups(hashes, threshold)
        sizes = np.bincount(groups)
        report["thresholds"][str(threshold)] = {
            "groups": int(len(sizes)),
            "tables_in_copy_groups": int(sizes[sizes > 1].sum()),
            "largest_groups": sorted(int(s) for s in sizes)[-5:][::-1],
            "kept_at_cap_1": len(cap_copies(groups, [None] * len(tables), 0, 1)),
            "kept_at_cap_2_by_target": len(cap_copies(groups, targets, 0, 2)),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="count copy groups in a T4 table manifest")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.workers), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
