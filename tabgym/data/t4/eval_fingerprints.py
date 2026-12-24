#!/usr/bin/env python
"""Fingerprint every evaluation table so T4 copies of them can be excluded.

T4 is web-scraped, so it can contain a scraped copy of a benchmark table under a
different name. Name-based exclusion cannot see that, so training on T4 could
reintroduce exactly the contamination the registry blocklist removes.

This script records two signals per table:

* schema -- a hash of the set of lowercased column names. A row subset or a
  column reorder keeps it.
* column content -- per column, a bottom-k sketch of its distinct values
  (`content_overlap.column_sketch`). A column rename keeps it, and a row subset
  keeps it in proportion to the rows it kept.

`select_corpus` blocks a T4 table on an exact schema match, or when at least
two of its columns match columns of one evaluation table by sketch overlap
(`content_overlap.OverlapIndex`). Because the sketch matches by overlap and not
by equality, a copy with a row subset and renamed columns is also blocked.

Each column record also keeps `hash`, a SHA-256 of the column's smallest
distinct values. The T4 selector does not read it.
"""

from __future__ import annotations

import argparse
import json
import warnings
from hashlib import sha256

from tabgym.data.t4.content_overlap import (
    SKETCH_SIZE,
    _hash as sketch_hash,
    column_sketch,
)
from pathlib import Path

warnings.filterwarnings("ignore")

SAMPLE_VALUES = 200

# A column only discriminates between tables if it carries enough distinct values.
# Yes/No, small category sets, and boolean flags hash identically across totally
# unrelated tables: on a first pass, one survey's low-cardinality columns matched
# 81 unrelated T4 tables. Requiring a floor keeps the signal (a long value list is
# effectively a fingerprint) and drops the noise.
MIN_DISTINCT_VALUES = 25


def schema_signature(columns) -> str:
    names = sorted({str(c).strip().lower() for c in columns})
    return sha256(json.dumps(names).encode("utf-8")).hexdigest()


def column_signatures(frame) -> list[str]:
    """One hash per column, over a bounded sorted sample of its distinct values."""

    signatures = []
    for column in frame.columns:
        try:
            values = frame[column].dropna().astype(str).unique()
        except Exception:
            continue
        if len(values) < MIN_DISTINCT_VALUES:
            continue
        sample = sorted(values)[:SAMPLE_VALUES]
        signatures.append({
            "hash": sha256(json.dumps(sample).encode("utf-8")).hexdigest(),
            "n_distinct": int(len(values)),
            # Bottom-k sketch alongside the exact hash. The hash is an
            # exact-copy fast path; the sketch is what survives a row subset,
            # which the hash cannot by construction.
            "sketch": column_sketch(values),
        })
    return signatures


#: Per-column distinct-value tracking is capped while streaming. Only the
#: MIN_DISTINCT_VALUES floor depends on the count, so a capped count is as
#: useful as an exact one and keeps a million-row table in bounded memory.
DISTINCT_CAP = 100_000


def streaming_signatures(path):
    """Schema and column signatures for a parquet file, without loading it.

    BeyondArena's tables reach 3.5 GB, and an OOM kill arrives as SIGKILL. The
    smallest `SAMPLE_VALUES` distinct values are tracked exactly -- every value is
    seen, they just are not all retained -- so the hashes are identical to those
    the whole-frame path would produce.
    """

    import pyarrow.parquet as pq

    reader = pq.ParquetFile(path)
    names = list(reader.schema.names)
    smallest: dict[str, list[str]] = {name: [] for name in names}
    members: dict[str, set[str]] = {name: set() for name in names}
    counted: dict[str, set[str]] = {name: set() for name in names}
    capped: dict[str, bool] = dict.fromkeys(names, False)
    # Bottom-k sketch, tracked exactly: every value is hashed, only the k
    # smallest hashes are kept.
    sketch: dict[str, list[int]] = {name: [] for name in names}
    sketch_seen: dict[str, set[int]] = {name: set() for name in names}
    # Enough to recognise a contiguous integer range without holding it.
    all_int: dict[str, bool] = dict.fromkeys(names, True)
    lo: dict[str, int] = {}
    hi: dict[str, int] = {}

    for batch in reader.iter_batches(batch_size=65536):
        frame = batch.to_pandas()
        for name in names:
            try:
                values = frame[name].dropna().astype(str).unique()
            except Exception:
                continue
            for value in values:
                digest = sketch_hash(value)
                if digest in sketch_seen[name]:
                    continue
                bucket = sketch[name]
                if len(bucket) < SKETCH_SIZE:
                    bucket.append(digest)
                    sketch_seen[name].add(digest)
                    bucket.sort()
                elif digest < bucket[-1]:
                    sketch_seen[name].discard(bucket.pop())
                    bucket.append(digest)
                    sketch_seen[name].add(digest)
                    bucket.sort()
                if all_int[name]:
                    try:
                        number = int(value.strip())
                    except (TypeError, ValueError):
                        all_int[name] = False
                    else:
                        lo[name] = number if name not in lo else min(lo[name], number)
                        hi[name] = number if name not in hi else max(hi[name], number)
            seen, low, member = counted[name], smallest[name], members[name]
            if not capped[name]:
                seen.update(values)
                if len(seen) >= DISTINCT_CAP:
                    capped[name] = True
            for value in values:
                if value in member:
                    continue
                if len(low) < SAMPLE_VALUES:
                    low.append(value)
                    member.add(value)
                    low.sort()
                elif value < low[-1]:
                    member.discard(low.pop())
                    low.append(value)
                    member.add(value)
                    low.sort()

    signatures = []
    for name in names:
        n_distinct = len(counted[name])
        if n_distinct < MIN_DISTINCT_VALUES:
            continue
        # A contiguous integer range matches unrelated tables, so it is not
        # evidence and its sketch is withheld.
        span = (hi.get(name, 0) - lo.get(name, 0) + 1) if all_int[name] and name in lo else 0
        generic = bool(all_int[name] and span > 0 and n_distinct / span >= 0.9)
        signatures.append({
            "hash": sha256(json.dumps(smallest[name]).encode("utf-8")).hexdigest(),
            "n_distinct": int(n_distinct),
            "sketch": None if generic else sketch[name],
        })
    return schema_signature(names), signatures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--llmtabbench-data", default="",
                        help="directory of canonicalized LLMTabBench CSVs")
    parser.add_argument("--skip-registry", action="store_true",
                        help="skip the registry pass, which re-downloads every "
                             "registered evaluation table")
    parser.add_argument("--beyondarena", action="store_true",
                        help="fingerprint BeyondArena's eligible datasets from their "
                             "full source parquet (cached after a corpus build)")
    parser.add_argument("--strable", action="store_true",
                        help="fingerprint every STRABLE table from its shipped parquet")
    parser.add_argument("--multabench", action="store_true",
                        help="fingerprint every MulTaBench text dataset from its shipped CSV")
    parser.add_argument("--multabench-image", action="store_true",
                        help="fingerprint every MulTaBench image dataset from its shipped CSV, image column left out")
    args = parser.parse_args()

    import pandas as pd

    tables = []
    from tabgym.data.contamination import held_out_table_ids as _held
    test_set = set(_held(("tabarena", "llmtabbench", "strable", "multabench", "multabench-image")))

    if args.skip_registry:
        print("registry evaluation tables to fingerprint: 0", flush=True)
    else:
        from tabgym.data.t4.registry_fingerprints import registry_fingerprints

        tables.extend(registry_fingerprints(test_set))

    if args.llmtabbench_data:
        root = Path(args.llmtabbench_data)
        for path in sorted(root.glob("*.csv")):
            try:
                frame = pd.read_csv(path)
                tables.append({
                    "table_id": f"llmtabbench:{path.stem}", "source": "llmtabbench",
                    "is_test_set": True,
                    "row_count": int(len(frame)),
                    "schema": schema_signature(frame.columns),
                    "columns": column_signatures(frame),
                })
                print(f"  llmtabbench {path.stem}", flush=True)
            except Exception as error:
                print(f"  FAILED llmtabbench {path.stem}: {type(error).__name__}", flush=True)

    if args.beyondarena:
        # Fingerprinted from the full source parquet, not the packaged pools: the
        # signature is a sample of a column's smallest distinct values, and a
        # subsample of a table does not reproduce it, so pooled rows would miss a
        # T4 copy of the real table.
        from huggingface_hub import HfApi, hf_hub_download

        from tabgym.data.beyondarena_corpus import REPO, load_reference

        meta, _ = load_reference()
        datasets = meta.drop_duplicates("dataset_name")
        stores: dict[str, str] = {}
        for sibling in HfApi().dataset_info(REPO).siblings:
            parts = sibling.rfilename.split("/")
            if len(parts) >= 3 and parts[-1] == "dataset.parquet":
                stores["/".join(parts[:-1])] = sibling.rfilename
                stores.setdefault(parts[0], sibling.rfilename)
        total = len(datasets)
        for index, (_, row) in enumerate(datasets.iterrows(), start=1):
            name = str(row.dataset_name)
            remote = stores.get(str(row.data_foundry_uri)) or stores.get(name)
            if remote is None:
                print(f"  [{index}/{total}] FAILED {name}: no source parquet", flush=True)
                continue
            try:
                path = hf_hub_download(REPO, remote, repo_type="dataset")
                schema, columns = streaming_signatures(path)
                tables.append({
                    "table_id": f"beyondarena:{name}", "source": "beyondarena",
                    "is_test_set": True,
                    "row_count": int(row.num_instances),
                    "schema": schema,
                    "columns": columns,
                })
                print(f"  [{index}/{total}] beyondarena {name} ({len(columns)} cols)", flush=True)
            except Exception as error:
                print(f"  [{index}/{total}] FAILED {name}: {type(error).__name__}", flush=True)

    if args.strable:
        from huggingface_hub import hf_hub_download

        from tabgym.data.strable_corpus import REPO, REPO_SHA, load_reference as strable_reference

        tasks = strable_reference()
        for index, row in enumerate(tasks.itertuples(index=False), start=1):
            try:
                path = hf_hub_download(REPO, f"{row.dataset}/data.parquet", repo_type="dataset", revision=REPO_SHA)
                schema, columns = streaming_signatures(path)
                tables.append({
                    "table_id": f"strable:{row.dataset}", "source": "strable", "is_test_set": True,
                    "row_count": int(row.n_rows), "schema": schema, "columns": columns,
                })
                print(f"  [{index}/{len(tasks)}] strable {row.dataset} ({len(columns)} cols)", flush=True)
            except Exception as error:
                print(f"  [{index}/{len(tasks)}] FAILED {row.dataset}: {type(error).__name__}", flush=True)

    if args.multabench:
        import kagglehub

        from tabgym.data.multabench_corpus import KAGGLE_OWNER, load_reference as multabench_reference

        tasks = multabench_reference()
        for index, row in enumerate(tasks.itertuples(index=False), start=1):
            try:
                frame = pd.read_csv(Path(kagglehub.dataset_download(f"{KAGGLE_OWNER}/{row.slug}")) / "data.csv")
                tables.append({
                    "table_id": f"multabench:{row.slug}", "source": "multabench", "is_test_set": True,
                    "row_count": int(len(frame)), "schema": schema_signature(frame.columns),
                    "columns": column_signatures(frame),
                })
                print(f"  [{index}/{len(tasks)}] multabench {row.slug}", flush=True)
            except Exception as error:
                print(f"  [{index}/{len(tasks)}] FAILED {row.slug}: {type(error).__name__}", flush=True)

    if args.multabench_image:
        import kagglehub

        from tabgym.data.multabench_corpus import IMAGE_TASKS_CSV, KAGGLE_OWNER, load_reference as multabench_reference

        tasks = multabench_reference(IMAGE_TASKS_CSV)
        for index, row in enumerate(tasks.itertuples(index=False), start=1):
            try:
                frame = pd.read_csv(Path(kagglehub.dataset_download(f"{KAGGLE_OWNER}/{row.slug}")) / "data.csv")
                frame = frame.drop(columns=[str(row.image_col)], errors="ignore")
                tables.append({
                    "table_id": f"multabench-image:{row.slug}", "source": "multabench-image", "is_test_set": True,
                    "row_count": int(len(frame)), "schema": schema_signature(frame.columns),
                    "columns": column_signatures(frame),
                })
                print(f"  [{index}/{len(tasks)}] multabench-image {row.slug}", flush=True)
            except Exception as error:
                print(f"  [{index}/{len(tasks)}] FAILED {row.slug}: {type(error).__name__}", flush=True)

    payload = {
        "format_version": "eval-fingerprints-v1",
        "sample_values": SAMPLE_VALUES,
        "table_count": len(tables),
        "tables": tables,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nfingerprinted {len(tables)} evaluation tables -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
