"""Load T4 parquet tables as NormalizedTable objects.

The registry loader resolves a TabularDatasetID and downloads a curated dataset.
T4 tables have no registry entry: they are raw parquet files whose target column
was chosen by the model-based selector at selection time. This provides the same
NormalizedTable interface from a packaged T4 corpus, so the episode and rendering
machinery is shared rather than duplicated.

Three T4-specific concerns are handled here:

* the target column is recorded in the corpus manifest, not marked in the file;
* tables repurposed as classification carry frozen quantile bin edges, which must
  be applied exactly as computed at selection time so class boundaries do not
  drift between selection and materialization; and
* raw web tables carry unnamed and duplicate columns, which have to be made
  unique and non-empty before they can be serialized as feature names.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tabgym.data.tables import NormalizedTable
from tabgym.core.targets import TaskType


def _clean_columns(frame) -> None:
    """Give every column a unique, non-empty, string name."""

    seen: dict[str, int] = {}
    names = []
    for position, column in enumerate(frame.columns):
        name = str(column).strip() or f"column_{position}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    frame.columns = names


ROLE_COLUMN = "__role__"


def load_packaged_table(entry: dict, root: Path, *, keep_blank_labels: bool = False):
    """Build one NormalizedTable from a packaged corpus entry.

    Returns `(table, partition)`, where partition is `(support_row_ids,
    query_row_ids)` for a corpus that carries a predefined split and None
    otherwise.

    Row ids number the rows that survive the target filters, so a filter
    decides which row each id names. Corpora materialized before 2026-09-17
    kept blank class labels as a class; `keep_blank_labels` loads a table the
    way they were built, which is how their episodes' row ids resolve.
    """

    import numpy as np
    import pandas as pd

    frame = pd.read_parquet(root / entry["path"])
    _clean_columns(frame)

    target_name = str(entry["target"]).strip() or "target"
    if target_name not in frame.columns:
        # Column cleaning may have renamed the recorded target; fall back to
        # position so a renamed duplicate does not silently pick another column.
        raise KeyError(f"target {entry['target']!r} absent from {entry['path']}")

    target = frame[target_name]
    # BeyondArena tasks carry their predefined train/test partition in a role
    # column. It is bookkeeping, not a feature -- leaving it in would hand the
    # model a column that separates support from query rows perfectly.
    roles = frame[ROLE_COLUMN] if ROLE_COLUMN in frame.columns else None
    dropped = [target_name] + ([ROLE_COLUMN] if roles is not None else [])
    features = frame.drop(columns=dropped)
    if not len(features.columns):
        raise ValueError(f"{entry['path']} has no features once the target is removed")

    edges = entry.get("bin_edges")
    if entry["task_type"] == "classification" and edges:
        # Quantile edges frozen at selection time. Recomputing them here would let
        # class boundaries drift if the loaded rows differ at all.
        numeric = pd.to_numeric(target, errors="coerce")
        target = pd.cut(
            numeric, bins=[float("-inf"), *edges, float("inf")],
            labels=[f"q{i + 1}" for i in range(len(edges) + 1)],
        ).astype(str)

    task_type = (
        TaskType.CLASSIFICATION if entry["task_type"] == "classification"
        else TaskType.REGRESSION
    )
    if task_type == TaskType.REGRESSION:
        target = pd.to_numeric(target, errors="coerce")
        # notna() keeps +/-inf, but a NormalizedTable requires finite regression
        # targets. Filtering only nulls here means construction raises and the
        # whole table is skipped, when the right action is to drop those rows --
        # and a skipped table then breaks materialization, because the split
        # manifest still names it.
        keep = np.isfinite(target.to_numpy(dtype=float))
    else:
        # SourceEpisode requires every answer to contain text. Scraped tables
        # can encode a missing class as an empty or whitespace-only string,
        # which passes notna() and then fails only after sampling that row.
        keep = target.notna()
        if not keep_blank_labels:
            keep &= target.astype(str).str.strip().ne("")
    features, target = features[keep], target[keep]
    if roles is not None:
        roles = roles[keep]
    if len(features) < 2:
        raise ValueError(f"{entry['path']} has too few usable rows")

    if task_type == TaskType.CLASSIFICATION:
        # Labels must already be strings here. class_choices derives from
        # Series.astype(str) while episode sampling reads str(value) off a single
        # cell, and those two disagree for non-string dtypes: a datetime64 target
        # yields '2021-06-28' one way and '2021-06-28 00:00:00' the other, so the
        # query's own label appeared to be outside the declared class list.
        target = target.astype(str)

    row_ids = tuple(f"r{i}" for i in range(len(features)))
    features = features.copy()
    features.index = list(row_ids)
    target = target.copy()
    target.index = list(row_ids)
    target.name = target_name

    table_id = entry.get("table_id") or f"t4-{Path(entry['path']).stem}"
    table = NormalizedTable(
        table_id=table_id,
        # A T4 table is its own family; a BeyondArena task names the dataset it
        # is a split of, so aggregate metrics count the dataset once rather than
        # once per split.
        source_family_id=str(entry.get("source_family_id") or table_id),
        task_type=task_type,
        features=features,
        target=target,
        row_ids=row_ids,
        target_name=target_name,
        task_description="A tabular prediction task drawn from web tables.",
    )
    table.validate()
    if roles is None:
        return table, None
    role_values = [str(value) for value in roles.tolist()]
    support = [row_id for row_id, role in zip(row_ids, role_values) if role == "train"]
    queries = [row_id for row_id, role in zip(row_ids, role_values) if role == "test"]
    if not support or not queries:
        raise ValueError(f"{table_id} has an empty side of its train/test partition")
    return table, (support, queries)


FULL_TRAIN_SIDECAR_FILE = "full-train.json"


def load_full_train_sidecar(corpus_manifest: str | Path, entry: dict):
    """A task's whole train split, as `(features, target)` with row ids `f<i>`.

    The sidecar (`full-train.json` next to the corpus manifest, written by the
    suite's corpus builder) holds the fold's train split under the pool's
    column names. It is loaded through `load_packaged_table`, so a row is
    cleaned, filtered and typed exactly as a pool row is; the `f` prefix keeps
    its ids apart from the pool's `r` ids when the two are stacked. Returns
    None when the corpus has no sidecar for the table.
    """

    root = Path(corpus_manifest).parent
    index = root / FULL_TRAIN_SIDECAR_FILE
    if not index.exists():
        return None
    sidecar = json.loads(index.read_text())["tables"].get(entry["table_id"])
    if sidecar is None:
        return None
    side_entry = {key: value for key, value in entry.items() if key != "bin_edges"}
    side_entry.update({"path": sidecar["path"], "target": "target"})
    table, _ = load_packaged_table(side_entry, root)
    features = table.features.copy()
    target = table.target.copy()
    row_ids = [f"f{i}" for i in range(len(features))]
    features.index = row_ids
    target.index = row_ids
    return features, target


def load_t4_table(entry: dict, root: Path) -> NormalizedTable:
    """The table alone, for corpora that carry no predefined split."""

    return load_packaged_table(entry, root)[0]


def t4_table_loader(corpus_manifest: str | Path, *, keep_blank_labels: bool = False):
    """Return a loader with the same signature as load_manifest_tables."""

    manifest_path = Path(corpus_manifest)
    corpus = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    by_id = {
        (entry.get("table_id") or f"t4-{Path(entry['path']).stem}"): entry
        for entry in corpus["tables"]
    }

    partitions: dict[str, tuple[list[str], list[str]]] = {}

    def load(manifest: Any, *, split: str, **_: Any) -> list[NormalizedTable]:
        wanted = [r.table_id for r in manifest.records if r.split == split]
        tables: list[NormalizedTable] = []
        failed = 0
        for table_id in wanted:
            entry = by_id.get(table_id)
            if entry is None:
                failed += 1
                continue
            try:
                table, partition = load_packaged_table(
                    entry, root, keep_blank_labels=keep_blank_labels,
                )
                tables.append(table)
                if partition is not None:
                    partitions[table_id] = partition
            except Exception as error:
                failed += 1
                print(f"  skipping {table_id}: {type(error).__name__}: {error}",
                      flush=True)
        if not tables:
            raise ValueError(f"no T4 tables loaded for split {split!r}")
        print(f"loaded {len(tables)} T4 tables for {split} ({failed} skipped)",
              flush=True)
        return tables

    # The partition is filled in as tables load; the materialization job reads it
    # off the loader to confine support to train and queries to test.
    load.row_partitions = partitions
    return load
