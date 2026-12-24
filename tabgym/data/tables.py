"""Task-aware normalized tables with content-derived stable row identities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from tabgym.core.ids import stable_id
from tabgym.core.targets import TaskType


def canonical_cell(value: Any) -> dict[str, Any]:
    """Return a typed, JSON-safe cell representation for hashing and rendering."""

    missing = pd.isna(value)
    if value is None or isinstance(missing, (bool, np.bool_)) and bool(missing):
        return {"type": "missing", "value": None}
    if isinstance(value, (bool, np.bool_)):
        return {"type": "boolean", "value": bool(value)}
    if isinstance(value, (int, np.integer)):
        return {"type": "integer", "value": int(value)}
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return {"type": "non_finite", "value": str(number)}
        if number == 0:
            number = 0.0
        return {"type": "number", "value": number}
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return {"type": "datetime", "value": pd.Timestamp(value).isoformat()}
    return {"type": "text", "value": str(value)}


@dataclass
class NormalizedTable:
    table_id: str
    source_family_id: str
    task_type: TaskType
    features: pd.DataFrame
    target: pd.Series
    row_ids: tuple[str, ...]
    target_name: str
    task_description: str = ""
    #: Image column -> PCA features (columns `e1..e<n>`, float32) indexed by `row_ids`.
    image_embeddings: dict[str, pd.DataFrame] | None = None

    def validate(self) -> None:
        if not self.table_id or not self.source_family_id or not self.target_name:
            raise ValueError("normalized table identities and target name must be non-empty")
        if len(self.features) < 2 or len(self.features) != len(self.target):
            raise ValueError("normalized table requires at least two aligned rows")
        if not len(self.features.columns) or len(set(self.features.columns)) != len(self.features.columns):
            raise ValueError("normalized feature names must be non-empty and unique")
        if len(self.row_ids) != len(self.features) or len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("normalized row IDs must be aligned and unique")
        if tuple(self.features.index) != self.row_ids or tuple(self.target.index) != self.row_ids:
            raise ValueError("normalized data must be indexed by row_ids")
        for column, frame in (self.image_embeddings or {}).items():
            if tuple(frame.index) != self.row_ids:
                raise ValueError(f"image embeddings of {column} must be indexed by row_ids")
        if self.task_type == TaskType.CLASSIFICATION:
            if self.target.nunique(dropna=False) < 2:
                raise ValueError("classification table requires at least two classes")
            # Downstream code stringifies labels by two different routes --
            # Series.astype(str) for the class list, str(value) for one cell --
            # which agree only when the labels are already strings. Constructing
            # this type directly bypasses the builder that coerces them, so the
            # invariant is checked here instead of failing later and elsewhere.
            if any(not isinstance(value, str) for value in self.target.to_numpy()):
                raise ValueError(
                    "classification targets must be strings before normalization"
                )
        else:
            values = self.target.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("regression targets must be finite")

    @property
    def class_choices(self) -> tuple[str, ...]:
        if self.task_type != TaskType.CLASSIFICATION:
            return ()
        return tuple(sorted(self.target.astype(str).unique().tolist()))

    @property
    def data_id(self) -> str:
        self.validate()
        return stable_id(
            "table-data",
            {
                "table_id": self.table_id,
                "source_family_id": self.source_family_id,
                "task_type": self.task_type,
                "target_name": self.target_name,
                "feature_names": list(self.features.columns),
                "rows": list(self.row_ids),
            },
        )


def normalize_table(
    *,
    table_id: str,
    source_family_id: str,
    task_type: TaskType,
    features: pd.DataFrame,
    target: pd.Series,
    task_description: str = "",
) -> NormalizedTable:
    if len(features) != len(target):
        raise ValueError("features and target must have equal lengths")
    x = features.copy().reset_index(drop=True)
    y = target.copy().reset_index(drop=True)
    x.columns = [str(column) for column in x.columns]
    if not len(x.columns) or len(set(x.columns)) != len(x.columns):
        raise ValueError("feature names must be non-empty and unique after string conversion")
    x = x[sorted(x.columns)].copy()
    target_name = str(target.name) if target.name is not None else "target"
    resolved_task = TaskType(task_type)
    if resolved_task == TaskType.CLASSIFICATION:
        if y.isna().any():
            raise ValueError("classification targets cannot be missing")
        y = y.astype(str)
    else:
        y = pd.to_numeric(y, errors="raise").astype(float)
        if not np.isfinite(y.to_numpy()).all():
            raise ValueError("regression targets must be finite")

    occurrence: dict[str, int] = {}
    row_records: list[tuple[str, int]] = []
    columns = list(x.columns)
    for position in range(len(x)):
        # Hoisted out of the comprehension. Written inline, x.iloc[position] was
        # evaluated once per column and each call builds a fresh Series of length
        # F, making this O(rows * features**2): a 1618-feature table needed about
        # ten billion operations and stalled the catalog audit for hours. The
        # value looked up is identical either way, so row digests are unchanged.
        row = x.iloc[position]
        payload = {
            "features": [(column, canonical_cell(row[column])) for column in columns],
            "target": canonical_cell(y.iloc[position]),
        }
        digest = stable_id("row", payload)
        ordinal = occurrence.get(digest, 0)
        occurrence[digest] = ordinal + 1
        row_records.append((f"{digest}-{ordinal:04d}", position))

    # Sorting makes storage order irrelevant. Exact duplicates are interchangeable.
    row_records.sort(key=lambda item: item[0])
    row_ids = tuple(row_id for row_id, _ in row_records)
    positions = [position for _, position in row_records]
    x = x.iloc[positions].copy()
    y = y.iloc[positions].copy()
    x.index = row_ids
    y.index = row_ids
    y.name = target_name
    table = NormalizedTable(
        table_id=table_id,
        source_family_id=source_family_id,
        task_type=resolved_task,
        features=x,
        target=y,
        row_ids=row_ids,
        target_name=target_name,
        task_description=task_description,
    )
    table.validate()
    return table


def subsample_rows(features, target, *, max_rows: int, seed: int, task_type):
    """Deterministically reduce a table to at most max_rows rows.

    Evaluation membership should be decided by whether a benchmark's dataset can
    be scored, not by whether its source file is convenient to load. A few-shot
    episode needs a support set and a query, so a two-million-row table carries
    vastly more rows than any episode consumes -- but normalizing all of them
    costs a canonical-cell conversion per cell and dominates the run.

    Classification keeps class proportions, so a rare class stays rare rather than
    being sampled away: those are exactly the cases a test set should retain.
    """

    import numpy as np

    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if len(features) <= max_rows:
        return features, target
    rng = np.random.RandomState(seed % (2 ** 32))
    if TaskType(task_type) == TaskType.CLASSIFICATION:
        labels = target.astype(str)
        keep: list = []
        # Sorted so the allocation does not depend on value_counts ordering.
        for label in sorted(labels.unique()):
            positions = np.flatnonzero((labels == label).to_numpy())
            share = max(1, int(round(len(positions) * max_rows / len(features))))
            share = min(share, len(positions))
            chosen = rng.choice(positions, size=share, replace=False)
            keep.extend(int(x) for x in chosen)
        keep = sorted(keep)[:max_rows] if len(keep) > max_rows else sorted(keep)
    else:
        keep = sorted(int(x) for x in rng.choice(len(features), size=max_rows, replace=False))
    return features.iloc[keep], target.iloc[keep]
