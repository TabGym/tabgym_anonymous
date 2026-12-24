"""Immutable manifest schemas and scientific split validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal
from collections.abc import Sequence

from tabgym.core.ids import stable_id
from tabgym.core.targets import TaskType


Split = Literal["train", "validation", "evaluation", "excluded"]


@dataclass(frozen=True)
class TableRecord:
    table_id: str
    source_family_id: str
    task_type: TaskType
    split: Split
    row_count: int
    feature_count: int
    class_count: int | None = None
    exclusion_reason: str | None = None

    def validate(self) -> None:
        if not self.table_id or not self.source_family_id:
            raise ValueError("table_id and source_family_id must be non-empty")
        if self.row_count < 1 or self.feature_count < 1:
            raise ValueError(f"{self.table_id}: row and feature counts must be positive")
        if self.split == "excluded" and not self.exclusion_reason:
            raise ValueError(f"{self.table_id}: excluded records require a reason")
        if self.split != "excluded" and self.exclusion_reason is not None:
            raise ValueError(f"{self.table_id}: eligible records cannot have an exclusion reason")
        # Failed catalog loads may not have trustworthy task metadata. The catalog
        # retains that uncertainty; excluded split records need only remain locatable.
        if self.split == "excluded":
            return
        if self.task_type == TaskType.CLASSIFICATION:
            if self.class_count is None or self.class_count < 2:
                raise ValueError(f"{self.table_id}: classification requires at least two classes")
        elif self.class_count is not None:
            raise ValueError(f"{self.table_id}: regression must not define class_count")


@dataclass(frozen=True)
class TableSplitManifest:
    records: tuple[TableRecord, ...]
    seed: int
    generation_version: str = "table-split-v1"
    #: Row cap applied when loading these tables, or None to load them whole.
    #: Carried here rather than passed by callers so a corpus is reproducible from
    #: the manifest alone: the recorded row_counts are only meaningful alongside
    #: the cap that produced them.
    row_subsample_cap: int | None = None

    @classmethod
    def build(
        cls,
        records: Sequence[TableRecord],
        seed: int,
        generation_version: str = "table-split-v1",
        row_subsample_cap: int | None = None,
    ) -> TableSplitManifest:
        manifest = cls(tuple(records), int(seed), generation_version, row_subsample_cap)
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if not self.records:
            raise ValueError("table split manifest cannot be empty")
        seen_tables: set[str] = set()
        family_splits: dict[str, set[str]] = {}
        for record in self.records:
            record.validate()
            if record.table_id in seen_tables:
                raise ValueError(f"duplicate table_id: {record.table_id}")
            seen_tables.add(record.table_id)
            if record.split != "excluded":
                family_splits.setdefault(record.source_family_id, set()).add(record.split)
        leaking = {family: splits for family, splits in family_splits.items() if len(splits) > 1}
        if leaking:
            family, splits = sorted(leaking.items())[0]
            raise ValueError(
                f"source family {family!r} crosses splits: {', '.join(sorted(splits))}"
            )

    @property
    def manifest_id(self) -> str:
        # Record order is not scientifically meaningful.
        records = sorted((asdict(record) for record in self.records), key=lambda x: x["table_id"])
        payload = {
            "records": records, "seed": self.seed,
            "generation_version": self.generation_version,
        }
        # Only contributes to identity when set, so every manifest frozen before
        # subsampling existed keeps the ID it was frozen under.
        if self.row_subsample_cap is not None:
            payload["row_subsample_cap"] = self.row_subsample_cap
        return stable_id("split", payload)

    def to_dict(self) -> dict:
        return {
            "manifest_id": self.manifest_id,
            "seed": self.seed,
            "generation_version": self.generation_version,
            "records": [asdict(record) for record in self.records],
            "row_subsample_cap": self.row_subsample_cap,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> TableSplitManifest:
        records = tuple(
            TableRecord(**{**item, "task_type": TaskType(item["task_type"])})
            for item in payload["records"]
        )
        manifest = cls(
            records, int(payload["seed"]), payload["generation_version"],
            payload.get("row_subsample_cap"),
        )
        manifest.validate()
        if payload.get("manifest_id") != manifest.manifest_id:
            raise ValueError("table split manifest identity mismatch")
        return manifest
