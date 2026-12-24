"""Source-level episode identities, independent of prompt rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import math
from typing import Any
from collections.abc import Sequence

from tabgym.core.ids import stable_id
from tabgym.core.targets import TaskType


@dataclass(frozen=True)
class SourceEpisode:
    split_manifest_id: str
    table_id: str
    source_family_id: str
    task_type: TaskType
    support_row_ids: tuple[str, ...]
    query_row_id: str
    feature_ids: tuple[str, ...]
    episode_seed: int
    query_target: str
    target_protocol_id: str
    class_choices: tuple[str, ...] = ()
    label_to_symbol: tuple[tuple[str, str], ...] = ()
    support_targets: tuple[str, ...] = ()
    regression_scale: float | None = None
    regression_fallback: float | None = None

    @classmethod
    def build(
        cls,
        *,
        split_manifest_id: str,
        table_id: str,
        source_family_id: str,
        task_type: TaskType,
        support_row_ids: Sequence[str],
        query_row_id: str,
        feature_ids: Sequence[str],
        episode_seed: int,
        query_target: str,
        target_protocol_id: str,
        class_choices: Sequence[str] = (),
        label_to_symbol: Sequence[tuple[str, str]] = (),
        support_targets: Sequence[str] = (),
        regression_scale: float | None = None,
        regression_fallback: float | None = None,
    ) -> SourceEpisode:
        episode = cls(
            split_manifest_id=split_manifest_id,
            table_id=table_id,
            source_family_id=source_family_id,
            task_type=TaskType(task_type),
            support_row_ids=tuple(str(row_id) for row_id in support_row_ids),
            query_row_id=str(query_row_id),
            feature_ids=tuple(str(feature_id) for feature_id in feature_ids),
            episode_seed=int(episode_seed),
            query_target=str(query_target),
            target_protocol_id=target_protocol_id,
            class_choices=tuple(str(choice) for choice in class_choices),
            label_to_symbol=tuple((str(label), str(symbol)) for label, symbol in label_to_symbol),
            support_targets=tuple(str(target) for target in support_targets),
            regression_scale=None if regression_scale is None else float(regression_scale),
            regression_fallback=None if regression_fallback is None else float(regression_fallback),
        )
        episode.validate()
        return episode

    def validate(self) -> None:
        required = {
            "split_manifest_id": self.split_manifest_id,
            "table_id": self.table_id,
            "source_family_id": self.source_family_id,
            "query_row_id": self.query_row_id,
            "query_target": self.query_target,
            "target_protocol_id": self.target_protocol_id,
        }
        empty = [name for name, value in required.items() if not value]
        if empty:
            raise ValueError(f"source episode has empty required fields: {', '.join(empty)}")
        if not self.feature_ids or len(self.feature_ids) != len(set(self.feature_ids)):
            raise ValueError("feature_ids must be non-empty and unique")
        if len(self.support_row_ids) != len(set(self.support_row_ids)):
            raise ValueError("support_row_ids must be unique")
        if self.query_row_id in self.support_row_ids:
            raise ValueError("query row cannot appear in the support set")
        if self.support_targets and len(self.support_targets) != len(self.support_row_ids):
            raise ValueError("support targets must align with support row IDs")

        if self.task_type == TaskType.CLASSIFICATION:
            if len(self.class_choices) < 2 or len(self.class_choices) != len(set(self.class_choices)):
                raise ValueError("classification episodes require at least two unique class choices")
            mapping = dict(self.label_to_symbol)
            if len(mapping) != len(self.label_to_symbol):
                raise ValueError("classification label mapping contains duplicate labels")
            if set(mapping) != set(self.class_choices):
                raise ValueError("classification label mapping must cover every class exactly")
            if len(set(mapping.values())) != len(mapping) or any(not symbol for symbol in mapping.values()):
                raise ValueError("classification answer symbols must be non-empty and unique")
            if self.query_target not in mapping:
                raise ValueError("classification query target is not a declared class")
            if self.support_targets and any(target not in mapping for target in self.support_targets):
                raise ValueError("classification support target is not a declared class")
            if self.regression_scale is not None or self.regression_fallback is not None:
                raise ValueError("classification episodes cannot contain regression statistics")
        else:
            if self.class_choices or self.label_to_symbol:
                raise ValueError("regression episodes cannot contain class metadata")
            try:
                target = float(self.query_target)
            except ValueError as error:
                raise ValueError("regression query target must be numeric") from error
            numeric = (target, self.regression_scale, self.regression_fallback)
            if any(value is None or not math.isfinite(value) for value in numeric):
                raise ValueError("regression target, scale, and fallback must be finite")
            if self.regression_scale <= 0:
                raise ValueError("regression scale must be positive")

    @cached_property
    def episode_id(self) -> str:
        # Computed once per object: the hash runs over every field, and a long
        # episode has hundreds of rows. The object is frozen, so the value holds.
        payload = asdict(self)
        # Preserve identities of v1 artifacts that predate auditable support targets.
        if not self.support_targets:
            payload.pop("support_targets")
        return stable_id("episode", payload)

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SourceEpisode:
        data = dict(payload)
        expected_id = data.pop("episode_id", None)
        data["task_type"] = TaskType(data["task_type"])
        episode = cls.build(**data)
        if expected_id != episode.episode_id:
            raise ValueError("source episode identity mismatch")
        return episode
