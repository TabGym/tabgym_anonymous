"""Immutable dataset cataloging and source-family-safe split construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.core.ids import stable_id, stable_seed
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType
from tabgym.core.paths import resolve_path_fields


@dataclass(frozen=True)
class DatasetEligibilityConfig:
    min_rows: int = 64
    max_rows: int = 250_000
    max_features: int = 30
    max_classes: int = 5
    min_class_rows: int = 64
    min_class_prevalence: float = 0.02
    challenge_max_classes: int = 10
    imbalance_uniform_fraction: float = 0.5
    exclude_name_fragments: tuple[str, ...] = ("_IMAGE_", "_ANONYM_")

    def validate(self) -> None:
        if self.min_rows < 2 or self.max_rows < self.min_rows:
            raise ValueError("dataset row bounds are invalid")
        if self.max_features < 1 or not 2 <= self.max_classes <= 26:
            raise ValueError("feature and class bounds are invalid")
        if not self.max_classes <= self.challenge_max_classes <= 26:
            raise ValueError("challenge class bound must include the primary class bound")
        if self.min_class_rows < 2:
            raise ValueError("min_class_rows must be at least two")
        if not 0 < self.min_class_prevalence < 1:
            raise ValueError("min_class_prevalence must be between zero and one")
        if not 0 < self.imbalance_uniform_fraction <= 1:
            raise ValueError("imbalance_uniform_fraction must be in (0, 1]")

    @property
    def config_id(self) -> str:
        self.validate()
        return stable_id("dataset-eligibility", asdict(self))


@dataclass(frozen=True)
class CatalogEntry:
    table_id: str
    source_family_id: str
    task_type: TaskType | None
    row_count: int | None
    feature_count: int | None
    class_count: int | None
    eligible: bool
    exclusion_reason: str | None = None
    benchmark_tier: Literal["primary", "challenge"] | None = None
    class_counts: tuple[tuple[str, int], ...] = ()
    min_class_count: int | None = None
    min_class_prevalence: float | None = None
    classification_kind: Literal["binary", "multiclass"] | None = None
    is_imbalanced: bool | None = None

    def validate(self) -> None:
        if not self.table_id or not self.source_family_id:
            raise ValueError("catalog identities cannot be empty")
        if self.eligible:
            if self.exclusion_reason is not None or self.task_type is None:
                raise ValueError("eligible catalog entries require task metadata only")
            if self.row_count is None or self.row_count < 1:
                raise ValueError("eligible catalog entries require a row count")
            if self.feature_count is None or self.feature_count < 1:
                raise ValueError("eligible catalog entries require a feature count")
            if self.task_type == TaskType.CLASSIFICATION:
                if self.class_count is None or self.class_count < 2:
                    raise ValueError("eligible classification entries require class count")
            elif self.class_count is not None:
                raise ValueError("regression catalog entries cannot define class count")
        elif not self.exclusion_reason:
            raise ValueError("ineligible catalog entries require an exclusion reason")
        if self.eligible and self.benchmark_tier != "primary":
            raise ValueError("eligible entries must belong to the primary benchmark tier")
        if self.benchmark_tier == "challenge" and self.eligible:
            raise ValueError("challenge entries cannot enter the primary split")
        if (
            self.task_type == TaskType.CLASSIFICATION
            and self.row_count is not None
            and (self.eligible or self.class_counts)
        ):
            if not self.class_counts or len(self.class_counts) != self.class_count:
                raise ValueError("classification catalog entries require class counts")
            if sum(count for _, count in self.class_counts) != self.row_count:
                raise ValueError("classification class counts must sum to row count")
            if self.min_class_count != min(count for _, count in self.class_counts):
                raise ValueError("classification minimum class count is inconsistent")
            expected_prevalence = self.min_class_count / self.row_count
            if self.min_class_prevalence is None or abs(
                self.min_class_prevalence - expected_prevalence
            ) > 1e-12:
                raise ValueError("classification minimum prevalence is inconsistent")
            expected_kind = "binary" if self.class_count == 2 else "multiclass"
            if self.classification_kind != expected_kind or self.is_imbalanced is None:
                raise ValueError("classification difficulty metadata is incomplete")
        elif any((
            self.class_counts, self.min_class_count is not None,
            self.min_class_prevalence is not None,
            self.classification_kind is not None, self.is_imbalanced is not None,
        )):
            raise ValueError("non-classification catalog entries cannot define class metadata")


@dataclass(frozen=True)
class DatasetCatalog:
    entries: tuple[CatalogEntry, ...]
    eligibility_config_id: str
    format_version: str = "dataset-catalog-v2"

    def validate(self) -> None:
        if not self.entries or not self.eligibility_config_id:
            raise ValueError("dataset catalog cannot be empty")
        table_ids = [entry.table_id for entry in self.entries]
        if len(table_ids) != len(set(table_ids)):
            raise ValueError("dataset catalog contains duplicate table IDs")
        for entry in self.entries:
            entry.validate()

    @property
    def catalog_id(self) -> str:
        self.validate()
        entries = sorted((asdict(entry) for entry in self.entries), key=lambda row: row["table_id"])
        return stable_id("dataset-catalog", {
            "entries": entries,
            "eligibility_config_id": self.eligibility_config_id,
            "format_version": self.format_version,
        })

    def to_dict(self) -> dict[str, Any]:
        return {"catalog_id": self.catalog_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetCatalog:
        entries = tuple(CatalogEntry(**{
            **entry,
            "task_type": None if entry["task_type"] is None else TaskType(entry["task_type"]),
            "class_counts": tuple(tuple(item) for item in entry.get("class_counts", ())),
        }) for entry in payload["entries"])
        catalog = cls(entries, payload["eligibility_config_id"], payload["format_version"])
        catalog.validate()
        if payload.get("catalog_id") != catalog.catalog_id:
            raise ValueError("dataset catalog identity mismatch")
        return catalog


def _classification_metadata(
    target: Any, config: DatasetEligibilityConfig
) -> tuple[dict[str, Any], str | None]:
    counts = tuple(sorted(
        (str(label), int(count))
        for label, count in target.astype(str).value_counts(dropna=False).items()
    ))
    class_count = len(counts)
    minimum = min(count for _, count in counts)
    prevalence = minimum / len(target)
    kind = "binary" if class_count == 2 else "multiclass"
    metadata = {
        "class_counts": counts,
        "min_class_count": minimum,
        "min_class_prevalence": prevalence,
        "classification_kind": kind,
        "is_imbalanced": prevalence < config.imbalance_uniform_fraction / class_count,
    }
    if class_count > config.challenge_max_classes:
        return metadata, "too_many_classes"
    if minimum < config.min_class_rows:
        return metadata, "too_few_class_rows"
    if class_count > config.max_classes:
        return metadata, "challenge:class_count"
    if prevalence < config.min_class_prevalence:
        return metadata, "challenge:rare_class"
    return metadata, None


#: Row cap applied to evaluation tables instead of excluding them outright.
#: Large enough that every benchmark table keeps far more query rows than any
#: episode consumes, small enough that normalization stays tractable.
EVALUATION_ROW_CAP = 250_000


def evaluation_eligibility_config(
    *, queries_per_class: int = 32, support_size: int = 64,
    min_class_rows: int = 16,
) -> DatasetEligibilityConfig:
    """Eligibility for deciding *test-suite membership*, not training curation.

    The defaults on DatasetEligibilityConfig answer a different question: which
    tables are convenient to train on. Applied to a benchmark they silently
    redefine it -- max_features=30 removed 14 of TabArena's 48 tables and 4 of
    LLMTabBench's 24, even though LLMTabBench's own paper describes its datasets
    as spanning 4 to 41 features. Every one of those rules excludes on grounds
    correlated with difficulty (wide tables, rare classes, large files), so a
    suite filtered this way reports better numbers than the benchmark warrants.

    A test set may only drop what genuinely cannot be scored:

    * features -- unbounded here. The renderer's token budget is the real
      constraint and already drops demonstrations to fit, recording how many
      survived, so a wide table yields a smaller support set rather than nothing.
    * rows -- not an exclusion at all. Oversized tables are subsampled to
      EVALUATION_ROW_CAP; see subsample_rows.
    * classes per table -- capped only by the 26 answer symbols A-Z.
    * rows per class -- must supply the queries the evaluation sampler asks for
      plus one support row, which is a real limit rather than a preference.
    """

    return DatasetEligibilityConfig(
        min_rows=min_class_rows + support_size,
        # Deliberately not an exclusion bound: oversized tables are subsampled to
        # EVALUATION_ROW_CAP by the row_cap argument to build_dataset_catalog.
        max_rows=1_000_000_000,
        max_features=100_000,
        max_classes=26,
        challenge_max_classes=26,
        # The evaluation sampler adapts its query count to what a class can
        # supply, so the admission floor is a floor, not queries_per_class + 1.
        # Requiring the latter excluded tables the sampler can actually score.
        min_class_rows=min_class_rows,
        # A rare class is a legitimate test case, not a disqualification; the
        # absolute row requirement above is what has to hold.
        min_class_prevalence=1e-9,
        exclude_name_fragments=("_IMAGE_",),
    )


def _shape_exclusion_reason(
    table_id: str, row_count: int, feature_count: int, config: DatasetEligibilityConfig
) -> str | None:
    if any(fragment in table_id for fragment in config.exclude_name_fragments):
        return "excluded_name_pattern"
    if row_count < config.min_rows:
        return "too_few_rows"
    if row_count > config.max_rows:
        return "too_many_rows"
    if feature_count > config.max_features:
        return "too_many_features"
    return None




def summarize_dataset_catalog(catalog: DatasetCatalog) -> dict[str, Any]:
    """Return an audit summary without deciding train/validation/test membership."""

    catalog.validate()
    reasons = dict(Counter(entry.exclusion_reason or "eligible" for entry in catalog.entries))
    return {
        "catalog_id": catalog.catalog_id,
        "candidate_count": len(catalog.entries),
        "primary_count": sum(entry.benchmark_tier == "primary" for entry in catalog.entries),
        "challenge_count": sum(entry.benchmark_tier == "challenge" for entry in catalog.entries),
        "classification_count": sum(
            entry.eligible and entry.task_type == TaskType.CLASSIFICATION for entry in catalog.entries
        ),
        "regression_count": sum(
            entry.eligible and entry.task_type == TaskType.REGRESSION for entry in catalog.entries
        ),
        "binary_count": sum(entry.eligible and entry.classification_kind == "binary" for entry in catalog.entries),
        "multiclass_count": sum(entry.eligible and entry.classification_kind == "multiclass" for entry in catalog.entries),
        "imbalanced_count": sum(entry.eligible and entry.is_imbalanced is True for entry in catalog.entries),
        "outcomes": dict(sorted(reasons.items())),
    }


@dataclass(frozen=True)
class DatasetCatalogJobConfig:
    output_dir: str
    dataset_ids: tuple[str, ...] = ()
    benchmark_suites: tuple[str, ...] = ()
    eligibility: DatasetEligibilityConfig = DatasetEligibilityConfig()
    source_family_overrides: tuple[tuple[str, str], ...] = ()
    shape_overrides: tuple[tuple[str, int | None, int | None], ...] = ()
    retry_exclusion_prefixes: tuple[str, ...] = ()
    #: Subsample oversized tables to this many rows instead of excluding them.
    #: Recorded row counts are the capped ones, so they match what a loader
    #: applying the same cap produces.
    row_cap: int | None = None
    subsample_seed: int = 0

    def validate(self) -> None:
        if not self.output_dir or not (self.dataset_ids or self.benchmark_suites):
            raise ValueError("catalog audit requires an output and candidate datasets")
        if self.row_cap is not None and self.row_cap < 1:
            raise ValueError("row_cap must be positive when set")
        self.eligibility.validate()

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetCatalogJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = resolve_path_fields(json.load(handle), ("output_dir",))
        eligibility = dict(payload.get("eligibility", {}))
        config = cls(
            output_dir=payload["output_dir"],
            dataset_ids=tuple(payload.get("dataset_ids", ())),
            benchmark_suites=tuple(payload.get("benchmark_suites", ())),
            eligibility=DatasetEligibilityConfig(**{
                **eligibility,
                "exclude_name_fragments": tuple(eligibility.get(
                    "exclude_name_fragments", DatasetEligibilityConfig().exclude_name_fragments
                )),
            }),
            source_family_overrides=tuple(
                (str(key), str(value))
                for key, value in payload.get("source_family_overrides", {}).items()
            ),
            shape_overrides=tuple(
                (str(key), value[0], value[1])
                for key, value in payload.get("shape_overrides", {}).items()
            ),
            retry_exclusion_prefixes=tuple(payload.get("retry_exclusion_prefixes", ())),
            row_cap=payload.get("row_cap"),
            subsample_seed=int(payload.get("subsample_seed", 0)),
        )
        config.validate()
        return config










@dataclass(frozen=True)
class SplitPolicy:
    evaluation_table_ids: tuple[str, ...]
    validation_families_per_task: int = 2
    seed: int = 0
    generation_version: str = "source-family-stratified-v1"
    #: Test suites whose member tables may never enter train or validation. Their
    #: whole source families are withheld, so an alternate upload of an evaluated
    #: table cannot re-enter through a different registry name.
    held_out_suites: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.evaluation_table_ids or len(set(self.evaluation_table_ids)) != len(self.evaluation_table_ids):
            raise ValueError("evaluation table IDs must be non-empty and unique")
        if self.validation_families_per_task < 1:
            raise ValueError("validation_families_per_task must be positive")
        if len(set(self.held_out_suites)) != len(self.held_out_suites):
            raise ValueError("held_out_suites must be unique")
        if self.held_out_suites:
            from tabgym.data.contamination import held_out_table_ids

            held_out_table_ids(self.held_out_suites)


def build_table_split(catalog: DatasetCatalog, policy: SplitPolicy) -> TableSplitManifest:
    """Assign whole source families, stratifying validation by task type."""

    catalog.validate()
    policy.validate()
    by_id = {entry.table_id: entry for entry in catalog.entries}
    unknown = sorted(set(policy.evaluation_table_ids) - set(by_id))
    if unknown:
        raise ValueError(f"evaluation tables absent from catalog: {', '.join(unknown)}")
    invalid_eval = [table_id for table_id in policy.evaluation_table_ids if not by_id[table_id].eligible]
    if invalid_eval:
        raise ValueError(f"evaluation tables are ineligible: {', '.join(sorted(invalid_eval))}")

    eligible = [entry for entry in catalog.entries if entry.eligible]
    evaluation_families = {
        by_id[table_id].source_family_id for table_id in policy.evaluation_table_ids
    }

    # Test-suite members are withheld by whole source family so an alternate upload
    # of an evaluated table cannot re-enter training under a different registry name.
    # Tables already assigned to evaluation keep that assignment; the rest become
    # explicit "excluded" records carrying the suite that ruled them out.
    held_out_families: dict[str, str] = {}
    if policy.held_out_suites:
        from tabgym.data.contamination import held_out_reasons

        for table_id, reason in held_out_reasons(policy.held_out_suites).items():
            entry = by_id.get(table_id)
            if entry is None or entry.source_family_id in evaluation_families:
                continue
            existing = held_out_families.get(entry.source_family_id)
            held_out_families[entry.source_family_id] = (
                reason if existing is None else min(existing, reason)
            )

    family_tasks: dict[str, set[TaskType]] = {}
    for entry in eligible:
        family_tasks.setdefault(entry.source_family_id, set()).add(entry.task_type)
    mixed = [family for family, tasks in family_tasks.items() if len(tasks) != 1]
    if mixed:
        raise ValueError(f"source families mix task types: {', '.join(sorted(mixed))}")

    validation_families: set[str] = set()
    for task_type in TaskType:
        candidates = sorted(
            family for family, tasks in family_tasks.items()
            if next(iter(tasks)) == task_type
            and family not in evaluation_families
            and family not in held_out_families
        )
        ranked = sorted(
            candidates,
            key=lambda family: (stable_seed(policy.seed, task_type.value, family), family),
        )
        if len(ranked) <= policy.validation_families_per_task:
            raise ValueError(f"insufficient {task_type.value} families for train and validation")
        validation_families.update(ranked[:policy.validation_families_per_task])

    records: list[TableRecord] = []
    for entry in catalog.entries:
        if not entry.eligible:
            records.append(TableRecord(
                entry.table_id, entry.source_family_id,
                entry.task_type or TaskType.CLASSIFICATION, "excluded",
                entry.row_count or 1, entry.feature_count or 1,
                entry.class_count if entry.task_type == TaskType.CLASSIFICATION else None,
                entry.exclusion_reason,
            ))
            continue
        if (
            entry.source_family_id not in evaluation_families
            and entry.source_family_id in held_out_families
        ):
            records.append(TableRecord(
                entry.table_id, entry.source_family_id, entry.task_type, "excluded",
                entry.row_count, entry.feature_count,
                entry.class_count if entry.task_type == TaskType.CLASSIFICATION else None,
                held_out_families[entry.source_family_id],
            ))
            continue
        split = (
            "evaluation" if entry.source_family_id in evaluation_families
            else "validation" if entry.source_family_id in validation_families
            else "train"
        )
        records.append(TableRecord(
            entry.table_id, entry.source_family_id, entry.task_type, split,
            entry.row_count, entry.feature_count, entry.class_count,
        ))
    return TableSplitManifest.build(
        records, seed=policy.seed, generation_version=policy.generation_version
    )


@dataclass(frozen=True)
class CatalogSplitJobConfig:
    output_dir: str
    dataset_ids: tuple[str, ...]
    eligibility: DatasetEligibilityConfig
    split_policy: SplitPolicy
    source_family_overrides: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_json(cls, path: str | Path) -> CatalogSplitJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = resolve_path_fields(json.load(handle), ("output_dir",))
        return cls(
            output_dir=payload["output_dir"],
            dataset_ids=tuple(payload["dataset_ids"]),
            eligibility=DatasetEligibilityConfig(**{
                **payload.get("eligibility", {}),
                "challenge_max_classes": payload.get("eligibility", {}).get(
                    "challenge_max_classes",
                    max(
                        DatasetEligibilityConfig().challenge_max_classes,
                        payload.get("eligibility", {}).get(
                            "max_classes", DatasetEligibilityConfig().max_classes
                        ),
                    ),
                ),
                "exclude_name_fragments": tuple(
                    payload.get("eligibility", {}).get(
                        "exclude_name_fragments",
                        DatasetEligibilityConfig().exclude_name_fragments,
                    )
                ),
            }),
            split_policy=SplitPolicy(**{
                **payload["split_policy"],
                "evaluation_table_ids": tuple(
                    payload["split_policy"]["evaluation_table_ids"]
                ),
                "held_out_suites": tuple(
                    payload["split_policy"].get("held_out_suites", ())
                ),
            }),
            source_family_overrides=tuple(
                (str(key), str(value))
                for key, value in payload.get("source_family_overrides", {}).items()
            ),
        )




@dataclass(frozen=True)
class FrozenCatalogSplitJobConfig:
    catalog_path: str
    catalog_id: str
    output_path: str
    split_policy: SplitPolicy

    def validate(self) -> None:
        if not all((self.catalog_path, self.catalog_id, self.output_path)):
            raise ValueError("frozen catalog split paths and identity cannot be empty")
        self.split_policy.validate()

    @classmethod
    def from_json(cls, path: str | Path) -> FrozenCatalogSplitJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = resolve_path_fields(
                json.load(handle), ("catalog_path", "output_path")
            )
        policy = dict(payload["split_policy"])
        policy["evaluation_table_ids"] = tuple(policy["evaluation_table_ids"])
        policy["held_out_suites"] = tuple(policy.get("held_out_suites", ()))
        config = cls(
            catalog_path=payload["catalog_path"],
            catalog_id=payload["catalog_id"],
            output_path=payload["output_path"],
            split_policy=SplitPolicy(**policy),
        )
        config.validate()
        return config


def run_frozen_catalog_split_job(
    config: FrozenCatalogSplitJobConfig,
) -> TableSplitManifest:
    """Assign a reviewed immutable catalog without downloading datasets again."""

    config.validate()
    catalog = DatasetCatalog.from_dict(read_json(config.catalog_path))
    if catalog.catalog_id != config.catalog_id:
        raise ValueError("split job points to a different dataset catalog")
    split = build_table_split(catalog, config.split_policy)
    output = Path(config.output_path)
    if output.exists():
        existing = TableSplitManifest.from_dict(read_json(output))
        if existing != split:
            raise FileExistsError(f"incompatible split already exists at {output}")
        return existing
    write_json_atomic(output, split.to_dict())
    return split
