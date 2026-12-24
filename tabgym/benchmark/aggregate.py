"""Table-level scientific aggregation over immutable prediction rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, ClassVar
from collections.abc import Iterable

import numpy as np
from sklearn.metrics import (
    recall_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.benchmark.utility import METRIC_IS_HIGHER_BETTER
from tabgym.data.splits import DatasetCatalog
from tabgym.benchmark.predictions import iter_prediction_rows, load_prediction_manifest
from tabgym.benchmark.protocols import protocol_family
from tabgym.benchmark.protocols import protocol_metric as _benchmark_protocol_metric
from tabgym.benchmark.task_metrics import cross_set_auc, has_shared_support_sets, per_support_set, table_metric
from tabgym.core.ids import stable_id, stable_seed
from tabgym.core.paths import resolve_path_fields


@dataclass(frozen=True)
class AggregationJobConfig:
    prediction_artifact_dir: str
    prediction_manifest_id: str
    output_dir: str
    catalog_path: str | None = None
    catalog_id: str | None = None
    bootstrap_replicates: int = 0
    bootstrap_seed: int = 20260812
    grouping_fields: tuple[str, ...] = ()
    prerequisite_artifact_path: str | None = None
    prerequisite_id: str | None = None
    benchmark: str | None = None
    model_label: str | None = None
    support_size: int | None = None
    aggregation_version: str = "dataset-metrics-v3"

    PATH_FIELDS: ClassVar[tuple[str, ...]] = (
        "prediction_artifact_dir", "output_dir", "catalog_path",
        "prerequisite_artifact_path",
    )

    def validate(self) -> None:
        if not all((self.prediction_artifact_dir, self.prediction_manifest_id,
                    self.output_dir, self.aggregation_version)):
            raise ValueError("aggregation job fields cannot be empty")
        if bool(self.catalog_path) != (self.catalog_id is not None):
            raise ValueError("catalog path and identity must be supplied together")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates cannot be negative")
        if len(set(self.grouping_fields)) != len(self.grouping_fields) or any(
            not field for field in self.grouping_fields
        ):
            raise ValueError("aggregation grouping fields must be non-empty and unique")
        if (self.prerequisite_artifact_path is None) != (self.prerequisite_id is None):
            raise ValueError("aggregation prerequisite path and identity must be supplied together")
        if (self.benchmark is None) != (self.model_label is None):
            raise ValueError("aggregation benchmark and model label must be supplied together")
        if self.support_size is not None and self.support_size < 0:
            raise ValueError("aggregation support size cannot be negative")

    @property
    def aggregation_id(self) -> str:
        self.validate()
        identity = {
            "prediction_manifest_id": self.prediction_manifest_id,
            "catalog_id": self.catalog_id,
            "aggregation_version": self.aggregation_version,
        }
        # Optional settings enter the identity only when set, so v1 jobs that
        # never had them keep their ids.
        if self.bootstrap_replicates:
            identity.update({
                "bootstrap_replicates": self.bootstrap_replicates,
                "bootstrap_seed": self.bootstrap_seed,
            })
        if self.grouping_fields:
            identity["grouping_fields"] = self.grouping_fields
        if self.prerequisite_id:
            identity["prerequisite_id"] = self.prerequisite_id
        if self.benchmark is not None:
            identity.update({
                "benchmark": self.benchmark,
                "model_label": self.model_label,
                "support_size": self.support_size,
            })
        return stable_id("aggregation", identity)

    def to_dict(self) -> dict[str, Any]:
        return {"aggregation_id": self.aggregation_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AggregationJobConfig:
        data = resolve_path_fields(dict(payload), cls.PATH_FIELDS)
        expected = data.pop("aggregation_id", None)
        if "grouping_fields" in data:
            data["grouping_fields"] = tuple(data["grouping_fields"])
        config = cls(**data)
        config.validate()
        if expected is not None and expected != config.aggregation_id:
            raise ValueError("aggregation job identity mismatch")
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> AggregationJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("aggregation configuration root must be an object")
        return cls.from_dict(payload)


#: Each benchmark scores each problem type with its own metric and the three
#: (per benchmark) are not interchangeable, so they are summarized separately
#: and never pooled. Direction travels with the metric: only ROC AUC and R²
#: improve upward.
PROTOCOL_METRICS = {
    metric: METRIC_IS_HIGHER_BETTER[metric]
    for metric in ("roc_auc", "log_loss", "root_mean_squared_error", "r2")
}


def _protocol_kind(
    task_type: str, entry: Any, table_rows: list[dict[str, Any]],
) -> str:
    """This table's problem kind: binary, multiclass or regression."""

    if task_type != "classification":
        return "regression"
    kind = getattr(entry, "classification_kind", None)
    if kind is None:
        # The catalog is optional and the aggregation job does not currently pass
        # one, so fall back to the class count the episodes themselves declare.
        kind = "binary" if len(table_rows[0]["class_choices"]) == 2 else "multiclass"
    return str(kind)


def _protocol_metric(
    task_type: str, entry: Any, table_rows: list[dict[str, Any]],
    benchmark: str | None = None,
) -> str:
    """Name the metric the benchmark assigns this table's problem type.

    Without a benchmark label the BeyondArena row applies, which is what every
    aggregation written before the label was threaded through used. Reference
    pools are built on BeyondArena validation corpora, so their call site
    relies on that default.
    """

    kind = _protocol_kind(task_type, entry, table_rows)
    metric = _benchmark_protocol_metric(benchmark or "beyondarena", kind)
    # The aggregation stores raw RMSE under the benchmark's own name; the
    # normalized form is the explorer's alias for the same game.
    return "root_mean_squared_error" if metric == "normalized_rmse" else metric


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _classification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    choices = list(rows[0]["class_choices"])
    if any(list(row["class_choices"]) != choices for row in rows):
        raise ValueError("classification choices changed within a table")

    # An episode whose gold label is not among the offered options cannot be
    # answered correctly by any prediction, so it is counted rather than scored.
    unreachable_rate = float(np.mean([
        row["gold_label"] not in row["class_choices"] for row in rows
    ]))
    scored = [row for row in rows if row["gold_label"] in choices]
    if not scored:
        return {
            "num_queries": len(rows),
            "unreachable_gold_rate": unreachable_rate,
            "scored_queries": 0,
            "is_degenerate": True,
        }
    rows = scored
    gold = [row["gold_label"] for row in rows]
    predicted = [row["predicted_label"] for row in rows]
    probability_matrix = np.asarray([
        [row["probabilities_by_label"][label] for label in choices] for row in rows
    ])
    choice_index = {label: index for index, label in enumerate(choices)}
    gold_indices = np.asarray([choice_index[label] for label in gold])
    coverage = [
        row.get("represented_class_count") / len(choices)
        for row in rows if row.get("represented_class_count") is not None
    ]
    missing = [
        bool(row["missing_classes"])
        for row in rows if row.get("missing_classes") is not None
    ]
    metrics: dict[str, Any] = {
        "num_queries": len(rows),
        "accuracy": float(np.mean(np.equal(gold, predicted))),
        "balanced_accuracy": float(balanced_accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, labels=choices, average="macro", zero_division=0)),
        "log_loss": float(-np.mean(np.log(np.clip(
            probability_matrix[np.arange(len(rows)), gold_indices], 1e-12, 1.0
        )))),
        "mean_support_class_coverage": float(np.mean(coverage)) if coverage else None,
        "missing_class_episode_rate": float(np.mean(missing)) if missing else None,
        # Per class, not just averaged: a macro mean hides a class the model
        # never predicts, which is exactly the failure imbalanced tables produce.
        "per_class_recall": {
            label: float(value) for label, value in zip(
                choices,
                recall_score(gold, predicted, labels=choices, average=None, zero_division=0),
            )
        },
        # A non-zero rate invalidates the table's score rather than lowering it;
        # the remaining metrics describe only the answerable episodes.
        "unreachable_gold_rate": unreachable_rate,
        "scored_queries": len(rows),
        "is_degenerate": len(set(gold)) < 2,
    }
    # Probability mass the model placed on the declared options before
    # renormalization. Low mass means the answer was mostly spent elsewhere, so
    # the renormalized distribution is confident about a choice never really made.
    option_masses = [
        float(row["option_mass"]) for row in rows if row.get("option_mass") is not None
    ]
    if option_masses:
        metrics["mean_option_mass"] = float(np.mean(option_masses))
    # A plain cell ranks every row of the table. A shared-support cell counts
    # only the pairs whose rows come from different support sets
    # (task_metrics.cross_set_auc), the quantity a plain cell measures; the
    # *_per_set keys add the mean inside each set, for fits of cells on one
    # shared corpus. PR AUC is not a count of pairs and stays pooled.
    ranking = {}
    if len(choices) == 2 and len(set(gold)) == 2:
        ranking["roc_auc"] = lambda group: _binary_ranking(group, choices, roc_auc_score)
        ranking["pr_auc"] = lambda group: _binary_ranking(group, choices, average_precision_score)
    elif len(choices) > 2 and len(set(gold)) == len(choices):
        ranking["macro_ovr_roc_auc"] = lambda group: _macro_ovr_roc_auc(group, choices)
    shared = has_shared_support_sets(rows)
    for name, score in ranking.items():
        metrics[name] = score(rows)
        if shared:
            metrics[f"{name}_per_set"] = per_support_set(rows, score)
    if shared and "roc_auc" in ranking:
        metrics["roc_auc"] = _finite(cross_set_auc(
            [row["gold_label"] == choices[1] for row in rows],
            [row["probabilities_by_label"][choices[1]] for row in rows],
            [row["support_set_seed"] for row in rows]))
    if shared and "macro_ovr_roc_auc" in ranking:
        from tabgym.benchmark.task_metrics import cross_set_table_roc_auc

        metrics["macro_ovr_roc_auc"] = _finite(cross_set_table_roc_auc(
            [row["gold_label"] for row in rows], [row["probabilities_by_label"] for row in rows],
            [row["support_set_seed"] for row in rows]))
    return metrics


def _binary_ranking(rows: list[dict[str, Any]], choices: list[str], score) -> float | None:
    binary = np.asarray([row["gold_label"] == choices[1] for row in rows], dtype=int)
    if len(set(binary.tolist())) < 2:
        return None
    return _finite(score(binary, [row["probabilities_by_label"][choices[1]] for row in rows]))


def _macro_ovr_roc_auc(rows: list[dict[str, Any]], choices: list[str]) -> float | None:
    if {row["gold_label"] for row in rows} != set(choices):
        return None
    index = {label: position for position, label in enumerate(choices)}
    one_hot = np.eye(len(choices))[[index[row["gold_label"]] for row in rows]]
    matrix = np.asarray([[row["probabilities_by_label"][label] for label in choices] for row in rows])
    return _finite(roc_auc_score(one_hot, matrix, average="macro", multi_class="ovr"))


def _regression_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gold = np.asarray([row["gold"] for row in rows], dtype=float)
    predicted = np.asarray([row["effective_prediction"] for row in rows], dtype=float)
    scales = np.asarray([row["regression_scale"] for row in rows], dtype=float)
    errors = predicted - gold
    denominator = float(np.sum((gold - np.mean(gold)) ** 2))
    return {
        "num_queries": len(rows),
        "parse_failure_rate": float(np.mean([not row["parsed"] for row in rows])),
        # Reported beside the parse-failure rate; rows written before the field
        # existed count as not truncated.
        "truncation_rate": float(np.mean([bool(row.get("truncated", False)) for row in rows])),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "normalized_mae": float(np.mean(np.abs(errors) / scales)),
        # BeyondArena scores regression by RMSE, so the normalized form has to
        # exist here too or its tables cannot be aggregated on their own metric.
        "normalized_rmse": _finite(
            float(np.sqrt(np.mean((errors / scales) ** 2)))
        ),
        "r2": _finite(1.0 - np.sum(errors ** 2) / denominator) if denominator > 0 else None,
    }


def _bootstrap_mean_interval(
    values: list[float], *, replicates: int, seed: int
) -> tuple[float, float] | None:
    if replicates == 0 or not values:
        return None
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    samples = rng.choice(array, size=(replicates, len(array)), replace=True).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


def _summarize_tables(
    table_rows: list[dict[str, Any]], metric: str, *,
    bootstrap_replicates: int = 0, bootstrap_seed: int = 0,
) -> dict[str, Any]:
    # A dataset run over many splits contributes many tables, and those splits are
    # correlated views of one table rather than independent evidence. BeyondArena
    # gives small datasets the most splits (19 for a 195-row table, 1 for a 33k
    # one), so averaging over tables would hand datasets under 1k rows 55% of the
    # mean. Averaging within the dataset first gives every dataset one vote, and
    # bootstrapping those means is a cluster bootstrap: resampling tables would
    # treat 19 correlated splits as 19 independent draws.
    by_dataset: dict[str, list[float]] = defaultdict(list)
    for row in table_rows:
        value = row["metrics"].get(metric)
        if value is not None and math.isfinite(float(value)):
            by_dataset[row["source_family_id"]].append(float(value))
    dataset_means = [mean(values) for _, values in sorted(by_dataset.items())]
    finite_tables = sum(len(values) for values in by_dataset.values())
    interval = _bootstrap_mean_interval(
        dataset_means, replicates=bootstrap_replicates, seed=bootstrap_seed
    )
    return {
        "table_count": len(table_rows),
        "finite_table_count": finite_tables,
        "dataset_count": len(dataset_means),
        "metric": metric,
        "mean": mean(dataset_means) if dataset_means else None,
        "bootstrap_replicates": bootstrap_replicates,
        "ci_95": None if interval is None else list(interval),
    }


def _aggregate_table_group(
    group_key: tuple[Any, ...], table_rows: list[dict[str, Any]], *,
    metadata: dict[str, Any], grouping_fields: tuple[str, ...],
    benchmark: str | None = None,
) -> dict[str, Any]:
    """Aggregate one table/condition cell without retaining unrelated rows."""

    table_id = str(group_key[0])
    task_type = table_rows[0]["task_type"]
    if any(row["task_type"] != task_type for row in table_rows):
        raise ValueError(f"task type changed within table {table_id}")
    entry = metadata.get(table_id)
    metrics = (
        _classification_metrics(table_rows) if task_type == "classification"
        else _regression_metrics(table_rows)
    )
    protocol = _protocol_metric(task_type, entry, table_rows, benchmark=benchmark)
    metrics[f"protocol_{protocol}"] = table_metric(table_rows, protocol)
    return {
        "protocol_kind": _protocol_kind(task_type, entry, table_rows),
        "table_id": table_id,
        "source_family_id": table_rows[0]["source_family_id"],
        "task_type": task_type,
        "classification_kind": entry.classification_kind if entry else None,
        "is_imbalanced": entry.is_imbalanced if entry else None,
        "benchmark_tier": entry.benchmark_tier if entry else None,
        "condition": dict(zip(
                grouping_fields, group_key[1:], strict=True,
            )),
        "protocol_metric": protocol,
        "metrics": metrics,
    }


def _summarize_aggregation(
    table_metrics: list[dict[str, Any]], *, grouping_fields: tuple[str, ...],
    bootstrap_replicates: int, bootstrap_seed: int,
) -> dict[str, Any]:
    """Build benchmark summaries from compact table-level metrics."""

    def build_summaries(selected_rows: list[dict[str, Any]], seed_namespace: str) -> dict[str, Any]:
        classification = [
            row for row in selected_rows if row["task_type"] == "classification"
        ]
        regression = [row for row in selected_rows if row["task_type"] == "regression"]
        summaries: dict[str, Any] = {}

        def summarize(
            selected: list[dict[str, Any]], metric: str, stratum: str
        ) -> dict[str, Any]:
            return _summarize_tables(
                selected, metric,
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=stable_seed(bootstrap_seed, seed_namespace, stratum, metric),
            )

        if classification:
            summaries["classification"] = summarize(
                classification, "balanced_accuracy", "classification"
            )
            for stratum, selected in (
                ("binary", [row for row in classification if row["classification_kind"] == "binary"]),
                ("multiclass", [row for row in classification if row["classification_kind"] == "multiclass"]),
                ("imbalanced", [row for row in classification if row["is_imbalanced"] is True]),
            ):
                if selected:
                    summaries[f"classification_{stratum}"] = summarize(
                        selected, "balanced_accuracy", f"classification_{stratum}"
                    )
        if regression:
            summaries["regression"] = summarize(regression, "normalized_mae", "regression")
        for protocol, higher_is_better in PROTOCOL_METRICS.items():
            selected = [row for row in selected_rows if row["protocol_metric"] == protocol]
            if not selected:
                continue
            kinds = Counter(row.get("protocol_kind") for row in selected)
            summary = summarize(selected, f"protocol_{protocol}", f"protocol_{protocol}")
            summary["higher_is_better"] = higher_is_better
            summary["kind_counts"] = {str(kind): count for kind, count in sorted(
                kinds.items(), key=lambda item: str(item[0])
            )}
            summaries[f"protocol_{protocol}"] = summary
            # STRABLE and MulTaBench score binary and multiclass tables on the
            # same ROC AUC, and a binary AUC and a macro one-vs-rest AUC are
            # different games. The pooled mean stays for continuity; the
            # per-kind means are what a suite with both kinds is read on.
            if len(kinds) > 1:
                for kind in sorted(str(k) for k in kinds):
                    stratum = f"protocol_{protocol}_{kind}"
                    kind_rows = [
                        row for row in selected if str(row.get("protocol_kind")) == kind
                    ]
                    kind_summary = summarize(kind_rows, f"protocol_{protocol}", stratum)
                    kind_summary["higher_is_better"] = higher_is_better
                    kind_summary["kind_counts"] = {kind: len(kind_rows)}
                    summaries[stratum] = kind_summary
        return summaries

    summaries = build_summaries(table_metrics, "all") if not grouping_fields else {}
    condition_summaries: list[dict[str, Any]] = []
    if grouping_fields:
        conditions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in table_metrics:
            condition_key = json.dumps(row["condition"], sort_keys=True, separators=(",", ":"))
            conditions[condition_key].append(row)
        for condition_key in sorted(conditions):
            condition_summaries.append({
                "condition": json.loads(condition_key),
                "summaries": build_summaries(conditions[condition_key], condition_key),
            })
    return {
        "grouping_fields": list(grouping_fields),
        "table_metrics": table_metrics,
        "summaries": summaries,
        "condition_summaries": condition_summaries,
    }


def _group_key(row: dict[str, Any], grouping_fields: tuple[str, ...]) -> tuple[Any, ...]:
    """The aggregation cell a prediction row belongs to: table id plus condition."""

    missing = [field for field in grouping_fields if field not in row]
    if missing:
        raise ValueError(f"prediction row is missing grouping fields: {', '.join(missing)}")
    return (row["table_id"], *(row[field] for field in grouping_fields))


def aggregate_predictions(
    rows: list[dict[str, Any]], catalog: DatasetCatalog | None = None, *,
    bootstrap_replicates: int = 0, bootstrap_seed: int = 0,
    grouping_fields: tuple[str, ...] = (), benchmark: str | None = None,
) -> dict[str, Any]:
    if len(set(grouping_fields)) != len(grouping_fields):
        raise ValueError("aggregation grouping fields must be unique")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row, grouping_fields)].append(row)
    metadata = {entry.table_id: entry for entry in catalog.entries} if catalog else {}
    table_metrics = [
        _aggregate_table_group(
            group_key, grouped[group_key], metadata=metadata,
            grouping_fields=grouping_fields, benchmark=benchmark,
        )
        for group_key in sorted(grouped, key=lambda key: tuple(map(str, key)))
    ]
    return _summarize_aggregation(
        table_metrics, grouping_fields=grouping_fields,
        bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed,
    )


def aggregate_contiguous_predictions(
    rows: Iterable[dict[str, Any]], catalog: DatasetCatalog | None = None, *,
    bootstrap_replicates: int = 0, bootstrap_seed: int = 0,
    grouping_fields: tuple[str, ...] = (), benchmark: str | None = None,
) -> dict[str, Any]:
    """Aggregate a cell-contiguous prediction stream with bounded row memory.

    Only the current cell is held, so memory scales with the largest cell
    rather than the whole artifact.
    """

    if len(set(grouping_fields)) != len(grouping_fields):
        raise ValueError("aggregation grouping fields must be unique")
    metadata = {entry.table_id: entry for entry in catalog.entries} if catalog else {}
    completed: set[tuple[Any, ...]] = set()
    current_key: tuple[Any, ...] | None = None
    current_rows: list[dict[str, Any]] = []
    table_metrics: list[dict[str, Any]] = []

    def finish() -> None:
        if current_key is None:
            return
        table_metrics.append(_aggregate_table_group(
            current_key, current_rows, metadata=metadata,
            grouping_fields=grouping_fields, benchmark=benchmark,
        ))
        completed.add(current_key)

    for row in rows:
        key = _group_key(row, grouping_fields)
        if current_key is not None and key != current_key:
            finish()
            current_rows = []
        if key in completed:
            raise ValueError(f"prediction aggregation cell is non-contiguous: {key}")
        current_key = key
        current_rows.append(row)
    finish()
    table_metrics.sort(key=lambda item: tuple(map(str, (
        item["table_id"], *(item["condition"][field] for field in grouping_fields),
    ))))
    return _summarize_aggregation(
        table_metrics, grouping_fields=grouping_fields,
        bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed,
    )


def run_aggregation_job(config: AggregationJobConfig) -> dict[str, Any]:
    config.validate()
    if config.prerequisite_artifact_path:
        prerequisite = read_json(config.prerequisite_artifact_path)
        observed_ids = {
            value for key, value in prerequisite.items()
            if key.endswith("_id") and isinstance(value, str)
        }
        if config.prerequisite_id not in observed_ids:
            raise ValueError("aggregation prerequisite identity mismatch")
    manifest = load_prediction_manifest(config.prediction_artifact_dir)
    if manifest.manifest_id != config.prediction_manifest_id:
        raise ValueError("aggregation points to a different prediction artifact")
    catalog = _load_catalog(
        config.catalog_path or None, config.catalog_id, owner="aggregation",
    )
    result_path = Path(config.output_dir) / "aggregation.json"
    if result_path.exists():
        existing = read_json(result_path)
        if existing.get("aggregation_id") != config.aggregation_id:
            raise FileExistsError(f"incompatible aggregation already exists at {config.output_dir}")
        return existing
    prediction_rows = iter_prediction_rows(config.prediction_artifact_dir, manifest)
    if config.aggregation_version == "llmtabbench-table-metrics-v2":
        aggregation = aggregate_contiguous_predictions(
            prediction_rows, catalog,
            bootstrap_replicates=config.bootstrap_replicates,
            bootstrap_seed=config.bootstrap_seed,
            grouping_fields=config.grouping_fields,
            benchmark=config.benchmark,
        )
    else:
        aggregation = aggregate_predictions(
            list(prediction_rows), catalog,
            bootstrap_replicates=config.bootstrap_replicates,
            bootstrap_seed=config.bootstrap_seed,
            grouping_fields=config.grouping_fields,
            benchmark=config.benchmark,
        )
    result = {
        "aggregation_id": config.aggregation_id,
        "prediction_manifest_id": manifest.manifest_id,
        "prerequisite_id": config.prerequisite_id,
        "config": config.to_dict(),
        **aggregation,
    }
    write_json_atomic(result_path, result)
    return read_json(result_path)


@dataclass(frozen=True)
class CheckpointComparisonJobConfig:
    reference_prediction_dir: str
    reference_manifest_id: str
    candidate_prediction_dir: str
    candidate_manifest_id: str
    output_dir: str
    catalog_path: str | None = None
    catalog_id: str | None = None
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20260812
    grouping_fields: tuple[str, ...] = ()
    comparison_version: str = "paired-dataset-contrasts-v2"

    PATH_FIELDS: ClassVar[tuple[str, ...]] = (
        "reference_prediction_dir", "candidate_prediction_dir", "output_dir",
        "catalog_path",
    )

    def validate(self) -> None:
        if not all((
            self.reference_prediction_dir, self.reference_manifest_id,
            self.candidate_prediction_dir, self.candidate_manifest_id,
            self.output_dir, self.comparison_version,
        )):
            raise ValueError("comparison job fields cannot be empty")
        if self.reference_manifest_id == self.candidate_manifest_id:
            raise ValueError("comparison requires two distinct prediction manifests")
        if bool(self.catalog_path) != (self.catalog_id is not None):
            raise ValueError("catalog path and identity must be supplied together")
        if self.bootstrap_replicates < 1:
            raise ValueError("comparison requires at least one bootstrap replicate")
        if len(set(self.grouping_fields)) != len(self.grouping_fields) or any(
            not field for field in self.grouping_fields
        ):
            raise ValueError("comparison grouping fields must be non-empty and unique")

    @property
    def comparison_id(self) -> str:
        self.validate()
        return stable_id("checkpoint-comparison", {
            "reference_manifest_id": self.reference_manifest_id,
            "candidate_manifest_id": self.candidate_manifest_id,
            "catalog_id": self.catalog_id,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_seed": self.bootstrap_seed,
            "grouping_fields": self.grouping_fields,
            "comparison_version": self.comparison_version,
        })

    def to_dict(self) -> dict[str, Any]:
        return {"comparison_id": self.comparison_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CheckpointComparisonJobConfig:
        data = resolve_path_fields(dict(payload), cls.PATH_FIELDS)
        expected = data.pop("comparison_id", None)
        if "grouping_fields" in data:
            data["grouping_fields"] = tuple(data["grouping_fields"])
        config = cls(**data)
        config.validate()
        if expected is not None and expected != config.comparison_id:
            raise ValueError("checkpoint comparison identity mismatch")
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> CheckpointComparisonJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("comparison configuration root must be an object")
        return cls.from_dict(payload)


def _load_catalog(
    path: str | None, expected_id: str | None, *, owner: str = "comparison",
) -> DatasetCatalog | None:
    if path is None:
        return None
    catalog = DatasetCatalog.from_dict(read_json(path))
    if catalog.catalog_id != expected_id:
        raise ValueError(f"{owner} points to a different dataset catalog")
    return catalog


def _recorded_benchmark(artifact_dir: str) -> str | None:
    """The benchmark label a prediction artifact records, or None when it records none.

    The label lives in the manifest when the artifact carries one, otherwise in
    the evaluation or aggregation job written beside the predictions directory.
    """

    root = Path(artifact_dir)
    candidates = [
        root / "manifest.json",
        root.parent / "evaluation-job.json",
        root.parent / "aggregation-job.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = read_json(path)
        except Exception:
            continue
        label = payload.get("benchmark") if isinstance(payload, dict) else None
        if label:
            return str(label)
    return None


def _table_metric_map(
    artifact_dir: str, expected_manifest_id: str, catalog: DatasetCatalog | None,
    grouping_fields: tuple[str, ...],
) -> tuple[Any, dict[tuple[str, str], dict[str, Any]]]:
    """Table metrics for one prediction artifact, keyed by table and condition.

    Checkpoint comparison scores every table on the BeyondArena protocol, so an
    artifact that records a benchmark outside that family is refused rather than
    scored on the wrong metric.
    """

    manifest = load_prediction_manifest(artifact_dir)
    if manifest.manifest_id != expected_manifest_id:
        raise ValueError("comparison points to a different prediction artifact")
    benchmark = _recorded_benchmark(artifact_dir)
    if benchmark is not None:
        try:
            family = protocol_family(benchmark)
        except ValueError:
            family = None
        if family != "beyondarena":
            raise ValueError(
                f"checkpoint comparison scores on the BeyondArena protocol; "
                f"{artifact_dir} records benchmark {benchmark!r}"
            )
    aggregation = aggregate_predictions(
        list(iter_prediction_rows(artifact_dir, manifest)), catalog,
        grouping_fields=grouping_fields,
    )
    return manifest, {
        (row["table_id"], json.dumps(row["condition"], sort_keys=True)): row
        for row in aggregation["table_metrics"]
    }


def _pair_table_metrics(
    reference: dict[tuple[str, str], dict[str, Any]],
    candidate: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join the two artifacts' table metrics cell by cell, refusing mismatched sets."""

    if set(reference) != set(candidate):
        missing_reference = sorted(set(candidate) - set(reference))
        missing_candidate = sorted(set(reference) - set(candidate))
        raise ValueError(
            "comparison table sets differ: "
            f"reference_missing={missing_reference}, candidate_missing={missing_candidate}"
        )
    paired_rows = []
    for pair_key in sorted(reference):
        table_id, _ = pair_key
        reference_row, candidate_row = reference[pair_key], candidate[pair_key]
        if reference_row["task_type"] != candidate_row["task_type"]:
            raise ValueError(f"task type changed for paired table {table_id}")
        task_type = reference_row["task_type"]
        metric = "balanced_accuracy" if task_type == "classification" else "normalized_mae"
        reference_value = reference_row["metrics"].get(metric)
        candidate_value = candidate_row["metrics"].get(metric)
        if reference_value is None or candidate_value is None:
            raise ValueError(f"primary metric is undefined for paired table {table_id}")
        protocol = reference_row["protocol_metric"]
        protocol_key = f"protocol_{protocol}"
        protocol_reference = reference_row["metrics"].get(protocol_key)
        protocol_candidate = candidate_row["metrics"].get(protocol_key)
        paired_rows.append({
            "table_id": table_id,
            "source_family_id": reference_row["source_family_id"],
            "task_type": task_type,
            "metric": metric,
            "protocol_metric": protocol,
            "condition": reference_row["condition"],
            "reference": float(reference_value),
            "candidate": float(candidate_value),
            "difference": float(candidate_value - reference_value),
            # Undefined on a table whose queries carry a single gold class, which
            # is a real outcome rather than an error; such a table sits out the
            # protocol contrast instead of failing the comparison.
            "protocol_difference": (
                None if protocol_reference is None or protocol_candidate is None
                else float(protocol_candidate) - float(protocol_reference)
            ),
        })
    return paired_rows


def _dataset_contrast(
    selected: list[dict[str, Any]], difference_key: str, metric_name: str,
    higher_is_better: bool, *, replicates: int, seed: int,
) -> dict[str, Any] | None:
    """Mean paired difference with one vote per dataset and a cluster bootstrap.

    Clustered by dataset for the same reason the summaries are: splits of one
    dataset are correlated, so a per-table mean over-weights whichever datasets
    carry the most splits, and a per-table bootstrap reports an interval too
    narrow for the evidence.
    """

    by_dataset: dict[str, list[float]] = defaultdict(list)
    for row in selected:
        if row[difference_key] is not None:
            by_dataset[row["source_family_id"]].append(row[difference_key])
    if not by_dataset:
        return None
    differences = [mean(values) for _, values in sorted(by_dataset.items())]
    interval = _bootstrap_mean_interval(differences, replicates=replicates, seed=seed)
    return {
        "metric": metric_name,
        "table_count": sum(len(values) for values in by_dataset.values()),
        "dataset_count": len(differences),
        "candidate_minus_reference": mean(differences),
        "ci_95": list(interval),
        "higher_is_better": higher_is_better,
    }


def compare_prediction_artifacts(config: CheckpointComparisonJobConfig) -> dict[str, Any]:
    """Compute candidate-minus-reference contrasts paired on evaluation table."""

    config.validate()
    catalog = _load_catalog(config.catalog_path, config.catalog_id)
    reference_manifest, reference = _table_metric_map(
        config.reference_prediction_dir, config.reference_manifest_id, catalog,
        config.grouping_fields,
    )
    candidate_manifest, candidate = _table_metric_map(
        config.candidate_prediction_dir, config.candidate_manifest_id, catalog,
        config.grouping_fields,
    )
    paired_rows = _pair_table_metrics(reference, candidate)

    def contrast(
        selected: list[dict[str, Any]], difference_key: str, metric_name: str,
        higher_is_better: bool, seed_namespace: str,
    ) -> dict[str, Any] | None:
        return _dataset_contrast(
            selected, difference_key, metric_name, higher_is_better,
            replicates=config.bootstrap_replicates,
            seed=stable_seed(config.bootstrap_seed, seed_namespace),
        )

    contrasts = {}
    for task_type in ("classification", "regression"):
        selected = [row for row in paired_rows if row["task_type"] == task_type]
        if not selected:
            continue
        computed = contrast(
            selected, "difference", selected[0]["metric"],
            task_type == "classification", task_type,
        )
        if computed is not None:
            contrasts[task_type] = computed
    # The benchmark's own metric, so a checkpoint is chosen on the quantity the
    # report uses. Kept per problem type: the three are not interchangeable and
    # two of them improve downward.
    for protocol, higher_is_better in PROTOCOL_METRICS.items():
        selected = [row for row in paired_rows if row["protocol_metric"] == protocol]
        if not selected:
            continue
        computed = contrast(
            selected, "protocol_difference", f"protocol_{protocol}",
            higher_is_better, f"protocol_{protocol}",
        )
        if computed is not None:
            contrasts[f"protocol_{protocol}"] = computed
    result = {
        "comparison_id": config.comparison_id,
        "reference_manifest_id": reference_manifest.manifest_id,
        "candidate_manifest_id": candidate_manifest.manifest_id,
        "config": config.to_dict(),
        "paired_table_metrics": paired_rows,
        "contrasts": contrasts,
    }
    result_path = Path(config.output_dir) / "comparison.json"
    if result_path.exists():
        existing = read_json(result_path)
        if existing.get("comparison_id") != config.comparison_id:
            raise FileExistsError(f"incompatible comparison already exists at {config.output_dir}")
        return existing
    write_json_atomic(result_path, result)
    return read_json(result_path)
