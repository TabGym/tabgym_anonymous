"""Load benchmark results from every source into one tidy frame.

Results arrive in three shapes and must be comparable in one view:

* **TabArena / registry baselines** -- one W&B run per (model, dataset, fold),
  logged by do_benchmark.py into the `tabgym_benchmarks` project;
* **LLMTabBench baselines** -- JSON written by llmtabbench_baselines.py, one
  record per (model, dataset, shot, seed); and
* **trained tabgym checkpoints** -- table-level aggregation artifacts.

Everything is normalized to the columns below, so a plot never needs to know
which source a row came from:

    benchmark  model  dataset  fold  shot  seed  metric  value  source

`shot` is None where a benchmark is not few-shot (TabArena trains on a full
split), and `fold` is None where a benchmark has no folds (LLMTabBench uses
seeds). Keeping both columns rather than forcing one lets each benchmark keep
its own replication unit instead of pretending they match.
"""

from __future__ import annotations

import functools
import hashlib
import os
import json
import re
import math
import warnings
from pathlib import Path
from typing import Any

from tabgym.benchmark.episode_baselines import (
    MAJORITY_REGRESSION_NA_MESSAGE,
    MASKED_PREPROCESSING_VERSION,
    NO_REALIZED_SUPPORT_MESSAGE,
    FULL_TRAIN_PREPROCESSING_VERSIONS,
    REALIZED_SUPPORT_PREPROCESSING_VERSION,
    TEXT_MASKED_PREPROCESSING_VERSION,
    TABICL_REGRESSION_NA_MESSAGE,
    TABICL_REGRESSION_EXECUTION_FIELD,
    TABICL_REGRESSION_EXECUTION_VERSION,
    ENCODED_EXECUTION_VERSIONS,
    EXECUTION_CONTRACTS,
)

TIDY_COLUMNS = [
    "benchmark", "task_type", "class_kind", "model", "dataset", "fold", "shot",
    "seed", "metric", "value", "source", "dataset_group",
]

_SPLIT_SUFFIX = re.compile(r"-s\d+$")
_FOLD_SUFFIX = re.compile(r"-f\d+$")
#: Task-table prefixes whose ids end in a split or fold ordinal.
_SPLIT_PREFIXES = ("ba-",)
_FOLD_PREFIXES = ("st-", "mt-")


def dataset_group_for(table_id: str) -> str:
    """The upstream dataset a task table belongs to.

    BeyondArena tables are named ``ba-<dataset>-s<split>``, STRABLE and
    MulTaBench tables ``st-<dataset>-f<fold>`` and ``mt-<dataset>-f<fold>``.
    Aggregations cluster by the dataset so a heavily split one does not dominate
    a mean. Other table ids are their own group.
    """

    table_id = str(table_id)
    if table_id.startswith(_SPLIT_PREFIXES):
        return _SPLIT_SUFFIX.sub("", table_id)
    if table_id.startswith(_FOLD_PREFIXES):
        return _FOLD_SUFFIX.sub("", table_id)
    return table_id

#: Whether a classification table is binary or multiclass. Binary ROC AUC and
#: macro one-vs-rest AUC are different quantities, so a mean over both is a mean
#: over two metrics; the column exists so a headline number can be scoped to one
#: of them. Deliberately a filter rather than a relabelling of the data: the
#: benchmarks define these tasks as multiclass, and collapsing them to binary
#: would invent a positive class and report on tasks the benchmarks do not
#: define -- the same mismatch that had to be undone for tae and steel.
CLASS_KINDS = ("binary", "multiclass", "regression", "unknown")


def _empty():
    import pandas as pd

    return pd.DataFrame(columns=TIDY_COLUMNS)


def load_coverage_contract(paths) -> dict[str, dict[str, Any]]:
    """Load the first valid benchmark coverage contract from preferred paths."""

    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(payload, dict) and all(
            isinstance(value, dict) for value in payload.values()
        ):
            return payload
    return {}


def coverage_completeness(frame, coverage: dict[str, Any]):
    """Return completeness at the scientific cell granularity.

    A model-level union hides missing support sizes and can also let complete
    classification coverage conceal absent regression. Group by every declared
    axis and compare each task stratum with its own benchmark denominator.
    """

    import pandas as pd

    columns = ["model", "shot", "task_type", "observed", "evaluable", "complete"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    keys = ["model"]
    if "shot" in frame and frame["shot"].notna().any():
        keys.append("shot")
    task_counts = coverage.get("evaluable_task_type_counts") or {}
    if task_counts and "task_type" in frame:
        keys.append("task_type")
    out = (
        frame.groupby(keys, dropna=False)["dataset"].nunique()
        .rename("observed").reset_index()
    )
    denominator = coverage.get("evaluable_task_count") or coverage.get(
        "evaluable_dataset_count"
    )
    if "task_type" in keys:
        out["evaluable"] = out["task_type"].map(task_counts).fillna(denominator)
    else:
        out["evaluable"] = denominator
    out["complete"] = out["observed"] >= out["evaluable"]
    for column in columns:
        if column not in out:
            out[column] = None
    return out[columns]


def load_wandb_baselines(
    project: str = "wandb-entity/tabgym_benchmarks",
    limit: int = 20000,
) -> Any:
    """Pull per-cell baseline results from W&B.

    do_benchmark.py logs one summary per (model, dataset, fold) with a
    `metrics_dict` holding every metric it computed. Individual metrics are
    unpacked into rows so the UI can offer a metric selector.
    """

    import pandas as pd

    try:
        import wandb
    except ImportError:
        return _empty()

    # A missing project raises only when the paginator loads its first page, so
    # the iteration itself has to be guarded, not just the call that builds it.
    rows: list[dict] = []
    try:
        runs = wandb.Api(timeout=60).runs(project, per_page=500)
        collected = []
        for index, run in enumerate(runs):
            if index >= limit:
                break
            collected.append(run)
    except Exception:
        return _empty()

    for run in collected:
        summary = {k: v for k, v in run.summary.items() if not k.startswith("_")}
        model = summary.get("model") or run.config.get("model")
        dataset = summary.get("dataset") or run.config.get("dataset")
        if not model or not dataset:
            continue
        metrics = {}
        raw = summary.get("metrics_dict")
        if isinstance(raw, dict):
            metrics.update(raw.get("metrics", {}) or {})
            if "score" in raw:
                metrics.setdefault("score", raw["score"])
        if "test_score" in summary:
            metrics.setdefault("score", summary["test_score"])
        for metric, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            rows.append({
                # Never default to a real benchmark name. TabArena is a held-out
                # test suite, so silently filing an unlabeled run under it
                # invents test-set evidence. "unknown" keeps the run visible and
                # makes the missing label the reader's problem to fix.
                "benchmark": summary.get("benchmark") or "unknown",
                "task_type": "unknown", "class_kind": "unknown",
                "model": str(model), "dataset": str(dataset),
                "fold": summary.get("fold"), "shot": None, "seed": None,
                "metric": str(metric), "value": float(value), "source": "wandb",
            })
    return pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else _empty()


def load_llmtabbench_baselines(paths) -> Any:
    """Read JSON results written by llmtabbench_baselines.py."""

    import pandas as pd

    rows: list[dict] = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        model = payload.get("model", path.stem)
        for record in payload.get("results", ()):
            if "error" in record:
                continue
            if isinstance(record.get("test_rows"), (int, float)):
                rows.append({
                    "benchmark": "llmtabbench", "task_type": "classification",
                    "class_kind": "binary", "model": str(model),
                    "dataset": record["dataset"], "fold": None,
                    "shot": record.get("shot"), "seed": record.get("seed"),
                    "metric": "num_queries", "value": float(record["test_rows"]),
                    "source": "llmtabbench",
                })
            for metric in ("roc_auc", "raw_roc_auc", "f1"):
                if metric not in record:
                    continue
                rows.append({
                    "benchmark": "llmtabbench", "task_type": "classification",
                    # Native LLMTabBench defines binary classification tasks and
                    # reports binary ROC AUC/F1, so expose that known protocol
                    # rather than hiding these rows under the unknown stratum.
                    "class_kind": "binary",
                    "model": str(model),
                    "dataset": record["dataset"], "fold": None,
                    "shot": record.get("shot"), "seed": record.get("seed"),
                    "metric": metric, "value": float(record[metric]),
                    "source": "llmtabbench",
                })
    return pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else _empty()


def _aggregation_class_kind(task_type: str, table: dict, metrics: dict) -> str:
    """The problem kind of one aggregated table: binary, multiclass or regression.

    Read from the table's own evidence rather than from its protocol metric,
    which no longer identifies the kind: STRABLE and MulTaBench score both
    binary and multiclass tables on ROC AUC. The catalog's
    ``classification_kind`` wins when the aggregation carried one, then the
    class count ``per_class_recall`` records, then the presence of the
    macro one-vs-rest AUC that only a multiclass table produces.
    """

    if task_type == "regression":
        return "regression"
    kind = table.get("classification_kind")
    if kind is not None:
        return str(kind)
    per_class = metrics.get("per_class_recall")
    if isinstance(per_class, dict) and per_class:
        return "binary" if len(per_class) == 2 else "multiclass"
    if "macro_ovr_roc_auc" in metrics:
        return "multiclass"
    if "roc_auc" in metrics:
        return "binary"
    return {"roc_auc": "binary", "log_loss": "multiclass"}.get(
        table.get("protocol_metric"), "unknown"
    )


def _uncorrected_tables(payload: dict, path) -> set[str]:
    """Product-sentiment tables of a result file that carry the old class names.

    The loaders drop them; see tabgym.data.label_guard. A warning names each file.
    """

    from tabgym.data.label_guard import ALLOW_ENV, uncorrected_tables

    tables = uncorrected_tables(payload, path)
    if tables:
        warnings.warn(
            f"{path}: dropped {len(tables)} product-sentiment tables with the uncorrected "
            f"class names; set {ALLOW_ENV}=1 to keep them",
            stacklevel=2,
        )
    return tables


def _without_uncorrected_frame(path: Path, frame) -> Any:
    """The rows of one episode file without the tables that carry the old class names."""

    from tabgym.data.label_corrections import is_corrected_family

    if not len(frame) or not any(is_corrected_family(str(group)) for group in set(frame["dataset_group"].tolist())):
        return frame
    uncorrected = _uncorrected_episode_tables(path)
    if uncorrected is None:
        return frame
    if uncorrected:
        from tabgym.data.label_guard import ALLOW_ENV

        warnings.warn(
            f"{path}: dropped {len(uncorrected)} product-sentiment tables with the uncorrected "
            f"class names; set {ALLOW_ENV}=1 to keep them",
            stacklevel=2,
        )
    return frame[~frame["dataset"].astype(str).isin(uncorrected)]


def _uncorrected_episode_tables(path: Path) -> set[str] | None:
    """The tables of an episode file that carry the old class names; None if the file does not parse.

    The answer needs a parse of the whole file, so it is cached next to the
    file's row cache under a key of the file, the code and the label switch.
    """

    from tabgym.data import label_guard

    try:
        stat = path.stat()
    except OSError:
        return None
    key = hashlib.sha1(
        f"{stat.st_size}:{stat.st_mtime_ns}:{_label_code_key()}:{os.environ.get(label_guard.ALLOW_ENV, '')}".encode()
    ).hexdigest()[:16]
    cache = _baseline_row_cache_path(path, key).with_suffix(".uncorrected.json")
    try:
        return set(json.loads(cache.read_text()))
    except (OSError, ValueError):
        pass
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    tables = label_guard.uncorrected_tables(payload, path)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f"{cache.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(sorted(tables)))
        os.replace(temporary, cache)
    except OSError:
        pass
    return tables


@functools.cache
def _label_code_key() -> str:
    """A digest of the label-guard code."""

    from tabgym.data import label_corrections, label_guard

    return hashlib.sha1(Path(label_guard.__file__).read_bytes()
                        + Path(label_corrections.__file__).read_bytes()).hexdigest()


TABLES_IN_LABEL = re.compile(r"-\d+-tables-")
#: Configs of multi-GPU WSD-S runs whose annealed labels count optimizer steps (scored before 2026-12-05).
STEP_COUNT_LABELS = frozenset({"qwen35_27b_scale_end_256k_kmix256_ebs4_wsds.json"})


def annealed_label(label: str, step: int, training_config: Path | str) -> str:
    """The model label of an annealed checkpoint of a WSD-S run.

    The checkpoint saw ``step`` optimizer steps of the run's effective batch, so
    the label names that many tables in place of the run's full corpus size. A
    label without a table count gets ``-step<N>``. A step of a multi-GPU run
    reads ``global_batch_size`` tables. The run of ``STEP_COUNT_LABELS`` keeps
    the labels that its scored cells have, which count steps.
    """

    if not TABLES_IN_LABEL.search(label):
        return f"{label}-step{step}"
    from tabgym.data.label_guard import read_json_cached

    runtime = read_json_cached(Path(training_config))["sft"]["runtime"]
    tables = step * int(runtime["per_device_train_batch_size"]) * int(runtime["gradient_accumulation_steps"])
    if Path(training_config).name not in STEP_COUNT_LABELS:
        tables *= int(runtime.get("global_batch_size", 1))
    return TABLES_IN_LABEL.sub(f"-{tables}-tables-", label, count=1)


def _checkpoint_label(model: str, path: Path) -> str:
    """``model``, or the label of the annealed checkpoint that scored the cell.

    The WSD-S ledger once gave the cells of an annealed checkpoint the label of
    the run's final adapter, so the loader merged two checkpoints into one model.
    The evaluation next to the aggregation names the checkpoint step.
    """

    from tabgym.data.label_guard import read_json_cached

    if re.search(r"step\d+", model):
        return model
    for directory in (path.parent, path.parent.parent):
        evaluation = directory / "evaluation.json"
        try:
            # The label guard reads the same file for the same cell.
            config = read_json_cached(evaluation).get("config") or {}
        except FileNotFoundError:
            continue
        step, training = config.get("checkpoint_step"), config.get("training_config_path")
        if not step:
            return model
        # The recorded path is the checkout of the machine that scored the cell.
        local = Path(__file__).resolve().parents[2] / "configs" / "post_training" / Path(str(training)).name
        return annealed_label(model, int(step), local)
    return model


def _aggregation_file_rows(path) -> list[dict]:
    """The tidy rows of one aggregation artifact. ``_full`` flags a row of a
    ``multabench-full`` result that the loader filed under another label."""

    from tabgym.benchmark.transform_proxy import PROXY_METRIC, SIDECAR_NAME

    rows: list[dict] = []
    path = Path(path)
    if path.name == SIDECAR_NAME or not path.exists():
        return rows
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return rows
    # The STRABLE RMSE under the transform proxy, written next to the cell's aggregation.
    try:
        proxy = json.loads((path.parent / SIDECAR_NAME).read_text())["proxy_tables"]
    except (OSError, ValueError, KeyError):
        proxy = {}
    uncorrected = _uncorrected_tables(payload, path)
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    model = (
        payload.get("model_label") or config.get("model_label")
        or payload.get("checkpoint_id") or payload.get("training_job_id") or path.stem
    )
    model = _checkpoint_label(str(model), path)
    benchmark = payload.get("benchmark") or config.get("benchmark") or "tabgym-internal"
    configured_shot = payload.get("support_size", config.get("support_size"))
    tables = (
        payload.get("table_metrics") or payload.get("tables")
        or payload.get("per_table") or ()
    )
    for table in tables:
        dataset = table.get("table_id") or table.get("dataset")
        if not dataset or str(dataset) in uncorrected:
            continue
        # Converted native predictions use a namespaced table identity to
        # avoid collisions in the artifact graph. The authoritative native
        # baseline files use the upstream dataset name. Reporting must put
        # both on the same comparison key; otherwise every model can pass
        # the 32-dataset coverage gate while paired plots have zero overlap.
        if benchmark == "llmtabbench":
            dataset = str(dataset).removeprefix("llmtabbench:")
        task_type = str(table.get("task_type", "unknown"))
        metrics = table.get("metrics") or {}
        class_kind = _aggregation_class_kind(task_type, table, metrics)
        condition = table.get("condition") if isinstance(table.get("condition"), dict) else {}
        shot = condition.get("shot", condition.get("support_size", configured_shot))
        seed = condition.get("seed", table.get("seed"))
        # A multiclass table's AUC is stored under the macro one-vs-rest
        # name, while the episode-baseline path writes both kinds under
        # plain ``roc_auc``. STRABLE and MulTaBench score multiclass tables
        # on AUC, so the alias is what puts LLM and baseline rows on the
        # same metric key for the rating fit.
        emitted = dict(metrics)
        if str(dataset) in proxy:
            emitted[PROXY_METRIC] = proxy[str(dataset)]["rmse"]
        if class_kind == "multiclass" and "roc_auc" not in emitted:
            macro = emitted.get("macro_ovr_roc_auc")
            if isinstance(macro, (int, float)):
                emitted["roc_auc"] = macro
        resolved = resolve_full_multabench(benchmark, str(dataset))
        for metric, value in emitted.items():
            if not isinstance(value, (int, float)):
                continue
            rows.append({
                "_full": resolved != benchmark,
                "benchmark": resolved,
                "task_type": task_type,
                "class_kind": class_kind,
                "model": str(model), "dataset": str(dataset),
                "fold": condition.get("fold", table.get("fold")), "shot": shot,
                "seed": seed, "metric": str(metric),
                "value": float(value), "source": "tabgym",
                "dataset_group": str(
                    table.get("source_family_id") or dataset_group_for(str(dataset))
                ),
            })
    return rows


def _core_key(row: dict) -> tuple:
    return (row["model"], row["benchmark"], row["shot"], row["dataset"])


#: The parsed rows of the aggregation files are cached in this many groups. A
#: file is in the group that the hash of its path gives, so a changed or new
#: cell makes the loader read only the files of its group again.
AGGREGATION_BUCKETS = 512
#: A load of fewer files than this (a test, one run) reads them directly.
AGGREGATION_CACHE_MIN_FILES = 256
#: The group files of other path lists that stay next to the newest one.
AGGREGATION_BUCKET_FILES = 3


def _aggregation_cache_dir() -> Path | None:
    """Where the groups are cached, or None when caching is off (LOAD_RESULTS_CACHE=0)."""

    if os.environ.get("LOAD_RESULTS_CACHE", "1") == "0":
        return None
    return Path(os.environ.get("LOAD_RESULTS_CACHE_DIR", Path.home() / ".cache" / "tabgym" / "load_results")) / "aggregation-frames"


@functools.cache
def _aggregation_code_key() -> str:
    """A digest of the code and the reference data that make the rows of an aggregation file."""

    from tabgym.data import label_corrections, label_guard
    from tabgym.benchmark import transform_proxy

    digest = hashlib.sha256()
    for module in (label_guard, label_corrections, transform_proxy):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def _stat_key(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return "-"
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _bucket_digest(members: list[Path]) -> str:
    """The key of one group: the code, the label switch and each file with the files next to it that the rows read."""

    from tabgym.data.label_guard import ALLOW_ENV
    from tabgym.benchmark.transform_proxy import SIDECAR_NAME

    digest = hashlib.sha256(f"{_aggregation_code_key()}|{os.environ.get(ALLOW_ENV, '')}\n".encode())
    for path in members:
        near = (path, path.parent / SIDECAR_NAME, path.parent / "evaluation.json", path.parent.parent / "evaluation.json")
        digest.update(f"{path}|{'|'.join(_stat_key(item) for item in near)}\n".encode())
    return digest.hexdigest()[:24]


def _build_bucket(members: list[Path]) -> dict:
    """The rows of the files of one group, as one list per column."""

    columns: dict[str, list] = {column: [] for column in TIDY_COLUMNS}
    counts, core, full_rows, full_keys, messages = [], set(), [], [], []
    total = 0
    for path in members:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows = _aggregation_file_rows(path)
        messages += [(str(item.message), item.category) for item in caught]
        for row in rows:
            if row["_full"]:
                full_rows.append(total)
                full_keys.append(_core_key(row))
            else:
                core.add(_core_key(row))
            for column in TIDY_COLUMNS:
                columns[column].append(row[column])
            total += 1
        counts.append(len(rows))
    return {"columns": columns, "counts": counts, "core": core, "full_rows": full_rows, "full_keys": full_keys,
            "warnings": messages}


def _bucket_path(directory: Path, bucket: int, digest: str) -> Path:
    """The index file of one group. It is written last, so its presence means the group is complete."""

    return directory / f"{bucket:03d}-{digest}.meta.pkl"


def _bucket_frame_path(index: Path, parquet: bool) -> Path:
    return index.with_name(index.name.removesuffix(".meta.pkl") + (".parquet" if parquet else ".frame.pkl"))


def _bucket_frame(payload: dict) -> Any:
    """The rows of one group as a typed frame, with the column ``_full``.

    The types come from the same inference as the frame of a direct read. Each
    group is stored with its types, so a load converts no Python objects.
    """

    import numpy as np
    import pandas as pd

    total = sum(payload["counts"])
    data = {}
    for column in TIDY_COLUMNS:
        array = np.empty(total, dtype=object)
        array[:] = payload["columns"][column]
        data[column] = array
    frame = pd.DataFrame(data, columns=TIDY_COLUMNS).infer_objects()
    full = np.zeros(total, dtype=bool)
    full[payload["full_rows"]] = True
    frame["_full"] = full
    return frame


def _write_bucket(job: tuple[Path, int, str, list[Path]]) -> None:
    """Build one group and put it in the cache. Runs in a worker process.

    The rows go to a parquet file. A group whose column holds values of more
    than one type, which parquet does not store, goes to a pickle of the frame.
    """

    import pickle

    directory, bucket, digest, members = job
    payload = _build_bucket(members)
    frame = _bucket_frame(payload)
    index = _bucket_path(directory, bucket, digest)
    parquet = True
    target = _bucket_frame_path(index, parquet)
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    try:
        frame.to_parquet(temporary, index=False)
    except Exception:
        temporary.unlink(missing_ok=True)
        parquet = False
        target = _bucket_frame_path(index, parquet)
        temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
        frame.to_pickle(temporary)
    os.replace(temporary, target)
    meta = {"counts": payload["counts"], "warnings": payload["warnings"], "parquet": parquet}
    temporary = index.with_name(f"{index.name}.tmp-{os.getpid()}")
    with open(temporary, "wb") as handle:
        pickle.dump(meta, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, index)
    others = sorted((path for path in directory.glob(f"{bucket:03d}-*.meta.pkl") if path != index),
                    key=lambda path: path.stat().st_mtime, reverse=True)
    for path in others[AGGREGATION_BUCKET_FILES - 1:]:
        for item in (path, _bucket_frame_path(path, True), _bucket_frame_path(path, False)):
            item.unlink(missing_ok=True)


def _cached_buckets(paths: list[Path], directory: Path) -> list[tuple[list[Path], dict, Path]]:
    """``(files, index, rows file)`` of each group of ``paths``; the groups whose key changed are built again."""

    import pickle

    groups: dict[int, list[Path]] = {}
    for path in paths:
        bucket = int(hashlib.sha1(str(path).encode()).hexdigest()[:8], 16) % AGGREGATION_BUCKETS
        groups.setdefault(bucket, []).append(path)
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(directory, bucket, _bucket_digest(members), members) for bucket, members in groups.items()]
    stale = [job for job in jobs if not _bucket_path(*job[:3]).exists()]
    if len(stale) > 8 and (workers := min(16, os.cpu_count() or 1)) > 1:
        import concurrent.futures
        import multiprocessing

        with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            list(pool.map(_write_bucket, stale))
    else:
        for job in stale:
            _write_bucket(job)
    loaded = []
    for job in jobs:
        index = _bucket_path(*job[:3])
        with open(index, "rb") as handle:
            meta = pickle.load(handle)
        loaded.append((job[3], meta, _bucket_frame_path(index, meta["parquet"])))
    return loaded


def _aggregation_frame(rows: list[dict]) -> Any:
    """The frame of the rows of every file, without a ``multabench-full`` row that a core row covers."""

    import pandas as pd

    # A model with a multabench-core and a multabench-full result at one label
    # and shot has two rows for each native table. The core row stays.
    core = {_core_key(r) for r in rows if not r["_full"]}
    rows = [r for r in rows if not (r["_full"] and _core_key(r) in core)]
    return pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else _empty()


def load_tabgym_aggregations(paths) -> Any:
    """Read table-level aggregation artifacts produced by `tabgym aggregate`.

    A load of many files reads the rows from a cache of file groups
    (``AGGREGATION_BUCKETS``) and parses only the groups with a changed file.
    The frame is the same as the frame of a direct read of every file.
    """

    import numpy as np
    import pandas as pd

    paths = [Path(path) for path in paths]
    directory = _aggregation_cache_dir()
    if directory is None or len(paths) < AGGREGATION_CACHE_MIN_FILES or len(set(paths)) != len(paths):
        return _aggregation_frame([row for path in paths for row in _aggregation_file_rows(path)])
    try:
        buckets = _cached_buckets(paths, directory)
    except OSError:
        return _aggregation_frame([row for path in paths for row in _aggregation_file_rows(path)])
    position = {path: index for index, path in enumerate(paths)}
    order, files = [], []
    for members, meta, rows_file in buckets:
        for message, category in meta["warnings"]:
            warnings.warn(message, category, stacklevel=2)
        if sum(meta["counts"]):
            order.append(np.repeat([position[path] for path in members], meta["counts"]))
            files.append((meta["parquet"], rows_file))
    if not files:
        return _empty()
    # The rows of one file are together and in file order; a stable sort on the
    # position of the file gives the row order of a direct read.
    order = np.argsort(np.concatenate(order), kind="stable")
    if all(parquet for parquet, _ in files):
        return _join_parquet_buckets([rows_file for _, rows_file in files], order)
    frames = [pd.read_parquet(rows_file) if parquet else pd.read_pickle(rows_file) for parquet, rows_file in files]
    frame = pd.concat(frames, ignore_index=True)
    keep = _not_covered_by_core(frame["_full"].to_numpy(dtype=bool), frame["benchmark"],
                                lambda rows: frame.iloc[rows][list(_CORE_KEY)])
    take = order[keep[order]]
    if not len(take):
        return _empty()
    # The same type inference as a frame made from the row dictionaries.
    return frame.iloc[take][TIDY_COLUMNS].reset_index(drop=True).infer_objects()


#: The columns of ``_core_key``.
_CORE_KEY = ("model", "benchmark", "shot", "dataset")


def _not_covered_by_core(full, benchmark, key_frame) -> Any:
    """True for each row to keep: a multabench-full row goes when a core row has its (model, label, shot, table).

    ``key_frame(rows)`` gives the ``_CORE_KEY`` columns of the rows at the positions ``rows``.
    """

    import numpy as np
    import pandas as pd

    keep = np.ones(len(full), dtype=bool)
    if not full.any():
        return keep
    labels = pd.Series(benchmark)
    near = np.flatnonzero(labels.isin(labels[full].unique()).to_numpy())
    key = pd.MultiIndex.from_frame(key_frame(near))
    own = full[near]
    keep[near[own]] = ~key[own].isin(key[~own])
    return keep


def _join_parquet_buckets(files: list[Path], order) -> Any:
    """The frame of the parquet groups, in the row order ``order``, without the rows a core row covers.

    The join, the filter and the reorder run in Arrow. On 19.9 million rows,
    pandas spent most of a load on these steps, one Python string at a time.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    # One block for each column: a take from 512 chunks is about ten times slower.
    table = pa.concat_tables([pq.read_table(path) for path in files],
                             promote_options="permissive").combine_chunks()
    full = table["_full"].fill_null(False).to_numpy(zero_copy_only=False)
    benchmark = table["benchmark"].to_pandas() if full.any() else None
    keep = _not_covered_by_core(
        full, benchmark,
        lambda rows: table.take(pa.array(rows)).select(list(_CORE_KEY)).to_pandas())
    take = order[keep[order]]
    if not len(take):
        return _empty()
    frame = table.take(pa.array(take)).select(TIDY_COLUMNS).to_pandas()
    # The same type inference as a frame made from the row dictionaries.
    return frame.infer_objects()


def _table_roc_auc(records) -> float | None:
    """ROC AUC over one table's query episodes, or None when undefined.

    Binary tables use the positive-class probability; tables with more classes
    use macro one-vs-rest. Returns None when a table's queries carry a single
    gold class, where AUC has no meaning.

    The label space is the set of gold classes the queries actually ask about,
    not the set the predictions happen to cover. A support-only baseline at a
    small k can emit probabilities over only the classes its support rows
    contain, and a gold class it never names is scored as zero mass on that
    class, the same way ``_table_log_loss`` floors it. Restricting the label
    space to the predicted classes instead would drop the table from coverage
    altogether, and with it exactly the small-k cells where the label space is
    hardest to infer.

    With shared support sets, the AUC counts only the pairs whose rows come
    from different support sets, as ``task_metrics.table_roc_auc`` does, so it
    matches the plain cells.
    """

    from tabgym.benchmark.task_metrics import cross_set_table_roc_auc, has_shared_support_sets

    if not has_shared_support_sets(records):
        return _pooled_table_roc_auc(records)
    probabilities = [r.get("probabilities") for r in records]
    if any(p is None for p in probabilities):
        return None
    try:
        score = cross_set_table_roc_auc([str(r.get("gold")) for r in records], probabilities,
                                        [r["support_set_seed"] for r in records])
    except ValueError:
        return None
    return None if score is None or score != score else score


def _pooled_table_roc_auc(records) -> float | None:
    probabilities = [r.get("probabilities") for r in records]
    if any(p is None for p in probabilities):
        return None
    gold = [str(r.get("gold")) for r in records]
    # One-vs-rest is undefined for a class that never appears among the gold
    # values, and sklearn returns NaN for that sub-score, which makes the macro
    # average NaN. The classes asked about are the ones scored, and the row is
    # renormalized over them, so the score covers what was actually asked.
    present = sorted(set(gold))
    if len(present) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    try:
        if len(present) == 2:
            # Two classes actually asked about: sklearn rejects a binary problem
            # passed with multi_class="ovr", so score it as the binary case it is.
            positive = present[1]
            scores = [float(p.get(positive, 0.0)) for p in probabilities]
            truth = [1 if g == positive else 0 for g in gold]
            score = float(roc_auc_score(truth, scores))
            return None if score != score else score
        matrix = []
        for p in probabilities:
            row = [float(p.get(c, 0.0)) for c in present]
            total = sum(row)
            matrix.append([v / total for v in row] if total > 0
                          else [1.0 / len(present)] * len(present))
        score = float(roc_auc_score(gold, matrix, multi_class="ovr",
                                    average="macro", labels=present))
        return None if score != score else score
    except Exception:
        return None


def _table_macro_f1(records) -> float | None:
    """Macro F1 over one table's query episodes, from the predicted labels.

    The label space is the set of gold classes the queries ask about, the same
    rule ``_table_roc_auc`` applies. A prediction outside that set is counted
    as a miss on the gold class rather than as a class of its own, so every
    model on the table is scored over the same labels whatever its own support
    happened to contain.

    This reads only ``prediction`` and ``gold``, so a model whose probabilities
    are elicited rather than read off logits is scored on its answer alone.
    """

    gold = [str(r.get("gold")) for r in records]
    predicted = [str(r.get("prediction")) for r in records]
    labels = sorted(set(gold))
    if not labels or any(value == "None" for value in predicted):
        return None
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        return None
    return float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0))


def _table_log_loss(records) -> float | None:
    """Mean negative log probability of each gold label for one table."""

    losses = []
    for record in records:
        probabilities = record.get("probabilities")
        gold = str(record.get("gold"))
        if not isinstance(probabilities, dict):
            return None
        # A missing gold option means the support-only classifier assigned it
        # zero mass. Penalize that failure at the same numerical floor used by
        # the model aggregation instead of dropping the whole table's official
        # multiclass metric from coverage.
        probability = float(probabilities.get(gold, 0.0))
        if not math.isfinite(probability):
            return None
        losses.append(-math.log(min(1.0, max(probability, 1e-12))))
    return sum(losses) / len(losses) if losses else None


#: Episode-corpus directory names mapped to the benchmark suite they belong to.
#: Substring matching over the whole path was too loose: it recognized only one
#: corpus and quietly filed everything else -- including entire suites -- under a
#: generic "episodes" label, where they neither appeared as their own benchmark
#: nor could be compared against anything.
#:
#: TabArena is not listed: 49 of its 51 datasets are inside BeyondArena, so
#: reporting both would present one body of evidence twice. BeyondArena is the
#: superset and the suite we report.
EPISODE_CORPUS_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("llmtabbench-benchmark", "llmtabbench"),
    # This converted corpus rejected three upstream datasets because its copied
    # schemas no longer match the pinned suite. Its artifacts remain readable
    # through this low-level loader for diagnostics, but production leaderboard
    # entry points do not discover them. They must never be pooled with the
    # authoritative native 32-dataset protocol or used to claim LLMTabBench
    # coverage.
    ("llmtabbench-corpus", "llmtabbench-legacy-episodes"),
    ("beyondarena-corpus", "beyondarena"),
    ("beyondarena-core", "beyondarena"),
    # The structural arm reuses the semantic corpus with feature names
    # stripped. It lives in a sibling root rather than under
    # beyondarena-core precisely so this exact-component match separates
    # the two arms instead of pooling them under the semantic label.
    ("beyondarena-core-structural", "beyondarena-structural"),
    # Names, target, categorical values and class labels all replaced, and the
    # task description dropped: the arm that leaves only the numbers and the
    # table's shape. Separate from beyondarena-structural, which strips names
    # alone, because the two answer different questions.
    ("beyondarena-core-anonymized", "beyondarena-anonymized"),
    # Column names and the target name replaced, categorical values and class
    # labels left semantic: the arm that separates what a model reads from the
    # schema from what it reads from the cells.
    ("beyondarena-core-names-target", "beyondarena-names-target"),
    # The complement of names-target: schema text kept, categorical values and
    # class labels replaced. With both, the semantic effect splits into what the
    # schema carries alone, what the cells carry alone, and their interaction.
    ("beyondarena-core-values-classes", "beyondarena-values-classes"),
    # The semantic corpus rendered with answer_encoding="name": the model answers
    # with the class value instead of a permuted letter. Same episodes, same
    # anonymization (none), so the gap to beyondarena isolates the answer
    # indirection.
    ("beyondarena-core-class-names", "beyondarena-class-names"),
    # STRABLE and the text half of MulTaBench, scored on the BeyondArena
    # protocol (log loss for multiclass, normalized RMSE for regression).
    ("strable-core", "strable"),
    ("multabench-core", "multabench"),
    # Numeric feature cells masked to one token, everything else as in
    # multabench-core: the arm that measures the numeric channel on a
    # text-tabular suite.
    ("multabench-core-no-numbers", "multabench-no-numbers"),
    # The other channel of the same arm: every string cell masked to one token.
    ("multabench-core-no-text", "multabench-no-text"),
    # The regression tables of MulTaBench cut into quantile bins
    # (`multabench_corpus --bin-regression`). The loader pools them with the
    # native classification tables (`aggregate_suites.pool_multabench_binned`).
    ("multabench-binned", "multabench-binned"),
    ("multabench-binned-budget64k", "multabench-binned-budget64k"),
    # The native and the binned tables in one corpus, for a checkpoint with no
    # MulTaBench scores yet. `resolve_full_multabench` files each table under
    # the label of its own part.
    ("multabench-full", "multabench-full"),
    ("multabench-full-budget64k", "multabench-full-budget64k"),
    # The k=64/128 renders with a 65,536-token prompt budget instead of 16,384,
    # everything else as in the suite's own render. At 16k the renderer drops
    # support rows from most high-k episodes, so the gap to the plain label is
    # what the budget costs at that k.
    ("beyondarena-core-budget64k", "beyondarena-budget64k"),
    ("strable-core-budget64k", "strable-budget64k"),
    ("multabench-core-budget64k", "multabench-budget64k"),
    # Schema-card arm: the suite's episodes with a Gemini-written schema card in
    # place of the generic task line, and the null where every table carries
    # another table's card.
    ("beyondarena-core-schema-card", "beyondarena-schema-card"),
    ("strable-core-schema-card", "strable-schema-card"),
    ("multabench-core-schema-card", "multabench-schema-card"),
    ("beyondarena-core-schema-card-shuffled", "beyondarena-schema-card-shuffled"),
    ("strable-core-schema-card-shuffled", "strable-schema-card-shuffled"),
    ("multabench-core-schema-card-shuffled", "multabench-schema-card-shuffled"),
    # The card arm on the 65,536-token renders, k=4 to 128.
    ("beyondarena-core-schema-card-budget64k", "beyondarena-schema-card-budget64k"),
    ("strable-core-schema-card-budget64k", "strable-schema-card-budget64k"),
    ("multabench-core-schema-card-budget64k", "multabench-schema-card-budget64k"),
    # The binned MulTaBench regression tables with their own cards (512-token
    # allowance). The loader pools them with multabench-schema-card-budget64k.
    ("multabench-binned-schema-card-budget64k", "multabench-binned-schema-card-budget64k"),
    # Self-card arm: the 64k-budget card arm with cards that the run's own
    # starting model wrote (Qwen3.5-9B for the 9B runs, Qwen3.5-27B for the
    # 27B runs) in place of the Gemini cards, and its shuffled-card null. The
    # -think writer is the 9B with thinking on.
    *(
        (f"{suite}-core-self-card-{writer}{variant}-budget64k",
         f"{suite}-self-card-{writer}{variant}-budget64k")
        for suite in ("beyondarena", "strable", "multabench")
        for writer in ("qwen35-9b", "qwen35-27b", "qwen35-9b-think")
        for variant in ("", "-shuffled")
    ),
    # Real-target arm: the 64k-budget episodes with the upstream target name in
    # the task line. The plain renders say "target" for every table, so against
    # this arm they are the anonymized-target-name condition.
    *(
        (f"{suite}-core-real-target-budget64k", f"{suite}-real-target-budget64k")
        for suite in ("beyondarena", "strable", "multabench")
    ),
    # STRABLE v2: the real-target render whose task line names the stored target
    # of a transformed table, for example asinh(State Share).
    ("strable-core-real-target-v2-budget64k", "strable-real-target-v2-budget64k"),
    # The native and binned MulTaBench tables in one corpus, as multabench-full-budget64k;
    # `resolve_full_multabench` files each table under its own part.
    ("multabench-full-real-target-budget64k", "multabench-full-real-target-budget64k"),
    # The shared-support renders of the full-context evaluation set (S support
    # draws for each query). An `episode_llm` cell of an untrained model gets the
    # label that the aggregation of a finetuned cell on the same render carries.
    *(
        (f"{suite}-{corpus}-shared{draws}-real-target{version}-budget262k",
         f"{suite}{'-full' if corpus == 'full' else ''}-shared{draws}-real-target{version}-budget262k")
        for suite, corpus, version in (
            ("beyondarena", "core", ""), ("strable", "core", "-v2"), ("multabench", "full", ""))
        for draws in (2, 4, 8)
    ),
    # The MulTaBench regression renders of the full-context set use the multabench-core tasks.
    ("multabench-core-shared8-real-target-budget262k", "multabench-shared8-real-target-budget262k"),
    # The renders of the full-context set at the context of a model of another family
    # (build_full_context_families in ops/real_target_cells.py): the same episodes, with the
    # support rows that do not fit dropped. A cell on them is that model's full-context cell.
    *(
        (f"{suite}-{corpus}-shared{draws}-real-target{version}-{context}",
         f"{suite}{'-full' if corpus == 'full' else ''}-shared{draws}-real-target{version}-budget262k")
        for suite, corpus, version in (
            ("beyondarena", "core", ""), ("strable", "core", "-v2"), ("multabench", "full", ""),
            ("multabench", "core", ""))
        for draws in (2, 4, 8)
        for context in ("ctx128k", "ctx64k")
    ),
    # The four text-removal arms on the 65,536-token renders of each suite,
    # k=4 to 128, for checkpoints scored at the 64k budget.
    *(
        (f"{suite}-core-{arm}-budget64k", f"{suite}-{arm}-budget64k")
        for suite in ("beyondarena", "strable", "multabench")
        for arm in ("structural", "names-target", "values-classes", "anonymized")
    ),
    # Row-causal v3 arm: the 64k-budget episodes rendered under
    # tabgym-row-causal-v3 with the demonstration counts of the natural-v2 render.
    ("beyondarena-core-budget64k-row-causal", "beyondarena-budget64k-row-causal"),
    ("strable-core-budget64k-row-causal", "strable-budget64k-row-causal"),
    ("multabench-core-budget64k-row-causal", "multabench-budget64k-row-causal"),
    # Latent arm: the 64k-budget episodes rendered with latent steps. The
    # MulTaBench root holds native and binned tables, as `multabench-full-budget64k`
    # does, and `resolve_full_multabench` files each table under its own part.
    ("beyondarena-core-latent-budget64k", "beyondarena-latent-budget64k"),
    ("strable-core-latent-budget64k", "strable-latent-budget64k"),
    ("multabench-full-latent-budget64k", "multabench-full-latent-budget64k"),
    # The image half of MulTaBench, a board of its own. The source corpus holds
    # the baselines, as multabench-core does for the text half. The two LLM
    # arms are the image render and the same episodes with the images removed.
    # None of them enters a text or aggregate fit.
    ("multabench-image-full", "multabench-image"),
    ("multabench-image-budget64k", "multabench-image-budget64k"),
    ("multabench-image-noimg-budget64k", "multabench-image-noimg-budget64k"),
    # The same two renders with the upstream target name in the task line.
    ("multabench-image-real-target-budget64k", "multabench-image-real-target-budget64k"),
    ("multabench-image-noimg-real-target-budget64k", "multabench-image-noimg-real-target-budget64k"),
    # The emb arm: the same episodes, with 8 PCA components of the DINOv3
    # features of each image as numbers in the prompt.
    ("multabench-image-emb-budget64k", "multabench-image-emb-budget64k"),
)


def suite_membership(episode_dir: str) -> dict[str, str]:
    """Map each table in a corpus to the published suite it belongs to.

    LLMTabBench ships two suites and they answer different questions. The
    post-cutoff eight were published after October 2024, so a model trained
    before then cannot have memorized them: a result that holds only on the main
    suite is consistent with memorization, while one that holds post-cutoff is
    not. Pooling them would destroy exactly the comparison that makes the second
    suite worth having.

    Membership is read from the corpus manifest beside the episode directory, so
    it cannot drift from the tables actually packaged.
    """

    directory = Path(episode_dir)
    candidates = [directory, *directory.parents]
    # The recorded episode_dir is a cluster path, and the app usually runs
    # off-cluster, so the manifest beside the episodes is not reachable here.
    # A local mirror keyed by the corpus directory name stands in for it;
    # without this every table falls back to the umbrella label and the
    # post-cutoff contamination control silently disappears.
    for parent in directory.parents:
        mirror = Path("results/corpora") / parent.name
        if mirror.exists():
            candidates.append(mirror)
    for candidate in candidates:
        manifest = candidate / "manifest.json"
        if not manifest.exists():
            continue
        try:
            payload = json.loads(manifest.read_text())
        except Exception:
            continue
        tables = payload.get("tables")
        if not isinstance(tables, list):
            continue
        membership = {
            table["table_id"]: table["suite"]
            for table in tables
            if isinstance(table, dict) and table.get("table_id") and table.get("suite")
        }
        if membership:
            return membership
    return {}


#: Suite names as they appear in a corpus manifest, mapped to explorer labels.
SUITE_LABELS = {
    "llmtabbench_main": "llmtabbench-main",
    "llmtabbench_post_cutoff": "llmtabbench-post-cutoff",
    "beyondarena": "beyondarena",
    # Kept so corpora built before the sampler respected predefined splits stay
    # readable, and stay distinguishable from the full benchmark.
    "beyondarena_iid": "beyondarena-iid",
    "strable": "strable",
    "multabench": "multabench",
    "multabench-binned": "multabench-binned",
}


MULTABENCH_FULL = "multabench-full"
_BINNED_TASK = re.compile(r"-q\d+-f\d+$")


def resolve_full_multabench(benchmark: str, table_id: str) -> str:
    """The label of one table of a ``multabench-full<suffix>`` result.

    The full corpus holds the native classification tables and the binned
    regression tables (`mt-<dataset>-q<N>-f<fold>`). A native table goes under
    ``multabench<suffix>``, next to the scores from ``multabench-core``, and a
    binned table under ``multabench-binned<suffix>``. Other labels stay as
    they are.
    """

    label = str(benchmark)
    if not (label == MULTABENCH_FULL or label.startswith(f"{MULTABENCH_FULL}-")):
        return label
    suffix = label[len(MULTABENCH_FULL):]
    part = "multabench-binned" if _BINNED_TASK.search(str(table_id)) else "multabench"
    return f"{part}{suffix}"


def benchmark_from_episode_dir(episode_dir: str) -> str:
    """Name the suite an episode corpus belongs to, or 'unknown'.

    Matching is on a path component, not a substring, so an unrelated directory
    that happens to contain a suite's name cannot claim its results. Anything
    unrecognized stays 'unknown' rather than being filed under a real suite:
    inventing test-set evidence is worse than an unlabelled row.
    """

    parts = set(str(episode_dir).split("/"))
    for directory, benchmark in EPISODE_CORPUS_BENCHMARKS:
        if directory in parts:
            return benchmark
    return "unknown"


_SHOT_COMPONENT = re.compile(r"^k(\d+)(?:-|$)")
_TRANSFORM_COMPONENT = re.compile(
    r"^k\d+-5digit-qwen35-(zscore|bins100(?:-linear|-sinh\d)?|mantissa)$")


def regression_arm(episode_dir: str, decoding: str | None) -> str:
    """The arm of a regression cell, from its render directory and readout.

    ``<k>-5digit-qwen35-<transform>`` names the answer transform; the readout is
    ``expected_bin`` (``bins100-expected``) or ``sample_median``. A plain render
    with the sampled median is ``median``; a transform with the sampled median
    keeps the transform's name, as the arm labels of the launchers do. A plain
    greedy cell has no arm (empty string).
    """

    transform = next((m.group(1) for part in str(episode_dir).split("/")
                      if (m := _TRANSFORM_COMPONENT.match(part))), "")
    if decoding == "expected_bin":
        return f"{transform or 'bins100'}-expected"
    if decoding == "sample_median" and not transform:
        return "median"
    return transform


def shot_from_episode_dir(episode_dir: str) -> int | None:
    """Support size, read from the ".../k32/source" path component.

    A render variant keeps the size as the component's prefix
    (".../k32-5digit-qwen35/rendered"), so the component may carry a
    ``-``-separated suffix after the digits.
    """

    for part in str(episode_dir).split("/"):
        match = _SHOT_COMPONENT.match(part)
        if match:
            return int(match.group(1))
    return None


def _valid_classification_only_payload(
    payload: dict[str, Any], expected_error: str, exempt=None,
) -> bool:
    """Require one complete classification-plus-explicit-N/A artifact."""

    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != payload.get("episode_count"):
        return False
    episode_ids = [row.get("episode_id") for row in predictions]
    if any(not episode_id for episode_id in episode_ids) or len(set(episode_ids)) != len(
        episode_ids
    ):
        return False
    classification = [
        row for row in predictions if row.get("task_type") == "classification"
    ]
    regression = [row for row in predictions if row.get("task_type") == "regression"]
    if len(classification) + len(regression) != len(predictions):
        return False
    scored = [row for row in classification if not (exempt and exempt(row))]
    return (
        bool(scored)
        and payload.get("succeeded") == sum(1 for row in classification if "error" not in row)
        and all("error" not in row for row in scored)
        and all(row.get("error") == expected_error for row in regression
                if not (exempt and exempt(row)))
    )


def _tabicl_regression_row(row: dict[str, Any]) -> bool:
    """Whether a TabICL row came from the TabICLRegressor of this build."""

    return (
        row.get("task_type") == "regression"
        and row.get(TABICL_REGRESSION_EXECUTION_FIELD) == TABICL_REGRESSION_EXECUTION_VERSION
    )


def _valid_tabicl_payload(payload: dict[str, Any], exempt=None, *, legacy: bool = False) -> bool:
    """A complete TabICL cell.

    A cell from before TabICLRegressor holds an explicit N/A error on each
    regression row. A cell with the regressor holds a scored regression row
    of the current regression contract for each regression episode.
    """

    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        return False
    regression = [row for row in predictions if row.get("task_type") == "regression"]
    if regression and any(_tabicl_regression_row(row) for row in regression):
        valid = _valid_complete_baseline_payload(payload, exempt) and all(
            _tabicl_regression_row(row) for row in regression if not (exempt and exempt(row))
        )
    else:
        expected = f"ValueError: {TABICL_REGRESSION_NA_MESSAGE}"
        valid = _valid_classification_only_payload(payload, expected, exempt)
    return valid and all(
        row.get("tabicl_execution_version") in reported_execution_versions("icl", legacy=legacy)
        for row in predictions
        if not (exempt and exempt(row))
    )


def reported_execution_versions(model: str, *, legacy: bool = False) -> frozenset:
    """Execution versions the reported fits read for `model`.

    A reported cell must hold the current contract, which has the e5 text
    embedding. An image-suite cell holds the same contract with the image
    suffix. With `legacy`, the function also gives the encoded-frame version
    (a GBDT records no version for it) and the raw-frame version without the
    e5 embedding. Only the realized-support diagnostic cells use `legacy`,
    because the old contracts scored them.
    """

    from tabgym.benchmark.episode_baselines import (
        BASE_EXECUTION_CONTRACTS, ENCODED_EXECUTION_VERSIONS, PRE_EMBEDDING_EXECUTION_VERSIONS,
        execution_version,
    )

    versions = {BASE_EXECUTION_CONTRACTS[model][1]}
    # A cell of the image suite records the text contract plus the image suffix.
    versions.add(execution_version(model, True))
    if legacy:
        versions.add(ENCODED_EXECUTION_VERSIONS[model])
        if model in PRE_EMBEDDING_EXECUTION_VERSIONS:
            versions.add(PRE_EMBEDDING_EXECUTION_VERSIONS[model])
    return frozenset(versions)


def _valid_complete_baseline_payload(payload: dict[str, Any], exempt=None) -> bool:
    """Reject truncated or error-bearing artifacts before table aggregation.

    `exempt` names episodes whose failure is expected rather than a symptom of a
    truncated run: on a masked arm's fully masked table the frame has no feature
    left, which most baselines refuse outright. Those rows are dropped from the
    fit anyway, so an artifact is still complete without them.
    """

    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        return False
    if len(predictions) != payload.get("episode_count"):
        return False
    if payload.get("succeeded") != sum(1 for row in predictions if "error" not in row):
        return False
    episode_ids = [row.get("episode_id") for row in predictions]
    return (
        all(episode_ids)
        and len(set(episode_ids)) == len(episode_ids)
        and all("error" not in row for row in predictions if not (exempt and exempt(row)))
    )


def _masked_arm_payload(payload: dict[str, Any]) -> bool:
    """Whether this artifact was scored with a feature channel masked out.

    Masking is a property of the data the baseline was given, so a failure it
    causes is information about the arm, not about the run: a table whose cells
    the mask clears can leave a baseline with an all-missing frame, a constant
    column or a category it cannot encode, and TabPFN, CatBoost, TabFM and
    XGBoost each refuse some of those. Such an artifact is not truncated, so it
    is read, and the tables where the model did fail are left out of the fit
    below rather than the whole artifact being dropped.
    """

    from tabgym.benchmark.episode_baselines import MASKED_PREPROCESSING_VERSION

    return payload.get("preprocessing_version") in {
        MASKED_PREPROCESSING_VERSION, TEXT_MASKED_PREPROCESSING_VERSION,
    }


#: Model labels that the image cells of MulTaBench give to weights that the
#: other boards name differently. The image cells call the untrained Qwen 3.5 9B
#: (plain prompt) ``qwen35-9b-base``; the other boards call the same weights
#: ``qwen3.5-9b-initialization``. The alias applies to ``multabench-image*``
#: rows only, so the labels of the other boards do not change.
IMAGE_SUITE_MODEL_ALIASES = {"qwen35-9b-base": "qwen3.5-9b-initialization"}


def image_suite_model(model: str, benchmark: str) -> str:
    """The model label of one row: the alias on an image-suite row, else the label as is."""

    if benchmark.startswith("multabench-image"):
        return IMAGE_SUITE_MODEL_ALIASES.get(model, model)
    return model


#: Names the cache format. What invalidates an entry when the row-building
#: logic changes is `_baseline_row_code_key`, not this.
BASELINE_ROW_CACHE_VERSION = "episode-baseline-rows-v3"

#: Baselines that the project does not report.
#: Their cells stay on disk, and no fit, figure or explorer page reads them.
REMOVED_BASELINES = frozenset({"tabfm"})
#: The text of the error row of a support set with more classes than Kumo-Labs TLP reads.
KUMO_TLP_CLASS_LIMIT_MESSAGE = "kumo-tlp supports at most"


@functools.cache
def _baseline_row_code_key() -> str:
    """A digest of the code that builds the rows, and of what it filters on.

    A cache keyed on the artifact alone survives an edit to the function that
    reads it, and then serves rows the current build would never have produced:
    an entry written mid-edit here silently emptied eleven model-by-shot cells
    and the figures drawn from them. Hashing the source and the execution
    contracts makes a changed rule a changed key.
    """

    import inspect

    from tabgym.benchmark import transform_proxy

    material = [
        BASELINE_ROW_CACHE_VERSION,
        inspect.getsource(transform_proxy), transform_proxy.RANGES_PATH.read_text(),
        transform_proxy.TRANSFORMS_PATH.read_text(),
        inspect.getsource(_baseline_rows_for_path),
        repr(sorted(EXECUTION_CONTRACTS.items())), repr(sorted(ENCODED_EXECUTION_VERSIONS.items())),
        MASKED_PREPROCESSING_VERSION, TEXT_MASKED_PREPROCESSING_VERSION,
        REALIZED_SUPPORT_PREPROCESSING_VERSION, NO_REALIZED_SUPPORT_MESSAGE,
        repr(sorted(IMAGE_SUITE_MODEL_ALIASES.items())), repr(EPISODE_CORPUS_BENCHMARKS),
    ]
    return hashlib.sha1("\n".join(material).encode()).hexdigest()[:12]


def _baseline_row_cache_path(path: Path, key: str) -> Path:
    root = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts"))
    return root / "cache" / "episode-baseline-rows" / f"{path.stem}-{key}.parquet"


def _baseline_rows_for_path(path: Path) -> list[dict]:
    """Every tidy row one episode-baselines artifact contributes.

    Deriving these means scoring each table from its raw episode predictions,
    which is where a plot script spends nearly all of its time: one refresh runs
    about thirty of them and each one re-read and re-scored the same few hundred
    megabytes. The rows depend on nothing outside this artifact, so they are
    cached beside it, keyed by the file's size and modification time.
    """


    rows: list[dict] = []
    path = Path(path)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return []
    model = payload.get("model", path.stem)
    if model in REMOVED_BASELINES:
        return []
    # On a masked arm, a table the mask leaves with no feature at all is
    # dropped from the fit, and most baselines error on its episodes rather
    # than predicting from an all-missing frame. Those errors say nothing
    # about the artifact's completeness, so they do not condemn it.
    masked_arm = _masked_arm_payload(payload)
    exempt = (lambda row: "error" in row) if masked_arm else None
    # A realized-support run cannot fit an episode whose prompt kept no support
    # row. That refusal is part of the contract, not a sign of a truncated run,
    # and the table it falls on is left out for this model like a masked arm's.
    realized_support = (
        payload.get("preprocessing_version") == REALIZED_SUPPORT_PREPROCESSING_VERSION
    )
    # The full-dataset reference fits once per task on its train split. A task
    # it cannot fit fails on every query row of that task; the task is left out
    # for this model, as a masked arm's featureless table is.
    full_train = payload.get("preprocessing_version") in FULL_TRAIN_PREPROCESSING_VERSIONS
    if full_train:
        exempt = lambda row: "error" in row
    # A truncated episode's failure is exempt on the same grounds: a support set
    # cut to two rows can leave every feature constant, which TabPFN v3 refuses.
    if realized_support:
        exempt = lambda row: (
            str(row.get("error", "")).endswith(NO_REALIZED_SUPPORT_MESSAGE)
            or (
                row.get("realized_support_size") is not None
                and row.get("support_size") is not None
                and int(row["realized_support_size"]) < int(row["support_size"])
            )
        )
    # Kumo-Labs TLP has option letters for 8 classes. A support set with more
    # classes fails by design, and its table is left out for this model.
    class_limit = model == "kumo-tlp"
    if class_limit:
        exempt = lambda row: KUMO_TLP_CLASS_LIMIT_MESSAGE in str(row.get("error", ""))
    if (
        model == "icl"
        and (
            payload.get("tabicl_execution_version")
            not in reported_execution_versions("icl", legacy=realized_support)
            or not _valid_tabicl_payload(payload, exempt, legacy=realized_support)
        )
    ):
        return []
    if model == "majority" and not _valid_classification_only_payload(
        payload,
        f"ValueError: {MAJORITY_REGRESSION_NA_MESSAGE}",
        exempt,
    ):
        return []
    if model not in {"icl", "majority"} and not _valid_complete_baseline_payload(
        payload, exempt
    ):
        return []
    if model in EXECUTION_CONTRACTS and model != "icl":
        field = EXECUTION_CONTRACTS[model][0]
        if payload.get(field) not in reported_execution_versions(model, legacy=realized_support):
            return []
    if full_train:
        # A model of its own: it saw the whole train split, so it never stands
        # in for, or anchors against, the few-shot baseline of the same name.
        model = f"{model}{FULL_TRAIN_MODEL_SUFFIX}"
    episode_dir = str(payload.get("episode_dir", ""))
    shot = shot_from_episode_dir(episode_dir)
    benchmark = benchmark_from_episode_dir(episode_dir)
    # A regression answer-format or readout arm shares its corpus directory with
    # the plain render; its label comes from the render directory and the
    # readout, or it would be filed as the model's plain cell.
    if (arm := regression_arm(episode_dir, payload.get("decoding"))) and benchmark != "unknown":
        benchmark = re.sub(r"^(beyondarena|strable|multabench)", rf"\1-{arm}", benchmark, count=1)
    # A scorer that keeps draws 0..S-1 of a shared-support render
    # (``episode_tabxllm.py --support-sets``) records S; the render path names
    # the number of draws of the render, not of the cell.
    if (sets := payload.get("support_sets")) and benchmark != "unknown":
        benchmark = re.sub(r"-shared\d+-", f"-shared{int(sets)}-", benchmark, count=1)
    # A masked run says so in its preprocessing contract, and the contract
    # outranks the path: the arm's episodes are byte-identical to the plain
    # arm's, so a cell scored against the plain directory would otherwise be
    # filed as a plain result and report a masked score as the real one.
    for contract, arm in (
        (MASKED_PREPROCESSING_VERSION, "no-numbers"),
        (TEXT_MASKED_PREPROCESSING_VERSION, "no-text"),
    ):
        if (
            payload.get("preprocessing_version") == contract
            and benchmark != "unknown"
            and not benchmark.endswith(f"-{arm}")
        ):
            benchmark = f"{benchmark}-{arm}"
    # Realized-support baselines are their own label: they fit on the rows the
    # rendered prompt kept rather than on the source episode's full support, so
    # a table's two baseline scores never meet in one fit.
    if realized_support and benchmark != "unknown":
        benchmark = f"{benchmark}-realized-support"
    model = image_suite_model(str(model), benchmark)
    # A table's suite overrides the corpus-level label, so the post-cutoff
    # contamination control stays separable from the main suite even though
    # both are materialized from one corpus and evaluated once.
    membership = suite_membership(episode_dir)

    by_table: dict[str, list[dict]] = {}
    failed_tables: set[str] = set()
    for record in payload.get("predictions", ()):
        if "error" in record:
            failed_tables.add(record.get("table_id"))
            continue
        by_table.setdefault(record["table_id"], []).append(record)
    if masked_arm or realized_support or class_limit:
        # A table is reported for a model only when the model answered all
        # of its episodes. A partly scored table would otherwise be a table
        # metric over the episodes the model happened to survive, which is
        # not the same task the other players were rated on.
        by_table = {t: r for t, r in by_table.items() if t not in failed_tables}

    degenerate = set(payload.get("degenerate_tables", ()))
    def class_kind_for(table_id: str) -> str:
        """binary or multiclass, from the options the table actually offers."""

        labels: set[str] = set()
        for record in by_table.get(table_id, ()):
            probs = record.get("probabilities")
            if isinstance(probs, dict):
                labels.update(probs)
            for key in ("support_classes", "class_choices"):
                if isinstance(record.get(key), list):
                    labels.update(str(v) for v in record[key])
        if not labels:
            return "unknown"
        return "binary" if len(labels) == 2 else "multiclass"

    def benchmarks_for(table_id: str) -> list[str]:
        """Every label this table's rows should appear under."""

        suite = membership.get(table_id)
        own = resolve_full_multabench(benchmark, table_id)
        # A realized-support row stays under its own label: the suite label
        # would put it into the plain suite's fit beside the full-support one.
        if suite is None or realized_support:
            return [own]
        label = SUITE_LABELS.get(suite, suite)
        # The umbrella keeps a whole-benchmark view available; the explorer
        # scopes to one label at a time, so nothing is double counted.
        return [label] if label == own else [label, own]

    def emit(table: str, task_type: str, kind: str, metric: str, value: float) -> None:
        """One tidy row per benchmark label the table appears under."""

        rows.extend({
            "benchmark": name, "model": str(model), "dataset": table,
            "fold": None, "shot": shot, "seed": None,
            "task_type": task_type, "class_kind": kind,
            "metric": metric, "value": float(value),
            "source": "episode-baseline", "dataset_group": dataset_group_for(table),
        } for name in benchmarks_for(table))

    for table, records in by_table.items():
        kind = class_kind_for(table)
        classification = [r for r in records if r.get("task_type") == "classification"]
        if classification:
            emit(table, "classification", kind, "num_queries", len(classification))
            accuracy = sum(bool(r.get("correct")) for r in classification) / len(classification)
            # ROC AUC is computed within a table across its query episodes:
            # a single episode has one query row and no AUC of its own.
            auc = _table_roc_auc(classification)
            if auc is not None:
                emit(table, "classification", kind, "roc_auc", auc)
            table_log_loss = _table_log_loss(classification)
            if table_log_loss is not None:
                emit(table, "classification", kind, "log_loss", table_log_loss)
            emit(table, "classification", kind, "accuracy", accuracy)
            macro_f1 = _table_macro_f1(classification)
            if macro_f1 is not None:
                emit(table, "classification", kind, "macro_f1", macro_f1)
            # Surfaced as a metric so a majority-class predictor is visible in
            # the UI rather than looking like a legitimate score.
            emit(
                table, "classification", kind, "is_degenerate",
                table in degenerate or (kind == "binary" and auc is None),
            )
        # The majority vote has no regression model. A TabICL cell gives
        # regression evidence only from rows of the current TabICLRegressor
        # contract, never from the fallback values of a legacy artifact.
        regression = [] if model == "majority" else [
            r for r in records if r.get("task_type") == "regression"
            and (model != "icl" or _tabicl_regression_row(r))
        ]
        if regression:
            emit(table, "regression", "regression", "num_queries", len(regression))
            errors = [abs(float(r["prediction"]) - float(r["gold"])) for r in regression]
            metrics = {
                "mae": sum(errors) / len(errors),
                "rmse": math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
            }
            # Scale-normalized errors can be averaged across tables whose
            # targets differ by orders of magnitude. BeyondArena's protocol
            # metric is RMSE, so normalized RMSE travels beside normalized MAE.
            scales = [r.get("regression_scale") for r in regression]
            if all(scale is not None and float(scale) > 0 for scale in scales):
                normalized = [
                    error / float(scale) for error, scale in zip(errors, scales, strict=True)
                ]
                metrics["normalized_mae"] = sum(normalized) / len(normalized)
                metrics["normalized_rmse"] = math.sqrt(
                    sum(error ** 2 for error in normalized) / len(normalized)
                )
            if str(table).startswith("st-"):
                # The STRABLE RMSE under the transform proxy (tabgym/benchmark/transform_proxy.py).
                from tabgym.benchmark.transform_proxy import PROXY_METRIC, table_proxy

                proxy = table_proxy({**r, "table_id": table} for r in regression).get(table)
                if proxy is not None:
                    metrics[PROXY_METRIC] = proxy["rmse"]
            gold = [float(r["gold"]) for r in regression]
            mean_gold = sum(gold) / len(gold)
            total = sum((g - mean_gold) ** 2 for g in gold)
            if total > 0:
                residual = sum(error ** 2 for error in errors)
                # R² is scale-free within a table, so it needs no
                # normalization. No suite protocol uses it.
                metrics["r2"] = 1.0 - residual / total
            for metric, value in metrics.items():
                emit(table, "regression", "regression", metric, value)

    return rows


def _baseline_cache_of(path: Path) -> Path | None:
    """The row cache of one episode-baselines file, or None when the file is missing."""

    try:
        stat = path.stat()
    except OSError:
        return None
    key = hashlib.sha1(
        f"{stat.st_size}:{stat.st_mtime_ns}:{_baseline_row_code_key()}".encode()
    ).hexdigest()[:16]
    return _baseline_row_cache_path(path, key)


def _write_baseline_cache(path: Path, cache: Path) -> list[dict]:
    """Parse one file, write its row cache, and return its rows."""

    import pandas as pd

    rows = _baseline_rows_for_path(path)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else pd.DataFrame(columns=TIDY_COLUMNS)
        temporary = cache.with_suffix(f".parquet.tmp{os.getpid()}")
        frame.to_parquet(temporary, index=False)
        temporary.replace(cache)
    except Exception:
        # A cache that cannot be written is not a reason to fail a figure.
        pass
    return rows


def _build_baseline_cache(job: tuple[Path, Path]) -> None:
    """Worker of ``_fill_baseline_caches``: the parent reads the cache that this writes."""

    _write_baseline_cache(*job)


#: The largest number of processes that parse episode-baselines files with no row cache.
#: ``TABGYM_LOAD_WORKERS`` sets another number (1 parses in the calling process).
BASELINE_PARSE_WORKERS = 16


def _fill_baseline_caches(paths: list[Path]) -> None:
    """Write the missing row caches of ``paths``, in parallel when there are many.

    A change to the code key (``_baseline_row_code_key``) makes every cache
    stale. A parse of all files in one process then takes about ten minutes.
    """

    stale = [(path, cache) for path in paths
             if (cache := _baseline_cache_of(path)) is not None and not cache.exists()]
    workers = min(len(stale), int(os.environ.get("TABGYM_LOAD_WORKERS", BASELINE_PARSE_WORKERS)),
                  os.cpu_count() or 1)
    if len(stale) < 4 or workers < 2:
        return
    import concurrent.futures
    import multiprocessing

    # The largest files first, so that no large file starts last.
    stale.sort(key=lambda job: job[0].stat().st_size, reverse=True)
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(_build_baseline_cache, stale, chunksize=1))


def _cached_baseline_frame(path: Path) -> Any:
    """The rows of one episode-baselines file as a frame, from its row cache when it has one."""

    import pandas as pd

    cache = _baseline_cache_of(path)
    if cache is None:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    try:
        if cache.exists():
            return pd.read_parquet(cache)
    except Exception:
        pass
    rows = _write_baseline_cache(path, cache)
    return pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else pd.DataFrame(columns=TIDY_COLUMNS)


def _concat_tidy(frames: list) -> Any:
    """One frame of the per-file frames, with the column types of a frame made from all rows at once.

    A column with no value in one file has the object type there, and a
    concatenation would keep the object type. ``infer_objects`` gives such a
    column the type that its values have.
    """

    import pandas as pd

    frames = [_without_empty_columns(frame) for frame in frames if len(frame)]
    if not frames:
        return _empty()
    frame = pd.concat(frames, ignore_index=True).reindex(columns=TIDY_COLUMNS)
    return frame.infer_objects()


def load_episode_baselines(paths) -> Any:
    """Read few-shot results written by tabgym/benchmark/episode_baselines.py.

    Each file holds one prediction per episode. Accuracy is computed per table
    and emitted as one row per (model, table, shot), so the explorer averages
    across tables rather than across episodes: otherwise a table contributing
    more query rows would weigh more heavily than a small one.

    Which fit a cell reports is ``REPORTED_BASELINE_SUPPORT``. Under ``"full"``
    (the default) the baseline is fitted on all k support rows, the full-k
    reading the 64k-budget LLM cells are compared on: full-support rows take the
    suite label and a realized-support artifact (``<cell>-realized.json``, fitted
    on the rows the 16k prompt kept) is filed under ``<suite>-realized-support``
    as a diagnostic. Under ``"realized"`` the realized artifact takes the suite
    label and the cell's full-support rows move to ``<suite>-full-support``; a
    cell with no realized artifact keeps its full-support rows either way.
    """

    import pandas as pd

    paths = [Path(path) for path in paths]
    _fill_baseline_caches(paths)
    loaded = [(path, _without_uncorrected_frame(path, _cached_baseline_frame(path))) for path in paths]
    if REPORTED_BASELINE_SUPPORT == "full":
        return _concat_tidy([frame for _, frame in loaded])
    loaded = [(path, frame.to_dict("records")) for path, frame in loaded]
    superseded = {
        path.stem.removesuffix(REALIZED_ARTIFACT_SUFFIX)
        for path, cell_rows in loaded
        if path.stem.endswith(REALIZED_ARTIFACT_SUFFIX)
        and any(row["benchmark"].endswith(REALIZED_LABEL_SUFFIX) for row in cell_rows)
    }
    rows: list[dict] = []
    for path, cell_rows in loaded:
        for row in cell_rows:
            benchmark = row["benchmark"]
            if benchmark.endswith(REALIZED_LABEL_SUFFIX):
                benchmark = benchmark.removesuffix(REALIZED_LABEL_SUFFIX)
            elif path.stem in superseded and benchmark != "unknown":
                benchmark = f"{benchmark}{FULL_SUPPORT_LABEL_SUFFIX}"
            rows.append({**row, "benchmark": benchmark})
    return pd.DataFrame(rows, columns=TIDY_COLUMNS) if rows else _empty()


#: File-name suffix ops/realized_support_baselines_box.sh gives a cell's
#: realized-support artifact, and the labels its rows and the superseded
#: full-support rows are filed under.
REALIZED_ARTIFACT_SUFFIX = "-realized"
#: The model-name suffix of a full-dataset reference (``tabpfnv3p5-full``).
FULL_TRAIN_MODEL_SUFFIX = "-full"
REALIZED_LABEL_SUFFIX = "-realized-support"
FULL_SUPPORT_LABEL_SUFFIX = "-full-support"
#: Which baseline fit the reported fits read for a cell: "full" (all k support
#: rows, the full-k comparison) or "realized" (the rows the 16k prompt kept).
REPORTED_BASELINE_SUPPORT = "full"


def combine(*frames) -> Any:
    import pandas as pd

    usable = [f for f in frames if f is not None and len(f)]
    if not usable:
        return _empty()
    # Pandas historically ignored an all-null input column while inferring the
    # concatenated dtype and is removing that behavior. Drop only those empty
    # columns per source, concatenate the evidence-bearing columns, then restore
    # the stable public schema. Values and rows are unchanged.
    informative = [_without_empty_columns(frame) for frame in usable]
    return pd.concat(informative, ignore_index=True).reindex(columns=TIDY_COLUMNS)


def _without_empty_columns(frame) -> Any:
    """``frame.dropna(axis="columns", how="all")``, with a look at the first rows before a scan of a column.

    A check of every value of a text column of millions of rows takes seconds,
    and almost every column has a value in its first rows.
    """

    import pandas as pd

    def has_value(column) -> bool:
        values = frame[column].to_numpy()
        return not pd.isna(values[:1024]).all() or bool(pd.notna(values).any())

    return frame[[column for column in frame.columns if has_value(column)]]
