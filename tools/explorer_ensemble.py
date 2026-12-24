"""LLM + TabPFN v3.5 ensembles for the model explorer.

An ensemble player averages the class probabilities of a finetuned LLM and of
TabPFN v3.5 on the same episode, both fitted on the same k support rows:

    p = w * p_llm + (1 - w) * p_tabpfn

The explorer has a slider for w. This module gives the frame rows of every
ensemble player at one w, in the layout of ``load_results``, so that the
exporter fits them like any other 64k player.

Inputs are in ``INPUTS`` (``$TABGYM_ARTIFACT_ROOT/ensemble-inputs``):

- ``llm/<run>/evaluations/<label>/k<k>/predictions/predictions.jsonl``: a copy
  of the LLM's 64k predictions.
- ``multabench-full-ps-k<k>-tabpfnv3p5.json``: TabPFN v3.5 on the
  product-sentiment episodes of ``multabench-full``
  (``run_tabpfn_mtb_ps.sh``). This folder is not an episode-baselines root, so
  no results loader reads it.

The k-mix model was scored on the ``multabench-full`` corpus, whose episode ids
differ from those of ``multabench-core`` and ``multabench-binned``. Each of its
episodes takes the TabPFN prediction of its twin: the core episode with the
same table, query row and support rows. Every native and binned episode has
exactly one twin. The product-sentiment episodes of ``multabench-full`` were
sampled again after the label fix and have none, so they read the
``multabench-full-ps`` run.

The other TabPFN v3.5 predictions are the cells that ``load_results`` reads
(``one_file_per_cell``). The product-sentiment episodes of the core MulTaBench
cells use the label-corrected LLM predictions
(``tabgym.data.label_corrections``), as the committed scores do.

``frame_at`` refuses to give rows if the LLM alone (w=1) does not give the
LLM's committed protocol metric on every table.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tools.audit_final_matrix import one_file_per_cell
from tabgym.data.label_corrections import correction_output_dir

ROOT = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts"))
INPUTS = ROOT / "ensemble-inputs"
BASELINE_ROOTS = (Path("results/episode-baselines"), ROOT / "episode-baselines")
SHOTS = (4, 8, 16, 32, 64, 128)
WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PREFIX = "ens:"
PRODUCT_SENTIMENT = "mt-product-sentiment"

#: model id -> (run directory, {frame benchmark: (prediction label, TabPFN source)}).
#: TabPFN source "core" is the suite's own cell, "full" the multabench-full run.
_CORE = {"beyondarena-budget64k": ("beyondarena-budget64k", "beyondarena"),
         "strable-budget64k": ("strable-budget64k", "strable"),
         "multabench-budget64k": ("multabench-budget64k", "multabench"),
         "multabench-binned-budget64k": ("multabench-binned-budget64k", "multabench-binned")}
_FULL = {"beyondarena-budget64k": ("beyondarena-budget64k", "beyondarena"),
         "strable-budget64k": ("strable-budget64k", "strable"),
         "multabench-budget64k": ("multabench-full-budget64k", "multabench"),
         "multabench-binned-budget64k": ("multabench-full-budget64k", "multabench-binned")}
#: The run whose core-corpus predictions name the twin of a multabench-full episode.
TWIN_RUN = "tables-256k"
ENSEMBLES = {
    "qwen35-9b-scale-end-256000-tables-1-epoch-357a032d": ("tables-256k", _CORE),
    "qwen35-27b-scale-end-256000-tables-1-epoch-01622d40": ("tables-256k-qwen35-27b", _CORE),
    "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac": ("tables-256k-kmix128", _FULL),
}
#: The real-target arm (``<suite>-real-target-budget64k``), on which paper Table 1
#: rates the k-mix-128 runs. Its MulTaBench cells use the multabench-full corpus.
_REAL_TARGET = {"beyondarena-real-target-budget64k": ("beyondarena-real-target-budget64k", "beyondarena"),
                "strable-real-target-budget64k": ("strable-real-target-budget64k", "strable"),
                "multabench-real-target-budget64k": ("multabench-full-real-target-budget64k", "multabench"),
                "multabench-binned-real-target-budget64k": ("multabench-full-real-target-budget64k",
                                                            "multabench-binned")}
REAL_TARGET_ENSEMBLES = {
    "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac": ("tables-256k-kmix128", _REAL_TARGET),
    "qwen35-27b-kmix128-256000-tables-1-epoch-2996b4a6": ("tables-256k-kmix128-qwen35-27b", _REAL_TARGET),
}
#: The ensembles of the model explorer. A model with real-target cells blends
#: them, because the explorer shows its real-target cells as its 64k cells.
EXPLORER_ENSEMBLES = {**{m: v for m, v in ENSEMBLES.items() if m not in REAL_TARGET_ENSEMBLES}, **REAL_TARGET_ENSEMBLES}
REAL_TARGET_LABEL = "-real-target-budget64k"


def promote_real_target(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each ``<suite>-real-target-budget64k`` label written as
    ``<suite>-budget64k``, as the explorer files a real-target cell."""

    labels = rows["benchmark"].astype(str)
    real = labels.str.endswith(REAL_TARGET_LABEL)
    rows = rows.copy()
    rows.loc[real, "benchmark"] = labels[real].str.removesuffix(REAL_TARGET_LABEL) + "-budget64k"
    return rows


def player(model: str, weight: float) -> str:
    """The id of one ensemble player at one weight: ``ens:<model>@0.3``."""

    return f"{PREFIX}{model}@{weight:.1f}"


def virtual(model: str) -> str:
    """The id the page shows for an ensemble at the slider's weight."""

    return f"{PREFIX}{model}"


def _cell_path(run: str, label: str, k: int) -> Path:
    return INPUTS / "llm" / run / "evaluations" / label / f"k{k}" / "predictions" / "predictions.jsonl"


def available(ensembles: dict | None = None, partial: bool = False) -> dict[str, tuple]:
    """The ensembles whose inputs are all present.

    With ``partial``, an ensemble that lacks some LLM cells is also kept, and
    ``frame_at`` gives no rows for the missing cells. The other inputs must be
    present."""

    out = {}
    for model, (run, labels) in (ENSEMBLES if ensembles is None else ensembles).items():
        cells = [_cell_path(run, label, k) for label, _ in labels.values() for k in SHOTS]
        missing = [path for path in cells if not path.exists()]
        if partial and len(missing) < len(cells):
            for path in missing:
                print(f"ensemble {model}: no cell {path.relative_to(INPUTS)}")
            cells = [path for path in cells if path.exists()]
        paths = list(cells)
        if any(label.startswith("multabench-full") for label, _ in labels.values()):
            paths += [INPUTS / f"multabench-full-ps-k{k}-tabpfnv3p5.json" for k in SHOTS]
            paths += [INPUTS / "llm" / TWIN_RUN / "evaluations" / label / f"k{k}" / "predictions" / "predictions.jsonl"
                      for label in ("multabench-budget64k", "multabench-binned-budget64k") for k in SHOTS]
        if all(path.exists() for path in paths):
            out[model] = (run, labels)
        else:
            print(f"ensemble {model}: inputs missing, skipped")
    return out


@lru_cache(maxsize=None)
def _tabpfn(source: str, k: int) -> dict[str, dict]:
    name = f"{source}-k{k}-tabpfnv3p5.json"
    path = one_file_per_cell([root / name for root in BASELINE_ROOTS if (root / name).exists()])[0]
    out = {row["episode_id"]: row for row in json.loads(path.read_text())["predictions"]
           if row["task_type"] == "classification"}
    # The k-mix product-sentiment episodes; available() makes sure that the k-mix
    # ensemble runs only when these files exist.
    extra_path = INPUTS / f"multabench-full-ps-k{k}-tabpfnv3p5.json"
    if source == "multabench" and extra_path.exists():
        extra = json.loads(extra_path.read_text())["predictions"]
        out.update({row["episode_id"]: row for row in extra if row["task_type"] == "classification"})
    return out


def _key(row):
    return row["table_id"], row["query_row_id"], tuple(row["support_row_ids"])


@lru_cache(maxsize=None)
def _llm(run: str, label: str, k: int, benchmark: str) -> tuple[dict, ...]:
    cell = Path("scale-end-v1/runs") / run / "evaluations" / label / f"k{k}"
    path = INPUTS / "llm" / cell.relative_to("scale-end-v1/runs") / "predictions" / "predictions.jsonl"
    rows = [json.loads(line) for line in path.open()]
    rows = [row for row in rows if row["task_type"] == "classification"]
    # multabench-full holds the native tables and the binned ones (mt-<dataset>-q4-f<fold>).
    binned = benchmark.startswith("multabench-binned")
    if label.startswith("multabench-full"):
        rows = [row for row in rows if ("-q4-" in row["table_id"]) == binned]
        twin_label = "multabench-binned-budget64k" if binned else "multabench-budget64k"
        twin_path = (INPUTS / "llm" / TWIN_RUN / "evaluations" / twin_label / f"k{k}"
                     / "predictions" / "predictions.jsonl")
        twins = {_key(row): row["episode_id"] for row in map(json.loads, twin_path.open())}
        renamed = []
        for row in rows:
            if row["table_id"].startswith(PRODUCT_SENTIMENT):
                renamed.append(row)
            elif _key(row) in twins:
                renamed.append(dict(row, episode_id=twins[_key(row)]))
            else:
                raise ValueError(f"{cell}: {row['episode_id']} has no core twin")
        rows = renamed
    if label == "multabench-budget64k":
        fixed = correction_output_dir(cell) / "predictions" / "predictions.jsonl"
        fixed = [json.loads(line) for line in fixed.open()]
        fixed = [row for row in fixed if row["table_id"].startswith(PRODUCT_SENTIMENT)]
        if not fixed:
            raise ValueError(f"{cell}: no label-corrected product-sentiment predictions")
        rows = [row for row in rows if not row["table_id"].startswith(PRODUCT_SENTIMENT)] + fixed
    return tuple(rows)


def _table_metrics(rows, tabpfn, weight):
    """{table_id: {"roc_auc": ..., "log_loss": ...}}, as tabgym.benchmark.aggregate scores them.

    A multiclass table's macro one-vs-rest AUC is filed as ``roc_auc``, as
    ``load_results`` files it."""

    by_table: dict[str, list] = {}
    for row in rows:
        choices = row["class_choices"]
        if row["gold_label"] not in choices:
            continue
        llm = np.array([row["probabilities_by_label"][c] for c in choices], dtype=float)
        other = tabpfn[row["episode_id"]]
        if str(other["gold"]) != str(row["gold_label"]):
            raise ValueError(f"gold differs between LLM and TabPFN on {row['episode_id']}")
        pfn = np.array([float(other["probabilities"].get(c, 0.0)) for c in choices], dtype=float)
        pfn = pfn / pfn.sum() if pfn.sum() > 0 else np.full(len(choices), 1 / len(choices))
        p = weight * llm + (1 - weight) * pfn
        by_table.setdefault(row["table_id"], []).append((p, choices.index(row["gold_label"]), len(choices)))
    out = {}
    for table, items in by_table.items():
        probs = np.array([item[0] for item in items])
        gold = np.array([item[1] for item in items])
        n = items[0][2]
        metrics = {"log_loss": float(-np.mean(np.log(np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.0))))}
        if n == 2 and len(set(gold)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(gold == 1, probs[:, 1]))
        elif n > 2 and len(set(gold)) == n:
            metrics["roc_auc"] = float(roc_auc_score(np.eye(n)[gold], probs, average="macro", multi_class="ovr"))
        out[table] = metrics
    return out


def frame_at(frame: pd.DataFrame, weight: float, ensembles: dict | None = None) -> pd.DataFrame:
    """The frame rows of every available ensemble at ``weight``.

    Each row copies the LLM's own row for the same (benchmark, table, k,
    metric) and replaces the value, so the loader's rules on wide tables and
    stand-ins apply unchanged. Only ``roc_auc`` and ``log_loss`` rows are given:
    the protocol metrics of every suite."""

    from tabgym.leaderboard.aggregate_suites import pool_multabench_binned

    ensembles = available() if ensembles is None else ensembles
    parts = []
    for model, (run, labels) in ensembles.items():
        # A model with full-context cells keeps its 64k rows under the player ``64k:<model>``
        # (fullctx_players in export_model_explorer). The ensemble reads the 64k predictions,
        # so it checks against and builds on those rows.
        name = f"64k:{model}" if frame["model"].astype(str).eq(f"64k:{model}").any() else model
        own = frame[frame["model"].astype(str).eq(name) & frame["metric"].isin(["roc_auc", "log_loss"])
                    & frame["benchmark"].isin(list(labels))]
        values = []
        for benchmark, (label, source) in labels.items():
            for k in SHOTS:
                if not _cell_path(run, label, k).exists():
                    continue
                rows = _llm(run, label, k, benchmark)
                tabpfn = _tabpfn(source, k)
                for w, sink in ((1.0, None), (weight, values)):
                    metrics = _table_metrics(rows, tabpfn, w)
                    if sink is None:
                        _check(own, benchmark, k, metrics, model)
                        continue
                    sink += [(benchmark, table, k, metric, value)
                             for table, scores in metrics.items() for metric, value in scores.items()]
        values = pd.DataFrame(values, columns=["benchmark", "dataset", "shot", "metric", "new"])
        rows = own.merge(values, on=["benchmark", "dataset", "shot", "metric"], how="inner")
        rows = rows.assign(value=rows["new"], model=player(model, weight)).drop(columns="new")
        parts.append(rows)
    if not parts:
        return frame.iloc[0:0]
    out = pd.concat(parts, ignore_index=True)
    # The MulTaBench-with-binned board reads multabench-cls-binned, which load_results
    # builds before these rows exist.
    return pool_multabench_binned(out)


def _check(own, benchmark, k, metrics, model):
    """The LLM alone must give its committed protocol metric on every table."""

    committed = own[own["benchmark"].eq(benchmark) & own["shot"].eq(k)]
    for row in committed.itertuples():
        value = metrics.get(row.dataset, {}).get(row.metric)
        if value is None or abs(value - row.value) > 1e-6:
            raise ValueError(f"{model} {benchmark} k={k} {row.dataset} {row.metric}: "
                             f"rescored {value} against committed {row.value}")
