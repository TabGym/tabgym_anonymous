#!/usr/bin/env python
"""Prove the complete pre-GRPO comparison matrix from synced result artifacts."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
from typing import Any

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.ids import stable_id
from tabgym.leaderboard.wide_tables import drop_too_wide
from tabgym.leaderboard.explorer_data import (
    combine,
    load_episode_baselines,
    load_tabgym_aggregations,
    load_llmtabbench_baselines,
)


SHOTS = (4, 8, 16, 32)
#: Support sizes the leaderboards report. k=64 and k=128 are scored for part of
#: the board and are not part of the audited matrix or of the pooled Elo fit, so
#: a model without an evaluation at one of them is blank in that column rather
#: than missing a row.
LEADERBOARD_SHOTS = (*SHOTS, 64, 128)
LLMTABBENCH_SEEDS = (142, 460, 629, 761, 864)
BASE_MODEL = "qwen3.5-9b-initialization"
GBDTS = ("xgb", "light", "cat")
#: TabPFN v3.5 with RoFE text features (arXiv:2611.31049).
ROFE_MODEL = "tabpfnv3p5-rofe"
FOUNDATIONS = ("tabpfnv2p5", "tabpfnv3", "tabpfnv3p5", ROFE_MODEL, "tabfm", "icl", "ctx", "kumo", "kumo-tlp", "causilo")
#: The models that fit the support rows and read no prompt, so the prompt
#: budget does not limit what they see; the full-split TabPFN and Causilo read the whole train split.
FITTED_BASELINES = (*GBDTS, *FOUNDATIONS, "majority", "logreg", "realmlp", "tabpfnv3p5-full", "causilo-full")


def _contract(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def beyondarena_required_table_ids(
    manifest: dict[str, Any], coverage: dict[str, Any],
) -> dict[str, frozenset[str]]:
    """Resolve the exact evaluable BeyondArena table identities by task type."""

    if manifest.get("suite") != "beyondarena":
        raise ValueError("BeyondArena coverage audit received a different suite manifest")
    unsupported = set(coverage["beyondarena"].get("unsupported") or {})
    required: dict[str, set[str]] = {"classification": set(), "regression": set()}
    for table in manifest.get("tables") or ():
        if table.get("dataset") in unsupported:
            continue
        task_type = str(table.get("task_type"))
        table_id = table.get("table_id")
        if task_type not in required or not table_id:
            raise ValueError("BeyondArena manifest contains an invalid task table")
        required[task_type].add(str(table_id))
    expected = coverage["beyondarena"]["evaluable_task_type_counts"]
    observed = {task: len(ids) for task, ids in required.items()}
    if observed != {task: int(count) for task, count in expected.items()}:
        raise ValueError(
            f"BeyondArena manifest/coverage denominator mismatch: {observed} != {expected}"
        )
    return {task: frozenset(ids) for task, ids in required.items()}


def llmtabbench_required_dataset_ids(
    group_paths: list[Path], coverage: dict[str, Any],
) -> frozenset[str]:
    """Resolve and validate the exact published native dataset-group union."""

    required: set[str] = set()
    for path in group_paths:
        group = json.loads(path.read_text())
        names = [str(name) for name in group.get("dataset_names") or ()]
        if not names or required.intersection(names):
            raise ValueError(f"invalid or overlapping LLMTabBench group: {path}")
        if tuple(sorted(int(shot) for shot in group.get("shots") or ())) != SHOTS:
            raise ValueError(f"LLMTabBench group has the wrong shots: {path}")
        if frozenset(int(seed) for seed in group.get("seeds") or ()) != frozenset(
            LLMTABBENCH_SEEDS
        ):
            raise ValueError(f"LLMTabBench group has the wrong seeds: {path}")
        if group.get("serializations") != ["feat_val"]:
            raise ValueError(f"LLMTabBench group has the wrong serialization: {path}")
        required.update(names)
    expected = int(coverage["llmtabbench"]["evaluable_dataset_count"])
    if len(required) != expected:
        raise ValueError(
            f"LLMTabBench group/coverage denominator mismatch: {len(required)} != {expected}"
        )
    return frozenset(required)


def selected_labels(submission: dict[str, Any]) -> list[str]:
    scales = submission.get("scales") or []
    labels = [str(scale["model_label"]) for scale in scales]
    sizes = {int(scale["size"]) for scale in scales}
    if sizes != {2000, 4000, 8000, 16000, 32000} or len(set(labels)) != 5:
        raise ValueError("submission does not declare exactly the five T4 scale rungs")
    return labels


def validate_sft_handoff(
    submission: dict[str, Any], handoff: dict[str, Any], *,
    submission_sha256: str | None = None,
) -> None:
    """Require a checksummed five-stage lineage and an exact 32k GRPO parent."""

    if (
        handoff.get("format_version") != "sft-to-grpo-handoff-v1"
        or handoff.get("status") != "verified"
    ):
        raise ValueError("invalid SFT-to-GRPO handoff artifact")
    handoff_identity = {
        "submission": handoff.get("submission"),
        "scales": handoff.get("scales"),
        "grpo_parent": handoff.get("grpo_parent"),
    }
    if handoff.get("handoff_id") != stable_id("sft-handoff", handoff_identity):
        raise ValueError("SFT-to-GRPO handoff identity mismatch")
    if (
        submission_sha256 is not None
        and (handoff.get("submission") or {}).get("sha256") != submission_sha256
    ):
        raise ValueError("SFT handoff belongs to different submission bytes")
    expected = {
        int(scale["size"]): (
            str(scale["model_label"]), str(scale["training_job_id"]),
            str(scale["final_model_path"]),
        )
        for scale in submission.get("scales") or ()
    }
    observed = {
        int(scale["size"]): (
            str(scale["model_label"]), str(scale["training_job_id"]),
            str(scale["final_model_path"]),
        )
        for scale in handoff.get("scales") or ()
    }
    if expected != observed or set(expected) != {2000, 4000, 8000, 16000, 32000}:
        raise ValueError("SFT handoff lineage does not match the evaluation ledger")
    parent = handoff.get("grpo_parent") or {}
    if (
        int(parent.get("size", -1)) != 32000
        or str(parent.get("training_job_id")) != expected[32000][1]
        or str(parent.get("final_model_path")) != expected[32000][2]
    ):
        raise ValueError("SFT handoff does not name the exact 32k GRPO parent")


def _query_count_map(frame, benchmark, model, shot, task_type) -> dict[str, float]:
    """Map each dataset in one cell to its single reported ``num_queries``."""

    selected = frame[
        frame["benchmark"].eq(benchmark)
        & frame["model"].eq(model)
        & frame["shot"].eq(shot)
        & frame["task_type"].eq(task_type)
        & frame["metric"].eq("num_queries")
    ]
    counts = {}
    for dataset, values in selected.groupby("dataset", dropna=False)["value"]:
        unique = frozenset(float(value) for value in values.dropna())
        if len(unique) == 1:
            counts[dataset] = next(iter(unique))
    return counts


def _query_cell_coverage(
    frame, benchmark, model, shot, task_type, required_datasets,
) -> tuple[int, int]:
    """Count datasets whose query count matches the GBDT reference.

    Returns ``(expected, observed)``. Without ``required_datasets`` the
    reference model's datasets define the denominator.
    """

    reference_counts = _query_count_map(frame, benchmark, GBDTS[0], shot, task_type)
    candidate_counts = _query_count_map(frame, benchmark, model, shot, task_type)
    required_keys = (
        frozenset(reference_counts) if required_datasets is None
        else frozenset(required_datasets)
    )
    observed = sum(
        key in reference_counts
        and key in candidate_counts
        and candidate_counts[key] == reference_counts[key]
        for key in required_keys
    )
    return len(required_keys), observed


def _protocol_cell(axes, metric, classification_protocol):
    """Select the rows that count as scored under the cell's metric contract."""

    if not classification_protocol:
        return axes[axes["metric"].eq(metric)]
    return axes[
        (
            axes["class_kind"].eq("binary")
            & (
                axes["metric"].eq("roc_auc")
                | (axes["metric"].eq("is_degenerate") & axes["value"].ge(0.5))
            )
        )
        | (axes["class_kind"].eq("multiclass") & axes["metric"].eq("log_loss"))
    ]


def audit_frame(
    frame, *, scale_labels: list[str], coverage: dict[str, Any],
    beyondarena_table_ids: dict[str, frozenset[str]] | None = None,
):
    """Return one row per required scientific cell and its exact denominator."""

    import pandas as pd

    ba_counts = coverage["beyondarena"]["evaluable_task_type_counts"]
    rows = []

    def add(
        benchmark, model, shot, task_type, metric, expected, status="required",
        classification_protocol=False, required_datasets=None,
    ):
        axes = frame[
            frame["benchmark"].eq(benchmark)
            & frame["model"].eq(model)
            & frame["shot"].eq(shot)
            & frame["task_type"].eq(task_type)
        ]
        cell = _protocol_cell(axes, metric, classification_protocol)
        missing_dataset_ids: frozenset[str] | None = None
        if required_datasets is None:
            observed = int(cell["dataset"].nunique())
        else:
            required_dataset_ids = frozenset(required_datasets)
            observed_ids = frozenset(str(value) for value in cell["dataset"].dropna())
            observed = len(observed_ids & required_dataset_ids)
            missing_dataset_ids = required_dataset_ids - observed_ids
        expected_query_cells = 0
        observed_query_cells = 0
        if status != "not_applicable":
            expected_query_cells, observed_query_cells = _query_cell_coverage(
                frame, benchmark, model, shot, task_type, required_datasets,
            )
        rows.append({
            "benchmark": benchmark, "model": model, "shot": shot,
            "task_type": task_type, "metric": metric,
            "observed": observed, "expected": expected, "status": status,
            "required_seeds": None,
            "missing_datasets": (
                None if missing_dataset_ids is None
                else ",".join(sorted(missing_dataset_ids))
            ),
            "observed_query_cells": observed_query_cells,
            "expected_query_cells": expected_query_cells,
            "complete": status == "not_applicable" or (
                observed >= expected and observed_query_cells == expected_query_cells
            ),
        })

    beyond_models = [*GBDTS, *FOUNDATIONS, BASE_MODEL, *scale_labels]
    for model in beyond_models:
        for shot in SHOTS:
            add(
                "beyondarena", model, shot, "classification", "protocol_metric",
                int(ba_counts["classification"]), classification_protocol=True,
                required_datasets=(
                    None if beyondarena_table_ids is None
                    else beyondarena_table_ids["classification"]
                ),
            )
            add(
                "beyondarena", model, shot, "regression", "normalized_rmse",
                int(ba_counts["regression"]),
                required_datasets=(
                    None if beyondarena_table_ids is None
                    else beyondarena_table_ids["regression"]
                ),
            )

    return pd.DataFrame(rows)


def one_file_per_cell(paths: list[Path]) -> list[Path]:
    """Of the copies of one cell across the roots, the one to read.

    A cell rescored on this box lands in the artifact tree while ``results/``
    still holds the copy synced before; reading both would average the two.
    The copy holding the current execution contract wins, then the newest.
    """

    from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS

    def rank(path: Path):
        current = 0
        try:
            # The payload's keys are sorted, so the execution-version fields
            # that follow "predictions" sit at the end of the file; the model
            # name is in the first record. Both ends are read, not the body.
            with open(path, "rb") as handle:
                head = handle.read(4000).decode("utf-8", "replace")
                handle.seek(max(0, path.stat().st_size - 8000))
                ends = head + handle.read().decode("utf-8", "replace")
            model = re.search(r'"model":\s*"([^"]+)"', ends)
            contract = EXECUTION_CONTRACTS.get(model.group(1)) if model else None
            if contract is not None:
                value = re.search(rf'"{contract[0]}":\s*"([^"]+)"', ends)
                current = int(bool(value) and value.group(1) == contract[1])
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return current, mtime

    by_cell: dict[tuple[str, str], Path] = {}
    for path in paths:
        key = (path.parent.name, path.name)
        kept = by_cell.get(key)
        if kept is None or rank(path) > rank(kept):
            by_cell[key] = path
    return [path for path in paths if by_cell[(path.parent.name, path.name)] == path]


def episode_roots(root: Path) -> list[Path]:
    """The results mirror plus this machine's own artifact tree.

    sync_results.sh mirrors episode-baselines and episode-llm from Cluster with
    --delete, so an evaluation produced on this box writes into the artifact
    tree instead and would otherwise be invisible to every plot.
    """
    artifacts = Path(
        os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts")
    )
    roots = [root]
    if artifacts.absolute() != root.absolute():
        roots.append(artifacts)
    return roots


def drop_excluded_models(paths: list[Path]) -> list[Path]:
    """Cells of the models named in ``TABGYM_EXCLUDE_MODELS`` (comma-separated
    short names) are left out, for a refresh while a model's rescore is still
    running. The cache key names the surviving files, so an excluded refresh
    never serves a complete one or the reverse."""

    names = {n.strip() for n in os.environ.get("TABGYM_EXCLUDE_MODELS", "").split(",") if n.strip()}
    if not names:
        return paths
    pattern = re.compile(r"-k\d+-(" + "|".join(map(re.escape, sorted(names))) + r")(-[a-z0-9-]+)?\.json$")
    return [path for path in paths if not pattern.search(path.name)]


def prefer_tuned_gbdts(frame):
    """Put each tuned GBDT cell in the place of its default cell.

    ``xgb-tuned``, ``light-tuned`` and ``cat-tuned`` use the few-shot settings in
    ``tabgym/benchmark/gbdt_fewshot_params.json``, chosen per task type. They
    exist on the plain suites only. In each (benchmark, shot, GBDT, task type)
    cell that has a tuned result, this removes the rows of the default model and
    gives the tuned rows the default name. A cell with no tuned result keeps the
    default rows: the arms, the realized-support benchmarks, and regression
    where only classification was tuned.
    """

    import numpy as np

    tuned = frame["model"].isin([f"{model}-tuned" for model in GBDTS])
    if not tuned.any():
        return frame
    base = frame.loc[tuned, "model"].str.removesuffix("-tuned")
    cells = set(zip(frame.loc[tuned, "benchmark"], frame.loc[tuned, "shot"], base, frame.loc[tuned, "task_type"]))
    # Only the rows of a default GBDT can be replaced; a test of each of the
    # 21 million rows takes seconds.
    candidates = np.flatnonzero(frame["model"].isin(GBDTS).to_numpy())
    replaced = np.zeros(len(frame), dtype=bool)
    replaced[candidates] = [cell in cells for cell in zip(frame["benchmark"].iloc[candidates],
                                                         frame["shot"].iloc[candidates],
                                                         frame["model"].iloc[candidates],
                                                         frame["task_type"].iloc[candidates])]
    frame = frame[~replaced]
    model = frame["model"].copy()
    model.loc[base.index] = base
    frame = frame.copy(deep=False)
    frame["model"] = model
    return frame


#: (model, suite, task type) cells whose 16k-budget rows stand in for the
#: missing 64k-budget cells. Gemini has no BeyondArena classification cells at
#: the 64k budget (no API credit for them); its 16k cells count as 64k, as the
#: user decided on 2026-10-19. Its STRABLE and MulTaBench 64k cells are real.
BUDGET64K_STAND_INS = (("gemini-3.8-flash-elicited", "beyondarena", "classification"),)


def budget64k_stand_ins(frame):
    """Copy the 16k rows of each ``BUDGET64K_STAND_INS`` cell to ``<suite>-budget64k``.

    The copy happens only at a shot where the model has no 64k rows of that
    task type, so a real 64k cell always wins. The copies have the source
    ``budget64k-stand-in``.
    """

    import pandas as pd

    copies = budget64k_stand_in_rows(frame)
    return pd.concat([frame, *copies], ignore_index=True) if copies else frame


def budget64k_stand_in_rows(frame) -> list:
    """The frames of the rows that ``budget64k_stand_ins`` adds."""

    copies = []
    for model, suite, task_type in BUDGET64K_STAND_INS:
        own = frame["model"].eq(model) & frame["task_type"].eq(task_type)
        arm = f"{suite}-budget64k"
        present = set(frame.loc[own & frame["benchmark"].eq(arm), "shot"])
        rows = frame[own & frame["benchmark"].eq(suite) & ~frame["shot"].isin(present)]
        if not rows.empty:
            copies.append(rows.assign(benchmark=arm, source="budget64k-stand-in"))
    return copies


def classification_baseline_file(root: Path, suite: str, k: int, model: str) -> Path:
    """The baseline cell file a classification figure reads: the tuned cell of a GBDT when it exists."""

    tuned = root / "episode-baselines" / f"{suite}-k{k}-{model}-tuned.json"
    if model in GBDTS and tuned.exists():
        return tuned
    return root / "episode-baselines" / f"{suite}-k{k}-{model}.json"


def load_results(root: Path, *, include_too_wide: bool = False, transform_proxy: bool = False,
                 shots_cover_classes: bool = True):
    """Load only production benchmark contracts.

    In particular, LLMTabBench is sourced from the pinned published protocol.
    Historical ``episode-*/llmtabbench-*`` files are deliberately undiscovered:
    they contain a modified 29-table TabGym episode conversion and are neither
    coverage evidence nor leaderboard input.

    Datasets too wide for a 4-shot prompt under the 16k budget are dropped
    unless ``include_too_wide`` is set (``tabgym.leaderboard.wide_tables``), except
    at the shots where the 64k render gives them the full k: there the 64k LLM
    cells stay and the fitted baselines move to ``<suite>-wide-full-k``.
    The tuned GBDTs take the place of the default GBDTs (``prefer_tuned_gbdts``).
    The fitted baselines come from their shared-support cells where they have
    them (``_shared_baselines``).
    The binned MulTaBench rows get a pooled twin under ``multabench-cls-binned``
    (``pool_multabench_binned``). The 16k cells in ``BUDGET64K_STAND_INS`` also
    count as 64k cells (``budget64k_stand_ins``). The normalized RMSE of a
    regression table is its RMSE over one scale per task
    (``tabgym.benchmark.table_scales``), not the per-row value the cells store.
    With ``transform_proxy``, each STRABLE table reports its RMSE under the
    transform proxy (``tabgym.benchmark.transform_proxy``) in place of the RMSE
    as scored.
    A classification task has rows only at the shots that are not below its
    number of classes (``tabgym.leaderboard.class_count_rule``), unless
    ``shots_cover_classes`` is off.
    """
    sources = _result_files(root)
    cached = _read_load_results_cache(_load_results_cache_path(sum(sources, []), include_too_wide, transform_proxy))
    if cached is None:
        cached = _finish_results(_read_result_files(*sources), sum(sources, []), include_too_wide, transform_proxy)
    return _shared_baselines(cached, include_too_wide, shots_cover_classes)


def _shared_baselines(frame, include_too_wide: bool, shots_cover_classes: bool = True):
    """The fitted baselines from their shared-support cells.

    With ``shots_cover_classes``, the frame then loses each classification row
    at a shot below the class count of its task.

    ``tools.export_clean_explorer.with_shared_baselines`` replaces a baseline's
    rows for each (benchmark, task type, k) where it has shared-support rows.
    The shared rows leave out the too-wide datasets, so a frame with
    ``include_too_wide`` keeps its rows.
    """

    if not include_too_wide:
        from tools.export_clean_explorer import with_shared_baselines

        frame = with_shared_baselines(frame)
    if shots_cover_classes:
        from tabgym.leaderboard.class_count_rule import drop_fewer_shots_than_classes

        frame, _ = drop_fewer_shots_than_classes(frame)
    return frame


def load_results_pair(root: Path, *, include_too_wide: bool = False, shots_cover_classes: bool = True):
    """``(load_results(root), load_results(root, transform_proxy=True))``.

    The two frames come from the same files. The function reads the files
    one time and then makes the two frames in two processes.
    """

    sources = _result_files(root)
    paths = sum(sources, [])
    caches = [_load_results_cache_path(paths, include_too_wide, proxy) for proxy in (False, True)]
    frames = [_read_load_results_cache(cache) for cache in caches]
    if all(frame is not None for frame in frames):
        return tuple(_shared_baselines(frame, include_too_wide, shots_cover_classes) for frame in frames)
    combined = _read_result_files(*sources, parallel=hasattr(os, "fork"))
    child = None
    if frames[1] is None and frames[0] is None and caches[1] is not None and hasattr(os, "fork"):
        # The child sees the combined frame through the fork and leaves its frame in the cache.
        child = os.fork()
        if child == 0:
            status = 1
            try:
                _finish_results(combined, paths, include_too_wide, True)
                status = 0
            finally:
                os._exit(status)
    if frames[0] is None:
        frames[0] = _finish_results(combined, paths, include_too_wide, False)
    if child is not None:
        os.waitpid(child, 0)
        frames[1] = _read_load_results_cache(caches[1])
    if frames[1] is None:
        frames[1] = _finish_results(combined, paths, include_too_wide, True)
    return tuple(_shared_baselines(frame, include_too_wide, shots_cover_classes) for frame in frames)


def _result_files(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """The episode files, the LLMTabBench baseline files and the aggregation files of a load."""

    episodes = []
    for episode_root in episode_roots(root):
        for suite in ("beyondarena", "strable", "multabench"):
            episodes += list((episode_root / "episode-baselines").glob(f"{suite}-*.json"))
            episodes += list((episode_root / "episode-llm").glob(f"{suite}-*.json"))
    episodes = one_file_per_cell(list(dict.fromkeys(path.absolute() for path in episodes)))
    episodes = drop_excluded_models(episodes)
    llmtabbench = sorted((root / "llmtabbench-baselines").glob("*.json"))
    aggregations = sorted((root / "aggregations").rglob("aggregation*.json"))
    return episodes, llmtabbench, aggregations


def drop_double_episode_rows(frame):
    """``frame`` without the rows that an episode cell has two times.

    ``episode_aggregate`` writes ``episode-llm/<stem>.aggregation/`` for the result file
    ``<stem>.json``, and a sync copies it into ``results/aggregations``. The load then has the
    cell from the episode file and from its aggregation. The aggregation has more metrics than
    the file (PR AUC, option mass, truncation rate and others), so only its rows that the file
    also gives go: the same model, benchmark, k, table, fold, seed and metric. A full-context
    cell (a ``budget256k`` render) has no benchmark label from its file, so it keeps every row
    of its aggregation.
    """

    import pandas as pd

    if not len(frame):
        return frame
    source = frame["source"].astype(str)
    files = frame[source.eq("episode-baseline").to_numpy()]
    copies = source.eq("tabgym").to_numpy() & frame["model"].isin(files["model"].unique()).to_numpy()
    if not copies.any():
        return frame
    key = ["model", "benchmark", "shot", "dataset", "fold", "seed", "metric"]
    as_key = lambda rows: pd.MultiIndex.from_frame(rows[key].astype(str))
    files = files[files["model"].isin(frame.loc[copies, "model"].unique())]
    double = as_key(frame.loc[copies]).isin(as_key(files))
    keep = ~copies
    keep[copies] = ~double
    return frame[keep].reset_index(drop=True)


def _read_load_results_cache(cache: Path | None):
    """The cached frame, or None.

    A refresh runs some forty figure scripts over the same results. The frame
    is cached under a key naming every input file (path, size, mtime) and the
    code that reads them, so a changed result or loader is always reloaded.
    """

    if cache is None or not cache.exists():
        return None
    import pandas as pd

    try:
        return pd.read_pickle(cache)
    except Exception:
        return None


def _read_result_files(episodes, llmtabbench, aggregations, parallel: bool = False):
    """The rows of every result file, before the rules of ``load_results``.

    With ``parallel``, a forked child reads the episode files while this
    process reads the aggregation files.
    """

    if not parallel:
        return drop_double_episode_rows(combine(
            load_episode_baselines(episodes),
            load_llmtabbench_baselines(llmtabbench),
            load_tabgym_aggregations(aggregations),
        ))
    import multiprocessing

    pool = multiprocessing.get_context("fork").Pool(1)
    pending = pool.apply_async(load_episode_baselines, (episodes,))
    pool.close()
    rest = (load_llmtabbench_baselines(llmtabbench), load_tabgym_aggregations(aggregations))
    try:
        baselines = pending.get()
    except Exception:
        baselines = load_episode_baselines(episodes)
    pool.join()
    return drop_double_episode_rows(combine(baselines, *rest))


def _finish_results(frame, paths, include_too_wide: bool, transform_proxy: bool):
    """``frame`` under the rules of ``load_results``, also written to the cache."""

    cache = _load_results_cache_path(paths, include_too_wide, transform_proxy)
    from tabgym.benchmark.table_scales import rescale_normalized_rmse

    if transform_proxy:
        from tabgym.benchmark.transform_proxy import apply_proxy

        frame = apply_proxy(frame)
    frame = rescale_normalized_rmse(frame)
    frame = prefer_tuned_gbdts(frame)
    if not include_too_wide:
        frame, _ = drop_too_wide(frame, fitted=FITTED_BASELINES)
    import pandas as pd

    from tabgym.leaderboard.aggregate_suites import pooled_multabench_rows

    # One join for the rows of both rules: each join copies the whole frame. The
    # pooled rows read only MulTaBench labels, which the stand-in rows do not have.
    added = [*budget64k_stand_in_rows(frame), *pooled_multabench_rows(frame)]
    if added:
        frame = pd.concat([frame, *added], ignore_index=True)
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_name(cache.name + f".tmp-{os.getpid()}")
            frame.to_pickle(temporary)
            os.replace(temporary, cache)
            _prune_load_results_cache(cache.parent)
        except OSError:
            pass
    return frame


#: The cache files that stay after a write. One file is about 800 MB, and each
#: change of a result makes a new key.
LOAD_RESULTS_CACHE_FILES = 6
#: A temporary file older than this belongs to a process that stopped.
_STALE_TEMPORARY_SECONDS = 3600.0


def _prune_load_results_cache(directory: Path) -> None:
    """Remove all but the newest cache files, and the temporary files of stopped processes."""

    def age_ordered(pattern: str) -> list[tuple[float, Path]]:
        found = []
        for path in directory.glob(pattern):
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue
        return sorted(found, reverse=True)

    import time

    stale = [path for mtime, path in age_ordered("*.pkl.tmp-*") if time.time() - mtime > _STALE_TEMPORARY_SECONDS]
    for path in [path for _, path in age_ordered("*.pkl")[LOAD_RESULTS_CACHE_FILES:]] + stale:
        try:
            path.unlink()
        except OSError:
            pass


#: The modules whose code decides what load_results returns.
_LOADER_SOURCES = ("tools/audit_final_matrix.py", "tabgym/leaderboard/explorer_data.py",
                   "tabgym/leaderboard/wide_tables.py", "tabgym/data/reference/too_wide_datasets.json", "tabgym/benchmark/episode_baselines.py",
                   "tabgym/benchmark/protocols.py", "tabgym/leaderboard/aggregate_suites.py",
                   "tabgym/benchmark/table_scales.py", "tabgym/data/reference/regression_table_scales.json",
                   "tabgym/benchmark/transform_proxy.py", "tabgym/data/reference/strable_target_ranges.json",
                   "tabgym/data/reference/STRABLE_target_transforms.json")


def _load_results_cache_path(paths, include_too_wide: bool, transform_proxy: bool = False) -> Path | None:
    """Where this exact load is cached, or None when caching is off (LOAD_RESULTS_CACHE=0)."""

    if os.environ.get("LOAD_RESULTS_CACHE", "1") == "0":
        return None
    digest = sha256()
    repo = Path(__file__).resolve().parents[1]
    for source in _LOADER_SOURCES:
        digest.update((repo / source).read_bytes())
    digest.update(str(include_too_wide).encode())
    if transform_proxy:
        digest.update(b"transform-proxy")
    for path in paths:
        try:
            stat = Path(path).stat()
        except OSError:
            continue
        digest.update(f"{Path(path).absolute()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    directory = Path(os.environ.get("LOAD_RESULTS_CACHE_DIR",
                                    Path.home() / ".cache" / "tabgym" / "load_results"))
    return directory / f"{digest.hexdigest()[:24]}.pkl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--coverage", default="configs/benchmark/benchmark_coverage.json")
    parser.add_argument(
        "--beyondarena-manifest",
        default="results/corpora/beyondarena-core/manifest.json",
    )
    parser.add_argument(
        "--submission",
        default="results/aggregations/qwen35-9b-selected-evaluations/submission.json",
    )
    parser.add_argument(
        "--handoff",
        default="results/aggregations/qwen35-9b-selected-evaluations/sft-handoff.json",
    )
    parser.add_argument("--json-out")
    args = parser.parse_args()

    submission_path = Path(args.submission)
    if not submission_path.is_file():
        raise SystemExit(f"missing selected-scale submission contract: {submission_path}")
    handoff_path = Path(args.handoff)
    if not handoff_path.is_file():
        raise SystemExit(f"missing verified SFT-to-GRPO handoff: {handoff_path}")
    coverage_path = Path(args.coverage)
    beyondarena_manifest_path = Path(args.beyondarena_manifest)
    submission = json.loads(submission_path.read_text())
    handoff = json.loads(handoff_path.read_text())
    validate_sft_handoff(
        submission, handoff,
        submission_sha256=_contract(submission_path)["sha256"],
    )
    coverage = json.loads(coverage_path.read_text())
    beyondarena_ids = beyondarena_required_table_ids(
        json.loads(beyondarena_manifest_path.read_text()), coverage,
    )
    audit = audit_frame(
        load_results(Path(args.results), include_too_wide=True, shots_cover_classes=False),
        scale_labels=selected_labels(submission), coverage=coverage,
        beyondarena_table_ids=beyondarena_ids,
    )
    incomplete = audit[~audit["complete"]]
    payload = {
        "format_version": "pre-grpo-comparison-audit-v3",
        "contracts": {
            "coverage": _contract(coverage_path),
            "submission": _contract(submission_path),
            "sft_handoff": _contract(handoff_path),
            "beyondarena_manifest": _contract(beyondarena_manifest_path),
        },
        "required_cells": int(len(audit)),
        "complete_cells": int(audit["complete"].sum()),
        "incomplete_cells": incomplete.to_dict("records"),
        "cells": audit.to_dict("records"),
        "ready_for_grpo": incomplete.empty,
    }
    if args.json_out:
        write_json_atomic(args.json_out, payload)
    print(
        f"complete {payload['complete_cells']}/{payload['required_cells']} cells; "
        f"ready_for_grpo={payload['ready_for_grpo']}"
    )
    if not incomplete.empty:
        print(incomplete.to_string(index=False))
    return 0 if incomplete.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
