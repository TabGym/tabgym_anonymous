"""Export the data of the clean-data model explorer page.

The page is the model explorer (``tools/model_explorer.template.html``) for the
runs that train on the final corpora without evaluation copies. Each player
reads the same shared-support episodes of the full-context evaluation set:

- An LLM point is a cell of a render ``<suite>-shared<S>-real-target[-v2]-budget262k``
  (``tools/full_context_eval_configs.py``): the prompt budget is 262,000
  tokens and the task line names the real target. A cell on the numbered-row
  twin of a render (``-rows-v4``) or on its CSV twin (``-csv-v1``) is the cell of a
  model that trained on that template.
- A baseline point is the cell of the fitted baseline on the same source
  episodes (``SHARED_BASELINES``). A baseline reads only the source episodes,
  and the 262k renders have the source episodes of the shared 64k renders, so
  the baseline cells of those renders are the cells of this set.

- A k=0 point is a zero-shot cell: the query rows of the k=4 real-target render with no labeled
  rows. Such a prompt has no support draws. A clean-data run has the label
  ``<suite>-zero-shot-real-target-budget262k``. An untrained model has its cell of the zero-shot
  arm (``<suite>-real-target-budget64k`` at k=0), which is the same prompt. Only LLMs have a
  k=0 cell, so k=0 shows only on the absolute Elo.

``DRAWS`` gives the number of support draws at each k. A cell with another
number of draws does not enter. No plain cell (one support draw for each query
row) enters, for an LLM or for a baseline.

The fits are the fits of ``tools/export_model_explorer.py``: one joint Elo fit
for each benchmark and k, the absolute Elo, the memorized-dataset boards and
the regression boards. The export has no real-target promotion, no 64k
comparison players, no STRABLE v1 cells and no untruncated boards, because
each cell here is a full-context cell on the real-target render. The Effects,
Breakdown, Bagging, Blend and Compute views get rows when clean-data runs have
such cells.

Usage: python tools/export_clean_explorer.py [--output DIR] [--html PATH] [--bootstrap N] [--jobs N]
"""

from __future__ import annotations

import argparse
import base64
import datetime
import functools
import gzip
import json
import os
import re
from pathlib import Path

import pandas as pd

from tools import explorer_store
from tools import export_model_explorer as explorer
from tools.audit_final_matrix import load_results, prefer_tuned_gbdts
from tools.export_model_explorer import (
    ABSOLUTE_SHOTS, AGGREGATE, IMAGE, REGRESSION_BENCHMARKS, SPLIT_BENCHMARKS, SPLITS, TaskPool, board_rows,
    classification_subsets, family_subsets, fit_rows, memorized_datasets, memory_family, merge_regression,
    pool_present_suites, regression_boards, splits_of, task_cost, text_subsets, tick, with_binned_multabench,
)

#: The prompt budget of the evaluation set. The fits name an LLM player ``<model> @ budget262k``.
ARM = "budget262k"
#: Support draws at each k. Classification: the reported counts of the
#: full-context set. Regression: the counts of the baseline cells.
DRAWS = {
    "classification": {4: 8, 8: 8, 16: 8, 32: 8, 64: 4, 128: 4, 256: 2},
    "regression": {4: 8, 8: 8, 16: 8, 32: 8, 64: 8, 128: 8, 256: 2},
}
_SUITES = r"(?P<suite>beyondarena|strable|multabench|multabench-binned|multabench-cls-binned)"
#: Benchmark label of an LLM cell of the evaluation set. ``-bins100-expected``
#: is the bins100 readout. It comes after ``-shared<S>`` in a finetuned cell and
#: before it in an ``episode-llm`` file.
LLM_LABEL = re.compile(
    rf"^{_SUITES}(?:-bins100-expected)?-shared(?P<draws>\d+)(?:-rows-v4|-csv-v1)?(?:-bins100-expected)?(?:-rows-v4)?-real-target(?:-v2)?-budget262k(?:-rows-v4)?$")
#: Label of the zero-shot cell of a clean-data run, and of the zero-shot cell of an untrained model.
ZERO_SHOT_LABEL = re.compile(rf"^{_SUITES}-zero-shot(?:-rows-v4|-csv-v1)?-real-target-budget262k$")
UNTRAINED_ZERO_SHOT_LABEL = re.compile(rf"^{_SUITES}-real-target-budget64k$")
#: The fitted baselines on the shared-support episodes, one file per cell.
SHARED_BASELINES = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts")) \
    / "episode-baselines-fullctx"
_ROOT = r"(?P<suite>beyondarena|strable|multabench)-(?P<corpus>core|full)-shared(?P<draws>\d+)-real-target(?:-v2)?"
#: File names of the baseline cells: the cells of the shared 64k renders, the
#: classification cells of k=256 and the parts of the regression cells of k=256.
BASELINE_FILES = (
    re.compile(rf"^{_ROOT}-budget64k-k(?P<k>\d+)-(?P<task>cls|5digit-qwen35-reg)-(?P<model>.+)\.json$"),
    re.compile(rf"^{_ROOT}-budget256k-(?P<task>cls)-k(?P<k>256)-(?P<model>.+)\.json$"),
    re.compile(rf"^{_ROOT}-budget256k-k(?P<k>256)-(?P<task>reg)-bins100-p\d+-reg-(?P<model>.+)\.json$"),
)
BENCHMARKS = tuple(benchmark for benchmark in explorer.BENCHMARKS if benchmark != IMAGE)
TITLE = "TabGym Model Explorer: clean-data runs"


def reported_draws(task_type, shot, draws):
    """True for each row whose cell has the number of support draws of ``DRAWS``."""

    tasks = pd.Series(task_type).fillna("classification").astype(str)
    shots = pd.to_numeric(pd.Series(shot), errors="coerce")
    wanted = [DRAWS.get(task, {}).get(int(k)) if pd.notna(k) else None for task, k in zip(tasks, shots)]
    return pd.Series([w is not None and int(d) == w for w, d in zip(wanted, draws)])


def llm_rows(frame):
    """The rows of the LLM cells of the evaluation set, under the label ``<suite>-budget262k``."""

    parts = frame["benchmark"].astype(str).str.extract(LLM_LABEL)
    rows = frame[parts["suite"].notna().to_numpy()].copy()
    parts = parts[parts["suite"].notna()]
    keep = reported_draws(rows["task_type"].to_numpy(), rows["shot"].to_numpy(), parts["draws"].astype(int).to_numpy())
    rows["benchmark"] = (parts["suite"] + f"-{ARM}").to_numpy()
    tick(f"LLM cells: {int(keep.sum())} rows of {rows.loc[keep.to_numpy(), 'model'].nunique()} models, "
         f"{int((~keep).sum())} rows with another number of draws left out")
    return pd.concat([rows[keep.to_numpy()], zero_shot_rows(frame)], ignore_index=True)


def zero_shot_rows(frame):
    """The rows of the k=0 cells, under the label ``<suite>-budget262k``."""

    frame = frame[frame["shot"].eq(0).to_numpy()]
    labels = frame["benchmark"].astype(str)
    run = labels.str.extract(ZERO_SHOT_LABEL)["suite"]
    untrained = frame["model"].astype(str).map(explorer.kind_of).eq("untrained")
    base = labels.str.extract(UNTRAINED_ZERO_SHOT_LABEL)["suite"].where(untrained)
    suite = run.fillna(base)
    rows = frame[suite.notna().to_numpy()].copy()
    rows["benchmark"] = (suite[suite.notna()] + f"-{ARM}").to_numpy()
    tick(f"zero-shot cells: {len(rows)} rows of {rows['model'].nunique()} models")
    return rows


def baseline_rows():
    """The rows of the baseline cells on the shared-support episodes, under the suite label.

    The rows are read once per process (``_baseline_rows``); each call gets a copy.
    """

    return _baseline_rows().copy()


@functools.cache
def _baseline_rows():

    from tabgym.leaderboard.aggregate_suites import pool_multabench_binned
    from tabgym.leaderboard.explorer_data import (
        combine, load_episode_baselines, load_tabgym_aggregations, load_llmtabbench_baselines, resolve_full_multabench,
    )
    from tabgym.leaderboard.wide_tables import too_wide_datasets

    groups: dict[str, list[Path]] = {}
    skipped = 0
    for path in sorted(SHARED_BASELINES.glob("*.json")):
        if path.stem.endswith("-realized"):
            continue
        match = next((m for pattern in BASELINE_FILES if (m := pattern.match(path.name)) is not None), None)
        if match is None:
            continue
        task = "classification" if match["task"] == "cls" else "regression"
        if DRAWS[task].get(int(match["k"])) != int(match["draws"]):
            skipped += 1
            continue
        groups.setdefault("multabench-full" if match["corpus"] == "full" else match["suite"], []).append(path)
    frames = []
    for label, paths in groups.items():
        rows = combine(load_episode_baselines(paths), load_llmtabbench_baselines([]), load_tabgym_aggregations([]))
        rows["benchmark"] = [resolve_full_multabench(label, table) for table in rows["dataset"]]
        frames.append(rows)
    if not frames:
        raise SystemExit(f"no baseline cell in {SHARED_BASELINES}")
    from tabgym.benchmark.table_scales import rescale_normalized_rmse

    # RMSE over the table scale, as in the LLM rows of load_results.
    rows = pool_multabench_binned(prefer_tuned_gbdts(fit_rows(rescale_normalized_rmse(pd.concat(frames, ignore_index=True)))))
    # The reported fits leave out the too-wide datasets; load_results does the same for the LLM rows.
    rows = rows[[str(group) not in too_wide_datasets(str(label))
                 for group, label in zip(rows["dataset_group"], rows["benchmark"])]]
    tick(f"baseline cells: {sum(map(len, groups.values()))} files, {len(rows)} rows, "
         f"{skipped} files with another number of draws left out")
    return rows


def with_shared_baselines(frame):
    """``frame`` with each fitted baseline's rows taken from its shared-support cells.

    The paper fits read every fitted baseline from
    the shared-support cells (``baseline_rows``), and the LLM rows keep their
    cells. A shared cell and a plain cell measure the same quantity per table
    (cross-set ROC AUC, per-row log loss and RMSE), so both kinds of row enter
    one fit. A baseline's rows leave the frame only for each (benchmark label,
    task type, k) where it has shared rows; its other rows (the arms, the
    realized-support benchmarks, a k with no shared cell) stay.
    """

    shared = baseline_rows()

    def keys(rows):
        return zip(rows["model"].astype(str), rows["benchmark"].astype(str), rows["task_type"].astype(str),
                   pd.to_numeric(rows["shot"], errors="coerce"))

    # Per (model, benchmark, task type, k): a baseline keeps its other rows where it has no shared cell.
    covered = set(keys(shared))
    keep = [key not in covered for key in keys(frame)]
    tick(f"shared baselines: {len(frame) - sum(keep)} plain baseline rows replaced by {len(shared)} shared rows")
    return pd.concat([frame[keep], shared], ignore_index=True)


def clean_frame(results: Path):
    """Every row that the fits read: the LLM cells and the baseline cells of the evaluation set."""

    return pd.concat([llm_rows(fit_rows(load_results(results))), baseline_rows()], ignore_index=True)


def export(results: Path, bootstrap: int, jobs: int = 1) -> dict:
    """The data of the page, in the layout of ``export_model_explorer.export``."""

    explorer.ARM = ARM
    everything = clean_frame(results)
    _, subsets = classification_subsets(everything)
    regression = text_subsets(everything[everything["task_type"].eq("regression")])
    sources, regression_sources = {}, {}
    for split in SPLITS:
        pooled = pool_present_suites(with_binned_multabench(subsets[split]))
        for benchmark in BENCHMARKS:
            if split in splits_of(benchmark):
                sources[(benchmark, split)] = board_rows(pooled if benchmark == AGGREGATE else subsets[split], benchmark)
        pooled = pool_present_suites(regression[split])
        for benchmark in REGRESSION_BENCHMARKS:
            if split in splits_of(benchmark):
                regression_sources[(benchmark, split)] = board_rows(
                    pooled if benchmark == AGGREGATE else regression[split], benchmark)
    memorized = memorized_datasets()
    family_sets, set_of = family_subsets(memorized)
    explorer._SHARED.update(bootstrap=bootstrap, sources=sources, regression_sources=regression_sources,
                            memorized=memorized, subsets=family_sets)
    tick("frames of the boards")
    boards = [(benchmark, split) for benchmark in BENCHMARKS for split in splits_of(benchmark)]
    tasks = []
    for board in boards:
        tasks += [(kind, *board) for kind in ("main", "refs", "clean", "unknown")]
        if board[1] == "all":
            tasks.append(("subsets", *board))
    for board in regression_boards():
        tasks += [(kind, *board) for kind in ("regression", "clean-regression", "unknown-regression")]
        if board[1] == "all":
            tasks.append(("subsets-regression", *board))
    with TaskPool(jobs) as pool:
        futures = {task: pool.submit(task) for task in sorted(tasks, key=task_cost, reverse=True)}
        done = {task: future.result() for task, future in futures.items()}
    explorer._SHARED.clear()

    models: dict[str, dict] = {}
    elo, elo_abs, auc = [], [], []
    for board in boards:
        main_elo, main_abs, main_auc, _, main_models = done[("main", *board)]
        ref_elo, ref_abs, ref_auc, ref_models = done[("refs", *board)]
        elo, elo_abs, auc = elo + main_elo + ref_elo, elo_abs + main_abs + ref_abs, auc + ref_auc + main_auc
        for found in (ref_models, main_models):
            for model, entry in found.items():
                models.setdefault(model, entry)
    reg_elo, reg_abs, reg_metric, _, _ = merge_regression(
        {board: done[("regression", *board)] for board in regression_boards()},
        {(benchmark, reference): [] for benchmark in REGRESSION_BENCHMARKS for reference in ("64k", "16k")}, models)
    elo, elo_abs, auc = elo + reg_elo, elo_abs + reg_abs, auc + reg_metric
    out = {"clean": ([], []), "unknown": ([], [])}
    for kind, (block_elo, block_abs) in out.items():
        for task in [(kind, *board) for board in boards] + [(f"{kind}-regression", *board) for board in regression_boards()]:
            more_elo, more_abs = done[task]
            block_elo += more_elo
            block_abs += more_abs
    # Set 0 (all families) is the "unknown" board; the other sets have point estimates only.
    subset_elo, subset_abs = [], []
    for index in range(1, len(family_sets)):
        blocks = [done[("subsets", benchmark, "all")][index - 1] for benchmark in BENCHMARKS]
        blocks += [done[("subsets-regression", benchmark, "all")][index - 1] for benchmark in REGRESSION_BENCHMARKS]
        for block_elo, block_abs in blocks:
            subset_elo += [[index, *row[:5], row[7]] for row in block_elo]
            subset_abs += [[index, *row[:5], row[7]] for row in block_abs]
    for model, entry in models.items():
        if (family := memory_family(model)) is not None:
            entry["memFamily"] = family
    seen = {row[2] for row in elo} | {row[2] for row in elo_abs} | {row[1] for row in auc}
    tick("merged")
    return {"variant": "clean", "title": TITLE, "shots": list(ABSOLUTE_SHOTS),
            "benchmarks": {"classification": list(BENCHMARKS), "regression": list(REGRESSION_BENCHMARKS)},
            "splits": {task: {b: list(SPLITS) for b in SPLIT_BENCHMARKS} for task in ("classification", "regression")},
            "r2Floor": explorer.R2_FLOOR,
            "models": [models[m] for m in sorted(models) if m in seen],
            "elo": elo, "eloAbs": elo_abs, "auc": auc,
            "eloClean": out["clean"][0], "eloAbsClean": out["clean"][1],
            "eloUnknown": out["unknown"][0], "eloAbsUnknown": out["unknown"][1],
            "memSets": [{"families": families, "datasets": ids} for families, ids in family_sets],
            "memSetOf": set_of, "eloSubset": subset_elo, "eloAbsSubset": subset_abs,
            "memorized": memorized, "bootstrap": bootstrap, "effects": [], "arms": [], "ensembleWeights": [],
            "compute": [], "blendElo": [], "blendAbs": [], "blendPartners": [], "bagAbs": [], "bagPairs": [],
            "exported": datetime.date.today().isoformat()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/model-explorer-clean"),
                        help="the export directory, one file per model (tools/explorer_store.py)")
    parser.add_argument("--html", type=Path, default=None, help="also write the explorer page and data.gz.txt here")
    parser.add_argument("--bootstrap", type=int, default=0, help="replicates for 95%% Elo intervals")
    parser.add_argument("--jobs", type=int, default=explorer.default_jobs(), help="fits that run at once")
    args = parser.parse_args()
    data = export(args.results, args.bootstrap, jobs=args.jobs)
    explorer_store.write(data, args.output)
    if args.html is not None:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text((Path(__file__).parent / "model_explorer.template.html").read_text())
        payload = json.dumps(explorer.compact(data), separators=(",", ":")).encode()
        (args.html.parent / "data.gz.txt").write_bytes(base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)))
    print(f"{len(data['models'])} models, {len(data['elo'])} Elo rows, {len(data['auc'])} AUC rows -> {args.output}")


if __name__ == "__main__":
    main()
