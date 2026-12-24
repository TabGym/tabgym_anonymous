"""Draw a leaderboard of one Elo per model over every task type and every k.

One Bradley-Terry fit rates each model on the classification and regression
tables of BeyondArena, STRABLE and MulTaBench at every k of ``SHOTS``. A game
is one (table, k) on the protocol metric of the table. The rows are those of
the paper's fits (``tabgym_paper/tables/results-elo-src/fit.py`` and
``fit_regression.py``): the real-target 64k arm with the full-context cells of
the 27B, the fitted baselines from their shared-support cells, the memorized
datasets and TabFM left out. Every model with cells is a player; the figure
draws the models of ``DRAWN`` and the strongest GBDT.

``ENTRIES`` names the rows. With both task types, a row is one player: TG-Qwen-27B
is the 27B k-mix-to-256 on the classification tables and the 27B bins100 run
(latest checkpoint, expected-bin readout) on the regression tables.
``tools/export_elo_leaderboard.py`` writes the page of every row.

The script draws two figures from the boards with both task types: one panel over
all tables, and three panels side by side (semantic, numeric and all tables). It
writes every board to ``elo-leaderboard-aggregate.csv`` next to the figures, and
``--redraw`` draws from that file without a new fit. Each board also has the mean
normalized score of each row (``normalized_scores``), which the page shows in place of
the Elo on request; ``--scores`` writes those columns and keeps the Elo of the last fits.

``--readme DIR`` writes the two boards of the release README into ``DIR`` and no
other file. ``leaderboard.png`` is the board over all tables up to k=256 from the
CSV, with only the models that have cells at k=256. ``leaderboard-k32.png`` is a
new fit over the k of ``LOW_SHOTS``, the range of the earlier tabular LLMs, with
every model of ``DRAWN``.

Usage: .venv/bin/python -m figures.plot_elo_leaderboard [--bootstrap N] [--redraw] [--theme dark|light]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from figures.figure_paths import output_path

NAME = "elo-leaderboard-aggregate.png"
SPLIT_NAME = "elo-leaderboard-aggregate-table-kinds.png"
SHOTS = (4, 8, 16, 32, 64, 128, 256)
#: The k of the README board up to k=32: no tabular LLM before this work has cells above it.
LOW_SHOTS = (4, 8, 16, 32)
CLASSIFICATION_ARM = "real-target-budget64k"
REGRESSION_ARMS = ("budget64k", "bins100-expected-real-target-budget64k")
_RT = f" @ {CLASSIFICATION_ARM}"
_BINS = f" @ {REGRESSION_ARMS[1]}"
_PLAIN = f" @ {REGRESSION_ARMS[0]}"
#: Regression runs that go on: each cell reads its latest checkpoint (``-step<N>``) with a result,
#: as the player ``<run>-latest``.
LATEST = (
    "qwen35-27b-chat-regression-tail100-kmix128-nested-wsds-bins100-c4be28e3",
    "qwen35-4b-chat-regression-tail100-kmix128-nested-wsds-bins100-4bf4d283",
    "qwen35-2b-chat-regression-tail100-kmix128-nested-wsds-bins100-473d0765",
    "llama31-8b-instruct-chat-regression-tail100-kmix128-nested-wsds-bins100-53d2aa9b",
    "llama32-3b-instruct-chat-regression-tail100-kmix128-nested-wsds-bins100-2cfa5b70",
    "olmo3-7b-instruct-chat-regression-tail100-kmix128-nested-wsds-bins100-3ac30447",
)
#: Models rated only through their real-target cells.
ARM_ONLY = {"tabsieve-8b-native", "tabxllm-8b-native"}
#: Jev has no MulTaBench cells and enters with the tables of the other two suites.
#: TabXLLM-8B has no BeyondArena classification cell at k=32. There it enters with the classification
#: tables of STRABLE and MulTaBench.
PARTIAL = {"jev-1.13-native", "tabxllm-8b-native"}
#: The models of ``PARTIAL`` with a regression row.
PARTIAL_REGRESSION = {"tabxllm-8b-native"}
#: The fitted baselines with the TILE or CASE text features. Their cells cover only the semantic tables.
#: A numeric table has no text column, so there each one plays with the cells of its e5 model
#: (``_with_numeric_stand_ins``).
TEXT_INTERFACE = tuple(f"{m}-{k}" for m in ("causilo", "tabpfnv3p5", "icl", "kumo", "cat-tuned", "xgb-tuned",
                                            "light-tuned")
                       for k in ("tile", "case"))
GBDTS = ("cat", "xgb", "light")


def _llm(entry, name, group, classification, regression):
    return (entry, name, group, classification + _RT if classification else None,
            regression + _BINS if regression else None, "")


def _base(family, size, name):
    regression = size in ("2b", "4b", "9b", "27b") and family == "qwen3.5" or name in (
        "Base-Llama-1B", "Base-Llama-3B", "Base-Llama-8B", "Base-OLMo-7B")
    player = f"{family}-{size}-chat-untrained"
    return _llm(name.lower(), name, "Base LLM", player, player if regression else None)


def _baselines():
    rows = []
    for player, name, group in (
            ("kumo", "Kumo-Tabular", "Tabular foundation model"), ("causilo", "Causilo 1.5", "Tabular foundation model"),
            ("tabpfnv3p5", "TabPFN-3.5", "Tabular foundation model"), ("tabpfnv3", "TabPFN-3", "Tabular foundation model"),
            ("tabpfnv2p5", "TabPFN-2.5", "Tabular foundation model"), ("icl", "TabICLv2", "Tabular foundation model"),
            ("ctx", "ConTextTab", "Tabular foundation model"), ("cat", "CatBoost", "Gradient-boosted trees"),
            ("xgb", "XGBoost", "Gradient-boosted trees"), ("light", "LightGBM", "Gradient-boosted trees"),
            ("realmlp", "RealMLP", "Neural network")):
        rows.append((player, name, group, player, None if player == "icl" else player, "e5"))
        tuned = f"{player}-tuned" if player in GBDTS else player
        for kind in ("tile", "case"):
            if f"{tuned}-{kind}" in TEXT_INTERFACE:
                rows.append((f"{player}-{kind}", name, group, f"{tuned}-{kind}",
                             None if player == "icl" else f"{tuned}-{kind}", kind.upper()))
    return rows


#: The rows of the leaderboard: (id, name, group, classification player, regression player, text
#: embedding of a fitted baseline). A row with both players is one player of a fit over both task types.
ENTRIES = (
    _llm("tg-qwen-27b", "TG-Qwen-27B", "Tabular LLM (ours)",
         "qwen35-27b-kmix256-256000-tables-1-epoch-merged-30b10aef", LATEST[0] + "-latest"),
    _llm("tg-qwen-9b", "TG-Qwen-9B", "Tabular LLM (ours)", "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac",
         "qwen35-9b-chat-regression-tail100-kmix128-nested-wsds-bins100-45db9a68"),
    _llm("tg-qwen-4b", "TG-Qwen-4B", "Tabular LLM (ours)", "qwen35-4b-kmix128-nested-wsds-256000-tables-02433387",
         LATEST[1] + "-latest"),
    _llm("tg-qwen-2b", "TG-Qwen-2B", "Tabular LLM (ours)", "qwen35-2b-kmix128-nested-wsds-128000-tables-68d0f377",
         LATEST[2] + "-latest"),
    _llm("tg-llama-8b", "TG-Llama-8B", "Tabular LLM (ours)",
         "llama31-8b-instruct-kmix128-nested-wsds-256000-tables-860303e1", LATEST[3] + "-latest"),
    _llm("tg-llama-3b", "TG-Llama-3B", "Tabular LLM (ours)",
         "llama32-3b-instruct-kmix128-nested-wsds-256000-tables-203dd0ab", LATEST[4] + "-latest"),
    _llm("tg-llama-1b", "TG-Llama-1B", "Tabular LLM (ours)",
         "llama32-1b-instruct-kmix128-nested-wsds-256000-tables-4c06b12f",
         "llama32-1b-instruct-chat-regression-tail100-kmix128-nested-wsds-bins100-e72e9a9f"),
    _llm("tg-olmo-32b", "TG-OLMo-32B", "Tabular LLM (ours)",
         "olmo3.1-32b-instruct-kmix128-nested-wsds-256000-tables-a8f10d93", None),
    _llm("tg-olmo-7b", "TG-OLMo-7B", "Tabular LLM (ours)",
         "olmo3-7b-instruct-kmix128-nested-wsds-256000-tables-6c4be926", LATEST[5] + "-latest"),
    _llm("tg-gemma-12b", "TG-Gemma-12B", "Tabular LLM (ours)",
         "gemma4-12b-it-kmix128-nested-wsds-lr2e-5-beta2-0.95-128000-tables-342c4d4e", None),
    _base("qwen3.5", "27b", "Base-Qwen-27B"), _base("qwen3.5", "9b", "Base-Qwen-9B"),
    _base("qwen3.5", "4b", "Base-Qwen-4B"), _base("qwen3.5", "2b", "Base-Qwen-2B"),
    _base("llama3.1", "8b-instruct", "Base-Llama-8B"), _base("llama3.2", "3b-instruct", "Base-Llama-3B"),
    _base("llama3.2", "1b-instruct", "Base-Llama-1B"), _base("olmo3.1", "32b-instruct", "Base-OLMo-32B"),
    _base("olmo3", "7b-instruct", "Base-OLMo-7B"), _base("gemma4", "12b-it", "Base-Gemma-12B"),
    ("tabsieve-8b", "TabSieve-8B", "Other tabular LLM", "tabsieve-8b-native" + _RT, "tabsieve-8b-native" + _PLAIN, ""),
    ("tabxllm-8b", "TabXLLM-8B", "Other tabular LLM", "tabxllm-8b-native" + _RT, "tabxllm-8b-native" + _PLAIN, ""),
    ("tabula-8b", "TabuLa-8B", "Other tabular LLM", "tabula", None, ""),
    ("jeff-1.1-qwen-4b", "Jeff-1.1-Qwen-4B", "Typed decision model", "jeff-1.1-qwen-4b-aligned" + _RT, None, ""),
    ("jev-1.13", "Jev 1.13", "Typed decision model", "jev-1.13-native", None, ""),
    ("kumo-tlp", "Kumo-TLP", "Other tabular LLM", "kumo-tlp", None, ""),
    ("gemini-3.8-flash", "Gemini 3.8 Flash", "Frontier API model", "gemini-3.8-flash-elicited",
     "gemini-3.8-flash-elicited" + _PLAIN, ""),
    *_baselines(),
    ("tabpfnv3p5-full", "TabPFN-3.5, full train split", "Full-data reference", "tabpfnv3p5-full", "tabpfnv3p5-full", "e5"),
    ("causilo-full", "Causilo 1.5, full train split", "Full-data reference", "causilo-full", "causilo-full", "e5"),
)
OURS = "tg-qwen-27b"
#: What an entry covers, where that is less than the board: the page and the figures show it in the row.
#: TabuLa-8B has classification cells only, up to k=32. TabXLLM-8B has cells up to k=32, and its
#: BeyondArena classification cells stop at k=16. Kumo-TLP has classification cells only, and no cell for a task
#: with more than 8 classes.
NOTES = {"tabula-8b": "classification, k \u2264 32", "tabxllm-8b": "k \u2264 32, BeyondArena cls. \u2264 16",
         "kumo-tlp": "\u2264 8 classes"}
#: Entries with one task type that still get a row on a board of both task types.
ONE_TASK = {"tabula-8b", "kumo-tlp"}
#: The drawn models; the strongest of ``GBDTS`` joins them.
DRAWN = (OURS, "causilo", "kumo", "kumo-tlp", "tabpfnv3p5", "realmlp", "tabxllm-8b", "tabula-8b")
#: Model -> (name, kind tag, bar colour).
COLOURS = {"Tabular LLM (ours)": "tab:blue", "Tabular foundation model": "tab:orange",
           "Gradient-boosted trees": "tab:green", "Neural network": "tab:purple", "Other tabular LLM": "tab:pink",
           "Typed decision model": "tab:brown"}
ROWS = {entry: (name, f"LLM \u00b7 {NOTES[entry]}" if entry in NOTES else group, COLOURS.get(group, "tab:gray"))
        for entry, name, group, *_ in ENTRIES}
#: Theme -> (figure face, row face, separator, name colour, muted text, text on a bar).
THEMES = {
    "dark": ("#161616", "#1f1f1f", "#333333", "#f2f2f2", "#9a9a9a", "#ffffff"),
    "light": ("#ffffff", "#f6f6f6", "#dddddd", "#111111", "#666666", "#ffffff"),
}


def _without_known(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` without TabFM and without the datasets that a tested LLM family knows."""

    from tools.export_model_explorer import dataset_key, memorized_datasets

    frame = frame[~frame["model"].astype(str).eq("tabfm")]
    known = {key for keys in memorized_datasets().values() for key in keys}
    group = frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"]).astype(str)
    return frame[~group.map(dataset_key).isin(known).to_numpy()]


def _with_numeric_stand_ins(frame: pd.DataFrame, is_text) -> pd.DataFrame:
    """``frame`` with rows of each ``TEXT_INTERFACE`` player on the numeric tables.

    A numeric table has no text column, so a fitted baseline reads the same input with each text
    embedding. The rows are the rows of the e5 model of the player (for a GBDT, the model that
    ``prefer_tuned_gbdts`` left under the default name) with the name of the player.
    """

    model = frame["model"].astype(str)
    numeric = ~pd.Series(is_text, index=frame.index).astype(bool)
    if (numeric & model.isin(TEXT_INTERFACE)).any():
        raise ValueError("a TILE or CASE player has its own cells on a numeric table")
    parts = [frame]
    for player in TEXT_INTERFACE:
        source = player.rsplit("-", 1)[0].removesuffix("-tuned")
        parts.append(frame[numeric & model.eq(source)].assign(model=player))
    return pd.concat(parts, ignore_index=True)


def _pooled(frame: pd.DataFrame, text: bool | None, partial=()) -> pd.DataFrame:
    """``frame`` with the pooled rows of the semantic tables, the numeric tables or (``None``) all tables."""

    from tabgym.data.text_tables import is_text_table
    from tabgym.leaderboard.aggregate_suites import AGGREGATE_SUITES, pool_suites

    group = frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"])
    is_text = is_text_table(group)
    if text is not True:
        frame = _with_numeric_stand_ins(frame, is_text)
        is_text = is_text_table(frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"]))
    if text is None:
        return pool_suites(frame, partial_models=partial)
    frame = frame[is_text] if text else frame[~is_text]
    labels = set(frame["benchmark"].astype(str))
    suites = tuple(s for s in AGGREGATE_SUITES if any(l == s or l.startswith(f"{s}-") for l in labels))
    return pool_suites(frame, suites=suites, partial_models=partial)


def classification_rows(base: pd.DataFrame, text: bool | None = None) -> pd.DataFrame:
    """The pooled classification rows of the paper's classification fit."""

    import figures.plot_elo_vs_k as P
    from tools.export_model_explorer import fold_merged_models

    frame = _pooled(fold_merged_models(base), text, PARTIAL)
    frame, _ = P.drop_fully_masked(frame, P.AGGREGATE)
    frame, _ = P.drop_fully_masked(frame, f"{P.AGGREGATE}-{CLASSIFICATION_ARM}")
    frame, _ = P.fold_arm(frame, P.AGGREGATE, CLASSIFICATION_ARM)
    frame = frame[~frame["model"].astype(str).isin(ARM_ONLY)]
    return frame[frame["benchmark"].eq(P.AGGREGATE) & frame["task_type"].eq("classification")]


def regression_rows(base: pd.DataFrame, text: bool | None = None) -> pd.DataFrame:
    """The pooled regression rows of the paper's regression fit."""

    import figures.plot_elo_vs_k as P

    # The second STRABLE render of the 100-bin prompt takes the place of the first.
    first = "strable-" + REGRESSION_ARMS[1]
    second = first.replace("real-target-budget64k", "real-target-v2-budget64k")
    on_second = base["benchmark"].eq(second)
    cells = set(zip(base.loc[on_second, "model"], base.loc[on_second, "shot"]))
    replaced = base["benchmark"].eq(first) & pd.Series(
        [cell in cells for cell in zip(base["model"], base["shot"])], index=base.index)
    base = base[~replaced].copy()
    base.loc[base["benchmark"].eq(second), "benchmark"] = first
    # TabXLLM-8B answers raw numbers and has only real-target cells: they are its player of the plain arm.
    tabxllm = base["model"].astype(str).eq("tabxllm-8b-native")
    base.loc[tabxllm, "benchmark"] = base.loc[tabxllm, "benchmark"].astype(str).str.replace(
        r"-real-target(?:-v2)?-budget64k$", "-budget64k", regex=True)
    base = base.reset_index(drop=True)
    step = base["model"].astype(str).str.extract(r"^(?P<run>.+)-step(?P<step>\d+)$")
    live = step["run"].isin(LATEST)
    key = pd.DataFrame({"run": step["run"], "bench": base["benchmark"].astype(str), "shot": base["shot"],
                        "step": pd.to_numeric(step["step"])})[live]
    old = key.index[(key["step"] < key.groupby(["run", "bench", "shot"])["step"].transform("max")).to_numpy()]
    base = base.drop(index=old)
    kept = key.index.difference(old)
    base.loc[kept, "model"] = step.loc[kept, "run"] + "-latest"
    frame = P.restore_full_support(_pooled(base, text, PARTIAL_REGRESSION), P.AGGREGATE)
    frame, _ = P.drop_fully_masked(frame, P.AGGREGATE)
    for arm in REGRESSION_ARMS:
        frame, _ = P.drop_fully_masked(frame, f"{P.AGGREGATE}-{arm}")
        frame, _ = P.fold_arm(frame, P.AGGREGATE, arm)
    return frame[frame["benchmark"].eq(P.AGGREGATE) & frame["task_type"].eq("regression")]


def tabula_rows() -> pd.DataFrame:
    """TabuLa-8B as the player ``tabula`` on the classification tables at k <= 32.

    A row holds its own prediction where the prompt fits its 8k context (its cells on the real-target
    64k render) and the class prior of the support rows elsewhere, so it plays the tables of the other
    models. The rows have the plain suite labels, as in the paper's fit.
    """

    import json
    import tempfile

    from tabgym.benchmark.predictions import iter_prediction_rows, load_prediction_manifest
    from tabgym.leaderboard.explorer_data import _baseline_rows_for_path
    from tools.tabula_rows import KEEP, ROOT

    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for suite in ("beyondarena", "strable", "multabench"):
            for k in (4, 8, 16, 32):
                cell = ROOT / f"{suite}-real-target-budget64k/k{k}/predictions"
                if not (cell / "manifest.json").exists():
                    continue
                own = {row["episode_id"]: row for row in iter_prediction_rows(cell, load_prediction_manifest(cell))
                       if row["task_type"] == "classification"}
                prior = json.loads(Path(f"results/episode-baselines/{suite}-k{k}-majority.json").read_text())
                predictions = []
                for record in prior["predictions"]:
                    row = own.get(record["episode_id"])
                    if (row is None or record.get("task_type") != "classification"
                            or str(row["gold"]) != str(record["gold"])):
                        predictions.append(record)
                        continue
                    predictions.append({
                        **{key: row[key] for key in KEEP if key in row}, "model": "majority",
                        "correct": str(row["prediction"]) == str(row["gold"]),
                        "support_classes": record.get("support_classes"), "class_choices": row.get("class_choices"),
                        "preprocessing_version": record.get("preprocessing_version")})
                path = Path(scratch) / f"{suite}-k{k}-majority.json"
                path.write_text(json.dumps({**prior, "predictions": predictions}))
                rows += [{**row, "model": "tabula"} for row in _baseline_rows_for_path(path)]
    return pd.DataFrame(rows)


def base_frame(results: Path) -> pd.DataFrame:
    """The rows of the paper's fits, before the choice of the tables and the task type."""

    import figures.plot_elo_vs_k as P
    from tools.export_clean_explorer import with_shared_baselines
    from tools.export_model_explorer import FULL_CONTEXT_BASELINES, full_context_rows

    rows = full_context_rows(P.load_results(results), extra_models=TEXT_INTERFACE,
                             extra_dir=FULL_CONTEXT_BASELINES.parent / "episode-baselines-text-interfaces")
    rows = pd.concat([with_shared_baselines(rows), tabula_rows()], ignore_index=True)
    return _without_known(rows).reset_index(drop=True)


def board(base: pd.DataFrame, text: bool | None, task: str, bootstrap: int, shots=SHOTS) -> pd.DataFrame:
    """The Elo of each entry of ``ENTRIES`` on one choice of tables and task type, per k of ``shots`` and pooled.

    ``text`` is True for the semantic tables, False for the numeric tables and None for all tables;
    ``task`` is ``classification``, ``regression`` or ``all``. Every model with cells is a player of the
    fit. With ``all``, an entry is one player on both task types, and an entry with one task type only
    has no row, except the entries of ``ONE_TASK``.
    """

    import figures.plot_elo_vs_k as P
    from tabgym.leaderboard.rating_table import elo_bootstrap

    frame, keep = board_frame(base, text, task)
    boot = elo_bootstrap(frame, replicates=bootstrap, shots=shots, anchor_models=P.ELO_ANCHOR_MODELS,
                         benchmark=P.AGGREGATE, scope="all", models=None, pooled=True, pooled_shots=shots)
    table = boot.table() if bootstrap else boot.point
    return table[table["model"].isin(keep)].reset_index(drop=True)


_POOLED_ROWS: dict = {}


def board_frame(base: pd.DataFrame, text: bool | None, task: str) -> tuple[pd.DataFrame, set[str]]:
    """``(rows, entries)`` of one board: the rows of its fit, with each entry of ``ENTRIES`` under its id, and
    the entries that the board shows. The pooled rows of a table choice are made one time for ``base``."""

    def pooled_rows(kind, rows_of):
        key = (id(base), kind, text)
        if key not in _POOLED_ROWS:
            _POOLED_ROWS[key] = rows_of(base, text)
        return _POOLED_ROWS[key]

    parts = []
    if task != "regression":
        rows = pooled_rows("classification", classification_rows)
        names = {player: entry for entry, _, _, player, _, _ in ENTRIES if player}
        parts.append(rows.assign(model=rows["model"].astype(str).replace(names)))
    if task != "classification":
        rows = pooled_rows("regression", regression_rows)
        names = {player: entry for entry, _, _, _, player, _ in ENTRIES if player}
        parts.append(rows.assign(model=rows["model"].astype(str).replace(names)))
    frame = pd.concat(parts, ignore_index=True)
    types = frame.groupby("model")["task_type"].nunique()
    wanted = 2 if task == "all" else 1
    keep = {entry for entry, *_ in ENTRIES if types.get(entry, 0) == wanted or (entry in ONE_TASK and entry in types)}
    return frame, keep


#: The constant predictor of each protocol metric: the class prior of the labeled rows (log loss) and their
#: mean target (normalized RMSE). A ROC AUC has the fixed no-skill value 0.5.
NO_SKILL_PLAYERS = {"log_loss": "majority", "normalized_rmse": "mean"}
SCORE_COLUMNS = ["score", "score_lo", "score_hi"]


def normalized_scores(frame: pd.DataFrame, keep: set[str], bootstrap: int, shots=SHOTS, seed: int = 0) -> pd.DataFrame:
    """The mean normalized score of each entry of ``keep`` on one board, per k of ``shots`` and over all k.

    The score of a model on a table at one k is ``(value - no skill) / (best - no skill)`` on the protocol
    metric of the table, from 0 to 1. ``no skill`` is the constant predictor of ``NO_SKILL_PLAYERS`` on the same
    labeled rows, and ``best`` is the best entry of the leaderboard that does not read the whole train split.
    A table with no constant predictor, or on which no entry is better than it, has no score. A dataset has the
    mean score of its tables, and the result is the mean over the datasets that the model has, in percent. The
    interval is the 95% interval of a bootstrap over datasets.
    """

    import numpy as np

    import figures.plot_elo_vs_k as P
    from tabgym.leaderboard.rating_table import protocol_scores

    scores = protocol_scores(frame, benchmark=P.AGGREGATE, shots=shots, scope="all", models=None)
    lower = scores["metric"].isin(NO_SKILL_PLAYERS)
    scores = scores.assign(value=scores["value"].where(~lower, -scores["value"]))
    cell = ["dataset", "shot"]
    floors = scores[scores["model"].eq(scores["metric"].map(NO_SKILL_PLAYERS))].set_index(cell)["value"]
    ranked = {entry for entry, _, group, *_ in ENTRIES if group != "Full-data reference"}
    best = scores[scores["model"].isin(ranked)].groupby(cell)["value"].max()
    rows = scores[scores["model"].isin(keep)].join(floors.rename("floor"), on=cell).join(best.rename("best"), on=cell)
    rows["floor"] = rows["floor"].where(~rows["metric"].eq("roc_auc"), 0.5)
    rows = rows[rows["best"].gt(rows["floor"])]
    rows = rows.assign(score=((rows["value"] - rows["floor"]) / (rows["best"] - rows["floor"])).clip(0, 1))
    parts = []
    rng = np.random.default_rng(seed)
    for shot, part in [*rows.groupby("shot"), ("all", rows)]:
        if shot == "all":
            # One unit of weight for each dataset at each k, as the games of the fit over every k.
            part = part.assign(dataset_group=part["dataset_group"].astype(str) + "@" + part["shot"].astype(str),
                               cluster=part["dataset_group"])
        else:
            part = part.assign(cluster=part["dataset_group"])
        matrix = part.pivot_table(index="model", columns=["cluster", "dataset_group"], values="score", aggfunc="mean")
        result = pd.DataFrame({"model": matrix.index, "shot": shot, "score": 100 * matrix.mean(axis=1).to_numpy()})
        if bootstrap:
            clusters = matrix.columns.get_level_values("cluster")
            names, codes = np.unique(clusters, return_inverse=True)
            values = matrix.to_numpy()
            draws = np.empty((bootstrap, len(matrix)))
            for index in range(bootstrap):
                weights = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[codes]
                present = np.where(np.isnan(values), 0.0, weights)
                with np.errstate(invalid="ignore"):
                    draws[index] = 100 * np.nansum(values * present, axis=1) / present.sum(axis=1)
            result["score_lo"], result["score_hi"] = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        parts.append(result)
    return pd.concat(parts, ignore_index=True)


def with_scores(table: pd.DataFrame, base: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    """``table`` (the boards of ``boards``) with the columns of ``normalized_scores`` for each row."""

    table = table.drop(columns=[column for column in SCORE_COLUMNS if column in table.columns])
    parts = []
    for subset, _, text in SUBSETS:
        for task in TASKS:
            scores = normalized_scores(*board_frame(base, text, task), bootstrap)
            parts.append(scores.assign(subset=subset, task=task))
            print(f"scores {subset}/{task}: {scores['model'].nunique()} rows", flush=True)
    scores = pd.concat(parts, ignore_index=True)
    key = ["model", "shot", "subset", "task"]
    scores["shot"], table = scores["shot"].astype(str), table.assign(shot=table["shot"].astype(str))
    return table.merge(scores, on=key, how="left")


#: The table choices and the task types of the boards: (key, title, ``text`` of ``board``).
SUBSETS = (("semantic", "Semantic tables", True), ("numeric", "Numeric tables", False), ("all", "All tables", None))
TASKS = ("all", "classification", "regression")


def boards(base: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    """The table of every board: one fit per table choice of ``SUBSETS`` and task type of ``TASKS``."""

    parts = []
    for subset, _, text in SUBSETS:
        for task in TASKS:
            parts.append(board(base, text, task, bootstrap).assign(subset=subset, task=task))
            print(f"board {subset}/{task}: {parts[-1]['model'].nunique()} rows", flush=True)
    return pd.concat(parts, ignore_index=True)


def pooled(table: pd.DataFrame, subset: str, task: str = "all") -> pd.DataFrame:
    """The rating of each entry over every k on one board, indexed by entry."""

    rows = table[table["subset"].eq(subset) & table["task"].eq(task) & table["shot"].astype(str).eq("all")]
    return rows.set_index("model")


def covering(table: pd.DataFrame, subset: str, shot: int, task: str = "all") -> set[str]:
    """The entries with a rating at k=``shot`` on one board."""

    rows = table[table["subset"].eq(subset) & table["task"].eq(task) & table["shot"].astype(str).eq(str(shot))]
    return set(rows["model"])


def ranked(table: pd.DataFrame, drawn=DRAWN) -> list[str]:
    """The models of ``drawn`` and the strongest GBDT, from the strongest to the weakest."""

    best_gbdt = max(GBDTS, key=lambda model: (table.at[model, "elo"], model))
    return sorted((*drawn, best_gbdt), key=lambda model: (-table.at[model, "elo"], ROWS[model][0]))


def draw(panels: list[tuple[str, pd.DataFrame]], output: Path, theme: str, panel_width: float,
         drawn: list | None = None) -> None:
    """Draw one ranked panel per (title, pooled table), side by side on one Elo scale.

    ``drawn`` gives the models of each panel; the default is ``DRAWN`` for each one.
    """

    face, row_face, line, ink, muted, on_bar = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    rows = [ranked(table, DRAWN if drawn is None else drawn[index]) for index, (_, table) in enumerate(panels)]
    values = [table.at[model, "elo"] for (_, table), models in zip(panels, rows) for model in models]
    # Inches from the left edge of a panel: rank, name, bar start, bar end, interval.
    rank_x, name_x, left, right = 0.29, 0.61, (3.0 if panel_width > 6 else 2.3), panel_width - 1.0
    number = 0.95  # the shortest bar holds its Elo
    share = number / (right - left)
    span = max(values) - min(values)
    floor = min(values) - max(330.0, span * share / (1 - share))
    gap = 0.25
    count = max(len(models) for models in rows)
    fig = plt.figure(figsize=(panel_width * len(panels) + gap * (len(panels) - 1), 0.62 * count + 0.75),
                     facecolor=face)
    width = fig.get_figwidth()
    for index, ((title, table), models) in enumerate(zip(panels, rows)):
        ax = fig.add_axes((index * (panel_width + gap) / width, 0, panel_width / width, 1))
        ax.set_facecolor(face)
        ax.set_xlim(0, panel_width)
        ax.set_ylim(count + 0.72, -0.05)
        ax.axis("off")
        ax.text(0.16, 0.36, title, color=ink, fontsize=13, fontweight="bold", va="center")
        for rank, model in enumerate(models, start=1):
            name, kind, colour = ROWS[model]
            top = rank - 0.28
            if rank % 2 == 1:
                ax.add_patch(plt.Rectangle((0, top), panel_width, 1, color=row_face, linewidth=0))
            ax.plot([0, panel_width], [top, top], color=line, linewidth=0.8)
            middle = top + 0.5
            ax.text(rank_x, middle, str(rank), color=muted, fontsize=12, fontweight="bold", ha="center", va="center")
            ax.text(name_x, middle - 0.14, name, color=ink, fontsize=12.5, fontweight="bold", va="center")
            label = ax.text(name_x, middle + 0.22, kind, color=muted, fontsize=8, va="center")
            # A long note gets a smaller font, so that it ends before the bar.
            needed = label.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
            label.set_fontsize(8 * min(1.0, (left - name_x - 0.06) / needed))
            elo = table.at[model, "elo"]
            length = (right - left) * (elo - floor) / (max(values) - floor)
            ax.add_patch(FancyBboxPatch((left, top + 0.14), length, 0.72, boxstyle="round,pad=0,rounding_size=0.06",
                                        mutation_aspect=1 / 0.62, facecolor=colour, edgecolor="none"))
            ax.text(left + number - 0.12, middle, f"{elo:.0f}", color=on_bar, fontsize=14, fontweight="bold",
                    ha="right", va="center")
            if "elo_lo" in table.columns and pd.notna(table.at[model, "elo_lo"]):
                up, down = table.at[model, "elo_hi"] - elo, elo - table.at[model, "elo_lo"]
                ax.text(panel_width - 0.12, middle, f"+{up:.0f}/\u2212{down:.0f}", color=muted, fontsize=8.5,
                        ha="right", va="center")
        ax.plot([0, panel_width], [count + 0.72] * 2, color=line, linewidth=0.8)
    fig.savefig(output, dpi=300, facecolor=face)
    fig.savefig(output.with_suffix(".pdf"), facecolor=face)
    plt.close(fig)
    print(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--redraw", action="store_true", help="draw from the CSV of the last fits")
    parser.add_argument("--scores", action="store_true",
                        help="keep the Elo of the last fits and write only the normalized scores to the CSV")
    parser.add_argument("--theme", choices=tuple(THEMES), default="dark")
    parser.add_argument("--scratch", type=Path, default=None, help="write the figures to this directory")
    parser.add_argument("--readme", type=Path, default=None,
                        help="write only the two boards of the release README to this directory")
    args = parser.parse_args()
    csv = output_path(None, NAME, args.results).with_suffix(".csv")
    if args.readme:
        table = pd.read_csv(csv)
        low = board(base_frame(args.results), None, "all", args.bootstrap, LOW_SHOTS).assign(subset="all", task="all")
        full_range = [model for model in DRAWN if model in covering(table, "all", max(SHOTS))]
        args.readme.mkdir(parents=True, exist_ok=True)
        draw([("Elo over all tasks, up to 256 labeled rows", pooled(table, "all"))], args.readme / "leaderboard.png",
             args.theme, 7.2, [full_range])
        draw([("Previously explored TLM range: up to 32 labeled rows", pooled(low, "all"))],
             args.readme / "leaderboard-k32.png", args.theme, 7.2)
        return 0
    if args.redraw:
        table = pd.read_csv(csv)
    else:
        base = base_frame(args.results)
        table = pd.read_csv(csv) if args.scores else boards(base, args.bootstrap)
        table = with_scores(table, base, args.bootstrap)
        csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(csv, index=False)

    def out(name: str) -> Path:
        return args.scratch / name if args.scratch else output_path(None, name, args.results)

    draw([("Elo over all tasks", pooled(table, "all"))], out(NAME), args.theme, 7.2)
    draw([(title, pooled(table, subset)) for subset, title, _ in SUBSETS], out(SPLIT_NAME), args.theme, 5.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
