#!/usr/bin/env python
"""Write an artifact-backed JPG leaderboard for the declared baselines.

Usage:
    python plot_baseline_leaderboard.py
    python plot_baseline_leaderboard.py --output /tmp/baseline-leaderboard.jpg

The figures go under <results>/figures/cross-suite/leaderboard/ (figures/figure_paths.py).

The command writes both the raw-metric figure and a parallel figure normalized
within each dataset and support size to the observed [0, 1] min-max range.
Only exact, complete model/shot cells are plotted. Completeness is defined by
the XGBoost dataset keys (and native LLMTabBench dataset/seed keys), matching
the comparison contract used by the Streamlit explorer. LLMTabBench rows come
only from the pinned, published 32-dataset/five-seed protocol; the historical
29-table TabGym episode conversion is not a leaderboard source.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import re
import weakref

import numpy as np
import pandas as pd

from figures.figure_options import SHOW_INTERVALS, marker
from figures.figure_paths import output_path
from figures.legend_order import ordered_legend, strongest_first
from tools.audit_final_matrix import (
    BASE_MODEL,
    FOUNDATIONS,
    GBDTS,
    LEADERBOARD_SHOTS,
    SHOTS,
    load_results,
)
from tabgym.benchmark.protocols import BENCHMARK_PROTOCOLS
from tabgym.leaderboard.rating_table import (
    ALL_SHOTS, PLOT_BOOTSTRAP_REPLICATES, SCOPES as ELO_SCOPES, elo_table, elo_wide,
)


#: The untrained Llama 3.1 8B, scored on the same frozen episodes as the Qwen base.
LLAMA_BASE_MODEL = "llama3.1-8b-initialization"
#: The untrained chat-tuned models scored under their own chat templates, the
#: zero-table points of the chat-format ladders.
LLAMA_INSTRUCT_CHAT_BASE_MODEL = "llama3.1-8b-instruct-chat-untrained"
QWEN_CHAT_BASE_MODEL = "qwen3.5-9b-chat-untrained"
#: The untrained Qwen 3.5 9B Base, the zero-table point of the base-model
#: ladder. It is a different checkpoint from BASE_MODEL, which is the
#: instruct-tuned Qwen the other ladders start from.
QWEN_BASE_UNTRAINED_MODEL = "qwen3.5-9b-base-initialization"
GEMINI38_ELICITED_MODEL = "gemini-3.8-flash-elicited"
#: TypeSafe's Jev 1.13, a non-generative decision model: one choice question per
#: episode, probabilities read natively from the API (``episode_jev.py``).
JEV_NATIVE_MODEL = "jev-1.13-native"
#: The plain 256k recipe with support sizes 4-128 in equal shares and a 32k
#: prompt budget (training-c832ebac). It has only 64k-render cells.
QWEN_KMIX128_256K_MODEL = "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac"
UNTRAINED_MODELS = (BASE_MODEL, LLAMA_BASE_MODEL, LLAMA_INSTRUCT_CHAT_BASE_MODEL,
                    QWEN_CHAT_BASE_MODEL, QWEN_BASE_UNTRAINED_MODEL)
API_MODELS = (GEMINI38_ELICITED_MODEL, JEV_NATIVE_MODEL)
MODELS = ("majority", "logreg", "realmlp", *GBDTS, *FOUNDATIONS, *UNTRAINED_MODELS, *API_MODELS)
SCALE_SIZES = (2000, 4000, 8000, 16000, 32000)
SCALE_PATTERN = re.compile(
    r"^(qwen35-9b-direct-sft|qwen35-9b-classification-only-direct-sft"
    r"|qwen35-9b-classification-only-crashed-step2000"
    r"|qwen35-9b-local-final-best|t4-sft)-"
    r"(2000|4000|8000|16000|32000|t4c4000)-(kmix|every-row-loss|row-causal-v3-onceper)-"
)
#: The same runs scored at the end of their schedule rather than at the
#: checkpoint validation selected: ``qwen35-9b-<recipe>-<size>-last-step-<sha8>``,
#: where sha8 is the adapter checksum pinned in the evaluation job. ``every-row``
#: is the short form of ``every-row-loss`` the first such labels used.
LAST_STEP_PATTERN = re.compile(
    r"^qwen35-9b-(every-row|every-row-loss|kmix|row-causal-v3-onceper)-"
    r"(2000|4000|8000|16000|32000|t4c4000)-last-step-"
)
LAST_STEP_RECIPES = {"every-row": "every-row-loss"}
#: Runs trained at the every-row loss and scored at the schedule end,
#: ``qwen35-9b-scale-end-<size>-tables-<epochs>-epoch-<job8>``. One epoch is
#: the ladder recipe; more epochs are passes over the same tables with fresh
#: support draws (tools/compose_resampled_epochs.py), a recipe of their own so
#: they never join a ladder line.
#: The regression ladder names itself ``<family>-regression-scale-end-...``.
#: Its alternatives come first: the regex tries branches in order, and the
#: shorter ``qwen35-9b-chat`` would otherwise consume the prefix of a
#: ``qwen35-9b-chat-regression`` label before failing on ``-scale-end``.
SCALE_END_PATTERN = re.compile(
    r"^(qwen35-9b-chat-regression|qwen35-9b-base-regression|qwen35-9b-regression"
    r"|qwen35-9b|qwen35-9b-base|qwen35-9b-chat|llama31-8b|llama31-8b-instruct|llama31-8b-instruct-chat)"
    r"-scale-end-(\d+)-tables-(\d+)-epoch-"
)
SCALE_END_FAMILIES = {"qwen35-9b-chat-regression": "qwen35-9b-chat-regression-direct-sft",
                      "qwen35-9b-base-regression": "qwen35-9b-base-regression-direct-sft",
                      "qwen35-9b-regression": "qwen35-9b-regression-direct-sft",
                      "qwen35-9b": "qwen35-9b-classification-only-direct-sft",
                      "qwen35-9b-base": "qwen35-9b-base-classification-only-direct-sft",
                      "qwen35-9b-chat": "qwen35-9b-chat-classification-only-direct-sft",
                      "llama31-8b": "llama31-8b-classification-only-direct-sft",
                      "llama31-8b-instruct": "llama31-8b-instruct-classification-only-direct-sft",
                      "llama31-8b-instruct-chat": "llama31-8b-instruct-chat-classification-only-direct-sft"}


@dataclass(frozen=True)
class ScaleLabel:
    """A scale-ladder model label, selected checkpoint or schedule end."""

    family: str
    size: str
    recipe: str
    last_step: bool

    def group(self, index: int) -> str:
        return (self.family, self.size, self.recipe)[index - 1]


#: Runs whose label names the corpus they sampled from rather than the
#: episodes they trained on. The query-only run took 8,000 steps at batch 1
#: on the 16,000-episode corpus, the same exposure as the 8k every-row run, so
#: it sits at 8k where the two are a same-data loss-mode contrast.
EPISODES_SEEN = {
    "qwen35-9b-kmix-16000-last-step-2f1ba149": "8000",
    "qwen35-9b-classification-only-direct-sft-16000-kmix-09a5d242": "8000",
}


def scale_label(model: str) -> ScaleLabel | None:
    size_override = EPISODES_SEEN.get(model)
    match = SCALE_PATTERN.match(model)
    if match is not None:
        return ScaleLabel(match.group(1), size_override or match.group(2), match.group(3), False)
    match = LAST_STEP_PATTERN.match(model)
    if match is not None:
        recipe = LAST_STEP_RECIPES.get(match.group(1), match.group(1))
        return ScaleLabel("qwen35-9b-classification-only-direct-sft", size_override or match.group(2), recipe, True)
    match = SCALE_END_PATTERN.match(model)
    if match is not None:
        epochs = int(match.group(3))
        recipe = "every-row-loss" if epochs == 1 else f"every-row-loss-{epochs}-epoch"
        return ScaleLabel(SCALE_END_FAMILIES[match.group(1)], match.group(2), recipe, True)
    return None
#: The model-size ladder: Qwen 3.5 Instruct at several parameter counts, each
#: trained with the plain 256k recipe, ``qwen35-<n>b-scale-end-<size>-tables-
#: <epochs>-epoch-<job8>``. The 9B point is the table ladder's own rung and
#: matches too. `scale_label` reads only the 9B, which keeps the other sizes
#: off the table ladder and the leaderboard.
MODEL_SIZE_PATTERN = re.compile(r"^qwen35-(\d+(?:\.\d+)?)b-scale-end-(\d+)-tables-(\d+)-epoch-[0-9a-f]{8}$")


@dataclass(frozen=True)
class SizeLabel:
    """A model-size ladder point: parameters in billions, training tables, passes."""

    parameters: float
    tables: int
    epochs: int


def size_label(model: str) -> SizeLabel | None:
    """The size-ladder reading of a plain-format Qwen 3.5 Instruct schedule-end label, or None."""

    match = MODEL_SIZE_PATTERN.match(model)
    if match is None:
        return None
    return SizeLabel(float(match.group(1)), int(match.group(2)), int(match.group(3)))
#: The direct SFT study's five recipes, all on the same 4,000 classification
#: tables from the same initialization; the label carries the arm and the
#: training job's first eight hex digits.
STUDY_PATTERN = re.compile(
    r"^qwen35-9b-direct-sft-study-(query-semantic|all-semantic|depth-semantic|all-mixed|depth-mixed)-"
)
STUDY_LABELS = {
    "query-semantic": "query loss",
    "all-semantic": "every-row loss",
    "depth-semantic": "depth-balanced loss",
    "all-mixed": "every-row loss, half anonymized",
    "depth-mixed": "depth-balanced loss, half anonymized",
}
STUDY_STYLES = {
    "query-semantic": {"linestyle": "-", "marker": "o"},
    "all-semantic": {"linestyle": "--", "marker": "s"},
    "depth-semantic": {"linestyle": "-.", "marker": "D"},
    "all-mixed": {"linestyle": "--", "marker": "P"},
    "depth-mixed": {"linestyle": "-.", "marker": "X"},
}
STUDY_COLOR = "#7f3c8d"

#: What the third group of SCALE_PATTERN says about the recipe. ``kmix`` is the
#: query-only-loss curriculum the scale ladder used; ``every-row-loss`` trains
#: every support answer as well (the all_answers loss mode); the row-causal
#: label is that loss on the row-causal-v3 prompt with one episode per table.
#: Every-row loss is the training default, so it goes unlabelled; the one
#: query-only run and the row-causal-prompt run are the departures named.
RECIPE_LABELS = {
    "kmix": ", query-only loss",
    "every-row-loss": "",
    "row-causal-v3-onceper": ", row-causal prompt",
    "every-row-loss-2-epoch": ", 2 epochs of resampled support",
    "every-row-loss-4-epoch": ", 4 epochs of resampled support",
}


#: Classification tables actually trained on, for labels that name a mixed
#: corpus rather than a classification count. t4-corpus-4000 holds 4,000 tables
#: of both task types; its one-per-table classification render has 1,957.
CORPUS_CLASSIFICATION_TABLES = {"t4c4000": 2000}


def scale_size_of(match: "ScaleLabel | re.Match[str]") -> int:
    """Classification tables the scale label stands for."""

    size = match.group(2)
    return CORPUS_CLASSIFICATION_TABLES.get(size, int(size) if size.isdigit() else 0)
HIDDEN_GRAPH_MODEL_PREFIXES = ("t4-sft-2000-kmix-",)
#: Support-bagging readings of a trained run, ``<run label>-bag32[x1|x2|-geo]``.
#: They share the run's size, so on a ladder they would sit on its rung; the
#: bagging figure reads them directly.
BAGGED_MODEL_PATTERN = re.compile(r"-bag\d+")
#: Kept off the figures but not out of the fits. TabPFN v2.5 and v3 are the
#: superseded versions of a model whose current one is drawn, and three lines
#: for one family crowd every plot. They still play every game and stay in
#: ELO_ANCHOR_MODELS, so no rating moves when they stop being drawn: this is a
#: drawing decision and must not become a different Bradley-Terry fit.
SUPERSEDED_TABPFN_MODELS = ("tabpfnv2p5", "tabpfnv3")


def drawable(models):
    """`models` without the ones that are fitted but never drawn."""

    return tuple(model for model in models if model not in SUPERSEDED_TABPFN_MODELS)
#: An evaluation of a named intermediate checkpoint, ``<label>-step<n>``. A run
#: is reported at its schedule end, so these stay out of the board and the
#: ladder; they are kept in results/ for checkpoint-selection audits.
INTERMEDIATE_STEP_PATTERN = re.compile(r"-step\d+$")


def hidden_model(model: str) -> bool:
    """Is this model label kept off the leaderboard and its plots?"""

    return (model.startswith(HIDDEN_GRAPH_MODEL_PREFIXES)
            or INTERMEDIATE_STEP_PATTERN.search(model) is not None
            or BAGGED_MODEL_PATTERN.search(model) is not None)
REFERENCE_MODEL = "xgb"
#: The baselines whose mean rating is 1000. A Bradley-Terry fit fixes only the
#: gaps between players, so this sets the scale's origin and nothing else; a
#: fixed baseline set keeps the origin still as LLM runs join or leave a fit.
#: Every TabPFN version is in it. Majority vote is excluded because it is a
#: no-skill control.
ELO_ANCHOR_MODELS = (*GBDTS, "tabpfnv2p5", "tabpfnv3", "tabpfnv3p5", "icl")
#: TabPFN v3.5 fitted on each task's whole train split and scored on the LLM's
#: query rows: the reference for what those rows score when data is not the
#: limit. Never an anchor, since it is not a few-shot method.
FULL_DATASET_MODEL = "tabpfnv3p5-full"
DISPLAY_NAMES = {
    "majority": "Majority vote",
    "mean": "Support mean",
    "median": "Support median",
    "xgb": "XGBoost",
    "light": "LightGBM",
    "cat": "CatBoost",
    "xgb-opt": "XGBoost (TabSTAR tuning)",
    "light-opt": "LightGBM (TabSTAR tuning)",
    "cat-opt": "CatBoost (TabSTAR tuning)",
    "logreg": "Logistic regression",
    "realmlp": "RealMLP",
    "causilo": "Causilo 1.5",
    "causilo-full": "Causilo 1.5, full train split",
    "tabpfnv2p5": "TabPFN v2.5",
    "tabpfnv3": "TabPFN v3",
    "tabpfnv3p5": "TabPFN v3.5",
    "tabpfnv3p5-rofe": "TabPFN v3.5 + RoFE",
    "tabfm": "TabFM v1.0.1",
    "icl": "TabICLv2",
    "ctx": "ConTextTab",
    "kumo": "Kumo Tabular",
    "kumo-tlp": "Kumo TLP",
    FULL_DATASET_MODEL: "TabPFN v3.5, full dataset",
    BASE_MODEL: "Qwen 3.5 9B (pre-SFT)",
    LLAMA_BASE_MODEL: "Llama 3.1 8B (pre-SFT)",
    LLAMA_INSTRUCT_CHAT_BASE_MODEL: "Llama 3.1 8B Instruct (pre-SFT, chat format)",
    QWEN_CHAT_BASE_MODEL: "Qwen 3.5 9B (pre-SFT, chat format)",
    QWEN_BASE_UNTRAINED_MODEL: "Qwen 3.5 9B Base (pre-SFT)",
    GEMINI38_ELICITED_MODEL: "Gemini 3.8 Flash (elicited probabilities)",
    JEV_NATIVE_MODEL: "Jev 1.13 (native choice probabilities)",
    QWEN_KMIX128_256K_MODEL: "Qwen 3.5 9B Instruct, SFT on 256k tables, k to 128",
}
COLORS = {
    "majority": "#9C755F",
    "mean": "#7F7F7F",
    "median": "#BAB0AC",
    "xgb": "#4C78A8",
    "light": "#59A14F",
    "cat": "#F28E2B",
    # The tab20 twins of tab:blue, tab:green and tab:orange.
    "xgb-opt": "#aec7e8",
    "light-opt": "#98df8a",
    "cat-opt": "#ffbb78",
    "logreg": "#86BCB6",
    "realmlp": "#D37295",
    "tabpfnv2p5": "#B279A2",
    "tabpfnv3": "#AF7AA1",
    "tabpfnv3p5": "#9467BD",
    "tabpfnv3p5-rofe": "#c5b0d5",  # the tab20 twin of tab:purple
    "tabfm": "#FF9DA7",
    "icl": "#E15759",
    "ctx": "#17BECF",
    "kumo": "#76B900",
    "kumo-tlp": "#bcbd22",  # tab:olive
    "causilo": "#8c564b",  # tab:brown
    FULL_DATASET_MODEL: "#3B1F6E",
    BASE_MODEL: "#76B7B2",
    LLAMA_BASE_MODEL: "#A0CBE8",
    LLAMA_INSTRUCT_CHAT_BASE_MODEL: "#5B8DB8",
    QWEN_CHAT_BASE_MODEL: "#3E8E89",
    GEMINI38_ELICITED_MODEL: "#E07B39",
    JEV_NATIVE_MODEL: "#B5651D",
}
SCALE_COLORS = {
    2000: "#EDC948",
    4000: "#222222",
    8000: "#D45087",
    16000: "#7A5195",
    32000: "#1FB5D1",
}
CLASSIFICATION_MARKDOWN = Path("results/baseline-leaderboard-classification.md")


#: Validation-selected checkpoints are off the leaderboard. The 25-table
#: monitor that picked them is too noisy to select on, and the schedule-end
#: evaluations replace them; a run whose schedule end is not yet scored is
#: absent rather than shown at a checkpoint we no longer report.
HIDE_SELECTED_CHECKPOINTS = True

#: A later evaluation can replace an earlier run at the same plotted cell when
#: the newer corpus fixes the comparison contract. The nested 8k corpus contains
#: the epoch study's 4k tables, so it is the valid matched-updates comparison.
SUPERSEDED_MODELS = {
    "qwen35-9b-chat-scale-end-8000-tables-1-epoch-2798c420":
        "qwen35-9b-chat-scale-end-8000-tables-1-epoch-81a82681",
}


def superseded(model: str, observed: set[str], frame: pd.DataFrame) -> bool:
    """A selected-checkpoint label whose schedule-end twin is complete.

    The ladder was first scored at the checkpoint the 25-table validation
    monitor selected, which for the 16k run was step 3,200 of 16,000. Once the
    same run is scored at its schedule end on every shot count, the earlier
    label leaves the tables and plots so one run is not shown twice.
    """

    replacement = SUPERSEDED_MODELS.get(model)
    if replacement in observed:
        if "shot" not in frame.columns:
            return True
        rows = frame[frame["model"] == replacement]
        if "benchmark" in frame.columns:
            rows = rows[rows["benchmark"] == "beyondarena"]
        return set(SHOTS) <= set(rows["shot"].dropna().astype(int))

    label = scale_label(model)
    if label is None or label.last_step:
        return False
    if HIDE_SELECTED_CHECKPOINTS:
        return True
    for other in observed:
        twin = scale_label(other)
        if twin is None or not twin.last_step:
            continue
        if scale_size_of(twin) != scale_size_of(label) or twin.recipe != label.recipe:
            continue
        # Callers pass frames of different shapes (tidy results, per-cell
        # summaries); without a shot column completeness cannot be judged.
        if "shot" not in frame.columns:
            continue
        rows = frame[frame["model"] == other]
        if "benchmark" in frame.columns:
            rows = rows[rows["benchmark"] == "beyondarena"]
        if set(SHOTS) <= set(rows["shot"].dropna().astype(int)):
            return True
    return False


#: Scale-ladder rungs kept off the leaderboards, which report the ladder's
#: largest rung (256k tables). The ladder figures pass ``ladder=True`` and keep
#: every rung. 127,998 is the classification 128k corpus's realized table count.
LEADERBOARD_HIDDEN_SIZES = frozenset({127998, 128000})


#: The result of models_for per frame object: (weak reference, row count, models).
_MODELS_FOR: dict[tuple[int, bool], tuple] = {}


def models_for(frame: pd.DataFrame, *, ladder: bool = False) -> tuple[str, ...]:
    """Declared baselines plus any materialized selected-scale SFT models.

    Without ``ladder`` the rungs in LEADERBOARD_HIDDEN_SIZES are left out, so
    they are neither drawn nor rated on the leaderboards.
    """

    # One call scans the model column of a frame with millions of rows, and
    # the callers ask again for the same frame.
    key = (id(frame), ladder)
    cached = _MODELS_FOR.get(key)
    if cached is not None and cached[0]() is frame and cached[1] == len(frame):
        return cached[2]
    observed = {str(model) for model in frame["model"].dropna().unique()}
    def scale_size(model: str) -> int:
        label = scale_label(model)
        assert label is not None
        return scale_size_of(label)

    scales = sorted(
        (
            model for model in observed
            if scale_label(model) is not None
            and not hidden_model(model)
            and (ladder or scale_size(model) not in LEADERBOARD_HIDDEN_SIZES)
            and not superseded(model, observed, frame)
        ),
        # The name decides between models of one size, so the order is the same in each run.
        key=lambda model: (scale_size(model), model),
    )
    order = list(STUDY_LABELS)
    study = sorted(
        (model for model in observed if STUDY_PATTERN.match(model)),
        key=lambda model: order.index(STUDY_PATTERN.match(model).group(1)),
    )
    models = (*MODELS, *scales, *study)
    _MODELS_FOR[key] = (weakref.ref(frame), len(frame), models)
    return models


def display_name(model: str) -> str:
    if model in DISPLAY_NAMES:
        return DISPLAY_NAMES[model]
    study = STUDY_PATTERN.match(model)
    if study is not None:
        return f"Qwen 3.5 9B study 4k ({STUDY_LABELS[study.group(1)]})"
    match = scale_label(model)
    size = size_label(model)
    if match is None and size is not None:
        passes = "" if size.epochs == 1 else f", {size.epochs} epochs"
        return f"Qwen 3.5 {size.parameters:g}B Instruct, SFT on {round(size.tables / 1000)}k tables{passes}"
    if match is None:
        return model
    if match.group(1) == "qwen35-9b-chat-regression-direct-sft":
        # The regression ladder is scored on its own suites' regression
        # metrics, so its name says regression rather than classification-only.
        stage = "" if match.last_step else ", selected checkpoint"
        return (f"Qwen 3.5 9B Instruct, regression SFT on "
                f"{round(scale_size_of(match) / 1000)}k tables (chat format){stage}")
    if match.group(1) in ("qwen35-9b-regression-direct-sft",
                          "qwen35-9b-base-regression-direct-sft"):
        base = " Base" if match.group(1).startswith("qwen35-9b-base") else ""
        stage = "" if match.last_step else ", selected checkpoint"
        return (f"Qwen 3.5 9B{base}, regression SFT on "
                f"{round(scale_size_of(match) / 1000)}k tables{stage}")
    if match.group(1) == "qwen35-9b-chat-classification-only-direct-sft":
        # The chat-format instruct ladder reads on figures beside its plain
        # twin, so it carries the short form: start, corpus size, format.
        stage = "" if match.last_step else ", selected checkpoint"
        return (f"Qwen 3.5 9B Instruct, SFT on {round(scale_size_of(match) / 1000)}k tables "
                f"(chat format){stage}")
    if match.group(1) == "qwen35-9b-direct-sft":
        family = "Qwen 3.5 9B"
    elif match.group(1) in (
        "qwen35-9b-classification-only-direct-sft",
        "qwen35-9b-classification-only-crashed-step2000",
        "qwen35-9b-local-final-best",
    ):
        family = "Qwen 3.5 9B classification-only"
    elif match.group(1) == "llama31-8b-classification-only-direct-sft":
        family = "Llama 3.1 8B classification-only"
    elif match.group(1) == "llama31-8b-instruct-classification-only-direct-sft":
        family = "Llama 3.1 8B Instruct classification-only"
    elif match.group(1) == "qwen35-9b-base-classification-only-direct-sft":
        family = "Qwen 3.5 9B Base classification-only"
    elif match.group(1) == "llama31-8b-instruct-chat-classification-only-direct-sft":
        family = "Llama 3.1 8B Instruct (chat format) classification-only"
    elif match.group(1) == "qwen35-9b-chat-classification-only-direct-sft":
        family = "Qwen 3.5 9B (chat format) classification-only"
    else:
        family = "Pilot"
    recipe = RECIPE_LABELS.get(match.group(3), f", {match.group(3)}")
    # Until the schedule-end scoring is complete at every k, the selected
    # checkpoint stays on the board too; the two need different names.
    stage = ", schedule end" if match.last_step else ""
    return f"{family} Direct-SFT ({round(scale_size_of(match) / 1000)}k{recipe}{stage})"


#: Line style and marker per recipe, so two runs of the same scale (which share
#: a color) still read apart: kmix solid circles, every-row loss dashed squares
#: on the natural-v2 prompt and dotted triangles on the row-causal one.
RECIPE_STYLES = {
    "kmix": {"linestyle": "-", "marker": "o"},
    "every-row-loss": {"linestyle": "--", "marker": "s"},
    "row-causal-v3-onceper": {"linestyle": ":", "marker": "^"},
}


def model_style(model: str) -> dict:
    """Matplotlib line kwargs that identify a model beyond its color."""

    study = STUDY_PATTERN.match(model)
    if study is not None:
        return dict(STUDY_STYLES[study.group(1)])
    match = scale_label(model)
    if match is None:
        return {"linestyle": "-", "marker": "o"}
    return dict(RECIPE_STYLES.get(match.group(3), RECIPE_STYLES["kmix"]))


def model_color(model: str) -> str:
    if model in COLORS:
        return COLORS[model]
    if STUDY_PATTERN.match(model):
        return STUDY_COLOR
    match = scale_label(model)
    if match is None:
        return "#666666"
    size = scale_size_of(match)
    # A size the ladder never planned (1k, 25k) takes the colour of the nearest
    # planned rung so it still reads as part of the scale family.
    return SCALE_COLORS.get(size) or SCALE_COLORS[min(SCALE_COLORS, key=lambda s: abs(s - size))]


@dataclass(frozen=True)
class Panel:
    benchmark: str
    task_type: str
    class_kind: str
    metric: str
    title: str
    ylabel: str
    lower_is_better: bool = False
    seeded: bool = False
    robust: bool = False
    #: Models the panel leaves out of its tables, ranks and plot. The majority
    #: vote scores a constant, so its ROC AUC is 0.5 by arithmetic on every
    #: table: it would occupy a row and a rank without measuring anything.
    exclude_models: tuple[str, ...] = ()


PANELS = (
    Panel(
        "beyondarena", "classification", "binary", "roc_auc",
        "BeyondArena — binary classification", "ROC AUC ↑",
        exclude_models=("majority",),
    ),
    Panel(
        "beyondarena", "classification", "multiclass", "log_loss",
        "BeyondArena — multiclass classification", "Log loss ↓",
        lower_is_better=True,
    ),
    Panel(
        "beyondarena", "regression", "regression", "normalized_rmse",
        "BeyondArena — regression", "Median normalized RMSE ↓",
        lower_is_better=True, robust=True,
    ),
    Panel(
        "llmtabbench", "classification", "binary", "roc_auc",
        "LLMTabBench — binary classification", "ROC AUC ↑", seeded=True,
        exclude_models=("majority",),
    ),
)


def panels_for(*, include_regression: bool, include_llmtabbench: bool) -> tuple[Panel, ...]:
    """Select plot panels while keeping BeyondArena classification as the default."""

    selected = list(PANELS[:2])
    if include_regression:
        selected.append(PANELS[2])
    if include_llmtabbench:
        selected.append(PANELS[3])
    return tuple(selected)


def _scoped_rows(frame: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    scoped = frame[
        frame["benchmark"].eq(panel.benchmark)
        & frame["task_type"].eq(panel.task_type)
        & frame["class_kind"].eq(panel.class_kind)
        & frame["metric"].eq(panel.metric)
        & frame["model"].isin(models_for(frame))
        & ~frame["model"].isin(panel.exclude_models)
        & frame["shot"].isin(LEADERBOARD_SHOTS)
    ].copy()
    return scoped[np.isfinite(pd.to_numeric(scoped["value"], errors="coerce"))]


def _complete_per_dataset(
    scoped: pd.DataFrame, panel: Panel, shot: int,
) -> tuple[pd.DataFrame, int]:
    """Return dataset means for models with the exact reference key set."""

    key_columns = ["dataset", "seed"] if panel.seeded else ["dataset"]
    shot_frame = scoped[scoped["shot"].eq(shot)]
    reference = shot_frame[shot_frame["model"].eq(REFERENCE_MODEL)]
    required = set(map(tuple, reference[key_columns].itertuples(index=False, name=None)))
    rows = []
    if not required:
        return pd.DataFrame(columns=["model", "dataset", "value"]), 0
    for model in models_for(scoped):
        selected = shot_frame[shot_frame["model"].eq(model)]
        observed = set(map(tuple, selected[key_columns].itertuples(index=False, name=None)))
        if observed != required:
            continue
        per_dataset = selected.groupby("dataset", dropna=False)["value"].mean()
        rows.extend(
            {"model": model, "dataset": dataset, "value": float(value)}
            for dataset, value in per_dataset.items()
        )
    return pd.DataFrame(rows), len(required)


def complete_cell_summary(frame: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Return exact model/shot raw summaries and dataset-level intervals."""

    scoped = _scoped_rows(frame, panel)
    rows: list[dict] = []
    for shot in LEADERBOARD_SHOTS:
        complete, comparison_keys = _complete_per_dataset(scoped, panel, shot)
        if complete.empty:
            continue
        for model in models_for(complete):
            per_dataset = complete.loc[complete["model"].eq(model), "value"]
            if per_dataset.empty:
                continue
            count = int(per_dataset.count())
            if panel.robust:
                center = float(per_dataset.median())
                lo = float(per_dataset.quantile(0.25))
                hi = float(per_dataset.quantile(0.75))
            else:
                center = float(per_dataset.mean())
                se = (
                    float(per_dataset.std(ddof=1) / np.sqrt(count))
                    if count > 1 else 0.0
                )
                lo, hi = center - 1.96 * se, center + 1.96 * se
            rows.append({
                "model": model,
                "shot": int(shot),
                "mean": center,
                "lo": lo,
                "hi": hi,
                "datasets": count,
                "comparison_keys": comparison_keys,
            })
    return pd.DataFrame(rows)


def minmax_cell_summary(frame: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Return within-dataset min-max scores, oriented so one is always best."""

    scoped = _scoped_rows(frame, panel)
    rows: list[dict] = []
    direction = -1.0 if panel.lower_is_better else 1.0
    for shot in LEADERBOARD_SHOTS:
        complete, comparison_keys = _complete_per_dataset(scoped, panel, shot)
        if complete.empty:
            continue
        complete["oriented"] = complete["value"] * direction
        grouped = complete.groupby("dataset", dropna=False)["oriented"]
        bottom = grouped.transform("min")
        spread = grouped.transform("max") - bottom
        complete["score"] = (complete["oriented"] - bottom) / spread.replace(0, np.nan)
        for model in models_for(complete):
            scores = complete.loc[complete["model"].eq(model), "score"].dropna()
            if scores.empty:
                continue
            count = int(scores.count())
            center = float(scores.mean())
            se = float(scores.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.0
            rows.append({
                "model": model, "shot": int(shot), "mean": center,
                "lo": max(0.0, center - 1.96 * se),
                "hi": min(1.0, center + 1.96 * se),
                "datasets": count, "comparison_keys": comparison_keys,
            })
    return pd.DataFrame(rows)


def classification_result_table(
    frame: pd.DataFrame, panel: Panel, *, ranks: bool = False,
) -> pd.DataFrame:
    """Return the complete plotted classification cells as a wide table."""

    if ranks:
        scoped = _scoped_rows(frame, panel)
        rank_rows = []
        for shot in LEADERBOARD_SHOTS:
            complete, _ = _complete_per_dataset(scoped, panel, shot)
            if complete.empty:
                continue
            complete["rank"] = complete.groupby("dataset")["value"].rank(
                method="average", ascending=panel.lower_is_better,
            )
            for model, value in complete.groupby("model")["rank"].mean().items():
                rank_rows.append({"model": model, "shot": shot, "rank": float(value)})
        ranks_frame = pd.DataFrame(rank_rows)
        rows = []
        for model in models_for(frame):
            selected = ranks_frame[ranks_frame["model"].eq(model)].set_index("shot")
            if selected.empty:
                continue
            row = {"Model": display_name(model), "Artifact model label": model}
            for shot in LEADERBOARD_SHOTS:
                row[shot] = (
                    None if shot not in selected.index else float(selected.loc[shot, "rank"])
                )
            rows.append(row)
        return pd.DataFrame(rows, columns=["Model", "Artifact model label", *LEADERBOARD_SHOTS])

    summary = complete_cell_summary(frame, panel)
    if summary.empty:
        return pd.DataFrame(columns=["Model", "Artifact model label", *LEADERBOARD_SHOTS])
    rows = []
    for model in models_for(frame):
        selected = summary[summary["model"].eq(model)].set_index("shot")
        if selected.empty:
            continue
        row = {"Model": display_name(model), "Artifact model label": model}
        for shot in LEADERBOARD_SHOTS:
            if shot not in selected.index:
                row[shot] = None
                continue
            cell = selected.loc[shot]
            row[shot] = float(cell["mean"])
        rows.append(row)
    return pd.DataFrame(rows, columns=["Model", "Artifact model label", *LEADERBOARD_SHOTS])


def classification_markdown(frame: pd.DataFrame) -> str:
    """Render the raw and rank tables represented in the classification plot."""

    lines = [
        "# BeyondArena classification results", "",
        "Generated by `plot_baseline_leaderboard.py` from the current result artifacts. ",
        "Only exact, complete model/shot cells are included. Metric cells show the ",
        "dataset mean and 95% confidence interval; the best mean in each shot column ",
        "is **bold**. Models are ranked within each dataset and shot count (ties use ",
        "average ranks), then ranks are averaged across datasets. Lower rank is better.", "",
    ]
    for panel, heading, direction in (
        (PANELS[0], "Binary classification", "ROC AUC (higher is better)"),
        (PANELS[1], "Multiclass classification", "log loss (lower is better)"),
    ):
        summary = complete_cell_summary(frame, panel).copy()
        summary["rank"] = summary.groupby("shot")["mean"].rank(
            method="min", ascending=panel.lower_is_better,
        ).astype(int)
        dataset_counts = sorted(set(summary["datasets"].astype(int)))
        count_text = ", ".join(map(str, dataset_counts)) if dataset_counts else "0"
        lines.extend([
            f"## {heading}", "", f"Metric: {direction}. {count_text} tasks per cell.", "",
            "| Model | Artifact model label | k=4 | k=8 | k=16 | k=32 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for model in models_for(frame):
            selected = summary[summary["model"].eq(model)].set_index("shot")
            if selected.empty:
                continue
            cells = []
            for shot in SHOTS:
                if shot not in selected.index:
                    cells.append("")
                    continue
                cell = selected.loc[shot]
                value = (
                    f"{cell['mean']:.4f} [{cell['lo']:.4f}, {cell['hi']:.4f}]"
                )
                cells.append(f"**{value}**" if int(cell["rank"]) == 1 else value)
            lines.append(
                f"| {display_name(model)} | `{model}` | " + " | ".join(cells) + " |"
            )
        lines.extend([
            "", f"### {heading} ranks", "",
            "| Model | Artifact model label | k=4 | k=8 | k=16 | k=32 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        rank_table = classification_result_table(frame, panel, ranks=True)
        rank_winners = {
            shot: rank_table[shot].min(skipna=True) for shot in LEADERBOARD_SHOTS
        }
        for _, row in rank_table.iterrows():
            cells = [
                "" if pd.isna(row[shot]) else (
                    f"**{row[shot]:.2f}**"
                    if row[shot] == rank_winners[shot] else f"{row[shot]:.2f}"
                )
                for shot in LEADERBOARD_SHOTS
            ]
            lines.append(
                f"| {row['Model']} | `{row['Artifact model label']}` | "
                + " | ".join(cells) + " |"
            )
        lines.append("")
    lines.append(elo_markdown(frame))
    return "\n".join(lines)


ELO_SCOPE_TITLES = {
    "all": "all task types",
    "classification": "classification",
    "binary": "binary classification",
    "multiclass": "multiclass classification",
    "regression": "regression",
}


#: Section title per benchmark for the Elo tables.
ELO_BENCHMARK_TITLES = {"beyondarena": "BeyondArena", "strable": "STRABLE", "multabench": "MulTaBench"}


def elo_markdown(
    frame: pd.DataFrame, *, bootstrap: int = PLOT_BOOTSTRAP_REPLICATES,
) -> str:
    """Render the Elo tables for each benchmark present in ``frame``, one per rating scope.

    A game is one task table between two models, decided on the table's own
    metric (binary ROC AUC, multiclass log loss, regression normalized RMSE
    for BeyondArena; multiclass ROC AUC and R2 for STRABLE and MulTaBench),
    so the rating combines problem types the mean tables keep apart. Cells
    are integers so the rank tables' bold ``1.00`` markers stay unique.
    """

    anchors = ", ".join(display_name(model) for model in ELO_ANCHOR_MODELS)
    lines: list[str] = []
    for benchmark in ("beyondarena", "strable", "multabench"):
        if not frame["benchmark"].eq(benchmark).any():
            continue
        protocol = BENCHMARK_PROTOCOLS[benchmark]
        # BeyondArena keeps its original generic phrasing; deriving the phrase
        # from BENCHMARK_PROTOCOLS for it would reword an unchanged benchmark.
        if benchmark == "beyondarena":
            metric_line = "protocol metric. "
        else:
            metric_line = (
                f"protocol metric (binary {protocol['binary']}, multiclass {protocol['multiclass']}, "
                f"regression {protocol['regression']}). "
            )
        for scope in ELO_SCOPES:
            table = elo_table(
                frame, shots=LEADERBOARD_SHOTS, anchor_models=ELO_ANCHOR_MODELS,
                benchmark=benchmark, scope=scope, models=models_for(frame), pooled_shots=SHOTS,
                bootstrap=bootstrap,
            )
            if table.empty:
                continue
            wide = elo_wide(table, shots=LEADERBOARD_SHOTS).set_index("model")
            labelled = table.assign(
                column=table["shot"].map(
                    lambda shot: ALL_SHOTS if shot == ALL_SHOTS else f"k={shot}"
                ),
            )
            bounds = {
                bound: labelled.pivot(index="model", columns="column", values=bound)
                for bound in ("elo_lo", "elo_hi")
            }
            coverage = table[table["shot"].eq(SHOTS[-1])].set_index("model")["tables"]
            columns = [f"k={shot}" for shot in LEADERBOARD_SHOTS] + [ALL_SHOTS]
            best = {column: wide[column].max(skipna=True) for column in columns}
            lines.extend([
                f"## {ELO_BENCHMARK_TITLES[benchmark]} Elo, {ELO_SCOPE_TITLES[scope]}", "",
                f"Bradley-Terry rating over per-task-table pairwise outcomes on each table's {metric_line}"
                "Ties count half a game; one virtual tied game per pair keeps ",
                f"a perfect record finite. Every model plays every other model, LLMs included. "
                f"Anchor: the mean of {anchors} is 1000. On classification, XGBoost, LightGBM and "
                "CatBoost use the tuned few-shot settings. Each dataset's ",
                "splits share one unit of weight. A model is rated on the tables it ran; the ",
                f"last column counts them at k={SHOTS[-1]}. The pooled column fits k="
                + ", ".join(str(shot) for shot in SHOTS)
                + ", the shots the whole board ran; k=64 is scored per shot only. Cells report "
                + f"Elo [95% dataset-cluster bootstrap interval], using {bootstrap} replicates.", "",
                "| Model | Artifact model label | " + " | ".join(columns)
                + f" | tables (k={SHOTS[-1]}) |",
                "|---|---|" + "---:|" * (len(columns) + 1),
            ])
            for model in models_for(frame):
                if model not in wide.index:
                    continue
                cells = []
                for column in columns:
                    value = wide.loc[model, column]
                    if pd.isna(value):
                        cells.append("")
                        continue
                    low = bounds["elo_lo"].get(column, pd.Series(dtype=float)).get(model)
                    high = bounds["elo_hi"].get(column, pd.Series(dtype=float)).get(model)
                    interval = (
                        f" [{low:.0f}, {high:.0f}]"
                        if low is not None and high is not None
                        and not pd.isna(low) and not pd.isna(high)
                        else ""
                    )
                    text = f"{value:.0f}{interval}"
                    cells.append(f"**{text}**" if value == best[column] else text)
                tables = coverage.get(model)
                cells.append("" if tables is None or pd.isna(tables) else f"{int(tables)}")
                lines.append(
                    f"| {display_name(model)} | `{model}` | " + " | ".join(cells) + " |"
                )
            lines.append("")
    return "\n".join(lines)


#: The anonymization arms, in the order the semantics are removed. Each is a
#: separate suite on the same episodes; no baseline has been scored on them, so
#: they cannot enter the per-benchmark tables or the Elo and are reported as a
#: paired comparison against the same model's semantic result.
ANONYMIZATION_ARMS = (
    ("beyondarena", "semantic"),
    ("beyondarena-structural", "column names stripped"),
    ("beyondarena-names-target", "column and target names stripped"),
    ("beyondarena-values-classes", "cell values and class labels stripped, names kept"),
    ("beyondarena-anonymized", "everything stripped"),
)
ANONYMIZATION_METRICS = (("protocol_roc_auc", "binary ROC AUC"), ("protocol_log_loss", "multiclass log loss"))


def anonymization_results(results_root: Path) -> dict[str, dict[str, dict[int, dict]]]:
    """{model_label: {arm: {shot: summaries}}} from every aggregation under results/.

    Read from the aggregation artifacts rather than the tidy frame: the frame
    carries per-table rows, and the arm comparison wants the dataset-clustered
    means and intervals the aggregation already computed.
    """

    found: dict[str, dict[str, dict[int, dict]]] = {}
    arms = {arm for arm, _ in ANONYMIZATION_ARMS}
    for path in sorted((results_root / "aggregations").rglob("aggregation/aggregation.json")):
        parts = path.parts
        try:
            arm = parts[-4]
            shot = int(parts[-3].removeprefix("k"))
        except (IndexError, ValueError):
            continue
        if arm not in arms or parts[-5] != "evaluations":
            continue
        payload = json.loads(path.read_text())
        label = payload.get("config", {}).get("model_label") or payload.get("model_label")
        if not label:
            continue
        found.setdefault(str(label), {}).setdefault(arm, {})[shot] = payload["summaries"]
    # Only models with at least one anonymized arm belong in this section.
    return {label: arms_ for label, arms_ in found.items() if set(arms_) - {"beyondarena"}}


def anonymization_markdown(results_root: Path) -> str:
    """One table per model with anonymized results: arms as rows, k as columns."""

    lines: list[str] = []
    for label, arms in anonymization_results(results_root).items():
        lines += [f"## Anonymization arms, {display_name(label)}", "",
                  f"`{label}`. The same task tables and episodes, with the semantic text "
                  "removed one axis at a time; dataset-clustered means. A blank cell has "
                  "not been evaluated yet.", ""]
        for metric, title in ANONYMIZATION_METRICS:
            lines += [f"### {title}", "",
                      "| Arm | " + " | ".join(f"k={shot}" for shot in SHOTS) + " |",
                      "|---|" + "---:|" * len(SHOTS)]
            for arm, description in ANONYMIZATION_ARMS:
                if arm not in arms:
                    continue
                cells = []
                for shot in SHOTS:
                    summary = arms[arm].get(shot, {}).get(metric)
                    cells.append("" if not summary else f"{summary['mean']:.4f}")
                lines.append(f"| {description} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def write_classification_markdown(
    frame: pd.DataFrame, output: Path, results_root: Path | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    text = classification_markdown(frame)
    if results_root is not None:
        extra = anonymization_markdown(results_root)
        if extra:
            text = text.rstrip("\n") + "\n\n" + extra
    output.write_text(text + "\n")


def legend_order(summary: pd.DataFrame, *, higher_is_better: bool) -> list[str]:
    """Return the legend labels from the strongest model to the weakest.

    The rank is the plotted value at k=4 on one panel. A model with no k=4
    cell goes after the ranked models, in order of its value at the smallest
    k it has. Models that are not in ``summary`` go last.
    """

    scores: dict[str, float | None] = {}
    fallback: dict[str, float | None] = {}
    if summary.empty:
        return []
    for model, rows in summary.sort_values("shot").groupby("model", sort=False):
        label = display_name(model)
        at_four = rows.loc[rows["shot"].eq(4), "mean"]
        score = float(at_four.iloc[0]) if not at_four.empty else None
        # Two models with one display name keep the score of the first.
        if scores.get(label) is None:
            scores[label] = score
        if fallback.get(label) is None:
            fallback[label] = float(rows["mean"].iloc[0])
    return strongest_first(scores, higher_is_better=higher_is_better, fallback=fallback)


def plot_leaderboard(
    frame: pd.DataFrame,
    output: Path,
    *,
    dpi: int = 220,
    normalized: bool = False,
    include_regression: bool = False,
    include_llmtabbench: bool = False,
    exclude_models: tuple[str, ...] = (),
) -> None:
    """Draw the leaderboard; ``exclude_models`` drops reference systems whose
    distance from the field would compress every other line into a band."""

    import matplotlib.pyplot as plt

    panels = panels_for(
        include_regression=include_regression,
        include_llmtabbench=include_llmtabbench,
    )
    summarize = minmax_cell_summary if normalized else complete_cell_summary
    summaries = {panel: summarize(frame, panel) for panel in panels}
    if all(summary.empty for summary in summaries.values()):
        raise ValueError("no exact baseline cells were found under the results root")

    rows, columns = (2, 2) if len(panels) == 4 else (1, len(panels))
    fig, axes = plt.subplots(
        rows, columns, figsize=(7.5 * columns, 5 * rows), constrained_layout=True,
    )
    flat_axes = np.asarray(axes).reshape(-1)
    for axis, panel in zip(flat_axes, panels, strict=True):
        summary = summaries[panel]
        for model in drawable(models_for(frame)):
            if model in exclude_models:
                continue
            values = summary[summary["model"].eq(model)].sort_values("shot")
            if values.empty:
                continue
            yerr = np.vstack((values["mean"] - values["lo"], values["hi"] - values["mean"]))
            style = model_style(model)
            # A lone cell has no line, so it keeps a plain circle.
            style["marker"] = marker(style["marker"]) or ("o" if len(values) == 1 else "")
            axis.errorbar(
                values["shot"], values["mean"], yerr=yerr if SHOW_INTERVALS else None,
                linewidth=2, capsize=3, markersize=7,
                color=model_color(model), label=display_name(model),
                **style,
            )
        axis.set_title(panel.title, fontweight="bold")
        axis.set_xlabel("Support examples (k)")
        axis.set_ylabel("Min-max score ↑" if normalized else panel.ylabel)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LEADERBOARD_SHOTS)
        axis.set_xticklabels([str(shot) for shot in LEADERBOARD_SHOTS])
        axis.grid(axis="y", alpha=0.25)
        if normalized:
            axis.set_ylim(-0.03, 1.03)
        elif panel.metric == "roc_auc" and axis.get_ylim()[0] < 0.55:
            # Chance is drawn only when the axis already reaches it; otherwise
            # the line would stretch the axis without a model near it.
            axis.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.45)
        if summary.empty:
            axis.text(0.5, 0.5, "No complete cells", ha="center", va="center",
                      transform=axis.transAxes)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    # A model may be absent from the first panel but present elsewhere.
    by_label = dict(zip(labels, handles, strict=True))
    for axis in flat_axes[1:]:
        panel_handles, panel_labels = axis.get_legend_handles_labels()
        by_label.update(zip(panel_labels, panel_handles, strict=True))
    order = legend_order(
        summaries[panels[0]], higher_is_better=normalized or not panels[0].lower_is_better,
    )
    legend_handles, legend_labels = ordered_legend(
        list(by_label.values()), list(by_label.keys()), order, ncol=3,
    )
    fig.legend(
        legend_handles, legend_labels, loc="outside lower center",
        ncol=3, frameon=False,
    )
    means = "means with 95% intervals" if SHOW_INTERVALS else "means"
    if normalized:
        subtitle = (
            "Min-max within each dataset and k (1 = best, 0 = worst); "
            f"{means}; incomplete cells omitted"
        )
    else:
        spread = "median and IQR" if SHOW_INTERVALS else "medians"
        interval = (
            f"{means}; regression uses {spread}"
            if include_regression else means
        )
        subtitle = f"Dataset {interval}; incomplete cells omitted"
    fig.suptitle(
        f"TabGym baseline leaderboard{' — min-max normalized' if normalized else ''}\n"
        f"{subtitle}", fontsize=16, fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, format="jpg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--output", type=Path, default=None,
        help="default <results>/figures/cross-suite/leaderboard/baseline-leaderboard.jpg",
    )
    parser.add_argument(
        "--normalized-output", type=Path, default=None,
        help="default <results>/figures/cross-suite/leaderboard/baseline-leaderboard-minmax.jpg",
    )
    parser.add_argument(
        "--include-regression", action="store_true",
        help="add the BeyondArena regression panel",
    )
    parser.add_argument(
        "--include-llmtabbench", action="store_true",
        help="add the LLMTabBench classification panel",
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--focused-output", type=Path, default=None,
        help="the raw-metric figure without the reference systems in --focused-exclude; default "
             "<results>/figures/cross-suite/leaderboard/baseline-leaderboard-classification-focused.jpg",
    )
    parser.add_argument(
        "--focused-exclude", nargs="+", default=["majority", *UNTRAINED_MODELS],
        help="models left out of the focused figure",
    )
    parser.add_argument(
        "--markdown-output", type=Path, default=CLASSIFICATION_MARKDOWN,
    )
    parser.add_argument("--markdown-only", action="store_true")
    args = parser.parse_args()
    args.output = output_path(args.output, "baseline-leaderboard.jpg", args.results)
    args.normalized_output = output_path(args.normalized_output, "baseline-leaderboard-minmax.jpg", args.results)
    args.focused_output = output_path(
        args.focused_output, "baseline-leaderboard-classification-focused.jpg", args.results)
    frame = load_results(args.results)
    write_classification_markdown(frame, args.markdown_output, results_root=args.results)
    if args.markdown_only:
        print(f"wrote {args.markdown_output.resolve()}")
        return 0
    options = {
        "include_regression": args.include_regression,
        "include_llmtabbench": args.include_llmtabbench,
    }
    plot_leaderboard(frame, args.output, dpi=args.dpi, **options)
    plot_leaderboard(
        frame, args.normalized_output, dpi=args.dpi, normalized=True, **options,
    )
    plot_leaderboard(
        frame, args.focused_output, dpi=args.dpi,
        exclude_models=tuple(args.focused_exclude), **options,
    )
    print(f"wrote {args.output.resolve()}")
    print(f"wrote {args.normalized_output.resolve()}")
    print(f"wrote {args.focused_output.resolve()}")
    print(f"wrote {args.markdown_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
