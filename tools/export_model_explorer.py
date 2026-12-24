"""Export the data of the interactive model explorer page.

The page plots a y metric (Elo or ROC AUC) against an x axis (support size k,
model parameters or training tables) for the models the reader selects. This
script writes the one JSON file that the page embeds.

Every LLM point is a 64k-budget cell (the ``budget64k`` arm), entered into the
suite's fit as ``<model> @ budget64k`` against the baselines fitted on the
full support, as ``figures/plot_model_size_ladder.py`` does. TabPFN v3.5 fitted
on the whole train split (``tabpfnv3p5-full``) is a reference, not a player,
and so is Causilo 1.5 on the whole train split (``causilo-full``, k=256 only):
``reference_rows`` rates each in a side fit that adds it to the main players,
classification and regression, so the main ratings do not see it. The page
lists it with the tabular baselines. Where a model
has a real-target cell, that cell is its 64k cell, and the plain 64k cell
(the prompt says "target" for every table) is the ``removed-target`` arm
(``promote_real_target``). The API models
(Gemini, Jev) take their 64k cell at each k where they have one and
their plain cell at the other k. TabuLa-8B does the same with its
real-target cells, which exist at k=4..32, its whole range. Each benchmark
has one joint Elo fit over every exported player at each k.

The absolute Elo (``eloAbs``) is one fit per benchmark and split in which every
(model, k) is a player and players meet across k
(``tabgym.leaderboard.rating_table.absolute_elo_bootstrap``). Its curves over k
share one origin, so a rise means a gain against the whole board.

BeyondArena and the aggregate also have one fit on the text tables only and
one on the other tables (``plot_elo_vs_k.py --datasets``). The aggregate here
also holds the binned MulTaBench regression tables as classification tables
(``with_binned_multabench``); the paper's aggregate does not.

The Effects view reads evaluation-condition arms (schema cards, anonymization,
removed text or numbers, label tests, support bagging). Each arm cell is
paired with the same model's plain cell: a 64k arm with the 64k cell, inside a
fit of the 64k players, and a 16k arm with the 16k cell, inside a fit of the
plain players. The Elo change and its 95% interval come from the same bootstrap
replicates; the ROC AUC change is the mean paired difference over the datasets
that both cells scored, with a dataset bootstrap.

The Bagging view (``bagAbs``) reads one absolute fit per suite in which the
support bags of each bagged model play with every 64k player
(``bagging_rows``), so a bag at k=128 and a single prompt at any k share one
scale.

Regression has its own fits (``regression_block``), with the same 64k players
as classification; the second metric is the mean over datasets of R² floored
at -1 per table.

The task ``all`` has one fit per board over the classification and the
regression tables together (``all_tasks_fit``). A model is one player on both
task types, and the two runs of a post-trained LLM play as one player
(``paired_models``). The rows name only the players with both task types at a k.

ROC AUC is exported per (model, k, dataset), the split mean of the protocol
score, with a text-table flag, so that the page can average over the datasets
that all selected models scored.

The Models view can add a prompt-card line to a model that has card cells
(``card_rows``): the Gemini schema card or the v3 self-written card. A card
player ``card:<card>:<model>`` comes from a fit that adds the card players to
the main players of each benchmark and split. Each memorized-datasets fit
(``eloClean``, ``eloUnknown``, ``eloSubset`` and their absolute twins) has a
card fit of its own, so the card lines show under every Datasets option.
A model with full-context cells has a second player, ``64k:<model>``
(``fullctx_players``): its own player has the full-context cells (262,000-token
prompts, the reported budget) in place of its truncated 64k rows, and the 64k
player keeps the truncated 64k rows for comparison. The page draws the 64k
player like a prompt-card line, with the card kind ``budget64k``.
The untruncated fits (``eloUntrunc``, ``eloAbsUntrunc``) leave out, for every
player, each (table, k) game whose 64k prompts lost support rows
(``drop_truncated``, list in ``tabgym.leaderboard.truncated_prompts``); a regression
board also rates its answer-format players. ``truncGroups``
names the datasets with a truncated table at each k, for the metric axis.
The LLM + TabPFN v3.5 ensembles (``tools/explorer_ensemble.py``) have one
player per slider weight, ``ens:<model>@<weight>``, rated in its own fit per
benchmark and split (``ensemble_rows``), per k and absolute. The page shows
them as one player per LLM, ``ens:<model>``, at the slider's weight.
The k-mix-128 models blend their real-target predictions
(``EXPLORER_ENSEMBLES``), the other models their plain 64k predictions.

The Blend view (``blendElo``, ``blendAbs``, ``blendPartners``) reads one more
fit per benchmark and split in which the ensembles at every weight play
together with every other player, so the weights of one partner compare
directly. Its partners are the LLMs above and the controls of
``tools/ensemble_controls.py`` (TabICL, ConTextTab, tuned CatBoost, the 9B LLM
on the anonymized and structural prompts, the 9B model before SFT). Weight 1
is the partner itself and weight 0 is TabPFN v3.5.

With ``--html PATH`` the script also writes the page itself (the template
``tools/model_explorer.template.html``) and its data, ``data.gz.txt`` in the
same directory, as base64 text. The page loads the data file when it opens, so publish both.

The fits are independent tasks that run in forked workers (``--jobs``, by
default half of the cores). Each task reads a frame that holds only the four
metrics of ``FIT_METRICS`` and only the labels of its board (``fit_rows``,
``board_rows``). The output does not depend on ``--jobs``.

Usage: python tools/export_model_explorer.py [--output PATH] [--html PATH] [--bootstrap N] [--light [PREVIOUS]] [--jobs N]
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import base64
import gzip
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tools import explorer_store
from tools.audit_final_matrix import FOUNDATIONS, GBDTS, LEADERBOARD_SHOTS, load_results
from tools.explorer_ensemble import WEIGHTS as ENSEMBLE_WEIGHTS, available as available_ensembles
from tools.explorer_ensemble import EXPLORER_ENSEMBLES, REAL_TARGET_ENSEMBLES, promote_real_target as promote_ensemble_rows
from tools.explorer_ensemble import PREFIX as ENSEMBLE_PREFIX, frame_at as ensemble_frame_at, virtual
from tools.ensemble_controls import LLM_RUNS as CONTROL_LLMS, PARTNERS as ALL_PARTNERS, SOLO_PLAYERS
from tools.ensemble_controls import frame_at as control_frame_at
from figures.plot_elo_vs_k import ARM_SEPARATOR, base_model, fold_arm, restore_full_support
from tabgym.data.text_tables import is_text_table
from tabgym.benchmark.protocols import AGGREGATE, is_aggregate
from tabgym.leaderboard.aggregate_suites import AGGREGATE_SUITES, pool_suites
from tabgym.leaderboard.rating_table import absolute_elo_bootstrap, elo_bootstrap, elo_table, protocol_scores, subset_elo_tables
from figures.plot_scale_ladder import ARM_RUNG_ALIASES
from figures.plot_baseline_leaderboard import (
    API_MODELS, ELO_ANCHOR_MODELS, FULL_DATASET_MODEL, UNTRAINED_MODELS, display_name, scale_label, scale_size_of,
    size_label,
)

ARM = "budget64k"
#: The k axis of the page: the leaderboard shots and k=256, where the 27B
#: k-mix-to-256 has full-context cells (``full_context_rows``).
EXPLORER_SHOTS = (*LEADERBOARD_SHOTS, 256)
#: The k axis of the absolute Elo: k=0 (a prompt with no labeled rows) and the
#: k of the page. At k=0 only LLMs play, so a fit of k=0 alone has no anchor;
#: the absolute fit rates each (model, k) on one scale, and a k=0 player meets
#: the players of the other k on the same tables. The per-k fits keep
#: EXPLORER_SHOTS.
ABSOLUTE_SHOTS = (0, *EXPLORER_SHOTS)
#: Suites of the full-context labels.
_FULL_CONTEXT_SUITES = r"(beyondarena|strable|multabench|multabench-binned|multabench-cls-binned)"
#: Labels of the full-context cells that are a whole cell of a model at one k
#: (budget 262,000 prompt tokens): ``-cls`` (k=128 and k=256, 2 draws),
#: ``-reg-pNN`` (the parts of k=256 regression, 2 draws) and ``-rest`` (the
#: tasks that the 64k budget did not cut, from the 64k shared render). Group 2
#: is the readout infix and group 3 the ``-v2`` of the STRABLE renders.
FULL_CONTEXT_LLM = re.compile(
    rf"^{_FULL_CONTEXT_SUITES}-shared\d+-(bins100-expected-)?real-target(-v2)?"
    r"-budget256k-(?:cls|reg-p\d+|rest)$")
#: Labels of the full-context cells of single tasks: ``-trunc[-pNN]`` holds the
#: tasks whose 64k prompts lost support rows, ``-wide[-pNN]`` the too-wide
#: datasets (``tabgym.leaderboard.wide_tables``) with all k rows. Groups as in
#: ``FULL_CONTEXT_LLM``.
TRUNCATED_TASKS_LLM = re.compile(
    rf"^{_FULL_CONTEXT_SUITES}-shared\d+-(bins100-expected-)?real-target(-v2)?"
    r"-budget256k-(?:trunc|wide)(?:-p\d+)?$")


def full_context_target(parts):
    """The 64k real-target label of each full-context label in ``parts``.

    ``parts`` holds the groups of ``FULL_CONTEXT_LLM`` or ``TRUNCATED_TASKS_LLM``.
    A regression readout cell of STRABLE keeps the ``-v2`` of its render
    (``TRANSFORM_NAME_V2``); a classification cell takes the plain label."""

    arm = parts[1].fillna("")
    v2 = parts[2].fillna("").where(arm.ne(""), "")
    return parts[0] + "-" + arm + "real-target" + v2 + BUDGET_SUFFIX


#: The fitted baselines on the episodes of those cells, by corpus root.
FULL_CONTEXT_BASELINES = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts")) \
    / "episode-baselines-fullctx"
FULL_CONTEXT_CORPORA = {
    "beyondarena-core-shared2-real-target-budget256k": "beyondarena",
    "strable-core-shared2-real-target-v2-budget256k": "strable",
    "multabench-full-shared2-real-target-budget256k": "multabench-full",
    "multabench-core-shared2-real-target-budget256k": "multabench",
}
#: The regression episodes of k=256 are in parts (``<root>/k256-reg-bins100-pNN``),
#: one baseline cell per part: ``<root>-k256-reg-bins100-pNN-reg-<model>.json``.
FULL_CONTEXT_REGRESSION_PART = re.compile(r"^(?P<corpus>.+)-k256-reg-bins100-p\d+-reg-.+\.json$")
#: The fitted baselines with no plain cell. Each plays at k <= 128 with its
#: cells on the shared-support episodes of the full-context set
#: (``<suite>-<core|full>-shared<S>-real-target[-v2]-budget64k-k<k>-<cls|5digit-qwen35-reg>-<model>.json``),
#: with the draws of ``SHARED_ONLY_DRAWS``: the reported counts of that set.
SHARED_ONLY_BASELINES = ("causilo",)
SHARED_ONLY_DRAWS = {
    "classification": {4: 8, 8: 8, 16: 8, 32: 8, 64: 4, 128: 4},
    "regression": {4: 8, 8: 8, 16: 8, 32: 8, 64: 8, 128: 8},
}
SHARED_ONLY_CELL = re.compile(
    r"^(?P<suite>beyondarena|strable|multabench)-(?P<corpus>core|full)-shared(?P<draws>\d+)-real-target(?:-v2)?"
    r"-budget64k-k(?P<k>\d+)-(?P<task>cls|5digit-qwen35-reg)-(?P<model>.+)\.json$")
#: The control partners of the Blend view (the LLMs with ensemble inputs are partners already).
CONTROLS = {p: v for p, v in ALL_PARTNERS.items() if p not in CONTROL_LLMS}
CONTROL_SOLO = {p: SOLO_PLAYERS[p] for p in CONTROLS if p in SOLO_PLAYERS}
IMAGE = "multabench-image"
#: ``multabench-cls-binned`` pools the native MulTaBench classification tables
#: with the regression tables cut into 4 train-quantile bins.
#: ``multabench-image`` is the image half of MulTaBench, a board of its own that
#: joins no pooled fit; its baselines read DINOv3 image features.
BENCHMARKS = ("beyondarena", "strable", "multabench", AGGREGATE, "multabench-cls-binned", IMAGE)
#: Dataset subsets with a fit of their own: every dataset, the text tables
#: (upstream ``has_text`` on BeyondArena; all of STRABLE and MulTaBench) and the
#: others. Only BeyondArena and the aggregate have both kinds.
SPLITS = ("all", "text", "no-text")
SPLIT_BENCHMARKS = ("beyondarena", AGGREGATE)
#: ``mean`` and ``median`` are the regression constants: the support mean and
#: the support median, which read no feature.
#: The GBDTs tuned on each support set as TabSTAR tunes them (``<model>-opt``,
#: ``tabgym/benchmark/gbdt_inner_cv.py``). They have cells at k=256 only, and
#: they are players of their own beside the default and few-shot-tuned GBDTs.
OPT_GBDTS = ("xgb-opt", "light-opt", "cat-opt")
BASELINES = ("majority", "mean", "median", "logreg", "realmlp", *GBDTS, *OPT_GBDTS, *FOUNDATIONS)
#: The full-data references: TabPFN v3.5 and Causilo 1.5 fitted on each task's
#: whole train split (``episode_baselines.py --full-train``), scored on the
#: query rows of each k. Causilo has these cells at k=256 only. A reference is
#: not a few-shot method, so it is no player of the main fit;
#: ``reference_rows`` rates it in a side fit, as ``card_rows`` rates the cards.
CAUSILO_FULL = "causilo-full"
#: Causilo 1.5, TabICLv2 and Kumo Tabular with the TILE or CASE text features in place of e5.
#: Their cells
#: are in their own directory, which only this export and the report fit read.
TEXT_INTERFACE_NAMES = {"causilo": "Causilo 1.5", "icl": "TabICLv2", "kumo": "Kumo Tabular", "limix2": "LiMiX-2",
                        "realmlp-tuned": "RealMLP (tuned)"}
#: The LiMiX-2 cells with its other two text inputs, in the same directory: the e5
#: features of the other baselines, and each text column as strings for its own encoder.
#: `realmlp-tuned` is RealMLP with the few-shot settings of `realmlp_fewshot_params.json`
#: and the e5 features; it is a player of its own beside the default `realmlp`.
TEXT_INPUT_NAMES = {"limix2": "LiMiX-2, e5 text features", "limix2-raw": "LiMiX-2, raw text",
                    "realmlp-tuned": "RealMLP (tuned), e5 text features"}
TEXT_INTERFACE_MODELS = (*(f"{model}-{kind}" for model in TEXT_INTERFACE_NAMES for kind in ("tile", "case")),
                         *TEXT_INPUT_NAMES)
REFERENCES = (FULL_DATASET_MODEL, CAUSILO_FULL, *TEXT_INTERFACE_MODELS)
#: Other tabular LLMs scored on their own native prompt, with the largest k they
#: enter at: TabuLa-8B's context drops episodes from k=64, so the paper draws it
#: up to k=32 (Table 1 shows no TabuLa value at k>=64). TabSieve-8B was trained
#: with at most 32 rows and is scored at k=4..32 only. TabXLLM-8B has a context of
#: 32,768 tokens and is scored at k=0..32.
EXTERNAL = {"tabula8b-native-v1": 32, "tabsieve-8b-native": 32, "tabxllm-8b-native": 32}
EXTERNAL_NAMES = {"tabula8b-native-v1": "TabuLa-8B", "tabsieve-8b-native": "TabSieve-8B",
                  "tabxllm-8b-native": "TabXLLM-8B"}
#: Runs left out: support-bagging reads of one checkpoint, the schema-card
#: run, and the small SFT evidence runs other than the 16k rung.
SKIPPED = re.compile(r"-(bag32|cat2x32)|schema-card|sft-evidence-v1-(?!diverse-15977-s20261001$)")
TABLES = re.compile(r"-(\d+)-(?:tables|episodes)-")
PARAMETERS = re.compile(r"(?:^|[-_])(?:qwen3?\.?5?-?|llama3?\.?1?-?)?(\d+(?:\.\d+)?)b(?:[-_]|$)")


def skipped(model: str) -> bool:
    return SKIPPED.search(model) is not None


#: Models scored with and without their self-generated description (Qwen 3.5 27B, v3, 512 tokens), and with the
#: self-generated description of another table, on one design: k=0 on the 64k render, k>=4 on the 256k renders with
#: two shared draws. Each gets a copy with these cells only, under an id that ``SKIPPED`` leaves out of the board
#: views, so the Effects view pairs each arm with the standard prompt on matched cells.
MATCHED_CARD_MODELS = {
    "qwen35-27b-k256cont-k512-k900-continuation-batch2-6000-steps-d763956d":
        "qwen35-27b-k256cont-k512-k900-continuation-batch2-6000-steps-d763956d-shared2-schema-card",
}
#: The card arms of ``MATCHED_CARD_MODELS``: the description of the table itself, and of another table.
MATCHED_CARD_ARMS = ("self-card-qwen35-27b-cap512-v3", "self-card-qwen35-27b-cap512-v3-shuffled")
_MATCHED_ARM = {arm: re.compile(rf"^(.*?)-{re.escape(arm)}(?:-shared2)?-real-target(?:-v2)?-budget(?:64k|256k-cls)$")
                for arm in MATCHED_CARD_ARMS}
_MATCHED_NONE = re.compile(r"^(beyondarena|strable|multabench|multabench-binned|multabench-cls-binned)"
                           r"(?:-shared2)?-real-target(?:-v2)?-budget(?:64k|256k-cls)$")


def matched_card_rows(frame):
    """``frame`` plus the copy of each model of ``MATCHED_CARD_MODELS`` (see there).

    The copy keeps the card cells of an arm of ``MATCHED_CARD_ARMS`` at a (label, k) only where the plain cell and
    the card cell are both complete, and the plain cell where at least one arm has a card cell. Its labels are the
    64k real-target labels, so ``promote_real_target`` makes the card cells the arms of ``MATCHED_CARD_ARMS``. The
    model itself gets the card cells of the first arm, for its card line in the Models view."""

    def relabel(label):
        for arm, pattern in _MATCHED_ARM.items():
            if match := pattern.match(label):
                return f"{match.group(1)}-{arm}-real-target-budget64k"
        match = _MATCHED_NONE.match(label)
        return f"{match.group(1)}-real-target-budget64k" if match else None

    def plain_of(label):
        for arm in MATCHED_CARD_ARMS:
            label = label.replace(f"-{arm}-real-target-budget64k", "-real-target-budget64k")
        return label

    copies = []
    for model, copy in MATCHED_CARD_MODELS.items():
        own = frame[frame["model"].astype(str).eq(model)]
        own = own.assign(benchmark=own["benchmark"].astype(str).map(relabel), model=copy).dropna(subset=["benchmark"])
        keys = set(zip(own["benchmark"], own["shot"]))
        paired = {(plain_of(label), k) for label, k in keys if plain_of(label) != label and (plain_of(label), k) in keys}
        keep = [(plain_of(label), k) in paired and (plain_of(label) != label or (label, k) in paired)
                for label, k in zip(own["benchmark"], own["shot"])]
        copies.append(own[keep])
        # The model's own description cells also go under the card label, so that its board player gets the
        # self-generated description line of the Models view (``card_rows``).
        first = own["benchmark"].str.contains(f"-{MATCHED_CARD_ARMS[0]}-real-target-")
        copies.append(own[pd.Series(keep, index=own.index) & first].assign(model=model))
    return pd.concat([frame, *copies], ignore_index=True) if copies else frame


#: Prefix of the 64k comparison players (``fullctx_players``): ``64k:<model>`` is
#: the model with its truncated 64k rows, where the model's own player has its
#: full-context cells.
FULLCTX_PREFIX = "64k:"


def inner_model(model: str) -> str:
    """The model of a 64k comparison player, or ``model`` itself."""

    return model[len(FULLCTX_PREFIX):] if model.startswith(FULLCTX_PREFIX) else model


#: The open-weight families other than Qwen, by the label prefix of their runs and cells
#: (``tools/family_ladder.py`` slugs and the ``<slug>-chat-untrained`` cells).
OTHER_FAMILY = re.compile(r"^(llama|olmo|gemma|ministral)(\d)\.?(\d)?-(e?\d+)b(?:-(instruct|it))?(?=-)")
FAMILY_NAMES = {"llama": "Llama", "olmo": "OLMo", "gemma": "Gemma", "ministral": "Ministral"}


def base_of(model: str) -> tuple[str, str, float] | None:
    """The family, the base model name (``"OLMo 3 7B Instruct"``) and the size of a non-Qwen LLM."""

    match = OTHER_FAMILY.match(inner_model(model))
    if match is None:
        return None
    family, major, minor, size, tuning = match.groups()
    version = f"{major}.{minor}" if minor else major
    name = f"{FAMILY_NAMES[family]} {version} {size.upper()}B" + (" Instruct" if tuning == "instruct" else "")
    return family, name, float(size.lstrip("e"))


def parameters_of(model: str) -> float | None:
    model = inner_model(model)
    if model in EXTERNAL:
        # Drawn as a reference line on the size and table axes, like the API models.
        return None
    if (base := base_of(model)) is not None:
        return base[2]
    if (label := size_label(model)) is not None:
        return label.parameters
    if model in ARM_RUNG_ALIASES:
        return 9.0
    match = PARAMETERS.search(model)
    return float(match.group(1)) if match else None


def tables_of(model: str) -> int | None:
    model = inner_model(model)
    if model in EXTERNAL:
        return None
    if (label := size_label(model)) is not None:
        return label.tables
    if (label := scale_label(model)) is not None:
        return scale_size_of(label)
    if model in ARM_RUNG_ALIASES:
        return ARM_RUNG_ALIASES[model]
    # A label with a table count names its tables; the older tail100 labels name a step or nothing.
    if (match := TABLES.search(model)) is not None:
        return int(match.group(1))
    if (match := TAIL100_RUN.search(model)) is not None:
        return int(match.group(1)) if match.group(1) else TAIL100_TABLES
    if model in UNTRAINED_MODELS or model.endswith(("-initialization", "-chat-untrained")):
        return 0
    return None


UNTRAINED_NAME = re.compile(r"^qwen(3\.\d)-(\d+b(?:-a\d+b)?)-(initialization|chat-untrained)$")
#: Cells of the same weights in another precision, folded into the model of the
#: full-precision cells: the FP8 Qwen3.5-122B-A10B cells (vLLM on box-a) fill
#: the k where no bf16 cell exists. The two give the same prediction on almost
#: every table (2026-11-01), so the explorer shows them as one model.
PRECISION_TWINS = {"qwen3.5-122b-a10b-fp8-chat-untrained": "qwen3.5-122b-a10b-chat-untrained"}
#: The target and source study arms, at the 1k rung (``-1000-episodes-``) and the 64k rung
#: (``target-64k-<arm>-<episodes>-episodes-``).
TARGET_ARM = re.compile(r"^qwen35-9b-(?:target-(?:(64k)-)?([a-z-]+?)|data-source-([a-z0-9-]+?))-(\d+)-episodes-")
VARIANTS = {"delta-mix": "delta mix", "kmix128": "k mix to 128", "kmix256": "k mix to 256", "lora32": "LoRA rank 32",
            "tail100": "no heavy-tailed targets", "bins100": "bins100 answers, expected-bin readout",
            "distill9b": "distilled from the 9B", "maxk512": "max k to 512", "rows-v4": "numbered rows"}
#: The regression WSD-S runs on the T4 pool without heavy-tailed targets: an
#: annealed checkpoint ``-step<N>`` has trained on N tables, the final adapter on all.
TAIL100_RUN = re.compile(r"-regression-tail100-.*-nested-wsds-.*?(?:-step(\d+))?$")
TAIL100_TABLES = 237360
#: The 27B k-mix-128 final adapter trained on, with k=256 episodes only; ``-step<N>`` is the annealed checkpoint.
K256_CONTINUATION = re.compile(r"^qwen35-27b-kmix128-k256-continuation-.*-step(\d+)$")
#: The k=256 continuation at step 12000, trained on with k=512 and k=900 episodes; the final adapter.
K512_CONTINUATION = re.compile(r"^qwen35-27b-k256cont-k512-k900-continuation-batch2-(\d+)-steps-")
#: The 2B max-k classification line: the checkpoints of training-37ef11cd (batch 1) up to 4k
#: tables, and of training-0224a072 (batch 4, length-grouped blocks) after them. 0224a072
#: starts from ``annealed/checkpoint-4000`` of 37ef11cd, so both runs get one name pattern
#: and the page draws them as one line on the Train tables axis.
MAXK512_2B_LINE = re.compile(r"^qwen35-2b-maxk512-262k-(?:gbs4-from4k-blocks-)?nested-wsds-\d+-tables-(?:37ef11cd|0224a072)$")


def name_of(model: str) -> str:
    """A short display name: base model, corpus size and what differs from the ladder recipe."""

    if model.startswith(FULLCTX_PREFIX):
        return f"{name_of(inner_model(model))}, 64k budget"
    if model in EXTERNAL_NAMES:
        return EXTERNAL_NAMES[model]
    if model == FULL_DATASET_MODEL:
        return "TabPFN v3.5, full train split"
    if model == CAUSILO_FULL:
        return "Causilo 1.5, full train split"
    if model in TEXT_INPUT_NAMES:
        return TEXT_INPUT_NAMES[model]
    if model in TEXT_INTERFACE_MODELS:
        base, kind = model.rsplit("-", 1)
        return f"{TEXT_INTERFACE_NAMES[base]}, {kind.upper()} text features"
    if (match := UNTRAINED_NAME.match(model)) is not None:
        chat = ", chat" if match.group(3) == "chat-untrained" else ""
        return f"Qwen {match.group(1)} {match.group(2).upper()} (pre-SFT{chat})"
    if (base := base_of(model)) is not None and model.endswith(("-initialization", "-chat-untrained")):
        return f"{base[1]} (pre-SFT{', chat' if model.endswith('-chat-untrained') else ''})"
    if (match := TARGET_ARM.match(model)) is not None:
        arm = f"target {match.group(2)}" if match.group(2) else f"source {match.group(3)}"
        size = "64k" if match.group(1) else f"{round(int(match.group(4)) / 1000)}k"
        return f"Qwen 3.5 9B, SFT on {size} tables ({arm.replace('-', ' ')})"
    if K512_CONTINUATION.match(model) is not None:
        return "Qwen 3.5 27B, SFT on 256k tables (k mix to 128), then k=256, then k=512 and k=900"
    if (match := K256_CONTINUATION.match(model)) is not None:
        return f"Qwen 3.5 27B, SFT on 256k tables (k mix to 128), then k=256 only to step {match.group(1)}"
    tables, parameters = tables_of(model), parameters_of(model)
    if MAXK512_2B_LINE.match(model) is not None:
        size = f"{tables / 1000:.0f}k" if tables >= 1000 else str(tables)
        return f"Qwen 3.5 2B, SFT on {size} tables (max k to 512)"
    if kind_of(model) != "finetuned" or tables is None or parameters is None:
        return display_name(model)
    notes = (["regression"] if "-regression-" in model else []) + [variant for key, variant in VARIANTS.items() if f"-{key}-" in model]
    if "-chat-" in model:
        notes.append("chat")
    if (match := re.search(r"-(\d+)-epoch-", model)) and match.group(1) != "1":
        notes.append(f"{match.group(1)} epochs")
    family = base[1] if (base := base_of(model)) is not None else f"Qwen 3.5 {parameters:g}B"
    size = f"{tables / 1000:.0f}k" if tables >= 1000 else str(tables)
    return f"{family}, SFT on {size} tables" + (f" ({', '.join(notes)})" if notes else "")


def kind_of(model: str) -> str:
    model = inner_model(model)
    if model in BASELINES:
        return "baseline"
    if model in REFERENCES:
        return "reference"
    if model in EXTERNAL:
        return "external"
    if model in API_MODELS:
        return "api"
    if tables_of(model) == 0:
        return "untrained"
    return "finetuned"


def family_of(model: str) -> str:
    model = inner_model(model)
    name = model.lower()
    if model in BASELINES or model in REFERENCES:
        return "tabular"
    if model in API_MODELS:
        return "api"
    if model in EXTERNAL:
        return "external"
    if (base := base_of(name)) is not None:
        return base[0]
    return "qwen"


#: The metrics that the fits and the views read: the protocol metric of each
#: problem kind, the ROC AUC of every classification table and the R² of every
#: regression table.
FIT_METRICS = ("roc_auc", "log_loss", "normalized_rmse", "r2")


def fit_rows(frame):
    """``frame`` without the rows of the metrics that the export does not read.

    The loader gives 28 metrics per table and the export reads 4, so the fits
    filter a frame of a fifth of the rows. A cell (benchmark, model, k, task
    type) with no row of these metrics keeps all its rows, so each rule that
    asks if a model has a cell gives the same answer as on the full frame."""

    wanted = frame["metric"].isin(FIT_METRICS).to_numpy()
    cell = frame.groupby(["benchmark", "model", "shot", "task_type"], dropna=False, sort=False).ngroup().to_numpy()
    covered = np.zeros(int(cell.max()) + 1 if len(cell) else 0, dtype=bool)
    covered[cell[wanted]] = True
    return frame[wanted | ~covered[cell]]


def board_rows(frame, benchmark):
    """The rows of ``frame`` that a fit of ``benchmark`` can read, in the same order.

    A fit reads the label ``benchmark`` and the labels ``<benchmark>-<arm>``.
    The pooled label also reads the rows of the too-wide tables of each suite
    (``restore_wide_full_k``)."""

    from tabgym.leaderboard.wide_tables import FULL_K_ARM, WIDE_FULL_K_SUFFIX

    labels = frame["benchmark"]
    wanted = {label for label in labels.dropna().unique()
              if str(label) == benchmark or str(label).startswith(f"{benchmark}-")}
    if is_aggregate(benchmark):
        wanted |= {f"{suite}{stash}" for suite in AGGREGATE_SUITES
                   for stash in (WIDE_FULL_K_SUFFIX, f"{FULL_K_ARM}{WIDE_FULL_K_SUFFIX}")}
    return frame[labels.isin(wanted).to_numpy()]


def players(frame, benchmark, keep_skipped=False):
    """The frame for one benchmark's fit and ``{player: model}``."""

    frame = restore_full_support(frame, benchmark)
    frame, arm_players = fold_arm(frame, benchmark, ARM)
    observed = set(frame.loc[frame["benchmark"].eq(benchmark), "model"].astype(str))
    chosen = {model: model for model in BASELINES if model in observed}
    for model in API_MODELS:
        frame = merge_api_cells(frame, benchmark, model)
        if model in set(frame.loc[frame["benchmark"].eq(benchmark), "model"].astype(str)):
            chosen[model] = model
    for model, max_shot in EXTERNAL.items():
        frame = merge_api_cells(frame, benchmark, model)
        rows = frame["benchmark"].eq(benchmark) & frame["model"].eq(model)
        if rows.any():
            frame = frame[~(rows & frame["shot"].gt(max_shot))]
            chosen[model] = model
    chosen.update({player: base_model(player) for player in arm_players
                   if (keep_skipped or not skipped(base_model(player))) and base_model(player) not in (*API_MODELS, *EXTERNAL)})
    return frame, chosen


def merge_api_cells(frame, benchmark, model):
    """One player for an API model or an external tabular LLM: its 64k cell at
    each k where it has one, else its plain cell.

    Gemini has 64k cells at some k only; at k <= 16 on STRABLE and MulTaBench the
    two renders are identical. TabuLa's 64k cells are its real-target cells."""

    rows = frame["benchmark"].eq(benchmark)
    arm = rows & frame["model"].eq(f"{model}{ARM_SEPARATOR}{ARM}")
    if not arm.any():
        return frame
    arm_shots = set(frame.loc[arm, "shot"])
    plain_dropped = rows & frame["model"].eq(model) & frame["shot"].isin(arm_shots)
    frame = frame[~plain_dropped].copy()
    frame.loc[frame["benchmark"].eq(benchmark) & frame["model"].eq(f"{model}{ARM_SEPARATOR}{ARM}"), "model"] = model
    return frame


def finite(value):
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 4)


BINNED = "multabench-binned"


def with_binned_multabench(frame):
    """``frame`` with the binned MulTaBench regression tables filed under MulTaBench.

    The aggregate of this explorer treats each binned regression table
    (``mt-<dataset>-q4-f<fold>``, 4 train-quantile classes) as one more
    MulTaBench classification table, scored like the other multiclass tables by
    macro one-vs-rest ROC AUC. A model without binned cells keeps its native
    MulTaBench tables and plays fewer games. The paper's aggregate
    (``tabgym.leaderboard.aggregate_suites``) does not include the binned tables."""

    labels = frame["benchmark"].astype(str)
    binned = labels.eq(BINNED) | labels.str.startswith(f"{BINNED}-")
    frame = frame.copy()
    frame.loc[binned, "benchmark"] = "multabench" + labels[binned].str.slice(len(BINNED))
    return frame


def absolute_rows(frame, split, chosen, bootstrap, task, **kwargs):
    """Rows of the absolute Elo: one fit over every (model, k) player."""

    kwargs.pop("pooled", None)
    kwargs["shots"] = ABSOLUTE_SHOTS
    table = absolute_elo_bootstrap(frame, replicates=bootstrap, **kwargs).table()
    return [[kwargs["benchmark"], split, chosen[row.model], int(row.shot), finite(row.elo),
             finite(getattr(row, "elo_lo", None)), finite(getattr(row, "elo_hi", None)), task]
            for row in table.itertuples() if row.model in chosen]


REAL_TARGET = "-real-target-budget64k"
REMOVED_TARGET = "-removed-target-budget64k"
#: Label infix of the expected-bin cells on the bins100 renders.
BINS100_EXPECTED = "-bins100-expected"
#: Regression answer-format and readout arms. Their Effects reference is the
#: model's real-target plain cell, so only their real-target cells play: an arm
#: cell on the render that says "target" would also change the target name.
REGRESSION_ARMS = ("bins100", "bins100-expected", "zscore", "mantissa", "median")
#: Label of the bins100 expected-bin cells on the STRABLE v2 renders, whose
#: task line names the stored target of a transformed table, for example
#: ``asinh(State Share)``. For a bins100-trained model this cell is the
#: real-target cell, and the v1 cell at the same k becomes the
#: ``transform-unnamed`` arm.
TRANSFORM_NAME_V2 = BINS100_EXPECTED + "-real-target-v2-budget64k"
TRANSFORM_UNNAMED = "-transform-unnamed-budget64k"


def fold_precision_twins(frame):
    """``frame`` with each lower-precision twin's cell relabeled as its model's
    cell where the model has no cell of its own (same benchmark, k and task type)."""

    keys = ["benchmark", "shot", "task_type"]
    frame = frame.copy()
    for twin, model in PRECISION_TWINS.items():
        models = frame["model"].astype(str)
        keyed = frame[keys].assign(task_type=frame["task_type"].fillna("classification"))
        own = keyed[models.eq(model).to_numpy()].drop_duplicates().assign(own=True)
        covered = keyed.merge(own, on=keys, how="left")["own"].fillna(False).to_numpy()
        is_twin = models.eq(twin).to_numpy()
        frame.loc[is_twin & ~covered, "model"] = model
        frame = frame[~(is_twin & covered)]
    return frame


#: Merged models: id to (primary model, filler model). The 27B "k mix to 256"
#: model is the k=256 continuation at annealed step 12000 where it has a cell,
#: and its k-mix-128 parent elsewhere. The
#: continuation was level with the parent at k=4 (STRABLE, MulTaBench) and k=32
#: (BeyondArena) on paired per-table tests.
MERGED_MODELS = {
    "qwen35-27b-kmix256-256000-tables-1-epoch-merged-30b10aef": (
        "qwen35-27b-kmix128-k256-continuation-36261-steps-30b10aef-step12000",
        "qwen35-27b-kmix128-256000-tables-1-epoch-2996b4a6"),
}


def fold_merged_models(frame):
    """``frame`` with each merged model of ``MERGED_MODELS``.

    The primary model's rows take the merged id, so the primary has no player of
    its own. On each benchmark where the primary has rows, a copy of the filler's
    rows fills every k and task type that the primary does not have. The filler
    keeps its own rows and its own player. A primary with a 64k comparison player
    gives the merged model the player ``64k:<merged>`` in the same way."""

    keys = ["benchmark", "shot", "task_type"]
    frame = frame.copy()
    # A primary with a 64k comparison player (``fullctx_players``) gives the merged
    # model a 64k comparison player too, filled from the filler's plain rows.
    present = set(frame["model"].astype(str).unique())
    merges = list(MERGED_MODELS.items()) + [
        (FULLCTX_PREFIX + merged, (FULLCTX_PREFIX + primary, filler))
        for merged, (primary, filler) in MERGED_MODELS.items() if FULLCTX_PREFIX + primary in present]
    for merged, (primary, filler) in merges:
        models = frame["model"].astype(str)
        keyed = frame[keys].assign(task_type=frame["task_type"].fillna("classification"))
        is_primary = models.eq(primary).to_numpy()
        own = keyed[is_primary].drop_duplicates().assign(own=True)
        covered = keyed.merge(own, on=keys, how="left")["own"].fillna(False).to_numpy()
        on_board = frame["benchmark"].isin(set(frame.loc[is_primary, "benchmark"])).to_numpy()
        fill = frame[models.eq(filler).to_numpy() & on_board & ~covered].assign(model=merged)
        frame.loc[is_primary, "model"] = merged
        frame = pd.concat([frame, fill], ignore_index=True)
    return frame


def bins100_as_real_target(frame):
    """``frame`` with the expected-bin cells of a bins100-trained model as its real-target cells.

    A model trained on bins100 answers has only bins100 cells. Its regression
    cell ``<suite>-bins100-expected-real-target-budget64k`` gets the label
    ``<suite>-real-target-budget64k``. Where the model also has a cell on the
    STRABLE v2 render (``TRANSFORM_NAME_V2``) at the same k, the v2 cell takes
    that label and the v1 cell becomes ``<suite>-transform-unnamed-budget64k``,
    an arm of the Effects view. The untrained models keep their bins100
    labels, so their bins100 cells stay arms; where an untrained model has a
    v2 cell, it takes the v1 label and the v1 cell at the same k is dropped."""

    labels = frame["benchmark"].astype(str)
    regression = frame["task_type"].eq("regression")
    trained = frame["model"].astype(str).str.contains("bins100") & regression
    untrained_v2 = ~trained & regression & labels.str.endswith(TRANSFORM_NAME_V2)
    if untrained_v2.any():
        v1_label = labels.str.replace(TRANSFORM_NAME_V2, BINS100_EXPECTED + REAL_TARGET, regex=False)
        keys = pd.Series(list(zip(frame["model"].astype(str), v1_label, frame["shot"])), index=frame.index)
        replaced = (~trained & regression & labels.str.endswith(BINS100_EXPECTED + REAL_TARGET)
                    & keys.isin(set(keys[untrained_v2])))
        frame = frame.copy()
        frame.loc[untrained_v2, "benchmark"] = v1_label[untrained_v2]
        frame = frame[~replaced]
        labels = frame["benchmark"].astype(str)
        regression = frame["task_type"].eq("regression")
        trained = frame["model"].astype(str).str.contains("bins100") & regression
    binned = trained & labels.str.endswith(BINS100_EXPECTED + REAL_TARGET)
    named = trained & labels.str.endswith(TRANSFORM_NAME_V2)
    if not (binned.any() or named.any()):
        return frame
    frame = frame.copy()
    suites = labels.str.removesuffix(BINS100_EXPECTED + REAL_TARGET).str.removesuffix(TRANSFORM_NAME_V2)
    keys = pd.Series(list(zip(frame["model"].astype(str), suites, frame["shot"])), index=frame.index)
    has_v2 = keys.isin(set(keys[named]))
    frame.loc[binned & has_v2, "benchmark"] = suites[binned & has_v2] + TRANSFORM_UNNAMED
    frame.loc[binned & ~has_v2, "benchmark"] = suites[binned & ~has_v2] + REAL_TARGET
    frame.loc[named, "benchmark"] = suites[named] + REAL_TARGET
    return frame


def promote_real_target(frame):
    """``frame`` with each real-target cell as the model's 64k cell.

    The plain renders say ``predict "target"`` for every table. Where a model has
    a real-target cell (``<suite>-real-target-budget64k``) for a suite, k and
    task type, that cell takes the label ``<suite>-budget64k`` and the plain
    cell moves to ``<suite>-removed-target-budget64k``, an arm of the Effects
    view. A model without a real-target cell there keeps its plain cell. TabuLa's
    plain cells (label ``<suite>``) move the same way. A regression arm cell of
    ``REGRESSION_ARMS`` on the render that says "target" is dropped, so its
    real-target twin is the arm. A model trained on bins100
    answers has only bins100 cells, so its expected-bin cell
    (``<suite>-bins100-expected-real-target-budget64k``) is its real-target cell
    and plays the regression baselines on the suite board; the untrained models
    keep their bins100 cells as arms."""

    labels = frame["benchmark"].astype(str)
    plain_arm = labels.str.fullmatch(rf".+-(?:{'|'.join(REGRESSION_ARMS)}){re.escape(BUDGET_SUFFIX)}")
    if plain_arm.any():
        frame = frame.loc[~(plain_arm & frame["task_type"].eq("regression"))]
        labels = frame["benchmark"].astype(str)
    frame = bins100_as_real_target(frame)
    labels = frame["benchmark"].astype(str)
    real = labels.str.endswith(REAL_TARGET)
    suites = labels.where(real, labels.str.removesuffix(BUDGET_SUFFIX)).str.removesuffix(REAL_TARGET)
    keys = ["model", "suite", "shot", "task_type"]
    keyed = frame.assign(suite=suites, task_type=frame["task_type"].fillna("classification"))
    promoted = keyed.loc[real, keys].drop_duplicates()
    # The plain cells of the external tabular LLMs carry the suite label alone.
    external = frame["model"].astype(str).isin(EXTERNAL)
    plain = (labels.eq(suites + BUDGET_SUFFIX) | (external & labels.eq(suites))) & ~real
    replaced = keyed[keys].merge(promoted.assign(hit=True), on=keys, how="left")["hit"].fillna(False).to_numpy()
    frame = frame.copy()
    frame.loc[plain & replaced, "benchmark"] = suites[plain & replaced] + REMOVED_TARGET
    frame.loc[real, "benchmark"] = suites[real] + BUDGET_SUFFIX
    return frame


#: The suites of each explorer board, per task, for the real-target flags.
BOARD_SUITES = {
    "classification": {"beyondarena": ("beyondarena",), "strable": ("strable",), "multabench": ("multabench",),
                       "multabench-cls-binned": ("multabench-cls-binned",),
                       AGGREGATE: ("beyondarena", "strable", "multabench", "multabench-binned")},
    "regression": {"beyondarena": ("beyondarena",), "strable": ("strable",), "multabench": ("multabench",),
                   AGGREGATE: ("beyondarena", "strable", "multabench")},
}


def real_target_rows(frame):
    """``[task, board, model, k]`` for each point whose cells all name the real target.

    A point is real-target when the model has a real-target cell at k in a
    suite of the board, and no suite of the board gives it a plain 64k cell
    at k instead. The page uses the rows to show only real-target points of
    the models that read the target name; it shows the tabular baselines
    always. The rows also flag the points of a card player whose card render
    has a real-target cell (``CARD_SUFFIXES``)."""

    frame = bins100_as_real_target(frame[frame["shot"].notna()])
    labels = frame["benchmark"].astype(str)
    real = labels.str.endswith(REAL_TARGET)
    suites = labels.where(real, labels.str.removesuffix(BUDGET_SUFFIX)).str.removesuffix(REAL_TARGET)
    external = frame["model"].astype(str).isin(EXTERNAL)
    plain = (labels.eq(suites + BUDGET_SUFFIX) | (external & labels.eq(suites))) & ~real
    keyed = pd.DataFrame({"task": frame["task_type"].fillna("classification").to_numpy(),
                          "suite": suites.to_numpy(), "model": frame["model"].astype(str).to_numpy(),
                          "shot": frame["shot"].astype(int).to_numpy()})
    # A cell of a card render is a point of the card player on the suite's board.
    for suffix, card in CARD_SUFFIXES.items():
        hit = keyed["suite"].str.endswith(suffix)
        keyed.loc[hit, "model"] = f"{CARD_PREFIX}{card}:" + keyed.loc[hit, "model"]
        keyed.loc[hit, "suite"] = keyed.loc[hit, "suite"].str.removesuffix(suffix)
    real_keys = set(map(tuple, keyed[real.to_numpy()].drop_duplicates().to_numpy().tolist()))
    plain_keys = set(map(tuple, keyed[plain.to_numpy()].drop_duplicates().to_numpy().tolist())) - real_keys
    rows = []
    for task, model, shot in sorted({(t, m, k) for t, _, m, k in real_keys}):
        for board, members in BOARD_SUITES[task].items():
            if (any((task, suite, model, shot) in real_keys for suite in members)
                    and not any((task, suite, model, shot) in plain_keys for suite in members)):
                rows.append([task, board, model, int(shot)])
    return rows



#: The regression boards whose points can come from a STRABLE v2 cell.
TRANSFORM_NAMED_BOARDS = ("strable", AGGREGATE)


def transform_named_rows(frame):
    """``[board, player, k]`` for each regression point whose STRABLE cell is a v2 cell.

    A v2 cell (``TRANSFORM_NAME_V2``) comes from the STRABLE render whose task
    line names the stored target of a transformed table. A model trained on
    bins100 answers plays its v2 cell as itself; an untrained model plays it
    as its format player ``fmt:bins100-expected:<model>``. The page uses the
    rows for "STRABLE v2 only", which shows only these LLM points on the
    STRABLE and aggregate regression boards."""

    regression = frame["task_type"].eq("regression") & frame["shot"].notna()
    labels = frame["benchmark"].astype(str)
    named = frame[regression & labels.eq("strable" + TRANSFORM_NAME_V2)]
    rows = set()
    for model, shot in zip(named["model"].astype(str), named["shot"].astype(int)):
        player = model if "bins100" in model else f"{FORMAT_PREFIX}bins100-expected:{model}"
        rows.update((board, player, int(shot)) for board in TRANSFORM_NAMED_BOARDS)
    return [list(row) for row in sorted(rows)]

#: The models of the Compute view: model id to (run directory under
#: ``scale-end-v1/runs``, rung end in tables or None). A rung id is a checkpoint
#: of a nested WSD-S run at the end of that rung.
COMPUTE_RUNS: dict[str, tuple[str, int | None]] = {
    "qwen35-9b-kmix128-32000-tables-1-epoch-eaccc34d": ("tables-32k-kmix128", None),
    "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac": ("tables-256k-kmix128", None),
    "qwen35-27b-kmix128-256000-tables-1-epoch-2996b4a6": ("tables-256k-kmix128-qwen35-27b", None),
    **{f"{slug}-kmix128-nested-wsds-{rung}-tables-{run_hash}": (f"tables-256k-kmix128-nested-wsds-{slug}", rung)
       for slug, run_hash, rungs in (
           ("llama32-1b-instruct", "4c06b12f", (16000, 32000, 64000, 128000, 256000)),
           ("llama32-3b-instruct", "203dd0ab", (16000, 32000, 64000, 128000, 256000)),
           ("llama31-8b-instruct", "860303e1", (16000, 32000, 64000)),
           ("olmo3-7b-instruct", "6c4be926", (16000, 32000, 64000, 128000, 256000)),
           ("olmo3.1-32b-instruct", "a8f10d93", (16000, 32000, 64000, 128000)),
           ("qwen35-2b", "68d0f377", (16000, 32000, 64000, 128000)),
           ("qwen35-4b", "02433387", (16000,)),
       ) for rung in rungs},
    "gemma4-12b-it-kmix128-nested-wsds-16000-tables-4e860258": ("tables-256k-kmix128-nested-wsds-gemma4-12b-it", 16000),
    **{f"gemma4-12b-it-kmix128-nested-wsds-lr2e-5-beta2-0.95-{rung}-tables-342c4d4e":
       ("tables-256k-kmix128-nested-wsds-gemma4-12b-it-lr2e-5-beta2-0.95", rung) for rung in (32000, 64000, 128000)},
}
#: The model id prefix (the part before ``-kmix128-``) to the id of the base model before SFT.
COMPUTE_BASES = {
    "qwen35-2b": "qwen3.5-2b-chat-untrained",
    "qwen35-4b": "qwen3.5-4b-chat-untrained",
    "qwen35-9b": "qwen3.5-9b-chat-untrained",
    "qwen35-27b": "qwen3.5-27b-chat-untrained",
    "llama32-1b-instruct": "llama3.2-1b-instruct-chat-untrained",
    "llama32-3b-instruct": "llama3.2-3b-instruct-chat-untrained",
    "llama31-8b-instruct": "llama3.1-8b-instruct-chat-untrained",
    "olmo3-7b-instruct": "olmo3-7b-instruct-chat-untrained",
    "olmo3.1-32b-instruct": "olmo3.1-32b-instruct-chat-untrained",
    "gemma4-12b-it": "gemma4-12b-it-chat-untrained",
}
#: The Hugging Face names of the Qwen prefixes, which ``family_ladder.MODELS`` does not hold.
COMPUTE_QWEN_NAMES = {"qwen35-2b": "Qwen/Qwen3.5-2B", "qwen35-4b": "Qwen/Qwen3.5-4B",
                      "qwen35-9b": "Qwen/Qwen3.5-9B", "qwen35-27b": "Qwen/Qwen3.5-27B"}
COMPUTE_RUNS_ROOT = Path(__file__).resolve().parents[1] / "results" / "aggregations" / "scale-end-v1" / "runs"
COMPUTE_SUITES = ("beyondarena-core", "strable-core")
MULTABENCH_FULL = "multabench-full" + REAL_TARGET


def compute_prefix(model: str) -> str:
    return model.split("-kmix128-", 1)[0]


def compute_hf_name(prefix: str, meta: dict) -> str | None:
    """The Hugging Face name of the base weights: from the run metadata, else from the model tables."""

    if (name := meta.get("config", {}).get("base_model_name_or_path")) is not None:
        return name
    from tools.family_ladder import MODELS
    return {model.slug: model.name for model in MODELS}.get(prefix, COMPUTE_QWEN_NAMES.get(prefix))


def compute_branched(run: str, meta: dict) -> bool:
    """True when the run started from a checkpoint of another run.

    The GPU hours of such a run do not include the steps of the other run,
    so the Compute view shows no GPU hours for it."""

    if meta.get("config", {}).get("branch_checkpoint"):
        return True
    source = meta.get("resumed_from")
    return bool(source) and Path(str(source)).parent.name != run


def compute_rows(frame, models: dict[str, dict], audits: Path, parameters: Path) -> list[dict]:
    """One row of the Compute view per model of ``COMPUTE_RUNS`` and per base model.

    A row gives the text parameter count, the trained tokens (the prefix sum to
    the rung end on a rung, 0 on a base), the prompt tokens per k (the sum over
    BeyondArena, STRABLE and the MulTaBench render that the model has cells on)
    and the GPU hours of the run (prorated by tokens on a rung). A run that
    started from a checkpoint of another run has no GPU hours
    (``compute_branched``). The audits come from ``train-<run>.json`` and
    ``prompts-<family>.json`` in ``audits``. The script skips a model with no
    train audit, no audit sum, no prefix sum at its rung or no parameter count."""

    counts = json.loads(parameters.read_text()) if parameters.exists() else {}
    full = set(frame.loc[frame["benchmark"].astype(str).eq(MULTABENCH_FULL), "model"].astype(str))
    prompt_audits: dict[str, list] = {}

    def family(model):
        return models.get(model, {}).get("family") or family_of(model)

    def prompt_tokens(model):
        if (fam := family(model)) not in prompt_audits:
            path = audits / f"prompts-{fam}.json"
            prompt_audits[fam] = json.loads(path.read_text()) if path.exists() else []
        render = "full" if model in full else "core"
        suites = (*COMPUTE_SUITES, f"multabench-{render}")
        sums: dict[str, dict[str, int]] = {}
        fallback: dict[str, dict[str, int]] = {}
        for entry in prompt_audits[fam]:
            corpus = str(entry.get("corpus", "")).rstrip("/")
            for suite in suites:
                match = re.search(rf"{re.escape(suite + REAL_TARGET)}/k(\d+)(-5digit-qwen35)?/rendered$", corpus)
                if match is not None:
                    found = fallback if match.group(2) else sums
                    found.setdefault(match.group(1), {})[suite] = int(entry["sum"])
        # A suite with no plain render at k takes its 5-digit render at k (the same prompts).
        for k, found in fallback.items():
            for suite, total in found.items():
                sums.setdefault(k, {}).setdefault(suite, total)
        tokens = {k: sum(found.values()) for k, found in sums.items() if len(found) == len(suites)}
        return dict(sorted(tokens.items(), key=lambda item: int(item[0]))), render

    rows, base_names = [], {}
    for model, (run, rung) in COMPUTE_RUNS.items():
        meta_path = COMPUTE_RUNS_ROOT / run / "stage_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        prefix = compute_prefix(model)
        name = compute_hf_name(prefix, meta)
        base_names.setdefault(COMPUTE_BASES[prefix], name)
        train = audits / f"train-{run}.json"
        audit = json.loads(train.read_text()) if train.exists() else {}
        total = int(audit.get("sum", 0))
        trained = total if rung is None else audit.get("cumulative", {}).get(str(rung))
        if not total or trained is None or name not in counts:
            print(f"compute: no audit for {model}")
            continue
        trained = int(trained)
        hours = meta.get("resources", {}).get("gpu_hours")
        if hours is not None and not compute_branched(run, meta):
            hours = float(hours) * trained / total
        else:
            hours = None
        tokens, render = prompt_tokens(model)
        rows.append({"id": model, "base": COMPUTE_BASES[prefix], "family": family(model),
                     "parameters": int(counts[name]["text"]), "trainedTokens": trained, "promptTokens": tokens,
                     "gpuHours": hours, "run": run, "multabenchRender": render})
    for base, name in base_names.items():
        if name not in counts:
            print(f"compute: no audit for {base}")
            continue
        tokens, render = prompt_tokens(base)
        rows.append({"id": base, "base": None, "family": family(base), "parameters": int(counts[name]["text"]),
                     "trainedTokens": 0, "promptTokens": tokens, "gpuHours": None, "run": None,
                     "multabenchRender": render})
    return rows


#: The prompt cards that the Models view can add to a model:
#: (label suffix of the card render, card id, name, the render names the real target).
#: The self-written cards are real-target renders; ``promote_real_target`` gives
#: their labels the plain ``-budget64k`` suffix.
CARDS = (
    ("schema-card-budget64k", "gemini", "Gemini card", False),
    ("self-card-qwen35-27b-cap512-v3-budget64k", "self-27b", "self-generated description (27B)", True),
    ("self-card-qwen35-9b-cap512-v3-budget64k", "self-9b", "self-generated description (9B)", True),
)
CARD_PREFIX = "card:"
#: Suite suffix of each card render that is not a real-target render, to its card id.
#: Where such a card has a real-target cell, ``real_target_rows`` flags that point.
CARD_SUFFIXES = {f"-{rest.removesuffix(f'-{ARM}')}": card for rest, card, _, real in CARDS if not real}


def card_players(source, benchmark, models):
    """``(frame, main players, card players, fit arguments)`` of the card fit of one board; adds each card player to ``models``."""

    fit_frame, chosen = players(source, benchmark)
    cards = {}
    for rest, card, name, real in CARDS:
        fit_frame, added = fold_arm(fit_frame, benchmark, rest)
        for player in added:
            model = base_model(player)
            if f"{model}{ARM_SEPARATOR}{ARM}" not in chosen:
                continue
            cards[player] = f"{CARD_PREFIX}{card}:{model}"
            models.setdefault(cards[player], {
                "id": cards[player], "name": f"{name_of(model)} + {name}", "kind": "card", "family": family_of(model),
                "parameters": None, "tables": None, "llm": model, "card": card, "realTarget": real,
            })
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="classification", models=(*chosen, *cards), pooled=False)
    return fit_frame, chosen, cards, kwargs


def subset_tables(fit_frame, kwargs, id_sets):
    """``(per-k table, absolute table)`` of one fit without the datasets of each id set in ``id_sets``.

    Item ``i`` has the point estimates of the fit on ``drop_known(fit_frame, ...)``
    for id set ``i``. The game arrays of the fit are made one time for all the
    sets (``rating_table.subset_elo_tables``)."""

    kwargs = {name: value for name, value in kwargs.items() if name != "pooled"}
    kwargs["shots"] = ABSOLUTE_SHOTS
    if fit_frame["dataset_group"].isna().any():
        # A row with no dataset group is a cluster of its own table; fit each set alone.
        parts = [drop_known(fit_frame, {"": ids}) for ids in id_sets]
        return [(elo_table(part, pooled=False, **kwargs), absolute_elo_bootstrap(part, **kwargs).point)
                for part in parts]
    keep = [lambda name, known=frozenset(ids): dataset_key(name) not in known for ids in id_sets]
    return subset_elo_tables(fit_frame, keep=keep, **kwargs)


def table_rows(table, benchmark, split, names, scope):
    """The Elo rows of the players in ``names`` (player to id), with the interval where the table has one."""

    return [[benchmark, split, names[row.model], int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
             finite(getattr(row, "elo_hi", None)), scope] for row in table.itertuples() if row.model in names]


def subset_rows(fit_frame, kwargs, names, benchmark, split, id_sets, scope):
    """``(Elo rows, absolute Elo rows)`` of the players in ``names`` for each id set (``subset_tables``)."""

    # The per-k fit at k=0 has no anchor (ABSOLUTE_SHOTS): only the absolute table keeps k=0.
    return [(table_rows(table[table["shot"].ne(0)], benchmark, split, names, scope),
             table_rows(absolute, benchmark, split, names, scope))
            for table, absolute in subset_tables(fit_frame, kwargs, id_sets)]


def card_rows(source, benchmark, split, bootstrap, models, memorized=None, unknown=False):
    """Elo, absolute Elo and ROC AUC rows of the models with a prompt card.

    One fit per benchmark and split over the main players plus one player
    ``card:<card>:<model>`` for each card render that a model of the main fit
    has a cell on. The page shows these players from this fit and every other
    player from the main fit, as it does for the ensembles. Adds each card
    player to ``models``.

    With ``memorized``, the fit is the memorized-datasets fit of ``clean_rows``
    with the card players added, and there are no ROC AUC rows. A card player
    has the family of its model: it loses its games on the datasets that the
    family memorized or, with ``unknown``, on every dataset in ``memorized``."""

    fit_frame, chosen, cards, kwargs = card_players(source, benchmark, models)
    if not cards:
        return [], [], []
    if memorized is not None:
        families = {**chosen, **{player: base_model(player) for player in cards}}
        fit_frame = drop_known(fit_frame, memorized) if unknown else drop_memorized(fit_frame, families, memorized)
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    elo = [[benchmark, split, cards[row.model], int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
            finite(getattr(row, "elo_hi", None)), "classification"] for row in table.itertuples() if row.model in cards]
    elo_abs = absolute_rows(fit_frame, split, cards, bootstrap, "classification", **kwargs)
    auc = []
    if split == "all" and memorized is None:
        scores = protocol_scores(fit_frame, benchmark=benchmark, shots=EXPLORER_SHOTS,
                                 scope="classification", models=tuple(cards), metric="roc_auc")
        per_dataset = scores.groupby(["model", "shot", "dataset_group"])["value"].mean().reset_index()
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        auc = [[benchmark, cards[row.model], int(row.shot), str(row.dataset_group), finite(row.value), int(flag),
                "classification"] for row, flag in zip(per_dataset.itertuples(), flags)]
    print(f"cards {benchmark}/{split}: {len(cards)} players", flush=True)
    return elo, elo_abs, auc


def reference_rows(source, benchmark, split, bootstrap, models, scope="classification"):
    """Elo, absolute Elo and metric rows of the full-data references.

    One fit per benchmark and split over the main players plus each reference
    in ``REFERENCES`` that has cells on ``benchmark``. Only the reference rows
    come out of it, so the main fit never plays a reference. Adds each
    reference to ``models``."""

    fit_frame, chosen = players(source, benchmark)
    if scope == "regression":
        chosen = {player: model for player, model in chosen.items()
                  if model != "majority" and not REGRESSION_SKIPPED.search(model)}
    observed = set(fit_frame.loc[fit_frame["benchmark"].eq(benchmark), "model"].astype(str))
    references = {model: model for model in REFERENCES if model in observed}
    if not references or not chosen:
        return [], [], []
    for model in references:
        models.setdefault(model, {
            "id": model, "name": name_of(model), "kind": kind_of(model), "family": family_of(model),
            "parameters": None, "tables": None,
        })
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope=scope, models=(*chosen, *references), pooled=False)
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    elo = [[benchmark, split, row.model, int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
            finite(getattr(row, "elo_hi", None)), scope] for row in table.itertuples() if row.model in references]
    elo_abs = absolute_rows(fit_frame, split, references, bootstrap, scope, **kwargs)
    metric = []
    if split == "all":
        per_dataset = metric_scores(fit_frame, benchmark, tuple(references), scope)
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        metric = [[benchmark, row.model, int(row.shot), str(row.dataset_group), finite(row.value), int(flag), scope]
                  for row, flag in zip(per_dataset.itertuples(), flags)]
    print(f"references {benchmark}/{split}/{scope}: {len(references)} players", flush=True)
    return elo, elo_abs, metric


#: Prefix of the answer-format players of the regression Models view.
FORMAT_PREFIX = "fmt:"


def format_fit(source, benchmark):
    """(frame, main players, ``{player: format player}``) of the answer-format fit of one board.

    The frame holds the main regression players' rows and, for each arm of
    ``REGRESSION_ARMS`` that a model of the main fit has a cell on (its
    real-target cell, see ``promote_real_target``), the rows of that cell as a
    player of its own, which the page names ``fmt:<arm>:<model>``. A pre-SFT
    model also gets its format players when it has no plain regression cell,
    so the bins100 runs have their pre-SFT point."""

    fit_frame, chosen = players(source, benchmark)
    chosen = {player: model for player, model in chosen.items()
              if model != "majority" and not REGRESSION_SKIPPED.search(model)}
    formats = {}
    if not chosen:
        return fit_frame, chosen, formats
    for arm in REGRESSION_ARMS:
        fit_frame, added = fold_arm(fit_frame, benchmark, f"{arm}{BUDGET_SUFFIX}")
        for player in added:
            model = base_model(player)
            if (f"{model}{ARM_SEPARATOR}{ARM}" not in chosen and model not in chosen
                    and (kind_of(model) != "untrained" or skipped(model))):
                continue
            formats[player] = f"{FORMAT_PREFIX}{arm}:{model}"
    return fit_frame, chosen, formats


def format_rows(source, benchmark, split, bootstrap, models):
    """Elo, absolute Elo and R² rows of the regression answer-format players.

    One fit per benchmark and split over the players of ``format_fit``. The
    page's Answer format choice shows the format players in place of their
    models. Adds each format player to ``models``."""

    fit_frame, chosen, formats = format_fit(source, benchmark)
    if not formats:
        return [], [], []
    for player, name in formats.items():
        model, arm = base_model(player), name[len(FORMAT_PREFIX):].split(":", 1)[0]
        models.setdefault(name, {
            "id": name, "name": f"{name_of(model)}, {ARMS[arm][1]}", "kind": "format",
            "family": family_of(model), "parameters": None, "tables": None, "llm": model, "format": arm,
        })
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="regression", models=(*chosen, *formats), pooled=False)
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    elo = [[benchmark, split, formats[row.model], int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
            finite(getattr(row, "elo_hi", None)), "regression"] for row in table.itertuples() if row.model in formats]
    elo_abs = absolute_rows(fit_frame, split, formats, bootstrap, "regression", **kwargs)
    metric = []
    if split == "all":
        per_dataset = metric_scores(fit_frame, benchmark, tuple(formats), "regression")
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        metric = [[benchmark, formats[row.model], int(row.shot), str(row.dataset_group), finite(row.value), int(flag),
                   "regression"] for row, flag in zip(per_dataset.itertuples(), flags)]
    print(f"formats {benchmark}/{split}: {len(formats)} players", flush=True)
    return elo, elo_abs, metric


def format_clean_rows(source, benchmark, split, bootstrap, memorized, unknown=False, truncated=False):
    """``clean_rows`` for the answer-format players: each format player loses the games
    of its model's family on the datasets that family memorized (with ``unknown``, every
    player loses every dataset that a family in ``memorized`` memorized; with ``truncated``,
    every player loses the truncated games of ``drop_truncated`` and ``memorized`` is unused)."""

    fit_frame, chosen, formats = format_fit(source, benchmark)
    if not formats:
        return [], []
    families = {**chosen, **{player: base_model(player) for player in formats}}
    fit_frame = (drop_truncated(fit_frame) if truncated else drop_known(fit_frame, memorized) if unknown
                 else drop_memorized(fit_frame, families, memorized))
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="regression", models=(*chosen, *formats), pooled=False)
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    return (table_rows(table, benchmark, split, formats, "regression"),
            absolute_rows(fit_frame, split, formats, bootstrap, "regression", **kwargs))


#: Datasets each model family knows (`results/memorization-known-datasets.json`):
#: the graded header test for Qwen, Llama, OLMo and Gemma (base or post-trained
#: model of any size), the exact or public header for Gemini. OLMo 3 also knows
#: the datasets whose rows are in its open pretraining data.
KNOWN_DATASETS = Path(__file__).resolve().parents[1] / "results" / "memorization-known-datasets.json"
MEMORY_FAMILIES = ("gemini", "qwen", "olmo", "llama", "gemma")
DATA_EXPOSURE = ("rows", "a few rows")
SUITE_PREFIX = {"beyondarena": "ba", "strable": "st", "multabench": "mt"}


def memorized_datasets() -> dict[str, list[str]]:
    """``{family: [dataset ids]}`` in the page's id form (``ba-<name>``)."""

    known = json.loads(KNOWN_DATASETS.read_text())
    out: dict[str, set[str]] = {family: set() for family in MEMORY_FAMILIES}
    for name, tests in known.items():
        suite, dataset = name.split("/", 1)
        key = f"{SUITE_PREFIX[suite]}-{dataset}"
        for family in MEMORY_FAMILIES:
            if tests.get(family) is True:
                out[family].add(key)
        if tests.get("data") in DATA_EXPOSURE:
            out["olmo"].add(key)
    return {family: sorted(keys) for family, keys in out.items()}


def memory_family(model: str) -> str | None:
    """The family whose memorized datasets ``model`` leaves out; None for models without a test."""

    if model.startswith("gemini"):
        return "gemini"
    family = family_of(model)
    return family if family in MEMORY_FAMILIES else None


def dataset_key(group: str) -> str:
    """The memorization id of a dataset group: no suite prefix, no ``-q4`` of a binned table."""

    return re.sub(r"-q4$", "", str(group).split("/")[-1])


def drop_memorized(frame, chosen, memorized):
    """``frame`` without each model's rows on the datasets its family memorized.

    The fit makes a game of every pair that scored the same table, so a model
    loses exactly its own games on those datasets; every other game stays."""

    family = frame["model"].astype(str).map(lambda player: memory_family(chosen.get(player, player)))
    keys = frame["dataset_group"].astype(str).map(dataset_key)
    known = {(fam, key) for fam, keys_ in memorized.items() for key in keys_}
    drop = np.fromiter(((fam, key) in known for fam, key in zip(family, keys)), bool, len(frame))
    return frame[~drop]


def drop_truncated(frame):
    """``frame`` without the rows of each (table, k) whose 64k prompts lost support rows.

    Every player loses the same games, so the fit compares models only on prompts that
    hold all k labeled rows (``tabgym.leaderboard.truncated_prompts``)."""

    from tabgym.leaderboard.truncated_prompts import truncated_cells

    cells = truncated_cells()
    shots = pd.to_numeric(frame["shot"], errors="coerce").fillna(-1).astype(int)
    # A pooled aggregate row names its table ``<suite>/<table>``.
    tables = frame["dataset"].astype(str).str.split("/").str[-1]
    drop = np.fromiter(((table, shot) in cells for table, shot in zip(tables, shots)), bool, len(frame))
    return frame[~drop]


def truncated_groups() -> dict[str, list[str]]:
    """``{k: [dataset groups]}``: the datasets with one or more truncated tables at k, for the page's metric axis."""

    from tabgym.leaderboard.explorer_data import dataset_group_for
    from tabgym.leaderboard.truncated_prompts import truncated_cells

    groups: dict[str, set[str]] = {}
    for table, shot in truncated_cells():
        groups.setdefault(str(shot), set()).add(dataset_group_for(table))
    return {shot: sorted(ids) for shot, ids in sorted(groups.items(), key=lambda item: int(item[0]))}


def drop_known(frame, memorized):
    """``frame`` without the rows of every dataset that any model family in ``memorized`` memorized.

    Every player then plays the same tables: the datasets that none of these families knows."""

    known = {key for keys in memorized.values() for key in keys}
    keys = frame["dataset_group"].astype(str).map(dataset_key)
    return frame[~keys.isin(known).to_numpy()]


def family_subsets(memorized):
    """The distinct dataset sets that the non-empty subsets of the families leave out.

    Returns ``(sets, of)``: ``sets`` lists ``(families, ids)`` once per distinct id set, the
    first subset that gives it naming it; ``of`` maps each subset (families sorted and joined
    with ``+``) to its index in ``sets``. The set of all families is index 0."""

    families = sorted(memorized)
    subsets = [c for r in range(len(families), 0, -1) for c in itertools.combinations(families, r)]
    sets, index, of = [], {}, {}
    for subset in subsets:
        ids = frozenset(key for family in subset for key in memorized[family])
        if ids not in index:
            index[ids] = len(sets)
            sets.append((list(subset), sorted(ids)))
        of["+".join(subset)] = index[ids]
    return sets, of


def main_players(source, benchmark, scope):
    """``(frame, players, fit arguments)`` of the main fit of one board for one task type."""

    fit_frame, chosen = players(source, benchmark)
    if scope == "regression":
        chosen = {player: model for player, model in chosen.items()
                  if model != "majority" and not REGRESSION_SKIPPED.search(model)}
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope=scope, models=tuple(chosen), pooled=False)
    return fit_frame, chosen, kwargs


def clean_rows(source, benchmark, split, bootstrap, memorized, scope="classification", unknown=False,
               truncated=False):
    """Elo and absolute Elo of the main players, each without its games on the datasets it memorized.

    With ``unknown``, every player loses its games on every dataset that a family in ``memorized``
    memorized (pass a subset of the families for a subset fit). With ``truncated``, every player
    loses the games of ``drop_truncated`` instead, and ``memorized`` is unused."""

    fit_frame, chosen, kwargs = main_players(source, benchmark, scope)
    if not chosen:
        return [], []
    fit_frame = (drop_truncated(fit_frame) if truncated else drop_known(fit_frame, memorized) if unknown
                 else drop_memorized(fit_frame, chosen, memorized))
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    elo = [[benchmark, split, chosen[row.model], int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
            finite(getattr(row, "elo_hi", None)), scope] for row in table.itertuples() if row.model in chosen]
    elo_abs = absolute_rows(fit_frame, split, chosen, bootstrap, scope, **kwargs)
    return elo, elo_abs


#: Task name of the fits over the classification and the regression tables together.
ALL_TASKS = "all"
#: The answer format of a pre-SFT model's regression cells in those fits: the main regression arm.
ALL_TASKS_FORMAT = "bins100-expected"
_CHECKPOINT = re.compile(r"(.+?)(?:-step(\d+))?")


def task_pairs() -> dict[str, str]:
    """``{regression run: final classification model}`` of the post-trained LLMs.

    The pairs are the rows of the leaderboard (``figures.plot_elo_leaderboard.ENTRIES``)
    that have a classification run and a regression run of one base model."""

    from figures.plot_elo_leaderboard import ENTRIES

    pairs = {}
    for _, _, group, classification, regression, _ in ENTRIES:
        if group == "Tabular LLM (ours)" and classification and regression:
            run = regression.split(ARM_SEPARATOR)[0].removesuffix("-latest")
            pairs[run] = classification.split(ARM_SEPARATOR)[0]
    return pairs


def paired_models(classification, regression) -> dict[str, list[str]]:
    """``{regression model: [classification models]}``: the models that are one player on both task types.

    A checkpoint of a regression run of ``task_pairs`` pairs with the classification
    checkpoint of the same table count. The last checkpoint of the regression run also
    pairs with the final classification model, as on the leaderboard."""

    pairs: dict[str, list[str]] = {}
    checkpoints: dict[str, dict[int | None, str]] = {}
    runs = task_pairs()
    for model in regression:
        run, step = _CHECKPOINT.fullmatch(model).groups()
        if run in runs:
            checkpoints.setdefault(run, {})[int(step) if step else None] = model
    for run, by_step in checkpoints.items():
        final = runs[run]
        for step, model in by_step.items():
            twin = TABLES.sub(f"-{step}-tables-", final) if step else final
            if twin in classification:
                pairs.setdefault(model, []).append(twin)
        last = by_step.get(None) or by_step[max(by_step)]
        if final in classification and final not in pairs.get(last, ()):
            pairs.setdefault(last, []).append(final)
    return pairs


def all_tasks_fit(classification, regression, benchmark, references=False):
    """``(frame, {player: model id}, fit arguments, {model id: regression model})`` of the fit of
    one board over its classification and its regression tables.

    A fitted baseline or an API model is one player on both task types. A pre-SFT LLM
    plays the regression tables with its ``ALL_TASKS_FORMAT`` cells where it has them. A
    post-trained LLM has one run for each task type, and ``paired_models`` joins the two
    runs under the id of the classification model. Every other model plays the tables of
    its one task type under its own id. With ``references``, each model of ``REFERENCES``
    with cells of both task types is a player too, and the fifth item names those players."""

    cls_frame, cls_chosen = players(classification, benchmark)
    reg_frame, reg_chosen, formats = format_fit(regression, benchmark)
    cls_player = {model: player for player, model in cls_chosen.items() if not model.startswith(FULLCTX_PREFIX)}
    reg_player = {model: player for player, model in reg_chosen.items() if not model.startswith(FULLCTX_PREFIX)}
    for player, name in formats.items():
        model = base_model(player)
        if (name == f"{FORMAT_PREFIX}{ALL_TASKS_FORMAT}:{model}" and kind_of(model) == "untrained"
                and not model.startswith(FULLCTX_PREFIX)):
            reg_player[model] = player
    added = {}
    if references:
        on_board = lambda frame: set(frame.loc[frame["benchmark"].eq(benchmark), "model"].astype(str))
        added = {model: model for model in REFERENCES if model in on_board(cls_frame) & on_board(reg_frame)}
        cls_player.update(added)
        reg_player.update(added)
    pairs = paired_models(set(cls_player), set(reg_player))
    names = {player: model for model, player in cls_player.items()}
    partner, rename, copies = {}, {}, []
    for model, player in reg_player.items():
        targets = [model] if model in cls_player else pairs.get(model, [])
        if not targets:
            rename[player] = player
            names[player] = model
            continue
        rename[player] = cls_player[targets[0]]
        copies += [(player, cls_player[target]) for target in targets[1:]]
        partner.update({target: model for target in targets if target != model})
    cls_rows = cls_frame[cls_frame["benchmark"].eq(benchmark) & cls_frame["model"].isin(set(cls_player.values()))]
    reg_rows = reg_frame[reg_frame["benchmark"].eq(benchmark) & reg_frame["model"].isin(set(rename))]
    parts = [cls_rows, reg_rows.assign(model=reg_rows["model"].map(rename))]
    parts += [reg_rows[reg_rows["model"].eq(player)].assign(model=target) for player, target in copies]
    frame = pd.concat(parts, ignore_index=True)
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope=ALL_TASKS, models=tuple(names), pooled=False)
    return (frame, names, kwargs, partner, added) if references else (frame, names, kwargs, partner)


def both_task_types(frame, names) -> set[tuple[str, int]]:
    """The (model id, k) points of ``frame`` whose player has classification rows and regression rows at that k."""

    keyed = pd.DataFrame({"model": frame["model"].astype(str).to_numpy(), "shot": frame["shot"].to_numpy(),
                          "regression": frame["class_kind"].eq("regression").to_numpy()})
    kinds = keyed.groupby(["model", "shot"])["regression"].nunique()
    return {(names[model], int(shot)) for (model, shot), count in kinds.items() if count == 2 and model in names}


def all_tasks_rows(classification, regression, benchmark, split, bootstrap, memorized=None, mode="main",
                   id_sets=()):
    """Elo and absolute Elo rows of the players of ``all_tasks_fit`` that have both task types at a k.

    ``mode`` is ``main``, ``clean`` (each model without its family's memorized datasets),
    ``unknown`` (only the datasets that no family memorized), ``untruncated``
    (``drop_truncated``) or ``subsets`` (one block of point estimates per id set of
    ``id_sets``, as ``subset_rows``). The main mode also gives ``{model id: regression model}``."""

    frame, names, kwargs, partner = all_tasks_fit(classification, regression, benchmark)
    if mode == "clean":
        frame = drop_memorized(frame, names, memorized)
    elif mode == "unknown":
        frame = drop_known(frame, memorized)
    elif mode == "untruncated":
        frame = drop_truncated(frame)
    both = both_task_types(frame, names)
    kept = lambda rows: [row for row in rows if (row[2], row[3]) in both]
    if mode == "subsets":
        return [(kept(elo), kept(elo_abs))
                for elo, elo_abs in subset_rows(frame, kwargs, names, benchmark, split, id_sets, ALL_TASKS)]
    table = (elo_bootstrap(frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(frame, **kwargs))
    elo = kept(table_rows(table, benchmark, split, names, ALL_TASKS))
    elo_abs = kept(absolute_rows(frame, split, names, bootstrap, ALL_TASKS, **kwargs))
    if mode == "main":
        shown = {model for model, _ in both}
        # The references play in a side fit, so the ratings of the main players do not see them.
        frame, names, kwargs, _, added = all_tasks_fit(classification, regression, benchmark, references=True)
        if added:
            both = both_task_types(frame, names)
            table = (elo_bootstrap(frame, replicates=bootstrap, **kwargs).table() if bootstrap
                     else elo_table(frame, **kwargs))
            elo += kept(table_rows(table, benchmark, split, added, ALL_TASKS))
            elo_abs += kept(absolute_rows(frame, split, added, bootstrap, ALL_TASKS, **kwargs))
        return elo, elo_abs, {model: run for model, run in partner.items() if model in shown}
    return elo, elo_abs


def all_tasks_boards():
    """The (benchmark, split) boards of the fits over both task types."""

    return [board for board in regression_boards() if board[0] in BENCHMARKS]


_STARTED = time.time()


def tick(label: str) -> None:
    """One line on stderr with the seconds since the start, so a slow export says which phase was slow."""
    print(f"[{time.time() - _STARTED:6.0f}s] {label}", file=sys.stderr, flush=True)


#: The frames the export tasks read. Set before the process pool starts; the
#: forked workers inherit it, so no frame is pickled.
_SHARED: dict = {}


def model_entry(model: str) -> dict:
    if model.startswith(FULLCTX_PREFIX):
        # The page draws it like a prompt-card line: a button next to its model,
        # the model's colour and the dash of the card kind "budget64k".
        return {"id": model, "name": name_of(model), "kind": "card", "family": family_of(model),
                "parameters": None, "tables": None, "llm": inner_model(model), "card": "budget64k", "realTarget": True}
    return {"id": model, "name": name_of(model), "kind": kind_of(model), "family": family_of(model),
            "parameters": parameters_of(model), "tables": tables_of(model)}


def main_block(benchmark, split):
    """The main fit of one (benchmark, split): Elo, absolute Elo, AUC and recipe rows, and the models it names."""

    bootstrap, source = _SHARED["bootstrap"], _SHARED["sources"][(benchmark, split)]
    fit_frame, chosen = players(source, benchmark)
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="classification", models=tuple(chosen), pooled=False)
    boot = elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs) if bootstrap else None
    table = boot.table() if boot is not None else elo_table(fit_frame, **kwargs)
    tick(f"{benchmark}/{split}: main fit, {len(chosen)} players")
    elo_abs = absolute_rows(fit_frame, split, chosen, bootstrap, "classification", **kwargs)
    tick(f"{benchmark}/{split}: absolute rows")
    recipes = recipe_rows(benchmark, fit_frame, chosen, table, boot, bootstrap) if split == "all" else []
    elo = []
    for row in table.itertuples():
        if (model := chosen.get(row.model)) is not None:
            elo.append([benchmark, split, model, int(row.shot), finite(row.elo),
                        finite(getattr(row, "elo_lo", None)), finite(getattr(row, "elo_hi", None)), "classification"])
    auc, models = [], {}
    if split == "all":
        # One AUC row per dataset, flagged text or not; the page filters on the flag.
        scores = protocol_scores(fit_frame, benchmark=benchmark, shots=EXPLORER_SHOTS,
                                 scope="classification", models=tuple(chosen), metric="roc_auc")
        per_dataset = scores.groupby(["model", "shot", "dataset_group"])["value"].mean().reset_index()
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        for row, flag in zip(per_dataset.itertuples(), flags):
            auc.append([benchmark, chosen[row.model], int(row.shot), str(row.dataset_group),
                        finite(row.value), int(flag), "classification"])
        for model in chosen.values():
            models.setdefault(model, model_entry(model))
    return elo, elo_abs, auc, recipes, models


def splits_of(benchmark):
    return SPLITS if benchmark in SPLIT_BENCHMARKS else ("all",)


def run_task(task):
    """One export task; the tuple names the block. Runs in a worker or in this process."""

    kind, *args = task
    bootstrap = _SHARED["bootstrap"]
    if kind == "main":
        return main_block(*args)
    if kind == "cards":
        benchmark, split = args
        models = {}
        rows = card_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, models)
        tick(f"{benchmark}/{split}: card rows")
        return (*rows, models)
    if kind == "refs":
        benchmark, split = args
        models = {}
        rows = reference_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, models)
        tick(f"{benchmark}/{split}: reference rows")
        return (*rows, models)
    if kind == "effects":
        benchmark, reference = args
        source = _SHARED["effect_sources"][benchmark]
        rows = effect_fit(source, benchmark, reference, arm_labels(source, benchmark), bootstrap)
        tick(f"effects: {benchmark}, {reference} reference")
        return rows
    if kind == "bagging":
        (benchmark,) = args
        rows = bagging_rows(_SHARED["effect_sources"][benchmark], benchmark, bootstrap)
        tick(f"bagging: {benchmark}")
        return rows
    if kind in ("cards-clean", "cards-unknown"):
        benchmark, split = args
        elo, elo_abs, _ = card_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, {},
                                    _SHARED["memorized"], unknown=kind == "cards-unknown")
        tick(f"{benchmark}/{split}: card rows, {'only datasets no model knows' if kind == 'cards-unknown' else 'memorized datasets out'}")
        return elo, elo_abs
    if kind in ("subsets", "cards-subsets", "subsets-regression"):
        # One block per family set after set 0: point estimates of the fit on the datasets unknown to the set.
        benchmark, split = args
        id_sets = [ids for _, ids in _SHARED["subsets"][1:]]
        if kind == "subsets":
            fit_frame, chosen, kwargs = main_players(_SHARED["sources"][(benchmark, split)], benchmark, "classification")
            blocks = subset_rows(fit_frame, kwargs, chosen, benchmark, split, id_sets, "classification")
        elif kind == "cards-subsets":
            fit_frame, _, cards, kwargs = card_players(_SHARED["sources"][(benchmark, split)], benchmark, {})
            blocks = subset_rows(fit_frame, kwargs, cards, benchmark, split, id_sets, "classification")
        else:
            source = _SHARED["regression_sources"][(benchmark, split)]
            fit_frame, chosen, kwargs = main_players(source, benchmark, "regression")
            blocks = subset_rows(fit_frame, kwargs, chosen, benchmark, split, id_sets, "regression")
            fit_frame, chosen, formats = format_fit(source, benchmark)
            if formats:
                kwargs = dict(kwargs, models=(*chosen, *formats))
                added = subset_rows(fit_frame, kwargs, formats, benchmark, split, id_sets, "regression")
                blocks = [(elo + more_elo, elo_abs + more_abs)
                          for (elo, elo_abs), (more_elo, more_abs) in zip(blocks, added)]
        tick(f"{benchmark}/{split}: {kind}, {len(id_sets)} family sets")
        return blocks
    if kind == "clean":
        benchmark, split = args
        rows = clean_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, _SHARED["memorized"])
        tick(f"{benchmark}/{split}: memorized datasets out")
        return rows
    if kind == "unknown":
        benchmark, split = args
        rows = clean_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, _SHARED["memorized"],
                          unknown=True)
        tick(f"{benchmark}/{split}: only datasets no model knows")
        return rows
    if kind == "untruncated":
        benchmark, split = args
        rows = clean_rows(_SHARED["sources"][(benchmark, split)], benchmark, split, bootstrap, None, truncated=True)
        tick(f"{benchmark}/{split}: untruncated prompts only")
        return rows
    if kind == "untruncated-regression":
        benchmark, split = args
        rows = clean_regression_block(_SHARED["regression_sources"][(benchmark, split)],
                                      benchmark, split, bootstrap,
                                      None, truncated=True)
        tick(f"regression {benchmark}/{split}: untruncated prompts only")
        return rows
    if kind == "regression":
        benchmark, split = args
        block = regression_block(_SHARED["regression_sources"][(benchmark, split)],
                                 benchmark, split, bootstrap)
        tick(f"regression: {benchmark}/{split}")
        return block
    if kind == "regression-effects":
        benchmark, reference = args
        source = _SHARED["regression_effect_sources"][benchmark]
        rows = effect_fit(source, benchmark, reference, arm_labels(source, benchmark), bootstrap, scope="regression")
        tick(f"regression effects: {benchmark}, {reference} reference")
        return rows
    if kind in ("clean-regression", "unknown-regression"):
        benchmark, split = args
        rows = clean_regression_block(_SHARED["regression_sources"][(benchmark, split)],
                                      benchmark, split, bootstrap,
                                      _SHARED["memorized"], unknown=kind != "clean-regression")
        tick(f"regression {benchmark}/{split}: "
             f"{'memorized datasets out' if kind == 'clean-regression' else 'only datasets no model knows'}")
        return rows
    if kind.startswith("all-tasks"):
        benchmark, split = args
        mode = kind.removeprefix("all-tasks-") if kind != "all-tasks" else "main"
        rows = all_tasks_rows(_SHARED["all_sources"][(benchmark, split)],
                              _SHARED["regression_sources"][(benchmark, split)], benchmark, split, bootstrap,
                              _SHARED["memorized"], mode, [ids for _, ids in _SHARED["subsets"][1:]])
        tick(f"all tasks {benchmark}/{split}: {mode}")
        return rows
    if kind == "real-target":
        return real_target_rows(_SHARED["loaded"])
    if kind == "transform-named":
        return transform_named_rows(_SHARED["loaded"])
    if kind == "ensemble-part":
        part, weight = args
        loaded = _SHARED["loaded"]
        if part == "llm":
            rows = promote_ensemble_rows(ensemble_frame_at(loaded, weight, _SHARED["ensembles"]))
        elif part == "control":
            rows = control_frame_at(loaded, weight)
        else:
            rows = control_frame_at(loaded, 1.0, [p for p in CONTROLS if p not in CONTROL_SOLO])
        tick(f"ensemble rows: {part} at w={weight}")
        return rows
    if kind == "ensemble-fit":
        weight, benchmark, split, extra = args
        rows = ensemble_rows(*ensemble_fit(benchmark, split, extra))
        tick(f"{benchmark}/{split}: ensembles at w={weight:.1f}")
        return rows
    if kind == "blend-fit":
        benchmark, split, extra = args
        rows = blend_rows(*ensemble_fit(benchmark, split, extra))
        tick(f"{benchmark}/{split}: blend fit")
        return rows
    raise ValueError(f"unknown export task {task!r}")


#: Relative cost of a task kind, for the order in which the pool starts the tasks.
TASK_COST = {"main": 2.0, "effects": 1.5, "regression-effects": 0.7, "bagging": 1.2, "ensemble-part": 50.0,
             "subsets": 1.5, "cards-subsets": 1.5, "subsets-regression": 0.3, "regression": 1.0,
             "clean-regression": 0.4, "unknown-regression": 0.4, "untruncated-regression": 0.4}


def task_cost(task) -> float:
    """A rough cost of ``task``: the rows of its board times the cost of its kind."""

    kind, *args = task
    board = tuple(arg for arg in args if isinstance(arg, str))
    if kind in ("effects", "bagging"):
        rows = len(_SHARED["effect_sources"][board[0]])
    elif kind == "regression-effects":
        rows = len(_SHARED["regression_effect_sources"][board[0]])
    elif "regression" in kind:
        rows = len(_SHARED["regression_sources"][board])
    elif kind.startswith("all-tasks"):
        rows = len(_SHARED["all_sources"][board]) + len(_SHARED["regression_sources"][board])
    elif kind == "ensemble-part":
        rows = 1e6
    elif kind in ("real-target", "transform-named"):
        rows = len(_SHARED["loaded"])
    else:
        rows = len(_SHARED["sources"][board])
    return rows * TASK_COST.get(kind, 1.0)


class _Done:
    """The result of a task that ran in this process, with the interface of a future."""

    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


_BLAS_LIMIT = []


def _one_blas_thread() -> None:
    """Give a worker one BLAS thread: the pool is the parallel level, and many
    workers with many threads each take more cores than the machine has."""

    try:
        import threadpoolctl
    except ImportError:
        return
    _BLAS_LIMIT.append(threadpoolctl.threadpool_limits(1))


class TaskPool:
    """Runs export tasks in forked workers, or in this process with ``jobs`` <= 1.

    The workers inherit ``_SHARED`` as it is when the first task is submitted,
    so no frame is pickled on the way in."""

    def __init__(self, jobs: int):
        self.jobs, self.pool = jobs, None

    def __enter__(self):
        return self

    def submit(self, task):
        if self.jobs <= 1:
            return _Done(run_task(task))
        if self.pool is None:
            import concurrent.futures
            import multiprocessing

            self.pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.jobs, mp_context=multiprocessing.get_context("fork"), initializer=_one_blas_thread)
        return self.pool.submit(run_task, task)

    def __exit__(self, *error):
        if self.pool is not None:
            self.pool.shutdown(wait=error[0] is None, cancel_futures=error[0] is not None)


def default_jobs() -> int:
    """Half of the cores, at most 48: the machine is shared, and a fit of the pooled board needs a few GB."""

    return max(1, min(48, (os.cpu_count() or 2) // 2))


#: External LLMs scored only on the full-context set (``ops/tabxllm_cell_paths.sh``): k = 4 to
#: 32 with 2 support draws and no 64k cell. Each such cell becomes the model's real-target
#: 64k cell, as a full-context cell of the 27B replaces its 64k cell (``full_context_rows``).
FULL_CONTEXT_EXTERNAL = ("tabxllm-8b-native",)
EXTERNAL_FULL_CONTEXT_LABEL = re.compile(
    r"^(?P<suite>beyondarena|strable|multabench(?:-full|-binned|-cls-binned)?)-shared\d+-real-target(?P<v2>-v2)?-budget262k$")


def k256_full_context(frame):
    """``frame`` with each k=256 cell of a 2-draw 262k render under the label of a full-context
    cell, ``<suite>-shared2-real-target[-v2]-budget256k-cls``.

    The k=256 render of ``<suite>-core-shared2-real-target-budget262k`` has the same source
    episodes and the same rendering contract as ``...-budget256k/k256-cls``, so a model's cell
    on it is its full-context cell at k=256 (the k=256 cells of the model-scale figure,
    ``results/k256-model-scale-ledger.json``). A model that has a ``-budget256k-cls`` cell
    of that suite at k=256 keeps it, and its 262k cell stays out."""

    labels = frame["benchmark"].astype(str)
    parts = labels.str.extract(EXTERNAL_FULL_CONTEXT_LABEL)
    hit = (parts["suite"].notna() & labels.str.contains("-shared2-") & frame["shot"].eq(256)).to_numpy()
    hit &= ~frame["model"].astype(str).isin(FULL_CONTEXT_EXTERNAL).to_numpy()
    if not hit.any():
        return frame
    new = (parts["suite"] + "-shared2-real-target" + parts["v2"].fillna("") + "-budget256k-cls")
    have = set(zip(frame["model"].astype(str), frame["shot"], labels))
    keep_old = np.array([(model, 256, label) in have for model, label in zip(frame["model"].astype(str), new)])
    frame = frame.copy()
    rename, drop = hit & ~keep_old, hit & keep_old
    frame.loc[rename, "benchmark"] = new[rename].to_numpy()
    return frame.loc[~drop]


def external_full_context(frame):
    """``frame`` with the full-context cells of ``FULL_CONTEXT_EXTERNAL`` under their 64k label
    ``<suite>-real-target-budget64k``.

    The STRABLE cells read the v2 render, whose regression target name states the stored
    transform. These models have no cell on the first render, so their v2 cell is their
    real-target cell, and ``promote_real_target`` puts it on the suite board."""

    frame = k256_full_context(frame)
    labels = frame["benchmark"].astype(str)
    parts = labels.str.extract(EXTERNAL_FULL_CONTEXT_LABEL)
    hit = frame["model"].astype(str).isin(FULL_CONTEXT_EXTERNAL).to_numpy() & parts["suite"].notna().to_numpy()
    if not hit.any():
        return frame
    frame = frame.copy()
    frame.loc[hit, "benchmark"] = (parts["suite"] + "-real-target" + BUDGET_SUFFIX)[hit].to_numpy()
    if FULLCTX_ROW in frame:
        frame.loc[hit, FULLCTX_ROW] = True
    return frame


def baseline_cell_paths(extra_dir=None, extra_models=()):
    """(k=256 cells, shared-support cells) of the fitted baselines that ``full_context_rows`` reads.

    The k=256 cells are every baseline's; the shared-support cells are those of
    ``SHARED_ONLY_BASELINES``. ``extra_dir`` adds the cells of ``extra_models``
    from another directory (a report fit, for example
    ``tools/causilo_text_interface_report.py``); the explorer passes neither.
    """

    sources = [(FULL_CONTEXT_BASELINES, SHARED_ONLY_BASELINES, None)]
    if extra_dir is not None:
        sources.append((Path(extra_dir), tuple(extra_models), tuple(extra_models)))
    paths, shared = [], []
    for directory, shared_only, only in sources:
        k256 = sorted(directory.glob("*-cls-k256-*.json")) + sorted(directory.glob("*-k256-reg-bins100-p*-reg-*.json"))
        if only is not None:
            k256 = [path for path in k256 if path.stem.endswith(tuple(f"-{model}" for model in only))]
        paths += k256
        for path in sorted(directory.glob("*-budget64k-k*.json")):
            cell = SHARED_ONLY_CELL.match(path.name)
            if cell is not None and cell["model"] in shared_only:
                shared.append(path)
    return paths, shared


def full_context_rows(frame, extra_dir=None, extra_models=()):
    """``frame`` with the full-context cells of the 27B k-mix-to-256 in place of its truncated cells.

    A model's full-context cell (``FULL_CONTEXT_LLM``, prompts up to 262,000
    tokens) becomes its real-target 64k cell at that k, so it replaces the
    cell whose prompts the 64k budget truncated, and adds k=256. The fitted
    baselines enter k=256 from the same episodes (``FULL_CONTEXT_BASELINES``:
    one classification cell per corpus, one regression cell per part);
    at k <= 128 they keep their plain cells. A baseline with no plain cell
    (``SHARED_ONLY_BASELINES``) plays at k <= 128 with its shared-support
    cells of the same directory. Shared-support cells measure the
    same quantity as plain cells (cross-set ROC AUC, per-row log loss), so
    they enter the same fits. The too-wide datasets
    (``tabgym.leaderboard.wide_tables``) leave these rows, as they leave every
    fit at k=128: their 64k render gives the full k only at k <= 16.

    A ``-rest`` cell holds the tasks that the 64k budget did not cut. With the
    ``-trunc-pNN`` parts of the cut tasks, it is the model's 64k cell at that k,
    and the plain 64k cell at that k leaves. A full-context cell of single
    tasks (``TRUNCATED_TASKS_LLM``) holds the cut tasks or the too-wide
    datasets. Its rows replace the rows of those tasks in the model's 64k cell
    at that k, and the other tasks keep their 64k rows. The rows of a too-wide
    dataset enter with the fitted baselines' rows of that dataset and k
    (``drop_too_wide``).
    """

    import pandas as pd

    from tools.audit_final_matrix import prefer_tuned_gbdts
    from tabgym.leaderboard.aggregate_suites import pool_multabench_binned
    from tabgym.leaderboard.explorer_data import (
        combine, load_episode_baselines, load_tabgym_aggregations, load_llmtabbench_baselines,
        resolve_full_multabench,
    )

    frame = external_full_context(frame)
    labels = frame["benchmark"].astype(str)
    whole = labels.str.extract(FULL_CONTEXT_LLM)
    full = whole[0].notna()
    target = full_context_target(whole[full])
    replaced = set(zip(frame.loc[full, "model"], frame.loc[full, "shot"], target))
    truncated = pd.Series([key in replaced for key in zip(frame["model"], frame["shot"], labels)],
                          index=frame.index)
    from tabgym.leaderboard.wide_tables import too_wide_datasets

    wide = pd.Series([str(group) in too_wide_datasets(str(label)) for group, label in
                      zip(frame["dataset_group"], labels)], index=frame.index)
    frame = frame.copy()
    frame.loc[full, "benchmark"] = target
    frame = frame[~truncated & ~(full & wide)]
    labels = frame["benchmark"].astype(str)
    parts = labels.str.extract(TRUNCATED_TASKS_LLM)
    tasks = parts[0].notna()
    task_target = full_context_target(parts[tasks])
    keys = list(zip(frame["model"], frame["shot"], labels, frame["dataset"]))
    swapped = set(zip(frame.loc[tasks, "model"], frame.loc[tasks, "shot"], task_target, frame.loc[tasks, "dataset"]))
    replaced_tasks = pd.Series([key in swapped for key in keys], index=frame.index) & ~tasks
    # Rows of single tasks enter only a 64k cell that exists (a plain cell or a
    # ``-rest`` cell): alone they would make a cell of a few hard tasks.
    cells = set(zip(frame.loc[~tasks, "model"], frame.loc[~tasks, "shot"], labels[~tasks]))
    orphan = tasks & pd.Series([(m, s, t) not in cells for m, s, t in
                                zip(frame["model"], frame["shot"], task_target.reindex(frame.index))],
                               index=frame.index)
    frame.loc[tasks, "benchmark"] = task_target
    frame = frame[~replaced_tasks & ~orphan]
    baselines = []
    paths, shared = baseline_cell_paths(extra_dir, extra_models)
    for path in shared:
        cell = SHARED_ONLY_CELL.match(path.name)
        task = "classification" if cell["task"] == "cls" else "regression"
        if SHARED_ONLY_DRAWS[task].get(int(cell["k"])) != int(cell["draws"]):
            continue
        label = "multabench-full" if cell["corpus"] == "full" else cell["suite"]
        rows = combine(load_episode_baselines([path]), load_llmtabbench_baselines([]), load_tabgym_aggregations([]))
        rows["benchmark"] = [resolve_full_multabench(label, table) for table in rows["dataset"]]
        baselines.append(rows)
    for path in paths:
        part = FULL_CONTEXT_REGRESSION_PART.match(path.name)
        corpus = part["corpus"] if part else path.name.split("-cls-k256-", 1)[0]
        if corpus not in FULL_CONTEXT_CORPORA:
            continue
        rows = combine(load_episode_baselines([path]), load_llmtabbench_baselines([]), load_tabgym_aggregations([]))
        rows["benchmark"] = [resolve_full_multabench(FULL_CONTEXT_CORPORA[corpus], table) for table in rows["dataset"]]
        baselines.append(rows)
    if baselines:
        from tabgym.benchmark.table_scales import rescale_normalized_rmse

        # The rows of load_results carry RMSE over the table scale; these rows
        # come from the files, so they get the same metric here.
        added = pool_multabench_binned(prefer_tuned_gbdts(rescale_normalized_rmse(pd.concat(baselines, ignore_index=True))))
        added = added[[str(group) not in too_wide_datasets(str(label))
                       for group, label in zip(added["dataset_group"], added["benchmark"])]]
        frame = pd.concat([frame, added], ignore_index=True)
    tick(f"full context: {int(full.sum())} LLM rows relabelled, {int(truncated.sum())} 64k rows replaced, "
         f"{int(replaced_tasks.sum())} truncated task rows replaced by {int((tasks & ~orphan).sum())} ({int(orphan.sum())} without a 64k cell left out), "
         f"{sum(len(rows) for rows in baselines)} baseline rows at k=256")
    return frame


#: The labels of a model's 64k real-target cells after ``full_context_rows``
#: (``full_context_target``): the rows that a 64k comparison player copies.
FULLCTX_MAIN_LABEL = re.compile(
    rf"^{_FULL_CONTEXT_SUITES}(-bins100-expected)?-real-target(-v2)?-budget64k$")


#: Column of the rows that come from a full-context cell (``fullctx_players``).
FULLCTX_ROW = "full_context_row"


def full_context_points(frame) -> list[str]:
    """``task|board|model|k`` of each LLM point whose result is a full-context result.

    A point is a full-context result when each table that the model played at
    that k either kept all k support rows in its 64k prompts (not in
    ``tabgym.leaderboard.truncated_prompts``) or comes from a full-context cell
    (``FULLCTX_ROW``). The fitted baselines always read all k rows and get no
    flag. The page marks these points."""

    from tabgym.leaderboard.truncated_prompts import truncated_cells

    cut = truncated_cells()
    llm = frame["benchmark"].astype(str).str.contains("budget")
    rows = frame[llm]
    shots = pd.to_numeric(rows["shot"], errors="coerce").fillna(-1).astype(int)
    tables = rows["dataset"].astype(str).str.split("/").str[-1]
    source = rows[FULLCTX_ROW].eq(True) if FULLCTX_ROW in rows else pd.Series(False, index=rows.index)
    full = pd.Series([(t, k) not in cut for t, k in zip(tables, shots)], index=rows.index) | source.fillna(False).astype(bool)
    suite = rows["benchmark"].astype(str).str.split("-").str[0]
    flags = pd.DataFrame({"task": rows["task_type"].astype(str), "suite": suite, "model": rows["model"].astype(str),
                          "k": shots, "full": full})
    out = []
    for board, part in (("each", flags), (AGGREGATE, flags.assign(suite=AGGREGATE))):
        grouped = part.groupby(["task", "suite", "model", "k"])["full"].all()
        for (task, suite_name, model, k), ok in grouped.items():
            if not ok:
                continue
            out.append(f"{task}|{suite_name}|{model}|{k}")
            if task == "classification" and suite_name == "multabench":
                out.append(f"{task}|multabench-cls-binned|{model}|{k}")
    return sorted(set(out))


def fullctx_players(frame, extra_dir=None, extra_models=()):
    """``frame`` with each model's full-context cells, and one more player per model with its 64k rows.

    The reported prompt budget is 262,000 tokens. A
    model's own player has the cells of ``full_context_rows``: each finished
    full-context part in place of the rows of its tasks, and the k=256 cells.
    The player ``64k:<model>`` keeps the model's 64k rows, whose prompts lost
    support rows on the truncated tasks, for comparison. Both players play
    every table in the same joint fits, so the difference of their ratings is
    the effect of the full context. The fitted baselines get their k=256 rows
    from ``full_context_rows``. A model whose full-context rows all leave (no
    64k cell at their k) gets no 64k player."""

    labels = frame["benchmark"].astype(str)
    from_fullctx = (labels.str.contains(FULL_CONTEXT_LLM.pattern) | labels.str.contains(TRUNCATED_TASKS_LLM.pattern)).to_numpy()
    merged = full_context_rows(frame.assign(_fullctx=from_fullctx), extra_dir=extra_dir, extra_models=extra_models)
    models = set(merged.loc[merged["_fullctx"].eq(True), "model"].astype(str))
    merged = merged.rename(columns={"_fullctx": FULLCTX_ROW})
    own = frame["model"].astype(str).isin(models).to_numpy()
    plain = frame[own & ~from_fullctx]
    plain = plain[plain["benchmark"].astype(str).str.fullmatch(FULLCTX_MAIN_LABEL.pattern).to_numpy()]
    added = plain.assign(model=FULLCTX_PREFIX + plain["model"].astype(str))
    tick(f"64k comparison players: {', '.join(sorted(models)) or 'none'}")
    return pd.concat([merged, added], ignore_index=True)


def export(results: Path, bootstrap: int, previous: dict | None = None, jobs: int = 1) -> dict:
    """The explorer data. With ``previous`` (an earlier export), the ensemble
    and blend fits do not run again: their rows come from ``previous``.

    The fits are independent tasks: one per benchmark and split for each kind
    of fit, one per benchmark and reference for the effects, one per benchmark
    for the bagging, and one per slider weight, benchmark and split for the
    ensembles. With ``jobs`` > 1 they run in parallel, the largest first, and
    the rows are merged in the order the serial export wrote them, so the
    output does not depend on ``jobs``."""

    # The metric filter goes first: the full-context split then reads a sixth of the
    # rows and gives the same fit rows (72 s against 19 s on 2026-11-29).
    plain = fullctx_players(fit_rows(matched_card_rows(load_results(results))),
                            extra_dir=FULL_CONTEXT_BASELINES.parent / "episode-baselines-text-interfaces",
                            extra_models=TEXT_INTERFACE_MODELS)
    # The fitted baselines come from their shared-support cells, as in the paper fits (2026-12-11).
    from tools.export_clean_explorer import with_shared_baselines

    plain = with_shared_baselines(plain)
    tick("load_results")
    loaded = fold_merged_models(fold_precision_twins(fit_rows(plain)))
    everything = promote_real_target(loaded)
    frame, subsets = classification_subsets(everything)
    sources, all_sources = {}, {}
    for split in SPLITS:
        pooled_split = pool_present_suites(with_binned_multabench(subsets[split]))
        if split == "all":
            pooled_all = pooled_split
        for benchmark in BENCHMARKS:
            if split in splits_of(benchmark):
                sources[(benchmark, split)] = board_rows(pooled_split if benchmark == AGGREGATE else subsets[split],
                                                         benchmark)
        # The fit over both task types pools the native classification tables: a binned MulTaBench
        # table is a regression table there.
        for benchmark, board_split in all_tasks_boards():
            if board_split == split:
                all_sources[(benchmark, split)] = (
                    board_rows(pool_present_suites(subsets[split]), benchmark) if benchmark == AGGREGATE
                    else sources[(benchmark, split)])
    # The pooled frame of all tables is the frame of the "all" split when every suite has rows.
    pooled = (pooled_all if present_suites(with_binned_multabench(frame)) == tuple(AGGREGATE_SUITES)
              else pool_suites(with_binned_multabench(frame)))
    effect_sources = {benchmark: board_rows(pooled if benchmark == AGGREGATE else frame, benchmark)
                      for benchmark in BENCHMARKS}
    regression = everything[everything["task_type"].eq("regression")]
    regression_sources = {}
    by_split = text_subsets(regression)
    for split in SPLITS:
        pooled_split = pool_present_suites(by_split[split])
        if split == "all":
            pooled_regression = (pooled_split if present_suites(regression) == tuple(AGGREGATE_SUITES)
                                 else pool_suites(regression))
        for benchmark in REGRESSION_BENCHMARKS:
            if split in splits_of(benchmark):
                regression_sources[(benchmark, split)] = board_rows(
                    pooled_split if benchmark == AGGREGATE else by_split[split], benchmark)
    regression_effect_sources = {benchmark: board_rows(pooled_regression if benchmark == AGGREGATE else regression,
                                                       benchmark) for benchmark in REGRESSION_BENCHMARKS}
    memorized = memorized_datasets()
    subsets_of_families, subset_of = family_subsets(memorized)
    ensembles = available_ensembles(EXPLORER_ENSEMBLES) if previous is None else {}
    _SHARED.update(bootstrap=bootstrap, sources=sources, all_sources=all_sources, effect_sources=effect_sources,
                   regression_sources=regression_sources,
                   regression_effect_sources=regression_effect_sources, memorized=memorized,
                   subsets=subsets_of_families, loaded=loaded, ensembles=ensembles)
    tick("frames of the boards")
    tasks = []
    for benchmark in BENCHMARKS:
        for split in splits_of(benchmark):
            tasks.append(("main", benchmark, split))
            if benchmark != IMAGE:
                tasks += [("cards", benchmark, split), ("refs", benchmark, split), ("clean", benchmark, split),
                          ("unknown", benchmark, split), ("untruncated", benchmark, split), ("cards-clean", benchmark, split),
                          ("cards-unknown", benchmark, split)]
                if split == "all":
                    # The subset boards cover all tables only, to keep the page under its size limit.
                    tasks += [("subsets", benchmark, split), ("cards-subsets", benchmark, split)]
        tasks += [("effects", benchmark, reference) for reference in ("64k", "16k")]
    tasks += [("bagging", benchmark) for benchmark in BAG_BENCHMARKS]
    for benchmark, split in regression_boards():
        tasks += [("regression", benchmark, split), ("clean-regression", benchmark, split),
                  ("unknown-regression", benchmark, split), ("untruncated-regression", benchmark, split)]
        if split == "all":
            tasks.append(("subsets-regression", benchmark, split))
    tasks += [("regression-effects", benchmark, reference) for benchmark in REGRESSION_BENCHMARKS
              for reference in ("64k", "16k")]
    for benchmark, split in all_tasks_boards():
        tasks += [("all-tasks", benchmark, split), ("all-tasks-clean", benchmark, split),
                  ("all-tasks-unknown", benchmark, split), ("all-tasks-untruncated", benchmark, split)]
        if split == "all":
            tasks.append(("all-tasks-subsets", benchmark, split))
    tasks += [("real-target",), ("transform-named",)]
    parts = [("ensemble-part", "llm", weight) for weight in ENSEMBLE_WEIGHTS] if ensembles else []
    parts += [("ensemble-part", "control", weight) for weight in ENSEMBLE_WEIGHTS] if ensembles else []
    parts += [("ensemble-part", "alone", 1.0)] if ensembles else []
    with TaskPool(jobs) as pool:
        # The rows of the ensembles take the longest and the ensemble fits wait for them, so they start first.
        futures = {task: pool.submit(task) for task in sorted(parts + tasks, key=task_cost, reverse=True)}
        if ensembles:
            part_rows = {task: futures[task].result() for task in parts}
            tick("rows of the ensembles")
            suites = {split: present_suites(with_binned_multabench(subsets[split])) for split in SPLITS}
            boards = ensemble_boards()
            blend_extra = pd.concat([part_rows[task] for task in parts], ignore_index=True)
            for benchmark, split in boards:
                task = ("blend-fit", benchmark, split, extra_board_rows(blend_extra, benchmark, split, suites[split]))
                futures[task[:3]] = pool.submit(task)
            for weight in ENSEMBLE_WEIGHTS:
                extra = part_rows[("ensemble-part", "llm", weight)]
                for benchmark, split in boards:
                    task = ("ensemble-fit", weight, benchmark, split,
                            extra_board_rows(extra, benchmark, split, suites[split]))
                    futures[task[:4]] = pool.submit(task)
        results_of = {task: future.result() for task, future in futures.items()}
    _SHARED.clear()

    models: dict[str, dict] = {}
    merge = lambda found: [models.setdefault(model, entry) for model, entry in found.items()]
    elo, elo_abs, auc, recipes = [], [], [], []
    for benchmark in BENCHMARKS:
        for split in splits_of(benchmark):
            main_elo, main_abs, main_auc, main_recipes, main_models = results_of[("main", benchmark, split)]
            elo, elo_abs, recipes = elo + main_elo, elo_abs + main_abs, recipes + main_recipes
            if benchmark != IMAGE:
                for kind in ("cards", "refs"):
                    block_elo, block_abs, block_auc, block_models = results_of[(kind, benchmark, split)]
                    merge(block_models)
                    elo, elo_abs, auc = elo + block_elo, elo_abs + block_abs, auc + block_auc
            auc += main_auc
            merge(main_models)
    if previous is None:
        ens_elo, ens_abs, ens_auc, ens_models = [], [], [], list(ensembles)
        blend_elo, blend_abs, blend_auc, blend_partners = [], [], [], []
        if ensembles:
            for weight in ENSEMBLE_WEIGHTS:
                for board in ensemble_boards():
                    block_elo, block_abs, block_auc = results_of[("ensemble-fit", weight, *board)]
                    ens_elo, ens_abs, ens_auc = ens_elo + block_elo, ens_abs + block_abs, ens_auc + block_auc
            for board in ensemble_boards():
                block_elo, block_abs, block_auc = results_of[("blend-fit", *board)]
                blend_elo, blend_abs, blend_auc = blend_elo + block_elo, blend_abs + block_abs, blend_auc + block_auc
            blend_partners = blend_partner_list(ensembles)
    else:
        ens_elo, ens_abs, ens_auc, ens_models, blend_elo, blend_abs, blend_partners = reused_ensembles(previous)
        blend_auc = []
    elo, elo_abs, auc = elo + ens_elo, elo_abs + ens_abs, auc + ens_auc + blend_auc
    for model in ens_models:
        base = models.get(model) or {"name": name_of(model)}
        models[virtual(model)] = {"id": virtual(model), "name": f"{base['name']} + TabPFN v3.5", "kind": "ensemble",
                                  "family": "ensemble", "parameters": None, "tables": None, "llm": model,
                                  "realTarget": model in REAL_TARGET_ENSEMBLES}
    effect_list = [row for benchmark in BENCHMARKS for reference in ("64k", "16k")
                   for row in results_of[("effects", benchmark, reference)]]
    effects, arms = effect_arms(effect_list, models)
    bag_abs, bag_pairs = [], []
    for benchmark in BAG_BENCHMARKS:
        block_rows, block_pairs = results_of[("bagging", benchmark)]
        bag_abs, bag_pairs = bag_abs + block_rows, bag_pairs + block_pairs
    effects += recipes
    arms += [{"id": arm, "group": "Training recipe", "name": name, "reference": "64k"}
             for arm, name in RECIPE_NAMES.items() if any(row[1] == arm for row in recipes)]
    reg_models: dict[str, dict] = {}
    reg_elo, reg_abs, reg_metric, reg_effects, reg_arms = merge_regression(
        {board: results_of[("regression", *board)] for board in regression_boards()},
        {(benchmark, reference): results_of[("regression-effects", benchmark, reference)]
         for benchmark in REGRESSION_BENCHMARKS for reference in ("64k", "16k")}, reg_models)
    merge(reg_models)
    elo, elo_abs, auc, effects = elo + reg_elo, elo_abs + reg_abs, auc + reg_metric, effects + reg_effects
    arms = arms + [arm for arm in reg_arms if arm["id"] not in {a["id"] for a in arms}]
    task_partners: dict[str, str] = {}
    for board in all_tasks_boards():
        block_elo, block_abs, block_partners = results_of[("all-tasks", *board)]
        elo, elo_abs = elo + block_elo, elo_abs + block_abs
        task_partners.update(block_partners)
    clean_elo, clean_abs = [], []
    for benchmark in BENCHMARKS:
        if benchmark == IMAGE:
            continue
        for split in splits_of(benchmark):
            for kind in ("clean", "cards-clean"):
                block_elo, block_abs = results_of[(kind, benchmark, split)]
                clean_elo, clean_abs = clean_elo + block_elo, clean_abs + block_abs
    for board in regression_boards():
        block_elo, block_abs = results_of[("clean-regression", *board)]
        clean_elo, clean_abs = clean_elo + block_elo, clean_abs + block_abs
    for board in all_tasks_boards():
        block_elo, block_abs = results_of[("all-tasks-clean", *board)]
        clean_elo, clean_abs = clean_elo + block_elo, clean_abs + block_abs
    unknown_elo, unknown_abs = [], []
    for benchmark in BENCHMARKS:
        if benchmark == IMAGE:
            continue
        for split in splits_of(benchmark):
            for kind in ("unknown", "cards-unknown"):
                block_elo, block_abs = results_of[(kind, benchmark, split)]
                unknown_elo, unknown_abs = unknown_elo + block_elo, unknown_abs + block_abs
    for board in regression_boards():
        block_elo, block_abs = results_of[("unknown-regression", *board)]
        unknown_elo, unknown_abs = unknown_elo + block_elo, unknown_abs + block_abs
    for board in all_tasks_boards():
        block_elo, block_abs = results_of[("all-tasks-unknown", *board)]
        unknown_elo, unknown_abs = unknown_elo + block_elo, unknown_abs + block_abs
    untrunc_elo, untrunc_abs = [], []
    for benchmark in BENCHMARKS:
        if benchmark == IMAGE:
            continue
        for split in splits_of(benchmark):
            block_elo, block_abs = results_of[("untruncated", benchmark, split)]
            untrunc_elo, untrunc_abs = untrunc_elo + block_elo, untrunc_abs + block_abs
    for board in regression_boards():
        block_elo, block_abs = results_of[("untruncated-regression", *board)]
        untrunc_elo, untrunc_abs = untrunc_elo + block_elo, untrunc_abs + block_abs
    for board in all_tasks_boards():
        block_elo, block_abs = results_of[("all-tasks-untruncated", *board)]
        untrunc_elo, untrunc_abs = untrunc_elo + block_elo, untrunc_abs + block_abs
    # Set 0 (all families) is the bootstrapped unknown fit; the other sets have point estimates only.
    subset_elo, subset_abs = [], []
    for index in range(1, len(subsets_of_families)):
        blocks = [results_of[(kind, benchmark, "all")][index - 1] for benchmark in BENCHMARKS if benchmark != IMAGE
                  for kind in ("subsets", "cards-subsets")]
        blocks += [results_of[("subsets-regression", benchmark, "all")][index - 1] for benchmark in REGRESSION_BENCHMARKS]
        blocks += [results_of[("all-tasks-subsets", *board)][index - 1] for board in all_tasks_boards()
                   if board[1] == "all"]
        for block_elo, block_abs in blocks:
            subset_elo += [[index, *row[:5], row[7]] for row in block_elo]
            subset_abs += [[index, *row[:5], row[7]] for row in block_abs]
    for model, entry in models.items():
        if entry.get("kind") not in ("ensemble", "card") and (family := memory_family(model)) is not None:
            entry["memFamily"] = family
    seen = {row[2] for row in elo} | {row[1] for row in auc} | {row[3] for row in effects}
    seen |= {virtual(model) for model in ens_models}
    tick("merged")
    return {"shots": list(ABSOLUTE_SHOTS),
            "benchmarks": {"classification": list(BENCHMARKS), "regression": list(REGRESSION_BENCHMARKS),
                           ALL_TASKS: sorted({board[0] for board in all_tasks_boards()}, key=BENCHMARKS.index)},
            "splits": {task: {b: list(SPLITS) for b in SPLIT_BENCHMARKS}
                       for task in ("classification", "regression", ALL_TASKS)},
            "taskPartners": task_partners,
            "r2Floor": R2_FLOOR,
            "models": [models[m] for m in sorted(models) if m in seen],
            "elo": elo, "eloAbs": elo_abs, "auc": auc, "eloClean": clean_elo, "eloAbsClean": clean_abs,
            "eloUnknown": unknown_elo, "eloAbsUnknown": unknown_abs,
            "fullCtx": full_context_points(loaded),
            "eloUntrunc": untrunc_elo, "eloAbsUntrunc": untrunc_abs, "truncGroups": truncated_groups(),
            "memSets": [{"families": families, "datasets": ids} for families, ids in subsets_of_families],
            "memSetOf": subset_of,
            "eloSubset": subset_elo, "eloAbsSubset": subset_abs,
            "memorized": memorized, "bootstrap": bootstrap, "effects": effects, "arms": arms,
            "ensembleWeights": list(ENSEMBLE_WEIGHTS) if ens_models else [],
            "realTarget": results_of[("real-target",)],
            "transformNamed": results_of[("transform-named",)],
            "compute": compute_rows(loaded, models, Path("results/family-token-audit/compute"),
                                    Path("results/model-parameters.json")),
            "blendElo": blend_elo, "blendAbs": blend_abs, "blendPartners": blend_partners, "bagAbs": bag_abs, "bagPairs": bag_pairs,
            "exported": datetime.date.today().isoformat()}


def reused_ensembles(previous):
    """The ensemble and blend rows of an earlier export, in the layout that
    ``export`` merges the rows of ``ensemble_rows`` and ``blend_rows``.

    The ensemble rows in ``elo``, ``eloAbs`` and ``auc`` name an ``ens:``
    player. The AUC rows of the blend controls name one too, so they come
    back with the ensemble AUC rows."""

    ensemble = lambda model: str(model).startswith(ENSEMBLE_PREFIX)
    models = [model["llm"] for model in previous["models"] if model.get("kind") == "ensemble"]
    return ([row for row in previous["elo"] if ensemble(row[2])],
            [row for row in previous["eloAbs"] if ensemble(row[2])],
            [row for row in previous["auc"] if ensemble(row[1])],
            models, previous["blendElo"], previous["blendAbs"], previous["blendPartners"])


def classification_subsets(everything):
    """The classification rows, and the all / text / no-text subsets of them."""

    frame = everything[everything["task_type"].eq("classification") | everything["task_type"].isna()]
    return frame, text_subsets(frame)


def present_suites(frame):
    """The suites of the aggregate that have rows in ``frame``."""

    labels = set(frame["benchmark"].astype(str))
    return tuple(suite for suite in AGGREGATE_SUITES
                 if any(label == suite or label.startswith(f"{suite}-") for label in labels))


def pool_present_suites(frame):
    """``pool_suites`` over the suites that have rows in ``frame``.

    The no-text subset holds BeyondArena tables only, and ``pool_suites`` pools
    a label only when every suite it names has it.
    """

    return pool_suites(frame, suites=present_suites(frame))


def text_subsets(frame):
    """The all / text / no-text subsets of ``frame``."""

    group = frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"])
    text = is_text_table(group)
    return {"all": frame, "text": frame[text], "no-text": frame[~text]}


def ensemble_boards():
    """The (benchmark, split) boards that rate the ensembles."""

    return [(benchmark, split) for benchmark in BENCHMARKS if benchmark != IMAGE for split in splits_of(benchmark)]


def extra_board_rows(extra, benchmark, split, suites):
    """The rows of the ensemble players ``extra`` that the fit of one board reads.

    ``extra`` holds the rows of ``explorer_ensemble.frame_at`` (real-target
    ensembles under the label of the 64k cell) or of
    ``ensemble_controls.frame_at``. ``suites`` are the suites of the pooled
    label on this split. The rows go through the steps that give the board its
    main rows (``export``): a player enters the pooled label only with a cell
    on every suite."""

    frame = extra[extra["task_type"].eq("classification") | extra["task_type"].isna()]
    frame = text_subsets(frame)[split]
    if benchmark == AGGREGATE:
        frame = pool_suites(with_binned_multabench(frame), suites=suites)
    return board_rows(frame, benchmark)


def ensemble_fit(benchmark, split, extra):
    """``(benchmark, split, fit_frame, chosen, kwargs, ids)`` of the fit of one
    board over its main players and the ensemble players ``extra``
    (``extra_board_rows``). ``ids`` are the ensemble player ids."""

    ids = set(extra["model"].astype(str).unique())
    source = pd.concat([_SHARED["sources"][(benchmark, split)], extra], ignore_index=True)
    fit_frame, chosen = players(source, benchmark)
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="classification", models=tuple(chosen), pooled=False)
    return benchmark, split, fit_frame, chosen, kwargs, ids


def ensemble_rows(benchmark, split, fit_frame, chosen, kwargs, ids):
    """Elo, absolute Elo and ROC AUC rows of the LLM + TabPFN v3.5 ensembles at one slider weight on one board.

    Each weight has its own fit per benchmark and split: every player of the
    main fit plus the ensemble players at that weight. The page shows the
    ensemble players from these fits and every other player from the main fit,
    which the extra players move by a few Elo at most. The rows name the player
    ``ens:<model>@<weight>``; the page maps the slider's weight to them. The
    ensembles get no bootstrap intervals."""

    table = elo_table(fit_frame, **kwargs)
    elo = [[benchmark, split, chosen[row.model], int(row.shot), finite(row.elo), None, None, "classification"]
           for row in table.itertuples() if chosen.get(row.model) in ids]
    mine = {player: model for player, model in chosen.items() if model in ids}
    elo_abs = absolute_rows(fit_frame, split, mine, 0, "classification", **kwargs)
    auc = []
    if split == "all":
        scores = protocol_scores(fit_frame, benchmark=benchmark, shots=EXPLORER_SHOTS,
                                 scope="classification", models=tuple(mine), metric="roc_auc")
        per_dataset = scores.groupby(["model", "shot", "dataset_group"])["value"].mean().reset_index()
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        auc = [[benchmark, chosen[row.model], int(row.shot), str(row.dataset_group), finite(row.value), int(flag),
                "classification"] for row, flag in zip(per_dataset.itertuples(), flags)]
    return elo, elo_abs, auc


def blend_rows(benchmark, split, fit_frame, chosen, kwargs, ids):
    """Elo, absolute Elo and ROC AUC rows of the Blend view on one board: one
    fit over every player, the ensembles at every weight and the control pairs
    of ``tools/ensemble_controls.py``; the partners that are no player of the
    main fit also play at weight 1.

    The Elo rows are ``[benchmark, split, player, k, elo]`` for the ensemble
    players, their LLMs (weight 1) and TabPFN v3.5 (weight 0). The AUC rows are
    those of the control pairs; the LLM ensembles have theirs from ``ensemble_rows``."""

    solo = set(_SHARED["ensembles"]) | set(CONTROL_SOLO.values()) | {"tabpfnv3p5"}
    mine = {player: model for player, model in chosen.items() if model in ids or model in solo}
    table = elo_table(fit_frame, **kwargs)
    elo = [[benchmark, split, mine[row.model], int(row.shot), finite(row.elo)]
           for row in table.itertuples() if row.model in mine]
    elo_abs = [row[:5] for row in absolute_rows(fit_frame, split, mine, 0, "classification", **kwargs)]
    auc = []
    if split == "all":
        controls = tuple(player for player, model in chosen.items()
                         if model in ids and model.removeprefix(ENSEMBLE_PREFIX).rpartition("@")[0] in CONTROLS)
        scores = protocol_scores(fit_frame, benchmark=benchmark, shots=EXPLORER_SHOTS,
                                 scope="classification", models=controls, metric="roc_auc")
        per_dataset = scores.groupby(["model", "shot", "dataset_group"])["value"].mean().reset_index()
        flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
        auc = [[benchmark, chosen[row.model], int(row.shot), str(row.dataset_group), finite(row.value), int(flag),
                "classification"] for row, flag in zip(per_dataset.itertuples(), flags)]
    return elo, elo_abs, auc


def blend_partner_list(ensembles):
    """The partners of the Blend view: the LLMs with ensemble inputs and the controls."""

    partners = [{"id": model, "name": name_of(model), "solo": model, "llm": True} for model in ensembles]
    partners += [{"id": p, "name": CONTROLS[p][0], "solo": CONTROL_SOLO.get(p), "llm": CONTROLS[p][1] != "baseline"}
                 for p in CONTROLS]
    return partners


#: Evaluation-condition arms the Effects view reads, keyed by the label suffix
#: after ``<suite>-`` with any ``-budget64k`` removed: (group, name).
ARMS = {
    "schema-card": ("Prompt additions", "Schema card (Gemini)"),
    "schema-card-shuffled": ("Prompt additions", "Schema card of another table"),
    "schema-card-cap512": ("Prompt additions", "Schema card (Gemini, 512 tokens)"),
    "schema-card-cap512-shuffled": ("Prompt additions", "Schema card (Gemini, 512 tokens) of another table"),
    "self-card-qwen35-27b": ("Prompt additions", "Self-written card (Qwen 3.5 27B)"),
    "self-card-qwen35-27b-cap512": ("Prompt additions", "Self-written card (27B, 512 tokens)"),
    "self-card-qwen35-27b-cap512-v3": ("Prompt additions", "Self-generated description (27B, 512 tokens, real target)"),
    "self-card-qwen35-27b-cap512-v3-shuffled": ("Prompt additions",
                                                "Self-generated description (27B, 512 tokens, real target) of another table"),
    "self-card-qwen35-27b-shuffled": ("Prompt additions", "Self-written card (27B) of another table"),
    "self-card-qwen35-9b": ("Prompt additions", "Self-written card (Qwen 3.5 9B)"),
    "self-card-qwen35-9b-cap512": ("Prompt additions", "Self-written card (9B, 512 tokens)"),
    "self-card-qwen35-9b-shuffled": ("Prompt additions", "Self-written card (9B) of another table"),
    "structural": ("Information removed", "Column names stripped"),
    "names-target": ("Information removed", "Column and target names stripped"),
    "values-classes": ("Information removed", "Values and class labels stripped"),
    "anonymized": ("Information removed", "Everything stripped"),
    # The plain 64k render, which says "target" for every table (``promote_real_target``).
    "removed-target": ("Information removed", "Target name removed"),
    # The STRABLE v1 render of a bins100-trained model, whose target name does
    # not say how upstream transformed the stored target (``bins100_as_real_target``).
    "transform-unnamed": ("Information removed", "Target transform not named"),
    "no-text": ("Information removed", "Text columns removed"),
    "no-numbers": ("Information removed", "Numeric columns removed"),
    # The image board's same episodes with the images removed (the image_gap contrast).
    "noimg": ("Information removed", "Images removed"),
    "deranged-names": ("Label tests", "Wrong class names"),
    "class-names": ("Label tests", "Class names as answers"),
    "label-shuffle": ("Label tests", "Labels shuffled"),
    "label-cyclic": ("Label tests", "Labels shifted cyclically"),
    "bins100": ("Regression answers", "100 z-score bins, sampled median"),
    "bins100-expected": ("Regression answers", "100 z-score bins, expected bin"),
    "zscore": ("Regression answers", "z-score answers, sampled median"),
    "mantissa": ("Regression answers", "Mantissa and exponent, sampled median"),
    "median": ("Regression answers", "Plain digits, sampled median"),
}
#: Support-subset bags of one checkpoint, scored at k=128 against its single 128-row prompt.
BAGS = {"-bag32": "Bagging 4 x 32 rows", "-bag32x2": "Bagging 2 x 32 rows", "-bag32x1": "One 32-row subset",
        "-bag32-geo": "Bagging 4 x 32 rows, geometric mean", "-cat2x32": "One 64-row prompt"}
BUDGET_SUFFIX = "-budget64k"


def arm_labels(frame, benchmark):
    """``{label suffix: (arm id, reference)}`` of the arms ``benchmark`` has."""

    found = {}
    for label in frame["benchmark"].dropna().unique():
        label = str(label)
        if not label.startswith(f"{benchmark}-"):
            continue
        rest = label[len(benchmark) + 1:]
        arm = rest.removesuffix(BUDGET_SUFFIX)
        if arm in ARMS:
            found[rest] = (rest, "64k" if rest.endswith(BUDGET_SUFFIX) else "16k")
    return found


def bag_parent(model: str, observed: set[str]) -> tuple[str, str] | None:
    """``(parent model, bag suffix)`` of a bag player's model, or None."""

    for suffix in sorted(BAGS, key=len, reverse=True):
        if model.endswith(suffix):
            stem = model[: -len(suffix)]
            if stem in observed:
                return stem, suffix
            # The 256k bags name the run without its job hash.
            matches = sorted(m for m in observed if re.fullmatch(re.escape(stem) + r"-[0-9a-f]{8}", m))
            return (matches[0], suffix) if matches else None
    return None


#: The suites of the Bagging view.
BAG_BENCHMARKS = ("beyondarena", "strable", "multabench", AGGREGATE)


#: The pairs of the Bagging view: (bag over some rows, the single prompt over the same rows).
#: ``None`` is the model's own single 128-row prompt.
BAG_PAIRS = {"128": ("-bag32", None), "64": ("-bag32x2", "-cat2x32")}


def bagging_rows(source, benchmark, bootstrap):
    """The absolute Elo rows and the pair rows of the Bagging view on one suite.

    The suite gets one absolute fit over every 64k player and the support bags
    of each bagged model, so a bag at k=128 compares directly with the same
    model's single prompt at any k. The Elo rows are ``[benchmark, player, k,
    elo, lo, hi]``; a bag player has the name ``bag<suffix>|<model>``, as the
    arm ids of the Effects view. The pair rows are ``[benchmark, model, rows,
    delta, lo, hi]``: a bag minus the single prompt over the same support rows
    (``BAG_PAIRS``), with the interval of the difference inside each bootstrap
    replicate."""

    rows, pairs = [], []
    fit_frame, chosen = players(source, benchmark, keep_skipped=True)
    names = {base_model(p) for p in chosen if p.endswith(f"{ARM_SEPARATOR}{ARM}")}
    bags, mine = {}, {}
    for player, model in chosen.items():
        parent = bag_parent(model, names) if player.endswith(f"{ARM_SEPARATOR}{ARM}") else None
        if parent is not None:
            bags[player] = f"bag{parent[1]}|{parent[0]}"
        elif not skipped(model):
            mine[player] = model
    if not bags:
        return rows, pairs
    mine.update(bags)
    boot = absolute_elo_bootstrap(fit_frame, replicates=bootstrap, shots=EXPLORER_SHOTS,
                                  anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                                  scope="classification", models=tuple(mine))
    table = boot.table()
    rows += [[benchmark, mine[row.model], int(row.shot), finite(row.elo),
              finite(getattr(row, "elo_lo", None)), finite(getattr(row, "elo_hi", None))]
             for row in table.itertuples() if row.model in mine]
    point = table[table["shot"].eq(128)].set_index("model")["elo"]
    reps = boot.elo.get(128)
    player_of = {name: player for player, name in mine.items()}
    for parent in sorted({name.partition("|")[2] for name in bags.values()}):
        for size, (bag, single) in BAG_PAIRS.items():
            a = player_of.get(f"bag{bag}|{parent}")
            b = player_of.get(parent if single is None else f"bag{single}|{parent}")
            if a not in point.index or b not in point.index:
                continue
            lo = hi = None
            if reps is not None and a in reps and b in reps:
                draws = (reps[a] - reps[b]).dropna()
                if len(draws) > 1:
                    lo, hi = float(draws.quantile(0.025)), float(draws.quantile(0.975))
            pairs.append([benchmark, parent, size, finite(point[a] - point[b]), finite(lo), finite(hi)])
    print(f"bagging fit {benchmark}: {len(bags)} bags", flush=True)
    return rows, pairs


def paired_auc(scores, player, reference, shot, replicates, rng):
    """Mean over datasets of the AUC difference, its 95% interval and the dataset count."""

    cell = scores[scores["shot"].eq(shot) & scores["model"].isin([player, reference])]
    wide = cell.pivot_table(index="dataset_group", columns="model", values="value", aggfunc="mean")
    if player not in wide or reference not in wide:
        return None, None, None, 0
    diff = (wide[player] - wide[reference]).dropna().to_numpy()
    if not len(diff):
        return None, None, None, 0
    lo = hi = None
    if replicates:
        draws = diff[rng.integers(0, len(diff), size=(replicates, len(diff)))].mean(axis=1)
        lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
    return float(diff.mean()), lo, hi, len(diff)


def effect_fit(frame, benchmark, reference, labels, bootstrap, scope="classification", absolute=False,
               shots=EXPLORER_SHOTS):
    """Every (arm, model) contrast of one benchmark under one reference render.

    ``reference`` is ``"64k"`` (arms against ``<model> @ budget64k``, baselines on
    full support) or ``"16k"`` (arms against the plain cell). The fit is one fit
    per k; with ``absolute``, every (model, k) is a player of one fit
    (``rating_table.absolute_elo_bootstrap``) and a contrast is still taken at one k.
    ``shots`` can add k=0 to an absolute fit (``ABSOLUTE_SHOTS``)."""

    if reference == "64k":
        frame, chosen = players(frame, benchmark, keep_skipped=True)
    else:
        observed = set(frame.loc[frame["benchmark"].eq(benchmark), "model"].astype(str))
        chosen = {m: m for m in observed if m in BASELINES or m in API_MODELS}
    plain_player = (lambda m: f"{m}{ARM_SEPARATOR}{ARM}") if reference == "64k" else (lambda m: m)
    observed = set(frame.loc[frame["benchmark"].eq(benchmark), "model"].astype(str))
    pairs = []  # (arm id, arm player, reference player, model)
    for rest, (arm, ref) in labels.items():
        if ref != reference:
            continue
        frame, arm_players = fold_arm(frame, benchmark, rest)
        for player in arm_players:
            model = base_model(player)
            if plain_player(model) in observed or model in API_MODELS:
                pairs.append((arm, player, plain_player(model) if model not in API_MODELS else model, model))
    if reference == "64k":
        names = {base_model(p) for p in chosen if p.endswith(f"{ARM_SEPARATOR}{ARM}")}
        for player in [p for p in chosen if p.endswith(f"{ARM_SEPARATOR}{ARM}")]:
            parent = bag_parent(base_model(player), names)
            if parent is not None and plain_player(parent[0]) in chosen:
                pairs.append((f"bag{parent[1]}", player, plain_player(parent[0]), parent[0]))
    if not pairs:
        return []
    needed = dict.fromkeys([*chosen, *(p for _, a, r, _ in pairs for p in (a, r))])
    kwargs = dict(shots=shots, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope=scope, models=tuple(needed), pooled=False, absolute=absolute)
    if bootstrap:
        boot = elo_bootstrap(frame, replicates=bootstrap, **kwargs)
        point, reps = boot.point, boot.elo
    else:
        point, reps = elo_table(frame, **kwargs), {}
    point = point.set_index(["model", "shot"])["elo"]
    scores = metric_scores(frame, benchmark, tuple(needed), scope)
    rng = np.random.default_rng(20261016)
    rows = []
    for arm, player, ref_player, model in pairs:
        for shot in shots:
            if (player, shot) not in point.index or (ref_player, shot) not in point.index:
                continue
            delta = float(point[(player, shot)] - point[(ref_player, shot)])
            lo = hi = None
            frame_reps = reps.get(shot)
            if frame_reps is not None and player in frame_reps and ref_player in frame_reps:
                draws = (frame_reps[player] - frame_reps[ref_player]).dropna()
                if len(draws) > 1:
                    lo, hi = float(draws.quantile(0.025)), float(draws.quantile(0.975))
            d_auc, a_lo, a_hi, n = paired_auc(scores, player, ref_player, shot, bootstrap, rng)
            rows.append([benchmark, arm, reference, model, int(shot), finite(delta), finite(lo), finite(hi),
                         finite(d_auc), finite(a_lo), finite(a_hi), n, scope])
    return rows


def effect_arms(rows, models):
    """The Effects rows with their arm list; adds each paired model to ``models``."""

    for row in rows:
        model = row[3]
        models.setdefault(model, {**model_entry(model), "effectsOnly": True})
    arms = {}
    for row in rows:
        arm, reference = row[1], row[2]
        if arm.startswith("bag-"):
            group, name = "Support bagging", BAGS[arm[3:]]
        else:
            group, name = ARMS[arm.removesuffix(BUDGET_SUFFIX)]
            if reference == "16k":
                name += " (16k render)"
        arms[arm] = {"id": arm, "group": group, "name": name, "reference": reference}
    return rows, sorted(arms.values(), key=lambda a: (a["group"], a["name"]))


#: The regression view: the three suites and their pooled fit. As in the
#: classification view, every LLM point is a 64k-budget cell against the
#: baselines fitted on the full support; the arm effects stay 16k reads.
REGRESSION_BENCHMARKS = ("beyondarena", "strable", "multabench", AGGREGATE)
#: Legacy runs of the old Qwen 2.5 pipeline.
REGRESSION_SKIPPED = re.compile(r"^(qwen2\.5-|t4-sft-)")
#: Each table's R² is floored here before any mean: a parse failure or a badly
#: scaled prediction gives R² down to -1e14, which no mean survives. The Elo
#: games compare models on each table's protocol metric and need no floor.
R2_FLOOR = -1.0


def metric_scores(frame, benchmark, models, scope):
    """Split-mean ROC AUC (classification) or floored R² (regression) per (model, shot, dataset)."""

    metric = "roc_auc" if scope == "classification" else "r2"
    scores = protocol_scores(frame, benchmark=benchmark, shots=EXPLORER_SHOTS, scope=scope,
                             models=models, metric=metric)
    if scope == "regression":
        scores = scores.assign(value=scores["value"].clip(lower=R2_FLOOR))
    return scores.groupby(["model", "shot", "dataset_group"])["value"].mean().reset_index()


def regression_boards():
    """The (benchmark, split) boards of the regression view."""

    return [(benchmark, split) for benchmark in REGRESSION_BENCHMARKS for split in splits_of(benchmark)]


def clean_regression_block(source, benchmark, split, bootstrap, memorized, unknown=False, truncated=False):
    """One regression board of ``regression_block`` with each model's memorized datasets out
    (with ``unknown``, every dataset that any family memorized out). The board also rates the
    answer-format players (``format_clean_rows``). With ``truncated``, the board leaves out
    the truncated games of ``drop_truncated`` instead of memorized datasets."""

    elo, elo_abs = clean_rows(source, benchmark, split, bootstrap, memorized, "regression", unknown, truncated)
    block_elo, block_abs = format_clean_rows(source, benchmark, split, bootstrap, memorized, unknown, truncated)
    return elo + block_elo, elo_abs + block_abs


def metric_rows(benchmark, per_dataset, scope):
    """One metric row per (model, k, dataset), flagged text or not; the page filters on the flag."""

    flags = is_text_table(per_dataset["dataset_group"].astype(str).str.split("/").str[-1])
    return [[benchmark, row.model, int(row.shot), str(row.dataset_group), finite(row.value), int(flag), scope]
            for row, flag in zip(per_dataset.itertuples(), flags)]


def regression_block(source, benchmark, split, bootstrap):
    """The regression rows of one board: Elo and absolute Elo of the main players, the references,
    the answer formats and the floored R² per dataset. None if the board has no player.

    ``scores`` holds the R² rows of a suite board over all tables, for the pooled board: the pooled
    label keeps each suite's protocol metric, and BeyondArena's is RMSE, so the aggregate's R² rows
    are the suites' own R² rows (``merge_regression``)."""

    fit_frame, chosen = players(source, benchmark)
    chosen = {player: model for player, model in chosen.items()
              if model != "majority" and not REGRESSION_SKIPPED.search(model)}
    if not chosen:
        return None
    models: dict[str, dict] = {}
    kwargs = dict(shots=EXPLORER_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                  scope="regression", models=tuple(chosen), pooled=False)
    table = (elo_bootstrap(fit_frame, replicates=bootstrap, **kwargs).table() if bootstrap
             else elo_table(fit_frame, **kwargs))
    elo = [[benchmark, split, model, int(row.shot), finite(row.elo), finite(getattr(row, "elo_lo", None)),
            finite(getattr(row, "elo_hi", None)), "regression"]
           for row in table.itertuples() if (model := chosen.get(row.model)) is not None]
    elo_abs = absolute_rows(fit_frame, split, chosen, bootstrap, "regression", **kwargs)
    ref_elo, ref_abs, metric = reference_rows(source, benchmark, split, bootstrap, models, "regression")
    elo, elo_abs = elo + ref_elo, elo_abs + ref_abs
    fmt_elo, fmt_abs, fmt_metric = format_rows(source, benchmark, split, bootstrap, models)
    elo, elo_abs, metric = elo + fmt_elo, elo_abs + fmt_abs, metric + fmt_metric
    for model in chosen.values():
        models.setdefault(model, model_entry(model))
    scores = None
    if split == "all" and benchmark != AGGREGATE:
        per_dataset = metric_scores(fit_frame, benchmark, tuple(chosen), "regression")
        per_dataset = per_dataset.assign(model=per_dataset["model"].map(chosen))
        scores = per_dataset.assign(dataset_group=f"{benchmark}/" + per_dataset["dataset_group"].astype(str))
        metric = metric + metric_rows(benchmark, per_dataset, "regression")
    return {"elo": elo, "abs": elo_abs, "metric": metric, "models": models, "scores": scores,
            "chosen": sorted(set(chosen.values()))}


def merge_regression(blocks, effects_of, models):
    """The regression rows of the export: Elo, absolute Elo, floored R² per dataset, the arm effects
    and the arm list. ``blocks`` maps each board to its ``regression_block``; ``effects_of`` maps
    (benchmark, reference) to the ``effect_fit`` rows against the 64k and the 16k reference, which
    count only for a benchmark with Elo rows. Adds each model to ``models``."""

    elo, elo_abs, metric, effects, arms = [], [], [], [], {}
    suite_scores = []
    for benchmark in REGRESSION_BENCHMARKS:
        rated = False
        for split in splits_of(benchmark):
            block = blocks[(benchmark, split)]
            if block is None:
                continue
            rated = rated or bool(block["elo"])
            elo, elo_abs, metric = elo + block["elo"], elo_abs + block["abs"], metric + block["metric"]
            for model, entry in block["models"].items():
                models.setdefault(model, entry)
            if split != "all":
                continue
            if benchmark == AGGREGATE:
                per_dataset = pd.concat(suite_scores, ignore_index=True)
                per_dataset = per_dataset[per_dataset["model"].isin(set(block["chosen"]))]
                metric = metric + metric_rows(benchmark, per_dataset, "regression")
            else:
                suite_scores.append(block["scores"])
        if not rated:
            continue
        for reference in ("64k", "16k"):
            effects.extend(effects_of[(benchmark, reference)])
    for row in effects:
        models.setdefault(row[3], {**model_entry(row[3]), "effectsOnly": True})
        group, name = ARMS[row[1].removesuffix(BUDGET_SUFFIX)]
        reference = row[2]
        arms[row[1]] = {"id": row[1], "group": group, "name": name + (" (16k render)" if reference == "16k" else ""),
                        "reference": reference}
    return elo, elo_abs, metric, effects, sorted(arms.values(), key=lambda a: (a["group"], a["name"]))


#: Training-recipe contrasts: a run trained with another recipe minus its plain
#: twin (the 1-epoch schedule-end run on the same tables), both in the joint fit.
#: The row is filed under the twin, so the bar shows on the twin's waterfall.
RECIPES = {"-distill9b-": "recipe-distill9b", "-kmix128-": "recipe-kmix128", "-lora32-": "recipe-lora32", "-delta-mix-": "recipe-delta-mix",
           "-2-epoch-": "recipe-2-epoch"}
RECIPE_NAMES = {"recipe-kmix128": "Trained with k mix to 128", "recipe-lora32": "Trained with LoRA rank 32",
                "recipe-delta-mix": "Trained with the delta mix", "recipe-2-epoch": "Trained for 2 epochs",
                "recipe-distill9b": "Distilled from the 9B"}
#: A distilled student (``...-nested-wsds-distill9b-<N>-tables-<job>``) has as its twin
#: the same model trained on the same N tables without the 9B teacher.
DISTILL_RUN = re.compile(r"^(.+)-distill9b-(\d+-tables)-[0-9a-f]{8}$")
RECIPE_TABLES = re.compile(r"-(\d+)-tables-")


def recipe_twin(model: str, models: set[str]) -> str | None:
    """The plain 1-epoch schedule-end 9B run on the same tables as ``model``, or, for a
    distilled student, the same model on the same tables without distillation."""

    if (match := DISTILL_RUN.match(model)) is not None:
        twin = re.compile(rf"^{re.escape(match.group(1))}-{match.group(2)}-[0-9a-f]{{8}}$")
        found = sorted(m for m in models if twin.match(m))
        return found[0] if found else None
    match = RECIPE_TABLES.search(model)
    if match is None:
        return None
    twin = re.compile(rf"^qwen35-9b-scale-end-{match.group(1)}-tables-1-epoch-[0-9a-f]{{8}}$")
    found = sorted(m for m in models if twin.match(m))
    return found[0] if found else None


def recipe_rows(benchmark, frame, chosen, table, boot, bootstrap):
    """Effects rows for the training-recipe contrasts of one fit (the all-datasets fit)."""

    player_of = {model: player for player, model in chosen.items()}
    point = table.set_index(["model", "shot"])["elo"]
    rng = np.random.default_rng(20261018)
    rows, scores = [], None
    for model, player in player_of.items():
        arm = next((arm for key, arm in RECIPES.items() if key in model), None)
        twin = recipe_twin(model, set(player_of)) if arm else None
        if twin is None:
            continue
        reference = player_of[twin]
        if scores is None:
            # One score frame for every pair; ``paired_auc`` takes the two players of a pair from it.
            scores = metric_scores(frame, benchmark, tuple(chosen), "classification")
        for shot in EXPLORER_SHOTS:
            if (player, shot) not in point.index or (reference, shot) not in point.index:
                continue
            delta = float(point[(player, shot)] - point[(reference, shot)])
            lo = hi = None
            draws = boot.elo.get(shot) if boot is not None else None
            if draws is not None and player in draws and reference in draws:
                diff = (draws[player] - draws[reference]).dropna()
                if len(diff) > 1:
                    lo, hi = float(diff.quantile(0.025)), float(diff.quantile(0.975))
            d_auc, a_lo, a_hi, n = paired_auc(scores, player, reference, shot, bootstrap, rng)
            rows.append([benchmark, arm, "64k", twin, int(shot), finite(delta), finite(lo), finite(hi),
                         finite(d_auc), finite(a_lo), finite(a_hi), n, "classification"])
    return rows


def compact(data: dict) -> dict:
    """``data`` with the string fields of the AUC and subset Elo rows replaced by indexes into ``aucStrings``.

    The AUC rows are most of the page; their benchmark, model, dataset and task
    strings repeat on every row. The page decodes them back."""

    strings: dict[str, int] = {}
    index = lambda value: strings.setdefault(value, len(strings))
    rows = [[index(b), index(m), k, index(d), v, t, index(task)] for b, m, k, d, v, t, task in data["auc"]]
    # The subset Elo rows (point estimates only) pack into {set: {"task|benchmark|split": [[model, v per
    # shot in data["shots"] order]]}}, with the model as an index into the same string table and whole
    # Elo points, so the 24 subset boards stay small.
    shots = {k: i for i, k in enumerate(data["shots"])}
    subset = {}
    for key in ("eloSubset", "eloAbsSubset"):
        packed: dict = {}
        for i, b, sp, m, k, v, task in data.get(key, []):
            board = packed.setdefault(str(i), {}).setdefault(f"{task}|{b}|{sp}", {})
            values = board.setdefault(m, [None] * len(shots))
            values[shots[k]] = None if v is None else round(v)
        subset[key] = {i: {cell: [[index(m), *values] for m, values in models.items()] for cell, models in boards.items()}
                       for i, boards in packed.items()}
    return {**data, "auc": rows, **subset, "aucStrings": list(strings)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/model-explorer"),
                        help="the export directory, one file per model (tools/explorer_store.py)")
    parser.add_argument("--html", type=Path, default=None, help="also write the explorer page here")
    parser.add_argument("--bootstrap", type=int, default=0, help="replicates for 95%% Elo intervals")
    parser.add_argument("--light", type=Path, nargs="?", const=Path("results/model-explorer"), default=None,
                        metavar="PREVIOUS",
                        help="do not fit the ensembles and the blend again; copy their rows from PREVIOUS, "
                             "an earlier export directory or JSON file (default results/model-explorer)")
    parser.add_argument("--jobs", type=int, default=default_jobs(),
                        help="fits that run at once (1 = serial; same output)")
    args = parser.parse_args()
    previous = explorer_store.load(args.light) if args.light is not None else None
    data = export(args.results, args.bootstrap, previous, jobs=args.jobs)
    explorer_store.write(data, args.output)
    if args.html is not None:
        # The page loads its data from data.gz.txt next to it: the gzip-compressed
        # JSON as base64 text, since artifacts serve no binary archive type.
        # Publish both files, the data file under the published path "data.gz.txt".
        args.html.write_text((Path(__file__).parent / "model_explorer.template.html").read_text())
        payload = json.dumps(compact(data), separators=(",", ":")).encode()
        packed = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0))
        (args.html.parent / "data.gz.txt").write_bytes(packed)
    print(f"{len(data['models'])} models, {len(data['elo'])} Elo rows, {len(data['auc'])} AUC rows -> {args.output}")


if __name__ == "__main__":
    main()
