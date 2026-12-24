#!/usr/bin/env python
"""Classification or regression Elo against support size for one benchmark, one line per model.

Same ratings as ``figures/plot_elo_dotplot.py`` -- a Bradley-Terry fit over one
game per task table on the table's protocol metric, anchored so the tabular
baselines' mean is 1000 -- read along k instead of down a row of dots, so a
model's trend with more support is the shape of its line. The fit is per k over
every model in ``results``, whichever subset is drawn, so an Elo here is the
same number as in the dot plot and the leaderboard markdown.

``--metric macro_f1`` rates every table on the label each model answered with
instead of on the benchmark's probability metrics, which is the reading that
puts Gemini's elicited probability vector on the same footing as a next-token
distribution. It is a side analysis; the reported figure is the protocol one.

``--datasets text`` (or ``no-text``) fits BeyondArena on the datasets that
upstream flags (or does not flag) ``has_text`` only (``tabgym/data/text_tables.py``).
With ``--benchmark aggregate``, text is those BeyondArena datasets plus every
STRABLE and MulTaBench dataset, the two text suites. The fit is then a separate
fit, so compare a model with the baselines inside one figure, not one Elo
across two figures.

Usage: python figures/plot_elo_vs_k.py [--benchmark strable] [--only baselines] [--output PATH]
       python figures/plot_elo_vs_k.py --scope regression --benchmark multabench
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tools.audit_final_matrix import LEADERBOARD_SHOTS, load_results
from figures.figure_options import SHOW_INTERVALS, SHOW_MARKERS, marker
from figures.legend_order import column_major, strongest_first
from figures.figure_paths import output_path
from tabgym.data.text_tables import beyondarena_text_datasets, is_text_table
from figures.paper_style import column_size, paper_fonts
from figures.plot_elo_dotplot import (
    FOUNDATIONS, GBDTS, GRID, INK, MUTED, QWEN_128K_MODEL,
    QWEN_256K_MODEL, QWEN_256K_2EPOCH_MODEL, QWEN_512K_MODEL, QWEN_512K_2EPOCH_MODEL,
    QWEN_CHAT_128K_MODEL, QWEN_CHAT_256K_MODEL, SURFACE,
    effective_anchors, group_of, metric_phrase_for, rated_models, short_name,
)
from tabgym.benchmark.protocols import (
    AGGREGATE, AGGREGATE_SUITES, BENCHMARK_PROTOCOLS, is_aggregate, protocol_description, protocol_family,
)
from tabgym.leaderboard.aggregate_suites import POOLED_CAPTION, pool_suites
from tabgym.leaderboard.masked_arm import drop_fully_masked
from tabgym.leaderboard.rating_table import PLOT_BOOTSTRAP_REPLICATES, elo_table
from figures.plot_baseline_leaderboard import (
    API_MODELS, BASE_MODEL, COLORS, ELO_ANCHOR_MODELS, ELO_BENCHMARK_TITLES, FULL_DATASET_MODEL, GEMINI38_ELICITED_MODEL, JEV_NATIVE_MODEL,
    QWEN_CHAT_BASE_MODEL, QWEN_KMIX128_256K_MODEL, UNTRAINED_MODELS, display_name, drawable,
    scale_label,
)

#: The 27B run of the model-size ladder, trained with the plain 256k recipe.
QWEN_27B_256K_MODEL = "qwen35-27b-scale-end-256000-tables-1-epoch-01622d40"

#: What the k figure draws: the tabular baselines but majority vote, XGBoost and
#: LightGBM (CatBoost stands for the GBDTs; all three still anchor the fit), the outside references the
#: trained runs are read against (the untrained chat-format Qwen and the
#: frontier API model), and the ladder's chat-format 256k rung. The smaller
#: rungs are left out; with one line per rung the figure stopped being
#: readable, and the largest rung is the one a reader compares the baselines to.
#: Qwen appears in the chat format only; the plain format is read against it on
#: its own figure (PROMPT_FORMAT_MODELS).
HIDDEN_BASELINES = frozenset({"majority", "xgb", "light"})
DRAWN_BASELINES = (*(m for m in GBDTS if m not in HIDDEN_BASELINES), *FOUNDATIONS, FULL_DATASET_MODEL,
                   QWEN_CHAT_BASE_MODEL, GEMINI38_ELICITED_MODEL, JEV_NATIVE_MODEL, QWEN_CHAT_256K_MODEL)
#: The model-size ladder runs that the 64k-budget figure draws. They have no
#: 16k-budget cells, so the leaderboard field does not contain them, and the
#: figure must add them to the fit. The 2B and 4B runs stay on the size-ladder figure.
SIZE_LADDER_DRAWN = frozenset({QWEN_27B_256K_MODEL})
#: The 64k-render runs that the 64k-budget figure adds to the fit, for the same
#: reason: the size-ladder runs and the 256k k-mix-to-128 run.
ARM_ONLY_RATED = SIZE_LADDER_DRAWN | {QWEN_KMIX128_256K_MODEL}
#: The regression ladder is chat-format only and its rungs land on the suites
#: one at a time, so the regression figure draws every rung that has been scored.
REGRESSION_FAMILY_SUFFIX = "-regression-direct-sft"
#: ``--only prompt-format``: one Qwen checkpoint per colour, each in both prompt
#: formats. The top panel draws chat as the main line and plain as a thin dashed
#: echo; the panel under it draws the pair's chat-minus-plain Elo, so the
#: template effect is read off a zero line instead of between two strokes.
PROMPT_FORMAT_PAIRS = ((BASE_MODEL, QWEN_CHAT_BASE_MODEL),
                       (QWEN_128K_MODEL, QWEN_CHAT_128K_MODEL),
                       (QWEN_256K_MODEL, QWEN_CHAT_256K_MODEL))
PROMPT_FORMAT_MODELS = tuple(model for pair in PROMPT_FORMAT_PAIRS for model in pair)
PLAIN_FORMAT_MODELS = frozenset(plain for plain, _ in PROMPT_FORMAT_PAIRS)
PROMPT_FORMAT_COLORS = {BASE_MODEL: "#8a8986", QWEN_CHAT_BASE_MODEL: "#8a8986",
                        QWEN_128K_MODEL: "#eb6834", QWEN_CHAT_128K_MODEL: "#eb6834",
                        QWEN_256K_MODEL: "#1aa57a", QWEN_CHAT_256K_MODEL: "#1aa57a"}
PROMPT_FORMAT_LABELS = {BASE_MODEL: "Qwen 3.5 9B Instruct, no SFT, plain",
                        QWEN_CHAT_BASE_MODEL: "Qwen 3.5 9B Instruct, no SFT, chat",
                        QWEN_128K_MODEL: "SFT on 128k tables, plain",
                        QWEN_CHAT_128K_MODEL: "SFT on 128k tables, chat",
                        QWEN_256K_MODEL: "SFT on 256k tables, plain",
                        QWEN_CHAT_256K_MODEL: "SFT on 256k tables, chat"}


def plain_format_qwen(model: str) -> bool:
    """A Qwen 3.5 run or starting point read in the plain prompt format. Every
    k figure but the prompt-format one leaves these off."""

    return model.startswith(("qwen35-", "qwen3.5-")) and "-chat-" not in model


def regression_rung(model: str) -> bool:
    label = scale_label(model.split(" @ ", 1)[0])
    return label is not None and label.family.endswith(REGRESSION_FAMILY_SUFFIX)


def drawn_models(rated: tuple[str, ...], scope: str) -> tuple[str, ...]:
    """Baselines-only members: the classification rungs stay off the regression
    figure (they were never scored on regression tables), and the regression
    rungs stay off the classification one."""

    if scope != "regression":
        return DRAWN_BASELINES
    classification_rungs = {QWEN_CHAT_256K_MODEL}
    return (*(model for model in DRAWN_BASELINES if model not in classification_rungs),
            *(model for model in rated if regression_rung(model)))

#: The one trained model the baselines-only figure carries has no entry in the
#: leaderboard's per-baseline colour map.
LINE_COLORS = {**COLORS, QWEN_128K_MODEL: "#eb6834", QWEN_256K_MODEL: "#1b1b3a",
               QWEN_CHAT_256K_MODEL: "#1aa57a", "tabpfnv3": "#6a3d9a",
               QWEN_512K_MODEL: "#d81b60", QWEN_27B_256K_MODEL: "#0047ab", QWEN_256K_2EPOCH_MODEL: "#7b5cd6", QWEN_512K_2EPOCH_MODEL: "#b8860b"}
#: Every line is solid. A trained run reads apart from the baselines by its
#: filled markers and heavier stroke; a masked-arm player is the one dashed
#: line, since it is the same model as its solid plain-arm twin.


#: Every figure but the prompt-format one draws the three strongest tabular
#: baselines and the three strongest LLMs at k=32, plus the frontier model
#: (Gemini) always. The fit still covers every rated model, so the cut changes
#: which lines are drawn, never an Elo.
SELECTION_SHOT = 32
TOP_LINES = 3
#: The kept tabular baselines take three distinct hues by k=32 rank, since the
#: TabPFN versions share one purple family in COLORS. The kept LLMs share one
#: colour and differ by line pattern. The best finetuned LLM is the one solid,
#: wide line; the other LLMs take the patterns in order of k=32 rank.
TOP_BASELINE_COLOURS = ("#2f6fd6", "#7f3c8d", "#8c6d1f")
#: The hue of a baseline that --add-baseline draws next to the three kept ones.
ADDED_BASELINE_COLOURS = ("#c2417a", "#4a4a4a")
FRONTIER_COLOUR = "#E07B39"
TOP_LLM_COLOUR = "#1aa57a"
OTHER_LLM_PATTERNS = ((0, (6, 3)), (0, (1.5, 2.2)), (0, (6, 2, 1.5, 2)))
OTHER_LLM_MARKERS = ("s", "^", "D")


def tabular_baseline(model: str) -> bool:
    """Jev counts as a tabular baseline here: it is a tabular model, not an LLM."""

    return base_model(model) in ("majority", *GBDTS, *FOUNDATIONS, FULL_DATASET_MODEL, JEV_NATIVE_MODEL)


def frontier_model(model: str) -> bool:
    """The frontier API LLM, drawn on every figure in its own category."""

    return base_model(model) in API_MODELS and not tabular_baseline(model)


def finetuned_llm(model: str) -> bool:
    base = base_model(model)
    return not (tabular_baseline(model) or frontier_model(model)
                or base in UNTRAINED_MODELS or "untrained" in base or base.endswith("-initialization"))


def top_lines(wide: pd.DataFrame) -> tuple[list[str], list[str], list[str], str | None]:
    """The drawn lines: the three strongest tabular baselines, the frontier
    model(s), the three strongest other LLMs, and the best finetuned LLM, which
    is always one of those three. Each list goes from the strongest at k=32. A
    model with no k=32 point takes its Elo at the nearest smaller k it has (else
    at its smallest k) in place of the k=32 value, so one missing cell does not
    drop a strong model."""

    def score(model: str) -> float | None:
        row = wide.loc[model].dropna()
        below = row[row.index <= SELECTION_SHOT]
        return below.iloc[-1] if not below.empty else (row.iloc[0] if not row.empty else None)

    order = strongest_first({model: score(model) for model in wide.index})
    baselines = [model for model in order if tabular_baseline(model)][:TOP_LINES]
    frontier = [model for model in order if frontier_model(model)]
    llms = [model for model in order if not tabular_baseline(model) and not frontier_model(model)]
    best_finetuned = next((model for model in llms if finetuned_llm(model)), None)
    kept = llms[:TOP_LINES]
    if best_finetuned is not None and best_finetuned not in kept:
        kept = [*kept[:TOP_LINES - 1], best_finetuned]
    return baselines, frontier, kept, best_finetuned


#: One shade per regression rung, light to dark with size, so the ladder's
#: lines stay tellable apart where the group colour would merge them.
REGRESSION_RUNG_COLORS = {"16000": "#9ecae1", "32000": "#4292c6", "64000": "#1a5fa8",
                          "128000": "#08306b", "256000": "#1aa57a"}


#: Suffix an evaluation-condition arm's rows carry on the model name once they
#: are folded into the main suite's fit (see fold_arm).
ARM_SEPARATOR = " @ "
#: The title of the pooled fit over the three suites.
AGGREGATE_TITLE = "BeyondArena + STRABLE + MulTaBench"


def fold_arm(frame: pd.DataFrame, benchmark: str, arm: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Enter an evaluation-condition arm (``<benchmark>-<arm>``, the same tables
    re-rendered) into the main suite's fit as extra players named
    ``<model> @ <arm>``. The arm has no opponents of its own, so this is the
    only way it gets an Elo: it plays the baselines that saw the full tables.
    Returns the frame and the arm players it added."""

    arm_rows = frame["benchmark"].eq(f"{benchmark}-{arm}")
    folded = frame.copy()
    folded.loc[arm_rows, "model"] = folded.loc[arm_rows, "model"].astype(str) + ARM_SEPARATOR + arm
    folded.loc[arm_rows, "benchmark"] = benchmark
    return folded, tuple(sorted(set(folded.loc[arm_rows, "model"])))


def rate_arm_players(rated: tuple[str, ...], arm_players: tuple[str, ...]) -> tuple[str, ...]:
    """The rated models plus the arm players whose plain-arm model is rated.

    A model in ``ARM_ONLY_RATED`` is rated through its arm alone. An arm player
    is rated whenever its plain-arm model is, and both are drawn.
    """

    rated = (*rated, *(base_model(m) for m in arm_players if base_model(m) in ARM_ONLY_RATED))
    return tuple(dict.fromkeys((*rated, *(m for m in arm_players if base_model(m) in rated),
                                *(base_model(m) for m in arm_players if base_model(m) in rated))))


def restore_full_support(frame: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Put the baselines' full-support rows back under ``benchmark``.

    The reported fit rates each baseline on the support rows the 16k prompt kept
    (``load_episode_baselines`` files the full-support rows of those cells under
    ``<benchmark>-full-support``). A 64k-budget LLM point sees nearly every
    support row, so its opponents are the baselines fitted on all of them."""

    from tabgym.leaderboard.explorer_data import FULL_SUPPORT_LABEL_SUFFIX

    frame = restore_wide_full_k(frame, benchmark)
    full = frame["benchmark"].eq(f"{benchmark}{FULL_SUPPORT_LABEL_SUFFIX}")
    if not full.any():
        return frame
    cells = set(zip(frame.loc[full, "model"], frame.loc[full, "shot"]))
    replaced = frame["benchmark"].eq(benchmark) & pd.Series(
        [cell in cells for cell in zip(frame["model"], frame["shot"])], index=frame.index)
    restored = frame[~replaced].copy()
    restored.loc[restored["benchmark"].eq(f"{benchmark}{FULL_SUPPORT_LABEL_SUFFIX}"), "benchmark"] = benchmark
    return restored


def restore_wide_full_k(frame: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Put the rows of a too-wide table back at the shots where the 64k render
    gives it the full k (``wide_tables``): the fitted baselines under
    ``benchmark``, the 64k LLM cells under ``<benchmark>-budget64k``.

    Only the 64k fits call this. For the pooled label, the rows of each suite
    get the suite prefix and keep their suite's protocol metric, and a
    (model, shot) cell joins only where the pooled label already has it, as in
    ``pool_suites``."""

    from tabgym.leaderboard.wide_tables import FULL_K_ARM, WIDE_FULL_K_SUFFIX

    targets = {WIDE_FULL_K_SUFFIX: "", f"{FULL_K_ARM}{WIDE_FULL_K_SUFFIX}": FULL_K_ARM}
    if not is_aggregate(benchmark):
        frame = frame.copy()
        for stash, arm in targets.items():
            frame.loc[frame["benchmark"].eq(f"{benchmark}{stash}"), "benchmark"] = f"{benchmark}{arm}"
        return frame
    parts = [frame]
    for stash, arm in targets.items():
        label = f"{benchmark}{arm}"
        cells = set(zip(frame.loc[frame["benchmark"].eq(label), "model"],
                        frame.loc[frame["benchmark"].eq(label), "shot"]))
        for suite in AGGREGATE_SUITES:
            rows = frame[frame["benchmark"].eq(f"{suite}{stash}")]
            rows = rows[rows["metric"].eq(rows["class_kind"].map(BENCHMARK_PROTOCOLS[suite]))]
            rows = rows[[cell in cells for cell in zip(rows["model"], rows["shot"])]]
            if rows.empty:
                continue
            group = rows["dataset_group"].where(rows["dataset_group"].notna(), rows["dataset"]).astype(str)
            parts.append(rows.assign(benchmark=label, suite=suite,
                                     dataset=f"{suite}/" + rows["dataset"].astype(str),
                                     dataset_group=f"{suite}/" + group))
    return pd.concat(parts, ignore_index=True)


def realized_support_caption(frame: pd.DataFrame, benchmark: str) -> str:
    """How the reported fit's baselines were scored, and the cells still on full support."""

    from tabgym.leaderboard.explorer_data import FULL_SUPPORT_LABEL_SUFFIX, REPORTED_BASELINE_SUPPORT

    if REPORTED_BASELINE_SUPPORT == "full":
        return " Baselines are fitted on all k support rows."
    full = frame[frame["benchmark"].eq(f"{benchmark}{FULL_SUPPORT_LABEL_SUFFIX}")]
    if full.empty:
        return ""
    baselines = set(full["model"])
    realized = set(zip(full["model"], full["shot"]))
    plain = frame[frame["benchmark"].eq(benchmark) & frame["model"].isin(baselines)]
    kept = sorted({(m, int(k)) for m, k in zip(plain["model"], plain["shot"]) if (m, k) not in realized},
                  key=lambda cell: (cell[1], cell[0]))
    note = (" Baselines are refit on the support rows the 16,384-token prompt kept, the same rows"
            " the LLM saw.")
    if kept:
        note += (" Still on full support, no refit yet: "
                 + ", ".join(f"{display_name(m)} k={k}" for m, k in kept) + ".")
    return note


def refused_tables_caption(frame: pd.DataFrame, benchmark: str, drawn: tuple[str, ...]) -> str:
    """The tables a drawn baseline is rated without, because it refused to fit
    them (TabFM errors on a few at every k); its games there are simply absent."""

    rows = frame[frame["benchmark"].eq(benchmark)]
    notes = []
    for model in drawn:
        own = rows[rows["model"].eq(model)]
        if own.empty:
            continue
        missing = set()
        for shot, scored in own.groupby("shot")["dataset"]:
            played = set(rows.loc[rows["shot"].eq(shot), "dataset"])
            missing |= played - set(scored)
        if missing:
            notes.append(f" {display_name(model)} is rated without {len(missing)} table(s) it refused to fit: "
                         + ", ".join(sorted(missing)) + ".")
    return "".join(notes)


def realized_support_note(results: Path, benchmark: str) -> str:
    """Mean support rows the 16,384-token render keeps at k=16 and 32, the points
    a continuing arm's line takes from the main render, on the reported datasets."""

    from tabgym.leaderboard.wide_tables import too_wide_datasets

    path = results / "realized_support_by_dataset.csv"
    if not path.exists():
        return ""
    table = pd.read_csv(path)
    table = table[table["suite"].eq(benchmark) & ~table["dataset"].isin(too_wide_datasets(benchmark))]
    means = []
    for shot in (16, 32):
        rows = table[table["requested_k"].eq(shot)]
        if not rows.empty:
            mean = (rows["mean_support"] * rows["episodes"]).sum() / rows["episodes"].sum()
            means.append(f"{mean:.1f} of {shot}")
    return f" At 16,384 tokens an episode keeps {' and '.join(means)} support rows on average." if means else ""


def base_model(model: str) -> str:
    return model.split(ARM_SEPARATOR, 1)[0]


def arm_of(model: str) -> str | None:
    return model.split(ARM_SEPARATOR, 1)[1] if ARM_SEPARATOR in model else None


ARM_NAMES = {"no-numbers": "numbers masked", "no-text": "text masked", "budget64k": "64k-token prompt",
             "schema-card": "schema card", "schema-card-shuffled": "shuffled schema card"}
#: Arms scored only at the large k where the main render truncates; there they
#: stand for the model, so its line is the main render below them and the arm at them.
ARM_CONTINUES = frozenset({"budget64k"})
#: What an arm's points are, for the caption.
ARM_CAPTIONS = {"budget64k": "The LLM points listed at the end are the same episodes rendered with a 65,536-token "
                             "prompt budget instead of 16,384; the other LLM points use the 16,384-token "
                             "render, which drops support rows at large k. Baselines see every support "
                             "row at every k. The SFT runs are plain-format schedule-end checkpoints; "
                             "the pre-SFT model is read in the chat format. A dataset too wide for a "
                             "4-shot 16,384-token prompt enters only at the k where the 65,536-token "
                             "prompt keeps all k support rows."}

#: Arm captions of one board, where the arm points mean something else there.
#: On the image board every LLM point is a 64k render: no 16k image render exists.
BENCHMARK_ARM_CAPTIONS = {
    ("multabench-image", "budget64k"): (
        "Every LLM point is the image render with a 65,536-token prompt budget; each image is "
        "in the prompt as pixels. The baselines read each image as DINOv3 ViT-S/16 features "
        "reduced to 30 PCA components, and see every support row at every k. Both LLMs read the "
        "prompt in the plain format: the pre-SFT Qwen 3.5 9B and the plain-format 256k-table "
        "schedule-end SFT checkpoint."),
}


def arm_caption(arm: str | None, benchmark: str) -> str:
    """The caption text of an arm on one board, or an empty string."""

    if (benchmark, arm) in BENCHMARK_ARM_CAPTIONS:
        return BENCHMARK_ARM_CAPTIONS[(benchmark, arm)]
    return ARM_CAPTIONS.get(arm, "")


def benchmark_title(benchmark: str) -> str:
    """A title for a suite or for one of its evaluation-condition arms.

    An arm is scored on its suite's protocol, so `protocol_family` names the
    suite and the remainder names the condition. Titling it from the table alone
    would need a new entry per arm, and an arm with none would read as its
    suite's headline figure."""

    family = AGGREGATE if is_aggregate(benchmark) else protocol_family(benchmark)
    title = AGGREGATE_TITLE if family == AGGREGATE else ELO_BENCHMARK_TITLES[family]
    if benchmark == family:
        return title
    arm = benchmark[len(family) + 1:]
    return f"{title} ({ARM_NAMES.get(arm, arm.replace('-', ' '))})"


def line_label(model: str) -> str:
    arm = arm_of(model)
    name = short_name(base_model(model))
    return f"{name}, {ARM_NAMES.get(arm, arm)}" if arm else name


def paper_label(model: str) -> str:
    """The legend name at print size: the model and its training corpus, and
    nothing that the caption already says (the probability source of an API
    model, the arm). The two TabPFN v3.5 lines differ by what they fit."""

    name = line_label(model)
    name = re.sub(r"Qwen 3\.5 (\d+(?:\.\d+)?B) Instruct, SFT on (\d+k) tables", r"Qwen3.5-\1, \2 tables", name)
    name = name.replace(" (elicited probabilities)", "").replace(" (native choice probabilities)", "")
    if name == "TabPFN v3.5, full dataset":
        return "TabPFN v3.5, full train split"
    if name == "TabPFN v3.5":
        return "TabPFN v3.5, k rows"
    return name


def colour_of(model: str) -> str:
    # An arm takes its base model's colour: the pair is one model read under two
    # renders, and a second hue would read as a second model. The arm is told
    # apart by its dashed stroke and open markers instead.
    model = base_model(model)
    if regression_rung(model):
        return REGRESSION_RUNG_COLORS.get(scale_label(model).size, "#2a78d6")
    return LINE_COLORS.get(model) or group_of(model)[1]


def draw_prompt_format_gap(ax, wide: pd.DataFrame) -> None:
    """Chat minus plain Elo per pair and k, above zero where the chat template
    helps. Both formats come from one fit per k, so the difference is on the
    same scale as the panel above it. A pair takes its chat line's colour, so
    the figure's one legend names both panels' lines."""

    ax.axhline(0, color="#6f6e6a", linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
    gaps = {chat: (wide.loc[chat] - wide.loc[plain]).dropna() for plain, chat in PROMPT_FORMAT_PAIRS
            if chat in wide.index and plain in wide.index}
    gaps = {chat: gap for chat, gap in gaps.items() if not gap.empty}
    extent = max((float(gap.abs().max()) for gap in gaps.values()), default=0.0)
    for chat, gap in gaps.items():
        trained = chat != QWEN_CHAT_BASE_MODEL
        ax.plot(gap.index, gap.to_numpy(), color=PROMPT_FORMAT_COLORS[chat], marker=marker("o"),
                markersize=7 if trained else 5.5, linewidth=2.6 if trained else 1.8,
                zorder=4 if trained else 3)
        for shot, value in gap.items():
            # A value label sits on the outer side of its point, away from the
            # other pairs' points at the same k, so labels of close gaps do not overlap.
            others = [other[shot] for key, other in gaps.items() if key != chat and shot in other.index]
            above = all(value >= other for other in others) if others else value >= 0
            ax.annotate(f"{value:+.0f}", (shot, value), xytext=(0, 7 if above else -7),
                        textcoords="offset points", ha="center", va="bottom" if above else "top",
                        fontsize=7.5, color=PROMPT_FORMAT_COLORS[chat])
    limit = max(40.0, extent * 1.35)
    ax.set_ylim(-limit, limit)
    ax.set_ylabel("Chat \u2212 plain Elo", fontsize=9.5, color="black")
    ax.text(1.008, 0.5 * limit, "chat\nbetter", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8.5, color="black", linespacing=1.1)
    ax.text(1.008, -0.5 * limit, "plain\nbetter", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8.5, color="black", linespacing=1.1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None,
                        help="default results/figures/<benchmark>/elo-vs-k/elo-vs-k-<benchmark>-<scope>.png")
    parser.add_argument("--benchmark", default="beyondarena",
                        help="a suite in %s, or one of its evaluation-condition arms "
                             "(e.g. multabench-no-numbers), which is rated inside that arm: "
                             "its own baselines are the anchor, so a rating there is a "
                             "comparison among models that all lost the same information; "
                             "aggregate (or aggregate-<arm>) is one fit over the tables of all three suites"
                             % (tuple(BENCHMARK_PROTOCOLS),))
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--scope", choices=("classification", "regression"), default="classification",
                        help="which task type's tables are rated")
    parser.add_argument("--only", choices=("all", "baselines", "prompt-format"), default="baselines",
                        help="baselines: non-LLM baselines, the chat-format untrained Qwen and, for "
                             "classification, the chat-format 256k instruct Qwen; for regression, every "
                             "scored rung of the chat-format regression ladder. all: every rated model "
                             "except plain-format Qwen. prompt-format: the untrained, 128k and 256k Qwen "
                             "in both prompt formats")
    parser.add_argument("--bootstrap", type=int, default=PLOT_BOOTSTRAP_REPLICATES,
                        help="replicates for the 95%% interval bars; 0 explicitly disables intervals")
    parser.add_argument("--with-arm", default=None,
                        help="fold the evaluation-condition arm <benchmark>-<arm> (e.g. no-numbers) into "
                             "the fit and draw its model(s) next to their plain-arm line")
    parser.add_argument("--plain-sft", action="store_true",
                        help="draw the plain-format 256k run in place of the chat-format one")
    parser.add_argument("--metric", default=None,
                        help="rate every table on this one metric (e.g. macro_f1) instead of "
                             "the benchmark's protocol metric for its problem kind")
    parser.add_argument("--hide-rung", action="append", default=[], metavar="TABLES",
                        help="remove the scale-ladder run(s) trained on this many tables (e.g. 64000) from "
                             "the drawn LLM lines; the slot stays empty and the fit is unchanged")
    parser.add_argument("--add-baseline", action="append", default=[], metavar="MODEL",
                        help="draw this rated tabular baseline (e.g. xgb) next to the three kept ones")
    parser.add_argument("--datasets", choices=("all", "text", "no-text"), default="all",
                        help="fit on the BeyondArena datasets that upstream flags has_text (text) or "
                             "does not (no-text), a separate fit from the full one; on the aggregate, "
                             "every STRABLE and MulTaBench dataset counts as text")
    args = parser.parse_args()
    if args.datasets != "all" and not args.benchmark.startswith(("beyondarena", "aggregate")):
        parser.error("--datasets applies to BeyondArena and the aggregate only")
    suffix = f"-{args.metric.replace('_', '-')}" if args.metric else ""
    if args.with_arm:
        suffix += f"-{args.with_arm}"
    if args.plain_sft:
        suffix += "-plain-sft"
    if args.datasets != "all":
        suffix += f"-{args.datasets}"
    # The every-model figure needs its own file. Without the suffix it
    # shared the baselines figure's path, and since refresh_figures.sh draws
    # it last, every refresh replaced the curated figure with the crowded
    # one. A masked arm is the exception: its only figure is every player,
    # and it keeps the name its readers already use.
    masked_arm = args.benchmark.endswith(("-no-numbers", "-no-text"))
    if args.only == "all" and not masked_arm:
        suffix += "-all"
    elif args.only == "prompt-format":
        suffix += "-prompt-format"
    args.output = output_path(args.output, f"elo-vs-k-{args.benchmark}-{args.scope}{suffix}.png", args.results)
    title = benchmark_title(args.benchmark)
    protocol = protocol_description(args.benchmark)

    frame = load_results(args.results)
    if args.datasets != "all":
        group = frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"])
        frame = frame[is_text_table(group) == (args.datasets == "text")]
    if is_aggregate(args.benchmark):
        if args.metric:
            parser.error("the aggregate pools protocol metrics only; drop --metric")
        frame = pool_suites(frame)
    if args.with_arm in ARM_CONTINUES:
        frame = restore_full_support(frame, args.benchmark)
    # A table the arm leaves with no feature at all is dropped: most baselines
    # refuse an all-missing frame there while the LLM still plays on the column
    # names and the label distribution, so the table would rate the models
    # against each other on different information.
    dropped: tuple[str, ...] = ()
    frame, dropped = drop_fully_masked(frame, args.benchmark)
    if args.with_arm:
        frame, arm_dropped = drop_fully_masked(frame, f"{args.benchmark}-{args.with_arm}")
        dropped = tuple(sorted({*dropped, *arm_dropped}))
    if dropped:
        print(f"dropped {len(dropped)} fully masked dataset(s): {', '.join(dropped)}")
    arm_players: tuple[str, ...] = ()
    if args.with_arm:
        frame, arm_players = fold_arm(frame, args.benchmark, args.with_arm)
        if not arm_players:
            print(f"no {args.benchmark}-{args.with_arm} results under {args.results}")
            return 0
    rated = rated_models(frame)
    # The full-dataset reference is rated on the k figures only; the leaderboards
    # compare few-shot methods, which it is not.
    if FULL_DATASET_MODEL in set(frame["model"].astype(str)):
        rated = (*rated, FULL_DATASET_MODEL)
    rated = rate_arm_players(rated, arm_players)
    if args.only == "prompt-format":
        drawn = drawable(PROMPT_FORMAT_MODELS)
    else:
        drawn = drawable(drawn_models(rated, args.scope) if args.only == "baselines" else rated)
        drawn = tuple(model for model in drawn
                      if not plain_format_qwen(model) and model not in HIDDEN_BASELINES)
        if args.plain_sft:
            drawn = tuple(QWEN_256K_MODEL if model == QWEN_CHAT_256K_MODEL else model for model in drawn)
        # Every rated tabular baseline competes for the three baseline lines.
        drawn = tuple(dict.fromkeys((*drawn, *drawable(tuple(m for m in rated if tabular_baseline(m))))))
    if arm_players:
        # The arm figure's subject is one model read twice, so the other trained
        # rungs come off: a second SFT line invites a comparison the arm does
        # not support, since only this model was scored under both renders.
        others = {QWEN_CHAT_128K_MODEL, QWEN_CHAT_256K_MODEL} - {base_model(m) for m in arm_players}
        drawn = tuple(model for model in drawn if model not in others)
    drawn = tuple(dict.fromkeys((*drawn, *(base_model(m) for m in arm_players), *arm_players)))
    table = elo_table(frame, shots=LEADERBOARD_SHOTS, anchor_models=ELO_ANCHOR_MODELS,
                      benchmark=args.benchmark, scope=args.scope, models=rated, pooled=False,
                      bootstrap=args.bootstrap, metric=args.metric)
    if table.empty:
        print(f"no {title} {args.scope} results under {args.results}")
        return 0
    # Read the anchor off the fit, before the table is cut to the drawn lines:
    # a model can anchor the scale without being drawn (TabPFN v2.5 does), and
    # the caption must name the anchor the numbers were fitted against.
    anchor_names = effective_anchors(table)
    table = table[table["model"].isin(drawn)]
    wide = table.pivot(index="model", columns="shot", values="elo").reindex(columns=list(LEADERBOARD_SHOTS))
    bounds = {
        bound: table.pivot(index="model", columns="shot", values=bound).reindex(columns=list(LEADERBOARD_SHOTS))
        for bound in ("elo_lo", "elo_hi")
    } if args.bootstrap else None
    continued: dict[str, list[int]] = {}
    if args.with_arm in ARM_CONTINUES:
        # A continuing arm is the model's reading at the k where it was scored: its
        # points replace the model's there, and the model keeps one solid line.
        for player in arm_players:
            model = base_model(player)
            if player not in wide.index:
                continue
            if model not in wide.index:
                # A model scored under the arm alone (the 512k and 2-epoch rungs
                # have no 16k cells) is its arm line, under its own name.
                wide.loc[model] = wide.loc[player]
                if bounds is not None:
                    for bound in bounds.values():
                        bound.loc[model] = bound.loc[player]
            own = wide.loc[player].dropna().index
            continued[model] = [int(shot) for shot in own]
            wide.loc[model, own] = wide.loc[player, own]
            if bounds is not None:
                for bound in bounds.values():
                    bound.loc[model, own] = bound.loc[player, own]
        wide = wide.drop(index=[p for p in arm_players if p in wide.index])
    selected_baselines: list[str] = []
    selected_frontier: list[str] = []
    selected_llms: list[str] = []
    best_finetuned: str | None = None
    if args.only != "prompt-format":
        selected_baselines, selected_frontier, selected_llms, best_finetuned = top_lines(wide)
        if args.hide_rung:
            selected_llms = [model for model in selected_llms
                             if (label := scale_label(base_model(model))) is None or label.size not in args.hide_rung]
            if best_finetuned not in selected_llms:
                best_finetuned = next((model for model in selected_llms if finetuned_llm(model)), None)
        added_baselines = [model for model in args.add_baseline
                           if model in wide.index and model not in selected_baselines]
        selected_baselines = [*selected_baselines, *added_baselines]
        wide = wide.loc[[*selected_baselines, *selected_frontier, *selected_llms]]
    other_llms = [model for model in selected_llms if model != best_finetuned]
    # The legend lists the models from the strongest to the weakest at k=4. A
    # model with no k=4 point follows, in order of its Elo at its smallest k.
    first_shot = LEADERBOARD_SHOTS[0]
    wide = wide.loc[strongest_first(
        {model: wide.loc[model, first_shot] for model in wide.index},
        fallback={model: wide.loc[model].bfill().iloc[0] for model in wide.index},
    )]

    prompt_format = args.only == "prompt-format"
    # The gap panel adds its height to the figure, so the Elo panel keeps its size.
    gap_height = 2.3 if prompt_format else 0.0
    if prompt_format:
        fig, (ax, gap_ax) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.2 + gap_height), facecolor=SURFACE,
                                         gridspec_kw={"height_ratios": (4.7, gap_height), "hspace": 0.12})
        axes = (ax, gap_ax)
    else:
        # The headline figure goes into one column of the manuscript, so it is
        # drawn at that width with print fonts.
        paper_fonts()
        fig, ax = plt.subplots(figsize=column_size(3.55), facecolor=SURFACE)
        axes = (ax,)
    for panel in axes:
        panel.set_facecolor(SURFACE)
    # The anchor line: 1000 is the tabular baselines' mean, so above it a model
    # beats the average baseline and below it loses to it.
    ax.axhline(1000, color="#6f6e6a", linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
    ax.text(1.008, 1000, "baseline\nmean", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8.5 if prompt_format else 6.5, color="black", linespacing=1.1)
    for index, (model, row) in enumerate(wide.iterrows()):
        values = row.dropna()
        if values.empty:
            continue
        model = str(model)
        colour = PROMPT_FORMAT_COLORS[model] if prompt_format else colour_of(model)
        trained = (base_model(model) in (QWEN_256K_MODEL, QWEN_CHAT_256K_MODEL)
                   or regression_rung(base_model(model)) or base_model(model) in {base_model(m) for m in arm_players}
                   or (args.only == "prompt-format" and model not in (BASE_MODEL, QWEN_CHAT_BASE_MODEL)))
        if bounds is not None and not prompt_format and (model in selected_llms or model in selected_frontier):
            # The LLM and frontier lines carry their interval as a band; the
            # baselines' intervals are in the dot plot and the leaderboard table.
            low = bounds["elo_lo"].loc[model, values.index]
            high = bounds["elo_hi"].loc[model, values.index]
            has_interval = low.notna() & high.notna()
            if has_interval.any():
                band = TOP_LLM_COLOUR if model in selected_llms else FRONTIER_COLOUR
                ax.fill_between(values.index[has_interval], low[has_interval], high[has_interval],
                                color=band, alpha=0.07 if model != best_finetuned else 0.12, linewidth=0, zorder=1)
        elif bounds is not None and SHOW_INTERVALS:
            low = bounds["elo_lo"].loc[model, values.index]
            high = bounds["elo_hi"].loc[model, values.index]
            has_interval = low.notna() & high.notna()
            if has_interval.any():
                ax.errorbar(values.index[has_interval], values[has_interval],
                            yerr=[(values[has_interval] - low[has_interval]).clip(lower=0).to_numpy(),
                                  (high[has_interval] - values[has_interval]).clip(lower=0).to_numpy()],
                            fmt="none", ecolor=colour, elinewidth=1.4, capsize=3.5,
                            alpha=0.85, zorder=2)
        arm = arm_of(model)
        dashed = (trained and arm) or (args.only == "prompt-format" and model in PLAIN_FORMAT_MODELS)
        label = PROMPT_FORMAT_LABELS[model] if prompt_format else paper_label(model)
        if args.with_arm in ARM_CONTINUES:
            # After SFT the two prompt formats rate within noise of each other, so
            # the trained run's format is named in the caption, not in the legend.
            label = label.replace(" (plain format)", "")
        if prompt_format and model in PLAIN_FORMAT_MODELS:
            # The plain twin is context for the chat line; its difference is the
            # gap panel's subject, so it takes a thin, faded stroke here.
            ax.plot(values.index, values.to_numpy(), color=colour, linestyle=(0, (4, 3)),
                    marker=marker("o"), markersize=4.5, markerfacecolor=colour, markeredgewidth=0,
                    linewidth=1.3, alpha=0.6, label=label, zorder=2)
            continue
        if not prompt_format:
            if model == best_finetuned:
                colour, pattern, shape, width, size, depth = TOP_LLM_COLOUR, "-", "o", 2.4, 4.5, 6
            elif model in other_llms:
                rank = other_llms.index(model)
                colour, pattern, shape, width, size, depth = (TOP_LLM_COLOUR, OTHER_LLM_PATTERNS[rank],
                                                              OTHER_LLM_MARKERS[rank], 1.4, 3.5, 5)
            elif model in selected_frontier:
                colour, pattern, shape, width, size, depth = FRONTIER_COLOUR, "-", "o", 1.4, 3.5, 4
            else:
                colour = (*TOP_BASELINE_COLOURS, *ADDED_BASELINE_COLOURS)[selected_baselines.index(model)]
                pattern, shape, width, size, depth = "-", "o", 1.0, 3, 3
            ax.plot(values.index, values.to_numpy(), color=colour, linestyle=pattern, marker=marker(shape),
                    markersize=size, markerfacecolor=colour, markeredgecolor=colour, markeredgewidth=0.8,
                    linewidth=width, label=label, zorder=depth)
            continue
        ax.plot(values.index, values.to_numpy(), color=colour,
                linestyle="--" if dashed else "-",
                marker=marker("o"), markersize=8.5 if trained else 6,
                markerfacecolor=SURFACE if SHOW_MARKERS and (arm or not trained) else colour,
                markeredgecolor=colour, markeredgewidth=1.8,
                linewidth=3.4 if trained else 1.8, label=label, zorder=4 if trained else 3)

    # Tint the region below the anchor, drawn after the lines so it spans the
    # data's range without widening it.
    if prompt_format:
        low, high = ax.get_ylim()
        ax.axhspan(low, 1000, color="#6f6e6a", alpha=0.05, linewidth=0, zorder=0)
        ax.set_ylim(low, high)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(LEADERBOARD_SHOTS))
    ax.set_xticklabels([str(shot) for shot in LEADERBOARD_SHOTS])
    ax.set_xlim(LEADERBOARD_SHOTS[0] * 0.88, LEADERBOARD_SHOTS[-1] * 1.14)
    ax.minorticks_off()
    ax.set_ylabel("Elo rating", fontsize=9.5 if prompt_format else None, color="black")
    if prompt_format:
        draw_prompt_format_gap(gap_ax, wide)
    axes[-1].set_xlabel("Support size k", fontsize=9.5 if prompt_format else None, color="black")
    for panel in axes:
        panel.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            panel.spines[side].set_color("#c9c8c4")
        panel.tick_params(colors=MUTED, labelcolor="black", labelsize=8.5 if prompt_format else None)
    if prompt_format:
        ax.tick_params(axis="x", length=0)

    handles, labels = ax.get_legend_handles_labels()
    if prompt_format:
        # Three columns fit the figure's width only while the labels are short; the
        # trained runs' long names take two columns at a smaller size. The header is
        # laid out in inches from the top, and the figure grows with the legend's
        # rows so a crowded legend lengthens the figure instead of flattening the axes.
        longest = max(map(len, labels), default=0)
        ncol, legend_size, row_height = ((3, 9, 0.17) if longest <= 60 else
                                         (2, 8, 0.15) if longest <= 75 else (2, 7.5, 0.14))
        rows = -(-len(labels) // ncol)
        axes_top = max(0.8, 0.26 + rows * row_height)
        height = 6.2 + gap_height + axes_top - 1.49
        fig.set_size_inches(11, height)
    else:
        # Print layout: two legend columns above the axes, no title (the
        # caption names the figure), and the figure grows with the legend's rows.
        ncol, legend_size, row_height = 2, 6.0, 0.11
        rows = -(-len(labels) // ncol)
        axes_top = 0.08 + rows * row_height
        height = column_size()[1] + 0.55 + axes_top
        fig.set_size_inches(column_size()[0], height)

    def from_top(inches: float) -> float:
        return 1 - inches / height

    # The lines go in rank order, so the plot order is the legend order.
    # column_major sets the entries so that each row reads from left to right.
    handles, labels = column_major(handles, ncol), column_major(labels, ncol)
    # A longer handle shows each LLM's line pattern in full.
    if prompt_format:
        fig.legend(handles, labels, loc="upper left", ncol=ncol, frameon=False, fontsize=legend_size,
                   bbox_to_anchor=(0.005, from_top(0.36)), handlelength=3.4)
        headline = f"{title}, {args.scope}, chat vs. plain prompt"
        fig.suptitle(headline, x=0.01, ha="left", fontsize=13, color=INK, y=from_top(0.03))
    else:
        fig.legend(handles, labels, loc="upper left", ncol=ncol, frameon=False, fontsize=legend_size,
                   bbox_to_anchor=(0.0, from_top(0.02)), handlelength=2.4, columnspacing=0.8,
                   handletextpad=0.5, borderaxespad=0.0)
    anchors = ", ".join(display_name(m) for m in anchor_names)
    played_on = ("one metric for every table" if args.metric else "each table's protocol metric")
    metric_phrase = args.metric or metric_phrase_for(protocol, args.scope)
    caption = (f"Bradley-Terry over per-table games on {played_on} ({metric_phrase}); "
               "each dataset's splits or folds share one unit of weight. "
               f"Anchor = mean of {anchors} = 1000. "
               "One fit per k over every model in results, so a line carries the same Elo as in the "
               "other figures; a model missing a k has no point there."
               + (POOLED_CAPTION if is_aggregate(args.benchmark) else "")
               + (f" Datasets: only the BeyondArena datasets that upstream flags has_text "
                  f"({', '.join(sorted(beyondarena_text_datasets()))}; tabgym/data/text_tables.py)"
                  + (", and every STRABLE and MulTaBench dataset" if is_aggregate(args.benchmark) else "")
                  + "; a separate fit from the full-suite figure."
                  if args.datasets == "text" else
                  f" Datasets: every BeyondArena dataset except the {len(beyondarena_text_datasets())} that upstream "
                  "flags has_text (tabgym/data/text_tables.py); a separate fit from the full-suite figure."
                  if args.datasets == "no-text" else "")
               + (f" Drawn: the {TOP_LINES} tabular baselines and the {TOP_LINES} LLMs with the "
                  f"highest Elo at k={SELECTION_SHOT} (a model without a k={SELECTION_SHOT} point takes its Elo "
                  "at the nearest smaller k), and the frontier model always; Jev counts as a tabular baseline. "
                  "The fit and the anchor cover every rated model. The LLMs share one colour and differ by line "
                  "pattern; the best finetuned LLM is the wide solid line."
                  if not prompt_format else "")
               + "".join(f" Also drawn: {display_name(m)}." for m in args.add_baseline if m in wide.index)
               + "".join(f" Not drawn: the run trained on {size} tables." for size in args.hide_rung)
               + (f" Bands on the LLM and frontier lines: 95% interval over {args.bootstrap} resamples of "
                  "the datasets (a dataset's splits move together)." if args.bootstrap and not prompt_format else "")
               + (f" Bars: 95% interval over {args.bootstrap} resamples of the datasets."
                  if args.bootstrap and SHOW_INTERVALS and prompt_format else "")
               + (" Dropped, every feature cell masked so most baselines cannot fit at all: "
                  + ", ".join(d.removeprefix("mt-") for d in dropped) + "." if dropped else "")
               + (f" {arm_caption(args.with_arm, args.benchmark)}" if arm_caption(args.with_arm, args.benchmark)
                  else "")
               + (realized_support_caption(frame, args.benchmark) if args.with_arm not in ARM_CONTINUES else "")
               + (" TabPFN v3.5, full dataset: fitted on each task's whole train split (a fixed-seed "
                  "sample of at most 10,000 rows) and scored on the same query rows as every other "
                  "line; it is rated but does not anchor the scale." if FULL_DATASET_MODEL in wide.index else "")
               + "".join(f" {line_label(model)}: 64k-token points at k={', '.join(map(str, shots))}."
                         for model, shots in continued.items())
               + refused_tables_caption(frame, args.benchmark, tuple(selected_baselines) if not prompt_format
                                        else tuple(m for m in drawn if m in DRAWN_BASELINES))
               + (realized_support_note(args.results, args.benchmark) if args.with_arm in ARM_CONTINUES else ""))
    if prompt_format:
        # tight_layout does not honour the rect's top with two stacked panels, and
        # would push the Elo panel into the legend; its margins are set by hand.
        fig.subplots_adjust(left=0.075, right=0.925, bottom=0.6 / height, top=from_top(axes_top + 0.12))
    else:
        fig.tight_layout(rect=(0, 0, 0.93, from_top(axes_top)), pad=0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, facecolor=fig.get_facecolor())
    fig.savefig(args.output.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    args.output.with_suffix(".caption.txt").write_text(caption + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
