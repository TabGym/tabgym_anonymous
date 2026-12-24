"""Evaluation score against training-corpus size, per recipe.

The scale question: does an SFT run improve with more tables? Each point is
one trained model at one support size, with a 95% dataset-level interval
drawn as a band; the scale ladders draw their bands whatever
``cluster/figure_options.SHOW_INTERVALS`` says. The classification ladder is scored on any of the three suites or their aggregate, by classification Elo
or by mean ROC AUC; the regression ladder is scored by regression Elo.

The ROC AUC reading is the mean over datasets of each dataset's split-mean AUC
(macro one-vs-rest for multiclass, on every suite). At each k it uses only
the tables that every drawn model scored. A model that misses more than 5% of
the tables at a k has no point there, so one short cell does not shrink the
table set of the others. Bands are a dataset-cluster bootstrap. The AUC keeps
the margin by which a model wins, so it still separates two models that both
beat nearly every baseline, where an Elo against the baselines saturates.

Three layouts. The main one (``main``) is the canonical recipe alone, one
curve per support size k, each named at its right end. The appendix ones are
``recipe`` (``-recipes``: a panel per recipe, rows the model family and
columns the training format, a curve per k) and ``k`` (``-by-k``: a panel per
k, every recipe in each, for comparing recipes at a fixed k). All share one y
axis across panels and draw the untrained model as the 0-table rung, joined to
the first trained rung across a break in the log axis. Figures carry at most a
title line; one caption file next to the main figure holds the construction
details.

``--with-arm budget64k`` (main layout) draws k = 4 to 128, since that render
keeps the support rows at k = 64 and 128 too. It draws the canonical ladder as
one solid line per k with one reading per rung: the reading under the
65,536-token render where the rung has one, and the 16,384-token reading
otherwise. The caption names the rungs that keep the 16k reading. The
two-epoch runs (a second pass over the same tables with resampled support)
continue the line as rungs at their episode count. The Elo is absolute: one fit
rates every (model, k) pair, so a rating compares across k. The arm's cells enter it
as extra players against the full-support baselines, the way
``plot_elo_vs_k.py --with-arm`` does.

Usage: python figures/plot_scale_ladder.py [--metric roc_auc|elo] [--layout main|recipe|k|all] [--benchmark strable]
       python figures/plot_scale_ladder.py --scope regression [--benchmark strable]
       python figures/plot_scale_ladder.py --metric roc_auc|elo --with-arm budget64k [--benchmark strable]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from tools.audit_final_matrix import LEADERBOARD_SHOTS, SHOTS, load_results
from figures.figure_options import marker as marker_shape
from figures.plot_elo_dotplot import effective_anchors, metric_phrase_for
from figures.plot_elo_vs_k import AGGREGATE_TITLE, ARM_CONTINUES, ARM_NAMES, ARM_SEPARATOR, arm_of, base_model, fold_arm, restore_full_support
from figures.figure_paths import output_path
from figures.paper_style import SMALL, column_size, paper_fonts
from tabgym.benchmark.protocols import is_aggregate, protocol_description
from tabgym.leaderboard.aggregate_suites import POOLED_CAPTION, pool_suites, pooled_rows, shared_suffixes
from tabgym.leaderboard.wide_tables import MIN_SUPPORT_AT_K4, too_wide_datasets
from tabgym.leaderboard.rating_table import (BOOTSTRAP_SEED, PLOT_BOOTSTRAP_REPLICATES, protocol_scores,
    elo_bootstrap, elo_table)
from figures.plot_baseline_leaderboard import (
    BASE_MODEL, ELO_ANCHOR_MODELS, ELO_BENCHMARK_TITLES, LLAMA_BASE_MODEL, LLAMA_INSTRUCT_CHAT_BASE_MODEL,
    QWEN_BASE_UNTRAINED_MODEL, QWEN_CHAT_BASE_MODEL, display_name, hidden_model,
    models_for, scale_label, scale_size_of,
)

#: The suites a ladder can be fit on, and the pooled fit over all three.
SUITE_TITLES = {**ELO_BENCHMARK_TITLES, "aggregate": AGGREGATE_TITLE}

#: One ladder per (model family, training format), keyed by the run family.
#: Every ladder is Direct-SFT with every-row loss, so the loss is stated in
#: the caption rather than in each name. Qwen and Llama share corpora and
#: recipe but are different ladders, so they never join.
RECIPES = {
    "qwen35-9b-base": ("Qwen", "Base"),
    "qwen": ("Qwen", "Instruct"),
    "qwen35-9b-chat": ("Qwen", "Chat"),
    "llama": ("Llama", "Base"),
    "llama31-8b-instruct": ("Llama", "Instruct"),
    "llama31-8b-instruct-chat": ("Llama", "Chat"),
}
#: The regression ladder: the same Qwen families trained on regression tables
#: only, named ``<family>-regression`` so they never join a classification line.
REGRESSION_RECIPES = {
    "qwen35-9b-base-regression": ("Qwen", "Base"),
    "qwen35-9b-regression": ("Qwen", "Instruct"),
    "qwen35-9b-chat-regression": ("Qwen", "Chat"),
}
RECIPES_BY_SCOPE = {"classification": RECIPES, "regression": REGRESSION_RECIPES}
#: The recipe the main figure shows: the one the paper's scaling claim rests
#: on, trained over the whole ladder. Classification is the instruct Qwen with
#: the plain prompt (1k to 256k); regression has only the chat ladder.
CANONICAL = {"classification": "qwen", "regression": "qwen35-9b-chat-regression"}
LOSS = "every-row-loss"
FAMILY_NAMES = {"Qwen": "Qwen 3.5 9B", "Llama": "Llama 3.1 8B"}
FORMAT_NAMES = {
    "Base": "the pretrained base model, plain prompt",
    "Instruct": "the instruct-tuned model, plain prompt",
    "Chat": "the instruct-tuned model, prompt wrapped in its chat template",
}
FORMATS = ("Base", "Instruct", "Chat")
#: The model and prompt behind each format, spelled out where a figure names one recipe.
FORMAT_LONG = {"Base": "Base, plain prompt", "Instruct": "Instruct, plain prompt", "Chat": "Instruct, chat template"}


def family_of(label) -> str:
    # Longest first: this matches on prefix, so "qwen35-9b-chat" would claim a
    # "qwen35-9b-chat-regression" family and draw the regression ladder as a
    # rung of the classification one.
    for prefix in ("qwen35-9b-chat-regression", "qwen35-9b-base-regression", "qwen35-9b-regression",
                   "llama31-8b-instruct-chat", "llama31-8b-instruct", "qwen35-9b-chat", "qwen35-9b-base", "llama", "qwen"):
        if label.family.startswith(prefix):
            return prefix
    return "qwen"
#: The appendix layouts' one baseline per scope. No TabPFN is drawn on a scale
#: ladder; TabPFN v2.5 still anchors the Elo scale.
REFERENCES = {"icl": "TabICLv2"}
#: TabICLv2 does not regress; CatBoost is the strongest GBDT on the regression suites.
REGRESSION_REFERENCES = {"cat": "CatBoost"}
REFERENCES_BY_SCOPE = {"classification": REFERENCES, "regression": REGRESSION_REFERENCES}
REFERENCE_COLORS = {"icl": "#7f7e7a", "cat": "#7f7e7a"}
#: The untrained start of each ladder.
UNTRAINED = {
    QWEN_BASE_UNTRAINED_MODEL: "qwen35-9b-base",
    BASE_MODEL: "qwen",
    QWEN_CHAT_BASE_MODEL: "qwen35-9b-chat",
    LLAMA_BASE_MODEL: "llama",
    LLAMA_INSTRUCT_CHAT_BASE_MODEL: "llama31-8b-instruct-chat",
}
#: The same untrained models scored on the regression episodes; the
#: chat-format ladder starts from the chat-prompted base, as in classification.
REGRESSION_UNTRAINED = {
    QWEN_BASE_UNTRAINED_MODEL: "qwen35-9b-base-regression",
    BASE_MODEL: "qwen35-9b-regression",
    QWEN_CHAT_BASE_MODEL: "qwen35-9b-chat-regression",
}
UNTRAINED_BY_SCOPE = {"classification": UNTRAINED, "regression": REGRESSION_UNTRAINED}
SURFACE, INK, MUTED, GRID, SPINE = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe8", "#c9c8c4"
#: Support sizes as four viridis steps (0.78, 0.52, 0.28, 0.02): ordered in
#: lightness (OKLab L 0.77/0.61/0.47/0.30) and apart in hue (green, teal, blue,
#: purple), so neighbouring k are told apart by both.
SHOT_COLORS = dict(zip(SHOTS, ("#6ece58", "#1f958b", "#375a8c", "#46085c")))
#: The 64k render keeps the support rows at k = 64 and 128, so its ladder adds
#: those two k; six viridis steps from 0.85 to 0, as the model-size figure uses.
WIDE_SHOT_COLORS = dict(zip(LEADERBOARD_SHOTS, (matplotlib.colormaps["viridis"](0.85 - 0.17 * i)
                                                for i in range(len(LEADERBOARD_SHOTS)))))
#: The by-k layout: colour is the model family, line style the training format.
FAMILY_COLORS = {"Qwen": "#2a78d6", "Llama": "#eb6834"}
FORMAT_STYLES = {"Base": (0, (1.2, 1.6)), "Instruct": (0, (4, 2)), "Chat": "-"}
#: Rungs left off the plot.
EXCLUDED_SIZES = frozenset({24923})
#: Gap, in doublings, between the untrained point and the first rung.
UNTRAINED_GAP = 1.6
#: Recipes drawn as markers beside the ladder rather than as rungs of it:
#: more passes over the same tables, named by the marker's shape.
EPOCH_RECIPES = {"every-row-loss-2-epoch": 2, "every-row-loss-4-epoch": 4}
#: Runs that stand in for a rung under an evaluation arm only: {label: rung}.
#: The evidence run diverse-15977-s20261001 has the canonical recipe on 15,977
#: tables with another seed; the user chose it as the 16k rung of the 64k-render
#: ladder (2026-10-11), since the 16k last-step run has no 64k-render cells.
ARM_RUNG_ALIASES = {"qwen35-sft-evidence-v1-diverse-15977-s20261001": 16000}
#: A model enters the ROC AUC reading at a k only if it scored this share of
#: the tables that some model scored there.
AUC_COVERAGE = 0.95


def _auc_values(frame, models, bootstrap=0, benchmark="beyondarena"):
    """``({(model, shot): (mean, lo, hi)}, {shot: replicate frame}, {shot: (datasets, left out)})``.

    The mean is over datasets of the split-mean ROC AUC, on the tables every
    model that enters the k scored; see the module docstring for the rule.
    """

    scores = protocol_scores(frame, benchmark=benchmark, shots=SHOTS, scope="classification",
                             models=models, metric="roc_auc")
    values, replicates, counts = {}, {}, {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for shot, cell in scores.groupby("shot"):
        wide = cell.pivot_table(index=["dataset_group", "dataset"], columns="model", values="value")
        coverage = wide.notna().mean()
        kept = coverage.index[coverage >= AUC_COVERAGE]
        wide = wide[kept].dropna()
        if wide.empty:
            continue
        per_dataset = wide.groupby(level="dataset_group").mean()
        counts[int(shot)] = (len(per_dataset), sorted(set(coverage.index) - set(kept)))
        draws = None
        if bootstrap:
            picks = rng.integers(0, len(per_dataset), size=(bootstrap, len(per_dataset)))
            draws = pd.DataFrame({m: per_dataset[m].to_numpy()[picks].mean(axis=1) for m in per_dataset.columns})
            replicates[int(shot)] = draws
        for model in per_dataset.columns:
            lo = hi = None
            if draws is not None:
                lo, hi = (float(q) for q in draws[model].quantile([0.025, 0.975]))
            values[(model, int(shot))] = (float(per_dataset[model].mean()), lo, hi)
    return values, replicates, counts


def _values(frame, metric, bootstrap=0, scope="classification", benchmark="beyondarena", extra=()):
    """{(model, shot): (value, lo, hi)} for the chosen y metric, the Elo table when one was fit, and
    ``{shot: replicates frame}`` from the Elo bootstrap (empty without one), for gains with intervals."""

    if metric == "elo":
        kwargs = dict(shots=SHOTS, anchor_models=ELO_ANCHOR_MODELS, scope=scope, benchmark=benchmark,
                      models=(*models_for(frame, ladder=True), *extra), pooled=False, absolute=True)
        if bootstrap:
            boot = elo_bootstrap(frame, replicates=bootstrap, **kwargs)
            table, replicates = boot.table(), {int(label): elo for label, elo in boot.elo.items()}
        else:
            table, replicates = elo_table(frame, **kwargs), {}
        return {
            (r.model, int(r.shot)): (r.elo, *_interval(r)) for r in table.itertuples()
        }, table, replicates
    raise ValueError(f"_values reads Elo only; use _auc_values for {metric}")


def _interval(row):
    """A rating's bootstrap bounds, or ``(None, None)`` when it has none."""

    low, high = getattr(row, "elo_lo", None), getattr(row, "elo_hi", None)
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return None, None
    return float(low), float(high)


def _position(size: int) -> float:
    """x position of a rung: doublings above 1k tables, so the axis is log2."""

    return math.log2(size / 1000)


def ladder_points(values, runs, recipe, shot, arm=None):
    """``[(size, value, lo, hi)]`` of one recipe's trained rungs at one k, by size.

    ``runs`` rows are ``(model, size, recipe)``; a model scored under an
    evaluation arm is named ``<model> @ <arm>`` and belongs to that arm's
    ladder only, so the main ladder never mixes renders.
    """

    return sorted((size, *values[(m, shot)]) for m, size, r in runs
                  if r == recipe and (m, shot) in values and arm_of(m) == arm)


def merged_ladder_points(values, runs, recipe, shot, arm=None):
    """One point per rung: the reading under ``arm`` where the rung has one, the main reading otherwise.

    Without ``arm`` this is ``ladder_points`` on the main render.
    """

    points = {point[0]: point for point in ladder_points(values, runs, recipe, shot)}
    if arm:
        points.update({point[0]: point for point in ladder_points(values, runs, recipe, shot, arm=arm)})
    return [points[size] for size in sorted(points)]


def main_render_rungs(values, runs, recipe, arm):
    """Sizes of the rungs that at some k keep the main-render reading because the arm has none."""

    sizes = set()
    for shot in SHOTS:
        covered = {size for size, *_ in ladder_points(values, runs, recipe, shot, arm=arm)}
        sizes |= {size for size, *_ in ladder_points(values, runs, recipe, shot)} - covered
    return sorted(sizes)


def _style(ax, xticks, xlabels):
    ax.set_facecolor(SURFACE)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)


def _curve(ax, points, color, style="-", marker="o", markersize=3.5, band_alpha=0.13, label=None, start=None,
           open_markers=False):
    """A ladder: a line through the rungs with its interval as a band.

    ``start`` is ``(x, (value, lo, hi))`` for the untrained model, drawn as the
    0-table rung at ``x`` and joined to the first trained rung like any other.
    """

    xs = [_position(p[0]) for p in points]
    rows = [p[1:] for p in points]
    if start is not None:
        xs, rows = [start[0], *xs], [start[1], *rows]
    ys = [row[0] for row in rows]
    if all(row[1] is not None for row in rows):
        ax.fill_between(xs, [row[1] for row in rows], [row[2] for row in rows], color=color,
                        alpha=band_alpha, linewidth=0, zorder=1)
    ax.plot(xs, ys, linestyle=style, color=color, linewidth=2, marker=marker_shape(marker), markersize=markersize,
            markerfacecolor=SURFACE if open_markers else color, markeredgecolor=color,
            markeredgewidth=1.4 if open_markers else 0, label=label, zorder=3)


def _axis_break(ax, x):
    """Two short slashes on the x axis at ``x``: the log axis skips from 0 tables to the first rung."""

    for dx in (-0.09, 0.09):
        ax.plot([x + dx - 0.06, x + dx + 0.06], [-0.012, 0.012], transform=ax.get_xaxis_transform(),
                color=MUTED, linewidth=1, clip_on=False, zorder=5)


def _untrained_of(untrained, recipe):
    return next((m for m, fam in untrained.items() if fam == recipe), None)


def _start_value(values, model, shot, arm=None):
    """The untrained reading at ``shot``: under ``arm`` when it has one, the main render otherwise."""

    if arm and (f"{model}{ARM_SEPARATOR}{arm}", shot) in values:
        return values[(f"{model}{ARM_SEPARATOR}{arm}", shot)]
    return values.get((model, shot))


def main_start(values, untrained, recipe, arm=None):
    """``(model, fallback)``: the 0-table model of the main figure.

    The recipe's own untrained model where the suite has a score of it, else
    the chat-prompted untrained model (the plain 9B is not scored on every
    suite); ``fallback`` says the second. ``(None, False)`` when neither has one.
    """

    own = _untrained_of(untrained, recipe)
    for model, fallback in ((own, False), (QWEN_CHAT_BASE_MODEL, True)):
        if model in untrained and any(_start_value(values, model, shot, arm) is not None for shot in SHOTS):
            return model, fallback and model != own
    return None, False


def ladder_gains(values, runs, recipe, replicates, arm=None):
    """{shot: (gain, lo, hi)}: the recipe's last rung minus its first at each k, within one render.

    The rungs are the recipe's smallest and largest sizes over every k, so a k
    missing either end has no gain rather than one over a shorter span.

    The interval is the difference taken inside each bootstrap replicate, so it
    keeps the correlation of two ratings fit on the same games; it is ``None``
    without replicates.
    """

    sizes = sorted({size for m, size, r in runs if r == recipe and arm_of(m) == arm})
    gains = {}
    for shot in SHOTS:
        ends = {size: m for m, size, r in runs if r == recipe and (m, shot) in values and arm_of(m) == arm}
        if len(sizes) < 2 or sizes[0] not in ends or sizes[-1] not in ends:
            continue
        first, last = ends[sizes[0]], ends[sizes[-1]]
        gain = values[(last, shot)][0] - values[(first, shot)][0]
        draws = replicates.get(shot)
        low = high = None
        if draws is not None and {first, last} <= set(draws.columns):
            deltas = (draws[last] - draws[first]).dropna()
            if len(deltas) > 1:
                low, high = float(deltas.quantile(0.025)), float(deltas.quantile(0.975))
        gains[shot] = (gain, low, high)
    return gains


def draw_main(values, runs, recipe, untrained, sizes, ylabel, title, arm=None, epoch_runs=()):
    """The canonical recipe alone, one curve per k, each named at its right end, and no baseline.

    The untrained model is the 0-table rung, joined to the first trained rung
    across a break in the log axis. The gains go in the caption.

    With ``arm``, each rung shows its reading under that evaluation arm
    when it has one and its main-render reading otherwise, on one solid
    line, and ``epoch_runs`` (``(model, size, epochs)``, scored under the
    arm) past the last one-pass rung continue the line at their episodes.
    """

    rungs = sorted({size for _, size, r in runs if r == recipe})
    # Episode counts of the two-pass runs get their own tick when they lie past the last rung.
    ticks = sorted({*rungs, *(size for _, size, _ in epoch_runs)})
    first, last = _position(rungs[0]), _position(ticks[-1])
    x_untrained = first - UNTRAINED_GAP - 0.3
    base, _ = main_start(values, untrained, recipe, arm=arm)
    # A suite with no untrained score gets no 0-table rung.
    has_base = base is not None
    # Every rung is named: the paper reads the gain between named rungs.
    rung_x, rung_labels = _size_ticks(ticks, named=set(ticks))
    paper_fonts()
    fig, ax = plt.subplots(figsize=column_size(2.9), facecolor=SURFACE)
    labelled = [(x, label) for x, label in zip(rung_x, rung_labels) if label]
    _style(ax, [x_untrained] * has_base + [x for x, _ in labelled],
           ["0"] * has_base + [label for _, label in labelled])
    ax.tick_params(labelsize=SMALL)
    # Ten named rungs on a column-wide axis touch when they lie flat.
    ax.tick_params(axis="x", labelrotation=45)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    ax.set_xticks([x for x, label in zip(rung_x, rung_labels) if not label], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, color=SPINE)
    if has_base:
        _axis_break(ax, (x_untrained + first) / 2)
    # Right of the last rung only the k names.
    ax.set_xlim((x_untrained if has_base else first - 1.2) - 0.5, last + 2.6)
    for shot in SHOTS:
        color = SHOT_COLORS[shot]
        points = merged_ladder_points(values, runs, recipe, shot, arm=arm)
        start_value = _start_value(values, base, shot, arm) if has_base else None
        start = (x_untrained, start_value) if start_value is not None else None
        if points:
            _curve(ax, points, color, markersize=3.5, band_alpha=0.09, start=start)
        if arm and points:
            # A two-pass run past the last one-pass rung continues the line as one
            # more rung, since the x axis counts episodes. A two-pass run at a
            # rung's episode count is not drawn; the one-pass rung stands there.
            last_rung = points[-1][0]
            beyond = sorted(((size, *values[(model, shot)]) for model, size, epochs in epoch_runs
                             if (model, shot) in values and size > last_rung))
            if beyond:
                # A second pass is an open marker: the same tables seen again, not new tables.
                _curve(ax, [points[-1], *beyond], color, markersize=3.5, band_alpha=0.09, open_markers=True)
                ax.plot([_position(points[-1][0])], [points[-1][1]], marker=marker_shape("o"), markersize=3.5,
                        color=color, markeredgewidth=0, zorder=4)
    ax.set_xlabel("Training prompts" if arm else "Training tables", color=INK)
    ax.set_ylabel(ylabel, color=INK)

    # The caption names the figure, so it carries no title.
    _finish(fig, [], None)

    # Labels last, once the y range is final.
    low, high = ax.get_ylim()
    gap, placed = 0.065 * (high - low), []
    ends = sorted((points[-1][1], points[-1][0], shot) for shot in SHOTS
                  if (points := merged_ladder_points(values, runs, recipe, shot, arm=arm)))
    for value, size, shot in ends:
        y = value if not placed or value - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        ax.annotate(f"k = {shot}", (last, y), xytext=(5, 0), textcoords="offset points",
                    color=SHOT_COLORS[shot], fontsize=SMALL, va="center", ha="left", fontweight="bold")
    return fig


def draw_by_recipe(values, runs, recipes, references, untrained, sizes, ylabel):
    """One panel per recipe (rows family, columns format), one curve per k."""

    # A recipe with no trained rung yet gets no panel.
    trained = {r for _, _, r in runs}
    cells = [cell for recipe, cell in recipes.items() if recipe in trained]
    families = [f for f in FAMILY_NAMES if any(fam == f for fam, _ in cells)]
    formats = [f for f in FORMATS if any(fmt == f for _, fmt in cells)]
    by_cell = {cell: recipe for recipe, cell in recipes.items()}
    first, last = _position(sizes[0]), _position(sizes[-1])
    x_untrained = first - UNTRAINED_GAP
    x_refs = {ref: last + 1.6 + 1.5 * i for i, ref in enumerate(references)}
    rung_x, rung_labels = _size_ticks(sizes)
    xticks = [x_untrained, *rung_x, *x_refs.values()]
    xlabels = ["0", *rung_labels, *[n.replace(" ", "\n") for n in references.values()]]
    fig, axes = plt.subplots(len(families), len(formats), figsize=(max(4.6 * len(formats), 9.0), 3.1 * len(families) + 1.6),
                             sharey=True, sharex=True, squeeze=False, facecolor=SURFACE)
    for row, family in enumerate(families):
        for col, fmt in enumerate(formats):
            ax = axes[row][col]
            _style(ax, xticks, xlabels)
            ax.set_xlim(x_untrained - 0.7, list(x_refs.values())[-1] + 0.6)
            ax.axvspan(last + 0.9, ax.get_xlim()[1], color=GRID, alpha=0.45, linewidth=0, zorder=0)
            _axis_break(ax, (x_untrained + first) / 2)
            recipe = by_cell.get((family, fmt))
            ax.set_title(f"{family} {fmt}", fontsize=10.5, color=INK, loc="left")
            if recipe not in trained:
                ax.text(0.5, 0.5, "not trained", transform=ax.transAxes, ha="center", color=INK, fontsize=9)
                continue
            base = _untrained_of(untrained, recipe)
            for shot in SHOTS:
                color = SHOT_COLORS[shot]
                points = ladder_points(values, runs, recipe, shot)
                start = (x_untrained, values[(base, shot)]) if base is not None and (base, shot) in values else None
                if points:
                    _curve(ax, points, color, start=start)
                for ref, x in x_refs.items():
                    if (ref, shot) in values:
                        ax.plot([x], [values[(ref, shot)][0]], marker="_", markersize=14, markeredgewidth=2.2,
                                color=color, linestyle="", zorder=3)
            if row == len(families) - 1:
                ax.set_xlabel("Training tables", fontsize=9, color=INK)
        axes[row][0].set_ylabel(ylabel, fontsize=9.5, color=INK)
    handles = [Line2D([], [], color=SHOT_COLORS[s], linewidth=2.2, label=f"k = {s}") for s in SHOTS]
    handles.append(Line2D([], [], marker="_", color=MUTED, markersize=12, markeredgewidth=2.2, linestyle="",
                          label="baseline at that k"))
    # Panel titles name each recipe, so the figure takes no title of its own.
    _finish(fig, handles, None)
    return fig


def draw_by_k(values, runs, recipes, references, untrained, sizes, ylabel):
    """One panel per k, every recipe in each: the recipe comparison at a fixed k."""

    first, last = _position(sizes[0]), _position(sizes[-1])
    x_untrained = first - UNTRAINED_GAP
    fig, axes = plt.subplots(1, len(SHOTS), figsize=(16, 4.9), sharey=True, facecolor=SURFACE)
    for ax, shot in zip(axes, SHOTS):
        rung_x, rung_labels = _size_ticks(sizes)
        _style(ax, [x_untrained, *rung_x], ["0", *rung_labels])
        _axis_break(ax, (x_untrained + first) / 2)
        ax.set_xlim(x_untrained - 0.7, last + 2.6)
        ax.set_title(f"k = {shot}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("Training tables", fontsize=9, color=INK)
        for recipe, (family, fmt) in recipes.items():
            color = FAMILY_COLORS[family]
            points = ladder_points(values, runs, recipe, shot)
            base = _untrained_of(untrained, recipe)
            start = (x_untrained, values[(base, shot)]) if base is not None and (base, shot) in values else None
            if points:
                _curve(ax, points, color, style=FORMAT_STYLES[fmt], marker="", band_alpha=0.06,
                       label=f"{family} {fmt}" if ax is axes[0] else None, start=start)
        refs = [(values[(ref, shot)][0], ref, name) for ref, name in references.items() if (ref, shot) in values]
        for value, ref, _ in refs:
            ax.axhline(value, color=REFERENCE_COLORS[ref], linewidth=1, zorder=0)
    axes[0].set_ylabel(ylabel, fontsize=9.5, color=INK)
    handles, _ = axes[0].get_legend_handles_labels()
    # Panel titles name each k, so the figure takes no title of its own.
    _finish(fig, handles, None)
    # Labels last: the shared y range is only final once every panel is drawn.
    for ax, shot in zip(axes, SHOTS):
        _edge_labels(ax, [(values[(ref, shot)][0], ref, name) for ref, name in references.items()
                          if (ref, shot) in values], last + 0.25)
    return fig


def _edge_labels(ax, refs, x):
    """Baseline names at the right end of their lines, pushed apart when they would overprint."""

    low, high = ax.get_ylim()
    gap = 0.045 * (high - low)
    placed = []
    for value, ref, name in sorted(refs):
        y = value if not placed or value - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        ax.text(x, y, name, color=REFERENCE_COLORS[ref], fontsize=8, va="center", ha="left")


def _finish(fig, handles, title):
    """The figure's one title line (none when ``title`` is None) and its legend above the axes."""

    height = fig.get_figheight()
    top = 0.12 / height
    if title:
        # fig.text rather than suptitle, so tight_layout does not reserve room for it twice.
        fig.text(0.01, 1 - 0.1 / height, title, ha="left", va="top", fontsize=13, color=INK)
        top = 0.45 / height
    if handles:
        fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.005, 1 - top), handlelength=2.6)
        top += 0.33 / height
    fig.tight_layout(rect=(0, 0, 1, 1 - top), pad=0.3)


def _size_ticks(sizes, named=()):
    """Tick positions for every rung, labelled at least two doublings apart so they never touch.

    ``named`` sizes are always labelled.
    """

    labels, last = [], None
    for size in sizes:
        x = _position(size)
        # The last rung is always named, so the end of a short ladder is not a bare tick.
        # A short ladder names every rung; a long one thins the labels.
        keep = size in named or len(sizes) <= 4 or last is None or x - last > 1.9 \
            or (size == sizes[-1] and x - last > 0.9)
        labels.append(_size_label(size) if keep else "")
        last = x if keep else last
    return [_position(s) for s in sizes], labels


def _size_label(size: int) -> str:
    """``1k`` ... ``512k``, then ``1M``, ``2M``."""

    return f"{round(size / 1_000_000)}M" if size >= 1_000_000 else f"{round(size / 1000)}k"


def caption(args, table, recipes, gains=None, span="", arm_gains=None, main_render_rungs_=(),
            chat_start=False, auc_counts=None, aliases=()) -> str:
    """The construction details the figure itself leaves out."""

    families = sorted({FAMILY_NAMES[f] for f, _ in recipes.values()})
    parts = [f"{args.scope.capitalize()}-only SFT runs of {' and '.join(families)}, trained with loss on "
             f"every row's answer and scored at the schedule-end checkpoint."]
    parts.append("Formats: " + "; ".join(f"{fmt} is {FORMAT_NAMES[fmt]}" for fmt in FORMATS) + ".")
    suite = "semantic BeyondArena" if args.benchmark == "beyondarena" else SUITE_TITLES[args.benchmark]
    dropped = len(too_wide_datasets(args.benchmark))
    if dropped:
        if args.with_arm in ARM_CONTINUES:
            parts.append(f"{dropped} {suite} datasets whose k=4 prompt keeps fewer than {MIN_SUPPORT_AT_K4} support "
                         f"rows under the 16,384-token budget enter the 64k-token points only at the k where the "
                         f"65,536-token prompt keeps all k support rows, and are left out elsewhere.")
        else:
            parts.append(f"{dropped} {suite} datasets whose k=4 prompt keeps fewer than {MIN_SUPPORT_AT_K4} support "
                         f"rows under the 16,384-token budget are left out at every k.")
    if args.metric == "roc_auc":
        multiclass = ("macro one-vs-rest for multiclass, so BeyondArena multiclass is read by AUC and not by its "
                      "protocol log loss" if args.benchmark in ("beyondarena", "aggregate") else
                      "macro one-vs-rest for multiclass")
        parts.append(f"y is the mean ROC AUC over the datasets of {suite} ({multiclass}); the splits of a "
                     "dataset are averaged first. At each k only the tables every drawn model scored enter, and a "
                     f"model that misses more than {round(100 * (1 - AUC_COVERAGE))}% of them has no point there."
                     + (" The aggregate pools the datasets of BeyondArena, STRABLE and MulTaBench, one unit of "
                        "weight each; a model enters a k only if it has that k on all three suites."
                        if is_aggregate(args.benchmark) else ""))
        if auc_counts:
            parts.append("Datasets per k: " + ", ".join(f"k={k} {n}" for k, (n, _) in sorted(auc_counts.items()))
                         + ".")
        if args.bootstrap:
            parts.append(f"Bands are 95% dataset-cluster bootstrap intervals ({args.bootstrap} replicates).")
        else:
            parts.append("Intervals were not computed (--bootstrap 0).")
    else:
        anchors = ", ".join(display_name(model) for model in effective_anchors(table))
        protocol = protocol_description(args.benchmark)
        parts.append(f"y is a Bradley-Terry rating on {suite}, one game per table on the table's protocol metric "
                     f"({metric_phrase_for(protocol, args.scope)}), one fit over every (model, k) pair, so a rating compares across k, scaled so the mean of "
                     f"{anchors} over every k is 1000. One Bradley-Terry fit uses every game between every pair of models, "
                     "baselines and LLMs alike. Each bootstrap draw refits all players; a one-game half-win "
                     "prior per pair keeps a perfect record finite."
                     + (POOLED_CAPTION if is_aggregate(args.benchmark) else ""))
        if not args.bootstrap:
            parts.append("Intervals were not computed (--bootstrap 0).")
        else:
            parts.append(f"Bands are 95% dataset-cluster bootstrap intervals ({args.bootstrap} replicates).")
    canonical = recipes[CANONICAL[args.scope]]
    parts.append(f"The main figure is the canonical recipe, {FAMILY_NAMES[canonical[0]]} {FORMAT_LONG[canonical[1]]}; "
                 f"each curve is named at its right end.")
    if gains:
        unit = "Elo" if args.metric == "elo" else "ROC AUC"
        fmt = "{:+.0f}" if args.metric == "elo" else "{:+.3f}"
        items = []
        for shot, (gain, low, high) in gains.items():
            bounds = f" [{fmt.format(low)}, {fmt.format(high)}]" if low is not None else ""
            items.append(f"k={shot} {fmt.format(gain)}{bounds}")
        interval = (" with 95% intervals on the difference taken inside each bootstrap replicate"
                    if any(g[1] is not None for g in gains.values()) else "")
        values_ = [g[0] for g in gains.values()]
        amount = (f"{min(values_):.0f}-{max(values_):.0f} points" if args.metric == "elo"
                  else f"{min(values_):.3f}-{max(values_):.3f}")
        direction = "improves" if min(values_) > 0 else "changes"
        parts.append(f"Scaling the SFT corpus {span} {direction} {unit} by {amount} across k.")
        parts.append(f"Per k{interval}: " + "; ".join(items) + ".")
    if args.with_arm:
        arm = ARM_NAMES.get(args.with_arm, args.with_arm)
        fallback = ("" if not main_render_rungs_ else
                    f" The {_rung_list(main_render_rungs_)} rungs have no {arm} reading yet at some k and show "
                    f"their 16,384-token reading there.")
        parts.append(f"A rung shows its reading under the {arm} render (65,536 tokens), which keeps every "
                     f"support row.{fallback} The x axis is training episodes (one optimizer step each), which for every "
                     f"one-pass rung equals its tables. A rung past the last one-pass rung is a two-pass run: a "
                     f"second pass over the same tables with resampled support, scored under the {arm} render, "
                     f"placed at its episodes. A two-pass run with the episode count of a one-pass rung is not "
                     f"drawn.")
        if aliases:
            parts.append(f"The 16k rung's {arm} reading is the evidence run diverse-15977-s20261001: the canonical "
                         "recipe on 15,977 tables with another seed, since the 16k ladder run has no reading under "
                         "this render.")
        if arm_gains:
            fmt = "{:+.0f}" if args.metric == "elo" else "{:+.3f}"
            items = []
            for shot, (gain, low, high) in arm_gains.items():
                bounds = f" [{fmt.format(low)}, {fmt.format(high)}]" if low is not None else ""
                items.append(f"k={shot} {fmt.format(gain)}{bounds}")
            parts.append(f"Within the {arm} render, the last rung minus the first per k: " + "; ".join(items) + ".")
    else:
        parts.append("The -recipes and -by-k figures show every recipe.")
    if chat_start:
        parts.append("The 0-table point is the untrained model in the chat prompt format, since this suite has no "
                     "plain-format score of the untrained model.")
        start = "It"
    else:
        start = "The 0-table point is the same model before SFT, scored with the same prompt format, and it"
    if args.with_arm:
        start += f" shows its {ARM_NAMES.get(args.with_arm, args.with_arm)} reading where it has one, and"
    parts.append(f"{start} is joined to the first trained rung; the x axis is log2 in tables and is broken "
                 "between 0 and the first rung.")
    return " ".join(parts)


def _rung_list(sizes):
    names = [f"{round(size / 1000)}k" if size >= 1000 else str(size) for size in sizes]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("roc_auc", "elo"), default="roc_auc")
    parser.add_argument("--scope", choices=("classification", "regression"), default="classification",
                        help="which ladder to draw; regression is Elo-only")
    parser.add_argument("--benchmark", choices=tuple(SUITE_TITLES), default="beyondarena",
                        help="with --metric elo, the suite the ratings are fit on; aggregate is one fit "
                             "over the tables of all three suites")
    parser.add_argument("--layout", choices=("main", "recipe", "k", "all"), default="all",
                        help="main: the canonical recipe, a curve per k; recipe: a panel per recipe, a curve per "
                             "k (-recipes suffix); k: a panel per k, a curve per recipe (-by-k suffix)")
    parser.add_argument("--output", type=Path, default=None,
                        help="default results/figures/<benchmark>/scale-ladder/scale-ladder-<metric>.png; the regression ladder and the "
                             "non-BeyondArena suites add -regression and -<benchmark>")
    parser.add_argument("--bootstrap", type=int, default=PLOT_BOOTSTRAP_REPLICATES,
                        help="replicates for the 95%% interval bands; 0 disables them")
    parser.add_argument("--with-arm", default=None,
                        help="with the main layout: continue the canonical ladder with the "
                             "rungs scored under the evaluation arm <benchmark>-<arm> (e.g. budget64k)")
    parser.add_argument("--max-tables", type=int, default=None,
                        help="draw no rung with more tables and no multi-pass run with more episodes; "
                             "the fit keeps every model, and the file name gets -to<N>k")
    args = parser.parse_args()
    if args.with_arm:
        # Every function here reads the module's k list, so the 64k-render figure rebinds it.
        global SHOTS, SHOT_COLORS
        SHOTS, SHOT_COLORS = LEADERBOARD_SHOTS, WIDE_SHOT_COLORS
    if args.with_arm and args.layout not in ("main", "all"):
        parser.error("--with-arm draws the Elo main layout only")
    if args.with_arm:
        args.layout = "main"
    if args.scope == "regression" and args.metric != "elo":
        parser.error("the regression ladder has no ROC AUC; use --metric elo")
    recipes = RECIPES_BY_SCOPE[args.scope]
    references = REFERENCES_BY_SCOPE[args.scope]
    untrained = UNTRAINED_BY_SCOPE[args.scope]
    title = SUITE_TITLES[args.benchmark]

    frame = load_results(Path("results"))
    if is_aggregate(args.benchmark) and args.metric == "roc_auc":
        frame = pd.concat([frame, *(pooled_rows(frame, suffix, metric="roc_auc")
                                    for suffix in shared_suffixes(frame))], ignore_index=True)
    elif is_aggregate(args.benchmark):
        frame = pool_suites(frame)
    if args.with_arm:
        frame = restore_full_support(frame, args.benchmark)
        frame, arm_players = fold_arm(frame, args.benchmark, args.with_arm)
        if not arm_players:
            raise SystemExit(f"no {args.benchmark}-{args.with_arm} results under results/")
    auc_counts = None
    aliases = () if not args.with_arm else tuple(
        f"{label}{ARM_SEPARATOR}{args.with_arm}" for label in ARM_RUNG_ALIASES
        if frame["model"].eq(f"{label}{ARM_SEPARATOR}{args.with_arm}").any())
    if args.metric == "roc_auc":
        ladder = models_for(frame, ladder=True)
        arm_models = () if not args.with_arm else tuple(
            str(m) for m in frame["model"].dropna().unique()
            if arm_of(str(m)) == args.with_arm and base_model(str(m)) in ladder)
        values, replicates, auc_counts = _auc_values(frame, (*ladder, *arm_models, *aliases), bootstrap=args.bootstrap,
                                                     benchmark=args.benchmark)
        table = None
        for shot, (_, left_out) in sorted(auc_counts.items()):
            if left_out:
                print(f"k={shot}: below {AUC_COVERAGE:.0%} table coverage, no point: {', '.join(left_out)}")
    else:
        values, table, replicates = _values(frame, args.metric, bootstrap=args.bootstrap, scope=args.scope,
                                            benchmark=args.benchmark, extra=aliases)
    runs, epoch_runs = [], []
    for model in {model for model, _ in values}:
        if model in aliases:
            runs.append((model, ARM_RUNG_ALIASES[base_model(model)], CANONICAL[args.scope]))
            continue
        match = scale_label(base_model(model))
        if match is None or hidden_model(base_model(model)) or family_of(match) not in recipes:
            continue
        size = scale_size_of(match)
        if size in EXCLUDED_SIZES or (args.max_tables and size > args.max_tables):
            continue
        if match.recipe == LOSS:
            runs.append((model, size, family_of(match)))
        elif args.with_arm and arm_of(model) == args.with_arm and match.recipe in EPOCH_RECIPES \
                and family_of(match) == CANONICAL[args.scope]:
            # Placed by episodes seen: a two-pass run over 256k tables is a 512k-episode run.
            epochs = EPOCH_RECIPES[match.recipe]
            if not args.max_tables or size * epochs <= args.max_tables:
                epoch_runs.append((model, size * epochs, epochs))
    if not runs:
        raise SystemExit(f"no {args.scope} scale-ladder runs scored on {title} under results/")
    sizes = sorted({size for _, size, _ in runs})
    # The aggregate's title is too long for an axis label with "ROC AUC" after it.
    ylabel = (f"{title} Elo" if args.metric == "elo" else
              "Mean ROC AUC" if is_aggregate(args.benchmark) else f"{title} ROC AUC")

    stem = "scale-ladder" + ("-regression" if args.scope == "regression" else "")
    stem += "" if args.benchmark == "beyondarena" else f"-{args.benchmark}"
    limit = f"-to{round(args.max_tables / 1000)}k" if args.max_tables else ""
    out = output_path(args.output, f"{stem}-{args.metric}" + (f"-{args.with_arm}" if args.with_arm else "")
                      + limit + ".png")
    canonical = CANONICAL[args.scope]
    main_title = f"{title} {args.scope} vs SFT corpus size"
    appendix = lambda draw: lambda *rest: draw(values, runs, recipes, references, untrained, sizes, ylabel)
    gains = ladder_gains(values, runs, canonical, replicates)
    rungs = sorted({size for m, size, r in runs if r == canonical and arm_of(m) is None})
    span = f"from {round(rungs[0] / 1000)}k to {round(rungs[-1] / 1000)}k tables" if rungs else ""
    arm_gains = ladder_gains(values, runs, canonical, replicates, arm=args.with_arm) if args.with_arm else None
    layouts = {
        "main": (lambda: draw_main(values, runs, canonical, untrained, sizes, ylabel, main_title,
                                   arm=args.with_arm, epoch_runs=epoch_runs), out),
        "recipe": (appendix(draw_by_recipe), out.with_name(f"{out.stem}-recipes{out.suffix}")),
        "k": (appendix(draw_by_k), out.with_name(f"{out.stem}-by-k{out.suffix}")),
    }
    for layout in (tuple(layouts) if args.layout == "all" else (args.layout,)):
        draw, path = layouts[layout]
        if layout == "main" and not any(r == canonical for _, _, r in runs):
            print(f"no {canonical} runs; skipping {path}")
            continue
        fig = draw()
        fig.savefig(path, dpi=170, facecolor=fig.get_facecolor())
        fig.savefig(path.with_suffix(".pdf"), facecolor=fig.get_facecolor())
        plt.close(fig)
        print(path)
    text = caption(args, table, recipes, gains, span, arm_gains=arm_gains, aliases=aliases,
                   main_render_rungs_=main_render_rungs(values, runs, canonical, args.with_arm) if args.with_arm else (),
                   chat_start=main_start(values, untrained, canonical, arm=args.with_arm)[1], auc_counts=auc_counts)
    out.with_suffix(".caption.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
