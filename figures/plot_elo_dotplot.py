#!/usr/bin/env python
"""Classification or regression Elo per support size for one benchmark.

Each panel is one k plus the pooled fit; a model's dot is its Bradley-Terry
rating against every other model that ran the same tables, on the table's
protocol metric (binary ROC AUC, multiclass log loss), anchored so the mean of
the tabular baselines is 1000. Rows go from the strongest model at k=4 to the
weakest; a model with no k=4 cell follows, by its rating at its smallest k. Models
are grouped by colour: tabular baselines, the base LLM, SFT scale runs, and
the direct SFT study arms.

``--only baselines`` drops every SFT run except the largest instruct-Qwen
ladder rung, leaving the non-LLM baselines, the untrained Qwen and that one
trained model. The rating is always fitted over every model in ``results``,
whichever subset is drawn, so a row's Elo is the same number in both figures
and in the leaderboard markdown.

``--metric macro_f1`` rates the board on the label each model answered with
instead of on the benchmark's probability metrics. Gemini's probabilities are
elicited as JSON rather than read off logits, so that reading says how much of
a standing rests on the scoring route. It is a side analysis; the reported
figure is the protocol one.

``--bootstrap N`` adds a 95% interval per dot from a cluster bootstrap over
datasets (``tabgym.leaderboard.rating_table.EloBootstrap`` says what it covers).
It refits the whole board N times, about 0.35 s a fit, so 500 replicates take
a few minutes.

Usage: python figures/plot_elo_dotplot.py [--benchmark beyondarena] [--output PATH]
       python figures/plot_elo_dotplot.py --only baselines --bootstrap 500
       python figures/plot_elo_dotplot.py --scope regression --benchmark strable

``--scope regression`` rates the regression tables instead, on the benchmark's
regression metric (normalized RMSE on every suite). TabICLv2 and the majority vote are classification-only, so the
regression anchor is the mean of the anchor models that ran regression.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tools.audit_final_matrix import LEADERBOARD_SHOTS, SHOTS, load_results
from figures.figure_options import SHOW_INTERVALS
from figures.legend_order import strongest_first
from figures.figure_paths import output_path
from tabgym.benchmark.protocols import is_aggregate, protocol_description
from tabgym.leaderboard.aggregate_suites import pool_suites
from tabgym.leaderboard.rating_table import (
    ALL_SHOTS, PLOT_BOOTSTRAP_REPLICATES, elo_bootstrap, elo_table, elo_wide,
)
from figures.plot_baseline_leaderboard import (
    API_MODELS, BASE_MODEL, GEMINI38_ELICITED_MODEL, JEV_NATIVE_MODEL, QWEN_CHAT_BASE_MODEL,
    UNTRAINED_MODELS, ELO_ANCHOR_MODELS, GBDTS, FOUNDATIONS, STUDY_PATTERN, display_name, drawable,
    models_for, scale_label,
)

#: Display name for each benchmark's Elo figure title.
BENCHMARK_TITLES = {"beyondarena": "BeyondArena", "strable": "STRABLE", "multabench": "MulTaBench",
                    "aggregate": "BeyondArena + STRABLE + MulTaBench"}

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe8"
#: The instruct Qwen 3.5 9B trained on the 128k-table rung. The leaderboards
#: report 256k instead; the prompt-format figure still pairs this one.
QWEN_128K_MODEL = "qwen35-9b-scale-end-127998-tables-1-epoch-96db7441"
#: The same corpus trained under the tokenizer's chat template, the plain run's
#: format twin.
QWEN_CHAT_128K_MODEL = "qwen35-9b-chat-scale-end-127998-tables-1-epoch-99e74946"
#: The ladder's largest rung, 256k tables, in both prompt formats. These are
#: the two trained runs the k figure draws; the plain one is the SFT run the
#: baselines-only figure keeps.
QWEN_CHAT_256K_MODEL = "qwen35-9b-chat-scale-end-256000-tables-1-epoch-04ceb092"
QWEN_256K_MODEL = "qwen35-9b-scale-end-256000-tables-1-epoch-357a032d"
#: Past 256k: the 512k rung and the two-pass runs (a second epoch of resampled
#: support on the same tables), all plain format and scored at the 64k prompt
#: budget only. The 512k two-epoch label is the one its queued evaluation carries.
QWEN_512K_MODEL = "qwen35-9b-scale-end-512000-tables-1-epoch-7a2b11cb"
QWEN_256K_2EPOCH_MODEL = "qwen35-9b-scale-end-256000-tables-2-epoch-58df1c34"
QWEN_512K_2EPOCH_MODEL = "qwen35-9b-scale-end-512000-tables-2-epoch-e0ab7d50"
#: Both pre-SFT readings of the same instruct weights are drawn: BASE_MODEL is
#: the plain-format one and QWEN_CHAT_BASE_MODEL the chat-template one, which
#: the 256k SFT run is read against.
#: The frontier API model is read as a baseline: it is an outside reference the
#: SFT runs are measured against, not a rung of any ladder.
BASELINE_ONLY_MODELS = ("majority", *GBDTS, *FOUNDATIONS, BASE_MODEL,
                        QWEN_CHAT_BASE_MODEL, GEMINI38_ELICITED_MODEL, JEV_NATIVE_MODEL, QWEN_256K_MODEL)
GROUPS = (
    ("Tabular baselines", "#2f6fd6", lambda m: m in ("majority", *GBDTS, *FOUNDATIONS)),
    ("Base LLMs before SFT", "#e8622a", lambda m: m in UNTRAINED_MODELS),
    ("Frontier API models", "#E07B39", lambda m: m in API_MODELS),
    ("Direct SFT study (4k)", "#7f3c8d", lambda m: STUDY_PATTERN.match(m) is not None),
    ("Qwen 3.5 9B SFT runs", "#1aa57a", lambda m: True),
)


def rated_models(frame: pd.DataFrame) -> tuple[str, ...]:
    """Every model the rating is fitted over: the leaderboard field plus the
    baselines-only figure's members, so both figures report one fit."""

    models = [*models_for(frame), *BASELINE_ONLY_MODELS]
    observed = set(frame["model"].dropna().astype(str))
    return tuple(dict.fromkeys(model for model in models if model in observed))


def _bound_wide(table: pd.DataFrame, bound: str) -> pd.DataFrame:
    """One bootstrap bound as models x shot columns, laid out like ``elo_wide``."""

    labelled = table.assign(
        column=table["shot"].map(lambda shot: ALL_SHOTS if shot == ALL_SHOTS else f"k={shot}"),
    )
    return labelled.pivot(index="model", columns="column", values=bound)


def _interval(bounds: dict[str, pd.DataFrame | None], model: str, column: str):
    """The drawn interval for one cell, or ``(None, None)`` where there is none."""

    low, high = bounds["elo_lo"], bounds["elo_hi"]
    if low is None or high is None or model not in low.index or column not in low.columns:
        return None, None
    pair = (low.loc[model, column], high.loc[model, column])
    return (None, None) if any(pd.isna(value) for value in pair) else pair


def group_of(model: str) -> tuple[str, str]:
    for name, colour, test in GROUPS:
        if test(model):
            return name, colour
    raise AssertionError(model)


#: The plain-format instruct ladder's schedule-end recipes and how their name
#: says the recipe; every-row loss is the ladder's default and goes unnamed.
PLAIN_RUNG_RECIPES = {"every-row-loss": "", "every-row-loss-2-epoch": ", 2 epochs",
                      "every-row-loss-4-epoch": ", 4 epochs"}


def short_name(model: str) -> str:
    label = scale_label(model)
    if (label is not None and label.last_step
            and label.family == "qwen35-9b-classification-only-direct-sft"
            and label.recipe in PLAIN_RUNG_RECIPES):
        # Named like its chat twin, so the two formats of one rung read as a
        # pair. The generic shortening turns this one into "SFT (256k, schedule
        # end), schedule end", which says the stage twice and the model never.
        from figures.plot_baseline_leaderboard import scale_size_of
        return (f"Qwen 3.5 9B Instruct, SFT on {round(scale_size_of(label) / 1000)}k tables"
                f"{PLAIN_RUNG_RECIPES[label.recipe]} (plain format)")
    name = (display_name(model)
            .replace("Qwen 3.5 9B classification-only Direct-SFT", "SFT")
            .replace("Qwen 3.5 9B study", "study").replace("Qwen 3.5 9B (pre-SFT)", "Qwen 3.5 9B pre-SFT"))
    # While a run is shown at both its selected checkpoint and its schedule
    # end, say which row is which.
    label = scale_label(model)
    if label is not None and label.last_step:
        name += ", schedule end"
    return name


def metric_phrase_for(protocol: dict[str, str], scope: str) -> str:
    """The metrics a scope's games are played on, for a figure's subtitle."""

    if scope == "regression":
        return f"regression {protocol['regression']}"
    return f"binary {protocol['binary']}, multiclass {protocol['multiclass']}"


def effective_anchors(table: pd.DataFrame) -> tuple[str, ...]:
    """The anchor models the fit could actually use: ``rating_table`` anchors
    on the members of ``ELO_ANCHOR_MODELS`` that were rated, so a
    classification-only anchor drops out of a regression figure."""

    rated = set(table["model"].astype(str))
    present = tuple(model for model in ELO_ANCHOR_MODELS if model in rated)
    return present or tuple(sorted(rated))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--benchmark", default="beyondarena", choices=tuple(BENCHMARK_TITLES),
                        help="aggregate: one fit over the tables of all three suites")
    parser.add_argument("--scope", choices=("classification", "regression"), default="classification",
                        help="which task type's tables are rated")
    parser.add_argument("--only", choices=("all", "baselines"), default="all",
                        help="baselines: non-LLM baselines, untrained Qwen and the 256k instruct Qwen")
    parser.add_argument("--bootstrap", type=int, default=PLOT_BOOTSTRAP_REPLICATES,
                        help="replicates for the 95%% interval; 0 explicitly disables intervals")
    parser.add_argument("--metric", default=None,
                        help="rate every table on this one metric (e.g. macro_f1) instead of "
                             "the benchmark's protocol metric for its problem kind")
    parser.add_argument("--contrast-reference", default=None,
                        help="with --bootstrap, also print every model's rating minus this one, "
                             "which is the reading that does not depend on the anchor")
    args = parser.parse_args()
    suffix = f"-{args.metric.replace('_', '-')}" if args.metric else ""
    output = output_path(args.output, f"elo-{args.benchmark}-{args.scope}{suffix}.png", args.results)

    frame = load_results(args.results)
    if is_aggregate(args.benchmark):
        if args.metric:
            parser.error("the aggregate pools protocol metrics only; drop --metric")
        frame = pool_suites(frame)
    rated = rated_models(frame)
    drawn = drawable(BASELINE_ONLY_MODELS if args.only == "baselines" else rated)
    shared = dict(shots=LEADERBOARD_SHOTS, anchor_models=ELO_ANCHOR_MODELS,
                  benchmark=args.benchmark, scope=args.scope, models=rated,
                  pooled_shots=SHOTS, metric=args.metric)
    if args.bootstrap:
        # One set of replicates behind both the whiskers and the contrasts.
        boot = elo_bootstrap(frame, replicates=args.bootstrap, **shared)
        table = boot.table()
        if args.contrast_reference:
            contrasts = boot.contrasts(reference=args.contrast_reference)
            print(contrasts.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    else:
        table = elo_table(frame, **shared)
    wide = elo_wide(table, shots=LEADERBOARD_SHOTS).set_index("model")
    wide = wide[wide.index.isin(drawn)]
    if wide.empty:
        print(f"No {args.benchmark} results to plot.")
        return 0
    bounds = {
        bound: _bound_wide(table, bound).reindex(wide.index) if args.bootstrap else None
        for bound in ("elo_lo", "elo_hi")
    }
    columns = [f"k={shot}" for shot in LEADERBOARD_SHOTS] + [ALL_SHOTS]
    shot_columns = [f"k={shot}" for shot in LEADERBOARD_SHOTS]
    ranked = strongest_first(
        {model: wide.loc[model, shot_columns[0]] for model in wide.index},
        fallback={model: wide.loc[model, shot_columns].bfill().iloc[0] for model in wide.index},
    )
    rows = ranked[::-1]  # the strongest at the top

    fig, axes = plt.subplots(1, len(columns), figsize=(3.4 * len(columns), 0.42 * len(rows) + 2.4),
                             sharey=True, facecolor=SURFACE)
    spread = [drawn_values for drawn_values in (wide, *bounds.values()) if drawn_values is not None]
    lo = min(900, min(values.min().min() for values in spread) - 60)
    hi = max(1100, max(values.max().max() for values in spread) + 60)
    # The dots stay plain circles either way: they are the plot's only mark.
    drawn_intervals = bool(args.bootstrap) and SHOW_INTERVALS
    for ax, column, title in zip(axes, columns, [f"k = {s}" for s in LEADERBOARD_SHOTS] + [f"k = {SHOTS[0]}-{SHOTS[-1]} pooled"]):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.axvline(1000, color=GRID, lw=1.2, zorder=0)
        for y, model in enumerate(rows):
            value = wide.loc[model, column]
            if pd.isna(value):
                continue
            _, colour = group_of(model)
            ax.plot([1000, value], [y, y], color=colour, lw=2.2,
                    alpha=0.3 if drawn_intervals else 0.55, solid_capstyle="round")
            label_at = value
            low, high = _interval(bounds, model, column)
            if low is not None and drawn_intervals:
                # Drawn on top of the lollipop stem and in the row's own
                # colour at full strength, so the interval is what the eye
                # lands on rather than the distance from the anchor line.
                ax.plot([low, high], [y, y], color=colour, lw=2.6, alpha=1.0,
                        solid_capstyle="butt", zorder=4)
                for edge in (low, high):
                    ax.plot([edge, edge], [y - 0.34, y + 0.34], color=colour, lw=2.6,
                            alpha=1.0, solid_capstyle="butt", zorder=4)
                label_at = high if value >= 1000 else low
            ax.scatter([value], [y], color=colour, s=42, zorder=5,
                       edgecolors=SURFACE, linewidths=1.0 if drawn_intervals else 0.0)
            ax.annotate(f"{value:.0f}", (label_at, y), xytext=(7 if value >= 1000 else -7, 0),
                        textcoords="offset points", ha="left" if value >= 1000 else "right",
                        va="center", fontsize=8.5, color=MUTED)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.grid(axis="x", color=GRID, lw=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([short_name(m) for m in rows], fontsize=9.5, color=INK)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_xlabel("Elo (Bradley-Terry, anchor mean = 1000)", color=MUTED, fontsize=9.5)

    # Header offsets in figure fractions: the figure's height follows the row
    # count, so a fixed fraction would crowd the title on a short figure.
    height = fig.get_figheight() * 72.0
    title_y, subtitle_y, legend_y = 1 - 20 / height, 1 - 42 / height, 1 - 78 / height
    # The legend names model groups. A group takes the place of its strongest
    # member, so the legend reads in the same order as the rows.
    first_place = {}
    for model in ranked:
        first_place.setdefault(group_of(model)[0], len(first_place))
    groups_shown = sorted((group for group in GROUPS if group[0] in first_place),
                          key=lambda group: first_place[group[0]])
    handles = [plt.Line2D([], [], marker="o", ls="", color=colour, label=name) for name, colour, _ in groups_shown]
    fig.legend(handles=handles, loc="lower right", ncol=len(groups_shown), frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.99, legend_y))
    anchors = ", ".join(display_name(m) for m in effective_anchors(table))
    protocol = protocol_description(args.benchmark)
    metric_phrase = args.metric or metric_phrase_for(protocol, args.scope)
    fig.suptitle(f"{BENCHMARK_TITLES[args.benchmark]} {args.scope} Elo by support size", x=0.01, ha="left",
                 y=title_y, fontsize=15, color=INK)
    played_on = ("one metric for every table" if args.metric else "its protocol metric")
    fig.text(0.01, subtitle_y, f"One game per task table on {played_on} ({metric_phrase}); "
             f"anchor = mean of {anchors};\neach dataset's splits share one unit of weight. "
             "A model is rated on the tables it ran, so a row with a missing k has no cell there.\n"
             "One fit per column over every model in results, so an Elo is the same number in every figure."
             + (f"\nWhiskers: 95% percentile interval over {args.bootstrap} resamples of the datasets, "
                "the anchor set refitted in each." if drawn_intervals else ""),
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, legend_y - 10 / height))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
