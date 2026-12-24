"""Elo the finetuned model loses when text is removed from the prompt, per k.

For each k, the left bar stacks the Elo lost at each removal step on the same
episodes: first the column and target names, then the categorical values and
class names, which together reach the cost of removing all text; its error bar
is the 95% interval on that total. The right bar is the Elo the untrained model
is below the finetuned one with all text kept, the scale of finetuning.

Every arm is its own player in one joint Elo fit with the tabular baselines on
BeyondArena classification. The baselines never read the text, so their scores
on the plain render are valid opponents on every arm. Column and target names
form one step: the target name alone moves the Elo by a few points either way,
and a negative segment cannot be stacked.

Usage: python figures/plot_text_removal_elo.py [--run 8k|256k] [--bootstrap N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import figures.figure_options  # noqa: F401  (TrueType fonts in the PDF)
from tools.audit_final_matrix import load_results
from figures.figure_paths import figure_path
from figures.legend_order import ordered_legend, strongest_first
from figures.paper_style import paper_fonts, text_size
from tabgym.leaderboard.rating_table import PLOT_BOOTSTRAP_REPLICATES, elo_bootstrap
from figures.plot_baseline_leaderboard import ELO_ANCHOR_MODELS, models_for

#: run -> (finetuned model, untrained model, benchmark suffix, support sizes, file tag)
RUNS = {
    "8k": ("qwen35-9b-classification-only-direct-sft-8000-every-row-loss-8614fd91",
           "qwen3.5-9b-initialization", "", (4, 8, 16, 32), "8614fd91"),
    "256k": ("qwen35-9b-scale-end-256000-tables-1-epoch-357a032d",
             "qwen3.5-9b-chat-untrained", "-budget64k", (4, 8, 16, 32, 64, 128), "357a032d-budget64k"),
}
#: The removal chain: each arm removes more text than the one before it.
CHAIN = ("names-target", "anonymized")
STEPS = (("Column and target names", "#2a78d6"), ("Values and class names", "#eda100"))
BASE_LABEL, BASE_COLOR = "No finetuning", "#4a3aa7"
SURFACE, INK, MUTED, GRID, SPINE = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe8", "#c9c8c4"


def arm_players(frame: pd.DataFrame, model: str, benchmark: str) -> pd.DataFrame:
    """The finetuned model's rows on each arm, relabelled as players on the plain suite."""

    pieces = [frame[frame["benchmark"].eq(benchmark)]]
    for arm in CHAIN:
        rows = frame[frame["benchmark"].eq(f"beyondarena-{arm}{benchmark.removeprefix('beyondarena')}")
                     & frame["model"].eq(model)].copy()
        rows["model"] = f"{model}|{arm}"
        rows["benchmark"] = benchmark
        pieces.append(rows)
    return pd.concat(pieces, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=sorted(RUNS), default="8k")
    parser.add_argument("--bootstrap", type=int, default=PLOT_BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    model, base, suffix, shots, tag = RUNS[args.run]
    benchmark = f"beyondarena{suffix}"
    frame = arm_players(load_results(Path("results")), model, benchmark)
    arms = [f"{model}|{arm}" for arm in CHAIN]
    present = set(frame["model"])
    missing = [m for m in (model, base, *arms) if m not in present]
    if missing:
        raise SystemExit(f"no rows on {benchmark} for {missing}")
    # The finetuned checkpoint may be hidden on the leaderboard; it and its arms
    # are added back so the comparison stays within one model.
    players = list(dict.fromkeys([*models_for(frame), model, base, *arms]))
    boot = elo_bootstrap(frame, shots=shots, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                         scope="classification", models=players, replicates=args.bootstrap, absolute=True)
    elo = boot.table().pivot(index="model", columns="shot", values="elo")
    shots = [k for k in shots if all(pd.notna(elo.loc[m].get(k)) for m in (model, base, *arms))]

    def lost(worse: str, better: str, k: int) -> tuple[float, float, float]:
        """Elo of `better` minus `worse` at k, with its 95% interval from the replicates."""
        draws = (boot.elo[k][better] - boot.elo[k][worse]).dropna()
        return elo.loc[better, k] - elo.loc[worse, k], draws.quantile(0.025), draws.quantile(0.975)

    paper_fonts()
    fig, ax = plt.subplots(figsize=text_size(2.3), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    width = 0.36
    lines = []
    for i, k in enumerate(shots):
        chain = [model, *arms]
        bottom = 0.0
        segments = []
        for j, (label, color) in enumerate(STEPS):
            step = lost(chain[j + 1], chain[j], k)[0]
            segments.append(step)
            # A step that gains Elo is drawn at zero height; the caption carries its value.
            ax.bar(i - width / 2, max(step, 0.0), width, bottom=bottom, color=color, edgecolor=SURFACE,
                   linewidth=0.6, label=label if i == 0 else None, zorder=3)
            bottom += max(step, 0.0)
        total, lo, hi = lost(arms[-1], model, k)
        gain, glo, ghi = lost(base, model, k)
        ax.errorbar(i - width / 2, total, yerr=[[total - lo], [hi - total]], color=INK, lw=0.9, capsize=2, zorder=4)
        ax.bar(i + width / 2, gain, width, color=BASE_COLOR, label=BASE_LABEL if i == 0 else None, zorder=3)
        ax.errorbar(i + width / 2, gain, yerr=[[gain - glo], [ghi - gain]], color=INK, lw=0.9, capsize=2, zorder=4)
        ax.text(i - width / 2, hi + 6, f"{total:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.text(i + width / 2, ghi + 6, f"{gain:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        lines.append(f"k={k}: " + ", ".join(f"{label.lower()} {s:+.0f}" for (label, _), s in zip(STEPS, segments))
                     + f"; all text {total:.0f} [{lo:.0f}, {hi:.0f}]; no finetuning {gain:.0f} [{glo:.0f}, {ghi:.0f}]")
    ax.set_xticks(range(len(shots)))
    ax.set_xticklabels([str(k) for k in shots])
    ax.set_xlabel("Number of labeled examples", color=INK)
    ax.set_ylabel("Elo lost", color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    # The legend goes from the largest Elo loss to the smallest at the first k:
    # the strongest effect first. No finetuning is the scale, so it comes last.
    first = shots[0]
    ranked = strongest_first({label: lost([model, *arms][j + 1], [model, *arms][j], first)[0]
                              for j, (label, _) in enumerate(STEPS)})
    handles, labels = ax.get_legend_handles_labels()
    handles, labels = ordered_legend(handles, labels, [*ranked, BASE_LABEL])
    ax.legend(handles, labels, frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(pad=0.4)
    out = figure_path(f"anonymization-steps-elo-{tag}.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".pdf"), facecolor=SURFACE)
    out.with_suffix(".caption.txt").write_text(
        f"Elo lost by the 9B model ({model}) when text is removed from the prompt on the same BeyondArena "
        f"classification episodes ({benchmark}), one joint Elo fit with the tabular baselines over every (model, k) pair, 95% "
        f"dataset-bootstrap intervals ({args.bootstrap} replicates). Left bar per k: the Elo lost by removing the "
        "column and target names, then the categorical values and class names; the two steps reach the cost of "
        f"removing all text, whose interval is drawn. Right bar: the finetuned model minus the untrained model ({base}) "
        "with all text kept.\n" + "\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
