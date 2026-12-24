#!/usr/bin/env python
"""Target selection and training source of the 1k-table SFT corpus, for the paper.

Seven 9B runs, each 1,000 episodes (one optimizer step each) and scored at the
last step on the 64k renders. Five share the 1,000 T4 tables of the 1k rung and
change only the target column (``tabgym/data/t4/target_audit.py arms``): the
TabuLa scorer's choice (the reference, which the ladder uses), a random
eligible column, Gemini's choice, and the eligible column that a 5-fold XGBoost
on the other columns predicts best or worst. Two take 340 tables in three
passes: the first 340 tables of the same corpus (the reference) and 340
curated OpenML and Kaggle tables.

Five more 9B runs repeat the five target rules on the 64k rung (about 64,000
T4 tables, one prompt each), with that rung's TabuLa-scorer run as reference.
The differences figure puts the 1k rung (left) and the 64k rung (right) side by side.

Elo is the paper's 64k fit (``support_bagging_elo.paper_frame``): one joint
fit over every rated player, the arms entered as further players, pooled over
k=4, 8, 16 and 32. The fit is made on the three suites
pooled and on each suite alone; a dot is an arm's rating minus its
reference's, taken inside each bootstrap replicate. ROC AUC differences
(binary AUC, macro one-vs-rest on multiclass tables, splits averaged to one
value per dataset, then the mean over the same shots) go to the table only.

Usage: python figures/plot_training_data_arms.py [--bootstrap 1000]
Writes results/figures/aggregate/training-recipe/training-data-arms-aggregate.{png,pdf}
(the differences) and training-data-arms-elo-vs-k-aggregate.{png,pdf} (the pooled
ratings at each k, a run drawn at a k only where it has that k on all three
suites), their caption files, results/aggregations/training-data-arms/
{elo,elo-by-k,auc}.csv and results/training-data-arms.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tools.audit_final_matrix import load_results
from figures.figure_paths import output_path
from figures.paper_style import SMALL, column_size, paper_fonts, text_size
from figures.plot_elo_dotplot import GRID, INK, MUTED
from figures.plot_elo_vs_k import ARM_SEPARATOR
from tools.support_bagging_elo import ARM, paper_frame
from tabgym.leaderboard.rating_table import elo_bootstrap, protocol_scores
from figures.plot_baseline_leaderboard import ELO_ANCHOR_MODELS

SURFACE = "white"
#: Shots of the pooled differences and of the Elo-vs-k figure; a run enters a
#: k only where it has that k on all three suites.
SHOTS = CURVE_SHOTS = (4, 8, 16, 32)
#: One colour per run of the Elo-vs-k figure. The target runs keep their colours of the
#: differences figure; the source runs use colours that figure does not use, and the
#: 1,000-table run (the TabuLa scorer, the reference of the differences figure) is the ink line.
COLORS = {
    "qwen35-9b-target-scorer-1000-episodes-dbd7da95af554e": INK,
    "qwen35-9b-target-most-learnable-1000-episodes-df422ad49dd656": "tab:blue",
    "qwen35-9b-target-random-1000-episodes-5ddd90c48da3f9": "tab:green",
    "qwen35-9b-target-judge-1000-episodes-4a6b8def32c58e": "tab:orange",
    "qwen35-9b-target-least-learnable-1000-episodes-11a82a463ff20e": "tab:red",
    "qwen35-9b-data-source-t4-340-1000-episodes-8d1616a58abf6c": "tab:purple",
    "qwen35-9b-data-source-curated-1000-episodes-572ae344a3704d": "tab:brown",
}
REFERENCE_BASELINE = ("tabpfnv3p5", "TabPFN v3.5")
TARGET = {
    "qwen35-9b-target-scorer-1000-episodes-dbd7da95af554e": "TabuLa scorer",
    "qwen35-9b-target-most-learnable-1000-episodes-df422ad49dd656": "Most predictable",
    "qwen35-9b-target-random-1000-episodes-5ddd90c48da3f9": "Random eligible",
    "qwen35-9b-target-judge-1000-episodes-4a6b8def32c58e": "Gemini judge",
    "qwen35-9b-target-least-learnable-1000-episodes-11a82a463ff20e": "Least predictable",
}
#: The same five target rules on the 64k rung (64k T4 tables, one prompt each); the
#: right panel of the differences figure.
TARGET_64K = {
    "qwen35-9b-target-64k-scorer-63986-episodes-d754774abc24e8": "TabuLa scorer",
    "qwen35-9b-target-64k-most-learnable-63983-episodes-534a59441be690": "Most predictable",
    "qwen35-9b-target-64k-random-63984-episodes-507b010338f060": "Random eligible",
    "qwen35-9b-target-64k-judge-63983-episodes-d8c3b735e019e0": "Gemini judge",
    "qwen35-9b-target-64k-least-learnable-63985-episodes-f15936c8605608": "Least predictable",
}
SOURCE = {
    "qwen35-9b-data-source-t4-340-1000-episodes-8d1616a58abf6c": "3×340 T4 tables",
    "qwen35-9b-data-source-curated-1000-episodes-572ae344a3704d": "3×340 curated tables",
    "qwen35-9b-target-scorer-1000-episodes-dbd7da95af554e": "1,000 T4 tables",
}
#: (panel title, rows, reference model); the reference is the first row of each dict.
PANELS = (("Target column", TARGET), ("Training tables", SOURCE), ("Target column, 64k tables", TARGET_64K))
#: Panels of the Elo-vs-k figure, and of the differences figure with their titles.
#: The target rules at 1k are in the differences figure and the paper's target table, so the
#: Elo-vs-k figure shows only the training-tables question.
VS_K_PANELS = PANELS[1:2]
#: One Tableau colour per target rule, the same in both panels of the differences figure.
RULE_COLORS = {"Most predictable": "tab:blue", "Random eligible": "tab:green",
               "Gemini judge": "tab:orange", "Least predictable": "tab:red"}
DIFF_PANELS = (("1k training tables", TARGET), ("64k training tables", TARGET_64K))
#: Fit name, legend label, colour, marker; a fixed order, since these are not models.
FITS = (("aggregate", "Three suites pooled", INK, "D"),
        ("beyondarena", "BeyondArena", "#2a78d6", "o"),
        ("strable", "STRABLE", "#eb6834", "s"),
        ("multabench", "MulTaBench", "#1baf7a", "^"))
AUC_METRICS = {"binary": "roc_auc", "multiclass": "macro_ovr_roc_auc"}


def arm(model: str) -> str:
    return f"{model}{ARM_SEPARATOR}{ARM}"


ARMS = tuple(dict.fromkeys((*TARGET, *SOURCE, *TARGET_64K)))
NAMES = {**TARGET_64K, **TARGET, **SOURCE}


def elo_contrasts(raw: pd.DataFrame, results: Path, replicates: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The paired differences of every fit, and the per-k ratings of the pooled fit."""

    rows, curves = [], []
    for benchmark, *_ in FITS:
        frame, rated = paper_frame(results, benchmark, loaded=raw)
        present = set(frame["model"].astype(str))
        missing = [m for m in ARMS if arm(m) not in present]
        if missing:
            raise SystemExit(f"{benchmark}: no 64k cells for {missing}")
        players = tuple(dict.fromkeys((*rated, *map(arm, ARMS))))
        fit = elo_bootstrap(frame, shots=CURVE_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=benchmark,
                            scope="classification", models=players, pooled=True, pooled_shots=SHOTS, absolute=True,
                            replicates=replicates)
        table = fit.table()
        point = table[table["shot"].astype(str).eq("all")].set_index("model")
        if benchmark == "aggregate":
            names = {arm(m): m for m in ARMS} | {REFERENCE_BASELINE[0]: REFERENCE_BASELINE[0]}
            per_k = table[table["model"].isin(names) & ~table["shot"].astype(str).eq("all")]
            curves.append(per_k.assign(model=per_k["model"].map(names))[["model", "shot", "elo", "elo_lo", "elo_hi"]])
        for _, panel in PANELS:
            reference = next(iter(panel))
            contrasts = fit.contrasts(reference=arm(reference))
            contrasts = contrasts[contrasts["shot"].astype(str).eq("all")].set_index("model")
            for model in list(panel)[1:]:
                c = contrasts.loc[arm(model)]
                rows.append({"fit": benchmark, "reference": reference, "model": model,
                             "delta": c["delta"], "lo": c["lo"], "hi": c["hi"],
                             "share_positive": c["share_positive"],
                             "elo": point.loc[arm(model), "elo"],
                             "reference_elo": point.loc[arm(reference), "elo"]})
        print(f"{benchmark}: fitted", flush=True)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def auc_contrasts(raw: pd.DataFrame, results: Path, replicates: int = 2000) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for benchmark, *_ in FITS[1:]:
        frame, _ = paper_frame(results, benchmark, loaded=raw)
        players = [arm(m) for m in ARMS]
        scores = pd.concat([protocol_scores(frame[frame["class_kind"].eq(kind)], benchmark=benchmark,
                                            shots=SHOTS, models=players, metric=metric)
                            for kind, metric in AUC_METRICS.items()], ignore_index=True)
        # One value per dataset: its splits averaged, then the mean over the shots.
        per_dataset = (scores.groupby(["model", "dataset_group", "shot"])["value"].mean()
                       .groupby(["model", "dataset_group"]).mean().unstack("model"))
        for _, panel in PANELS:
            reference = next(iter(panel))
            for model in list(panel)[1:]:
                pair = per_dataset[[arm(model), arm(reference)]].dropna()
                diff = (pair[arm(model)] - pair[arm(reference)]).to_numpy() * 100
                draws = diff[rng.integers(0, diff.size, size=(replicates, diff.size))].mean(axis=1)
                rows.append({"fit": benchmark, "reference": reference, "model": model,
                             "delta": diff.mean(), "lo": np.quantile(draws, 0.025),
                             "hi": np.quantile(draws, 0.975), "datasets": diff.size,
                             "auc": pair[arm(model)].mean(), "reference_auc": pair[arm(reference)].mean()})
    return pd.DataFrame(rows)


def draw(elo: pd.DataFrame, output: Path, dpi: int) -> None:
    """The target-column question, the fit over the three suites pooled only: the 1k
    rung on the left, the 64k rung on the right, each against its own TabuLa-scorer run.

    The rows of both panels follow the order of the 1k differences, strongest at the top.
    The training-tables question is in the per-k figure and the AUC table, not here.
    """

    paper_fonts()
    fig, axes = plt.subplots(1, len(DIFF_PANELS), figsize=text_size(1.45), sharey=True, sharex=True,
                             gridspec_kw={"wspace": 0.55})
    fig.patch.set_facecolor(SURFACE)
    pooled = elo[elo["fit"].eq("aggregate")]
    first = DIFF_PANELS[0][1]
    first_sub = pooled[pooled["reference"].eq(next(iter(first)))].set_index("model")
    order_labels = [first[m] for m in sorted(list(first)[1:], key=lambda m: (-first_sub.loc[m, "delta"], first[m]))]
    for ax, (title, panel) in zip(axes, DIFF_PANELS):
        reference = next(iter(panel))
        sub = pooled[pooled["reference"].eq(reference)].set_index("model")
        by_label = {label: model for model, label in panel.items()}
        for y, label in enumerate(reversed(order_labels)):
            r = sub.loc[by_label[label]]
            color = RULE_COLORS[label]
            ax.errorbar([r["delta"]], [y], xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]],
                        fmt="D", ms=4.5, color=color, mec=color,
                        mfc=color if (r["lo"] > 0 or r["hi"] < 0) else SURFACE, mew=1.2,
                        lw=1.6, capsize=0, zorder=3)
            ax.text(1.02, y, f"{r['delta']:+.0f} [{r['lo']:+.0f}, {r['hi']:+.0f}]",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=SMALL - 0.5, color=color)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        ax.set_yticks(range(len(order_labels)))
        ax.set_yticklabels(list(reversed(order_labels)))
        ax.set_ylim(-0.6, len(order_labels) - 0.4)
        ax.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
        ax.set_xlabel("Elo Difference From the TabuLa Scorer's Target")
        ax.grid(True, axis="x", color=GRID, lw=0.5)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        ax.tick_params(axis="y", colors=INK, length=0)
    fig.savefig(output, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def draw_vs_k(curves: pd.DataFrame, output: Path, dpi: int) -> None:
    """Pooled Elo against k, one panel per question; TabPFN v3.5 dashed for scale."""

    paper_fonts()
    fig, axes = plt.subplots(1, len(VS_K_PANELS), figsize=column_size(2.6), sharey=True, squeeze=False)
    axes = axes[0]
    fig.patch.set_facecolor(SURFACE)
    curves = curves.assign(shot=curves["shot"].astype(int))
    for ax, (title, panel) in zip(axes, VS_K_PANELS):
        reference = next(iter(panel))
        at4 = curves[curves["shot"].eq(4)].set_index("model")["elo"]
        # Legend strongest first at k=4.
        order = sorted(panel, key=lambda m: (-at4.get(m, -np.inf), panel[m]))
        handles = []
        for model in order:
            line = curves[curves["model"].eq(model)].sort_values("shot")
            width = 2.0 if model == reference else 1.3
            (h,) = ax.plot(line["shot"], line["elo"], color=COLORS[model], lw=width, marker="o", ms=2.8,
                           label=panel[model], zorder=3 if model == reference else 2)
            handles.append(h)
        base = curves[curves["model"].eq(REFERENCE_BASELINE[0])].sort_values("shot")
        (h,) = ax.plot(base["shot"], base["elo"], color=MUTED, lw=1.0, ls="--", label=REFERENCE_BASELINE[1])
        handles.append(h)
        ax.set_xscale("log", base=2)
        ax.set_xticks(CURVE_SHOTS)
        ax.set_xticklabels([str(k) for k in CURVE_SHOTS])
        ax.minorticks_off()
        ax.set_xlabel("Number of Labeled Examples")
        if len(VS_K_PANELS) > 1:
            ax.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        # Below the axes, filled row by row so the reading order stays strongest first.
        ncol = 2
        rows = -(-len(handles) // ncol)
        column_major = [handles[r * ncol + c] for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]
        ax.legend(handles=column_major, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=ncol,
                  frameon=False, fontsize=SMALL - 0.5, handlelength=1.6, columnspacing=1.0)
    axes[0].set_ylabel("Elo, Three Suites Pooled")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(output, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption_vs_k(curves: pd.DataFrame, replicates: int) -> str:
    width = ((curves["elo_hi"] - curves["elo_lo"]) / 2)[curves["model"].isin(ARMS)].median()
    missing = sorted(NAMES[m] for m in ARMS
                     if not curves[curves["model"].eq(m) & curves["shot"].astype(int).eq(32)].shape[0])
    note = (f" Not yet scored at k=32 on all three suites: {', '.join(missing)}." if missing else "")
    return ("The runs of the training-data arms figure: Elo against k in the paper's joint 64k fit over the "
            "three suites pooled, one fit over every (model, k) pair, with the runs as extra players: 340 curated tables, "
            "the first 340 T4 tables and the 1,000 T4 tables (the scorer run). Dashed: TabPFN v3.5. The median 95% half-interval of a run's rating is "
            f"{width:.0f} Elo ({replicates} bootstrap replicates of the datasets); the paired differences of "
            "the other figure are tighter, since two runs share the same games." + note)


def fmt(r, digits: int = 0) -> str:
    return f"{r['delta']:+.{digits}f} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def report(elo: pd.DataFrame, auc: pd.DataFrame, replicates: int) -> str:
    names = NAMES
    lines = ["# Target selection and training source of the 1k corpus", "",
             "Generated by `figures/plot_training_data_arms.py`. 9B, 1,000 episodes, last step, 64k renders. "
             f"Elo: the paper's absolute 64k fit (every (model, k) pair a player) with the arms as players, averaged over k={', '.join(map(str, SHOTS))}; "
             f"paired difference inside each of {replicates} dataset-bootstrap replicates. ROC AUC in points x100, "
             "per-dataset mean over the same shots, bootstrap over datasets.", ""]
    for title, panel in PANELS:
        reference = next(iter(panel))
        lines += [f"## {title}: difference from {panel[reference]}", "",
                  "| arm | " + " | ".join(f"Elo {label}" for _, label, *_ in FITS) + " | "
                  + " | ".join(f"AUC {label}" for _, label, *_ in FITS[1:]) + " |",
                  "|---" * (len(FITS) * 2) + "|"]
        for model in list(panel)[1:]:
            e = [fmt(elo[(elo["fit"] == f) & (elo["reference"] == reference) & (elo["model"] == model)].iloc[0])
                 for f, *_ in FITS]
            a = [fmt(auc[(auc["fit"] == f) & (auc["reference"] == reference) & (auc["model"] == model)].iloc[0], 1)
                 for f, *_ in FITS[1:]]
            lines.append(f"| {names[model]} | " + " | ".join(e + a) + " |")
        lines.append("")
    return "\n".join(lines)


def caption(elo: pd.DataFrame, replicates: int) -> str:
    return ("9B model, scored at the last step on the 64k renders. Left: the 1,000 T4 tables of the 1k rung "
            "with a different target column, against the TabuLa scorer's choice. Right: the same five target "
            "rules on the 64k T4 tables of the 64k rung, against that rung's TabuLa-scorer run. Diamonds: Elo minus the reference's in "
            "the paper's joint 64k fit over the three suites pooled, with the runs as extra players, pooled over "
            f"k={', '.join(map(str, SHOTS))}. Bars and labels: 95% intervals of the paired difference over {replicates} bootstrap "
            "replicates of the datasets; a filled diamond excludes zero. Rows are ordered by the difference.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--redraw", action="store_true",
                        help="draw from the CSVs of the last fit instead of fitting again")
    args = parser.parse_args()
    output = output_path(args.output, "training-data-arms-aggregate.png", args.results)
    out = args.results / "aggregations" / "training-data-arms"
    if args.redraw:
        elo, auc = pd.read_csv(out / "elo.csv"), pd.read_csv(out / "auc.csv")
        curves = pd.read_csv(out / "elo-by-k.csv")
    else:
        raw = load_results(args.results)
        elo, curves = elo_contrasts(raw, args.results, args.bootstrap)
        auc = auc_contrasts(raw, args.results)
        out.mkdir(parents=True, exist_ok=True)
        elo.to_csv(out / "elo.csv", index=False)
        auc.to_csv(out / "auc.csv", index=False)
        curves.to_csv(out / "elo-by-k.csv", index=False)
    text = report(elo, auc, args.bootstrap)
    (args.results / "training-data-arms.md").write_text(text + "\n")
    draw(elo, output, args.dpi)
    output.with_suffix(".caption.txt").write_text(caption(elo, args.bootstrap) + "\n")
    by_k = output_path(None, "training-data-arms-elo-vs-k-aggregate.png", args.results)
    draw_vs_k(curves, by_k, args.dpi)
    by_k.with_suffix(".caption.txt").write_text(caption_vs_k(curves, args.bootstrap) + "\n")
    print(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
