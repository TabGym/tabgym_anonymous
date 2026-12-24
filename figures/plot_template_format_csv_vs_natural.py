"""Absolute classification Elo against k for the natural-v2 and CSV templates, at one checkpoint.

The two models are the Qwen3.5-2B max-k runs of the template screen: training-37ef11cd
(natural-v2 prompts) and training-5219f986 (the same prompts as one CSV table,
``tabgym/prompting/csv_template.py``), each after the same number of training tables.
The ratings are the absolute Elo of the clean-data explorer export
(``tools/export_clean_explorer.py --bootstrap N``), from the aggregate fit, with the export's
95% bootstrap interval as a band. TabPFN v3.5 is the dashed reference. One panel shows the
semantic tables (tables with text columns) and one shows the numeric tables.

Usage:
    python figures/plot_template_format_csv_vs_natural.py --export DIR [--tables 500]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.figure_paths import figure_path
from figures.legend_order import strongest_first
from figures.paper_style import paper_fonts, text_size

#: dataset split of the aggregate fit -> panel title
PANELS = (("text", "Semantic tables"), ("no-text", "Numeric tables"))
#: model id pattern -> (legend name, colour)
MODELS = {
    "qwen35-2b-maxk512-262k-nested-wsds-{tables}-tables-37ef11cd": ("Verbose", "tab:blue"),
    "qwen35-2b-maxk512-262k-csv-v1-nested-wsds-{tables}-tables-5219f986": ("CSV", "tab:orange"),
}
REFERENCE = ("tabpfnv3p5", "TabPFN v3.5", "tab:gray")


def ratings(export: Path, model: str) -> dict[tuple[str, int], tuple[float, float | None, float | None]]:
    """(split, k) -> (Elo, low, high) of the aggregate classification fit."""

    data = json.loads((export / "models" / f"{model}.json").read_text())
    return {(split, int(k)): (value, low, high)
            for suite, split, _name, k, value, low, high, kind in data["eloAbs"]
            if suite == "aggregate" and kind == "classification" and value is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True, help="a clean-explorer export with bootstrap intervals")
    parser.add_argument("--tables", type=int, default=500)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    models = {pattern.format(tables=args.tables): style for pattern, style in MODELS.items()}
    values = {model: ratings(args.export, model) for model in models}
    reference = ratings(args.export, REFERENCE[0])
    shots = sorted({k for table in values.values() for _, k in table})
    position = {k: i for i, k in enumerate(shots)}

    paper_fonts()
    fig, axes = plt.subplots(1, len(PANELS), figsize=text_size(2.3), sharey=False)
    handles = {}
    for ax, (suite, title) in zip(axes, PANELS):
        for model, (name, colour) in models.items():
            points = sorted((k, *values[model][(suite, k)]) for k in shots if (suite, k) in values[model])
            xs = [position[k] for k, *_ in points]
            (handles[model],) = ax.plot(xs, [p[1] for p in points], color=colour, marker="o", markersize=3, lw=1.4)
            if all(p[2] is not None for p in points):
                ax.fill_between(xs, [p[2] for p in points], [p[3] for p in points], color=colour, alpha=0.15, lw=0)
        ref = sorted((k, reference[(suite, k)][0]) for k in shots if (suite, k) in reference)
        (handles[REFERENCE[0]],) = ax.plot([position[k] for k, _ in ref], [v for _, v in ref],
                                           color=REFERENCE[2], ls="--", lw=1.0)
        ax.set_title(title)
        ax.set_xticks(range(len(shots)), [str(k) for k in shots])
        ax.tick_params(axis="x", labelsize=5.5)
        ax.set_xlabel("Number of Labeled Rows")
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Absolute Elo")
    at4 = {model: values[model].get((PANELS[0][0], 4), (None,))[0] for model in models}
    order = strongest_first(at4, extras=[REFERENCE[0]])
    names = {**{model: style[0] for model, style in models.items()}, REFERENCE[0]: REFERENCE[1]}
    fig.legend([handles[m] for m in order], [names[m] for m in order], loc="upper center", ncol=len(order),
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = figure_path(f"template-format-csv-vs-natural-{args.tables}-tables.pdf", args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(out)


if __name__ == "__main__":
    main()
