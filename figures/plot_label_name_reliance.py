"""Class-name reliance on MulTaBench product-sentiment, by model and support size.

Upstream ``mt-product-sentiment`` swaps the class names "Positive" and "No
Sentiment" against the tweets (upstream data and MachineHack's code book), so in
the predictions scored before ``tabgym/data/label_corrections.py`` the class
names and the labeled support rows point in opposite directions. The
correction renders the same episodes again with the right names, so every
query has a swapped and a corrected prediction from the same model.

A model that follows the support rows moves probability to "No Sentiment"
when a query tweet holds positive words; a model that follows the class names
moves it to "Positive". The left panel plots that net shift on the swapped
render, divided by the shift of a model that puts all its probability on the
class that the names give: +1 follows the names, -1 follows the rows. The
right panel plots the macro one-vs-rest ROC AUC that the swap costs, the
corrected AUC minus the swapped AUC on the same queries. The bands are 95%
bootstrap intervals over queries, drawn within each fold and paired across
the two renders.

``extract`` writes the small per-query CSV the figure reads, from evaluation
``predictions.jsonl`` files (Qwen ladder runs) and ``episode-llm`` JSON files
(Gemini, whose query rows come from the rendered corpus its file names).
``--names corrected`` writes the corrected predictions to their own CSV:

    python figures/plot_label_name_reliance.py extract --qwen 27B:32=<predictions.jsonl> ... \
        --gemini 4=<episode-llm.json> ...
    python figures/plot_label_name_reliance.py extract --names corrected --qwen ... --gemini ...
    python figures/plot_label_name_reliance.py plot
"""

from __future__ import annotations

from tabgym.core.artifacts import list_shards, open_shard_text

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType text in PDF figures, no Type 3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from figures.figure_paths import figure_path, output_path
from figures.paper_style import paper_fonts, text_size
from figures.plot_scale_ladder import INK, MUTED, SURFACE, _finish, _style

TABLE = "mt-product-sentiment"
CLASSES = ("Cannot Say", "Negative", "No Sentiment", "Positive")
CSV = figure_path("product-sentiment-name-reliance.csv")
CSV_CORRECTED = figure_path("product-sentiment-name-reliance-corrected.csv")
#: The names that the upstream render puts on the true classes.
NAME_SWAP = {"Positive": "No Sentiment", "No Sentiment": "Positive"}
DRAWS = 2000
TASKS = Path("results/corpora/multabench-core/tasks")
POSITIVE_WORDS = re.compile(
    r"\b(?:love|awesome|great|cool|amazing|excited|best|fun|yay|nice|happy|thanks|woot|hooray)\b")
#: Qwen sizes from light to dark, Gemini in a separate hue.
COLORS = {"Qwen 3.5 2B": "#9ecae1", "Qwen 3.5 4B": "#4a98c9", "Qwen 3.5 9B": "#1764ab",
          "Qwen 3.5 27B": "#08306b", "Gemini 3.8 Flash": "#d9480f"}
#: Drawn thin and dashed: an untuned API model, not a rung of the size ladder.
REFERENCE = "Gemini 3.8 Flash"


def _rows(model, k, records):
    for table_id, row_id, gold, probabilities in records:
        if table_id.startswith(TABLE):
            yield {"model": model, "k": k, "table_id": table_id, "query_row_id": row_id, "gold": gold,
                   **{f"p_{c}": float(probabilities.get(c, 0.0)) for c in CLASSES}}


def extract(args) -> None:
    rows = []
    for spec in args.qwen:
        size_k, path = spec.split("=", 1)
        size, k = size_k.split(":")
        with open(path) as handle:
            records = [json.loads(line) for line in handle if TABLE in line]
        rows += _rows(f"Qwen 3.5 {size}", int(k), ((r["table_id"], r["query_row_id"], r["gold_label"],
                                                     r["probabilities_by_label"]) for r in records))
    for spec in args.gemini:
        k, path = spec.split("=", 1)
        payload = json.loads(Path(path).read_text())
        episodes = {}
        for rendered in list_shards(payload["episode_dir"], "*.jsonl"):
            with open_shard_text(rendered) as handle:
                for line in handle:
                    if TABLE in line[:20000]:
                        source = json.loads(line)["source_episode"]
                        episodes[source["episode_id"]] = (source["table_id"], source["query_row_id"])
        predictions = [p for p in payload["predictions"] if p["table_id"].startswith(TABLE)]
        rows += _rows("Gemini 3.8 Flash", int(k), ((*episodes[p["episode_id"]], p["gold"], p["probabilities"])
                                                   for p in predictions))
    frame = pd.DataFrame(rows).sort_values(["model", "k", "table_id", "query_row_id"])
    target = CSV_CORRECTED if args.names == "corrected" else CSV
    frame.to_csv(target, index=False, float_format="%.4f")
    print(f"{target}: {len(frame)} rows, {frame.groupby(['model', 'k']).ngroups} (model, k) cells")


def _positive_words() -> dict[tuple[str, str], bool]:
    flags = {}
    for path in sorted(TASKS.glob(f"{TABLE}-f*.parquet")):
        frame = pd.read_parquet(path).reset_index(drop=True)
        for index, text in frame["Product_Description"].items():
            flags[(path.stem, f"r{index}")] = bool(POSITIVE_WORDS.search(str(text).lower()))
    return flags


def _macro_auc(gold: np.ndarray, probs: np.ndarray) -> float:
    """Macro one-vs-rest ROC AUC from ranks, fast enough for the bootstrap."""

    values = []
    for i in range(probs.shape[1]):
        positive = gold == i
        n_pos, n_neg = int(positive.sum()), int((~positive).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(probs[:, i])
        values.append((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(values))


def _normalized(frame: pd.DataFrame, suffix: str = "") -> np.ndarray:
    probs = frame[[f"p_{c}{suffix}" for c in CLASSES]].to_numpy()
    return probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)


def _net_shift(scores: np.ndarray, positive: np.ndarray) -> float:
    """Mean score on positive-word queries minus the mean score on the other queries."""

    return float(scores[positive].mean() - scores[~positive].mean())


def _draws(fold: np.ndarray, rng) -> list[np.ndarray]:
    """Bootstrap row indices, drawn within each fold."""

    groups = [np.flatnonzero(fold == f) for f in np.unique(fold)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(DRAWS)]


def _interval(values) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def summarize(swapped: pd.DataFrame, corrected: pd.DataFrame) -> pd.DataFrame:
    """One row per model and k: name reliance on the swapped render and the AUC the swap costs."""

    flags = _positive_words()
    key = ["model", "k", "table_id", "query_row_id"]
    paired = swapped.merge(corrected, on=key, suffixes=("", "_fixed"), how="left")
    up, down = CLASSES.index("Positive"), CLASSES.index("No Sentiment")
    rng = np.random.default_rng(0)
    out = []
    for (model, k), cell in paired.groupby(["model", "k"]):
        cell = cell.sort_values(["table_id", "query_row_id"]).reset_index(drop=True)
        probs = _normalized(cell)
        gold = cell["gold"].map(CLASSES.index).to_numpy()
        positive = np.array([flags[pair] for pair in zip(cell["table_id"], cell["query_row_id"])])
        scores = probs[:, up] - probs[:, down]
        # The shift of a model that puts all its probability on the class that the swapped names give.
        names = np.array([CLASSES.index(NAME_SWAP.get(c, c)) for c in cell["gold"]])
        scale = _net_shift((names == up).astype(float) - (names == down), positive)
        draws = _draws(cell["table_id"].to_numpy(), rng)
        reliance = [_net_shift(scores[d], positive[d]) / scale for d in draws]
        row = {"model": model, "k": int(k), "queries": len(cell),
               "reliance": _net_shift(scores, positive) / scale,
               "reliance_lo": _interval(reliance)[0], "reliance_hi": _interval(reliance)[1],
               "auc_swapped": _macro_auc(gold, probs)}
        if cell["gold_fixed"].notna().all():
            fixed = _normalized(cell, "_fixed")
            fixed_gold = cell["gold_fixed"].map(CLASSES.index).to_numpy()
            row["auc_corrected"] = _macro_auc(fixed_gold, fixed)
            cost = [_macro_auc(fixed_gold[d], fixed[d]) - _macro_auc(gold[d], probs[d]) for d in draws]
            row.update(auc_cost=row["auc_corrected"] - row["auc_swapped"],
                       auc_cost_lo=_interval(cost)[0], auc_cost_hi=_interval(cost)[1])
        out.append(row)
    return pd.DataFrame(out)


def _position(k: int) -> float:
    return float(np.log2(k))


def _end_labels(ax, ends) -> None:
    """Each curve's name at its right end, stacked so no two names touch."""

    low, high = ax.get_ylim()
    gap = 0.065 * (high - low)
    labels_at = []
    ends = sorted(ends)
    for value, *_ in ends:
        labels_at.append(value if not labels_at or value - labels_at[-1] >= gap else labels_at[-1] + gap)
    # A stack pushed past the top of the axes moves down as a whole; one below the bottom moves up.
    overflow = max(0.0, labels_at[-1] - (high - gap / 2)) if labels_at else 0.0
    underflow = max(0.0, (low + gap / 2) - (labels_at[0] - overflow)) if labels_at else 0.0
    for y, (_, x, model, color) in zip(labels_at, ends):
        ax.annotate(model, (x, y - overflow + underflow), xytext=(5, 0), textcoords="offset points", color=color,
                    fontsize=7, va="center", ha="left", fontweight="bold")


def plot(args) -> None:
    summary = summarize(pd.read_csv(CSV), pd.read_csv(CSV_CORRECTED))
    summary = summary[summary["k"] > 0]
    shots = sorted(summary["k"].unique())
    # Drawn at the manuscript's text width with print fonts, so the PDF twin goes in unscaled.
    paper_fonts()
    fig, axes = plt.subplots(1, 2, figsize=text_size(2.4), facecolor=SURFACE)
    panels = (("reliance", "Reliance on Class Names"), ("auc_cost", "ROC AUC Lost to Swapped Names"))
    xs = [_position(k) for k in shots]
    for ax, (column, ylabel) in zip(axes, panels):
        _style(ax, xs, [str(k) for k in shots])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Number of Labeled Examples", fontsize=8, color=INK)
        ax.set_ylabel(ylabel, fontsize=8, color=INK)
        ax.axhline(0, color=MUTED, linewidth=0.9, zorder=1)
        if column == "reliance":
            for value, text, va, offset in ((1.0, "Follows the class names", "bottom", 3),
                                            (-1.0, "Follows the labeled examples", "top", -3)):
                ax.axhline(value, color=INK, linewidth=1.0, linestyle=(0, (5, 3)), zorder=2)
                # At the right end, where no curve comes near the two bounds.
                ax.annotate(text, (xs[-1], value), xytext=(0, offset), textcoords="offset points", color=INK,
                            fontsize=7, va=va, ha="right")
        ends = []
        for model, color in COLORS.items():
            cell = summary[(summary["model"] == model) & summary[column].notna()].sort_values("k")
            if cell.empty:
                continue
            px = [_position(k) for k in cell["k"]]
            reference = model == REFERENCE
            ax.fill_between(px, cell[f"{column}_lo"], cell[f"{column}_hi"], color=color, alpha=0.10 if reference
                            else 0.16, linewidth=0, zorder=2)
            ax.plot(px, cell[column], color=color, linewidth=1.0 if reference else 1.5,
                    linestyle=(0, (4, 2)) if reference else "-", marker="o", markersize=2.5 if reference else 3,
                    markeredgewidth=0, zorder=3)
            ends.append((float(cell[column].iloc[-1]), px[-1], model, color))
        ax.set_xlim(xs[0] - 0.3, xs[-1] + 2.3)
        if column == "reliance":
            ax.set_ylim(-1.2, 1.4)
        ax.margins(y=0.08)
        _end_labels(ax, ends)
    _finish(fig, [], None)
    fig.savefig(args.output, dpi=200, facecolor=SURFACE)
    fig.savefig(args.output.with_suffix(".pdf"), facecolor=SURFACE)
    summary.to_csv(args.output.with_suffix(".summary.csv"), index=False, float_format="%.4f")
    args.output.with_suffix(".caption.txt").write_text(caption(summary) + "\n")
    print(args.output)


def caption(summary: pd.DataFrame) -> str:
    words = POSITIVE_WORDS.pattern.split("(?:")[1].split(")")[0].replace("|", ", ")
    parts = [f"MulTaBench {TABLE} (5 folds, 530 test queries per model and k). The upstream class names "
             f"\"Positive\" and \"No Sentiment\" are swapped against the tweets, so on the upstream render the "
             f"names and the labeled support rows disagree on those two classes; the corrected render shows the "
             f"same episodes with the right names."]
    parts.append(f"Left, on the swapped render: the mean probability of \"Positive\" on query tweets that hold a "
                 f"positive word ({words}) minus that on the other queries, less the same difference for "
                 f"\"No Sentiment\", divided by the same quantity for a model that puts all its probability on the "
                 f"class that the names give. At +1 the model follows the names; at -1 it follows the support rows.")
    parts.append("Right: the corrected render's macro one-vs-rest ROC AUC minus the swapped render's, on the same "
                 "queries; above 0 the wrong names cost accuracy.")
    parts.append("Bands are 95% bootstrap intervals over queries, drawn within each fold and paired across the "
                 f"two renders ({DRAWS} draws). One table only.")
    parts.append("The Qwen 3.5 curves are the plain 256k-table SFT checkpoints of the model-size ladder, scored "
                 "under the 65,536-token render; Gemini 3.8 Flash (dashed) is the untuned API model with elicited "
                 "JSON probabilities on the standard render, and its two renders are separate API calls.")
    missing = [f"{m} at k={k}" for m in COLORS for k in sorted(summary["k"].unique())
               if summary[(summary.model == m) & (summary.k == k)].empty]
    if missing:
        parts.append("No swapped-render predictions are available for " + "; ".join(missing) + ".")
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pull = commands.add_parser("extract")
    pull.add_argument("--qwen", nargs="*", default=[], help="SIZE:K=predictions.jsonl")
    pull.add_argument("--gemini", nargs="*", default=[], help="K=episode-llm classification JSON")
    pull.add_argument("--names", choices=("swapped", "corrected"), default="swapped",
                      help="which render the predictions come from; each has its own CSV")
    draw = commands.add_parser("plot")
    draw.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "plot":
        args.output = output_path(args.output, "product-sentiment-name-reliance.png")
    extract(args) if args.command == "extract" else plot(args)


if __name__ == "__main__":
    main()
