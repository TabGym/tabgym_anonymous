"""Wrong-names arm: how far each model follows the class names over the support rows.

The arm (``RenderingConfig.derange_class_names``) lists each class under the
name of the next class in sorted order and keeps the support rows, the symbols
and the gold answers, so names and rows point to different classes. It is
scored on the classification tables of BeyondArena, STRABLE and MulTaBench for
the 256k checkpoints of the model-size ladder, and each cell is paired with
the plain cell of the same checkpoint on the same episodes.

Two numbers per table:

- Reliance on the names, from the predictions of both cells on the same
  queries: of the queries that the plain cell answers correctly (top class),
  the share whose top class with the wrong names is the class that the names
  point to (the class listed under the query's true name). A model that
  ignores the names scores 0 and a model that follows them scores 1. The
  share pools the queries of a table set. On a binary table every changed
  answer lands on the named class, so the share cannot tell a name follower
  from a model that the conflict only confuses. Multiclass tables can: the
  control is the share that moves to one of the other wrong classes, per class.
- The ROC AUC that the wrong names cost: the plain cell's ROC AUC minus the
  arm's, from the two aggregations (binary ROC AUC, multiclass macro one-vs-rest
  ROC AUC, the same metric on every table so the suites pool).

Product-sentiment, whose names were corrected, enters the AUC cost but not the
reliance index, because its plain predictions can come from the old render.

The CSV marks each table's class names as "words" (every name holds a word of
two or more letters) or "codes" (numbers, single letters). Codes carry meaning
too (a rating, 1 for "fraudulent"), so the figure pools both. Each mean over
tables carries a 95% cluster bootstrap interval over datasets.

    python figures/plot_wrong_class_names.py extract
    python figures/plot_wrong_class_names.py elo
    python figures/plot_wrong_class_names.py plot
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from figures.figure_paths import REPO, figure_path, output_path
from figures.paper_style import paper_fonts, text_size
from figures.plot_label_name_reliance import _end_labels
from figures.plot_scale_ladder import MUTED, SURFACE, _finish, _style
from tabgym.data.label_corrections import LABEL_CORRECTIONS

SUITES = ("beyondarena", "strable", "multabench")
SHOTS = (0, 4, 8, 16, 32, 64)
#: Model label to (run directory under scale-end-v1/runs, checkpoint step or None for the final adapter).
#: The 27B is the k=512/k=900 continuation; the 2B k-mix-128 run stopped at step 202013, so its line
#: reads the last annealed checkpoint.
RUNS = {"Qwen 3.5 2B": ("tables-256k-kmix128-nested-wsds-qwen35-2b", 128000),
        "Qwen 3.5 4B": ("tables-256k-kmix128-nested-wsds-qwen35-4b", None),
        "Qwen 3.5 9B": ("tables-256k-kmix128", None),
        "Qwen 3.5 27B": ("tables-256k-kmix128-qwen35-27b-k256-continuation-k512-k900-batch2", None)}
#: The model label of each run in the result frame, for the Elo fit.
LABELS = {"Qwen 3.5 2B": "qwen35-2b-kmix128-nested-wsds-128000-tables-68d0f377",
          "Qwen 3.5 4B": "qwen35-4b-kmix128-nested-wsds-256000-tables-02433387",
          "Qwen 3.5 9B": "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac",
          "Qwen 3.5 27B": "qwen35-27b-k256cont-k512-k900-continuation-batch2-6000-steps-d763956d"}
COLORS = {"Qwen 3.5 2B": "tab:green", "Qwen 3.5 4B": "tab:orange", "Qwen 3.5 9B": "tab:red",
          "Qwen 3.5 27B": "tab:blue"}
TABLES = figure_path("wrong-class-names-tables.csv")
ELO = figure_path("wrong-class-names-elo.csv")
WORD = re.compile(r"[A-Za-z]{2,}")
DRAWS = 2000


def _artifact_root() -> Path:
    return Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts"))


def _benchmark(suite: str, k: int, arm: bool) -> str:
    """The plain or wrong-names benchmark of a suite: 2 shared draws at full context, k=0 at 64k."""

    name = "multabench-full" if suite == "multabench" else suite
    target = "real-target-v2" if suite == "strable" else "real-target"
    prefix = f"{name}-deranged-names" if arm else name
    return f"{prefix}-{target}-budget64k" if k == 0 else f"{prefix}-shared2-{target}-budget256k-cls"


def _cell(run: tuple[str, int | None], benchmark: str, k: int) -> Path:
    directory, step = run
    return Path("scale-end-v1/runs") / directory / "evaluations" / benchmark / (f"k{k}-step{step}" if step else f"k{k}")


def _x(k: int) -> float:
    return 1.0 if k == 0 else float(np.log2(k))


def _aggregation(cell: Path) -> dict | None:
    for root in (REPO / "results" / "aggregations", _artifact_root()):
        path = root / cell / "aggregation" / "aggregation.json"
        if path.exists():
            return json.loads(path.read_text())
    return None


def _auc(row: dict) -> float | None:
    metrics = row["metrics"]
    value = metrics.get("roc_auc") if row["protocol_kind"] == "binary" else metrics.get("macro_ovr_roc_auc")
    return None if value is None else float(value)


def _answers(predictions: Path) -> dict[tuple[str, str], tuple[str, str, str]]:
    """Per query: the top class, the class the wrong names point to, and the table's class-name kind."""

    out = {}
    with open(predictions) as handle:
        for line in handle:
            record = json.loads(line)
            probabilities = record["probabilities_by_label"]
            labels = sorted(probabilities)
            true = record["gold_label"]
            # The arm lists label i under the name of label i+1, so the query's true
            # name is shown next to the label before it.
            named = labels[(labels.index(true) - 1) % len(labels)]
            top = max(labels, key=lambda label: probabilities[label])
            kind = "words" if all(WORD.search(label) for label in labels) else "codes"
            out[(record["table_id"], record["episode_id"])] = (top, named, kind)
    return out


def _reliance(arm: Path, plain: Path) -> dict[str, dict]:
    """Per table: correct plain answers, how many of them follow the wrong names, and the class-name kind."""

    arm_answers, plain_answers = _answers(arm), _answers(plain)
    golds = _golds(plain)
    classes = _class_counts(plain)
    if set(arm_answers) - set(plain_answers):
        raise ValueError(f"{arm} has queries that {plain} does not score")
    out: dict[str, dict] = {}
    for key, (top, named, kind) in arm_answers.items():
        table = out.setdefault(key[0], {"correct": 0, "follows": 0, "other": 0, "classes": classes[key],
                                        "kind": kind})
        # Plain predictions of a table whose names were corrected can come from the
        # render with the old names; the AUC cost still pairs through the merged metrics.
        if any(key[0].startswith(f"{family}-") for family in LABEL_CORRECTIONS):
            continue
        if plain_answers[key][0] == golds[key]:
            table["correct"] += 1
            table["follows"] += top == named
            table["other"] += top not in (named, golds[key])
    return out


def _class_counts(predictions: Path) -> dict[tuple[str, str], int]:
    with open(predictions) as handle:
        return {(r["table_id"], r["episode_id"]): len(r["probabilities_by_label"]) for r in map(json.loads, handle)}


def _golds(predictions: Path) -> dict[tuple[str, str], str]:
    with open(predictions) as handle:
        return {(r["table_id"], r["episode_id"]): r["gold_label"] for r in map(json.loads, handle)}


def extract(args) -> None:
    rows, missing = [], []
    for model, run in RUNS.items():
        for suite in SUITES:
            for k in SHOTS:
                arm_cell = _cell(run, _benchmark(suite, k, True), k)
                plain_cell = _cell(run, _benchmark(suite, k, False), k)
                plain = _aggregation(plain_cell)
                arm = _aggregation(arm_cell)
                predictions = _artifact_root() / arm_cell / "predictions" / "predictions.jsonl"
                plain_predictions = _artifact_root() / plain_cell / "predictions" / "predictions.jsonl"
                if plain is None or arm is None or not predictions.exists() or not plain_predictions.exists():
                    missing.append(f"{model} {suite} k={k}")
                    continue
                reliance = _reliance(predictions, plain_predictions)
                plain_auc = {r["table_id"]: (_auc(r), r) for r in plain["table_metrics"]
                             if r["task_type"] == "classification"}
                for row in arm["table_metrics"]:
                    table = row["table_id"]
                    if row["task_type"] != "classification" or table not in plain_auc:
                        continue
                    before, reference = plain_auc[table]
                    after = _auc(row)
                    paired = reliance.get(table, {"correct": 0, "follows": 0, "other": 0, "classes": None,
                                                  "kind": None})
                    rows.append({"model": model, "suite": suite, "k": k, "table_id": table,
                                 "dataset": row["source_family_id"], "kind": paired["kind"],
                                 "protocol_kind": row["protocol_kind"], "queries": row["metrics"]["num_queries"],
                                 "auc_plain": before, "auc_wrong_names": after,
                                 "auc_cost": None if before is None or after is None else before - after,
                                 "classes": paired["classes"], "plain_correct": paired["correct"],
                                 "follows_names": paired["follows"], "moves_elsewhere": paired["other"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES, index=False, float_format="%.5f")
    print(f"{TABLES}: {len(frame)} rows")
    if missing:
        print("missing cells: " + "; ".join(missing))


def _reliance_index(frame: pd.DataFrame) -> float:
    """The pooled share of correct plain answers that move to the class the wrong names point to."""

    correct = frame["plain_correct"].sum()
    return float(frame["follows_names"].sum() / correct) if correct else float("nan")


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean per model, k and class-name kind, with a cluster bootstrap over datasets."""

    rng = np.random.default_rng(0)
    out = []
    frame = pd.concat([frame, frame.assign(kind="all")])
    multiclass = frame[(frame["classes"] > 2) & (frame["kind"] == "all")]
    for (model, k), cell in multiclass.groupby(["model", "k"]):
        correct = cell["plain_correct"].sum()
        out.append({"model": model, "k": int(k), "kind": "multiclass-control", "tables": len(cell),
                    "datasets": cell["dataset"].nunique(), "reliance": cell["follows_names"].sum() / correct,
                    "elsewhere_per_class": (cell["moves_elsewhere"] / (cell["classes"] - 2)).sum() / correct})
    for (model, k, kind), cell in frame.groupby(["model", "k", "kind"]):
        datasets = cell["dataset"].unique()
        by_dataset = {d: cell[cell["dataset"] == d] for d in datasets}
        row = {"model": model, "k": int(k), "kind": kind, "tables": len(cell), "datasets": len(datasets)}
        samples = [cell] + [pd.concat([by_dataset[d] for d in rng.choice(datasets, len(datasets))])
                            for _ in range(DRAWS)]
        for column, statistic in (("reliance", _reliance_index), ("auc_cost", lambda f: f["auc_cost"].mean())):
            values = [statistic(sample) for sample in samples]
            row[column] = float(values[0])
            row[f"{column}_lo"], row[f"{column}_hi"] = (float(v) for v in np.nanpercentile(values[1:], [2.5, 97.5]))
        out.append(row)
    return pd.DataFrame(out)


def elo(args) -> None:
    """Elo lost to wrong names, from one absolute fit with each model's wrong-names cells as a player.

    The players are the models of ``LABELS`` with the correct names and the same models with the
    wrong names, at every k of ``SHOTS``, on the classification tables of the three suites without
    the datasets of the memorization audit. Each table scores on its suite's protocol metric. The
    cost is the correct-names rating minus the wrong-names rating, taken inside each bootstrap
    replicate over datasets, so its interval keeps the correlation of the two ratings.
    """

    import figures.plot_elo_vs_k as P
    from tabgym.leaderboard.rating_table import BENCHMARK_PROTOCOLS, elo_bootstrap, protocol_family
    from tools.export_model_explorer import dataset_key, memorized_datasets

    frame = P.load_results(REPO / "results")
    frame = frame[frame["model"].astype(str).isin(LABELS.values()) & frame["task_type"].eq("classification")]
    labels = frame["benchmark"].astype(str)
    shot = pd.to_numeric(frame["shot"], errors="coerce")
    wanted = {(_benchmark(suite, k, arm).replace("multabench-full", "multabench"), k, arm)
              for suite in SUITES for k in SHOTS for arm in (False, True)}
    arm = labels.str.contains("-deranged-names-")
    keep = [(label, int(k), a) in wanted for label, k, a in zip(labels, shot.fillna(-1), arm)]
    frame = frame[keep]
    arm = arm[keep]
    frame = pd.concat([frame[~arm], frame[arm].assign(model=frame[arm]["model"].astype(str) + "|wrong")])
    known = {key for keys in memorized_datasets().values() for key in keys}
    group = frame["dataset_group"].where(frame["dataset_group"].notna(), frame["dataset"]).astype(str)
    frame = frame[~group.map(dataset_key).isin(known).to_numpy()]
    suite = frame["benchmark"].astype(str).str.extract(r"^(beyondarena|strable|multabench)")[0]
    protocol = [BENCHMARK_PROTOCOLS[protocol_family(s)].get(c) for s, c in zip(suite, frame["class_kind"])]
    frame = frame[frame["metric"].to_numpy() == np.array(protocol, dtype=object)].assign(benchmark="aggregate")
    counts = frame.groupby(["model", "shot"])["dataset"].nunique().unstack()
    print(counts.to_string())
    boot = elo_bootstrap(frame, shots=SHOTS, anchor_models=list(LABELS.values()), benchmark="aggregate",
                         scope="classification", pooled=False, replicates=DRAWS, absolute=True)
    rows = []
    for model, label in LABELS.items():
        contrast = boot.contrasts(reference=label)
        for _, row in contrast[contrast["model"].astype(str) == f"{label}|wrong"].iterrows():
            rows.append({"model": model, "k": int(row["shot"]), "elo_cost": -row["delta"],
                         "elo_cost_lo": -row["hi"], "elo_cost_hi": -row["lo"],
                         "tables": int(counts.loc[label, row["shot"]])})
    out = pd.DataFrame(rows)
    out.to_csv(ELO, index=False, float_format="%.1f")
    print(out.round(0).to_string(index=False))
    print(ELO)


def plot(args) -> None:
    frame = pd.read_csv(TABLES)
    summary = summarize(frame)
    words = summary[summary["kind"] == "all"]
    paper_fonts()
    fig, axes = plt.subplots(1, 2, figsize=text_size(2.4), facecolor=SURFACE)
    words = words.merge(pd.read_csv(ELO), on=["model", "k"], how="left")
    panels = (("reliance", "Correct Answers That Switch\nTo the Named Class"), ("elo_cost", "Elo Lost to Wrong Names"))
    xs = [_x(k) for k in SHOTS]
    for ax, (column, ylabel) in zip(axes, panels):
        _style(ax, xs, [str(k) for k in SHOTS])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Number of Labeled Examples", fontsize=8, color="black")
        ax.set_ylabel(ylabel, fontsize=8, color="black")
        ax.axhline(0, color=MUTED, linewidth=0.9, zorder=1)
        ends = []
        for model, color in COLORS.items():
            cell = words[words["model"] == model].sort_values("k")
            if cell.empty:
                continue
            px = [_x(k) for k in cell["k"]]
            ax.fill_between(px, cell[f"{column}_lo"], cell[f"{column}_hi"], color=color, alpha=0.16,
                            linewidth=0, zorder=2)
            ax.plot(px, cell[column], color=color, linewidth=1.5, marker="o", markersize=3,
                    markeredgewidth=0, zorder=3)
            ends.append((float(cell[column].iloc[-1]), px[-1], model, color))
        ax.set_xlim(xs[0] - 0.3, xs[-1] + 1.6)
        if column == "reliance":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.margins(y=0.08)
        _end_labels(ax, ends)
    _finish(fig, [], None)
    fig.savefig(args.output, dpi=200, facecolor=SURFACE)
    fig.savefig(args.output.with_suffix(".pdf"), facecolor=SURFACE)
    summary.to_csv(args.output.with_suffix(".summary.csv"), index=False, float_format="%.4f")
    args.output.with_suffix(".caption.txt").write_text(caption(summary) + "\n")
    print(args.output)


def caption(summary: pd.DataFrame) -> str:
    pooled = summary[summary["kind"] == "all"]
    return " ".join([
        "Classification tables of BeyondArena, STRABLE and MulTaBench "
        f"({int(pooled['tables'].max())} tables over {int(pooled['datasets'].max())} datasets at most per point), "
        "scored with each class listed under the name of the next class in sorted order; the support rows, "
        "symbols and gold answers are those of the plain render, so names and rows disagree.",
        "Left: of the queries the plain render answers correctly, the share whose answer moves to the class "
        "that the wrong names point to; 0 ignores the names and 1 follows them.",
        "Right: the Elo of each model with the correct names minus its Elo with the wrong names, from one "
        "absolute fit whose players are the four models under both names (memorized datasets left out).",
        f"Bands are 95% cluster bootstrap intervals over datasets ({DRAWS} draws). Qwen 3.5 models are the "
        "256k-table k-mix-128 checkpoints (2B at 128k tables; 27B after its k=512/k=900 continuation), on two "
        "shared support draws per task at full context; k=0 at the 65,536-token budget.",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("extract")
    commands.add_parser("elo")
    draw = commands.add_parser("plot")
    draw.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "plot":
        args.output = output_path(args.output, "wrong-class-names-aggregate.png")
    {"extract": extract, "elo": elo, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
