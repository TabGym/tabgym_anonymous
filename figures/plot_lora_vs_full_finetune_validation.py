"""Training-time validation of LoRA and full finetuning for Qwen3.5-2B.

The five runs train
Qwen3.5-2B on the 256k-table k-mix-128 corpus with the same WSD-S schedule: a
rank-16 LoRA adapter at 5e-5, and full finetuning at 2e-6, 5e-6, 1e-5 and 2e-5.
The 1e-6 run never trained. The trainer scores each run on the validation set
``validation-kmix-4-32`` (pool ``validation-kmix-4-32-e5``) every 12,800 steps
and at each WSD-S milestone. The script draws the untrained start and the annealed
milestone checkpoints: the Elo against the reference
pool and the ROC AUC of each run against the training step. The
1e-5 and 2e-5 runs stopped after step 16,000. The 2e-6 and 5e-6 runs reached
the 64,000-step milestone.

The values come from W&B. ``--pull`` reads them again and writes the cache
next to the figure; without it the script reads the cache.

Usage:
    python figures/plot_lora_vs_full_finetune_validation.py [--pull]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.figure_paths import figure_path
from figures.legend_order import strongest_first
from figures.paper_style import paper_fonts, text_size

ENTITY_PROJECT = "wandb-entity/tabgym"
#: label -> (W&B run id, colour)
RUNS = {
    "LoRA (5e-5)": ("training-68d0f37749f7203677bd", "tab:blue"),
    "Full FT (2e-6)": ("training-d4e4cab7f44f22dd20e9", "tab:orange"),
    "Full FT (5e-6)": ("training-5550204f1b614e4023f0", "tab:red"),
    "Full FT (1e-5)": ("training-f49b1c140335acd1847d", "tab:purple"),
    "Full FT (2e-5)": ("training-6b4481836b26892259dc", "tab:brown"),
}
REFERENCE = "LoRA (5e-5)"
METRICS = (("eval_rating_elo", "Validation Elo", True),
           ("eval_classification_roc_auc", "Validation ROC AUC", True))
#: The WSD-S milestones: the trainer scores the annealed weights at these steps.
MILESTONES = (16000, 32000, 64000, 128000, 256000)
#: The last step of the longest full-finetune run; the LoRA curve stops here too.
MAX_STEP = 64000
RANK_STEP = 16000
OUT = figure_path("lora-vs-full-finetune-validation.png")
CACHE = OUT.with_name(OUT.stem + "-curves.json")


def pull() -> dict[str, list[dict]]:
    import wandb

    api = wandb.Api(timeout=120)
    keys = ["train/global_step", *(key for key, _, _ in METRICS)]
    curves = {}
    for label, (run_id, _) in RUNS.items():
        rows = api.run(f"{ENTITY_PROJECT}/{run_id}").history(keys=keys, samples=5000, pandas=False)
        curves[run_id] = sorted(({"step": int(r["train/global_step"]), **{k: r[k] for k in keys[1:]}}
                                for r in rows), key=lambda r: r["step"])
    CACHE.write_text(json.dumps(curves, indent=1) + "\n")
    return curves


def plot(curves: dict[str, list[dict]]) -> None:
    paper_fonts()
    at_rank = {label: next((r["eval_rating_elo"] for r in rows if r["step"] == RANK_STEP), None)
               for label, rows in curves.items()}
    order = strongest_first(at_rank)
    fig, axes = plt.subplots(1, len(METRICS), figsize=text_size(2.4))
    handles = {}
    for ax, (key, ylabel, _) in zip(axes, METRICS):
        for label in order:
            # The untrained start and the annealed milestone checkpoints only.
            rows = [r for r in curves[label] if r["step"] <= MAX_STEP and (r["step"] <= 1 or r["step"] in MILESTONES)]
            _, colour = RUNS[label]
            steps = [max(r["step"], 0) / 1000 for r in rows]
            values = [r[key] for r in rows]
            width = 2.0 if label == REFERENCE else 1.3
            (handles[label],) = ax.plot(steps, values, color=colour, linewidth=width, marker="o", markersize=3.2)
        ax.set_xlabel("Training Step (Thousands)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 16, 32, 48, 64])
        ax.grid(True, color="#dddddd", linewidth=0.5)
    fig.legend([handles[label] for label in order], order, loc="lower center", ncol=len(order),
               frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pull", action="store_true", help="read the curves from W&B again")
    args = parser.parse_args()
    by_run = pull() if args.pull or not CACHE.exists() else json.loads(CACHE.read_text())
    # The cache holds one curve per W&B run id, so a new legend label needs no new pull.
    curves = {label: by_run[run_id] for label, (run_id, _) in RUNS.items()}
    plot(curves)
    OUT.with_suffix(".caption.txt").write_text(
        "Training-time validation of Qwen3.5-2B with a rank-16 LoRA adapter (learning rate 5e-5) and "
        "with full finetuning at four learning rates, on the 256k-table k-mix-128 corpus with the same "
        "WSD-S schedule. The validation set has 100 tables and 768 classification problems with k from "
        "4 to 32. Elo is the rating against a frozen pool of tabular baselines and the untrained 9B "
        "model. Points are the untrained model and the annealed checkpoints "
        "of the WSD-S milestones (16k, 32k, 64k steps). The 1e-5 and 2e-5 runs stopped after 16k steps. "
        "The LoRA run continues to "
        f"192k steps; the figure shows it to {MAX_STEP // 1000}k.\n"
    )
    for label in RUNS:
        print(label, [(r["step"], round(r["eval_rating_elo"])) for r in curves[label] if r["step"] <= MAX_STEP])


if __name__ == "__main__":
    main()
