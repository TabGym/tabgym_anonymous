"""Write the spec of the paper's model-scale panels on semantic and numeric tables.

For each model family, the spec gives the Elo gain of each model size over the
smallest model of the family, on the semantic (text) tables and on the numeric
(no-text) tables of the aggregate classification board. The fit is the
explorer's absolute fit on the datasets that no model knows
(``tools/export_model_explorer.py``, ``eloAbsUnknown``), one fit per subset.
The gain at one k is the difference of two ratings inside each bootstrap
replicate. The spec gives the mean over k = 4 to 128 and the gain at each k from 4 to 256,
each with a 95% interval from a dataset-cluster bootstrap. It also gives the
absolute Elo of each model at each k on each subset (``semantic_elo``,
``numeric_elo``), with the same intervals. The two subsets
hold different datasets, so their replicates are independent; the
semantic-minus-numeric difference pairs them by index.

The checkpoints are the k-mix-128 models after 256k training tables, except the
Qwen3.5 2B model, whose k-mix-128 run ends at 128k tables, and the Qwen3.5 27B
model, which continued training from the k-mix-128 model at k = 256 and then at
k = 512 and k = 900. A model with no
rating at some k (k = 256 for the Qwen3.5 k-mix-128 models) gets ``null`` there,
and so does each gain that needs it.
The spec also gives the absolute Elo on each subset of the data sweep of the
paper's data-scale panel (``data_scale``): the Qwen3.5 2B base LLM (chat prompt) and
the checkpoints after 500 to 128k training tables on the final corpora. These come
from the clean-data fit of ``tools/export_clean_explorer.py``, one fit per subset.

Usage:
  .venv/bin/python tools/write_model_scale_split_spec.py [--replicates 1000] [--output SPEC.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tools.export_model_explorer as ex
from tabgym.leaderboard.rating_table import BOOTSTRAP_REPLICATES, absolute_elo_bootstrap
from tools.export_clean_explorer import with_shared_baselines

#: (family label, [(parameters in billions, model id), ...] from the smallest model).
FAMILIES = (
    ("Qwen3.5", [(2, "qwen35-2b-kmix128-nested-wsds-128000-tables-68d0f377"),
                 (4, "qwen35-4b-kmix128-nested-wsds-256000-tables-02433387"),
                 (9, "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac"),
                 (27, "qwen35-27b-k256cont-k512-k900-continuation-batch2-6000-steps-d763956d")]),
    ("Llama 3", [(1, "llama32-1b-instruct-kmix128-nested-wsds-256000-tables-4c06b12f"),
                 (3, "llama32-3b-instruct-kmix128-nested-wsds-256000-tables-203dd0ab"),
                 (8, "llama31-8b-instruct-kmix128-nested-wsds-256000-tables-860303e1")]),
    ("OLMo 3", [(7, "olmo3-7b-instruct-kmix128-nested-wsds-256000-tables-6c4be926"),
                (32, "olmo3.1-32b-instruct-kmix128-nested-wsds-256000-tables-a8f10d93")]),
)
#: The data sweep of the paper's panel (a): (training tables, model id), the base LLM first.
#: The Qwen3.5 2B runs on the final corpora (k up to 512): 37ef11cd up to 4k tables, and
#: 0224a072, which continues it from 4k to 128k tables.
DATA_SWEEP = (
    (0, "qwen3.5-2b-chat-untrained"),
    *((tables, f"qwen35-2b-maxk512-262k-nested-wsds-{tables}-tables-37ef11cd") for tables in (500, 1000, 2000, 4000)),
    *((tables, f"qwen35-2b-maxk512-262k-gbs4-from4k-blocks-nested-wsds-{tables}-tables-0224a072")
      for tables in (8000, 16000, 32000, 64000, 128000)),
)
DATA_MODEL = "Qwen3.5 2B"
#: The k of the per-k gains and ratings, and the k of the mean.
SHOTS = (4, 8, 16, 32, 64, 128, 256)
MEAN_SHOTS = (4, 8, 16, 32, 64, 128)
SPLITS = {"semantic": "text", "numeric": "no-text"}
DEFAULT_OUTPUT = Path("/data/home/user/tabgym_paper/figures/model-scale-split-spec.json")


def interval(values: np.ndarray) -> list[float]:
    values = values[np.isfinite(values)]
    return [round(float(np.percentile(values, 2.5)), 1), round(float(np.percentile(values, 97.5)), 1)]


def subset_frames() -> dict[str, tuple]:
    """split -> (fit frame, {player: model}, fit arguments), as the explorer builds them."""

    plain = ex.fullctx_players(ex.fit_rows(ex.matched_card_rows(ex.load_results(Path("results")))),
                               extra_dir=ex.FULL_CONTEXT_BASELINES.parent / "episode-baselines-text-interfaces",
                               extra_models=ex.TEXT_INTERFACE_MODELS)
    loaded = ex.fold_merged_models(ex.fold_precision_twins(ex.fit_rows(with_shared_baselines(plain))))
    _, subsets = ex.classification_subsets(ex.promote_real_target(loaded))
    memorized = ex.memorized_datasets()
    out = {}
    for name, split in SPLITS.items():
        source = ex.board_rows(ex.pool_present_suites(ex.with_binned_multabench(subsets[split])), ex.AGGREGATE)
        fit_frame, chosen, kwargs = ex.main_players(source, ex.AGGREGATE, "classification")
        kwargs.pop("pooled", None)
        kwargs["shots"] = ex.ABSOLUTE_SHOTS
        out[name] = (ex.drop_known(fit_frame, memorized), chosen, kwargs)
    return out


def clean_subset_frames() -> dict[str, tuple]:
    """split -> (fit frame, {player: model}, fit arguments) of the clean-data explorer.

    The frame is the one that ``tools/export_clean_explorer.py`` fits: the cells on the
    262k shared-support real-target renders and the baseline cells of the same episodes."""

    import tools.export_clean_explorer as clean

    ex.ARM = clean.ARM
    _, subsets = ex.classification_subsets(clean.clean_frame(Path("results")))
    memorized = ex.memorized_datasets()
    out = {}
    for name, split in SPLITS.items():
        source = ex.board_rows(ex.pool_present_suites(ex.with_binned_multabench(subsets[split])), ex.AGGREGATE)
        fit_frame, chosen, kwargs = ex.main_players(source, ex.AGGREGATE, "classification")
        kwargs.pop("pooled", None)
        kwargs["shots"] = ex.ABSOLUTE_SHOTS
        out[name] = (ex.drop_known(fit_frame, memorized), chosen, kwargs)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    gains: dict[str, dict] = {}  # subset -> family -> size -> {"mean"|k: (point, replicates) or None}
    absolute: dict[str, dict] = {}  # subset -> family -> k -> [[elo, low, high] or None per size]
    datasets = {}
    for name, (fit_frame, chosen, kwargs) in subset_frames().items():
        player = {model: p for p, model in chosen.items()}
        boot = absolute_elo_bootstrap(fit_frame, replicates=args.replicates, **kwargs)
        point = boot.point.set_index(["model", "shot"])["elo"]
        datasets[name] = int(fit_frame["dataset_group"].nunique())

        def rating(model, k):
            """(point, replicates) of one model at one k, or None."""
            if (player.get(model), k) not in point.index:
                return None
            return float(point[(player[model], k)]), boot.elo[k][player[model]].to_numpy()

        def row(model, k):
            value = rating(model, k)
            return None if value is None else [round(value[0], 1), *interval(value[1])]

        gains[name], absolute[name] = {}, {}
        for family, sizes in FAMILIES:
            absolute[name][family] = {str(k): [row(m, k) for _, m in sizes] for k in SHOTS}
            gains[name][family] = {}
            for size, model in sizes:
                cells = {}
                for k in SHOTS:
                    top, base = rating(model, k), rating(sizes[0][1], k)
                    cells[k] = None if top is None or base is None else (top[0] - base[0], top[1] - base[1])
                cells["mean"] = (None if any(cells[k] is None for k in MEAN_SHOTS) else
                                 (float(np.mean([cells[k][0] for k in MEAN_SHOTS])),
                                  np.mean([cells[k][1] for k in MEAN_SHOTS], axis=0)))
                gains[name][family][size] = cells
            print(name, family, {s: c["mean"] and round(c["mean"][0]) for s, c in gains[name][family].items()},
                  flush=True)

    # Panel (a) reads the clean-data fit: its runs have their k <= 128 cells on the 262k renders,
    # which the main fit does not read.
    for name, (fit_frame, chosen, kwargs) in clean_subset_frames().items():
        player = {model: p for p, model in chosen.items()}
        boot = absolute_elo_bootstrap(fit_frame, replicates=args.replicates, **kwargs)
        point = boot.point.set_index(["model", "shot"])["elo"]
        absolute[name]["data"] = {
            str(k): [None if (player.get(m), k) not in point.index else
                     [round(float(point[(player[m], k)]), 1), *interval(boot.elo[k][player[m]].to_numpy())]
                     for _, m in DATA_SWEEP] for k in SHOTS}
        datasets[f"{name}_clean"] = int(fit_frame["dataset_group"].nunique())

    spec = {"source": "tools/write_model_scale_split_spec.py", "replicates": args.replicates,
            "shots": list(SHOTS), "mean_shots": list(MEAN_SHOTS), "datasets": datasets, "families": []}
    for family, sizes in FAMILIES:
        entry = {"family": family, "sizes": [s for s, _ in sizes], "models": [m for _, m in sizes]}
        for name in SPLITS:
            entry[name] = {str(key): [None if cells[key] is None else
                                      [round(float(cells[key][0]), 1), *interval(cells[key][1])]
                                      for cells in gains[name][family].values()] for key in ("mean", *SHOTS)}
            entry[f"{name}_elo"] = absolute[name][family]
        largest_sem, largest_num = gains["semantic"][family][sizes[-1][0]], gains["numeric"][family][sizes[-1][0]]
        diff = largest_sem["mean"][1] - largest_num["mean"][1]
        entry["difference_largest"] = {"mean": round(largest_sem["mean"][0] - largest_num["mean"][0], 1),
                                       "interval": interval(diff),
                                       "share_positive": round(float(np.mean(diff[np.isfinite(diff)] > 0)), 3)}
        spec["families"].append(entry)
    spec["data_scale"] = {"model": DATA_MODEL, "tables": [t for t, _ in DATA_SWEEP],
                          "models": [m for _, m in DATA_SWEEP],
                          **{f"{name}_elo": absolute[name]["data"] for name in SPLITS}}
    args.output.write_text(json.dumps(spec, indent=1) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
