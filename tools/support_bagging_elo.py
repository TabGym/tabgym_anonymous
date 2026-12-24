#!/usr/bin/env python
"""Pooled Elo of the support-subset bags at k=128, in the paper's 64k fit.

Builds the fit of ``plot_elo_vs_k.py --benchmark aggregate --with-arm budget64k``
(the paper's Elo-vs-k figure), absolute: the tables of the three suites in one joint
fit, the 64k LLM cells entered as ``<model> @ budget64k`` players. It adds the
9B 256k model's bags (``-bag32``, ``-bag32x2``, ``-bag32-geo``), which have cells
at k=128 only, as further players. Every fit is joint, so the bags also move
the other ratings a little; the script reports the k=128 ratings with and
without them.

The bag cells hold the parents with at least two chunks (``--min-chunks 2``);
the wide tables, where the k=128 prompt kept fewer than 64 rows, have no bag
cell, so a bag plays fewer tables than the single prompt.

Usage: python tools/support_bagging_elo.py [--bootstrap 1000]
Writes results/support-bagging-elo.md, and the fit with its intervals to
results/aggregations/support-bagging/elo-9b256k.csv (contrasts at k=128 in
elo-9b256k-contrasts.csv) for plot_support_bagging_paper.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tools.audit_final_matrix import LEADERBOARD_SHOTS, load_results
from figures.plot_elo_dotplot import rated_models
from figures.plot_elo_vs_k import (
    ARM_ONLY_RATED, ARM_SEPARATOR, base_model, fold_arm, restore_full_support,
)
from tabgym.leaderboard.aggregate_suites import pool_suites
from tabgym.leaderboard.masked_arm import drop_fully_masked
from tabgym.leaderboard.rating_table import elo_bootstrap, elo_table
from figures.plot_baseline_leaderboard import ELO_ANCHOR_MODELS, FULL_DATASET_MODEL

BENCHMARK, ARM, SCOPE = "aggregate", "budget64k", "classification"
RUN = "qwen35-9b-scale-end-256000-tables-1-epoch"
SINGLE = f"{RUN}-357a032d"
BAGS = {f"{RUN}-bag32": "4x32 bag", f"{RUN}-bag32x2": "2x32 bag", f"{RUN}-bag32x1": "1x32 bag",
        f"{RUN}-bag32-geo": "4x32 bag, geometric",
        # The single-prompt control of the 2x32 bag: one prompt with the rows of its two chunks.
        f"{RUN}-cat2x32": "1x64 prompt"}
#: Suffix of a policy player: the bag where it has a cell, the single prompt on the other tables.
POLICY = " + single on wide tables"


def player(model: str) -> str:
    return f"{model}{ARM_SEPARATOR}{ARM}"


def paper_frame(results: Path, benchmark: str = BENCHMARK,
                loaded: pd.DataFrame | None = None) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """The frame and the rated players of the paper's 64k fit on ``benchmark``
    (the pooled three suites by default). ``loaded`` is a ``load_results`` frame
    to reuse instead of loading the results again."""

    frame = load_results(results) if loaded is None else loaded
    if benchmark == BENCHMARK:
        frame = pool_suites(frame)
    frame = restore_full_support(frame, benchmark)
    frame, _ = drop_fully_masked(frame, benchmark)
    frame, _ = drop_fully_masked(frame, f"{benchmark}-{ARM}")
    frame, arm_players = fold_arm(frame, benchmark, ARM)
    rated = rated_models(frame)
    if FULL_DATASET_MODEL in set(frame["model"].astype(str)):
        rated = (*rated, FULL_DATASET_MODEL)
    rated = (*rated, *(base_model(m) for m in arm_players if base_model(m) in ARM_ONLY_RATED))
    rated = tuple(dict.fromkeys((*rated, *(m for m in arm_players if base_model(m) in rated),
                                 *(base_model(m) for m in arm_players if base_model(m) in rated))))
    return frame, rated


def with_single_fallback(frame: pd.DataFrame, bag: str, reference: str) -> tuple[pd.DataFrame, str]:
    """Add a policy player: the bag's k=128 rows, and the single prompt's rows on the tables the bag lacks."""

    at128 = frame["shot"].astype(float).eq(128.0) & frame["benchmark"].eq(BENCHMARK)
    bag_rows = frame[at128 & frame["model"].eq(bag)]
    single_rows = frame[at128 & frame["model"].eq(reference)]
    have = set(zip(bag_rows["dataset"], bag_rows["metric"]))
    missing = single_rows[[key not in have for key in zip(single_rows["dataset"], single_rows["metric"])]]
    name = bag + POLICY
    return pd.concat([frame, bag_rows.assign(model=name), missing.assign(model=name)], ignore_index=True), name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    frame, rated = paper_frame(args.results)
    present = set(frame["model"].astype(str))
    bags = [player(m) for m in BAGS if player(m) in present]
    if len(bags) != len(BAGS):
        raise SystemExit(f"missing bag players: {sorted(set(map(player, BAGS)) - set(bags))}")
    reference = player(SINGLE)
    if reference not in present:
        raise SystemExit(f"missing the single-prompt player {reference}")
    policies = []
    for bag in list(bags):
        frame, name = with_single_fallback(frame, bag, reference)
        policies.append(name)
    bags += policies
    shared = dict(shots=LEADERBOARD_SHOTS, anchor_models=ELO_ANCHOR_MODELS, benchmark=BENCHMARK,
                  scope=SCOPE, pooled=False, absolute=True)
    without = elo_table(frame, models=rated, **shared)
    fit = elo_bootstrap(frame, models=(*rated, *bags), replicates=args.bootstrap, **shared)
    table = fit.table()
    def at(df):
        return df[pd.to_numeric(df["shot"], errors="coerce").eq(128.0)]

    at128 = at(table).sort_values("elo", ascending=False)
    before = at(without).set_index("model")["elo"]
    contrasts = at(fit.contrasts(reference=reference))
    contrasts = contrasts[contrasts["model"].isin(bags)]

    names = {player(m): n for m, n in BAGS.items()}
    names |= {player(m) + POLICY: n + POLICY for m, n in BAGS.items()}
    names |= {reference: "9B 256k, single k=128 prompt"}
    lines = ["# Support-subset bagging in the pooled 64k Elo fit, k=128", "",
             "Generated by `tools/support_bagging_elo.py`: the absolute fit (every (model, k) pair a player) of the paper's Elo-vs-k figure "
             "(`plot_elo_vs_k.py --benchmark aggregate --with-arm budget64k`, classification) with the 9B 256k "
             f"bags as extra players. Intervals: 95%, {args.bootstrap}-replicate bootstrap over datasets. "
             "A bag has no cell on the wide tables where the k=128 prompt kept fewer than 64 rows; "
             f"the '{POLICY.strip()}' players take the single k=128 prompt there, so they play every table.", "",
             "## Bag minus the single k=128 prompt", "",
             "| player | Elo difference [95% CI] | share of replicates ahead |", "|---|---|---|"]
    for row in contrasts.itertuples():
        lines.append(f"| {names[row.model]} | {row.delta:+.0f} [{row.lo:+.0f}, {row.hi:+.0f}] | "
                     f"{row.share_positive:.2f} |")
    # Same rows, one prompt or two: the 2x32 bag against the 1x64 prompt over its two chunks.
    same_rows = player(f"{RUN}-cat2x32") + POLICY
    pair = at(fit.contrasts(reference=same_rows))
    pair = pair[pair["model"].eq(player(f"{RUN}-bag32x2") + POLICY)]
    lines += ["", "## 2x32 bag minus the 1x64 prompt on the same rows", "",
              "| Elo difference [95% CI] | share of replicates ahead |", "|---|---|"]
    for row in pair.itertuples():
        lines.append(f"| {row.delta:+.0f} [{row.lo:+.0f}, {row.hi:+.0f}] | {row.share_positive:.2f} |")
    lines += ["", "## Ratings at k=128", "",
              "| player | Elo [95% CI] | tables | Elo without the bags |", "|---|---|---|---|"]
    for row in at128.itertuples():
        old = before.get(row.model)
        lines.append(f"| {names.get(row.model, row.model)} | {row.elo:.0f} [{row.elo_lo:.0f}, {row.elo_hi:.0f}] | "
                     f"{row.tables} | {'' if old is None or pd.isna(old) else f'{old:.0f}'} |")
    text = "\n".join(lines) + "\n"
    out = args.results / "aggregations" / "support-bagging"
    table.to_csv(out / "elo-9b256k.csv", index=False)
    at(fit.contrasts(reference=reference)).to_csv(out / "elo-9b256k-contrasts.csv", index=False)
    pair.to_csv(out / "elo-9b256k-2x32-vs-1x64.csv", index=False)
    (args.results / "support-bagging-elo.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
