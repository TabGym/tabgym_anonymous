"""Datasets too wide for the prompt budget to hold a 4-shot prompt.

The natural-v2 template prints every row as one ``- "name": value`` line per
feature, so a row of a 1,000-feature table costs about 15,000 tokens. The
renderer keeps such an episode inside ``max_prompt_tokens`` by dropping support
rows, and on the widest BeyondArena tables it drops all of them: the language
model is scored zero-shot on a cell labelled k=4, while the tabular baselines
are scored on the same episodes with all four rows. Those games compare a
prompt-format limit, not two few-shot learners.

`evaluation_split.few_shot_feasible` rejects a table only when one row alone
cannot fit, so it lets these through. The reported fits drop them instead: a
dataset whose median episode keeps fewer than `MIN_SUPPORT_AT_K4` support rows
in the suite's own k=4 render, under the 16,384-token budget, is too wide.

A too-wide dataset is left out of every fit, with one exception. The 64k render
gives some of them all k support rows at small k. At such a k, the dataset
enters the 64k fits. Its ``<suite>-budget64k`` LLM rows move to
``<suite>-budget64k-wide-full-k`` and the rows of the fitted baselines to
``<suite>-wide-full-k``; ``restore_full_support`` in ``figures/plot_elo_vs_k.py``
puts both back into the 64k fit. The 16k fits, the other arms and the paired
arm contrasts do not see the dataset at any k.

The list and the full-k shots are vendored at
`tabgym/data/reference/too_wide_datasets.json` so they resolve on a box without
the rendered corpora. Rebuild them from the realized support tables:

    python tools/realized_support_table.py
    python tools/realized_support_table.py --arm=-budget64k \
        --output results/realized_support_by_dataset-budget64k.csv --pivot /dev/null
    python -m tabgym.leaderboard.wide_tables
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tabgym.benchmark.protocols import protocol_family

MIN_SUPPORT_AT_K4 = 4
#: The label suffix that holds the rows of a too-wide dataset at a k where the
#: 64k render gives the full k; only the 64k fits read these labels.
WIDE_FULL_K_SUFFIX = "-wide-full-k"
#: The render whose full-k shots let a too-wide dataset back in.
FULL_K_ARM = "-budget64k"
#: Labels of the full-context cells of the too-wide datasets (budget 262,000
#: tokens). These prompts hold all k support rows, so their rows stay, and the
#: fitted baselines' rows of the same dataset and shot move to
#: ``<suite>-wide-full-k`` for the 64k fits.
FULL_CONTEXT_WIDE = re.compile(
    r"^(?:beyondarena|strable|multabench)-shared\d+-(?:bins100-expected-)?real-target(?:-v2)?"
    r"-budget256k-wide(?:-p\d+)?$")
REFERENCE_PATH = Path(__file__).resolve().parents[1] / "data" / "reference" / "too_wide_datasets.json"


def build_too_wide(realized_csv: Path) -> dict[str, list[str]]:
    """Datasets per suite whose median k=4 episode keeps fewer than 4 support rows."""

    too_wide: dict[str, list[str]] = {}
    with open(realized_csv) as handle:
        for row in csv.DictReader(handle):
            if int(row["requested_k"]) != 4:
                continue
            all_over = int(row["over_budget_episodes"]) == int(row["episodes"])
            if all_over or float(row["median_support"]) < MIN_SUPPORT_AT_K4:
                too_wide.setdefault(row["suite"], []).append(row["dataset"])
    return {suite: sorted(datasets) for suite, datasets in sorted(too_wide.items())}


def build_full_k(realized_csv: Path, too_wide: dict[str, list[str]]) -> dict[str, dict[str, list[int]]]:
    """The shots at which the 64k render gives a too-wide dataset all k support rows in every episode."""

    full_k: dict[str, dict[str, list[int]]] = {}
    with open(realized_csv) as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] not in too_wide.get(row["suite"], []):
                continue
            k = int(row["requested_k"])
            if int(row["over_budget_episodes"]) == 0 and int(row["min_support"]) >= k:
                full_k.setdefault(row["suite"], {}).setdefault(row["dataset"], []).append(k)
    return {suite: {name: sorted(shots) for name, shots in sorted(datasets.items())}
            for suite, datasets in sorted(full_k.items())}


@lru_cache(maxsize=1)
def _payload() -> dict:
    return json.loads(REFERENCE_PATH.read_text())


@lru_cache(maxsize=1)
def _reference() -> dict[str, frozenset[str]]:
    return {suite: frozenset(datasets) for suite, datasets in _payload()["datasets"].items()}


def full_k_shots(suite: str) -> dict[str, frozenset[int]]:
    """For each too-wide dataset of ``suite``, the shots at which the 64k render gives the full k."""

    datasets = _payload().get("full_k_at_budget64k", {}).get(suite, {})
    return {name: frozenset(shots) for name, shots in datasets.items()}


def too_wide_datasets(benchmark: str) -> frozenset[str]:
    """The too-wide datasets of `benchmark`'s suite; arms share their suite's list."""

    try:
        family = protocol_family(benchmark)
    except ValueError:
        return frozenset()
    return _reference().get(family, frozenset())


def drop_too_wide(frame, fitted=()):
    """Remove the rows on a too-wide dataset. Returns the frame and the rows dropped.

    At a shot where the 64k render gives the dataset the full k, the
    ``<suite>-budget64k`` rows move to ``<suite>-budget64k-wide-full-k`` and the
    suite rows of the ``fitted`` baselines to ``<suite>-wide-full-k``, for the
    64k fits only. The rows of a full-context wide cell (``FULL_CONTEXT_WIDE``)
    stay. At each dataset and shot of such a cell, the suite rows of the
    ``fitted`` baselines also move to ``<suite>-wide-full-k``.
    """

    if frame is None or frame.empty:
        return frame, 0
    # A copy of the label column only, which this function changes: a copy of
    # the whole frame (21 million rows) takes seconds.
    frame = frame.copy(deep=False)
    frame["benchmark"] = frame["benchmark"].copy()
    # The frame has millions of rows and more than a hundred labels. Each label
    # reads only its own rows, which the integer codes find.
    codes, labels = pd.factorize(frame["benchmark"])
    column = frame.columns.get_loc("benchmark")
    drop = np.zeros(len(frame), dtype=bool)
    wide_cells = [code for code, benchmark in enumerate(labels) if FULL_CONTEXT_WIDE.match(str(benchmark))]
    covered: set[tuple[str, str, int]] = set()
    for code in wide_cells:
        rows = np.flatnonzero(codes == code)
        suite = protocol_family(labels[code])
        covered |= {(suite, str(group), int(shot)) for group, shot in
                    zip(frame["dataset_group"].iloc[rows], frame["shot"].iloc[rows])}
    for code, benchmark in enumerate(labels):
        if code in wide_cells:
            continue
        datasets = too_wide_datasets(benchmark)
        if not datasets:
            continue
        rows = np.flatnonzero(codes == code)
        rows = rows[frame["dataset_group"].iloc[rows].isin(datasets).to_numpy()]
        suite = protocol_family(benchmark)
        full = full_k_shots(suite)
        at_full_k = np.fromiter(
            (shot in full.get(group, ()) for group, shot in
             zip(frame["dataset_group"].iloc[rows], frame["shot"].iloc[rows])),
            dtype=bool, count=len(rows))
        if benchmark == f"{suite}{FULL_K_ARM}":
            stash = at_full_k
        elif benchmark == suite:
            in_wide_cell = np.fromiter(
                ((suite, str(group), int(shot)) in covered for group, shot in
                 zip(frame["dataset_group"].iloc[rows], frame["shot"].iloc[rows])),
                dtype=bool, count=len(rows))
            stash = (at_full_k | in_wide_cell) & frame["model"].iloc[rows].isin(fitted).to_numpy()
        else:
            stash = None
        if stash is not None:
            moved = f"{benchmark}{WIDE_FULL_K_SUFFIX}"
            frame.iloc[rows[stash], column] = moved
            # A moved row belongs to its new label for the labels that follow.
            codes[rows[stash]] = labels.get_loc(moved) if moved in labels else -1
            rows = rows[~stash]
        drop[rows] = True
    return frame[~drop], int(drop.sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realized", default="results/realized_support_by_dataset.csv")
    parser.add_argument("--realized-64k", default="results/realized_support_by_dataset-budget64k.csv")
    parser.add_argument("--output", default=str(REFERENCE_PATH))
    args = parser.parse_args()
    datasets = build_too_wide(Path(args.realized))
    payload = {
        "rule": f"median realized support < {MIN_SUPPORT_AT_K4} at k=4 under the suite's 16,384-token render",
        "source": args.realized,
        "datasets": datasets,
        "full_k_rule": "every episode keeps all k support rows under the suite's 65,536-token render",
        "full_k_source": args.realized_64k,
        "full_k_at_budget64k": build_full_k(Path(args.realized_64k), datasets),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    for suite, names in datasets.items():
        print(f"{suite}: {len(names)} too wide")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
