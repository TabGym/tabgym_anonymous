"""Find datasets that two evaluation suites (or one suite twice) contain.

A pooled fit over BeyondArena, STRABLE and MulTaBench gives each dataset one
unit of weight. A dataset that two suites both packaged gets two units, and the
two copies agree with each other, so the pooled Elo counts it twice.

Each dataset is read as the union of its task tables (every split or fold), so
a suite that sampled other rows of the same source still shares the values of
its high-cardinality columns. Two signals compare every pair of datasets:

* content: the string columns whose bottom-k sketches
  (`tabgym.data.t4.content_overlap`) have an estimated Jaccard of at least
  COLUMN_MATCH_THRESHOLD, each column counted once on each side. Numeric
  columns are not evidence: unrelated tables share many numbers, and one wide
  numeric table then matches every other table;
* names: the Jaccard of the two sets of normalized column names.

A pair is a candidate when at least MIN_MATCHING_COLUMNS string columns match
and they are at least MIN_MATCHED_SHARE of the smaller dataset's string
columns, or when the name Jaccard is at least NAME_MATCH_THRESHOLD. The report
lists the candidates for a review by a person; it decides nothing by itself.

Usage: python -m tabgym.data.cross_suite_duplicates [--output results/corpora/cross-suite-duplicates.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tabgym.data.t4.content_overlap import (
    COLUMN_MATCH_THRESHOLD, MIN_MATCHING_COLUMNS, column_sketch, sketch_jaccard,
)

#: Reviewed result of the audit (2026-10-15): one task in more than one suite,
#: the same source and the same target. Each suite sampled other rows of a
#: large source, so the content sketches miss most of these pairs; the review
#: also read the column names and the target values.
SAME_TASK_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"beyondarena/kickstarter", "strable/kickstarter-projects", "multabench/kickstarter-funding"}),
    frozenset({"beyondarena/emscad", "multabench/fake-job-posting"}),
    frozenset({"beyondarena/consumer_complaints_1m", "strable/financial-product-complaint"}),
    frozenset({"beyondarena/lending_club_1m", "strable/lending-club-loan"}),
    frozenset({"strable/michelin-ratings", "multabench/michelin-restaurants"}),
    frozenset({"beyondarena/wine_world_cost", "strable/wine-dataset"}),
    frozenset({"beyondarena/mercari_price_suggestion_1m", "strable/mercari", "multabench/mercari-marketplace"}),
)
#: The same source with a different target: different tasks, kept apart.
SAME_SOURCE_OTHER_TARGET: tuple[frozenset[str], ...] = (
    frozenset({"strable/clear-corpus", "multabench/book-readability"}),
    frozenset({"beyondarena/california_house_prices_2020", "strable/california-houses"}),
    frozenset({"beyondarena/sf_permit_time", "strable/sf-building-permits"}),
    frozenset({"strable/journal-ranking_wide", "multabench/scimagojr-impact"}),
)

#: The prefix of a dataset group in the results frame, per suite.
GROUP_PREFIX = {"beyondarena": "ba-", "strable": "st-", "multabench": "mt-"}
_SAME_TASK_KEY = {member: "same-task/" + sorted(group)[0].replace("/", ":")
                  for group in SAME_TASK_GROUPS for member in group}


def same_task_key(suite: str, dataset_group: str) -> str | None:
    """The shared group key of a results-frame dataset group that is one copy of a same-task group, else None.

    `dataset_group` is the frame's key inside its suite (`ba-kickstarter`,
    `st-kickstarter-projects`); a `-s<split>` suffix is accepted.
    """

    import re

    name = re.sub(r"-s\d+$", "", str(dataset_group)).removeprefix(GROUP_PREFIX.get(suite, ""))
    return _SAME_TASK_KEY.get(f"{suite}/{name}")


SUITES = {
    "beyondarena": "results/corpora/beyondarena-core/manifest.json",
    "strable": "results/corpora/strable-core/manifest.json",
    "multabench": "results/corpora/multabench-core/manifest.json",
}
NAME_MATCH_THRESHOLD = 0.5
MIN_MATCHED_SHARE = 0.3
#: A column is numeric, and so not content evidence, when this share of its values parse as numbers.
NUMERIC_SHARE = 0.9


def normalized(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def dataset_frames(manifest_path: Path):
    """(dataset, problem type, target, frame of all its task tables) for each dataset of a corpus."""

    import pandas as pd

    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(manifest_path).parent
    tables: dict[str, list[dict]] = {}
    for table in manifest["tables"]:
        tables.setdefault(table["dataset"], []).append(table)
    for dataset, entries in sorted(tables.items()):
        frame = pd.concat([pd.read_parquet(root / t["path"]) for t in entries], ignore_index=True)
        frame = frame.drop(columns=["__role__"], errors="ignore").drop_duplicates()
        yield dataset, entries[0]["problem_type"], entries[0]["target"], frame


def fingerprints(suites: dict[str, str]) -> list[dict]:
    """One record per dataset: its id, column names and per-column sketches."""

    import pandas as pd

    from tabgym.benchmark.episode_baselines import guard_pandas_to_numeric

    # A hash-like identifier column crashes the C parser of pd.to_numeric.
    guard_pandas_to_numeric()
    records = []
    for suite, manifest in suites.items():
        for dataset, problem, target, frame in dataset_frames(Path(manifest)):
            sketches = {}
            for column in frame.columns:
                values = frame[column].dropna()
                if values.empty or pd.to_numeric(values.astype(str), errors="coerce").notna().mean() > NUMERIC_SHARE:
                    continue
                sketch = column_sketch(values.tolist())
                if sketch:
                    sketches[str(column)] = sketch
            records.append({
                "id": f"{suite}/{dataset}", "suite": suite, "dataset": dataset, "problem_type": problem,
                "rows": len(frame), "names": sorted({normalized(c) for c in frame.columns if c != target}),
                "sketches": sketches,
            })
    return records


def column_matches(records: list[dict]) -> dict[tuple[int, int], dict[str, tuple[str, float]]]:
    """(left, right) record index -> {left column: (best right column, Jaccard)} above the threshold.

    An inverted index over the sketch hashes finds the column pairs that share
    enough hashes to reach the threshold, so only those pairs get a Jaccard.
    """

    from collections import Counter
    from math import ceil

    columns = [(i, column, sketch) for i, record in enumerate(records)
               for column, sketch in record["sketches"].items()]
    by_hash: dict[int, list[int]] = {}
    for position, (_, _, sketch) in enumerate(columns):
        for value in sketch:
            by_hash.setdefault(value, []).append(position)
    found: dict[tuple[int, int], dict[str, tuple[str, float]]] = {}
    for i, column, sketch in columns:
        shared = Counter(other for value in sketch for other in by_hash[value])
        for other, count in shared.items():
            j, other_column, other_sketch = columns[other]
            if j <= i or count < ceil(COLUMN_MATCH_THRESHOLD * min(len(sketch), len(other_sketch))):
                continue
            score = sketch_jaccard(sketch, other_sketch)
            if score < COLUMN_MATCH_THRESHOLD:
                continue
            best = found.setdefault((i, j), {})
            if score > best.get(column, ("", 0.0))[1]:
                best[column] = (other_column, score)
    return found


def candidate_pairs(records: list[dict]) -> list[dict]:
    """Every pair of datasets that reaches the content or the name threshold."""

    content = column_matches(records)
    pairs = []
    for i, left in enumerate(records):
        names_left = set(left["names"])
        for j in range(i + 1, len(records)):
            right = records[j]
            names_right = set(right["names"])
            union = names_left | names_right
            name_jaccard = len(names_left & names_right) / len(union) if union else 0.0
            matches = content.get((i, j), {})
            # One-to-one: a right column that several left columns resemble counts once.
            matched = min(len(matches), len({right for right, _ in matches.values()}))
            share = matched / max(1, min(len(left["sketches"]), len(right["sketches"])))
            by_content = matched >= MIN_MATCHING_COLUMNS and share >= MIN_MATCHED_SHARE
            if not by_content and name_jaccard < NAME_MATCH_THRESHOLD:
                continue
            pairs.append({
                "left": left["id"], "right": right["id"],
                "problem_types": [left["problem_type"], right["problem_type"]],
                "rows": [left["rows"], right["rows"]],
                "name_jaccard": round(name_jaccard, 3),
                "content_columns": matched,
                "matched_share": round(share, 3),
                "string_columns": [len(left["sketches"]), len(right["sketches"])],
                "matches": sorted(({"left": c, "right": r, "jaccard": round(x, 3)}
                                   for c, (r, x) in matches.items()), key=lambda m: -m["jaccard"]),
            })
    return sorted(pairs, key=lambda p: (-p["matched_share"], -p["name_jaccard"], p["left"], p["right"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/corpora/cross-suite-duplicates.json"))
    args = parser.parse_args()
    records = fingerprints(SUITES)
    pairs = candidate_pairs(records)
    args.output.write_text(json.dumps({
        "datasets": len(records),
        "thresholds": {"column_jaccard": COLUMN_MATCH_THRESHOLD, "content_columns": MIN_MATCHING_COLUMNS,
                       "matched_share": MIN_MATCHED_SHARE, "name_jaccard": NAME_MATCH_THRESHOLD},
        "pairs": pairs,
    }, indent=1) + "\n")
    for pair in pairs:
        print(f"{pair['left']:50s} {pair['right']:50s} content={pair['content_columns']:2d}/"
              f"{min(pair['string_columns']):2d} names={pair['name_jaccard']:.2f} {'/'.join(pair['problem_types'])}")
    print(f"{len(pairs)} candidate pairs over {len(records)} datasets -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
