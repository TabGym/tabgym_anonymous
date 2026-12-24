#!/usr/bin/env python
"""Freeze an evaluation split over a packaged corpus.

Every table is an evaluation table: these are test suites, not training corpora,
so there is no train or validation partition to assign at this level. Emitting
one would invite someone to fit on it later.

Tables are admitted only if the evaluation sampler can actually draw from them,
because the alternative is a materialization that dies partway through with a
table-specific error. What "can draw" means depends on whether the corpus ships
a predefined split:

* **Partitioned** (every BeyondArena task): queries come from the test side and
  support from the train side, so each side is checked against the budget it
  actually has to serve. A class also needs at least one train row, or the
  in-context answer is unreachable no matter how the query is drawn -- which is
  a real possibility on temporal and grouped splits, where the class mix shifts
  between train and test by design.
* **Unpartitioned** (LLMTabBench): queries and support share one pool, so a
  class must keep a row back from the query set to remain representable.

Suite membership travels on each record's source family, so a table can be
reported under more than one suite without being evaluated twice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabgym.data.t4.tables import ROLE_COLUMN
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.core.targets import TaskType


#: Rough prompt cost of one feature in a serialized demonstration, measured on
#: rendered T4 and TabArena episodes. Only used to reject tables that cannot fit
#: a single demonstration, so an approximation is enough -- the renderer's real
#: token budget still governs how many demonstrations survive.
TOKENS_PER_FEATURE = 12


def few_shot_feasible(entry: dict, prompt_budget: int) -> tuple[bool, str]:
    """Whether one labelled example fits the prompt at all.

    A table wide enough that a single demonstration exceeds the budget is not a
    few-shot problem: the drop rule removes every example and the model is asked
    to answer from the query row alone. BeyondArena contains such tables, the
    widest at 22,215 features, which is roughly 266,000 tokens for one
    demonstration against a 16,384-token budget.
    """

    cost = int(entry.get("feature_count", 0)) * TOKENS_PER_FEATURE
    if cost >= prompt_budget:
        return False, f"{entry['feature_count']} features cost ~{cost} tokens per demonstration"
    return True, ""


def _partitioned_feasible(frame, target, task_type, queries_per_class, support_size,
                          min_class_rows, regression_queries):
    train = frame[frame[ROLE_COLUMN] == "train"]
    test = frame[frame[ROLE_COLUMN] == "test"]
    if len(train) < support_size:
        return False, f"train side has {len(train)} rows, below support_size {support_size}"
    if task_type == "regression":
        if len(test) < min_class_rows:
            return False, f"test side has {len(test)} rows, below floor {min_class_rows}"
        realized = min(regression_queries, len(test))
        note = "" if realized == regression_queries else f", {realized} queries"
        return True, f"regression, train {len(train)} / test {len(test)}{note}"

    counts = test[target].astype(str).value_counts()
    smallest = int(counts.min())
    # The floor is on the test side as a whole, not per class. Support comes from
    # train here, so a rare test class costs nothing structurally -- and both of
    # BeyondArena's classification metrics tolerate one: log loss is defined on a
    # single row, and per-class ROC AUC is restricted to the classes actually
    # present. What a task cannot survive is a test side with one class, where
    # neither metric means anything.
    if len(test) < min_class_rows:
        return False, f"test side has {len(test)} rows, below floor {min_class_rows}"
    if len(counts) < 2:
        return False, "test side has a single class; no classification metric is defined"
    # A class the support set cannot show is a class the model cannot answer.
    train_classes = set(train[target].astype(str))
    unreachable = sorted(set(counts.index) - train_classes)
    if unreachable:
        return False, f"class(es) {unreachable} appear only in test, unreachable from support"
    realized = min(queries_per_class, smallest)
    note = "" if realized == queries_per_class else f", queries capped at {realized}"
    return True, f"{len(counts)} classes, smallest test class {smallest}{note}"


def _pooled_feasible(frame, target, task_type, queries_per_class, support_size,
                     min_class_rows, regression_queries):
    if task_type == "regression":
        needed = regression_queries + support_size
        if len(frame) < needed:
            return False, f"{len(frame)} rows, needs {needed} for queries plus support"
        return True, f"regression, {len(frame)} rows"

    counts = frame[target].astype(str).value_counts()
    smallest = int(counts.min())
    # The floor the sampler enforces. Above it the query count adapts down to
    # what each class can supply, so demanding queries_per_class here would
    # exclude tables the sampler can handle.
    if smallest < min_class_rows:
        return False, f"smallest class has {smallest} rows, below floor {min_class_rows}"
    realized = min(queries_per_class, smallest - 1)
    if len(frame) < realized * len(counts) + support_size:
        return False, f"{len(frame)} rows cannot cover queries plus support"
    note = "" if realized == queries_per_class else f", queries capped at {realized}"
    return True, f"{len(counts)} classes, smallest {smallest}{note}"


def evaluation_feasible(entry: dict, frame, queries_per_class: int, support_size: int,
                        min_class_rows: int = 16, regression_queries: int = 128):
    """Whether the evaluation sampler can draw an episode from a table.

    The two task types have different requirements and conflating them silently
    admits regression tables the sampler cannot serve: it draws a fixed number of
    query rows per table with no class structure at all, so a class-row check
    means nothing there.
    """

    target = entry["target"]
    task_type = str(entry.get("task_type"))
    check = _partitioned_feasible if ROLE_COLUMN in frame.columns else _pooled_feasible
    return check(frame, target, task_type, queries_per_class, support_size,
                 min_class_rows, regression_queries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="packaged corpus manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries-per-class", type=int, default=32)
    parser.add_argument("--support-size", type=int, default=64)
    parser.add_argument("--min-class-rows", type=int, default=16)
    parser.add_argument("--regression-queries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--generation-version", default="evaluation-v1")
    parser.add_argument(
        "--prompt-budget", type=int, default=16384,
        help="prompt token budget, used to reject tables too wide for one "
             "demonstration to fit",
    )
    args = parser.parse_args()

    import pandas as pd

    manifest_path = Path(args.corpus)
    corpus = json.loads(manifest_path.read_text())
    root = manifest_path.parent

    records, skipped = [], []
    for entry in corpus["tables"]:
        wide_ok, wide_detail = few_shot_feasible(entry, args.prompt_budget)
        if not wide_ok:
            skipped.append((entry["table_id"], wide_detail))
            print(f"  skip   {entry['table_id']:46} {wide_detail}", flush=True)
            continue
        frame = pd.read_parquet(root / entry["path"])
        ok, detail = evaluation_feasible(
            entry, frame, args.queries_per_class, args.support_size, args.min_class_rows,
            args.regression_queries,
        )
        if not ok:
            skipped.append((entry["table_id"], detail))
            print(f"  skip   {entry['table_id']:46} {detail}", flush=True)
            continue
        is_regression = str(entry.get("task_type")) == "regression"
        records.append(TableRecord(
            table_id=entry["table_id"],
            # A dataset's splits share a family so aggregates count the dataset
            # once; a standalone table is its own family.
            source_family_id=str(entry.get("source_family_id") or entry["table_id"]),
            task_type=TaskType.REGRESSION if is_regression else TaskType.CLASSIFICATION,
            split="evaluation",
            row_count=int(entry["row_count"]),
            feature_count=int(entry["feature_count"]),
            # A class count on a regression table is meaningless, and the loader
            # validates it against the table it reads back.
            class_count=None if is_regression else int(entry["n_classes"]),
        ))
        print(f"  accept {entry['table_id']:46} {detail}", flush=True)

    if not records:
        raise SystemExit("no table can supply an evaluation episode")
    split = TableSplitManifest.build(
        records, seed=args.seed, generation_version=args.generation_version,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split.to_dict(), indent=2))
    print(f"\n{len(records)} evaluation tables ({len(skipped)} skipped) -> {split.manifest_id}")
    families = len({r.source_family_id for r in records})
    print(f"covering {families} source families")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
