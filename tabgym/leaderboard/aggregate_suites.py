"""Pool the tables of BeyondArena, STRABLE and MulTaBench under one label.

``pool_suites`` adds rows under ``aggregate`` (and ``aggregate<suffix>`` for
every label suffix that all three suites have, for example ``-budget64k`` or
``-full-support``). The Elo fit then rates every model on the games of all
three suites at once:

- Each table keeps the protocol metric of its own suite. Only those rows are
  pooled, so the pooled label has no side-analysis metric.
- The dataset and dataset-group names get a ``<suite>/`` prefix. Two suites
  that share a dataset name stay two datasets, and the cluster bootstrap
  resamples each one on its own.
- Each dataset carries one unit of weight, the same rule as inside a suite.
  A suite with more datasets therefore carries more weight.
- A task that more than one suite packaged (the same source and the same
  target, `cross_suite_duplicates.SAME_TASK_GROUPS`) is one dataset: its copies
  share one dataset group, so they carry one unit of weight together and the
  cluster bootstrap resamples them as one. `merge_same_task=False` keeps the
  copies apart.
- A (model, shot) cell of one task type (classification or regression)
  enters a pooled label only if the model has that cell, for that task type,
  on all three suites. A model with a gap on one suite would otherwise be
  rated on a different mix of suites than its opponents.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from tabgym.benchmark.protocols import AGGREGATE, AGGREGATE_SUITES, BENCHMARK_PROTOCOLS


def shared_suffixes(frame: pd.DataFrame, suites=AGGREGATE_SUITES) -> list[str]:
    """The label suffixes ("" for the plain render) that every suite has."""

    # The image half of MulTaBench has its own board and joins no pooled fit.
    labels = {label for label in frame["benchmark"].astype(str) if not label.startswith("multabench-image")}
    per_suite = [{label[len(suite):] for label in labels
                  if label == suite or label.startswith(f"{suite}-")} for suite in suites]
    return sorted(set.intersection(*per_suite)) if per_suite else []


def pooled_rows(frame: pd.DataFrame, suffix: str = "", suites=AGGREGATE_SUITES,
                metric: str | None = None, merge_same_task: bool = True,
                partial_models: Iterable[str] = (), positions: dict | None = None) -> pd.DataFrame:
    """The protocol rows of ``<suite><suffix>`` for every suite, under ``aggregate<suffix>``.

    ``metric`` pools the rows of that one metric instead, for a figure that
    reads one metric on every table (a mean ROC AUC), not for an Elo fit.
    A (model, shot) cell enters only if the model has it on every suite. A model
    in ``partial_models`` is the exception: it enters with the suites that it has.
    ``positions`` maps each label to the row positions that have it, for a
    caller that pools many suffixes of one frame.
    """

    from tabgym.data.cross_suite_duplicates import same_task_key

    parts = []
    for suite in suites:
        if positions is None:
            rows = frame[frame["benchmark"].eq(f"{suite}{suffix}")]
        else:
            rows = frame.iloc[positions.get(f"{suite}{suffix}", [])]
        wanted = rows["class_kind"].map(BENCHMARK_PROTOCOLS[suite]) if metric is None else metric
        rows = rows[rows["metric"].eq(wanted)]
        if rows.empty:
            return frame.iloc[0:0]
        group = rows["dataset_group"] if "dataset_group" in rows else rows["dataset"]
        group = group.where(group.notna(), rows["dataset"]).astype(str)
        pooled_group = f"{suite}/" + group
        if merge_same_task:
            shared = group.map({g: same_task_key(suite, g) for g in group.unique()})
            pooled_group = shared.where(shared.notna(), pooled_group)
        parts.append(rows.assign(
            benchmark=f"{AGGREGATE}{suffix}", suite=suite,
            dataset=f"{suite}/" + rows["dataset"].astype(str), dataset_group=pooled_group,
        ))
    pooled = pd.concat(parts, ignore_index=True)
    # A cell is complete per task type: a regression cell on one suite does not
    # fill the gap of a classification cell there.
    key = ["model", "shot", "task_type"] if "task_type" in pooled else ["model", "shot"]
    cells = pooled.groupby(key, dropna=False)["suite"].nunique()
    complete = cells[cells.eq(len(suites))].index
    keep = pd.MultiIndex.from_frame(pooled[key]).isin(complete)
    keep |= pooled["model"].astype(str).isin(set(partial_models)).to_numpy()
    return pooled[keep]


def pool_suites(frame: pd.DataFrame, suites=AGGREGATE_SUITES, merge_same_task: bool = True,
                partial_models: Iterable[str] = ()) -> pd.DataFrame:
    """``frame`` plus the pooled rows of every suffix that all suites share.

    ``partial_models`` enter the pooled rows with the suites that they have (see ``pooled_rows``).
    """

    suffixes = shared_suffixes(frame, suites)
    # One pass over the label column gives the rows of every label.
    positions = frame.groupby("benchmark", sort=False).indices if suffixes else None
    pooled = [pooled_rows(frame, suffix, suites, merge_same_task=merge_same_task, partial_models=partial_models,
                          positions=positions) for suffix in suffixes]
    pooled = [rows for rows in pooled if not rows.empty]
    return pd.concat([frame, *pooled], ignore_index=True) if pooled else frame


#: The label of the binned MulTaBench regression tables, and the label that
#: pools them with the native MulTaBench classification tables.
MULTABENCH_BINNED = "multabench-binned"
MULTABENCH_CLS_BINNED = "multabench-cls-binned"


def pool_multabench_binned(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` plus the rows of ``multabench-cls-binned<suffix>``.

    For each suffix ("" or for example ``-budget64k``) that has binned rows, the
    pooled label holds the classification rows of ``multabench<suffix>`` and the
    rows of ``multabench-binned<suffix>``. The native tasks are the tables of
    ``multabench-core``, so their existing scores enter the fit as they are.
    A (model, shot) cell enters only if the model has it on both parts.
    """

    parts = pooled_multabench_rows(frame)
    return pd.concat([frame, *parts], ignore_index=True) if parts else frame


def pooled_multabench_rows(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """The frames of the rows that ``pool_multabench_binned`` adds."""

    labels = set(frame["benchmark"].astype(str))
    binned_labels = [label for label in sorted(labels)
                     if label == MULTABENCH_BINNED or label.startswith(f"{MULTABENCH_BINNED}-")]
    if not binned_labels:
        return []
    # One pass over the label column gives the rows of every label; a string
    # comparison of the column for each label is much slower.
    codes, names = pd.factorize(frame["benchmark"])
    code_of = {name: code for code, name in enumerate(names)}
    classification = frame["task_type"].eq("classification").to_numpy()
    parts = []
    for label in binned_labels:
        suffix = label[len(MULTABENCH_BINNED):]
        native = frame[(codes == code_of.get(f"multabench{suffix}", -2)) & classification]
        binned = frame[codes == code_of[label]]
        if native.empty or binned.empty:
            continue
        pooled = pd.concat([native.assign(part="native"), binned.assign(part="binned")], ignore_index=True)
        cells = pooled.groupby(["model", "shot"])["part"].nunique()
        complete = cells[cells.eq(2)].index
        keep = pd.MultiIndex.from_frame(pooled[["model", "shot"]]).isin(complete)
        parts.append(pooled[keep].drop(columns="part").assign(benchmark=f"{MULTABENCH_CLS_BINNED}{suffix}"))
    return parts


#: The caption sentence for a figure drawn from a pooled label.
POOLED_CAPTION = (" One fit pools the tables of BeyondArena, STRABLE and MulTaBench; each table keeps its "
                  "own suite's protocol metric and each dataset one unit of weight, so a suite with more "
                  "datasets weighs more. A task that two or three suites packaged (the same source and target: "
                  "Kickstarter, fake job postings, CFPB complaints, Lending Club, Michelin, wine and Mercari "
                  "prices) is one dataset, its copies sharing one unit of weight. A model enters a k only if it "
                  "has that k on all three suites.")
