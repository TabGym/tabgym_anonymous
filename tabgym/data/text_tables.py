"""Which evaluation tables have text, by each suite's own definition.

BeyondArena: the upstream `has_text` flag of the vendored task metadata
(`reference/BeyondArena_tasks_metadata.csv`). TabArena calls a column text when
AutoGluon's type inference finds text in it (a string column, more than 1%
distinct values, and at least 3 words on average over the distinct values) or
when the curated `dtypes.json` gives it the pandas `string` dtype; `has_text`
means that at least one feature column is text. These are the 16 datasets for
which upstream ships `tabarena_text_cache.parquet`. The curated dtype decides
for most of them: a curated categorical is never text, and a `string` column of
codes (SMILES, identifiers) always is.

STRABLE (string-heavy tables) and the text half of MulTaBench are text suites
by design, so every one of their tables counts as a text table.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pandas as pd

METADATA = Path(__file__).with_name("reference") / "BeyondArena_tasks_metadata.csv"
CORE_TASKS = Path(__file__).with_name("reference") / "BeyondArena_core_tasks.csv"


@cache
def beyondarena_text_datasets() -> frozenset[str]:
    """The BeyondArena core datasets that upstream flags `has_text`."""

    metadata = pd.read_csv(METADATA)
    core = set(pd.read_csv(CORE_TASKS)["dataset"])
    rows = metadata[metadata["tabarena_task_name"].isin(core) & metadata["has_text"]]
    return frozenset(rows["dataset_name"])


def text_table_episodes(episodes) -> list:
    """The episodes whose table is a text table (`is_text_table` of the table id)."""

    episodes = list(episodes)
    keep = is_text_table(pd.Series([episode.table_id for episode in episodes], dtype=object))
    return [episode for episode, text in zip(episodes, keep.to_numpy()) if text]


def is_text_table(dataset_group: pd.Series) -> pd.Series:
    """True for each row whose dataset is a text table.

    `dataset_group` is the results frame's group key: `ba-<dataset>` for
    BeyondArena (a `-s<split>` suffix is accepted), `st-...` for STRABLE and
    `mt-...` for MulTaBench.
    """

    group = dataset_group.astype(str)
    beyondarena = group.str.startswith("ba-")
    name = group.str.removeprefix("ba-").str.replace(r"-s\d+$", "", regex=True)
    other_text = group.str.startswith(("st-", "mt-"))
    return (beyondarena & name.isin(beyondarena_text_datasets())) | other_text
