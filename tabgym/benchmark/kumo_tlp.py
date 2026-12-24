"""Kumo-Labs Tabular Language Predictor (TLP) as the episode baseline `kumo-tlp`.

TLP (`nvidia/Kumo-Labs-Tabular-Language-Predictor`, arXiv 2612.11190) puts the
Kumo Tabular in-context encoder in front of Nemotron 3 Nano 4B. The encoder
reads the support rows; a projector gives the language model one token per
encoder view for each query row; the language model reads a prompt with the
table description, the column descriptions, the class names and the query row,
and gives the class probabilities. It does classification with at most 8
classes. `structured-data-models` has the class only on GitHub, so the model
runs in its own venv (`ops/requirements/kumo-tlp-py311.txt`).

The text input is the real-target schema card of the task (the cards of the
`<suite>-schema-card-real-target` arms): the Table line is the table
description, each column line is a column description, and the Target line is
the description of the target column. The target column has its upstream name
from the vendored target-name maps. A task with no card (the wide BeyondArena
tables that got no card) gets no description. The frame follows the authors'
harness (`benchmark/tabular/tlp/main.py`): a numeric column is numerical and
every other column is a category of its value's text, with the real column
names. The fit uses one estimator, as the authors' harness does.

TLP writes each text cell of a query row into the prompt in full. A cell above
`TLP_MAX_CELL_TOKENS` tokens of the TLP tokenizer keeps only its first
`TLP_MAX_CELL_TOKENS` tokens, in the support rows and in the query rows, so
that the prompt of each row fits the card. A cell at or below the cap does not
change, and the execution version is the same with the cap.
"""

from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path

TLP_REPO = "nvidia/Kumo-Labs-Tabular-Language-Predictor"
TLP_REVISION = "v1"
SDM_COMMIT = "b67217e3c675fbe1b5d1b73ea60fb8ff3f02c59b"
TLP_MAX_CLASSES = 8
TLP_NUM_ESTIMATORS = 1
#: Query rows per predict call, as in the authors' harness.
TLP_BATCH_SIZE = 512
#: The most tokens of one text cell. The longest prompt that fitted a 95 GiB card
#: before the cap had 69,307 tokens, and the shortest prompt that did not fit had 92,177.
TLP_MAX_CELL_TOKENS = 65536

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference"
#: {table id prefix: (target-name map file, its content id)}.
TARGET_NAME_MAPS = {
    "ba-": ("target_names.json", "target-names-f51ad9a7648c8ff73be1"),
    "mt-": ("target_names.json", "target-names-f51ad9a7648c8ff73be1"),
    "st-": ("target_names_strable.json", "target-names-5063eda398fffb072329"),
}
#: {table id prefix: (card manifest under the artifact root, its manifest id)}.
CARD_MANIFESTS = {
    "ba-": ("table-cards/beyondarena/cards-real-target.json", "table-cards-735f1f88661e8f7c1e6d"),
    "st-": ("table-cards/strable/cards-real-target-v2.json", "table-cards-369b79273de0e60c1736"),
    "mt-": ("table-cards/multabench-full/cards-real-target.json", "table-cards-2fa4e25025eb3a8887d3"),
}
KUMO_TLP_EXECUTION_VERSION = (
    f"kumo-labs-tlp-{TLP_REVISION}-sdm-{SDM_COMMIT[:8]}-{TLP_NUM_ESTIMATORS}est-authors-frame-v1"
    "-real-target-cards-" + "-".join(card_id.removeprefix("table-cards-")[:8]
                                     for _, card_id in CARD_MANIFESTS.values())
)
_SPLIT_SUFFIX = re.compile(r"-[sf]\d+$")


def _prefix(table_id: str) -> str:
    for prefix in CARD_MANIFESTS:
        if table_id.startswith(prefix):
            return prefix
    raise ValueError(f"kumo-tlp has no card manifest and target-name map for table {table_id}")


@functools.cache
def _target_names(prefix: str) -> dict[str, str]:
    name, expected = TARGET_NAME_MAPS[prefix]
    payload = json.loads((REFERENCE / name).read_text(encoding="utf-8"))
    if payload["map_id"] != expected:
        raise ValueError(f"{name} has map id {payload['map_id']}; kumo-tlp needs {expected}")
    return payload["names"]


@functools.cache
def _cards(prefix: str) -> dict[str, dict]:
    relative, expected = CARD_MANIFESTS[prefix]
    root = Path(os.environ.get("TABGYM_ARTIFACT_ROOT", Path.home() / "tabgym-artifacts"))
    payload = json.loads((root / relative).read_text(encoding="utf-8"))
    if payload["manifest_id"] != expected:
        raise ValueError(f"{relative} has manifest id {payload['manifest_id']}; kumo-tlp needs {expected}")
    cards = payload["cards"]
    return {card["table_id"]: card for card in (cards.values() if isinstance(cards, dict) else cards)}


def target_name(table_id: str) -> str:
    """The upstream name of the target of `table_id`."""

    prefix = _prefix(table_id)
    family = _SPLIT_SUFFIX.sub("", table_id)
    names = _target_names(prefix)
    if family not in names:
        raise ValueError(f"{family}: the target-name map has no name")
    return names[family]


def table_text(table_id: str, columns: list[str], target: str) -> tuple[str | None, dict[str, str]]:
    """The table description and the column descriptions of `table_id` from its card.

    A card line for a column that the episode does not show is left out. The
    Target line describes the target column `target`.
    """

    from tabgym.data.table_cards import parse_card

    card = _cards(_prefix(table_id)).get(table_id)
    if card is None or card.get("fallback") or not card.get("text"):
        return None, {}
    parsed = parse_card(card["text"])
    shown = set(columns)
    descriptions = {name: meaning for name, meaning in parsed.columns if name in shown}
    descriptions[target] = parsed.target_line
    return parsed.table_line or None, descriptions


def tlp_frames(frame, feature_ids, support_row_ids, query_row_id):
    """The support and query rows with the real column names, as the authors' harness gives them.

    A numeric (or boolean) column becomes float; every other column becomes the
    text of its values, with a missing cell kept missing. The two frames have
    the same dtype for each column, and `predict_proba` reads the column type
    from it: a text column is `object` also when all its support cells are
    missing. A text column with no value in the support and the query rows
    becomes an empty float column.
    """

    import numpy as np
    import pandas as pd

    query_ids = list(query_row_id) if isinstance(query_row_id, (list, tuple)) else [query_row_id]
    support = frame.loc[list(support_row_ids), list(feature_ids)].copy()
    query = frame.loc[query_ids, list(feature_ids)].copy()
    support.columns = query.columns = [str(name) for name in feature_ids]
    for column in support.columns:
        values = pd.concat([support[column], query[column]])
        numeric = pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype)
        empty = not numeric and bool(values.isna().all())
        for part in (support, query):
            if numeric:
                part[column] = part[column].astype("float64")
            elif empty:
                part[column] = pd.Series(np.nan, index=part.index, dtype="float64")
            else:
                # pandas infers float or datetime for a part with no value: keep `object`.
                text = [value if pd.isna(value) else str(value) for value in part[column].astype(object)]
                part[column] = pd.Series(text, index=part.index, dtype=object)
    return support, query


def cap_cell(text: str, tokenizer, max_tokens: int = TLP_MAX_CELL_TOKENS) -> str:
    """`text` cut after its first `max_tokens` tokens; a shorter text comes back as it is."""

    if len(text) * 4 <= max_tokens:
        return text
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    if len(offsets) <= max_tokens:
        return text
    return text[:offsets[max_tokens - 1][1]]


def cap_cells(frame, tokenizer, max_tokens: int = TLP_MAX_CELL_TOKENS):
    """`frame` with each text cell cut by `cap_cell`; the same frame if no cell is above the cap."""

    capped = None
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        values = frame[column].tolist()
        new = [cap_cell(value, tokenizer, max_tokens) if isinstance(value, str) else value for value in values]
        if any(a is not b for a, b in zip(new, values)):
            capped = frame.copy() if capped is None else capped
            capped[column] = type(frame[column])(new, index=frame.index, dtype=object)
    return frame if capped is None else capped


class KumoLabsTLPEstimator:
    """TLP for one support set and its query rows.

    The constructor loads the weights once; `predict_proba` fits the support
    set and returns one `{class: probability}` per query row.
    """

    def __init__(self, seed: int):
        import torch
        from sdm.models.kumo import KumoLabsTLP

        self.random_state = seed
        self.device = torch.device("cuda" if torch.cuda.device_count() > 0 else "cpu")
        try:
            self.model = KumoLabsTLP(device=self.device)
        except Exception as error:
            # A fault of the environment (a missing package or weight file): the
            # scorer stops the cell on an ImportError and keeps its checkpoint.
            raise ImportError(f"kumo-tlp did not load: {type(error).__name__}: {error}") from error

    def _predict(self, queries, count: int) -> list:
        """The predictions of the query rows in batches; a batch that does not fit the card is halved."""

        import torch

        outs, start, size = [], 0, TLP_BATCH_SIZE
        while start < count:
            try:
                outs.append(self.model.predict(queries[start:start + size]))
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                torch.cuda.empty_cache()
                continue
            start += size
        return outs

    def predict_proba(self, table_id: str, x_support, labels, x_query) -> list[dict[str, float]]:
        import pandas as pd
        import sdm
        import torch

        classes = sorted(pd.Series(labels).astype(str).unique())
        if len(classes) > TLP_MAX_CLASSES:
            raise ValueError(f"kumo-tlp supports at most {TLP_MAX_CLASSES} classes (got {len(classes)})")
        target = target_name(table_id)
        if target in x_support.columns:
            target = f"{target} (target)"
        description, column_descriptions = table_text(table_id, list(x_support.columns), target)
        tokenizer = self.model.lm.tokenizer
        x_support, x_query = cap_cells(x_support, tokenizer), cap_cells(x_query, tokenizer)
        stypes = {column: (sdm.Stype.numerical if pd.api.types.is_float_dtype(x_support[column].dtype)
                           else sdm.Stype.categorical) for column in x_support.columns}
        x = sdm.TableTensor.from_pandas(df=x_support, stypes=stypes, device=self.device)
        y = sdm.TableTensor.from_pandas(
            df=pd.DataFrame({target: pd.Series(labels).astype(str).to_numpy()}),
            stypes={target: sdm.Stype.categorical}, device=self.device)
        queries = sdm.TableTensor.from_pandas(df=x_query, stypes=stypes, device=self.device)
        generator = torch.Generator(self.device).manual_seed(int(self.random_state))
        try:
            with torch.inference_mode():
                self.model.fit(x=x, y=y, num_estimators=TLP_NUM_ESTIMATORS, generator=generator,
                               description=description, column_descriptions=column_descriptions or None)
                outs = self._predict(queries, len(x_query))
        finally:
            self.model.clear()
        names = [str(name) for name in outs[0].numerical_columns]
        probabilities = torch.cat([out.numerical for out in outs]).float().cpu().numpy()
        return [{name: float(value) for name, value in zip(names, line)} for line in probabilities]
