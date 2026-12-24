"""TILE text features for a fitted baseline, from cached cell embeddings.

TILE (Lefebvre et al., 2026, https://github.com/soda-inria/tile) writes each
row as one text, "The <column> is <value>. ...", and mean-pools the hidden
states of Llama-3.1-8B, cut after layer 14, over the tokens of each cell. So
the embedding of a cell sees the cells before it in the row. `TILEFeatures`
then builds the input of the learner: 30 PCA components per string column,
the numbers and dates, and the out-of-fold target encoding of the string
columns whose values repeat. This module follows the MulTaBench wrapper
(`multabench/interfaces/tile/`, commit 404f996) with the support rows of an
episode as the training rows.

The embeddings use no label, so they are a function of the row only. The GPU
stage (`tools/embed_tile_cache.py`) writes them to one cache per table, keyed
by the row text. This module only reads the cache; a missing row is a
`KeyError`, never a live embedding.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

#: A longer cell value is cut, as in the MulTaBench wrapper: one Zomato row
#: would otherwise not fit on an 80 GB card.
MAX_CELL_CHARS = 32_768
TILE_COMMIT = "85f3c6b883c53d342dc37482568197a1bb45adf4"
LLAMA_REPO = "meta-llama/Llama-3.1-8B"
LLAMA_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
TILE_LAYER = 14
TARGET_ENCODING_DEFAULT = "default"
TARGET_ENCODING_DROPPED = "dropped"
#: The fitted `TILEFeatures` of the last call, for the tests.
LAST_FEATURES: dict = {}


def tile_table(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows as TILE reads them: category and string columns as `object`."""

    columns = frame.select_dtypes(include=["category", "string"]).columns
    return frame.astype({column: object for column in columns})


def serialize_rows(frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The text and the cell spans of each row, as TILE serializes it, with long values cut."""

    from tile.embeddings import serialize

    table = tile_table(frame).copy()
    # Each date or duration as the string of its own value: `astype(str)` in
    # TILE's `serialize` formats such a column by all its values (a date
    # without its time when every value in the frame is at midnight), so the
    # text of a row would depend on the other rows of the frame.
    for column in table.select_dtypes(include=["datetime", "datetimetz", "timedelta"]).columns:
        table[column] = table[column].map(lambda v: None if pd.isna(v) else str(v)).astype(object)
    for column in table.select_dtypes(include=["object"]).columns:
        table[column] = table[column].map(lambda v: v[:MAX_CELL_CHARS] if isinstance(v, str) else v)
    return serialize(table)


def row_key(text: str) -> str:
    """The cache key of a row: the sha1 of its text."""

    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def object_columns(frame: pd.DataFrame) -> list[str]:
    """The columns that can be string columns of TILE: the cache holds the cells of each of them."""

    return [str(c) for c in tile_table(frame).select_dtypes(include=["object"]).columns]


def cache_name(table_id: str) -> str:
    """The cache directory of a table: one per dataset.

    The folds of a dataset (`-f<i>`) and its binned twin (`-q<n>`) hold the
    same rows, and the cache key is the row text, so they share one cache.
    """

    name = re.sub(r"(-q\d+)?-f\d+$", "", table_id)
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


class TileCache:
    """The cell embeddings of one table: `<directory>/<table>/cells.npz` and `meta.json`.

    `cells.npz` holds `keys` (row keys) and `cells`, float16 of shape
    (n_rows, n_columns, hidden); `meta.json` names the columns in that order.
    """

    def __init__(self, directory: Path, table_id: str):
        self.table_id = table_id
        self.path = Path(directory) / cache_name(table_id)
        self._keys: dict[str, int] | None = None
        self._cells = None
        self._columns: list[str] = []

    def _load(self):
        if self._keys is not None:
            return
        self._keys, self._cells, self._columns = {}, None, []
        if (self.path / "cells.npz").exists():
            data = np.load(self.path / "cells.npz")
            self._columns = json.loads((self.path / "meta.json").read_text())["columns"]
            self._cells = data["cells"]
            self._keys = {str(k): i for i, k in enumerate(data["keys"])}

    def keys(self) -> set[str]:
        self._load()
        return set(self._keys)

    def lookup(self, texts: list[str], string_columns: list[str]) -> np.ndarray:
        """(n_string_columns, n_rows, hidden), float16, for these row texts."""

        self._load()
        positions = []
        for text in texts:
            key = row_key(text)
            if key not in self._keys:
                raise KeyError(f"TILE cache of {self.table_id} has no row {key}")
            positions.append(self._keys[key])
        missing = [c for c in string_columns if c not in self._columns]
        if missing:
            raise KeyError(f"TILE cache of {self.table_id} has no column {missing}")
        columns = [self._columns.index(c) for c in string_columns]
        if not texts:
            return np.empty((len(columns), 0, 0 if self._cells is None else self._cells.shape[2]), np.float16)
        return np.ascontiguousarray(self._cells[np.ix_(positions, columns)].transpose(1, 0, 2))

    def write(self, texts: list[str], columns: list[str], cells: np.ndarray, **meta) -> None:
        """Add the rows that are not in the cache yet; `cells` is (n_rows, n_columns, hidden)."""

        self._load()
        if self._columns and list(columns) != self._columns:
            raise ValueError(f"TILE cache of {self.table_id} has columns {self._columns}, not {list(columns)}")
        new = [i for i, t in enumerate(texts) if row_key(t) not in self._keys]
        new = list({row_key(texts[i]): i for i in new}.values())
        if not new:
            return
        keys = list(self._keys) + [row_key(texts[i]) for i in new]
        added = np.asarray(cells, np.float16)[new]
        stacked = added if self._cells is None else np.concatenate([self._cells, added])
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = self.path / "cells.tmp.npz"
        np.savez(tmp, keys=np.array(keys), cells=stacked)
        info = {"columns": list(columns), "table_id": self.table_id, "tile_commit": TILE_COMMIT,
                "llm": LLAMA_REPO, "llm_revision": LLAMA_REVISION, "layer": TILE_LAYER, **meta}
        (self.path / "meta.tmp.json").write_text(json.dumps(info, indent=1))
        os.replace(tmp, self.path / "cells.npz")
        os.replace(self.path / "meta.tmp.json", self.path / "meta.json")
        self._keys = {k: i for i, k in enumerate(keys)}
        self._cells, self._columns = stacked, list(columns)


class _NoTargetEncoder:
    """The target encoder of the fallback: no column."""

    columns_: list = []
    n_classes_ = 0

    def fit_transform(self, X, y, task, n_splits=5):
        return np.empty((len(X), 0))

    def transform(self, X):
        return np.empty((len(X), 0))


class _TargetEncodingFailed(Exception):
    pass


def _fit(table, y, embeddings, task):
    """`TILEFeatures().fit_transform` with its defaults, or without target encoding if that part fails."""

    from tile import features as tile_module

    original = tile_module.TargetEncoder

    class Guarded(original):
        def fit_transform(self, *args, **kwargs):
            try:
                return super().fit_transform(*args, **kwargs)
            except Exception as error:
                raise _TargetEncodingFailed(repr(error)) from error

    attempts = ((Guarded, TARGET_ENCODING_DEFAULT), (_NoTargetEncoder, TARGET_ENCODING_DROPPED))
    for encoder, mark in attempts:
        tile_module.TargetEncoder = encoder
        try:
            features = tile_module.TILEFeatures()
            return features, features.fit_transform(table, y, embeddings, task), mark
        except _TargetEncodingFailed:
            continue
        finally:
            tile_module.TargetEncoder = original
    raise AssertionError("unreachable")


def tile_inputs(support: pd.DataFrame, query: pd.DataFrame, y_support: pd.Series, task_type: str,
                cache) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The fit and predict frames of TILE for one support set.

    `support` and `query` hold the feature columns with their real names, in
    the table's own order, so that each row text is the one the cache holds.
    Every fit uses the support rows only. If the target encoder of
    `TILEFeatures` fails on the support, the fit runs again without the
    target-encoding columns and the result says `dropped`.
    """

    from tile.features import string_columns

    s_table, q_table = tile_table(support), tile_table(query)
    columns = string_columns(s_table)
    s_texts, _ = serialize_rows(support)
    q_texts, _ = serialize_rows(query)
    s_cells = cache.lookup(s_texts, columns)
    q_cells = cache.lookup(q_texts, columns)
    s_emb = {c: s_cells[i] for i, c in enumerate(columns)}
    q_emb = {c: q_cells[i] for i, c in enumerate(columns)}
    y = np.asarray(y_support.astype(str) if task_type == "classification" else y_support.astype(float))
    features, z_s, mark = _fit(s_table, y, s_emb, task_type)
    LAST_FEATURES["features"] = features
    # As the MulTaBench wrapper: the support rows get their PCA components from
    # the fitted reducers' transform, as the query rows do.
    start = 0
    for column in features.string_columns_:
        reducer = features.reducers_[column]
        width = reducer[-1].n_components_
        z_s[:, start:start + width] = reducer.transform(np.asarray(s_emb[column], np.float64))
        start += width
    z_q = features.transform(q_table, q_emb)
    names = _names(features)
    return (_frame(z_s, names, support.index), _frame(z_q, names, query.index),
            {"tile_target_encoding": mark})


def _names(features) -> list[str]:
    names = [f"{c}_txt_pca_{i}" for c in features.string_columns_
             for i in range(features.reducers_[c][-1].n_components_)]
    if features.other_columns_:
        names += [str(n) for n in features.vectorizer_.get_feature_names_out()]
    encoder = features.target_encoder_
    width = encoder.n_classes_ if encoder.n_classes_ > 2 else 1
    names += [f"{c}_te_{k}" for c in encoder.columns_ for k in range(width)]
    if len(names) != features.n_base_ or len(set(names)) != len(names):
        raise ValueError(f"{features.n_base_} TILE features named {names}")
    return names


def _frame(z: np.ndarray, names: list[str], index) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(z[:, :len(names)], dtype=float), index=index, columns=names)
