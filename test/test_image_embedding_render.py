"""PCA image features on a NormalizedTable for the embedding render."""

import json

import numpy as np
import pandas as pd
import pytest

from tabgym.data.image_embeddings import embedding_paths, embed_tables_for_render
from tabgym.data.tables import NormalizedTable
from tabgym.core.targets import TaskType

ROWS = tuple(f"r{i}" for i in range(6))
SHAS = [f"{i:016x}" for i in range(6)]
SPLIT = {"t": (ROWS[:4], ROWS[4:])}


def make_corpus(tmp_path):
    rng = np.random.default_rng(0)
    table_path, sidecar_path = embedding_paths(tmp_path)
    table_path.parent.mkdir(parents=True)
    frame = pd.DataFrame(rng.normal(size=(6, 384)).astype(np.float32),
                         columns=[f"d{i}" for i in range(384)])
    frame.insert(0, "sha16", SHAS)
    frame.to_parquet(table_path, index=False)
    sidecar_path.write_text(json.dumps({"model": "m", "revision": "r", "dim": 384, "images": 6}))
    return tmp_path


def make_table(cells=None, with_image=True):
    cells = cells if cells is not None else [f"<image:{sha}>" for sha in SHAS]
    features = pd.DataFrame({"x": np.arange(6.0)}, index=ROWS)
    if with_image:
        features["poster"] = pd.Series(cells, index=ROWS, dtype=object)
    target = pd.Series(["a", "b", "a", "b", "a", "b"], index=ROWS)
    return NormalizedTable("t", "t", TaskType.CLASSIFICATION, features, target, ROWS, "y")


def test_embed_tables_for_render_fits_on_train_rows(tmp_path):
    corpus = make_corpus(tmp_path)
    table = make_table()
    tables = embed_tables_for_render([table], corpus, SPLIT, components=2)
    frame = tables[0].image_embeddings["poster"]
    assert list(frame.columns) == ["e1", "e2"] and tuple(frame.index) == table.row_ids
    assert frame.dtypes.eq(np.float32).all()
    assert np.allclose(frame.loc[list(ROWS[:4])].mean(), 0, atol=1e-5)
    tables[0].validate()


def test_missing_query_image_takes_train_mean(tmp_path):
    corpus = make_corpus(tmp_path)
    cells = [f"<image:{sha}>" for sha in SHAS]
    cells[5] = None
    tables = embed_tables_for_render([make_table(cells)], corpus, SPLIT, components=2)
    frame = tables[0].image_embeddings["poster"]
    assert np.isfinite(frame.to_numpy()).all()
    assert np.allclose(frame.loc["r5"].to_numpy(), 0, atol=1e-5)


def test_no_train_image_raises(tmp_path):
    corpus = make_corpus(tmp_path)
    cells = [None] * 4 + [f"<image:{sha}>" for sha in SHAS[4:]]
    with pytest.raises(ValueError, match="t: no train row has an image in column poster"):
        embed_tables_for_render([make_table(cells)], corpus, SPLIT, components=2)


def test_table_without_images_unchanged(tmp_path):
    corpus = make_corpus(tmp_path)
    table = make_table(with_image=False)
    tables = embed_tables_for_render([table], corpus, SPLIT, components=2)
    assert tables[0] is table and table.image_embeddings is None
