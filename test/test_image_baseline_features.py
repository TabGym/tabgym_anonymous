"""Image columns reach the fitted baselines as DINOv3 PCA features, never as e5 text."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from tabgym.benchmark import episode_baselines as eb
from tabgym.benchmark.episode_baselines import (
    IMAGE_EMBEDDING_SUFFIX, XGB_EXECUTION_VERSION, embed_image_columns, execution_version, features_for,
)
from tabgym.leaderboard.explorer_data import reported_execution_versions

N = 60
FEATURE_IDS = ["price", "colour", "photo"]
SUPPORT_IDS = [f"r{i}" for i in range(40)]
QUERY_ID = "r41"


def _sha(i):
    return hashlib.sha256(str(i).encode()).hexdigest()[:16]


@pytest.fixture
def image_frame():
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        "price": rng.rand(N) * 100,
        "colour": rng.choice(["red", "green", "blue"], size=N),
        "photo": [f"<image:{_sha(i)}>" for i in range(N)],
    }, index=[f"r{i}" for i in range(N)])


@pytest.fixture
def fake_dino(monkeypatch, tmp_path):
    """A tiny embedding cache for every marker of image_frame, and an e5 embedder that must not run."""
    from tabgym.data.image_embeddings import embedding_paths

    table, sidecar = embedding_paths(tmp_path)
    table.parent.mkdir(parents=True)
    shas = [_sha(i) for i in range(N)]
    vectors = np.stack([np.random.RandomState(i).rand(384) for i in range(N)]).astype(np.float32)
    frame = pd.DataFrame(vectors, columns=[f"d{i}" for i in range(384)])
    frame.insert(0, "sha16", shas)
    frame.to_parquet(table, index=False)
    sidecar.write_text(json.dumps({"model": "m", "revision": "rev1", "dim": 384, "images": N}))
    (tmp_path / "images").mkdir()
    monkeypatch.setattr(eb, "IMAGE_EMBEDDER", eb._ImageEmbedder())

    class FakeText:
        def embed(self, texts):
            raise AssertionError("an image marker reached the e5 embedder")

    monkeypatch.setattr(eb, "TEXT_EMBEDDER", FakeText())
    return tmp_path / "images"


def _canonical(frame, rows, query):
    return eb._select_rows(frame, FEATURE_IDS, rows, query)


def test_image_columns_become_30_pca_columns_fit_on_support(image_frame, fake_dino):
    IMAGE_ROOT = fake_dino
    frame = image_frame.rename(columns=lambda c: c)
    s, q = _canonical(frame, SUPPORT_IDS, [QUERY_ID])
    s, q = embed_image_columns(s, q, [2], IMAGE_ROOT)
    assert [c for c in s.columns if c.startswith("f2_img_")] == [f"f2_img_{i}" for i in range(30)]
    assert "f2" not in s.columns and list(q.columns) == list(s.columns)


def test_pca_components_cap_at_support_size(image_frame, fake_dino):
    IMAGE_ROOT = fake_dino
    s, q = _canonical(image_frame, SUPPORT_IDS[:4], [QUERY_ID])
    s, _ = embed_image_columns(s, q, [2], IMAGE_ROOT)
    assert sum(c.startswith("f2_img_") for c in s.columns) == 4


def test_missing_image_cell_takes_the_support_mean(image_frame, fake_dino):
    IMAGE_ROOT = fake_dino
    frame = image_frame.copy()
    frame.loc[QUERY_ID, "photo"] = None
    s, q = _canonical(frame, SUPPORT_IDS, [QUERY_ID])
    _, q = embed_image_columns(s, q, [2], IMAGE_ROOT)
    assert np.allclose(q.filter(like="f2_img_").to_numpy(), 0, atol=1e-4)


def test_text_suite_contract_is_unchanged():
    assert execution_version("xgb", has_images=False) == XGB_EXECUTION_VERSION
    assert execution_version("xgb", has_images=True) == XGB_EXECUTION_VERSION + IMAGE_EMBEDDING_SUFFIX
    assert execution_version("xgb", True) in reported_execution_versions("xgb")
    assert XGB_EXECUTION_VERSION in reported_execution_versions("xgb")
    assert execution_version("ctx", True) == execution_version("ctx", False)


def test_unembedded_model_refuses_image_table(image_frame):
    with pytest.raises(ValueError):
        features_for("ctx", image_frame, FEATURE_IDS, SUPPORT_IDS, QUERY_ID, image_root="x")


def test_image_marker_is_never_embedded_as_text(image_frame, fake_dino):
    IMAGE_ROOT = fake_dino
    # 60 distinct marker strings would pass the text rule; the fake e5 embedder raises if one arrives.
    assert eb.is_text_column(image_frame["photo"])
    assert eb.text_columns_of(image_frame, FEATURE_IDS, skip=eb.image_positions_of(image_frame, FEATURE_IDS)) == []
    for model in ("xgb", "light", "tabfm"):
        x_s, x_q = features_for(model, image_frame, FEATURE_IDS, SUPPORT_IDS, QUERY_ID, image_root=IMAGE_ROOT)
        cols = list(x_s.columns)
        assert not any(c == "f2" or "_e5_" in c for c in cols)
        assert sum(c.startswith("f2_img_") for c in cols) == 30
        assert len(x_q) == 1


def test_image_table_needs_an_image_root(image_frame, fake_dino):
    with pytest.raises(ValueError):
        features_for("xgb", image_frame, FEATURE_IDS, SUPPORT_IDS, QUERY_ID)


def test_missing_sha_is_a_clear_error(image_frame, fake_dino):
    frame = image_frame.copy()
    frame.loc["r3", "photo"] = "<image:" + "f" * 16 + ">"
    s, q = _canonical(frame, SUPPORT_IDS, [QUERY_ID])
    with pytest.raises(KeyError, match="ffffffffffffffff"):
        embed_image_columns(s, q, [2], fake_dino)


def test_missing_embedding_file_names_the_command(tmp_path):
    from tabgym.data.image_embeddings import read_embeddings

    with pytest.raises(FileNotFoundError, match="tabgym.data.image_embeddings"):
        read_embeddings(tmp_path)


def test_cache_writer_encodes_three_pngs_and_is_idempotent(tmp_path):
    from PIL import Image

    from tabgym.data.image_embeddings import read_embeddings, write_embeddings

    (tmp_path / "images").mkdir()
    shas = []
    for i in range(3):
        sha = f"{i:016x}"
        Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(tmp_path / "images" / f"{sha}.png")
        shas.append(sha)
    calls = []

    def encoder(images):
        calls.append(len(images))
        return np.stack([np.full(384, np.asarray(im)[0, 0, 0], np.float32) for im in images])

    meta = write_embeddings(tmp_path, encoder, batch_size=2)
    assert meta["images"] == 3 and meta["dim"] == 384 and calls == [2, 1]
    vectors, sidecar = read_embeddings(tmp_path)
    assert sorted(vectors) == shas and vectors[shas[1]][0] == 40 and sidecar["revision"] == meta["revision"]
    write_embeddings(tmp_path, lambda images: pytest.fail("encoder ran on a complete cache"))
