"""Image modality of the MulTaBench corpus builder and its image cache."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tabgym.data import multabench_corpus as mc
from tabgym.data.images import cache_image, image_columns, image_ref_sha, load_cached_image
from tabgym.data.multabench_corpus import IMAGE_SLUGS

FAKE = {
    "multabench-flower-bouquets": dict(target="rating", image_col="img", task_type="cls",
                                       problem_type="multiclass", num_classes=3),
    "multabench-mango-mass": dict(target="mass", image_col="img", task_type="reg",
                                  problem_type="regression", num_classes=""),
}


@pytest.fixture
def fake_image_download(tmp_path, monkeypatch):
    root = tmp_path / "download"
    rng = np.random.RandomState(0)
    rows = []
    for slug, spec in FAKE.items():
        folder = root / slug
        (folder / "images").mkdir(parents=True)
        n = 600
        names = [f"{i}.png" for i in range(n)]
        for i, name in enumerate(names):
            if i >= 5:  # the first 5 files stay missing
                Image.new("RGB", (30 + i % 7, 20), (i % 256, 50, 90)).save(folder / "images" / name)
        target = rng.choice(["a", "b", "c"], n) if spec["task_type"] == "cls" else rng.rand(n)
        seg = [f"/optic-cup/ORIGA-{i}.PNG" if i % 3 else None for i in range(n)]
        mixed = [f"/cup/{i}.png" if i % 10 else "Not Visible" for i in range(n)]
        prose = [f"see attached chart.png for case {i}" if i % 20 == 0 else f"note number {i}" for i in range(n)]
        pd.DataFrame({"img": names, "x": rng.rand(n), "seg": seg, "mixed": mixed, "prose": prose, spec["target"]: target}).to_csv(
            folder / "data.csv", index=False)
        rows.append({"slug": slug, "dataset_id": "", "target": spec["target"], "task_type": spec["task_type"],
                     "problem_type": spec["problem_type"], "num_rows": n, "num_features": 2,
                     "num_classes": spec["num_classes"], "modality": "image", "eligible": True,
                     "exclusion_reason": "", "kaggle_version": 1, "image_col": spec["image_col"]})
    csv = tmp_path / "image_tasks.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    monkeypatch.setattr(mc, "IMAGE_TASKS_CSV", csv)
    monkeypatch.setattr(mc, "_download", lambda slug: root / slug)


def build_image_corpus(out, folds, bin_regression=0, extra=()):
    argv = ["x", "--modality", "image", "--output", str(out), "--folds", *map(str, folds),
            "--bin-regression", str(bin_regression), *extra]
    old, sys.argv = sys.argv, argv
    try:
        assert mc.main() == 0
    finally:
        sys.argv = old
    return json.loads((out / "manifest.json").read_text())


def test_image_slugs_are_the_twenty_core_entries():
    assert len(IMAGE_SLUGS) == 20 and not any("-full-" in s for s in IMAGE_SLUGS)


def test_reference_lists_the_image_slugs():
    tasks = mc.load_reference(mc.IMAGE_TASKS_CSV)
    assert list(tasks.slug) == list(IMAGE_SLUGS)
    assert dict(zip(tasks.slug, tasks.kaggle_version.astype(int))) == mc.IMAGE_KAGGLE_VERSIONS
    assert set(tasks.modality) == {"image"} and tasks.eligible.all()
    assert (tasks.problem_type != "regression").sum() == 12


def test_cache_image_pads_to_448_and_is_content_addressed(tmp_path):
    src = tmp_path / "a.jpg"
    Image.new("RGB", (300, 120), "red").save(src)
    ref = cache_image(src, tmp_path / "cache")
    sha = image_ref_sha(ref)
    assert Image.open(tmp_path / "cache" / f"{sha}.png").size == (448, 448)
    assert cache_image(src, tmp_path / "cache") == ref
    assert load_cached_image(sha, tmp_path / "cache").size == (448, 448)
    with pytest.raises(FileNotFoundError):
        load_cached_image("0" * 16, tmp_path / "cache")


def test_cache_image_returns_none_for_missing_or_corrupt(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert cache_image(tmp_path / "nope.jpg", tmp_path / "c") is None
    assert cache_image(bad, tmp_path / "c") is None


def test_image_columns_detects_marker_columns():
    frame = pd.DataFrame({"img": ["<image:0123456789abcdef>", None], "x": ["a", "b"]})
    assert image_columns(frame) == ["img"]


def test_image_task_ids_and_manifest(tmp_path, fake_image_download):
    out = tmp_path / "corpus"
    manifest = build_image_corpus(out, folds=[0], bin_regression=4)
    ids = {t["table_id"] for t in manifest["tables"]}
    assert "mt-flower-bouquets-img-f0" in ids and "mt-mango-mass-img-q4-f0" in ids
    assert manifest["modality"] == "image" and manifest["image_root"] == "images"
    assert manifest["format_version"] == "multabench-corpus-v2" and manifest["suite"] == "multabench-image"
    pool = pd.read_parquet(out / manifest["tables"][0]["path"])
    assert image_columns(pool.drop(columns=["target", "__role__"])) != []
    assert all((out / "images" / f"{image_ref_sha(v)}.png").exists() for v in pool["img"].dropna())
    assert manifest["tables"][0]["skipped_missing_images"] == 5
    assert all(t["suite"] == "multabench-image" and t["modality"] == "image" for t in manifest["tables"])


def test_only_pool_rows_are_cached(tmp_path, fake_image_download):
    out = tmp_path / "corpus"
    manifest = build_image_corpus(out, folds=[0], extra=["--train-pool-cap", "20", "--test-pool-cap", "10"])
    shas = set()
    for entry in manifest["tables"]:
        pool = pd.read_parquet(out / entry["path"])
        shas |= {image_ref_sha(v) for v in pool["img"].dropna()}
    files = {p.stem for p in (out / "images").glob("*.png")}
    assert files == shas
    assert len(files) <= 2 * 30


def test_small_images_are_enlarged(tmp_path):
    src = tmp_path / "s.png"
    Image.new("RGB", (40, 20), (255, 255, 255)).save(src)
    sha = image_ref_sha(cache_image(src, tmp_path / "c"))
    pixels = np.asarray(load_cached_image(sha, tmp_path / "c"))
    assert pixels[224, 224].tolist() == [255, 255, 255]
    assert pixels[150, 224].tolist() == [255, 255, 255] and pixels[50, 224].tolist() == [0, 0, 0]


def test_reference_fills_registry_ids():
    tasks = mc.load_reference(mc.IMAGE_TASKS_CSV)
    assert (tasks.dataset_id != "").all()
    assert set(tasks.dataset_id.str.extract(r"^(BIN|MUL|REG)_IMAGE_")[0]) == {"BIN", "MUL", "REG"}


def test_path_columns_without_files_are_dropped(tmp_path, fake_image_download):
    out = tmp_path / "corpus"
    manifest = build_image_corpus(out, folds=[0])
    for entry in manifest["tables"]:
        pool = pd.read_parquet(out / entry["path"])
        assert "seg" not in pool.columns and "mixed" not in pool.columns
        assert {"img", "x", "prose"} <= set(pool.columns)
        assert entry["dropped_path_columns"] == ["seg", "mixed"]


def test_rows_whose_image_fails_to_decode_are_counted(tmp_path, fake_image_download, monkeypatch):
    from tabgym.data import images

    real = images.cache_image
    # These files pass verify() but fail to decode, as one Amazon packages image did.
    monkeypatch.setattr(images, "cache_image",
                        lambda source, cache_dir: None if source.name.endswith("7.png") else real(source, cache_dir))
    out = tmp_path / "corpus"
    manifest = build_image_corpus(out, folds=[0])
    for entry in manifest["tables"]:
        pool = pd.read_parquet(out / entry["path"])
        # The fake source has no missing image cell, so every missing cell is a decode failure.
        assert entry["decode_failed_images"] == int(pool["img"].isna().sum()) > 0


def test_decode_failure_count_is_zero_for_clean_images(tmp_path, fake_image_download):
    manifest = build_image_corpus(tmp_path / "corpus", folds=[0])
    assert all(entry["decode_failed_images"] == 0 for entry in manifest["tables"])


def test_full_train_sidecars_refuse_an_image_corpus(tmp_path, fake_image_download):
    out = tmp_path / "corpus"
    build_image_corpus(out, folds=[0])
    with pytest.raises(ValueError, match="image corpus"):
        mc.write_full_train_sidecars(out)
