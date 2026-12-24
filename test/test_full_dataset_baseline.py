"""The full-dataset TabPFN reference is a model of its own and fits a fixed sample."""

from __future__ import annotations

import json

import pytest

from tabgym.benchmark.episode_baselines import (
    FULL_TRAIN_PREPROCESSING_VERSION,
    full_train_sample,
    preprocessing_version,
)


def test_full_train_has_its_own_contract_on_the_plain_arm_only():
    assert preprocessing_version(False, False, False, full_train=True) == FULL_TRAIN_PREPROCESSING_VERSION
    with pytest.raises(ValueError):
        preprocessing_version(True, False, False, full_train=True)
    with pytest.raises(ValueError):
        preprocessing_version(False, False, True, full_train=True)


def test_full_train_sample_keeps_small_splits_and_samples_large_ones_reproducibly():
    rows = [f"r{i}" for i in range(50)]
    assert full_train_sample(rows, "t", 100) == rows
    first = full_train_sample(rows, "t", 10)
    assert first == full_train_sample(rows, "t", 10)
    assert len(first) == 10 and len(set(first)) == 10 and set(first) <= set(rows)
    assert first == [row for row in rows if row in set(first)]
    assert first != full_train_sample(rows, "other-table", 10)


def test_loader_files_full_train_rows_under_their_own_model(tmp_path):
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    episode_dir = tmp_path / "multabench-core" / "k4" / "source"
    episode_dir.mkdir(parents=True)
    row = {"episode_id": "e1", "table_id": "mt-a-f0", "task_type": "classification",
           "model": "tabpfnv3p5", "support_size": 4, "prediction": "1", "gold": "1",
           "correct": True, "probabilities": {"0": 0.2, "1": 0.8}, "support_classes": ["0", "1"],
           "preprocessing_version": FULL_TRAIN_PREPROCESSING_VERSION}
    failed = {"episode_id": "e2", "table_id": "mt-b-f0", "task_type": "classification",
              "model": "tabpfnv3p5", "error": "RuntimeError: out of memory"}
    from tabgym.benchmark.episode_baselines import TABPFNV35_EXECUTION_VERSION

    payload = {"format_version": "episode-baselines-v1", "model": "tabpfnv3p5",
               "preprocessing_version": FULL_TRAIN_PREPROCESSING_VERSION,
               "tabpfnv35_execution_version": TABPFNV35_EXECUTION_VERSION,
               "episode_dir": str(episode_dir), "episode_count": 2, "succeeded": 1,
               "predictions": [row, failed]}
    path = tmp_path / "multabench-k4-tabpfnv3p5-full.json"
    path.write_text(json.dumps(payload))
    frame = load_episode_baselines([path])
    assert set(frame["model"]) == {"tabpfnv3p5-full"}
    assert set(frame["dataset"]) == {"mt-a-f0"}


def test_tabpfn_takes_the_raw_frame_with_text_as_string_dtype():
    import pandas as pd

    from tabgym.benchmark.episode_baselines import (
        ENCODED_TABPFN_EXECUTION_VERSIONS,
        EXECUTION_CONTRACTS,
        TABPFN_RAW_FRAME_DATES_SUFFIX,
        TABPFN_RAW_FRAME_SUFFIX,
        features_for,
    )

    frame = pd.DataFrame({"text": ["a long review", "another one", "third"],
                          "n": [1.5, 2.0, 3.0]}, index=["r0", "r1", "r2"])
    support, query = features_for("tabpfnv3p5", frame, ["text", "n"], ["r0", "r1"], "r2")
    assert str(support["f0"].dtype) == "string" and support["f0"].tolist() == ["a long review", "another one"]
    assert query["f0"].tolist() == ["third"] and support["f1"].tolist() == [1.5, 2.0]
    encoded, _ = features_for("majority", frame, ["text", "n"], ["r0", "r1"], "r2")
    assert encoded["f0"].tolist() == [0.0, 1.0]
    from tabgym.benchmark.episode_baselines import TEXT_EMBEDDING_SUFFIX

    for model, old in ENCODED_TABPFN_EXECUTION_VERSIONS.items():
        suffix = TABPFN_RAW_FRAME_SUFFIX if model == "tabpfnv3p5" else TABPFN_RAW_FRAME_DATES_SUFFIX
        assert EXECUTION_CONTRACTS[model][1] == old + suffix + TEXT_EMBEDDING_SUFFIX


def test_full_train_split_is_its_own_contract():
    from tabgym.benchmark.episode_baselines import FULL_TRAIN_SPLIT_PREPROCESSING_VERSION

    assert preprocessing_version(False, full_train=True, full_train_split=True) == FULL_TRAIN_SPLIT_PREPROCESSING_VERSION
    assert FULL_TRAIN_SPLIT_PREPROCESSING_VERSION != FULL_TRAIN_PREPROCESSING_VERSION
    with pytest.raises(ValueError):
        preprocessing_version(False, full_train=False, full_train_split=True)


def test_full_train_sidecar_loads_like_a_pool_with_its_own_row_ids(tmp_path):
    import pandas as pd

    from tabgym.data.t4.tables import load_full_train_sidecar, load_packaged_table

    (tmp_path / "tasks").mkdir()
    pool = pd.DataFrame({"text": ["a", "b", "c", "d"], "n": [1.0, 2.0, 3.0, 4.0],
                         "target": ["x", "y", "x", "y"], "__role__": ["train", "train", "test", "test"]})
    pool.to_parquet(tmp_path / "tasks" / "t.parquet", index=False)
    split = pd.DataFrame({"text": list("abefgh"), "n": [1.0, 2.0, 5.0, 6.0, 7.0, 8.0],
                          "target": ["x", "y", "x", "y", "", "x"]})
    split.to_parquet(tmp_path / "tasks" / "t.train.parquet", index=False)
    entry = {"path": "tasks/t.parquet", "table_id": "t", "target": "target", "task_type": "classification"}
    (tmp_path / "manifest.json").write_text(json.dumps({"tables": [entry]}))
    assert load_full_train_sidecar(tmp_path / "manifest.json", entry) is None
    (tmp_path / "full-train.json").write_text(json.dumps(
        {"tables": {"t": {"path": "tasks/t.train.parquet", "rows": 6}}}))
    features, target = load_full_train_sidecar(tmp_path / "manifest.json", entry)
    # The blank label is dropped as a pool row's would be; ids never collide with the pool's.
    assert list(features.index) == ["f0", "f1", "f2", "f3", "f4"]
    assert target.tolist() == ["x", "y", "x", "y", "x"]
    table, _ = load_packaged_table(entry, tmp_path)
    assert list(features.columns) == list(table.features.columns)
    assert not set(features.index) & set(table.features.index)


def test_loader_files_both_full_train_contracts_under_the_full_model(tmp_path):
    from tabgym.benchmark.episode_baselines import (
        FULL_TRAIN_SPLIT_PREPROCESSING_VERSION,
        TABPFNV35_EXECUTION_VERSION,
    )
    from tabgym.leaderboard.explorer_data import load_episode_baselines

    episode_dir = tmp_path / "multabench-core" / "k4" / "source"
    episode_dir.mkdir(parents=True)
    row = {"episode_id": "e1", "table_id": "mt-a-f0", "task_type": "classification",
           "model": "tabpfnv3p5", "support_size": 4, "prediction": "1", "gold": "1",
           "correct": True, "probabilities": {"0": 0.2, "1": 0.8}, "support_classes": ["0", "1"],
           "preprocessing_version": FULL_TRAIN_SPLIT_PREPROCESSING_VERSION}
    payload = {"format_version": "episode-baselines-v1", "model": "tabpfnv3p5",
               "preprocessing_version": FULL_TRAIN_SPLIT_PREPROCESSING_VERSION,
               "tabpfnv35_execution_version": TABPFNV35_EXECUTION_VERSION,
               "episode_dir": str(episode_dir), "episode_count": 1, "succeeded": 1,
               "predictions": [row]}
    path = tmp_path / "multabench-k4-tabpfnv3p5-full.json"
    path.write_text(json.dumps(payload))
    frame = load_episode_baselines([path])
    assert set(frame["model"]) == {"tabpfnv3p5-full"}
