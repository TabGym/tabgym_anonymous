"""Too-wide datasets leave the reported fits, except the 64k fits at a full-k shot."""

from __future__ import annotations

import csv

import pandas as pd

from figures.plot_elo_vs_k import restore_full_support
from tabgym.leaderboard.wide_tables import (
    build_full_k, build_too_wide, drop_too_wide, full_k_shots, too_wide_datasets,
)


def _write_realized(path, rows):
    fields = ["suite", "dataset", "requested_k", "episodes", "over_budget_episodes", "median_support"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_build_uses_the_k4_median_and_all_over_budget(tmp_path):
    realized = tmp_path / "realized.csv"
    _write_realized(realized, [
        {"suite": "beyondarena", "dataset": "ba-wide", "requested_k": 4, "episodes": 10,
         "over_budget_episodes": 0, "median_support": 0},
        {"suite": "beyondarena", "dataset": "ba-three", "requested_k": 4, "episodes": 10,
         "over_budget_episodes": 0, "median_support": 3},
        {"suite": "beyondarena", "dataset": "ba-over", "requested_k": 4, "episodes": 10,
         "over_budget_episodes": 10, "median_support": 0},
        {"suite": "beyondarena", "dataset": "ba-fits", "requested_k": 4, "episodes": 10,
         "over_budget_episodes": 0, "median_support": 4},
        # Short only at a higher k: a budget cap on support, not a too-wide table.
        {"suite": "beyondarena", "dataset": "ba-fits", "requested_k": 32, "episodes": 10,
         "over_budget_episodes": 0, "median_support": 9},
    ])
    assert build_too_wide(realized) == {"beyondarena": ["ba-over", "ba-three", "ba-wide"]}


def test_vendored_list_covers_the_zero_support_tables():
    wide = too_wide_datasets("beyondarena")
    assert "ba-clock_protein_toxicity" in wide
    assert "ba-qsar_tid_11" in wide
    assert "ba-airfoil_self_noise" not in wide


def test_arms_share_their_suites_list_and_unknown_labels_keep_everything():
    assert too_wide_datasets("beyondarena-budget64k") == too_wide_datasets("beyondarena")
    assert too_wide_datasets("beyondarena-structural") == too_wide_datasets("beyondarena")
    assert too_wide_datasets("tabgym-internal") == frozenset()


def test_drop_removes_every_model_and_shot_on_the_dataset():
    frame = pd.DataFrame({
        "benchmark": ["beyondarena", "beyondarena", "beyondarena-budget64k", "beyondarena", "strable"],
        "dataset_group": ["ba-clock_protein_toxicity", "ba-clock_protein_toxicity",
                          "ba-clock_protein_toxicity", "ba-airfoil_self_noise", "st-anything"],
        "model": ["llm", "xgb", "llm", "llm", "llm"],
        "shot": [4, 32, 64, 4, 4],
    })
    kept, dropped = drop_too_wide(frame)
    assert dropped == 3
    assert kept["dataset_group"].tolist() == ["ba-airfoil_self_noise", "st-anything"]


def test_full_k_needs_every_episode_at_the_full_k(tmp_path):
    realized = tmp_path / "realized64k.csv"
    fields = ["suite", "dataset", "requested_k", "over_budget_episodes", "min_support"]
    with open(realized, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([
            {"suite": "beyondarena", "dataset": "ba-wide", "requested_k": 4, "over_budget_episodes": 0, "min_support": 4},
            {"suite": "beyondarena", "dataset": "ba-wide", "requested_k": 8, "over_budget_episodes": 0, "min_support": 7},
            {"suite": "beyondarena", "dataset": "ba-wide", "requested_k": 16, "over_budget_episodes": 1, "min_support": 16},
            {"suite": "beyondarena", "dataset": "ba-fits", "requested_k": 4, "over_budget_episodes": 0, "min_support": 4},
        ])
    assert build_full_k(realized, {"beyondarena": ["ba-wide"]}) == {"beyondarena": {"ba-wide": [4]}}


def test_full_k_shot_enters_only_the_64k_fit():
    wide = "ba-homesite_quote_conversion"
    assert full_k_shots("beyondarena")[wide] == frozenset({4, 8, 16})
    frame = pd.DataFrame({
        "benchmark": ["beyondarena", "beyondarena", "beyondarena-budget64k", "beyondarena-budget64k",
                      "beyondarena-schema-card-budget64k"],
        "dataset_group": [wide] * 5,
        "dataset": [wide] * 5,
        "model": ["xgb", "llm-16k", "llm", "llm", "llm"],
        "shot": [4, 4, 4, 32, 4],
        "class_kind": ["binary"] * 5,
        "metric": ["roc_auc"] * 5,
    })
    kept, dropped = drop_too_wide(frame, fitted=("xgb",))
    # The 16k LLM, the k=32 cell and the card arm drop; nothing stays under a reported label.
    assert dropped == 3
    assert set(kept["benchmark"]) == {"beyondarena-wide-full-k", "beyondarena-budget64k-wide-full-k"}
    restored = restore_full_support(kept, "beyondarena")
    assert sorted(zip(restored["benchmark"], restored["model"])) == [
        ("beyondarena", "xgb"), ("beyondarena-budget64k", "llm")]


def test_full_context_wide_cell_brings_its_dataset_and_shot_back():
    wide = "ba-clock_protein_toxicity"
    label = "beyondarena-shared8-real-target-budget256k-wide"
    frame = pd.DataFrame({
        "benchmark": [label, "beyondarena", "beyondarena", "beyondarena", "beyondarena-budget64k"],
        "dataset_group": [wide] * 5,
        "model": ["llm", "xgb", "xgb", "llm-16k", "llm"],
        "shot": [32, 32, 64, 32, 32],
    })
    kept, dropped = drop_too_wide(frame, fitted=("xgb",))
    # The wide cell stays; xgb at its shot moves to the 64k stash; the other rows drop.
    assert dropped == 3
    assert sorted(zip(kept["benchmark"], kept["model"], kept["shot"])) == [
        (label, "llm", 32), ("beyondarena-wide-full-k", "xgb", 32)]
