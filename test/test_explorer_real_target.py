import pandas as pd

from tools.export_model_explorer import real_target_rows, transform_named_rows


def test_bins100_expected_cell_is_a_real_target_point():
    frame = pd.DataFrame({
        "model": ["qwen35-9b-chat-regression-tail100-kmix128-nested-wsds-bins100-45db9a68",
                  "qwen35-9b-chat-untrained"],
        "benchmark": ["strable-bins100-expected-real-target-budget64k",
                      "strable-bins100-expected-real-target-budget64k"],
        "task_type": ["regression", "regression"],
        "shot": [4, 4],
    })
    rows = real_target_rows(frame)
    assert ["regression", "strable", frame["model"][0], 4] in rows
    assert ["regression", "aggregate", frame["model"][0], 4] in rows
    assert not any(row[2] == "qwen35-9b-chat-untrained" for row in rows)


def test_strable_v2_cells_are_transform_named_points():
    trained = "qwen35-9b-chat-regression-tail100-kmix128-nested-wsds-bins100-45db9a68"
    frame = pd.DataFrame({
        "model": [trained, trained, "qwen3.5-9b-chat-untrained"],
        "benchmark": ["strable-bins100-expected-real-target-v2-budget64k",
                      "strable-bins100-expected-real-target-budget64k",
                      "strable-bins100-expected-real-target-v2-budget64k"],
        "task_type": ["regression"] * 3,
        "shot": [4, 8, 16],
    })
    rows = transform_named_rows(frame)
    assert ["strable", trained, 4] in rows and ["aggregate", trained, 4] in rows
    assert ["strable", trained, 8] not in rows
    assert ["strable", "fmt:bins100-expected:qwen3.5-9b-chat-untrained", 16] in rows


def test_strable_v2_episode_dir_has_its_own_label():
    from tabgym.leaderboard.explorer_data import benchmark_from_episode_dir

    assert benchmark_from_episode_dir(
        "/rg/x/strable-core-real-target-v2-budget64k/k16-5digit-qwen35-bins100/rendered") == "strable-real-target-v2-budget64k"
