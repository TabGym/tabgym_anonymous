"""The shared-support release takes the reported draw counts, the right renders and three versions."""
from pathlib import Path

from tabgym.data import hf_shared_release as release


def test_reported_draw_counts():
    assert [release.support_sets(k) for k in release.FULL_SHOTS] == [8, 8, 8, 8, 4, 4, 2]


def test_config_names_of_the_three_versions():
    assert release.config_name("strable", "classification") == "strable"
    assert release.config_name("strable", "regression", "full") == "strable-regression-full"
    assert release.config_name("multabench", "classification", "llama128k") == "multabench-llama128k"


def test_64k_cells_read_the_bins100_and_real_target_renders():
    cells = release.shared_cells(Path("/root"))
    assert len(cells) == 36
    by = {(c["suite"], c["task_type"], c["k"]): c for c in cells}
    assert by["beyondarena", "classification", 32]["base"] == "/root/beyondarena-core-shared8-real-target-budget64k/k32/rendered"
    assert by["multabench", "regression", 64]["base"] == (
        "/root/multabench-core-shared4-real-target-budget64k/k64-5digit-qwen35-bins100/rendered")
    assert by["strable", "classification", 128]["outputs"] == {"64k": "data/strable/k128.parquet"}


def test_short_prompts_fit_the_llama_context_without_a_count():
    assert release.llama_fits("x" * 10, " A", release.LLAMA_SKIP_BELOW - 1)


def test_card_lists_each_config_and_the_versions():
    cells = []
    for variant in ("64k", "full", "llama128k"):
        for suite in release.SUITES:
            for task_type in ("classification", "regression"):
                for k in (release.SHOTS if variant == "64k" else release.FULL_SHOTS):
                    cells.append({"config": release.config_name(suite, task_type, variant), "k": k, "count": 10, "tasks": 3})
    text = release.card(cells)
    assert text.startswith("---\nconfigs:\n- config_name: beyondarena\n")
    assert "- config_name: strable-regression-full\n  data_files:\n  - split: test\n    path: data/strable-regression-full/*.parquet\n" in text
    assert "| `multabench-regression-llama128k` | 10 (3) |" in text
    assert "| `beyondarena` | 10 (3) | 10 (3) | 10 (3) | 10 (3) | 10 (3) | 10 (3) |  |" in text
    assert "different support draws" in text and "262,000 tokens" in text and "131,072" in text
    assert "## T4 schema cards" not in text and "anonymous-org/t4_training_corpora" in text
