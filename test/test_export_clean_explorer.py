"""The clean-data explorer reads only the shared-support cells of the full-context evaluation set."""

import pandas as pd

from tools import export_clean_explorer as clean


def test_llm_label_takes_only_shared_262k_real_target_cells():
    accepted = {
        "beyondarena-shared8-real-target-budget262k": "beyondarena",
        "strable-shared4-real-target-v2-budget262k": "strable",
        "strable-shared8-rows-v4-real-target-v2-budget262k": "strable",
        "multabench-cls-binned-shared2-real-target-budget262k": "multabench-cls-binned",
        "multabench-shared8-bins100-expected-real-target-budget262k": "multabench",
        "strable-bins100-expected-shared8-real-target-v2-budget262k": "strable",
    }
    for label, suite in accepted.items():
        assert clean.LLM_LABEL.match(label)["suite"] == suite
    for label in ("beyondarena-real-target-budget64k", "beyondarena-shared8-real-target-budget64k",
                  "strable-shared2-real-target-v2-budget256k-cls", "beyondarena-budget262k",
                  "strable-shared2-bins100-expected-real-target-v2-budget256k-trunc-p00"):
        assert clean.LLM_LABEL.match(label) is None


def test_llm_rows_keep_the_reported_draw_counts():
    frame = pd.DataFrame({
        "benchmark": ["strable-shared8-real-target-v2-budget262k", "strable-shared4-real-target-v2-budget262k",
                      "strable-shared4-real-target-v2-budget262k", "strable-real-target-v2-budget64k"],
        "model": ["m", "m", "m", "m"], "shot": [4.0, 4.0, 64.0, 4.0],
        "task_type": ["classification"] * 4,
    })
    rows = clean.llm_rows(frame)
    assert sorted(rows["shot"]) == [4.0, 64.0]
    assert set(rows["benchmark"]) == {"strable-budget262k"}


def test_baseline_file_names():
    def parse(name):
        return next((m for pattern in clean.BASELINE_FILES if (m := pattern.match(name)) is not None), None)

    cell = parse("strable-core-shared8-real-target-v2-budget64k-k16-cls-xgb-tuned.json")
    assert (cell["suite"], cell["draws"], cell["k"], cell["task"], cell["model"]) == ("strable", "8", "16", "cls", "xgb-tuned")
    cell = parse("multabench-full-shared2-real-target-budget256k-cls-k256-tabpfnv3p5.json")
    assert (cell["corpus"], cell["draws"], cell["k"], cell["model"]) == ("full", "2", "256", "tabpfnv3p5")
    cell = parse("beyondarena-core-shared2-real-target-budget256k-k256-reg-bins100-p03-reg-cat.json")
    assert (cell["task"], cell["k"], cell["model"]) == ("reg", "256", "cat")
    cell = parse("beyondarena-core-shared8-real-target-budget64k-k64-5digit-qwen35-reg-icl.json")
    assert (cell["task"], cell["draws"], cell["model"]) == ("5digit-qwen35-reg", "8", "icl")
    # The reported draw count at k=128 is 4, so the k=128 cell of the 2-draw render is no cell of this set.
    cell = parse("strable-core-shared2-real-target-v2-budget256k-cls-k128-cat.json")
    assert cell is None


def test_zero_shot_rows_take_clean_runs_and_untrained_models():
    frame = pd.DataFrame({
        "benchmark": ["strable-zero-shot-real-target-budget262k", "strable-zero-shot-rows-v4-real-target-budget262k",
                      "strable-real-target-budget64k", "strable-real-target-budget64k",
                      "strable-real-target-budget64k"],
        "model": ["qwen35-2b-maxk512-262k-nested-wsds-500-tables-37ef11cd",
                  "qwen35-2b-maxk512-262k-rows-v4-nested-wsds-500-tables-106851fd",
                  "qwen3.5-2b-chat-untrained", "qwen35-9b-kmix128-256000-tables-1-epoch-c832ebac",
                  "qwen3.5-2b-chat-untrained"],
        "shot": [0.0, 0.0, 0.0, 0.0, 4.0], "task_type": ["classification"] * 5,
    })
    rows = clean.zero_shot_rows(frame)
    assert sorted(rows["model"]) == ["qwen3.5-2b-chat-untrained",
                                     "qwen35-2b-maxk512-262k-nested-wsds-500-tables-37ef11cd",
                                     "qwen35-2b-maxk512-262k-rows-v4-nested-wsds-500-tables-106851fd"]
    assert set(rows["benchmark"]) == {"strable-budget262k"} and set(rows["shot"]) == {0.0}
