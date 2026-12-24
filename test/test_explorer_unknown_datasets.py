"""The explorer's 'only datasets no model knows' fit must drop each known dataset for every player."""

import pandas as pd

from tools.export_model_explorer import drop_known, drop_memorized


def test_drop_known_removes_every_family_dataset_for_every_player():
    frame = pd.DataFrame({
        "model": ["xgb", "qwen-a", "xgb", "qwen-a", "xgb", "gemini-x"],
        "dataset_group": ["beyondarena/ba-diamonds", "beyondarena/ba-diamonds", "strable/st-mercari",
                          "strable/st-mercari", "multabench/mt-video-games-sales-q4", "beyondarena/ba-unseen"],
    })
    memorized = {"qwen": ["ba-diamonds"], "gemma": ["mt-video-games-sales"], "gemini": []}
    kept = drop_known(frame, memorized)
    assert sorted(kept["dataset_group"]) == ["beyondarena/ba-unseen", "strable/st-mercari", "strable/st-mercari"]
    # The per-family drop keeps the baseline's diamonds game; the unknown-only drop does not.
    own = drop_memorized(frame, {"xgb": "xgb", "qwen-a": "qwen3.5-9b", "gemini-x": "gemini-3.8-flash"}, memorized)
    assert "beyondarena/ba-diamonds" in set(own.loc[own["model"].eq("xgb"), "dataset_group"])


def test_family_subsets_dedupes_sets_and_puts_all_families_first():
    from tools.export_model_explorer import family_subsets

    memorized = {"qwen": ["ba-a"], "olmo": ["ba-a"], "gemma": ["ba-b"]}
    sets, of = family_subsets(memorized)
    assert sets[0] == (["gemma", "olmo", "qwen"], ["ba-a", "ba-b"])
    assert len(of) == 7 and len(sets) == 3  # {a,b}, {a}, {b}
    assert of["olmo"] == of["qwen"] == of["olmo+qwen"]
    assert of["gemma+qwen"] == 0
    assert sets[of["gemma"]][1] == ["ba-b"]
