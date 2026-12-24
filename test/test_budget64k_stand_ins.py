import pandas as pd

from tools.audit_final_matrix import budget64k_stand_ins

GEMINI = "gemini-3.8-flash-elicited"


def _row(model, benchmark, task_type, shot, value=0.7):
    return {"model": model, "benchmark": benchmark, "task_type": task_type, "shot": shot,
            "dataset": "ba-a-s0", "value": value, "source": "episode-baseline"}


def test_gemini_16k_beyondarena_classification_becomes_64k_where_missing():
    frame = pd.DataFrame([
        _row(GEMINI, "beyondarena", "classification", 4),
        _row(GEMINI, "beyondarena", "classification", 8),
        _row(GEMINI, "beyondarena-budget64k", "classification", 8, value=0.9),
        _row(GEMINI, "beyondarena", "regression", 4),
        _row("tabpfnv3p5", "beyondarena", "classification", 4),
    ])
    out = budget64k_stand_ins(frame)
    arm = out[out["benchmark"].eq("beyondarena-budget64k")]
    # k=4 is copied; k=8 keeps its real 64k row; regression and other models are untouched.
    assert sorted(zip(arm["shot"], arm["source"])) == [(4, "budget64k-stand-in"), (8, "episode-baseline")]
    assert set(arm["model"]) == {GEMINI}
    assert set(arm["task_type"]) == {"classification"}
    assert len(out) == len(frame) + 1
