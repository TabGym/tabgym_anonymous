import pandas as pd

from tools.audit_final_matrix import prefer_tuned_gbdts


def _row(benchmark, shot, model, task_type, value):
    return dict(benchmark=benchmark, shot=shot, model=model, task_type=task_type,
                dataset="d", value=value)


def test_tuned_cell_replaces_default_classification_cell_only():
    frame = pd.DataFrame([
        _row("strable", 4, "cat", "classification", 0.5),
        _row("strable", 4, "cat-tuned", "classification", 0.7),
        _row("strable", 4, "cat", "regression", 0.3),
        _row("strable", 8, "cat", "classification", 0.6),
        _row("strable-realized-support", 4, "cat", "classification", 0.4),
        _row("strable", 4, "icl", "classification", 0.8),
    ])
    out = prefer_tuned_gbdts(frame)
    assert not out["model"].str.endswith("-tuned").any()
    cat = out[out.model.eq("cat")].set_index(["benchmark", "shot", "task_type"])["value"]
    assert cat[("strable", 4, "classification")] == 0.7
    assert cat[("strable", 4, "regression")] == 0.3
    assert cat[("strable", 8, "classification")] == 0.6
    assert cat[("strable-realized-support", 4, "classification")] == 0.4
    assert len(out) == len(frame) - 1


def test_tuned_regression_cell_replaces_default_regression_cell():
    frame = pd.DataFrame([
        _row("beyondarena", 16, "xgb", "classification", 0.5),
        _row("beyondarena", 16, "xgb", "regression", 0.3),
        _row("beyondarena", 16, "xgb-tuned", "classification", 0.6),
        _row("beyondarena", 16, "xgb-tuned", "regression", 0.2),
    ])
    out = prefer_tuned_gbdts(frame)
    xgb = out[out.model.eq("xgb")].set_index("task_type")["value"]
    assert xgb["classification"] == 0.6
    assert xgb["regression"] == 0.2
    assert len(out) == 2
