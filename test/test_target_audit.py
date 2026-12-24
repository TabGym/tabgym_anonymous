import json

import numpy as np
import pandas as pd

from tabgym.data.t4.target_audit import (
    LEAK_AUC, column_auc, eligible_columns, judge_prompt, summarize,
)


def _frame(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    noise = rng.normal(size=rows)
    return pd.DataFrame({
        "x": x,
        "copy_of_x_sign": np.where(x > 0, "pos", "neg"),
        "coin": rng.choice(["h", "t"], size=rows),
        "name": [f"row {i}" for i in range(rows)],
        "y": np.where(x + 0.5 * noise > 0, "yes", "no"),
    })


def test_eligible_columns_follow_the_scan_rules():
    eligible = eligible_columns(_frame())
    assert set(eligible) == {"copy_of_x_sign", "coin", "y"}
    assert eligible["y"] == 2


def test_a_determined_column_is_leaked_and_a_coin_is_at_chance():
    frame = _frame()
    assert column_auc(frame, "copy_of_x_sign") >= LEAK_AUC
    assert abs(column_auc(frame, "coin") - 0.5) < 0.1
    assert 0.7 < column_auc(frame, "y") < LEAK_AUC


def test_judge_prompt_names_the_selected_column_and_every_column():
    prompt = judge_prompt(_frame(), "y")
    assert '"y"' in prompt
    for column in ("x", "coin", "name"):
        assert f"- {column}" in prompt
    assert "The first 3 rows" in prompt


def test_summary_reports_agreement_and_learnability(tmp_path):
    learn = tmp_path / "learn.jsonl"
    learn.write_text("\n".join(json.dumps(r) for r in [
        {"table_id": "a", "selected_auc": 0.5, "best_alternative_auc": 0.9,
         "selected_auc_rank": 2, "n_eligible": 2},
        {"table_id": "b", "selected_auc": 0.999, "best_alternative_auc": None,
         "selected_auc_rank": 1, "n_eligible": 1},
        {"table_id": "c", "error": "boom"},
    ]) + "\n")
    judge = tmp_path / "judge.jsonl"
    judge.write_text("\n".join(json.dumps(r) for r in [
        {"table_id": "a", "sensible": False, "agrees": False, "best_target_known": True},
        {"table_id": "b", "sensible": True, "agrees": True, "best_target_known": True},
    ]) + "\n")
    summary = summarize(learn, judge)
    assert summary["learnability"]["tables"] == 2
    assert summary["learnability"]["errors"] == 1
    assert summary["learnability"]["selected_at_chance"] == 0.5
    assert summary["learnability"]["selected_leaked"] == 0.5
    assert summary["learnability"]["alternative_better_by_0.05"] == 1.0
    assert summary["judge"]["sensible"] == 0.5
    assert summary["judge"]["agrees"] == 0.5


def test_arm_targets_follow_the_audit():
    import random
    from tabgym.data.t4.target_audit import ARMS, arm_targets

    record = {"selected": "y", "columns": [
        {"column": "y", "auc": 0.8}, {"column": "leak", "auc": 1.0}, {"column": "coin", "auc": 0.5},
        {"column": "unscored", "auc": None},
    ]}
    targets = arm_targets(record, {"best_target": "coin"}, random.Random(0))
    assert set(targets) == set(ARMS)
    assert targets["scorer"] == "y"
    assert targets["most-learnable"] == "leak"
    assert targets["least-learnable"] == "coin"
    assert targets["judge"] == "coin"
    assert targets["random"] in {"y", "leak", "coin"}
    assert arm_targets(record, {"best_target": "unknown"}, random.Random(0))["judge"] == "y"
    failed = arm_targets({"selected": "y", "error": "boom"}, None, random.Random(0))
    assert set(failed.values()) == {"y"}
