import pandas as pd

from tabgym.leaderboard.class_count_rule import MIN_SHOT, class_counts, drop_fewer_shots_than_classes


def _row(dataset, shot, task_type="classification"):
    return {"benchmark": "beyondarena", "task_type": task_type, "model": "icl", "dataset": dataset,
            "shot": shot, "metric": "log_loss", "value": 1.0}


def test_drops_only_classification_rows_below_the_class_count():
    frame = pd.DataFrame([
        _row("ten", 4.0), _row("ten", 8.0), _row("ten", 16.0), _row("ten", 0.0),
        _row("five", 4.0), _row("five", 8.0),
        _row("binary", 4.0),
        _row("ten", 4.0, task_type="regression"),
        _row("ten", float("nan")),
    ])
    kept, dropped = drop_fewer_shots_than_classes(frame, {"ten": 10, "five": 5})
    assert dropped == 3
    left = {(row.dataset, row.shot, row.task_type) for row in kept.itertuples() if row.shot == row.shot}
    assert left == {("ten", 16.0, "classification"), ("ten", 0.0, "classification"),
                    ("five", 8.0, "classification"), ("binary", 4.0, "classification"),
                    ("ten", 4.0, "regression")}
    assert len(kept) == 6


def test_reference_holds_only_tasks_above_the_smallest_shot():
    counts = class_counts()
    assert counts
    assert all(MIN_SHOT < count <= 10 for count in counts.values())
    assert counts["ba-biogeographical_ancestry_prediction-s0"] == 10
