"""The load keeps one copy of each row that an episode file and its aggregation both give."""

import pandas as pd

from tools.audit_final_matrix import drop_double_episode_rows


def _row(model, benchmark, metric, source, value=0.5):
    return {"model": model, "benchmark": benchmark, "shot": 4.0, "dataset": "t", "fold": 0, "seed": None,
            "metric": metric, "value": value, "source": source}


def test_aggregation_rows_that_the_file_gives_are_dropped():
    frame = pd.DataFrame([
        _row("base", "strable-budget64k", "roc_auc", "episode-baseline"),
        _row("base", "strable-budget64k", "roc_auc", "tabgym"),
        # A metric that only the aggregation has stays.
        _row("base", "strable-budget64k", "pr_auc", "tabgym"),
        # A full-context cell has the label "unknown" from its file, so its aggregation stays.
        _row("base", "unknown", "roc_auc", "episode-baseline"),
        _row("base", "strable-shared2-budget256k-cls", "roc_auc", "tabgym"),
        # A finetuned model has no episode file.
        _row("tuned", "strable-budget64k", "roc_auc", "tabgym"),
        _row("tuned", "strable-budget64k", "roc_auc", "tabgym"),
    ])
    kept = drop_double_episode_rows(frame)
    assert len(kept) == 6
    cell = kept[(kept["model"] == "base") & (kept["benchmark"] == "strable-budget64k")]
    assert sorted(zip(cell["metric"], cell["source"])) == [("pr_auc", "tabgym"), ("roc_auc", "episode-baseline")]


def test_frame_without_episode_files_is_unchanged():
    frame = pd.DataFrame([_row("tuned", "strable-budget64k", "roc_auc", "tabgym")])
    assert drop_double_episode_rows(frame).equals(frame)
