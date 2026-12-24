"""The mean normalized score of the leaderboard boards."""

import pandas as pd
import pytest

import figures.plot_elo_vs_k as P
from figures.plot_elo_leaderboard import normalized_scores


def _row(model, dataset, kind, metric, value, shot=4):
    return {"benchmark": P.AGGREGATE, "model": model, "shot": shot, "dataset": dataset, "dataset_group": dataset,
            "class_kind": kind, "metric": metric, "value": value}


def test_score_is_the_share_of_the_way_from_the_constant_predictor_to_the_best_entry():
    frame = pd.DataFrame([
        _row("tabpfnv3p5", "a", "binary", "roc_auc", 0.9), _row("cat", "a", "binary", "roc_auc", 0.7),
        _row("tabpfnv3p5", "b", "multiclass", "log_loss", 0.5), _row("cat", "b", "multiclass", "log_loss", 1.5),
        _row("majority", "b", "multiclass", "log_loss", 1.0),
        _row("tabpfnv3p5", "c", "regression", "normalized_rmse", 0.4), _row("cat", "c", "regression", "normalized_rmse", 0.6),
        _row("mean", "c", "regression", "normalized_rmse", 0.8),
        # No constant predictor: the table has no score.
        _row("tabpfnv3p5", "d", "regression", "normalized_rmse", 0.1), _row("cat", "d", "regression", "normalized_rmse", 0.9),
    ])
    scores = normalized_scores(frame, {"tabpfnv3p5", "cat"}, bootstrap=0, shots=(4,))
    at_k = scores[scores["shot"].astype(str).eq("4")].set_index("model")["score"]
    assert at_k["tabpfnv3p5"] == pytest.approx(100.0)
    # ROC AUC 0.5 of the way, log loss worse than the class prior (0), RMSE 0.5 of the way.
    assert at_k["cat"] == pytest.approx(100 * (0.5 + 0.0 + 0.5) / 3)
    pooled = scores[scores["shot"].astype(str).eq("all")].set_index("model")["score"]
    assert pooled["cat"] == pytest.approx(at_k["cat"])
