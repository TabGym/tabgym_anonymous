"""The array tally and batched bootstrap reproduce the per-pair reference exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabgym.leaderboard import rating_table as rt


def _scores(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for dataset in range(12):
        splits = 1 + dataset % 3
        metric = "roc_auc" if dataset % 2 else "log_loss"
        for split in range(splits):
            for shot in (4, 8):
                for model in "abcdef":
                    if rng.random() < 0.15:
                        continue  # a model missing a table
                    value = round(float(rng.random()), 1)  # coarse, so ties happen
                    rows.append({"model": model, "shot": shot, "dataset": f"d{dataset}-s{split}",
                                 "dataset_group": f"d{dataset}", "metric": metric, "value": value})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("ties", ["half", "skip"])
@pytest.mark.parametrize("key", [("dataset",), ("dataset", "shot")])
def test_cluster_arrays_equal_the_per_pair_tally(ties, key):
    scores = _scores(1)
    reference = rt._cluster_games(scores, key=key, ties=ties)
    arrays = rt._cluster_arrays(scores, key=key, ties=ties)
    assert list(arrays.clusters) == sorted(reference)
    for position, cluster in enumerate(arrays.clusters):
        games = rt._games_from_arrays(arrays.players, arrays.points[position], arrays.played[position])
        assert games.keys() == reference[cluster].keys()
        for pair, (points, played) in reference[cluster].items():
            assert games[pair] == pytest.approx((points, played), abs=1e-12)


def test_batched_bootstrap_equals_one_fit_per_replicate():
    scores = _scores(2)
    arrays = rt._cluster_arrays(scores, key=("dataset", "shot"), ties="half")
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(arrays.clusters), np.full(len(arrays.clusters), 1 / len(arrays.clusters)), size=40)
    points = np.einsum("rc,cij->rij", draws.astype(float), arrays.points)
    played = np.einsum("rc,cij->rij", draws.astype(float), arrays.played)
    batched = rt._batched_elo(points, played, arrays.players, anchor_models=["a", "b"],
                              prior_games=1.0, tol=1e-8)
    reference = rt._cluster_games(scores, key=("dataset", "shot"), ties="half")
    for row, draw in enumerate(draws):
        games = rt._merge_games(reference, dict(zip(sorted(reference), draw.astype(float))))
        # Newton stops far closer to the optimum than an MM sweep at 1e-8, so
        # the reference runs to a tight tolerance.
        expected = rt._elo_from_games(games, anchor_models=["a", "b"], prior_games=1.0, tol=1e-14)
        for column, player in enumerate(arrays.players):
            if player in expected:
                assert batched[row, column] == pytest.approx(expected[player], abs=1e-7)
            else:
                assert np.isnan(batched[row, column])


def test_mm_fallback_finds_the_newton_optimum():
    scores = _scores(3)
    arrays = rt._cluster_arrays(scores, key=("dataset", "shot"), ties="half")
    played = arrays.played.sum(axis=0)[None]
    points = arrays.points.sum(axis=0)[None]
    active = played.sum(axis=2) > 0
    size = played.shape[1]
    pair = active[:, :, None] & active[:, None, :] & ~np.eye(size, dtype=bool)[None]
    counts = np.where(pair, played + 1.0, 0.0)
    wins = np.where(pair, points + 0.5, 0.0).sum(axis=2)
    newton, converged = rt._newton_log_strengths(counts, wins, active, tol=1e-12)
    assert converged.all()
    mm = rt._mm_log_strengths(counts, wins, active, tol=1e-14)
    assert newton == pytest.approx(mm, abs=1e-9)


def _tidy(seed: int) -> pd.DataFrame:
    """The scores of ``_scores`` as rows of the tidy result frame."""

    scores = _scores(seed)
    return scores.assign(benchmark="beyondarena", class_kind=np.where(scores["metric"].eq("roc_auc"), "binary", "multiclass"))


def test_subset_tables_equal_the_fits_of_the_filtered_frame():
    frame = _tidy(3)
    kwargs = dict(shots=(4, 8), anchor_models=["a", "b"], benchmark="beyondarena", scope="classification")
    dropped = [set(), {"d0", "d5"}, {f"d{index}" for index in range(11)}, {f"d{index}" for index in range(12)}]
    tables = rt.subset_elo_tables(frame, keep=[lambda name, out=out: name not in out for out in dropped], **kwargs)
    assert len(tables) == len(dropped)
    for out, (table, absolute) in zip(dropped, tables):
        part = frame[~frame["dataset_group"].isin(out)]
        pd.testing.assert_frame_equal(table, rt.elo_table(part, pooled=False, **kwargs), check_exact=True,
                                      check_dtype=False)
        pd.testing.assert_frame_equal(absolute, rt.absolute_elo_bootstrap(part, **kwargs).point, check_exact=True,
                                      check_dtype=False)


def test_replicate_fits_equal_cold_fits_of_each_replicate():
    scores = _scores(11)
    arrays = rt._cluster_arrays(scores, key=("dataset", "shot"), ties="half")
    rng = np.random.default_rng(5)
    weights = rng.multinomial(len(arrays.clusters), np.full(len(arrays.clusters), 1 / len(arrays.clusters)),
                              size=20).astype(float)
    elo, games = rt._replicate_fits(arrays, weights, anchor_models=["a", "b"], prior_games=1.0, chunk=3)
    points = np.einsum("rc,cij->rij", weights, arrays.points)
    played = np.einsum("rc,cij->rij", weights, arrays.played)
    cold = rt._batched_elo(points, played, arrays.players, anchor_models=["a", "b"], prior_games=1.0, tol=1e-12)
    np.testing.assert_allclose(elo, cold, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(games, played.sum(axis=2), rtol=1e-12)


def test_game_arrays_do_not_depend_on_the_block_size(monkeypatch):
    scores = _scores(2)
    whole = rt._cluster_arrays(scores, key=("dataset",), ties="half")
    monkeypatch.setattr(rt, "_GAME_BLOCK_VALUES", 1)
    blocks = rt._cluster_arrays(scores, key=("dataset",), ties="half")
    assert whole.clusters == blocks.clusters
    np.testing.assert_array_equal(whole.points, blocks.points)
    np.testing.assert_array_equal(whole.played, blocks.played)
