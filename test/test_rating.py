import math

import pytest

from tabgym.benchmark.rating import (
    ELO_PER_NAT,
    fit_bradley_terry,
    game_outcome,
    rate_against_pool,
    tally_games,
    to_elo,
)


def test_game_outcome_follows_metric_orientation_and_ties():
    assert game_outcome("roc_auc", 0.8, 0.6) == 1.0
    assert game_outcome("roc_auc", 0.6, 0.8) == 0.0
    assert game_outcome("log_loss", 0.4, 0.9) == 1.0
    assert game_outcome("normalized_rmse", 0.9, 0.4) == 0.0
    assert game_outcome("roc_auc", 0.7, 0.7) == 0.5
    assert game_outcome("roc_auc", 0.7, 0.7, ties="skip") is None
    assert game_outcome("roc_auc", None, 0.7) is None
    assert game_outcome("roc_auc", 0.7, None) is None


def test_tally_counts_one_game_per_shared_table_with_weights():
    scores = {
        "a": {"t1": 0.9, "t2": 0.5, "t3": None, "t4": 0.2},
        "b": {"t1": 0.6, "t2": 0.5, "t3": 0.8},
    }
    protocol = {name: "roc_auc" for name in ("t1", "t2", "t3", "t4")}
    assert tally_games(scores, protocol) == {("a", "b"): (1.5, 2.0)}
    weighted = tally_games(scores, protocol, weights={"t1": 0.25, "t2": 0.25})
    assert weighted == {("a", "b"): (pytest.approx(0.375), pytest.approx(0.5))}
    assert tally_games(scores, protocol, ties="skip") == {("a", "b"): (1.0, 1.0)}


def test_two_player_fit_recovers_the_log_odds_as_the_prior_vanishes():
    games = {("a", "b"): (75.0, 100.0)}
    strengths = fit_bradley_terry(games, prior_games=0.0)
    assert strengths["a"] - strengths["b"] == pytest.approx(math.log(3.0), abs=1e-6)
    assert abs(strengths["a"] + strengths["b"]) < 1e-9
    regularized = fit_bradley_terry(games, prior_games=1.0)
    assert regularized["a"] - regularized["b"] == pytest.approx(math.log(75.5 / 25.5), abs=1e-6)


def test_fit_is_independent_of_insertion_order_and_pair_orientation():
    games = {("a", "b"): (7.0, 10.0), ("a", "c"): (2.0, 10.0), ("b", "c"): (5.0, 10.0)}
    reordered = {("b", "c"): (5.0, 10.0), ("a", "c"): (2.0, 10.0), ("a", "b"): (7.0, 10.0)}
    first = fit_bradley_terry(games)
    second = fit_bradley_terry(reordered)
    assert first == second
    assert first["c"] > first["a"] > first["b"] or first["c"] > first["b"]


def test_elo_scale_anchors_the_pool_mean_and_maps_a_tenfold_strength_to_400():
    strengths = {"a": math.log(10.0), "b": 0.0, "cand": math.log(10.0) / 2}
    elo = to_elo(strengths, anchor=("a", "b"))
    assert (elo["a"] + elo["b"]) / 2 == pytest.approx(1000.0)
    assert elo["a"] - elo["b"] == pytest.approx(400.0)
    assert elo["cand"] == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        to_elo(strengths, anchor=("missing",))


def test_perfect_winner_stays_finite_and_grows_with_the_evidence():
    small = fit_bradley_terry({("cand", "opp"): (10.0, 10.0)})
    large = fit_bradley_terry({("cand", "opp"): (50.0, 50.0)})
    assert math.isfinite(small["cand"])
    assert large["cand"] - large["opp"] > small["cand"] - small["opp"]
    with pytest.raises(ValueError):
        fit_bradley_terry({("cand", "opp"): (10.0, 10.0)}, prior_games=0.0)


def _pool_scores():
    protocol = {f"t{i}": "roc_auc" for i in range(6)}
    pool = {
        "strong": {f"t{i}": 0.9 for i in range(6)},
        "weak": {f"t{i}": 0.5 for i in range(6)},
    }
    candidate = {"t0": 0.95, "t1": 0.95, "t2": 0.95, "t3": 0.7, "t4": 0.7, "t5": None}
    return protocol, pool, candidate


def test_rating_against_a_frozen_pool_matches_the_joint_fit():
    protocol, pool, candidate = _pool_scores()
    joint = fit_bradley_terry(tally_games({**pool, "cand": candidate}, protocol))
    joint_elo = to_elo(joint, anchor=("strong", "weak"))
    pool_elo = {name: joint_elo[name] for name in pool}
    result = rate_against_pool(candidate, pool, pool_elo, protocol)
    assert result.elo == pytest.approx(joint_elo["cand"], abs=1e-6)
    assert result.games == 10.0
    assert result.wins == 8.0
    assert result.tables == 5
    assert result.per_opponent == {"strong": (3.0, 5.0), "weak": (5.0, 5.0)}
    metrics = result.as_metrics()
    assert metrics["evaluation/rating_win_rate"] == pytest.approx(0.8)
    assert metrics["evaluation/rating_win_rate_vs_strong"] == pytest.approx(0.6)


def test_rating_without_games_is_nan_and_counts_nothing():
    protocol, pool, _ = _pool_scores()
    pool_elo = {"strong": 1200.0, "weak": 800.0}
    result = rate_against_pool({"t0": None}, pool, pool_elo, protocol)
    assert math.isnan(result.elo)
    assert result.games == 0.0
    assert math.isnan(result.as_metrics()["evaluation/rating_win_rate"])
    with pytest.raises(ValueError):
        rate_against_pool({}, pool, {"strong": 1200.0}, protocol)


def test_elo_per_nat_is_the_400_log10_convention():
    assert ELO_PER_NAT * math.log(10.0) == pytest.approx(400.0)
