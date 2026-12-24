"""Bradley-Terry ratings over per-table pairwise outcomes, reported on the Elo scale.

BeyondArena scores binary tables by ROC AUC, multiclass by log loss and
regression by RMSE, and those numbers cannot be averaged into one. A rating
can: every table where two systems both have a score is one game, decided by
whichever is better on that table's own metric, and the Bradley-Terry model
turns the win matrix into one strength per system.

The fit is the maximum-likelihood solution (Hunter 2004, minorization-
maximization), so it does not depend on the order games are listed in, unlike
sequential Elo updates. Ratings are reported as ``400 * log10(strength)``, the
Elo convention, with an anchor set fixed at a mean of 1000.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal
from collections.abc import Iterable, Mapping

from tabgym.benchmark.utility import contrast

#: One nat of log-strength in Elo points.
ELO_PER_NAT = 400.0 / math.log(10.0)

TieRule = Literal["half", "skip"]
Pair = tuple[str, str]
#: (points scored by the first player, games played) for one pair. A tie is
#: half a point to each side.
GameRecord = tuple[float, float]


def game_outcome(
    metric: str, candidate: float | None, reference: float | None, *, ties: TieRule = "half",
) -> float | None:
    """Points the candidate takes from the reference on one table.

    1.0 for a win, 0.0 for a loss, 0.5 for a tie, None when there is no game:
    either score is undefined, or the two are equal under ``ties="skip"``.
    Orientation goes through ``contrast`` so a lower log loss is a win.
    """

    delta = contrast(metric, candidate, reference)
    if delta is None:
        return None
    if delta > 0:
        return 1.0
    if delta < 0:
        return 0.0
    return 0.5 if ties == "half" else None


def tally_games(
    scores: Mapping[str, Mapping[str, float | None]],
    protocol: Mapping[str, str],
    *,
    ties: TieRule = "half",
    weights: Mapping[str, float] | None = None,
) -> dict[Pair, GameRecord]:
    """Count one game per table between every pair of players that both score it.

    ``scores[player][table]`` is the player's protocol score on that table and
    ``protocol[table]`` names the metric. ``weights`` scales a table's game (a
    dataset with several splits can give each split ``1/n`` so the dataset
    counts once). Pairs are keyed ``(a, b)`` with ``a < b``.
    """

    players = sorted(scores)
    games: dict[Pair, GameRecord] = {}
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            points = 0.0
            played = 0.0
            for table in sorted(set(scores[a]) & set(scores[b])):
                outcome = game_outcome(protocol[table], scores[a][table], scores[b][table], ties=ties)
                if outcome is None:
                    continue
                weight = 1.0 if weights is None else float(weights.get(table, 1.0))
                points += weight * outcome
                played += weight
            if played > 0:
                games[(a, b)] = (points, played)
    return games


def _pair_totals(
    games: Mapping[Pair, GameRecord], players: Iterable[str], prior_games: float,
) -> tuple[dict[str, float], dict[Pair, float]]:
    """Points per player and games per unordered pair, with the tied prior added.

    The prior gives every pair ``prior_games`` virtual games split evenly, so
    a player who won everything, or lost everything, still has a finite
    maximum-likelihood strength and the comparison graph stays connected.
    """

    names = sorted(players)
    points = dict.fromkeys(names, 0.0)
    played: dict[Pair, float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            wins_ab, n_ab = games.get((a, b), (0.0, 0.0))
            wins_ab += prior_games / 2.0
            n_ab += prior_games
            points[a] += wins_ab
            points[b] += n_ab - wins_ab
            played[(a, b)] = n_ab
    return points, played


def fit_bradley_terry(
    games: Mapping[Pair, GameRecord],
    *,
    prior_games: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, float]:
    """Log-strengths (nats, mean zero) maximizing the Bradley-Terry likelihood.

    Hunter's MM update ``p_i <- W_i / sum_j n_ij / (p_i + p_j)`` increases the
    likelihood at every sweep and converges to the unique optimum once the
    prior makes every player both win and lose something.
    """

    if prior_games < 0:
        raise ValueError("prior_games cannot be negative")
    players = sorted({name for pair in games for name in pair})
    if len(players) < 2:
        raise ValueError("a rating needs at least two players")
    points_map, played_map = _pair_totals(games, players, prior_games)
    if any(points_map[name] <= 0 for name in players) and prior_games == 0:
        raise ValueError("a player with no points has no finite strength; use a prior")

    # The sweep is the same MM update written over a players-by-players matrix.
    # A bootstrap refits this thousands of times, and the scalar form spent its
    # time in dict lookups rather than in arithmetic.
    import numpy as np

    index = {name: position for position, name in enumerate(players)}
    size = len(players)
    counts = np.zeros((size, size), dtype=float)
    for (a, b), n_ij in played_map.items():
        i, j = index[a], index[b]
        counts[i, j] = n_ij
        counts[j, i] = n_ij
    points = np.array([points_map[name] for name in players], dtype=float)

    strength = np.ones(size, dtype=float)
    for _ in range(max_iter):
        # denominator_i = sum_j n_ij / (p_i + p_j), the diagonal contributing
        # nothing because counts has a zero there.
        sums = strength[:, None] + strength[None, :]
        denominator = (counts / sums).sum(axis=1)
        updated = np.where(denominator > 0, points / np.where(denominator > 0, denominator, 1.0),
                           strength)
        updated /= math.exp(float(np.log(updated).mean()))
        shift = float(np.abs(np.log(updated) - np.log(strength)).max())
        strength = updated
        if shift < tol:
            break
    return {name: float(value) for name, value in zip(players, np.log(strength))}


def to_elo(
    log_strengths: Mapping[str, float], *, anchor: Iterable[str], anchor_mean: float = 1000.0,
) -> dict[str, float]:
    """Place log-strengths on the Elo scale with the anchor set's mean at ``anchor_mean``."""

    anchors = [name for name in anchor if name in log_strengths]
    if not anchors:
        raise ValueError("no anchor player has a rating")
    offset = sum(log_strengths[name] for name in anchors) / len(anchors)
    return {
        name: anchor_mean + ELO_PER_NAT * (value - offset)
        for name, value in log_strengths.items()
    }


@dataclass(frozen=True)
class RatingResult:
    """One candidate's rating against a frozen pool, with the games behind it."""

    elo: float
    games: float
    wins: float
    ties: float
    tables: int
    #: opponent -> (points scored against it, games against it)
    per_opponent: dict[str, GameRecord]

    def as_metrics(self, prefix: str = "evaluation") -> dict[str, float]:
        metrics = {
            f"{prefix}/rating_elo": self.elo,
            f"{prefix}/rating_games": self.games,
            f"{prefix}/rating_wins": self.wins,
            f"{prefix}/rating_ties": self.ties,
            f"{prefix}/rating_win_rate": self.wins / self.games if self.games else math.nan,
            f"{prefix}/rating_tables": float(self.tables),
        }
        for opponent, (points, played) in sorted(self.per_opponent.items()):
            metrics[f"{prefix}/rating_win_rate_vs_{opponent}"] = (
                points / played if played else math.nan
            )
        return metrics


def rate_against_pool(
    candidate_scores: Mapping[str, float | None],
    pool_scores: Mapping[str, Mapping[str, float | None]],
    pool_elo: Mapping[str, float],
    protocol: Mapping[str, str],
    *,
    ties: TieRule = "half",
    prior_games: float = 1.0,
    anchor_mean: float = 1000.0,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> RatingResult:
    """Rate one candidate against opponents whose ratings are held fixed.

    With the opponents frozen the log-likelihood is strictly concave in the
    candidate's single log-strength, and the same MM update on that one
    parameter converges monotonically. Freezing the pool is what makes ratings
    comparable across checkpoints and across runs.
    """

    if set(pool_scores) != set(pool_elo):
        raise ValueError("every pool opponent needs both scores and a frozen rating")
    per_opponent: dict[str, GameRecord] = {}
    ties_total = 0.0
    tables: set[str] = set()
    for opponent, opponent_scores in pool_scores.items():
        points = 0.0
        played = 0.0
        for table in sorted(set(candidate_scores) & set(opponent_scores)):
            outcome = game_outcome(
                protocol[table], candidate_scores[table], opponent_scores[table], ties=ties,
            )
            if outcome is None:
                continue
            points += outcome
            played += 1.0
            tables.add(table)
            if outcome == 0.5:
                ties_total += 1.0
        per_opponent[opponent] = (points, played)
    games = sum(played for _, played in per_opponent.values())
    wins = sum(points for points, _ in per_opponent.values())
    if games == 0:
        return RatingResult(math.nan, 0.0, 0.0, 0.0, 0, per_opponent)

    opponent_strength = {
        name: math.exp((pool_elo[name] - anchor_mean) / ELO_PER_NAT) for name in pool_elo
    }
    total_points = wins + len(per_opponent) * prior_games / 2.0
    strength = 1.0
    for _ in range(max_iter):
        denominator = sum(
            (played + prior_games) / (strength + opponent_strength[name])
            for name, (_, played) in per_opponent.items()
        )
        updated = total_points / denominator
        shift = abs(math.log(updated) - math.log(strength))
        strength = updated
        if shift < tol:
            break
    return RatingResult(
        elo=anchor_mean + ELO_PER_NAT * math.log(strength),
        games=games,
        wins=wins,
        ties=ties_total,
        tables=len(tables),
        per_opponent=per_opponent,
    )

