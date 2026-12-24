"""Per-benchmark Elo across models, from the explorer's tidy result frame.

The metric a table's problem kind is scored on comes from
``tabgym.benchmark.protocols``: every suite scores binary tables by ROC AUC,
multiclass by log loss and regression by normalized RMSE. The leaderboard's mean
tables cannot be combined into one number across problem kinds. A
Bradley-Terry rating over per-table pairwise outcomes can, and it is what
``tabgym.benchmark.rating`` fits. This module turns tidy rows into the games
that fit needs and back into a table the explorer and the markdown
leaderboard render.

A BeyondArena dataset can appear as up to nineteen split tables. Each table is
still one game, but its games are weighted ``1 / splits`` so a dataset carries
one unit of weight however many splits it has, the same convention the mean
tables use when they cluster by dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from tabgym.benchmark.protocols import BENCHMARK_PROTOCOLS, is_aggregate, protocol_family
from tabgym.benchmark.rating import fit_bradley_terry, tally_games, to_elo

#: The BeyondArena row, kept under the old name for callers that import it.
PROTOCOL_METRICS = BENCHMARK_PROTOCOLS["beyondarena"]
SCOPES: dict[str, tuple[str, ...]] = {
    "all": ("binary", "multiclass", "regression"),
    "classification": ("binary", "multiclass"),
    "binary": ("binary",),
    "multiclass": ("multiclass",),
    "regression": ("regression",),
}
ALL_SHOTS = "all"
ELO_COLUMNS = ["model", "shot", "elo", "games", "win_rate", "tables", "datasets", "opponents"]
#: Interval columns, added to ``ELO_COLUMNS`` when a bootstrap is asked for.
ELO_INTERVAL_COLUMNS = ["elo_lo", "elo_hi", "replicates", "games_lo"]
#: A model absent from this share of replicates gets no interval: it plays so
#: few datasets that the resample often leaves it with no games at all, and
#: quantiles over the replicates that happen to include it would describe a
#: different model each time.
MIN_REPLICATE_SHARE = 0.9
#: Default replicate count and seed, so two figures drawn from the same results
#: report the same interval.
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260915
#: Figure and interactive-leaderboard default. Five hundred keeps generated
#: artifacts stable while making an interactive refit practical; callers doing
#: a final inferential analysis can still request ``BOOTSTRAP_REPLICATES``.
PLOT_BOOTSTRAP_REPLICATES = 500


def protocol_scores(
    frame: pd.DataFrame, *, benchmark: str = "beyondarena", shots: Iterable[int],
    scope: str = "all", models: Iterable[str] | None = None,
    metric: str | None = None,
) -> pd.DataFrame:
    """One protocol score per (model, shot, table): the rows a rating is fitted on.

    Only the exact benchmark label is kept, so a table filed under both a suite
    label and the umbrella is not counted twice; mirrored copies of one
    artifact collapse through the mean.

    ``metric`` scores every table on one named metric instead of the one its
    problem kind draws from the benchmark's protocol. The result is not the
    benchmark's own reading, so it belongs to a side analysis -- ``macro_f1``
    rates a model on the label it answered with rather than on the
    probabilities behind it -- and not to the reported leaderboard.
    """

    if frame.empty:
        return pd.DataFrame(columns=["model", "shot", "dataset", "dataset_group", "metric", "value"])
    kinds = SCOPES[scope]
    scoped = frame[
        frame["benchmark"].eq(benchmark)
        & frame["class_kind"].isin(kinds)
        & frame["shot"].isin(list(shots))
    ]
    if models is not None:
        scoped = scoped[scoped["model"].isin(list(models))]
    if metric is None and is_aggregate(benchmark):
        # Pooled rows hold only each suite's protocol metric (aggregate_suites.pool_suites).
        pass
    elif metric is None:
        metrics = BENCHMARK_PROTOCOLS[protocol_family(benchmark)]
        scoped = scoped[scoped["class_kind"].map(metrics).eq(scoped["metric"])]
    else:
        scoped = scoped[scoped["metric"].eq(metric)]
    values = pd.to_numeric(scoped["value"], errors="coerce")
    scoped = scoped.assign(value=values)[np.isfinite(values)]
    if scoped.empty:
        return pd.DataFrame(columns=["model", "shot", "dataset", "dataset_group", "metric", "value"])
    group = scoped["dataset_group"] if "dataset_group" in scoped else pd.Series(np.nan, index=scoped.index)
    scoped = scoped.assign(
        dataset_group=group.where(group.notna(), scoped["dataset"]).astype(str),
        shot=scoped["shot"].astype(int),
    )
    return (
        scoped.groupby(["model", "shot", "dataset", "dataset_group", "metric"], as_index=False)["value"]
        .mean()
    )


def _table_weights(scores: pd.DataFrame) -> dict[Any, float]:
    splits = scores.groupby("dataset_group")["dataset"].nunique()
    per_table = scores.drop_duplicates("dataset").set_index("dataset")["dataset_group"].map(splits)
    return {table: 1.0 / float(count) for table, count in per_table.items()}


def _cluster_games(
    scores: pd.DataFrame, *, key: Sequence[str], ties: str,
) -> dict[str, dict[tuple[str, str], tuple[float, float]]]:
    """Games per resampling cluster: one dataset with all its splits and shots.

    A game belongs to exactly one dataset, and ``tally_games`` sums over
    games, so the whole board's tally is the sum of the clusters'. That is
    what lets a bootstrap replicate reweight clusters instead of re-deciding
    every table.
    """

    table_key = scores[list(key)].astype(str).agg("|".join, axis=1) if len(key) > 1 else scores[key[0]]
    scores = scores.assign(game=table_key.values)
    split_weights = _table_weights(scores)
    clusters: dict[str, dict[tuple[str, str], tuple[float, float]]] = {}
    for cluster, group in scores.groupby("dataset_group"):
        protocol = dict(zip(group["game"], group["metric"]))
        per_model = {
            model: dict(zip(rows["game"], rows["value"]))
            for model, rows in group.groupby("model")
        }
        weights = dict(zip(group["game"], group["dataset"].map(split_weights)))
        games = tally_games(per_model, protocol, ties=ties, weights=weights)  # type: ignore[arg-type]
        if games:
            clusters[str(cluster)] = games
    return clusters


def _merge_games(
    clusters: Mapping[str, Mapping[tuple[str, str], tuple[float, float]]],
    multiplicity: Mapping[str, float] | None = None,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Add the clusters' games, each counted ``multiplicity`` times."""

    total: dict[tuple[str, str], tuple[float, float]] = {}
    for cluster, games in clusters.items():
        weight = 1.0 if multiplicity is None else float(multiplicity.get(cluster, 0.0))
        if not weight:
            continue
        for pair, (points, played) in games.items():
            previous_points, previous_played = total.get(pair, (0.0, 0.0))
            total[pair] = (previous_points + weight * points, previous_played + weight * played)
    return total


def _elo_from_games(
    games: Mapping[tuple[str, str], tuple[float, float]], *, anchor_models: Iterable[str],
    prior_games: float, tol: float = 1e-10,
) -> dict[str, float]:
    strengths = fit_bradley_terry(games, prior_games=prior_games, tol=tol)
    anchors = [model for model in anchor_models if model in strengths] or list(strengths)
    return to_elo(strengths, anchor=anchors)


def _played_per_model(
    games: Mapping[tuple[str, str], tuple[float, float]],
) -> tuple[dict[str, float], dict[str, float], dict[str, set[str]]]:
    played: dict[str, float] = {}
    points: dict[str, float] = {}
    opponents: dict[str, set[str]] = {}
    for (a, b), (wins_ab, games_ab) in games.items():
        for model in (a, b):
            played.setdefault(model, 0.0)
            points.setdefault(model, 0.0)
            opponents.setdefault(model, set())
        played[a] += games_ab
        played[b] += games_ab
        points[a] += wins_ab
        points[b] += games_ab - wins_ab
        opponents[a].add(b)
        opponents[b].add(a)
    return played, points, opponents


@dataclass(frozen=True)
class ClusterArrays:
    """Every dataset cluster's games as arrays over one fixed, sorted player list.

    ``points[c, i, j]`` is what player ``i`` scored against ``j`` in cluster ``c``
    and ``played[c, i, j]`` the weighted games they played there, the same
    numbers ``_cluster_games`` holds per pair. As arrays, a bootstrap replicate's
    games are one weighted sum over clusters instead of a merge of dicts.
    """

    players: tuple[str, ...]
    clusters: tuple[str, ...]
    points: np.ndarray
    played: np.ndarray


#: The most values in one pair array of ``_cluster_arrays`` (16 MB of float64).
_GAME_BLOCK_VALUES = 1 << 21


def _cluster_arrays(scores: pd.DataFrame, *, key: Sequence[str], ties: str) -> ClusterArrays:
    """``_cluster_games`` computed with array operations: every cluster and pair at once.

    A game's utility is the protocol value oriented so larger is better; a pair
    both of whose players scored the game wins, loses or ties it by comparing the
    two utilities, which is ``game_outcome`` on the two values. A tie is half a
    point each under ``ties="half"`` and no game under ``ties="skip"``. Each
    game counts ``1 / splits`` of its dataset, and the games of one dataset
    cluster are summed into that cluster's arrays.
    """

    from tabgym.benchmark.utility import is_higher_better

    players = tuple(sorted(scores["model"].astype(str).unique()))
    size = len(players)
    if scores.empty:
        return ClusterArrays(players, (), np.zeros((0, size, size)), np.zeros((0, size, size)))
    model_code = pd.Categorical(scores["model"].astype(str), categories=players).codes
    game_code = scores.groupby(list(key), sort=True, observed=True).ngroup().to_numpy()
    games = int(game_code.max()) + 1
    first = pd.Series(np.arange(len(scores))).groupby(game_code).first().to_numpy()
    game_rows = scores.iloc[first]
    clusters_sorted = sorted(game_rows["dataset_group"].astype(str).unique())
    cluster_of_game = pd.Categorical(game_rows["dataset_group"].astype(str),
                                     categories=clusters_sorted).codes
    sign_of_metric = {metric: 1.0 if is_higher_better(metric) else -1.0
                      for metric in scores["metric"].unique()}
    sign = game_rows["metric"].map(sign_of_metric).to_numpy(dtype=float)
    weight = game_rows["dataset"].map(_table_weights(scores)).to_numpy(dtype=float)

    values = np.full((games, size), np.nan)
    values[game_code, model_code] = scores["value"].to_numpy(dtype=float)
    values *= sign[:, None]
    order = np.argsort(cluster_of_game, kind="stable")
    values, weight, cluster_of_game = values[order], weight[order], cluster_of_game[order]
    starts = np.flatnonzero(np.r_[True, np.diff(cluster_of_game) != 0])
    ends = np.r_[starts[1:], games]

    points = np.empty((len(starts), size, size))
    played = np.empty((len(starts), size, size))
    # The pair arrays of the games need games x players x players values, so the
    # clusters go through in groups whose games fit in a bounded block.
    limit = max(1, _GAME_BLOCK_VALUES // max(size * size, 1))
    first = 0
    while first < len(starts):
        last = first + 1
        while last < len(starts) and ends[last] - starts[first] <= limit:
            last += 1
        rows = slice(starts[first], ends[last - 1])
        block, present = values[rows], ~np.isnan(values[rows])
        both = present[:, :, None] & present[:, None, :]
        # A comparison with NaN is false, so these are false where a player has no score.
        greater = block[:, :, None] > block[:, None, :]
        equal = block[:, :, None] == block[:, None, :]
        w = weight[rows][:, None, None]
        if ties == "half":
            per_game_points = w * (greater + 0.5 * equal)
            per_game_played = w * both
        else:
            per_game_points = w * greater
            per_game_played = w * (both & ~equal)
        offsets = starts[first:last] - starts[first]
        points[first:last] = np.add.reduceat(per_game_points, offsets, axis=0)
        played[first:last] = np.add.reduceat(per_game_played, offsets, axis=0)
        first = last
    diagonal = np.arange(size)
    points[:, diagonal, diagonal] = 0.0
    played[:, diagonal, diagonal] = 0.0
    names = [clusters_sorted[cluster_of_game[start]] for start in starts]
    keep = played.reshape(len(names), -1).any(axis=1)
    return ClusterArrays(players, tuple(name for name, kept in zip(names, keep) if kept),
                         points[keep], played[keep])


def _games_from_arrays(players: Sequence[str], points: np.ndarray, played: np.ndarray,
                       ) -> dict[tuple[str, str], tuple[float, float]]:
    """The ``{(a, b): (points_a, played)}`` form, pairs ``a < b`` with games played."""

    games: dict[tuple[str, str], tuple[float, float]] = {}
    rows, cols = np.nonzero(np.triu(played, 1) > 0)
    for i, j in zip(rows.tolist(), cols.tolist()):
        games[(players[i], players[j])] = (float(points[i, j]), float(played[i, j]))
    return games


def _batched_elo(points: np.ndarray, played: np.ndarray, players: Sequence[str], *,
                 anchor_models: Sequence[str], prior_games: float, tol: float,
                 chunk: int = 32, initial: np.ndarray | None = None) -> np.ndarray:
    """``_elo_from_games`` for a stack of game tables at once; NaN where a player sat out.

    ``initial`` is one log-strength per player from which each table's fit
    starts. The optimum is unique, so the start changes only the step count.

    Each table rates only the players with a game in it, with the tied prior
    added between every two of them. The fit finds the same unique optimum as
    the MM sweep of the one-table fit, but with Newton steps. MM needs
    thousands of sweeps when ratings spread wide, and the batch kept all its
    tables in the loop until the slowest one stopped. Newton stops in about
    ten steps. A table that Newton does not finish goes to the MM sweep.
    """

    from tabgym.benchmark.rating import ELO_PER_NAT

    batch, size, _ = points.shape
    active_players = played.sum(axis=2) > 0
    present_count = active_players.sum(axis=1)
    log_strength = np.zeros((batch, size))
    for start in range(0, batch, chunk):
        rows = slice(start, start + chunk)
        active = active_players[rows]
        pair = active[:, :, None] & active[:, None, :] & ~np.eye(size, dtype=bool)[None]
        counts = np.where(pair, played[rows] + prior_games, 0.0)
        wins = np.where(pair, points[rows] + prior_games / 2.0, 0.0).sum(axis=2)
        fitted, converged = _newton_log_strengths(counts, wins, active, tol=tol, start=initial)
        if not converged.all():
            fitted[~converged] = _mm_log_strengths(counts[~converged], wins[~converged],
                                                   active[~converged], tol=tol)
        log_strength[rows] = fitted
    log_strength = np.where(active_players, log_strength, np.nan)
    anchor_mask = np.array([name in set(anchor_models) for name in players])[None, :] & active_players
    use = np.where(anchor_mask.any(axis=1, keepdims=True), anchor_mask, active_players)
    offset = np.where(use, log_strength, 0.0).sum(axis=1) / np.maximum(use.sum(axis=1), 1)
    elo = 1000.0 + ELO_PER_NAT * (log_strength - offset[:, None])
    elo[present_count < 2] = np.nan
    return elo


def _newton_log_strengths(counts: np.ndarray, wins: np.ndarray, active: np.ndarray, *,
                          tol: float, max_iter: int = 100,
                          start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Log-strengths per table from Newton steps, and which tables converged.

    The log-likelihood is concave. Its negative Hessian is the graph Laplacian
    of the weighted games, which is singular along a shift of all ratings. A
    block of ones on the active players removes that direction, and an
    identity on the inactive players keeps the system regular. A step longer
    than 1 nat is cut to 1 nat, so that a far start cannot overshoot. A table
    stops when its largest step is under ``tol``. ``start`` is one
    log-strength per player for the first step of every table; zeros without it.

    With strengths ``e = exp(theta)``, the win probability of ``i`` over ``j``
    is ``e_i / (e_i + e_j)``, so each step needs one exponential per player.
    """

    batch, size = wins.shape
    present = active.sum(axis=1)
    count = np.maximum(present, 1)[:, None]
    if start is None:
        theta = np.zeros((batch, size))
    else:
        theta = np.where(active, np.asarray(start, dtype=float)[None, :], 0.0)
        theta = np.where(active, theta - theta.sum(axis=1, keepdims=True) / count, 0.0)
    running = present >= 2
    diagonal = np.arange(size)
    regular = np.where(active[:, :, None] & active[:, None, :], 1.0, 0.0)
    regular[:, diagonal, diagonal] += np.where(active, 0.0, 1.0)
    for _ in range(max_iter):
        if not running.any():
            break
        # A table that stopped takes no more steps, so only the others are solved.
        rows = slice(None) if running.all() else np.flatnonzero(running)
        strength = np.exp(theta[rows])
        pair_sum = strength[:, :, None] + strength[:, None, :]
        weight = counts[rows] / pair_sum
        gradient = np.where(active[rows], wins[rows] - strength * weight.sum(axis=2), 0.0)
        weight /= pair_sum
        weight *= strength[:, :, None]
        weight *= strength[:, None, :]
        row_sums = weight.sum(axis=2)
        np.subtract(regular[rows], weight, out=weight)
        weight[:, diagonal, diagonal] += row_sums
        step = np.where(active[rows], _solve_positive(weight, gradient), 0.0)
        largest = np.abs(step).max(axis=1)
        moved = theta[rows] + step * np.minimum(1.0, 1.0 / np.maximum(largest, 1e-300))[:, None]
        theta[rows] = np.where(active[rows], moved - moved.sum(axis=1, keepdims=True) / count[rows], 0.0)
        running[rows] = largest >= tol
    return theta, ~running | (present < 2)


def _solve_positive(systems: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The solution of each symmetric positive-definite system, by Cholesky.

    The Newton systems are positive definite when the games connect the
    players, which the tied prior makes sure of. A system that is not goes to
    the general solver.
    """

    try:
        from scipy.linalg import cho_factor, cho_solve
    except ImportError:
        return np.linalg.solve(systems, right[:, :, None])[:, :, 0]
    solution = np.empty_like(right)
    for index in range(len(systems)):
        try:
            factor = cho_factor(systems[index], lower=True, overwrite_a=True, check_finite=False)
            solution[index] = cho_solve(factor, right[index], check_finite=False)
        except np.linalg.LinAlgError:
            solution[index] = np.linalg.solve(systems[index], right[index])
    return solution


def _mm_log_strengths(counts: np.ndarray, wins: np.ndarray, active: np.ndarray, *,
                      tol: float, max_iter: int = 10_000) -> np.ndarray:
    """Log-strengths per table from the MM sweep of ``fit_bradley_terry``.

    Each table stops when its own largest change is under ``tol``, as the
    one-table fit does; the others keep iterating.
    """

    batch, size = wins.shape
    present_count = active.sum(axis=1)
    strength = np.ones((batch, size))
    running = present_count >= 2
    for _ in range(max_iter):
        if not running.any():
            break
        sums = strength[:, :, None] + strength[:, None, :]
        denominator = (counts / sums).sum(axis=2)
        updated = np.where(denominator > 0, wins / np.where(denominator > 0, denominator, 1.0), strength)
        logs = np.where(active, np.log(updated), 0.0)
        mean_log = logs.sum(axis=1) / np.maximum(present_count, 1)
        updated = np.where(active, updated / np.exp(mean_log)[:, None], 1.0)
        shift = np.where(active, np.abs(np.log(updated) - np.log(strength)), 0.0).max(axis=1)
        strength = np.where(running[:, None], updated, strength)
        running &= shift >= tol
    return np.where(active, np.log(strength), 0.0)


def _fit(
    scores: pd.DataFrame, *, key: Sequence[str], anchor_models: Iterable[str],
    ties: str, prior_games: float, totals: tuple[Sequence[str], np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Fit one rating over ``scores`` where a game is identified by ``key`` columns.

    ``totals`` is ``(players, points, played)`` of the games of ``scores``, for
    a caller that has the cluster arrays already.
    """

    if scores["model"].nunique() < 2:
        return []
    if totals is None:
        arrays = _cluster_arrays(scores, key=key, ties=ties)
        totals = (arrays.players, arrays.points.sum(axis=0), arrays.played.sum(axis=0))
    games = _games_from_arrays(*totals)
    if not games:
        return []
    elo = _elo_from_games(games, anchor_models=anchor_models, prior_games=prior_games)
    played, points, opponents = _played_per_model(games)
    tables = scores.groupby("model")["dataset"].nunique()
    datasets = scores.groupby("model")["dataset_group"].nunique()
    rows = []
    for model in sorted(elo):
        rows.append({
            "model": model,
            "elo": elo[model],
            "games": played[model],
            "win_rate": points[model] / played[model] if played[model] else np.nan,
            "tables": int(tables.get(model, 0)),
            "datasets": int(datasets.get(model, 0)),
            "opponents": len(opponents[model]),
        })
    return rows


def _shot_subsets(
    scores: pd.DataFrame, *, shots: Sequence[int], pooled: bool, pooled_shots: Sequence[int] | None,
) -> list[tuple[Any, pd.DataFrame, tuple[str, ...]]]:
    """The fits a rating table is made of: one per shot, then the pooled one."""

    subsets: list[tuple[Any, pd.DataFrame, tuple[str, ...]]] = [
        (shot, scores[scores["shot"].eq(shot)], ("dataset",)) for shot in shots
    ]
    if pooled and len(shots) > 1:
        pooled_set = list(shots) if pooled_shots is None else [int(shot) for shot in pooled_shots]
        subsets.append((ALL_SHOTS, scores[scores["shot"].isin(pooled_set)], ("dataset", "shot")))
    return subsets


def elo_table(
    frame: pd.DataFrame, *, shots: Iterable[int], anchor_models: Iterable[str],
    benchmark: str = "beyondarena", scope: str = "all", ties: str = "half",
    prior_games: float = 1.0, models: Iterable[str] | None = None, pooled: bool = True,
    pooled_shots: Iterable[int] | None = None, bootstrap: int = 0,
    bootstrap_seed: int = BOOTSTRAP_SEED, level: float = 0.95,
    metric: str | None = None, absolute: bool = False,
) -> pd.DataFrame:
    """Elo per model and shot, plus a pooled fit over every (table, shot) game.

    Models are rated on the games they have; the ``tables``, ``datasets`` and
    ``opponents`` columns say how much that was. Anchor models' mean is 1000;
    when none of them is present the players' own mean is.

    ``pooled_shots`` restricts the pooled fit to shots every rated model could
    play. Pooling a shot only part of the board ran would give those models
    games their opponents never had, which moves the pooled rating for a reason
    that is not skill.

    ``bootstrap`` replicates add ``elo_lo``/``elo_hi`` from a cluster bootstrap
    over datasets; see ``elo_bootstrap`` for what those intervals do and do not
    cover.

    ``absolute`` rates every (model, shot) in one fit instead of one fit per
    shot; see ``absolute_elo_bootstrap``.
    """

    if absolute:
        boot = absolute_elo_bootstrap(
            frame, shots=shots, anchor_models=anchor_models, benchmark=benchmark, scope=scope,
            ties=ties, prior_games=prior_games, models=models, pooled=pooled,
            pooled_shots=pooled_shots, replicates=bootstrap, seed=bootstrap_seed, metric=metric,
        )
        return boot.table(level=level) if bootstrap else boot.point
    shots = [int(shot) for shot in shots]
    anchor_models = list(anchor_models)
    scores = protocol_scores(
        frame, benchmark=benchmark, shots=shots, scope=scope, models=models, metric=metric,
    )
    if scores.empty:
        return pd.DataFrame(columns=ELO_COLUMNS)
    rows: list[dict[str, Any]] = []
    for label, subset, key in _shot_subsets(scores, shots=shots, pooled=pooled, pooled_shots=pooled_shots):
        for row in _fit(subset, key=key, anchor_models=anchor_models, ties=ties,
                        prior_games=prior_games):
            rows.append({**row, "shot": label})
    table = pd.DataFrame(rows, columns=ELO_COLUMNS)
    if not bootstrap:
        return table
    replicates = _replicate_elos(
        scores, shots=shots, anchor_models=anchor_models, ties=ties, prior_games=prior_games,
        pooled=pooled, pooled_shots=pooled_shots, replicates=bootstrap, seed=bootstrap_seed,
    )
    return EloBootstrap(table, replicates[0], replicates[1]).table(level=level)


def subset_elo_tables(
    frame: pd.DataFrame, *, keep: Sequence[Any], shots: Iterable[int], anchor_models: Iterable[str],
    benchmark: str = "beyondarena", scope: str = "all", ties: str = "half",
    prior_games: float = 1.0, models: Iterable[str] | None = None, metric: str | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """The per-shot table and the absolute table of ``frame`` on subsets of its datasets.

    ``keep`` holds one function per subset; it takes a dataset (the
    ``dataset_group`` of a row, as text) and says if the subset has it. Item
    ``i`` is ``(elo_table(part, pooled=False), absolute_elo_bootstrap(part).point)``
    for ``part``, the rows of ``frame`` on the datasets of subset ``i``. A game
    belongs to one dataset, so the games of a subset are the games of its
    datasets: the function tallies the games of ``frame`` one time and each
    subset sums the clusters that it has.
    """

    shots = [int(shot) for shot in shots]
    anchor_models = list(anchor_models)
    scores = protocol_scores(frame, benchmark=benchmark, shots=shots, scope=scope, models=models, metric=metric)
    empty = pd.DataFrame(columns=ELO_COLUMNS)
    if scores.empty:
        return [(empty, empty) for _ in keep]
    joint = scores.assign(
        model=[_shot_player(model, shot) for model, shot in zip(scores["model"].astype(str), scores["shot"])],
        shot=0,
    )
    absolute_anchors = [_shot_player(model, shot) for model in anchor_models for shot in shots]
    fits = [(label, subset, key, anchor_models)
            for label, subset, key in _shot_subsets(scores, shots=shots, pooled=False, pooled_shots=None)]
    fits.append((None, joint, ("dataset",), absolute_anchors))
    arrays = [_cluster_arrays(subset, key=key, ties=ties) if subset["model"].nunique() >= 2 else None
              for _, subset, key, _ in fits]
    names = scores["dataset_group"].unique()
    tables = []
    for wanted in keep:
        kept = {name for name in names if wanted(name)}
        rows: list[dict[str, Any]] = []
        absolute: list[dict[str, Any]] = []
        for (label, subset, key, anchors), tally in zip(fits, arrays):
            part = subset[subset["dataset_group"].isin(kept)]
            totals = None
            if tally is not None:
                mask = np.array([name in kept for name in tally.clusters], dtype=bool)[:, None, None]
                totals = (tally.players, np.add.reduce(tally.points, axis=0, where=mask),
                          np.add.reduce(tally.played, axis=0, where=mask))
            for row in _fit(part, key=key, anchor_models=anchors, ties=ties, prior_games=prior_games, totals=totals):
                if label is None:
                    model, shot = _split_shot_player(row["model"])
                    absolute.append({**row, "model": model, "shot": shot})
                else:
                    rows.append({**row, "shot": label})
        tables.append((pd.DataFrame(rows, columns=ELO_COLUMNS), pd.DataFrame(absolute, columns=ELO_COLUMNS)))
    return tables


def elo_wide(table: pd.DataFrame, *, shots: Iterable[int]) -> pd.DataFrame:
    """Models as rows, one Elo column per shot plus the pooled fit."""

    columns = [f"k={shot}" for shot in shots] + [ALL_SHOTS]
    if table.empty:
        return pd.DataFrame(columns=["model", *columns])
    labelled = table.assign(
        column=table["shot"].map(lambda shot: ALL_SHOTS if shot == ALL_SHOTS else f"k={shot}"),
    )
    wide = labelled.pivot(index="model", columns="column", values="elo").reindex(columns=columns)
    order = wide[ALL_SHOTS] if ALL_SHOTS in wide and wide[ALL_SHOTS].notna().any() else wide.mean(axis=1)
    wide = wide.loc[order.sort_values(ascending=False).index]
    return wide.reset_index()


def _replicate_elos(
    scores: pd.DataFrame, *, shots: Sequence[int], anchor_models: Sequence[str], ties: str,
    prior_games: float, pooled: bool, pooled_shots: Sequence[int] | None, replicates: int,
    seed: int,
) -> tuple[dict[Any, pd.DataFrame], dict[Any, pd.DataFrame]]:
    """Ratings and game counts per replicate, one frame per shot label.

    Each replicate draws the datasets with replacement and refits. A dataset
    drawn twice counts its games twice, which is what makes the resample
    behave like a fresh draw of datasets rather than of tables.
    """

    rng = np.random.default_rng(seed)
    elo_frames: dict[Any, pd.DataFrame] = {}
    game_frames: dict[Any, pd.DataFrame] = {}
    for label, subset, key in _shot_subsets(scores, shots=shots, pooled=pooled, pooled_shots=pooled_shots):
        if subset["model"].nunique() < 2:
            continue
        arrays = _cluster_arrays(subset, key=key, ties=ties)
        names = list(arrays.clusters)
        if not names:
            continue
        counts = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)), size=replicates)
        elo, games_of = _replicate_fits(arrays, counts.astype(float), anchor_models=anchor_models,
                                        prior_games=prior_games)
        games_played = np.where(games_of > 0, games_of, np.nan)
        rated = (games_of > 0).sum(axis=1) >= 2
        if not rated.any():
            continue
        # Columns in the order players first take part, as the per-replicate
        # dicts gave them.
        order = [arrays.players[i] for i in np.argsort(np.argmax(games_played[rated] >= 0, axis=0)
                                                       .astype(int), kind="stable")
                 if (~np.isnan(games_played[rated][:, i])).any()]
        position = [arrays.players.index(name) for name in order]
        elo_frames[label] = pd.DataFrame(elo[rated][:, position], columns=order)
        game_frames[label] = pd.DataFrame(games_played[rated][:, position], columns=order)
    return elo_frames, game_frames


def _replicate_fits(arrays: ClusterArrays, weights: np.ndarray, *, anchor_models: Sequence[str],
                    prior_games: float, tol: float = 1e-8, chunk: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Elo and games played per replicate and player; ``weights[r, c]`` counts cluster ``c`` in replicate ``r``.

    A replicate's games are the weighted sum of the clusters' games, one matrix
    product per chunk of replicates, so that the memory in use is that of one
    chunk. Each fit starts from the fit of all clusters, which is near every
    replicate's optimum. The tolerance is looser than that of the point fit:
    1e-8 nats is 4e-6 Elo, far inside the spread that the replicates measure.
    """

    clusters, size = len(arrays.clusters), len(arrays.players)
    flat_points = arrays.points.reshape(clusters, size * size)
    flat_played = arrays.played.reshape(clusters, size * size)
    total_played = arrays.played.sum(axis=0)
    active = total_played.sum(axis=1) > 0
    pair = active[:, None] & active[None, :] & ~np.eye(size, dtype=bool)
    start, _ = _newton_log_strengths(
        np.where(pair, total_played + prior_games, 0.0)[None],
        np.where(pair, arrays.points.sum(axis=0) + prior_games / 2.0, 0.0).sum(axis=1)[None],
        active[None], tol=tol)
    elo = np.empty((len(weights), size))
    games_of = np.empty((len(weights), size))
    for begin in range(0, len(weights), chunk):
        rows = slice(begin, begin + chunk)
        points = (weights[rows] @ flat_points).reshape(-1, size, size)
        played = (weights[rows] @ flat_played).reshape(-1, size, size)
        elo[rows] = _batched_elo(points, played, arrays.players, anchor_models=anchor_models,
                                 prior_games=prior_games, tol=tol, chunk=chunk, initial=start[0])
        games_of[rows] = played.sum(axis=2)
    return elo, games_of


@dataclass(frozen=True, eq=False)
class EloBootstrap:
    """A rating table with its cluster-bootstrap replicates.

    The resampling unit is the dataset, with all its splits and every shot it
    was scored at, because splits of one dataset repeat one comparison and are
    already downweighted ``1 / splits`` in the fit. Resampling tables instead
    would report an interval as tight as if each split were fresh evidence.

    An interval on one model is an interval on its distance from the anchor
    set, whose own rating is estimated from the same games; the anchors get
    intervals narrower than their uncertainty. A difference of two ratings
    does not depend on the anchor at all, so ``contrasts`` is the honest form
    for a claim that one model beats another.

    What the interval covers is the draw of datasets. Checkpoint selection,
    the single evaluation seed per cell and the episode sample within a table
    are held fixed, so this is not a rerun-the-experiment interval.
    """

    #: The point estimate, as ``elo_table`` returns it without a bootstrap.
    point: pd.DataFrame
    #: shot label -> (replicate rows, model columns) ratings.
    elo: dict[Any, pd.DataFrame]
    #: shot label -> (replicate rows, model columns) games played.
    games: dict[Any, pd.DataFrame]

    def intervals(self, *, level: float = 0.95) -> pd.DataFrame:
        """Percentile interval per model and shot, with the evidence behind it."""

        lower, upper = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
        rows: list[dict[str, Any]] = []
        for label, frame in self.elo.items():
            drawn = len(frame)
            games = self.games[label]
            for model in frame.columns:
                values = frame[model].dropna()
                rated = len(values)
                enough = rated >= MIN_REPLICATE_SHARE * drawn and rated > 1
                rows.append({
                    "model": model, "shot": label,
                    "elo_lo": float(values.quantile(lower)) if enough else np.nan,
                    "elo_hi": float(values.quantile(upper)) if enough else np.nan,
                    "replicates": rated,
                    "games_lo": float(games[model].dropna().quantile(0.05)) if rated else np.nan,
                })
        return pd.DataFrame(rows, columns=["model", "shot", *ELO_INTERVAL_COLUMNS])

    def table(self, *, level: float = 0.95) -> pd.DataFrame:
        """The point estimate with the interval columns joined on."""

        intervals = self.intervals(level=level)
        if intervals.empty:
            empty = self.point.assign(**dict.fromkeys(ELO_INTERVAL_COLUMNS, np.nan))
            return empty[[*ELO_COLUMNS, *ELO_INTERVAL_COLUMNS]]
        merged = self.point.merge(intervals, on=["model", "shot"], how="left")
        return merged[[*ELO_COLUMNS, *ELO_INTERVAL_COLUMNS]]

    def contrasts(self, *, reference: str, level: float = 0.95) -> pd.DataFrame:
        """Every model's rating minus ``reference``'s, per shot, with an interval.

        The difference is taken inside each replicate, so the interval keeps
        the correlation between two ratings fitted on the same games and is
        tighter than the two marginal intervals suggest. ``share_positive`` is
        the fraction of replicates where the model is ahead.
        """

        lower, upper = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
        point = self.point.set_index(["model", "shot"])["elo"]
        rows: list[dict[str, Any]] = []
        for label, frame in self.elo.items():
            if reference not in frame.columns:
                continue
            for model in frame.columns:
                deltas = (frame[model] - frame[reference]).dropna()
                if deltas.empty:
                    continue
                try:
                    estimate = float(point.loc[(model, label)] - point.loc[(reference, label)])
                except KeyError:
                    continue
                rows.append({
                    "model": model, "shot": label, "reference": reference, "delta": estimate,
                    "lo": float(deltas.quantile(lower)), "hi": float(deltas.quantile(upper)),
                    "share_positive": float((deltas > 0).mean()), "replicates": len(deltas),
                })
        return pd.DataFrame(
            rows, columns=["model", "shot", "reference", "delta", "lo", "hi",
                           "share_positive", "replicates"],
        )


def elo_bootstrap(
    frame: pd.DataFrame, *, shots: Iterable[int], anchor_models: Iterable[str],
    benchmark: str = "beyondarena", scope: str = "all", ties: str = "half",
    prior_games: float = 1.0, models: Iterable[str] | None = None, pooled: bool = True,
    pooled_shots: Iterable[int] | None = None, replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED, metric: str | None = None, absolute: bool = False,
) -> EloBootstrap:
    """Fit the rating table and its dataset-cluster bootstrap in one pass.

    Use this when both the per-model intervals and a contrast are wanted: the
    replicates are fitted once and both readings come off the same draws.
    ``absolute`` rates every (model, shot) in one fit instead of one fit per
    shot; see ``absolute_elo_bootstrap``.
    """

    if absolute:
        return absolute_elo_bootstrap(
            frame, shots=shots, anchor_models=anchor_models, benchmark=benchmark, scope=scope,
            ties=ties, prior_games=prior_games, models=models, pooled=pooled,
            pooled_shots=pooled_shots, replicates=replicates, seed=seed, metric=metric,
        )

    shots = [int(shot) for shot in shots]
    anchor_models = list(anchor_models)
    table = elo_table(frame, shots=shots, anchor_models=anchor_models, benchmark=benchmark,
                      scope=scope, ties=ties, prior_games=prior_games, models=models,
                      pooled=pooled, pooled_shots=pooled_shots, metric=metric)
    scores = protocol_scores(
        frame, benchmark=benchmark, shots=shots, scope=scope, models=models, metric=metric,
    )
    if scores.empty:
        return EloBootstrap(table, {}, {})
    elo, games = _replicate_elos(
        scores, shots=shots, anchor_models=anchor_models, ties=ties, prior_games=prior_games,
        pooled=pooled, pooled_shots=pooled_shots, replicates=replicates, seed=seed,
    )
    return EloBootstrap(table, elo, games)


#: Joins a model and a shot into one player of the absolute fit.
SHOT_PLAYER_SEPARATOR = " @k="


def _shot_player(model: str, shot: int) -> str:
    return f"{model}{SHOT_PLAYER_SEPARATOR}{int(shot)}"


def _split_shot_player(player: str) -> tuple[str, int]:
    model, shot = player.rsplit(SHOT_PLAYER_SEPARATOR, 1)
    return model, int(shot)


def _by_shot(frame: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Replicate columns of the absolute fit, one frame per shot with model columns."""

    columns: dict[int, dict[str, str]] = {}
    for player in frame.columns:
        model, shot = _split_shot_player(str(player))
        columns.setdefault(shot, {})[player] = model
    return {shot: frame[list(names)].rename(columns=names) for shot, names in sorted(columns.items())}


def absolute_elo_bootstrap(
    frame: pd.DataFrame, *, shots: Iterable[int], anchor_models: Iterable[str],
    benchmark: str = "beyondarena", scope: str = "all", ties: str = "half",
    prior_games: float = 1.0, models: Iterable[str] | None = None, replicates: int = 0,
    seed: int = BOOTSTRAP_SEED, metric: str | None = None, pooled: bool = False,
    pooled_shots: Iterable[int] | None = None,
) -> EloBootstrap:
    """Elo per model and shot on one scale for every shot.

    ``elo_table`` fits each shot alone, so a model's rating at one shot is its
    distance from the anchors at that shot. Here every (model, shot) is one
    player of a single Bradley-Terry fit. Two players meet on every table that
    both scored, at the same shot or at different shots. The anchor models at
    every shot fix one origin. A rise over k is thus a gain against the whole
    board, and a model at one k compares directly with another model at another k.

    The episodes of each shot come from their own draw, so two shots of one
    table can query different test rows. Both sides draw from the same test
    split, so a game across shots has more noise than a game at one shot, but
    no bias.

    The point table and the bootstrap frames have the layout of
    ``elo_bootstrap``, so ``table`` and ``contrasts`` work as there. A
    contrast is still taken between two models at one shot. With ``pooled``,
    the ``all`` label of a model is the mean of its ratings over
    ``pooled_shots`` (every shot by default), in the point fit and inside each
    replicate; a model without a rating at one of those shots gets no ``all``
    row.
    """

    shots = [int(shot) for shot in shots]
    scores = protocol_scores(
        frame, benchmark=benchmark, shots=shots, scope=scope, models=models, metric=metric,
    )
    if scores.empty:
        return EloBootstrap(pd.DataFrame(columns=ELO_COLUMNS), {}, {})
    joint = scores.assign(
        model=[_shot_player(model, shot) for model, shot in zip(scores["model"].astype(str), scores["shot"])],
        shot=0,
    )
    anchors = [_shot_player(model, shot) for model in anchor_models for shot in shots]
    rows = []
    for row in _fit(joint, key=("dataset",), anchor_models=anchors, ties=ties, prior_games=prior_games):
        model, shot = _split_shot_player(row["model"])
        rows.append({**row, "model": model, "shot": shot})
    point = pd.DataFrame(rows, columns=ELO_COLUMNS)
    pooled_set = ([int(shot) for shot in pooled_shots] if pooled_shots is not None else shots) \
        if pooled and len(shots) > 1 else []
    if pooled_set:
        point = pd.concat([point, _pooled_point(point, pooled_set)], ignore_index=True)
    if not replicates:
        return EloBootstrap(point, {}, {})
    elo, games = _replicate_elos(
        joint, shots=[0], anchor_models=anchors, ties=ties, prior_games=prior_games,
        pooled=False, pooled_shots=None, replicates=replicates, seed=seed,
    )
    if 0 not in elo:
        return EloBootstrap(point, {}, {})
    elo_by_shot, games_by_shot = _by_shot(elo[0]), _by_shot(games[0])
    if pooled_set and all(shot in elo_by_shot for shot in pooled_set):
        elo_by_shot[ALL_SHOTS] = _pooled_replicates(elo_by_shot, pooled_set, sum_up=False)
        games_by_shot[ALL_SHOTS] = _pooled_replicates(games_by_shot, pooled_set, sum_up=True)
    return EloBootstrap(point, elo_by_shot, games_by_shot)


def _pooled_point(point: pd.DataFrame, shots: Sequence[int]) -> pd.DataFrame:
    """The ``all`` rows of the absolute fit: each model's mean over ``shots``, if it has every one."""

    rows = point[point["shot"].isin(shots)]
    complete = rows.groupby("model")["shot"].nunique().eq(len(shots))
    rows = rows[rows["model"].isin(complete[complete].index)]
    pooled = rows.groupby("model", sort=False).agg(
        elo=("elo", "mean"), games=("games", "sum"), win_rate=("win_rate", "mean"),
        tables=("tables", "max"), datasets=("datasets", "max"), opponents=("opponents", "max"),
    ).reset_index()
    return pooled.assign(shot=ALL_SHOTS)[ELO_COLUMNS]


def _pooled_replicates(frames: dict[Any, pd.DataFrame], shots: Sequence[int], *, sum_up: bool) -> pd.DataFrame:
    """Per replicate, each model's mean (or sum) over ``shots``; NaN where it lacks one of them."""

    models = [m for m in frames[shots[0]].columns if all(m in frames[shot].columns for shot in shots)]
    stacked = np.stack([frames[shot][models].to_numpy(dtype=float) for shot in shots])
    values = stacked.sum(axis=0) if sum_up else stacked.mean(axis=0)
    return pd.DataFrame(values, columns=models, index=frames[shots[0]].index)
