"""A frozen pool of opponents that rates checkpoints on a validation corpus.

Checkpoint selection on a per-table mean of ROC AUC is noisy at eight to
twenty queries per table and cannot combine task types. Rating the checkpoint
against systems that already scored the same validation episodes can: each
table is one game against each opponent, decided on the table's own protocol
metric, and the Bradley-Terry fit in ``tabgym.benchmark.rating`` turns the
outcomes into one Elo number.

The opponents' ratings are fitted once, among themselves, and frozen in the
pool artifact. Every checkpoint is then rated against that fixed field, so the
number means the same thing at step 25 and step 245, and across runs that
share the pool. The pool is tied to the source episodes (the tabular baselines
never see a prompt) and, for LLM opponents, to the exact rendered corpus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from collections.abc import Callable, Iterable, Mapping

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.data.materialize import iter_source_episodes, load_episode_manifest
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.aggregate import _protocol_metric
from tabgym.benchmark.predictions import iter_prediction_rows, load_prediction_manifest
from tabgym.benchmark.rating import (
    TieRule,
    fit_bradley_terry,
    rate_against_pool,
    tally_games,
    to_elo,
)
from tabgym.benchmark.task_metrics import table_metric
from tabgym.core.ids import stable_id
from tabgym.core.paths import portable_artifact_path, resolve_artifact_path
from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT, build_prompt_formatter
from tabgym.post_training.materialize import RenderedExampleManifest, load_rendered_manifest

POOL_FORMAT = "reference-pool-v1"
#: The evaluator contract the per-table scores were computed under; the same
#: string EvaluationJobConfig records, so a pool and an evaluation agree.
SCORING_VERSION = "tabgym-task-metrics-v2"
BASELINE_FORMAT = "episode-baselines-v1"
#: The normalized RMSE forms a pool's regression scores can carry (see
#: ReferencePool.regression_metric). New pools are built with the current one.
LEGACY_REGRESSION_METRIC = "table-scale"
REGRESSION_METRIC = "per-row"
REGRESSION_METRIC_FORMS = (LEGACY_REGRESSION_METRIC, REGRESSION_METRIC)
#: Which task types each rating scope covers. A classification-only run is
#: rated on the classification scope so regression strength never leaks into
#: its scale; a mixed run is rated on everything.
SCOPES: dict[str, tuple[str, ...]] = {
    "all": ("classification", "regression"),
    "classification": ("classification",),
    "regression": ("regression",),
}


@dataclass(frozen=True)
class TableInfo:
    task_type: str
    source_family_id: str
    protocol_metric: str
    episode_ids: tuple[str, ...]


@dataclass(frozen=True)
class Opponent:
    kind: str  # "baseline" or "llm"
    source: str
    digest: str
    scores: dict[str, float | None]
    rendered_manifest_id: str | None = None
    base_model: str | None = None
    model_revision: str | None = None


def baseline_row_to_prediction_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Rename an episode-baseline row so the LLM table scorers read it.

    ``episode_baselines`` writes ``gold``/``prediction``/``probabilities`` in
    label space; the scorers expect ``gold_label``/``predicted_label``/
    ``probabilities_by_label`` and, for regression, ``effective_prediction``.
    A row that recorded an error has no prediction and maps to None.
    """

    if "error" in row:
        return None
    base = {
        "episode_id": row["episode_id"],
        "table_id": row["table_id"],
        "task_type": row["task_type"],
    }
    if row["task_type"] == "regression":
        return {
            **base,
            "gold": row["gold"],
            "prediction": row["prediction"],
            "effective_prediction": row["prediction"],
            "regression_scale": row.get("regression_scale"),
        }
    return {
        **base,
        "gold_label": row["gold"],
        "predicted_label": row["prediction"],
        "probabilities_by_label": row.get("probabilities"),
    }


def table_protocols(episodes: Iterable[SourceEpisode]) -> dict[str, TableInfo]:
    """Per table: task type, dataset, the benchmark's metric, and its episode ids.

    Reference pools are fitted on the validation corpus, which is BeyondArena,
    so the metric comes from the BeyondArena protocol row. A pool built on
    another suite's corpus would need its benchmark threaded through here.
    """


    grouped: dict[str, list[SourceEpisode]] = {}
    for episode in episodes:
        grouped.setdefault(episode.table_id, []).append(episode)
    tables: dict[str, TableInfo] = {}
    for table_id, group in sorted(grouped.items()):
        first = group[0]
        task_type = str(getattr(first.task_type, "value", first.task_type))
        tables[table_id] = TableInfo(
            task_type=task_type,
            source_family_id=first.source_family_id,
            protocol_metric=_protocol_metric(
                task_type, None, [{"class_choices": first.class_choices}],
            ),
            episode_ids=tuple(sorted(episode.episode_id for episode in group)),
        )
    return tables


def table_scores(
    rows: Iterable[Mapping[str, Any]], tables: Mapping[str, TableInfo],
) -> dict[str, float | None]:
    """Protocol score per table, None where the rows do not cover the table.

    A table scored on a subset of its episodes is not the same problem as the
    table, so partial coverage is undefined rather than a score over fewer
    queries. Tables absent from ``rows`` are absent from the result.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        table_id = str(row["table_id"])
        if table_id in tables:
            grouped.setdefault(table_id, []).append(dict(row))
    scores: dict[str, float | None] = {}
    for table_id, table_rows in grouped.items():
        info = tables[table_id]
        covered = tuple(sorted(str(row["episode_id"]) for row in table_rows))
        if covered != info.episode_ids:
            scores[table_id] = None
            continue
        scores[table_id] = table_metric(table_rows, info.protocol_metric)
    return scores


def _scope_of(tables: Mapping[str, TableInfo], scope: str) -> set[str]:
    kinds = SCOPES[scope]
    return {table_id for table_id, info in tables.items() if info.task_type in kinds}


def _fit_scope_ratings(
    opponents: Mapping[str, Opponent], tables: Mapping[str, TableInfo], scope: str,
    *, ties: TieRule, prior_games: float,
) -> dict[str, float] | None:
    table_ids = _scope_of(tables, scope)
    if not table_ids:
        return None
    scores = {
        name: {table: value for table, value in opponent.scores.items() if table in table_ids}
        for name, opponent in opponents.items()
    }
    protocol = {table: tables[table].protocol_metric for table in table_ids}
    games = tally_games(scores, protocol, ties=ties)
    if not games:
        return None
    strengths = fit_bradley_terry(games, prior_games=prior_games)
    # Every opponent anchors the scale; one that played no game in this scope
    # (TabICL on regression) has no strength and is left out of the mean.
    return to_elo(strengths, anchor=strengths)


@dataclass(frozen=True)
class ReferencePool:
    source_episode_manifest_id: str
    split_manifest_id: str
    episode_count: int
    tables: dict[str, TableInfo]
    opponents: dict[str, Opponent]
    ratings: dict[str, dict[str, float]]
    prior_games: float = 1.0
    ties: str = "half"
    scoring_version: str = SCORING_VERSION
    format_version: str = POOL_FORMAT
    #: Which normalized RMSE the regression table scores were computed with.
    #: Pools built before 2026-10-31 divided a table's RMSE by its median
    #: support scale ("table-scale"); ``table_normalized_rmse`` now normalizes
    #: each row by its own scale ("per-row"), the form the aggregation and the
    #: Elo figures use. A candidate is scored with the current form, so a
    #: regression-scope rating against a table-scale pool is refused.
    regression_metric: str = LEGACY_REGRESSION_METRIC
    #: The pool's own frozen ratings are recomputed from the opponents'
    #: scores, so they are an output, not part of the identity.
    IDENTITY_FIELDS = ("source_episode_manifest_id", "prior_games", "ties", "scoring_version")

    def validate(self) -> None:
        if not self.source_episode_manifest_id or not self.split_manifest_id:
            raise ValueError("reference pool requires the source corpus identities")
        if not self.tables or not self.opponents:
            raise ValueError("reference pool requires tables and opponents")
        if self.ties not in ("half", "skip"):
            raise ValueError("reference pool ties must be 'half' or 'skip'")
        if self.prior_games < 0:
            raise ValueError("reference pool prior cannot be negative")
        if self.format_version != POOL_FORMAT:
            raise ValueError(f"unsupported reference pool format {self.format_version!r}")
        if self.regression_metric not in REGRESSION_METRIC_FORMS:
            raise ValueError(f"regression_metric must be one of {REGRESSION_METRIC_FORMS}")
        for name, opponent in self.opponents.items():
            if opponent.kind not in ("baseline", "llm"):
                raise ValueError(f"opponent {name!r} has unknown kind {opponent.kind!r}")
            if opponent.kind == "llm" and not opponent.rendered_manifest_id:
                raise ValueError(f"LLM opponent {name!r} must name its rendered corpus")

    @property
    def pool_id(self) -> str:
        self.validate()
        return stable_id("reference-pool", {
            **{name: getattr(self, name) for name in self.IDENTITY_FIELDS},
            # Absent at the legacy value, so every pool built before the field
            # existed keeps the id its configs name.
            **({"regression_metric": self.regression_metric}
               if self.regression_metric != LEGACY_REGRESSION_METRIC else {}),
            "opponents": [
                {"name": name, "kind": opponent.kind, "digest": opponent.digest}
                for name, opponent in sorted(self.opponents.items())
            ],
        })

    @property
    def protocol(self) -> dict[str, str]:
        return {table: info.protocol_metric for table, info in self.tables.items()}

    def scope_for(self, task_types: Iterable[str]) -> str:
        present = set(task_types)
        if present == {"classification", "regression"}:
            return "all"
        if len(present) == 1:
            scope = next(iter(present))
            if scope in SCOPES:
                return scope
        raise ValueError(f"no rating scope covers task types {sorted(present)}")

    def scores(self, scope: str) -> dict[str, dict[str, float | None]]:
        table_ids = _scope_of(self.tables, scope)
        rated = self.ratings.get(scope) or {}
        return {
            name: {table: value for table, value in opponent.scores.items() if table in table_ids}
            for name, opponent in self.opponents.items()
            if name in rated
        }

    def elo(self, scope: str) -> dict[str, float]:
        rated = self.ratings.get(scope)
        if not rated:
            raise ValueError(f"reference pool has no ratings for scope {scope!r}")
        return dict(rated)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("IDENTITY_FIELDS", None)
        return {"pool_id": self.pool_id, **payload}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReferencePool:
        data = dict(payload)
        expected = data.pop("pool_id", None)
        data["tables"] = {
            table: TableInfo(**{**info, "episode_ids": tuple(info["episode_ids"])})
            for table, info in data["tables"].items()
        }
        data["opponents"] = {name: Opponent(**record) for name, record in data["opponents"].items()}
        pool = cls(**data)
        pool.validate()
        if expected is not None and expected != pool.pool_id:
            raise ValueError("reference pool identity mismatch")
        return pool


def stale_baseline_contract(payload: Mapping[str, Any]) -> str | None:
    """Say why a baseline artifact is not on the current execution contract.

    The code of this build must have scored a fitted baseline (for text
    columns, with the e5 embedding). A constant baseline records no contract
    and needs none. The function returns ``None`` for a current artifact.
    """

    from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS

    model = payload.get("model")
    if model not in EXECUTION_CONTRACTS:
        return None
    field, current = EXECUTION_CONTRACTS[model]
    found = payload.get(field)
    if found == current:
        return None
    return f"{model} was scored under {field}={found!r}, the current contract is {current!r}"


def require_current_baselines(pool: ReferencePool) -> None:
    """Refuse a pool whose baseline opponents are not on the current contract.

    The pool stores only a digest of each baseline file. This function reads
    the file from its recorded source and compares it with that digest first.
    """

    problems = []
    for name, opponent in sorted(pool.opponents.items()):
        if opponent.kind != "baseline":
            continue
        path = Path(resolve_artifact_path(opponent.source))
        if not path.is_file():
            problems.append(f"{name}: baseline file {path} is missing")
            continue
        data = path.read_bytes()
        if sha256(data).hexdigest() != opponent.digest:
            problems.append(f"{name}: {path} changed after the pool was built")
            continue
        reason = stale_baseline_contract(json.loads(data))
        if reason is not None:
            problems.append(f"{name}: {reason}")
    if problems:
        raise ValueError(
            "reference pool rates against baselines that are not on the current "
            "execution contract; use a pool built from current baselines "
            "(the '-e5' pools):\n  " + "\n  ".join(problems)
        )


def _baseline_opponent(
    path: Path, tables: Mapping[str, TableInfo], *, split_manifest_id: str, episode_ids: set[str],
) -> Opponent:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != BASELINE_FORMAT:
        raise ValueError(f"{path} is not an {BASELINE_FORMAT} artifact")
    if payload.get("split_manifest_id") != split_manifest_id:
        raise ValueError(f"{path} was scored on a different table split")
    reason = stale_baseline_contract(payload)
    if reason is not None:
        raise ValueError(f"{path}: {reason}")
    rows = payload.get("predictions") or []
    covered = {str(row["episode_id"]) for row in rows}
    if covered != episode_ids:
        raise ValueError(
            f"{path} covers {len(covered)} episodes, the corpus has {len(episode_ids)}"
        )
    adapted = [
        converted for converted in (baseline_row_to_prediction_row(row) for row in rows)
        if converted is not None
    ]
    return Opponent(
        kind="baseline",
        source=portable_artifact_path(str(path)) or str(path),
        digest=sha256(path.read_bytes()).hexdigest(),
        scores=table_scores(adapted, tables),
    )


def _llm_opponent(
    directory: Path, tables: Mapping[str, TableInfo], *, rendered: RenderedExampleManifest,
    episode_ids: set[str],
) -> Opponent:
    manifest = load_prediction_manifest(directory)
    if manifest.eval_manifest_id != rendered.manifest_id:
        raise ValueError(f"{directory} was predicted on a different rendered corpus")
    rows = list(iter_prediction_rows(directory, manifest))
    covered = {str(row["episode_id"]) for row in rows}
    if not covered <= episode_ids:
        raise ValueError(f"{directory} predicts episodes outside the corpus")
    # The opponent may have been run on one task type or on a rendered subset;
    # a table it covers must be covered whole (table_scores refuses partial
    # tables), and a table it does not cover scores None, as TabICL does on
    # regression.
    for table_id, info in tables.items():
        seen = covered & set(info.episode_ids)
        if seen and seen != set(info.episode_ids):
            raise ValueError(f"{directory} covers table {table_id} only partially")
    base_model, _, revision = manifest.training_job_id.partition("@")
    return Opponent(
        kind="llm",
        source=portable_artifact_path(str(directory)) or str(directory),
        digest=manifest.manifest_id,
        scores=table_scores(rows, tables),
        rendered_manifest_id=rendered.manifest_id,
        base_model=base_model.removeprefix("base:") or None,
        model_revision=revision or None,
    )


def build_reference_pool(
    *,
    source_dir: str | Path,
    rendered_dir: str | Path,
    baselines: Mapping[str, str | Path],
    llms: Mapping[str, str | Path] = (),
    prior_games: float = 1.0,
    ties: TieRule = "half",
) -> ReferencePool:
    """Score every opponent on the corpus tables and freeze their ratings."""

    source_manifest = load_episode_manifest(source_dir)
    rendered = load_rendered_manifest(rendered_dir)
    if not rendered.covers_source(source_manifest.manifest_id):
        raise ValueError("rendered corpus was not rendered from the given source episodes")
    episodes = list(iter_source_episodes(source_dir, source_manifest))
    tables = table_protocols(episodes)
    episode_ids = {episode.episode_id for episode in episodes}
    opponents: dict[str, Opponent] = {}
    for name, path in baselines.items():
        opponents[name] = _baseline_opponent(
            Path(resolve_artifact_path(str(path))), tables,
            split_manifest_id=source_manifest.split_manifest_id, episode_ids=episode_ids,
        )
    for name, directory in dict(llms).items():
        if name in opponents:
            raise ValueError(f"duplicate opponent name {name!r}")
        opponents[name] = _llm_opponent(
            Path(resolve_artifact_path(str(directory))), tables, rendered=rendered,
            episode_ids=episode_ids,
        )
    ratings = {}
    for scope in SCOPES:
        fitted = _fit_scope_ratings(opponents, tables, scope, ties=ties, prior_games=prior_games)
        if fitted is not None:
            ratings[scope] = fitted
    pool = ReferencePool(
        source_episode_manifest_id=source_manifest.manifest_id,
        split_manifest_id=source_manifest.split_manifest_id,
        episode_count=len(episodes),
        tables=tables,
        opponents=opponents,
        ratings=ratings,
        prior_games=float(prior_games),
        ties=ties,
        regression_metric=REGRESSION_METRIC,
    )
    pool.validate()
    return pool


def write_reference_pool(pool: ReferencePool, output_dir: str | Path) -> Path:
    """Write ``pool.json``; an existing pool must be the same pool."""

    path = Path(output_dir) / "pool.json"
    if path.exists():
        existing = load_reference_pool(path)
        if existing.pool_id != pool.pool_id:
            raise FileExistsError(f"a different reference pool already exists at {path}")
    write_json_atomic(path, pool.to_dict())
    return path


def load_reference_pool(path: str | Path) -> ReferencePool:
    location = Path(resolve_artifact_path(str(path)))
    if location.is_dir():
        location = location / "pool.json"
    return ReferencePool.from_dict(read_json(location))


def verify_pool_against_corpus(
    pool: ReferencePool, rendered: RenderedExampleManifest, examples: Iterable[Any],
) -> None:
    """Refuse a pool that did not score the corpus this run is evaluated on."""

    if not rendered.covers_source(pool.source_episode_manifest_id):
        raise ValueError(
            "reference pool was scored on different source episodes than the evaluation corpus"
        )
    for name, opponent in pool.opponents.items():
        if opponent.kind == "llm" and opponent.rendered_manifest_id != rendered.manifest_id:
            raise ValueError(
                f"reference pool opponent {name!r} was predicted on a different rendering"
            )
    for example in examples:
        episode = example.source_episode
        info = pool.tables.get(episode.table_id)
        if info is None or episode.episode_id not in info.episode_ids:
            raise ValueError(
                f"evaluation episode {episode.episode_id} of table {episode.table_id} "
                "is not in the reference pool"
            )


def rating_metrics(
    rows: Iterable[Mapping[str, Any]], pool: ReferencePool, *, metric_prefix: str = "evaluation",
) -> dict[str, float]:
    """Rate one set of prediction rows against the frozen pool."""

    rows = list(rows)
    if not rows:
        return {}
    scope = pool.scope_for(str(row["task_type"]) for row in rows)
    if scope != "classification" and pool.regression_metric != REGRESSION_METRIC:
        raise ValueError(
            f"the reference pool scored its regression tables with the "
            f"{pool.regression_metric} normalized RMSE and the candidate is scored "
            f"with the {REGRESSION_METRIC} form; rebuild the pool (reference-pool-build)"
        )
    candidate = table_scores(rows, pool.tables)
    result = rate_against_pool(
        candidate, pool.scores(scope), pool.elo(scope), pool.protocol,
        ties=pool.ties, prior_games=pool.prior_games,  # type: ignore[arg-type]
    )
    metrics = result.as_metrics(metric_prefix)
    metrics[f"{metric_prefix}/rating_scope_is_all"] = float(scope == "all")
    return metrics


def reference_metrics(
    pool: ReferencePool, scope: str, *, metric_prefix: str = "evaluation",
) -> dict[str, float]:
    """The pool's frozen values as flat series to draw beside the candidate.

    Per opponent: its Elo in ``scope`` under ``rating_elo_ref_<name>``, which
    shares the ``rating_elo`` chart with the checkpoint's own rating, and the
    mean of its per-table protocol scores under
    ``protocol_<metric>_ref_<name>`` for each protocol metric in the scope
    (``roc_auc`` over binary tables, ``log_loss`` over multiclass,
    ``root_mean_squared_error`` over regression). The protocol means average
    the tables the pool actually scored, so they are comparable across
    opponents but not with the candidate's dataset-level aggregates.
    """

    metrics: dict[str, float] = {}
    scores = pool.scores(scope)
    for name, elo in sorted(pool.elo(scope).items()):
        metrics[f"{metric_prefix}/rating_elo_ref_{name}"] = float(elo)
        by_metric: dict[str, list[float]] = {}
        for table_id, value in scores.get(name, {}).items():
            if value is None:
                continue
            by_metric.setdefault(pool.tables[table_id].protocol_metric, []).append(float(value))
        for protocol_metric, values in sorted(by_metric.items()):
            metrics[f"{metric_prefix}/protocol_{protocol_metric}_ref_{name}"] = (
                sum(values) / len(values)
            )
    return metrics


def with_rating_metrics(evaluator: Callable[..., Any], pool: ReferencePool) -> Callable[..., Any]:
    """Add the pool rating to an evaluator's metrics, keeping its rows."""

    def rated(model, tokenizer, examples, **kwargs):
        metrics, rows = evaluator(model, tokenizer, examples, **kwargs)
        metrics = {**metrics, **rating_metrics(rows, pool)}
        if any("mode_prediction" in row for row in rows):
            # The expected-bin rows also hold the answer of the most probable
            # bin. Its rating continues the curve of the greedy readout.
            mode_rows = [
                {**row, "prediction": row["mode_prediction"], "effective_prediction": row["mode_prediction"]}
                if "mode_prediction" in row else row
                for row in rows
            ]
            metrics["evaluation/rating_elo_mode_bin"] = rating_metrics(mode_rows, pool)["evaluation/rating_elo"]
        return metrics, rows

    return rated


def frozen_rating_summary(pool: ReferencePool) -> str:
    """Human-readable opponent ratings per scope, for the build command's output."""

    lines = [f"pool {pool.pool_id}: {len(pool.tables)} tables, {pool.episode_count} episodes"]
    for scope, ratings in pool.ratings.items():
        ordered = sorted(ratings.items(), key=lambda item: -item[1])
        lines.append(f"  {scope}: " + ", ".join(f"{name}={elo:.0f}" for name, elo in ordered))
    return "\n".join(lines)



def base_llm_evaluation_id(
    *, base_model: str, revision: str, eval_manifest_id: str, task_types: Iterable[str],
    prompt_format: str = "plain", system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_regression_new_tokens: int = 16,
) -> str:
    """Identity of an untrained model's prediction artifact.

    Plain-format rows keep the id they were written under; a chat-format pass
    adds the format and its system prompt, so the two never resolve to one
    cached artifact.
    """

    payload: dict[str, Any] = {
        "base_model": base_model, "revision": revision,
        "eval_manifest_id": eval_manifest_id, "task_types": sorted(task_types),
        "scoring_version": SCORING_VERSION,
    }
    if prompt_format != "plain":
        payload["prompt_format"] = prompt_format
        payload["system_prompt"] = system_prompt
    if max_regression_new_tokens != 16:
        payload["max_regression_new_tokens"] = max_regression_new_tokens
    return stable_id("base-llm-predictions", payload)


def predict_base_llm(
    *, base_model: str, revision: str, rendered_dir: str | Path, output_dir: str | Path,
    task_types: Iterable[str] = ("classification", "regression"), inference_batch_size: int = 1,
    tokenizer_name_or_path: str | None = None,
    prompt_format: str = "plain", system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_regression_new_tokens: int = 16,
):
    """Score the untrained base model on a rendered corpus and freeze its rows.

    The rows become an LLM opponent in a reference pool; the manifest records
    the model and revision as ``base:<model>@<revision>`` so the pool can name
    them, and the rendered corpus id so a pool cannot mix renderings.
    """

    from tabgym.benchmark.job import load_base_model, load_tokenizer_from
    from tabgym.benchmark.task_metrics import evaluate_rendered_examples
    from tabgym.benchmark.predictions import materialize_prediction_rows
    from tabgym.post_training.materialize import iter_rendered_examples

    if not revision:
        raise ValueError("the base model needs an immutable revision")
    rendered_dir = Path(resolve_artifact_path(str(rendered_dir)))
    rendered = load_rendered_manifest(rendered_dir)
    allowed = set(task_types)
    examples = [
        example for example in iter_rendered_examples(rendered_dir, rendered)
        if str(getattr(example.source_episode.task_type, "value", example.source_episode.task_type))
        in allowed
    ]
    if not examples:
        raise ValueError(f"rendered corpus has no examples for task types {sorted(allowed)}")
    tokenizer = load_tokenizer_from(tokenizer_name_or_path or base_model)
    formatter = build_prompt_formatter(prompt_format, tokenizer, system_prompt)
    model = load_base_model(base_model, revision)
    kwargs = {"inference_batch_size": inference_batch_size} if inference_batch_size > 1 else {}
    if max_regression_new_tokens != 16:
        # Room for a model that reasons before its number; the parser skips a
        # closed <think> block. Part of the evaluation id below.
        kwargs["max_regression_new_tokens"] = max_regression_new_tokens
    _, rows = evaluate_rendered_examples(model, tokenizer, examples, formatter=formatter, **kwargs)
    training_job_id = f"base:{base_model}@{revision}" + ("" if prompt_format == "plain" else f"#{prompt_format}")
    return materialize_prediction_rows(
        rows, Path(resolve_artifact_path(str(output_dir))),
        evaluation_id=base_llm_evaluation_id(
            base_model=base_model, revision=revision, eval_manifest_id=rendered.manifest_id,
            task_types=allowed, prompt_format=prompt_format, system_prompt=system_prompt,
            max_regression_new_tokens=max_regression_new_tokens,
        ),
        training_job_id=training_job_id,
        eval_manifest_id=rendered.manifest_id,
    )
