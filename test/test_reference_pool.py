import json
import math

import pytest

from tabgym.core.artifacts import write_json_atomic
from tabgym.data.materialize import materialize_source_episodes
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.predictions import materialize_prediction_rows
from tabgym.benchmark.reference_pool import (
    baseline_row_to_prediction_row,
    build_reference_pool,
    load_reference_pool,
    rating_metrics,
    require_current_baselines,
    table_protocols,
    table_scores,
    verify_pool_against_corpus,
    with_rating_metrics,
    write_reference_pool,
)
from tabgym.benchmark.task_metrics import table_metric
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import load_rendered_manifest, materialize_rendered_examples
from tabgym.post_training.records import RenderedTrainingExample


def _episode(table, query, target, *, task=TaskType.CLASSIFICATION, scale=None):
    kwargs = dict(
        split_manifest_id="split-1", table_id=table, source_family_id=table, task_type=task,
        support_row_ids=["s1", "s2"], query_row_id=query, feature_ids=["x"],
        episode_seed=hash(query) % 1000, query_target=target, target_protocol_id="proto",
    )
    if task == TaskType.CLASSIFICATION:
        kwargs.update(class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")])
    else:
        kwargs.update(regression_scale=scale, regression_fallback=0.0)
    return SourceEpisode.build(**kwargs)


def _completion(ep):
    if ep.task_type == TaskType.CLASSIFICATION:
        return " B" if ep.query_target == "yes" else " A"
    return f" {ep.query_target}"


def _corpus(tmp_path):
    episodes = [
        _episode("cls", "q1", "yes"), _episode("cls", "q2", "no"),
        _episode("cls", "q3", "yes"), _episode("cls", "q4", "no"),
        _episode("reg", "r1", "1.0", task=TaskType.REGRESSION, scale=2.0),
        _episode("reg", "r2", "3.0", task=TaskType.REGRESSION, scale=2.0),
    ]
    source_dir = tmp_path / "source"
    source = materialize_source_episodes(
        episodes, source_dir, split_manifest_id="split-1", episode_config_id="cfg",
    )
    rendered_dir = tmp_path / "rendered"
    rendered = materialize_rendered_examples(
        [RenderedTrainingExample(ep, "prompt-v1", "p\nAnswer:", _completion(ep)) for ep in episodes],
        rendered_dir, source_episode_manifest_id=source.manifest_id,
        rendering_contract_id="prompt-v1",
    )
    return episodes, source_dir, rendered_dir, rendered


def _llm_rows(episodes, *, good):
    rows = []
    for ep in episodes:
        if ep.task_type == TaskType.CLASSIFICATION:
            p_yes = (0.9 if ep.query_target == "yes" else 0.1) if good else 0.5
            rows.append({
                "episode_id": ep.episode_id, "table_id": ep.table_id,
                "task_type": "classification", "gold_label": ep.query_target,
                "predicted_label": "yes" if p_yes >= 0.5 else "no",
                "probabilities_by_label": {"no": 1 - p_yes, "yes": p_yes},
            })
        else:
            gold = float(ep.query_target)
            rows.append({
                "episode_id": ep.episode_id, "table_id": ep.table_id,
                "task_type": "regression", "gold": gold,
                "prediction": gold if good else 0.0, "effective_prediction": gold if good else 0.0,
                "regression_scale": ep.regression_scale,
            })
    return rows


def _baseline_file(path, episodes, *, quality, extra=None):
    rows = []
    for ep in episodes:
        record = {"episode_id": ep.episode_id, "table_id": ep.table_id,
                  "task_type": ep.task_type.value, "model": path.stem}
        if ep.task_type == TaskType.CLASSIFICATION:
            p_yes = 0.5 + quality * (0.4 if ep.query_target == "yes" else -0.4)
            record.update(gold=ep.query_target, prediction="yes" if p_yes >= 0.5 else "no",
                          probabilities={"no": 1 - p_yes, "yes": p_yes}, support_classes=["no", "yes"])
        else:
            gold = float(ep.query_target)
            record.update(gold=gold, prediction=gold + (1 - quality) * 2.0,
                          regression_scale=ep.regression_scale)
        rows.append(record)
    write_json_atomic(path, {
        "format_version": "episode-baselines-v1", "model": path.stem,
        "split_manifest_id": "split-1", "episode_count": len(rows), "predictions": rows,
        **(extra or {}),
    })
    return path


def test_baseline_rows_score_like_llm_rows():
    baseline = [
        {"episode_id": "e1", "table_id": "t", "task_type": "classification",
         "gold": "yes", "prediction": "yes", "probabilities": {"no": 0.2, "yes": 0.8}},
        {"episode_id": "e2", "table_id": "t", "task_type": "classification",
         "gold": "no", "prediction": "no", "probabilities": {"no": 0.7, "yes": 0.3}},
    ]
    llm = [
        {"episode_id": "e1", "table_id": "t", "gold_label": "yes",
         "probabilities_by_label": {"no": 0.2, "yes": 0.8}},
        {"episode_id": "e2", "table_id": "t", "gold_label": "no",
         "probabilities_by_label": {"no": 0.7, "yes": 0.3}},
    ]
    adapted = [baseline_row_to_prediction_row(row) for row in baseline]
    assert table_metric(adapted, "roc_auc") == table_metric(llm, "roc_auc")
    assert table_metric(adapted, "log_loss") == pytest.approx(table_metric(llm, "log_loss"))
    assert baseline_row_to_prediction_row({"error": "boom", "episode_id": "e"}) is None
    regression = baseline_row_to_prediction_row({
        "episode_id": "r", "table_id": "t", "task_type": "regression",
        "gold": 1.0, "prediction": 1.5, "regression_scale": 2.0,
    })
    assert regression["effective_prediction"] == 1.5


def test_table_scores_require_full_coverage(tmp_path):
    episodes, *_ = _corpus(tmp_path)
    tables = table_protocols(episodes)
    assert tables["cls"].protocol_metric == "roc_auc"
    assert tables["reg"].protocol_metric == "root_mean_squared_error"
    rows = _llm_rows(episodes, good=True)
    full = table_scores(rows, tables)
    assert full["cls"] == 1.0 and full["reg"] == 0.0
    partial = table_scores(rows[1:], tables)
    assert partial["cls"] is None


def test_pool_builds_three_scopes_and_rates_a_candidate(tmp_path):
    episodes, source_dir, rendered_dir, rendered = _corpus(tmp_path)
    baselines = {
        "good": _baseline_file(tmp_path / "good.json", episodes, quality=1.0),
        "meh": _baseline_file(tmp_path / "meh.json", episodes, quality=0.5),
        "bad": _baseline_file(tmp_path / "bad.json", episodes, quality=0.0),
    }
    llm_dir = tmp_path / "base-llm"
    materialize_prediction_rows(
        _llm_rows(episodes, good=False), llm_dir, evaluation_id="base-eval",
        training_job_id="base:model@rev", eval_manifest_id=rendered.manifest_id,
    )
    pool = build_reference_pool(
        source_dir=source_dir, rendered_dir=rendered_dir, baselines=baselines,
        llms={"base": llm_dir},
    )
    assert set(pool.ratings) == {"all", "classification", "regression"}
    for scope, ratings in pool.ratings.items():
        assert sum(ratings.values()) / len(ratings) == pytest.approx(1000.0)
    assert pool.ratings["all"]["good"] > pool.ratings["all"]["meh"] > pool.ratings["all"]["bad"]
    assert pool.opponents["base"].base_model == "model"
    assert pool.opponents["base"].model_revision == "rev"

    path = write_reference_pool(pool, tmp_path / "pool")
    reloaded = load_reference_pool(path.parent)
    assert reloaded.pool_id == pool.pool_id
    assert reloaded == pool
    write_reference_pool(pool, tmp_path / "pool")  # identical pool is accepted

    verify_pool_against_corpus(pool, rendered, [])
    metrics = rating_metrics(_llm_rows(episodes, good=True), pool)
    # The candidate ties the best opponent on every table, so it lands beside it.
    assert metrics["evaluation/rating_elo"] == pytest.approx(pool.ratings["all"]["good"], abs=1e-3)
    assert metrics["evaluation/rating_elo"] > pool.ratings["all"]["meh"]
    assert metrics["evaluation/rating_games"] == 8.0
    assert metrics["evaluation/rating_scope_is_all"] == 1.0
    classification_only = rating_metrics(
        [row for row in _llm_rows(episodes, good=True) if row["task_type"] == "classification"],
        pool,
    )
    assert classification_only["evaluation/rating_scope_is_all"] == 0.0
    assert classification_only["evaluation/rating_games"] == 4.0


def test_pool_rejects_mismatched_inputs(tmp_path):
    episodes, source_dir, rendered_dir, rendered = _corpus(tmp_path)
    good = _baseline_file(tmp_path / "good.json", episodes, quality=1.0)
    pool = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                                baselines={"good": good, "bad": _baseline_file(
                                    tmp_path / "bad.json", episodes, quality=0.0)})

    other_split = json.loads(good.read_text())
    other_split["split_manifest_id"] = "split-2"
    write_json_atomic(tmp_path / "other.json", other_split)
    with pytest.raises(ValueError, match="different table split"):
        build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                             baselines={"other": tmp_path / "other.json", "good": good})

    truncated = json.loads(good.read_text())
    truncated["predictions"] = truncated["predictions"][:-1]
    write_json_atomic(tmp_path / "short.json", truncated)
    with pytest.raises(ValueError, match="covers"):
        build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                             baselines={"short": tmp_path / "short.json", "good": good})

    foreign = type(rendered)(**{**rendered.__dict__, "rendering_contract_id": "other"})
    with pytest.raises(ValueError, match="different rendered corpus"):
        llm_dir = tmp_path / "llm"
        materialize_prediction_rows(
            _llm_rows(episodes, good=False), llm_dir, evaluation_id="e",
            training_job_id="base:m@r", eval_manifest_id=foreign.manifest_id,
        )
        with_llm = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                                        baselines={"good": good}, llms={"base": llm_dir})
        verify_pool_against_corpus(with_llm, rendered, [])
    verify_pool_against_corpus(pool, rendered, [])
    with pytest.raises(ValueError, match="different source episodes"):
        verify_pool_against_corpus(pool, foreign.__class__(**{
            **rendered.__dict__, "source_episode_manifest_id": "episodes-other"}), [])
    stranger = RenderedTrainingExample(
        _episode("unknown", "z", "yes"), "prompt-v1", "p\nAnswer:", " B",
    )
    with pytest.raises(ValueError, match="not in the reference pool"):
        verify_pool_against_corpus(pool, rendered, [stranger])


def test_with_rating_metrics_keeps_the_evaluator_contract(tmp_path):
    episodes, source_dir, rendered_dir, _ = _corpus(tmp_path)
    pool = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir, baselines={
        "good": _baseline_file(tmp_path / "good.json", episodes, quality=1.0),
        "bad": _baseline_file(tmp_path / "bad.json", episodes, quality=0.0),
    })
    rows = _llm_rows(episodes, good=True)

    def evaluator(model, tokenizer, examples, **kwargs):
        return {"evaluation/classification_roc_auc": 1.0}, rows

    metrics, returned = with_rating_metrics(evaluator, pool)(None, None, [])
    assert returned is rows
    assert metrics["evaluation/classification_roc_auc"] == 1.0
    assert math.isfinite(metrics["evaluation/rating_elo"])
    assert rating_metrics([], pool) == {}


def test_reference_metrics_are_the_pool_values_as_flat_series(tmp_path):
    from tabgym.benchmark.reference_pool import reference_metrics

    episodes, source_dir, rendered_dir, _ = _corpus(tmp_path)
    pool = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir, baselines={
        "good": _baseline_file(tmp_path / "good.json", episodes, quality=1.0),
        "bad": _baseline_file(tmp_path / "bad.json", episodes, quality=0.0),
    })
    reference = reference_metrics(pool, "classification")
    assert reference["evaluation/rating_elo_ref_good"] == pool.ratings["classification"]["good"]
    assert reference["evaluation/rating_elo_ref_bad"] == pool.ratings["classification"]["bad"]
    protocol_keys = {key for key in reference if key.startswith("evaluation/protocol_")}
    metrics_in_scope = {
        info.protocol_metric for info in pool.tables.values() if info.task_type == "classification"
    }
    assert protocol_keys == {
        f"evaluation/protocol_{metric}_ref_{name}"
        for metric in metrics_in_scope for name in ("good", "bad")
    }
    # A classification scope never draws a regression line.
    assert not any("root_mean_squared_error" in key for key in reference)
    # Every value is a plain finite float the tracker can log.
    assert all(isinstance(value, float) for value in reference.values())


def test_pool_accepts_a_declared_subset_rendering_and_a_partial_llm(tmp_path):
    """A re-rendering that had to drop a table is a subset of the source set.

    It carries the parent's id, the pool build and the training-time check accept
    it by membership, and an LLM opponent scored on one task type covers whole
    tables and scores None on the rest.
    """

    from tabgym.benchmark.reference_pool import verify_pool_against_corpus

    episodes, source_dir, _, full = _corpus(tmp_path)
    from tabgym.data.materialize import load_episode_manifest
    source_id = load_episode_manifest(source_dir).manifest_id
    regression = [ep for ep in episodes if ep.task_type == TaskType.REGRESSION]
    subset_dir = tmp_path / "subset"
    subset = materialize_rendered_examples(
        [RenderedTrainingExample(ep, "prompt-v2", "p\nAnswer:", _completion(ep)) for ep in regression],
        subset_dir, source_episode_manifest_id="rerender-source-episodes-x",
        rendering_contract_id="prompt-v2", parent_source_episode_manifest_id=source_id,
    )
    assert subset.covers_source(source_id) and not full.covers_source("other")
    assert load_rendered_manifest(subset_dir).parent_source_episode_manifest_id == source_id
    # Corpora written before the field existed keep their id.
    assert "parent_source_episode_manifest_id" not in full.to_dict()

    llm_dir = tmp_path / "reg-llm"
    materialize_prediction_rows(
        _llm_rows(regression, good=True), llm_dir, evaluation_id="reg-eval",
        training_job_id="base:model@rev", eval_manifest_id=subset.manifest_id,
    )
    pool = build_reference_pool(
        source_dir=source_dir, rendered_dir=subset_dir,
        baselines={"good": _baseline_file(tmp_path / "good.json", episodes, quality=1.0),
                   "bad": _baseline_file(tmp_path / "bad.json", episodes, quality=0.0)},
        llms={"base": llm_dir},
    )
    assert pool.opponents["base"].scores == {"reg": pytest.approx(0.0)}
    assert set(pool.ratings["regression"]) == {"good", "bad", "base"}
    assert "base" not in pool.ratings["classification"]
    verify_pool_against_corpus(pool, subset, [])

    # Half a table is not a score.
    partial_dir = tmp_path / "partial-llm"
    materialize_prediction_rows(
        _llm_rows(regression[:1], good=True), partial_dir, evaluation_id="partial",
        training_job_id="base:model@rev", eval_manifest_id=subset.manifest_id,
    )
    with pytest.raises(ValueError, match="partially"):
        build_reference_pool(source_dir=source_dir, rendered_dir=subset_dir,
                             baselines={"good": tmp_path / "good.json"}, llms={"base": partial_dir})


def test_pool_refuses_baselines_off_the_current_contract(tmp_path):
    from tabgym.benchmark.episode_baselines import EXECUTION_CONTRACTS

    field, current = EXECUTION_CONTRACTS["cat"]
    episodes, source_dir, rendered_dir, _ = _corpus(tmp_path)
    majority = _baseline_file(tmp_path / "majority.json", episodes, quality=0.0)
    stale = _baseline_file(tmp_path / "cat.json", episodes, quality=1.0,
                           extra={field: "catboost-native-categorical-v1"})
    with pytest.raises(ValueError, match="current contract"):
        build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                             baselines={"cat": stale, "majority": majority})

    fresh = _baseline_file(tmp_path / "cat.json", episodes, quality=1.0, extra={field: current})
    pool = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir,
                                baselines={"cat": fresh, "majority": majority})
    require_current_baselines(pool)

    # A pool built before the check is refused when a job launches against it.
    _baseline_file(tmp_path / "cat.json", episodes, quality=1.0,
                   extra={field: "catboost-native-categorical-v1"})
    with pytest.raises(ValueError, match="changed after the pool was built"):
        require_current_baselines(pool)
    stale_opponent = pool.opponents["cat"].__class__(**{
        **pool.opponents["cat"].__dict__,
        "digest": __import__("hashlib").sha256((tmp_path / "cat.json").read_bytes()).hexdigest(),
    })
    stale_pool = pool.__class__(**{**pool.__dict__, "opponents": {**pool.opponents, "cat": stale_opponent}})
    with pytest.raises(ValueError, match="cat was scored under"):
        require_current_baselines(stale_pool)


def test_a_table_scale_pool_is_refused_in_a_regression_scope_and_kept_elsewhere(tmp_path):
    """Pools built before 2026-10-31 normalized a table's RMSE by its median
    scale; a candidate is scored per row, so the games would not be comparable."""

    import dataclasses

    from tabgym.benchmark.reference_pool import LEGACY_REGRESSION_METRIC, REGRESSION_METRIC

    episodes, source_dir, rendered_dir, rendered = _corpus(tmp_path)
    baselines = {
        "good": _baseline_file(tmp_path / "good.json", episodes, quality=1.0),
        "bad": _baseline_file(tmp_path / "bad.json", episodes, quality=0.0),
    }
    pool = build_reference_pool(source_dir=source_dir, rendered_dir=rendered_dir, baselines=baselines)
    assert pool.regression_metric == REGRESSION_METRIC
    legacy = dataclasses.replace(pool, regression_metric=LEGACY_REGRESSION_METRIC)
    # The legacy value is absent from the identity, so an old pool keeps its id.
    assert legacy.pool_id != pool.pool_id
    payload = legacy.to_dict()
    payload.pop("regression_metric")
    assert load_reference_pool.__module__  # the loader below reads the same payload
    from tabgym.benchmark.reference_pool import ReferencePool

    assert ReferencePool.from_dict(payload).regression_metric == LEGACY_REGRESSION_METRIC
    rows = _llm_rows(episodes, good=True)
    with pytest.raises(ValueError, match="table-scale"):
        rating_metrics(rows, legacy)
    with pytest.raises(ValueError, match="table-scale"):
        rating_metrics([row for row in rows if row["task_type"] == "regression"], legacy)
    classification = [row for row in rows if row["task_type"] == "classification"]
    assert rating_metrics(classification, legacy)["evaluation/rating_scope_is_all"] == 0.0
    assert rating_metrics(rows, pool)["evaluation/rating_scope_is_all"] == 1.0
