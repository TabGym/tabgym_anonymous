import math

import pytest

from tabgym.benchmark.aggregate import (
    CheckpointComparisonJobConfig,
    aggregate_contiguous_predictions,
    aggregate_predictions,
    compare_prediction_artifacts,
)
from tabgym.benchmark.predictions import materialize_prediction_rows


def _row(table, gold, predicted, probabilities, support=("no", "yes")):
    choices = ["no", "yes"]
    return {
        "episode_id": f"{table}-{gold}-{len(probabilities)}-{probabilities['yes']}",
        "table_id": table,
        "source_family_id": table,
        "task_type": "classification",
        "gold_label": gold,
        "predicted_label": predicted,
        "class_choices": choices,
        "probabilities_by_label": probabilities,
        "represented_class_count": len(set(support)),
        "missing_classes": [label for label in choices if label not in support],
    }


def test_aggregation_weights_tables_equally_not_rows():
    rows = [
        _row("small", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("small", "yes", "yes", {"no": 0.1, "yes": 0.9}),
    ]
    for index in range(10):
        gold = "no" if index % 2 == 0 else "yes"
        rows.append(_row("large", gold, "yes" if gold == "no" else "no", {"no": 0.5, "yes": 0.5}))
    result = aggregate_predictions(rows)
    by_table = {row["table_id"]: row for row in result["table_metrics"]}
    assert by_table["small"]["metrics"]["balanced_accuracy"] == 1.0
    assert by_table["large"]["metrics"]["balanced_accuracy"] == 0.0
    assert result["summaries"]["classification"]["mean"] == 0.5


def test_table_bootstrap_is_deterministic_and_reports_interval():
    rows = [
        _row("a", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("a", "yes", "yes", {"no": 0.1, "yes": 0.9}),
        _row("b", "no", "yes", {"no": 0.4, "yes": 0.6}),
        _row("b", "yes", "no", {"no": 0.6, "yes": 0.4}),
    ]
    first = aggregate_predictions(rows, bootstrap_replicates=200, bootstrap_seed=17)
    second = aggregate_predictions(rows, bootstrap_replicates=200, bootstrap_seed=17)
    summary = first["summaries"]["classification"]
    assert first == second
    assert summary["bootstrap_replicates"] == 200
    assert summary["ci_95"] == [0.0, 1.0]


def test_aggregation_marks_legacy_support_coverage_unavailable():
    rows = [
        _row("legacy", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("legacy", "yes", "yes", {"no": 0.1, "yes": 0.9}),
    ]
    for row in rows:
        row["represented_class_count"] = None
        row["missing_classes"] = None
    metrics = aggregate_predictions(rows)["table_metrics"][0]["metrics"]
    assert metrics["mean_support_class_coverage"] is None
    assert metrics["missing_class_episode_rate"] is None


def test_checkpoint_comparison_is_paired_on_tables(tmp_path):
    reference_rows = [
        _row("a", "no", "yes", {"no": 0.4, "yes": 0.6}),
        _row("a", "yes", "no", {"no": 0.6, "yes": 0.4}),
        _row("b", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("b", "yes", "no", {"no": 0.9, "yes": 0.1}),
    ]
    candidate_rows = [
        _row("a", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("a", "yes", "yes", {"no": 0.1, "yes": 0.9}),
        _row("b", "no", "no", {"no": 0.8, "yes": 0.2}),
        _row("b", "yes", "yes", {"no": 0.2, "yes": 0.8}),
    ]
    reference = materialize_prediction_rows(
        reference_rows, tmp_path / "reference", evaluation_id="eval-reference",
        training_job_id="train-reference", eval_manifest_id="episodes",
    )
    candidate = materialize_prediction_rows(
        candidate_rows, tmp_path / "candidate", evaluation_id="eval-candidate",
        training_job_id="train-candidate", eval_manifest_id="episodes",
    )
    config = CheckpointComparisonJobConfig(
        reference_prediction_dir=str(tmp_path / "reference"),
        reference_manifest_id=reference.manifest_id,
        candidate_prediction_dir=str(tmp_path / "candidate"),
        candidate_manifest_id=candidate.manifest_id,
        output_dir=str(tmp_path / "comparison"),
        bootstrap_replicates=200,
        bootstrap_seed=4,
    )
    result = compare_prediction_artifacts(config)
    contrast = result["contrasts"]["classification"]
    assert contrast["table_count"] == 2
    assert contrast["candidate_minus_reference"] == 0.75
    assert contrast["ci_95"] == [0.5, 1.0]
    assert compare_prediction_artifacts(config) == result


def test_aggregation_keeps_shot_and_seed_cells_separate():
    rows = []
    for shot, seed, correct in ((0, 1, False), (4, 1, True), (4, 2, False)):
        for gold in ("no", "yes"):
            predicted = gold if correct else ("yes" if gold == "no" else "no")
            row = _row(
                "table", gold, predicted,
                {"no": 0.9 if predicted == "no" else 0.1,
                 "yes": 0.9 if predicted == "yes" else 0.1},
            )
            row["episode_id"] = f"{shot}-{seed}-{gold}"
            row.update({"shot": shot, "seed": seed})
            rows.append(row)
    result = aggregate_predictions(rows, grouping_fields=("shot", "seed"))
    assert result["summaries"] == {}
    assert len(result["table_metrics"]) == 3
    by_condition = {
        (item["condition"]["shot"], item["condition"]["seed"]):
        item["summaries"]["classification"]["mean"]
        for item in result["condition_summaries"]
    }
    assert by_condition == {(0, 1): 0.0, (4, 1): 1.0, (4, 2): 0.0}


def test_contiguous_aggregation_matches_general_aggregation():
    rows = []
    for table, shot, seed, correct in (
        ("z-table", 8, 2, False),
        ("a-table", 4, 1, True),
        ("a-table", 8, 2, False),
    ):
        for gold in ("no", "yes"):
            predicted = gold if correct else ("yes" if gold == "no" else "no")
            row = _row(
                table, gold, predicted,
                {"no": 0.9 if predicted == "no" else 0.1,
                 "yes": 0.9 if predicted == "yes" else 0.1},
            )
            row["episode_id"] = f"{table}-{shot}-{seed}-{gold}"
            row.update({"shot": shot, "seed": seed})
            rows.append(row)
    expected = aggregate_predictions(
        rows, grouping_fields=("shot", "seed"),
        bootstrap_replicates=100, bootstrap_seed=17,
    )
    observed = aggregate_contiguous_predictions(
        iter(rows), grouping_fields=("shot", "seed"),
        bootstrap_replicates=100, bootstrap_seed=17,
    )
    assert observed == expected


def test_contiguous_aggregation_rejects_repeated_cell():
    rows = []
    for table in ("a", "b", "a"):
        for gold in ("no", "yes"):
            row = _row(
                table, gold, gold,
                {"no": 0.9 if gold == "no" else 0.1,
                 "yes": 0.9 if gold == "yes" else 0.1},
            )
            row["episode_id"] = f"{table}-{len(rows)}"
            row.update({"shot": 4, "seed": 1})
            rows.append(row)
    with pytest.raises(ValueError, match="non-contiguous"):
        aggregate_contiguous_predictions(rows, grouping_fields=("shot", "seed"))


def _family_row(table, family, gold, predicted, probabilities):
    row = _row(table, gold, predicted, probabilities)
    row["source_family_id"] = family
    return row


def _split_rows(family, splits, correct):
    """One perfect (or fully wrong) table per split of a dataset."""
    rows = []
    for split in range(splits):
        table = f"{family}-s{split}"
        for gold in ("no", "yes"):
            predicted = gold if correct else ("yes" if gold == "no" else "no")
            confident = 0.9 if predicted == "yes" else 0.1
            rows.append(_family_row(
                table, family, gold, predicted, {"no": 1.0 - confident, "yes": confident}
            ))
    return rows


def test_aggregation_weights_datasets_equally_not_splits():
    # BeyondArena runs a small dataset over many splits and a large one over a
    # single split. Averaging over tables would give the four-split dataset four
    # votes, which is the same table-vs-row bias one level up.
    rows = _split_rows("many-splits", splits=4, correct=True)
    rows += _split_rows("one-split", splits=1, correct=False)
    summary = aggregate_predictions(rows)["summaries"]["classification"]
    assert summary["table_count"] == 5
    assert summary["dataset_count"] == 2
    assert summary["mean"] == 0.5


def test_bootstrap_resamples_datasets_not_correlated_splits():
    # Splits of one dataset are correlated views of one table, so resampling
    # tables treats four of them as four independent draws and reports an
    # interval far too narrow.
    rows = _split_rows("many-splits", splits=4, correct=True)
    rows += _split_rows("one-split", splits=1, correct=False)
    summary = aggregate_predictions(
        rows, bootstrap_replicates=500, bootstrap_seed=17
    )["summaries"]["classification"]
    assert summary["ci_95"] == [0.0, 1.0]


def test_checkpoint_contrast_weights_datasets_equally_not_splits(tmp_path):
    # The same clustering the summaries need: a four-split dataset that improved
    # must not outvote a single-split dataset that regressed by the same margin.
    reference_rows = _split_rows("many-splits", splits=4, correct=False)
    reference_rows += _split_rows("one-split", splits=1, correct=True)
    candidate_rows = _split_rows("many-splits", splits=4, correct=True)
    candidate_rows += _split_rows("one-split", splits=1, correct=False)
    reference = materialize_prediction_rows(
        reference_rows, tmp_path / "reference", evaluation_id="eval-reference",
        training_job_id="train-reference", eval_manifest_id="episodes",
    )
    candidate = materialize_prediction_rows(
        candidate_rows, tmp_path / "candidate", evaluation_id="eval-candidate",
        training_job_id="train-candidate", eval_manifest_id="episodes",
    )
    result = compare_prediction_artifacts(CheckpointComparisonJobConfig(
        reference_prediction_dir=str(tmp_path / "reference"),
        reference_manifest_id=reference.manifest_id,
        candidate_prediction_dir=str(tmp_path / "candidate"),
        candidate_manifest_id=candidate.manifest_id,
        output_dir=str(tmp_path / "comparison"),
        bootstrap_replicates=500,
        bootstrap_seed=4,
    ))
    contrast = result["contrasts"]["classification"]
    assert contrast["table_count"] == 5
    assert contrast["dataset_count"] == 2
    # +1 on one dataset and -1 on the other is a wash, not the +0.6 a table mean
    # would report.
    assert contrast["candidate_minus_reference"] == 0.0
    assert contrast["ci_95"] == [-1.0, 1.0]


def _multiclass_row(table, gold, probabilities):
    return {
        "episode_id": f"{table}-{gold}-{probabilities['a']}",
        "table_id": table,
        "source_family_id": table,
        "task_type": "classification",
        "gold_label": gold,
        "predicted_label": max(probabilities, key=probabilities.get),
        "class_choices": ["a", "b", "c"],
        "probabilities_by_label": probabilities,
        "represented_class_count": 3,
        "missing_classes": [],
    }


def _regression_row(table, gold, prediction, scale=2.0):
    return {
        "episode_id": f"{table}-{gold}-{prediction}",
        "table_id": table,
        "source_family_id": table,
        "task_type": "regression",
        "gold": gold,
        "prediction": prediction,
        "effective_prediction": prediction,
        "regression_scale": scale,
        "parsed": True,
    }


def test_binary_tables_are_summarized_on_roc_auc():
    rows = [
        _row("bin", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("bin", "yes", "yes", {"no": 0.1, "yes": 0.9}),
    ]
    summaries = aggregate_predictions(rows)["summaries"]
    assert summaries["protocol_roc_auc"]["mean"] == 1.0
    assert summaries["protocol_roc_auc"]["higher_is_better"] is True
    # A binary table is not scored by the multiclass metric.
    assert "protocol_log_loss" not in summaries


def test_multiclass_tables_are_summarized_on_log_loss_not_roc_auc():
    rows = [
        _multiclass_row("multi", "a", {"a": 0.7, "b": 0.2, "c": 0.1}),
        _multiclass_row("multi", "b", {"a": 0.2, "b": 0.7, "c": 0.1}),
        _multiclass_row("multi", "c", {"a": 0.2, "b": 0.1, "c": 0.7}),
    ]
    summaries = aggregate_predictions(rows)["summaries"]
    assert "protocol_roc_auc" not in summaries
    assert summaries["protocol_log_loss"]["higher_is_better"] is False
    assert summaries["protocol_log_loss"]["mean"] == pytest.approx(-math.log(0.7))


def test_regression_tables_are_summarized_on_scale_normalized_rmse():
    rows = [_regression_row("reg", 10.0, 12.0), _regression_row("reg", 20.0, 18.0)]
    summary = aggregate_predictions(rows)["summaries"]["protocol_root_mean_squared_error"]
    assert summary["higher_is_better"] is False
    assert summary["mean"] == pytest.approx(1.0)


def test_protocol_summaries_are_clustered_by_dataset_like_the_others():
    rows = _split_rows("many-splits", splits=4, correct=True)
    rows += _split_rows("one-split", splits=1, correct=False)
    summary = aggregate_predictions(rows)["summaries"]["protocol_roc_auc"]
    assert summary["dataset_count"] == 2
    assert summary["mean"] == 0.5


def test_checkpoint_contrast_reports_the_protocol_metric(tmp_path):
    # A checkpoint picked on balanced accuracy is picked on a quantity the report
    # does not use, so the contrast carries the benchmark's metric too.
    reference = materialize_prediction_rows(
        _split_rows("bin", splits=1, correct=False), tmp_path / "reference",
        evaluation_id="eval-reference", training_job_id="train-reference",
        eval_manifest_id="episodes",
    )
    candidate = materialize_prediction_rows(
        _split_rows("bin", splits=1, correct=True), tmp_path / "candidate",
        evaluation_id="eval-candidate", training_job_id="train-candidate",
        eval_manifest_id="episodes",
    )
    result = compare_prediction_artifacts(CheckpointComparisonJobConfig(
        reference_prediction_dir=str(tmp_path / "reference"),
        reference_manifest_id=reference.manifest_id,
        candidate_prediction_dir=str(tmp_path / "candidate"),
        candidate_manifest_id=candidate.manifest_id,
        output_dir=str(tmp_path / "comparison"),
        bootstrap_replicates=100,
        bootstrap_seed=4,
    ))
    contrast = result["contrasts"]["protocol_roc_auc"]
    assert contrast["metric"] == "protocol_roc_auc"
    assert contrast["higher_is_better"] is True
    assert contrast["candidate_minus_reference"] == 1.0
    # The task-type contrast on balanced accuracy is still reported.
    assert result["contrasts"]["classification"]["metric"] == "balanced_accuracy"

def test_protocol_summaries_are_stratified_by_problem_kind(monkeypatch):
    """A suite that scores binary and multiclass on one metric keeps them apart.

    No reported suite does this now, so the test declares one. A binary AUC is
    not the same game as a macro one-vs-rest AUC, so the pooled mean is joined
    by a per-kind mean and by the counts it was built from.
    """

    from tabgym.benchmark.protocols import BENCHMARK_PROTOCOLS

    monkeypatch.setitem(BENCHMARK_PROTOCOLS, "strable",
                        {"binary": "roc_auc", "multiclass": "roc_auc", "regression": "r2"})
    rows = [
        _row("bin", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("bin", "yes", "yes", {"no": 0.2, "yes": 0.8}),
        _multiclass_row("mul", "a", {"a": 0.7, "b": 0.2, "c": 0.1}),
        _multiclass_row("mul", "b", {"a": 0.2, "b": 0.6, "c": 0.2}),
        _multiclass_row("mul", "c", {"a": 0.1, "b": 0.2, "c": 0.7}),
    ]
    summaries = aggregate_predictions(rows, benchmark="strable")["summaries"]
    assert summaries["protocol_roc_auc"]["table_count"] == 2
    assert summaries["protocol_roc_auc"]["kind_counts"] == {"binary": 1, "multiclass": 1}
    assert summaries["protocol_roc_auc_binary"]["table_count"] == 1
    assert summaries["protocol_roc_auc_binary"]["kind_counts"] == {"binary": 1}
    assert summaries["protocol_roc_auc_multiclass"]["table_count"] == 1
    assert summaries["protocol_roc_auc_multiclass"]["higher_is_better"] is True


def test_beyondarena_protocol_summaries_gain_counts_but_no_strata():
    """Every suite gives each kind its own metric, so no metric mixes kinds."""

    rows = [
        _row("bin", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("bin", "yes", "yes", {"no": 0.2, "yes": 0.8}),
        _multiclass_row("mul", "a", {"a": 0.7, "b": 0.2, "c": 0.1}),
        _multiclass_row("mul", "b", {"a": 0.2, "b": 0.6, "c": 0.2}),
        _multiclass_row("mul", "c", {"a": 0.1, "b": 0.2, "c": 0.7}),
    ]
    for benchmark in (None, "strable", "multabench"):
        summaries = aggregate_predictions(rows, benchmark=benchmark)["summaries"]
        assert summaries["protocol_roc_auc"]["kind_counts"] == {"binary": 1}, benchmark
        assert summaries["protocol_log_loss"]["kind_counts"] == {"multiclass": 1}, benchmark
    assert not [key for key in summaries if key.endswith(("_binary", "_multiclass"))
                and key.startswith("protocol_")]


def test_table_metrics_record_the_problem_kind():
    rows = [
        _row("bin", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("bin", "yes", "yes", {"no": 0.2, "yes": 0.8}),
    ]
    assert aggregate_predictions(rows)["table_metrics"][0]["protocol_kind"] == "binary"


def test_comparison_refuses_an_artifact_from_another_benchmark(tmp_path):
    """Checkpoint comparison scores on the BeyondArena protocol only.

    A STRABLE artifact would be scored on log loss where the suite scores on
    AUC, so it is refused rather than silently compared on the wrong game.
    """

    import json

    rows = [
        _row("a", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("a", "yes", "yes", {"no": 0.1, "yes": 0.9}),
    ]
    reference = materialize_prediction_rows(
        rows, tmp_path / "ref" / "predictions", evaluation_id="eval-reference",
        training_job_id="train-reference", eval_manifest_id="episodes",
    )
    candidate = materialize_prediction_rows(
        rows, tmp_path / "cand" / "predictions", evaluation_id="eval-candidate",
        training_job_id="train-candidate", eval_manifest_id="episodes",
    )
    (tmp_path / "cand" / "evaluation-job.json").write_text(json.dumps({"benchmark": "strable"}))
    config = CheckpointComparisonJobConfig(
        reference_prediction_dir=str(tmp_path / "ref" / "predictions"),
        reference_manifest_id=reference.manifest_id,
        candidate_prediction_dir=str(tmp_path / "cand" / "predictions"),
        candidate_manifest_id=candidate.manifest_id,
        output_dir=str(tmp_path / "comparison"),
    )
    with pytest.raises(ValueError, match="BeyondArena protocol"):
        compare_prediction_artifacts(config)

    # A BeyondArena arm, and an artifact recording no benchmark at all, both pass.
    (tmp_path / "cand" / "evaluation-job.json").write_text(
        json.dumps({"benchmark": "beyondarena-class-names"})
    )
    assert compare_prediction_artifacts(config)["contrasts"]


def test_comparison_refuses_a_benchmark_with_no_declared_protocol(tmp_path):
    import json

    rows = [
        _row("a", "no", "no", {"no": 0.9, "yes": 0.1}),
        _row("a", "yes", "yes", {"no": 0.1, "yes": 0.9}),
    ]
    reference = materialize_prediction_rows(
        rows, tmp_path / "ref" / "predictions", evaluation_id="eval-reference",
        training_job_id="train-reference", eval_manifest_id="episodes",
    )
    candidate = materialize_prediction_rows(
        rows, tmp_path / "cand" / "predictions", evaluation_id="eval-candidate",
        training_job_id="train-candidate", eval_manifest_id="episodes",
    )
    (tmp_path / "cand" / "aggregation-job.json").write_text(json.dumps({"benchmark": "imaginary"}))
    config = CheckpointComparisonJobConfig(
        reference_prediction_dir=str(tmp_path / "ref" / "predictions"),
        reference_manifest_id=reference.manifest_id,
        candidate_prediction_dir=str(tmp_path / "cand" / "predictions"),
        candidate_manifest_id=candidate.manifest_id,
        output_dir=str(tmp_path / "comparison"),
    )
    with pytest.raises(ValueError, match="BeyondArena protocol"):
        compare_prediction_artifacts(config)
