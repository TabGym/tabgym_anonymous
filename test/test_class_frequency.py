import math
import json

import pytest

from tabgym.benchmark.class_frequency import frequency_log_loss


def prediction(gold, a, b):
    return {"gold_label": gold, "probabilities_by_label": {"A": a, "B": b}}


def test_original_frequencies_weight_class_means_not_query_counts():
    rows = [prediction("A", 0.8, 0.2), prediction("B", 0.8, 0.2)]
    score = frequency_log_loss(rows, {"A": 90, "B": 10})
    assert score["sampled_log_loss"] == pytest.approx(-0.5 * math.log(0.8 * 0.2))
    assert score["original_frequency_log_loss"] == pytest.approx(-0.9 * math.log(0.8) - 0.1 * math.log(0.2))
    repeated = frequency_log_loss(rows + [rows[1]] * 8, {"A": 90, "B": 10})
    assert repeated["original_frequency_log_loss"] == pytest.approx(score["original_frequency_log_loss"])


def test_draws_are_scored_before_averaging_not_ensembled():
    rows = [prediction("A", 0.9, 0.1), prediction("A", 0.1, 0.9), prediction("B", 0.5, 0.5)]
    score = frequency_log_loss(rows, {"A": 1, "B": 1})
    assert score["original_frequency_log_loss"] == pytest.approx(-0.25 * math.log(0.9 * 0.1) - 0.5 * math.log(0.5))
    assert score["original_frequency_log_loss"] > -math.log(0.5)


def test_probability_normalization_matches_native_scorer():
    score = frequency_log_loss([prediction("A", 8, 2), prediction("B", 0, 0)], {"A": 1, "B": 1})
    assert score["original_frequency_log_loss"] == pytest.approx(-0.5 * math.log(0.8 * 0.5))


def test_matching_frequencies_recover_unweighted_loss():
    rows = [prediction("A", 0.8, 0.2), prediction("A", 0.3, 0.7), prediction("B", 0.8, 0.2)]
    score = frequency_log_loss(rows, {"A": 20, "B": 10})
    assert score["original_frequency_log_loss"] == pytest.approx(score["sampled_log_loss"])


@pytest.mark.parametrize("counts, match", [({"A": 90, "B": 10}, "without predictions"),
                                        ({"B": 10}, "without predictions"),
                                        ({"A": 0}, "empty"), ({"A": -1}, "nonnegative")])
def test_cannot_silently_drop_population_classes(counts, match):
    with pytest.raises(ValueError, match=match):
        frequency_log_loss([prediction("A", 0.8, 0.2)], counts)


def test_unexpected_query_label_is_an_error():
    with pytest.raises(ValueError, match="absent from original"):
        frequency_log_loss([prediction("A", 0.8, 0.2), prediction("B", 0.2, 0.8)], {"A": 5, "B": 0})


def test_complete_episode_file_maps_labels_without_answer_symbols(tmp_path):
    from tools.class_frequency_robustness import read_predictions

    path = tmp_path / "baseline.json"
    row = {"task_type": "classification", "gold": "class name", "probabilities": {"class name": 0.7, "other": 0.3}}
    path.write_text(json.dumps({"predictions": [row], "episode_count": 1, "succeeded": 1}))
    scored = list(read_predictions(path))
    assert scored[0]["gold_label"] == "class name"
    assert scored[0]["probabilities_by_label"] == row["probabilities"]
    path.write_text(json.dumps({"predictions": [row], "episode_count": 2, "succeeded": 1}))
    with pytest.raises(ValueError, match="incomplete"):
        list(read_predictions(path))


def test_comparisons_intersect_tasks_before_averaging_splits():
    import pandas as pd
    from tools.class_frequency_robustness import paired_contrasts

    rows = []
    for model, values in (("a", [("d", "d1", 1), ("d", "d2", 1), ("e", "e1", 0), ("f", "f1", 100)]),
                          ("b", [("d", "d1", 0), ("d", "d2", 0), ("e", "e1", 0)])):
        for dataset, table, value in values:
            rows.append(dict(suite="s", k=4, model=model, dataset=dataset, table=table,
                             sampled_log_loss=value, original_frequency_log_loss=value))
    result = paired_contrasts(pd.DataFrame(rows), 100)
    assert result.datasets.tolist() == [2, 2]
    assert result.tasks.tolist() == [3, 3]
    assert result.a_minus_b.tolist() == [0.5, 0.5]


def test_native_shard_must_match_recorded_prediction_count(tmp_path):
    from tools.class_frequency_robustness import read_predictions

    directory = tmp_path / "predictions"
    directory.mkdir()
    path = directory / "predictions.jsonl"
    path.write_text(json.dumps({"task_type": "classification", **prediction("A", 0.8, 0.2)}) + "\n")
    (tmp_path / "evaluation.json").write_text(json.dumps({"status": "complete", "prediction_count": 2}))
    with pytest.raises(ValueError, match="incomplete native"):
        list(read_predictions(path))
