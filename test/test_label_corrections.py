import pandas as pd
import pytest

from tabgym.data.label_corrections import (
    _corrected_table,
    correct_episode,
    merge_episode_file,
    merged_aggregation,
)
from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.core.targets import TaskType

FAMILY = "mt-product-sentiment"
CHOICES = ("Cannot Say", "Negative", "No Sentiment", "Positive")


def _episode(query_target="Positive", support=("No Sentiment", "Positive", "Negative")):
    return SourceEpisode.build(
        split_manifest_id="split-x", table_id=f"{FAMILY}-f0", source_family_id=FAMILY,
        task_type=TaskType.CLASSIFICATION, support_row_ids=("r1", "r2", "r3"), query_row_id="r0",
        feature_ids=("text",), episode_seed=7, query_target=query_target,
        target_protocol_id="class-symbol-v1", class_choices=CHOICES,
        label_to_symbol=(("Cannot Say", "A"), ("Negative", "D"), ("No Sentiment", "C"), ("Positive", "B")),
        support_targets=support,
    )


def _table(labels):
    rows = tuple(f"r{i}" for i in range(len(labels)))
    return NormalizedTable(
        table_id=f"{FAMILY}-f0", source_family_id=FAMILY, task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"text": ["a"] * len(labels)}, index=rows),
        target=pd.Series(labels, index=rows), row_ids=rows, target_name="target",
    )


def test_correct_episode_keeps_rows_and_the_symbol_of_each_row():
    episode = _episode()
    fixed = correct_episode(episode)
    assert fixed.query_target == "No Sentiment"
    assert fixed.support_targets == ("Positive", "No Sentiment", "Negative")
    assert fixed.support_row_ids == episode.support_row_ids
    assert fixed.class_choices == CHOICES
    old, new = dict(episode.label_to_symbol), dict(fixed.label_to_symbol)
    assert new[fixed.query_target] == old[episode.query_target]
    assert [new[label] for label in fixed.support_targets] == [old[label] for label in episode.support_targets]
    assert fixed.episode_id != episode.episode_id


def test_corrected_table_reads_the_file_state_from_changed_rows_only():
    episode = _episode(query_target="Cannot Say", support=("Positive", "Negative", "No Sentiment"))
    old_file = _table(["Cannot Say", "Positive", "Negative", "No Sentiment"])
    fixed = _corrected_table(old_file, [episode])
    assert list(fixed.target) == ["Cannot Say", "No Sentiment", "Negative", "Positive"]
    assert _corrected_table(fixed, [episode]) is fixed
    with pytest.raises(ValueError):
        _corrected_table(_table(["Cannot Say", "Positive", "Negative", "Positive"]), [episode])


def _metric_row(table_id, family, value):
    return {"table_id": table_id, "source_family_id": family, "task_type": "classification",
            "classification_kind": None, "is_imbalanced": None, "benchmark_tier": None,
            "condition": {}, "protocol_kind": "multiclass", "protocol_metric": "roc_auc",
            "metrics": {"balanced_accuracy": value, "protocol_roc_auc": value}}


def test_merged_aggregation_replaces_only_the_corrected_tables():
    cell = {
        "aggregation_id": "aggregation-old", "prediction_manifest_id": "predictions-old",
        "config": {"bootstrap_replicates": 0, "bootstrap_seed": 1, "grouping_fields": []},
        "table_metrics": [_metric_row("mt-a-f0", "mt-a", 0.8), _metric_row(f"{FAMILY}-f0", FAMILY, 0.4)],
    }
    merged = merged_aggregation(cell, [_metric_row(f"{FAMILY}-f0", FAMILY, 0.6)], {"correction_evaluation_id": "e"})
    values = {row["table_id"]: row["metrics"]["protocol_roc_auc"] for row in merged["table_metrics"]}
    assert values == {"mt-a-f0": 0.8, f"{FAMILY}-f0": 0.6}
    assert merged["summaries"]["protocol_roc_auc"]["mean"] == pytest.approx(0.7)
    assert merged["label_correction"]["original_aggregation_id"] == "aggregation-old"
    with pytest.raises(ValueError):
        merged_aggregation(cell, [], {})


def test_merge_episode_file_is_idempotent(tmp_path):
    import json

    old = tmp_path / "cell.json"
    new = tmp_path / "fixed.json"
    old.write_text(json.dumps({"predictions": [
        {"table_id": "mt-a-f0", "gold": "x"}, {"table_id": f"{FAMILY}-f0", "gold": "Positive"},
    ]}))
    new.write_text(json.dumps({"predictions": [{"table_id": f"{FAMILY}-f0", "gold": "No Sentiment"}]}))
    assert merge_episode_file(old, new) == 1
    payload = json.loads(old.read_text())
    assert [row["gold"] for row in payload["predictions"]] == ["x", "No Sentiment"]
    assert merge_episode_file(old, new) == 0
    assert (tmp_path / "cell.json.pre-label-correction").exists()


def test_rename_baseline_labels_keeps_scores_and_is_idempotent(tmp_path):
    import json

    from tabgym.data.label_corrections import rename_baseline_labels

    path = tmp_path / "base.json"
    path.write_text(json.dumps({"predictions": [{
        "episode_id": "episode-old", "table_id": f"{FAMILY}-f0", "task_type": "classification",
        "gold": "Positive", "prediction": "No Sentiment", "correct": False,
        "probabilities": {"Positive": 0.3, "No Sentiment": 0.7}, "support_classes": list(CHOICES),
    }, {"episode_id": "episode-other", "table_id": "mt-a-f0", "task_type": "classification", "gold": "Positive"}]}))
    assert rename_baseline_labels(path, {"episode-old": "episode-new"}) == 1
    first, other = json.loads(path.read_text())["predictions"]
    assert (first["gold"], first["prediction"], first["episode_id"]) == ("No Sentiment", "Positive", "episode-new")
    assert first["probabilities"] == {"No Sentiment": 0.3, "Positive": 0.7}
    assert other["gold"] == "Positive"
    assert rename_baseline_labels(path, {}) == 0
