import math
import json

import pytest

from tools.class_coverage_analysis import memberships, problem_key, row_scores


def row(gold="C", support=("A", "B"), probabilities=None):
    return {"table_id": "t", "query_row_id": "q", "support_row_ids": ["r1", "r2"],
            "class_choices": ["A", "B", "C"], "gold_label": gold,
            "support_classes": list(support),
            "probabilities_by_label": probabilities or {"A": 0.8, "B": 0.2}}


def test_coverage_uses_observed_labels_not_nonzero_output_probabilities():
    result = row_scores(row(probabilities={"A": 0.3, "B": 0.3, "C": 0.4}))
    assert not result["all_classes_represented"]
    assert result["query_class_absent"]
    assert result["accuracy"] == 1
    assert memberships(result) == ("all", "some_class_absent", "query_class_absent")


def test_represented_query_is_not_full_class_coverage():
    result = row_scores(row(gold="A"))
    assert not result["all_classes_represented"]
    assert not result["query_class_absent"]
    assert memberships(result) == ("all", "some_class_absent", "query_class_represented_other_absent")


def test_full_coverage_even_if_model_assigns_a_class_zero_probability():
    result = row_scores(row(support=("A", "B", "C")))
    assert result["all_classes_represented"]
    assert not result["query_class_absent"]
    assert memberships(result) == ("all", "all_classes_represented")


def test_zero_probability_loss_and_floor_sensitivity_are_separate():
    result = row_scores(row())
    assert result["accuracy"] == 0
    assert result["zero_gold_probability"] == 1
    assert result["log_loss"] > 30
    assert result["log_loss_floor_0.001"] == pytest.approx(-math.log(0.001 / 1.001))
    assert result["log_loss_floor_1e-06"] > result["log_loss_floor_0.001"]


def test_corpus_ids_do_not_affect_matching_but_labeled_row_order_does():
    a, b = row(), {**row(), "episode_id": "other-corpus-id"}
    assert problem_key(a) == problem_key(b)
    b["support_row_ids"] = ["r2", "r1"]
    assert problem_key(a) != problem_key(b)


def test_counts_with_zero_entries_do_not_imply_class_coverage():
    a = row()
    a["support_class_counts"] = {"A": 2, "B": 1, "C": 0}
    a["support_classes"] = ["A", "B", "C"]
    assert row_scores(a)["query_class_absent"]


def test_native_and_baseline_match_by_rows_across_corpus_identities(tmp_path, monkeypatch):
    import tools.class_coverage_analysis as analysis

    source = tmp_path / "source"
    source.mkdir()
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({"split_manifest_id": "split", "manifest_id": "source"}))
    metadata = {k: row()[k] for k in ("table_id", "query_row_id", "support_row_ids", "class_choices")}
    monkeypatch.setattr(analysis, "source_metadata", lambda directory, split: {"baseline-id": metadata})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"episode_count": 1, "succeeded": 1, "split_manifest_id": "split",
        "episode_dir": str(source), "predictions": [{"episode_id": "baseline-id", "table_id": "t",
        "task_type": "classification", "gold": "C", "support_size": 2, "support_classes": ["A", "B"],
        "probabilities": {"A": 0.8, "B": 0.2}}]}))
    directory = tmp_path / "predictions"
    directory.mkdir()
    native = directory / "predictions.jsonl"
    native.write_text(json.dumps({**row(), "episode_id": "native-id", "task_type": "classification"}) + "\n")
    (tmp_path / "evaluation.json").write_text(json.dumps({"status": "complete", "prediction_count": 1}))
    a, _ = analysis.load_cell({"model": "a", "paths": [str(baseline)]})
    b, _ = analysis.load_cell({"model": "b", "paths": [str(native)]})
    assert a.keys() == b.keys()
    assert analysis.row_scores(next(iter(a.values()))) == analysis.row_scores(next(iter(b.values())))
    monkeypatch.setattr(analysis, "source_metadata", lambda directory, split: {"wrong-id": metadata})
    with pytest.raises(ValueError, match="no source episode matches"):
        analysis.load_cell({"model": "a", "paths": [str(baseline)]})
    frozen = {**row(), "episode_id": "baseline-id"}
    recovered, audit = analysis.load_cell({"model": "a", "paths": [str(baseline)]}, {"baseline-id": frozen})
    assert recovered.keys() == b.keys()
    assert audit[0]["metadata_recovered_from_same_native_episode"] == 1
    frozen["support_row_ids"] = ["r1"]
    rejected, audit = analysis.load_cell({"model": "a", "paths": [str(baseline)]}, {"baseline-id": frozen})
    assert rejected == {}
    assert audit[0]["multiclass_rows_without_verifiable_metadata"] == 1


def test_old_split_metadata_requires_the_full_saved_episode_hash(tmp_path, monkeypatch):
    from dataclasses import replace
    from tabgym.data.source_episodes import SourceEpisode
    import tabgym.data.materialize as materialize
    from tools.class_coverage_analysis import source_metadata

    original = SourceEpisode.build(split_manifest_id="original-split", table_id="t", source_family_id="t",
        task_type="classification", support_row_ids=["r1", "r2"], query_row_id="q", feature_ids=["f"],
        episode_seed=1, query_target="C", target_protocol_id="classify", class_choices=["A", "B", "C"],
        label_to_symbol=[("A", "X"), ("B", "Y"), ("C", "Z")], support_targets=["A", "B"])
    current = replace(original, split_manifest_id="filtered-split")
    monkeypatch.setattr(materialize, "iter_source_episodes", lambda directory: iter([current]))
    restored = source_metadata(tmp_path / "same-rows", "original-split")
    assert original.episode_id in restored
    assert current.episode_id not in restored
    changed = replace(current, support_row_ids=("r1", "r9"))
    monkeypatch.setattr(materialize, "iter_source_episodes", lambda directory: iter([changed]))
    assert original.episode_id not in source_metadata(tmp_path / "different-rows", "original-split")
