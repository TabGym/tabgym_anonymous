import json
import pytest

from tabgym.data import label_guard
from tabgym.data.label_guard import ALLOW_ENV, corrected_prediction_rows, refuse_uncorrected_render, uncorrected_tables

OLD = sorted(label_guard.UNCORRECTED_RENDER_MANIFEST_IDS)[0]


def _cell(tmp_path, manifest, *, record=None, name="cell"):
    cell = tmp_path / name
    (cell / "aggregation").mkdir(parents=True)
    evaluation = {"eval_manifest_id": manifest, **({"label_correction": record} if record else {})}
    (cell / "evaluation.json").write_text(json.dumps(evaluation))
    return cell / "aggregation" / "aggregation.json"


def _aggregation():
    return {"table_metrics": [
        {"table_id": "mt-product-sentiment-f0", "source_family_id": "mt-product-sentiment"},
        {"table_id": "mt-jigsaw-toxicity-f0", "source_family_id": "mt-jigsaw-toxicity"},
    ]}


def test_aggregation_on_uncorrected_render_drops_product_sentiment(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    assert uncorrected_tables(_aggregation(), _cell(tmp_path, OLD)) == {"mt-product-sentiment-f0"}


def test_corrected_or_post_fix_aggregation_is_kept(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    path = _cell(tmp_path, "rendered-corpus-post-fix")
    assert uncorrected_tables(_aggregation(), path) == set()
    assert uncorrected_tables({**_aggregation(), "label_correction": {"x": 1}}, _cell(tmp_path, OLD, name="old")) == set()


def test_evaluation_record_marks_cell_correct(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    assert uncorrected_tables(_aggregation(), _cell(tmp_path, OLD, record={"x": 1})) == set()


def test_override_keeps_old_names(tmp_path, monkeypatch):
    monkeypatch.setenv(ALLOW_ENV, "1")
    assert uncorrected_tables(_aggregation(), _cell(tmp_path, OLD)) == set()


def test_episode_file_without_render_is_a_fitted_baseline(monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    payload = {"predictions": [{"table_id": "mt-product-sentiment-f0"}]}
    assert uncorrected_tables(payload, "x.json") == set()
    assert uncorrected_tables({**payload, "rendered_manifest_id": OLD}, "x.json") == {"mt-product-sentiment-f0"}


def test_bag_aggregation_reads_its_render_from_the_prediction_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    for name, manifest in (("old", OLD), ("new", "rendered-corpus-post-fix")):
        cell = tmp_path / name
        (cell / "aggregation").mkdir(parents=True)
        (cell / "predictions").mkdir()
        (cell / "predictions" / "manifest.json").write_text(json.dumps({"eval_manifest_id": manifest}))
        expected = {"mt-product-sentiment-f0"} if manifest == OLD else set()
        assert uncorrected_tables(_aggregation(), cell / "aggregation" / "aggregation.json") == expected


def test_prediction_rows_of_a_post_fix_render_need_no_correction(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("TABGYM_LABEL_CORRECTION_ROOT", str(tmp_path / "corrections"))
    rows = {"e1": {"episode_id": "e1", "source_family_id": "mt-product-sentiment"}}
    for name, manifest in (("old", OLD), ("new", "rendered-corpus-post-fix")):
        (tmp_path / name / "predictions").mkdir(parents=True)
        (tmp_path / name / "predictions" / "manifest.json").write_text(json.dumps({"eval_manifest_id": manifest}))
    assert corrected_prediction_rows(tmp_path / "new" / "predictions", rows) == rows
    with pytest.raises(ValueError, match="has no correction"):
        corrected_prediction_rows(tmp_path / "old" / "predictions", rows)


def test_reader_refuses_an_uncorrected_render(monkeypatch):
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    with pytest.raises(ValueError, match="swapped mt-product-sentiment"):
        refuse_uncorrected_render(OLD, "k4/rendered")
    refuse_uncorrected_render("rendered-corpus-post-fix", "k4/rendered")
    monkeypatch.setenv(ALLOW_ENV, "1")
    refuse_uncorrected_render(OLD, "k4/rendered")
