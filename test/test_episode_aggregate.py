from types import SimpleNamespace

from tabgym.benchmark.episode_aggregate import NAME, aggregation_dir, scored_row
from pathlib import Path


def example():
    source = SimpleNamespace(source_family_id="fam", query_row_id="q", support_row_ids=("a", "b"),
                             class_choices=("no", "yes"), query_target="yes", support_targets=("no", "no"))
    return SimpleNamespace(source_episode=source, answer_choices=["B", "A"])


def test_label_rows_get_the_answer_strings_of_the_render():
    row = {"episode_id": "e", "table_id": "t", "task_type": "classification",
           "prediction": "no", "gold": "yes", "probabilities": {"no": 0.7, "yes": 0.3}}
    out = scored_row(row, example())
    assert out["class_choices"] == ["no", "yes"]
    assert out["gold_label"] == "yes" and out["predicted_label"] == "no"
    assert out["gold"] == "A" and out["prediction"] == "B"
    assert out["probabilities"] == {"B": 0.7, "A": 0.3}
    assert out["probabilities_by_label"] == {"no": 0.7, "yes": 0.3}
    assert out["missing_classes"] == ["yes"] and out["represented_class_count"] == 1


def test_an_unparsed_answer_takes_the_most_likely_class():
    row = {"episode_id": "e", "table_id": "t", "task_type": "classification",
           "prediction": "maybe", "gold": "yes", "probabilities": {"no": 0.2, "yes": 0.8}}
    assert scored_row(row, example())["predicted_label"] == "yes"


def test_file_names_and_the_aggregation_directory():
    name = "multabench-full-real-target-budget64k-k4-llama3.2-3b-instruct-chat-untrained-classification.json"
    match = NAME.match(name)
    assert match["benchmark"] == "multabench-full-real-target-budget64k" and match["k"] == "4"
    assert aggregation_dir(Path(name)).name == name.removesuffix(".json") + ".aggregation"


def _render(directory, manifest):
    import json
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(manifest))


def test_a_render_recorded_under_the_cluster_project_root_resolves_here(tmp_path, monkeypatch):
    from tabgym.benchmark.episode_aggregate import local_render
    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    _render(tmp_path / "suite" / "k32" / "rendered", {"manifest_id": "m1"})
    found = local_render("/rg/prj/user/tabgym-artifacts/suite/k32/rendered", "m1")
    assert found == (tmp_path / "suite" / "k32" / "rendered", False)


def test_the_corrected_render_replaces_an_uncorrected_render_at_its_path(tmp_path, monkeypatch):
    import pytest
    from tabgym.data.label_guard import UNCORRECTED_RENDER_MANIFEST_IDS
    from tabgym.benchmark.episode_aggregate import local_render
    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(tmp_path))
    old = sorted(UNCORRECTED_RENDER_MANIFEST_IDS)[0]
    _render(tmp_path / "suite" / "k4" / "rendered",
            {"manifest_id": "new", "source_episode_manifest_id": "label-corrected-full-source-episodes-x"})
    recorded = "/home/other/tabgym-artifacts/suite/k4/rendered"
    assert local_render(recorded, old) == (tmp_path / "suite" / "k4" / "rendered", True)
    with pytest.raises(FileNotFoundError):
        local_render(recorded, "rendered-corpus-not-uncorrected")
