import json

from tabgym.benchmark.episode_baselines import completed_output_reason
from tabgym.benchmark.episode_llm import completed_payload
from tabgym.core.finished_index import build, finished_header, read_index, stub_payload


class Episode:
    def __init__(self, episode_id):
        self.episode_id = episode_id


def write_results(results):
    (results / "episode-baselines").mkdir(parents=True)
    payload = {
        "format_version": "episode-baselines-v1", "model": "toy-model", "split_manifest_id": "split-1",
        "preprocessing_version": "v9", "episode_count": 3, "tables_scored": 1,
        "predictions": [{"episode_id": "e0"}, {"episode_id": "e1"}, {"episode_id": "e2"}],
    }
    (results / "episode-baselines" / "suite-k4-toy-model.json").write_text(json.dumps(payload))
    cell = results / "aggregations" / "runs" / "a" / "evaluations" / "suite" / "k4"
    cell.mkdir(parents=True)
    (cell / "evaluation.json").write_text(json.dumps({"status": "complete", "evaluation_id": "ev-1"}))
    running = results / "aggregations" / "runs" / "a" / "evaluations" / "suite" / "k8"
    running.mkdir(parents=True)
    (running / "evaluation.json").write_text(json.dumps({"status": "running"}))


def write_index(results, root):
    entries = build(results, {})
    (root / "finished-index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    return entries


def test_index_lists_finished_results_only(tmp_path):
    results, root = tmp_path / "results", tmp_path / "root"
    root.mkdir()
    write_results(results)
    paths = {entry["path"] for entry in write_index(results, root)}
    assert paths == {"episode-baselines/suite-k4-toy-model.json", "runs/a/evaluations/suite/k4/evaluation.json"}
    assert finished_header(root / "runs/a/evaluations/suite/k4/evaluation.json", root)["status"] == "complete"
    assert finished_header(root / "runs/a/evaluations/suite/k8/evaluation.json", root) is None


def test_removed_file_counts_as_finished_only_under_its_contract(tmp_path, monkeypatch):
    results, root = tmp_path / "results", tmp_path / "root"
    root.mkdir()
    write_results(results)
    write_index(results, root)
    monkeypatch.setenv("TABGYM_ARTIFACT_ROOT", str(root))
    out = root / "episode-baselines" / "suite-k4-toy-model.json"  # not on this host
    episodes = [Episode("e0"), Episode("e1"), Episode("e2")]
    kwargs = dict(model="toy-model", episodes=episodes, split_manifest_id="split-1")
    assert completed_output_reason(out, preprocessing="v9", **kwargs)
    assert completed_output_reason(out, preprocessing="v10", **kwargs) is None
    assert completed_payload(stub_payload(finished_header(out, root)), expected=3)


def test_build_reuses_unchanged_lines(tmp_path):
    results = tmp_path / "results"
    write_results(results)
    first = build(results, {})
    index = tmp_path / "index.jsonl"
    index.write_text("".join(json.dumps(e) + "\n" for e in first))
    assert build(results, read_index(index)) == first


def test_box_episode_results_in_an_artifact_root_count(tmp_path):
    results, box = tmp_path / "results", tmp_path / "box"
    write_results(results)
    (box / "episode-llm").mkdir(parents=True)
    (box / "episode-llm" / "suite-k4-box-model.json").write_text(json.dumps({"model": "box-model", "predictions": [{"episode_id": "e0"}]}))
    (box / "episode-llm" / "suite-k4-box-model.json.partial.jsonl").write_text("{}\n")
    paths = {entry["path"] for entry in build(results, {}, (box,))}
    assert "episode-llm/suite-k4-box-model.json" in paths
    assert not any(path.endswith(".partial.jsonl") for path in paths)


def test_text_interface_shards_of_a_box_are_indexed(tmp_path):
    """A lane on another box must see a shard that this box finished."""

    results, root = tmp_path / "results", tmp_path / "root"
    write_results(results)
    shards = root / "episode-baselines-text-interfaces" / "shards"
    shards.mkdir(parents=True)
    payload = {"format_version": "episode-baselines-v1", "model": "limix2-tile",
               "predictions": [{"episode_id": "e0"}]}
    (shards / "suite-k4-limix2-tile.shard0of1.json").write_text(json.dumps(payload))
    (shards / "suite-k4-limix2-tile.shard0of1.json.partial.jsonl").write_text("{}\n")
    paths = {entry["path"] for entry in build(results, {}, (root,))}
    assert "episode-baselines-text-interfaces/shards/suite-k4-limix2-tile.shard0of1.json" in paths
    assert not any(path.endswith(".partial.jsonl") for path in paths)
