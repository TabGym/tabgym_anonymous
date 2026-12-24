import json
import math

import pytest

from tabgym.post_training import teacher_logprobs
from tabgym.post_training.teacher_logprobs import (
    CORPUS_ENTROPY,
    TEACHER_MANIFEST,
    UNKNOWN,
    TeacherManifest,
    TeacherStore,
    candidate_entropy,
    check_manifest,
    summarize_store,
    verify_store,
    write_shard,
)


def row(index):
    return {
        "corpus_index": index,
        "rendered_id": f"r{index}",
        "episode_id": f"e{index}",
        "candidate_token_ids": [5, 6],
        "answer_positions": [3, 9],
        "logprobs": [[math.log(0.25), math.log(0.75)], [math.log(0.5), math.log(0.5)]],
    }


def make_manifest(shards):
    return TeacherManifest(
        teacher_job_id="job",
        teacher_run="run",
        adapter_sha256="abc",
        corpus_manifest_id="rendered-corpus-a",
        rendering_contract_id="rendering-1",
        prompt_format="plain",
        max_length=1024,
        transformers_version="5.19.0",
        shards=shards,
    )


def build(tmp_path, shards):
    manifest = make_manifest(shards)
    (tmp_path / TEACHER_MANIFEST).write_text(json.dumps(manifest.to_dict()))
    return TeacherStore.open(tmp_path)


def test_store_round_trip_and_coverage(tmp_path):
    entry0 = write_shard(tmp_path, 0, [row(0), row(1)])
    entry1 = write_shard(tmp_path, 1, [row(3)])
    store = build(tmp_path, [entry1, entry0])
    assert store.coverage() == 2
    assert store.get(3)["rendered_id"] == "r3"
    assert store.get(2) is None
    with pytest.raises(ValueError, match="2"):
        store.require(0, 4)
    store.require(0, 2)


def test_check_manifest_refuses_other_corpus(tmp_path):
    store = build(tmp_path, [write_shard(tmp_path, 0, [row(0)])])
    good = dict(
        teacher_job_id="job",
        corpus_manifest_id="rendered-corpus-a",
        rendering_contract_id="rendering-1",
        prompt_format="plain",
        max_length=1024,
    )
    check_manifest(store, **good)
    with pytest.raises(ValueError):
        check_manifest(store, **{**good, "corpus_manifest_id": "rendered-corpus-other"})


def test_shard_checksum_is_verified(tmp_path):
    entry = write_shard(tmp_path, 0, [row(0)])
    path = tmp_path / entry["path"]
    path.write_bytes(path.read_bytes().replace(b"r0", b"r9"))
    with pytest.raises(ValueError, match="checksum"):
        build(tmp_path, [entry])


def test_candidate_entropy_of_uniform_binary():
    rows = [{"logprobs": [[0.0, -5.0], [math.log(0.5), math.log(0.5)]]}]
    assert candidate_entropy(rows) == pytest.approx(math.log(2))


def _old_manifest_dict(shards):
    # The live manifest of the first teacher pass has no supervision fields.
    data = make_manifest(shards).to_dict()
    assert "answer_weighting" not in data and "teacher_trained_on_corpus" not in data
    return data


def test_an_old_manifest_reads_and_writes_without_new_keys(tmp_path):
    entry = write_shard(tmp_path, 0, [row(0)])
    data = _old_manifest_dict([entry])
    manifest = TeacherManifest.from_dict(data)
    assert manifest.answer_weighting is UNKNOWN
    assert manifest.to_dict() == data


def test_check_manifest_compares_known_supervision_and_warns_on_unknown(tmp_path, capsys):
    store = build(tmp_path, [write_shard(tmp_path, 0, [row(0)])])
    good = dict(teacher_job_id="job", corpus_manifest_id="rendered-corpus-a",
                rendering_contract_id="rendering-1", prompt_format="plain", max_length=1024)
    supervision = {"answer_weighting": "answer_mean", "loss_mode": "all_answers",
                   "support_loss_sizes": [], "system_prompt": None}
    check_manifest(store, **good, supervision=supervision)
    assert "does not record answer_weighting" in capsys.readouterr().out
    known = make_manifest(store.manifest.shards)
    known.answer_weighting, known.loss_mode = "answer_mean", "all_answers"
    known.support_loss_sizes, known.system_prompt = [], None
    (tmp_path / TEACHER_MANIFEST).write_text(json.dumps(known.to_dict()))
    store = TeacherStore.open(tmp_path)
    check_manifest(store, **good, supervision={**supervision, "support_loss_sizes": ()})
    assert "WARNING" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="answer_weighting"):
        check_manifest(store, **good, supervision={**supervision, "answer_weighting": "deployment_depths"})
    with pytest.raises(ValueError, match="system_prompt"):
        check_manifest(store, **good, supervision={**supervision, "system_prompt": "You are"})


def test_reopen_reads_new_shards(tmp_path):
    first = write_shard(tmp_path, 0, [row(0)])
    store = build(tmp_path, [first])
    assert store.get(1) is None
    second = write_shard(tmp_path, 1, [row(1)])
    (tmp_path / TEACHER_MANIFEST).write_text(json.dumps(make_manifest([first, second]).to_dict()))
    assert store.reopen().get(1)["rendered_id"] == "r1"


def test_verify_records_good_shards_and_repairs_a_bad_one(tmp_path):
    store_dir = tmp_path / "store"
    entries = [write_shard(store_dir, 0, [row(0)]), write_shard(store_dir, 1, [row(1)])]
    (store_dir / TEACHER_MANIFEST).write_text(json.dumps(make_manifest(entries).to_dict()))
    state = tmp_path / "state.json"
    assert verify_store(store_dir, state=state) == []
    assert json.loads(state.read_text())["verified"] == {e["path"]: e["sha256"] for e in entries}
    # A verified shard is not read again.
    (store_dir / "shard-00000.jsonl").write_text("changed\n")
    assert verify_store(store_dir, state=state) == []
    assert verify_store(store_dir) == ["shard-00000.jsonl"]
    assert len(json.loads((store_dir / TEACHER_MANIFEST).read_text())["shards"]) == 2
    assert teacher_logprobs.main(["verify", str(store_dir), "--repair"]) == 1
    data = json.loads((store_dir / TEACHER_MANIFEST).read_text())
    assert [entry["path"] for entry in data["shards"]] == ["shard-00001.jsonl"]
    # The repair keeps the keys of the manifest.
    assert set(data) == set(make_manifest([]).to_dict())
    assert not (store_dir / "manifest.lock").exists()
    assert teacher_logprobs.main(["verify", str(store_dir)]) == 0


def test_summarize_writes_the_corpus_entropy(tmp_path):
    rows = [row(0), row(1)]
    entries = [write_shard(tmp_path, 0, rows)]
    (tmp_path / TEACHER_MANIFEST).write_text(json.dumps(make_manifest(entries).to_dict()))
    summary = summarize_store(tmp_path)
    written = json.loads((tmp_path / CORPUS_ENTROPY).read_text())
    assert written == summary
    assert summary["covered_range"] == [0, 2] and summary["rows"] == 2
    assert summary["teacher_trained_on_corpus"] is True and summary["teacher_note"]
    query_t1 = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    # The query position has p = (0.5, 0.5) at every temperature.
    assert summary["query_entropy"]["T=1"] == pytest.approx(math.log(2))
    assert summary["query_entropy"]["T=2"] == pytest.approx(math.log(2))
    assert summary["all_positions_entropy"]["T=1"] == pytest.approx((query_t1 + math.log(2)) / 2)
    weights = [0.25 ** 0.5, 0.75 ** 0.5]
    p = [w / sum(weights) for w in weights]
    flat_t2 = -sum(x * math.log(x) for x in p)
    assert summary["all_positions_entropy"]["T=2"] == pytest.approx((flat_t2 + math.log(2)) / 2)
    assert summary["all_positions_entropy"]["T=2"] > summary["all_positions_entropy"]["T=1"]


def test_the_module_runs_as_a_script_without_the_package(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    entries = [write_shard(tmp_path, 0, [row(0)])]
    (tmp_path / TEACHER_MANIFEST).write_text(json.dumps(make_manifest(entries).to_dict()))
    script = Path(teacher_logprobs.__file__)
    out = subprocess.run([sys.executable, "-I", str(script), "verify", str(tmp_path)],
                         capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "verify_ok"
