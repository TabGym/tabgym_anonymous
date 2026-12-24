"""The resumable schema-card generation job."""

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.table_cards import GENERIC_TASK_LINE, TableCardManifest
from tabgym.data.table_cards_job import TableCardJobConfig, run_table_card_job
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import materialize_rendered_examples


@pytest.fixture(autouse=True)
def _word_tokens(monkeypatch):
    import tabgym.data.table_cards_job as job
    monkeypatch.setattr(job, "_card_token_counter", lambda config: (lambda text: len(text.split())))


def _example(table_id, target_name=None, ages=(31, 47, 22, 55), classes=("no", "yes")):
    row_ids = tuple(f"r{i}" for i in range(4))
    features = pd.DataFrame({"age": list(ages)}, index=list(row_ids))
    no, yes = classes
    target = pd.Series([no, yes, no, yes], index=list(row_ids))
    table = NormalizedTable(
        table_id=table_id, source_family_id=table_id, task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids,
        target_name=target_name or ("churn" if table_id == "t1" else "default"),
        task_description=GENERIC_TASK_LINE,
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id=table_id, source_family_id=table_id,
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:3],
        query_row_id=row_ids[3], feature_ids=("age",), episode_seed=1,
        query_target=yes, target_protocol_id="p",
        class_choices=classes, label_to_symbol=((no, "A"), (yes, "B")),
        support_targets=(no, yes, no),
    )
    return render_training_example(table, episode, RenderingConfig())


def _corpus(tmp_path, ids, examples=None):
    root = tmp_path / "rendered"
    materialize_rendered_examples(examples or [_example(i) for i in ids], root,
                                  source_episode_manifest_id="episodes-1",
                                  rendering_contract_id=RenderingConfig().contract_id)
    return root


GOOD = "Table: Accounts.\nColumns:\n- age: age in years\nTarget: churned (yes) or not (no)"
BAD = "Table: Accounts.\nColumns:\n- age: older people are usually yes\nTarget: churn"


def _config(tmp_path, root, **overrides):
    fields = dict(
        input_artifact_dirs=(str(root),), output_path=str(tmp_path / "cards.json"),
        teacher_model="m", teacher_base_url="http://unit.test/v1", teacher_api_key_env=None,
        max_concurrency=1,
    )
    fields.update(overrides)
    return TableCardJobConfig(**fields)


def test_job_writes_a_manifest_with_one_card_per_table_and_a_fallback_after_two_rejections(tmp_path):
    # t1 targets "churn" and gets a good card; t2 targets "default" and is rejected twice.
    root = _corpus(tmp_path, ["t1", "t2"])
    answers = {"churn": [GOOD], "default": [BAD, BAD]}

    def scripted(request):
        content = request["messages"][0]["content"]
        target = "churn" if 'Target column: "churn"' in content else "default"
        return {"text": answers[target].pop(0), "completion_tokens": 20, "response_id": "x"}

    result = run_table_card_job(_config(tmp_path, root), teacher=scripted)
    manifest = TableCardManifest.load(tmp_path / "cards.json")
    assert result["status"] == "complete" and result["tables"] == 2
    assert set(manifest.cards) == {"t1", "t2"}
    assert manifest.card_for("t1").accepted and manifest.card_for("t1").text == GOOD
    t2 = manifest.card_for("t2")
    assert t2.fallback and t2.text == "" and any("usually" in r for r in t2.reasons)
    assert answers == {"churn": [], "default": []}
    assert result["manifest_id"] == manifest.manifest_id


def test_job_resumes_from_partial_results_without_re_asking(tmp_path):
    root = _corpus(tmp_path, ["t1", "t2", "t3"])
    calls = {"n": 0}

    def teacher(request):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated stop")
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    with pytest.raises(KeyboardInterrupt):
        run_table_card_job(_config(tmp_path, root), teacher=teacher)
    partial = (tmp_path / "cards.json.partial.jsonl").read_text().splitlines()
    assert len(partial) == 1

    def teacher2(request):
        calls["n"] += 1
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    result = run_table_card_job(_config(tmp_path, root), teacher=teacher2)
    assert result["status"] == "complete" and result["accepted"] == 3
    assert calls["n"] == 2 + 2  # one interrupted call, then only the two unfinished tables


def test_a_transport_error_becomes_a_fallback_with_the_error_as_reason(tmp_path):
    root = _corpus(tmp_path, ["t1"])

    def teacher(request):
        raise ConnectionError("429 Too Many Requests")

    import tabgym.data.table_cards_job as job
    job_sleep = job.time.sleep
    job.time.sleep = lambda seconds: None
    try:
        result = run_table_card_job(_config(tmp_path, root, max_attempts=2), teacher=teacher)
    finally:
        job.time.sleep = job_sleep
    manifest = TableCardManifest.load(tmp_path / "cards.json")
    card = manifest.card_for("t1")
    assert result["fallback"] == 1 and card.fallback
    assert any("429" in r for r in card.reasons)


def test_job_id_ignores_paths_and_concurrency_but_not_the_teacher_or_cap(tmp_path):
    root = _corpus(tmp_path, ["t1"])
    a = _config(tmp_path, root)
    b = _config(tmp_path, root, max_concurrency=32)
    c = _config(tmp_path, root, output_path=str(tmp_path / "other.json"))
    d = _config(tmp_path, root, card_tokens=200)
    e = _config(tmp_path, root, teacher_model="other")
    assert a.job_id == b.job_id == c.job_id
    assert a.job_id != d.job_id and a.job_id != e.job_id


def test_a_rerun_re_asks_tables_that_fell_back_on_a_transport_failure(tmp_path):
    root = _corpus(tmp_path, ["t1"])
    import tabgym.data.table_cards_job as job
    job_sleep = job.time.sleep
    job.time.sleep = lambda seconds: None
    try:
        def down(request):
            raise ConnectionError("503 Service Unavailable")
        first = run_table_card_job(_config(tmp_path, root), teacher=down)
        assert first["fallback"] == 1
        (tmp_path / "cards.json").unlink()  # the manifest is set aside; the partial file stays
        asked = {"n": 0}

        def up(request):
            asked["n"] += 1
            return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}
        second = run_table_card_job(_config(tmp_path, root), teacher=up)
    finally:
        job.time.sleep = job_sleep
    assert asked["n"] == 1 and second["accepted"] == 1 and second["fallback"] == 0


def test_a_finished_manifest_with_transport_failures_re_asks_only_those_tables(tmp_path):
    root = _corpus(tmp_path, ["t1", "t2"])
    import tabgym.data.table_cards_job as job
    job_sleep = job.time.sleep
    job.time.sleep = lambda seconds: None
    try:
        def flaky(request):
            if "default" in request["messages"][0]["content"]:
                raise ConnectionError("400 Bad Request")
            return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}
        first = run_table_card_job(_config(tmp_path, root), teacher=flaky)
        assert first["accepted"] == 1 and first["fallback"] == 1
        (tmp_path / "cards.json.partial.jsonl").unlink()  # only the finished manifest is left
        asked = []

        def up(request):
            asked.append(request)
            return {"text": GOOD.replace("churn", "default"), "completion_tokens": 20, "response_id": "x"}
        second = run_table_card_job(_config(tmp_path, root), teacher=up)
        third = run_table_card_job(_config(tmp_path, root), teacher=up)
    finally:
        job.time.sleep = job_sleep
    assert len(asked) == 1 and "default" in asked[0]["messages"][0]["content"]
    assert second["accepted"] == 2 and second["fallback"] == 0 and third == second


def test_a_card_that_cannot_keep_one_column_under_the_cap_falls_back(tmp_path):
    root = _corpus(tmp_path, ["t1"])
    long_card = ("Table: " + "word " * 30 + "\nColumns:\n- age: age in years\nTarget: " + "word " * 30)

    def teacher(request):
        return {"text": long_card, "completion_tokens": 20, "response_id": "x"}

    result = run_table_card_job(_config(tmp_path, root, card_tokens=20), teacher=teacher)
    card = TableCardManifest.load(tmp_path / "cards.json").card_for("t1")
    assert result["fallback"] == 1 and card.fallback and any("cap" in r for r in card.reasons)


def test_tasks_of_one_dataset_share_one_card_from_one_request(tmp_path):
    # d-s0 shows "age" only as missing; d-s1 shows it as a number, so the dataset's card asks with "number".
    examples = [_example("d-s0", "churn", ages=(None,) * 4), _example("d-s1", "churn"),
                _example("e-f0", "default")]
    root = _corpus(tmp_path, None, examples)
    asked = []

    def teacher(request):
        asked.append(request["messages"][0]["content"])
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    result = run_table_card_job(_config(tmp_path, root), teacher=teacher)
    manifest = TableCardManifest.load(tmp_path / "cards.json")
    assert len(asked) == 2 and any('"age" (number)' in a and '"churn"' in a for a in asked)
    assert set(manifest.cards) == {"d-s0", "d-s1", "e-f0"} and result["tables"] == 3
    assert manifest.card_for("d-s0").text == manifest.card_for("d-s1").text
    assert manifest.card_for("d-s1").table_id == "d-s1" and manifest.header["card_scope"] == "dataset"
    again = run_table_card_job(_config(tmp_path, root), teacher=teacher)
    assert len(asked) == 2 and again == result


def test_table_scope_asks_once_per_task_and_keeps_the_old_job_id(tmp_path):
    root = _corpus(tmp_path, None, [_example("d-s0", "churn"), _example("d-s1", "churn")])
    asked = []

    def teacher(request):
        asked.append(request)
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    table = _config(tmp_path, root, card_scope="table")
    run_table_card_job(table, teacher=teacher)
    assert len(asked) == 2
    assert "card_scope" not in TableCardManifest.load(tmp_path / "cards.json").header
    assert table.job_id != _config(tmp_path, root).job_id


def test_tasks_of_one_dataset_with_different_classes_get_one_card_per_class_set(tmp_path):
    # Binned tables take bin edges from each fold, so folds can differ in class values.
    other = _example("d-s1", "churn", classes=("no", "maybe"))
    root = _corpus(tmp_path, None, [_example("d-s0", "churn"), other, _example("d-s2", "churn")])
    asked = []

    def teacher(request):
        asked.append(request)
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    run_table_card_job(_config(tmp_path, root), teacher=teacher)
    manifest = TableCardManifest.load(tmp_path / "cards.json")
    assert len(asked) == 2 and set(manifest.cards) == {"d-s0", "d-s1", "d-s2"}


def test_writer_target_name_map_puts_the_upstream_target_name_in_the_request(tmp_path):
    from tabgym.data.target_names import MAP_PATH, load_target_names
    import json
    map_id = json.loads(MAP_PATH.read_text())["map_id"]
    family, real = next(iter(load_target_names(map_id).items()))
    root = _corpus(tmp_path, None, [_example(family, "target")])
    asked = []

    def teacher(request):
        asked.append(request["messages"][0]["content"])
        return {"text": GOOD, "completion_tokens": 20, "response_id": "x"}

    config = _config(tmp_path, root, card_scope="table", writer_target_name_map_id=map_id,
                     instruction_version="table-card-v3")
    run_table_card_job(config, teacher=teacher)
    assert f"Target column: {json.dumps(real)}" in asked[0]
    header = TableCardManifest.load(tmp_path / "cards.json").header
    assert header["writer_target_name_map_id"] == map_id and "target_name_map_id" not in header
    assert config.job_id != _config(tmp_path, root, card_scope="table", instruction_version="table-card-v3").job_id
    with pytest.raises(ValueError, match="already has a real target name"):
        run_table_card_job(_config(tmp_path / "x", _corpus(tmp_path / "x", None, [_example(family, real)]),
                                   card_scope="table", writer_target_name_map_id=map_id), teacher=teacher)
