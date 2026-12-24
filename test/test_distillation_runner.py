"""Runner wiring of answer distillation: coverage, collator and corpus index."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from tabgym.core.config import DistillationConfig, SFTStageConfig, TrainerRuntimeConfig
from tabgym.post_training import runner
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.records import SFTRecord, to_tokenized_sft_dataset
from tabgym.post_training.teacher_logprobs import TeacherManifest, TeacherStore
from tabgym.post_training.trl_trainers import DistillingCollator
from tabgym.core.targets import TaskType


def _config(tmp_path, *, milestones=(16, 32, 48), max_steps=48, **runtime):
    output = tmp_path / "run"
    options = dict(max_steps=max_steps, corpus_order=True, gradient_accumulation_steps=1)
    if milestones:
        options.update(lr_scheduler_type="wsd_s", wsd_milestones=milestones, warmup_ratio=0.0)
    options.update(runtime)
    return TrainingJobConfig(
        stage="direct_sft", base_model_name_or_path="base", train_artifact_dir="data",
        output_dir=str(output), model_revision="revision-1",
        sft=SFTStageConfig(
            TrainerRuntimeConfig(str(output), **options),
            loss_mode="all_answers", answer_weighting="answer_mean", max_length=4096,
            distillation=DistillationConfig("teacher-dir", "teacher-job"),
        ),
    )


def _store(count, **manifest):
    fields = dict(
        teacher_job_id="teacher-job", teacher_run="run", adapter_sha256="x",
        corpus_manifest_id="corpus-1", rendering_contract_id="contract-1",
        prompt_format="plain", max_length=4096, transformers_version="5",
        shards=[{"path": "shard-00000.jsonl", "start": 0, "end": count, "sha256": "-"}] if count else [],
    )
    fields.update(manifest)
    rows = {
        index: {
            "corpus_index": index, "candidate_token_ids": [7, 8],
            "answer_positions": [2, 4], "logprobs": [[-0.1, -2.0], [-1.0, -0.5]],
        }
        for index in range(count)
    }
    return TeacherStore(TeacherManifest(**fields), rows)


@pytest.fixture
def corpus_manifest(monkeypatch):
    manifest = SimpleNamespace(manifest_id="corpus-1", rendering_contract_id="contract-1", example_count=48)
    monkeypatch.setattr(runner, "load_rendered_manifest", lambda path: manifest)
    return manifest


def test_coverage_check_uses_next_milestone(tmp_path, corpus_manifest):
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="15"):
        runner.check_teacher_coverage(config, _store(15), 10)
    assert runner.check_teacher_coverage(config, _store(16), 10) == 16


def test_coverage_check_without_milestones_needs_max_steps(tmp_path, corpus_manifest):
    config = _config(tmp_path, milestones=(), max_steps=20)
    assert runner.check_teacher_coverage(config, _store(20), 0) == 20
    with pytest.raises(ValueError, match="19"):
        runner.check_teacher_coverage(config, _store(19), 0)


def test_resume_past_coverage_refuses(tmp_path, corpus_manifest):
    # Step 40 needs the rows up to the milestone at step 48.
    with pytest.raises(ValueError, match="40"):
        runner.check_teacher_coverage(_config(tmp_path), _store(32), 40)


def test_coverage_check_refuses_more_than_one_episode_per_step(tmp_path, corpus_manifest):
    with pytest.raises(ValueError, match="one episode per step"):
        runner.check_teacher_coverage(_config(tmp_path, gradient_accumulation_steps=2), _store(32), 0)
    with pytest.raises(ValueError, match="corpus_order"):
        runner.check_teacher_coverage(_config(tmp_path, corpus_order=False), _store(32), 0)


def test_coverage_check_refuses_a_selection_of_the_corpus(tmp_path, corpus_manifest):
    # A selected subset moves the corpus index of the later rows.
    with pytest.raises(ValueError, match="47 of the 48"):
        runner.check_teacher_coverage(_config(tmp_path), _store(48), 0, train_count=47)
    assert runner.check_teacher_coverage(_config(tmp_path), _store(48), 0, train_count=48) == 16


def test_coverage_check_compares_the_manifest(tmp_path, corpus_manifest):
    with pytest.raises(ValueError, match="corpus_manifest_id"):
        runner.check_teacher_coverage(_config(tmp_path), _store(32, corpus_manifest_id="other"), 0)
    with pytest.raises(ValueError, match="teacher_job_id"):
        runner.check_teacher_coverage(_config(tmp_path), _store(32, teacher_job_id="other"), 0)


class _PadTokenizer:
    padding_side = "right"
    eos_token_id = 99

    def pad(self, features, padding, return_tensors):
        width = max(len(feature["input_ids"]) for feature in features)
        return {"input_ids": torch.tensor([
            list(feature["input_ids"]) + [0] * (width - len(feature["input_ids"]))
            for feature in features
        ])}


def _feature(index=None, length=6, answers=(2, 4), eos=False):
    # The teacher rows of _store have the answer positions 2 and 4 after the
    # shift, so the labels at 3 and 5 are set.
    labels = [-100] * length
    for position in answers:
        labels[position + 1] = 7
    if eos:
        labels[-1] = _PadTokenizer.eos_token_id
    feature = {
        "input_ids": list(range(1, length + 1)),
        "labels": labels,
        "loss_weights": [0.0] * length,
    }
    if index is not None:
        feature["corpus_index"] = index
    return feature


def test_distilling_collator_refuses_missing_row():
    collator = DistillingCollator(_PadTokenizer(), _store(3))
    with pytest.raises(ValueError, match="corpus index 5"):
        collator([_feature(1), _feature(5)])


def test_distilling_collator_joins_the_teacher_row():
    collator = DistillingCollator(_PadTokenizer(), _store(3))
    features = [_feature(0), _feature(2)]
    batch = collator(features)
    assert "corpus_index" not in batch
    assert batch["teacher_positions"].tolist() == [[2, 4], [2, 4]]
    assert batch["teacher_candidates"].tolist() == [[[7, 8], [7, 8]]] * 2
    assert batch["teacher_logprobs"][0].flatten().tolist() == pytest.approx([-0.1, -2.0, -1.0, -0.5])
    # The collator does not change the features of the caller.
    assert features[0]["corpus_index"] == 0


def test_distilling_collator_drops_a_final_eos_position():
    batch = DistillingCollator(_PadTokenizer(), _store(3))([_feature(0, length=8, eos=True)])
    assert batch["teacher_positions"].tolist() == [[2, 4]]


@pytest.mark.parametrize("answers", [(2,), (2, 4, 5), (1, 4)])
def test_distilling_collator_refuses_positions_that_differ(answers):
    # (2,): a teacher position has no label. (2, 4, 5): a supervised position
    # has no teacher row. (1, 4): the positions moved.
    collator = DistillingCollator(_PadTokenizer(), _store(3))
    with pytest.raises(ValueError, match="not the supervised positions"):
        collator([_feature(0, length=8, answers=answers)])


def test_distilling_collator_opens_the_store_again_on_a_miss():
    class _Growing:
        def __init__(self, count):
            self.inner = _store(count)
            self.reopened = 0

        def get(self, index):
            return self.inner.get(index)

        def reopen(self):
            self.reopened += 1
            return _store(5)

    store = _Growing(3)
    collator = DistillingCollator(_PadTokenizer(), store)
    batch = collator([_feature(4)])
    assert store.reopened == 1
    assert batch["teacher_positions"].tolist() == [[2, 4]]
    with pytest.raises(ValueError, match="corpus index 6"):
        collator([_feature(6)])


def test_coverage_check_refuses_group_by_length(tmp_path, corpus_manifest):
    config = _config(tmp_path)
    # TrainerRuntimeConfig refuses this pair on its own; the check refuses it
    # again for a config that skips validation.
    object.__setattr__(config.sft.runtime, "group_by_length", True)
    with pytest.raises(ValueError, match="group_by_length"):
        runner.check_teacher_coverage(config, _store(48), 0)


def test_coverage_check_compares_the_supervision(tmp_path, corpus_manifest, capsys):
    config = _config(tmp_path)
    # A manifest of the first teacher pass has no supervision fields: accepted.
    assert runner.check_teacher_coverage(config, _store(16), 0) == 16
    assert "does not record answer_weighting" in capsys.readouterr().out
    known = dict(answer_weighting="answer_mean", loss_mode="all_answers",
                 support_loss_sizes=[], system_prompt=config.system_prompt)
    assert runner.check_teacher_coverage(config, _store(16, **known), 0) == 16
    with pytest.raises(ValueError, match="answer_weighting"):
        runner.check_teacher_coverage(
            config, _store(16, **{**known, "answer_weighting": "deployment_depths"}), 0,
        )


def test_distilling_collator_passes_a_batch_without_corpus_index():
    batch = DistillingCollator(_PadTokenizer(), _store(3))([_feature(), _feature(length=4, answers=(1,))])
    assert not any(key.startswith("teacher_") for key in batch)
    assert batch["labels"].shape == (2, 6)


class _CharacterTokenizer:
    eos_token = "~"

    def __call__(self, text, **kwargs):
        text = text[:kwargs["max_length"]]
        return {
            "input_ids": [ord(char) for char in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_tokenized_dataset_gets_corpus_index_only_when_asked():
    prompt = "Task\n\n[Query row]\nx: 2\nAnswer:"
    records = [SFTRecord(f"ep-{i}", prompt, " B", TaskType.CLASSIFICATION, answer_weighting="answer_mean")
               for i in range(4)]
    plain = to_tokenized_sft_dataset(records, _CharacterTokenizer(), 10_000)
    assert "corpus_index" not in plain.column_names
    indexed = to_tokenized_sft_dataset(records, _CharacterTokenizer(), 10_000, with_corpus_index=True)
    assert indexed["corpus_index"] == [0, 1, 2, 3]
    assert indexed.features["corpus_index"].dtype == "int32"
    assert indexed.remove_columns("corpus_index")[:] == plain[:]


# The tests below run the runner with fakes for the trainer and the tokenizer.

from pathlib import Path

from tabgym.data.source_episodes import SourceEpisode
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)
from tabgym.post_training.records import RenderedTrainingExample, to_hf_dataset
from tabgym.post_training.teacher_logprobs import TEACHER_MANIFEST, write_shard


class _RunnerTokenizer(_CharacterTokenizer):
    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _Result:
    metrics = {"loss": 0.25}


class _Trainer:
    def __init__(self):
        self.model = object()
        self.trained = False
        self.state = SimpleNamespace(best_model_checkpoint=None, log_history=[])

    def train(self, resume_from_checkpoint=None):
        self.trained = True
        return _Result()

    def save_model(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _Factory:
    instances = []

    def __init__(self, adapter, create_adapter):
        self.kwargs = None
        self.trainer = _Trainer()
        self.__class__.instances.append(self)

    def build_sft(self, **kwargs):
        self.kwargs = kwargs
        return self.trainer


def _corpus(tmp_path, count=3):
    examples = []
    for index in range(count):
        source = SourceEpisode.build(
            split_manifest_id="split", table_id="table", source_family_id="family",
            task_type=TaskType.CLASSIFICATION, support_row_ids=["s"],
            query_row_id=f"q{index}", feature_ids=["x"], episode_seed=index,
            query_target="yes", target_protocol_id="class-v1",
            class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")],
        )
        examples.append(RenderedTrainingExample(source, "prompt-v1", "p" * (index + 1) + "\nAnswer:", " B", None))
    root = tmp_path / "rendered"
    materialize_rendered_examples(
        examples, root, source_episode_manifest_id="episodes-1", rendering_contract_id="prompt-v1",
    )
    return root


def _job(tmp_path, corpus, *, max_steps=3, alpha=0.25, temperature=3.0):
    output = tmp_path / "run"
    teacher = tmp_path / "teacher"
    return TrainingJobConfig(
        stage="direct_sft", base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir=str(corpus), output_dir=str(output), task_types=("classification",),
        sft=SFTStageConfig(
            TrainerRuntimeConfig(
                str(output), report_to=(), max_steps=max_steps, corpus_order=True,
                gradient_accumulation_steps=1,
            ),
            loss_mode="all_answers", answer_weighting="answer_mean", max_length=4096,
            distillation=DistillationConfig(str(teacher), "teacher-job", alpha, temperature),
        ),
    )


def _write_teacher(config, count):
    manifest = load_rendered_manifest(config.train_artifact_dir)
    rows = [
        {"corpus_index": index, "candidate_token_ids": [65, 66],
         "answer_positions": [3], "logprobs": [[-0.1, -2.4]]}
        for index in range(count)
    ]
    root = Path(config.sft.distillation.teacher_logprobs_dir)
    shard = write_shard(root, 0, rows)
    (root / TEACHER_MANIFEST).write_text(json.dumps(TeacherManifest(
        teacher_job_id="teacher-job", teacher_run="run", adapter_sha256="x",
        corpus_manifest_id=manifest.manifest_id, rendering_contract_id=manifest.rendering_contract_id,
        prompt_format=config.prompt_format, max_length=config.sft.max_length,
        transformers_version="5", shards=[shard],
    ).to_dict()))


def _run(config):
    _Factory.instances.clear()
    return runner.run_training_job(
        config, factory_builder=_Factory, tokenizer_loader=lambda _: _RunnerTokenizer(),
        sft_model_loader=lambda config: "base",
    )


@pytest.fixture
def one_process(monkeypatch):
    pytest.importorskip("datasets")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)


def test_runner_gives_the_factory_a_distilling_collator(tmp_path, one_process):
    config = _job(tmp_path, _corpus(tmp_path))
    _write_teacher(config, 3)
    assert _run(config)["status"] == "complete"
    kwargs = _Factory.instances[-1].kwargs
    assert isinstance(kwargs["data_collator"], DistillingCollator)
    assert kwargs["data_collator"].store.coverage() == 3
    assert kwargs["distillation"] == (0.25, 3.0)
    assert kwargs["train_dataset"]["corpus_index"] == [0, 1, 2]
    assert _Factory.instances[-1].trainer.trained


def test_runner_gives_a_distilling_collator_on_the_cached_path(tmp_path, one_process, monkeypatch):
    config = _job(tmp_path, _corpus(tmp_path))
    _write_teacher(config, 3)
    # An earlier leg wrote the cache with a plain collator record.
    manifest = load_rendered_manifest(config.train_artifact_dir)
    examples = list(iter_rendered_examples(config.train_artifact_dir, manifest))
    runner._shared_sft_datasets(config, examples, None, _RunnerTokenizer(), to_hf_dataset)
    assert runner.tokenized_cache_record(config)["train_count"] == 3
    cache = runner._tokenized_cache(config)
    assert json.loads((cache / "collator.json").read_text()) == {"answer_only": True}

    def refuse_train_corpus(directory, manifest=None):
        if str(directory) == config.train_artifact_dir:
            raise AssertionError("a leg with a complete tokenized cache reads no training corpus")
        return []

    monkeypatch.setattr(runner, "load_rendered_examples", refuse_train_corpus)
    assert _run(config)["status"] == "complete"
    kwargs = _Factory.instances[-1].kwargs
    assert isinstance(kwargs["data_collator"], DistillingCollator)
    assert kwargs["distillation"] == (0.25, 3.0)
    assert kwargs["train_dataset"]["corpus_index"] == [0, 1, 2]


def test_runner_refuses_a_resume_past_the_teacher_coverage(tmp_path, one_process):
    config = _job(tmp_path, _corpus(tmp_path), max_steps=3)
    _write_teacher(config, 1)
    checkpoint = Path(config.output_dir) / "checkpoint-2"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2}))
    with pytest.raises(ValueError, match="corpus index 2"):
        _run(config)
    assert not _Factory.instances[-1].trainer.trained
