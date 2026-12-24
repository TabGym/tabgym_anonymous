"""The latent curriculum runs one trainer per stage and saves adapters only."""

import json
from pathlib import Path
from types import SimpleNamespace

from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig
from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.targets import TaskType
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.latent_model import LatentWrapper
from tabgym.post_training.latent_runner import (
    completed_stages, run_latent_curriculum, stage_dirs,
)
from tabgym.post_training.materialize import materialize_rendered_examples
from tabgym.post_training.records import RenderedTrainingExample
from tabgym.post_training.runner import run_training_job
from tabgym.post_training.trl_trainers import latent_save_trainer_class

RATIONALE = " First point. Second point. Third point.\nAnswer: B"


def _example(index=0):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="table", source_family_id="family",
        task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id=f"q{index}",
        feature_ids=["x"], episode_seed=index, query_target="yes",
        target_protocol_id="class-v1", class_choices=["no", "yes"],
        label_to_symbol=[("no", "A"), ("yes", "B")],
    )
    return RenderedTrainingExample(source, "prompt-v1", "prompt\nReasoning:", " B", RATIONALE)


class _Peft:
    """A PEFT stand-in that writes only an adapter, as PeftModel does."""

    active_adapter = "default"

    def __init__(self):
        self.loaded = []

    def save_pretrained(self, path, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_config.json").write_text("{}")

    def load_adapter(self, path, adapter_name, is_trainable=False):
        self.loaded.append((str(path), adapter_name, is_trainable))


class _Tokenizer:
    pad_token_id = 0
    eos_token = "~"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _Trainer:
    def __init__(self, model):
        self.model = model
        self.resume = "unset"
        self.state = SimpleNamespace(best_model_checkpoint=None, log_history=[{"loss": 0.5, "step": 1}])

    def train(self, resume_from_checkpoint=None):
        self.resume = resume_from_checkpoint
        return SimpleNamespace(metrics={"train_loss": 0.25})

    def save_model(self, path):
        # A wrapper that is no PeftModel makes the HF Trainer dump full weights.
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.safetensors").write_text("full weights")

    def evaluate(self):
        return {"eval_loss": 0.2}


class _Factory:
    instances = []

    def __init__(self, adapter=None, create_adapter=True):
        self.create_adapter = create_adapter
        self.seen_latent_steps = []
        self.seen_max_steps = []
        self.seen_output_dirs = []
        self.models = []
        self.datasets = []
        self.trainers = []
        self.__class__.instances.append(self)

    def build_sft(self, *, model, config, train_dataset, **kwargs):
        self.seen_latent_steps.append(model.latent_steps)
        self.seen_max_steps.append(config.runtime.max_steps)
        self.seen_output_dirs.append(config.runtime.output_dir)
        self.models.append(model)
        self.datasets.append(train_dataset)
        self.trainers.append(_Trainer(model))
        return self.trainers[-1]


def _config(output, latent_steps=2, epochs=2, parent=None, train_dir="unused", eval_dir=None):
    return TrainingJobConfig(
        stage="reasoning_sft", base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir=str(train_dir), eval_artifact_dir=None if eval_dir is None else str(eval_dir),
        output_dir=str(output), task_types=("classification",),
        parent_adapter_path=None if parent is None else str(parent),
        parent_checkpoint_id=None if parent is None else "sft-parent-1",
        sft=SFTStageConfig(
            TrainerRuntimeConfig(
                str(output), report_to=(), gradient_accumulation_steps=1,
                metric_for_best_model="eval_classification_roc_auc",
                load_best_model_at_end=False,
            ),
            latent_steps=latent_steps, latent_curriculum_epochs=epochs,
        ),
    )


def _curriculum(config, factory, model):
    return run_latent_curriculum(
        config, factory=factory, model=model, tokenizer=_Tokenizer(),
        train_examples=[_example(i) for i in range(3)], monitoring=[],
        callbacks_builder=lambda runtime, stage_dir: [], dataset_builder=list,
    )


def _wrapper(peft=None):
    return LatentWrapper(peft or _Peft(), latent_steps=0, answer_marker_ids=[1])


def test_stage_dirs_and_completed_stages(tmp_path):
    assert stage_dirs(tmp_path, 2) == [tmp_path / f"stage-{s}" for s in range(3)]
    assert completed_stages(tmp_path, 2) == 0
    (tmp_path / "stage-1" / "final").mkdir(parents=True)
    (tmp_path / "stage-1" / "final" / "adapter_config.json").write_text("{}")
    # Only leading stages count: stage 0 has no adapter.
    assert completed_stages(tmp_path, 2) == 0


def test_curriculum_runs_every_stage_and_sets_latent_steps(tmp_path):
    factory = _Factory()
    trainer, result, stages = _curriculum(_config(tmp_path), factory, _wrapper())
    assert [s["latent_steps"] for s in stages] == [0, 1, 2]
    assert [s["stage"] for s in stages] == [0, 1, 2]
    assert factory.seen_latent_steps == [0, 1, 2]
    # ceil(3 examples * 2 epochs / (batch 1 * accumulation 1)).
    assert factory.seen_max_steps == [6, 6, 6]
    assert [s["steps"] for s in stages] == [6, 6, 6]
    assert factory.seen_output_dirs == [str(tmp_path / f"stage-{s}") for s in range(3)]
    assert stages[0]["train_metrics"] == {"train_loss": 0.25}
    assert trainer is factory.trainers[-1]
    assert result.metrics == {"train_loss": 0.25}
    for stage, dataset in enumerate(factory.datasets):
        assert {(record.latent_steps, record.latent) for record in dataset} == {(stage, True)}
    assert factory.datasets[2][0].completion == " Third point.\nAnswer: B"
    for s in range(3):
        final = tmp_path / f"stage-{s}" / "final"
        assert (final / "adapter_config.json").exists()
        assert not (final / "model.safetensors").exists()


def test_curriculum_resumes_after_completed_stages(tmp_path):
    for s in (0, 1):
        (tmp_path / f"stage-{s}" / "final").mkdir(parents=True)
        (tmp_path / f"stage-{s}" / "final" / "adapter_config.json").write_text("{}")
    peft = _Peft()
    factory = _Factory()
    _, _, stages = _curriculum(_config(tmp_path), factory, _wrapper(peft))
    assert [s["stage"] for s in stages] == [2]
    assert factory.seen_latent_steps == [2]
    # The new stage starts from the last finished stage, not from the parent.
    assert peft.loaded == [(str(tmp_path / "stage-1" / "final"), "default", True)]


def test_curriculum_resumes_a_stage_from_its_last_checkpoint(tmp_path):
    checkpoint = tmp_path / "stage-0" / "checkpoint-4"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}")
    factory = _Factory()
    _curriculum(_config(tmp_path, latent_steps=1), factory, _wrapper())
    assert factory.trainers[0].resume == str(checkpoint)
    assert factory.trainers[1].resume is None


def test_latent_trainer_saves_the_wrapped_adapter_only(tmp_path):
    class _Base:
        def __init__(self, model, args, processing_class):
            self.model, self.args, self.processing_class = model, args, processing_class
            self.loaded = None

        def _save(self, output_dir=None, state_dict=None):
            raise AssertionError("the base _save writes a full state dict")

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            self.loaded = (resume_from_checkpoint, model)

    peft = _Peft()
    trainer = latent_save_trainer_class(_Base)(
        _wrapper(peft), SimpleNamespace(output_dir=str(tmp_path), save_safetensors=True), _Tokenizer(),
    )
    trainer._save(str(tmp_path / "checkpoint-1"), state_dict={"model.weight": 1})
    saved = tmp_path / "checkpoint-1"
    assert (saved / "adapter_config.json").exists()
    assert not (saved / "model.safetensors").exists()
    assert (saved / "training_args.bin").exists()
    trainer._load_from_checkpoint(str(saved))
    assert trainer.loaded == (str(saved), peft)


def _artifact(tmp_path):
    root = tmp_path / "rendered"
    materialize_rendered_examples(
        [_example(i) for i in range(3)], root, source_episode_manifest_id="episodes-1",
        rendering_contract_id="prompt-v1",
    )
    return root


def _parent(tmp_path):
    parent_dir = tmp_path / "parent" / "final"
    parent_dir.mkdir(parents=True)
    (parent_dir.parent / "stage_meta.json").write_text(json.dumps({
        "status": "complete", "job_id": "sft-parent-1", "stage": "direct_sft",
        "final_model_path": str(parent_dir),
    }))
    return parent_dir


def test_stage_meta_records_latent_steps(tmp_path):
    _Factory.instances.clear()
    artifact = _artifact(tmp_path)
    output = tmp_path / "run"
    config = _config(output, parent=_parent(tmp_path), train_dir=artifact, eval_dir=artifact)
    peft = _Peft()
    seen = []

    def evaluator(model, tokenizer, examples, formatter=None, **kwargs):
        seen.append(model.latent_steps)
        return {"evaluation/classification_roc_auc": 0.5}, []

    meta = run_training_job(
        config, factory_builder=_Factory, tokenizer_loader=lambda _: _Tokenizer(),
        parent_loader=lambda _: peft, dataset_builder=list, task_evaluator=evaluator,
        tracking_initializer=lambda *args: None,
    )
    factory = _Factory.instances[-1]
    assert factory.create_adapter is False
    assert all(isinstance(model, LatentWrapper) for model in factory.models)
    assert all(model.model is peft for model in factory.models)
    assert factory.models[0].answer_marker_ids == [ord(c) for c in " Answer:"]
    assert meta["status"] == "complete"
    assert meta["latent_steps"] == 2
    assert [s["latent_steps"] for s in meta["latent_stages"]] == [0, 1, 2]
    assert meta["final_model_path"] == str(output / "final")
    assert (output / "final" / "adapter_config.json").exists()
    assert not (output / "final" / "model.safetensors").exists()
    # Step 0 scores the parent with no latent step; the final score uses all.
    assert seen[0] == 0 and seen[-1] == 2


def test_stage_meta_keeps_the_records_of_stages_from_an_earlier_run(tmp_path):
    _Factory.instances.clear()
    artifact = _artifact(tmp_path)
    output = tmp_path / "run"
    config = _config(output, parent=_parent(tmp_path), train_dir=artifact)
    kwargs = dict(
        factory_builder=_Factory, tokenizer_loader=lambda _: _Tokenizer(),
        parent_loader=lambda _: _Peft(), dataset_builder=list,
        tracking_initializer=lambda *args: None,
    )
    run_training_job(config, **kwargs)
    # Make the run look interrupted after stage 1.
    meta_path = output / "stage_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["status"] = "failed"
    meta_path.write_text(json.dumps(meta))
    (output / "stage-2" / "final" / "adapter_config.json").unlink()
    (output / "stage-2" / "stage_record.json").unlink()
    resumed = run_training_job(config, **kwargs)
    assert _Factory.instances[-1].seen_latent_steps == [2]
    assert [s["stage"] for s in resumed["latent_stages"]] == [0, 1, 2]


def test_factory_builds_the_adapter_saving_trainer_for_a_latent_stage(monkeypatch, tmp_path):
    from tabgym.post_training import trl_trainers

    class _SFTConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _SFTTrainer:
        def __init__(self, model, args, processing_class=None, **kwargs):
            self.model, self.args, self.processing_class = model, args, processing_class

    monkeypatch.setattr(trl_trainers, "_trl_classes", lambda: (_SFTConfig, _SFTTrainer, None, None))
    factory = trl_trainers.TRLTrainerFactory(create_adapter=False)
    peft = _Peft()

    def build(latent_steps):
        config = _config(tmp_path, latent_steps=latent_steps).sft
        return factory.build_sft(
            model=_wrapper(peft), processing_class=None, train_dataset=[],
            eval_dataset=None, config=config,
        )

    assert type(build(2)).__name__ == "LatentSaveTrainer"
    assert type(build(0)).__name__ != "LatentSaveTrainer"
    # The wrapper's forward names no labels, so the args must name them.
    assert build(2).args.label_names == ["labels"]
    assert not hasattr(build(0).args, "label_names")
    trainer = build(2)
    # torch.save pickles the args; a class local to the test cannot be pickled.
    trainer.args = SimpleNamespace(output_dir=str(tmp_path), save_safetensors=True)
    trainer._save(str(tmp_path / "checkpoint-1"))
    assert (tmp_path / "checkpoint-1" / "adapter_config.json").exists()
    assert not (tmp_path / "checkpoint-1" / "model.safetensors").exists()


def test_a_stage_record_exists_before_the_stage_adapter(tmp_path):
    # A crash after the adapter save must not leave a stage without a record.
    class _CheckPeft(_Peft):
        def save_pretrained(self, path, **kwargs):
            stage_dir = Path(path).parent
            if stage_dir.name.startswith("stage-"):
                assert (stage_dir / "stage_record.json").exists()
            super().save_pretrained(path, **kwargs)

    _curriculum(_config(tmp_path, latent_steps=1), _Factory(), _wrapper(_CheckPeft()))
    assert (tmp_path / "stage-1" / "stage_record.json").exists()


def test_an_sft_continuation_loads_the_base_in_the_sft_dtype(monkeypatch, tmp_path):
    import peft
    import torch
    import transformers

    from tabgym.post_training.runner import load_trainable_parent_adapter

    seen = {}

    class _Base:
        config = SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, name, **kwargs):
            seen.update(kwargs)
            return cls()

    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _Base)
    monkeypatch.setattr(
        peft.PeftModel, "from_pretrained",
        classmethod(lambda cls, model, path, is_trainable=False: ("peft", model, is_trainable)),
    )
    config = _config(tmp_path, parent=_parent(tmp_path))
    config.sft.runtime.bf16 = True
    config.sft.runtime.attn_implementation = "flash_attention_2"
    assert load_trainable_parent_adapter(config)[2] is True
    assert seen["dtype"] is torch.bfloat16
    assert seen["attn_implementation"] == "flash_attention_2"


def test_latent_parent_goes_to_the_gpu_before_the_step_zero_evaluation(monkeypatch):
    import torch

    from tabgym.post_training.runner import _to_training_device

    class _Model:
        device = "cpu"

        def to(self, device):
            self.device = str(device)
            return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _to_training_device(_Model()).device == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _to_training_device(_Model()).device == "cpu"


def test_latent_curriculum_refuses_more_than_one_process(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        _curriculum(_config(tmp_path), _Factory(), _wrapper())
