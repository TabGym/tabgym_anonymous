"""Latent SFT config fields: validation and job identity."""

from dataclasses import replace

import pytest

from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig, WandbConfig
from tabgym.post_training.job import TrainingJobConfig


def _job(stage="reasoning_sft", batch=1, **sft_fields):
    runtime = TrainerRuntimeConfig("out", report_to=(), per_device_train_batch_size=batch, gradient_accumulation_steps=1,
        load_best_model_at_end=False,
    )
    return TrainingJobConfig(
        stage=stage, base_model_name_or_path="base", model_revision="revision-1",
        train_artifact_dir="train", output_dir="out", task_types=("classification",),
        wandb=WandbConfig(mode="disabled"),
        sft=SFTStageConfig(runtime, loss_mode="query_only", **sft_fields),
    )


def test_latent_fields_leave_job_id_at_defaults():
    base = _job()
    assert replace(base, sft=replace(base.sft, latent_steps=0, latent_curriculum_epochs=1)).job_id == base.job_id
    other = replace(base, sft=replace(base.sft, latent_curriculum_epochs=5))
    assert other.job_id == base.job_id


def test_latent_steps_change_job_id():
    assert _job(latent_steps=3).job_id != _job().job_id
    assert _job(latent_steps=3).job_id != _job(latent_steps=3, latent_curriculum_epochs=2).job_id


def test_latent_requires_reasoning_sft():
    with pytest.raises(ValueError):
        _job(stage="direct_sft", latent_steps=3).validate()
    _job(latent_steps=3).validate()


def test_latent_requires_batch_one():
    with pytest.raises(ValueError):
        _job(batch=2, latent_steps=3).validate()


def test_latent_refuses_packing_liger_and_bad_values():
    with pytest.raises(ValueError):
        _job(latent_steps=3, packing=True).validate()
    with pytest.raises(ValueError):
        _job(latent_steps=-1).validate()
    with pytest.raises(ValueError):
        _job(latent_curriculum_epochs=0).validate()
    liger = replace(_job(latent_steps=3))
    liger.sft.runtime.use_liger_kernel = True
    with pytest.raises(ValueError):
        liger.validate()


def test_latent_requires_classification_and_plain():
    job = _job(latent_steps=3)
    with pytest.raises(ValueError):
        replace(job, task_types=("classification", "regression")).validate()


def test_weighted_answers_allowed_for_latent_reasoning_sft():
    _job(latent_steps=3, answer_weighting="answer_mean").validate()
    with pytest.raises(ValueError):
        _job(answer_weighting="answer_mean").validate()


def test_latent_refuses_best_checkpoint_selection():
    job = _job(latent_steps=3)
    job.sft.runtime.load_best_model_at_end = True
    with pytest.raises(ValueError, match="final checkpoint"):
        job.validate()
    plain = _job()
    plain.sft.runtime.load_best_model_at_end = True
    plain.validate()


def test_latent_job_needs_no_reference_pool():
    from tabgym.post_training.runner import require_reference_pool

    latent = _job(latent_steps=3)
    assert not latent.sft.runtime.smoke
    assert not latent.validation_reference_pool
    require_reference_pool(latent)
    with pytest.raises(ValueError, match="validation_reference_pool"):
        require_reference_pool(_job(latent_steps=0))


def test_latent_config_round_trips_through_dict():
    job = _job(latent_steps=3, latent_curriculum_epochs=2, answer_weighting="answer_mean")
    again = TrainingJobConfig.from_dict(job.to_dict())
    assert again.sft.latent_steps == 3
    assert again.sft.latent_curriculum_epochs == 2
    assert again.job_id == job.job_id
