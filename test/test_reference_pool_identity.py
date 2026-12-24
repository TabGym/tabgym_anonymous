"""The reference pool is a monitor unless the checkpoint is selected on it.

Every reportable SFT run rates its checkpoints against the frozen baseline
pool, so runs launched before the pool existed can gain the Elo curve without
becoming a different job. Only when ``metric_for_best_model`` reads the rating
does the pool decide what is exported, and then it is part of the identity.
"""

from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig
from tabgym.post_training.job import TrainingJobConfig
from tabgym.benchmark import reference_pool
from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT


def _job(tmp_path, *, pool=None, metric="eval_classification_roc_auc"):
    runtime = TrainerRuntimeConfig(
        output_dir=str(tmp_path), max_steps=100, metric_for_best_model=metric,
    )
    return TrainingJobConfig(
        stage="direct_sft",
        base_model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="abc123",
        train_artifact_dir="train",
        eval_artifact_dir="eval",
        validation_reference_pool=pool,
        output_dir=str(tmp_path),
        sft=SFTStageConfig(runtime=runtime),
    )


def test_a_monitoring_pool_keeps_the_job_identity(tmp_path):
    plain = _job(tmp_path)
    monitored = _job(tmp_path, pool="pools/validation/pool.json")
    assert not monitored.selects_on_rating
    assert monitored.job_id == plain.job_id


def test_a_selecting_pool_enters_the_job_identity(tmp_path):
    one = _job(tmp_path, pool="pools/a/pool.json", metric="eval_rating_elo")
    other = _job(tmp_path, pool="pools/b/pool.json", metric="eval_rating_elo")
    assert one.selects_on_rating
    assert one.job_id != other.job_id
    assert one.job_id != _job(tmp_path).job_id


def test_a_run_started_without_a_pool_resumes_once_one_monitors_it():
    """The stage_meta written before the pool existed lacks reference_pool_id."""

    from tabgym.post_training.runner import _identity_matches

    existing = {"job_id": "training-x", "train_manifest_id": "t", "eval_manifest_id": "e", "status": "running"}
    monitored = {"job_id": "training-x", "train_manifest_id": "t", "eval_manifest_id": "e"}
    assert _identity_matches(existing, monitored)
    selecting = {**monitored, "reference_pool_id": "reference-pool-1"}
    assert not _identity_matches(existing, selecting)


def test_the_train_command_refuses_a_reportable_sft_job_without_a_pool(tmp_path, monkeypatch):
    import pytest
    from tabgym.post_training import runner
    from tabgym.post_training.runner import require_reference_pool

    checked = []
    monkeypatch.setattr(runner, "load_reference_pool", lambda path: path)
    monkeypatch.setattr(runner, "require_current_baselines", checked.append)
    with pytest.raises(ValueError, match="validation_reference_pool"):
        require_reference_pool(_job(tmp_path))
    require_reference_pool(_job(tmp_path, pool="pools/validation/pool.json"))
    assert checked == ["pools/validation/pool.json"]
    smoke = _job(tmp_path)
    smoke.sft.runtime.smoke = True
    require_reference_pool(smoke)


def test_base_llm_prediction_identity_includes_chat_format():
    plain = reference_pool.base_llm_evaluation_id(
        base_model="m", revision="r", eval_manifest_id="e", task_types=["classification"],
        prompt_format="plain", system_prompt=DEFAULT_SYSTEM_PROMPT,
    )
    chat = reference_pool.base_llm_evaluation_id(
        base_model="m", revision="r", eval_manifest_id="e", task_types=["classification"],
        prompt_format="chat", system_prompt=DEFAULT_SYSTEM_PROMPT,
    )
    assert plain != chat
    # Plain keeps the id every existing base-LLM artifact was written under.
    from tabgym.core.ids import stable_id
    assert plain == stable_id("base-llm-predictions", {
        "base_model": "m", "revision": "r", "eval_manifest_id": "e",
        "task_types": ["classification"], "scoring_version": reference_pool.SCORING_VERSION,
    })


def test_only_the_listed_pre_e5_jobs_skip_the_baseline_contract_check(tmp_path, monkeypatch):
    from tabgym.post_training import runner

    checked = []
    monkeypatch.setattr(runner, "load_reference_pool", lambda path: path)
    monkeypatch.setattr(runner, "require_current_baselines", checked.append)
    job = _job(tmp_path, pool="pools/old/pool.json", metric="eval_rating_elo")
    monkeypatch.setattr(runner, "PRE_E5_POOL_JOBS", frozenset({job.job_id}))
    runner.require_reference_pool(job)
    assert checked == []
    runner.require_reference_pool(_job(tmp_path, pool="pools/other/pool.json", metric="eval_rating_elo"))
    assert checked == ["pools/other/pool.json"]
