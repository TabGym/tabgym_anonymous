import tyro
from tabgym.core.config import (
    ExperimentConfig,
    PolicyInitConfig,
    PromptConfig,
    TrainerRuntimeConfig,
    assert_source_family_disjoint,
    assert_table_id_disjoint,
)
import pytest


def test_defaults():
    cfg = ExperimentConfig(prompt=PromptConfig(), policy=PolicyInitConfig())
    assert cfg.prompt.template == "natural"
    assert cfg.prompt.k == 32
    assert cfg.policy.variant == "base"
    assert cfg.seed == 0


def test_tyro_roundtrip_overrides():
    # tyro builds ExperimentConfig from CLI-style args; dotted overrides reach sub-configs.
    cfg = tyro.cli(
        ExperimentConfig,
        args=["--prompt.k", "16", "--prompt.template", "compact", "--policy.model-name", "sshleifer/tiny-gpt2"],
    )
    assert cfg.prompt.k == 16
    assert cfg.prompt.template == "compact"
    assert cfg.policy.model_name == "sshleifer/tiny-gpt2"


def test_table_id_disjointness_passes_when_disjoint():
    assert assert_table_id_disjoint({"A", "B"}, {"C", "D"}) is None


def test_table_id_disjointness_raises_on_overlap():
    with pytest.raises(ValueError, match="B"):
        assert_table_id_disjoint({"A", "B"}, {"B", "C"})


def test_source_family_disjointness_catches_a_reupload_ids_would_miss():
    """The reason the id check is never sufficient on its own.

    Two ids, one dataset: an id comparison sees no overlap, while the families
    make the shared origin explicit.
    """

    assert assert_table_id_disjoint({"adult_v1"}, {"adult_v2"}) is None
    with pytest.raises(ValueError, match="source-family overlap"):
        assert_source_family_disjoint({"adult"}, {"adult"})


def test_experiment_config_is_marked_legacy_not_the_production_path():
    """Its defaults name a model we do not train and a suite we do not report.

    A contributor reading it as the production recipe would take Qwen3-8B and
    llm_benchmark as current, when production runs are TrainingJobConfig over
    frozen artifacts driven by configs/benchmark/*.json.
    """

    assert ExperimentConfig.__doc__ is not None
    assert "LEGACY" in ExperimentConfig.__doc__
    assert "TrainingJobConfig" in ExperimentConfig.__doc__


def test_the_legacy_config_takes_no_part_in_artifact_identity():
    import inspect

    from tabgym.post_training import job

    assert "ExperimentConfig" not in inspect.getsource(job)


@pytest.mark.parametrize(
    ("max_steps", "interval"),
    [(16000, 800), (500, 25), (21, 2), (5, 1)],
)
def test_runtime_evaluates_and_saves_every_five_percent(max_steps, interval):
    runtime = TrainerRuntimeConfig(
        max_steps=max_steps,
        eval_steps=999,
        save_steps=777,
    )
    assert runtime.evaluation_ratio == 0.05
    assert runtime.eval_steps == interval
    assert runtime.save_steps == interval
    runtime.validate()
