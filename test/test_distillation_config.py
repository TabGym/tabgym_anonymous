from dataclasses import asdict, replace

import pytest

from tabgym.core.config import DistillationConfig
from tabgym.post_training.job import TrainingJobConfig

PLAIN_2B = "configs/post_training/qwen35_2b_kmix128_nested_wsds.json"
PLAIN_4B = "configs/post_training/qwen35_4b_kmix128_nested_wsds.json"
# Ids computed before the distillation field existed.
PINNED = {PLAIN_2B: "training-68d0f37749f7203677bd", PLAIN_4B: "training-02433387a355d2386cfd"}


@pytest.mark.parametrize("path", [PLAIN_2B, PLAIN_4B])
def test_plain_config_identity_unchanged_by_distillation_field(path):
    plain = TrainingJobConfig.from_json(path)
    assert plain.sft.distillation is None
    assert plain.job_id == PINNED[path]


def test_distillation_fields_enter_identity():
    base = TrainingJobConfig.from_json(PLAIN_2B)
    block = DistillationConfig("${TABGYM_ARTIFACT_ROOT}/x", "training-abc")
    d = replace(base, sft=replace(base.sft, distillation=block))
    t3 = replace(d, sft=replace(d.sft, distillation=replace(block, temperature=3.0)))
    assert d.job_id != base.job_id
    assert t3.job_id != d.job_id


def test_distillation_dict_builds_nested_dataclass():
    base = TrainingJobConfig.from_json(PLAIN_2B)
    block = DistillationConfig("${TABGYM_ARTIFACT_ROOT}/x", "training-abc", alpha=0.3)
    d = replace(base, sft=replace(base.sft, distillation=block))
    back = TrainingJobConfig.from_dict(asdict(d))
    assert back.sft.distillation == block


def test_distillation_refuses_bad_settings():
    base = TrainingJobConfig.from_json(PLAIN_2B)
    with pytest.raises(ValueError):
        DistillationConfig("a", "b", alpha=1.5).validate()
    with pytest.raises(ValueError):
        DistillationConfig("a", "b", temperature=0).validate()
    with pytest.raises(ValueError):
        DistillationConfig("", "b").validate()
    block = DistillationConfig("a", "b")
    with pytest.raises(ValueError):
        replace(base.sft, loss_mode="query_only", distillation=block).validate()
    with pytest.raises(ValueError):
        replace(base.sft, packing=True, distillation=block).validate()


@pytest.mark.parametrize("change, message", [
    ({"latent_steps": 1}, "latent"),
    ({"answer_weighting": "token_mean"}, "answer_weighting"),
    ({"drop_over_length": True}, "drop_over_length"),
])
def test_distillation_refuses_settings_the_runner_cannot_join(change, message):
    base = TrainingJobConfig.from_json(PLAIN_2B)
    block = DistillationConfig("a", "b")
    assert base.sft.answer_weighting != "token_mean"
    with pytest.raises(ValueError, match=message):
        replace(base.sft, distillation=block, **change).validate()
