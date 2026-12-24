"""Trainer settings whose *unset* defaults silently OOM long-sequence runs.

Two HuggingFace/TRL defaults are actively wrong for this project and neither
announces itself:

1. per_device_eval_batch_size defaults to 8. Our sequences run to 16k tokens, so
   with eval_on_start the very first forward pass of a run is 8x16k -- larger
   than any training step. A 40GB A100 run died here before step one.

2. A model passed to SFTTrainer by *name* is loaded by TRL with torch's fp32
   default; args.bf16 only enables autocast and does not change loaded weights.
   This matters beyond weight size: SDPA's flash and memory-efficient backends
   require fp16/bf16, so fp32 silently falls back to the math backend, which
   materializes the full [batch, heads, seq, seq] attention matrix.

Both are defaults, so a regression restores them by deletion rather than by an
obviously wrong value. These tests pin them.
"""

import dataclasses

import pytest

from tabgym.core.config import TrainerRuntimeConfig
from tabgym.post_training.trl_trainers import _model_init_kwargs


def _runtime(**overrides) -> TrainerRuntimeConfig:
    return TrainerRuntimeConfig(output_dir="/tmp/unused", **overrides)


def test_eval_batch_size_does_not_inherit_the_huggingface_default():
    assert _runtime().per_device_eval_batch_size == 1


def test_named_model_is_loaded_in_a_dtype_sdpa_can_accelerate():
    kwargs = _model_init_kwargs("Qwen/Qwen2.5-1.5B-Instruct", _runtime())
    assert kwargs["model_init_kwargs"]["dtype"] in {"bfloat16", "float16"}, (
        "fp32 forces SDPA onto its math backend and materializes the full "
        "attention matrix"
    )
    assert kwargs["model_init_kwargs"]["attn_implementation"]


def test_preloaded_model_object_is_left_alone():
    # TRL only calls from_pretrained for a model given by name; passing
    # model_init_kwargs alongside an instantiated model is an error.
    assert _model_init_kwargs(object(), _runtime()) == {}


@pytest.mark.parametrize(
    "field", ["per_device_eval_batch_size", "model_dtype", "attn_implementation"]
)
def test_memory_critical_fields_are_part_of_the_recorded_recipe(field):
    # These change numerics and memory, so they must be serialized into the
    # config -- and therefore into the content-addressed job_id -- rather than
    # being applied as an invisible side effect.
    assert field in {f.name for f in dataclasses.fields(TrainerRuntimeConfig)}


def test_both_trainers_pass_the_eval_batch_size():
    import inspect

    from tabgym.post_training import trl_trainers

    source = inspect.getsource(trl_trainers)
    # Both trainers read it through _trainer_args.
    assert source.count('"per_device_eval_batch_size": runtime.per_device_eval_batch_size') == 1
    assert "**_trainer_args(" in inspect.getsource(trl_trainers.TRLTrainerFactory.build_sft)
    assert "**_trainer_args(" in inspect.getsource(trl_trainers.TRLTrainerFactory.build_grpo)
