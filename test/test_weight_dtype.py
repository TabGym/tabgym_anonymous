from pathlib import Path

import torch

from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.runner import _weight_dtype


def _runtime(path):
    return TrainingJobConfig.from_json(Path(path)).sft.runtime


def test_bf16_runs_keep_bfloat16_weights():
    assert _weight_dtype(_runtime("configs/post_training/olmo3_7b_instruct_kmix128_nested_wsds.json")) is torch.bfloat16


def test_gemma_wsds_loads_float32_weights_under_autocast():
    runtime = _runtime("configs/post_training/gemma4_12b_it_kmix128_nested_wsds.json")
    assert runtime.bf16 and _weight_dtype(runtime) is torch.float32


def test_bf16_off_loads_float32():
    assert _weight_dtype(None) is torch.float32
