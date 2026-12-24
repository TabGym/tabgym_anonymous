"""Put the layers of one model on two or more GPUs of one process.

Training uses this through ``TABGYM_TRAIN_SPLIT_MAX_MEMORY`` and the fork
scorer through ``TABGYM_EVAL_SPLIT_MAX_MEMORY``. A split changes only where
each layer runs, so the job and evaluation identities do not change.
"""

from __future__ import annotations

from typing import Any


def parse_max_memory(spec: str) -> dict[int, str]:
    """The ``max_memory`` map of a spec such as ``0:24GiB,1:64GiB``."""

    max_memory = {}
    for item in spec.split(","):
        device, _, limit = item.partition(":")
        max_memory[int(device)] = limit.strip()
    return max_memory


def placement(spec: str) -> dict[str, Any]:
    """The ``from_pretrained`` placement arguments of a split spec.

    ``balanced`` gives each visible GPU an equal share of the layers. A list
    such as ``0:24GiB,1:64GiB`` fills the GPUs in order up to each limit.
    """

    spec = spec.strip()
    if spec == "balanced":
        return {"device_map": "balanced"}
    return {"device_map": "auto", "max_memory": parse_max_memory(spec)}


def set_device_per_layer(model) -> None:
    """Make the GPU of each module of a split model the current CUDA device in its forward pass.

    The fla kernels of Qwen3.5 launch on the current CUDA device, not on the
    device of their inputs. Without this hook, a layer on the second GPU
    starts its kernels on the first GPU. A model on one device gets no hook.
    The names of ``hf_device_map`` are relative to the HF model. A PEFT wrapper
    gives the HF model for the name ``model``, so the names resolve on
    ``get_base_model()``.
    """

    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    devices_by_module = getattr(base, "hf_device_map", None) or {}
    devices = {d for d in devices_by_module.values() if isinstance(d, int)}
    if len(devices) < 2:
        return
    for name, device in devices_by_module.items():
        if not isinstance(device, int):
            continue
        module = base.get_submodule(name) if name else base
        module.register_forward_pre_hook(lambda _m, _a, d=device: torch.cuda.set_device(d))
