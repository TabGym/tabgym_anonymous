"""Process helpers for multi-GPU training under torchrun."""

from __future__ import annotations

import os
from typing import Any

import torch.distributed as dist


def world_size() -> int:
    """Return the number of processes from WORLD_SIZE (1 if unset)."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def rank() -> int:
    """Return the process rank from RANK (0 if unset)."""
    return int(os.environ.get("RANK", "0"))


def is_main_process() -> bool:
    return rank() == 0


def _initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def barrier() -> None:
    """Wait for all ranks. Do nothing without a process group."""
    if _initialized():
        dist.barrier()


def broadcast_object(value: Any) -> Any:
    """Return the value of rank 0 on every rank."""
    if not _initialized() or dist.get_world_size() == 1:
        return value
    holder = [value if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(holder, src=0)
    return holder[0]


def max_across_ranks(value: int) -> int:
    """Return the largest value over all ranks. Return the value without a process group."""
    if world_size() <= 1 or not _initialized():
        return value
    import torch

    backend = dist.get_backend()
    device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
    holder = torch.tensor([value], dtype=torch.long, device=device)
    dist.all_reduce(holder, op=dist.ReduceOp.MAX)
    return int(holder.item())


def holds_fsdp(model) -> bool:
    """Return True if the model holds an FSDP module."""
    from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel as FSDP

    return any(isinstance(m, (FSDP, FSDPModule)) for m in model.modules())


def resolve_gradient_accumulation(global_batch_size: int, world: int) -> int:
    """Return the accumulation steps that keep the global batch size at this world size."""
    if world < 1 or global_batch_size % world != 0:
        raise ValueError(
            f"world size {world} does not divide global batch size {global_batch_size}"
        )
    return global_batch_size // world


