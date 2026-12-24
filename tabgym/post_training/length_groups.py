"""Length-grouped epoch order for SFT with a large global batch."""

from __future__ import annotations

import random
from collections.abc import Sequence


def length_grouped_order(lengths: Sequence[int], group_size: int, seed: int) -> list[int]:
    """Return example indices so that each group holds neighbouring lengths.

    The function sorts the indices by length (ties by index) and cuts them into
    consecutive groups of `group_size`. It shuffles the groups with `seed`.
    Each group keeps its sorted order.
    """
    if group_size <= 0 or len(lengths) % group_size != 0:
        raise ValueError(
            f"group_size {group_size} must divide the number of examples {len(lengths)}"
        )
    ranked = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    groups = [ranked[g:g + group_size] for g in range(0, len(ranked), group_size)]
    random.Random(seed).shuffle(groups)
    return [index for group in groups for index in group]


def milestone_block_ends(
    n_examples: int, group_size: int, milestones: Sequence[int], start_step: int = 0
) -> list[int]:
    """Return the exclusive end of each block of examples between two checkpoints of a run.

    A step reads `group_size` consecutive examples, so a milestone at step s is a border
    at example `s * group_size`. `start_step` is also a border: a run that continues from
    that step has read the examples before it in another order. The last block ends at
    `n_examples`. A milestone at or after the end of the corpus gives no border.
    """
    borders = {step * group_size for step in (start_step, *milestones)}
    return sorted(border for border in borders if 0 < border < n_examples) + [n_examples]


def length_grouped_blocks(
    lengths: Sequence[int], group_size: int, seed: int, block_ends: Sequence[int]
) -> list[int]:
    """Return the length-grouped order of each block, with the blocks in their first order.

    `block_ends` are the exclusive ends of the blocks. Each block keeps its examples, so
    a checkpoint at a block end has read the same examples as in the first order. Inside
    a block, each group of `group_size` holds neighbouring lengths, and the groups are in
    a random order (`length_grouped_order`, with one seed for each block).
    """
    order: list[int] = []
    start = 0
    for block, end in enumerate(block_ends):
        if end <= start:
            raise ValueError("block_ends must be strictly increasing")
        inside = length_grouped_order(lengths[start:end], group_size, seed * 1_000_003 + block)
        order.extend(start + index for index in inside)
        start = end
    if start != len(lengths):
        raise ValueError("the last block end must be the number of examples")
    return order


def check_epoch(
    n_examples: int, global_batch_size: int, max_steps: int, num_train_epochs: float
) -> None:
    """Refuse a run that has a partial batch or reads an example twice."""
    if global_batch_size <= 0 or n_examples % global_batch_size != 0:
        raise ValueError(
            f"global_batch_size {global_batch_size} must divide the number of examples {n_examples}"
        )
    if max_steps > 0 and max_steps * global_batch_size > n_examples * num_train_epochs:
        raise ValueError(
            f"{max_steps} steps of {global_batch_size} examples need more than "
            f"{num_train_epochs} epoch(s) of {n_examples} examples"
        )


def longest_first_order(lengths: Sequence[int], group_size: int) -> list[int]:
    """Return the indices with each step group sorted from the longest example to the shortest.

    A step of a run with `group_size` ranks reads `group_size` consecutive examples, and rank
    r reads the example at position r of the group. This order gives the longest example of
    each step to rank 0. The examples of each step do not change, so the gradient of each
    step does not change.
    """
    if group_size <= 0 or len(lengths) % group_size != 0:
        raise ValueError(
            f"group_size {group_size} must divide the number of examples {len(lengths)}"
        )
    order: list[int] = []
    for start in range(0, len(lengths), group_size):
        group = range(start, start + group_size)
        order.extend(sorted(group, key=lambda i: (-lengths[i], i)))
    return order


def check_long_ranks(lengths: Sequence[int], group_size: int, long_ranks: int, long_tokens: int) -> None:
    """Refuse an order in which a step has more long examples than ranks that can hold them."""
    bad = [
        start // group_size
        for start in range(0, len(lengths), group_size)
        if sum(lengths[i] > long_tokens for i in range(start, start + group_size)) > long_ranks
    ]
    if bad:
        raise ValueError(
            f"{len(bad)} steps hold more than {long_ranks} examples above {long_tokens} tokens "
            f"(first steps: {bad[:5]}); use a corpus order with a gap between long examples"
        )


def spread_long(lengths: Sequence[int], long_tokens: int, gap: int, block_ends: Sequence[int]) -> list[int]:
    """Return an order in which each window of `gap` consecutive examples has at most one long example.

    The order changes inside each block only (`block_ends` are the exclusive ends of the
    blocks, for example the rung ends of a nested corpus), so each block keeps its examples.
    The long examples of a block move to evenly spaced slots of the block, in their first
    order. The other examples keep their relative order.
    """
    order: list[int] = []
    start = 0
    for end in block_ends:
        block = list(range(start, end))
        long = [i for i in block if lengths[i] > long_tokens]
        short = [i for i in block if lengths[i] <= long_tokens]
        if len(long) * gap > len(block):
            raise ValueError(f"block {start}:{end} has {len(long)} long examples: too many for a gap of {gap}")
        stride = len(block) / len(long) if long else 0.0
        slots = {int(j * stride): example for j, example in enumerate(long)}
        rest = iter(short)
        order.extend(slots[p] if p in slots else next(rest) for p in range(len(block)))
        start = end
    if start != len(lengths):
        raise ValueError("the last block end must be the number of examples")
    return order
