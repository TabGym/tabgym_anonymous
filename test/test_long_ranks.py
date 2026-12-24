"""Tests of the step order that gives the long prompts to the ranks with the memory for them."""

import random

import pytest

from tabgym.post_training.length_groups import check_long_ranks, longest_first_order, spread_long


def test_longest_first_keeps_each_step_and_gives_rank_0_the_longest():
    lengths = [5, 9, 7, 7, 1, 3]
    order = longest_first_order(lengths, 2)
    assert order == [1, 0, 2, 3, 5, 4]
    assert [sorted(order[i:i + 2]) for i in range(0, 6, 2)] == [[0, 1], [2, 3], [4, 5]]


def test_check_long_ranks_refuses_two_long_examples_in_one_step():
    check_long_ranks([100, 5, 5, 100], 2, long_ranks=1, long_tokens=50)
    with pytest.raises(ValueError, match="1 steps"):
        check_long_ranks([100, 100, 5, 5], 2, long_ranks=1, long_tokens=50)


def test_spread_long_keeps_blocks_and_separates_long_examples():
    rng = random.Random(0)
    lengths = [rng.choice([10, 10, 10, 10, 10, 10, 10, 90]) for _ in range(4000)]
    lengths[100:104] = [90, 90, 90, 90]
    ends = [1000, 2000, 4000]
    order = spread_long(lengths, 50, 4, ends)
    assert sorted(order) == list(range(4000))
    start = 0
    for end in ends:
        assert sorted(order[start:end]) == list(range(start, end))
        start = end
    moved = [lengths[i] for i in order]
    for step in (2, 4):
        check_long_ranks(moved, step, long_ranks=1, long_tokens=50)
    assert all(sum(v > 50 for v in moved[i:i + 4]) <= 1 for i in range(len(moved) - 3))
    short = [i for i in order if lengths[i] <= 50]
    assert short == sorted(short)
