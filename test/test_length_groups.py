import pytest

from tabgym.post_training.length_groups import check_epoch, length_grouped_order


def test_order_is_a_permutation_of_whole_groups():
    order = length_grouped_order([5, 1, 9, 3, 7, 2, 8, 4], group_size=4, seed=0)
    assert sorted(order) == list(range(8))


def test_each_group_holds_neighbouring_lengths():
    lengths = [5, 1, 9, 3, 7, 2, 8, 4]
    order = length_grouped_order(lengths, 4, seed=0)
    groups = [sorted(lengths[i] for i in order[g:g + 4]) for g in (0, 4)]
    assert sorted(groups) == [[1, 2, 3, 4], [5, 7, 8, 9]]


def test_group_order_depends_on_seed_and_is_deterministic():
    lengths = list(range(400))
    assert length_grouped_order(lengths, 4, 1) == length_grouped_order(lengths, 4, 1)
    assert length_grouped_order(lengths, 4, 1) != length_grouped_order(lengths, 4, 2)


def test_refuses_a_partial_group_or_more_than_one_epoch():
    with pytest.raises(ValueError, match="divide"):
        length_grouped_order([1, 2, 3], 2, 0)
    with pytest.raises(ValueError, match="divide"):
        check_epoch(256_001, 4, 64_000, 1.0)
    with pytest.raises(ValueError, match="epoch"):
        check_epoch(256_000, 4, 64_001, 1.0)
    check_epoch(256_000, 4, 64_000, 1.0)


def test_milestone_block_ends_are_the_checkpoint_borders():
    from tabgym.post_training.length_groups import milestone_block_ends

    assert milestone_block_ends(64, 4, (2, 4, 8, 16)) == [8, 16, 32, 64]
    # A continuation from step 4 has read the first 16 examples in another order.
    assert milestone_block_ends(64, 4, (8, 16), start_step=4) == [16, 32, 64]
    # A milestone after the end of the corpus gives no border.
    assert milestone_block_ends(24, 4, (2, 16)) == [8, 24]


def test_blocks_keep_their_examples_and_group_lengths_inside():
    import random

    from tabgym.post_training.length_groups import length_grouped_blocks

    lengths = [random.Random(3).randrange(1, 10_000) for _ in range(64)]
    ends = [8, 16, 32, 64]
    order = length_grouped_blocks(lengths, 4, 7, ends)
    start = 0
    for end in ends:
        block = order[start:end]
        assert sorted(block) == list(range(start, end))
        groups = sorted(sorted(lengths[i] for i in block[g:g + 4]) for g in range(0, len(block), 4))
        flat = [length for group in groups for length in group]
        assert flat == sorted(lengths[start:end])
        start = end
    assert order == length_grouped_blocks(lengths, 4, 7, ends)
    assert order != length_grouped_blocks(lengths, 4, 8, ends)


def test_blocks_refuse_a_block_that_the_group_size_does_not_divide():
    from tabgym.post_training.length_groups import length_grouped_blocks

    with pytest.raises(ValueError, match="divide"):
        length_grouped_blocks(list(range(8)), 4, 0, [6, 8])
    with pytest.raises(ValueError, match="last block end"):
        length_grouped_blocks(list(range(8)), 4, 0, [4])
