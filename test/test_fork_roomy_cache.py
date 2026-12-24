"""The key and value buffers with room of the fork scorer (tabgym/benchmark/fork_scoring.py)."""

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers.cache_utils import DynamicCache, DynamicLayer  # noqa: E402

from tabgym.benchmark.fork_scoring import fork_cache, make_roomy  # noqa: E402


def _cache(tokens: int) -> DynamicCache:
    cache = DynamicCache()
    cache.layers = [DynamicLayer()]
    cache.layers[0].update(torch.randn(1, 2, tokens, 4), torch.randn(1, 2, tokens, 4))
    return cache


def test_fork_of_one_row_writes_after_the_prefix_and_copies_nothing():
    cache = _cache(5)
    prefix = cache.layers[0].keys.clone()
    make_roomy(cache, 8)
    room = cache.layers[0]._tabgym_room[0]
    for _ in range(2):  # a later fork writes over the tokens of an earlier one
        new = torch.randn(1, 2, 2, 4)
        keys, _ = fork_cache(cache, 1).layers[0].update(new, new)
        assert keys.shape[-2] == 7 and keys.untyped_storage().data_ptr() == room.untyped_storage().data_ptr()
        assert torch.equal(keys[..., :5, :], prefix) and torch.equal(keys[..., 5:, :], new)
    assert cache.layers[0].keys.shape[-2] == 5 and torch.equal(cache.layers[0].keys, prefix)


def test_fork_of_many_rows_and_a_full_buffer_concatenate():
    cache = _cache(5)
    prefix = cache.layers[0].keys.clone()
    make_roomy(cache, 6)
    rows = torch.randn(3, 2, 1, 4)
    keys, _ = fork_cache(cache, 3).layers[0].update(rows, rows)
    assert keys.shape == (3, 2, 6, 4) and torch.equal(keys[1, :, :5], prefix[0])
    long = torch.randn(1, 2, 4, 4)  # more tokens than the room holds
    keys, _ = fork_cache(cache, 1).layers[0].update(long, long)
    assert keys.shape[-2] == 9 and torch.equal(keys[..., :5, :], prefix) and torch.equal(keys[..., 5:, :], long)
    assert torch.equal(cache.layers[0].keys, prefix)


def test_a_cache_with_room_is_released_without_the_garbage_collector():
    gc.disable()
    try:
        cache = _cache(5)
        make_roomy(cache, 8)
        fork = fork_cache(cache, 1)
        alive = weakref.ref(cache.layers[0])
        del cache, fork
        assert alive() is None
    finally:
        gc.enable()


def test_make_roomy_grows_a_buffer_that_is_too_small_and_keeps_the_states():
    cache = _cache(5)
    prefix = cache.layers[0].keys.clone()
    make_roomy(cache, 6)
    roomy_class = type(cache.layers[0])
    make_roomy(cache, 12)
    layer = cache.layers[0]
    assert layer._tabgym_room[0].shape[-2] == 12 and layer._tabgym_length == 5
    assert type(layer) is roomy_class and torch.equal(layer.keys, prefix)
    long = torch.randn(1, 2, 6, 4)
    keys, _ = fork_cache(cache, 1).layers[0].update(long, long)
    assert keys.untyped_storage().data_ptr() == layer._tabgym_room[0].untyped_storage().data_ptr()
    assert torch.equal(keys[..., :5, :], prefix) and torch.equal(keys[..., 5:, :], long)
    buffer = layer._tabgym_room[0]
    make_roomy(cache, 8)  # enough room: the buffers stay
    assert layer._tabgym_room[0] is buffer


def test_prefix_cache_runs_a_prefix_once_until_the_prefix_changes():
    from tabgym.benchmark.fork_scoring import ForkScorer

    scorer = object.__new__(ForkScorer)
    scorer._held_prefix = None
    prefills = []

    def prefill(ids, room=0):
        prefills.append(tuple(ids))
        cache = _cache(len(ids))
        make_roomy(cache, len(ids) + room)
        return cache

    scorer.prefill = prefill
    first = scorer.prefix_cache([1, 2, 3], room=2)
    assert scorer.prefix_cache([1, 2, 3], room=4) is first
    assert first.layers[0]._tabgym_room[0].shape[-2] == 7
    alive = weakref.ref(first.layers[0])
    del first
    other = scorer.prefix_cache([1, 2, 4], room=2)
    assert prefills == [(1, 2, 3), (1, 2, 4)] and alive() is None and other is scorer._held_prefix[1]
