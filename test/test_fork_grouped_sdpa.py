"""The fork scorer's attention gives the attention of the Transformers SDPA path."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: E402

import tabgym.benchmark.fork_scoring as fork  # noqa: E402


class _Layer(torch.nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.num_key_value_groups = groups
        self.is_causal = True


def _case(length, keys, batch=1, additive=False):
    torch.manual_seed(0)
    kv_heads, groups, width = 2, 3, 16
    query = torch.randn(batch, kv_heads * groups, length, width)
    key = torch.randn(batch, kv_heads, keys, width)
    value = torch.randn(batch, kv_heads, keys, width)
    # A suffix of `length` tokens after `keys - length` cached tokens: all of the cache, causal inside the suffix.
    rows = torch.arange(keys - length, keys)[:, None]
    mask = (torch.arange(keys)[None, :] <= rows)[None, None].expand(batch, 1, length, keys)
    if additive:
        mask = torch.zeros(mask.shape).masked_fill(~mask, float("-inf"))
    return _Layer(groups), query, key, value, mask


@pytest.mark.parametrize("length,keys,batch,additive", [(5, 300, 1, False), (40, 64, 2, False), (7, 250, 1, True)])
def test_blockwise_matches_the_transformers_path(length, keys, batch, additive):
    layer, query, key, value, mask = _case(length, keys, batch, additive)
    expected, _ = sdpa_attention_forward(layer, query, key, value, mask, scaling=0.25)
    got = fork.blockwise_attention(query, key, value, mask, scaling=0.25, block=37)
    sliced = fork.blockwise_attention(query, key, value, mask, scaling=0.25, block=37, score_bytes=4 * batch * 2 * 37 * 4)
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-5)
    assert torch.allclose(sliced, expected, atol=1e-5)


def test_grouped_sdpa_falls_back_to_blockwise_only_on_out_of_memory(monkeypatch):
    layer, query, key, value, mask = _case(5, 300)
    calls = []
    monkeypatch.setattr(fork, "blockwise_attention", lambda *a, **k: calls.append(1) or a[0].transpose(1, 2))
    monkeypatch.setattr(fork, "BLOCKWISE_FROM_KEYS", 200)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    fork.grouped_sdpa(layer, query, key, value, mask)
    assert not calls

    def out_of_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("test")

    import transformers.integrations.sdpa_attention as sdpa
    monkeypatch.setattr(sdpa, "sdpa_attention_forward", out_of_memory)
    fork.grouped_sdpa(layer, query, key, value, mask)
    assert calls == [1]
    monkeypatch.setattr(fork, "BLOCKWISE_FROM_KEYS", 1000)
    with pytest.raises(torch.OutOfMemoryError):
        fork.grouped_sdpa(layer, query, key, value, mask)
