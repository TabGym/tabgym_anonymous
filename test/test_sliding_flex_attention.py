import types

import pytest
import torch

from tabgym.core import sliding_flex_attention as sfa

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs a GPU here")


def _inputs(length, q_heads, kv_heads, dim, batch=1):
    torch.manual_seed(0)
    make = lambda heads: torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16)  # noqa: E731
    return make(q_heads), make(kv_heads), make(kv_heads)


def _dense_window_mask(length, window, batch=1):
    i = torch.arange(length, device="cuda")
    mask = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - window)
    return mask[None, None].expand(batch, 1, length, length)


@pytest.mark.parametrize("length", [300, 1000])
def test_sliding_layer_matches_sdpa_with_the_dense_window_mask(length):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    module = types.SimpleNamespace(sliding_window=128, num_key_value_groups=2, is_causal=True, training=True)
    q, k, v = _inputs(length, 4, 2, 64)
    mask = _dense_window_mask(length, 128)
    expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
    got, _ = sfa.sdpa_sliding_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert got.shape == expected.shape
    torch.testing.assert_close(got.float(), expected.float(), atol=2e-2, rtol=2e-2)


def _padded_mask(length, window, real_spans):
    i = torch.arange(length, device="cuda")
    rows = []
    for start, end in real_spans:
        real = (i >= start) & (i < end)
        rows.append((i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - window) & real[None, :])
    return torch.stack(rows)[:, None]


@pytest.mark.parametrize("window", [128, 200])
@pytest.mark.parametrize("length", [300, 1000])
def test_padded_batch_matches_sdpa_on_the_real_tokens(length, window):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    module = types.SimpleNamespace(sliding_window=window, num_key_value_groups=2, is_causal=True, training=False)
    # Left padding, right padding and no padding in one batch.
    spans = [(length // 3, length), (0, length - 170), (0, length)]
    q, k, v = _inputs(length, 4, 2, 64, batch=len(spans))
    mask = _padded_mask(length, window, spans)
    expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
    got, _ = sfa.sdpa_sliding_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert got.shape == expected.shape
    for row, (start, end) in enumerate(spans):
        torch.testing.assert_close(
            got[row, start:end].float(), expected[row, start:end].float(), atol=2e-2, rtol=2e-2,
        )


def test_padded_window_block_mask_matches_create_block_mask():
    from torch.nn.attention.flex_attention import create_block_mask

    length, window = 1000, 200
    starts = torch.tensor([333, 0, 0], device="cuda")
    ends = torch.tensor([1000, 830, 1000], device="cuda")

    def padded_window(batch, head, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx > q_idx - window) & (kv_idx >= starts[batch]) & (kv_idx < ends[batch])

    expected = create_block_mask(padded_window, 3, None, length, length, device="cuda")
    got = sfa._padded_window_block_mask(length, window, starts, ends)
    # Ours may list a tile as partial where create_block_mask finds it empty, never the reverse.
    dense = lambda mask: mask.to_dense().bool()  # noqa: E731
    assert torch.equal(dense(got) | dense(expected), dense(got))
    assert torch.equal(got.full_kv_num_blocks, expected.full_kv_num_blocks)


def test_scattered_padding_and_global_layers_use_sdpa(monkeypatch):
    calls = []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex"))
    q, k, v = _inputs(64, 4, 2, 32, batch=2)
    sliding = types.SimpleNamespace(sliding_window=16, num_key_value_groups=2, is_causal=True)
    scattered = _dense_window_mask(64, 16, batch=2).clone()
    scattered[0, 0, :, 10] = False
    scattered[0, 0, 10, :] = False
    sfa.sdpa_sliding_flex_forward(sliding, q, k, v, scattered, scaling=1.0)
    full = types.SimpleNamespace(sliding_window=None, num_key_value_groups=2, is_causal=True)
    sfa.sdpa_sliding_flex_forward(full, q[:1], k[:1], v[:1], None, scaling=1.0)
    assert calls == []


@pytest.mark.parametrize("length", [300, 1000])
def test_padded_kernel_runs_padded_global_layers_through_flex(length, monkeypatch):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    compiled, calls = sfa._compiled_flex(), []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex") or compiled)
    module = types.SimpleNamespace(sliding_window=None, num_key_value_groups=2, is_causal=True, training=False)
    spans = [(length // 3, length), (0, length - 170), (0, length)]
    q, k, v = _inputs(length, 4, 2, 64, batch=len(spans))
    mask = _padded_mask(length, length, spans)
    expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
    got, _ = sfa.sdpa_padded_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert calls == ["flex"]
    for row, (start, end) in enumerate(spans):
        torch.testing.assert_close(
            got[row, start:end].float(), expected[row, start:end].float(), atol=2e-2, rtol=2e-2,
        )
    # The training kernel leaves global layers to SDPA.
    sfa.sdpa_sliding_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert calls == ["flex"]


def test_padded_kernel_keeps_sdpa_for_one_sequence_and_bidirectional_layers(monkeypatch):
    calls = []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex"))
    q, k, v = _inputs(64, 4, 2, 32, batch=2)
    causal = types.SimpleNamespace(sliding_window=None, num_key_value_groups=2, is_causal=True)
    sfa.sdpa_padded_flex_forward(causal, q[:1], k[:1], v[:1], None, scaling=1.0)
    vision = types.SimpleNamespace(sliding_window=None, num_key_value_groups=2, is_causal=False)
    sfa.sdpa_padded_flex_forward(vision, q, k, v, torch.ones(2, 1, 64, 64, dtype=torch.bool, device="cuda"), scaling=1.0)
    assert calls == []


def test_small_tiles_after_a_shared_memory_failure(monkeypatch):
    compiled, options = sfa._compiled_flex(), []

    def flex(*args, **kwargs):
        options.append(kwargs.get("kernel_options"))
        if kwargs.get("kernel_options") is None:
            raise RuntimeError("No valid triton configs. OutOfMemoryError: out of resource")
        return compiled(*args, **kwargs)

    monkeypatch.setattr(sfa, "_compiled_flex", lambda: flex)
    monkeypatch.setattr(sfa, "_small_tiles", False)
    module = types.SimpleNamespace(sliding_window=None, num_key_value_groups=2, is_causal=True, training=False)
    q, k, v = _inputs(300, 4, 2, 64, batch=2)
    mask = _padded_mask(300, 300, [(100, 300), (0, 300)])
    sfa.sdpa_padded_flex_forward(module, q, k, v, mask, scaling=1.0)
    sfa.sdpa_padded_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert options == [None, sfa.SMALL_TILE_OPTIONS, sfa.SMALL_TILE_OPTIONS]


def test_head_dim_above_the_limit_uses_sdpa(monkeypatch):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    calls = []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex"))
    # Gemma 4 global layers: head dim 512, 16 query heads, 1 KV head.
    q, k, v = _inputs(300, 16, 1, 512, batch=2)
    mask = _padded_mask(300, 300, [(100, 300), (0, 300)])
    module = types.SimpleNamespace(sliding_window=None, num_key_value_groups=16, is_causal=True, training=False)
    expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
    got, _ = sfa.sdpa_padded_flex_forward(module, q, k, v, mask, scaling=1.0)
    torch.testing.assert_close(got, expected)
    sliding = types.SimpleNamespace(sliding_window=64, num_key_value_groups=16, is_causal=True, training=False)
    sfa.sdpa_sliding_flex_forward(sliding, q[:1], k[:1], v[:1], None, scaling=1.0)
    assert calls == []


def test_llama_padded_batch_logits_match_sdpa_under_the_padded_kernel(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    compiled, calls = sfa._compiled_flex(), []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex") or compiled)
    config = LlamaConfig(
        vocab_size=200, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    ids = torch.randint(5, 200, (2, 400), device="cuda")
    padding = torch.ones_like(ids)
    padding[0, :150] = 0
    logits = {}
    for name in ("sdpa", sfa.resolve_attn_implementation(sfa.PADDED_NAME)):
        torch.manual_seed(1)
        config._attn_implementation = name
        model = LlamaForCausalLM(config).cuda().eval()
        with torch.no_grad():
            logits[name] = model(input_ids=ids, attention_mask=padding).logits
    assert len(calls) == 3
    real = padding.bool()
    torch.testing.assert_close(logits[sfa.PADDED_NAME][real], logits["sdpa"][real], atol=1e-4, rtol=1e-4)


def test_olmo3_padded_batch_logits_match_sdpa(monkeypatch):
    from transformers import Olmo3Config, Olmo3ForCausalLM

    compiled, calls = sfa._compiled_flex(), []
    monkeypatch.setattr(sfa, "_compiled_flex", lambda: calls.append("flex") or compiled)

    config = Olmo3Config(
        vocab_size=200, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=4, sliding_window=64,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    )
    torch.manual_seed(0)
    ids = torch.randint(5, 200, (2, 400), device="cuda")
    padding = torch.ones_like(ids)
    padding[0, :150] = 0
    logits = {}
    for name in ("sdpa", sfa.resolve_attn_implementation(sfa.NAME)):
        torch.manual_seed(1)
        config._attn_implementation = name
        model = Olmo3ForCausalLM(config).cuda().eval()
        with torch.no_grad():
            logits[name] = model(input_ids=ids, attention_mask=padding).logits
    assert len(calls) == 3
    real = padding.bool()
    torch.testing.assert_close(logits[sfa.NAME][real], logits["sdpa"][real], atol=1e-4, rtol=1e-4)


def test_resolve_registers_only_the_hybrid_name():
    from transformers import AttentionInterface

    assert sfa.resolve_attn_implementation("sdpa") == "sdpa"
    assert sfa.resolve_attn_implementation(sfa.NAME) == sfa.NAME
    assert sfa.resolve_attn_implementation(sfa.PADDED_NAME) == sfa.PADDED_NAME
    assert sfa.NAME in AttentionInterface._global_mapping
    assert sfa.PADDED_NAME in AttentionInterface._global_mapping


def test_mixed_dtypes_under_autocast_match_sdpa():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    # Gemma 4 with float32 weights under bf16 autocast: float32 query and key, bf16 value.
    module = types.SimpleNamespace(sliding_window=128, num_key_value_groups=2, is_causal=True, training=True)
    q, k, v = _inputs(300, 4, 2, 64)
    q, k = q.float(), k.float()
    mask = _dense_window_mask(300, 128)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
        got, _ = sfa.sdpa_sliding_flex_forward(module, q, k, v, mask, scaling=1.0)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), expected.float(), atol=2e-2, rtol=2e-2)



def test_sdpa_when_the_small_tiles_do_not_fit_either(monkeypatch):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    calls = []

    def flex(*args, **kwargs):
        calls.append(kwargs.get("kernel_options"))
        raise RuntimeError("No valid triton configs. OutOfMemoryError: out of resource")

    monkeypatch.setattr(sfa, "_compiled_flex", lambda: flex)
    monkeypatch.setattr(sfa, "_small_tiles", False)
    monkeypatch.setattr(sfa, "_sdpa_dtypes", set())
    module = types.SimpleNamespace(sliding_window=128, num_key_value_groups=2, is_causal=True, training=False)
    q, k, v = (tensor.float() for tensor in _inputs(300, 4, 2, 64))
    mask = _dense_window_mask(300, 128)
    expected, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=1.0)
    for _ in range(2):
        got, _ = sfa.sdpa_sliding_flex_forward(module, q, k, v, mask, scaling=1.0)
        torch.testing.assert_close(got, expected)
    assert calls == [None, sfa.SMALL_TILE_OPTIONS]
