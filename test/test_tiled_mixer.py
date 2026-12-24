"""The tiled gated DeltaNet mixer gives the gradients of the whole sequence.

The float32 kernel gives a relative difference of up to 4e-4 between two chunkings of one
sequence, in the output and in the input gradient, and up to 3e-3 in a weight gradient, which is a
sum over all tokens. A wrong border gradient gives a difference near 1.
"""

import pytest

torch = pytest.importorskip("torch")
qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tabgym.post_training import trl_trainers


def _mixer(device):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, layer_types=["linear_attention"], vocab_size=128)
    torch.manual_seed(0)
    mixer = qwen.Qwen3_5GatedDeltaNet(config, 0).to(device)
    for parameter in mixer.parameters():
        parameter.requires_grad_(True)
    return mixer


@pytest.mark.parametrize("tokens", [300, 385, 512, 1000])
def test_tiled_mixer_matches_the_whole_sequence(tokens, monkeypatch):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mixer = _mixer(device)
    x = torch.randn(2, tokens, 64, device=device)
    mask = torch.ones(2, tokens, device=device)
    mask[1, -37:] = 0
    seed = torch.randn(2, tokens, 64, device=device)

    def gradients(module_forward):
        mixer.zero_grad(set_to_none=True)
        hidden = x.clone().requires_grad_(True)
        out = module_forward(hidden_states=hidden, attention_mask=mask)
        (out * seed).sum().backward()
        return out.detach(), hidden.grad, {name: p.grad.clone() for name, p in mixer.named_parameters() if p.grad is not None}

    whole = gradients(mixer.forward)
    monkeypatch.setenv(trl_trainers.TILED_MIXER_TOKENS_ENV, "200")
    assert trl_trainers.tiled_mixer_tokens() == 192
    tiled = gradients(trl_trainers._tiled_mixer_forward(mixer, mixer.forward, 192))
    scale = whole[1].abs().max()
    assert torch.allclose(whole[0], tiled[0], atol=2e-3 * whole[0].abs().max())
    assert torch.allclose(whole[1], tiled[1], atol=2e-3 * scale)
    assert whole[2].keys() == tiled[2].keys() and len(whole[2]) >= 6
    for name, value in whole[2].items():
        assert torch.allclose(value, tiled[2][name], atol=1e-2 * value.abs().max() + 1e-8), name


def test_tiled_attention_matches_the_module():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = Qwen3_5TextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, layer_types=["full_attention"], vocab_size=128)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    attention = qwen.Qwen3_5Attention(config, 0).to(device).train()
    tokens = 300
    x = torch.randn(1, tokens, 64, device=device)
    seed = torch.randn(1, tokens, 64, device=device)
    angles = torch.randn(1, tokens, 16, device=device)
    position = (angles.cos(), angles.sin())

    def gradients(forward):
        attention.zero_grad(set_to_none=True)
        hidden = x.clone().requires_grad_(True)
        out, _ = forward(hidden_states=hidden, position_embeddings=position, attention_mask=None,
                         position_ids=torch.arange(tokens, device=device)[None])
        (out * seed).sum().backward()
        return out.detach(), hidden.grad, {name: p.grad.clone() for name, p in attention.named_parameters()}

    whole = gradients(attention.forward)
    tiled = gradients(trl_trainers._tiled_attention_forward(attention, attention.forward, 64))
    assert any("chunks of 64" in note for note in trl_trainers._TILING_NOTES)
    assert torch.allclose(whole[0], tiled[0], atol=1e-5 * whole[0].abs().max())
    assert torch.allclose(whole[1], tiled[1], atol=1e-5 * whole[1].abs().max())
    assert whole[2].keys() == tiled[2].keys() and len(whole[2]) >= 6
    for name, value in whole[2].items():
        assert torch.allclose(value, tiled[2][name], atol=1e-5 * value.abs().max() + 1e-9), name
