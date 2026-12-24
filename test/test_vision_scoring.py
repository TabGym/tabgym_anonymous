from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.task_metrics import predict_rendered_examples, predict_rendered_examples_batched
from tabgym.benchmark.vision_scoring import (
    VISION_TOKENS,
    expand_image_markers,
    linearize_patch_convs,
    score_image_prompts_batch,
)
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample

REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def _source(task_type, **extra):
    common = dict(
        split_manifest_id="split", table_id="t", source_family_id="t",
        support_row_ids=["s"], query_row_id="q", feature_ids=["x"], episode_seed=0,
    )
    return SourceEpisode.build(task_type=task_type, **common, **extra)


@pytest.fixture
def rendered_regression_example():
    source = _source(
        TaskType.REGRESSION, query_target="10", target_protocol_id="reg-v1",
        regression_scale=2.0, regression_fallback=8.0, support_targets=["8"],
    )
    return RenderedTrainingExample(source, "render-v1", "x <image:0123456789abcdef>\nAnswer:", "Answer: 10")


def _classification_example(prompt):
    source = _source(
        TaskType.CLASSIFICATION, query_target="yes", target_protocol_id="class-v1",
        class_choices=["no", "yes"], label_to_symbol=[("no", "A"), ("yes", "B")],
        support_targets=["no"],
    )
    return RenderedTrainingExample(source, "render-v1", prompt, "Answer: B")


def test_expand_image_markers_keeps_order():
    text, shas = expand_image_markers("x <image:0123456789abcdef> y <image:fedcba9876543210>")
    assert shas == ["0123456789abcdef", "fedcba9876543210"]
    assert text.count(VISION_TOKENS) == 2 and "<image:" not in text


def test_processor_gives_196_patches_for_448_image():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-9B", revision=REV)
    out = proc(text=["a " + VISION_TOKENS], images=[Image.new("RGB", (448, 448))], return_tensors="pt")
    assert out["image_grid_thw"].tolist() == [[1, 28, 28]]
    assert (out["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum() == 196


def test_adapter_guard_refuses_visual_keys_and_non_final(tmp_path):
    from tabgym.benchmark.episode_llm import check_adapter

    bad = tmp_path / "final"
    bad.mkdir()
    save_file({"base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight": torch.zeros(1)},
              bad / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="visual"):
        check_adapter(bad)
    with pytest.raises(ValueError, match="final"):
        check_adapter(tmp_path / "checkpoint-100")


def test_adapter_guard_accepts_a_text_only_final_adapter(tmp_path):
    from tabgym.benchmark.episode_llm import check_adapter

    good = tmp_path / "final"
    good.mkdir()
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(1)},
              good / "adapter_model.safetensors")
    check_adapter(good)


def test_image_scoring_refuses_regression(rendered_regression_example):
    with pytest.raises(ValueError):
        predict_rendered_examples_batched(None, None, [rendered_regression_example], batch_size=2,
                                          processor=object(), image_root=Path("."))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_text_scoring_refuses_an_image_marker(batch_size):
    example = _classification_example("x <image:0123456789abcdef>\nAnswer:")
    with pytest.raises(ValueError, match="image"):
        predict_rendered_examples_batched(None, None, [example], batch_size=batch_size)
    with pytest.raises(ValueError, match="image"):
        predict_rendered_examples(None, None, [example])


class _FakeTokenizer:
    padding_side = "right"
    pad_token_id = 0
    vocab = {" A": 5, " B": 6, " AB": None}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[text]] if self.vocab.get(text) else [7, 8]


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.calls = []

    def __call__(self, *, text, images, padding, return_tensors):
        self.calls.append({"text": text, "images": images, "side": self.tokenizer.padding_side})
        lengths = [len(t) for t in text]
        width = max(lengths)
        mask = torch.zeros(len(text), width, dtype=torch.long)
        for row, length in enumerate(lengths):
            mask[row, width - length:] = 1
        return {"input_ids": torch.ones(len(text), width, dtype=torch.long), "attention_mask": mask}


class _FakeModel:
    def eval(self):
        return self

    def __call__(self, *, input_ids, attention_mask, logits_to_keep, use_cache=False, return_dict=True):
        assert logits_to_keep == 1 and use_cache is False
        logits = torch.full((input_ids.shape[0], 1, 10), -10.0)
        logits[:, -1, 5] = 2.0
        logits[:, -1, 6] = 0.0
        return SimpleNamespace(logits=logits)


def _write_png(root, sha):
    Image.new("RGB", (448, 448)).save(root / f"{sha}.png")


def test_score_image_prompts_batch_loads_images_in_order(tmp_path):
    shas = ["0123456789abcdef", "fedcba9876543210", "00000000000000aa"]
    for sha in shas:
        _write_png(tmp_path, sha)
    processor = _FakeProcessor()
    prompts = [f"<image:{shas[0]}> <image:{shas[1]}>\nAnswer:", f"z <image:{shas[2]}>\nAnswer:"]
    results = score_image_prompts_batch(
        _FakeModel(), processor, prompts, [["A", "B"], ["A", "B"]], tmp_path, torch.device("cpu"),
    )
    call = processor.calls[0]
    assert call["side"] == "left" and processor.tokenizer.padding_side == "right"
    assert len(call["images"]) == 3
    assert all(VISION_TOKENS in text and "<image:" not in text for text in call["text"])
    expected = np.exp([2.0, 0.0]) / np.exp([2.0, 0.0]).sum()
    for result, text in zip(results, call["text"]):
        np.testing.assert_allclose(result.probabilities, expected, rtol=1e-5)
        assert result.prompt_token_count == len(text)
        assert result.candidate_token_count == 2 and result.forward_passes == 1
        assert 0.0 < result.option_mass < 1.0


def test_score_image_prompts_batch_refuses_multi_token_candidates(tmp_path):
    _write_png(tmp_path, "0123456789abcdef")
    with pytest.raises(ValueError, match="single-token"):
        score_image_prompts_batch(
            _FakeModel(), _FakeProcessor(), ["<image:0123456789abcdef>\nAnswer:"], [["A", "AB"]],
            tmp_path, torch.device("cpu"),
        )


def test_image_batches_go_to_the_image_scorer(tmp_path):
    _write_png(tmp_path, "0123456789abcdef")
    examples = [_classification_example("x <image:0123456789abcdef>\nAnswer:"),
                _classification_example("y\nAnswer:")]
    processor = _FakeProcessor()
    rows = predict_rendered_examples_batched(
        _FakeModel(), None, examples, batch_size=2, processor=processor, image_root=tmp_path,
    )
    assert len(processor.calls) == 1 and len(rows) == 2
    assert all(row["predicted_label"] == "no" for row in rows)


def test_linearized_patch_conv_matches_the_convolution():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv3d(3, 8, kernel_size=(2, 4, 4), stride=(2, 4, 4)),
        torch.nn.Conv3d(3, 8, kernel_size=3, stride=1),
    )
    x = torch.randn(5, 3, 2, 4, 4)
    big = torch.randn(1, 3, 4, 8, 8)
    expected, expected_big = model[0](x), model[0](big)
    keys = list(model.state_dict())
    assert linearize_patch_convs(model) == 1
    assert type(model[1]) is torch.nn.Conv3d and list(model.state_dict()) == keys
    torch.testing.assert_close(model[0](x), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model[0](big), expected_big)


def test_linearized_patch_conv_accumulates_bf16_in_fp32(monkeypatch):
    # The CPU accumulates a bf16 matmul in fp32 anyway; cuBLAS does not.
    # Thus the test also checks the dtype that reaches the matmul.
    seen = []
    linear = torch.nn.functional.linear
    monkeypatch.setattr(torch.nn.functional, "linear",
                        lambda a, w, b=None: seen.append(a.dtype) or linear(a, w, b))
    torch.manual_seed(0)
    conv = torch.nn.Conv3d(3, 64, kernel_size=(2, 16, 16), stride=(2, 16, 16)).bfloat16()
    x = torch.randn(32, 3, 2, 16, 16).bfloat16()
    reference = torch.nn.functional.conv3d(
        x.double(), conv.weight.double(), conv.bias.double(), stride=conv.stride,
    ).float().bfloat16()
    linearize_patch_convs(conv)
    out = conv(x)
    assert out.dtype == torch.bfloat16 and seen == [torch.float32]
    # Within one bf16 ulp of the fp64 convolution rounded to bf16.
    ulp = reference.float().abs().clamp_min(1e-30) * 2.0 ** -7
    assert ((out.float() - reference.float()).abs() <= ulp).all()
