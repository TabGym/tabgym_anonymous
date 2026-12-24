import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from tabgym.core.targets import TaskType
from tabgym.post_training.latent import LATENT_MASK_KEY
from tabgym.post_training.latent_model import LatentWrapper, latent_hidden_source
from tabgym.post_training.records import SFTRecord
from tabgym.post_training.trl_trainers import AnswerOnlyDataCollator, weighted_answer_loss

PROMPT = "x=1\nReasoning:"
# The plain formatter turns the leading newline of a completion into one
# space, so the tail that follows the latent positions starts with " Answer:".
MARKER = " Answer:"


class _Tokenizer:
    eos_token = "~"
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, text, **kwargs):
        text = text[: kwargs["max_length"]]
        return {
            "input_ids": [ord(c) for c in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def encode(self, text):
        return [ord(c) for c in text]

    def pad(self, features, padding=True, return_tensors="pt"):
        width = max(len(f["input_ids"]) for f in features)
        batch = {}
        for key in features[0]:
            rows = []
            for f in features:
                gap = [0] * (width - len(f[key]))
                rows.append(gap + list(f[key]) if self.padding_side == "left" else list(f[key]) + gap)
            batch[key] = torch.tensor(rows)
        return batch


@pytest.fixture
def tokenizer():
    return _Tokenizer()


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    model.config._attn_implementation = "eager"
    return model.float()


def _training_row(tokenizer, steps=2):
    record = SFTRecord(
        episode_id="e", prompt=PROMPT, completion="\nAnswer: A",
        task_type=TaskType.CLASSIFICATION, answer_weighting="answer_mean", latent_steps=steps,
    )
    return record.tokenized(tokenizer, max_length=64)


def _as_tensors(row, keys=("input_ids", "attention_mask", LATENT_MASK_KEY)):
    return {key: torch.tensor([row[key]]) for key in keys}


def test_training_path_equals_inference_path(tiny_model, tokenizer):
    wrapper = LatentWrapper(tiny_model, latent_steps=2, answer_marker_ids=tokenizer.encode(MARKER))
    row = _training_row(tokenizer)
    answer_position = len(PROMPT) + 2 + len(MARKER) - 1
    train = wrapper(**_as_tensors(row), logits_to_keep=torch.tensor([answer_position]))
    assert train.logits.shape[:2] == (1, 1)
    wrapper.eval()
    prompt_ids = torch.tensor([tokenizer.encode(PROMPT)])
    infer = wrapper(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), logits_to_keep=1)
    assert infer.logits.shape == (1, 1, 128)
    torch.testing.assert_close(train.logits[:, -1].float(), infer.logits[:, -1].float(), atol=1e-4, rtol=1e-4)


def test_gradient_reaches_model_through_latent_steps(tiny_model, tokenizer):
    wrapper = LatentWrapper(tiny_model, latent_steps=2, answer_marker_ids=tokenizer.encode(MARKER))
    row = _training_row(tokenizer)
    inputs = _as_tensors(row, ("input_ids", "attention_mask", LATENT_MASK_KEY, "labels"))
    inputs["loss_weights"] = torch.tensor([row["loss_weights"]], dtype=torch.float32)
    loss, _ = weighted_answer_loss(wrapper, inputs)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tiny_model.parameters())
    hidden = latent_hidden_source(tiny_model)
    out = tiny_model(input_ids=torch.tensor([tokenizer.encode(PROMPT)]), output_hidden_states=True)
    assert hidden(out).shape == (1, len(PROMPT), 32)


def test_training_path_refuses_batch_above_one(tiny_model, tokenizer):
    wrapper = LatentWrapper(tiny_model, latent_steps=2, answer_marker_ids=tokenizer.encode(MARKER))
    row = _as_tensors(_training_row(tokenizer))
    doubled = {key: value.repeat(2, 1) for key, value in row.items()}
    with pytest.raises(ValueError):
        wrapper(**doubled)


def test_batched_inference_matches_loop(tiny_model, tokenizer):
    wrapper = LatentWrapper(tiny_model, latent_steps=2, answer_marker_ids=tokenizer.encode(MARKER))
    wrapper.eval()
    prompts = [tokenizer.encode(PROMPT), tokenizer.encode("long prefix y=22\nReasoning:")]
    width = max(map(len, prompts))
    ids = torch.tensor([[0] * (width - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
    batched = wrapper(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1]
    for row, prompt in enumerate(prompts):
        single = torch.tensor([prompt])
        alone = wrapper(input_ids=single, attention_mask=torch.ones_like(single)).logits[:, -1]
        torch.testing.assert_close(batched[row:row + 1], alone, atol=1e-4, rtol=1e-4)


def test_zero_steps_append_the_marker(tiny_model, tokenizer):
    wrapper = LatentWrapper(tiny_model, latent_steps=0, answer_marker_ids=tokenizer.encode(MARKER))
    ids = torch.tensor([tokenizer.encode(PROMPT)])
    bare = torch.tensor([tokenizer.encode(PROMPT + MARKER)])
    torch.testing.assert_close(
        wrapper(input_ids=ids).logits[:, -1], tiny_model(input_ids=bare).logits[:, -1],
        atol=1e-4, rtol=1e-4,
    )
    assert wrapper.config is tiny_model.config


def test_collator_pads_latent_mask(tokenizer):
    tokenizer.padding_side = "left"
    rows = [_training_row(tokenizer), _training_row(tokenizer, steps=1)]
    batch = AnswerOnlyDataCollator(tokenizer)(rows)
    mask = batch[LATENT_MASK_KEY]
    assert mask.shape == batch["input_ids"].shape
    assert mask[0].tolist() == rows[0][LATENT_MASK_KEY]
    assert mask[1].tolist() == [0] + rows[1][LATENT_MASK_KEY]


def test_zero_latent_mask_trains_like_the_bare_model(tiny_model, tokenizer):
    # Stage 0 rows carry an all-zero mask. The wrapper must take the training
    # forward, not the inference forward that appends the answer marker.
    wrapper = LatentWrapper(tiny_model, latent_steps=0, answer_marker_ids=tokenizer.encode(MARKER))
    ids = torch.tensor([tokenizer.encode(PROMPT + MARKER + " A")])
    positions = torch.tensor([3, 5, ids.shape[1] - 2])
    out = wrapper(
        input_ids=ids, attention_mask=torch.ones_like(ids), latent_mask=torch.zeros_like(ids),
        logits_to_keep=positions, use_cache=False,
    )
    bare = tiny_model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=positions)
    torch.testing.assert_close(out.logits, bare.logits)


def _reference_latent_logits(model, prompt_ids, steps, marker_ids):
    """The inference result as the bare model gives it with all hidden states and no cache."""

    embed = model.get_input_embeddings()
    sequence = embed(prompt_ids)
    with torch.no_grad():
        for _ in range(steps):
            out = model(inputs_embeds=sequence, output_hidden_states=True)
            sequence = torch.cat([sequence, out.hidden_states[-1][:, -1:]], dim=1)
        sequence = torch.cat([sequence, embed(torch.tensor([marker_ids]))], dim=1)
        return model(inputs_embeds=sequence).logits[:, -1]


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_inference_path_matches_the_hidden_states_reference(tiny_model, tokenizer, steps):
    marker = tokenizer.encode(MARKER)
    wrapper = LatentWrapper(tiny_model, latent_steps=steps, answer_marker_ids=marker)
    wrapper.eval()
    ids = torch.tensor([tokenizer.encode(PROMPT)])
    got = wrapper(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1).logits[:, -1]
    torch.testing.assert_close(got, _reference_latent_logits(tiny_model, ids, steps, marker),
                               atol=1e-4, rtol=1e-4)
    # The head hook is gone after the call.
    assert not tiny_model.get_output_embeddings()._forward_pre_hooks


def test_inference_path_asks_for_no_hidden_states(tiny_model, tokenizer):
    seen = []
    original = tiny_model.forward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("output_hidden_states"))
        return original(*args, **kwargs)

    tiny_model.forward = spy
    wrapper = LatentWrapper(tiny_model, latent_steps=2, answer_marker_ids=tokenizer.encode(MARKER))
    wrapper.eval()
    ids = torch.tensor([tokenizer.encode(PROMPT)])
    wrapper(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
    assert len(seen) == 4 and not any(seen)


def test_train_infer_difference_is_small(tiny_model, tokenizer):
    from types import SimpleNamespace

    from tabgym.post_training.latent_model import train_infer_difference

    wrapper = LatentWrapper(tiny_model, latent_steps=3, answer_marker_ids=tokenizer.encode(MARKER))
    wrapper.eval()
    examples = [SimpleNamespace(prompt=PROMPT, answer_choices=("A", "B")),
                SimpleNamespace(prompt="long prefix y=22\nReasoning:", answer_choices=("A", "B"))]
    assert train_infer_difference(wrapper, tokenizer, examples, torch.device("cpu"), max_length=128) < 1e-4


def test_check_cli_train_vs_infer(monkeypatch, capsys, tiny_model, tokenizer):
    from types import SimpleNamespace

    import tabgym.benchmark.job as job
    import tabgym.benchmark.task_metrics as task_metrics
    import tabgym.post_training.materialize as materialize
    from tabgym.post_training import latent_model

    def loader(training, adapter, latent_steps=0):
        return LatentWrapper(tiny_model, latent_steps=latent_steps,
                             answer_marker_ids=tokenizer.encode(MARKER)), tokenizer

    monkeypatch.setattr(job, "load_exported_adapter", loader)
    examples = [SimpleNamespace(prompt=PROMPT, answer_choices=("A", "B"))] * 4
    monkeypatch.setattr(materialize, "iter_rendered_examples", lambda path: iter(examples))
    monkeypatch.setattr(task_metrics, "is_latent_prompt", lambda example: True)
    latent_model._check_main(["check", "--adapter", "a", "--examples", "e", "--latent-steps", "3",
                              "--limit", "4", "--train-vs-infer"])
    out = capsys.readouterr().out
    assert "mode=train_vs_infer latent_steps=3 examples=4" in out
    assert float(out.split("max_abs_logit_diff=")[1]) < 1e-4
