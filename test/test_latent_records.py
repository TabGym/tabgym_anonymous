from tabgym.core.targets import TaskType
from tabgym.post_training.latent import curriculum_completion
from tabgym.post_training.records import SFTRecord


class _Tokenizer:
    eos_token = "~"
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        text = text[: kwargs["max_length"]]
        return {
            "input_ids": [ord(c) for c in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_curriculum_completion_stages():
    body = " First point. Second point. Third point.\nAnswer: B"
    assert curriculum_completion(body, 0) == (0, body)
    assert curriculum_completion(body, 1) == (1, " Second point. Third point.\nAnswer: B")
    assert curriculum_completion(body, 3) == (3, "\nAnswer: B")
    assert curriculum_completion(body, 5) == (3, "\nAnswer: B")


def test_tokenized_inserts_latent_positions():
    tok = _Tokenizer()
    record = SFTRecord(
        episode_id="e", prompt="x\nReasoning:", completion="\nAnswer: A",
        task_type=TaskType.CLASSIFICATION, answer_weighting="answer_mean", latent_steps=2,
    )
    encoded = record.tokenized(tok, max_length=64)
    mask = encoded["latent_mask"]
    assert sum(mask) == 2
    prompt_tokens = len(tok("x\nReasoning:", max_length=64)["input_ids"])
    assert mask[prompt_tokens:prompt_tokens + 2] == [1, 1]
    assert all(l == -100 for l, m in zip(encoded["labels"], mask) if m)
    assert abs(sum(encoded["loss_weights"]) - 1.0) < 1e-6
    n = len(encoded["input_ids"])
    assert len(mask) == len(encoded["labels"]) == len(encoded["attention_mask"]) == n


def test_no_latent_mask_without_steps():
    record = SFTRecord("e", "x\nReasoning:", "\nAnswer: A", TaskType.CLASSIFICATION)
    assert "latent_mask" not in record.tokenized(_Tokenizer(), max_length=64)


def test_stage_zero_record_has_a_zero_latent_mask():
    tok = _Tokenizer()
    plain = SFTRecord("e", "x\nReasoning:", " Because.\nAnswer: A", TaskType.CLASSIFICATION)
    stage0 = SFTRecord(
        "e", "x\nReasoning:", " Because.\nAnswer: A", TaskType.CLASSIFICATION, latent=True,
    )
    encoded = stage0.tokenized(tok, max_length=64)
    assert encoded["latent_mask"] == [0] * len(encoded["input_ids"])
    assert encoded["input_ids"] == plain.tokenized(tok, max_length=64)["input_ids"]


QWEN35_9B = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")


def _cached_qwen_tokenizer():
    import pytest

    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(QWEN35_9B[0], revision=QWEN35_9B[1], local_files_only=True)
    except Exception as error:  # noqa: BLE001 - any miss of the local cache skips
        pytest.skip(f"{QWEN35_9B[0]}@{QWEN35_9B[1][:8]} is not in the local HF cache: {error}")


def test_latent_positions_and_weights_with_the_qwen35_tokenizer():
    tok = _cached_qwen_tokenizer()
    prompt = "[Query row]\nage: 41\nincome: 52000\nAllowed answers:\n- A = \"no\"\n- B = \"yes\"\nReasoning:"
    record = SFTRecord(
        episode_id="e", prompt=prompt, completion="\nAnswer: B",
        task_type=TaskType.CLASSIFICATION, answer_weighting="answer_mean", latent_steps=3,
    )
    encoded = record.tokenized(tok, max_length=256)
    mask = encoded["latent_mask"]
    at = mask.index(1)
    assert mask[at:at + 3] == [1, 1, 1] and sum(mask) == 3
    # The placeholders come right after the prompt, which ends at "Reasoning:".
    assert tok.decode(encoded["input_ids"][:at]) == prompt
    assert tok.decode(encoded["input_ids"][at - 1:at]).endswith(":")
    tail = encoded["input_ids"][at + 3:]
    pieces = [tok.decode([token]) for token in tail]
    assert pieces == [" Answer", ":", " B", tok.eos_token]
    weights = encoded["loss_weights"][at + 3:]
    assert weights == [0.25] * 4
    assert encoded["labels"][at + 3:] == tail
    assert encoded["loss_weights"][:at + 3] == [0.0] * (at + 3)
