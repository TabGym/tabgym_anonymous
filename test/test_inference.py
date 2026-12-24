from types import SimpleNamespace
import numpy as np
import torch
from tabgym.core.inference import (
    choice_letter_token_ids,
    score_choices,
    score_values_with_metadata,
)


class FakeTok:
    # Maps each letter to a distinct id; ' A'->101, ' B'->102, ...
    def __init__(self):
        self.pad_token = "<pad>"
    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        ids = torch.tensor([[1, 2, 3]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    def encode(self, s, add_special_tokens=False):
        letter = s.strip()
        return [100 + (ord(letter) - 64)]   # 'A'->101


class FakeOut:
    def __init__(self, logits):
        self.logits = logits


class FakeModel:
    # Returns fixed next-token logits where id 102 ('B') is the argmax.
    def __init__(self, vocab=200):
        self.vocab = vocab
    def __call__(self, **kw):
        b, t = kw["input_ids"].shape
        logits = torch.full((b, t, self.vocab), -10.0)
        logits[:, -1, 101] = 1.0   # A
        logits[:, -1, 102] = 3.0   # B  (highest)
        logits[:, -1, 103] = 0.0   # C
        return FakeOut(logits)


def test_choice_letter_token_ids_single_token():
    ids = choice_letter_token_ids(FakeTok(), ["A", "B", "C"])
    assert ids == [101, 102, 103]


def test_score_choices_softmax_over_choices():
    probs = score_choices(FakeModel(), FakeTok(), "prompt", ["A", "B", "C"], torch.device("cpu"))
    assert probs.shape == (3,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert probs.argmax() == 1                       # 'B' wins
    assert probs[1] > probs[0] > probs[2]            # 3.0 > 1.0 > 0.0


class _BatchEncoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class CandidateTokenizer:
    pad_token_id = 0

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        return _BatchEncoding(input_ids=torch.tensor([[7, 8, 9]]))

    def encode(self, text, add_special_tokens=False):
        return {" A": [11], " BB": [12, 13]}[text]


class CandidateModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None, return_dict=None):
        self.calls += 1
        assert return_dict is True
        assert input_ids.shape == (2, 5)
        assert attention_mask.shape == input_ids.shape
        logits = torch.full((2, logits_to_keep, 32), -10.0)
        # Candidate A occupies the final token and therefore starts at row 1;
        # candidate BB occupies two tokens and starts at row 0.
        logits[0, 1, 11] = 1.0
        logits[1, 0, 12] = 4.0
        logits[1, 1, 13] = 4.0
        return FakeOut(logits)


def test_score_values_batches_candidates_and_reports_runtime_metadata():
    model = CandidateModel()
    result = score_values_with_metadata(
        model, CandidateTokenizer(), "prompt", ["A", "BB"], torch.device("cpu")
    )
    assert model.calls == 1
    assert result.forward_passes == 1
    assert result.prompt_token_count == 3
    assert result.candidate_token_count == 3
    assert result.elapsed_seconds >= 0
    assert np.isclose(result.probabilities.sum(), 1.0)
    assert result.probabilities.argmax() == 1


from tabgym.prompting.prompt_format import build_prompt_formatter


class ChatCandidateTokenizer:
    """Wrapped prompt tokenizes to [1,7,8,9]; 'A' -> [11], 'BB' -> [12,13]."""

    pad_token_id = 0
    chat_template = "fake"
    calls: list = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        return "<U>" + messages[-1]["content"] + "</><A>\n"

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        ChatCandidateTokenizer.calls.append((text, add_special_tokens))
        return _BatchEncoding(input_ids=torch.tensor([[1, 7, 8, 9]]))

    def encode(self, text, add_special_tokens=False):
        return {"A": [11], "BB": [12, 13]}[text]


def test_chat_scoring_wraps_prompt_and_scores_flush_continuations():
    ChatCandidateTokenizer.calls.clear()
    tokenizer = ChatCandidateTokenizer()
    formatter = build_prompt_formatter("chat", tokenizer)

    class Model:
        def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None, return_dict=None):
            assert return_dict is True
            assert input_ids.shape == (2, 6)  # 4 prompt tokens + 2 candidate slots
            logits = torch.full((2, logits_to_keep, 32), -10.0)
            # logits_to_keep = 3 rows; a one-token candidate starts at row 1,
            # a two-token candidate at row 0 (see batched_scores).
            logits[0, 1, 11] = 0.0
            logits[1, 0, 12] = 0.0
            logits[1, 1, 13] = 0.0
            return SimpleNamespace(logits=logits)

    result = score_values_with_metadata(
        Model(), tokenizer, "Q\nAnswer:", ["A", "BB"], torch.device("cpu"), formatter=formatter,
    )
    assert ChatCandidateTokenizer.calls == [("<U>Q\nAnswer:</><A>\n", False)]
    assert result.probabilities.shape == (2,)
