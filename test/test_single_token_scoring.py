"""The single-token fast path must be identical to the general path, not close.

Answer symbols A-Z are one token each for this tokenizer, so the whole answer
distribution already lives in one next-token prediction over the prompt.
Appending each candidate and re-reading a 16k-token prompt once per class
computes the same numbers C times over.

The equivalence is exact, not approximate:

    softmax over candidates' log-probs
      = exp(l_i - logsumexp(l)) / sum_j exp(l_j - logsumexp(l))
      = exp(l_i) / sum_j exp(l_j)
      = full softmax restricted to the candidates and renormalized

and length normalization divides by one when every candidate is a single token.
A multi-token candidate breaks that, so those must keep the general path.
"""

import numpy as np
import pytest
import torch

from tabgym.core.inference import score_values_with_metadata


class _FakeTokenizer:
    """Maps ' A'->10, ' B'->11, ' C'->12; anything else becomes two tokens."""

    pad_token_id = 0

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        class _Out:
            input_ids = torch.tensor([[1, 2, 3, 4]])
        return _Out()

    def encode(self, text, add_special_tokens=False):
        single = {" A": [10], " B": [11], " C": [12]}
        return single.get(text, [20, 21])


class _FakeModel:
    """Deterministic logits: the last position favours B, then A, then C."""

    VOCAB = 32

    def __init__(self):
        self.calls = 0

    def __call__(
        self, *args, input_ids=None, attention_mask=None, logits_to_keep=None,
        use_cache=False, return_dict=None,
    ):
        assert return_dict is True
        self.calls += 1
        ids = input_ids if input_ids is not None else args[0]
        batch, length = ids.shape
        logits = torch.full((batch, length, self.VOCAB), -8.0)
        # A distinctive distribution at every position, so any position works.
        logits[:, :, 10] = 1.0     # " A"
        logits[:, :, 11] = 2.0     # " B"
        logits[:, :, 12] = 0.0     # " C"
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


def _score(values):
    # score_values_with_metadata prepends the leading space itself, so callers
    # pass the bare symbol.
    return score_values_with_metadata(
        _FakeModel(), _FakeTokenizer(), "prompt", values, device=torch.device("cpu")
    )


def test_single_token_candidates_take_one_forward_pass():
    result = _score(["A", "B", "C"])
    assert result.forward_passes == 1


def test_probabilities_match_a_hand_computed_renormalized_softmax():
    result = _score(["A", "B", "C"])
    logits = np.array([1.0, 2.0, 0.0])
    expected = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(result.probabilities, expected, rtol=1e-6, atol=1e-7)


def test_option_mass_is_recorded_before_renormalization():
    result = _score(["A", "B", "C"])
    # Full vocabulary softmax: three favoured tokens against 29 at logit -8.
    full = np.full(_FakeModel.VOCAB, -8.0)
    full[10], full[11], full[12] = 1.0, 2.0, 0.0
    p = np.exp(full) / np.exp(full).sum()
    assert result.option_mass == pytest.approx(p[[10, 11, 12]].sum(), rel=1e-6)
    # And it is genuinely below one, so it can distinguish format compliance.
    assert 0.0 < result.option_mass < 1.0


def test_probabilities_still_sum_to_one_after_renormalizing():
    result = _score(["A", "B", "C"])
    assert result.probabilities.sum() == pytest.approx(1.0)


def test_multi_token_candidates_fall_back_to_the_general_path():
    result = _score(["A", "malignant"])
    # No single next-token distribution defines option mass for a multi-token
    # candidate, so it must not be invented.
    assert result.option_mass is None


def test_a_single_candidate_is_certain():
    result = _score(["A"])
    assert result.probabilities.tolist() == pytest.approx([1.0])


def test_ordering_follows_the_requested_candidates():
    result = _score(["C", "B", "A"])
    # C < A < B by construction, so reversing the request reverses the vector.
    assert np.argmax(result.probabilities) == 1


def test_probabilities_survive_options_far_below_the_distribution():
    """The failure that crashed four training rungs.

    A softmax over ~152k logits puts every answer option at exactly zero in
    float32 when the model is placing its mass elsewhere -- the untrained model
    keeps about 0.0017 there in total. Normalizing probabilities directly then
    divides zero by zero, and the NaN propagates into the table's ROC AUC, into
    the mean over tables, and finally into checkpoint selection comparing None
    against a float. Log space renormalizes correctly at any scale.
    """

    class _Underflowing(_FakeModel):
        def __call__(
            self, *args, input_ids=None, attention_mask=None, logits_to_keep=None,
            use_cache=False, return_dict=None,
        ):
            out = super().__call__(*args, input_ids=input_ids,
                                   attention_mask=attention_mask,
                                   logits_to_keep=logits_to_keep,
                                   return_dict=return_dict)
            # Options far below the rest of the vocabulary.
            out.logits[:, :, 10:13] = -200.0
            out.logits[:, :, 11] = -199.0     # B still preferred
            return out

    result = score_values_with_metadata(
        _Underflowing(), _FakeTokenizer(), "prompt", ["A", "B", "C"],
        device=torch.device("cpu"),
    )
    assert not np.isnan(result.probabilities).any()
    assert result.probabilities.sum() == pytest.approx(1.0)
    # The ranking survives even though the absolute mass is negligible.
    assert int(np.argmax(result.probabilities)) == 1
    assert result.option_mass >= 0.0 and not np.isnan(result.option_mass)
