"""Memory-bounded scoring of forced-choice answer continuations."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from tabgym.prompting.prompt_format import PLAIN_FORMATTER, PromptFormatter


@dataclass(frozen=True)
class CandidateScoringResult:
    probabilities: np.ndarray
    prompt_token_count: int
    candidate_token_count: int
    forward_passes: int
    elapsed_seconds: float
    #: Probability the model placed on the declared answer options *before*
    #: renormalizing over them, or None when the candidates are multi-token and
    #: no single next-token distribution defines it.
    #:
    #: Renormalizing is the right way to score a closed answer set, but it hides
    #: whether the model was answering in the required format at all: a model
    #: putting 0.001 of its mass on {A,B,C} and one putting 0.99 there produce
    #: identical vectors afterwards. Keeping this separates "cannot infer the
    #: label" from "cannot follow the format", which are different findings.
    option_mass: float | None = None


def choice_letter_token_ids(tokenizer, choice_letters: list[str]) -> list[int]:
    """Resolve each letter to a single token id. Try the bare letter first, then
    a leading space (many BPE tokenizers put the answer token as ' A')."""
    ids: list[int] = []
    for letter in choice_letters:
        for cand in (letter, f" {letter}"):
            enc = tokenizer.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
                break
        else:
            raise ValueError(f"Answer letter {letter!r} is not a single token for this tokenizer.")
    return ids


@torch.no_grad()
def score_choices(model, tokenizer, prompt: str, choice_letters: list[str], device) -> np.ndarray:
    letter_ids = choice_letter_token_ids(tokenizer, choice_letters)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()} if hasattr(next(iter(inputs.values())), "to") else inputs
    out = model(**inputs, return_dict=True)
    next_logits = out.logits[0, -1, :]                       # (vocab,)
    choice_logits = torch.stack([next_logits[i] for i in letter_ids])   # (n_choices,)
    probs = torch.softmax(choice_logits.float(), dim=-1)
    return probs.cpu().numpy()


@torch.no_grad()
def score_values(model, tokenizer, prompt: str, choice_values: list[str], device,
                 length_normalize: bool = True) -> np.ndarray:
    """Score each candidate class value as a continuation of ``prompt`` (the native
    format for tabular LLMs like TabuLa-8B, which generate the class value rather
    than a letter). For each value we sum the next-token log-probs of its tokens,
    optionally length-normalize (per-token mean, to avoid penalizing longer class
    names), and softmax over candidates.

    Candidates are scored together when the model supports ``logits_to_keep``. This
    bounds the LM-head output to the continuation positions and changes the number of
    forward passes from the number of classes to one.
    """
    return score_values_with_metadata(
        model, tokenizer, prompt, choice_values, device,
        length_normalize=length_normalize,
    ).probabilities


def _sync_device(device) -> None:
    if torch.cuda.is_available() and getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize(device)


def _left_padded_batch(prompt_ids, continuations, pad_token_id, max_length):
    """Stack prompt+candidate sequences, left-padded so every answer ends last."""

    rows = []
    masks = []
    for token_ids in continuations:
        sequence = torch.cat([
            prompt_ids[0], torch.tensor(token_ids, dtype=prompt_ids.dtype)
        ])
        left_padding = max_length - len(sequence)
        rows.append(torch.cat([
            torch.full((left_padding,), pad_token_id, dtype=prompt_ids.dtype), sequence
        ]))
        masks.append(torch.cat([
            torch.zeros(left_padding, dtype=prompt_ids.dtype),
            torch.ones(len(sequence), dtype=prompt_ids.dtype),
        ]))
    return torch.stack(rows), torch.stack(masks)


@torch.no_grad()
def score_values_with_metadata(
    model, tokenizer, prompt: str, choice_values: list[str], device,
    length_normalize: bool = True,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> CandidateScoringResult:
    """Score all class continuations and return reproducibility/runtime metadata."""

    if not choice_values:
        raise ValueError("choice_values cannot be empty")
    prompt_ids = tokenizer(
        formatter.wrap(prompt), return_tensors="pt", add_special_tokens=formatter.add_special_tokens,
    ).input_ids   # (1, P)
    P = prompt_ids.shape[1]
    continuations = [
        tokenizer.encode(formatter.continuation(str(value)), add_special_tokens=False)
        for value in choice_values
    ]
    if any(not token_ids for token_ids in continuations):
        raise ValueError("candidate answer tokenization cannot be empty")
    max_candidate_tokens = max(map(len, continuations))
    pad_token_id = getattr(tokenizer, "pad_token_id", None)

    if max_candidate_tokens == 1:
        # Every candidate is one token, so the whole answer distribution already
        # lives in a single next-token prediction over the prompt. Appending each
        # candidate and re-reading the prompt once per class computes the same
        # numbers C times over: softmax over the candidates' log-probs is exactly
        # the full softmax restricted to them and renormalized. Length
        # normalization divides by one here, so this is identical, not an
        # approximation.
        _sync_device(device)
        started = perf_counter()
        ids = prompt_ids.to(device)
        try:
            # No later call reads a cache of this pass. A cache also makes the
            # model build a dense mask over the whole prompt.
            logits = model(
                input_ids=ids, logits_to_keep=1, use_cache=False, return_dict=True,
            ).logits[0, -1]
        except TypeError:
            logits = model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1]
        # Log space throughout. Normalizing probabilities directly underflows: a
        # float32 softmax over ~152k logits can put every answer option at
        # exactly zero (the untrained model places about 0.0017 of its mass there
        # in total), and renormalizing then divides zero by zero. The NaN would
        # reach the table's ROC AUC and crash checkpoint selection.
        logp = torch.log_softmax(logits.float(), dim=-1)
        candidate_ids = [token_ids[0] for token_ids in continuations]
        selected = logp[candidate_ids]
        mass = float(torch.exp(torch.logsumexp(selected, dim=-1)).item())
        probs = torch.softmax(selected, dim=-1)
        _sync_device(device)
        return CandidateScoringResult(
            probabilities=probs.detach().cpu().numpy(),
            prompt_token_count=P,
            candidate_token_count=len(continuations),
            forward_passes=1,
            elapsed_seconds=perf_counter() - started,
            option_mass=mass,
        )

    def sequential_scores() -> list[float]:
        result = []
        for token_ids in continuations:
            value_tensor = torch.tensor([token_ids], dtype=prompt_ids.dtype)
            full = torch.cat([prompt_ids, value_tensor], dim=1).to(device)
            logits = model(full, return_dict=True).logits[0]
            logp = torch.log_softmax(logits.float(), dim=-1)
            total = sum(
                logp[P - 1 + offset, token_id].item()
                for offset, token_id in enumerate(token_ids)
            )
            result.append(total / len(token_ids) if length_normalize else total)
        return result

    def batched_scores() -> list[float]:
        """One left-padded forward pass over every candidate continuation."""

        input_ids, attention_mask = _left_padded_batch(
            prompt_ids, continuations, pad_token_id, P + max_candidate_tokens
        )
        logits = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            logits_to_keep=max_candidate_tokens + 1,
            return_dict=True,
        ).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        result = []
        for index, token_ids in enumerate(continuations):
            first_row = max_candidate_tokens - len(token_ids)
            values = [
                logp[index, first_row + offset, token_id]
                for offset, token_id in enumerate(token_ids)
            ]
            score = torch.stack(values).sum().item()
            result.append(score / len(token_ids) if length_normalize else score)
        return result

    _sync_device(device)
    started = perf_counter()
    if pad_token_id is None:
        scores, forward_passes = sequential_scores(), len(continuations)
    else:
        try:
            scores, forward_passes = batched_scores(), 1
        except TypeError:
            # Older model implementations do not expose logits_to_keep. The
            # sequential path stays memory-safe instead of projecting every full
            # prompt as one large batch.
            scores, forward_passes = sequential_scores(), len(continuations)
    _sync_device(device)
    elapsed = perf_counter() - started
    probs = torch.softmax(torch.tensor(scores), dim=-1)
    return CandidateScoringResult(
        probabilities=probs.numpy(),
        prompt_token_count=P,
        candidate_token_count=sum(map(len, continuations)),
        forward_passes=forward_passes,
        elapsed_seconds=elapsed,
    )


@torch.no_grad()
def score_last_position_batch(
    model, encoded: dict, candidate_ids: list[list[int]], prompt_lengths: list[int], device,
) -> list[CandidateScoringResult]:
    """Score single-token candidates at the last position of a left-padded batch.

    One forward pass gives the next-token distribution of each row. The
    function restricts it to the row's candidate ids, renormalizes it and keeps
    the mass that the model put on the candidates before the renormalization.
    """

    _sync_device(device)
    started = perf_counter()
    try:
        logits = model(**encoded, logits_to_keep=1, use_cache=False, return_dict=True).logits[:, -1]
    except TypeError:
        logits = model(**encoded, use_cache=False, return_dict=True).logits[:, -1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    results = []
    for index, (ids, length) in enumerate(zip(candidate_ids, prompt_lengths, strict=True)):
        selected = logp[index, ids]
        results.append((
            torch.softmax(selected, dim=-1).detach().cpu().numpy(),
            int(length), len(ids),
            float(torch.exp(torch.logsumexp(selected, dim=-1)).item()),
        ))
    _sync_device(device)
    elapsed_per_prompt = (perf_counter() - started) / len(candidate_ids)
    return [
        CandidateScoringResult(
            probabilities=probabilities,
            prompt_token_count=prompt_length,
            candidate_token_count=candidate_count,
            forward_passes=1,
            elapsed_seconds=elapsed_per_prompt,
            option_mass=option_mass,
        )
        for probabilities, prompt_length, candidate_count, option_mass in results
    ]


@torch.no_grad()
def score_single_token_values_batch(
    model, tokenizer, prompts: list[str], choice_values: list[list[str]], device,
    formatter: PromptFormatter = PLAIN_FORMATTER,
) -> list[CandidateScoringResult]:
    """Exactly score batches whose candidate answers are all one token.

    Left padding keeps every prompt's answer position at the final sequence
    position, so one forward pass produces the same restricted next-token
    distributions as independent calls to :func:`score_values_with_metadata`.
    Multi-token candidates are rejected explicitly rather than approximated.
    """

    if not prompts or len(prompts) != len(choice_values):
        raise ValueError("prompts and choice_values must be non-empty and aligned")
    continuations = [
        [tokenizer.encode(formatter.continuation(str(value)), add_special_tokens=False) for value in values]
        for values in choice_values
    ]
    if any(not values for values in continuations):
        raise ValueError("choice_values cannot be empty")
    if any(len(tokens) != 1 for values in continuations for tokens in values):
        raise ValueError("batched scoring requires single-token candidates")
    if getattr(tokenizer, "pad_token_id", None) is None:
        raise ValueError("batched scoring requires a pad token")

    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    wrapped = [formatter.wrap(prompt) for prompt in prompts]
    try:
        encoded = tokenizer(
            wrapped, return_tensors="pt", padding=True, add_special_tokens=formatter.add_special_tokens,
        )
    finally:
        tokenizer.padding_side = original_padding_side
    encoded = {key: value.to(device) for key, value in encoded.items()}
    attention_mask = encoded.get("attention_mask")
    prompt_lengths = (
        attention_mask.sum(dim=1).tolist()
        if attention_mask is not None
        else [encoded["input_ids"].shape[1]] * len(prompts)
    )

    candidate_ids = [[tokens[0] for tokens in values] for values in continuations]
    return score_last_position_batch(model, encoded, candidate_ids, prompt_lengths, device)


def _next_token_log_probabilities(model, **inputs):
    """The next-token log-probabilities at the last position of a batch of one row, and the model output."""

    try:
        output = model(**inputs, logits_to_keep=1, return_dict=True)
    except TypeError:
        output = model(**inputs, return_dict=True)
    return torch.log_softmax(output.logits[0, -1].float(), dim=-1), output


@torch.no_grad()
def score_token_sequences(
    model, prompt_ids: list[int], sequences: list[tuple[int, ...]], device,
    *, reuse_cache: bool = True,
) -> CandidateScoringResult:
    """Score token sequences as continuations of one prompt, by their joint probability.

    The function reads one next-token distribution for each distinct proper
    prefix of the sequences: the end of the prompt, and then each prefix. With
    one-token sequences this is one forward pass. With longer sequences and
    ``reuse_cache``, the prompt goes through the model one time, and each
    prefix continues from a copy of the prompt's cache. Without
    ``reuse_cache``, each prefix is a full forward pass of the prompt and the
    prefix. No sequence can be a prefix of another sequence.

    ``probabilities`` are the joint probabilities renormalized over the
    sequences, and ``option_mass`` is their sum before that.
    """

    import copy

    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("each scored sequence needs one token or more")
    if len(set(sequences)) != len(sequences):
        raise ValueError("the scored sequences must be distinct")
    complete = set(sequences)
    if any(sequence[:end] in complete for sequence in sequences for end in range(1, len(sequence))):
        raise ValueError("a scored sequence cannot be a prefix of another scored sequence")
    following: dict[tuple[int, ...], list[int]] = {}
    for sequence in sequences:
        for end in range(len(sequence)):
            tokens = following.setdefault(sequence[:end], [])
            if sequence[end] not in tokens:
                tokens.append(sequence[end])
    prefixes = sorted((prefix for prefix in following if prefix), key=lambda prefix: (len(prefix), prefix))

    _sync_device(device)
    started = perf_counter()
    prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    cached = bool(prefixes) and reuse_cache
    log_probabilities, output = _next_token_log_probabilities(model, input_ids=prompt, use_cache=cached)
    scores = {(): {token: float(log_probabilities[token]) for token in following[()]}}
    past = output.past_key_values if cached else None
    del output
    for prefix in prefixes:
        step = torch.tensor([list(prefix)], dtype=torch.long, device=device)
        if cached:
            mask = torch.ones((1, prompt.shape[1] + len(prefix)), dtype=torch.long, device=device)
            log_probabilities, _ = _next_token_log_probabilities(
                model, input_ids=step, attention_mask=mask,
                past_key_values=copy.deepcopy(past), use_cache=True,
            )
        else:
            log_probabilities, _ = _next_token_log_probabilities(
                model, input_ids=torch.cat([prompt, step], dim=1), use_cache=False,
            )
        scores[prefix] = {token: float(log_probabilities[token]) for token in following[prefix]}
    del past
    joint = torch.tensor([
        sum(scores[sequence[:end]][sequence[end]] for end in range(len(sequence)))
        for sequence in sequences
    ], dtype=torch.float64)
    _sync_device(device)
    return CandidateScoringResult(
        probabilities=torch.softmax(joint, dim=-1).numpy(),
        prompt_token_count=int(prompt.shape[1]),
        candidate_token_count=sum(map(len, sequences)),
        forward_passes=1 + len(prefixes),
        elapsed_seconds=perf_counter() - started,
        option_mass=float(torch.exp(torch.logsumexp(joint, dim=-1)).item()),
    )
