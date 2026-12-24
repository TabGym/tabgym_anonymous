"""Classification scoring of shared-support episodes by forking the model state at the shared prefix.

The episodes of one shared support set (``EvaluationSamplingConfig.shared_support_sets``)
have prompts that are equal up to the query part (``vllm_scoring.QUERY_MARKER``).
This scorer runs the shared prefix once, keeps its cache (the key and value
states of the attention layers, and the conv and recurrent states of the
Qwen3.5 DeltaNet layers), and runs each query suffix from a copy of that
state. vLLM caches the DeltaNet state only at multiples of its 528-token
block, so there each query computes up to 528 prefix tokens again; here a
query computes only its own tokens.

The suffixes of one batch are padded on the right. Every layer is causal, so
the logits at the last real token of a suffix do not depend on the pads. The
scorer reads the log-probabilities of the candidate answer tokens there (a
log-softmax over the whole vocabulary, as vLLM's ``raw_logprobs``) and builds
the rows with ``task_metrics._classification_prediction``, as
``VllmScorer`` does, so the rows of the two engines have one format.

It needs the fla and causal-conv1d kernels (the Qwen3.5 venv). It scores
classification episodes and the expected_bin readout of bins100 regression
episodes: after a query's suffix, it reads the first bin token, and from
copies of that state the second, in one batched step.
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from tabgym.benchmark.vllm_scoring import split_query

#: Prefix tokens per forward pass of the prefill. The causal mask of one pass
#: holds PREFILL_CHUNK x (cached + PREFILL_CHUNK) entries: about 8 GiB for a
#: 262,000-token prompt at 8192, which a 27B on a 96 GB card does not have
#: free. TABGYM_FORK_PREFILL_CHUNK sets a smaller chunk (2048: about 2 GiB);
#: the scores do not change beyond rounding.
PREFILL_CHUNK = int(os.environ.get("TABGYM_FORK_PREFILL_CHUNK", "8192"))
#: Placement of the model over two or more GPUs of the process: ``balanced`` (an equal
#: share of the layers on each visible GPU) or ``0:24GiB,1:44GiB`` (``tabgym.core.model_split``).
#: Unset, the model is on one GPU. The placement does not enter ``evaluation_id``.
EVAL_SPLIT_ENV = "TABGYM_EVAL_SPLIT_MAX_MEMORY"
#: The largest number of query suffixes in one forward pass.
MAX_BATCH = 32


#: One log line per process when ``grouped_sdpa`` first falls back to the blockwise attention.
_BLOCKWISE_LOGGED: list = []
#: Keys per block of the blockwise attention, and the shortest cache for which ``grouped_sdpa`` falls back to it.
ATTENTION_BLOCK = 16384
BLOCKWISE_FROM_KEYS = 32768
#: Largest block of float32 scores of the blockwise attention (query rows x keys x key/value heads).
ATTENTION_SCORE_BYTES = 1 << 30


def blockwise_attention(query, key, value, mask, scaling=None, block=ATTENTION_BLOCK, score_bytes=None):
    """Grouped-query attention in blocks of keys and slices of query rows, with a running softmax.

    ``query`` is (batch, heads, q, width), ``key`` and ``value`` (batch,
    kv_heads, keys, width), ``mask`` (batch or 1, 1, q, keys), boolean (True
    attends) or additive. The query heads of each key/value head go into the
    query length, so the keys and values are never copied per query head. The
    query rows go in slices so that one block of float32 scores holds at most
    ``score_bytes`` (ATTENTION_SCORE_BYTES); the memory thus does not grow with
    the query or the cache length. The sums are in float32. Returns (batch, q,
    heads, width) in the query's dtype.
    """

    import torch

    batch, heads, length, width = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    groups = heads // kv_heads
    rows = groups * length
    budget = ATTENTION_SCORE_BYTES if score_bytes is None else score_bytes
    step = max(1, budget // (4 * batch * kv_heads * min(block, keys)))
    folded = query.reshape(batch, kv_heads, rows, width)
    # Row r of the folded query is query token r % length of query head (r // length) of its group.
    tokens = torch.arange(rows, device=query.device) % length
    scale = scaling if scaling is not None else width ** -0.5
    output = torch.empty((batch, kv_heads, rows, width), dtype=query.dtype, device=query.device)
    for top in range(0, rows, step):
        bottom = min(top + step, rows)
        part_query = folded[:, :, top:bottom].float() * scale
        part_tokens = tokens[top:bottom]
        running_max = torch.full((batch, kv_heads, bottom - top, 1), float("-inf"), device=query.device)
        running_sum = torch.zeros((batch, kv_heads, bottom - top, 1), device=query.device)
        total = torch.zeros((batch, kv_heads, bottom - top, width), device=query.device)
        for first in range(0, keys, block):
            last = min(first + block, keys)
            scores = part_query @ key[:, :, first:last].float().transpose(-1, -2)
            part = mask[:, :, part_tokens, first:last]
            scores = scores.masked_fill(~part, float("-inf")) if part.dtype == torch.bool else scores + part.float()
            block_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
            base = torch.where(torch.isinf(block_max), torch.zeros_like(block_max), block_max)
            weights = torch.exp(scores - base)
            correction = torch.exp(running_max - base)
            running_sum = running_sum * correction + weights.sum(-1, keepdim=True)
            total = total * correction + weights @ value[:, :, first:last].float()
            running_max = block_max
            del scores, weights
        output[:, :, top:bottom] = (total / running_sum.clamp_min(torch.finfo(torch.float32).tiny)).to(query.dtype)
    return output.reshape(batch, heads, length, width).transpose(1, 2).contiguous()


def grouped_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """The attention of the fork scorer: the Transformers SDPA path, blockwise where that runs out of memory.

    With an attention mask, the SDPA path of Transformers copies the key and
    value heads to every query head (``repeat_kv``), and SDPA can fall back to
    its math kernel, which holds the full (q x heads x keys) score matrix: for
    the 27B at 262,000 cached tokens about 8 GiB in one full-attention layer of
    a per-query pass, more than a 96 GB card has free. When a masked
    grouped-query pass over at least BLOCKWISE_FROM_KEYS cached tokens raises
    a CUDA out-of-memory error, the call runs again as ``blockwise_attention``,
    whose memory does not grow with the cache (about 2 GiB) but which is about
    ten times slower. Every pass that fits keeps the Transformers path. The
    result is the same attention up to float rounding.
    """

    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    groups = getattr(module, "num_key_value_groups", 1)
    fallback = (groups > 1 and attention_mask is not None and attention_mask.dim() == 4
                and attention_mask.shape[1] == 1 and not dropout and kwargs.get("position_bias") is None
                and query.shape[1] == key.shape[1] * groups and key.shape[2] >= BLOCKWISE_FROM_KEYS)
    try:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kwargs)
    except torch.OutOfMemoryError:
        if not fallback:
            raise
    torch.cuda.empty_cache()
    if not _BLOCKWISE_LOGGED:
        _BLOCKWISE_LOGGED.append(True)
        print(f"grouped_sdpa: out of memory over {key.shape[2]} cached keys and {query.shape[2]} query tokens; "
              "blockwise attention for this and later passes that run out of memory", flush=True)
    return blockwise_attention(query, key, value, attention_mask, scaling), None


def _roomy_update(layer, key_states, value_states, *args, **kwargs):
    """``DynamicLayer.update`` that writes the new states into the spare room of the layer's buffers.

    The buffers hold the cached states and room after them (``make_roomy``).
    The layer's ``keys`` and ``values`` are views of the filled part, so an
    append copies only the new tokens. Without room for them, or for another
    batch size, the layer goes back to concatenation.
    """

    import torch

    keys, values = layer._tabgym_room
    start, count = layer._tabgym_length, key_states.shape[-2]
    if start + count > keys.shape[-2] or key_states.shape[0] != keys.shape[0]:
        del layer._tabgym_room
        layer.keys = torch.cat([keys[..., :start, :].expand(key_states.shape[0], -1, -1, -1), key_states], dim=-2)
        layer.values = torch.cat([values[..., :start, :].expand(key_states.shape[0], -1, -1, -1), value_states],
                                 dim=-2)
        return layer.keys, layer.values
    keys[..., start:start + count, :] = key_states
    values[..., start:start + count, :] = value_states
    layer._tabgym_length = start + count
    layer.keys, layer.values = keys[..., :start + count, :], values[..., :start + count, :]
    return layer.keys, layer.values


_ROOMY_CLASSES: dict[type, type] = {}


def _roomy_class(cls: type) -> type:
    """``cls`` with ``update`` through ``_roomy_update`` while the layer has room.

    A subclass, not a bound method on the layer: a method bound to the layer
    is a reference cycle, and the cached states of each prefix would stay on
    the card until the garbage collector runs.
    """

    if cls not in _ROOMY_CLASSES:
        def update(self, key_states, value_states, *args, **kwargs):
            if "_tabgym_room" in self.__dict__:
                return _roomy_update(self, key_states, value_states, *args, **kwargs)
            return cls.update(self, key_states, value_states, *args, **kwargs)

        _ROOMY_CLASSES[cls] = type(f"Roomy{cls.__name__}", (cls,), {"update": update})
    return _ROOMY_CLASSES[cls]


def make_roomy(cache: Any, capacity: int) -> None:
    """Move the key and value states of ``cache`` into buffers of ``capacity`` tokens.

    A cache layer of transformers appends by concatenation, so each append
    copies all the states. For a 27B prefix of 262,000 tokens the states are
    16 GiB, and a query that forks the prefix would hold a second copy and a
    third (the read of the second bin digit). In the buffers, a fork of one
    row writes its tokens after the prefix and copies nothing (``fork_cache``).
    A layer that has buffers of fewer than ``capacity`` tokens gets larger
    buffers with the same cached states; a layer with enough room stays as it is.
    """

    import torch

    for layer in cache.layers:
        keys = getattr(layer, "keys", None)
        if keys is None or not keys.numel():
            continue
        roomy = "_tabgym_room" in layer.__dict__
        if roomy and layer._tabgym_room[0].shape[-2] >= capacity:
            continue
        length = layer._tabgym_length if roomy else keys.shape[-2]
        shape = (*keys.shape[:-2], max(capacity, length), keys.shape[-1])
        room = (torch.empty(shape, dtype=keys.dtype, device=keys.device),
                torch.empty(shape, dtype=keys.dtype, device=keys.device))
        room[0][..., :length, :] = keys[..., :length, :]
        room[1][..., :length, :] = layer.values[..., :length, :]
        layer._tabgym_room, layer._tabgym_length = room, length
        layer.keys, layer.values = room[0][..., :length, :], room[1][..., :length, :]
        if type(layer) not in _ROOMY_CLASSES.values():
            layer.__class__ = _roomy_class(type(layer))


def fork_cache(cache: Any, batch: int) -> Any:
    """A copy of ``cache`` for ``batch`` continuations of its single sequence.

    The conv and recurrent states of a DeltaNet layer are written in place by
    the next forward, so the copy owns them (expanded to ``batch`` rows). The
    key and value states of an attention layer grow by concatenation into new
    tensors, so the copy shares them as expanded views. A copy of one row of a
    cache with room (``make_roomy``) shares the buffers and writes its tokens
    after the states of ``cache``; only one such copy may run at a time, and a
    later copy writes over the tokens of an earlier one.
    """

    forked = copy.copy(cache)
    forked.layers = []
    for layer in cache.layers:
        new = copy.copy(layer)
        if hasattr(layer, "conv_states"):
            new.conv_states = {i: (s.expand(batch, *s.shape[1:]).clone() if s is not None else None)
                               for i, s in layer.conv_states.items()}
            new.recurrent_states = {i: (s.expand(batch, *s.shape[1:]).clone() if s is not None else None)
                                    for i, s in layer.recurrent_states.items()}
            for name in ("is_conv_states_initialized", "is_recurrent_states_initialized",
                         "has_previous_state", "conv_kernel_size"):
                if hasattr(layer, name):
                    setattr(new, name, dict(getattr(layer, name)))
        if getattr(layer, "keys", None) is not None and getattr(layer, "keys").numel():
            if not ("_tabgym_room" in layer.__dict__ and batch == 1):
                for name in ("_tabgym_room", "_tabgym_length"):
                    new.__dict__.pop(name, None)
                new.keys = layer.keys.expand(batch, *layer.keys.shape[1:])
                new.values = layer.values.expand(batch, *layer.values.shape[1:])
        forked.layers.append(new)
    return forked


class ForkScorer:
    """Score classification episodes, one shared-prefix forward per support set."""

    def __init__(self, model: str, revision: str | None, *, adapter: str | Path | None = None,
                 merge_adapter: bool = True, device: str = "cuda", kv_budget_gib: float | None = None,
                 image_text: bool | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        from tabgym.benchmark.job import uses_image_text_class

        from transformers import AttentionInterface

        # The fork scorer's process only: masked passes over a long cache keep the key/value heads unexpanded.
        AttentionInterface.register("sdpa", grouped_sdpa)
        # A full-finetune checkpoint is a local path that does not name its family,
        # so the caller gives the class of the base model.
        if image_text is None:
            image_text = uses_image_text_class(model)
        cls = AutoModelForImageTextToText if image_text else AutoModelForCausalLM
        from tabgym.core.model_split import placement, set_device_per_layer

        split = os.environ.get(EVAL_SPLIT_ENV, "").strip()
        where = placement(split) if split else {"device_map": device}
        loaded = cls.from_pretrained(model, revision=revision, dtype=torch.bfloat16,
                                     attn_implementation="sdpa", **where)
        if adapter is not None:
            from peft import PeftModel

            loaded = PeftModel.from_pretrained(loaded, str(adapter))
            if merge_adapter:
                loaded = loaded.merge_and_unload()
        loaded.eval()
        set_device_per_layer(loaded)
        self.model = loaded
        inner = loaded.get_base_model() if hasattr(loaded, "get_base_model") else loaded
        self.text = inner.model.language_model if hasattr(inner.model, "language_model") else inner.model
        self.lm_head = inner.lm_head
        config = self.text.config
        heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        #: Bytes of key and value states per token on each GPU, over the attention layers on that GPU (bf16).
        self.kv_bytes_per_token = {}
        for layer, kind in zip(self.text.layers, config.layer_types):
            if kind == "full_attention":
                where = next(layer.parameters()).device
                self.kv_bytes_per_token[where] = self.kv_bytes_per_token.get(where, 0) + 2 * heads * head_dim * 2
        #: The GPU of the embeddings, where the token ids go.
        self.device = next(self.text.parameters()).device
        #: The GPU of the output head, where the last hidden states go.
        self.head_device = self.lm_head.weight.device
        if kv_budget_gib is None:
            self.kv_budget = {where: 0.5 * torch.cuda.mem_get_info(where)[0] for where in self.kv_bytes_per_token}
        else:
            self.kv_budget = {where: kv_budget_gib * 2**30 for where in self.kv_bytes_per_token}
        #: The prefix and the cache of the last ``prefix_cache`` call.
        self._held_prefix: tuple[tuple[int, ...], Any] | None = None

    def _run(self, input_ids, cache):
        import torch

        with torch.inference_mode():
            out = self.text(input_ids=input_ids, past_key_values=cache, use_cache=True)
        return out.last_hidden_state

    def prefill(self, ids: Sequence[int], room: int = 0):
        """The cache after the prefix ``ids``, run in chunks of PREFILL_CHUNK tokens.

        The key and value states are in buffers with room for ``room`` more
        tokens (``make_roomy``), so the chunks and a fork of one row copy no
        cached state.
        """

        import torch
        from transformers import DynamicCache

        cache = DynamicCache(config=self.text.config)
        tensor = torch.tensor([list(ids)], device=self.device)
        for start in range(0, tensor.shape[1], PREFILL_CHUNK):
            self._run(tensor[:, start:start + PREFILL_CHUNK], cache)
            if start == 0:
                with torch.inference_mode():
                    make_roomy(cache, tensor.shape[1] + room)
        return cache

    def prefix_cache(self, ids: Sequence[int], room: int = 0):
        """The cache after the prefix ``ids``, kept from the last call when it had the same prefix.

        The evaluation scores a dataset in chunks of a few queries, and the
        queries of one support set can go to two or more chunks. The scorer keeps
        the cache of the last prefix, so a chunk does not run the prefix again:
        for a 244,000-token prefix of the 9B, the prefill takes minutes. A fork
        does not change the kept cache (``fork_cache``). A new prefix releases
        the kept cache before its prefill, so the card holds one prefix cache.
        """

        key = tuple(ids)
        held = getattr(self, "_held_prefix", None)
        if held is not None and held[0] == key:
            make_roomy(held[1], len(key) + room)
            return held[1]
        self._held_prefix = held = None
        cache = self.prefill(ids, room=room)
        self._held_prefix = (key, cache)
        return cache

    def _rows(self, tokens: int) -> int:
        """The number of rows of one forward pass, when each row copies the key and value states of ``tokens`` tokens.

        A pass of two or more rows copies the cached states for each row. On
        each GPU the copies get at most half of the memory that is free now
        (the prefix cache of a long prompt is already on the card), and at most
        ``kv_budget``. One row copies nothing (``make_roomy``).
        """

        import torch

        rows = MAX_BATCH
        for where, per_token in self.kv_bytes_per_token.items():
            free, _ = torch.cuda.mem_get_info(where)
            free += torch.cuda.memory_reserved(where) - torch.cuda.memory_allocated(where)
            rows = min(rows, int(min(self.kv_budget[where], 0.5 * free) // max(tokens * per_token, 1)))
        return max(1, rows)

    def suffix_logprobs(self, cache, prefix_length: int, suffixes: Sequence[Sequence[int]],
                        candidates: Sequence[Sequence[int]]) -> list[np.ndarray]:
        """The log-probabilities of each suffix's candidate tokens after its last token."""

        import torch

        longest = max(len(s) for s in suffixes)
        batch = self._rows(prefix_length + longest)
        results: list[np.ndarray] = []
        for start in range(0, len(suffixes), batch):
            rows = suffixes[start:start + batch]
            width = max(len(s) for s in rows)
            ids = torch.zeros((len(rows), width), dtype=torch.long, device=self.device)
            for i, s in enumerate(rows):
                ids[i, :len(s)] = torch.tensor(list(s), device=self.device)
            hidden = self._run(ids, fork_cache(cache, len(rows))).to(self.head_device)
            last = torch.tensor([len(s) - 1 for s in rows], device=self.head_device)
            with torch.inference_mode():
                logits = self.lm_head(hidden[torch.arange(len(rows), device=self.head_device), last]).float()
                logprobs = torch.log_softmax(logits, dim=-1)
            for i, choices in enumerate(candidates[start:start + batch]):
                results.append(logprobs[i, list(choices)].cpu().numpy().astype(np.float64))
        return results

    def full_logprobs(self, ids: Sequence[int], choices: Sequence[int]) -> np.ndarray:
        """The candidate log-probabilities after a whole prompt, with no fork (for checks)."""

        cache = self.prefill(ids[:-1])
        return self.suffix_logprobs(cache, len(ids) - 1, [ids[-1:]], [choices])[0]

    def bin_distributions(self, cache, prefix_length: int, suffix: Sequence[int],
                          prefixes, following) -> dict[tuple[int, ...], dict[int, float]]:
        """The next-token log-probabilities after each bin-string prefix of one query (expected_bin).

        The suffix runs alone (no padding) and in chunks of PREFILL_CHUNK tokens,
        so the state after its last token is exact; the reads after each first
        bin token then run from copies of that state, as many in one pass as the
        key and value memory allows.
        """

        import torch

        if any(len(prefix) > 1 for prefix in prefixes):
            raise ValueError("the fork scorer reads bin strings of at most two tokens")
        branch = fork_cache(cache, 1)
        # A long query part (a wide row) runs in chunks, as the prefix does, so that no
        # pass holds a (suffix x cache) mask and scores; the state after the last token is the same.
        tokens = torch.tensor([list(suffix)], device=self.device)
        for start in range(0, tokens.shape[1], PREFILL_CHUNK):
            hidden = self._run(tokens[:, start:start + PREFILL_CHUNK], branch)
        with torch.inference_mode():
            first = torch.log_softmax(self.lm_head(hidden[0, -1].to(self.head_device)).float(), dim=-1)
        distributions = {(): {t: float(first[t]) for t in following[()]}}
        seconds_level = [prefix for prefix in prefixes if len(prefix) == 1]
        batch = self._rows(prefix_length + len(suffix) + 1)
        for start in range(0, len(seconds_level), batch):
            rows = seconds_level[start:start + batch]
            ids = torch.tensor([[prefix[0]] for prefix in rows], device=self.device)
            hidden = self._run(ids, fork_cache(branch, len(rows)))
            with torch.inference_mode():
                logprobs = torch.log_softmax(self.lm_head(hidden[:, 0].to(self.head_device)).float(), dim=-1)
            for j, prefix in enumerate(rows):
                distributions[prefix] = {t: float(logprobs[j, t]) for t in following[prefix]}
        return distributions

    def predict(self, tokenizer: Any, examples: Sequence[Any], formatter: Any) -> list[dict[str, Any]]:
        """Prediction rows of ``examples``, in input order.

        Classification episodes get the candidate-token probabilities, and
        bins100 regression episodes the expected_bin readout; the scorer refuses
        any other episode. Consecutive examples with one prefix share its
        forward. A prefix whose separate tokenization differs from the whole
        prompt's (checked on one prompt per prefix) is scored prompt by prompt,
        with the last token of the whole ids as the suffix.
        """

        from tabgym.benchmark.task_metrics import _answer_symbols, _classification_prediction
        from tabgym.benchmark.vllm_scoring import bin_token_tree, expected_bin_row
        from tabgym.core.inference import CandidateScoringResult
        from tabgym.core.targets import TaskType, bin_centres, is_bin_transform

        special = formatter.add_special_tokens
        encoded: dict[str, list[int]] = {}

        def encode(text: str) -> list[int]:
            if text not in encoded:
                encoded[text] = tokenizer.encode(formatter.continuation(text), add_special_tokens=False)
            return encoded[text]

        kinds, choices = [], []
        for example in examples:
            if example.source_episode.task_type == TaskType.CLASSIFICATION:
                ids = [encode(str(v)) for v in _answer_symbols(example)]
                if any(len(token_ids) != 1 for token_ids in ids):
                    raise ValueError("the fork scorer scores single-token answers only")
                kinds.append("classification")
                choices.append([token_ids[0] for token_ids in ids])
            elif is_bin_transform(example.answer_transform):
                kinds.append("bins100")
                choices.append(None)
            else:
                raise ValueError("the fork scorer scores classification and bin-ruler regression episodes only")
        tree = bin_token_tree(encode) if "bins100" in kinds else None
        # Each bin ruler has its own centres (tabgym.core.targets.BIN_TRANSFORMS).
        centres = {example.answer_transform: bin_centres(example.answer_transform)
                   for example in examples if is_bin_transform(example.answer_transform)}

        texts = [formatter.wrap(example.prompt) for example in examples]
        groups: list[tuple[str, list[int]]] = []
        for index, text in enumerate(texts):
            head, marker, _ = split_query(text)
            key = head if marker else f"\0whole{index}"
            if groups and groups[-1][0] == key:
                groups[-1][1].append(index)
            else:
                groups.append((key, [index]))

        rows: list[dict[str, Any] | None] = [None] * len(examples)

        def score(prefix: list[int], members: list[int], suffixes: list[list[int]]) -> None:
            started = perf_counter()
            # Room for the longest query and the two bin tokens after it.
            cache = self.prefix_cache(prefix, room=max(len(suffix) for suffix in suffixes) + 2)
            plain = [(i, s) for i, s in zip(members, suffixes) if kinds[i] == "classification"]
            outputs = self.suffix_logprobs(cache, len(prefix), [s for _, s in plain],
                                           [choices[i] for i, _ in plain]) if plain else []
            bins = {i: self.bin_distributions(cache, len(prefix), s, tree[2], tree[3])
                    for i, s in zip(members, suffixes) if kinds[i] == "bins100"}
            seconds = (perf_counter() - started) / len(members)
            for (i, suffix), selected in zip(plain, outputs):
                rows[i] = self._row(examples[i], selected, len(prefix) + len(suffix), len(choices[i]),
                                    seconds, CandidateScoringResult, _classification_prediction)
            for i, suffix in zip(members, suffixes):
                if i in bins:
                    candidates, token_ids, _, _ = tree
                    rows[i] = expected_bin_row(examples[i], len(prefix) + len(suffix), bins[i],
                                               token_ids, candidates,
                                               centres[examples[i].answer_transform], seconds)
            del cache

        for key, members in groups:
            whole_first = list(tokenizer(texts[members[0]], add_special_tokens=special).input_ids)
            fork = not key.startswith("\0whole")
            if fork:
                prefix = list(tokenizer(key, add_special_tokens=special).input_ids)
                suffixes = [list(tokenizer("".join(split_query(texts[i])[1:]),
                                           add_special_tokens=False).input_ids) for i in members]
                fork = prefix + suffixes[0] == whole_first
            if fork:
                score(prefix, members, suffixes)
                continue
            for i in members:
                whole = list(tokenizer(texts[i], add_special_tokens=special).input_ids)
                score(whole[:-1], [i], [whole[-1:]])
        return rows  # type: ignore[return-value]

    @staticmethod
    def _row(example, selected, prompt_tokens, candidate_count, seconds, result_cls, build):
        top = selected.max()
        weights = np.exp(selected - top)
        return build(example, result_cls(
            probabilities=weights / weights.sum(),
            prompt_token_count=prompt_tokens,
            candidate_token_count=candidate_count,
            forward_passes=1,
            elapsed_seconds=seconds,
            option_mass=float(math.exp(top) * weights.sum()),
        ))
