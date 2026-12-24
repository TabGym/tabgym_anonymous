"""The sole adapter between TabGym contracts and TRL trainer APIs."""

from __future__ import annotations

import inspect
import math
import os
import random
from typing import Any
from collections.abc import Callable, Sequence

from tabgym.core.config import AdapterConfig, GRPOStageConfig, SFTStageConfig
from tabgym.core.sliding_flex_attention import resolve_attn_implementation
from tabgym.post_training.distributed import is_main_process, resolve_gradient_accumulation, world_size
from tabgym.post_training.latent import LATENT_MASK_KEY
from tabgym.post_training.wsd_schedule import WSD_S, wsd_s_trainer_class


def expand_sparse_answers(feature: dict[str, Any]) -> dict[str, Any]:
    """The full row of a sparse row (``records._compact``); any other row as it is."""

    if "answer_positions" not in feature:
        return feature
    import numpy as np

    row = {key: value for key, value in feature.items() if key not in ("answer_positions", "answer_weights")}
    ids = np.asarray(feature["input_ids"], dtype=np.int64)
    positions = np.asarray(feature["answer_positions"], dtype=np.int64)
    labels = np.full(len(ids), -100, dtype=np.int64)
    labels[positions] = ids[positions]
    weights = np.zeros(len(ids), dtype=np.float32)
    weights[positions] = np.asarray(feature["answer_weights"], dtype=np.float32)
    row.update(attention_mask=np.ones(len(ids), dtype=np.int64), labels=labels, loss_weights=weights)
    return row


class AnswerOnlyDataCollator:
    """Pad pretokenized examples without replacing their explicit label masks."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        # The examples come pretokenized, so the fast-tokenizer advice to call __call__ does not apply.
        if hasattr(tokenizer, "deprecation_warnings"):
            tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        features = [expand_sparse_answers(feature) for feature in features]
        labels = [feature["labels"] for feature in features]
        model_features = [
            {key: value for key, value in feature.items() if key not in _NON_MODEL_KEYS}
            for feature in features
        ]
        batch = self.tokenizer.pad(model_features, padding=True, return_tensors="pt")
        width = int(batch["input_ids"].shape[1])
        left = self.tokenizer.padding_side == "left"

        def padded(rows, fill, dtype, name):
            out = torch.full((len(rows), width), fill, dtype=dtype)
            for row, values in enumerate(rows):
                if len(values) != len(labels[row]):
                    raise ValueError(f"{name} and labels differ in length")
                start = width - len(values) if left else 0
                out[row, start:start + len(values)] = torch.tensor(values, dtype=dtype)
            return out

        batch["labels"] = padded(labels, -100, torch.long, "labels")
        if any("loss_weights" in feature for feature in features):
            if not all("loss_weights" in feature for feature in features):
                raise ValueError("cannot mix weighted and unweighted examples")
            batch["loss_weights"] = padded(
                [feature["loss_weights"] for feature in features], 0.0, torch.float32, "loss weights",
            )
        if any(LATENT_MASK_KEY in feature for feature in features):
            # Latent placeholders take the padding side of their row. Rows
            # without placeholders get zeros.
            batch[LATENT_MASK_KEY] = padded(
                [feature.get(LATENT_MASK_KEY, [0] * len(labels[row])) for row, feature in enumerate(features)],
                0, torch.long, "latent mask",
            )
        if any(key in feature for feature in features for key in TEACHER_KEYS):
            if not all(key in feature for feature in features for key in TEACHER_KEYS):
                raise ValueError("cannot mix examples with and without teacher log-probabilities")
            batch.update(_pad_teacher_rows(
                features, [width - len(values) if left else 0 for values in labels],
            ))
        return batch


class DistillingCollator(AnswerOnlyDataCollator):
    """Add the teacher rows of a TeacherStore to each feature, then pad.

    Each training feature has the ``corpus_index`` column. The collator reads
    the teacher row at that index and removes the column. A feature without
    ``corpus_index`` (an evaluation feature) goes to the parent unchanged.

    The collator refuses a teacher row whose answer positions are not the
    supervised positions of the feature. The supervised positions are the
    indices of the set labels after the shift, without a final EOS position,
    as the teacher stage computes them. If the store has no row for an
    index, the collator opens the store again one time, because a sweep job
    can add shards after the trainer opened the store.
    """

    def __init__(self, tokenizer: Any, store: Any):
        super().__init__(tokenizer)
        self.store = store

    def _row(self, index: int) -> dict:
        row = self.store.get(index)
        if row is None and hasattr(self.store, "reopen"):
            self.store = self.store.reopen()
            row = self.store.get(index)
        if row is None:
            raise ValueError(f"the teacher store has no row for corpus index {index}")
        return row

    def _supervised_positions(self, labels: Sequence[int]) -> list[int]:
        shifted = list(labels)[1:]
        labelled = [index for index, label in enumerate(shifted) if label != -100]
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if labelled and eos_id is not None and shifted[labelled[-1]] == eos_id:
            labelled = labelled[:-1]
        return labelled

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import numpy as np

        joined = []
        for feature in features:
            feature = dict(expand_sparse_answers(feature))
            if "corpus_index" in feature:
                index = int(feature.pop("corpus_index"))
                row = self._row(index)
                supervised = self._supervised_positions(feature["labels"])
                if [int(position) for position in row["answer_positions"]] != supervised:
                    raise ValueError(
                        f"corpus index {index}: the teacher answer positions "
                        f"{list(row['answer_positions'])} are not the supervised positions "
                        f"{supervised} of the training row"
                    )
                logprobs = np.asarray(row["logprobs"], dtype=np.float32)
                candidates = np.asarray(row["candidate_token_ids"], dtype=np.int32)
                feature["teacher_logprobs"] = logprobs
                feature["teacher_candidates"] = np.broadcast_to(candidates, logprobs.shape).copy()
                feature["teacher_positions"] = np.asarray(row["answer_positions"], dtype=np.int32)
            joined.append(feature)
        return super().__call__(joined)


#: Row keys of the teacher distribution (tabgym/post_training/teacher_logprobs.py).
#: The collator pads them to batch tensors, and weighted_answer_loss removes
#: them before the model forward.
TEACHER_KEYS = ("teacher_logprobs", "teacher_candidates", "teacher_positions")
_NON_MODEL_KEYS = ("labels", "loss_weights", LATENT_MASK_KEY, *TEACHER_KEYS)


def _pad_teacher_rows(features, offsets):
    """Pad the teacher rows to B x P x C tensors.

    The log-probabilities get NaN, the candidates and the positions get -1.
    Each position moves by the left-padding offset of its row.
    """
    import numpy as np
    import torch

    rows = []
    for feature in features:
        logprobs = np.asarray(feature["teacher_logprobs"], dtype=np.float32).reshape(
            len(feature["teacher_positions"]), -1,
        )
        candidates = np.asarray(feature["teacher_candidates"], dtype=np.int64).reshape(logprobs.shape)
        positions = np.asarray(feature["teacher_positions"], dtype=np.int64)
        rows.append((logprobs, candidates, positions))
    count = max(1, max(len(positions) for _, _, positions in rows))
    width = max(1, max(logprobs.shape[1] for logprobs, _, _ in rows))
    out_logprobs = torch.full((len(rows), count, width), float("nan"), dtype=torch.float32)
    out_candidates = torch.full((len(rows), count, width), -1, dtype=torch.long)
    out_positions = torch.full((len(rows), count), -1, dtype=torch.long)
    for row, ((logprobs, candidates, positions), offset) in enumerate(zip(rows, offsets)):
        p, c = logprobs.shape
        out_logprobs[row, :p, :c] = torch.from_numpy(logprobs)
        out_candidates[row, :p, :c] = torch.from_numpy(candidates)
        out_positions[row, :p] = torch.from_numpy(positions) + offset
    return {
        "teacher_logprobs": out_logprobs,
        "teacher_candidates": out_candidates,
        "teacher_positions": out_positions,
    }


def weighted_answer_loss(model, inputs, *, distillation: tuple[float, float] | None = None):
    """Compute next-token CE only at supervised positions, then average episodes.

    Qwen3.5's logits_to_keep projects these hidden states only. Projecting every
    feature token into its large vocabulary would dominate training memory.

    Without ``distillation`` the function returns ``(loss, outputs)``. With
    ``distillation = (alpha, temperature)`` it returns ``(loss, outputs, terms)``.
    At each teacher position the loss is ``alpha * T**2 * kl + (1 - alpha) * ce``.
    The KL term compares the teacher and the student over the answer candidates
    of the episode, both at temperature T. The other supervised positions keep
    ``ce``. ``terms`` holds detached batch means: ``kl`` over the teacher
    positions and ``ce`` as the plain weighted loss.
    """
    import torch
    import torch.nn.functional as F

    inputs = dict(inputs)
    labels = inputs.pop("labels")[:, 1:]
    weights = inputs.pop("loss_weights")[:, 1:]
    teacher = {key: inputs.pop(key) for key in TEACHER_KEYS if key in inputs}
    if distillation is not None and len(teacher) != len(TEACHER_KEYS):
        raise ValueError("distillation needs teacher log-probabilities in the batch")
    positions = torch.nonzero((weights > 0).any(dim=0), as_tuple=False).flatten()
    if positions.numel() == 0 or not torch.allclose(weights.sum(dim=1), torch.ones(weights.shape[0], device=weights.device)):
        raise ValueError("each episode must carry one unit of answer loss")
    # A model that is split over GPUs has its output head on another GPU than
    # its inputs. Its device hook moves every tensor argument to the first GPU,
    # so the positions go as a list of integers, which indexes on any GPU. The
    # logits come back to the GPU of the labels.
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    head_device = head.weight.device if head is not None and hasattr(head, "weight") else positions.device
    keep = positions if head_device == positions.device else positions.tolist()
    outputs = model(
        **inputs, logits_to_keep=keep, use_cache=False, return_dict=True,
    )
    selected_labels = labels[:, positions]
    selected_weights = weights[:, positions]
    logits = outputs.logits.to(selected_labels.device)
    if logits.shape[:2] != selected_labels.shape:
        raise ValueError("model did not honor selected answer positions")
    losses = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), selected_labels.reshape(-1),
        reduction="none", ignore_index=-100,
    ).reshape_as(selected_weights)
    if distillation is None:
        return (losses * selected_weights).sum(dim=1).mean(), outputs
    alpha, temperature = distillation
    kl, at_teacher, kl_mean = _answer_kl(
        logits, positions, selected_labels, teacher, temperature,
    )
    mixed = torch.where(at_teacher, alpha * temperature**2 * kl + (1 - alpha) * losses, losses)
    loss = (mixed * selected_weights).sum(dim=1).mean()
    terms = {
        "kl": kl_mean.detach(),
        "ce": (losses * selected_weights).sum(dim=1).mean().detach(),
    }
    return loss, outputs, terms


#: The logit of a padded candidate. exp() of this value is zero in float32.
#: A finite value keeps 0 * (-inf) = NaN out of the KL sum and its gradient.
_MASKED_LOGIT = -1e9


def _answer_kl(logits, positions, selected_labels, teacher, temperature):
    """Return the KL of the teacher to the student at each selected position.

    The result is ``(kl, at_teacher, kl_mean)``. ``kl`` and ``at_teacher`` have
    the shape of the selected labels, and ``kl`` is zero where ``at_teacher``
    is false. ``kl_mean`` is the mean KL over all teacher positions.
    """
    import torch
    import torch.nn.functional as F

    stored = teacher["teacher_logprobs"].to(device=logits.device, dtype=torch.float32)
    candidates = teacher["teacher_candidates"].to(device=logits.device, dtype=torch.long)
    teacher_positions = teacher["teacher_positions"].to(device=logits.device, dtype=torch.long)
    has_position = teacher_positions >= 0
    index = torch.searchsorted(positions, teacher_positions.clamp(min=0)).clamp(max=positions.numel() - 1)
    rows = torch.arange(logits.shape[0], device=logits.device)[:, None].expand_as(index)
    supervised = (positions[index] == teacher_positions) & (selected_labels[rows, index] != -100)
    if bool((has_position & ~supervised).any()):
        raise ValueError("each teacher position must be a supervised position of its row")
    valid = has_position[..., None] & (candidates >= 0) & ~torch.isnan(stored)
    if bool((has_position & ~valid.any(dim=-1)).any()):
        raise ValueError("each teacher position needs at least one candidate")
    gathered = logits[rows[..., None], index[..., None], candidates.clamp(min=0)].float()
    student = F.log_softmax(
        torch.where(valid, gathered / temperature, _MASKED_LOGIT), dim=-1,
    )
    target = F.log_softmax(
        torch.where(valid, torch.nan_to_num(stored, neginf=_MASKED_LOGIT) / temperature, _MASKED_LOGIT),
        dim=-1,
    )
    per_position = torch.where(valid, target.exp() * (target - student), 0.0).sum(dim=-1)
    per_position = torch.where(has_position, per_position, 0.0)
    kl = torch.zeros(selected_labels.shape, dtype=torch.float32, device=logits.device)
    kl = kl.scatter_add(1, index, per_position)
    at_teacher = torch.zeros(selected_labels.shape, dtype=torch.long, device=logits.device)
    at_teacher = at_teacher.scatter_add(1, index, has_position.long()) > 0
    count = has_position.sum().clamp(min=1)
    return kl, at_teacher, per_position.sum() / count


#: Sequences up to this many tokens train without gradient checkpointing when
#: TABGYM_CHECKPOINT_ABOVE_TOKENS is set; longer ones keep it. Checkpointing only
#: recomputes activations, so the gradients are the same either way. Without it
#: a Qwen3.5-9B LoRA step peaks near 18 GiB + 11.4 GiB per 1k tokens and runs
#: about 30% faster, so 8192 fits a 141 GB H200 with room to spare.
CHECKPOINT_ABOVE_TOKENS_ENV = "TABGYM_CHECKPOINT_ABOVE_TOKENS"

#: The threshold calibration is for the 9B. A 27B needs about three times the
#: memory for each token, and a 27B run with 8192 OOMed on a 180 GB card twice.
#: The trainer refuses the variable on a model with more parameters than this.
CHECKPOINT_ABOVE_TOKENS_MAX_PARAMETERS = 12_000_000_000


#: A budget of layer-tokens that may train without gradient checkpointing: a
#: sequence of L tokens keeps floor(budget / L) decoder layers out of
#: checkpointing, so short sequences skip most of the recomputation and the
#: longest one still fits. The value is a count or a per-card list such as
#: ``b200=111000,h200=51000``; a key matches a substring of the CUDA device name,
#: and a card with no key keeps every layer checkpointed. The gradients are the
#: same. tools/calibrate_uncheckpointed_layers.py measures the budget of a card.
UNCHECKPOINTED_LAYER_TOKENS_ENV = "TABGYM_UNCHECKPOINTED_LAYER_TOKENS"


def layer_token_budget(spec: str | None, device_name: str) -> int:
    """Resolve the TABGYM_UNCHECKPOINTED_LAYER_TOKENS value for one CUDA device."""

    if not spec:
        return 0
    if "=" not in spec:
        return int(spec)
    device_name = device_name.lower()
    for item in spec.split(","):
        key, _, value = item.partition("=")
        if key.strip().lower() in device_name:
            return int(value)
    return 0


def spread_indices(total: int, count: int) -> list[int]:
    """Pick ``count`` of ``total`` indices at even spacing."""

    count = max(0, min(count, total))
    return sorted({(i * total) // count for i in range(count)}) if count else []


def _checkpoint_layers(model) -> tuple[list, list[int], int]:
    from transformers.modeling_layers import GradientCheckpointingLayer

    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    # Only layers the Trainer put under checkpointing are switched.
    layers = [m for m in layers if m.gradient_checkpointing]
    decoder = [i for i, m in enumerate(layers) if "DecoderLayer" in type(m).__name__] or list(range(len(layers)))
    spec = os.environ.get(UNCHECKPOINTED_LAYER_TOKENS_ENV)
    budget = 0
    if spec:
        import torch

        device = next(model.parameters()).device
        name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        budget = layer_token_budget(spec, name)
        print(f"{UNCHECKPOINTED_LAYER_TOKENS_ENV}={spec}: budget {budget} layer-tokens over "
              f"{len(decoder)} decoder layers on {name}", flush=True)
    return layers, decoder, budget


#: Set to 1 to keep the input of each checkpointed decoder layer in host memory
#: between forward and backward, as the runtime field ``offload_layer_inputs``
#: does. The field enters ``job_id`` and the variable does not: the copy changes
#: no gradient, so a run in flight can resume with it.
OFFLOAD_LAYER_INPUTS_ENV = "TABGYM_OFFLOAD_LAYER_INPUTS"


def offload_layer_inputs_requested(runtime) -> bool:
    """Whether the runtime field or TABGYM_OFFLOAD_LAYER_INPUTS asks for the offload."""

    return bool(getattr(runtime, "offload_layer_inputs", False)) or os.environ.get(OFFLOAD_LAYER_INPUTS_ENV) == "1"


def _offloaded_checkpoint(function, *args, **kwargs):
    """Checkpoint ``function`` with its first tensor argument parked in pinned host memory.

    A non-reentrant checkpoint keeps the inputs of the checkpointed call alive
    until the backward pass recomputes it. For a decoder layer that input is the
    residual stream, ``[tokens, hidden]`` in bf16, and one copy per layer stays
    on the card through the whole backward pass: 32 layers of a 35,840-token
    prompt hold 8.75 GiB on Qwen3.5-9B, the largest fixed piece of the memory
    that grows with the prompt. This copies the input to pinned host memory
    before the checkpoint and back to the card inside it, so the closure holds
    the host copy and the card copy is freed once the layer ran. The recompute
    copies it back, and the gradient takes the same path in reverse. Both copies
    run on the compute stream, so stream order keeps them safe without a sync.
    The saved-tensor hooks of an activation-offloading context never see this
    input, because the checkpoint holds it in Python, not in autograd. The host
    copies of one step are slices of one block of exact size (``_PinnedArena``).
    """

    import torch
    from torch.utils.checkpoint import checkpoint

    hidden = args[0] if args else None
    if not (torch.is_tensor(hidden) and hidden.is_cuda):
        return checkpoint(function, *args, use_reentrant=False, **kwargs)
    device = hidden.device
    host = _ToPinnedHost.apply(hidden)

    def on_device(host_hidden, *rest):
        return function(_ToDevice.apply(host_hidden, device), *rest)

    return checkpoint(on_device, host, *args[1:], use_reentrant=False, **kwargs)


class _PinnedArena:
    """One block of page-locked host memory that holds the parked layer inputs of a step.

    The pinned allocator of PyTorch gives each tensor a block of the next power
    of two and keeps every released block. For the 27B at 131,072 tokens, one
    layer input is 1.25 GiB and takes a 2 GiB block, so 64 layers take 128 GiB,
    and the blocks of other prompt lengths stay in the cache beside them. The
    arena is ordinary memory of the exact size (layers x one layer input) that
    CUDA page-locks (``cudaHostRegister``), so a copy to and from it is as fast
    as a copy to a pinned tensor. Each layer input is a slice. When the last
    slice of a step is released, the next step starts at offset 0. The arena
    grows only between steps, to a longer prompt, with 12.5% of spare room.
    ``take`` gives None when the arena cannot serve a request (a slice of an
    earlier step is still alive, or CUDA refuses the registration); the caller
    then uses a pinned tensor.

    The backward pass moves the gradient of each parked input through host
    memory, one layer at a time. ``scratch`` gives the room for it: one more
    layer input at the end of the block, which every layer uses again. The
    copies into it and out of it run in stream order, like the other copies.
    """

    ALIGN = 64
    GROWTH = 1.125

    def __init__(self):
        self.buffer = None
        self.offset = 0
        self.live = 0
        self.layers = 1
        self.slot = 0
        self.broken = False

    @property
    def capacity(self) -> int:
        return 0 if self.buffer is None else self.buffer.numel()

    def _release(self) -> None:
        self.live -= 1
        if self.live == 0:
            self.offset = 0

    def _free(self) -> None:
        import torch

        if self.buffer is not None:
            torch.cuda.cudart().cudaHostUnregister(self.buffer.data_ptr())
            self.buffer = None

    def _grow(self, size: int) -> bool:
        import torch

        self._free()
        buffer = torch.empty(size, dtype=torch.uint8)
        try:
            torch.cuda.cudart().cudaHostRegister(buffer.data_ptr(), size, 0)
        except Exception as error:  # the offload still works, with pinned tensors
            print(f"layer-input arena: cudaHostRegister of {size / 2**30:.1f} GiB failed ({error!r}); "
                  "pinned tensors hold the layer inputs", flush=True)
            self.broken = True
            return False
        self.buffer = buffer
        print(f"layer-input arena: {size / 2**30:.1f} GiB of page-locked host memory "
              f"for {self.layers} layers", flush=True)
        return True

    def take(self, shape, dtype):
        import weakref

        import torch

        if self.broken:
            return None
        item = torch.empty((), dtype=dtype).element_size()
        size = -(-(math.prod(shape) * item) // self.ALIGN) * self.ALIGN
        if self.live == 0:
            # The first layer of a step: all its layers park an input of this size,
            # and the last slot is the scratch room of the gradients.
            step = size * (max(self.layers, 1) + 1)
            self.slot = size
            if step > self.capacity and not self._grow(max(step, int(self.capacity * self.GROWTH))):
                return None
        if self.offset + size > self.capacity - self.slot:
            return None
        # A tensor of its own on the arena's storage, not a view of the arena:
        # autograd refuses a view whose base other slices write to.
        host = torch.empty(0, dtype=dtype).set_(self.buffer.untyped_storage(), self.offset // item, tuple(shape))
        self.offset += size
        self.live += 1
        weakref.finalize(host, self._release)
        return host


    def scratch(self, shape, dtype):
        """The scratch room as a tensor of ``shape``, or None if it is too small."""

        import torch

        item = torch.empty((), dtype=dtype).element_size()
        if self.broken or self.buffer is None or math.prod(shape) * item > self.slot:
            return None
        return torch.empty(0, dtype=dtype).set_(
            self.buffer.untyped_storage(), (self.capacity - self.slot) // item, tuple(shape))


_ARENA = _PinnedArena()


def _autograd_copies():
    """The two autograd functions of ``_offloaded_checkpoint``, built on first use."""

    import torch

    class ToPinnedHost(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            ctx.device = tensor.device
            host = _ARENA.take(tensor.shape, tensor.dtype)
            if host is None:
                host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
            host.copy_(tensor, non_blocking=True)
            return host

        @staticmethod
        def backward(ctx, grad):
            return grad.to(ctx.device, non_blocking=True)

    class ToDevice(torch.autograd.Function):
        @staticmethod
        def forward(ctx, host, device):
            return host.to(device, non_blocking=True)

        @staticmethod
        def backward(ctx, grad):
            host = _ARENA.scratch(grad.shape, grad.dtype)
            if host is None:
                host = torch.empty(grad.shape, dtype=grad.dtype, device="cpu", pin_memory=True)
            host.copy_(grad, non_blocking=True)
            return host, None

    return ToPinnedHost, ToDevice


class _LazyAutogradCopy:
    """``apply`` of one of the two copy functions; the class is built on first use so torch loads lazily."""

    def __init__(self, index: int):
        self.index = index
        self.function = None

    def apply(self, *args):
        if self.function is None:
            self.function = _autograd_copies()[self.index]
        return self.function.apply(*args)


_ToPinnedHost = _LazyAutogradCopy(0)
_ToDevice = _LazyAutogradCopy(1)


def offload_layer_inputs(model) -> None:
    """Make every checkpointed layer of ``model`` park its input in host memory.

    The Trainer sets the checkpoint function of each layer when it turns
    checkpointing on, so this runs before every step and replaces the function
    where it is not ours yet.
    """

    from transformers.modeling_layers import GradientCheckpointingLayer

    layers = decoder_layers = 0
    for module in model.modules():
        if isinstance(module, GradientCheckpointingLayer) and module.gradient_checkpointing:
            layers += 1
            decoder_layers += "DecoderLayer" in type(module).__name__
            if getattr(module, "_gradient_checkpointing_func", None) is not _offloaded_checkpoint:
                module._gradient_checkpointing_func = _offloaded_checkpoint
    # The arena of the parked inputs holds one input per checkpointed layer that
    # a text step runs: the decoder layers. An image-text model also has the
    # layers of its vision tower under checkpointing, which a text prompt never
    # calls (27 of the 91 layers of Qwen3.5-27B).
    _ARENA.layers = max(decoder_layers or layers, 1)


#: A chunk length in tokens. If this is set, the MLP of each decoder layer runs
#: on chunks of this many tokens of a longer sequence, and its backward pass
#: computes each chunk again and frees it before the next one. The MLP works on
#: each token alone, so the gradients are the same. Without it, the backward
#: pass of one layer holds the gate, up and product outputs of the whole
#: sequence: for Qwen3.5-27B at 131k tokens most of an 85 GiB peak. The variable
#: does not enter ``job_id``, so a run in flight can resume with it.
TILED_MLP_TOKENS_ENV = "TABGYM_TILED_MLP_TOKENS"


def tiled_mlp_tokens() -> int:
    """The chunk length of TABGYM_TILED_MLP_TOKENS, or 0 when the variable is not set."""

    value = os.environ.get(TILED_MLP_TOKENS_ENV, "").strip()
    return int(value) if value else 0


def _tiled_mlp_function():
    """The autograd function of the tiled MLP, built on first use so torch loads lazily."""

    import torch

    class TiledMLP(torch.autograd.Function):
        """Run ``forward_fn`` on chunks of the sequence; keep only its input for backward.

        ``forward_fn`` is the original forward of the MLP module, and ``weights``
        are the tensors of the module that need a gradient (its LoRA weights).
        They are inputs of the function, so the backward pass returns their
        gradients, summed over the chunks, and the engine adds them to the
        leaves once. A gradient that each chunk adds to the leaves itself is a
        separate accumulation per chunk: under FSDP the first one frees the
        gathered weights of the layer, and the next chunk has no weights.
        The backward pass reads the weights that the module holds then
        (``_trainable_tensors``), because FSDP gives the module new views of
        the gathered weights before the backward pass.

        In a layer under gradient checkpointing, the backward pass runs the
        layer again to get its saved tensors back. That run discards the
        layer's output, and the MLP saves nothing but its input, so the forward
        here returns an empty tensor when the autograd engine runs it
        (``_current_graph_task_id() != -1``). The backward method computes the
        chunks itself.
        """

        @staticmethod
        def forward(ctx, forward_fn, chunk, module, x, *weights):
            ctx.forward_fn = forward_fn
            ctx.chunk = chunk
            ctx.module = module
            ctx.save_for_backward(x)
            if torch._C._current_graph_task_id() != -1:
                return torch.empty_like(x)
            with torch.no_grad():
                return torch.cat(
                    [forward_fn(x[:, start:start + chunk]) for start in range(0, x.shape[1], chunk)], dim=1,
                )

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            grad_x = torch.empty_like(x) if ctx.needs_input_grad[3] else None
            weights = _trainable_tensors(ctx.module)
            sums = [None] * len(weights)
            for start in range(0, x.shape[1], ctx.chunk):
                end = start + ctx.chunk
                piece = x[:, start:end].detach().requires_grad_(grad_x is not None)
                with torch.enable_grad():
                    out = ctx.forward_fn(piece)
                wanted = ([piece] if grad_x is not None else []) + weights
                grads = torch.autograd.grad(out, wanted, grad[:, start:end], allow_unused=True) if wanted else ()
                if grad_x is not None:
                    grad_x[:, start:end] = grads[0]
                    grads = grads[1:]
                for index, value in enumerate(grads):
                    if value is not None:
                        sums[index] = value if sums[index] is None else sums[index] + value
            return (None, None, None, grad_x, *sums)

    return TiledMLP


_TILED_MLP = None


def _trainable_tensors(module) -> list:
    """The weight and bias tensors under ``module`` that need a gradient, in module order.

    The attributes are read, not ``parameters()``: under FSDP with
    ``use_orig_params`` a module holds plain views of the gathered weights
    during a step.
    """

    import torch

    found = []
    for sub in module.modules():
        # The registered parameters of the module, and the names that the gated
        # DeltaNet mixer gives its own parameters, which FSDP also replaces by views.
        for name in dict.fromkeys(("weight", "bias", *sub._parameters, "dt_bias", "A_log")):
            tensor = getattr(sub, name, None)
            if torch.is_tensor(tensor) and tensor.requires_grad:
                found.append(tensor)
    return found


def _tiled_forward(module, original, chunk):
    """A forward for ``module`` that tiles long training sequences and calls ``original`` otherwise."""

    import torch

    def forward(x, *args, **kwargs):
        global _TILED_MLP
        if args or kwargs or not torch.is_grad_enabled() or x.dim() != 3 or x.shape[1] <= chunk:
            return original(x, *args, **kwargs)
        if _TILED_MLP is None:
            _TILED_MLP = _tiled_mlp_function()
        return _TILED_MLP.apply(original, chunk, module, x, *_trainable_tensors(module))

    return forward


def tile_mlps(model) -> None:
    """Give the MLP of each decoder layer of ``model`` the tiled forward of TABGYM_TILED_MLP_TOKENS.

    It runs before every step, like ``offload_layer_inputs``, and changes a
    module only once. A decoder layer without an ``mlp`` attribute keeps its MLP.
    """

    chunk = tiled_mlp_tokens()
    if chunk <= 0:
        return
    from transformers.modeling_layers import GradientCheckpointingLayer

    for module in model.modules():
        if not (isinstance(module, GradientCheckpointingLayer) and "DecoderLayer" in type(module).__name__):
            continue
        mlp = getattr(module, "mlp", None)
        if mlp is None or getattr(mlp, "_tabgym_tiled", False):
            continue
        mlp.forward = _tiled_forward(mlp, mlp.forward, chunk)
        mlp._tabgym_tiled = True


#: Set to a chunk length in tokens to run the gated DeltaNet mixer of each
#: decoder layer on chunks of a longer sequence, as ``TABGYM_TILED_MLP_TOKENS``
#: does for the MLP. The mixer is a recurrence over the tokens: a chunk needs
#: the state of the recurrence at its first token and the last inputs of the
#: short convolution, and nothing else of the earlier tokens. The forward pass
#: keeps these two states at each chunk border (a few MB). The backward pass
#: goes over the chunks from the last to the first, computes each chunk again
#: from its border state and passes the gradient of that state to the chunk
#: before it. The gradients are the gradients of the whole sequence. Without
#: it, the backward pass of one layer holds the projections, the kernel inputs
#: in float32 and the kernel's saved tensors for the whole sequence. The value
#: is rounded down to a multiple of the kernel chunk (64 tokens), so the kernel
#: makes the same chunks as on the whole sequence. A full-attention layer of
#: Qwen3.5 is tiled too (``TiledAttention``): its per-token steps run on chunks
#: of tokens, and the attention runs for one key and value head at a time. The
#: variable does not enter ``job_id``.
TILED_MIXER_TOKENS_ENV = "TABGYM_TILED_MIXER_TOKENS"
_KERNEL_CHUNK = 64


def tiled_mixer_tokens() -> int:
    """The chunk length of TABGYM_TILED_MIXER_TOKENS, or 0 when the variable is not set."""

    value = os.environ.get(TILED_MIXER_TOKENS_ENV, "").strip()
    return int(value) // _KERNEL_CHUNK * _KERNEL_CHUNK if value else 0


class _BorderLayer:
    """The entry ``cache.layers[i]`` that a gated DeltaNet module reads: the states before the chunk."""

    record_past = False

    def __init__(self, conv_in, recurrent_in):
        self.conv_states, self.recurrent_states = [conv_in], [recurrent_in]


class _BorderLayers:
    """``cache.layers``: every index gives the one layer of the border."""

    def __init__(self, layer):
        self.layer = layer

    def __getitem__(self, layer_idx):
        return self.layer


class _MixerBorder:
    """The cache that a gated DeltaNet module reads and writes, for one chunk of a training sequence.

    ``conv_in`` holds the last inputs of the short convolution before the
    chunk and ``recurrent_in`` the state of the recurrence there; both are None
    for the first chunk. The module leaves the states at the end of the chunk
    in ``conv_out`` and ``recurrent_out``. The tensors keep their autograd
    graph, which the cache of Transformers does not (it copies in place).
    No object here refers to itself: ``conv_out`` and ``recurrent_out`` are
    views of large tensors, and a reference cycle keeps them until the
    garbage collector runs, which is too late on a full card.
    """

    def __init__(self, conv_in, recurrent_in):
        self.conv_in, self.recurrent_in = conv_in, recurrent_in
        self.conv_out = self.recurrent_out = None
        self.layers = _BorderLayers(_BorderLayer(conv_in, recurrent_in))

    def has_previous_state(self, layer_idx=None, state_idx=None) -> bool:
        return self.recurrent_in is not None

    def update_conv_state(self, conv_states, layer_idx, conv_kernel_size=None, **kwargs):
        import torch

        full = conv_states if self.conv_in is None else torch.cat([self.conv_in, conv_states], dim=-1)
        self.conv_out = full[..., -(conv_kernel_size - 1):]
        return full

    def update_recurrent_state(self, recurrent_states, layer_idx, **kwargs):
        self.recurrent_out = recurrent_states
        return recurrent_states


def _mixer_chunk(original, piece, mask, border, kwargs):
    """The mixer output of one chunk, and the convolution and recurrence states at its end."""

    out = original(hidden_states=piece, cache_params=border, attention_mask=mask, **kwargs)
    return out, border.conv_out, border.recurrent_out


def _mixer_chunks(length: int, chunk: int) -> list[tuple[int, int]]:
    """The (start, end) of each chunk of a sequence for the tiled mixer.

    A last chunk of one token goes into the chunk before it. With a state
    before it, the gated DeltaNet module of Transformers runs a chunk of one
    token as a decode step, which changes the convolution state in place and
    does not give it to the cache, so the border would have no state.
    """

    starts = list(range(0, length, chunk))
    if len(starts) > 1 and length - starts[-1] == 1:
        starts.pop()
    return [(start, starts[index + 1] if index + 1 < len(starts) else length) for index, start in enumerate(starts)]


def _tiled_mixer_function():
    """The autograd function of the tiled mixer, built on first use so torch loads lazily."""

    import torch

    class TiledMixer(torch.autograd.Function):
        """Run a gated DeltaNet mixer on chunks of the sequence; keep its input and the border states.

        The weights are inputs of the function for the reason that ``TiledMLP``
        gives. The forward pass computes the output also when the autograd
        engine runs the layer again under gradient checkpointing, because the
        rest of the layer reads it.
        """

        @staticmethod
        def forward(ctx, original, chunk, module, mask, kwargs, x, *weights):
            ctx.original, ctx.chunk, ctx.module, ctx.mask, ctx.kwargs = original, chunk, module, mask, kwargs
            ctx.save_for_backward(x)
            ctx.borders = []
            out = None
            conv = recurrent = None
            with torch.no_grad():
                for start, end in _mixer_chunks(x.shape[1], chunk):
                    ctx.borders.append((conv, recurrent))
                    piece_mask = None if mask is None else mask[:, start:end]
                    piece, conv, recurrent = _mixer_chunk(
                        original, x[:, start:end], piece_mask, _MixerBorder(conv, recurrent), kwargs)
                    if out is None:
                        out = piece.new_empty((x.shape[0], x.shape[1], piece.shape[-1]))
                    out[:, start:end] = piece
                    # Copies: the states are views of the convolution input and of the kernel's
                    # buffer of all its chunk states (hundreds of MB), which a view keeps alive.
                    conv, recurrent = conv.clone(), recurrent.clone()
            return out

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            grad_x = torch.empty_like(x) if ctx.needs_input_grad[5] else None
            weights = _trainable_tensors(ctx.module)
            sums = [None] * len(weights)
            grad_conv = grad_recurrent = None
            chunks = _mixer_chunks(x.shape[1], ctx.chunk)
            for index in reversed(range(len(chunks))):
                start, end = chunks[index]
                conv, recurrent = ctx.borders[index]
                piece = x[:, start:end].detach().requires_grad_(grad_x is not None)
                states = [state.detach().requires_grad_(True) for state in (conv, recurrent) if state is not None]
                border = _MixerBorder(*states) if states else _MixerBorder(None, None)
                mask = None if ctx.mask is None else ctx.mask[:, start:end]
                with torch.enable_grad():
                    out, conv_out, recurrent_out = _mixer_chunk(ctx.original, piece, mask, border, ctx.kwargs)
                outputs, seeds = [out], [grad[:, start:end]]
                for value, seed in ((conv_out, grad_conv), (recurrent_out, grad_recurrent)):
                    if seed is not None:
                        outputs.append(value)
                        seeds.append(seed)
                wanted = ([piece] if grad_x is not None else []) + states + weights
                grads = list(torch.autograd.grad(outputs, wanted, seeds, allow_unused=True)) if wanted else []
                if grad_x is not None:
                    grad_x[:, start:end] = grads.pop(0)
                if states:
                    grad_conv, grad_recurrent = grads.pop(0), grads.pop(0)
                for position, value in enumerate(grads):
                    if value is not None:
                        sums[position] = value if sums[position] is None else sums[position] + value
                del out, conv_out, recurrent_out, outputs, seeds, grads, piece, border
            return (None, None, None, None, None, grad_x, *sums)

    return TiledMixer


_TILED_MIXER = None


def _tiled_mixer_forward(module, original, chunk):
    """A forward for a gated DeltaNet ``module`` that tiles long training sequences and calls ``original`` otherwise."""

    import torch

    def forward(hidden_states=None, cache_params=None, attention_mask=None, **kwargs):
        global _TILED_MIXER
        tiled = (cache_params is None and torch.is_grad_enabled() and torch.is_tensor(hidden_states)
                 and hidden_states.dim() == 3 and hidden_states.shape[1] > chunk
                 and not any(torch.is_tensor(value) for value in kwargs.values())
                 and (attention_mask is None or tuple(attention_mask.shape) == tuple(hidden_states.shape[:2])))
        if not tiled:
            return original(hidden_states=hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        if _TILED_MIXER is None:
            _TILED_MIXER = _tiled_mixer_function()
        return _TILED_MIXER.apply(original, chunk, module, attention_mask, kwargs, hidden_states,
                                  *_trainable_tensors(module))

    return forward


def _attention_inputs(module, x, cos, sin):
    """Queries, keys, values and the output gate of a Qwen3.5 attention module, for the tokens of ``x``.

    Each token is computed alone, so a chunk of the sequence gives the rows of
    the whole sequence. The steps are the steps of the module's forward.
    """

    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    import torch

    shape = (*x.shape[:-1], -1, module.head_dim)
    query, gate = torch.chunk(module.q_proj(x).view(*x.shape[:-1], -1, module.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*x.shape[:-1], -1)
    query = module.q_norm(query.view(shape)).transpose(1, 2)
    key = module.k_norm(module.k_proj(x).view(shape)).transpose(1, 2)
    value = module.v_proj(x).view(shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    return query, key, value, gate


def _attention_heads(module, query, key, value):
    """Causal attention of the query heads that share one key and value head."""

    import torch

    return torch.nn.functional.scaled_dot_product_attention(
        query, key.expand_as(query), value.expand_as(query), dropout_p=0.0, scale=module.scaling, is_causal=True)


def _attention_output(module, attended, gate):
    """The module output for the tokens of ``attended`` ([batch, heads, tokens, head size])."""

    import torch

    attended = attended.transpose(1, 2).reshape(*gate.shape[:-1], -1)
    return module.o_proj(attended * torch.sigmoid(gate))


def _tiled_attention_function():
    """The autograd function of the tiled attention, built on first use so torch loads lazily."""

    import torch

    class TiledAttention(torch.autograd.Function):
        """Run a Qwen3.5 attention module in parts that each hold a small share of its tensors.

        The projections, norms, rotary embedding, gate and output projection
        work on each token alone and run on chunks of tokens. The attention
        itself runs for the query heads of one key and value head at a time,
        over the whole sequence. The backward pass goes through the three
        stages in reverse order and computes each chunk and each head group
        again. The gradients are the gradients of the module. The weights are
        inputs of the function for the reason that ``TiledMLP`` gives.
        """

        @staticmethod
        def stages(module, chunk, cos, sin, x):
            """Queries, keys, values, gate and attended values of the whole sequence, with no graph."""

            groups = module.num_key_value_groups
            query = key = value = gate = None
            with torch.no_grad():
                for start in range(0, x.shape[1], chunk):
                    piece = slice(start, start + chunk)
                    q, k, v, g = _attention_inputs(module, x[:, piece], cos[:, piece], sin[:, piece])
                    if query is None:
                        query = q.new_empty((q.shape[0], q.shape[1], x.shape[1], q.shape[3]))
                        key = k.new_empty((k.shape[0], k.shape[1], x.shape[1], k.shape[3]))
                        value, gate = torch.empty_like(key), g.new_empty((g.shape[0], x.shape[1], g.shape[2]))
                    query[:, :, piece], key[:, :, piece], value[:, :, piece], gate[:, piece] = q, k, v, g
                attended = torch.empty_like(query)
                for head in range(key.shape[1]):
                    heads = slice(head * groups, (head + 1) * groups)
                    attended[:, heads] = _attention_heads(module, query[:, heads], key[:, head:head + 1], value[:, head:head + 1])
            return query, key, value, gate, attended

        @staticmethod
        def forward(ctx, module, chunk, cos, sin, x, *weights):
            ctx.module, ctx.chunk, ctx.cos, ctx.sin = module, chunk, cos, sin
            ctx.save_for_backward(x)
            query, key, value, gate, attended = TiledAttention.stages(module, chunk, cos, sin, x)
            # Under gradient checkpointing the backward pass follows this run at once, so it reads
            # these tensors. The first run of the layer keeps nothing: its node lives to the end of the step.
            ctx.kept = (query, key, value, gate, attended) if torch._C._current_graph_task_id() != -1 else None
            out = None
            with torch.no_grad():
                for start in range(0, x.shape[1], chunk):
                    piece = slice(start, start + chunk)
                    part = _attention_output(module, attended[:, :, piece], gate[:, piece])
                    if out is None:
                        out = part.new_empty((x.shape[0], x.shape[1], part.shape[-1]))
                    out[:, piece] = part
            return out

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors
            module, chunk = ctx.module, ctx.chunk
            kept, ctx.kept = ctx.kept, None
            query, key, value, gate, attended = kept or TiledAttention.stages(module, chunk, ctx.cos, ctx.sin, x)
            del kept
            weights = _trainable_tensors(module)
            sums = [None] * len(weights)

            def add(grads):
                for position, found in enumerate(grads):
                    if found is not None:
                        sums[position] = found if sums[position] is None else sums[position] + found

            # Output stage: the gradients of the attended values and of the gate.
            grad_attended, grad_gate = torch.empty_like(attended), torch.empty_like(gate)
            for start in range(0, x.shape[1], chunk):
                piece = slice(start, start + chunk)
                a, g = attended[:, :, piece].detach().requires_grad_(True), gate[:, piece].detach().requires_grad_(True)
                with torch.enable_grad():
                    out = _attention_output(module, a, g)
                grads = torch.autograd.grad(out, [a, g, *weights], grad[:, piece], allow_unused=True)
                grad_attended[:, :, piece], grad_gate[:, piece] = grads[0], grads[1]
                add(grads[2:])
            del attended, gate, out, grads, a, g
            # Attention stage: the gradient of the queries takes the place of the gradient of the attended values.
            groups = module.num_key_value_groups
            grad_key, grad_value = torch.empty_like(key), torch.empty_like(value)
            for head in range(key.shape[1]):
                heads = slice(head * groups, (head + 1) * groups)
                q = query[:, heads].detach().requires_grad_(True)
                k, v = key[:, head:head + 1].detach().requires_grad_(True), value[:, head:head + 1].detach().requires_grad_(True)
                with torch.enable_grad():
                    out = _attention_heads(module, q, k, v)
                grads = torch.autograd.grad(out, [q, k, v], grad_attended[:, heads])
                grad_attended[:, heads], grad_key[:, head:head + 1], grad_value[:, head:head + 1] = grads
            del query, key, value, out, grads, q, k, v
            # Input stage.
            grad_x = torch.empty_like(x) if ctx.needs_input_grad[4] else None
            for start in range(0, x.shape[1], chunk):
                piece = slice(start, start + chunk)
                part = x[:, piece].detach().requires_grad_(grad_x is not None)
                with torch.enable_grad():
                    outs = _attention_inputs(module, part, ctx.cos[:, piece], ctx.sin[:, piece])
                seeds = [grad_attended[:, :, piece], grad_key[:, :, piece], grad_value[:, :, piece], grad_gate[:, piece]]
                wanted = ([part] if grad_x is not None else []) + weights
                grads = list(torch.autograd.grad(outs, wanted, seeds, allow_unused=True)) if wanted else []
                if grad_x is not None:
                    grad_x[:, piece] = grads.pop(0)
                add(grads)
            return (None, None, None, None, grad_x, *sums)

    return TiledAttention


_TILED_ATTENTION = None
_TILING_NOTES: set = set()


def _tiling_note(text: str) -> None:
    """Print ``text`` one time, so a run says which layers it tiles and why a layer is not tiled."""

    if text not in _TILING_NOTES:
        _TILING_NOTES.add(text)
        print(text, flush=True)


def _tiled_attention_forward(module, original, chunk):
    """A forward for a Qwen3.5 attention ``module`` that tiles long training sequences and calls ``original`` otherwise."""

    import torch

    def forward(hidden_states=None, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        global _TILED_ATTENTION
        long = (torch.is_grad_enabled() and torch.is_tensor(hidden_states) and hidden_states.dim() == 3
                and hidden_states.shape[1] > chunk)
        reason = None
        if long:
            other = [name for name, value in kwargs.items() if torch.is_tensor(value) and name != "position_ids"]
            if past_key_values is not None:
                reason = "the call has a cache"
            elif attention_mask is not None:
                reason = "the call has an attention mask"
            elif module.training and module.attention_dropout:
                reason = "the module has attention dropout"
            elif module.config._attn_implementation != "sdpa":
                reason = f"the attention implementation is {module.config._attn_implementation}"
            elif other:
                reason = f"the call has the tensors {other}"
        if not long or reason:
            if reason:
                _tiling_note(f"tiled attention: not used, because {reason}")
            return original(hidden_states=hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)
        if _TILED_ATTENTION is None:
            _TILED_ATTENTION = _tiled_attention_function()
        _tiling_note(f"tiled attention: chunks of {chunk} tokens, one key and value head at a time")
        cos, sin = position_embeddings
        out = _TILED_ATTENTION.apply(module, chunk, cos, sin, hidden_states, *_trainable_tensors(module))
        return out, None

    return forward


def tile_mixers(model) -> None:
    """Give the token mixer of each decoder layer the tiled forward of TABGYM_TILED_MIXER_TOKENS.

    A gated DeltaNet mixer gets ``TiledMixer`` and a Qwen3.5 attention module
    ``TiledAttention``. It runs before every step, like ``tile_mlps``, and
    changes a module only once. The attention of another model family keeps
    its forward.
    """

    chunk = tiled_mixer_tokens()
    if chunk <= 0:
        return
    from transformers.modeling_layers import GradientCheckpointingLayer

    for module in model.modules():
        if not (isinstance(module, GradientCheckpointingLayer) and "DecoderLayer" in type(module).__name__):
            continue
        mixer, attention = getattr(module, "linear_attn", None), getattr(module, "self_attn", None)
        if mixer is not None and not getattr(mixer, "_tabgym_tiled", False):
            mixer.forward = _tiled_mixer_forward(mixer, mixer.forward, chunk)
            mixer._tabgym_tiled = True
        if (attention is not None and not getattr(attention, "_tabgym_tiled", False)
                and type(attention).__name__ == "Qwen3_5Attention"):
            attention.forward = _tiled_attention_forward(attention, attention.forward, chunk)
            attention._tabgym_tiled = True


def selective_checkpointing(model, inputs) -> None:
    """Turn gradient checkpointing off for short sequences, wholly or for some layers."""

    threshold = os.environ.get(CHECKPOINT_ABOVE_TOKENS_ENV)
    if not (threshold or os.environ.get(UNCHECKPOINTED_LAYER_TOKENS_ENV)):
        return
    if not model.training:
        return
    state = getattr(model, "_tabgym_checkpoint_layers", None)
    if state is None:
        state = _checkpoint_layers(model)
        if threshold:
            parameters = sum(p.numel() for p in model.parameters())
            if parameters > CHECKPOINT_ABOVE_TOKENS_MAX_PARAMETERS:
                raise ValueError(
                    f"{CHECKPOINT_ABOVE_TOKENS_ENV}={threshold} is calibrated for Qwen3.5-9B; "
                    f"this model has {parameters / 1e9:.1f}B parameters and would run out of "
                    f"memory without gradient checkpointing. Unset the variable."
                )
        model._tabgym_checkpoint_layers = state
    layers, decoder, budget = state
    # Under FSDP a checkpointed layer gathers its nested units again in backward.
    # All ranks use the longest length of the micro-step, so they choose the same
    # layers and issue the same collectives.
    from tabgym.post_training.distributed import max_across_ranks

    length = max_across_ranks(int(inputs["input_ids"].shape[1]))
    if threshold and length <= int(threshold):
        off = set(range(len(layers)))
    else:
        off = {decoder[i] for i in spread_indices(len(decoder), budget // max(length, 1))}
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index not in off


def weighted_sft_trainer_class(base, distillation: tuple[float, float] | None = None):
    """Wrap ``base`` with the weighted answer loss.

    If ``distillation = (alpha, temperature)`` is set, the loss adds the KL term
    toward the teacher. The trainer then logs ``kl`` and ``ce`` (``train/kl`` and
    ``train/ce`` in W&B), the means of the training micro-steps since the last
    log. An evaluation batch without teacher rows gets the plain loss.
    """

    class WeightedAnswerTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            selective_checkpointing(model, inputs)
            if offload_layer_inputs_requested(getattr(self, "tabgym_runtime", None)):
                offload_layer_inputs(model)
            tile_mlps(model)
            tile_mixers(model)
            # An evaluation batch of the validation set has no teacher rows.
            # It gets the plain loss. A training batch without them raises.
            plain = distillation is None or (
                not model.training and not any(key in inputs for key in TEACHER_KEYS)
            )
            if plain:
                loss, outputs = weighted_answer_loss(model, inputs)
            else:
                loss, outputs, terms = weighted_answer_loss(model, inputs, distillation=distillation)
                if model.training:
                    self._tabgym_log_distillation(terms)
            return (loss, outputs) if return_outputs else loss

        def _tabgym_log_distillation(self, terms):
            # The first micro-step at a log step writes the window of the
            # finished steps once. Then it starts a new window. An empty
            # window (step 0, or the first step of a resume) writes nothing,
            # but the step is marked, so the next micro-step does not log.
            # The W&B callback of HF adds the "train/" prefix to the keys.
            window = self.__dict__.setdefault("_tabgym_distillation_window", {"kl": 0.0, "ce": 0.0, "n": 0})
            step = int(self.state.global_step)
            every = max(1, int(self.args.logging_steps or 1))
            if step % every == 0 and step != self.__dict__.get("_tabgym_distillation_logged_step"):
                if window["n"] > 0 and is_main_process():
                    self.log({"kl": window["kl"] / window["n"], "ce": window["ce"] / window["n"]})
                self._tabgym_distillation_logged_step = step
                window.update(kl=0.0, ce=0.0, n=0)
            window["kl"] += float(terms["kl"])
            window["ce"] += float(terms["ce"])
            window["n"] += 1

    return WeightedAnswerTrainer


def return_dict_sft_trainer_class(base):
    """Request model outputs explicitly across Transformers 4 and 5.

    SFT and evaluation consume ``ModelOutput`` attributes. Passing the existing
    contract explicitly also keeps PEFT and Liger's Qwen3.5 forward wrappers
    from consulting Transformers 5's deprecated ``config.use_return_dict``
    compatibility property.
    """

    class ReturnDictTrainer(base):
        def compute_loss(self, model, inputs, *args, **kwargs):
            inputs = dict(inputs)
            selective_checkpointing(model, inputs)
            if offload_layer_inputs_requested(getattr(self, "tabgym_runtime", None)):
                offload_layer_inputs(model)
            tile_mlps(model)
            tile_mixers(model)
            inputs.setdefault("return_dict", True)
            result = super().compute_loss(model, inputs, *args, **kwargs)
            # A model that is split over GPUs computes the loss on the GPU of
            # its output head; the Trainer needs it on its own device.
            loss = result[0] if isinstance(result, tuple) else result
            if hasattr(loss, "device") and loss.device != self.args.device:
                loss = loss.to(self.args.device)
                result = (loss, *result[1:]) if isinstance(result, tuple) else loss
            return result

    return ReturnDictTrainer


def latent_save_trainer_class(base):
    """Save and load a latent run through the PEFT model in the wrapper.

    The HF Trainer saves an adapter only for a ``PreTrainedModel`` or a
    ``PeftModel``. A ``LatentWrapper`` is neither, so the base ``_save`` writes
    the full state dict of the base model, and the adapter loaders refuse it.
    """

    class LatentSaveTrainer(base):
        def _save(self, output_dir=None, state_dict=None):
            import torch
            from transformers.trainer import TRAINING_ARGS_NAME

            del state_dict  # The keys of the wrapper do not match the PEFT model.
            output_dir = output_dir if output_dir is not None else self.args.output_dir
            os.makedirs(output_dir, exist_ok=True)
            self.model.model.save_pretrained(
                output_dir, safe_serialization=getattr(self.args, "save_safetensors", True)
            )
            if self.processing_class is not None:
                self.processing_class.save_pretrained(output_dir)
            torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            # A checkpoint holds only the adapter, so the PEFT model loads it.
            return super()._load_from_checkpoint(
                resume_from_checkpoint, model=self.model.model if model is None else model
            )

    return LatentSaveTrainer


def _answer_mask_options(SFTConfig, data_collator) -> dict:
    """Keep pretokenized label masks intact when a custom collator is in use."""

    if data_collator is None:
        return {}
    params = inspect.signature(SFTConfig).parameters
    options: dict = {}
    if "dataset_kwargs" in params:
        options["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "remove_unused_columns" in params:
        options["remove_unused_columns"] = False
    return options


def _trl_classes():
    try:
        from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    except ImportError as error:
        raise RuntimeError(
            "TRL training dependencies are missing; install the project training extra "
            "with `uv sync` before constructing a trainer"
        ) from error
    return SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer


def make_lora_config(config: AdapterConfig):
    from peft import LoraConfig

    return LoraConfig(
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=list(config.target_modules),
        exclude_modules=config.exclude_modules,
        task_type="CAUSAL_LM",
    )


#: Set to 1 to offload activations to host memory, as the runtime field
#: ``activation_offloading`` does. The field enters ``job_id`` and the variable
#: does not: offloading moves the saved activations and gives the same
#: gradients. A run that does not fit its card with float32 weights uses it.
ACTIVATION_OFFLOADING_ENV = "TABGYM_ACTIVATION_OFFLOADING"


def activation_offloading(runtime) -> bool:
    """Whether the runtime field or TABGYM_ACTIVATION_OFFLOADING asks for offloading."""

    return bool(getattr(runtime, "activation_offloading", False)) or os.environ.get(ACTIVATION_OFFLOADING_ENV) == "1"


#: Set to 1 to put Liger's RMSNorm and SwiGLU kernels on the decoder layers, as
#: the runtime field ``liger_layer_kernels`` does. The field enters ``job_id``
#: and the variable does not: the kernels give the same gradients up to kernel
#: rounding, so a run in flight can resume with them.
LIGER_LAYER_KERNELS_ENV = "TABGYM_LIGER_LAYER_KERNELS"

#: The kernels of ``apply_liger_layer_kernels``. The fused linear cross-entropy
#: stays off: it replaces the model's forward, and the weighted-answer loss
#: projects only its answer positions through the head (``logits_to_keep``).
LIGER_LAYER_KERNEL_OPTIONS = {
    "rope": False,
    "cross_entropy": False,
    "fused_linear_cross_entropy": False,
    "rms_norm": True,
    "swiglu": True,
}


def liger_layer_kernels(runtime) -> bool:
    """Whether the runtime field or TABGYM_LIGER_LAYER_KERNELS asks for the layer kernels."""

    return bool(getattr(runtime, "liger_layer_kernels", False)) or os.environ.get(LIGER_LAYER_KERNELS_ENV) == "1"


def apply_liger_layer_kernels(model):
    """Put Liger's RMSNorm and SwiGLU kernels on the decoder layers of ``model``.

    The patch binds new forwards on the layer modules in place and keeps every
    weight. A PEFT model is patched through its base model: the adapter wraps
    the projections inside each MLP, and the fused SwiGLU calls them as before.
    A model family that Liger does not know is refused, so a config that asks
    for the kernels never trains without them.
    """

    from liger_kernel.transformers.monkey_patch import (
        MODEL_TYPE_TO_APPLY_LIGER_FN, _apply_liger_kernel_to_instance,
    )

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    model_type = getattr(getattr(base, "config", None), "model_type", None)
    if model_type not in MODEL_TYPE_TO_APPLY_LIGER_FN:
        raise ValueError(f"Liger has no layer kernels for model type {model_type!r}")
    _apply_liger_kernel_to_instance(base, **LIGER_LAYER_KERNEL_OPTIONS)
    return model


def _memory_options(runtime, config_class) -> dict:
    """Optional TRL settings, omitted when unset so recorded configs stay stable."""

    options: dict = {}
    parameters = inspect.signature(config_class).parameters
    if getattr(runtime, "dataset_num_proc", None) and "dataset_num_proc" in parameters:
        options["dataset_num_proc"] = runtime.dataset_num_proc
    if getattr(runtime, "use_liger_kernel", False) and "use_liger_kernel" in parameters:
        options["use_liger_kernel"] = True
    if activation_offloading(runtime) and "activation_offloading" in parameters:
        options["activation_offloading"] = True
    return options


def decoder_layer_class_names(model) -> list[str]:
    """Return the class names of the decoder layers that support checkpointing."""

    from transformers.modeling_layers import GradientCheckpointingLayer

    return list(dict.fromkeys(
        type(module).__name__ for module in model.modules()
        if isinstance(module, GradientCheckpointingLayer) and "DecoderLayer" in type(module).__name__
    ))


#: The FSDP version of a multi-GPU SFT run: 2 (default) or 1.
FSDP_VERSION_ENV = "TABGYM_FSDP_VERSION"


class _FSDPCheckpointWarningFilter:
    """Drop the Transformers warning about the redundant AllGather of issue 30404."""

    def filter(self, record) -> bool:
        return "redundant AllGather" not in record.getMessage()


def _drop_fsdp_checkpoint_warning() -> None:
    """Stop the warning that tells FSDP runs to use FSDP activation checkpointing.

    The warning is correct for FSDP1 and false for FSDP2. In FSDP2, the
    pre-backward hook of a layer gathers its weights, and the forward hook of
    the recompute skips the gather (``FSDPState._pre_forward`` in the
    ``PRE_BACKWARD`` state). A count on a 4-layer model gave 8 all-gathers per
    step with and without per-layer checkpointing (2026-12-05). The runs keep
    the per-layer flag of Transformers: the input offload and the checkpoint
    budget per layer change that flag on each layer.
    """

    import logging

    logger = logging.getLogger("transformers.training_args")
    if not any(isinstance(f, _FSDPCheckpointWarningFilter) for f in logger.filters):
        logger.addFilter(_FSDPCheckpointWarningFilter())


def fsdp_options(layer_class_names: Sequence[str]) -> dict:
    """SFTConfig settings for full-shard FSDP that wraps each decoder layer.

    Gradient checkpointing stays the per-layer flag of Transformers, so the FSDP
    activation checkpointing is off. The version is FSDP2 (``fully_shard``):
    each parameter is its own sharded tensor, and a layer frees its gathered
    weights exactly. ``TABGYM_FSDP_VERSION=1`` gives the old FSDP1 wrapper for
    a run that started with it: a change of version breaks the resume of the
    optimizer state. Transformers 5.20 has no FSDP1.
    """

    version = int(os.environ.get(FSDP_VERSION_ENV, "2"))
    if version not in (1, 2):
        raise ValueError(f"{FSDP_VERSION_ENV} must be 1 or 2")
    if version == 2:
        _drop_fsdp_checkpoint_warning()
    return {
        "fsdp": "full_shard auto_wrap",
        "fsdp_config": {
            "version": version,
            "transformer_layer_cls_to_wrap": list(layer_class_names),
            "use_orig_params": True,
            "sync_module_states": True,
            "cpu_ram_efficient_loading": True,
            "state_dict_type": "FULL_STATE_DICT",
            "activation_checkpointing": False,
        },
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }


def as_parameter_shards(module, state_dict: dict) -> dict:
    """Return `state_dict` with each tensor in the layout of the parameter that it loads.

    FSDP2 (``fully_shard``) makes each parameter a DTensor, and ``load_state_dict``
    refuses a plain tensor for it ("got mixed torch.Tensor and DTensor"). Each rank
    reads the full tensor from the checkpoint and keeps its own shard. A tensor for a
    plain parameter, or for no parameter of the module, stays as it is.
    """

    from torch.distributed.tensor import DTensor, distribute_tensor

    targets = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    converted = {}
    for name, value in state_dict.items():
        target = targets.get(name)
        if isinstance(target, DTensor) and not isinstance(value, DTensor):
            value = distribute_tensor(
                value.to(device=target.device, dtype=target.dtype), target.device_mesh, target.placements
            )
        converted[name] = value
    return converted


def named_optimizer_state(optimizer, model, state: dict) -> dict:
    """Return a plain optimizer state with parameter names in place of positions.

    A run of one process saves ``optimizer.pt``: the state of parameter i of the
    optimizer is under the key i. An FSDP run saves and loads ``optimizer.bin``,
    which has the name of the parameter in the model as the key
    (``torch.distributed.checkpoint.state_dict``). The function refuses a state
    whose parameter count or tensor shapes differ from the optimizer.
    """

    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = optimizer.param_groups
    if len(groups) != len(state["param_groups"]):
        raise ValueError("the optimizer state has another number of parameter groups")
    named: dict = {"state": {}, "param_groups": []}
    for group, saved in zip(groups, state["param_groups"]):
        if len(group["params"]) != len(saved["params"]):
            raise ValueError("the optimizer state has another number of parameters")
        keys = []
        for parameter, position in zip(group["params"], saved["params"]):
            name = names[id(parameter)]
            moments = state["state"].get(position)
            if moments is not None:
                for value in moments.values():
                    if getattr(value, "ndim", 0) and tuple(value.shape) != tuple(parameter.shape):
                        raise ValueError(f"the optimizer state of {name} has shape {tuple(value.shape)}")
                named["state"][name] = moments
            keys.append(name)
        named["param_groups"].append({**saved, "params": keys})
    return named


def load_full_adapter(model, checkpoint) -> bool:
    """Load the adapter of a checkpoint on each rank of an FSDP2 model.

    Accelerate saves ``pytorch_model_fsdp.bin`` of an adapter from rank 0
    alone, with the DTensor shards of rank 0 only, and on a resume it gives that
    file to rank 0 and an empty dict to the other ranks. Thus that file cannot
    restore the adapter. ``adapter_model.safetensors`` of the same checkpoint has
    the full tensors. Each rank reads it, and ``load_state_dict`` of the model
    keeps the shard of the rank (``as_parameter_shards``). The function returns
    False, and loads nothing, for a model with no DTensor parameter or a
    checkpoint with no adapter file.
    """

    from torch.distributed.tensor import DTensor

    path = os.path.join(checkpoint, "adapter_model.safetensors")
    if not os.path.isfile(path) or not any(isinstance(p, DTensor) for p in model.parameters()):
        return False
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(path)
    result = set_peft_model_state_dict(model, state, adapter_name=model.active_adapter)
    if result.unexpected_keys:
        raise ValueError(f"{path}: keys with no parameter: {result.unexpected_keys[:5]}")
    adapter_parameters = [name for name, _ in model.named_parameters() if f".{model.active_adapter}." in name]
    missing = set(adapter_parameters) & set(result.missing_keys)
    if missing:
        raise ValueError(f"{path}: no tensor for {sorted(missing)[:5]}")
    if is_main_process():
        print(f"Resume from {checkpoint}: adapter loaded from {path} on each rank.", flush=True)
    return True


def sharded_resume_trainer_class(base):
    """Load the adapter of a checkpoint into a model that FSDP2 has sharded.

    The Trainer loads a checkpoint after ``fully_shard``. For an FSDP2 model,
    each rank reads the full adapter from ``adapter_model.safetensors``
    (``load_full_adapter``) and not the FSDP file of rank 0. During each load,
    ``load_state_dict`` of the model converts each plain tensor with
    ``as_parameter_shards``. A model with no DTensor parameter (FSDP1, one
    process) loads as before.
    """

    class ShardedResumeTrainer(base):
        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            target = self.model if model is None else model
            plain_load = target.load_state_dict

            def load_state_dict(state_dict, *args, **kwargs):
                return plain_load(as_parameter_shards(target, state_dict), *args, **kwargs)

            target.load_state_dict = load_state_dict
            try:
                if load_full_adapter(target, resume_from_checkpoint):
                    return None
                return super()._load_from_checkpoint(resume_from_checkpoint, model=model)
            finally:
                del target.load_state_dict

        def _load_optimizer_and_scheduler(self, checkpoint):
            # A checkpoint of a run of one process (a branch from a batch-1 run)
            # has optimizer.pt. Rank 0 writes the FSDP form next to it one time.
            if checkpoint is not None:
                import torch

                plain = os.path.join(checkpoint, "optimizer.pt")
                named = os.path.join(checkpoint, "optimizer.bin")
                if self.is_world_process_zero() and os.path.isfile(plain) and not os.path.isfile(named):
                    state = torch.load(plain, map_location="cpu", weights_only=True)
                    partial = f"{named}.tmp-{os.getpid()}"
                    torch.save(named_optimizer_state(self.optimizer, self.model, state), partial)
                    os.replace(partial, named)
                    print(f"optimizer state of one process converted for FSDP: {named}", flush=True)
                self.accelerator.wait_for_everyone()
            return super()._load_optimizer_and_scheduler(checkpoint)

    return ShardedResumeTrainer


def no_loss_loop_trainer_class(base):
    """Skip the trainer's own evaluation loop; the task callback scores instead.

    The loop computes eval_loss, one forward pass per validation example,
    which selects no production checkpoint. ``evaluate`` still logs the row,
    calls ``on_evaluate`` with the metrics dict that the task callback fills,
    and the best-checkpoint logic reads that dict.
    """

    class NoLossLoopTrainer(base):
        def evaluation_loop(self, dataloader, description, prediction_loss_only=None,
                            ignore_keys=None, metric_key_prefix="eval"):
            from transformers.trainer_utils import EvalLoopOutput

            return EvalLoopOutput(predictions=None, label_ids=None, metrics={}, num_samples=0)

    return NoLossLoopTrainer


def grouped_sft_trainer_class(base):
    """Read the training set in dataset order, so the dataset order sets the batches."""

    class GroupedOrderTrainer(base):
        def _get_train_sampler(self, train_dataset=None):
            from torch.utils.data import SequentialSampler

            dataset = self.train_dataset if train_dataset is None else train_dataset
            return SequentialSampler(dataset)

    return GroupedOrderTrainer


def _colocate_options(config, config_class) -> dict:
    """Settings that only apply when vLLM shares the trainer's GPU.

    Passed only in colocate mode so a server-mode job's recorded config, and the
    job identity derived from it, stay free of fields that did nothing.
    """

    if config.vllm_mode != "colocate":
        return {}
    options: dict = {}
    parameters = inspect.signature(config_class).parameters
    if "vllm_gpu_memory_utilization" in parameters:
        options["vllm_gpu_memory_utilization"] = config.vllm_gpu_memory_utilization
    if "vllm_enable_sleep_mode" in parameters:
        options["vllm_enable_sleep_mode"] = config.vllm_enable_sleep_mode
    if config.vllm_max_model_length is not None and "vllm_max_model_length" in parameters:
        options["vllm_max_model_length"] = config.vllm_max_model_length
    return options


def _model_init_kwargs(model, runtime) -> dict:
    """How TRL should load a model given by name.

    Only applies when the model is passed as a string: TRL then calls
    from_pretrained itself, and without these it uses torch's fp32 default. That
    default is what forces SDPA onto its math backend, which materializes the
    full [batch, heads, seq, seq] attention matrix and OOMs on long sequences.
    """

    if not isinstance(model, str):
        return {}
    return {
        "model_init_kwargs": {
            "dtype": getattr(runtime, "model_dtype", "bfloat16"),
            "attn_implementation": resolve_attn_implementation(getattr(runtime, "attn_implementation", "sdpa")),
        }
    }


def _warmup_options(config_class, runtime) -> dict:
    """Bridge the Transformers 4/5 rename without changing recipe semantics."""

    parameters = inspect.signature(config_class).parameters
    if "warmup_ratio" in parameters:
        return {"warmup_ratio": runtime.warmup_ratio}
    # Transformers 5 accepts a fractional value in ``warmup_steps``.
    return {"warmup_steps": runtime.warmup_ratio}


def _nested_lengths(mapping: dict) -> dict:
    return {
        key: _nested_lengths(value) if isinstance(value, dict) else len(value)
        for key, value in mapping.items()
    }


def _restore_nested_lengths(mapping: dict, lengths: dict) -> None:
    for key in tuple(mapping):
        if key not in lengths:
            del mapping[key]
    for key, length in lengths.items():
        value = mapping[key]
        if isinstance(length, dict):
            _restore_nested_lengths(value, length)
        else:
            # TRL keeps the completion logs in bounded deques, which reject
            # slice deletion, while the metric buffers are plain lists. Popping
            # from the right truncates both.
            while len(value) > length:
                value.pop()


class _RewardRecorder:
    """Record one reward function's latest per-completion values.

    Dynamic sampling reads the primary answer reward rather than the weighted
    total or the advantage; otherwise a group in which every answer is wrong
    could be accepted because one completion differs in format reward. The
    wrapper keeps the callable's visible name so TRL's reward logging is stable.
    """

    def __init__(self, reward_func: Callable[..., list[float]]):
        self.reward_func = reward_func
        self.last_rewards: tuple[float, ...] | None = None
        self.__name__ = getattr(reward_func, "__name__", reward_func.__class__.__name__)

    def __call__(self, *args, **kwargs) -> list[float]:
        rewards = self.reward_func(*args, **kwargs)
        self.last_rewards = tuple(float(value) for value in rewards)
        return rewards


def _answer_rewards_are_informative(
    rewards: Sequence[float], *, tolerance: float = 1e-12,
) -> bool:
    """Whether a prompt group contains a relative answer-quality signal.

    For exact classification rewards this is equivalent to DAPO's requirement
    that group accuracy lies strictly between zero and one. Regression uses a
    continuous bounded answer reward, so the same test generalizes naturally to
    non-zero reward variance without imposing an arbitrary success threshold.
    """

    finite = [float(value) for value in rewards if math.isfinite(float(value))]
    if len(finite) != len(rewards) or len(finite) < 2:
        return False
    return max(finite) - min(finite) > tolerance


def _replacement_index(
    *,
    seed: int,
    global_step: int,
    proposal_index: int,
    attempt: int,
    dataset_size: int,
) -> int:
    """Choose a reproducible replacement prompt without mutating global RNG state."""

    if dataset_size < 1:
        raise ValueError("dynamic sampling requires a non-empty training dataset")
    return random.Random(
        f"{seed}:{global_step}:{proposal_index}:{attempt}"
    ).randrange(dataset_size)


def _rejection_kind(task_type: str, rewards: Sequence[float]) -> str:
    """Why a constant-reward prompt group was rejected, for the metrics."""

    if task_type == "classification" and rewards:
        if all(abs(value) <= 1e-12 for value in rewards):
            return "all_wrong"
        if all(abs(value - 1.0) <= 1e-12 for value in rewards):
            return "all_correct"
    return "constant_other"


def _record_dynamic_sampling_metrics(
    metrics, *, attempts: int, informative: bool, rejections: dict[str, int],
    rewards: Sequence[float], task_type: str,
) -> None:
    mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
    variance = (
        sum((value - mean_reward) ** 2 for value in rewards) / len(rewards)
        if rewards
        else 0.0
    )
    metrics["dynamic_sampling/attempts"].append(float(attempts))
    metrics["dynamic_sampling/rejected_groups"].append(float(attempts - int(informative)))
    metrics["dynamic_sampling/rejected_all_wrong"].append(float(rejections["all_wrong"]))
    metrics["dynamic_sampling/rejected_all_correct"].append(float(rejections["all_correct"]))
    metrics["dynamic_sampling/rejected_constant_other"].append(
        float(rejections["constant_other"])
    )
    metrics["dynamic_sampling/exhausted"].append(float(not informative))
    metrics["dynamic_sampling/answer_reward_mean"].append(mean_reward)
    metrics["dynamic_sampling/answer_reward_std"].append(math.sqrt(variance))
    if task_type == "classification" and rewards:
        metrics["dynamic_sampling/classification_pass_rate"].append(mean_reward)


def _dynamic_sampling_trainer_class(base_class):
    class DynamicSamplingGRPOTrainer(base_class):
        """DAPO-style rejection of prompt groups with constant answer reward.

        TRL represents one prompt group as ``num_generations`` repeated dataset
        entries. With one process, ``per_device_train_batch_size=num_generations``
        and ``steps_per_generation=1`` therefore make each generation batch one
        complete prompt group. If the primary answer reward is constant across
        that group, the prompt cannot provide a group-relative prediction signal
        and is replaced by another uniformly proposed training prompt.
        """

        def __init__(
            self,
            *args,
            dynamic_sampling_max_attempts: int = 8,
            dynamic_sampling_answer_reward: _RewardRecorder,
            dynamic_sampling_exhaustion_policy: str = "zero",
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self.dynamic_sampling_max_attempts = dynamic_sampling_max_attempts
            self.dynamic_sampling_answer_reward = dynamic_sampling_answer_reward
            self.dynamic_sampling_exhaustion_policy = dynamic_sampling_exhaustion_policy
            self._dynamic_sampling_proposal_index = 0

        def _observed_answer_rewards(self, group_size: int) -> tuple[float, ...]:
            recorded = self.dynamic_sampling_answer_reward.last_rewards
            if recorded is None:
                raise RuntimeError(
                    "dynamic sampling did not observe the answer reward; the first "
                    "GRPO reward function must be the primary answer reward"
                )
            if len(recorded) != group_size:
                raise RuntimeError(
                    "dynamic sampling expected one answer reward per rollout in the prompt group"
                )
            return recorded

        def _generate_and_score_completions(self, inputs):
            mode = "train" if self.model.training else "eval"
            if mode != "train":
                return super()._generate_and_score_completions(inputs)
            if self.accelerator.num_processes != 1:
                raise RuntimeError("dynamic GRPO sampling currently requires one trainer process")
            if not inputs or any(item.get("prompt") != inputs[0].get("prompt") for item in inputs[1:]):
                raise RuntimeError(
                    "dynamic GRPO sampling requires one repeated prompt group per generation batch; "
                    "set per_device_train_batch_size=num_generations and steps_per_generation=1"
                )

            metric_lengths = _nested_lengths(self._metrics)
            log_lengths = _nested_lengths(self._logs)
            attempts = 0
            output = None
            rewards: tuple[float, ...] = ()
            informative = False
            rejections = {"all_wrong": 0, "all_correct": 0, "constant_other": 0}

            while attempts < self.dynamic_sampling_max_attempts:
                attempts += 1
                self._dynamic_sampling_proposal_index += 1
                proposal_index = self._dynamic_sampling_proposal_index

                output = super()._generate_and_score_completions(inputs)
                rewards = self._observed_answer_rewards(len(inputs))
                informative = _answer_rewards_are_informative(rewards)
                if informative:
                    break
                rejections[_rejection_kind(str(inputs[0].get("task_type", "")), rewards)] += 1

                if attempts == self.dynamic_sampling_max_attempts:
                    break

                _restore_nested_lengths(self._metrics, metric_lengths)
                _restore_nested_lengths(self._logs, log_lengths)
                index = _replacement_index(
                    seed=self.args.seed,
                    global_step=self.state.global_step,
                    proposal_index=proposal_index,
                    attempt=attempts,
                    dataset_size=len(self.train_dataset),
                )
                example = self.train_dataset[index]
                inputs = [dict(example) for _ in inputs]

            if output is None:
                raise RuntimeError("dynamic sampling failed to generate a prompt group")

            exhausted = not informative
            # An exhausted guard must not optimize a format-only advantage from a
            # prediction-degenerate group. The zero-gradient microstep is logged;
            # a persistent exhaustion rate is a corpus or policy problem.
            if exhausted and "advantages" in output:
                output["advantages"].zero_()

            _record_dynamic_sampling_metrics(
                self._metrics[mode],
                attempts=attempts,
                informative=informative,
                rejections=rejections,
                rewards=rewards,
                task_type=str(inputs[0].get("task_type", "")),
            )
            if exhausted and self.dynamic_sampling_exhaustion_policy == "error":
                raise RuntimeError(
                    "DAPO dynamic sampling exhausted "
                    f"{self.dynamic_sampling_max_attempts} proposals without an "
                    "informative answer-reward group"
                )
            return output

    return DynamicSamplingGRPOTrainer


def _grpo_version_options(config: GRPOStageConfig, config_class) -> dict:
    """GRPOConfig fields that only some TRL versions accept."""

    parameters = inspect.signature(config_class).parameters
    options: dict = {}
    if "epsilon_high" in parameters:
        options["epsilon_high"] = config.epsilon_high
    if config.steps_per_generation is not None and "steps_per_generation" in parameters:
        options["steps_per_generation"] = config.steps_per_generation
    return options


def _trainer_args(runtime, *, has_eval: bool, report_to: Sequence[str], accumulation: int) -> dict:
    """The trainer arguments that every stage reads from its runtime.

    The scheduler name is not here: the SFT trainer maps ``wsd_s`` to a
    name that HuggingFace knows, and GRPO passes the name as it is.
    """

    return {
        "output_dir": runtime.output_dir,
        "seed": runtime.seed,
        "per_device_train_batch_size": runtime.per_device_train_batch_size,
        "per_device_eval_batch_size": runtime.per_device_eval_batch_size,
        "gradient_accumulation_steps": accumulation,
        "learning_rate": runtime.learning_rate,
        "max_steps": runtime.max_steps,
        "optim": runtime.optim,
        "weight_decay": runtime.weight_decay,
        "max_grad_norm": runtime.max_grad_norm,
        "adam_beta1": runtime.adam_beta1,
        "adam_beta2": runtime.adam_beta2,
        "adam_epsilon": runtime.adam_epsilon,
        "num_train_epochs": runtime.num_train_epochs,
        "logging_steps": runtime.logging_steps,
        "logging_first_step": True,
        "save_steps": runtime.save_steps,
        "save_strategy": "steps",
        "save_total_limit": runtime.save_total_limit,
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": runtime.eval_steps if has_eval else None,
        # The runner scores step 0 itself when task_eval_on_start is set, and a
        # resumed leg would otherwise score its checkpoint again at its start.
        "eval_on_start": runtime.eval_on_start and has_eval and not runtime.task_eval_on_start,
        "load_best_model_at_end": runtime.load_best_model_at_end and has_eval,
        "metric_for_best_model": (
            getattr(runtime, "metric_for_best_model", "eval_loss") if has_eval else None
        ),
        "greater_is_better": (
            bool(getattr(runtime, "greater_is_better", False)) if has_eval else None
        ),
        "bf16": runtime.bf16,
        "gradient_checkpointing": runtime.gradient_checkpointing,
        "report_to": list(report_to),
    }


class TRLTrainerFactory:
    """Build SFT and GRPO trainers without encoding recipe choices.

    Direct and reasoning SFT both enter through ``build_sft``. Their only difference
    is the completion stored in the dataset. Both GRPO branches enter through
    ``build_grpo``; rollout protocol is carried by the rendered GRPO records while
    optimizer and dynamic-sampling machinery are shared.
    """

    def __init__(self, adapter: AdapterConfig | None = None, *, create_adapter: bool = True):
        self.adapter = adapter or AdapterConfig()
        self.create_adapter = create_adapter

    def _peft_config(self):
        return make_lora_config(self.adapter) if self.create_adapter else None

    def build_sft(
        self,
        *,
        model: Any,
        processing_class: Any,
        train_dataset: Any,
        eval_dataset: Any | None,
        config: SFTStageConfig,
        callbacks: Sequence[Any] | None = None,
        data_collator: Any | None = None,
        grouped: bool = False,
        distillation: tuple[float, float] | None = None,
    ) -> Any:
        SFTConfig, SFTTrainer, _, _ = _trl_classes()
        runtime = config.runtime
        has_eval = eval_dataset is not None
        multi_gpu: dict = {}
        report_to = list(runtime.report_to)
        accumulation = runtime.gradient_accumulation_steps
        if runtime.global_batch_size > 1:
            if isinstance(model, str):
                raise ValueError("multi-GPU SFT needs a preloaded model, not a model name")
            if "LOCAL_RANK" not in os.environ:
                raise ValueError(
                    "A global batch size above 1 needs a torchrun launch (TABGYM_NPROC)."
                )
            accumulation = resolve_gradient_accumulation(
                runtime.global_batch_size, world_size()
            )
            layer_names = decoder_layer_class_names(model)
            if not layer_names:
                raise ValueError(
                    "FSDP found no decoder layer class in the model to wrap."
                )
            multi_gpu = fsdp_options(layer_names)
            if not is_main_process():
                report_to = []
        args = SFTConfig(
            **_trainer_args(
                runtime, has_eval=has_eval, report_to=report_to, accumulation=accumulation,
            ),
            # The trainer class makes the WSD-S scheduler itself; HuggingFace
            # gets a name it knows.
            lr_scheduler_type=(
                "constant" if runtime.lr_scheduler_type == WSD_S else runtime.lr_scheduler_type
            ),
            max_length=config.max_length,
            packing=config.packing,
            completion_only_loss=True,
            # A supplied collator means the rows are already tokenized and carry
            # an explicit label mask. TRL would otherwise retokenize them from
            # prompt/completion, and the Trainer would drop every column the
            # model's forward does not name, taking "labels" with it: the
            # collator then raises KeyError on the first batch it is handed.
            **_answer_mask_options(SFTConfig, data_collator),
            **_warmup_options(SFTConfig, runtime),
            **_memory_options(runtime, SFTConfig),
            **_model_init_kwargs(model, runtime),
            **multi_gpu,
            # The Trainer finds the label names in the forward signature of the
            # model. The forward of a LatentWrapper names no labels, so without
            # this the evaluation computes no loss, logs no eval_loss, and the
            # task metric callback does not add its metrics to log_history.
            **({"label_names": ["labels"]} if config.latent_steps > 0 else {}),
        )
        trainer_base = return_dict_sft_trainer_class(SFTTrainer)
        trainer_class = (
            weighted_sft_trainer_class(trainer_base, distillation)
            if config.answer_weighting != "token_mean" else trainer_base
        )
        if config.latent_steps > 0:
            trainer_class = latent_save_trainer_class(trainer_class)
        if grouped:
            trainer_class = grouped_sft_trainer_class(trainer_class)
        if multi_gpu:
            trainer_class = sharded_resume_trainer_class(trainer_class)
        if has_eval and runtime.metric_for_best_model != "eval_loss":
            trainer_class = no_loss_loop_trainer_class(trainer_class)
        if runtime.lr_scheduler_type == WSD_S:
            trainer_class = wsd_s_trainer_class(trainer_class, runtime)
        trainer = trainer_class(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            peft_config=self._peft_config(),
            callbacks=list(callbacks or ()),
            data_collator=data_collator,
        )
        if config.answer_weighting != "token_mean":
            trainer.model_accepts_loss_kwargs = False
        # TRL's args carry no runtime field of ours; compute_loss reads this.
        trainer.tabgym_runtime = runtime
        return trainer

    def build_grpo(
        self,
        *,
        model: Any,
        processing_class: Any,
        train_dataset: Any,
        reward_funcs: Sequence[Callable[..., list[float]]],
        config: GRPOStageConfig,
        eval_dataset: Any | None = None,
        callbacks: Sequence[Any] | None = None,
    ) -> Any:
        if not reward_funcs:
            raise ValueError("GRPO requires at least one explicit reward function")
        if config.runtime.lr_scheduler_type == WSD_S:
            raise ValueError("GRPO does not support the wsd_s schedule")
        _, _, GRPOConfig, GRPOTrainer = _trl_classes()
        runtime = config.runtime
        has_eval = eval_dataset is not None

        if config.active_sampling:
            if runtime.per_device_train_batch_size != config.num_generations:
                raise ValueError(
                    "DAPO dynamic sampling requires per_device_train_batch_size=num_generations "
                    "on the current single-process implementation so each generation batch is "
                    "exactly one complete prompt group"
                )
            if config.steps_per_generation != 1:
                raise ValueError(
                    "DAPO dynamic sampling requires steps_per_generation=1 so rejected "
                    "prompt groups can be replaced independently"
                )

        server_host = os.environ.get("TABGYM_VLLM_HOST", config.vllm_server_host)
        server_port = int(os.environ.get("TABGYM_VLLM_PORT", config.vllm_server_port))
        group_port = int(os.environ.get("TABGYM_VLLM_GROUP_PORT", config.vllm_group_port))
        args = GRPOConfig(
            **_trainer_args(
                runtime, has_eval=has_eval, report_to=runtime.report_to,
                accumulation=runtime.gradient_accumulation_steps,
            ),
            lr_scheduler_type=runtime.lr_scheduler_type,
            **_warmup_options(GRPOConfig, runtime),
            num_generations=config.num_generations,
            max_completion_length=config.max_completion_length,
            temperature=config.temperature,
            beta=config.beta,
            epsilon=config.epsilon,
            **_grpo_version_options(config, GRPOConfig),
            loss_type=config.loss_type,
            scale_rewards=(False if config.scale_rewards == "none" else config.scale_rewards),
            log_completions=config.log_completions,
            num_completions_to_print=config.num_completions_to_print,
            use_vllm=config.use_vllm,
            vllm_mode=config.vllm_mode,
            vllm_server_host=server_host,
            vllm_server_port=server_port,
            vllm_server_timeout=config.vllm_server_timeout,
            vllm_group_port=group_port,
            **_colocate_options(config, GRPOConfig),
            reward_weights=list(config.reward_weights),
            **_memory_options(runtime, GRPOConfig),
            **_model_init_kwargs(model, runtime),
        )

        effective_reward_funcs = list(reward_funcs)
        trainer_class = GRPOTrainer
        trainer_options: dict[str, Any] = {}
        if config.active_sampling:
            # The runner passes the answer reward first. The recorder observes it
            # without changing the values TRL optimizes.
            answer_reward_recorder = _RewardRecorder(effective_reward_funcs[0])
            effective_reward_funcs[0] = answer_reward_recorder
            trainer_class = _dynamic_sampling_trainer_class(GRPOTrainer)
            trainer_options = {
                "dynamic_sampling_max_attempts": config.active_sampling_max_attempts,
                "dynamic_sampling_answer_reward": answer_reward_recorder,
                "dynamic_sampling_exhaustion_policy": (
                    config.dynamic_sampling_exhaustion_policy
                ),
            }

        return trainer_class(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            reward_funcs=effective_reward_funcs,
            processing_class=processing_class,
            peft_config=self._peft_config(),
            callbacks=list(callbacks or ()),
            **trainer_options,
        )
