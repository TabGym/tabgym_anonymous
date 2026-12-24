"""Hybrid attention kernel for models with sliding-window and global layers.

Under ``sdpa``, Transformers gives each sliding-window layer a dense
``[batch, 1, seq, seq]`` mask. A masked SDPA call cannot use the flash
backend, so a sliding layer costs as much as a global one: quadratic time in
the sequence length. Gemma 4 12B has 40 sliding layers (window 1024) and 8
global layers, so on 30k-50k-token episodes most of the attention time goes
to keys that the window masks out.

``sdpa_sliding_flex`` runs a sliding layer through flex attention with a block
mask of the causal window, which skips the masked blocks, and every other
layer through Transformers' SDPA function. The flex path is taken only for a
call without a KV cache (as many keys as queries). For a single sequence the
causal window is the whole mask. For a padded batch, such as a scoring batch,
the kernel reads the padding of each row from the diagonal of the dense mask
and adds it to the window. The padding of a row must be one contiguous span of
real tokens (left or right padding). Any other call (other padding, generation
with a cache) goes to SDPA with the dense mask, so the outputs do not depend on
the path. A query row that is all padding gets zeros from flex attention.

``sdpa_padded_flex`` is the kernel of the evaluation loaders. It also runs the
causal global layers of a padded batch through flex attention, with a block
mask of the causal triangle plus the padding. With a dense mask, SDPA cannot
use its flash backend and computes every query-key score; the block mask skips
the tiles above the diagonal and the padding tiles. A global layer of one
sequence keeps SDPA, which gets no mask and uses the flash backend. A
bidirectional layer (``is_causal`` false, such as a vision tower layer) always
gets SDPA under this kernel.

Call ``resolve_attn_implementation`` on the configured name before
``from_pretrained``; it registers the kernel when the name asks for it.
"""

from __future__ import annotations

from functools import lru_cache

NAME = "sdpa_sliding_flex"
#: The evaluation kernel: ``NAME`` plus flex attention for the causal global
#: layers of a padded batch.
PADDED_NAME = "sdpa_padded_flex"
#: The tile size of flex attention block masks.
BLOCK = 128
#: The largest head dimension that goes through flex attention. The flex kernel
#: of a larger head (Gemma 4 global layers: 512) needs 131-200 KB of shared
#: memory, more than an A100 (163 KB) or an RTX PRO 6000 (99 KB) has, so it
#: fails to compile there. Such a layer gets SDPA.
MAX_FLEX_HEAD_DIM = 256
#: Tiles for a card on which the default flex tiles of a 256-wide head do not
#: fit in shared memory. Inside a Qwen3.5 forward pass on an A40 (99 KB), the
#: default kernel needs 148 KB and fails to compile.
SMALL_TILE_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}
_small_tiles = False
#: Dtypes whose flex kernels do not fit the card even at the small tiles.
_sdpa_dtypes: set = set()


@lru_cache(maxsize=1)
def _compiled_flex():
    import warnings

    import torch
    from torch.nn.attention.flex_attention import flex_attention

    # Inductor's flex attention lowering reads the TF32 setting through the old
    # API, and torch 2.9 warns on that read. The warning is not about our code.
    warnings.filterwarnings("ignore", message="Please use the new API settings to control TF32")
    return torch.compile(flex_attention)


@lru_cache(maxsize=16)
def _window_block_mask(length: int, window: int, device: str):
    from torch.nn.attention.flex_attention import create_block_mask

    def causal_window(batch, head, q_idx, kv_idx):
        # The mask of masking_utils.sliding_window_causal_mask_function.
        return (kv_idx <= q_idx) & (kv_idx > q_idx - window)

    # Without _compile the builder makes the dense length x length mask first:
    # about 21 GiB at 64k tokens, more than a 40 GB A100 has free. The compiled
    # builder gives the same block mask in 0.13 GiB.
    return create_block_mask(causal_window, None, None, length, length, device=device, _compile=True)


def _real_key_spans(attention_mask, batch: int, length: int):
    """Return the first and the end index of the real keys of each row, or None.

    A real token attends to itself, so the diagonal of the dense
    ``[batch, 1, seq, seq]`` mask marks the real keys. The function returns
    None when a row has no real key or real keys that are not contiguous.
    """

    import torch

    if attention_mask is None:
        full = torch.full((batch,), length, dtype=torch.int64)
        return torch.zeros_like(full), full
    if attention_mask.dtype != torch.bool or attention_mask.shape[0] != batch:
        return None
    real = attention_mask[:, 0].diagonal(dim1=-2, dim2=-1)
    positions = torch.arange(length, device=real.device)
    count = real.sum(-1)
    starts = torch.where(real, positions, length).amin(-1)
    ends = torch.where(real, positions + 1, 0).amax(-1)
    if bool(((count == 0) | (ends - starts != count)).any()):
        return None
    return starts, ends


def _padded_window_block_mask(length: int, window: int, starts, ends):
    """Build the block mask of the causal window plus the padding of each row.

    The tile labels come from index ranges, so no dense mask is evaluated. A
    tile is full when every entry is in the window and every key is real, and
    partial when some entry can be. Tiles at the ragged end of the sequence are
    never full, as in ``create_block_mask``.
    """

    import torch
    from torch.nn.attention.flex_attention import BlockMask

    device = starts.device
    tiles = -(-length // BLOCK)
    first = torch.arange(tiles, device=device) * BLOCK
    last = torch.clamp(first + BLOCK, max=length)
    # The key minus the query over a tile pair spans offset - (BLOCK - 1) to offset + (BLOCK - 1).
    offset = first[None, :] - first[:, None]
    window_any = (offset + BLOCK - 1 > -window) & (offset - (BLOCK - 1) <= 0)
    window_all = (offset - (BLOCK - 1) > -window) & (offset + BLOCK - 1 <= 0)
    keys_any = (first[None, :] < ends[:, None]) & (last[None, :] > starts[:, None])
    keys_all = (first[None, :] >= starts[:, None]) & (last[None, :] <= ends[:, None])
    whole = last - first == BLOCK
    full = window_all[None] & keys_all[:, None, :] & whole[None, :, None] & whole[None, None, :]
    partial = window_any[None] & keys_any[:, None, :] & ~full

    def padded_window(batch, head, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx > q_idx - window) & (kv_idx >= starts[batch]) & (kv_idx < ends[batch])

    def blocks(present):
        present = present[:, None]
        indices = torch.argsort(present.to(torch.int8), dim=-1, descending=True, stable=True)
        return present.sum(-1, dtype=torch.int32), indices.to(torch.int32)

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=BLOCK, mask_mod=padded_window, seq_lengths=(length, length),
    )


def sdpa_sliding_flex_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
    return _flex_forward(module, query, key, value, attention_mask, scaling, kwargs, padded_global=False)


def sdpa_padded_flex_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
    return _flex_forward(module, query, key, value, attention_mask, scaling, kwargs, padded_global=True)


def _flex_forward(module, query, key, value, attention_mask, scaling, kwargs, *, padded_global: bool):
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    window = getattr(module, "sliding_window", None)
    batch, heads, length, _ = query.shape
    sdpa = lambda: sdpa_attention_forward(  # noqa: E731
        module, query, key, value, attention_mask, scaling=scaling, **kwargs,
    )
    if key.shape[2] != length or kwargs.get("dropout", 0.0):
        return sdpa()
    if max(query.shape[-1], value.shape[-1]) > MAX_FLEX_HEAD_DIM:
        return sdpa()
    if padded_global and not getattr(module, "is_causal", False):
        # A bidirectional layer, such as a vision tower layer.
        return sdpa()
    if not window:
        # A global layer of one unpadded sequence gets no mask and the flash backend of SDPA.
        if not padded_global or batch == 1 or attention_mask is None:
            return sdpa()
        window = length + BLOCK
    if batch == 1:
        block_mask = _window_block_mask(length, int(window), str(query.device))
    else:
        spans = _real_key_spans(attention_mask, batch, length)
        if spans is None:
            return sdpa()
        starts, ends = (span.to(query.device) for span in spans)
        block_mask = _padded_window_block_mask(length, int(window), starts, ends)
    # Flex attention is not on the autocast list, which SDPA is. With float32
    # weights under bf16 autocast, Gemma 4 gives float32 query and key (after
    # their norms) and a bf16 value, so cast all three as autocast casts SDPA.
    device_type = query.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        query, key, value = (tensor.to(dtype) for tensor in (query, key, value))
    if query.dtype in _sdpa_dtypes:
        return sdpa()
    global _small_tiles
    arguments = {"block_mask": block_mask, "scale": scaling, "enable_gqa": heads != key.shape[1]}
    if _small_tiles:
        arguments["kernel_options"] = SMALL_TILE_OPTIONS
    try:
        output = _compiled_flex()(query, key, value, **arguments)
    except RuntimeError as error:
        if _small_tiles or "No valid triton configs" not in str(error):
            raise
        # The card has too little shared memory for the default tiles. Every
        # later call of this process uses the small tiles.
        _small_tiles = True
        arguments["kernel_options"] = SMALL_TILE_OPTIONS
        try:
            output = _compiled_flex()(query, key, value, **arguments)
        except Exception as retry_error:
            if "No valid triton configs" not in str(retry_error):
                raise
            # Float32 tiles need more shared memory than an RTX PRO 6000 has,
            # even the small tiles. Every later call of this process with this
            # dtype uses SDPA.
            _sdpa_dtypes.add(query.dtype)
            return sdpa()
    return output.transpose(1, 2).contiguous(), None


def register() -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

    AttentionInterface.register(NAME, sdpa_sliding_flex_forward)
    AttentionInterface.register(PADDED_NAME, sdpa_padded_flex_forward)
    for name in (NAME, PADDED_NAME):
        ALL_MASK_ATTENTION_FUNCTIONS.register(name, sdpa_mask)


def resolve_attn_implementation(name: str) -> str:
    """Register the hybrid kernels when ``name`` asks for one, and return ``name``."""

    if name in (NAME, PADDED_NAME):
        register()
    return name
