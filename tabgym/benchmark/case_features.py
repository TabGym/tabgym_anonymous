"""CASE row embeddings for a fitted baseline, from a cache per support set.

CASE (Schindler et al., 2026, https://github.com/SAP-samples/case) fills the
KV cache of its LLM (`SAP/CASE`, Gemma-3-12B) with labeled rows, then embeds
each row as the last hidden state at its last token. The MulTaBench wrapper
(`multabench/interfaces/case/`, commit 404f996) appends 32 PCA components of
these embeddings, fitted on the training rows, to the input of the model.
Here the labeled rows of the context are the support rows of the episode, so
the embeddings depend on the support set: the GPU stage
(`tools/embed_case_cache.py`) writes one cache file per support set, with the
embeddings of its support rows and of every query row of that set. This
module only reads the cache; a missing set or row is a `KeyError`.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

CASE_COMMIT = "f0bbd5ac0dc73d7b6025ce5a76b67ce567fe0d80"
CASE_MODEL = "SAP/CASE"
CASE_REVISION = "bf2775b4bd4756c16d9e02140fdae82346c291de"
CASE_PCA_COMPONENTS = 32
CASE_SEED = 42
#: The cache layout of the cross-fitted embeddings. A support row is embedded
#: with only the other half of its support set as context, so that it never
#: sees its own label; the query rows are embedded with the whole support set
#: as context, as CASE does. Without the split, at k <= 128 every support row
#: sits in the context with its label, its embedding carries that label, and
#: Causilo trusts the CASE columns too much on the query rows (2026-12-11).
CACHE_VERSION = "crossfit-v1"


def support_key(table_id: str, support_row_ids) -> str:
    """The cache key of a support set: the sha1 of the table id and the sorted support row ids."""

    text = table_id + "\n" + "\n".join(sorted(map(str, support_row_ids)))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def crossfit_halves(table_id: str, support_row_ids) -> tuple[list[str], list[str]]:
    """The two halves of a support set, from a shuffle seeded by the set itself (the same on every host)."""

    rows = sorted(map(str, support_row_ids))
    order = np.random.default_rng(int(support_key(table_id, rows)[:12], 16)).permutation(len(rows))
    shuffled = [rows[i] for i in order]
    middle = len(shuffled) // 2
    return shuffled[:middle], shuffled[middle:]


def _safe_name(table_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", table_id)


class CaseCache:
    """`<directory>/<table>/<support key>.npz`: `row_ids` and float16 `embeddings` (n_rows, hidden)."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._open: dict[str, tuple[dict, np.ndarray]] = {}

    def path(self, table_id: str, support_row_ids) -> Path:
        return self.directory / CACHE_VERSION / _safe_name(table_id) / f"{support_key(table_id, support_row_ids)}.npz"

    def has(self, table_id: str, support_row_ids) -> bool:
        return self.path(table_id, support_row_ids).exists()

    def lookup(self, table_id: str, support_row_ids, row_ids) -> np.ndarray:
        """(n_rows, hidden), float32, of these rows under the context of this support set."""

        path = self.path(table_id, support_row_ids)
        key = str(path)
        if key not in self._open:
            if not path.exists():
                raise KeyError(f"CASE cache has no support set {path.stem} of {table_id}")
            data = np.load(path)
            self._open = {key: ({str(r): i for i, r in enumerate(data["row_ids"])}, data["embeddings"])}
        index, embeddings = self._open[key]
        missing = [r for r in map(str, row_ids) if r not in index]
        if missing:
            raise KeyError(f"CASE cache of support set {path.stem} of {table_id} has no row {missing[:3]}")
        return embeddings[[index[str(r)] for r in row_ids]].astype(np.float32)

    def write(self, table_id: str, support_row_ids, row_ids, embeddings: np.ndarray) -> None:
        path = self.path(table_id, support_row_ids)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, row_ids=np.array([str(r) for r in row_ids]),
                 embeddings=np.asarray(embeddings, np.float16))
        os.replace(tmp, path)


def case_inputs(support: pd.DataFrame, query: pd.DataFrame, support_emb: np.ndarray,
                query_emb: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The frames with `min(32, rows, width)` PCA components of the CASE embeddings appended as `lm_pca_<i>`.

    The PCA is fitted on the support embeddings only, as `CaseTransformer.fit` does on the training rows.
    """

    from sklearn.decomposition import PCA

    # float32, as the MulTaBench wrapper reads the cached embeddings (`case_rows`).
    support_emb = np.asarray(support_emb, np.float32)
    pca = PCA(n_components=min(CASE_PCA_COMPONENTS, *support_emb.shape), random_state=CASE_SEED)
    s_components = pca.fit_transform(support_emb)
    q_components = pca.transform(np.asarray(query_emb, np.float32))
    names = [f"lm_pca_{i}" for i in range(s_components.shape[1])]
    if set(names) & set(map(str, support.columns)):
        raise ValueError(f"{list(support.columns)} already has CASE's column names")
    return (pd.concat([support, pd.DataFrame(s_components, index=support.index, columns=names)], axis=1),
            pd.concat([query, pd.DataFrame(q_components, index=query.index, columns=names)], axis=1))


def real_target_name(family: str) -> str:
    """The target name of the real-target renders that the LLM reads, for the CASE prompt.

    STRABLE tables take the STRABLE map (the v2 renders), the others the
    shared map; an unknown family keeps the stored name `target`.
    """

    import json

    from tabgym.data import target_names as tn

    path = tn.STRABLE_MAP_PATH if family.startswith(tn.STRABLE_PREFIX) else tn.MAP_PATH
    names = json.loads(path.read_text(encoding="utf-8"))["names"]
    return names.get(family, tn.STORED_NAME)


def install_last_logits_only() -> None:
    """Make the CASE model compute the logits of the last position only.

    CASE's prefill keeps only the KV cache of its call, and its embed step
    reads only `hidden_states`, so neither uses the logits. Over a context of
    16,000 tokens their full form needs more memory than a 40 GB A100 has
    (2026-12-11). With `logits_to_keep=1`, the KV cache and the hidden states
    stay the same. Call this before `CaseTransformer` loads its model.
    """

    import case.embedding as embedding

    loader = embedding.AutoModelForCausalLM
    if getattr(loader, "_last_logits_only", False):
        return
    original = loader.from_pretrained

    def from_pretrained(*args, **kwargs):
        model = original(*args, **kwargs)
        forward = model.forward

        def last_logits_forward(*f_args, **f_kwargs):
            f_kwargs.setdefault("logits_to_keep", 1)
            return forward(*f_args, **f_kwargs)

        model.forward = last_logits_forward
        return model

    class Loader:
        _last_logits_only = True

    Loader.from_pretrained = staticmethod(from_pretrained)
    embedding.AutoModelForCausalLM = Loader


#: Free GPU memory to keep beside the two copies of the context's KV cache.
HOST_KV_MARGIN_BYTES = 4 << 30


def _cache_tensors(cache):
    """(layer, attribute name, tensor) of each key and value tensor of a KV cache."""

    import torch

    for layer in getattr(cache, "layers", []):
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            if isinstance(value, torch.Tensor):
                yield layer, name, value


def keep_context_on_host(case) -> bool:
    """Move the context's KV cache to host memory when the GPU cannot hold two copies of it.

    For each embed batch, CASE copies the context's KV cache on the GPU
    (`_prepare_batch_kv`). With a long context (16,000 tokens, about 6 GB for
    Gemma-3-12B) the second copy does not fit a 40 GB card. Here the master
    copy moves to pinned host memory and each batch gets a fresh GPU copy, so
    the values are the same and the GPU holds one copy. It applies when the
    free GPU memory is less than two cache sizes plus HOST_KV_MARGIN_BYTES, or
    always with TABGYM_CASE_HOST_KV=1. Returns True if it moved the cache.
    """

    import copy

    import torch

    cache = getattr(case, "_kv_cache", None)
    if not cache:
        return False
    size = sum(t.numel() * t.element_size() for _, _, t in _cache_tensors(cache))
    forced = os.environ.get("TABGYM_CASE_HOST_KV") == "1"
    if not forced:
        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info()
        if free >= 2 * size + HOST_KV_MARGIN_BYTES:
            return False
    for layer, name, tensor in list(_cache_tensors(cache)):
        host = tensor.to("cpu")
        setattr(layer, name, host.pin_memory() if torch.cuda.is_available() else host)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = case._device

    def prepare(batch_size: int):
        if not case._kv_cache:
            return None
        batch_cache = copy.deepcopy(case._kv_cache)
        for layer, name, tensor in list(_cache_tensors(batch_cache)):
            setattr(layer, name, tensor.to(device, non_blocking=True))
        if batch_size > 1:
            batch_cache.batch_repeat_interleave(batch_size)
        return batch_cache

    case._prepare_batch_kv = prepare
    return True


def embed_support_set(case, x_support: pd.DataFrame, y_support: pd.Series, x_rows: pd.DataFrame) -> np.ndarray:
    """The CASE embeddings of `x_rows` under the context of this support set.

    `case._kv_cache` is cleared first: `CaseTransformer._setup_model` fills the
    context only when it is empty. On out of memory the batch size is halved,
    as in the MulTaBench wrapper.
    """

    case._kv_cache = None
    case.__dict__.pop("_prepare_batch_kv", None)
    case._setup_model(x_support, y_support)
    keep_context_on_host(case)
    while True:
        try:
            return np.asarray(case.embed(x_rows), np.float32)
        except Exception as error:
            if type(error).__name__ != "OutOfMemoryError" or case.batch_size == 1:
                raise
            import torch

            case.batch_size //= 2
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.cuda.empty_cache()
            print(f"Out of GPU memory: retrying with batch size {case.batch_size}", flush=True)
