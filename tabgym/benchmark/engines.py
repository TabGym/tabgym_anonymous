"""Which scoring engine a model can use, and the vLLM settings of each family.

Scoring is vLLM only (``tabgym.benchmark.vllm_scoring``). This module has no
third-party imports, because the Cluster submit scripts read it with the system
Python.
"""

from __future__ import annotations

#: The vLLM release that scores new cells: the scoring venv (TABGYM_VLLM_VENV on
#: the boxes, CLUSTER_SCORING_VLLM_VENV on Cluster, ops/requirements/
#: scoring-vllm032-cu129.txt) has this version.
SCORING_VLLM_VERSION = "0.32.0"

#: Model name prefixes that vLLM does not score. Scoring is vLLM only (2026-11-06),
#: so the list is empty and every model that vLLM loads scores there. On 48 to 64
#: episodes of one STRABLE table (2026-11-05), vLLM 0.32.0 with Transformers 5.19.0
#: agreed with the transformers scorer on Qwen3.5, Llama 3, OLMo 3, Ministral 3 and
#: Gemma 4 12B with a LoRA adapter (median class-probability difference 0.002 to
#: 0.012). Gemma 4 E2B differed by up to 0.30 and changed 2 of 64 answers, so
#: compare a Gemma 4 E2B or E4B result only with other vLLM results.
VLLM_UNSUPPORTED: tuple[str, ...] = ()

#: The attention backend of a family whose heads the flash-attention kernels do
#: not support, by the ``model_type`` of its config (a merged adapter directory
#: has no Hub name). Gemma 4 has 512-wide heads on its global layers.
VLLM_ATTENTION_BACKENDS = {"gemma4": "TRITON_ATTN"}

#: The vLLM context length of a family whose tokenizer makes a 64k-budget prompt
#: longer than the default limit, by the ``model_type`` of its config. The budget
#: counts Qwen3.5 tokens, and Gemma 4 gives up to about 78k tokens for the same
#: prompt. Other families keep the default, because a longer limit needs more KV
#: cache at the start, and a 27B Qwen3.5 cell on a 96 GB card has no margin.
#: A key matches a ``model_type`` that starts with it.
VLLM_MAX_MODEL_LENS = {"gemma4": 131072}

#: Families whose vLLM model loads the tokenizer itself: the Gemma 4 processor
#: reads the image token from it, even with no image in the prompt. The scorer
#: still passes the prompts as token ids from tabgym's own tokenizer loader.
VLLM_TOKENIZER_FAMILIES = ("gemma4",)

#: The default attention backend. FlashInfer's kernels do not compile on the
#: B200 nodes (nvcc 12.8 lacks the cuTensorMap entry points its headers use).
DEFAULT_VLLM_ATTENTION_BACKEND = "FLASH_ATTN"


def vllm_supports(model_name: str) -> bool:
    name = model_name.lower()
    return not any(name.startswith(prefix.lower()) for prefix in VLLM_UNSUPPORTED)


def vllm_attention_backend(model_type: str) -> str:
    for prefix, backend in VLLM_ATTENTION_BACKENDS.items():
        if model_type.startswith(prefix):
            return backend
    return DEFAULT_VLLM_ATTENTION_BACKEND


def vllm_max_model_len(model_type: str, default: int) -> int:
    for prefix, length in VLLM_MAX_MODEL_LENS.items():
        if model_type.startswith(prefix):
            return max(default, length)
    return default


def vllm_loads_tokenizer(model_type: str) -> bool:
    return model_type.startswith(VLLM_TOKENIZER_FAMILIES)
