"""Scoring of rendered episodes with vLLM.

Classification follows ``tabgym.core.inference.score_values_with_metadata`` for
single-token answers: one next-token distribution at the end of the formatted
prompt, the raw log-probabilities (log-softmax over the whole vocabulary, before
any sampling processor) read at the candidate tokens, the option mass as their
summed probability and the class probabilities as their softmax. Each request
names its candidate tokens in ``logprob_token_ids``. vLLM then reads their raw
log-probabilities from the same log-softmax as ``logprobs=-1``, and it does not
send the full vocabulary back to Python.

Regression follows ``task_metrics._generate_number``: greedy decoding of at most
``max_regression_new_tokens`` tokens, cut at the tokenizer's EOS and parsed the
same way. ``RegressionDecoding`` (tabgym.benchmark.regression_decoding) replaces
the greedy string by the median of n samples from one prefill, or, on the
bins100 answer transform, by the expectation over the scored bin strings.

A LoRA adapter is applied by vLLM. For an architecture without vLLM LoRA
support, the caller merges the adapter into the base weights first
(``merged_adapter_dir``) and passes the merged directory as the model.

A prompt that ends in a reasoning marker and a multi-token answer raise; such a
cell runs with the transformers engine, and so does a model that the scoring
vLLM (``engines.SCORING_VLLM_VERSION``) does not score like the transformers
engine (``engines.VLLM_UNSUPPORTED``).
"""

from __future__ import annotations

import json
from collections import Counter
import math
import os
import re
from pathlib import Path
from time import monotonic, perf_counter, sleep
from typing import Any, Callable, Sequence

import numpy as np

from tabgym.benchmark.regression_decoding import RegressionDecoding, combine_samples, sample_seed
from tabgym.core.inference import CandidateScoringResult
from tabgym.prompting.prompt_format import PromptFormatter
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample

ENGINE = "vllm"
#: Log-probability of a token the distribution does not list.
_NO_MASS = -1e9


def local_snapshot(model: str, revision: str | None) -> tuple[str, str | None]:
    """The cached snapshot directory of a Hub model, and no revision; else the model as given.

    vLLM refuses an offline snapshot that lacks the README, LICENSE and
    .gitattributes files of the repository, which our caches often lack. A
    directory names the exact files, and the revision is pinned by the cache path.
    """

    if Path(model).is_dir():
        return model, revision
    from huggingface_hub import hf_hub_download

    try:
        config = hf_hub_download(model, "config.json", revision=revision, local_files_only=True)
    except Exception:
        return model, revision
    return str(Path(config).parent), None


def model_type_of(model: str, revision: str | None) -> str:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model, revision=revision).model_type


def model_limits(model: str, revision: str | None) -> tuple[int | None, list[int]]:
    """The position limit of a model and the EOS ids at which its decoding stops."""

    from transformers import AutoConfig, GenerationConfig

    config = AutoConfig.from_pretrained(model, revision=revision)
    text = getattr(config, "text_config", None) or config
    positions = getattr(text, "max_position_embeddings", None)
    try:
        eos = GenerationConfig.from_pretrained(model, revision=revision).eos_token_id
    except OSError:
        eos = getattr(text, "eos_token_id", None)
    eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
    return positions, eos


def architecture_of(model: str, revision: str | None = None) -> str:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model, revision=revision).architectures[0]


def supports_vllm_lora(architecture: str) -> bool:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.interfaces import supports_lora

    return supports_lora(ModelRegistry._try_load_model_cls(architecture))


def merged_adapter_dir(base: str, revision: str | None, adapter: Path) -> Path:
    """The adapter merged into its base weights, saved once next to the adapter."""

    import torch
    from peft import PeftModel

    from tabgym.benchmark.job import load_base_model

    out = Path(adapter) / "merged-vllm"
    if (out / "config.json").is_file():
        return out
    # The merge runs on the CPU. vLLM starts in this process next, and a model
    # on the GPU keeps memory that vLLM needs (2026-11-06).
    model = PeftModel.from_pretrained(load_base_model(base, revision, device_map="cpu"), str(adapter))
    model = model.merge_and_unload().to(torch.bfloat16)
    # Each process writes its own copy; the first rename wins, and a process
    # that finds the merged copy there already removes its own.
    tmp = out.with_name(f"{out.name}.tmp-{os.getpid()}")
    model.save_pretrained(tmp, safe_serialization=True)
    del model
    from tabgym.prompting.tokenizer_loading import load_tokenizer

    load_tokenizer(str(adapter)).save_pretrained(tmp)
    try:
        tmp.rename(out)
    except OSError:
        if not (out / "config.json").is_file():
            raise
        import shutil

        shutil.rmtree(tmp)
    return out


#: The cap on the running sequences of the vLLM engine, and the smaller cap of
#: the second try. vLLM keeps one linear-attention state block per running
#: sequence of a Qwen3.5 model. With fewer blocks than max_num_seqs, the engine
#: refuses to start. A 27B Qwen3.5 on a 96 GB card has 623 blocks, fewer than
#: the vLLM default of 1024 (2026-11-06). A card with less free memory can have
#: fewer than 256. A step of long scoring prompts never runs 256 sequences.
MAX_NUM_SEQS = 256
FALLBACK_MAX_NUM_SEQS = 32

#: The longest wait for the memory of a failed engine before the second try.
#: The engine core of the first try frees its memory only when its process
#: ends, some seconds after the parent gets the error. Without the wait, the
#: second engine finds less free memory than gpu_memory_utilization asks for and
#: refuses to start (box-b A40 cards, 2026-11-20).
MEMORY_RELEASE_TIMEOUT_S = 120.0
MEMORY_RELEASE_POLL_S = 2.0


def visible_gpus(count: int) -> list[str]:
    """Return the first ``count`` entries of CUDA_VISIBLE_DEVICES, or indices."""
    visible = [entry.strip() for entry in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
               if entry.strip()]
    return (visible or [str(index) for index in range(count)])[:count]


def wait_for_free_memory(utilization: float, count: int,
                         timeout: float = MEMORY_RELEASE_TIMEOUT_S,
                         poll: float = MEMORY_RELEASE_POLL_S) -> None:
    """Wait until each engine GPU has the free memory that vLLM asks for.

    The function reads the memory through NVML, so it makes no CUDA context in
    the parent process. After ``timeout`` seconds it returns, and the engine
    start shows the error. If NVML is not available, it waits 30 seconds, or
    ``timeout`` seconds if that is shorter.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        handles = [pynvml.nvmlDeviceGetHandleByUUID(gpu) if gpu.startswith(("GPU-", "MIG-"))
                   else pynvml.nvmlDeviceGetHandleByIndex(int(gpu))
                   for gpu in visible_gpus(count)]
    except Exception as error:  # noqa: BLE001 - no NVML, or an unknown device entry
        print(f"cannot read GPU memory ({error}); waiting 30 s before the second engine start",
              flush=True)
        sleep(min(timeout, 30.0))
        return
    deadline = monotonic() + timeout
    while True:
        infos = [pynvml.nvmlDeviceGetMemoryInfo(handle) for handle in handles]
        fraction = min(info.free / info.total for info in infos)
        if fraction >= utilization or monotonic() >= deadline:
            print(f"free GPU memory before the second engine start: {fraction:.2f} of the card "
                  f"(vLLM asks for {utilization:.2f})", flush=True)
            return
        sleep(poll)


def start_engine(llm_class: Callable[..., Any], **engine_args: Any) -> Any:
    """Start the vLLM engine; if it fails to start, try once with a smaller cap.

    The engine core runs in a subprocess, and the parent gets only a generic
    startup error, so this function cannot read the cause. The second try costs
    one engine start. Before the second try, the function waits until the
    failed engine core frees its GPU memory. TABGYM_VLLM_MAX_NUM_SEQS sets one
    cap and turns off the second try.
    """
    configured = os.environ.get("TABGYM_VLLM_MAX_NUM_SEQS")
    if configured:
        return llm_class(max_num_seqs=int(configured), **engine_args)
    try:
        return llm_class(max_num_seqs=MAX_NUM_SEQS, **engine_args)
    except Exception as error:  # noqa: BLE001 - vLLM raises a generic RuntimeError
        print(f"vLLM engine did not start with max_num_seqs={MAX_NUM_SEQS} ({error}); "
              f"trying again with max_num_seqs={FALLBACK_MAX_NUM_SEQS}", flush=True)
        wait_for_free_memory(float(engine_args.get("gpu_memory_utilization", 0.9)),
                             int(engine_args.get("tensor_parallel_size", 1)))
        return llm_class(max_num_seqs=FALLBACK_MAX_NUM_SEQS, **engine_args)


class VllmScorer:
    def __init__(self, model: str, revision: str | None, *, dtype: str, tensor_parallel_size: int,
                 max_model_len: int, gpu_memory_utilization: float, image_text: bool,
                 adapter: Path | None = None, quantization: str | None = None):
        from vllm import LLM

        # A card without bfloat16 (Turing, compute 7.5) scores with
        # TABGYM_VLLM_DTYPE=float16. The value does not enter evaluation_id;
        # run_evaluation_job writes it into evaluation.json as vllm_dtype.
        dtype = os.environ.get("TABGYM_VLLM_DTYPE") or dtype
        model, revision = local_snapshot(model, revision)
        positions, self.stop_token_ids = model_limits(model, revision)
        if positions:
            max_model_len = min(max_model_len, positions)
        self.tensor_parallel_size = tensor_parallel_size
        self.lora_request = None
        lora = {}
        if adapter is not None:
            from vllm.lora.request import LoRARequest

            rank = int(json.loads((Path(adapter) / "adapter_config.json").read_text())["r"])
            lora = {"enable_lora": True, "max_loras": 1, "max_lora_rank": rank}
            self.lora_request = LoRARequest("adapter", 1, str(adapter))
        # vLLM reads no VLLM_ATTENTION_BACKEND variable; the backend is an
        # engine argument: flash attention, or the backend of a family whose
        # heads it does not support (engines.VLLM_ATTENTION_BACKENDS).
        from tabgym.benchmark.engines import vllm_attention_backend, vllm_loads_tokenizer, vllm_max_model_len

        model_type = model_type_of(model, revision)
        max_model_len = vllm_max_model_len(model_type, max_model_len)
        if positions:
            max_model_len = min(max_model_len, positions)
        backend = os.environ.get("TABGYM_VLLM_ATTENTION_BACKEND") or vllm_attention_backend(model_type)
        # vLLM 0.32 compiles the FlashInfer sampling kernels at the start
        # unless this variable turns that sampler off; the compile needs ninja
        # and fails on the B200 nodes like the attention kernels.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        # On sm_90 cards (H100, H200), vLLM uses the FlashInfer prefill kernel for the
        # Qwen3.5 linear-attention layers. That kernel also needs the cuTensorMap entry
        # points, so its compile fails. vLLM then tries the compile again for each
        # layer, and a 27B cell used its full 2 h job on these tries (2026-11-05).
        # The Triton kernel is the one that the B200 and RTX 6000 cards use.
        gdn_prefill = os.environ.get("TABGYM_VLLM_GDN_PREFILL_BACKEND", "triton")
        from tabgym.benchmark import gpu_sleep

        self.sleep_mode = gpu_sleep.enabled()
        self.llm = start_engine(
            LLM,
            model=model, revision=revision, dtype=dtype, seed=0,
            **({"attention_backend": backend} if backend else {}),
            **({"gdn_prefill_backend": gdn_prefill} if gdn_prefill else {}),
            tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            logprobs_mode="raw_logprobs", max_logprobs=-1, **lora,
            # Sleep mode lets the scorer free the GPU between two chunks and wake with
            # no model load (tabgym/benchmark/gpu_sleep.py).
            **({"enable_sleep_mode": True} if self.sleep_mode else {}),
            # The prefill tokens of one engine step: the bench variants only
            # (tools/bench_vllm_scoring.py); the vLLM default is as fast.
            **({"max_num_batched_tokens": int(os.environ["TABGYM_VLLM_MAX_NUM_BATCHED_TOKENS"])}
               if os.environ.get("TABGYM_VLLM_MAX_NUM_BATCHED_TOKENS", "0") != "0" else {}),
            # The prompts of one shared support set share their prefix
            # (EvaluationSamplingConfig.shared_support_sets), and each later
            # prompt of the set reads it from this cache. vLLM turns it on by
            # default; the explicit value keeps it on if that default changes.
            enable_prefix_caching=True,
            # FP8 weights: the bench variants only. On 2026-11-06 FP8 changed about
            # 8% of the argmax answers (bf16 run-to-run noise: about 2.5%).
            **({"quantization": quantization} if quantization else {}),
            # The prompts arrive as token ids from our own tokenizer loader, so
            # vLLM loads no tokenizer (its loader fails on some families), except
            # for a family whose model needs it (engines.VLLM_TOKENIZER_FAMILIES).
            skip_tokenizer_init=not vllm_loads_tokenizer(model_type),
            # An image-text checkpoint scores text prompts only: no encoder cache.
            **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if image_text else {}),
        )

    def _generate(self, prompts: list[list[int]], params: Any) -> list[Any]:
        if os.environ.get(PREFIX_WARMUP_ENV) != "1" or len(prompts) < 2:
            return self._generate_once(prompts, params)
        # vLLM shares a prefix only after one request has computed it. If the
        # KV cache holds few long prompts, the requests of one shared support
        # set all compute the same prefix at the same time and preempt each
        # other. One request of each group goes first, then the others read
        # its prefix from the cache.
        params = params if isinstance(params, list) else [params] * len(prompts)
        outputs: list[Any] = [None] * len(prompts)
        for group in prefix_groups(prompts):
            for batch in (group[:1], group[1:]):
                if batch:
                    done = self._generate_once([prompts[i] for i in batch], [params[i] for i in batch])
                    for i, output in zip(batch, done):
                        outputs[i] = output
        return outputs

    def _generate_once(self, prompts: list[list[int]], params: Any) -> list[Any]:
        from vllm.inputs import TokensPrompt

        return self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts], params,
                                 use_tqdm=False, lora_request=self.lora_request)

    def predict(self, tokenizer: Any, examples: Sequence[RenderedTrainingExample],
                formatter: PromptFormatter, *, max_regression_new_tokens: int = 16,
                decoding: RegressionDecoding | None = None,
                ) -> list[dict[str, Any]]:
        """Prediction rows of ``task_metrics.predict_rendered_examples``, in input order.

        Every request of the chunk, classification and regression alike, goes
        to vLLM in one ``generate`` call. Separate calls each drain the engine
        before they return, which leaves the GPU at low occupancy at every
        tail; ``SamplingParams`` are per request, so one call loses nothing.
        """

        from tabgym.benchmark.task_metrics import is_reasoning_prompt

        decoding = decoding or RegressionDecoding()
        classification = [i for i, e in enumerate(examples)
                          if e.source_episode.task_type == TaskType.CLASSIFICATION]
        regression = [i for i, e in enumerate(examples)
                      if e.source_episode.task_type != TaskType.CLASSIFICATION]
        if any(is_reasoning_prompt(examples[i]) for i in classification):
            raise ValueError("the vLLM engine does not score reasoning prompts")
        prompt_ids = self._prompt_ids_batch(tokenizer, examples, formatter)
        encode = _cached_encoder(tokenizer, formatter)
        plans = [(classification, self._classify_requests(
            [examples[i] for i in classification], [prompt_ids[i] for i in classification], encode))]
        regression_examples = [examples[i] for i in regression]
        regression_ids = [prompt_ids[i] for i in regression]
        if decoding.mode == "expected_bin":
            plans.append((regression, self._expected_bin_requests(
                tokenizer, regression_examples, regression_ids, encode)))
        else:
            plans.append((regression, self._regress_requests(
                tokenizer, regression_examples, regression_ids, max_regression_new_tokens, decoding)))
        prompts = [ids for _, plan in plans for ids in plan.prompts]
        params = [one for _, plan in plans for one in plan.params]
        rows: list[dict[str, Any] | None] = [None] * len(examples)
        if not prompts:
            return rows
        started = perf_counter()
        outputs = self._generate(prompts, params)
        seconds = (perf_counter() - started) / len(examples)
        offset = 0
        for indices, plan in plans:
            count = len(plan.prompts)
            for i, row in zip(indices, plan.finish(outputs[offset:offset + count], seconds)):
                rows[i] = row
            offset += count
        return rows

    #: Ask for the whole vocabulary instead of the candidate tokens. The scores
    #: are the same; only the parity benchmark sets it.
    full_vocabulary_logprobs = False

    def _scoring_params(self, token_ids: Sequence[int]) -> Any:
        """One greedy step that returns the raw log-probabilities of ``token_ids``."""

        from vllm import SamplingParams

        if self.full_vocabulary_logprobs:
            return SamplingParams(max_tokens=1, temperature=0.0, logprobs=-1,
                                  flat_logprobs=True, detokenize=False)
        return SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=sorted(set(token_ids)),
                              flat_logprobs=True, detokenize=False)

    def _prompt_ids_batch(self, tokenizer: Any, examples: Sequence[Any],
                          formatter: PromptFormatter) -> list[list[int]]:
        """The token ids of every formatted prompt, from one batch call.

        A fast tokenizer encodes a list in parallel in Rust, with the same ids
        as one call per prompt.
        """

        if not examples:
            return []
        # The launchers set TOKENIZERS_PARALLELISM=false, which makes this call
        # serial while the GPU waits. vLLM starts its engine with spawn, so no
        # fork of this process has the Rust thread pool.
        before = os.environ.get("TOKENIZERS_PARALLELISM")
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        try:
            return shared_prefix_ids(tokenizer, [formatter.wrap(example.prompt) for example in examples],
                                     formatter.add_special_tokens)
        finally:
            if before is None:
                del os.environ["TOKENIZERS_PARALLELISM"]
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = before

    def _classify_requests(self, examples, prompts, encode) -> "_Requests":
        from tabgym.benchmark.task_metrics import _answer_symbols, _classification_prediction

        candidates = []
        for example in examples:
            ids = [encode(str(value)) for value in _answer_symbols(example)]
            if any(len(token_ids) != 1 for token_ids in ids):
                raise ValueError("the vLLM engine scores single-token answers only")
            candidates.append([token_ids[0] for token_ids in ids])

        def finish(outputs, seconds):
            rows = []
            for example, ids, choices, output in zip(examples, prompts, candidates, outputs):
                distribution = _flat_distribution(output)
                selected = np.array([distribution[token] for token in choices], dtype=np.float64)
                top = selected.max()
                weights = np.exp(selected - top)
                rows.append(_classification_prediction(example, CandidateScoringResult(
                    probabilities=weights / weights.sum(),
                    prompt_token_count=len(ids),
                    candidate_token_count=len(choices),
                    forward_passes=1,
                    elapsed_seconds=seconds,
                    option_mass=float(math.exp(top) * weights.sum()),
                )))
            return rows

        return _Requests(prompts, [self._scoring_params(choices) for choices in candidates], finish)

    def _regress_requests(self, tokenizer, examples, prompts, max_new_tokens,
                          decoding: RegressionDecoding) -> "_Requests":
        from vllm import SamplingParams


        # Without a tokenizer vLLM knows no EOS: stop at the ids where generate() stops.
        if decoding.is_greedy:
            params = [SamplingParams(max_tokens=max_new_tokens, temperature=0.0, detokenize=False,
                                     stop_token_ids=self.stop_token_ids)] * len(examples)
        else:
            # One prefill per episode, n samples from it; the seed is the
            # episode's own, so a rescore draws the same samples.
            params = [SamplingParams(max_tokens=max_new_tokens, temperature=decoding.temperature,
                                     n=decoding.samples, seed=sample_seed(example.source_episode.episode_id),
                                     detokenize=False, stop_token_ids=self.stop_token_ids)
                      for example in examples]

        def finish(outputs, seconds):
            return [self._regression_row(tokenizer, example, ids, output, seconds, decoding)
                    for example, ids, output in zip(examples, prompts, outputs)]

        return _Requests(prompts, params, finish)

    @staticmethod
    def _regression_row(tokenizer, example, ids, output, seconds, decoding) -> dict[str, Any]:
        import torch

        from tabgym.benchmark.task_metrics import (
            _generation_runtime, _regression_prediction, _split_generated, parse_number,
        )

        samples = [_split_generated(tokenizer, torch.tensor(list(sample.token_ids)))
                   for sample in output.outputs]
        if decoding.is_greedy:
            generated, count, truncated = samples[0]
            return _regression_prediction(example, (
                parse_number(generated), generated,
                _generation_runtime(len(ids), count, truncated, seconds),
            ))
        texts = [generated for generated, _, _ in samples]
        value, stats = combine_samples([parse_number(text) for text in texts])
        runtime = _generation_runtime(
            len(ids), int(round(sum(count for _, count, _ in samples) / len(samples))),
            all(truncated for _, _, truncated in samples), seconds,
        )
        runtime.update({
            **decoding.record(), **stats,
            "truncated_samples": sum(truncated for _, _, truncated in samples),
            "sample_completions": texts,
        })
        return _regression_prediction(example, (value, texts[0], runtime))

    def _expected_bin_requests(self, tokenizer, examples, prompts, encode) -> "_Requests":
        """The expectation of the bin centres under the model's distribution over the 100 bin strings.

        The tokenizer decides how many tokens a bin string has: Qwen gives two
        digit tokens, OLMo 3 and Llama 3 give one token. The scorer reads one
        next-token distribution for each distinct proper prefix of the bin
        token sequences: the end of the prompt, then (for two-token strings)
        each first token. The requests of one episode stay next to each other,
        so they use its prefix cache. The log-probability of a bin string is
        the sum along its tokens; the 100 values are renormalized, and the mass
        they hold before renormalizing is recorded as ``option_mass`` like a
        classification row.
        """

        from tabgym.core.targets import bin_centres, is_bin_transform

        for example in examples:
            if not is_bin_transform(example.answer_transform):
                raise ValueError("expected_bin decoding needs a bin-ruler answer transform (bins100 or a curve variant)")
        candidates, token_ids, prefixes, following = bin_token_tree(encode)
        prefix_params = [self._scoring_params(sorted(following[prefix])) for prefix in prefixes]
        width = len(prefixes)
        requests = [ids + list(prefix) for ids in prompts for prefix in prefixes]
        params = prefix_params * len(prompts)
        # Each bin ruler has its own centres (tabgym.core.targets.BIN_TRANSFORMS).
        centres = {name: bin_centres(name) for name in {example.answer_transform for example in examples}}

        def finish(outputs, seconds):
            return [self._expected_bin_row(example, ids, outputs[n * width:(n + 1) * width],
                                           prefixes, token_ids, candidates,
                                           centres[example.answer_transform], seconds)
                    for n, (example, ids) in enumerate(zip(examples, prompts))]

        return _Requests(requests, params, finish)

    @staticmethod
    def _expected_bin_row(example, ids, outputs, prefixes, token_ids, candidates, centres,
                          seconds) -> dict[str, Any]:
        distributions = {prefix: _flat_distribution(output) for prefix, output in zip(prefixes, outputs)}
        return expected_bin_row(example, len(ids), distributions, token_ids, candidates, centres, seconds)


def bin_token_tree(encode: Callable[[str], list[int]]):
    """The bin strings, their token ids and the next-token reads they need.

    Returns (candidates, token_ids, prefixes, following): ``prefixes`` are the
    distinct proper prefixes of the bin token sequences (the end of the
    prompt, then, for two-token strings, each first token), and
    ``following[prefix]`` the tokens read after each.
    """

    from tabgym.core.targets import BIN_COUNT

    candidates = [f"{index:02d}" for index in range(BIN_COUNT)]
    token_ids = [tuple(encode(text)) for text in candidates]
    if any(not ids for ids in token_ids) or len(set(token_ids)) != len(token_ids):
        raise ValueError("expected_bin decoding needs a distinct, non-empty encoding of each bin string")
    complete = set(token_ids)
    if any(ids[:end] in complete for ids in token_ids for end in range(1, len(ids))):
        raise ValueError("expected_bin decoding needs bin strings that are not prefixes of each other")
    following: dict[tuple[int, ...], set[int]] = {}
    for ids in token_ids:
        for end in range(len(ids)):
            following.setdefault(ids[:end], set()).add(ids[end])
    prefixes = sorted(following, key=lambda prefix: (len(prefix), prefix))
    return candidates, token_ids, prefixes, following


def expected_bin_row(example, prompt_token_count: int, distributions: dict[tuple[int, ...], dict[int, float]],
                     token_ids, candidates, centres, seconds) -> dict[str, Any]:
    """The prediction row of a bins100 episode from the next-token log-probabilities of each prefix."""

    from tabgym.benchmark.task_metrics import _generation_runtime, _regression_prediction

    # The flat distribution holds the requested tokens; a token absent
    # from it (a truncated fake, a masked vocabulary) carries no mass.
    logits = np.array([sum(distributions[sequence[:end]].get(sequence[end], _NO_MASS)
                           for end in range(len(sequence)))
                       for sequence in token_ids], dtype=np.float64)
    top = logits.max()
    weights = np.exp(logits - top)
    probabilities = weights / weights.sum()
    expected_z = float(np.dot(probabilities, centres))
    source = example.source_episode
    runtime = _generation_runtime(prompt_token_count, max(len(sequence) for sequence in token_ids),
                                  False, seconds)
    runtime.update({
        "decoding": "expected_bin",
        "inference_forward_passes": len(distributions),
        "option_mass": float(math.exp(top) * weights.sum()),
        "bin_probabilities": [float(p) for p in probabilities],
        "expected_z": expected_z,
    })
    return _regression_prediction(
        example, (expected_z, candidates[int(np.argmax(probabilities))], runtime),
        prediction=expected_z * float(source.regression_scale) + float(source.regression_fallback),
    )


class _Requests:
    """The vLLM requests of one task type and the parser of their outputs."""

    def __init__(self, prompts: list[list[int]], params: list[Any],
                 finish: Callable[[list[Any], float], list[dict[str, Any]]]):
        self.prompts, self.params, self.finish = prompts, params, finish


from tabgym.prompting.csv_template import is_csv_prompt  # noqa: E402

#: The start of the query part of a natural-v2 prompt. In a shared-support
#: corpus, the prompts of one support set are identical up to this text.
QUERY_MARKER = "\n\n[Query row]"
#: The same start in a ``tabgym-rows-v4`` prompt: the header of the last numbered row.
NUMBERED_QUERY_MARKER = re.compile(r"\n\n\[Row \d+\](?=\n)")
#: The header of the per-query block of nearest labeled rows
#: (``RenderingConfig.nearest_support_rows``). It comes after the shared support
#: block, so in a prompt that has it the query part starts here.
NEAREST_MARKER = "\n\nMost similar labeled examples:"


def split_query(text: str) -> tuple[str, str, str]:
    """(shared head, marker, query part) of a prompt.

    The split is at the last ``QUERY_MARKER``. If the head before it holds a
    ``NEAREST_MARKER``, the split moves to the last one, so the per-query block
    goes with the query part and the head stays the same for every query of a
    support set. ``marker + query part`` is the text after the head.
    """

    head, marker, tail = text.rpartition(QUERY_MARKER)
    if not marker and is_csv_prompt(text):
        # A CSV prompt: the query row is the last line (tabgym.prompting.csv_template).
        return text.rpartition("\n")
    if not marker:
        last = None
        for last in NUMBERED_QUERY_MARKER.finditer(text):
            pass
        if last is not None:
            return text[:last.start()], last.group(0), text[last.end():]
    if marker and NEAREST_MARKER in head:
        shared, nearest, block = head.rpartition(NEAREST_MARKER)
        return shared, nearest, block + marker + tail
    return head, marker, tail


#: With "1", VllmScorer scores one request of each shared-prefix group before
#: the others of the group (prefix_groups). Use it for prompts so long that the
#: KV cache holds only a few of them. It does not change a prediction, so it is
#: not part of the evaluation identity.
PREFIX_WARMUP_ENV = "TABGYM_VLLM_PREFIX_WARMUP"
#: The prompt tokens that identify a group: the prompts of one support set
#: share far more than this, and two sets differ inside it (their first
#: labeled rows differ). A collision only joins two groups.
PREFIX_KEY_TOKENS = 4096


def prefix_groups(prompts: Sequence[Sequence[int]]) -> list[list[int]]:
    """Indices of ``prompts`` grouped by their first PREFIX_KEY_TOKENS tokens, in first-seen order."""

    groups: dict[tuple[int, ...], list[int]] = {}
    for index, ids in enumerate(prompts):
        groups.setdefault(tuple(ids[:PREFIX_KEY_TOKENS]), []).append(index)
    return list(groups.values())


def shared_prefix_ids(tokenizer: Any, texts: Sequence[str], add_special_tokens: bool) -> list[list[int]]:
    """The token ids of each text, with each prefix that two or more texts share tokenized once.

    A text splits at its query part (``split_query``). The prefixes that two or more
    texts share are tokenized once, and each text adds the ids of its own
    query part. For each shared prefix, the function also tokenizes one whole
    text and compares; if the ids differ, every text of that prefix is
    tokenized whole. The ids are therefore the ids of whole-text tokenization.
    """

    def encode(batch: list[str], special: bool) -> list[list[int]]:
        # A fast tokenizer fails on an empty list.
        return list(tokenizer(batch, add_special_tokens=special).input_ids) if batch else []

    parts = [split_query(text) for text in texts]
    counts = Counter(head for head, marker, _ in parts if marker)
    shared = sorted(head for head, count in counts.items() if count > 1)
    if not shared:
        return encode(list(texts), add_special_tokens)
    head_ids = dict(zip(shared, encode(shared, add_special_tokens)))
    first = {}
    for index, (head, marker, _) in enumerate(parts):
        if marker and head in head_ids:
            first.setdefault(head, index)
    tail_positions = [i for i, (head, marker, _) in enumerate(parts) if marker and head in head_ids]
    tail_ids = dict(zip(tail_positions, encode([parts[i][1] + parts[i][2] for i in tail_positions], False)))
    checks = dict(zip(first.values(), encode([texts[i] for i in first.values()], add_special_tokens)))
    good = {head for head, index in first.items() if checks[index] == head_ids[head] + tail_ids[index]}
    whole = [i for i, (head, _, _) in enumerate(parts) if i not in tail_ids or head not in good]
    ids: dict[int, list[int]] = dict(zip(whole, encode([texts[i] for i in whole], add_special_tokens)))
    for index in tail_positions:
        if parts[index][0] in good:
            ids[index] = head_ids[parts[index][0]] + tail_ids[index]
    return [list(ids[index]) for index in range(len(texts))]


def _cached_encoder(tokenizer: Any, formatter: PromptFormatter) -> Callable[[str], list[int]]:
    """Encode an answer string as the scored continuation, once per distinct string."""

    cache: dict[str, list[int]] = {}

    def encode(text: str) -> list[int]:
        if text not in cache:
            cache[text] = tokenizer.encode(formatter.continuation(text), add_special_tokens=False)
        return cache[text]

    return encode


class IncompleteOutputError(RuntimeError):
    """vLLM returned a request without the log-probabilities of its first token.

    This occurs when vLLM aborts the requests of a running `generate` call, for
    example when SIGTERM of a Slurm preemption also reaches the engine process.
    """


def _flat_distribution(output: Any) -> dict[int, float]:
    completion = output.outputs[0] if output.outputs else None
    flat = getattr(completion, "logprobs", None)
    if flat is None or not flat.start_indices:
        reason = getattr(completion, "finish_reason", None)
        raise IncompleteOutputError(
            f"vLLM returned no log-probabilities for request {getattr(output, 'request_id', '?')} "
            f"(finish_reason={reason!r})")
    lo, hi = flat.start_indices[0], flat.end_indices[0]
    return dict(zip(flat.token_ids[lo:hi], flat.logprobs[lo:hi]))
