"""Fresh-process evaluation jobs for completed, immutable training stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
import os
import socket
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Sequence

if TYPE_CHECKING:
    from tabgym.benchmark.regression_decoding import RegressionDecoding

from tabgym.core import safe_stop
from tabgym.benchmark import dataset_shards, gpu_sleep
from tabgym.core.artifacts import checkpoint_weights_sha256, read_json, write_json_atomic
from tabgym.benchmark.aggregate import AggregationJobConfig
from tabgym.benchmark.predictions import materialize_prediction_rows
from tabgym.benchmark.task_metrics import (
    aggregate_prediction_rows, evaluate_rendered_examples, is_reasoning_prompt,
)
from tabgym.core.ids import canonical_json, stable_id
from tabgym.post_training.job import TrainingJobConfig
from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest
from tabgym.post_training.wsd_schedule import ANNEALED_DIR
from tabgym.core.paths import identity_artifact_path, resolve_path_fields


#: The end of the benchmark label of a probe cell (``EvaluationJobConfig.probe``).
PROBE_SUFFIX = "-probe"


@dataclass(frozen=True)
class EvaluationJobConfig:
    """Identity-complete evaluation of one exported adapter on one frozen corpus."""

    training_config_path: str
    training_job_id: str
    eval_artifact_dir: str
    eval_manifest_id: str
    output_dir: str
    metric_prefix: str = "test"
    max_regression_new_tokens: int = 16
    #: Greedy decoding budget for a CoT-ended prompt's rationale and answer line.
    max_reasoning_new_tokens: int = 1024
    inference_batch_size: int = 1
    table_bootstrap_replicates: int = 0
    table_bootstrap_seed: int = 20260812
    benchmark: str | None = None
    model_label: str | None = None
    support_size: int | None = None
    task_types: tuple[Literal["classification", "regression"], ...] = (
        "classification", "regression",
    )
    evaluator_version: str = "tabgym-task-metrics-v2"
    checkpoint_step: int | None = None
    checkpoint_sha256: str | None = None
    #: Merge the LoRA weights into the base weights before scoring. The merged
    #: model scores about 1.45 times faster, and its probabilities differ from
    #: the unmerged model by bf16 rounding (at most 0.03, as much as a change
    #: of batch size).
    merge_adapter: bool = False
    #: ``vllm`` scores through vLLM, with the adapter applied by vLLM LoRA (or
    #: merged into the base weights for an architecture without vLLM LoRA) and
    #: tensor parallelism over the visible GPUs. ``fork`` scores a shared-support
    #: corpus with ``tabgym.benchmark.fork_scoring`` (classification and the
    #: bins100 expected_bin readout; it needs the fla kernels of the Qwen3.5
    #: venv). Enters the evaluation id when not transformers.
    engine: Literal["transformers", "vllm", "fork"] = "transformers"
    #: How a regression point estimate is read (tabgym.benchmark
    #: .regression_decoding): ``greedy`` is the greedy string; ``sample_median``
    #: the median of ``regression_samples`` samples at
    #: ``regression_temperature``; ``expected_bin`` the expectation over the
    #: bins100 answer strings. The two sampled modes run on the vLLM engine and
    #: enter the evaluation id.
    regression_decoding: Literal["greedy", "sample_median", "expected_bin"] = "greedy"
    regression_samples: int = 16
    regression_temperature: float = 1.0
    #: Let budget reuse (tabgym.benchmark.budget_reuse) copy the rows of a
    #: finished cell that another engine scored. The transformers and vLLM
    #: scorers agree to a median class-probability difference of 0.013 on the
    #: same episodes. The field does not enter the evaluation id. The reuse
    #: record gives the engine of each source cell.
    cross_engine_reuse: bool = False
    #: Output directories of finished cells whose prediction rows budget reuse
    #: may copy by content. A render of a subset split gives each episode a new
    #: episode id and split id, so the match by episode id finds nothing. Here a
    #: row matches when the episode, the prompt, the completions and the answer
    #: strings are byte-identical apart from these two ids. The copied row gets
    #: the target episode id. The field does not enter the evaluation id. The
    #: reuse record names each source cell with ``match: content``.
    content_match_sources: tuple[str, ...] = ()
    #: Score a checkpoint of a run that is not finished and that has no annealed
    #: copy (the learning rate is not at zero at that step). The cell is a
    #: diagnostic of the run and never a reported result: its benchmark label
    #: must end in ``-probe``, so no loader files it under a reported label.
    probe: bool = False

    PATH_FIELDS: ClassVar[tuple[str, ...]] = (
        "training_config_path", "eval_artifact_dir", "output_dir",
    )

    def validate(self) -> None:
        if (self.checkpoint_step is None) != (self.checkpoint_sha256 is None):
            raise ValueError("checkpoint step and adapter checksum must be supplied together")
        if self.checkpoint_step is not None and (
            self.checkpoint_step < 1 or len(self.checkpoint_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.checkpoint_sha256)
        ):
            raise ValueError("invalid checkpoint step or SHA256")
        if not all((
            self.training_config_path, self.training_job_id, self.eval_artifact_dir,
            self.eval_manifest_id, self.output_dir, self.metric_prefix,
            self.evaluator_version,
        )):
            raise ValueError("evaluation job fields cannot be empty")
        if self.max_regression_new_tokens < 1:
            raise ValueError("max_regression_new_tokens must be positive")
        if self.max_reasoning_new_tokens < 1:
            raise ValueError("max_reasoning_new_tokens must be positive")
        if self.inference_batch_size < 1:
            raise ValueError("inference_batch_size must be positive")
        if self.table_bootstrap_replicates < 0:
            raise ValueError("table_bootstrap_replicates cannot be negative")
        if "/" in self.metric_prefix:
            raise ValueError("metric_prefix must be a single namespace component")
        if self.probe and (self.checkpoint_step is None or not str(self.benchmark or "").endswith(PROBE_SUFFIX)):
            raise ValueError(f"a probe cell needs a checkpoint step and a benchmark label that ends in {PROBE_SUFFIX!r}")
        if (self.benchmark is None) != (self.model_label is None):
            raise ValueError("evaluation benchmark and model label must be supplied together")
        if self.support_size is not None and self.support_size < 0:
            raise ValueError("evaluation support size cannot be negative")
        if not self.task_types or len(set(self.task_types)) != len(self.task_types):
            raise ValueError("evaluation task types must be non-empty and unique")
        if set(self.task_types) - {"classification", "regression"}:
            raise ValueError("evaluation task types must be classification or regression")
        if self.engine not in ("transformers", "vllm", "fork"):
            raise ValueError("evaluation engine must be transformers, vllm or fork")
        decoding = self.decoding  # validates the three decoding fields
        if decoding.mode == "expected_bin" and self.engine not in ("vllm", "fork"):
            raise ValueError("regression_decoding 'expected_bin' scores with the vllm or fork engine")
        elif not decoding.is_greedy and decoding.mode != "expected_bin" and self.engine != "vllm":
            raise ValueError(f"regression_decoding {decoding.mode!r} scores with the vllm engine")
        if self.engine == "fork" and "regression" in self.task_types and decoding.mode != "expected_bin":
            raise ValueError("the fork engine scores regression with the expected_bin readout only")

    @property
    def decoding(self) -> RegressionDecoding:
        from tabgym.benchmark.regression_decoding import RegressionDecoding

        return RegressionDecoding(
            self.regression_decoding, self.regression_samples, self.regression_temperature,
        )

    @property
    def evaluation_id(self) -> str:
        # vLLM schedules each chunk itself and the fork scorer sizes its own
        # batches; neither reads the batch size, so it cannot change their score.
        batch = 1 if self.engine in ("vllm", "fork") else self.inference_batch_size
        return self._identity_id(batch)

    def legacy_evaluation_id(self, inference_batch_size: int) -> str:
        """The id that a vLLM cell at this batch size had before 2026-11-21."""

        return self._identity_id(inference_batch_size)

    @property
    def accepted_evaluation_ids(self) -> tuple[str, ...]:
        """The current id, then for vLLM the old ids of all batch sizes up to 64.

        Before 2026-11-21, a vLLM id held the batch size when it was not 1. A
        partial or a result of such a cell continues under the current id.
        """

        if self.engine != "vllm":
            return (self.evaluation_id,)
        return (self.evaluation_id, *(self.legacy_evaluation_id(batch)
                                      for batch in range(2, LEGACY_VLLM_MAX_BATCH + 1)))

    def _identity_id(self, inference_batch_size: int) -> str:
        self.validate()
        identity = {
            "training_job_id": self.training_job_id,
            "eval_manifest_id": self.eval_manifest_id,
            "metric_prefix": self.metric_prefix,
            "max_regression_new_tokens": self.max_regression_new_tokens,
            "evaluator_version": self.evaluator_version,
        }
        if self.checkpoint_step is not None:
            identity.update(checkpoint_step=self.checkpoint_step,
                            checkpoint_sha256=self.checkpoint_sha256)
        if self.table_bootstrap_replicates:
            identity.update({
                "table_bootstrap_replicates": self.table_bootstrap_replicates,
                "table_bootstrap_seed": self.table_bootstrap_seed,
            })
        if inference_batch_size != 1:
            identity["inference_batch_size"] = inference_batch_size
        if self.merge_adapter:
            identity["merge_adapter"] = True
        if self.engine != "transformers":
            identity["engine"] = self.engine
        # Greedy is every existing cell; a sampled readout is a new identity.
        identity.update(self.decoding.identity())
        # Only a CoT-ended corpus decodes, and the default keeps every existing
        # evaluation identity intact.
        if self.max_reasoning_new_tokens != 1024:
            identity["max_reasoning_new_tokens"] = self.max_reasoning_new_tokens
        if self.benchmark is not None:
            identity.update({
                "benchmark": self.benchmark,
                "model_label": self.model_label,
                "support_size": self.support_size,
            })
        if self.task_types != ("classification", "regression"):
            identity["task_types"] = self.task_types
        return stable_id("evaluation", identity)

    def to_dict(self) -> dict[str, Any]:
        return {"evaluation_id": self.evaluation_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvaluationJobConfig":
        data = resolve_path_fields(dict(payload), cls.PATH_FIELDS)
        expected_id = data.pop("evaluation_id", None)
        data["task_types"] = tuple(data.get(
            "task_types", ("classification", "regression")
        ))
        data["content_match_sources"] = tuple(data.get("content_match_sources", ()))
        config = cls(**data)
        config.validate()
        if expected_id is not None and expected_id not in config.accepted_evaluation_ids:
            raise ValueError("evaluation job identity mismatch")
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> "EvaluationJobConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("evaluation configuration root must be an object")
        return cls.from_dict(payload)


#: Model families whose checkpoints are multimodal ``*ForConditionalGeneration``
#: wrappers (Qwen3.5, Gemma 4, Ministral 3) that AutoModelForCausalLM cannot load.
IMAGE_TEXT_FAMILIES = ("qwen3.5", "qwen3.8", "gemma-4", "ministral-3")


def uses_image_text_class(name_or_path: str) -> bool:
    """True for a checkpoint that loads through AutoModelForImageTextToText."""

    return any(family in name_or_path.lower() for family in IMAGE_TEXT_FAMILIES)


def load_base_model(name_or_path: str, revision: str | None, *, bf16: bool = True,
                    device_map: str = "auto"):
    """Load the frozen base model the way every evaluation and adapter load does.

    The model uses the ``sdpa_padded_flex`` kernel, which runs the masked
    attention of padded scoring batches through flex attention.
    """

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    from tabgym.core.sliding_flex_attention import PADDED_NAME, resolve_attn_implementation

    model_class = (
        AutoModelForImageTextToText
        if uses_image_text_class(name_or_path)
        else AutoModelForCausalLM
    )
    return model_class.from_pretrained(
        name_or_path,
        revision=revision,
        dtype=torch.bfloat16 if bf16 else torch.float32,
        device_map=device_map,
        attn_implementation=resolve_attn_implementation(PADDED_NAME),
    )


def load_tokenizer_from(path: str):
    from tabgym.prompting.tokenizer_loading import load_tokenizer

    return load_tokenizer(path)


def load_exported_adapter(
    training: TrainingJobConfig, adapter_path: str | Path, *, latent_steps: int = 0,
    merge: bool = False,
):
    """Load base model, tokenizer, and exported LoRA adapter in a fresh process.

    A positive `latent_steps` wraps the model in a `LatentWrapper`. With `merge`,
    the LoRA weights go into the base weights, so a forward pass does not run
    the adapter matrices of each layer.
    """

    from peft import PeftModel

    tokenizer = load_tokenizer_from(str(adapter_path))
    runtime = training.sft.runtime if training.sft is not None else training.grpo.runtime
    base = load_base_model(
        training.base_model_name_or_path, training.model_revision, bf16=runtime.bf16,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    if merge:
        model = model.merge_and_unload()
    if latent_steps > 0:
        from tabgym.post_training.latent_model import LatentWrapper, latent_answer_marker_ids

        model = LatentWrapper(
            model, latent_steps=latent_steps,
            answer_marker_ids=latent_answer_marker_ids(tokenizer),
        )
    return model, tokenizer


def load_vllm_scorer(training: TrainingJobConfig, adapter_path: str | Path,
                     stage_metadata: dict[str, Any], *, merge: bool = False):
    """A vLLM scorer of the base model with the exported adapter, and its tokenizer.

    vLLM applies the adapter as LoRA. With ``merge`` (the ``merge_adapter`` field,
    which enters the evaluation id), or for an architecture without vLLM LoRA, the
    adapter is merged into the base weights once and vLLM loads the merged copy.
    The layers are split over the visible GPUs by tensor parallelism.

    The process keeps each scorer that it loads. A later evaluation of the same
    adapter in the same process (``tabgym.benchmark.evaluate_many``) uses it and
    does not load the model again.
    """

    key = (training.base_model_name_or_path, training.model_revision, str(adapter_path), merge)
    if key not in _VLLM_SCORERS:
        _VLLM_SCORERS[key] = _load_vllm_scorer(training, adapter_path, stage_metadata, merge=merge)
    return _VLLM_SCORERS[key]


#: The vLLM scorers of this process, by (base model, revision, adapter path, merge).
_VLLM_SCORERS: dict[tuple, tuple[Any, Any]] = {}


def _load_vllm_scorer(training: TrainingJobConfig, adapter_path: str | Path,
                      stage_metadata: dict[str, Any], *, merge: bool = False):
    import torch

    from tabgym.benchmark.vllm_scoring import (
        VllmScorer, architecture_of, merged_adapter_dir, supports_vllm_lora,
    )

    from tabgym.benchmark.engines import vllm_supports

    if int(stage_metadata.get("latent_steps", 0) or 0) > 0:
        raise ValueError("a latent run scores with the transformers engine")
    if not vllm_supports(training.base_model_name_or_path):
        raise ValueError(f"vLLM cannot load {training.base_model_name_or_path}; "
                         "score with the transformers engine")
    tokenizer = load_tokenizer_from(str(adapter_path))
    base, revision = training.base_model_name_or_path, training.model_revision
    if training.full_finetune:
        # The checkpoint is the whole model; vLLM loads it in place of the base.
        model, model_revision, adapter = str(adapter_path), None, None
    elif not merge and supports_vllm_lora(architecture_of(base, revision)):
        model, model_revision, adapter = base, revision, Path(adapter_path)
    else:
        model, model_revision, adapter = str(merged_adapter_dir(base, revision, Path(adapter_path))), None, None
    scorer = VllmScorer(
        model, model_revision, dtype="bfloat16",
        tensor_parallel_size=max(torch.cuda.device_count(), 1),
        max_model_len=VLLM_MAX_MODEL_LEN, gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        image_text=uses_image_text_class(base), adapter=adapter,
    )
    print(f"loaded {base}@{(revision or '')[:8]} in vLLM with "
          f"{'full-finetune weights' if training.full_finetune else 'LoRA adapter' if adapter is not None else 'merged adapter'}"
          f" {adapter_path}", flush=True)
    return scorer, tokenizer


#: The longest formatted prompt vLLM accepts: the 64k render budget and the chat wrapper.
#: TABGYM_VLLM_MAX_MODEL_LEN sets another length for a render with a larger budget
#: (up to the model's positions). It does not change a prediction, so it is not
#: part of the evaluation identity.
VLLM_MAX_MODEL_LEN = int(os.environ.get("TABGYM_VLLM_MAX_MODEL_LEN", "73728"))
#: The share of the card that vLLM takes. TABGYM_VLLM_GPU_MEMORY_UTILIZATION sets a
#: smaller share when another process already holds part of the card. It does
#: not change a prediction, so it is not part of the evaluation identity.
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("TABGYM_VLLM_GPU_MEMORY_UTILIZATION", "0.9"))


def evaluate_with_fork(scorer: Any, tokenizer: Any, examples: Sequence[Any], *,
                       max_regression_new_tokens: int = 16, max_reasoning_new_tokens: int = 1024,
                       inference_batch_size: int = 1, formatter: Any = None,
                       ) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """``evaluate_rendered_examples`` through a ``ForkScorer``."""

    rows = scorer.predict(tokenizer, examples, formatter)
    return aggregate_prediction_rows(rows), rows


def evaluate_with_vllm(scorer: Any, tokenizer: Any, examples: Sequence[Any], *,
                       max_regression_new_tokens: int = 16, max_reasoning_new_tokens: int = 1024,
                       inference_batch_size: int = 1, formatter: Any = None,
                       decoding: Any = None,
                       ) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """``evaluate_rendered_examples`` through a ``VllmScorer``."""

    rows = scorer.predict(tokenizer, examples, formatter,
                          max_regression_new_tokens=max_regression_new_tokens,
                          decoding=decoding)
    return aggregate_prediction_rows(rows), rows


def evaluation_run_name(training: TrainingJobConfig, config: EvaluationJobConfig) -> str:
    """A W&B run name that says what was evaluated where.

    The model label (the leaderboard label, for example
    ``qwen35-9b-chat-scale-end-8000-tables-1-epoch-2798c420``) or, without one,
    the training run's own W&B name, followed by ``eval``, the benchmark and the
    support size: ``<label>-eval-beyondarena-k32``. Retries still share the
    run through ``id=evaluation_id``; the name is for the human reading the
    project page.
    """

    base = config.model_label or training.wandb.run_name or training.job_id
    parts = [base, "eval"]
    if config.benchmark:
        parts.append(str(config.benchmark))
    if config.support_size is not None:
        parts.append(f"k{config.support_size}")
    if config.checkpoint_step is not None:
        parts.append(f"step{config.checkpoint_step}")
    if config.metric_prefix != "test":
        parts.append(config.metric_prefix)
    return "-".join(parts)


def _reports_to_wandb(training: TrainingJobConfig) -> bool:
    runtime = training.sft.runtime if training.sft is not None else training.grpo.runtime
    return training.wandb.mode != "disabled" and "wandb" in runtime.report_to


class DuplicateEvaluationError(RuntimeError):
    """Another machine finished or runs now the same evaluation."""


#: Set to ``1`` to run an evaluation that W&B shows as done or live on another host.
ALLOW_DUPLICATE_EVALUATION_ENV = "ICLLM_ALLOW_DUPLICATE_EVALUATION"
#: A run with a heartbeat younger than this is live; an older one is dead.
LIVE_HEARTBEAT_WINDOW = timedelta(minutes=15)


def _short_host(host: str | None) -> str:
    return (host or "").split(".")[0]


def refuse_duplicate_evaluation(
    training: TrainingJobConfig,
    config: EvaluationJobConfig,
    *,
    api_factory: Callable[[], Any] | None = None,
    now: datetime | None = None,
    host: str | None = None,
) -> None:
    """Stop an evaluation that another machine already did or does now.

    Each machine has its own artifact root, so the local ``evaluation.json``
    cannot show work on a different machine. The W&B run is the one record
    that all machines share, and its id is ``evaluation_id``. The check
    refuses the job in two cases:

    - The run summary holds ``<metric_prefix>/evaluation_id``. Only a complete
      evaluation writes this key.
    - The run is live on a different host: its state is ``running`` and its
      last heartbeat is inside ``LIVE_HEARTBEAT_WINDOW``. A restart on the same
      host continues from its local partial predictions and passes. A Slurm job
      that the scheduler requeued (after a preemption) passes on any host when
      the run records the same ``SLURM_JOB_ID``: Slurm stopped the earlier
      attempt before it started this one.

    The check passes if the job does not report to W&B, if the run does not
    exist, or if ``ICLLM_ALLOW_DUPLICATE_EVALUATION=1``. If W&B does not
    answer, the job continues with a warning.
    """

    if not _reports_to_wandb(training) or training.wandb.mode == "offline":
        return
    if os.environ.get(ALLOW_DUPLICATE_EVALUATION_ENV) == "1":
        return
    try:
        if api_factory is None:
            import wandb

            api_factory = lambda: wandb.Api(timeout=30)  # noqa: E731
        api = api_factory()
        path = "/".join(
            part for part in (training.wandb.entity, training.wandb.project, config.evaluation_id)
            if part
        )
        try:
            run = api.run(path)
        except Exception as error:
            if "not found" in str(error).lower():
                return
            raise
        summary = dict(run.summary or {})
        run_host = (run.metadata or {}).get("host")
        heartbeat = run._attrs.get("heartbeatAt") if hasattr(run, "_attrs") else None
    except Exception as error:  # pragma: no cover - backend/network dependent
        warnings.warn(
            f"W&B duplicate check unavailable; continuing: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    where = f"W&B run {path} (last host {run_host or 'unknown'})"
    if summary.get(f"{config.metric_prefix}/evaluation_id") == config.evaluation_id:
        raise DuplicateEvaluationError(
            f"{where} already holds the complete result of {config.evaluation_id}. "
            "Sync that result to this machine instead of a second scoring, "
            f"or set {ALLOW_DUPLICATE_EVALUATION_ENV}=1 to score it again."
        )
    if run.state != "running" or not heartbeat:
        return
    if _short_host(run_host) == _short_host(host or socket.gethostname()):
        return
    slurm_job = os.environ.get("SLURM_JOB_ID")
    if slurm_job and str(dict(getattr(run, "config", None) or {}).get("slurm_job_id")) == slurm_job:
        return
    beat = datetime.fromisoformat(str(heartbeat).replace("Z", "+00:00"))
    if beat.tzinfo is None:
        beat = beat.replace(tzinfo=timezone.utc)
    if (now or datetime.now(timezone.utc)) - beat < LIVE_HEARTBEAT_WINDOW:
        raise DuplicateEvaluationError(
            f"{where} scores {config.evaluation_id} now (last heartbeat {heartbeat}). "
            f"Stop one of the two jobs, or set {ALLOW_DUPLICATE_EVALUATION_ENV}=1."
        )


def evaluation_wandb_settings():
    """W&B settings for an evaluation run, with fewer requests to the server.

    W&B limits the file-stream requests of each project, and all runs of the
    project share that limit. A run sends one request each 15 s by default.
    Many evaluation cells at the same time then get HTTP 429 replies. These
    settings send one request each 60 s and take system stats each 60 s.
    """
    import wandb

    return wandb.Settings(x_file_stream_transmit_interval=60, x_stats_sampling_interval=60)


def _init_evaluation_wandb(training: TrainingJobConfig, config: EvaluationJobConfig):
    import wandb

    if not _reports_to_wandb(training):
        return None
    try:
        # The W&B service starts with SIGTERM ignored, so a stop of the unit
        # leaves it alive to close the run (tabgym.core.safe_stop.tracking_survives_stop).
        with safe_stop.tracking_survives_stop():
            run = wandb.init(
                project=training.wandb.project,
                entity=training.wandb.entity,
                # A full-suite evaluation is a separate immutable job. Reopening the
                # training run is unsafe when several support-size evaluations run
                # concurrently and can also require permission to update an older
                # run. The evaluation identity gives retries stable W&B semantics.
                id=config.evaluation_id,
                resume="allow",
                mode=training.wandb.mode,
                name=evaluation_run_name(training, config),
                settings=evaluation_wandb_settings(),
                group=training.wandb.group,
                tags=list(training.wandb.tags) + ["fresh-reload-evaluation", "evaluation"],
                config={
                    "training_job_id": training.job_id,
                    "evaluation_id": config.evaluation_id,
                    "benchmark": config.benchmark,
                    "model_label": config.model_label,
                    "support_size": config.support_size,
                },
            )
        # The duplicate guard lets a requeued attempt of the same Slurm job pass.
        # A resume from another job changes the value, so it is set here.
        run.config.update({"slurm_job_id": os.environ.get("SLURM_JOB_ID")}, allow_val_change=True)
        return run
    except Exception as error:  # pragma: no cover - backend/network dependent
        warnings.warn(
            f"W&B evaluation tracking unavailable; continuing locally: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _write_live_dataset_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Rewrite the compact human-readable progress view atomically."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("dataset_id", "example_count", "metrics_json"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow({
                "dataset_id": record["dataset_id"],
                "example_count": record["example_count"],
                "metrics_json": canonical_json(record["metrics"]),
            })
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


# A dataset is scored in chunks of about this many episodes. The rows of each
# chunk go to the dataset partial file, so a crash loses one chunk, not the dataset.
# A 27B model scores a 64k prompt in 20 to 40 seconds, and the shared Cluster
# partitions can requeue a job after 30 to 40 minutes, so a chunk must be small.
RESUME_CHUNK_EPISODES = 16
#: vLLM batches the prompts of one chunk, so its chunks are larger.
VLLM_RESUME_CHUNK_EPISODES = 128
#: The fork scorer keeps the cache of the last prefix from one chunk to the next
#: (ForkScorer.prefix_cache), so a small chunk does not run the prefix again.
#: A query of a 262,000-token prompt takes about 45 seconds on the 9B, so a
#: chunk of 32 queries saves rows about every 25 minutes.
FORK_RESUME_CHUNK_EPISODES = 32
#: The largest batch size of an old vLLM id that a vLLM cell accepts.
LEGACY_VLLM_MAX_BATCH = 64


def _scoring_order_key(example: Any) -> tuple[str, bool, int]:
    """The order in which the batched scorer forms its batches."""

    return (
        str(example.source_episode.task_type),
        is_reasoning_prompt(example),
        len(example.prompt),
    )


def _scoring_order(examples: Sequence[Any]) -> list[Any]:
    """``examples`` in the order in which the scorer sends them, in chunks.

    The order is by ``_scoring_order_key``. In a shared-support corpus
    (EvaluationSamplingConfig.shared_support_sets) the queries of one support
    set share a long prefix and have about the same length, so an order by
    length alone mixes the sets in each chunk. The KV cache then holds only a
    few of the prefixes, evicts the others and computes them again in each
    chunk. Where an episode seed occurs more than once, the episodes go set by
    set (table, then seed), and by length inside a set, so each chunk holds one
    or two whole sets. The order does not change a prediction.
    """

    def set_of(example: Any) -> tuple[str, int]:
        episode = example.source_episode
        return str(episode.table_id), int(getattr(episode, "episode_seed", 0) or 0)

    counts: dict[tuple[str, int], int] = {}
    for example in examples:
        counts[set_of(example)] = counts.get(set_of(example), 0) + 1
    if not any(count > 1 for count in counts.values()):
        return sorted(examples, key=_scoring_order_key)
    return sorted(examples, key=lambda example: (*_scoring_order_key(example)[:2], set_of(example),
                                                 _scoring_order_key(example)[2]))


def _read_dataset_partial(path: Path, known_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Rows of the dataset partial file, by episode id.

    A torn last line from a crash is dropped. A row of an episode that is not in
    the evaluation raises an error.
    """

    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        episode_id = row.get("episode_id")
        if episode_id not in known_ids:
            raise ValueError(f"{path} holds episode {episode_id!r}, which this evaluation does not score")
        rows[episode_id] = row
    return rows


def _evaluate_resumably(
    *, model: Any, tokenizer: Any, examples: list[Any], evaluator: Callable[..., Any],
    output_dir: Path, evaluation_id: str, max_regression_new_tokens: int,
    inference_batch_size: int, max_reasoning_new_tokens: int = 1024,
    reused: dict[str, dict[str, Any]] | None = None,
    load_model: Callable[[], tuple[Any, Any, Callable[..., Any]]] | None = None,
    chunk_episodes: int | None = None,
    accepted_ids: Sequence[str] = (),
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate dataset by dataset and keep resumable partial rows.

    A partial with an id in `accepted_ids` continues, and its progress file
    gets `evaluation_id`.

    `reused` holds prediction rows, by episode id, that need no model. A dataset
    with reused rows scores only its other episodes. When `load_model` is given,
    the model is loaded at the first episode that needs it.

    A dataset with more than `RESUME_CHUNK_EPISODES` episodes to score is scored
    in chunks in the scorer's own batch order. Each chunk boundary is a multiple
    of the batch size, so the chunks give the same batches as one call. The rows
    of each chunk go to `partial/dataset.partial.jsonl`, and a restart scores only
    the episodes that the file does not hold.
    """

    reused = reused or {}

    groups: dict[str, list[Any]] = {}
    for example in examples:
        episode = example.source_episode
        dataset_id = str(getattr(episode, "source_family_id", None) or episode.table_id)
        groups.setdefault(dataset_id, []).append(example)

    partial_dir = output_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    rows_path = partial_dir / "predictions.partial.jsonl"
    dataset_rows_path = partial_dir / "dataset.partial.jsonl"
    progress_path = partial_dir / "progress.json"
    csv_path = output_dir / "dataset_metrics.live.csv"
    progress = read_json(progress_path) if progress_path.exists() else {
        "evaluation_id": evaluation_id,
        "status": "running",
        "prediction_count": 0,
        "datasets": [],
    }
    if progress.get("evaluation_id") != evaluation_id:
        if progress.get("evaluation_id") not in accepted_ids:
            raise ValueError("partial evaluation belongs to a different evaluation identity")
        print(f"evaluation resume: partial of {progress['evaluation_id']} continues as {evaluation_id}",
              flush=True)
        progress["evaluation_id"] = evaluation_id
        write_json_atomic(progress_path, progress)
    if not progress_path.exists():
        # The identity is on disk before the first chunk, so a restart can check
        # the dataset partial file against it.
        write_json_atomic(progress_path, progress)
    completed = [record["dataset_id"] for record in progress.get("datasets", ())]
    expected_prefix = list(groups)[:len(completed)]
    if completed != expected_prefix:
        raise ValueError("partial evaluation dataset order does not match the frozen corpus")

    rows: list[dict[str, Any]] = []
    if rows_path.exists():
        with rows_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    committed_count = int(progress.get("prediction_count", 0))
    if len(rows) < committed_count:
        raise ValueError("partial prediction file is shorter than committed progress")
    if len(rows) != committed_count:
        rows = rows[:committed_count]
        with rows_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    _write_live_dataset_csv(csv_path, list(progress.get("datasets", ())))

    remaining = list(groups)[len(completed):]
    in_progress: dict[str, dict[str, Any]] = {}
    if remaining:
        # Rows of a dataset that finished before the crash are already in the
        # committed file, so only rows of the next dataset are kept.
        saved = _read_dataset_partial(
            dataset_rows_path, {example.source_episode.episode_id for example in examples},
        )
        next_ids = {example.source_episode.episode_id for example in groups[remaining[0]]}
        in_progress = {key: row for key, row in saved.items() if key in next_ids}
        if in_progress:
            print(
                f"evaluation resume: {len(in_progress)} saved episodes of dataset {remaining[0]}",
                flush=True,
            )
    chunk_episodes = chunk_episodes or RESUME_CHUNK_EPISODES
    chunk = max(1, math.ceil(chunk_episodes / max(1, inference_batch_size))) * max(1, inference_batch_size)

    with rows_path.open("a", encoding="utf-8") as handle:
        for dataset_id in remaining:
            dataset_examples = groups[dataset_id]
            dataset_ids = [example.source_episode.episode_id for example in dataset_examples]
            # A shard process may score this dataset (tabgym/benchmark/dataset_shards.py).
            sharded = dataset_shards.active(output_dir)
            helper_rows: dict[str, dict[str, Any]] = {}
            if sharded:
                shard_rows = dataset_shards.read_rows(output_dir, dataset_id, evaluation_id, dataset_ids)
                if shard_rows is not None:
                    reused = {**reused, **{row["episode_id"]: row for row in shard_rows}}
                    print(f"evaluation shard: dataset {dataset_id} taken from {dataset_shards.SHARD_DIR}/",
                          flush=True)
                else:
                    dataset_shards.claim(output_dir, dataset_id, dataset_shards.MAIN_OWNER)
                    helper_rows = dataset_shards.read_parts(output_dir, dataset_id, evaluation_id, dataset_ids,
                                                            exclude_owner=dataset_shards.MAIN_OWNER)
            done = {**in_progress, **reused}
            to_score = [example for example in dataset_examples
                        if example.source_episode.episode_id not in done]
            scored_metrics, scored_rows = {}, []
            single_call = bool(to_score) and len(to_score) <= chunk and not in_progress and not sharded
            if to_score and (single_call or not sharded
                             or any(example.source_episode.episode_id not in helper_rows for example in to_score)):
                if model is None and load_model is not None:
                    model, tokenizer, evaluator = load_model()
            if single_call:
                scored_metrics, scored_rows = evaluator(
                    model, tokenizer, to_score,
                    max_regression_new_tokens=max_regression_new_tokens,
                    max_reasoning_new_tokens=max_reasoning_new_tokens,
                    inference_batch_size=inference_batch_size,
                )
            elif to_score:
                ordered = _scoring_order(to_score)
                with dataset_rows_path.open("a", encoding="utf-8") as dataset_handle:
                    while True:
                        if sharded:
                            # A shard scores this dataset from its end; take its rows so far.
                            shard_rows = dataset_shards.read_rows(output_dir, dataset_id, evaluation_id,
                                                                  dataset_ids)
                            if shard_rows is not None:
                                helper_rows = {row["episode_id"]: row for row in shard_rows}
                            else:
                                helper_rows = dataset_shards.read_parts(
                                    output_dir, dataset_id, evaluation_id, dataset_ids,
                                    exclude_owner=dataset_shards.MAIN_OWNER)
                        have = {row.get("episode_id") for row in scored_rows} | helper_rows.keys()
                        left = [example for example in ordered if example.source_episode.episode_id not in have]
                        if not left:
                            break
                        _, chunk_rows = evaluator(
                            model, tokenizer, left[:chunk],
                            max_regression_new_tokens=max_regression_new_tokens,
                            max_reasoning_new_tokens=max_reasoning_new_tokens,
                            inference_batch_size=inference_batch_size,
                        )
                        for row in chunk_rows:
                            dataset_handle.write(canonical_json(row) + "\n")
                        dataset_handle.flush()
                        os.fsync(dataset_handle.fileno())
                        scored_rows.extend(chunk_rows)
                        # eval_cell_guard reads the age of progress.json as liveness.
                        os.utime(progress_path)
                        if sharded:
                            dataset_shards.append_part(output_dir, dataset_id, evaluation_id,
                                                       dataset_shards.MAIN_OWNER, chunk_rows)
                            dataset_shards.claim(output_dir, dataset_id, dataset_shards.MAIN_OWNER)
                        covered = len(in_progress) + len(have) + len(chunk_rows)
                        print(
                            f"evaluation progress: dataset {dataset_id}, "
                            f"{min(covered, len(dataset_examples))}/{len(dataset_examples)} episodes",
                            flush=True,
                        )
                        gpu_sleep.maybe_sleep(model, output_dir / gpu_sleep.SLEEP_FILE,
                                              keepalive=lambda: os.utime(progress_path))
                        if safe_stop.requested():
                            # The chunk is on disk; a restart scores only the rest.
                            print("safe stop: the evaluation stops after this chunk", flush=True)
                            raise safe_stop.SafeStopExit()
                scored_rows = list(in_progress.values()) + scored_rows
            else:
                scored_rows = list(in_progress.values())
            if single_call and len(to_score) == len(dataset_examples):
                dataset_metrics, dataset_rows = scored_metrics, scored_rows
            else:
                by_id = {row.get("episode_id"): row for row in scored_rows}
                dataset_rows = [
                    reused.get(example.source_episode.episode_id)
                    or by_id.get(example.source_episode.episode_id)
                    or helper_rows.get(example.source_episode.episode_id, {})
                    for example in dataset_examples
                ]
                dataset_metrics = aggregate_prediction_rows(dataset_rows)
            expected_ids = [example.source_episode.episode_id for example in dataset_examples]
            actual_ids = [row.get("episode_id") for row in dataset_rows]
            if actual_ids != expected_ids:
                raise ValueError(f"prediction identity/order mismatch for dataset {dataset_id}")
            for row in dataset_rows:
                handle.write(canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            rows.extend(dataset_rows)
            record = {
                "dataset_id": dataset_id,
                "example_count": len(dataset_rows),
                "metrics": dataset_metrics,
            }
            progress["datasets"].append(record)
            progress["prediction_count"] = len(rows)
            write_json_atomic(progress_path, progress)
            # The committed rows now hold this dataset, so its chunk rows go.
            dataset_rows_path.unlink(missing_ok=True)
            if sharded:
                dataset_shards.remove_parts(output_dir, dataset_id, evaluation_id)
            in_progress = {}
            _write_live_dataset_csv(csv_path, progress["datasets"])
            print(
                f"evaluation progress: {len(progress['datasets'])}/{len(groups)} datasets, "
                f"{len(rows)}/{len(examples)} episodes",
                flush=True,
            )
            if safe_stop.requested() and len(progress["datasets"]) < len(groups):
                print("safe stop: the evaluation stops after this dataset", flush=True)
                raise safe_stop.SafeStopExit()

    progress["status"] = "complete"
    write_json_atomic(progress_path, progress)
    if len(progress["datasets"]) == 1:
        # Preserve the evaluator injection contract used by lightweight tests
        # and downstream adapters whose prediction payload is intentionally
        # opaque to this module.
        metrics = progress["datasets"][0]["metrics"]
    elif all("task_type" in row for row in rows):
        metrics = aggregate_prediction_rows(rows)
    else:
        raise ValueError("multi-dataset predictions require task_type for aggregation")
    return metrics, rows


def _verified_adapter_path(config: EvaluationJobConfig, training: TrainingJobConfig,
                           stage_metadata: dict[str, Any]) -> Path:
    """The adapter that the config names, with its step and checksum checked."""

    if config.checkpoint_step is None:
        return _exported_adapter_path(stage_metadata["final_model_path"], training)
    adapter_path = Path(training.output_dir) / f"checkpoint-{config.checkpoint_step}"
    if not adapter_path.exists():
        # A WSD-S run keeps a copy of each annealed checkpoint there.
        adapter_path = Path(training.output_dir) / ANNEALED_DIR / adapter_path.name
    state = read_json(adapter_path / "trainer_state.json")
    if state["global_step"] != config.checkpoint_step:
        raise ValueError("checkpoint trainer step mismatch")
    if checkpoint_weights_sha256(adapter_path) != config.checkpoint_sha256:
        raise ValueError("checkpoint adapter checksum mismatch")
    return adapter_path


def run_evaluation_shard(config: EvaluationJobConfig, owner: str, *, scorer_loader=None) -> int:
    """Score the datasets of a cell from the last one back until the main evaluation is there.

    Each finished dataset goes to `<cell>/shards/` (tabgym/benchmark/dataset_shards.py),
    and the rows of each chunk go to the part file of `owner`. In a dataset, the
    shard takes its chunks from the end of the episodes that no part file holds.
    The main evaluation takes its chunks from the start, so the two processes
    share the dataset where they meet. If the main evaluation holds the dataset
    and one chunk or less is left, the shard leaves the rest to it. The shard
    stops at the first dataset that the main evaluation finished, skips a
    dataset that another live shard holds, and returns the number of datasets
    that it wrote. It needs a vLLM cell with no CoT prompts.
    """

    config.validate()
    if config.engine != "vllm":
        raise ValueError("a shard scores vLLM cells only")
    output_dir = Path(config.output_dir)
    progress_path = output_dir / "partial" / "progress.json"
    result = output_dir / "evaluation.json"
    if result.exists() and read_json(result).get("status") == "complete":
        return 0
    training, stage_metadata = _load_completed_training(config)
    adapter_path = _verified_adapter_path(config, training, stage_metadata)
    manifest = load_rendered_manifest(config.eval_artifact_dir)
    if manifest.manifest_id != config.eval_manifest_id:
        raise ValueError("evaluation artifact identity mismatch")
    groups: dict[str, list[Any]] = {}
    for example in _select_examples(config, manifest):
        episode = example.source_episode
        groups.setdefault(str(getattr(episode, "source_family_id", None) or episode.table_id), []).append(example)
    dataset_shards.shard_dir(output_dir).mkdir(parents=True, exist_ok=True)
    loaded = None
    written = 0
    def main_done(dataset_id: str) -> bool:
        return progress_path.exists() and dataset_id in {
            record["dataset_id"] for record in read_json(progress_path).get("datasets", ())}

    for dataset_id in reversed(list(groups)):
        examples = groups[dataset_id]
        episode_ids = [example.source_episode.episode_id for example in examples]
        if main_done(dataset_id):
            break
        if dataset_shards.read_rows(output_dir, dataset_id, config.evaluation_id, episode_ids) is not None:
            continue
        claims = dataset_shards.live_claims(output_dir, dataset_id)
        if any(other not in (owner, dataset_shards.MAIN_OWNER) for other in claims):
            continue
        met_main = dataset_shards.MAIN_OWNER in claims
        dataset_shards.claim(output_dir, dataset_id, owner)
        ordered = _scoring_order(examples)
        while True:
            if main_done(dataset_id):
                break
            if dataset_shards.read_rows(output_dir, dataset_id, config.evaluation_id, episode_ids) is not None:
                break
            covered = dataset_shards.read_parts(output_dir, dataset_id, config.evaluation_id, episode_ids)
            left = [example for example in ordered if example.source_episode.episode_id not in covered]
            if not left:
                break
            if dataset_shards.MAIN_OWNER in dataset_shards.live_claims(output_dir, dataset_id):
                met_main = True
                if len(left) <= VLLM_RESUME_CHUNK_EPISODES:
                    break
            if loaded is None:
                loaded = (scorer_loader or _load_shard_scorer)(config, training, stage_metadata, adapter_path)
            scorer, tokenizer, evaluate = loaded
            _, rows = evaluate(scorer, tokenizer, left[-VLLM_RESUME_CHUNK_EPISODES:],
                               max_regression_new_tokens=config.max_regression_new_tokens,
                               max_reasoning_new_tokens=config.max_reasoning_new_tokens,
                               inference_batch_size=config.inference_batch_size)
            dataset_shards.append_part(output_dir, dataset_id, config.evaluation_id, owner, rows)
            dataset_shards.claim(output_dir, dataset_id, owner)
            done_count = len(covered) + len(rows)
            print(f"shard {owner}: dataset {dataset_id}, {min(done_count, len(examples))}/{len(examples)} "
                  f"episodes", flush=True)
        covered = dataset_shards.read_parts(output_dir, dataset_id, config.evaluation_id, episode_ids)
        if (len(covered) == len(episode_ids) and not main_done(dataset_id)
                and dataset_shards.read_rows(output_dir, dataset_id, config.evaluation_id, episode_ids) is None):
            dataset_shards.write_rows(output_dir, dataset_id, config.evaluation_id,
                                      [covered[episode_id] for episode_id in episode_ids])
            written += 1
            print(f"shard {owner}: wrote dataset {dataset_id} ({written} so far)", flush=True)
        dataset_shards.release(output_dir, dataset_id, owner)
        if met_main:
            break
    print(f"shard {owner}: reached the main evaluation; {written} datasets written", flush=True)
    return written


def _load_shard_scorer(config: EvaluationJobConfig, training: TrainingJobConfig,
                       stage_metadata: dict[str, Any], adapter_path: Path):
    from functools import partial

    from tabgym.prompting.prompt_format import build_prompt_formatter

    scorer, tokenizer = load_vllm_scorer(training, adapter_path, stage_metadata, merge=config.merge_adapter)
    formatter = build_prompt_formatter(training.prompt_format, tokenizer, training.system_prompt)
    return scorer, tokenizer, partial(evaluate_with_vllm, formatter=formatter, decoding=config.decoding)


def _describes_same_run(recorded: dict[str, Any], training: TrainingJobConfig) -> bool:
    """True when the config file still names the run that stage_meta recorded.

    Only fields that decide what was trained are compared. A schema addition
    changes the identity hash without changing any of them, which is the case
    this exists to admit; a genuinely different config differs here.
    """

    if not recorded:
        return False
    # Paths compare in their portable form: stage_meta holds the absolute path of
    # the machine that trained, and a checkpoint trained on box-b is evaluated
    # on Cluster under a different artifact root.
    same_paths = all(
        identity_artifact_path(recorded.get(field)) == identity_artifact_path(getattr(training, field))
        for field in ("train_artifact_dir", "output_dir")
    )
    return same_paths and all(
        recorded.get(field) == getattr(training, field)
        for field in ("stage", "base_model_name_or_path", "model_revision")
    ) and tuple(recorded.get("task_types") or ()) == tuple(training.task_types)


def _load_completed_training(
    config: EvaluationJobConfig,
) -> tuple[TrainingJobConfig, dict[str, Any]]:
    """The training config and stage_meta of the checkpoint this job evaluates.

    The stage must be complete. An annealed checkpoint of a WSD-S run is the
    exception: the run copies it to ``annealed/`` when its decay ends, so the
    model is final while the run trains on.
    """

    training = TrainingJobConfig.from_json(config.training_config_path)
    stage_metadata = read_json(Path(training.output_dir) / "stage_meta.json")
    annealed = config.checkpoint_step is not None and (
        Path(training.output_dir) / ANNEALED_DIR / f"checkpoint-{config.checkpoint_step}"
    ).is_dir()
    if stage_metadata.get("status") != "complete" and not annealed and not getattr(config, "probe", False):
        raise RuntimeError("cannot evaluate an incomplete training stage")
    # stage_meta records the identity the checkpoint was actually written under,
    # so it is what the adapter on disk belongs to. Re-deriving the identity from
    # the config file instead makes a run unevaluatable as soon as a field is
    # added to the schema: the same file hashes differently afterwards, and every
    # checkpoint finished before that commit stops matching its own config.
    if stage_metadata.get("job_id") != config.training_job_id:
        raise ValueError("completed checkpoint identity does not match evaluation job")
    if training.job_id != config.training_job_id and not _describes_same_run(
        stage_metadata.get("config") or {}, training
    ):
        raise ValueError("evaluation points to a different training job")
    return training, stage_metadata


def _select_examples(config: EvaluationJobConfig, manifest: Any) -> list[Any]:
    """Rendered examples of the configured task types, in corpus order."""

    allowed_task_types = set(config.task_types)
    examples = [
        example
        for example in iter_rendered_examples(config.eval_artifact_dir, manifest)
        if str(getattr(
            example.source_episode.task_type,
            "value",
            example.source_episode.task_type,
        )) in allowed_task_types
    ]
    if not examples:
        raise ValueError(
            f"evaluation artifact has no examples for task types {config.task_types}"
        )
    return examples


def _exported_adapter_path(recorded: str, training: TrainingJobConfig) -> Path:
    """Locate the exported adapter on this machine.

    stage_meta.json records final_model_path as the absolute path where the
    stage trained. A run synced to another machine keeps the adapter at the
    same position inside its output directory, which the training config
    resolves against this machine's artifact root; the recorded prefix is the
    other machine's.
    """

    recorded_path = Path(recorded)
    if recorded_path.exists():
        return recorded_path
    relocated = Path(training.output_dir) / recorded_path.name
    if relocated.exists():
        return relocated
    raise FileNotFoundError(
        f"exported adapter not found at {recorded} or {relocated}; "
        "sync the training run's final adapter to this machine"
    )


def run_evaluation_job(
    config: EvaluationJobConfig,
    *,
    model_loader: Callable[..., Any] = load_exported_adapter,
    evaluator: Callable[..., Any] = evaluate_rendered_examples,
    tracking_initializer: Callable[..., Any] = _init_evaluation_wandb,
    duplicate_guard: Callable[..., Any] = refuse_duplicate_evaluation,
    reuse_only: bool = False,
) -> dict[str, Any]:
    """Evaluate once, persist predictions, and safely reuse an identical result.

    The job does not score an episode again when a finished evaluation of the
    same checkpoint has an identical render of it under another prompt budget.
    It copies that row (`tabgym.benchmark.budget_reuse`). With `reuse_only`, the job
    raises `PartialReuse` before it writes anything unless every episode is
    reusable, and it does not look for the adapter.
    """

    from tabgym.benchmark.budget_reuse import REUSE_RECORD, PartialReuse, local_path, reusable_evaluation_rows

    config.validate()
    training, stage_metadata = _load_completed_training(config)
    if config.checkpoint_step is not None and int(stage_metadata.get("latent_steps", 0) or 0) > 0:
        # A latent run keeps the checkpoints of each curriculum stage under
        # stage-<s>/, and each stage counts its steps from zero.
        raise ValueError(
            f"checkpoint_step={config.checkpoint_step} names no single checkpoint of a latent run "
            f"(latent_steps={stage_metadata['latent_steps']}); evaluate its final adapter"
        )
    adapter_path = (stage_metadata.get("final_model_path") if reuse_only
                    else _verified_adapter_path(config, training, stage_metadata))
    manifest = load_rendered_manifest(config.eval_artifact_dir)
    if manifest.manifest_id != config.eval_manifest_id:
        raise ValueError("evaluation artifact identity mismatch")
    identity = {
        "evaluation_id": config.evaluation_id,
        "training_job_id": config.training_job_id,
        "eval_manifest_id": config.eval_manifest_id,
    }
    output_dir = Path(config.output_dir)
    result_path = output_dir / "evaluation.json"
    if result_path.exists():
        existing = read_json(result_path)
        if (existing.get("evaluation_id") not in config.accepted_evaluation_ids
                or any(existing.get(key) != value for key, value in identity.items()
                       if key != "evaluation_id")):
            raise FileExistsError(f"incompatible evaluation already exists at {output_dir}")
        if existing.get("status") == "complete":
            return existing

    examples = _select_examples(config, manifest)
    reused, reuse_record = reusable_evaluation_rows(
        config, training, examples, manifest.source_episode_manifest_id,
        target_render=local_path(config.eval_artifact_dir),
    )
    if reuse_only and len(reused) != len(examples):
        raise PartialReuse(len(reused), len(examples))

    duplicate_guard(training, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(result_path, {
        **identity, "status": "running", "config": config.to_dict(),
    })
    write_json_atomic(output_dir / REUSE_RECORD, reuse_record)
    if reused:
        print(f"budget reuse: {len(reused)}/{len(examples)} episodes copied, "
              f"{len(examples) - len(reused)} to score", flush=True)
    tracking_run = tracking_initializer(training, config)
    # A signal or the request file now only sets a flag. The scorer stops
    # after the next chunk is on disk and exits SAFE_STOP_EXIT.
    safe_stop.install(output_dir / safe_stop.SAFE_STOP_FILE)
    try:
        def load_model():
            from functools import partial

            from tabgym.prompting.prompt_format import build_prompt_formatter

            if config.engine == "fork":
                from tabgym.benchmark.fork_scoring import ForkScorer

                if int(stage_metadata.get("latent_steps", 0) or 0) > 0:
                    raise ValueError("a latent run scores with the transformers engine")
                tokenizer = load_tokenizer_from(str(adapter_path))
                if training.full_finetune:
                    scorer = ForkScorer(str(adapter_path), None,
                                        image_text=uses_image_text_class(training.base_model_name_or_path))
                else:
                    scorer = ForkScorer(training.base_model_name_or_path, training.model_revision,
                                        adapter=adapter_path, merge_adapter=config.merge_adapter)
                formatter = build_prompt_formatter(training.prompt_format, tokenizer, training.system_prompt)
                return scorer, tokenizer, partial(evaluate_with_fork, formatter=formatter)
            if config.engine == "vllm":
                scorer, tokenizer = load_vllm_scorer(training, adapter_path, stage_metadata,
                                                     merge=config.merge_adapter)
                formatter = build_prompt_formatter(training.prompt_format, tokenizer, training.system_prompt)
                return scorer, tokenizer, partial(evaluate_with_vllm, formatter=formatter,
                                                  decoding=config.decoding)
            if model_loader is load_exported_adapter:
                # Scoring is vLLM only (2026-11-06). A cell with transformers rows
                # moves with ops/rekey_eval_partial.py --engine vllm. Predictions
                # that budget reuse copies load no model and pass.
                raise ValueError(f"scoring is vLLM only; {output_dir} has engine {config.engine!r}")
            options = {"merge": True} if config.merge_adapter else {}
            latent_steps = int(stage_metadata.get("latent_steps", 0) or 0)
            if latent_steps:
                options["latent_steps"] = latent_steps
            model, tokenizer = model_loader(training, adapter_path, **options)
            formatter = build_prompt_formatter(training.prompt_format, tokenizer, training.system_prompt)
            return model, tokenizer, partial(evaluator, formatter=formatter)

        raw_metrics, predictions = _evaluate_resumably(
            model=None, tokenizer=None, examples=examples, evaluator=evaluator,
            output_dir=output_dir, evaluation_id=config.evaluation_id,
            accepted_ids=config.accepted_evaluation_ids,
            max_regression_new_tokens=config.max_regression_new_tokens,
            max_reasoning_new_tokens=config.max_reasoning_new_tokens,
            inference_batch_size=config.inference_batch_size,
            reused=reused, load_model=load_model,
            chunk_episodes={"vllm": VLLM_RESUME_CHUNK_EPISODES,
                            "fork": FORK_RESUME_CHUNK_EPISODES}.get(config.engine),
        )
        metrics = {
            key.replace("evaluation/", f"{config.metric_prefix}/", 1): (
                None if isinstance(value, float) and not math.isfinite(value) else value
            )
            for key, value in raw_metrics.items()
        }
        prediction_manifest = materialize_prediction_rows(
            predictions,
            output_dir / "predictions",
            evaluation_id=config.evaluation_id,
            training_job_id=config.training_job_id,
            eval_manifest_id=config.eval_manifest_id,
        )
        aggregation_job = AggregationJobConfig(
            prediction_artifact_dir=str(output_dir / "predictions"),
            prediction_manifest_id=prediction_manifest.manifest_id,
            output_dir=str(output_dir / "aggregation"),
            bootstrap_replicates=config.table_bootstrap_replicates,
            bootstrap_seed=config.table_bootstrap_seed,
            benchmark=config.benchmark,
            model_label=config.model_label,
            support_size=config.support_size,
            # Summaries are averaged per dataset, not per table, so both former
            # versions name a different quantity and must not resolve to a
            # cached artifact computed under the old weighting.
            aggregation_version="dataset-metrics-v3",
        )
        aggregation_job_path = output_dir / "aggregation-job.json"
        write_json_atomic(aggregation_job_path, aggregation_job.to_dict())
        complete = {
            **identity,
            "status": "complete",
            "config": config.to_dict(),
            "adapter_path": str(adapter_path),
            "prompt_format": training.prompt_format,
            "metrics": metrics,
            "prediction_count": len(predictions),
            "prediction_artifact_dir": str(output_dir / "predictions"),
            "prediction_manifest_id": prediction_manifest.manifest_id,
            "aggregation_config": str(aggregation_job_path),
            "aggregation_id": aggregation_job.aggregation_id,
        }
        if reused:
            complete["budget_reuse"] = reuse_record
        if config.engine == "vllm":
            from importlib.metadata import version

            # The engine enters evaluation_id; the release that scored the cell is provenance.
            complete["vllm_version"] = version("vllm")
            if os.environ.get("TABGYM_VLLM_DTYPE"):
                complete["vllm_dtype"] = os.environ["TABGYM_VLLM_DTYPE"]
        if config.engine == "fork":
            from importlib.metadata import version

            complete["fork_versions"] = {name: version(name) for name in
                                         ("transformers", "torch", "flash-linear-attention")}
        if tracking_run is not None:
            tracking_run.log(metrics)
            for key, value in metrics.items():
                tracking_run.summary[key] = value
            tracking_run.summary[f"{config.metric_prefix}/evaluation_id"] = config.evaluation_id
        write_json_atomic(result_path, complete)
        return read_json(result_path)
    except BaseException as error:
        # W&B records exit code 0 for a plain finish(), so a crashed cell shows as finished.
        if tracking_run is not None:
            # An error after a stop request is the stop's own result, for example
            # the vLLM engine that the same SIGTERM ended: the run is preempted.
            if isinstance(error, safe_stop.SafeStopExit) or safe_stop.requested():
                safe_stop.finish_tracking_run(tracking_run)
            else:
                tracking_run.finish(exit_code=1)
            tracking_run = None
        raise
    finally:
        if tracking_run is not None:
            tracking_run.finish()
