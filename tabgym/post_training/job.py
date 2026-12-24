"""Typed, serializable configuration for one resumable TRL training stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, ClassVar, Literal

from tabgym.core.config import (
    AdapterConfig,
    DistillationConfig,
    GRPOStageConfig,
    SFTStageConfig,
    TrainerRuntimeConfig,
    WandbConfig,
)
from tabgym.core.ids import stable_id
from tabgym.core.paths import identity_artifact_path, resolve_path_fields
from tabgym.prompting.prompt_format import DEFAULT_SYSTEM_PROMPT, SUPPORTED_PROMPT_FORMATS


StageKind = Literal["direct_sft", "reasoning_sft", "grpo"]
TaskKind = Literal["classification", "regression"]


@dataclass(frozen=True)
class TrainingJobConfig:
    stage: StageKind
    base_model_name_or_path: str
    train_artifact_dir: str
    output_dir: str
    eval_artifact_dir: str | None = None
    parent_adapter_path: str | None = None
    parent_checkpoint_id: str | None = None
    model_revision: str | None = None
    tokenizer_name_or_path: str | None = None
    task_types: tuple[TaskKind, ...] = ("classification", "regression")
    resume: bool = True
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    sft: SFTStageConfig | None = None
    grpo: GRPOStageConfig | None = None
    #: A frozen reference pool (tabgym.benchmark.reference_pool) scored on the
    #: evaluation corpus. When set, every task evaluation also reports the
    #: checkpoint's Elo against it, which is what eval_rating_elo selects on.
    validation_reference_pool: str | None = None
    #: A ``checkpoint-<step>`` directory of another SFT run. A job with no
    #: checkpoint of its own starts from the full trainer state of this one:
    #: adapter, optimizer, scheduler step, RNG and data position. Only the
    #: schedule of this config is new. A WSD-S branch of a linear run uses it.
    branch_checkpoint: str | None = None
    #: With branch_checkpoint: keep the parent's schedule. The branch starts at the
    #: checkpoint's step with the parent's WSD-S milestones and start step, so the
    #: learning rate of each step is the parent's, and only the inputs of the config
    #: differ (for example a corpus that changes only after the checkpoint's position).
    #: Without it, the schedule of the branch starts at the checkpoint (wsd_start_step).
    branch_keeps_schedule: bool = False

    #: How the rendered prompt reaches the model. ``plain`` feeds the text as
    #: rendered. ``chat`` wraps it as one user turn of the tokenizer's chat
    #: template, with ``system_prompt`` as the system turn, and trains and
    #: scores the answer as the assistant turn. Chosen per config: a base and a
    #: post-trained release can ship the same template file.
    prompt_format: str = "plain"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    #: Train every weight of the base model and attach no adapter. The
    #: ``adapter`` block has no effect then. A checkpoint is a full model
    #: (``model.safetensors``), which the scorers load in place of the base.
    full_finetune: bool = False

    #: String fields naming a filesystem location, expanded against
    #: ``$TABGYM_ARTIFACT_ROOT`` when the config is loaded. The model and
    #: tokenizer names are excluded: ``Qwen/Qwen3.5-9B`` is a Hub identifier
    #: that merely looks like a relative path.
    PATH_FIELDS: ClassVar[tuple[str, ...]] = (
        "train_artifact_dir", "output_dir", "eval_artifact_dir", "parent_adapter_path",
        "validation_reference_pool", "branch_checkpoint",
    )

    def validate(self) -> None:
        required = (self.base_model_name_or_path, self.train_artifact_dir, self.output_dir)
        if any(not value for value in required):
            raise ValueError("training job requires model, train artifact, and output directory")
        if self.prompt_format not in SUPPORTED_PROMPT_FORMATS:
            raise ValueError(
                f"unknown prompt_format {self.prompt_format!r}; expected one of {SUPPORTED_PROMPT_FORMATS}"
            )
        if self.prompt_format == "plain" and self.system_prompt != DEFAULT_SYSTEM_PROMPT:
            raise ValueError("system_prompt only applies to prompt_format 'chat'")
        if self.prompt_format == "chat" and self.stage in ("grpo", "reasoning_sft"):
            raise ValueError(
                "prompt_format 'chat' is only supported for direct_sft; the CoT and GRPO lineages are plain-format"
            )
        if not self.task_types or len(set(self.task_types)) != len(self.task_types):
            raise ValueError("training task types must be non-empty and unique")
        if set(self.task_types) - {"classification", "regression"}:
            raise ValueError("training task types must be classification or regression")
        if not self.model_revision:
            raise ValueError("training jobs require an immutable model revision")
        if self.stage in ("direct_sft", "reasoning_sft"):
            if self.sft is None or self.grpo is not None:
                raise ValueError("SFT jobs require only an SFT stage configuration")
            # A continuation stage trains a frozen parent's adapter on new
            # tables; a primary stage starts from the base model. Either way the
            # two parent fields travel together, so lineage is verifiable.
            if (self.parent_adapter_path is None) != (self.parent_checkpoint_id is None):
                raise ValueError(
                    "SFT continuation requires both the parent adapter and checkpoint identity"
                )
            if self.branch_keeps_schedule and self.branch_checkpoint is None:
                raise ValueError("branch_keeps_schedule needs a branch_checkpoint")
            if self.branch_checkpoint is not None and (
                self.parent_adapter_path is not None or not self.resume
            ):
                raise ValueError(
                    "branch_checkpoint resumes a trainer state; it needs resume=true and no parent adapter"
                )
            self.sft.validate()
            if self.full_finetune and (
                self.parent_adapter_path is not None or self.sft.latent_steps > 0
            ):
                raise ValueError("full_finetune is a primary SFT stage: no parent adapter and no latent steps")
            latent = self.sft.latent_steps > 0
            if latent and (
                self.stage != "reasoning_sft"
                or tuple(self.task_types) != ("classification",)
                or self.prompt_format != "plain"
            ):
                raise ValueError("latent SFT requires plain-format classification reasoning_sft")
            # The answer-mean loss projects only the answer positions through the output head,
            # so a regression run with long prompts uses it too: the token-mean loss computes
            # the logits of every position (62 GiB for one 135,000-token prompt of the 4B).
            # The other weightings belong to the classification study.
            weighted_tasks = [("classification",)] + ([("regression",)] if self.sft.answer_weighting == "answer_mean" else [])
            if self.sft.answer_weighting != "token_mean" and (
                self.stage != ("reasoning_sft" if latent else "direct_sft")
                or tuple(self.task_types) not in weighted_tasks
            ):
                raise ValueError("a weighted answer loss needs direct SFT on classification, "
                                 "or answer_mean on regression")
        elif self.stage == "grpo":
            if self.grpo is None or self.sft is not None:
                raise ValueError("GRPO jobs require only a GRPO stage configuration")
            if self.branch_checkpoint is not None:
                raise ValueError("branch_checkpoint applies only to SFT jobs")
            if not self.parent_adapter_path or not self.parent_checkpoint_id:
                raise ValueError("GRPO requires the exact SFT parent adapter and checkpoint identity")
            self.grpo.validate()
            if self.grpo.num_generations < 2:
                raise ValueError("GRPO requires at least two generations per prompt")
            if self.grpo.max_completion_length < 1:
                raise ValueError("GRPO completion length must be positive")
            if self.grpo.temperature <= 0:
                raise ValueError("GRPO sampling temperature must be positive")
            if (
                self.grpo.num_completions_to_print is not None
                and self.grpo.num_completions_to_print < 0
            ):
                raise ValueError("GRPO completion audit count cannot be negative")
            if self.grpo.active_sampling:
                if self.grpo.runtime.per_device_train_batch_size != self.grpo.num_generations:
                    raise ValueError(
                        "DAPO dynamic sampling requires per_device_train_batch_size=num_generations "
                        "on the current single-process implementation"
                    )
                if self.grpo.steps_per_generation != 1:
                    raise ValueError(
                        "DAPO dynamic sampling requires steps_per_generation=1"
                    )
                if (
                    not self.grpo.runtime.smoke
                    and self.grpo.dynamic_sampling_exhaustion_policy != "error"
                ):
                    raise ValueError(
                        "production DAPO dynamic sampling requires "
                        "dynamic_sampling_exhaustion_policy='error'"
                    )
        else:
            raise ValueError(f"unknown training stage: {self.stage}")
        runtime = self.sft.runtime if self.sft is not None else self.grpo.runtime
        if runtime.logging_steps < 1 or runtime.save_steps < 1 or runtime.eval_steps < 1:
            raise ValueError("logging, save, and evaluation steps must be positive")
        if self.eval_artifact_dir and runtime.load_best_model_at_end and runtime.save_steps % runtime.eval_steps:
            raise ValueError(
                "save_steps must be a multiple of eval_steps when loading the best model"
            )
        if self.validation_reference_pool and not self.eval_artifact_dir:
            raise ValueError("a reference pool rates the evaluation corpus; set eval_artifact_dir")
        if self.selects_on_rating and self.eval_artifact_dir and not self.validation_reference_pool:
            raise ValueError(
                f"metric_for_best_model={runtime.metric_for_best_model!r} needs "
                "validation_reference_pool, the frozen pool the checkpoint is rated against; "
                "or name a plain task metric such as eval_classification_roc_auc"
            )

    @property
    def selects_on_rating(self) -> bool:
        """Whether checkpoint selection reads a rating against the reference pool."""

        runtime = self.sft.runtime if self.sft is not None else self.grpo.runtime
        return runtime.metric_for_best_model.startswith("eval_rating")

    @property
    def job_id(self) -> str:
        return self._identity(machine_independent=True)

    @property
    def legacy_job_id(self) -> str:
        """The identity this job had while artifact paths were hashed verbatim.

        Directories written before identities became machine-independent record
        this id in their ``stage_meta.json``. Recomputing it lets such a run
        resume into its own output directory instead of being refused as a
        different job, which in the middle of a multi-day SFT would cost the
        run. It reproduces the old value only on the machine that wrote it,
        which is where the question is asked.
        """

        return self._identity(machine_independent=False)

    def _identity(self, *, machine_independent: bool) -> str:
        self.validate()
        payload = asdict(self)
        # The default task set is omitted so mixed-task jobs keep their identity;
        # a restricted set is part of the recipe and stays.
        if tuple(payload["task_types"]) == ("classification", "regression"):
            payload.pop("task_types")
        # Both default so every job recorded before the fields existed keeps
        # its identity; a chat run hashes the format and its system prompt.
        if payload.get("prompt_format") == "plain":
            payload.pop("prompt_format")
            payload.pop("system_prompt")
        # Omitted when unset so jobs recorded before the field existed keep their identity.
        if payload["adapter"].get("exclude_modules") is None:
            payload["adapter"].pop("exclude_modules")
        if payload.get("branch_checkpoint") is None:
            payload.pop("branch_checkpoint")
        if not payload.get("branch_keeps_schedule"):
            payload.pop("branch_keeps_schedule", None)
        if not payload.get("full_finetune"):
            payload.pop("full_finetune", None)
        # Location does not define the job; artifact and checkpoint contents do.
        payload.pop("output_dir")
        # The pool enters the identity only when the job selects its checkpoint
        # on a rating: then it decides what is exported. Under a plain task
        # metric it is a monitor that logs Elo beside the metric, so adding it
        # to a run in flight keeps the run's identity. Omitted when unset so
        # jobs recorded before the field existed keep theirs.
        if payload.get("validation_reference_pool") is None or not self.selects_on_rating:
            payload.pop("validation_reference_pool", None)
        # The remaining paths name inputs and stay in the identity, but only by
        # their position inside the artifact tree, so a recipe hashes the same on
        # every machine.
        if machine_independent:
            for located in (
                "train_artifact_dir", "eval_artifact_dir", "parent_adapter_path",
                "validation_reference_pool", "branch_checkpoint",
            ):
                if payload.get(located):
                    payload[located] = identity_artifact_path(payload[located])
        for stage in ("sft", "grpo"):
            if payload.get(stage):
                if stage == "sft" and payload[stage].get("answer_weighting") == "token_mean":
                    payload[stage].pop("answer_weighting")
                # Both latent fields default so earlier jobs keep their identity.
                if stage == "sft":
                    # The default is omitted so earlier jobs keep their identity.
                    if payload[stage].get("drop_over_length") is False:
                        payload[stage].pop("drop_over_length")
                    # Omitted when unset so earlier jobs keep their identity.
                    if payload[stage].get("distillation") is None:
                        payload[stage].pop("distillation", None)
                    elif machine_independent:
                        block = payload[stage]["distillation"]
                        block["teacher_logprobs_dir"] = identity_artifact_path(
                            block["teacher_logprobs_dir"]
                        )
                    if payload[stage].get("latent_steps") == 0:
                        payload[stage].pop("latent_steps")
                        payload[stage].pop("latent_curriculum_epochs", None)
                runtime = payload[stage]["runtime"]
                runtime.pop("output_dir", None)
                # The default is omitted so jobs recorded before the field existed
                # keep their identity.
                if runtime.get("task_eval_batch_size") == 1:
                    runtime.pop("task_eval_batch_size")
                # The readout of the monitoring evaluation changes no gradient.
                # It decides what the run exports only when the run loads its
                # best checkpoint at the end; without that, a run in flight
                # takes a new readout and keeps its identity. The default is
                # omitted so earlier jobs keep their identity.
                if (
                    runtime.get("task_eval_regression_decoding") == "greedy"
                    or not runtime.get("load_best_model_at_end")
                ):
                    runtime.pop("task_eval_regression_decoding", None)
                # Both fields default so earlier jobs keep their identity.
                if runtime.get("global_batch_size") == 1:
                    runtime.pop("global_batch_size")
                if runtime.get("group_by_length") is False:
                    runtime.pop("group_by_length")
                if runtime.get("corpus_order") is False:
                    runtime.pop("corpus_order")
                if runtime.get("group_by_length_in_blocks") is False:
                    runtime.pop("group_by_length_in_blocks")
                # The default is omitted so jobs recorded before the field existed
                # keep their identity; the kernels change no gradient.
                if runtime.get("liger_layer_kernels") is False:
                    runtime.pop("liger_layer_kernels")
                if runtime.get("offload_layer_inputs") is False:
                    runtime.pop("offload_layer_inputs")
                # Omitted when unset so jobs recorded before the field existed
                # keep their identity.
                started_with = runtime.pop("identity_attn_implementation", None)
                if started_with is not None:
                    runtime["attn_implementation"] = started_with
                if runtime.get("lr_scheduler_type") != "wsd_s":
                    for name in ("wsd_milestones", "wsd_decay_fraction", "wsd_warmup_steps", "wsd_start_step"):
                        runtime.pop(name, None)
        # Tracking destinations are operational metadata, not part of the recipe.
        payload.pop("wandb", None)
        return stable_id("training", payload)

    def to_dict(self) -> dict[str, Any]:
        return {"job_id": self.job_id, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingJobConfig:
        data = resolve_path_fields(dict(payload), cls.PATH_FIELDS)
        expected_id = data.pop("job_id", None)
        output_dir = data["output_dir"]
        data["task_types"] = tuple(data.get("task_types", ("classification", "regression")))
        adapter_data = dict(data.get("adapter", {}))
        if "target_modules" in adapter_data:
            adapter_data["target_modules"] = tuple(adapter_data["target_modules"])
        data["adapter"] = AdapterConfig(**adapter_data)
        data["wandb"] = WandbConfig(**data.get("wandb", {}))
        raw_sft_data = data.pop("sft", None)
        raw_grpo_data = data.pop("grpo", None)
        # Copied so parsing does not consume the caller's nested dictionaries,
        # which experiment tooling reuses to compute and compare identities.
        sft_data = dict(raw_sft_data) if raw_sft_data is not None else None
        grpo_data = dict(raw_grpo_data) if raw_grpo_data is not None else None
        if sft_data is not None:
            sft_data["support_loss_sizes"] = tuple(
                sft_data.get("support_loss_sizes", ())
            )
            runtime = TrainerRuntimeConfig(**{**sft_data.pop("runtime"), "output_dir": output_dir})
            if sft_data.get("distillation") is not None:
                sft_data["distillation"] = DistillationConfig(**sft_data["distillation"])
            data["sft"] = SFTStageConfig(runtime=runtime, **sft_data)
        if grpo_data is not None:
            runtime = TrainerRuntimeConfig(**{**grpo_data.pop("runtime"), "output_dir": output_dir})
            data["grpo"] = GRPOStageConfig(runtime=runtime, **grpo_data)
        config = cls(**data)
        config.validate()
        if expected_id is not None and expected_id != config.job_id:
            raise ValueError("training job identity mismatch")
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> TrainingJobConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("training configuration root must be an object")
        return cls.from_dict(payload)
