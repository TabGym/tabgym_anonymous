from dataclasses import dataclass, field
import math
from typing import Literal

from tabgym.core.targets import RegressionTargetConfig


@dataclass
class PromptConfig:
    """Prompt/episode axis."""
    template: str = "natural"
    k: int = 32
    answer_mode: str = "letter"   # "letter" (score A/B/C) or "value" (score class-name tokens)
    balance_context: bool = True
    permute_rows: bool = True
    permute_columns: bool = False
    max_prompt_tokens: int = 8192
    max_chars_per_feature: int = 400


@dataclass
class PolicyInitConfig:
    """Policy-init axis. Eval slice loads a base model; adapters/from_exp come later."""
    model_name: str = "Qwen/Qwen3-8B"
    variant: Literal["base", "instruct", "reasoning"] = "base"
    load_in_4bit: bool = False


#: Attention plus MLP projections. Frozen from the capacity ablation on the T4
#: 2,000-table corpus: at matched adapter size (70 MB vs 74 MB), r64 on attention
#: alone scored 0.7214 accuracy / 0.6371 log loss against r16 on attention+MLP at
#: 0.7435 / 0.6217. A 17x larger adapter (r64 attn+MLP) bought only +0.004
#: accuracy over r16 attention-only, though log loss improved monotonically with
#: capacity. r16 attention+MLP is the best point on that grid and costs a
#: quarter of the largest.
ATTENTION_AND_MLP: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

#: The non-text towers of the multimodal checkpoints (see ``AdapterConfig.exclude_modules``).
MULTIMODAL_TOWERS = r".*\.(vision_tower|audio_tower|multi_modal_projector|embed_vision|embed_audio)(\..*)?"


@dataclass
class AdapterConfig:
    """Parameter-efficient policy shared by every post-training stage.

    Direct-SFT and CoT-SFT must not differ in adapter coverage: a factorial whose
    cells differ in where the adapter sits is not measuring the factor it names.
    """

    r: int = 16
    alpha: int = 16
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ATTENTION_AND_MLP
    #: A regular expression (PEFT ``exclude_modules``, full match on the module
    #: path) for modules that match ``target_modules`` but get no adapter. The
    #: vision and audio towers of Gemma 4 and the vision tower of Ministral 3
    #: use the same projection names as the language model; ``MULTIMODAL_TOWERS``
    #: keeps the adapter on the language model only.
    exclude_modules: str | None = None

    @property
    def scaling(self) -> float:
        """alpha/r, the factor the adapter's output is multiplied by.

        Held constant across rank variants unless the scaling itself is the
        object of study; otherwise a rank comparison varies two things.
        """

        return self.alpha / self.r


@dataclass
class TrainerRuntimeConfig:
    """Backend-neutral runtime settings used by all TRL trainers."""

    # A placeholder so the runtime is constructible on its own, e.g. in tests of
    # the trainer argument mapping. TrainingJobConfig injects the real one.
    output_dir: str = "."
    seed: int = 0
    per_device_train_batch_size: int = 1
    #: Evaluation batch size. HuggingFace defaults this to 8, which is silently
    #: catastrophic here: eval sequences run to 16k tokens, so an unset value
    #: makes eval_on_start the largest forward pass in the entire run and OOMs
    #: before step one. Keep it at the train batch size unless measured otherwise.
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    max_steps: int = -1
    #: Optimization schedule, declared so it enters the config, the W&B record
    #: and the job identity. The defaults reproduce HuggingFace's own.
    optim: str = "adamw_torch"
    #: Linear decay to zero over max_steps. This is what makes an intermediate
    #: checkpoint of a long run *under-annealed* relative to a short run that
    #: finished: at step 1900 of 31897 the learning rate is still ~94% of peak,
    #: while a completed 2000-step run has annealed to zero. The two are not the
    #: same model and must not be plotted as the same series.
    lr_scheduler_type: str = "linear"
    #: Warmup as a fraction of max_steps, the only representation. HF also
    #: accepts warmup_steps and lets it override the ratio; carrying both invites
    #: a config where they disagree. A ratio also gives every rung of the scale
    #: ladder the same schedule shape.
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    num_train_epochs: float = 1.0
    logging_steps: int = 10
    #: Fraction of optimizer steps between validation/checkpoint boundaries.
    #: This is the schedule's source of truth. Keeping evaluation and saving on
    #: the same boundary guarantees that every checkpoint-selection metric has
    #: corresponding weights on disk.
    evaluation_ratio: float = 0.05
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 2
    eval_on_start: bool = True
    task_eval_on_start: bool = True
    load_best_model_at_end: bool = True
    bf16: bool = True
    gradient_checkpointing: bool = True
    report_to: tuple[str, ...] = ("wandb",)
    #: Parallel dataset tokenization. TRL tokenizes the whole corpus before step
    #: one, single-process by default: 24k examples took 3m51s at ~104/s, repeated
    #: on every start and resume.
    dataset_num_proc: int | None = None
    #: Fused linear cross-entropy. Without it the loss materializes a
    #: [seq_len, vocab_size] logits tensor: at 15k tokens and Qwen2.5's 152k
    #: vocabulary that is tens of GiB, even though completion-only loss scores
    #: about ten positions. This is what made a 140GiB H200 run out of memory.
    use_liger_kernel: bool = False
    #: Liger's fused RMSNorm and SwiGLU kernels on the decoder layers, with its
    #: fused cross-entropy off. Each layer keeps fewer intermediates, so the
    #: recompute of a checkpointed layer needs less memory, and the gradients
    #: are the same up to kernel rounding. The weighted-answer loss keeps its
    #: logits_to_keep path, which ``use_liger_kernel`` would replace.
    #: ``TABGYM_LIGER_LAYER_KERNELS=1`` asks for the kernels without a config
    #: change; the field enters ``job_id`` and the variable does not.
    liger_layer_kernels: bool = False
    #: Keep the input of each checkpointed decoder layer in pinned host memory
    #: between forward and backward (``trl_trainers._offloaded_checkpoint``).
    #: The layer inputs are the largest fixed piece of the memory that grows
    #: with the prompt, and ``activation_offloading`` cannot reach them. The
    #: copies change no gradient. ``TABGYM_OFFLOAD_LAYER_INPUTS=1`` asks for it
    #: without a config change; the field enters ``job_id`` and the variable
    #: does not.
    offload_layer_inputs: bool = False
    #: Metric that selects the exported checkpoint. Must name a key the trainer
    #: logs. eval_loss is refused for a production run: it plateaus within about
    #: ten steps and then varies by ~0.01 with no trend, so selection among later
    #: checkpoints is arbitrary: the exported model is whichever checkpoint noise
    #: favoured. The default is the checkpoint's Elo against the frozen
    #: reference pool named by TrainingJobConfig.validation_reference_pool: one
    #: number across task types, decided per table on the benchmark's own
    #: metric, so it is not dominated by the eight-query ROC AUCs a per-table
    #: mean averages. A job that has no pool names a plain task metric.
    metric_for_best_model: str = "eval_rating_elo"
    greater_is_better: bool = True
    #: Marks a smoke or debug run, which may select on eval_loss because it has
    #: no task evaluation to select on. Never set on a run whose checkpoint is
    #: reported.
    smoke: bool = False
    #: Offload activations to host memory between forward and backward.
    activation_offloading: bool = False
    #: Compute dtype for the loaded base model. TRL loads a model passed by name
    #: with torch's fp32 default; bf16=True only enables autocast and does not
    #: change the loaded weights. This matters beyond weight size: SDPA's flash
    #: and memory-efficient backends require fp16/bf16, so an fp32 model silently
    #: falls back to the math backend and materializes the full
    #: [batch, heads, seq, seq] attention matrix.
    model_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    #: Attention kernel. "sdpa" dispatches to flash/memory-efficient backends when
    #: dtype and shape allow; "flash_attention_2" requires the flash-attn package;
    #: "sdpa_sliding_flex" (tabgym/core/sliding_flex_attention.py) runs sliding-window
    #: layers through flex attention and the other layers through SDPA.
    attn_implementation: str = "sdpa"
    #: The kernel that ``job_id`` records in place of ``attn_implementation``, or
    #: None to record ``attn_implementation``. A run that changes its kernel
    #: after it started sets the kernel it started with, so it keeps its job_id
    #: and resumes from its checkpoints.
    identity_attn_implementation: str | None = None
    #: Validation tables used by the *in-training* task evaluation, or None for
    #: all of them. Production runs evaluate all 100 validation tables: since
    #: the evaluator scores length-sorted batches of prompts, a full pass is
    #: minutes rather than the 23 hours per run that once forced a 25-table
    #: monitoring subset. A cap is for smoke/debug runs. When set, whole tables
    #: are kept rather than a sample of episodes: per-table ROC AUC needs several
    #: episodes of a table to be defined at all, and thinning episodes across all
    #: tables would leave most of them unscoreable.
    task_eval_max_tables: int | None = None
    #: GPU batch size for the prediction-based task metric used during training.
    #: This is distinct from per_device_eval_batch_size: the Trainer's loss loop
    #: and TabGym's checkpoint-selection metric are separate evaluations. Keep
    #: the legacy default at one; production configs can opt into the already
    #: exact batched classification/regression evaluator after measuring memory.
    task_eval_batch_size: int = 1
    #: How the in-training task evaluation reads a regression answer: "greedy"
    #: (the answer that the model writes) or "expected_bin" (bins100 examples
    #: only: the expectation of the bin centres under the distribution over
    #: the 100 bin strings, the readout of the bins100 suite cells). The greedy
    #: answer is the mode of that distribution, and its error grows when the
    #: distribution gets wider, also when the mean stays good. The field enters
    #: the job identity only when the run loads its best checkpoint at the end,
    #: because only then it decides what the run exports.
    task_eval_regression_decoding: str = "greedy"
    #: Examples in one optimizer step, summed over all GPUs. The value 1 means
    #: the recipe sets the step size with per_device_train_batch_size and
    #: gradient_accumulation_steps. A larger value makes the launcher derive
    #: the accumulation from the GPU count, so one recipe has the same step
    #: size on any number of GPUs.
    global_batch_size: int = 1
    #: Group examples of similar length in one batch. It lowers padding waste
    #: on a multi-GPU run. It changes the order of the examples, so it is part
    #: of the recipe.
    group_by_length: bool = False
    #: Read the training corpus in its stored order, with no shuffle. A corpus
    #: whose first N episodes are a smaller rung (tools/compose_kmix128_ladder.py)
    #: then gives a WSD-S milestone at step N that has trained on that rung.
    corpus_order: bool = False
    #: With corpus_order: group examples of similar length in one optimizer
    #: step, inside each block of the corpus between two checkpoints
    #: (wsd_milestones, milestone_steps and wsd_start_step). Each block keeps
    #: its examples, so each checkpoint has read the same examples as in the
    #: corpus order. The ranks of a step then finish at about the same time.
    #: The block grows with the distance between two checkpoints. It changes
    #: the examples of each step, so it is part of the recipe.
    group_by_length_in_blocks: bool = False
    #: Extra steps at which to evaluate and checkpoint, on top of eval_steps.
    #: Used on the largest scale rung to record the step counts the shorter rungs
    #: end on, so the under-annealed curve can be compared against the annealed
    #: points without being mistaken for them.
    milestone_steps: tuple[int, ...] = ()
    #: The schedule of lr_scheduler_type "wsd_s" (tabgym/post_training/wsd_schedule.py).
    #: The learning rate decays to zero before each milestone, over
    #: wsd_decay_fraction of the steps up to it, and then a warmup of
    #: wsd_warmup_steps takes it back to the peak. A warmup also starts at
    #: wsd_start_step, the step at which the schedule starts. The last
    #: milestone is max_steps.
    wsd_milestones: tuple[int, ...] = ()
    wsd_decay_fraction: float = 0.1
    wsd_warmup_steps: int = 0
    wsd_start_step: int = 0

    def __post_init__(self) -> None:
        self.wsd_milestones = tuple(int(step) for step in self.wsd_milestones)
        if self.max_steps > 0:
            interval = max(1, math.ceil(self.max_steps * self.evaluation_ratio))
            self.eval_steps = interval
            self.save_steps = interval

    def validate(self) -> None:
        """Reject a schedule that cannot mean what it says."""

        if not 0.0 < self.evaluation_ratio <= 1.0:
            raise ValueError("evaluation_ratio must lie in (0, 1]")
        if self.max_steps > 0:
            expected = max(1, math.ceil(self.max_steps * self.evaluation_ratio))
            if self.eval_steps != expected or self.save_steps != expected:
                raise ValueError(
                    "evaluation and checkpoint cadence must match evaluation_ratio: "
                    f"expected every {expected} steps"
                )
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay cannot be negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive; use a large value to disable clipping")
        if not (0.0 < self.adam_beta1 < 1.0 and 0.0 < self.adam_beta2 < 1.0):
            raise ValueError("adam betas must lie in (0, 1)")
        if self.adam_epsilon <= 0.0:
            raise ValueError("adam_epsilon must be positive")
        if not self.optim or not self.lr_scheduler_type:
            raise ValueError("optimizer and scheduler must be named explicitly")
        if self.optim.startswith("schedule_free") and (
            self.lr_scheduler_type != "constant" or self.warmup_ratio != 0.0
        ):
            # The optimizer averages its iterates in place of a decay. The
            # Trainer gives it warmup_steps, which the config never sets, so a
            # warmup_ratio would reach only the scheduler. Use
            # schedule_free_radam, which needs no warmup.
            raise ValueError(
                "a schedule-free optimizer needs lr_scheduler_type 'constant' "
                "and warmup_ratio 0"
            )
        if self.corpus_order and self.group_by_length:
            raise ValueError("corpus_order and group_by_length set two different orders; choose one")
        if self.group_by_length_in_blocks and not (self.corpus_order and self.global_batch_size > 1):
            raise ValueError("group_by_length_in_blocks needs corpus_order and a global_batch_size above 1")
        if self.lr_scheduler_type == "wsd_s":
            from tabgym.post_training.wsd_schedule import validate_wsd_s

            if self.warmup_ratio != 0.0:
                raise ValueError("a wsd_s schedule sets its warmup in wsd_warmup_steps; set warmup_ratio 0")
            validate_wsd_s(
                milestones=self.wsd_milestones, decay_fraction=self.wsd_decay_fraction,
                warmup_steps=self.wsd_warmup_steps, start_step=self.wsd_start_step,
                max_steps=self.max_steps,
            )
        elif (self.wsd_milestones, self.wsd_decay_fraction, self.wsd_warmup_steps, self.wsd_start_step) != ((), 0.1, 0, 0):
            raise ValueError("the wsd_* fields apply only to lr_scheduler_type 'wsd_s'")
        if not self.metric_for_best_model:
            raise ValueError("checkpoint selection metric must be named")
        if (
            self.load_best_model_at_end
            and self.metric_for_best_model == "eval_loss"
            and not self.smoke
        ):
            raise ValueError(
                "eval_loss cannot select a production checkpoint: it plateaus and "
                "then varies without trend, so the exported model is whichever "
                "checkpoint noise favoured. Name a task metric, or set smoke=true."
            )
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.task_eval_batch_size < 1:
            raise ValueError("task evaluation batch size must be positive")
        if self.task_eval_regression_decoding not in ("greedy", "expected_bin"):
            raise ValueError("task_eval_regression_decoding must be 'greedy' or 'expected_bin'")
        if self.global_batch_size < 1:
            raise ValueError("global_batch_size must be positive")


@dataclass
class WandbConfig:
    """Explicit W&B identity and behavior for a training stage."""

    project: str = "tabgym"
    entity: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = ()
    #: Human-readable run label: corpus, scale, and method (e.g.
    #: "t4-2k-direct-sft-qwen1.5b"). The run *id* stays the content-addressed
    #: job_id so resume keeps working; this only changes what W&B displays.
    #: Left empty, a name is derived from the corpus directory and stage.
    run_name: str = ""
    mode: Literal["online", "offline", "disabled"] = "online"
    log_model: Literal["false", "end", "checkpoint"] = "end"


@dataclass
class DistillationConfig:
    """Answer distillation: a KL term toward a teacher answer distribution.

    The teacher log-probabilities come from the directory in
    ``teacher_logprobs_dir``. ``teacher_job_id`` names the teacher run that
    wrote them.
    """

    teacher_logprobs_dir: str
    teacher_job_id: str
    #: Weight of the KL term. The cross-entropy term gets ``1 - alpha``.
    alpha: float = 0.5
    temperature: float = 2.0

    def validate(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("distillation alpha must be in [0, 1]")
        if self.temperature <= 0:
            raise ValueError("distillation temperature must be positive")
        if not self.teacher_logprobs_dir or not self.teacher_job_id:
            raise ValueError("distillation needs teacher_logprobs_dir and teacher_job_id")


@dataclass
class SFTStageConfig:
    runtime: TrainerRuntimeConfig
    max_length: int = 8192
    #: Drop the episodes longer than ``max_length`` instead of refusing them.
    #: Tokenization keeps every answer span, so an over-length episode stops
    #: the run when this is off. A run that turns it on trains on fewer
    #: episodes than its corpus holds; the log gives the count.
    drop_over_length: bool = False
    packing: bool = False
    #: Which answer positions contribute to the supervised objective.  The
    #: autoregressive mode matches row-causal tabular training: every labeled
    #: demonstration answer and the final query answer are targets, while all
    #: instructions and feature tokens remain masked.
    loss_mode: Literal["all_answers", "query_only"] = "all_answers"
    #: Restrict support-answer loss to episodes sampled at these declared k
    #: values. Empty means every support size.
    support_loss_sizes: tuple[int, ...] = ()
    #: Normalize each episode's loss over answer decisions, optionally giving
    #: equal mass to available deployment depths: (4, 8, 16, 32), or with
    #: ``deployment_depths_128`` also 64 and 128 for the k-mix corpora.
    answer_weighting: Literal[
        "token_mean", "answer_mean", "deployment_depths", "deployment_depths_128"
    ] = "token_mean"
    #: Number of latent (continuous thought) steps before the answer. Zero
    #: means no latent phase. A positive value needs a reasoning_sft job.
    latent_steps: int = 0
    #: Epochs of each curriculum stage that adds one latent step.
    latent_curriculum_epochs: int = 1
    #: Teacher KL term. ``None`` means plain SFT.
    distillation: DistillationConfig | None = None

    def validate(self) -> None:
        self.runtime.validate()
        if self.distillation is not None:
            self.distillation.validate()
            if self.loss_mode != "all_answers":
                raise ValueError("distillation needs loss_mode all_answers")
            if self.packing:
                raise ValueError("distillation cannot use packing")
            if self.answer_weighting == "token_mean":
                # The token_mean path has no weighted trainer, so the loss would have no KL term.
                raise ValueError("distillation needs the weighted answer loss; set answer_weighting")
            if self.drop_over_length:
                raise ValueError(
                    "distillation cannot use drop_over_length: a dropped row moves "
                    "the corpus index of each later step"
                )
            if self.latent_steps > 0:
                raise ValueError("distillation cannot use latent_steps: the latent curriculum reads no teacher rows")
        if self.latent_steps < 0:
            raise ValueError("SFT latent_steps must not be negative")
        if self.latent_curriculum_epochs < 1:
            raise ValueError("SFT latent_curriculum_epochs must be at least one")
        if self.latent_steps > 0:
            if self.runtime.global_batch_size != 1:
                raise ValueError("latent SFT does not support global_batch_size above one")
            if self.packing or self.runtime.use_liger_kernel:
                raise ValueError("latent SFT requires unpacked training without Liger")
            if self.runtime.per_device_train_batch_size != 1:
                raise ValueError("latent SFT requires a per-device batch size of one")
            if self.runtime.load_best_model_at_end:
                raise ValueError(
                    "latent SFT cannot set load_best_model_at_end: the latent "
                    "curriculum reports the final checkpoint of the last stage"
                )
        if self.answer_weighting not in ("token_mean", "answer_mean", "deployment_depths", "deployment_depths_128"):
            raise ValueError("unknown SFT answer_weighting")
        if self.answer_weighting != "token_mean":
            if self.packing or self.runtime.use_liger_kernel:
                raise ValueError("weighted answers require unpacked SFT without Liger")
            if self.runtime.per_device_train_batch_size != 1 or self.runtime.gradient_accumulation_steps != 1:
                raise ValueError("weighted answer screen requires batch size and accumulation of one")
            if self.support_loss_sizes:
                raise ValueError("weighted answers cannot restrict declared support sizes")
            if self.answer_weighting.startswith("deployment_depths") and self.loss_mode != "all_answers":
                raise ValueError("deployment_depths requires all_answers")
        if self.loss_mode not in ("all_answers", "query_only"):
            raise ValueError("SFT loss_mode must be 'all_answers' or 'query_only'")
        if any(size < 1 for size in self.support_loss_sizes):
            raise ValueError("SFT support_loss_sizes must contain only positive values")
        if len(self.support_loss_sizes) != len(set(self.support_loss_sizes)):
            raise ValueError("SFT support_loss_sizes must not contain duplicates")
        if self.max_length < 1:
            raise ValueError("SFT max_length must be positive")
        if self.loss_mode == "all_answers" and self.packing:
            raise ValueError("all_answers SFT carries explicit label masks and cannot use TRL packing")


#: The reward functions the GRPO runner composes, in the order it passes them.
#: reward_weights is positional, so a weight vector of the wrong length silently
#: reweights the wrong term or drops one; naming them here makes the length a
#: checkable fact rather than a hard-coded 2.
GRPO_REWARD_FUNCTIONS: tuple[str, ...] = ("answer", "format")


@dataclass
class GRPOStageConfig:
    runtime: TrainerRuntimeConfig
    num_generations: int = 8
    max_completion_length: int = 512
    temperature: float = 1.0
    beta: float = 0.0
    epsilon: float = 0.2
    epsilon_high: float | None = None
    loss_type: Literal["grpo", "bnpo", "dr_grpo", "dapo", "cispo"] = "dapo"
    scale_rewards: Literal["group", "batch", "none"] = "group"
    active_sampling: bool = False
    active_sampling_max_attempts: int = 8
    #: A bounded smoke may retain a zero-gradient microstep so wiring can be
    #: inspected. Reportable runs must fail instead of silently training on an
    #: effective batch that DAPO dynamic sampling did not fill.
    dynamic_sampling_exhaustion_policy: Literal["zero", "error"] = "zero"
    #: Prompt groups generated per generation round. TRL defaults this to
    #: gradient_accumulation_steps, so raising accumulation to widen an update
    #: also multiplies the batch generated and scored in one forward pass: at
    #: 8 groups of 8 generations that is 64 sequences, which exhausts a 45GB
    #: card. Pinning it to 1 holds the scoring batch at a single group while
    #: accumulation still averages the update over many of them.
    steps_per_generation: int | None = None
    #: Explicitly controls whether the policy is asked for only the final answer
    #: or is allowed/encouraged to generate a reasoning trajectory before the
    #: same terminal Answer: line. This is an experimental axis, not inferred
    #: from the SFT parent.
    rollout_mode: Literal["direct", "reasoning"] = "direct"
    log_completions: bool = True
    num_completions_to_print: int | None = 2
    use_vllm: bool = True
    #: Colocate runs vLLM inside the trainer process. There is then no HTTP
    #: contract between two independently versioned projects to disagree on, and
    #: TRL fixes the generation logprobs to "processed_logprobs" itself, which is
    #: what the importance sampling correction requires. Server mode leaves that
    #: to a launch flag.
    vllm_mode: Literal["colocate", "server"] = "colocate"
    #: Colocate shares one GPU between generation and training, so vLLM's share
    #: is what remains for optimizer state and activations.
    vllm_gpu_memory_utilization: float = 0.3
    #: Sleep discards vLLM's weights between generation rounds and re-pushes them,
    #: trading a transfer for the memory an optimizer step needs.
    vllm_enable_sleep_mode: bool = True
    vllm_max_model_length: int | None = None
    vllm_server_host: str = "127.0.0.1"
    vllm_server_port: int = 8000
    vllm_server_timeout: float = 600.0
    vllm_group_port: int = 51216
    reward_weights: tuple[float, ...] = (1.0, 0.2)

    def validate(self) -> None:
        self.runtime.validate()
        if self.runtime.global_batch_size != 1:
            raise ValueError("GRPO does not support global_batch_size above one")
        if self.rollout_mode not in ("direct", "reasoning"):
            raise ValueError("GRPO rollout_mode must be 'direct' or 'reasoning'")
        if len(self.reward_weights) != len(GRPO_REWARD_FUNCTIONS):
            raise ValueError(
                f"reward_weights has {len(self.reward_weights)} entries for "
                f"{len(GRPO_REWARD_FUNCTIONS)} reward functions "
                f"{GRPO_REWARD_FUNCTIONS}; the mapping is positional"
            )
        if any(weight < 0 for weight in self.reward_weights):
            raise ValueError("reward weights cannot be negative")
        if not any(self.reward_weights):
            raise ValueError("at least one reward must carry weight")
        if self.beta < 0:
            raise ValueError("GRPO beta cannot be negative")
        if self.epsilon <= 0:
            raise ValueError("GRPO clipping epsilon must be positive")
        if self.epsilon_high is not None and self.epsilon_high < self.epsilon:
            raise ValueError("GRPO upper clipping epsilon cannot be below epsilon")
        if self.active_sampling_max_attempts < 1:
            raise ValueError("active_sampling_max_attempts must be positive")
        if self.vllm_mode not in ("colocate", "server"):
            raise ValueError("vllm_mode must be 'colocate' or 'server'")
        if not 0.0 < self.vllm_gpu_memory_utilization < 1.0:
            raise ValueError("vllm_gpu_memory_utilization must be between 0 and 1")
        if self.dynamic_sampling_exhaustion_policy not in ("zero", "error"):
            raise ValueError(
                "dynamic_sampling_exhaustion_policy must be 'zero' or 'error'"
            )
        if self.active_sampling and self.reward_weights[0] <= 0:
            raise ValueError(
                "DAPO dynamic sampling requires a positive primary answer-reward weight"
            )
        if self.steps_per_generation is not None and self.steps_per_generation < 1:
            raise ValueError("steps_per_generation must be positive")
        # An SFT-scale learning rate is far too large for policy-gradient
        # updates, and nothing about the shared runtime object prevents one
        # reaching GRPO by inheritance.
        if self.runtime.learning_rate > MAX_GRPO_LEARNING_RATE:
            raise ValueError(
                f"learning_rate {self.runtime.learning_rate:g} exceeds the GRPO "
                f"ceiling {MAX_GRPO_LEARNING_RATE:g}; this is an SFT-scale rate "
                f"reaching a policy-gradient stage through the shared runtime"
            )


#: Ceiling on the GRPO learning rate. The runtime config is shared with SFT,
#: whose 2e-4 default is two orders of magnitude too high for a policy-gradient
#: update and would otherwise be inherited.
MAX_GRPO_LEARNING_RATE = 5e-5


@dataclass
class ExperimentConfig:
    """LEGACY. The eval-slice CLI surface; not the production training path.

    Production runs are described by `tabgym.post_training.job.TrainingJobConfig` over
    frozen artifacts, and are launched from a JSON config in `configs/benchmark/`.
    This dataclass predates that and survives only for the `tyro` command line of
    the original evaluation slice.

    Its defaults are actively misleading if read as the production recipe: a
    model we do not train (Qwen3-8B), and dataset selectors naming
    `llm_benchmark`, which is neither of the two headline suites and overlaps
    them. Nothing here participates in artifact identity, contamination
    filtering, or the launch gate.
    """

    prompt: PromptConfig = field(default_factory=PromptConfig)
    policy: PolicyInitConfig = field(default_factory=PolicyInitConfig)
    regression_target: RegressionTargetConfig = field(default_factory=RegressionTargetConfig)
    train_datasets: str = "llm_benchmark_train"
    eval_datasets: str = "llm_benchmark"
    seed: int = 0
    exp_name: str | None = None


def assert_table_id_disjoint(train_ids: set[str], eval_ids: set[str]) -> None:
    """Raise if a table id appears on both sides.

    The weakest of the checks and never sufficient alone: a re-upload under a
    different id passes it, which is why the source-family and content checks
    exist. Named so that a caller cannot mistake it for a contamination
    guarantee.
    """

    overlap = sorted(train_ids & eval_ids)
    if overlap:
        raise ValueError(f"train/eval table id overlap ({len(overlap)}): {', '.join(overlap)}")


def assert_source_family_disjoint(train_families: set[str], eval_families: set[str]) -> None:
    """Raise if a source family spans both sides.

    Alternate uploads of one dataset share a family, so this catches the
    re-upload that an id comparison misses.
    """

    overlap = sorted(train_families & eval_families)
    if overlap:
        raise ValueError(
            f"train/eval source-family overlap ({len(overlap)}): {', '.join(overlap)}"
        )
