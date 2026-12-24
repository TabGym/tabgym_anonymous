from collections import defaultdict, deque
from types import SimpleNamespace

import pytest
import torch

import tabgym.post_training.trl_trainers as adapters
from tabgym.core.config import GRPOStageConfig, SFTStageConfig, TrainerRuntimeConfig


class _Args:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _Trainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _fake_trl(monkeypatch):
    monkeypatch.setattr(adapters, "_trl_classes", lambda: (_Args, _Trainer, _Args, _Trainer))
    monkeypatch.setattr(adapters, "make_lora_config", lambda config: ("lora", config.r))


def test_sft_factory_uses_prompt_completion_contract_for_every_target(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = SFTStageConfig(
        runtime=TrainerRuntimeConfig(output_dir=str(tmp_path), report_to=()),
        max_length=2048,
    )
    trainer = adapters.TRLTrainerFactory().build_sft(
        model="model",
        processing_class="tokenizer",
        train_dataset="train",
        eval_dataset="eval",
        config=cfg,
    )
    assert trainer.kwargs["args"].kwargs["completion_only_loss"] is True
    assert trainer.kwargs["args"].kwargs["max_length"] == 2048
    assert trainer.kwargs["args"].kwargs["eval_strategy"] == "steps"
    assert trainer.kwargs["args"].kwargs["eval_steps"] == 100
    assert trainer.kwargs["args"].kwargs["load_best_model_at_end"] is True
    assert (
        trainer.kwargs["args"].kwargs["metric_for_best_model"]
        == cfg.runtime.metric_for_best_model
    )
    assert trainer.kwargs["args"].kwargs["metric_for_best_model"] != "eval_loss"
    assert trainer.kwargs["peft_config"] == ("lora", 16)
    assert "supervision_target" not in trainer.kwargs


def test_sft_factory_disables_evaluation_without_eval_data(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = SFTStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    trainer = adapters.TRLTrainerFactory().build_sft(
        model="model", processing_class="tokenizer", train_dataset="train",
        eval_dataset=None, config=cfg,
    )
    args = trainer.kwargs["args"].kwargs
    assert args["eval_strategy"] == "no"
    assert args["load_best_model_at_end"] is False


def test_sft_trainer_requests_model_outputs_without_deprecated_config_fallback():
    class BaseTrainer:
        def compute_loss(self, model, inputs, *args, **kwargs):
            return inputs

    trainer = adapters.return_dict_sft_trainer_class(BaseTrainer)()

    assert trainer.compute_loss(None, {"input_ids": [1]}) == {
        "input_ids": [1], "return_dict": True,
    }


def test_answer_only_collator_preserves_masks_and_right_pads():
    class Tokenizer:
        padding_side = "right"

        def pad(self, features, padding, return_tensors):
            width = max(len(feature["input_ids"]) for feature in features)
            ids = [feature["input_ids"] + [0] * (width - len(feature["input_ids"])) for feature in features]
            masks = [[1] * len(feature["input_ids"]) + [0] * (width - len(feature["input_ids"])) for feature in features]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}

    batch = adapters.AnswerOnlyDataCollator(Tokenizer())([
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
        {"input_ids": [4], "attention_mask": [1], "labels": [4]},
    ])
    assert batch["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_warmup_adapter_preserves_ratio_across_transformers_versions():
    class Transformers4Config:
        def __init__(self, warmup_ratio=0.0):
            pass

    class Transformers5Config:
        def __init__(self, warmup_steps=0.0):
            pass

    runtime = TrainerRuntimeConfig(warmup_ratio=0.125)
    assert adapters._warmup_options(Transformers4Config, runtime) == {
        "warmup_ratio": 0.125
    }
    assert adapters._warmup_options(Transformers5Config, runtime) == {
        "warmup_steps": 0.125
    }


def test_grpo_factory_maps_server_and_reward_settings(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = GRPOStageConfig(
        runtime=TrainerRuntimeConfig(output_dir=str(tmp_path), report_to=()),
        num_generations=4,
        max_completion_length=128,
        temperature=0.7,
        log_completions=True,
        num_completions_to_print=3,
        vllm_mode="server",
        vllm_server_port=8123,
    )

    def reward(completions, **kwargs):
        return [1.0] * len(completions)

    trainer = adapters.TRLTrainerFactory().build_grpo(
        model="parent-checkpoint",
        processing_class="tokenizer",
        train_dataset="train",
        reward_funcs=[reward],
        config=cfg,
    )
    args = trainer.kwargs["args"].kwargs
    assert args["use_vllm"] is True
    assert args["vllm_mode"] == "server"
    assert args["vllm_server_port"] == 8123
    assert args["num_generations"] == 4
    assert args["max_completion_length"] == 128
    assert args["temperature"] == 0.7
    assert args["log_completions"] is True
    assert args["num_completions_to_print"] == 3
    assert trainer.kwargs["reward_funcs"] == [reward]


def _group(prompt="original", task_type="classification", n=4):
    return [{"prompt": prompt, "task_type": task_type} for _ in range(n)]


def _dynamic_test_trainer(
    reward_sequences,
    *,
    task_type="classification",
    max_attempts=4,
    exhaustion_policy="zero",
):
    sequence_iter = iter(reward_sequences)

    def answer_reward(completions, **_):
        return list(next(sequence_iter))

    recorder = adapters._RewardRecorder(answer_reward)

    class BaseTrainer:
        def __init__(self, **_):
            self.model = SimpleNamespace(training=True)
            self.accelerator = SimpleNamespace(num_processes=1)
            self.args = SimpleNamespace(seed=17)
            self.state = SimpleNamespace(global_step=3)
            self.train_dataset = [
                {"prompt": "replacement-a", "task_type": task_type},
                {"prompt": "replacement-b", "task_type": task_type},
            ]
            self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
            self._logs = {
                "prompt": deque(maxlen=16),
                "completion": deque(maxlen=16),
                "rewards": {"answer": deque(maxlen=16)},
                "advantages": deque(maxlen=16),
            }
            self.calls = []

        def _generate_and_score_completions(self, inputs):
            self.calls.append(inputs)
            rewards = recorder(completions=["x"] * len(inputs))
            self._metrics["train"]["base"].append(float(len(self.calls)))
            self._logs["prompt"].append(inputs[0]["prompt"])
            self._logs["rewards"]["answer"].append(sum(rewards) / len(rewards))
            # Deliberately make total advantages nonzero whenever the answer
            # reward is constant. This simulates format-reward variation and
            # proves dynamic sampling keys off the answer reward itself.
            if max(rewards) == min(rewards):
                advantages = torch.tensor([1.0, -1.0, 0.0, 0.0])
            else:
                advantages = torch.tensor([-1.0, 1.0, -1.0, 1.0])
            return {"advantages": advantages}

    trainer_class = adapters._dynamic_sampling_trainer_class(BaseTrainer)
    trainer = trainer_class(
        dynamic_sampling_max_attempts=max_attempts,
        dynamic_sampling_answer_reward=recorder,
        dynamic_sampling_exhaustion_policy=exhaustion_policy,
    )
    return trainer


def test_dynamic_sampling_rejects_all_wrong_despite_format_advantage():
    trainer = _dynamic_test_trainer(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
    )
    output = trainer._generate_and_score_completions(_group())

    assert output["advantages"].abs().sum().item() > 0
    assert len(trainer.calls) == 2
    assert all(
        item["prompt"].startswith("replacement-") for item in trainer.calls[1]
    )
    assert len({item["prompt"] for item in trainer.calls[1]}) == 1
    assert trainer._metrics["train"]["dynamic_sampling/attempts"] == [2.0]
    assert trainer._metrics["train"]["dynamic_sampling/rejected_all_wrong"] == [1.0]
    assert trainer._metrics["train"]["dynamic_sampling/rejected_all_correct"] == [0.0]
    assert trainer._metrics["train"]["dynamic_sampling/exhausted"] == [0.0]
    assert list(trainer._logs["prompt"]) == [trainer.calls[-1][0]["prompt"]]


def test_dynamic_sampling_rejects_all_correct_classification_group():
    trainer = _dynamic_test_trainer(
        [[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]
    )
    trainer._generate_and_score_completions(_group())

    assert len(trainer.calls) == 2
    assert trainer._metrics["train"]["dynamic_sampling/rejected_all_correct"] == [1.0]
    assert trainer._metrics["train"]["dynamic_sampling/classification_pass_rate"] == [0.75]


def test_dynamic_sampling_accepts_continuous_regression_reward_variation():
    trainer = _dynamic_test_trainer(
        [[0.10, 0.11, 0.15, 0.20]], task_type="regression"
    )
    trainer._generate_and_score_completions(_group(task_type="regression"))

    assert len(trainer.calls) == 1
    assert trainer._metrics["train"]["dynamic_sampling/attempts"] == [1.0]
    assert trainer._metrics["train"]["dynamic_sampling/answer_reward_std"][0] > 0.0
    assert "dynamic_sampling/classification_pass_rate" not in trainer._metrics["train"]


def test_dynamic_sampling_exhaustion_zeros_format_only_advantage():
    trainer = _dynamic_test_trainer(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        max_attempts=2,
    )
    output = trainer._generate_and_score_completions(_group())

    assert output["advantages"].abs().sum().item() == 0.0
    assert trainer._metrics["train"]["dynamic_sampling/exhausted"] == [1.0]
    assert trainer._metrics["train"]["dynamic_sampling/rejected_groups"] == [2.0]


def test_dynamic_sampling_production_exhaustion_raises():
    trainer = _dynamic_test_trainer(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
        max_attempts=2,
        exhaustion_policy="error",
    )

    with pytest.raises(RuntimeError, match="exhausted 2 proposals"):
        trainer._generate_and_score_completions(_group())

    assert trainer._metrics["train"]["dynamic_sampling/exhausted"] == [1.0]


def test_dynamic_sampling_rejects_generation_batch_with_multiple_prompts():
    trainer = _dynamic_test_trainer([[0.0, 1.0, 0.0, 1.0]])
    bad = _group(prompt="a", n=2) + _group(prompt="b", n=2)
    with pytest.raises(RuntimeError, match="one repeated prompt group"):
        trainer._generate_and_score_completions(bad)


def test_answer_reward_informativeness_requires_real_variation():
    assert not adapters._answer_rewards_are_informative([0.0] * 8)
    assert not adapters._answer_rewards_are_informative([1.0] * 8)
    assert adapters._answer_rewards_are_informative([0.0] * 7 + [1.0])
    assert adapters._answer_rewards_are_informative([0.10, 0.11, 0.15, 0.20])


def test_replacement_prompt_selection_is_reproducible_and_proposal_specific():
    first = adapters._replacement_index(
        seed=7, global_step=11, proposal_index=2, attempt=1, dataset_size=10_000
    )
    second = adapters._replacement_index(
        seed=7, global_step=11, proposal_index=2, attempt=1, dataset_size=10_000
    )
    next_proposal = adapters._replacement_index(
        seed=7, global_step=11, proposal_index=3, attempt=1, dataset_size=10_000
    )
    assert first == second
    assert first != next_proposal


def test_dynamic_sampling_requires_one_complete_prompt_group(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    reward = lambda completions, **kwargs: [0.0] * len(completions)

    with pytest.raises(ValueError, match="per_device_train_batch_size=num_generations"):
        adapters.TRLTrainerFactory().build_grpo(
            model="model",
            processing_class="tokenizer",
            train_dataset="train",
            reward_funcs=[reward],
            config=GRPOStageConfig(
                runtime=TrainerRuntimeConfig(
                    output_dir=str(tmp_path), per_device_train_batch_size=1
                ),
                num_generations=4,
                active_sampling=True,
                steps_per_generation=1,
            ),
        )

    with pytest.raises(ValueError, match="steps_per_generation=1"):
        adapters.TRLTrainerFactory().build_grpo(
            model="model",
            processing_class="tokenizer",
            train_dataset="train",
            reward_funcs=[reward],
            config=GRPOStageConfig(
                runtime=TrainerRuntimeConfig(
                    output_dir=str(tmp_path), per_device_train_batch_size=4
                ),
                num_generations=4,
                active_sampling=True,
                steps_per_generation=None,
            ),
        )


def test_dynamic_sampling_wraps_only_primary_answer_reward(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)

    def answer(completions, **kwargs):
        return [0.0] * len(completions)

    def format_reward(completions, **kwargs):
        return [1.0] * len(completions)

    trainer = adapters.TRLTrainerFactory().build_grpo(
        model="model",
        processing_class="tokenizer",
        train_dataset="train",
        reward_funcs=[answer, format_reward],
        config=GRPOStageConfig(
            runtime=TrainerRuntimeConfig(
                output_dir=str(tmp_path), per_device_train_batch_size=4
            ),
            num_generations=4,
            active_sampling=True,
            active_sampling_max_attempts=16,
            steps_per_generation=1,
        ),
    )
    rewards = trainer.kwargs["reward_funcs"]
    assert isinstance(rewards[0], adapters._RewardRecorder)
    assert rewards[0].reward_func is answer
    assert rewards[0].__name__ == answer.__name__
    assert rewards[1] is format_reward


def test_grpo_factory_accepts_slurm_server_ports_from_environment(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    monkeypatch.setenv("TABGYM_VLLM_HOST", "127.0.0.9")
    monkeypatch.setenv("TABGYM_VLLM_PORT", "23456")
    monkeypatch.setenv("TABGYM_VLLM_GROUP_PORT", "45678")
    cfg = GRPOStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    trainer = adapters.TRLTrainerFactory().build_grpo(
        model="model",
        processing_class="tokenizer",
        train_dataset="train",
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
        config=cfg,
    )
    args = trainer.kwargs["args"].kwargs
    assert args["vllm_server_host"] == "127.0.0.9"
    assert args["vllm_server_port"] == 23456
    assert args["vllm_group_port"] == 45678


def test_steps_per_generation_reaches_the_trainer_when_supported(monkeypatch, tmp_path):
    """TRL otherwise ties the generated batch to gradient_accumulation_steps.

    Pinning this to one makes each generation batch one train microbatch. For
    dynamic sampling the train microbatch is itself one complete prompt group:
    per_device_train_batch_size == num_generations.
    """

    class _NamedArgs:
        def __init__(self, steps_per_generation=None, **kwargs):
            self.kwargs = dict(kwargs, steps_per_generation=steps_per_generation)

    monkeypatch.setattr(
        adapters, "_trl_classes", lambda: (_Args, _Trainer, _NamedArgs, _Trainer)
    )
    monkeypatch.setattr(adapters, "make_lora_config", lambda config: ("lora", config.r))

    reward = lambda completions, **kwargs: [0.0] * len(completions)
    pinned = adapters.TRLTrainerFactory().build_grpo(
        model="model", processing_class="tokenizer", train_dataset="train",
        reward_funcs=[reward],
        config=GRPOStageConfig(
            runtime=TrainerRuntimeConfig(
                output_dir=str(tmp_path), gradient_accumulation_steps=8
            ),
            steps_per_generation=1,
        ),
    )
    assert pinned.kwargs["args"].kwargs["steps_per_generation"] == 1

    default = adapters.TRLTrainerFactory().build_grpo(
        model="model", processing_class="tokenizer", train_dataset="train",
        reward_funcs=[reward],
        config=GRPOStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path))),
    )
    assert default.kwargs["args"].kwargs["steps_per_generation"] is None


def test_a_custom_collator_keeps_the_pretokenized_label_mask(monkeypatch, tmp_path):
    """all_answers rows arrive tokenized with an explicit mask in "labels".

    TRL retokenizes from prompt/completion unless told not to, and the Trainer
    drops columns the model's forward does not name. Either one removes
    "labels" before the collator sees it, which fails on the first batch.
    """

    class _NamedArgs:
        def __init__(self, dataset_kwargs=None, remove_unused_columns=True, **kwargs):
            self.kwargs = dict(
                kwargs,
                dataset_kwargs=dataset_kwargs,
                remove_unused_columns=remove_unused_columns,
            )

    monkeypatch.setattr(
        adapters, "_trl_classes", lambda: (_NamedArgs, _Trainer, _Args, _Trainer)
    )
    monkeypatch.setattr(adapters, "make_lora_config", lambda config: ("lora", config.r))
    cfg = SFTStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path), report_to=()))

    collated = adapters.TRLTrainerFactory().build_sft(
        model="model", processing_class="tokenizer", train_dataset="train",
        eval_dataset="eval", config=cfg, data_collator=object(),
    ).kwargs["args"].kwargs
    assert collated["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert collated["remove_unused_columns"] is False

    # Without one, TRL keeps its own preparation and column pruning.
    plain = adapters.TRLTrainerFactory().build_sft(
        model="model", processing_class="tokenizer", train_dataset="train",
        eval_dataset="eval", config=cfg,
    ).kwargs["args"].kwargs
    assert plain["dataset_kwargs"] is None
    assert plain["remove_unused_columns"] is True


def test_continuation_factory_does_not_stack_a_new_adapter(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = GRPOStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    trainer = adapters.TRLTrainerFactory(create_adapter=False).build_grpo(
        model="already-trainable-parent-adapter",
        processing_class="tokenizer",
        train_dataset="train",
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
        config=cfg,
    )
    assert trainer.kwargs["peft_config"] is None


def test_grpo_factory_rejects_implicit_reward(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = GRPOStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    try:
        adapters.TRLTrainerFactory().build_grpo(
            model="model",
            processing_class="tokenizer",
            train_dataset="train",
            reward_funcs=[],
            config=cfg,
        )
    except ValueError as error:
        assert "reward" in str(error)
    else:
        raise AssertionError("empty reward list should fail")


def _toy_model():
    from transformers.modeling_layers import GradientCheckpointingLayer

    class ToyDecoderLayer(GradientCheckpointingLayer):
        pass

    class ToyBlock(GradientCheckpointingLayer):
        pass

    model = torch.nn.Sequential(ToyDecoderLayer(), ToyBlock(), torch.nn.Linear(1, 1))
    return model


def _build_multi(monkeypatch, tmp_path, *, world, rank, global_batch_size=4, grouped=False,
                 model=None, local_rank=True):
    _fake_trl(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("RANK", str(rank))
    if local_rank:
        monkeypatch.setenv("LOCAL_RANK", str(rank))
    else:
        monkeypatch.delenv("LOCAL_RANK", raising=False)
    cfg = SFTStageConfig(runtime=TrainerRuntimeConfig(
        output_dir=str(tmp_path), report_to=("wandb",), global_batch_size=global_batch_size,
    ))
    return adapters.TRLTrainerFactory().build_sft(
        model=_toy_model() if model is None else model, processing_class="tokenizer",
        train_dataset=list(range(5)), eval_dataset=None, config=cfg, grouped=grouped,
    )


def test_single_batch_runtime_has_no_fsdp_and_keeps_accumulation(monkeypatch, tmp_path):
    _fake_trl(monkeypatch)
    cfg = SFTStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    trainer = adapters.TRLTrainerFactory().build_sft(
        model="model", processing_class="tokenizer", train_dataset="train",
        eval_dataset=None, config=cfg,
    )
    args = trainer.kwargs["args"].kwargs
    assert "fsdp" not in args and "fsdp_config" not in args
    assert "gradient_checkpointing_kwargs" not in args
    assert args["gradient_accumulation_steps"] == cfg.runtime.gradient_accumulation_steps


def test_global_batch_four_on_two_ranks_uses_fsdp_and_accumulation_two(monkeypatch, tmp_path):
    args = _build_multi(monkeypatch, tmp_path, world=2, rank=0).kwargs["args"].kwargs
    assert args["gradient_accumulation_steps"] == 2
    assert args["fsdp"] == "full_shard auto_wrap"
    assert args["fsdp_config"]["state_dict_type"] == "FULL_STATE_DICT"
    assert args["fsdp_config"]["transformer_layer_cls_to_wrap"] == ["ToyDecoderLayer"]
    assert args["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert args["report_to"] == ["wandb"]


def test_fsdp_options_use_fsdp2_and_take_version_one_from_the_environment(monkeypatch):
    # FSDP2 is the version of a new run; a run that started on FSDP1 keeps it
    # with TABGYM_FSDP_VERSION=1, because a change breaks its optimizer resume.
    from tabgym.post_training.trl_trainers import FSDP_VERSION_ENV, fsdp_options

    monkeypatch.delenv(FSDP_VERSION_ENV, raising=False)
    assert fsdp_options(["ToyDecoderLayer"])["fsdp_config"]["version"] == 2
    monkeypatch.setenv(FSDP_VERSION_ENV, "1")
    assert fsdp_options(["ToyDecoderLayer"])["fsdp_config"]["version"] == 1
    monkeypatch.setenv(FSDP_VERSION_ENV, "3")
    with pytest.raises(ValueError, match="must be 1 or 2"):
        fsdp_options(["ToyDecoderLayer"])


def test_non_main_rank_reports_nowhere(monkeypatch, tmp_path):
    args = _build_multi(monkeypatch, tmp_path, world=2, rank=1).kwargs["args"].kwargs
    assert args["report_to"] == []


def test_multi_gpu_sft_needs_a_preloaded_model(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="preloaded model"):
        _build_multi(monkeypatch, tmp_path, world=2, rank=0, model="name")


def test_decoder_layer_class_names_lists_checkpoint_decoder_layers():
    assert adapters.decoder_layer_class_names(_toy_model()) == ["ToyDecoderLayer"]


def test_grouped_trainer_samples_in_dataset_order(monkeypatch, tmp_path):
    class Base:
        def __init__(self, **kwargs):
            self.train_dataset = kwargs["train_dataset"]

    monkeypatch.setattr(adapters, "_trl_classes", lambda: (_Args, Base, _Args, Base))
    monkeypatch.setattr(adapters, "make_lora_config", lambda config: None)
    cfg = SFTStageConfig(runtime=TrainerRuntimeConfig(output_dir=str(tmp_path)))
    trainer = adapters.TRLTrainerFactory().build_sft(
        model="model", processing_class="tokenizer", train_dataset=list(range(5)),
        eval_dataset=None, config=cfg, grouped=True,
    )
    assert list(iter(trainer._get_train_sampler())) == [0, 1, 2, 3, 4]
    assert list(iter(trainer._get_train_sampler(list(range(3))))) == [0, 1, 2]


def test_global_batch_without_torchrun_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="torchrun"):
        _build_multi(monkeypatch, tmp_path, world=1, rank=0, global_batch_size=4,
                     local_rank=False)


def test_fsdp_without_decoder_layers_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="decoder layer"):
        _build_multi(monkeypatch, tmp_path, world=2, rank=0, model=torch.nn.Linear(1, 1))


class _LogitTable(torch.nn.Module):
    """Return logits from a parameter at the requested shifted positions."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.nn.Parameter(table)

    def forward(self, input_ids, logits_to_keep, use_cache, return_dict, **kwargs):
        return SimpleNamespace(logits=self.table[:, logits_to_keep])


def _distill_inputs():
    # Two rows of length 5, so the shifted length is 4. Row 0 supervises
    # positions 1 (answer) and 2 (EOS). Row 1 supervises position 2 (answer)
    # and 3 (EOS). The vocabulary has 6 tokens.
    labels = torch.tensor([[-100, -100, 3, 5, -100], [-100, -100, -100, 1, 5]])
    weights = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.5, 0.5]])
    return {
        "input_ids": torch.zeros(2, 5, dtype=torch.long),
        "labels": labels,
        "loss_weights": weights,
        "teacher_candidates": torch.tensor([[[3, 4, -1]], [[0, 1, 2]]]),
        "teacher_positions": torch.tensor([[1], [2]]),
    }


def _table(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, 4, 6, generator=generator)


def test_distillation_alpha_zero_equals_plain_loss():
    inputs = _distill_inputs()
    inputs["teacher_logprobs"] = torch.log_softmax(torch.randn(2, 1, 3), dim=-1)
    inputs["teacher_logprobs"][0, 0, 2] = float("nan")
    plain = {k: v for k, v in inputs.items() if not k.startswith("teacher_")}
    model = _LogitTable(_table())
    loss_plain, _ = adapters.weighted_answer_loss(model, plain)
    loss_alpha0, _, terms = adapters.weighted_answer_loss(model, inputs, distillation=(0.0, 2.0))
    assert torch.equal(loss_plain, loss_alpha0)
    assert torch.equal(terms["ce"], loss_plain.detach())
    loss_alpha0.backward()
    assert torch.isfinite(model.table.grad).all()


def test_distillation_alpha_one_one_hot_teacher_is_cross_entropy_at_t1():
    inputs = _distill_inputs()
    # The teacher puts all mass on the gold candidate. A large finite negative
    # value keeps exp() at zero without the 0 * inf = NaN of a true -inf.
    inputs["teacher_logprobs"] = torch.tensor([[[0.0, -1e9, float("nan")]], [[-1e9, 0.0, -1e9]]])
    table = _table()
    model = _LogitTable(table)
    loss, _, terms = adapters.weighted_answer_loss(model, inputs, distillation=(1.0, 1.0))
    full_ce = torch.nn.functional.cross_entropy
    answer0 = -torch.log_softmax(table[0, 1, [3, 4]], dim=-1)[0]
    answer1 = -torch.log_softmax(table[1, 2, [0, 1, 2]], dim=-1)[1]
    eos0 = full_ce(table[0, 2][None], torch.tensor([5]))
    eos1 = full_ce(table[1, 3][None], torch.tensor([5]))
    expected = (0.5 * (answer0 + eos0) + 0.5 * (answer1 + eos1)) / 2
    assert torch.allclose(loss, expected)
    assert torch.allclose(terms["kl"], (answer0 + answer1) / 2)
    loss.backward()
    assert torch.isfinite(model.table.grad).all()


def test_distillation_kl_is_zero_when_student_matches_teacher():
    inputs = _distill_inputs()
    table = _table()
    teacher = torch.full((2, 1, 3), float("nan"))
    teacher[0, 0, :2] = torch.log_softmax(table[0, 1, [3, 4]], dim=-1)
    teacher[1, 0] = torch.log_softmax(table[1, 2, [0, 1, 2]], dim=-1)
    inputs["teacher_logprobs"] = teacher
    model = _LogitTable(table)
    alpha = 0.3
    loss, _, terms = adapters.weighted_answer_loss(model, inputs, distillation=(alpha, 2.0))
    assert torch.allclose(terms["kl"], torch.tensor(0.0), atol=1e-6)
    full_ce = torch.nn.functional.cross_entropy
    ce = lambda b, p, t: full_ce(table[b, p][None], torch.tensor([t]))  # noqa: E731
    expected = (
        0.5 * ((1 - alpha) * ce(0, 1, 3) + ce(0, 2, 5)) + 0.5 * ((1 - alpha) * ce(1, 2, 1) + ce(1, 3, 5))
    ) / 2
    assert torch.allclose(loss, expected, atol=1e-6)


def test_distillation_refuses_a_teacher_position_without_supervision():
    inputs = _distill_inputs()
    inputs["teacher_logprobs"] = torch.zeros(2, 1, 3)
    inputs["teacher_positions"] = torch.tensor([[0], [2]])
    with pytest.raises(ValueError, match="teacher position"):
        adapters.weighted_answer_loss(_LogitTable(_table()), inputs, distillation=(0.5, 2.0))


class _PadTokenizer:
    def __init__(self, side):
        self.padding_side = side

    def pad(self, features, padding, return_tensors):
        width = max(len(feature["input_ids"]) for feature in features)
        rows = []
        for feature in features:
            fill = [0] * (width - len(feature["input_ids"]))
            rows.append(fill + feature["input_ids"] if self.padding_side == "left" else feature["input_ids"] + fill)
        return {"input_ids": torch.tensor(rows)}


def _teacher_feature(length, positions, candidates, logprobs):
    import numpy as np

    return {
        "input_ids": list(range(1, length + 1)),
        "labels": [-100] * length,
        "loss_weights": [0.0] * length,
        "teacher_positions": np.asarray(positions, dtype=np.int32),
        "teacher_candidates": np.asarray(candidates, dtype=np.int32),
        "teacher_logprobs": np.asarray(logprobs, dtype=np.float32),
    }


def test_collator_shifts_teacher_positions_under_left_padding():
    features = [
        _teacher_feature(6, [2, 4], [[7, 8, 9], [7, 8, -1]], [[-1.0, -2.0, -3.0], [-0.5, -1.0, float("nan")]]),
        _teacher_feature(4, [1], [[5, 6]], [[-0.1, -2.0]]),
    ]
    batch = adapters.AnswerOnlyDataCollator(_PadTokenizer("left"))(features)
    assert batch["teacher_positions"].dtype == torch.long
    assert batch["teacher_positions"].tolist() == [[2, 4], [3, -1]]
    assert batch["teacher_candidates"].dtype == torch.long
    assert batch["teacher_candidates"].tolist() == [[[7, 8, 9], [7, 8, -1]], [[5, 6, -1], [-1, -1, -1]]]
    assert batch["teacher_logprobs"].dtype == torch.float32
    assert batch["teacher_logprobs"].shape == (2, 2, 3)
    assert torch.isnan(batch["teacher_logprobs"][1, 0, 2])
    assert torch.isnan(batch["teacher_logprobs"][1, 1]).all()
    assert batch["teacher_logprobs"][1, 0, :2].tolist() == pytest.approx([-0.1, -2.0])

    right = adapters.AnswerOnlyDataCollator(_PadTokenizer("right"))(features)
    assert right["teacher_positions"].tolist() == [[2, 4], [1, -1]]


def test_collator_refuses_mixed_teacher_rows():
    features = [
        _teacher_feature(4, [1], [[5, 6]], [[-0.1, -2.0]]),
        {"input_ids": [1, 2], "labels": [-100, -100], "loss_weights": [0.0, 0.0]},
    ]
    with pytest.raises(ValueError, match="teacher"):
        adapters.AnswerOnlyDataCollator(_PadTokenizer("right"))(features)


def test_weighted_trainer_logs_distillation_terms(monkeypatch):
    class Base:
        def __init__(self):
            self.state = SimpleNamespace(global_step=0)
            self.args = SimpleNamespace(logging_steps=2)
            self.logged = []

        def log(self, logs):
            self.logged.append(logs)

    monkeypatch.setattr(adapters, "selective_checkpointing", lambda model, inputs: None)
    calls = iter([1.0, 3.0, 5.0, 7.0])

    def fake_loss(model, inputs, *, distillation=None):
        assert distillation == (0.5, 2.0)
        value = next(calls)
        terms = {"kl": torch.tensor(value), "ce": torch.tensor(10 * value)}
        return torch.tensor(value), None, terms

    monkeypatch.setattr(adapters, "weighted_answer_loss", fake_loss)
    trainer = adapters.weighted_sft_trainer_class(Base, distillation=(0.5, 2.0))()
    model = torch.nn.Linear(1, 1)
    for step in (1, 1, 2, 2):
        trainer.state.global_step = step
        trainer.compute_loss(model, {})
    # The two calls at step 1 fill the window. The first call at step 2 writes
    # the mean of that window once. The second call at step 2 writes nothing.
    assert trainer.logged == [{"kl": pytest.approx(2.0), "ce": pytest.approx(20.0)}]


def _logging_trainer(monkeypatch, values):
    class Base:
        def __init__(self):
            self.state = SimpleNamespace(global_step=0)
            self.args = SimpleNamespace(logging_steps=2)
            self.logged = []

        def log(self, logs):
            self.logged.append(logs)

    monkeypatch.setattr(adapters, "selective_checkpointing", lambda model, inputs: None)
    calls = iter(values)

    def fake_loss(model, inputs, *, distillation=None):
        value = next(calls)
        return torch.tensor(value), None, {"kl": torch.tensor(value), "ce": torch.tensor(10 * value)}

    monkeypatch.setattr(adapters, "weighted_answer_loss", fake_loss)
    return adapters.weighted_sft_trainer_class(Base, distillation=(0.5, 2.0))()


def test_distillation_log_keys_have_no_train_prefix(monkeypatch):
    # The W&B callback of HF adds the "train/" prefix to the keys itself.
    trainer = _logging_trainer(monkeypatch, [1.0, 3.0])
    model = torch.nn.Linear(1, 1)
    for step in (1, 2):
        trainer.state.global_step = step
        trainer.compute_loss(model, {})
    assert list(trainer.logged[0]) == ["kl", "ce"]


def test_distillation_log_skips_the_empty_window_at_a_log_step(monkeypatch):
    # Step 0 is a log step with an empty window. Its second micro-step must
    # not write a window of one micro-step.
    trainer = _logging_trainer(monkeypatch, [1.0, 3.0, 5.0, 7.0, 9.0])
    model = torch.nn.Linear(1, 1)
    for step in (0, 0, 1, 1, 2):
        trainer.state.global_step = step
        trainer.compute_loss(model, {})
    assert trainer.logged == [{"kl": pytest.approx(4.0), "ce": pytest.approx(40.0)}]


def test_distillation_evaluation_batch_without_teacher_uses_plain_loss(monkeypatch):
    monkeypatch.setattr(adapters, "selective_checkpointing", lambda model, inputs: None)
    inputs = {k: v for k, v in _distill_inputs().items() if not k.startswith("teacher_")}
    model = _LogitTable(_table())
    trainer_class = adapters.weighted_sft_trainer_class(object, distillation=(0.5, 2.0))
    trainer = trainer_class()
    model.eval()
    expected, _ = adapters.weighted_answer_loss(model, inputs)
    assert torch.equal(trainer.compute_loss(model, inputs), expected)
    model.train()
    with pytest.raises(ValueError, match="teacher log-probabilities"):
        trainer.compute_loss(model, inputs)


def test_distillation_loss_of_a_left_padded_batch_of_two_matches_a_manual_sum():
    """Two rows of different length, left-padded: the loss equals the per-row sum."""

    import numpy as np

    class _LeftPadTokenizer:
        padding_side = "left"

        def pad(self, features, padding, return_tensors):
            width = max(len(f["input_ids"]) for f in features)
            return {
                "input_ids": torch.tensor([
                    [0] * (width - len(f["input_ids"])) + list(f["input_ids"]) for f in features
                ]),
                "attention_mask": torch.tensor([
                    [0] * (width - len(f["input_ids"])) + [1] * len(f["input_ids"]) for f in features
                ]),
            }

    vocab, eos = 8, 7
    candidates = [1, 2, 3]

    def feature(length, answers):
        # `answers` maps a shifted position to its label. The EOS is the last token.
        labels = [-100] * length
        for position, label in answers.items():
            labels[position + 1] = label
        labels[length - 1] = eos
        count = len(answers) + 1
        weights = [0.0] * length
        for position in answers:
            weights[position + 1] = 1.0 / count
        weights[length - 1] = 1.0 / count
        positions = sorted(answers)
        return dict(
            input_ids=list(range(1, length + 1)), labels=labels, loss_weights=weights,
            teacher_positions=np.array(positions, np.int32),
            teacher_candidates=np.array([candidates] * len(positions), np.int32),
            teacher_logprobs=np.log(np.array([[0.7, 0.2, 0.1]] * len(positions), dtype=np.float32)),
        )

    torch.manual_seed(0)
    features = [feature(10, {2: 1, 5: 2, 7: 3}), feature(6, {1: 2, 3: 1})]
    lengths = (10, 6)
    tables = [torch.randn(length, vocab) for length in lengths]
    batch = adapters.AnswerOnlyDataCollator(_LeftPadTokenizer())(features)
    width = batch["input_ids"].shape[1]
    full = torch.zeros(2, width - 1, vocab)
    for row, (table, length) in enumerate(zip(tables, lengths)):
        offset = width - length
        full[row, offset:offset + length - 1] = table[:length - 1]

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(full)

        def forward(self, input_ids, logits_to_keep, use_cache, return_dict, **kwargs):
            return SimpleNamespace(logits=self.table[:, logits_to_keep])

    alpha, temperature = 0.5, 2.0
    loss, _, terms = adapters.weighted_answer_loss(_Model(), batch, distillation=(alpha, temperature))

    def manual(feat, table, length):
        total = torch.tensor(0.0)
        count = len(feat["teacher_positions"]) + 1
        for index, position in enumerate(feat["teacher_positions"]):
            label = feat["labels"][position + 1]
            ce = torch.nn.functional.cross_entropy(table[position][None], torch.tensor([label]))
            student = torch.log_softmax(table[position, candidates] / temperature, -1)
            teacher = torch.log_softmax(torch.tensor(feat["teacher_logprobs"][index]) / temperature, -1)
            kl = (teacher.exp() * (teacher - student)).sum()
            total = total + (alpha * temperature**2 * kl + (1 - alpha) * ce) / count
        eos_ce = torch.nn.functional.cross_entropy(table[length - 2][None], torch.tensor([eos]))
        return total + eos_ce / count

    expected = sum(manual(f, t, n) for f, t, n in zip(features, tables, lengths)) / 2
    assert torch.allclose(loss.detach(), expected, atol=1e-5)
