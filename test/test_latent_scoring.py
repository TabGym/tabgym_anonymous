import re
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import tabgym.benchmark.job as job
from tabgym.data.source_episodes import SourceEpisode
from tabgym.benchmark.task_metrics import (
    is_latent_prompt, latent_steps_of, predict_rendered_examples,
    predict_rendered_examples_batched,
)
from tabgym.core.targets import TaskType
from tabgym.post_training.latent_model import LatentWrapper, latent_answer_marker_ids
from tabgym.post_training.records import RenderedTrainingExample

LATENT_PROMPT = "[Labeled example 1]\nx=1\n[Query row]\nx=2\nReasoning:"
COT_PROMPT = "[Row] x=1 Answer: A\n[Row] x=2\nReasoning:"
PLAIN_PROMPT = "[Row] x=1 Answer: A\n[Row] x=2\nAnswer:"


class _Tokenizer:
    eos_token = "~"
    pad_token_id = 0
    padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        if re.fullmatch(r" ?[A-Z]", text):
            return [ord(text[-1])]
        return [ord(c) for c in text]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **kw):
        ids = [[ord(c) for c in text] for text in texts]
        width = max(map(len, ids))
        rows, masks = [], []
        for row in ids:
            gap = width - len(row)
            rows.append([0] * gap + row)
            masks.append([0] * gap + [1] * len(row))
        return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(masks)}


def _example(prompt):
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="cls", source_family_id="cls",
        task_type=TaskType.CLASSIFICATION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target="yes",
        target_protocol_id="class-v1", class_choices=["no", "yes"],
        label_to_symbol=[("no", "A"), ("yes", "B")], support_targets=["no"],
    )
    return RenderedTrainingExample(source, "render-v1", prompt, "Answer: B")


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    model.config._attn_implementation = "eager"
    return model.float().eval()


@pytest.fixture
def tiny_wrapper(tiny_model):
    return LatentWrapper(
        tiny_model, latent_steps=3,
        answer_marker_ids=latent_answer_marker_ids(_Tokenizer()),
    )


def test_is_latent_prompt_separates_templates():
    assert is_latent_prompt(_example(LATENT_PROMPT))
    assert not is_latent_prompt(_example(COT_PROMPT))
    assert not is_latent_prompt(_example(PLAIN_PROMPT))


def test_marker_ids_start_with_space():
    assert latent_answer_marker_ids(_Tokenizer())[0] == ord(" ")
    assert latent_steps_of(object()) is None


def test_latent_prompt_routes_to_single_token_scoring(tiny_wrapper):
    examples = [_example(LATENT_PROMPT), _example(LATENT_PROMPT + "")]
    rows = predict_rendered_examples_batched(tiny_wrapper, _Tokenizer(), examples, batch_size=2)
    assert all("probabilities" in row and row["inference_forward_passes"] == 5 for row in rows)
    single = predict_rendered_examples(tiny_wrapper, _Tokenizer(), examples[:1])
    assert single[0]["inference_forward_passes"] == 5
    assert single[0]["probabilities"] == pytest.approx(rows[0]["probabilities"], abs=1e-4)


def test_latent_prompt_on_plain_model_refused(tiny_model):
    with pytest.raises(ValueError, match="disagree"):
        predict_rendered_examples(tiny_model, _Tokenizer(), [_example(LATENT_PROMPT)])
    with pytest.raises(ValueError, match="disagree"):
        predict_rendered_examples_batched(
            tiny_model, _Tokenizer(), [_example(LATENT_PROMPT)] * 2, batch_size=2,
        )


@pytest.mark.parametrize("prompt", [PLAIN_PROMPT, COT_PROMPT])
def test_plain_prompt_on_latent_model_refused(tiny_wrapper, prompt):
    with pytest.raises(ValueError, match="disagree"):
        predict_rendered_examples(tiny_wrapper, _Tokenizer(), [_example(prompt)])
    with pytest.raises(ValueError, match="disagree"):
        predict_rendered_examples_batched(
            tiny_wrapper, _Tokenizer(), [_example(prompt)] * 2, batch_size=2,
        )


def test_load_exported_adapter_wraps(monkeypatch, tmp_path, tiny_model):
    import peft

    monkeypatch.setattr(job, "load_tokenizer_from", lambda path: _Tokenizer())
    monkeypatch.setattr(job, "load_base_model", lambda *args, **kwargs: tiny_model)
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda base, path: base)
    runtime = SimpleNamespace(bf16=False)
    training = SimpleNamespace(
        sft=SimpleNamespace(runtime=runtime), grpo=None,
        base_model_name_or_path="m", model_revision="r",
    )
    model, _ = job.load_exported_adapter(training, tmp_path, latent_steps=3)
    assert isinstance(model, LatentWrapper) and model.latent_steps == 3
    plain, _ = job.load_exported_adapter(training, tmp_path)
    assert plain is tiny_model


def test_zero_step_wrapper_scores_latent_prompt_like_bare_model(tiny_model):
    tokenizer = _Tokenizer()
    wrapper = LatentWrapper(
        tiny_model, latent_steps=0, answer_marker_ids=latent_answer_marker_ids(tokenizer),
    )
    row = predict_rendered_examples(wrapper, tokenizer, [_example(LATENT_PROMPT)])[0]
    assert row["inference_forward_passes"] == 2
    bare = predict_rendered_examples_batched(
        tiny_model, tokenizer, [_example(LATENT_PROMPT + " Answer:")] * 2, batch_size=2,
    )[0]
    assert row["probabilities"] == pytest.approx(bare["probabilities"], abs=1e-4)


def test_batch_loop_difference_is_small(tiny_wrapper):
    from tabgym.post_training.latent_model import batch_loop_difference

    examples = [_example(LATENT_PROMPT), _example("[Query row]\nx=22 y=3\nReasoning:")]
    tiny_wrapper.eval()
    difference = batch_loop_difference(tiny_wrapper, _Tokenizer(), examples, torch.device("cpu"))
    assert 0.0 <= difference < 1e-4


def test_latent_scorer_keeps_other_value_errors(monkeypatch, tiny_wrapper):
    import tabgym.benchmark.task_metrics as task_metrics

    def broken(*args, **kwargs):
        raise ValueError("Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)")

    monkeypatch.setattr(task_metrics, "score_single_token_values_batch", broken)
    with pytest.raises(ValueError, match="cpu tensor"):
        task_metrics._score_latent(
            tiny_wrapper, _Tokenizer(), [_example(LATENT_PROMPT)], torch.device("cpu"), None,
        )


@pytest.mark.parametrize("flags, mode", [(["--bare"], "mode=bare"), (["--latent-steps", "2"], "mode=latent_steps=2")])
def test_check_cli_scores_bare_and_latent(monkeypatch, capsys, tiny_model, flags, mode):
    import tabgym.post_training.materialize as materialize
    from tabgym.post_training import latent_model

    seen = {}

    def loader(training, adapter, latent_steps=0):
        seen["steps"] = latent_steps
        model = tiny_model if latent_steps == 0 else LatentWrapper(
            tiny_model, latent_steps=latent_steps,
            answer_marker_ids=latent_answer_marker_ids(_Tokenizer()),
        )
        return model, _Tokenizer()

    monkeypatch.setattr(job, "load_exported_adapter", loader)
    examples = [_example(LATENT_PROMPT), _example("[Query row]\nx=22 y=3\nReasoning:")]
    monkeypatch.setattr(materialize, "iter_rendered_examples", lambda path: iter(examples))
    latent_model._check_main(["check", "--adapter", "a", "--examples", "e", *flags])
    out = capsys.readouterr().out
    assert mode in out and "examples=2" in out
    assert seen["steps"] == (0 if flags == ["--bare"] else 2)
    difference = float(out.split("max_abs_prob_diff=")[1])
    assert difference < 1e-4


def test_evaluation_refuses_checkpoint_step_on_latent_run(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from tabgym.benchmark import job

    monkeypatch.setattr(job, "_load_completed_training", lambda config: (
        SimpleNamespace(output_dir=str(tmp_path)), {"status": "complete", "latent_steps": 3}))
    config = SimpleNamespace(validate=lambda: None, checkpoint_step=400)
    with pytest.raises(ValueError, match="latent run"):
        job.run_evaluation_job(config)
