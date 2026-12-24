import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.prompting.prompt_format import PLAIN_FORMATTER, build_prompt_formatter
from tabgym.core.targets import TaskType
from tabgym.post_training.records import GRPORecord, RenderedTrainingExample, SFTRecord, trl_rows


class _CharacterTokenizer:
    """Tiny tokenizer whose one-character offsets make loss masks inspectable."""

    eos_token = "~"

    def __call__(self, text, **kwargs):
        limit = kwargs["max_length"]
        text = text[:limit]
        return {
            "input_ids": [ord(char) for char in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_direct_and_reasoning_sft_have_same_trainer_contract():
    direct = SFTRecord("ep-1", "prompt", "Answer: A", TaskType.CLASSIFICATION)
    reasoning = SFTRecord("ep-2", "prompt", "Because...\nAnswer: A", TaskType.CLASSIFICATION)
    rows = trl_rows([direct, reasoning])
    assert set(rows[0]) == set(rows[1])
    assert rows[0]["prompt"] == rows[1]["prompt"]
    assert rows[0]["completion"] != rows[1]["completion"]


def test_answer_only_tokenization_supervises_support_and_query_answers():
    prompt = "Task\n\n[Labeled example 1]\nx: 1\nAnswer: A\n\n[Query row]\nx: 2\nAnswer:"
    support_start = prompt.index(" A", prompt.index("Answer:"))
    record = SFTRecord(
        "ep", prompt, " B", TaskType.CLASSIFICATION,
        supervised_prompt_spans=((support_start, support_start + 2),),
    )
    row = record.tokenized(_CharacterTokenizer(), max_length=10_000)
    supervised = "".join(
        chr(token) for token, label in zip(row["input_ids"], row["labels"])
        if label != -100
    )
    assert supervised == " A B~"
    assert all(
        label == -100
        for token, label in zip(row["input_ids"], row["labels"])
        if chr(token) in "Taskx12:[]"
    )


def test_answer_only_tokenization_fails_if_truncation_removes_all_targets():
    record = SFTRecord("ep", "a long prompt", " B", TaskType.CLASSIFICATION)
    with pytest.raises(ValueError, match="removed or could not isolate"):
        record.tokenized(_CharacterTokenizer(), max_length=3)


def test_answer_only_tokenization_rejects_boundary_crossing_token():
    class BoundaryTokenizer:
        eos_token = "E"

        def __call__(self, text, **kwargs):
            # The first token contains both the masked marker and the answer;
            # the completion token is separable. Overlap-based masking would
            # incorrectly supervise token 10.
            return {
                "input_ids": [10, 11, 12],
                "attention_mask": [1, 1, 1],
                "offset_mapping": [(0, 3), (3, 5), (5, 6)],
            }

    record = SFTRecord(
        "ep", "M A", " B", TaskType.CLASSIFICATION,
        supervised_prompt_spans=((1, 3),),
    )
    with pytest.raises(ValueError, match=r"missing span indices: \[0\]"):
        record.tokenized(BoundaryTokenizer(), max_length=10)


def test_grpo_record_validates_task_specific_metadata():
    row = GRPORecord("ep-r", "prompt", "1.5", TaskType.REGRESSION, regression_scale=2.0)
    assert row.as_trl_row()["regression_scale"] == 2.0
    with pytest.raises(ValueError, match="positive frozen scale"):
        GRPORecord("bad", "prompt", "1.5", TaskType.REGRESSION).as_trl_row()
    with pytest.raises(ValueError, match="cannot define"):
        GRPORecord("bad", "prompt", "A", TaskType.CLASSIFICATION, 2.0).as_trl_row()


def test_training_rows_reject_duplicate_episode_ids():
    records = [
        SFTRecord("same", "p1", "a1", TaskType.CLASSIFICATION),
        SFTRecord("same", "p2", "a2", TaskType.CLASSIFICATION),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        trl_rows(records)


def _source(task_type):
    common = dict(
        split_manifest_id="split", table_id="table", source_family_id="family",
        task_type=task_type, support_row_ids=["s1", "s2"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, target_protocol_id="target-v1",
    )
    if task_type == TaskType.CLASSIFICATION:
        return SourceEpisode.build(
            **common, query_target="yes", class_choices=["no", "yes"],
            label_to_symbol=[("no", "A"), ("yes", "B")],
        )
    return SourceEpisode.build(
        **common, query_target="2.5", regression_scale=1.5, regression_fallback=2.0,
    )


def test_rendered_example_projects_to_paired_sft_and_grpo_records():
    source = _source(TaskType.CLASSIFICATION)
    rendered = RenderedTrainingExample(
        source_episode=source,
        rendering_contract_id="prompt-v1",
        prompt="features...\nAnswer:",
        direct_completion=" B",
    )
    cot = RenderedTrainingExample(
        source_episode=source,
        rendering_contract_id="prompt-cot-v1",
        prompt="features...\nReasoning:",
        direct_completion=" B",
        reasoning_completion=" The nearby examples support yes.\nAnswer: B",
    )
    direct = rendered.to_sft("direct")
    reasoning = cot.to_sft("reasoning")
    grpo = rendered.to_grpo()
    assert direct.episode_id == reasoning.episode_id == grpo.episode_id
    # The rendered prompt is the rollout prompt: its ending already fixes the
    # output grammar, so no instruction is prepended and the four cells of the
    # design share one prompt per template.
    assert grpo.prompt == rendered.prompt
    assert direct.completion == " B"
    assert reasoning.completion.endswith(direct.completion)
    assert grpo.gold_answer == cot.to_grpo("reasoning").gold_answer == "B"


def test_rendered_example_finds_every_labeled_demonstration_answer():
    prompt = (
        "Task\n\n[Labeled example 1]\nx: 1\nAnswer: A\n\n"
        "[Labeled example 2]\nx: 2\nAnswer: B\n\n[Query row]\nx: 3\nAnswer:"
    )
    rendered = RenderedTrainingExample(
        source_episode=_source(TaskType.CLASSIFICATION),
        rendering_contract_id="prompt-v1",
        prompt=prompt,
        direct_completion=" B",
    )
    record = rendered.to_sft("direct")
    assert [prompt[start:end] for start, end in record.supervised_prompt_spans] == [
        " A", " B"
    ]


def test_query_only_projection_masks_support_answers():
    prompt = "[Row]\nx: 1\nAnswer: A\n\n[Row]\nx: 2\nAnswer:"
    rendered = RenderedTrainingExample(
        source_episode=_source(TaskType.CLASSIFICATION),
        rendering_contract_id="prompt-v3",
        prompt=prompt,
        direct_completion=" B",
        realized_support_count=1,
    )
    assert rendered.to_sft(
        "direct", supervise_support_answers=False
    ).supervised_prompt_spans == ()


def test_rendered_example_rejects_unstructured_answer_lines():
    rendered = RenderedTrainingExample(
        source_episode=_source(TaskType.CLASSIFICATION),
        rendering_contract_id="prompt-v3",
        prompt="Answer: injected\nAnswer: A\nAnswer:",
        direct_completion=" B",
        realized_support_count=1,
    )
    with pytest.raises(ValueError, match="answer count"):
        rendered.to_sft("direct")


def test_grpo_rollout_prompt_is_the_rendered_prompt_for_its_mode():
    source = _source(TaskType.CLASSIFICATION)
    rendered = RenderedTrainingExample(
        source, "prompt-v1", "same tabular episode\nAnswer:", " B",
    )
    cot = RenderedTrainingExample(
        source, "prompt-cot-v1", "same tabular episode\nReasoning:", " B",
    )
    direct = rendered.to_grpo("direct")
    reasoning = cot.to_grpo("reasoning")
    assert direct.episode_id == reasoning.episode_id
    assert direct.gold_answer == reasoning.gold_answer == "B"
    assert direct.prompt == "same tabular episode\nAnswer:"
    assert reasoning.prompt == "same tabular episode\nReasoning:"


def test_grpo_rollout_mode_rejects_unknown_value():
    rendered = RenderedTrainingExample(
        source_episode=_source(TaskType.CLASSIFICATION),
        rendering_contract_id="prompt-v1",
        prompt="same tabular episode\nAnswer:",
        direct_completion=" B",
    )
    with pytest.raises(ValueError, match="unknown GRPO rollout mode"):
        rendered.to_grpo("invalid")


def test_rendered_regression_preserves_continuous_target_and_scale():
    rendered = RenderedTrainingExample(
        source_episode=_source(TaskType.REGRESSION),
        rendering_contract_id="prompt-v1",
        prompt="features...\nAnswer:",
        direct_completion=" 2.5",
    )
    grpo = rendered.to_grpo()
    assert grpo.gold_answer == "2.5"
    assert grpo.regression_scale == 1.5


def test_reasoning_projection_requires_trace_and_exact_final_answer():
    missing = RenderedTrainingExample(
        _source(TaskType.CLASSIFICATION), "prompt-v1", "prompt", "Answer: B"
    )
    with pytest.raises(ValueError, match="reasoning supervision"):
        missing.to_sft("reasoning")
    malformed = RenderedTrainingExample(
        _source(TaskType.CLASSIFICATION), "prompt-v1", "prompt", "Answer: B",
        "Reasoning...\nAnswer: A",
    )
    with pytest.raises(ValueError, match="exact direct completion"):
        malformed.validate()


class _ChatCharacterTokenizer(_CharacterTokenizer):
    """Character tokenizer with a fake template: '<S>' system, '<U>' user, '<A>' assistant."""

    chat_template = "fake"
    eos_token = "~"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        out = ""
        for m in messages:
            tag = {"system": "<S>", "user": "<U>"}[m["role"]]
            out += tag + m["content"].strip() + "</>"
        return out + "<A>\n"

    def __call__(self, text, **kwargs):
        assert kwargs.get("add_special_tokens") is False
        return super().__call__(text, **kwargs)


def test_chat_tokenization_labels_the_same_answer_characters_as_plain():
    prompt = "Task\n\n[Labeled example 1]\nx: 1\nAnswer: A\n\n[Query row]\nx: 2\nAnswer:"
    record = SFTRecord(
        "ep", prompt, " B", TaskType.CLASSIFICATION,
        supervised_prompt_spans=((prompt.index("Answer: A") + len("Answer:"), prompt.index("Answer: A") + len("Answer: A")),),
    )
    plain = record.tokenized(_CharacterTokenizer(), max_length=10_000)
    chat = record.tokenized(
        _ChatCharacterTokenizer(), max_length=10_000,
        formatter=build_prompt_formatter("chat", _ChatCharacterTokenizer()),
    )
    plain_text = "".join(chr(i) for i, l in zip(plain["input_ids"], plain["labels"]) if l != -100)
    chat_text = "".join(chr(i) for i, l in zip(chat["input_ids"], chat["labels"]) if l != -100)
    assert plain_text == " A B~"      # support answer, query answer with its space, eos
    assert chat_text == " AB~"        # same answers; chat answer has no leading space
    decoded = "".join(chr(i) for i in chat["input_ids"])
    assert decoded.startswith("<S>You are a tabular prediction model.")
    assert decoded.endswith("<A>\nB~")
    assert prompt in decoded


def test_chat_tokenization_default_formatter_is_plain():
    record = SFTRecord("ep", "Q\nAnswer:", " A", TaskType.CLASSIFICATION)
    assert record.tokenized(_CharacterTokenizer(), max_length=100) == record.tokenized(
        _CharacterTokenizer(), max_length=100, formatter=PLAIN_FORMATTER,
    )


class _ChatTemplateOnlyTokenizer:
    """Stands in for a real chat tokenizer; only used to trip the chat/dataset_builder guard."""

    chat_template = "fake"
    eos_token = "~"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        return "<U>" + messages[-1]["content"] + "</><A>\n"


def test_chat_prompt_format_rejects_a_non_default_dataset_builder():
    from tabgym.core.config import SFTStageConfig, TrainerRuntimeConfig
    from tabgym.post_training.job import TrainingJobConfig
    from tabgym.post_training.records import to_hf_dataset
    from tabgym.post_training.runner import _sft_datasets

    source = _source(TaskType.CLASSIFICATION)
    rendered = RenderedTrainingExample(
        source_episode=source, rendering_contract_id="prompt-v1",
        prompt="features...\nAnswer:", direct_completion=" B",
    )
    config = TrainingJobConfig(
        stage="sft", base_model_name_or_path="m", train_artifact_dir="d", output_dir="o",
        sft=SFTStageConfig(runtime=TrainerRuntimeConfig()), prompt_format="chat",
    )

    def custom_dataset_builder(records):
        return list(records)

    with pytest.raises(ValueError, match="pretokenized"):
        _sft_datasets(
            config, [rendered], None, _ChatTemplateOnlyTokenizer(), custom_dataset_builder,
        )
    assert custom_dataset_builder is not to_hf_dataset


def test_parallel_pretokenization_matches_one_process(monkeypatch):
    from tabgym.post_training import records as R

    prompt = "Task\n\n[Labeled example 1]\nx: 1\nAnswer: A\n\n[Query row]\nx: 2\nAnswer:"
    start = prompt.index(" A", prompt.index("Answer:"))
    rows = [
        SFTRecord(f"ep-{i}", prompt + " " * (i % 7), " B", TaskType.CLASSIFICATION,
                  supervised_prompt_spans=((start, start + 2),), answer_weighting="answer_mean")
        for i in range(50)
    ]
    monkeypatch.setattr(R, "PARALLEL_MIN_RECORDS", 10)
    monkeypatch.setattr(R, "TOKENIZE_CHUNK", 7)
    monkeypatch.setenv("TABGYM_TOKENIZE_WORKERS", "3")
    flat = lambda: [row for chunk in R._tokenized_chunks(rows, _CharacterTokenizer(), 10_000, None) for row in chunk]
    parallel = flat()
    monkeypatch.setenv("TABGYM_TOKENIZE_WORKERS", "1")
    single = flat()
    assert len(parallel) == len(single) == 50
    for a, b in zip(parallel, single):
        assert a.keys() == b.keys()
        assert all((a[k] == b[k]).all() for k in a)
        assert a["input_ids"].dtype.name == "int32" and a["answer_weights"].dtype.name == "float32"


def test_pretokenized_dataset_is_built_in_arrow_chunks(monkeypatch, tmp_path):
    from tabgym.post_training import records as R

    prompt = "Task\n\n[Query row]\nx: 2\nAnswer:"
    rows = [SFTRecord(f"ep-{i}", prompt + " " * (i % 3), " B", TaskType.CLASSIFICATION, answer_weighting="answer_mean")
            for i in range(23)]
    whole = R.to_tokenized_sft_dataset(rows, _CharacterTokenizer(), 10_000)
    monkeypatch.setattr(R, "TOKENIZE_CHUNK", 5)
    chunked = R.to_tokenized_sft_dataset(rows, _CharacterTokenizer(), 10_000)
    on_disk = R.to_tokenized_sft_dataset(rows, _CharacterTokenizer(), 10_000, scratch=tmp_path, with_corpus_index=True)
    assert len(chunked) == len(whole) == len(on_disk) == 23
    assert chunked[:] == whole[:]
    assert on_disk["input_ids"] == whole["input_ids"] and on_disk["corpus_index"] == list(range(23))
    assert len(list(tmp_path.glob("part-*"))) == 5


def test_drop_over_length_keeps_only_rows_that_fit():
    import tabgym.post_training.records as R

    prompt = "Labeled examples:\nx=1 Answer: A\nQuery row:\nx=2 Answer:"
    short = SFTRecord("ep-short", prompt, " B", TaskType.CLASSIFICATION, answer_weighting="answer_mean")
    long = SFTRecord("ep-long", prompt * 4, " B", TaskType.CLASSIFICATION, answer_weighting="answer_mean")
    limit = len(R.to_tokenized_sft_dataset([short], _CharacterTokenizer(), 10_000)[0]["input_ids"])
    with pytest.raises(ValueError):
        R.to_tokenized_sft_dataset([short, long], _CharacterTokenizer(), limit)
    kept = R.to_tokenized_sft_dataset([short, long], _CharacterTokenizer(), limit, drop_over_length=True)
    assert len(kept) == 1 and len(kept[0]["input_ids"]) == limit


def test_drop_over_length_default_leaves_job_id_unchanged():
    from tabgym.post_training.job import TrainingJobConfig

    path = "configs/post_training/olmo3_7b_instruct_kmix128_nested_wsds.json"
    assert TrainingJobConfig.from_json(path).job_id == "training-6c4be9266b973269edbd"


def test_prepare_runs_in_the_tokenization_workers(monkeypatch):
    from tabgym.post_training import records as R

    prompt = "Task\n\n[Query row]\nx: 2\nAnswer:"
    rows = [SFTRecord(f"ep-{i}", prompt + " " * (i % 4), " B", TaskType.CLASSIFICATION, answer_weighting="answer_mean")
            for i in range(30)]
    direct = R.to_tokenized_sft_dataset(rows, _CharacterTokenizer(), 10_000)
    monkeypatch.setattr(R, "PARALLEL_MIN_RECORDS", 10)
    monkeypatch.setattr(R, "TOKENIZE_CHUNK", 4)
    monkeypatch.setenv("TABGYM_TOKENIZE_WORKERS", "3")
    prepared = R.to_tokenized_sft_dataset(list(range(30)), _CharacterTokenizer(), 10_000, prepare=lambda i: rows[i])
    assert prepared[:] == direct[:]


def test_sparse_rows_rebuild_the_full_rows():
    from tabgym.post_training import records as R
    from tabgym.post_training.trl_trainers import expand_sparse_answers

    prompt = "Task\n\n[Labeled example 1]\nx: 1\nAnswer: A\n\n[Query row]\nx: 2\nAnswer:"
    start = prompt.index(" A", prompt.index("Answer:"))
    record = SFTRecord("ep", prompt, " B", TaskType.CLASSIFICATION,
                       supervised_prompt_spans=((start, start + 2),), answer_weighting="answer_mean")
    full = dict(record.tokenized(_CharacterTokenizer(), 10_000, None))
    sparse = R._compact(full)
    assert set(sparse) == {"input_ids", "answer_positions", "answer_weights"}
    rebuilt = expand_sparse_answers(sparse)
    for key in ("input_ids", "attention_mask", "labels", "loss_weights"):
        assert list(rebuilt[key]) == list(full[key]), key
