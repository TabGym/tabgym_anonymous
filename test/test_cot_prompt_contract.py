"""The CoT arm renders, trains, rolls out and is scored under one grammar.

The direct template ends the query row at ``\\nAnswer:`` and the completion is
the bare symbol. The CoT template ends it at ``\\nReasoning:`` and the completion
is a rationale followed by exactly one ``Answer: <symbol>`` line. Every consumer
of a rendered example -- SFT masking, GRPO rollout prompts, the reward grammar --
has to agree on which ending it is looking at, or a CoT parent scores zero
reward on every rollout and a direct parent is asked to reason after it has
already been prompted for the answer.
"""

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import (
    ANSWER_MARKER,
    REASONING_MARKER,
    RenderingConfig,
    render_training_example,
)
from tabgym.core.targets import TaskType
from tabgym.post_training.records import RenderedTrainingExample, grpo_prompt
from tabgym.post_training.rewards import extract_final_answer

DIRECT = "tabgym-row-causal-v3"
COT = "tabgym-row-causal-cot-v1"


def _table_and_episode():
    row_ids = tuple(f"r{i}" for i in range(4))
    features = pd.DataFrame({"age": [31, 47, 22, 55]}, index=list(row_ids))
    target = pd.Series(["no", "yes", "no", "yes"], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="churn",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:3],
        query_row_id=row_ids[3], feature_ids=("age",), episode_seed=1,
        query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=("no", "yes", "no"),
    )
    return table, episode


def _render(version, **kwargs):
    table, episode = _table_and_episode()
    return render_training_example(
        table, episode, RenderingConfig(template_version=version), **kwargs
    )


class _CharacterTokenizer:
    eos_token = "~"

    def __call__(self, text, **kwargs):
        text = text[: kwargs["max_length"]]
        return {
            "input_ids": [ord(char) for char in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_cot_template_differs_from_direct_only_in_the_query_ending():
    direct = _render(DIRECT)
    cot = _render(COT)
    assert REASONING_MARKER == "\nReasoning:"
    assert direct.prompt.endswith(ANSWER_MARKER)
    assert cot.prompt.endswith(REASONING_MARKER)
    assert cot.prompt[: -len(REASONING_MARKER)] == direct.prompt[: -len(ANSWER_MARKER)]
    # Support rows keep their answers in both templates.
    assert cot.prompt.count("\nAnswer: ") == 3
    assert direct.rendering_contract_id != cot.rendering_contract_id


def test_cot_example_carries_a_reasoning_completion_in_the_answer_grammar():
    cot = _render(COT, reasoning_completion=" Age 55 is like the yes rows.\nAnswer: B")
    assert cot.direct_completion == " B"
    assert extract_final_answer(cot.reasoning_completion) == "B"


def test_reasoning_completion_must_parse_to_the_gold_symbol():
    table, episode = _table_and_episode()
    with pytest.raises(ValueError, match="Answer: <symbol>"):
        render_training_example(
            table, episode, RenderingConfig(template_version=COT),
            reasoning_completion=" Age 55 is like the yes rows.\nB",
        )
    with pytest.raises(ValueError, match="Answer: <symbol>"):
        render_training_example(
            table, episode, RenderingConfig(template_version=COT),
            reasoning_completion=" Answer: B\nbecause of age.\nAnswer: B",
        )


def test_reasoning_sft_supervises_rationale_and_final_answer_line():
    cot = _render(COT, reasoning_completion=" old\nAnswer: B")
    record = cot.to_sft("reasoning")
    row = record.tokenized(_CharacterTokenizer(), max_length=10_000)
    supervised = "".join(
        chr(token) for token, label in zip(row["input_ids"], row["labels"])
        if label != -100
    )
    assert supervised == " A B A old\nAnswer: B~"


def test_supervision_target_must_match_the_prompt_ending():
    direct = _render(DIRECT)
    cot = _render(COT, reasoning_completion=" old\nAnswer: B")
    with pytest.raises(ValueError, match="ends at"):
        cot.to_sft("direct")
    with pytest.raises(ValueError, match="ends at"):
        RenderedTrainingExample(
            source_episode=direct.source_episode,
            rendering_contract_id=direct.rendering_contract_id,
            prompt=direct.prompt,
            direct_completion=direct.direct_completion,
            reasoning_completion=" old\nAnswer: B",
            realized_support_count=direct.realized_support_count,
        ).to_sft("reasoning")


def test_grpo_rollout_mode_must_match_the_prompt_ending():
    direct = _render(DIRECT)
    cot = _render(COT)
    assert grpo_prompt(direct.prompt, "direct").endswith(ANSWER_MARKER)
    assert grpo_prompt(cot.prompt, "reasoning").endswith(REASONING_MARKER)
    with pytest.raises(ValueError, match="ends at"):
        grpo_prompt(direct.prompt, "reasoning")
    with pytest.raises(ValueError, match="ends at"):
        grpo_prompt(cot.prompt, "direct")
    assert cot.to_grpo("reasoning").gold_answer == "B"
