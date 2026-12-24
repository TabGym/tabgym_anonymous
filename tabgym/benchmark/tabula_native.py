"""Native TabuLa-8B serialization of the same visible evaluation rows.

Serialization follows rtfm BasicSerializerV2 and infer_on_example: choices on
both sides, The <feature> is <value>., and endinput/endcompletion delimiters.
Feature precision, cell limits, missing values, and row order come from the
frozen parent corpus. Oversized episodes are excluded and recorded, never
truncated; comparisons must restrict other models to these same episode IDs.
"""

from dataclasses import replace
import json
import re

from tabgym.core.ids import stable_id
from tabgym.prompting.prompt_format import PromptFormatter

TABULA_REVISION = "7fab8a2b4ccc856536c9d6b4d87524501145f579"


class TabulaFormatter(PromptFormatter):
    def continuation(self, answer):
        # rtfm writes the label immediately after endinput, without a space.
        return str(answer)


def serialize_row(cells, target, choices):
    choice_text = "||" + "||".join(choices) + "||"
    values = []
    for key, value in cells:
        if isinstance(value, str):
            value = value.strip()
            if value.endswith("."):
                value = value[:-1]
        values.append(f"The {key} is {value}.")
    return " ".join((f"Predict the {target}", choice_text,
                     " ".join(values), f"What is the value of {target}?", choice_text))


def visible_rows(example):
    """Read the target name and the visible rows back from a natural-v2 prompt.

    Each row is a list of (feature, value) pairs and the rendered answer string
    that follows it. The query row is last and its answer is None. A missing
    value stays as its ``<MISSING>`` marker.
    """
    source = example.source_episode
    target_match = re.search(r'^Task: predict ("(?:[^"\\]|\\.)*") for the query row\.$', example.prompt, re.M)
    if target_match is None:
        raise ValueError("native serialization requires a natural-v2 parent")
    target = json.loads(target_match.group(1))
    parts = re.split(r'(?m)^\[(?:Labeled example \d+|Query row)\]\n', example.prompt)
    blocks = parts[1:]
    if len(blocks) != example.realized_support_count + 1:
        raise ValueError("row blocks and realized support count disagree")
    decoder = json.JSONDecoder()
    rows = []
    for index, block in enumerate(blocks):
        cells = []
        for line in block.split("\n"):
            if not line.startswith("- "):
                continue
            key, end = decoder.raw_decode(line[2:])
            rest = line[2 + end:]
            if not rest.startswith(": "):
                raise ValueError("invalid frozen feature serialization")
            value = rest[2:]
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                if not (value.startswith("<") and value.endswith(">")):
                    raise
            cells.append((key, value))
        if len(cells) != len(source.feature_ids):
            raise ValueError("native serialization changed the feature count")
        answer = None
        if index < len(blocks) - 1:
            match = re.search(r'(?m)^Answer: ([^\r\n]+)$', block)
            if match is None:
                raise ValueError("missing visible support answer")
            answer = match.group(1)
        rows.append((cells, answer))
    return target, rows


def native_example(example):
    source = example.source_episode
    if source.task_type.value != "classification":
        raise ValueError("native comparison is classification-only")
    target, rows = visible_rows(example)
    texts = []
    inverse = {answer: label for label, answer in example.answer_by_label.items()}
    for cells, answer in rows:
        text = serialize_row(cells, target, source.class_choices) + "<|endinput|>"
        if answer is not None:
            text += inverse[answer] + "<|endcompletion|>"
        texts.append(text)
    contract = stable_id("tabula-native-rendering", {
        "parent": example.rendering_contract_id, "version": 1,
        "serializer": "rtfm.BasicSerializerV2", "choices_position": "both",
    })
    result = replace(example, prompt="".join(texts), direct_completion=source.query_target,
                     label_to_answer=tuple((label, label) for label in source.class_choices),
                     rendering_contract_id=contract, reasoning_completion=None, prompt_token_count=None)
    result.validate()
    return result
