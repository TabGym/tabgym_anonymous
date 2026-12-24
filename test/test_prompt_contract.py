"""Pin the emitted prompt so a template change cannot go unversioned.

contract_id hashes RenderingConfig, not the code that renders. So when the
template changed and template_version did not, two materially different prompt
formats recorded the same identity:

    before:  ... Return exactly one final line of the form `Answer: <answer>`.
             completion "Answer: A"
    after:   ... \nAnswer:
             completion " A"

Nothing detected it. TabArena corpora built before the change were scored by
continuing them with " A" -- the wrong tokens -- so the untrained model placed
0.17% of its probability on the answer options and every resulting number was an
artifact of the mismatch rather than a measurement of the model.

If a change here makes these tests fail, that is the point: bump
RenderingConfig.template_version, then update the expectations deliberately.
"""

import pandas as pd

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import (
    ANSWER_MARKER,
    RenderingConfig,
    render_training_example,
)
from tabgym.core.targets import TaskType

EXPECTED_TEMPLATE_VERSION = "tabgym-row-causal-v3"


def _example():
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
    return render_training_example(
        table, episode, RenderingConfig(template_version=EXPECTED_TEMPLATE_VERSION)
    )


def test_template_version_matches_what_these_expectations_describe():
    assert _example().rendering_contract_id == RenderingConfig(
        template_version=EXPECTED_TEMPLATE_VERSION
    ).contract_id


def test_prompt_ends_at_the_answer_marker():
    # The scored continuation begins exactly here. A prompt ending anywhere else
    # means the scorer is fed tokens the model was never asked to produce.
    assert _example().prompt.endswith(ANSWER_MARKER)
    assert ANSWER_MARKER == "\nAnswer:"


def test_prompt_does_not_end_with_a_format_instruction():
    # The exact shape of the superseded template, which must not come back
    # without a version bump.
    prompt = _example().prompt
    assert not prompt.rstrip().endswith("`Answer: <answer>`.")
    assert "Return exactly one final line" not in prompt


def test_completion_is_a_leading_space_then_one_symbol():
    example = _example()
    assert example.direct_completion == " B"
    # Nothing before the answer: a shared prefix would dominate an answer-only
    # loss and make eval_loss insensitive to the prediction.
    assert not example.direct_completion.lstrip().startswith("Answer")


def test_prompt_and_completion_join_without_a_seam():
    example = _example()
    joined = example.prompt + example.direct_completion
    assert joined.endswith("\nAnswer: B")


def test_support_and_query_rows_have_identical_serialization():
    prompt = _example().prompt
    rows = prompt.split("[Row]\n")[1:]
    assert len(rows) == 4
    normalized = [row.split("\nAnswer:", 1)[0] for row in rows]
    assert all(row.startswith('- "age": ') for row in normalized)
    assert "[Labeled example" not in prompt
    assert "[Query row]" not in prompt


def test_contract_id_changes_when_the_marker_changes(monkeypatch):
    import tabgym.prompting.render as render

    before = RenderingConfig().contract_id
    monkeypatch.setattr(render, "ANSWER_MARKER", "\nFinal answer:")
    after = RenderingConfig().contract_id
    assert before != after, (
        "the marker defines where the prompt stops and the scored completion "
        "starts, so it must participate in the contract identity"
    )


def test_the_template_version_is_part_of_the_contract_identity():
    """Two prompt formats must never share an ID.

    This used to be checked by minting an ID for an arbitrary version and
    asserting it differed. An unsupported version can no longer mint one at all,
    which is the stronger guarantee: nothing in the renderer branches on the
    string, so an unrecognized version would have produced current-format
    prompts under a name that did not describe them.
    """

    from dataclasses import asdict

    import pytest

    assert "template_version" in asdict(RenderingConfig()), (
        "the version must be a hashed field, or it cannot separate two formats"
    )
    with pytest.raises(ValueError, match="unsupported template_version"):
        _ = RenderingConfig(template_version="something-else").contract_id


# --- structural arm -------------------------------------------------------
#
# The structural arm strips feature names to measure how much the model leans on
# them. It must strip exactly that and nothing else: if class labels or cell
# values moved too, the two arms would no longer be scored the same way and the
# gap would not be attributable to names.


def _structural_example(**overrides):
    row_ids = tuple(f"r{i}" for i in range(4))
    features = pd.DataFrame(
        {"age": [31, 47, 22, 55], "city": ["rome", "oslo", "rome", "oslo"]},
        index=list(row_ids),
    )
    target = pd.Series(["no", "yes", "no", "yes"], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="churn",
        task_description="Predict customer churn from the account record.",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:3],
        query_row_id=row_ids[3], feature_ids=("age", "city"), episode_seed=1,
        query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=("no", "yes", "no"),
    )
    return render_training_example(table, episode, RenderingConfig(**overrides))


def test_structural_arm_removes_feature_names():
    prompt = _structural_example(anonymize_axes="names").prompt
    assert '"age"' not in prompt and '"city"' not in prompt
    assert '"a":' in prompt and '"b":' in prompt


def test_structural_arm_keeps_values_and_class_labels_readable():
    # This is what makes the arms comparable: the answer tokens are identical, so
    # forced-choice scoring is unchanged and only the feature names differ.
    prompt = _structural_example(anonymize_axes="names").prompt
    assert '"rome"' in prompt and '"oslo"' in prompt
    assert '- A = "no"' in prompt and '- B = "yes"' in prompt


def test_structural_arm_keeps_the_task_description_by_default():
    # BeyondArena's description is a hardcoded constant across all 499 tasks, so
    # dropping it would shorten every prompt identically and confound the gap
    # with a length change rather than removing information.
    prompt = _structural_example(anonymize_axes="names").prompt
    assert "Predict customer churn from the account record." in prompt


def test_dropping_the_description_is_available_but_off_by_default():
    assert RenderingConfig().drop_task_description is False
    prompt = _structural_example(
        anonymize_axes="names", drop_task_description=True
    ).prompt
    assert "Predict customer churn" not in prompt


def test_target_axis_renames_the_target_slot():
    prompt = _structural_example(anonymize_axes="names,target").prompt
    assert 'predict "Y"' in prompt and '"churn"' not in prompt


def test_both_arms_share_structure_and_completion():
    semantic = _structural_example()
    structural = _structural_example(anonymize_axes="names")
    assert semantic.direct_completion == structural.direct_completion
    assert len(semantic.prompt.splitlines()) == len(structural.prompt.splitlines())
    assert structural.prompt.endswith(ANSWER_MARKER)


# --- answer encoding axis -------------------------------------------------------
#
# The "name" encoding drops the A/B/C indirection and lets the model answer with
# the class value itself. It is a rendering decision, so the same SourceEpisode
# renders under both encodings and the comparison is episode-paired.


def _name_encoded(**overrides):
    return _structural_example(answer_encoding="name", **overrides)


def test_answer_encoding_defaults_to_symbols_and_keeps_the_contract_id():
    assert RenderingConfig().answer_encoding == "symbol"
    # The default is dropped from the hashed payload so every corpus rendered
    # before the field existed keeps its contract ID.
    payload_before = {"template_version": "tabgym-row-causal-v3"}
    assert RenderingConfig(**payload_before).contract_id == RenderingConfig(
        **payload_before, answer_encoding="symbol"
    ).contract_id


def test_name_encoding_has_its_own_contract_id():
    assert RenderingConfig(answer_encoding="name").contract_id != RenderingConfig().contract_id


def test_unknown_answer_encoding_is_refused():
    import pytest
    with pytest.raises(ValueError, match="answer_encoding"):
        RenderingConfig(answer_encoding="letters").validate()


def test_name_encoding_lists_class_names_as_the_allowed_answers():
    prompt = _name_encoded().prompt
    assert "Allowed answers:\n- no\n- yes" in prompt
    assert "Allowed answer symbols" not in prompt
    assert "- A =" not in prompt and "- B =" not in prompt


def test_name_encoding_orders_options_by_the_episode_symbol_permutation():
    # The letter arm randomizes which option comes first via the per-episode
    # symbol permutation. Names have no symbols, so the option order carries
    # that randomization instead of always following class_choices.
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
        class_choices=("no", "yes"), label_to_symbol=(("no", "B"), ("yes", "A")),
        support_targets=("no", "yes", "no"),
    )
    prompt = render_training_example(
        table, episode, RenderingConfig(answer_encoding="name")
    ).prompt
    assert "Allowed answers:\n- yes\n- no" in prompt


def test_name_encoding_answers_demonstrations_and_gold_with_class_names():
    example = _name_encoded()
    assert "\nAnswer: no\n" in example.prompt
    assert "\nAnswer: yes\n" in example.prompt
    assert "Answer: A" not in example.prompt and "Answer: B" not in example.prompt
    assert example.direct_completion == " yes"
    assert example.gold_answer == "yes"
    assert example.label_to_answer == (("no", "no"), ("yes", "yes"))


def test_symbol_encoding_records_the_symbol_mapping_as_its_answers():
    example = _structural_example()
    assert example.label_to_answer == (("no", "A"), ("yes", "B"))


def test_name_encoding_composes_with_class_anonymization():
    # Under the `classes` axis the name arm must answer with the anonymized class
    # token, or the "semantics-free" corpus would carry the class names.
    example = _name_encoded(anonymize_axes="classes")
    assert "Allowed answers:\n- k0\n- k1" in example.prompt
    assert '"no"' not in example.prompt and '"yes"' not in example.prompt
    assert example.direct_completion == " k1"
    assert example.label_to_answer == (("no", "k0"), ("yes", "k1"))


def test_both_encodings_render_the_same_rows():
    symbol = _structural_example()
    name = _name_encoded()
    assert len(symbol.prompt.splitlines()) == len(name.prompt.splitlines())
    assert symbol.realized_support_count == name.realized_support_count
    assert name.prompt.endswith(ANSWER_MARKER)
