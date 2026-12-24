"""Wrong-names arm: each class is listed under another class's name, and nothing else changes."""

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, deranged_class_names, render_training_example
from tabgym.core.targets import TaskType

CLASSES = ("high", "low", "mid")


def _table_and_episode(n_support=6):
    row_ids = tuple(f"r{i}" for i in range(n_support + 1))
    features = pd.DataFrame({"note": [f"row {i} " * 20 for i in range(len(row_ids))]}, index=list(row_ids))
    target = pd.Series([CLASSES[i % 3] for i in range(len(row_ids))], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="t", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="level",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="t",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:-1],
        query_row_id=row_ids[-1], feature_ids=("note",), episode_seed=1,
        query_target=target.iloc[-1], target_protocol_id="p",
        class_choices=CLASSES, label_to_symbol=(("high", "B"), ("low", "C"), ("mid", "A")),
        support_targets=tuple(target.iloc[:-1]),
    )
    return table, episode


def test_derangement_is_a_cyclic_shift_with_no_fixed_point():
    shown = deranged_class_names(["yes", "no"])
    assert shown == {"no": "yes", "yes": "no"}
    shown = deranged_class_names(CLASSES)
    assert shown == {"high": "low", "low": "mid", "mid": "high"}
    assert all(label != name for label, name in shown.items())


def test_the_flag_at_its_default_leaves_the_contract_unchanged():
    assert RenderingConfig().contract_id == RenderingConfig(derange_class_names=False).contract_id
    assert RenderingConfig(derange_class_names=True).contract_id != RenderingConfig().contract_id


@pytest.mark.parametrize("fields", [dict(answer_encoding="name"), dict(anonymize_axes="classes")])
def test_the_flag_is_refused_where_it_would_change_the_answers(fields):
    with pytest.raises(ValueError, match="derange_class_names"):
        RenderingConfig(derange_class_names=True, **fields).validate()


def test_only_the_class_list_changes():
    table, episode = _table_and_episode()
    plain = render_training_example(table, episode, RenderingConfig())
    wrong = render_training_example(table, episode, RenderingConfig(derange_class_names=True))
    assert '- B = "high"' in plain.prompt and '- B = "low"' in wrong.prompt
    assert '- C = "mid"' in wrong.prompt and '- A = "high"' in wrong.prompt
    plain_lines, wrong_lines = plain.prompt.splitlines(), wrong.prompt.splitlines()
    changed = [i for i, (a, b) in enumerate(zip(plain_lines, wrong_lines, strict=True)) if a != b]
    assert len(changed) == 3 and all(plain_lines[i].startswith("- ") for i in changed)
    assert wrong.direct_completion == plain.direct_completion
    assert wrong.label_to_answer == plain.label_to_answer


def test_the_budget_is_fitted_on_the_true_names():
    table, episode = _table_and_episode()

    # Charges the wrong names more, so a budget fitted on the shown prompt would keep fewer rows.
    def tokens(text):
        return len(text.split()) + 1000 * text.count('B = "low"')

    plain_config = RenderingConfig(max_prompt_tokens=150, budget_tokenizer_name="x")
    wrong_config = RenderingConfig(max_prompt_tokens=150, budget_tokenizer_name="x", derange_class_names=True)
    plain = render_training_example(table, episode, plain_config, token_counter=tokens)
    wrong = render_training_example(table, episode, wrong_config, token_counter=tokens)
    assert 0 < plain.realized_support_count < len(episode.support_row_ids)
    assert wrong.realized_support_count == plain.realized_support_count
    assert wrong.dropped_support_row_ids == plain.dropped_support_row_ids
    assert wrong.prompt_token_count == tokens(wrong.prompt)
