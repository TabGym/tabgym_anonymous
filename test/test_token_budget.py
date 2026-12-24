"""Token-budget enforcement: drop whole demonstrations, never the answer.

The research plan (section 6) requires that a prompt exceeding the context budget
has whole demonstrations removed under a fixed rule, with the realized number of
demonstrations and the truncation rate reported. Without this, TRL right-truncates
at max_length and deletes the completion instead, so the example silently
contributes no supervision.

The declared rule is: drop trailing demonstrations first. Support order is already
a deterministic shuffle (tabgym/data/sampling.py), so removing a suffix is
label-blind and unbiased with respect to class, and the retained set is always a
prefix of the full support order.
"""

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType


def _words(text: str) -> int:
    """Cheap deterministic stand-in for a tokenizer."""
    return len(text.split())


def _episode(n_support: int = 8, n_features: int = 3, task=TaskType.CLASSIFICATION):
    n_rows = n_support + 1
    row_ids = tuple(f"r{i}" for i in range(n_rows))
    cols = [f"feature_{i}" for i in range(n_features)]
    features = pd.DataFrame(
        {c: [f"value_{c}_{i}" for i in range(n_rows)] for c in cols},
        index=list(row_ids),
    )
    if task == TaskType.CLASSIFICATION:
        target = pd.Series([("yes", "no")[i % 2] for i in range(n_rows)], index=list(row_ids))
        extra = dict(
            class_choices=("no", "yes"),
            label_to_symbol=(("no", "A"), ("yes", "B")),
            support_targets=tuple(("yes", "no")[i % 2] for i in range(n_support)),
        )
        query_target = "yes"
    else:
        target = pd.Series([float(i) + 0.5 for i in range(n_rows)], index=list(row_ids))
        extra = dict(regression_scale=1.0, regression_fallback=0.0)
        query_target = "12.5"

    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=task, features=features,
        target=target, row_ids=row_ids, target_name="target",
        task_description="A tabular prediction task.",
    )
    episode = SourceEpisode.build(
        split_manifest_id="split-x", table_id="t", source_family_id="f", task_type=task,
        support_row_ids=row_ids[:n_support], query_row_id=row_ids[n_support],
        feature_ids=tuple(cols), episode_seed=1, query_target=query_target,
        target_protocol_id="p", **extra,
    )
    return table, episode


def test_prompt_under_budget_keeps_every_demonstration():
    table, episode = _episode(n_support=8)
    config = RenderingConfig(max_prompt_tokens=100_000)
    example = render_training_example(table, episode, config, token_counter=_words)
    assert example.realized_support_count == 8
    assert example.dropped_support_row_ids == ()
    assert example.prompt_token_count == _words(example.prompt)


def test_over_budget_drops_trailing_demonstrations_until_it_fits():
    table, episode = _episode(n_support=8)
    unbudgeted = render_training_example(table, episode, RenderingConfig())
    budget = _words(unbudgeted.prompt) // 2
    example = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=budget), token_counter=_words
    )
    assert 0 < example.realized_support_count < 8
    assert example.prompt_token_count <= budget
    # Retained demonstrations are a prefix of the original support order.
    kept = episode.support_row_ids[: example.realized_support_count]
    dropped = episode.support_row_ids[example.realized_support_count :]
    assert example.dropped_support_row_ids == tuple(dropped)
    for row_id in kept:
        assert row_id not in example.dropped_support_row_ids


def test_budget_enforcement_never_truncates_the_answer():
    table, episode = _episode(n_support=8)
    unbudgeted = render_training_example(table, episode, RenderingConfig())
    budget = _words(unbudgeted.prompt) // 3
    example = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=budget), token_counter=_words
    )
    # The completion is untouched by prompt-side budgeting.
    assert example.direct_completion == unbudgeted.direct_completion
    assert example.direct_completion.rstrip().endswith(example.gold_answer)


def test_enforcement_is_deterministic():
    table, episode = _episode(n_support=8)
    config = RenderingConfig(max_prompt_tokens=120)
    first = render_training_example(table, episode, config, token_counter=_words)
    second = render_training_example(table, episode, config, token_counter=_words)
    assert first.prompt == second.prompt
    assert first.realized_support_count == second.realized_support_count
    assert first.dropped_support_row_ids == second.dropped_support_row_ids


def test_direct_and_reasoning_share_the_prompt_up_to_the_query_marker():
    table, episode = _episode(n_support=8)
    direct = render_training_example(
        table, episode,
        RenderingConfig(template_version="tabgym-row-causal-v3", max_prompt_tokens=120),
        token_counter=_words,
    )
    reasoning = render_training_example(
        table, episode,
        RenderingConfig(template_version="tabgym-row-causal-cot-v1", max_prompt_tokens=120),
        token_counter=_words,
        reasoning_completion=f" Because of the evidence.\nAnswer:{direct.direct_completion}",
    )
    assert direct.prompt[: -len("\nAnswer:")] == reasoning.prompt[: -len("\nReasoning:")]
    assert direct.realized_support_count == reasoning.realized_support_count


def test_query_alone_over_budget_is_recorded_not_raised():
    table, episode = _episode(n_support=8)
    example = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=5), token_counter=_words
    )
    assert example.realized_support_count == 0
    assert example.exceeds_budget is True
    assert len(example.dropped_support_row_ids) == 8


def test_regression_episodes_are_budgeted_too():
    table, episode = _episode(n_support=8, task=TaskType.REGRESSION)
    unbudgeted = render_training_example(table, episode, RenderingConfig())
    budget = _words(unbudgeted.prompt) // 2
    example = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=budget), token_counter=_words
    )
    assert example.realized_support_count < 8
    assert example.prompt_token_count <= budget


def test_budget_requires_a_token_counter():
    table, episode = _episode(n_support=4)
    with pytest.raises(ValueError, match="token counter"):
        render_training_example(table, episode, RenderingConfig(max_prompt_tokens=100))


def test_budget_changes_the_rendering_contract_identity():
    # A different budget is a different representation contract and must not be
    # mistaken for the same corpus.
    assert (
        RenderingConfig(max_prompt_tokens=4096).contract_id
        != RenderingConfig(max_prompt_tokens=8192).contract_id
    )


def test_truncation_metadata_survives_serialization():
    table, episode = _episode(n_support=8)
    example = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=120), token_counter=_words
    )
    from tabgym.post_training.records import RenderedTrainingExample

    restored = RenderedTrainingExample.from_dict(example.to_dict())
    assert restored.realized_support_count == example.realized_support_count
    assert restored.dropped_support_row_ids == example.dropped_support_row_ids
    assert restored.prompt_token_count == example.prompt_token_count
    assert restored.rendered_id == example.rendered_id


def test_pipeline_token_counter_is_none_when_unbudgeted():
    from tabgym.data.pipeline import build_token_counter

    assert build_token_counter(RenderingConfig()) is None


def test_pipeline_token_counter_requires_a_named_tokenizer():
    from tabgym.data.pipeline import build_token_counter

    with pytest.raises(ValueError, match="budget_tokenizer_name"):
        build_token_counter(RenderingConfig(max_prompt_tokens=4096))


def test_truncation_records_surviving_class_coverage():
    """The drop rule removes a suffix, so it can remove a whole class.

    An episode whose prompt no longer contains any example of the gold class
    cannot support the correct answer. The plan requires realized class coverage
    per artifact so that condition is visible rather than silent.
    """

    table, episode = _episode(n_support=8)
    full = render_training_example(
        table, episode, RenderingConfig(max_prompt_tokens=100_000), token_counter=_words
    )
    assert full.realized_support_class_counts == {"yes": 4, "no": 4}

    unbudgeted = render_training_example(table, episode, RenderingConfig())
    tight = render_training_example(
        table, episode,
        RenderingConfig(max_prompt_tokens=_words(unbudgeted.prompt) // 3),
        token_counter=_words,
    )
    counts = tight.realized_support_class_counts
    assert counts is not None
    assert sum(counts.values()) == tight.realized_support_count
    # Whatever survived must be a sub-multiset of the original support labels.
    assert set(counts) <= {"yes", "no"}


def test_regression_episodes_have_no_class_counts():
    table, episode = _episode(n_support=8, task=TaskType.REGRESSION)
    example = render_training_example(table, episode, RenderingConfig())
    assert example.realized_support_class_counts is None
