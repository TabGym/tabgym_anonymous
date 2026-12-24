from tabgym.data.sampling import EpisodeSamplingConfig, sample_table_episode
from tabgym.prompting.render import RenderingConfig, render_training_example
from test.test_tables_sampling import _classification, _regression


def test_classification_rendering_preserves_source_and_mapping():
    table = _classification()
    episode = sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=2,
    )
    example = render_training_example(
        table, episode, RenderingConfig(template_version="tabgym-row-causal-v3")
    )
    gold_symbol = dict(episode.label_to_symbol)[episode.query_target]
    assert example.source_episode.episode_id == episode.episode_id
    # The completion is the answer alone; "Answer:" now ends the prompt so
    # completion-only loss covers only the selection token.
    assert example.direct_completion == f" {gold_symbol}"
    assert example.prompt.endswith("\nAnswer:")
    assert example.prompt.count("[Row]") == 4
    assert "[Labeled example" not in example.prompt
    assert "[Query row]" not in example.prompt
    # Contract inverted deliberately: the prompt now ends at the answer marker
    # so completion-only loss covers only the selection token.
    assert example.prompt.endswith("\nAnswer:")


def test_reasoning_changes_only_completion_not_prompt_or_episode():
    table = _classification()
    episode = sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=2),
        episode_index=1,
    )
    direct = render_training_example(
        table, episode, RenderingConfig(template_version="tabgym-row-causal-v3")
    )
    trace = f" The demonstrations indicate the class.\nAnswer:{direct.direct_completion}"
    reasoning = render_training_example(
        table, episode, RenderingConfig(template_version="tabgym-row-causal-cot-v1"),
        reasoning_completion=trace,
    )
    # The CoT template changes the query marker and nothing else.
    assert reasoning.prompt[: -len("\nReasoning:")] == direct.prompt[: -len("\nAnswer:")]
    assert reasoning.source_episode.episode_id == direct.source_episode.episode_id
    assert reasoning.to_sft("reasoning").completion == trace


def test_regression_prompt_does_not_expose_scale_or_fallback():
    table = _regression()
    episode = sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=0,
    )
    example = render_training_example(table, episode)
    assert example.direct_completion == f" {episode.query_target}"
    assert example.prompt.endswith("\nAnswer:")
    assert str(episode.regression_scale) not in example.prompt
    assert "Allowed answer symbols" not in example.prompt
    assert "finite number" in example.prompt
