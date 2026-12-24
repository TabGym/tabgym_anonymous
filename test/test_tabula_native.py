
from tabgym.benchmark.tabula_native import TabulaFormatter, native_example, serialize_row
from tabgym.prompting.render import RenderingConfig, render_training_example
from test.test_answer_only_loss import _episode


def test_native_serializer_matches_rtfm_v2_conventions():
    assert serialize_row([("x", 2), ("text", " hello. ")], "y", ["no", "yes"]) == (
        "Predict the y ||no||yes|| The x is 2. The text is hello. What is the value of y? ||no||yes||")
    assert TabulaFormatter(format="plain").continuation("yes") == "yes"


def test_native_preserves_visible_rows_and_original_class_values():
    table, episode = _episode()
    table.features.iloc[0, 0] = 'some: "text"\nwith a newline'
    original = render_training_example(table, episode, RenderingConfig(), retain_support=2)
    result = native_example(original)
    assert result.source_episode == original.source_episode
    assert result.realized_support_count == 2
    assert result.dropped_support_row_ids == original.dropped_support_row_ids
    assert result.prompt.count("<|endinput|>") == 3
    assert result.prompt.count("<|endcompletion|>") == 2
    assert result.prompt.endswith("<|endinput|>")
    assert result.direct_completion == episode.query_target
    assert result.answer_by_label == {label: label for label in episode.class_choices}
    assert "some:" in result.prompt
