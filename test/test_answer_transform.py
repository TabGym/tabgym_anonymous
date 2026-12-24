"""The regression answer-transform axis: answer channel only, invertible, paired."""

import math

import numpy as np
import pytest

import tabgym.benchmark.task_metrics as evaluation
from tabgym.data.sampling import EpisodeSamplingConfig, sample_table_episode
from tabgym.data.source_episodes import SourceEpisode
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import (
    ANSWER_TRANSFORMS, BIN_CLIP, BIN_COUNT, AnswerTransform, TaskType, bin_centres, parse_numeric,
)
from tabgym.post_training.records import RenderedTrainingExample
from test.test_tables_sampling import _classification, _regression

LOC, SCALE = 21000.0, 9000.0
ARMS = [name for name in ANSWER_TRANSFORMS if name]


def test_bin_ruler_is_dense_near_zero_and_covers_the_clip():
    centres = bin_centres()
    assert len(centres) == BIN_COUNT
    assert centres[0] == pytest.approx(-BIN_CLIP) and centres[-1] == pytest.approx(BIN_CLIP)
    gaps = np.diff(centres)
    assert (gaps > 0).all()
    assert gaps.min() < 0.07 and gaps.max() > 0.5


@pytest.mark.parametrize("name", ANSWER_TRANSFORMS)
@pytest.mark.parametrize("value", [33330.0, 21000.0, 0.0, -0.000123, 95000.0])
def test_forward_strings_parse_and_invert_within_their_resolution(name, value):
    transform = AnswerTransform(name)
    text, clipped = transform.forward(value, loc=LOC, scale=SCALE)
    assert not clipped
    parsed = parse_numeric(text)
    assert parsed.valid
    back = transform.invert(parsed.value, loc=LOC, scale=SCALE)
    if name == "":
        assert back == value
    elif name == "mantissa":
        assert back == pytest.approx(value, rel=5e-3, abs=1e-12)
    elif name == "zscore":
        assert back == pytest.approx(value, abs=0.005 * SCALE + 1e-9)
    else:
        z = (value - LOC) / SCALE
        gap = np.diff(bin_centres()).max()
        assert abs(back - value) <= gap / 2 * SCALE + 1e-9
        assert len(text) == 2 and text.isdigit()
        assert abs(z) <= BIN_CLIP


def test_zscore_and_bins_clip_and_record_it_while_mantissa_never_clips():
    far = 1e9
    text, clipped = AnswerTransform("zscore").forward(far, loc=LOC, scale=SCALE)
    assert clipped and text == "99.99"
    text, clipped = AnswerTransform("bins100").forward(far, loc=LOC, scale=SCALE)
    assert clipped and text == "99"
    text, clipped = AnswerTransform("mantissa").forward(far, loc=LOC, scale=SCALE)
    assert not clipped and text == "1.00e+09"


def test_zscore_never_writes_negative_zero():
    text, _ = AnswerTransform("zscore").forward(LOC - 1e-9, loc=LOC, scale=SCALE)
    assert text == "0.00"


def test_support_statistics_are_required_only_by_the_support_unit_transforms():
    assert AnswerTransform("mantissa").forward(3.0)[0] == "3.00e+00"
    assert AnswerTransform("").invert(3.0) == 3.0
    with pytest.raises(ValueError):
        AnswerTransform("zscore").forward(3.0)
    with pytest.raises(ValueError):
        AnswerTransform("bins100").invert(3.0, loc=LOC, scale=0.0)
    with pytest.raises(ValueError):
        AnswerTransform("ranks")


def _episode(table):
    return sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=0,
    )


def _body_without_answers(prompt: str, config: RenderingConfig) -> list[str]:
    line = AnswerTransform(config.target_transform).task_line()
    return [
        text for text in prompt.splitlines()
        if not text.startswith("Answer:") and text != line
    ]


@pytest.mark.parametrize("name", ARMS)
def test_arm_changes_only_the_answers_and_the_task_line(name):
    table = _regression()
    episode = _episode(table)
    plain_config = RenderingConfig(numeric_notation="positional", numeric_significant_digits=5)
    arm_config = RenderingConfig(
        numeric_notation="positional", numeric_significant_digits=5, target_transform=name,
    )
    plain = render_training_example(table, episode, plain_config)
    arm = render_training_example(table, episode, arm_config)
    assert arm.source_episode.episode_id == plain.source_episode.episode_id
    assert arm.rendering_contract_id != plain.rendering_contract_id
    assert _body_without_answers(arm.prompt, arm_config) == _body_without_answers(plain.prompt, plain_config)
    assert arm.prompt.endswith("\nAnswer:")
    assert AnswerTransform(name).task_line() in arm.prompt
    expected, _ = AnswerTransform(name).forward(
        float(episode.query_target), loc=episode.regression_fallback, scale=episode.regression_scale,
    )
    assert arm.direct_completion == f" {expected}"
    assert arm.answer_transform == name
    assert arm.prompt.count("Answer:") == plain.prompt.count("Answer:")
    # Nothing about the query enters the prompt, and the statistics stay hidden.
    assert str(episode.regression_scale) not in arm.prompt
    assert arm.invert_answer(parse_numeric(expected).value) == pytest.approx(
        float(episode.query_target), rel=0.05, abs=0.2 * episode.regression_scale,
    )


@pytest.mark.parametrize("name", ARMS)
def test_arm_records_round_trip_and_pre_field_records_read_as_raw(name):
    table = _regression()
    arm = render_training_example(
        table, _episode(table), RenderingConfig(target_transform=name),
    )
    payload = arm.to_dict()
    assert payload["answer_transform"] == name
    assert RenderedTrainingExample.from_dict(payload) == arm
    plain = render_training_example(table, _episode(table), RenderingConfig())
    payload = plain.to_dict()
    assert "answer_transform" not in payload
    assert RenderedTrainingExample.from_dict(payload).answer_transform == ""


def test_default_transform_keeps_every_existing_contract_id():
    assert RenderingConfig().contract_id == RenderingConfig(target_transform="").contract_id
    assert len({RenderingConfig(target_transform=name).contract_id for name in ANSWER_TRANSFORMS}) == len(ANSWER_TRANSFORMS)
    with pytest.raises(ValueError):
        RenderingConfig(target_transform="ranks").validate()


def test_record_check_compares_the_completion_in_transformed_space():
    table = _regression()
    arm = render_training_example(table, _episode(table), RenderingConfig(target_transform="zscore"))
    raw_completion = f" {arm.source_episode.query_target}"
    with pytest.raises(ValueError, match="transformed"):
        RenderedTrainingExample(
            arm.source_episode, arm.rendering_contract_id, arm.prompt, raw_completion,
            answer_transform="zscore",
        ).validate()
    with pytest.raises(ValueError, match="GRPO"):
        arm.to_grpo()


def test_classification_records_refuse_an_answer_transform():
    table = _classification()
    plain = render_training_example(table, _episode(table), RenderingConfig())
    with pytest.raises(ValueError, match="regression"):
        RenderedTrainingExample(
            plain.source_episode, plain.rendering_contract_id, plain.prompt,
            plain.direct_completion, label_to_answer=plain.label_to_answer, answer_transform="zscore",
        ).validate()


def _rendered(name: str, completion: str) -> RenderedTrainingExample:
    source = SourceEpisode.build(
        split_manifest_id="split", table_id="reg", source_family_id="reg",
        task_type=TaskType.REGRESSION, support_row_ids=["s"], query_row_id="q",
        feature_ids=["x"], episode_seed=0, query_target="30000",
        target_protocol_id="reg-v1", regression_scale=SCALE, regression_fallback=LOC,
        support_targets=["21000"],
    )
    return RenderedTrainingExample(source, "render-v1", "prompt", completion, answer_transform=name)


def test_scorer_inverts_the_parsed_answer_and_keeps_the_fallback_for_a_parse_failure():
    runtime = {"prompt_token_count": 1, "generated_token_count": 1, "truncated": False,
               "inference_seconds": 0.0, "inference_forward_passes": 1}
    example = _rendered("zscore", " 1.00")
    row = evaluation._regression_prediction(example, (1.5, "1.5", runtime))
    assert row["transformed_prediction"] == 1.5
    assert row["prediction"] == pytest.approx(LOC + 1.5 * SCALE)
    assert row["effective_prediction"] == row["prediction"]
    assert row["answer_transform"] == "zscore"
    row = evaluation._regression_prediction(example, (None, "?", runtime))
    assert row["prediction"] is None and row["effective_prediction"] == LOC and not row["parsed"]
    example = _rendered("bins100", " 68")
    row = evaluation._regression_prediction(example, (68.0, "68", runtime))
    assert row["prediction"] == pytest.approx(bin_centres()[68] * SCALE + LOC)
    example = _rendered("mantissa", " 3.00e+04")
    row = evaluation._regression_prediction(example, (2.9e4, "2.90e+04", runtime))
    assert row["prediction"] == 2.9e4
    assert math.isfinite(row["gold"]) and row["gold"] == 30000.0


def test_bin_rulers_share_the_ends_and_differ_in_the_middle():
    import numpy as np

    from tabgym.core.targets import BIN_TRANSFORMS, bin_centres

    widths = {}
    for name in BIN_TRANSFORMS:
        centres = bin_centres(name)
        assert len(centres) == 100 and np.isclose(centres[0], -10) and np.isclose(centres[-1], 10)
        assert np.all(np.diff(centres) > 0) and np.allclose(centres, -centres[::-1])
        widths[name] = centres[50] - centres[49]
    # A larger curve puts the centres closer together near z = 0; c = 0 spaces them evenly.
    order = ["bins100-linear", "bins100-sinh1", "bins100-sinh2", "bins100", "bins100-sinh4"]
    assert [widths[name] for name in order] == sorted(widths.values(), reverse=True)
    assert np.allclose(np.diff(bin_centres("bins100-linear")), 20 / 99)
