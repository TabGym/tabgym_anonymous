"""The arm render written from a plain twin equals the renderer's own arm render."""

from dataclasses import replace

import pytest

from tabgym.data.answer_transform_render import render_arm, transform_example
from tabgym.data.sampling import EpisodeSamplingConfig, sample_table_episode
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)
from test.test_tables_sampling import _classification, _regression


def _episode(table, index):
    return sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=index,
    )


@pytest.mark.parametrize("name", ["zscore", "bins100", "bins100-linear", "bins100-sinh2", "mantissa"])
def test_textual_arm_equals_the_rendered_arm(name):
    plain_cfg = RenderingConfig(numeric_notation="positional", numeric_significant_digits=5)
    arm_cfg = replace(plain_cfg, target_transform=name)
    table = _regression()
    for index in range(3):
        episode = _episode(table, index)
        plain = render_training_example(table, episode, plain_cfg)
        rendered = render_training_example(table, episode, arm_cfg)
        textual = transform_example(plain, arm_cfg, arm_cfg.contract_id)
        assert textual.prompt == rendered.prompt
        assert textual.direct_completion == rendered.direct_completion
        assert textual.answer_transform == name
        assert textual.rendered_id == rendered.rendered_id


def test_render_arm_writes_a_paired_corpus_and_checks_the_plain_contract(tmp_path):
    plain_cfg = RenderingConfig()
    arm_cfg = replace(plain_cfg, target_transform="zscore")
    reg, cls = _regression(), _classification()
    examples = [render_training_example(reg, _episode(reg, 0), plain_cfg),
                render_training_example(cls, _episode(cls, 0), plain_cfg)]
    plain_dir = tmp_path / "plain"
    materialize_rendered_examples(
        examples, plain_dir, source_episode_manifest_id="episodes-1",
        rendering_contract_id=plain_cfg.contract_id,
    )
    written = render_arm(plain_dir, tmp_path / "arm", arm_cfg)
    assert written.example_count == 2 and written.rendering_contract_id == arm_cfg.contract_id
    assert written.source_episode_manifest_id == "episodes-1"
    arm = list(iter_rendered_examples(tmp_path / "arm", load_rendered_manifest(tmp_path / "arm")))
    by_type = {e.source_episode.task_type.value: e for e in arm}
    assert by_type["classification"].prompt == examples[1].prompt
    assert by_type["regression"].answer_transform == "zscore"
    assert by_type["regression"].prompt != examples[0].prompt
    with pytest.raises(ValueError, match="contract"):
        render_arm(plain_dir, tmp_path / "arm2", replace(arm_cfg, numeric_significant_digits=5))


def test_a_sentinel_target_drops_its_episode_and_is_recorded(tmp_path):
    from dataclasses import replace as _replace

    plain_cfg = RenderingConfig()
    reg = _regression()
    good = render_training_example(reg, _episode(reg, 0), plain_cfg)
    bad = render_training_example(reg, _episode(reg, 1), plain_cfg)
    bad = _replace(bad, prompt=bad.prompt.replace("Answer: 1\n", "Answer: -inf\n", 1))
    assert "Answer: -inf" in bad.prompt
    plain_dir = tmp_path / "plain"
    materialize_rendered_examples(
        [good, bad], plain_dir, source_episode_manifest_id="episodes-1",
        rendering_contract_id=plain_cfg.contract_id,
    )
    import tabgym.data.answer_transform_render as module
    module_fraction = module.MAX_UNMATCHED_FRACTION
    module.MAX_UNMATCHED_FRACTION = 0.5
    try:
        written = render_arm(plain_dir, tmp_path / "arm", replace(plain_cfg, target_transform="zscore"))
    finally:
        module.MAX_UNMATCHED_FRACTION = module_fraction
    assert written.example_count == 1
    assert (tmp_path / "arm" / "dropped-episodes.json").exists()
    with pytest.raises(ValueError, match="unmatched"):
        render_arm(plain_dir, tmp_path / "arm2", replace(plain_cfg, target_transform="zscore"))


@pytest.mark.parametrize("name", ["bins100-linear", "bins100-sinh1", "bins100-sinh4"])
def test_a_bin_ruler_renders_from_a_bins100_render(name):
    plain_cfg = RenderingConfig(numeric_notation="positional", numeric_significant_digits=5)
    bins_cfg = replace(plain_cfg, target_transform="bins100")
    arm_cfg = replace(plain_cfg, target_transform=name)
    table = _regression()
    for index in range(3):
        episode = _episode(table, index)
        bins = render_training_example(table, episode, bins_cfg)
        rendered = render_training_example(table, episode, arm_cfg)
        textual = transform_example(bins, arm_cfg, arm_cfg.contract_id, source="bins100")
        assert textual.prompt == rendered.prompt
        assert textual.direct_completion == rendered.direct_completion
        assert textual.answer_transform == name
