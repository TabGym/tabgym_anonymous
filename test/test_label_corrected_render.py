"""A full corrected render: the original render with the corrected tables' episodes swapped in."""

import json

import pandas as pd
import pytest

from tabgym.data.label_corrections import compose_corrected_render, correct_episode
from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)

CFG = RenderingConfig()


def _table(table_id, family, labels):
    row_ids = tuple(f"r{i}" for i in range(4))
    return NormalizedTable(
        table_id=table_id, source_family_id=family, task_type=TaskType.CLASSIFICATION,
        features=pd.DataFrame({"x": [1, 2, 3, 4]}, index=list(row_ids)),
        target=pd.Series(labels, index=list(row_ids)), row_ids=row_ids, target_name="y",
    )


def _episode(table):
    labels = list(table.target)
    choices = tuple(sorted(set(labels)))
    return SourceEpisode.build(
        split_manifest_id="s", table_id=table.table_id, source_family_id=table.source_family_id,
        task_type=TaskType.CLASSIFICATION, support_row_ids=("r0", "r1", "r2"), query_row_id="r3",
        feature_ids=("x",), episode_seed=1, query_target=labels[3], target_protocol_id="p",
        class_choices=choices, label_to_symbol=tuple((c, "AB"[i]) for i, c in enumerate(choices)),
        support_targets=tuple(labels[:3]),
    )


@pytest.fixture
def renders(tmp_path):
    other = _table("mt-other-f0", "mt-other", ["a", "b", "a", "b"])
    ps = _table("mt-product-sentiment-f0", "mt-product-sentiment", ["Positive", "No Sentiment", "Positive", "No Sentiment"])
    originals = [render_training_example(t, _episode(t), CFG) for t in (other, ps)]
    root = tmp_path / "k8" / "rendered"
    materialize_rendered_examples(originals, root, source_episode_manifest_id="episodes-1",
                                  rendering_contract_id=CFG.contract_id)
    fixed_episode = correct_episode(originals[1].source_episode)
    fixed_table = _table("mt-product-sentiment-f0", "mt-product-sentiment",
                         ["No Sentiment", "Positive", "No Sentiment", "Positive"])
    fixed = render_training_example(fixed_table, fixed_episode, CFG)
    subset = tmp_path / "k8-ps-names-v1" / "rendered"
    materialize_rendered_examples([fixed], subset, source_episode_manifest_id="corrected-1",
                                  rendering_contract_id=CFG.contract_id,
                                  parent_source_episode_manifest_id="episodes-1")
    (subset / "label-correction.json").write_text(json.dumps({
        "episode_id_map": {originals[1].source_episode.episode_id: fixed_episode.episode_id},
    }))
    return root, originals, fixed


def test_composed_render_swaps_in_the_corrected_episodes_and_keeps_the_rest(renders):
    root, originals, fixed = renders
    manifest = compose_corrected_render(root)
    out = root.parent.with_name("k8-corrected") / "rendered"
    examples = list(iter_rendered_examples(out, load_rendered_manifest(out)))
    assert [e.source_episode.episode_id for e in examples] == [
        originals[0].source_episode.episode_id, fixed.source_episode.episode_id]
    assert examples[1].prompt == fixed.prompt
    assert manifest.rendering_contract_id == CFG.contract_id
    assert manifest.parent_source_episode_manifest_id == "episodes-1"
    assert manifest.source_episode_manifest_id != "episodes-1"


def test_a_missing_corrected_episode_is_refused(renders, tmp_path):
    root, originals, fixed = renders
    subset = root.parent.with_name("k8-ps-names-v1") / "rendered"
    (subset / "label-correction.json").write_text(json.dumps({
        "episode_id_map": {originals[1].source_episode.episode_id: "episode-not-rendered"},
    }))
    with pytest.raises(ValueError, match="corrected"):
        compose_corrected_render(root)
