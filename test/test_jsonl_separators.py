"""JSONL artifacts must be split on newlines only.

str.splitlines() also breaks on U+2028, U+2029, U+0085, and several ASCII
control characters. Those appear in real scraped cell text, and JSON with
ensure_ascii=False emits them literally inside string values. A reader that uses
splitlines() then sees more "lines" than the shard actually contains and rejects
a perfectly good artifact.

This was not hypothetical: the 24k-episode production train corpus contained 28
U+2028 and one U+0085, so shard 0 held 10000 records but splitlines() reported
10029 and materialization output could not be read back at all.
"""

import json

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType

# The characters that both (a) str.splitlines() treats as a line break and
# (b) survive rendering literally into the payload. JSON escapes everything
# below U+0020, so the ASCII control characters splitlines() also breaks on
# (\x0b, \x0c, \x1c-\x1e) are escaped before they reach a JSONL record and
# cannot cause this failure.
EXOTIC = [" ", " ", "\x85"]


def _example_with(text: str):
    row_ids = tuple(f"r{i}" for i in range(5))
    features = pd.DataFrame({"note": [f"{text}{i}" for i in range(5)]}, index=list(row_ids))
    target = pd.Series([("yes", "no")[i % 2] for i in range(5)], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="target",
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:4],
        query_row_id=row_ids[4], feature_ids=("note",), episode_seed=1,
        query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=tuple(("yes", "no")[i % 2] for i in range(4)),
    )
    return render_training_example(table, episode, RenderingConfig())


@pytest.mark.parametrize("char", EXOTIC)
def test_rendered_artifact_round_trips_with_exotic_separators(tmp_path, char):
    from tabgym.post_training.materialize import (
        iter_rendered_examples,
        materialize_rendered_examples,
    )

    example = _example_with(f"before{char}after")
    out = tmp_path / f"rendered-{EXOTIC.index(char)}"
    manifest = materialize_rendered_examples(
        [example], str(out),
        source_episode_manifest_id="episodes-x",
        rendering_contract_id=example.rendering_contract_id,
    )
    assert manifest.example_count == 1
    restored = list(iter_rendered_examples(str(out)))
    assert len(restored) == 1
    assert char in restored[0].prompt


def test_serialized_line_contains_the_character_literally(tmp_path):
    # Guards the premise: ensure_ascii=False keeps U+2028 in the payload, so the
    # reader really does have to cope with it rather than it being escaped away.
    example = _example_with("before after")
    payload = json.dumps(example.to_dict(), ensure_ascii=False)
    assert " " in payload
    assert len(payload.splitlines()) > len(payload.split("\n"))


def test_prediction_rows_round_trip_with_exotic_separators(tmp_path):
    from tabgym.benchmark.predictions import (
        iter_prediction_rows,
        materialize_prediction_rows,
    )

    rows = [{
        "episode_id": "e1", "table_id": "t", "task_type": "classification",
        "prediction": "A", "gold": "A",
        "raw_completion": "before after",
    }]
    out = tmp_path / "preds"
    manifest = materialize_prediction_rows(
        rows, str(out), evaluation_id="evaluation-x",
        training_job_id="training-x", eval_manifest_id="rendered-x",
    )
    restored = list(iter_prediction_rows(str(out), manifest))
    assert len(restored) == 1
    assert " " in restored[0]["raw_completion"]
