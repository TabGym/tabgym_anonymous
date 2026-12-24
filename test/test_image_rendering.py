"""The image_rendering axis: bare markers, dropped columns and the image budget."""

import numpy as np
import pandas as pd
import pytest

from tabgym.data.pipeline import build_token_counter
from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType

BASE = dict(template_version="tabgym-natural-v2")
BUDGET64K = dict(
    BASE, max_prompt_tokens=65536, budget_tokenizer_name="Qwen/Qwen3.5-9B",
    budget_tokenizer_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
)


def _sha(i: int) -> str:
    return f"<image:{i:016x}>"


def _table_and_episode(n_support=4, images=None, extra_columns=0):
    n_rows = n_support + 1
    row_ids = tuple(f"r{i}" for i in range(n_rows))
    data = {
        "poster": images if images is not None else [_sha(0x0123456789abcdef + i * 0) if i == 0 else _sha(i) for i in range(n_rows)],
        "year": [1990 + i for i in range(n_rows)],
    }
    for j in range(extra_columns):
        data[f"col_{j}"] = [f"value {j} {i}" for i in range(n_rows)]
    features = pd.DataFrame(data, index=list(row_ids))
    target = pd.Series([("yes", "no")[i % 2] for i in range(n_rows)], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="target",
        task_description="A task.",
    )
    episode = SourceEpisode.build(
        split_manifest_id="split-x", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:n_support],
        query_row_id=row_ids[n_support], feature_ids=tuple(features.columns),
        episode_seed=1, query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=tuple(("yes", "no")[i % 2] for i in range(n_support)),
    )
    return table, episode


def test_default_contract_is_unchanged():
    assert RenderingConfig(**BASE).contract_id == RenderingConfig(**BASE, image_rendering="").contract_id
    assert RenderingConfig(**BASE).contract_id != RenderingConfig(**BASE, image_rendering="pixels").contract_id


def test_pixels_renders_bare_marker_and_drop_removes_column():
    table, episode = _table_and_episode()
    pix = render_training_example(table, episode, RenderingConfig(**BASE, image_rendering="pixels"))
    drop = render_training_example(table, episode, RenderingConfig(**BASE, image_rendering="drop"))
    assert '- "poster": <image:0123456789abcdef>' in pix.prompt
    assert "poster" not in drop.prompt and "<image:" not in drop.prompt
    assert '"year"' in drop.prompt
    assert pix.source_episode == drop.source_episode


def test_missing_image_cell_renders_missing_token():
    table, episode = _table_and_episode(images=[_sha(1), _sha(2), np.nan, _sha(4), _sha(5)])
    pix = render_training_example(table, episode, RenderingConfig(**BASE, image_rendering="pixels"))
    assert '- "poster": <MISSING>' in pix.prompt


def test_budget_counts_198_tokens_per_image():
    counter = build_token_counter(RenderingConfig(**BUDGET64K, image_rendering="pixels"))
    two = "a <image:0123456789abcdef> b <image:fedcba9876543210>"
    assert counter(two) == counter("a  b ") + 2 * 198


def test_wide_table_drops_support_to_fit():
    table, episode = _table_and_episode(n_support=32)
    cfg = RenderingConfig(**dict(BUDGET64K, max_prompt_tokens=3000), image_rendering="pixels")
    out = render_training_example(table, episode, cfg, token_counter=build_token_counter(cfg))
    assert out.prompt_token_count <= 3000 and out.realized_support_count < 32


def test_unknown_image_rendering_is_refused():
    with pytest.raises(ValueError):
        RenderingConfig(**BASE, image_rendering="thumbnails").validate()


def _embedding_frame(table, n=2):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(size=(len(table.row_ids), n)).astype("float32"),
        index=list(table.row_ids), columns=[f"e{i + 1}" for i in range(n)],
    )


def test_embedding_render_expands_each_image_cell():
    from dataclasses import replace

    table, episode = _table_and_episode(n_support=4)
    table = replace(table, image_embeddings={"poster": _embedding_frame(table)})
    cfg = RenderingConfig(**BASE, image_rendering="embedding", image_embedding_components=2)
    prompt = render_training_example(table, episode, cfg).prompt
    assert '- "poster_e1": ' in prompt and '- "poster_e2": ' in prompt
    assert '"poster_e3"' not in prompt and "<image:" not in prompt
    assert prompt.count('"poster_e1"') == 4 + 1


def test_embedding_render_needs_components_and_embeddings():
    table, episode = _table_and_episode()
    with pytest.raises(ValueError):
        RenderingConfig(**BASE, image_rendering="embedding").validate()
    with pytest.raises(ValueError):
        RenderingConfig(**BASE, image_embedding_components=4).validate()
    cfg = RenderingConfig(**BASE, image_rendering="embedding", image_embedding_components=2)
    with pytest.raises(ValueError, match="image_embeddings"):
        render_training_example(table, episode, cfg)


def test_embedding_contract_id_is_new_and_defaults_unchanged():
    assert RenderingConfig(**BASE).contract_id == RenderingConfig(**BASE, image_embedding_components=0).contract_id
    embedding = RenderingConfig(**BASE, image_rendering="embedding", image_embedding_components=8)
    assert embedding.contract_id != RenderingConfig(**BASE, image_rendering="drop").contract_id
    assert embedding.contract_id != RenderingConfig(
        **BASE, image_rendering="embedding", image_embedding_components=4
    ).contract_id


def test_embedding_render_is_budgeted_on_its_own_text():
    from dataclasses import replace

    table, episode = _table_and_episode(n_support=4)
    table = replace(table, image_embeddings={"poster": _embedding_frame(table)})
    cfg = RenderingConfig(**BUDGET64K, image_rendering="embedding", image_embedding_components=2)
    counter = build_token_counter(cfg)
    example = render_training_example(table, episode, cfg, token_counter=counter)
    assert example.prompt_token_count == counter(example.prompt)
