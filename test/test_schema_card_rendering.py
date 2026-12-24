"""Schema-card arm: config fields, contract identity and the prompt swap."""

import pytest

from tabgym.prompting.render import RenderingConfig


def test_card_fields_at_defaults_leave_every_existing_contract_id_unchanged():
    plain = RenderingConfig()
    assert plain.contract_id == RenderingConfig(
        table_card_manifest="", table_card_manifest_id="", table_card_tokens=0
    ).contract_id
    # Pinned: the natural-v2 Qwen2.5-budget ladder contract.
    ladder = RenderingConfig(
        template_version="tabgym-natural-v2", max_prompt_tokens=16384,
        budget_tokenizer_name="Qwen/Qwen2.5-1.5B-Instruct",
        budget_tokenizer_revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    )
    assert ladder.contract_id == "rendering-171c1e041ee818845168"


def test_card_manifest_id_and_allowance_enter_the_contract_but_the_path_does_not():
    a = RenderingConfig(table_card_manifest="/x/cards.json",
                        table_card_manifest_id="table-cards-aaaa", table_card_tokens=150)
    b = RenderingConfig(table_card_manifest="/y/cards.json",
                        table_card_manifest_id="table-cards-aaaa", table_card_tokens=150)
    c = RenderingConfig(table_card_manifest="/x/cards.json",
                        table_card_manifest_id="table-cards-bbbb", table_card_tokens=150)
    d = RenderingConfig(table_card_manifest="/x/cards.json",
                        table_card_manifest_id="table-cards-aaaa", table_card_tokens=200)
    assert a.contract_id == b.contract_id
    assert a.contract_id != c.contract_id
    assert a.contract_id != d.contract_id
    assert a.contract_id != RenderingConfig().contract_id


@pytest.mark.parametrize("fields", [
    dict(table_card_manifest="/x/cards.json"),
    dict(table_card_manifest_id="table-cards-aaaa"),
    dict(table_card_tokens=150),
    dict(table_card_manifest="/x/cards.json", table_card_manifest_id="table-cards-aaaa"),
    dict(table_card_manifest="/x/cards.json", table_card_tokens=150),
])
def test_partial_card_configuration_is_refused(fields):
    with pytest.raises(ValueError, match="table_card"):
        RenderingConfig(**fields).validate()


# --- the prompt swap -------------------------------------------------------

import pandas as pd

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.table_cards import GENERIC_TASK_LINE, TableCard, TableCardManifest
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import load_table_cards, render_training_example
from tabgym.core.targets import TaskType

CARD = "Table: Accounts.\nColumns:\n- age: age in years\nTarget: churned or not"


def _table_and_episode(table_id="t", n_support=3):
    row_ids = tuple(f"r{i}" for i in range(n_support + 1))
    features = pd.DataFrame({"age": list(range(20, 20 + len(row_ids)))}, index=list(row_ids))
    target = pd.Series((["no", "yes"] * len(row_ids))[: len(row_ids)], index=list(row_ids))
    table = NormalizedTable(
        table_id=table_id, source_family_id=table_id, task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="churn",
        task_description=GENERIC_TASK_LINE,
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id=table_id, source_family_id=table_id,
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:-1],
        query_row_id=row_ids[-1], feature_ids=("age",), episode_seed=1,
        query_target=target.iloc[-1], target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=tuple(target.iloc[:-1]),
    )
    return table, episode


def _manifest(tmp_path, fallback=False):
    card = TableCard(table_id="t", text="" if fallback else CARD, token_count=12, accepted=not fallback,
                     truncated=False, fallback=fallback, reasons=(), request_sha256="r", response_sha256="s")
    manifest = TableCardManifest(header={"instruction_version": "table-card-v1"}, cards={"t": card})
    path = tmp_path / "cards.json"
    manifest.save(path)
    return manifest, path


def _card_config(manifest, path, **overrides):
    return RenderingConfig(table_card_manifest=str(path), table_card_manifest_id=manifest.manifest_id,
                           table_card_tokens=150, **overrides)


def test_card_replaces_the_generic_line_and_nothing_else(tmp_path):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode()
    manifest, path = _manifest(tmp_path)
    plain = render_training_example(table, episode, RenderingConfig())
    card = render_training_example(table, episode, _card_config(manifest, path))
    assert plain.prompt.startswith(GENERIC_TASK_LINE + "\n\n")
    assert card.prompt == CARD + plain.prompt[len(GENERIC_TASK_LINE):]
    assert card.direct_completion == plain.direct_completion
    assert card.realized_support_count == plain.realized_support_count
    assert card.rendering_contract_id != plain.rendering_contract_id


def test_fallback_table_prints_the_generic_line(tmp_path):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode()
    manifest, path = _manifest(tmp_path, fallback=True)
    plain = render_training_example(table, episode, RenderingConfig())
    card = render_training_example(table, episode, _card_config(manifest, path))
    assert card.prompt == plain.prompt
    assert card.rendering_contract_id != plain.rendering_contract_id


def test_budget_is_fitted_on_the_body_so_support_matches_the_plain_render(tmp_path):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode(n_support=6)
    manifest, path = _manifest(tmp_path)
    counter = lambda text: len(text)  # characters stand in for tokens
    budget = dict(max_prompt_tokens=260, budget_tokenizer_name="x", budget_tokenizer_revision="y")
    plain = render_training_example(table, episode, RenderingConfig(**budget), token_counter=counter)
    card = render_training_example(table, episode, _card_config(manifest, path, **budget), token_counter=counter)
    assert 0 < plain.realized_support_count < 6
    assert card.realized_support_count == plain.realized_support_count
    assert card.dropped_support_row_ids == plain.dropped_support_row_ids
    assert card.exceeds_budget == plain.exceeds_budget
    assert card.prompt_token_count == counter(card.prompt) > plain.prompt_token_count


def test_a_manifest_whose_id_differs_from_the_config_is_refused(tmp_path):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode()
    manifest, path = _manifest(tmp_path)
    config = RenderingConfig(table_card_manifest=str(path), table_card_manifest_id="table-cards-wrong",
                             table_card_tokens=150)
    with pytest.raises(ValueError, match="manifest id"):
        render_training_example(table, episode, config)


def test_a_table_missing_from_the_manifest_is_an_error_not_a_fallback(tmp_path):
    load_table_cards.cache_clear()
    manifest, path = _manifest(tmp_path)
    other, other_episode = _table_and_episode(table_id="u")
    with pytest.raises(KeyError):
        render_training_example(other, other_episode, _card_config(manifest, path))


def test_the_manifest_id_is_computed_once_per_file_not_per_render(tmp_path, monkeypatch):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode()
    manifest, path = _manifest(tmp_path)
    config = _card_config(manifest, path)
    calls = {"n": 0}
    original = TableCardManifest.manifest_id.fget

    def counted(self):
        calls["n"] += 1
        return original(self)

    monkeypatch.setattr(TableCardManifest, "manifest_id", property(counted))
    for _ in range(3):
        render_training_example(table, episode, config)
    assert calls["n"] <= 2  # one for the file's own check on load, at most one for the config


def test_a_manifest_cut_at_another_allowance_is_refused(tmp_path):
    load_table_cards.cache_clear()
    table, episode = _table_and_episode()
    card = TableCard(table_id="t", text=CARD, token_count=12, accepted=True, truncated=False,
                     fallback=False, reasons=(), request_sha256="r", response_sha256="s")
    manifest = TableCardManifest(header={"instruction_version": "table-card-v1", "card_tokens": 128},
                                 cards={"t": card})
    path = tmp_path / "cards.json"
    manifest.save(path)
    with pytest.raises(ValueError, match="allowance"):
        render_training_example(table, episode, _card_config(manifest, path))
