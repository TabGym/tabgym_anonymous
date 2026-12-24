"""Schema-only table cards: schema extraction, prompt, parser, filter, manifest."""

import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.table_cards import (
    GENERIC_TASK_LINE, TableCard, TableCardManifest, TableSchema,
    build_card_request, check_card, parse_card, render_card, schema_from_example,
    truncate_card,
)
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType


def _example():
    row_ids = tuple(f"r{i}" for i in range(4))
    features = pd.DataFrame(
        {"age": [31, 47, 22, 55], "plan: tier": ["a", "b", "a", "b"], "vip": [True, False, True, False]},
        index=list(row_ids),
    )
    target = pd.Series(["no", "yes", "no", "yes"], index=list(row_ids))
    table = NormalizedTable(
        table_id="t", source_family_id="f", task_type=TaskType.CLASSIFICATION,
        features=features, target=target, row_ids=row_ids, target_name="churn",
        task_description=GENERIC_TASK_LINE,
    )
    episode = SourceEpisode.build(
        split_manifest_id="s", table_id="t", source_family_id="f",
        task_type=TaskType.CLASSIFICATION, support_row_ids=row_ids[:3],
        query_row_id=row_ids[3], feature_ids=("vip", "age", "plan: tier"), episode_seed=1,
        query_target="yes", target_protocol_id="p",
        class_choices=("no", "yes"), label_to_symbol=(("no", "A"), ("yes", "B")),
        support_targets=("no", "yes", "no"),
    )
    return render_training_example(table, episode, RenderingConfig())


SCHEMA = TableSchema(
    table_id="t", target_name="churn", class_choices=("no", "yes"),
    columns=(("age", "number"), ("plan: tier", "text"), ("vip", "boolean")),
)

GOOD = (
    "Table: Customer accounts of a subscription service.\n"
    "Columns:\n"
    "- age: customer age in years\n"
    "- plan: tier: subscription tier code\n"
    "- vip: whether the account has VIP status\n"
    "Target: whether the customer cancelled (yes) or stayed (no)"
)


def test_schema_is_read_from_the_rendered_prompt_in_canonical_column_order():
    assert schema_from_example(_example()) == SCHEMA


def test_request_carries_schema_only_and_never_rows_or_a_dataset_name():
    request = build_card_request(SCHEMA, model="gemini-3.8-flash", temperature=0.0,
                                 max_completion_tokens=512, extra={"reasoning_effort": "low"})
    content = request["messages"][0]["content"]
    assert "age" in content and "plan: tier" in content and "churn" in content
    assert '"no"' in content and '"yes"' in content
    assert "31" not in content and "47" not in content
    assert request["temperature"] == 0.0 and request["reasoning_effort"] == "low"
    assert "seed" not in request
    retry = build_card_request(SCHEMA, model="m", temperature=0.0, max_completion_tokens=512,
                               extra=None, rejection_reason="mentions a class value in a column line")
    assert "mentions a class value" in retry["messages"][0]["content"]


def test_parse_splits_column_lines_on_the_first_separator_after_the_dash():
    parsed = parse_card(GOOD, SCHEMA)
    assert parsed.columns[1] == ("plan: tier", "subscription tier code")
    assert parse_card(GOOD).columns[1] == ("plan", "tier: subscription tier code")
    assert parsed.target_line == "whether the customer cancelled (yes) or stayed (no)"
    assert render_card(parsed) == GOOD


@pytest.mark.parametrize("text", ["", "Columns:\n- age: x", "Table: a\nColumns:\n- age x\nTarget: t"])
def test_parse_refuses_a_malformed_card(text):
    with pytest.raises(ValueError):
        parse_card(text)


def test_filter_accepts_the_good_card_and_class_values_on_the_target_line_only():
    assert check_card(parse_card(GOOD, SCHEMA), SCHEMA, frozenset()) == []
    bad = GOOD.replace("- vip: whether the account has VIP status",
                       "- vip: VIP accounts are usually yes")
    reasons = check_card(parse_card(bad, SCHEMA), SCHEMA, frozenset())
    assert any("class value" in r for r in reasons) and any("usually" in r for r in reasons)


@pytest.mark.parametrize("line,needle", [
    ("- age: 60% of customers are over 40", "percentage"),
    ("- age: there are 1200 rows", "count"),
    ("- age: strongly predicts the target", "predicts"),
    ("- income: household income", "not in the schema"),
    ("- age: as in the adult census dataset", "dataset name"),
])
def test_filter_refuses_each_forbidden_pattern(line, needle):
    text = GOOD.replace("- age: customer age in years", line)
    reasons = check_card(parse_card(text, SCHEMA), SCHEMA, frozenset({"adult census"}))
    assert any(needle in r for r in reasons), reasons


def test_truncation_cuts_at_a_complete_line():
    parsed = parse_card(GOOD, SCHEMA)
    counter = lambda text: len(text.split())  # words stand in for tokens
    cut, truncated = truncate_card(parsed, counter, cap=25)
    assert truncated
    text = render_card(cut)
    assert counter(text) <= 25 and len(cut.columns) == 1
    assert text.endswith("Target: whether the customer cancelled (yes) or stayed (no)")
    assert all(line.startswith("- ") and ": " in line for line in text.splitlines()[2:-1])
    same, flag = truncate_card(parsed, counter, cap=1000)
    assert not flag and same == parsed


def _card(table_id, text, **overrides):
    fields = dict(table_id=table_id, text=text, token_count=40, accepted=True, truncated=False,
                  fallback=False, reasons=(), request_sha256="r", response_sha256="s")
    fields.update(overrides)
    return TableCard(**fields)


def test_manifest_round_trips_and_its_id_follows_card_text(tmp_path):
    card = _card("t", GOOD)
    other = _card("u", "", token_count=0, accepted=False, fallback=True, reasons=("rejected twice",))
    manifest = TableCardManifest(header={"instruction_version": "table-card-v1", "model": "m"},
                                 cards={"t": card, "u": other})
    manifest.save(tmp_path / "cards.json")
    loaded = TableCardManifest.load(tmp_path / "cards.json")
    assert loaded.manifest_id == manifest.manifest_id
    assert loaded.card_for("t") == card
    with pytest.raises(KeyError):
        loaded.card_for("missing")
    changed = TableCardManifest(header=manifest.header, cards={"t": _card("t", GOOD + " x"), "u": other})
    assert changed.manifest_id != manifest.manifest_id


def test_derangement_gives_every_table_another_tables_card():
    cards = {f"t{i}": _card(f"t{i}", f"Table: {i}\nColumns:\n- a: x\nTarget: y", token_count=5) for i in range(5)}
    manifest = TableCardManifest(header={"instruction_version": "table-card-v1"}, cards=cards)
    shuffled = manifest.deranged(seed=7)
    assert set(shuffled.cards) == set(cards)
    assert all(shuffled.card_for(t).text != cards[t].text for t in cards)
    assert all(shuffled.card_for(t).table_id == t for t in cards)
    assert sorted(c.text for c in shuffled.cards.values()) == sorted(c.text for c in cards.values())
    assert shuffled.header["derived_from"] == manifest.manifest_id
    assert shuffled.manifest_id != manifest.manifest_id


def test_a_dataset_scope_derangement_moves_whole_datasets():
    cards = {f"d{i}-s{j}": _card(f"d{i}-s{j}", f"Table: {i}\nColumns:\n- a: x\nTarget: y", token_count=5)
             for i in range(4) for j in range(3)}
    manifest = TableCardManifest(header={"instruction_version": "table-card-v1", "card_scope": "dataset"},
                                 cards=cards)
    shuffled = manifest.deranged(seed=7)
    assert set(shuffled.cards) == set(cards)
    for i in range(4):
        texts = {shuffled.card_for(f"d{i}-s{j}").text for j in range(3)}
        assert len(texts) == 1 and texts != {cards[f"d{i}-s0"].text}


def test_shuffle_cli_writes_a_deranged_manifest(tmp_path):
    from tabgym.data.table_cards import main
    cards = {f"t{i}": _card(f"t{i}", f"Table: {i}\nColumns:\n- a: x\nTarget: y", token_count=5) for i in range(4)}
    TableCardManifest(header={"instruction_version": "table-card-v1"}, cards=cards).save(tmp_path / "in.json")
    assert main(["shuffle", "--manifest", str(tmp_path / "in.json"),
                 "--output", str(tmp_path / "out.json"), "--seed", "3"]) == 0
    out = TableCardManifest.load(tmp_path / "out.json")
    assert all(out.card_for(t).text != cards[t].text for t in cards)


WIDE = TableSchema(
    table_id="w", target_name="repeater", class_choices=("0", "1"),
    columns=(("never_bought_brand", "number"), ("offervalue", "number"), ("total_spend", "number")),
)


def test_forbidden_words_inside_column_names_are_not_counted():
    text = ("Table: Offers.\nColumns:\n- never_bought_brand: flag for no prior brand purchase\n"
            "- offervalue: discount value\nTarget: redeemed (1) or not (0)")
    assert check_card(parse_card(text, WIDE), WIDE, frozenset()) == []


def test_short_or_common_dataset_names_do_not_block_and_long_ones_match_whole_phrases():
    from tabgym.data.table_cards import blocked_name_set
    blocked = blocked_name_set(["mic", "churn", "vehicles", "acquire_valued_shoppers_challenge", "sdss_17"])
    assert "mic" not in blocked and "churn" not in blocked and "vehicles" not in blocked
    text = ("Table: Microphone recordings of vehicles with churn.\nColumns:\n- offervalue: value\n"
            "Target: redeemed (1) or not (0)")
    assert check_card(parse_card(text, WIDE), WIDE, blocked) == []
    named = text.replace("Microphone recordings", "The acquire valued shoppers challenge data")
    assert any("dataset name" in r for r in check_card(parse_card(named, WIDE), WIDE, blocked))


def test_a_unit_called_percent_is_fine_but_a_numeric_percentage_is_not():
    ok = "Table: Air.\nColumns:\n- offervalue: relative humidity in percent\nTarget: redeemed (1) or not (0)"
    assert check_card(parse_card(ok, WIDE), WIDE, frozenset()) == []
    bad = ok.replace("relative humidity in percent", "about 40% of readings")
    assert any("percentage" in r for r in check_card(parse_card(bad, WIDE), WIDE, frozenset()))


def test_instruction_asks_wide_tables_for_a_subset_and_never_ranges():
    from tabgym.data.table_cards import CARD_INSTRUCTION_VERSION, card_instruction
    assert CARD_INSTRUCTION_VERSION == "table-card-v2"
    text = card_instruction(WIDE)
    assert "exactly as given" in text and "range" in text.lower() and "12 words" in text


def test_quoted_column_names_match_the_schema():
    text = ('Table: Offers.\nColumns:\n- "never_bought_brand": flag for no prior brand purchase\n'
            "- 'offervalue': discount value\nTarget: redeemed (1) or not (0)")
    parsed = parse_card(text, WIDE)
    assert [name for name, _ in parsed.columns] == ["never_bought_brand", "offervalue"]
    assert check_card(parsed, WIDE, frozenset()) == []


def test_unknown_column_lines_are_dropped_rather_than_failing_the_card():
    from tabgym.data.table_cards import drop_unknown_columns
    text = ("Table: Offers.\nColumns:\n- offervalue: discount value\n- has_bought_brand_30: invented\n"
            "Target: redeemed (1) or not (0)")
    parsed, dropped = drop_unknown_columns(parse_card(text, WIDE), WIDE)
    assert dropped == ("has_bought_brand_30",)
    assert [name for name, _ in parsed.columns] == ["offervalue"]
    assert check_card(parsed, WIDE, frozenset()) == []


def test_v3_gives_a_regression_table_a_regression_prompt_and_keeps_classification():
    from tabgym.data.table_cards import card_instruction
    regression = TableSchema(table_id="r", target_name="Energy", class_choices=(),
                             columns=(("load", "number"),))
    v2, v3 = card_instruction(regression), card_instruction(regression, version="table-card-v3")
    assert "classification dataset" in v2 and "Allowed target values: \n" in v2
    assert "regression dataset" in v3 and "classification" not in v3 and "Allowed target values" not in v3
    assert 'Target column: "Energy"' in v3 and "The target is a number." in v3
    assert card_instruction(WIDE, version="table-card-v3") == card_instruction(WIDE)
    with pytest.raises(ValueError):
        card_instruction(WIDE, version="table-card-v9")


def test_merged_takes_each_task_from_the_first_manifest_that_holds_it():
    def card(table_id, text):
        return TableCard(table_id=table_id, text=text, token_count=1, accepted=True, truncated=False,
                         fallback=False, reasons=(), request_sha256="", response_sha256="")
    header = {"teacher_model": "w", "card_tokens": 512, "instruction_version": "table-card-v3"}
    native = TableCardManifest(header=header, cards={"a-f0": card("a-f0", "A"), "r-f0": card("r-f0", "R")})
    binned = TableCardManifest(header=header, cards={"r-q4-f0": card("r-q4-f0", "Q")})
    merged = TableCardManifest.merged([native, binned], ["a-f0", "r-q4-f0"])
    assert {t: c.text for t, c in merged.cards.items()} == {"a-f0": "A", "r-q4-f0": "Q"}
    assert merged.header["merged_from"] == [native.manifest_id, binned.manifest_id]
    with pytest.raises(ValueError, match="no manifest"):
        TableCardManifest.merged([native], ["r-q4-f0"])
    other = TableCardManifest(header={**header, "teacher_model": "x"}, cards={})
    with pytest.raises(ValueError, match="differ"):
        TableCardManifest.merged([native, other], ["a-f0"])
