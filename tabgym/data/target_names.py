"""Upstream target names for the reported suites, and the target-name rerender.

The corpus builders store every task's target column as ``target``, so the
plain renders say ``Task: predict "target" for the query row.`` The training
corpora keep the real column name. The target-name arm writes the upstream name
in that line instead (BeyondArena ``target_name``, STRABLE ``target_name``,
MulTaBench ``target``, all from the vendored task lists in
``tabgym/data/reference``). STRABLE has its own map,
``target_names_strable.json``. Upstream stores 61 STRABLE regression targets
after a transform, so that map writes the transform into the name, for example
``log(BEDS)``. The image half of MulTaBench has its own map too,
``target_names_multabench_image.json`` (families ``mt-<dataset>-img`` and
``mt-<dataset>-img-q4``), so the content id of the shared map stays the same.

The renderer budgets the body with ``target`` and then swaps the name in, so the
arm shows the demonstrations of the plain render. That makes the arm a function
of a finished plain render, and ``rerender`` writes it without a second budget
pass: it changes the task line, the token count and the contract id, and keeps
every other byte.

    python -m tabgym.data.target_names write
    python -m tabgym.data.target_names rerender --plain DIR --config ARM_RENDER_CONFIG
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from functools import lru_cache
from pathlib import Path

from tabgym.core.artifacts import write_json_atomic
from tabgym.core.ids import stable_id

REFERENCE = Path(__file__).resolve().parent / "reference"
#: The shared map. Its STRABLE names are the raw upstream column names, which
#: are wrong for the 61 regression targets that upstream transformed, so
#: ``load_target_names`` leaves out the STRABLE families of this map.
MAP_PATH = REFERENCE / "target_names.json"
#: The STRABLE map: a transformed target gets the name of its transform.
STRABLE_MAP_PATH = REFERENCE / "target_names_strable.json"
#: The map of the MulTaBench image board (``MulTaBench_image_tasks.csv``).
IMAGE_MAP_PATH = REFERENCE / "target_names_multabench_image.json"
MAP_PATHS = (MAP_PATH, STRABLE_MAP_PATH, IMAGE_MAP_PATH)
#: The forward transform of each STRABLE regression target, from upstream.
STRABLE_TRANSFORMS_PATH = REFERENCE / "STRABLE_target_transforms.json"
STRABLE_PREFIX = "st-"
TRANSFORM_NAMES = {
    "log": "log({})",
    "log1p": "log(1 + {})",
    "signed_log1p": "sign({0}) * log(1 + |{0}|)",
    "signed_log": "sign({0}) * log(|{0}|)",
    "cbrt": "cbrt({})",
    "asinh": "asinh({})",
}
#: How a card's Target line describes each transform, after the transformed name.
TRANSFORM_SENTENCES = {
    "log": "the natural log of {}",
    "log1p": "log(1 + {})",
    "signed_log1p": "sign({0}) * log(1 + |{0}|)",
    "signed_log": "sign({0}) * log(|{0}|)",
    "cbrt": "the cube root of {}",
    "asinh": "asinh({0}), the inverse hyperbolic sine of {0}",
}


@lru_cache(maxsize=1)
def strable_transforms() -> dict[str, str]:
    """``{source_family_id: transform}`` of the STRABLE targets that upstream transformed."""

    payload = json.loads(STRABLE_TRANSFORMS_PATH.read_text(encoding="utf-8"))
    return {f"{STRABLE_PREFIX}{table}": kind for table, kind in payload["transforms"].items()}


def transformed_target_line(line: str, family: str) -> str:
    """A card Target line that quotes the raw STRABLE name, rewritten for the stored target.

    The quoted raw name becomes the transformed name, and one sentence says what
    the value is. A line of a family that upstream did not transform is returned
    unchanged.
    """

    kind = strable_transforms().get(family)
    if kind is None:
        return line
    raw = build_target_names()[family]
    out = line.replace(json.dumps(raw, ensure_ascii=False), json.dumps(TRANSFORM_NAMES[kind].format(raw), ensure_ascii=False)).rstrip()
    if not out.endswith("."):
        out += "."
    return f"{out} Each value is {TRANSFORM_SENTENCES[kind].format(raw)}, not {raw} itself."


#: The name the corpus builders give every target column.
STORED_NAME = "target"


def task_line(name: str) -> str:
    return f"Task: predict {json.dumps(name, ensure_ascii=False)} for the query row."


def _rows(name: str) -> list[dict[str, str]]:
    with open(REFERENCE / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_target_names() -> dict[str, str]:
    """``{source_family_id: upstream target name}`` for BeyondArena, STRABLE and MulTaBench text.

    A binned MulTaBench family (``mt-<dataset>-q4``) keeps the name of the
    regression target that it bins.
    """

    names: dict[str, str] = {}

    def put(family: str, name: str) -> None:
        name = name.strip()
        if not name:
            raise ValueError(f"{family}: the task list has no target name")
        if names.setdefault(family, name) != name:
            raise ValueError(f"{family}: two target names, {names[family]!r} and {name!r}")

    for row in _rows("BeyondArena_tasks_metadata.csv"):
        put(f"ba-{row['dataset_name']}", row["target_name"])
    for row in _rows("STRABLE_tasks.csv"):
        put(f"st-{row['dataset']}", row["target_name"])
    for row in _rows("MulTaBench_text_tasks.csv"):
        family = f"mt-{row['slug'].removeprefix('multabench-')}"
        put(family, row["target"])
        # `--bin-regression 4` cuts the same target into quartile classes.
        if row["task_type"] == "reg":
            put(f"{family}-q4", row["target"])
    return dict(sorted(names.items()))


def build_strable_target_names() -> dict[str, str]:
    """``{source_family_id: name}`` for STRABLE, with the transform in the name.

    Upstream stores 61 regression targets after a transform (``log``,
    ``log1p``, ``cbrt``, ``asinh`` or a signed log). The prompt then shows the
    transformed value, so the name says ``log(BEDS)``, not ``BEDS``. The other
    families keep the upstream name.
    """

    payload = json.loads(STRABLE_TRANSFORMS_PATH.read_text(encoding="utf-8"))
    transforms = payload["transforms"]
    names: dict[str, str] = {}
    for row in _rows("STRABLE_tasks.csv"):
        name = row["target_name"].strip()
        if not name:
            raise ValueError(f"st-{row['dataset']}: the task list has no target name")
        kind = transforms.get(row["dataset"])
        if kind is not None and row["task"] != "regression":
            raise ValueError(f"st-{row['dataset']}: upstream transformed a {row['task']} target")
        names[f"{STRABLE_PREFIX}{row['dataset']}"] = TRANSFORM_NAMES[kind].format(name) if kind else name
    missing = {f"{STRABLE_PREFIX}{table}" for table in transforms} - set(names)
    if missing:
        raise ValueError(f"the transform list names tables that the task list does not have: {sorted(missing)}")
    return dict(sorted(names.items()))


def build_image_target_names() -> dict[str, str]:
    """``{source_family_id: upstream target name}`` for the MulTaBench image board.

    An image family is ``mt-<dataset>-img``. The board holds each regression
    table only as its 4-bin table (``mt-<dataset>-img-q4``), which keeps the
    name of the regression target that it bins.
    """

    names: dict[str, str] = {}
    for row in _rows("MulTaBench_image_tasks.csv"):
        name = row["target"].strip()
        if not name:
            raise ValueError(f"{row['slug']}: the task list has no target name")
        family = f"mt-{row['slug'].removeprefix('multabench-')}-img"
        names[f"{family}-q4" if row["task_type"] == "reg" else family] = name
    return dict(sorted(names.items()))


def target_name_map_id(names: dict[str, str]) -> str:
    return stable_id("target-names", names)


@lru_cache(maxsize=4)
def load_target_names(expected_id: str) -> dict[str, str]:
    """The vendored map with the content id ``expected_id``.

    The shared map comes back without its STRABLE families: their names are
    wrong for the transformed targets, and the STRABLE map replaces them.
    """

    found_ids = []
    for path in MAP_PATHS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = payload["names"]
        found = target_name_map_id(names)
        if found != payload["map_id"]:
            raise ValueError(f"{path} has content id {found} but records {payload['map_id']}")
        if found == expected_id:
            if path == MAP_PATH:
                names = {family: name for family, name in names.items() if not family.startswith(STRABLE_PREFIX)}
            return names
        found_ids.append(found)
    raise ValueError(f"no target-name map has content id {expected_id} (found {', '.join(found_ids)}); "
                     f"the rendering contract expects {expected_id}")


def swap_target_name(prompt: str, family: str, names: dict[str, str]) -> str:
    """Write the family's upstream target name in the task line of ``prompt``."""

    stored = task_line(STORED_NAME)
    if prompt.count(stored) != 1:
        raise ValueError(f"{family}: the prompt has {prompt.count(stored)} task lines for {STORED_NAME!r}")
    if family not in names:
        where = (STRABLE_MAP_PATH if family.startswith(STRABLE_PREFIX)
                 else IMAGE_MAP_PATH if "-img" in family else MAP_PATH).name
        raise ValueError(f"{family}: this target-name map has no name for the family; use the map in {where}")
    return prompt.replace(stored, task_line(names[family]))


def _map_names(map_id: str) -> dict[str, str]:
    """Every name of the vendored map with content id ``map_id``, STRABLE families included."""

    for path in MAP_PATHS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["map_id"] == map_id == target_name_map_id(payload["names"]):
            return payload["names"]
    raise ValueError(f"no target-name map has content id {map_id}")


def rerender(plain_dir: Path, config_path: Path, from_map_id: str = "") -> None:
    """Write the arm render of ``config_path`` from the finished plain render at ``plain_dir``.

    With ``from_map_id``, ``plain_dir`` is a render of the same arm under that
    older map, and its task lines name the old targets. This is how a card arm
    with no plain twin (the v3 self cards) moves to the STRABLE map.
    """

    from tabgym.data.pipeline import MaterializationJobConfig, build_token_counter
    from tabgym.post_training.materialize import (
        iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
    )

    config = MaterializationJobConfig.from_json(config_path)
    arm = config.rendering
    if not arm.target_name_map_id:
        raise ValueError(f"{config_path}: not a target-name render config")
    plain = replace(arm, target_name_map_id=from_map_id)
    # A card arm can read cards whose quoted "target" now holds the real name
    # (TableCardManifest.with_target_names). Its plain twin read the cards
    # that the corrected manifest came from, and each changed card is
    # replaced at the start of the prompt.
    cards = old_cards = None
    if arm.table_card_manifest:
        from tabgym.data.table_cards import TableCardManifest
        from tabgym.core.paths import resolve_artifact_path
        from tabgym.prompting.render import load_table_cards

        cards = load_table_cards(arm)
        if cards.header.get("target_name_map_id"):
            if cards.header["target_name_map_id"] != arm.target_name_map_id:
                raise ValueError(f"{config_path}: the cards name targets from another map")
            old_cards = TableCardManifest.load(resolve_artifact_path(cards.header["derived_from_manifest"]))
            seed = cards.header.get("derangement_seed")
            if seed is not None:
                # A shuffled corrected manifest is the derangement of the corrected
                # one, so its `derived_from_manifest` is the unshuffled original.
                # The plain twin read that original's derangement with the same
                # seed, and every card of the two agrees above its Target line.
                old_cards = old_cards.deranged(seed)
                if set(old_cards.cards) != set(cards.cards) or any(
                        old_cards.card_for(t).text.rpartition("\n")[0] != cards.card_for(t).text.rpartition("\n")[0]
                        for t in cards.cards):
                    raise ValueError(f"{config_path}: the shuffled cards do not derive from the plain cards")
            elif old_cards.manifest_id != cards.header["derived_from"]:
                raise ValueError(f"{config_path}: the cards' source manifest has changed")
            plain = replace(plain, table_card_manifest_id=old_cards.manifest_id)
    manifest = load_rendered_manifest(plain_dir)
    if manifest.rendering_contract_id != plain.contract_id:
        raise ValueError(
            f"{plain_dir} has contract {manifest.rendering_contract_id}; the arm's plain "
            f"twin is {plain.contract_id}"
        )
    names = load_target_names(arm.target_name_map_id)
    old_names = _map_names(from_map_id) if from_map_id else {}
    count = build_token_counter(arm)
    contract = arm.contract_id

    def examples():
        for example in iter_rendered_examples(plain_dir, manifest):
            prompt = example.prompt
            if old_cards is not None:
                table_id = example.source_episode.table_id
                old, new = old_cards.card_for(table_id), cards.card_for(table_id)
                if old.text != new.text and not old.fallback:
                    if not prompt.startswith(old.text):
                        raise ValueError(f"{table_id}: the prompt does not start with its card")
                    prompt = new.text + prompt[len(old.text):]
            family = example.source_episode.source_family_id
            if from_map_id:
                old_line = task_line(old_names[family])
                if prompt.count(old_line) != 1:
                    raise ValueError(f"{family}: the prompt has {prompt.count(old_line)} task lines for {old_names[family]!r}")
                prompt = prompt.replace(old_line, task_line(names[family]))
            else:
                prompt = swap_target_name(prompt, family, names)
            yield replace(
                example, prompt=prompt, rendering_contract_id=contract,
                prompt_token_count=count(prompt) if count is not None else example.prompt_token_count,
            )

    written = materialize_rendered_examples(
        examples(), config.rendered_output_dir,
        source_episode_manifest_id=manifest.source_episode_manifest_id,
        rendering_contract_id=contract,
        trace_manifest_id=manifest.trace_manifest_id,
        shard_size=config.shard_size,
        parent_source_episode_manifest_id=manifest.parent_source_episode_manifest_id,
    )
    print(f"{config.rendered_output_dir}: {written.example_count} examples, {written.manifest_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write", help="write the vendored maps from the task lists")
    redo = commands.add_parser("rerender", help="write a target-name render from its plain twin")
    redo.add_argument("--plain", type=Path, required=True)
    redo.add_argument("--config", type=Path, required=True)
    redo.add_argument("--from-map", default="", help="content id of the map that the --plain render used")
    args = parser.parse_args()
    if args.command == "write":
        for path, names in ((MAP_PATH, build_target_names()), (STRABLE_MAP_PATH, build_strable_target_names()),
                            (IMAGE_MAP_PATH, build_image_target_names())):
            write_json_atomic(path, {"map_id": target_name_map_id(names), "names": names})
            print(f"{path}: {len(names)} families, {target_name_map_id(names)}")
    else:
        rerender(args.plain, args.config, args.from_map)


if __name__ == "__main__":
    main()
