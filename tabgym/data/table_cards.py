"""Schema-only table cards: generation inputs, parsing, filtering and the frozen manifest.

A card is a short description of what a table's columns and target mean,
written once per table by a teacher model that sees the schema alone: column
names, column kinds, the target name and the allowed class values. All of that
is already in the student's prompt, so the card adds the teacher's prior and no
data. The renderer prints it in place of the generic task line.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from collections.abc import Callable

from tabgym.core.artifacts import read_json, write_json_atomic
from tabgym.core.ids import stable_id
from tabgym.post_training.records import RenderedTrainingExample

#: The default instruction, so the existing card configs keep their job ids.
#: A config can set table-card-v3, which gives a regression table (no class
#: values) a regression prompt. A classification prompt is the same in v2 and v3.
CARD_INSTRUCTION_VERSION = "table-card-v2"
CARD_INSTRUCTION_VERSIONS = ("table-card-v2", "table-card-v3")
GENERIC_TASK_LINE = "A tabular prediction task drawn from web tables."

#: Words refused anywhere in a card. They are how a model states a frequency or
#: a feature-target relationship, which a schema-only card must not contain.
FORBIDDEN_WORDS = ("always", "never", "most", "usually", "correlate", "correlates",
                   "predict", "predicts", "indicates", "associated")
_PERCENT = re.compile(r"\d+(\.\d+)?\s*(%|percent\b)", re.IGNORECASE)
_COUNT = re.compile(
    r"\b\d{2,}\b\s+(rows?|records?|samples?|cases?|customers?|entries|examples?|observations?)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z]+")
_ROW_LINE = re.compile(r'^- (".*?"): (.*)$')
#: The split suffix of a suite table id: BeyondArena `-s<n>`, STRABLE and MulTaBench `-f<n>`.
_SPLIT_SUFFIX = re.compile(r"-[sf]\d+$")
_TASK_LINE = re.compile(r'^Task: predict (".*?") for the query row\.$', re.MULTILINE)


@dataclass(frozen=True)
class TableSchema:
    table_id: str
    target_name: str
    class_choices: tuple[str, ...]
    #: (column name, kind) in the table's canonical order; kind is number, text,
    #: boolean or unknown (every rendered cell was missing).
    columns: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ParsedCard:
    table_line: str
    columns: tuple[tuple[str, str], ...]
    target_line: str


@dataclass(frozen=True)
class TableCard:
    table_id: str
    text: str
    token_count: int
    accepted: bool
    truncated: bool
    fallback: bool
    reasons: tuple[str, ...]
    request_sha256: str
    response_sha256: str


def _cell_kind(rendered: str) -> str:
    if rendered == "<MISSING>":
        return "missing"
    if rendered in ("true", "false"):
        return "boolean"
    if rendered.startswith('"'):
        return "text"
    return "number"


def _kind_sets(example: RenderedTrainingExample) -> dict[str, set[str]]:
    kinds: dict[str, set[str]] = {name: set() for name in example.source_episode.feature_ids}
    for line in example.prompt.splitlines():
        match = _ROW_LINE.match(line)
        if match is None:
            continue
        name = json.loads(match.group(1))
        if name in kinds:
            kinds[name].add(_cell_kind(match.group(2)))
    return kinds


def _kind_of(seen: set[str]) -> str:
    seen = seen - {"missing"}
    if not seen:
        return "unknown"
    if seen == {"boolean"}:
        return "boolean"
    if "text" in seen:
        return "text"
    return "number"


def _target_name(example: RenderedTrainingExample) -> str:
    target_match = _TASK_LINE.search(example.prompt)
    if target_match is None:
        raise ValueError("prompt has no task line; cannot read the target name")
    return json.loads(target_match.group(1))


def schema_from_example(example: RenderedTrainingExample) -> TableSchema:
    """Read the schema off a rendered prompt: names, kinds, target, classes.

    Kinds come from how the renderer printed the cells (quoted is text, bare is
    a number, true/false is boolean), taken over every row in the prompt. The
    feature order is sorted so one table gets one schema whatever permutation
    its episode used.
    """

    episode = example.source_episode
    kinds = _kind_sets(example)
    return TableSchema(
        table_id=episode.table_id,
        target_name=_target_name(example),
        class_choices=tuple(episode.class_choices),
        columns=tuple((name, _kind_of(kinds[name])) for name in sorted(episode.feature_ids)),
    )


def card_group(table_id: str) -> str:
    """The dataset of a task: its table id without the split suffix."""

    return _SPLIT_SUFFIX.sub("", table_id)


def schema_from_examples(group: str, examples: list[RenderedTrainingExample]) -> TableSchema:
    """One schema for all tasks of one dataset, read off every prompt of every task.

    A column's kind joins the cells of all prompts, so a column that one
    episode shows only as missing still gets the kind that the other episodes
    show. The class order is that of the first task by table id. The tasks
    must agree on the target, the class set and the column names.
    """

    examples = sorted(examples, key=lambda e: e.source_episode.table_id)
    first = examples[0].source_episode
    target = _target_name(examples[0])
    kinds: dict[str, set[str]] = {name: set() for name in first.feature_ids}
    for example in examples:
        episode = example.source_episode
        if (_target_name(example) != target or set(episode.class_choices) != set(first.class_choices)
                or set(episode.feature_ids) != set(first.feature_ids)):
            raise ValueError(f"{episode.table_id} and {first.table_id} share the dataset {group} "
                             "but differ in target, classes or columns")
        for name, seen in _kind_sets(example).items():
            kinds[name] |= seen
    return TableSchema(
        table_id=group,
        target_name=target,
        class_choices=tuple(first.class_choices),
        columns=tuple((name, _kind_of(kinds[name])) for name in sorted(first.feature_ids)),
    )


#: Appended for a writer that thinks before it answers. Without it a 9B at
#: temperature 0 spends 7-24k reasoning tokens checking the rules, which the
#: filter checks anyway.
SHORT_THINKING_NOTE = (
    "Think briefly about what the table and the target likely mean. Do not "
    "check the rules while you think; they are checked automatically after you answer."
)


def card_instruction(schema: TableSchema, rejection_reason: str | None = None,
                     note: str | None = None, version: str = CARD_INSTRUCTION_VERSION) -> str:
    """The writer's instruction for one schema.

    Under table-card-v2 every table gets the classification prompt, and a
    regression table shows an empty list of allowed values. Under
    table-card-v3 a table with no class values gets the regression prompt,
    which says that the target is a number.
    """

    if version not in CARD_INSTRUCTION_VERSIONS:
        raise ValueError(f"unknown card instruction version {version!r}")
    columns = "\n".join(f"- {json.dumps(name, ensure_ascii=False)} ({kind})" for name, kind in schema.columns)
    target = json.dumps(schema.target_name, ensure_ascii=False)
    if version != "table-card-v2" and not schema.class_choices:
        header = (
            "You are documenting the schema of a tabular regression dataset. You see "
            "only the column names, each column's kind and the target column name. "
            "The target is a number. You see no rows.\n\n"
            f"Target column: {target}\n"
            "Target values: numbers\n"
        )
        target_format = "Target: <what the numeric target represents, with units if the name implies them, one sentence>\n\n"
    else:
        classes = ", ".join(json.dumps(value, ensure_ascii=False) for value in schema.class_choices)
        header = (
            "You are documenting the schema of a tabular classification dataset. You see "
            "only the column names, each column's kind, the target column name and the "
            "allowed target values. You see no rows.\n\n"
            f"Target column: {target}\n"
            f"Allowed target values: {classes}\n"
        )
        target_format = "Target: <what the target represents and what each allowed value means, one sentence>\n\n"
    text = (
        header +
        f"Feature columns:\n{columns}\n\n"
        "Write a short description of what this table and its columns most likely "
        "mean. Hedge when a name is cryptic. Use exactly this format and nothing else:\n\n"
        "Table: <one sentence on what the table is about>\n"
        "Columns:\n"
        "- <column name exactly as given>: <what it likely measures, with units or encodings if the name implies them>\n"
        "(one line per feature column, in the order given, at most 12 words after the colon)\n"
        + target_format +
        "Rules: one column per line, the name copied exactly as given; never write a "
        "range or a group of columns on one line. If there are more than 20 feature "
        "columns, describe only the 20 whose meaning is clearest and omit the rest. "
        "Do not say which columns relate to the target or how. Do not state any "
        "frequency, count or percentage. Do not refer to rows or examples. Do not name "
        "or guess a known dataset. Do not use the words always, never, most, usually, "
        "correlate, predict, indicates or associated. Mention a target value only on "
        "the Target line."
    )
    if note:
        text += f"\n\n{note}"
    if rejection_reason:
        text += (f"\n\nYour previous answer was rejected: {rejection_reason}. "
                 "Write a new one that follows the rules.")
    return text


def build_card_request(schema: TableSchema, *, model: str, temperature: float,
                       max_completion_tokens: int, extra: dict | None,
                       rejection_reason: str | None = None, note: str | None = None,
                       version: str = CARD_INSTRUCTION_VERSION) -> dict:
    request = {
        "model": model,
        "messages": [{"role": "user", "content": card_instruction(schema, rejection_reason, note, version)}],
        "temperature": temperature,
        "max_tokens": max_completion_tokens,
    }
    if extra:
        request.update(extra)
    return request


def _unquote(name: str) -> str:
    stripped = name.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'`":
        return stripped[1:-1]
    return stripped


def _split_column_line(body: str, names: tuple[str, ...]) -> tuple[str, str]:
    # A schema name may itself contain ": ", so known names are tried first,
    # longest first, with or without the quotes the instruction shows them in;
    # the first separator is the fallback for an unknown name.
    for name in sorted(names, key=len, reverse=True):
        for written in (name, f'"{name}"', f"'{name}'", f"`{name}`"):
            if body.startswith(written + ": "):
                return name, body[len(written) + 2:].strip()
    name, meaning = body.split(": ", 1)
    return _unquote(name), meaning.strip()


def parse_card(text: str, schema: TableSchema | None = None) -> ParsedCard:
    lines = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) < 3 or not lines[0].startswith("Table: ") or lines[1] != "Columns:" \
            or not lines[-1].startswith("Target: "):
        raise ValueError("card must be 'Table: ...', 'Columns:', column lines, 'Target: ...'")
    names = tuple(name for name, _ in schema.columns) if schema is not None else ()
    columns = []
    for line in lines[2:-1]:
        if not line.startswith("- ") or ": " not in line[2:]:
            raise ValueError(f"malformed column line: {line!r}")
        columns.append(_split_column_line(line[2:], names))
    return ParsedCard(table_line=lines[0][len("Table: "):].strip(), columns=tuple(columns),
                      target_line=lines[-1][len("Target: "):].strip())


def drop_unknown_columns(parsed: ParsedCard, schema: TableSchema) -> tuple[ParsedCard, tuple[str, ...]]:
    """Remove column lines whose name is not in the schema; returns the dropped names.

    A teacher that invents a column variant has not leaked anything, so the
    card keeps its other lines and the manifest records what was dropped.
    """

    names = {name for name, _ in schema.columns}
    kept = tuple(column for column in parsed.columns if column[0] in names)
    dropped = tuple(name for name, _ in parsed.columns if name not in names)
    return replace(parsed, columns=kept), dropped


def render_card(parsed: ParsedCard) -> str:
    lines = [f"Table: {parsed.table_line}", "Columns:"]
    lines += [f"- {name}: {meaning}" for name, meaning in parsed.columns]
    lines.append(f"Target: {parsed.target_line}")
    return "\n".join(lines)


def check_card(parsed: ParsedCard, schema: TableSchema, blocked_names: frozenset[str]) -> list[str]:
    """Rejection reasons for a parsed card; an empty list accepts it."""

    reasons: list[str] = []
    names = {name for name, _ in schema.columns}
    for name, _ in parsed.columns:
        if name not in names:
            reasons.append(f"column {name!r} is not in the schema")
    # Column names are the schema's own words and are never judged; the prose
    # around them is.
    outside_target = (parsed.table_line + "\n" + "\n".join(m for _, m in parsed.columns)).lower()
    prose = outside_target + "\n" + parsed.target_line.lower()
    words = set(_WORD.findall(prose))
    reasons.extend(f"uses the forbidden word {word!r}" for word in FORBIDDEN_WORDS if word in words)
    if _PERCENT.search(prose):
        reasons.append("states a percentage")
    if _COUNT.search(prose):
        reasons.append("states a count")
    for value in schema.class_choices:
        token = value.lower()
        if len(token) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", outside_target):
            reasons.append(f"mentions the class value {value!r} outside the Target line")
    for name in blocked_names:
        if re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", prose):
            reasons.append(f"mentions the dataset name {name!r}")
    return reasons


def blocked_name_set(names) -> frozenset[str]:
    """Dataset names worth refusing inside a card.

    A suite name is matched as a whole phrase in the card's prose, in both its
    underscore and space spellings. A single word under ten characters is left
    out: "mic", "churn" or "vehicles" are ordinary words a legitimate card uses.
    """

    blocked: set[str] = set()
    for name in names:
        lowered = str(name).lower().strip()
        if len(lowered) < 10 and not re.search(r"[_\- ]", lowered):
            continue
        blocked.add(lowered)
        blocked.add(re.sub(r"[_-]+", " ", lowered))
    return frozenset(blocked)


def truncate_card(parsed: ParsedCard, token_counter: Callable[[str], int], cap: int) -> tuple[ParsedCard, bool]:
    """Drop trailing column lines until the card fits; the Target line always stays."""

    if token_counter(render_card(parsed)) <= cap:
        return parsed, False
    columns = list(parsed.columns)
    while columns:
        columns.pop()
        candidate = replace(parsed, columns=tuple(columns))
        if token_counter(render_card(candidate)) <= cap:
            return candidate, True
    return replace(parsed, columns=()), True


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass
class TableCardManifest:
    header: dict
    cards: dict[str, TableCard]

    @property
    def manifest_id(self) -> str:
        return stable_id("table-cards", {
            "header": self.header,
            "cards": [(card.table_id, card.text, card.fallback) for card in
                      sorted(self.cards.values(), key=lambda c: c.table_id)],
        })

    def card_for(self, table_id: str) -> TableCard:
        return self.cards[table_id]

    def save(self, path: str | Path) -> None:
        write_json_atomic(path, {
            "format_version": "table-cards-v1",
            "manifest_id": self.manifest_id,
            "header": self.header,
            "cards": [asdict(card) for card in sorted(self.cards.values(), key=lambda c: c.table_id)],
        })

    @classmethod
    def load(cls, path: str | Path) -> TableCardManifest:
        payload = read_json(path)
        cards = {row["table_id"]: TableCard(**{**row, "reasons": tuple(row["reasons"])})
                 for row in payload["cards"]}
        manifest = cls(header=payload["header"], cards=cards)
        if manifest.manifest_id != payload["manifest_id"]:
            raise ValueError(f"{path}: recorded manifest id does not match its cards")
        return manifest

    def deranged(self, seed: int) -> TableCardManifest:
        """Every table gets another table's card; the null arm's manifest."""

        # A manifest with one card per dataset deranges datasets, so no task
        # gets the card of another task of its own dataset.
        by_dataset = self.header.get("card_scope") == "dataset"
        key = card_group if by_dataset else (lambda table_id: table_id)
        members: dict[str, list[str]] = {}
        for table_id in sorted(self.cards):
            members.setdefault(key(table_id), []).append(table_id)
        ids = sorted(members)
        if len(ids) < 2:
            raise ValueError("a derangement needs at least two tables")
        rng = random.Random(seed)
        order = ids[:]
        while True:
            rng.shuffle(order)
            if all(a != b for a, b in zip(ids, order)):
                break
        cards = {target: replace(self.cards[members[source][0]], table_id=target)
                 for group, source in zip(ids, order) for target in members[group]}
        header = {**self.header, "derived_from": self.manifest_id, "derangement_seed": seed}
        return TableCardManifest(header=header, cards=cards)

    @classmethod
    def merged(cls, sources: list[TableCardManifest], table_ids: list[str]) -> TableCardManifest:
        """One manifest for a corpus whose tasks come from several card jobs.

        Each task takes its card from the first source that holds it. The
        multabench-full corpus, for example, takes its native tasks from the
        MulTaBench cards and its binned tasks from the binned cards. The
        sources must come from one writer, cap and instruction.
        """

        keys = ("teacher_model", "card_tokens", "instruction_version", "writer_target_name_map_id")
        if len({tuple(m.header.get(k) for k in keys) for m in sources}) != 1:
            raise ValueError("the manifests to merge differ in writer, cap or instruction")
        cards = {}
        for table_id in table_ids:
            source = next((m for m in sources if table_id in m.cards), None)
            if source is None:
                raise ValueError(f"no manifest has a card for {table_id}")
            cards[table_id] = source.cards[table_id]
        header = {**sources[0].header, "merged_from": [m.manifest_id for m in sources]}
        return cls(header=header, cards=cards)

    def with_target_lines(self, lines: dict[str, dict[str, str]], lines_id: str, map_id: str,
                          source: str, count_tokens: Callable[[str], int]) -> TableCardManifest:
        """Replace each card's Target line with its rewrite that names the real target.

        The suite cards were written from prompts that called every target
        "target" and every table a classification table, so the Target lines
        name no target and some call a regression target a category.
        `lines[family][old line]` is the reviewed rewrite of each line
        (reference/card_target_lines.json), which names the upstream target
        and keeps the writer's wording where it holds. The Table and Columns
        lines do not change. `source` is the portable path of this manifest,
        which the target-name rerender reads to find the card text that it
        replaces.
        """

        cards = {}
        for table_id, card in self.cards.items():
            if not card.fallback:
                head, _, old = card.text.rpartition("\n")
                text = head + "\n" + lines[_SPLIT_SUFFIX.sub("", table_id)][old]
                card = replace(card, text=text, token_count=count_tokens(text))
            cards[table_id] = card
        header = {**self.header, "derived_from": self.manifest_id, "derived_from_manifest": source,
                  "target_name_map_id": map_id, "target_lines_id": lines_id}
        return TableCardManifest(header=header, cards=cards)


    def with_transformed_targets(self, map_id: str, source: str,
                                 count_tokens: Callable[[str], int]) -> TableCardManifest:
        """Rewrite the Target line of each card of a transformed STRABLE target.

        Upstream stores 61 STRABLE regression targets after a transform. A card
        Target line that quotes the raw name gets the transformed name and one
        sentence that says what the value is
        (`tabgym.data.target_names.transformed_target_line`). Other cards do not
        change. A manifest that already derives from another manifest (a
        real-target rewrite) keeps that source, so the target-name rerender
        replaces the card text of the plain render. Otherwise `source` is the
        portable path of this manifest. Derange the result for a null arm; do
        not apply this to a deranged manifest, whose cards name other tables.
        """

        from tabgym.data.target_names import transformed_target_line

        if self.header.get("derangement_seed") is not None:
            raise ValueError("rewrite the unshuffled manifest, then derange it")
        cards = {}
        for table_id, card in self.cards.items():
            if not card.fallback:
                head, _, old = card.text.rpartition("\n")
                new = transformed_target_line(old, _SPLIT_SUFFIX.sub("", table_id))
                if new != old:
                    text = head + "\n" + new
                    card = replace(card, text=text, token_count=count_tokens(text))
            cards[table_id] = card
        header = {**self.header, "target_name_map_id": map_id, "transformed_targets": True}
        if "derived_from_manifest" not in self.header:
            header.update(derived_from=self.manifest_id, derived_from_manifest=source)
        return TableCardManifest(header=header, cards=cards)


#: `{family: {old Target line: rewrite}}` for every suite card, with its content id.
TARGET_LINES_PATH = Path(__file__).resolve().parent / "reference" / "card_target_lines.json"


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="table card manifests")
    sub = parser.add_subparsers(dest="command", required=True)
    shuffle = sub.add_parser("shuffle", help="give every table another table's card")
    shuffle.add_argument("--manifest", required=True)
    shuffle.add_argument("--output", required=True)
    shuffle.add_argument("--seed", type=int, required=True)
    real = sub.add_parser("real-target", help="replace each Target line with its rewrite that names the real target")
    real.add_argument("--manifest", required=True)
    real.add_argument("--output", required=True)
    transformed = sub.add_parser(
        "strable-transformed",
        help="name each transformed STRABLE target as stored (target_names_strable.json) in the Target lines")
    transformed.add_argument("--manifest", required=True)
    transformed.add_argument("--output", required=True)
    merge = sub.add_parser("merge", help="one manifest for the tasks of a corpus, from several manifests")
    merge.add_argument("--manifest", action="append", required=True, help="a source manifest; repeat, first wins")
    merge.add_argument("--corpus", required=True, help="the corpus manifest.json whose tables need cards")
    merge.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "merge":
        corpus = read_json(args.corpus)
        table_ids = [t if isinstance(t, str) else t["table_id"] for t in corpus["tables"]]
        manifest = TableCardManifest.merged([TableCardManifest.load(m) for m in args.manifest], table_ids)
        manifest.save(args.output)
        print(f"{args.output}: {len(manifest.cards)} cards, manifest {manifest.manifest_id}")
        return 0
    if args.command == "strable-transformed":
        from transformers import AutoTokenizer

        from tabgym.data.target_names import STRABLE_MAP_PATH
        from tabgym.core.paths import portable_artifact_path

        source = TableCardManifest.load(args.manifest)
        tokenizer = AutoTokenizer.from_pretrained(source.header["card_tokenizer_name"],
                                                  revision=source.header["card_tokenizer_revision"])
        manifest = source.with_transformed_targets(
            json.loads(STRABLE_MAP_PATH.read_text(encoding="utf-8"))["map_id"], portable_artifact_path(args.manifest),
            lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        changed = sum(manifest.cards[t].text != card.text for t, card in source.cards.items())
        manifest.save(args.output)
        print(f"{args.output}: {changed} of {len(manifest.cards)} cards changed, manifest {manifest.manifest_id}")
        return 0
    if args.command == "real-target":
        from transformers import AutoTokenizer

        from tabgym.data.target_names import MAP_PATH
        from tabgym.core.paths import portable_artifact_path

        source = TableCardManifest.load(args.manifest)
        map_id = json.loads(MAP_PATH.read_text(encoding="utf-8"))["map_id"]
        payload = read_json(TARGET_LINES_PATH)
        if stable_id("card-target-lines", payload["lines"]) != payload["lines_id"]:
            raise ValueError(f"{TARGET_LINES_PATH}: recorded id does not match its lines")
        tokenizer = AutoTokenizer.from_pretrained(source.header["card_tokenizer_name"],
                                                  revision=source.header["card_tokenizer_revision"])
        manifest = source.with_target_lines(
            payload["lines"], payload["lines_id"], map_id, portable_artifact_path(args.manifest),
            lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        changed = sum(manifest.cards[t].text != card.text for t, card in source.cards.items())
        manifest.save(args.output)
        print(f"{args.output}: {changed} of {len(manifest.cards)} cards changed, manifest {manifest.manifest_id}")
        return 0
    manifest = TableCardManifest.load(args.manifest).deranged(args.seed)
    manifest.save(args.output)
    print(f"{args.output}: {len(manifest.cards)} cards, manifest {manifest.manifest_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
