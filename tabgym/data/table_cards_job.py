"""Generate and freeze one schema-only card per dataset (or per table) of one or more rendered corpora."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import itertools
import json
from pathlib import Path
import threading
import time
from typing import Any, ClassVar
from collections.abc import Callable

from tabgym.core.artifacts import read_json
from tabgym.data.table_cards import (
    CARD_INSTRUCTION_VERSION, TableCard, TableCardManifest, TableSchema,
    blocked_name_set, build_card_request, card_group, check_card, drop_unknown_columns, parse_card,
    render_card, schema_from_example, schema_from_examples, sha256_text, truncate_card,
)
from tabgym.core.ids import stable_id
from tabgym.core.paths import resolve_artifact_path
from tabgym.post_training.materialize import iter_rendered_examples, load_rendered_manifest
from tabgym.post_training.teacher import openai_chat_completion


#: Prefix of the reason a card carries when the endpoint, not the content,
#: failed. A rerun re-asks such tables; content rejections keep their fallback.
TRANSPORT_FAILURE_PREFIX = "teacher failed after"


@dataclass
class TableCardJobConfig:
    input_artifact_dirs: tuple[str, ...]
    output_path: str
    teacher_model: str
    #: One endpoint, or a comma-separated list of equivalent endpoints (copies
    #: of one model) that take the requests in turn. Not part of the job id.
    teacher_base_url: str
    teacher_api_key_env: str | None
    #: Suite corpus manifests whose `datasets` lists are refused inside a card.
    blocked_names_from: tuple[str, ...] = ()
    temperature: float = 0.0
    #: Gemini counts its reasoning tokens against this, so it is well above the card.
    max_completion_tokens: int = 2048
    request_timeout_seconds: float = 120.0
    #: Transport attempts per request. Rejections by the filter get one retry
    #: with the reason, independently of this.
    max_attempts: int = 2
    max_concurrency: int = 16
    card_tokens: int = 256
    card_tokenizer_name: str = "Qwen/Qwen3.5-9B"
    card_tokenizer_revision: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    teacher_extra_request: dict | None = None
    limit_tables: int | None = None
    instruction_version: str = CARD_INSTRUCTION_VERSION
    #: Text appended to the instruction (SHORT_THINKING_NOTE for a thinking writer).
    instruction_note: str | None = None
    format_version: str = "table-card-job-v1"
    #: `dataset` writes one card per dataset from the prompts of all its tasks
    #: and gives every task (split or fold) that card. Tasks of one dataset
    #: whose target, class values or columns differ (binned MulTaBench tables,
    #: whose bin edges come from each fold) get one card per distinct schema,
    #: keyed by its first task. `table` writes one card
    #: per task from its first prompt; the manifests from before 2026-10-22 use it.
    card_scope: str = "dataset"
    #: Content id of tabgym/data/reference/target_names.json. When set, the writer
    #: sees the upstream target name of each suite family in place of the stored
    #: name "target", which the suite renders show.
    writer_target_name_map_id: str = ""

    PATH_FIELDS: ClassVar[tuple[str, ...]] = ("input_artifact_dirs", "output_path", "blocked_names_from")

    def validate(self) -> None:
        if not self.input_artifact_dirs or not self.output_path or not self.teacher_model:
            raise ValueError("table card job needs input corpora, an output path and a teacher model")
        if self.card_tokens <= 0 or self.max_attempts < 1 or self.max_concurrency < 1:
            raise ValueError("card_tokens, max_attempts and max_concurrency must be positive")
        if self.card_scope not in ("dataset", "table"):
            raise ValueError(f"card_scope must be dataset or table, not {self.card_scope!r}")
        if self.temperature != 0.0:
            raise ValueError("cards are frozen artifacts; the teacher runs at temperature 0")

    @property
    def job_id(self) -> str:
        self.validate()
        return stable_id("table-card-job", {
            "teacher_model": self.teacher_model, "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens, "max_attempts": self.max_attempts,
            "card_tokens": self.card_tokens, "card_tokenizer_name": self.card_tokenizer_name,
            "card_tokenizer_revision": self.card_tokenizer_revision,
            "teacher_extra_request": self.teacher_extra_request or {},
            "limit_tables": self.limit_tables, "instruction_version": self.instruction_version,
            # Only a set note enters the id, so the existing manifests keep theirs.
            **({"instruction_note": self.instruction_note} if self.instruction_note else {}),
            **({"card_scope": self.card_scope} if self.card_scope != "table" else {}),
            **({"writer_target_name_map_id": self.writer_target_name_map_id}
               if self.writer_target_name_map_id else {}),
            "format_version": self.format_version,
        })

    @classmethod
    def from_json(cls, path: str | Path) -> TableCardJobConfig:
        payload = read_json(path)
        for field in ("input_artifact_dirs", "blocked_names_from"):
            if field in payload:
                payload[field] = tuple(resolve_artifact_path(p) for p in payload[field])
        payload["output_path"] = resolve_artifact_path(payload["output_path"])
        return cls(**payload)


def _schemas(config: TableCardJobConfig) -> tuple[dict[str, TableSchema], dict[str, list[str]]]:
    """The schema to ask about per card, and the tasks that each card goes to."""

    by_table: dict[str, TableSchema] = {}
    by_group: dict[str, list] = {}
    families: dict[str, str] = {}
    for directory in config.input_artifact_dirs:
        manifest = load_rendered_manifest(directory)
        for example in iter_rendered_examples(directory, manifest):
            table_id = example.source_episode.table_id
            families[table_id] = example.source_episode.source_family_id
            if config.card_scope == "table":
                if table_id not in by_table:
                    by_table[table_id] = schema_from_example(example)
            else:
                by_group.setdefault(card_group(table_id), []).append(example)
    if config.card_scope == "table":
        schemas, members = by_table, {t: [t] for t in by_table}
    else:
        schemas, members = {}, {}
        for group, examples in by_group.items():
            by_schema: dict[tuple, list] = {}
            for example in examples:
                by_schema.setdefault(_signature(example), []).append(example)
            for subset in by_schema.values():
                tasks = sorted({e.source_episode.table_id for e in subset})
                key = group if len(by_schema) == 1 else tasks[0]
                schemas[key] = schema_from_examples(key, subset)
                members[key] = tasks
    if config.writer_target_name_map_id:
        schemas = {key: _with_real_target(schema, families[members[key][0]], config.writer_target_name_map_id)
                   for key, schema in schemas.items()}
    ordered = dict(sorted(schemas.items()))
    if config.limit_tables is not None:
        ordered = dict(list(ordered.items())[: config.limit_tables])
    return ordered, {key: members[key] for key in ordered}


def _with_real_target(schema: TableSchema, family: str, map_id: str) -> TableSchema:
    """The schema with the family's upstream target name in place of the stored name."""

    from tabgym.data.target_names import STORED_NAME, load_target_names

    if schema.target_name != STORED_NAME:
        raise ValueError(f"{schema.table_id}: the render names the target {schema.target_name!r}, "
                         f"not {STORED_NAME!r}; it already has a real target name")
    names = load_target_names(map_id)
    if family not in names:
        raise ValueError(f"{schema.table_id}: the target-name map has no family {family!r}")
    return replace(schema, target_name=names[family])


def _signature(example) -> tuple:
    episode = example.source_episode
    return (example.prompt.split("Task: predict ", 1)[-1].split("\n", 1)[0],
            frozenset(episode.class_choices), frozenset(episode.feature_ids))


def _blocked_names(config: TableCardJobConfig) -> frozenset[str]:
    names: list[str] = []
    for path in config.blocked_names_from:
        names.extend(read_json(path).get("datasets", []))
    return blocked_name_set(names)


def _card_token_counter(config: TableCardJobConfig) -> Callable[[str], int]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.card_tokenizer_name,
                                              revision=config.card_tokenizer_revision)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _ask(teacher: Callable[[dict], dict], request: dict, attempts: int) -> dict:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return teacher(request)
        except Exception as error:  # transport or endpoint failure; retried with backoff
            last = error
            if attempt + 1 < attempts:
                time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"{TRANSPORT_FAILURE_PREFIX} {attempts} attempts: {type(last).__name__}: {last}"[:300])


def _generate_one(schema: TableSchema, config: TableCardJobConfig, teacher: Callable[[dict], dict],
                  blocked: frozenset[str], count_tokens: Callable[[str], int]) -> TableCard:
    reasons: list[str] = []
    rejection: str | None = None
    request_hash = response_hash = ""
    for _round in range(2):  # the request, then one retry carrying the rejection reason
        request = build_card_request(
            schema, model=config.teacher_model, temperature=config.temperature,
            max_completion_tokens=config.max_completion_tokens,
            extra=config.teacher_extra_request, rejection_reason=rejection,
            note=config.instruction_note, version=config.instruction_version,
        )
        request_hash = sha256_text(json.dumps(request, sort_keys=True))
        try:
            response = _ask(teacher, request, config.max_attempts)
        except RuntimeError as error:
            reasons.append(str(error))
            break
        text = response["text"] or ""
        response_hash = sha256_text(text)
        try:
            parsed = parse_card(text, schema)
        except ValueError as error:
            rejection = f"malformed card: {error}"
            reasons.append(rejection)
            continue
        parsed, dropped = drop_unknown_columns(parsed, schema)
        if dropped:
            reasons.append(f"dropped {len(dropped)} column lines not in the schema: {', '.join(dropped[:5])}")
        problems = check_card(parsed, schema, blocked)
        if problems:
            rejection = "; ".join(problems)
            reasons.append(rejection)
            continue
        parsed, truncated = truncate_card(parsed, count_tokens, config.card_tokens)
        final = render_card(parsed)
        if count_tokens(final) > config.card_tokens or not parsed.columns:
            # The Table and Target lines alone exceed the cap, or no column line
            # fits under it: there is no card at this allowance.
            reasons.append(f"card cannot keep one column line under the {config.card_tokens}-token cap")
            break
        return TableCard(table_id=schema.table_id, text=final, token_count=count_tokens(final),
                         accepted=True, truncated=truncated, fallback=False, reasons=tuple(reasons),
                         request_sha256=request_hash, response_sha256=response_hash)
    return TableCard(table_id=schema.table_id, text="", token_count=0, accepted=False, truncated=False,
                     fallback=True, reasons=tuple(reasons), request_sha256=request_hash,
                     response_sha256=response_hash)


def _transport_failure(card: TableCard) -> bool:
    return card.fallback and any(r.startswith(TRANSPORT_FAILURE_PREFIX) for r in card.reasons)


def _load_partial(path: Path, job_id: str) -> dict[str, TableCard]:
    done: dict[str, TableCard] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("job_id") != job_id:
            raise FileExistsError(f"{path} holds results of another job ({row.get('job_id')})")
        card = TableCard(**{**row["card"], "reasons": tuple(row["card"]["reasons"])})
        if _transport_failure(card):
            continue  # the endpoint failed, not the card; ask again
        done[card.table_id] = card
    return done


def _summary(config: TableCardJobConfig, manifest: TableCardManifest, output: Path) -> dict[str, Any]:
    cards = manifest.cards.values()
    return {"status": "complete", "job_id": config.job_id, "manifest_id": manifest.manifest_id,
            "tables": len(manifest.cards),
            "accepted": sum(c.accepted for c in cards),
            "fallback": sum(c.fallback for c in cards),
            "truncated": sum(c.truncated for c in cards),
            "output_path": str(output)}


def run_table_card_job(config: TableCardJobConfig, *,
                       teacher: Callable[[dict], dict] | None = None) -> dict[str, Any]:
    config.validate()
    output = Path(config.output_path)
    finished: dict[str, TableCard] = {}
    if output.exists():
        existing = TableCardManifest.load(output)
        if existing.header.get("job_id") != config.job_id:
            raise FileExistsError(f"{output} belongs to another table-card job")
        if all(not _transport_failure(c) for c in existing.cards.values()):
            return _summary(config, existing, output)
    if teacher is None:
        endpoints = itertools.cycle([u.strip() for u in config.teacher_base_url.split(",") if u.strip()])
        endpoint_lock = threading.Lock()

        def teacher(request: dict) -> dict:
            with endpoint_lock:
                base_url = next(endpoints)
            return openai_chat_completion(request, base_url=base_url,
                                          api_key_env=config.teacher_api_key_env,
                                          timeout=config.request_timeout_seconds)
    schemas, members = _schemas(config)
    if output.exists():
        # The manifest holds a copy of each card per task; resume from one per card.
        finished = {key: replace(existing.cards[tasks[0]], table_id=key) for key, tasks in members.items()
                    if tasks[0] in existing.cards and not _transport_failure(existing.cards[tasks[0]])}
    blocked = _blocked_names(config)
    count_tokens = _card_token_counter(config)
    partial_path = output.with_name(output.name + ".partial.jsonl")
    # A finished manifest whose endpoint failed for some tables asks those again.
    done = {**finished, **_load_partial(partial_path, config.job_id)}
    pending = [schema for table_id, schema in schemas.items() if table_id not in done]
    lock = threading.Lock()
    output.parent.mkdir(parents=True, exist_ok=True)

    def record(card: TableCard) -> None:
        with lock:
            done[card.table_id] = card
            with partial_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"job_id": config.job_id, "card": asdict(card)}) + "\n")

    if config.max_concurrency == 1 or len(pending) <= 1:
        for schema in pending:
            record(_generate_one(schema, config, teacher, blocked, count_tokens))
    else:
        executor = ThreadPoolExecutor(max_workers=config.max_concurrency)
        try:
            futures = [executor.submit(_generate_one, s, config, teacher, blocked, count_tokens)
                       for s in pending]
            for future in as_completed(futures):
                record(future.result())
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)

    header = {
        "job_id": config.job_id, "instruction_version": config.instruction_version,
        "instruction_note": config.instruction_note,
        "teacher_model": config.teacher_model, "temperature": config.temperature,
        "teacher_extra_request": config.teacher_extra_request or {},
        "card_tokens": config.card_tokens, "card_tokenizer_name": config.card_tokenizer_name,
        "card_tokenizer_revision": config.card_tokenizer_revision,
        "input_artifact_dirs": list(config.input_artifact_dirs),
        **({"card_scope": config.card_scope} if config.card_scope != "table" else {}),
        # Not "target_name_map_id": that header key marks a manifest whose Target
        # lines were rewritten after generation (TableCardManifest.with_target_lines).
        **({"writer_target_name_map_id": config.writer_target_name_map_id}
           if config.writer_target_name_map_id else {}),
    }
    manifest = TableCardManifest(header=header, cards={
        table_id: replace(done[key], table_id=table_id) for key in schemas for table_id in members[key]})
    manifest.save(output)
    return _summary(config, manifest, output)
