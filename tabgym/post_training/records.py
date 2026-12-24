"""Trainer-independent records with explicit scientific metadata."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import math

from dataclasses import dataclass
import re
from typing import Any, Literal, TYPE_CHECKING
from collections.abc import Iterable, Iterator

from tabgym.data.source_episodes import SourceEpisode
from tabgym.core.artifacts import forked_map
from tabgym.core.ids import stable_id
from tabgym.core.targets import ANSWER_TRANSFORMS, AnswerTransform, TaskType, parse_numeric
from tabgym.post_training.rewards import extract_final_answer

if TYPE_CHECKING:
    # tabgym.prompting imports tabgym.post_training.records (for ANSWER_MARKER and
    # friends), so importing tabgym.prompting.prompt_format at module level here
    # would be circular. The type is only needed for annotations; the default
    # formatter is resolved lazily where it is used.
    from tabgym.prompting.prompt_format import PromptFormatter


#: Where a direct prompt stops and the completion begins. Training and
#: evaluation share this marker so the tokens scored at evaluation are exactly
#: the tokens trained on. Evaluation must not append it a second time.
ANSWER_MARKER = "\nAnswer:"
#: Where a CoT prompt stops. The completion is a rationale followed by exactly
#: one `Answer: <symbol>` line, so the reward grammar and the SFT target agree.
REASONING_MARKER = "\nReasoning:"

GRPORolloutMode = Literal["direct", "reasoning"]

_ROLLOUT_MARKERS: dict[str, str] = {"direct": ANSWER_MARKER, "reasoning": REASONING_MARKER}


def require_prompt_ending(prompt: str, target: str, *, purpose: str) -> None:
    """Refuse a prompt whose ending does not match the supervision or rollout target.

    A direct completion after a `Reasoning:` ending trains the symbol as a
    rationale; a rationale after an `Answer:` ending asks the model to reason
    where it was trained to answer. Neither raises anywhere downstream, so the
    projection has to.
    """

    from tabgym.prompting.csv_template import is_csv_prompt  # here: tabgym.prompting imports this module

    marker = _ROLLOUT_MARKERS[target]
    if target == "direct" and is_csv_prompt(prompt):
        return  # a CSV prompt ends at the comma before the query answer (tabgym.prompting.csv_template)
    if not prompt.endswith(marker):
        raise ValueError(
            f"{purpose} {target!r} requires a prompt that ends at {marker!r}; "
            f"this prompt ends {prompt[-24:]!r}"
        )


def grpo_prompt(prompt: str, rollout_mode: GRPORolloutMode) -> str:
    """The rollout prompt for a mode is the rendered prompt itself.

    The query marker already fixes the output grammar the parent was trained on,
    so nothing is prepended: SFT, GRPO rollouts and evaluation see one prompt per
    template, and the two arms differ only in that marker.
    """

    if rollout_mode not in _ROLLOUT_MARKERS:
        raise ValueError(f"unknown GRPO rollout mode: {rollout_mode}")
    require_prompt_ending(prompt, rollout_mode, purpose="GRPO rollout mode")
    return prompt


#: Depths (preceding labeled rows) that receive loss under each deployment
#: weighting: equal mass per available depth, the query's own depth included
#: when it is one of them. ``deployment_depths`` is the direct SFT study's set;
#: ``deployment_depths_128`` extends it to the k=64 and k=128 cells of the
#: k-mix corpora, where the answer mean leaves depths past 32 a few percent
#: of the loss.
DEPLOYMENT_DEPTH_SETS = {
    "deployment_depths": (4, 8, 16, 32),
    "deployment_depths_128": (4, 8, 16, 32, 64, 128),
}
ANSWER_WEIGHTINGS = ("token_mean", "answer_mean", *DEPLOYMENT_DEPTH_SETS)


@dataclass(frozen=True)
class SFTRecord:
    episode_id: str
    prompt: str
    completion: str
    task_type: TaskType
    #: Character intervals inside ``prompt`` whose answer text receives loss in
    #: row-causal SFT. The final completion is always supervised.
    supervised_prompt_spans: tuple[tuple[int, int], ...] = ()
    answer_weighting: str = "token_mean"
    #: Number of latent placeholder positions inserted before the completion.
    latent_steps: int = 0
    #: True for a record of a latent curriculum stage. Its tokenized row has a
    #: latent mask, also at stage 0 with no latent position. The mask sends
    #: the row to the training forward of the latent wrapper.
    latent: bool = False

    def as_trl_row(self) -> dict[str, Any]:
        if not self.episode_id or not self.prompt or not self.completion:
            raise ValueError("SFT records require episode_id, prompt, and completion")
        return {
            "episode_id": self.episode_id,
            "prompt": self.prompt,
            "completion": self.completion,
            "task_type": self.task_type.value,
        }

    def tokenized(
        self, tokenizer: Any, max_length: int, formatter: PromptFormatter | None = None,
    ) -> dict[str, Any]:
        """Tokenize once and retain loss only on declared answer spans.

        Offset mappings are used on the complete prompt+completion string so
        tokenization is identical to inference; tokenizing pieces separately can
        change BPE boundaries around the answer marker. ``formatter`` decides
        whether the prompt is fed as rendered or wrapped in the model's chat
        template; the supervised spans move with it. ``None`` means plain mode.
        """

        if formatter is None:
            from tabgym.prompting.prompt_format import PLAIN_FORMATTER

            formatter = PLAIN_FORMATTER
        self.as_trl_row()
        eos_token = tokenizer.eos_token
        if not eos_token:
            raise ValueError("SFT answer-only tokenization requires an EOS token")
        prompt_text = formatter.wrap(self.prompt)
        # The chat template is applied once; the offset is where the rendered
        # prompt sits inside the wrapped text (0 in plain mode).
        offset = prompt_text.index(self.prompt)
        completion = formatter.continuation(self.completion)
        text = prompt_text + completion
        if text.endswith(eos_token):
            eos_start = len(text) - len(eos_token)
        else:
            eos_start = len(text)
            text += eos_token
        encoded = tokenizer(
            text,
            add_special_tokens=formatter.add_special_tokens,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")
        completion_span = (len(prompt_text), eos_start)
        eos_span = (eos_start, len(text))
        shifted = tuple((start + offset, end + offset) for start, end in self.supervised_prompt_spans)
        spans = (*shifted, completion_span, eos_span)
        labels = [-100] * len(encoded["input_ids"])
        covered_spans = [False] * len(spans)
        token_spans = [-1] * len(labels)
        # The spans are sorted and disjoint, so the only span that can contain
        # a token is the last one that starts at or before the token.
        span_starts = [span_start for span_start, _ in spans]
        for index, (start, end) in enumerate(offsets):
            if start == end:
                continue
            span_index = bisect_right(span_starts, start) - 1
            # A token that merely overlaps an answer can also contain part
            # of the marker or another masked region. Only whole-contained
            # tokens satisfy the answer-only supervision contract.
            if span_index >= 0 and end <= spans[span_index][1]:
                labels[index] = encoded["input_ids"][index]
                covered_spans[span_index] = True
                token_spans[index] = span_index
        if not all(covered_spans):
            missing = [index for index, covered in enumerate(covered_spans) if not covered]
            raise ValueError(
                "SFT tokenization removed or could not isolate every supervised "
                f"answer span; missing span indices: {missing}"
            )
        encoded["labels"] = labels
        if self.answer_weighting != "token_mean":
            if self.answer_weighting not in ANSWER_WEIGHTINGS:
                raise ValueError("unknown answer weighting")
            # The EOS belongs to the query decision, so it does not get an
            # extra decision's worth of loss simply for being a second token.
            query_index = len(self.supervised_prompt_spans)
            groups = [min(i, query_index) if i >= 0 else -1 for i in token_spans]
            selected = set(range(query_index + 1))
            if self.answer_weighting in DEPLOYMENT_DEPTH_SETS:
                depths = DEPLOYMENT_DEPTH_SETS[self.answer_weighting]
                selected = {depth for depth in depths if depth <= query_index}
                if not selected:
                    selected = {query_index}
            counts = Counter(groups)
            weights = [
                1.0 / (len(selected) * counts[group]) if group in selected else 0.0
                for group in groups
            ]
            encoded["loss_weights"] = weights
            encoded["labels"] = [label if weight else -100 for label, weight in zip(labels, weights)]
        if self.latent_steps > 0 or self.latent:
            _insert_latent_positions(
                encoded, offsets, len(prompt_text), self.latent_steps, tokenizer.pad_token_id
            )
        return encoded


def _insert_latent_positions(
    encoded: dict[str, Any],
    offsets: list[tuple[int, int]],
    prompt_length: int,
    steps: int,
    pad_token_id: int | None,
) -> None:
    """Insert placeholder positions before the first completion token."""

    if pad_token_id is None:
        raise ValueError("latent placeholders need a tokenizer with a pad token")
    count = len(encoded["input_ids"])
    at = next(
        (i for i, (start, end) in enumerate(offsets) if start >= prompt_length and end > start),
        count,
    )
    fills = {"input_ids": pad_token_id, "attention_mask": 1, "labels": -100}
    if "loss_weights" in encoded:
        fills["loss_weights"] = 0.0
    for key, fill in fills.items():
        encoded[key] = encoded[key][:at] + [fill] * steps + encoded[key][at:]
    encoded["latent_mask"] = [0] * at + [1] * steps + [0] * (count - at)


@dataclass(frozen=True)
class GRPORecord:
    episode_id: str
    prompt: str
    gold_answer: str
    task_type: TaskType
    regression_scale: float | None = None

    def as_trl_row(self) -> dict[str, Any]:
        if not self.episode_id or not self.prompt or not self.gold_answer:
            raise ValueError("GRPO records require episode_id, prompt, and gold_answer")
        if self.task_type == TaskType.REGRESSION:
            if self.regression_scale is None or self.regression_scale <= 0:
                raise ValueError("regression GRPO records require a positive frozen scale")
        elif self.regression_scale is not None:
            raise ValueError("classification GRPO records cannot define regression_scale")
        return {
            "episode_id": self.episode_id,
            "prompt": self.prompt,
            "gold_answer": self.gold_answer,
            "task_type": self.task_type.value,
            "regression_scale": self.regression_scale,
        }


@dataclass(frozen=True)
class RenderedTrainingExample:
    """One rendered prompt with both possible SFT targets and GRPO metadata."""

    source_episode: SourceEpisode
    rendering_contract_id: str
    prompt: str
    direct_completion: str
    reasoning_completion: str | None = None
    #: Demonstrations actually serialized after token-budget enforcement. Equal to
    #: len(support_row_ids) when nothing was dropped.
    realized_support_count: int | None = None
    #: Support rows removed to fit the budget, in the order they were dropped.
    dropped_support_row_ids: tuple[str, ...] = ()
    prompt_token_count: int | None = None
    #: Class counts among surviving demonstrations. A class missing here means the
    #: prompt cannot support that answer, which the drop rule can cause.
    realized_support_class_counts: dict[str, int] | None = None
    #: True when the prompt exceeds the budget even with no demonstrations left.
    exceeds_budget: bool = False
    #: ``(label, answer string)`` pairs as the renderer wrote them after
    #: ``Answer:``. Under the default symbol encoding this equals the episode's
    #: ``label_to_symbol``; under the name encoding the answers are the class
    #: values (anonymized when the ``classes`` axis is on). ``None`` on records
    #: rendered before the field existed, which were all symbol-encoded.
    label_to_answer: tuple[tuple[str, str], ...] | None = None
    #: The regression answer transform of the rendering (RenderingConfig
    #: .target_transform, one of tabgym.core.targets.ANSWER_TRANSFORMS). "" on every
    #: record rendered before the field existed, which all wrote the raw target.
    #: The scorer inverts a parsed answer with it before measuring error.
    answer_transform: str = ""
    #: True when the transform's clip changed the gold answer (an epsilon-scale
    #: support under zscore, or |z| above 10 under bins100).
    answer_clipped: bool = False

    def validate(self) -> None:
        if not self.rendering_contract_id or not self.prompt or not self.direct_completion:
            raise ValueError("rendered examples require a contract, prompt, and direct completion")
        if self.answer_transform not in ANSWER_TRANSFORMS:
            raise ValueError(f"answer_transform must be one of {ANSWER_TRANSFORMS}")
        if self.answer_transform and self.source_episode.task_type != TaskType.REGRESSION:
            raise ValueError("answer_transform applies to regression records only")
        if self.label_to_answer is not None:
            answers = dict(self.label_to_answer)
            if set(answers) != set(self.source_episode.class_choices):
                raise ValueError("label_to_answer must cover exactly the episode's classes")
            if len(set(answers.values())) != len(answers):
                raise ValueError("rendered answer strings must be distinct")
        if self.source_episode.task_type == TaskType.REGRESSION:
            # The completion is the gold target written under the rendering's
            # digit rule (a five-digit corpus supervises "2158900" for
            # 2158899.2); the episode keeps the full-precision target the
            # scorer measures against, so the two agree numerically, not
            # textually.
            # The number is the completion's last token: " 2.0" in current
            # corpora, "Answer: 2.0" in records rendered under the earliest contract.
            parsed = parse_numeric(self.direct_completion.split()[-1] if self.direct_completion.split() else "")
            if not parsed.valid or parsed.value is None:
                raise ValueError("regression completion must end in one finite number")
            if self.answer_transform:
                # Compared in transformed space: the completion must be the
                # transform of the episode's gold target under the episode's own
                # support statistics (exact for a bin index, which is an integer).
                expected, _ = self.transform.forward(
                    float(self.gold_answer), loc=self.source_episode.regression_fallback,
                    scale=self.source_episode.regression_scale,
                )
                if not math.isclose(parsed.value, float(expected), rel_tol=0.05, abs_tol=1e-9):
                    raise ValueError(
                        "regression completion must be the transformed source episode's gold answer"
                    )
            # Two significant digits or more round within 5% of the target.
            elif not math.isclose(parsed.value, float(self.gold_answer), rel_tol=0.05, abs_tol=1e-9):
                raise ValueError("regression completion must round to the source episode's gold answer")
        elif not self.direct_completion.rstrip().endswith(self.gold_answer):
            raise ValueError("direct completion must end in the source episode's gold answer")
        if self.reasoning_completion is not None:
            if not self.reasoning_completion.rstrip().endswith(self.direct_completion.strip()):
                raise ValueError("reasoning completion must end in the exact direct completion")
            if extract_final_answer(self.reasoning_completion) != self.gold_answer:
                raise ValueError(
                    "reasoning completion must end in exactly one terminal "
                    "`Answer: <symbol>` line carrying the gold answer, the same "
                    "grammar the GRPO reward parses"
                )

    @property
    def answer_by_label(self) -> dict[str, str]:
        """Class label to the string that follows ``Answer:`` in this rendering."""
        if self.label_to_answer is not None:
            return dict(self.label_to_answer)
        return dict(self.source_episode.label_to_symbol)

    @property
    def answer_choices(self) -> list[str]:
        """The rendered answer strings in ``class_choices`` order, the order
        every scorer and prediction row uses."""
        mapping = self.answer_by_label
        return [mapping[label] for label in self.source_episode.class_choices]

    @property
    def gold_answer(self) -> str:
        if self.source_episode.task_type == TaskType.REGRESSION:
            return self.source_episode.query_target
        return self.answer_by_label[self.source_episode.query_target]

    @property
    def transform(self) -> AnswerTransform:
        """The answer transform of this rendering (raw for every pre-field record)."""
        return AnswerTransform(self.answer_transform)

    def invert_answer(self, parsed: float) -> float:
        """A parsed regression answer in target units."""
        source = self.source_episode
        return self.transform.invert(
            parsed, loc=source.regression_fallback, scale=source.regression_scale,
        )

    @property
    def rendered_id(self) -> str:
        self.validate()
        return self._rendered_id()

    def _rendered_id(self) -> str:
        """The id of a record that the caller validated."""

        return stable_id(
            "rendered",
            {
                "episode_id": self.source_episode.episode_id,
                "rendering_contract_id": self.rendering_contract_id,
                "prompt": self.prompt,
                "direct_completion": self.direct_completion,
                "reasoning_completion": self.reasoning_completion,
            },
        )

    def to_sft(
        self,
        supervision_target: Literal["direct", "reasoning"],
        *,
        supervise_support_answers: bool = True,
    ) -> SFTRecord:
        self.validate()
        if supervision_target == "direct":
            completion = self.direct_completion
        elif supervision_target == "reasoning":
            if self.reasoning_completion is None:
                raise ValueError("reasoning supervision requires a frozen reasoning completion")
            completion = self.reasoning_completion
        else:
            raise ValueError(f"unknown supervision target: {supervision_target}")
        require_prompt_ending(self.prompt, supervision_target, purpose="supervision target")
        # The answer of each labeled row: an `Answer: X` line, or in a CSV prompt the
        # last field of each data line. Each span is " X", the trained completion's form.
        from tabgym.prompting.csv_template import CSV_ANSWER, is_csv_prompt

        answer_line = CSV_ANSWER if is_csv_prompt(self.prompt) else re.compile(r"(?m)^Answer:( [^\r\n]+)$")
        matches = tuple(answer_line.finditer(self.prompt))
        if self.realized_support_count is not None and len(matches) != self.realized_support_count:
            raise ValueError(
                "rendered prompt answer count does not match realized support count: "
                f"found {len(matches)}, expected {self.realized_support_count}"
            )
        return SFTRecord(
            episode_id=self.source_episode.episode_id,
            prompt=self.prompt,
            completion=completion,
            task_type=self.source_episode.task_type,
            supervised_prompt_spans=(
                tuple(match.span(1) for match in matches)
                if supervise_support_answers else ()
            ),
        )

    def to_grpo(self, rollout_mode: GRPORolloutMode = "direct") -> GRPORecord:
        self.validate()
        if self.answer_transform:
            # The reward compares raw numbers against the gold target; a
            # transformed answer would score as a wrong raw number.
            raise ValueError("GRPO does not take a corpus with a regression answer transform")
        return GRPORecord(
            episode_id=self.source_episode.episode_id,
            prompt=grpo_prompt(self.prompt, rollout_mode),
            gold_answer=self.gold_answer,
            task_type=self.source_episode.task_type,
            regression_scale=self.source_episode.regression_scale,
        )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "rendered_id": self._rendered_id(),
            "source_episode": self.source_episode.to_dict(),
            "rendering_contract_id": self.rendering_contract_id,
            "prompt": self.prompt,
            "direct_completion": self.direct_completion,
            "reasoning_completion": self.reasoning_completion,
            "realized_support_count": self.realized_support_count,
            "dropped_support_row_ids": list(self.dropped_support_row_ids),
            "prompt_token_count": self.prompt_token_count,
            "realized_support_class_counts": self.realized_support_class_counts,
            "exceeds_budget": self.exceeds_budget,
            # Absent rather than null on symbol-encoded records, so a corpus
            # written before the field existed re-serializes byte-identically.
            **({"label_to_answer": [list(pair) for pair in self.label_to_answer]}
               if self.label_to_answer is not None else {}),
            # Absent on raw-answer records for the same reason.
            **({"answer_transform": self.answer_transform, "answer_clipped": self.answer_clipped}
               if self.answer_transform else {}),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RenderedTrainingExample:
        data = dict(payload)
        expected_id = data.pop("rendered_id", None)
        data["source_episode"] = SourceEpisode.from_dict(data["source_episode"])
        data["dropped_support_row_ids"] = tuple(data.get("dropped_support_row_ids", ()))
        if data.get("label_to_answer") is not None:
            data["label_to_answer"] = tuple(
                (str(label), str(answer)) for label, answer in data["label_to_answer"]
            )
        example = cls(**data)
        example.validate()
        if expected_id != example._rendered_id():
            raise ValueError("rendered training example identity mismatch")
        return example


def trl_rows(records: Iterable[SFTRecord | GRPORecord]) -> list[dict[str, Any]]:
    rows = [record.as_trl_row() for record in records]
    if not rows:
        raise ValueError("training records cannot be empty")
    episode_ids = [row["episode_id"] for row in rows]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("training records contain duplicate episode IDs")
    return rows


def to_hf_dataset(records: Iterable[SFTRecord | GRPORecord]):
    """Convert records lazily so importing the package does not require datasets."""

    from datasets import Dataset

    return Dataset.from_list(trl_rows(records))


def to_tokenized_sft_dataset(
    records: Iterable[SFTRecord], tokenizer: Any, max_length: int,
    formatter: PromptFormatter | None = None, *, drop_over_length: bool = False,
    with_corpus_index: bool = False, scratch: Any = None, prepare: Any = None,
):
    """Build a pretokenized dataset carrying TabGym's answer-only label mask.

    With ``drop_over_length``, the records are tokenized without a length cap
    and the rows longer than ``max_length`` are dropped. Without it, such a
    record raises, because truncation removes its answer spans.

    With ``with_corpus_index``, each row gets an int32 ``corpus_index`` column,
    the position of its record in ``records``. Answer distillation uses it to
    find the teacher row of the episode.

    The rows become Arrow tables one worker chunk at a time, so the process
    never holds the tokens of the whole corpus as arrays and as Arrow at one
    time. With ``scratch`` (a directory), each table goes to disk there and
    comes back memory-mapped; a corpus of 9e9 tokens (16 bytes for each token
    over the four columns) then needs disk, not 150 GB of memory. The caller
    removes the directory after it saved the dataset elsewhere.

    With ``prepare``, ``records`` holds items that ``prepare`` turns into SFT
    records, and the tokenization workers call it. The conversion of a long
    rendered prompt (its checks and the search for its answer spans) then runs
    in the workers and not in one process before them.
    """

    from pathlib import Path

    from datasets import Dataset, concatenate_datasets, load_from_disk

    import numpy as np

    records = list(records)
    if not records:
        raise ValueError("training records cannot be empty")
    cap = UNCAPPED_LENGTH if drop_over_length else max_length
    parts, seen, kept_rows = [], 0, 0
    # datasets writes a list of arrays as one Arrow list column with 32-bit
    # offsets, which overflows past 2**31 tokens. One worker chunk holds at most
    # TOKENIZE_CHUNK rows, so each part stays below that at any prompt length
    # up to 2**31 / TOKENIZE_CHUNK tokens.
    for rows in _tokenized_chunks(records, tokenizer, cap, formatter, prepare):
        if with_corpus_index:
            for offset, row in enumerate(rows):
                row["corpus_index"] = np.int32(seen + offset)
        seen += len(rows)
        if drop_over_length:
            rows = [row for row in rows if len(row["input_ids"]) <= max_length]
        if not rows:
            continue
        kept_rows += len(rows)
        part = Dataset.from_list(rows)
        del rows
        if scratch is not None:
            target = Path(scratch) / f"part-{len(parts):05d}"
            part.save_to_disk(str(target))
            part = load_from_disk(str(target))
        parts.append(part)
    if drop_over_length:
        print(f"dropped {seen - kept_rows} of {seen} episodes over {max_length} tokens", flush=True)
        if not parts:
            raise ValueError(f"every training record is over {max_length} tokens")
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


#: The tokenizer length cap when over-length rows are dropped after tokenization.
UNCAPPED_LENGTH = 10**7
#: Records per worker task and per Arrow table; below PARALLEL_MIN_RECORDS one
#: process is faster than starting a pool.
TOKENIZE_CHUNK = 2000
PARALLEL_MIN_RECORDS = 20000
_TOKENIZE_STATE: dict[str, Any] = {}


def _tokenize_slice(bounds: tuple[int, int]) -> list[dict[str, Any]]:
    state = _TOKENIZE_STATE
    prepare = state["prepare"] or (lambda item: item)
    return [_compact(prepare(item).tokenized(state["tokenizer"], state["max_length"], state["formatter"]))
            for item in state["records"][bounds[0]:bounds[1]]]


def _tokenized_chunks(records: list[Any], tokenizer: Any, max_length: int,
                      formatter: PromptFormatter | None, prepare: Any = None) -> Iterator[list[dict[str, Any]]]:
    """Tokenize in forked worker processes; yield the rows in record order, one worker chunk at a time.

    One process tokenized about 300 long episodes a second, so a million-episode
    corpus spent close to an hour here on every resume leg. The workers inherit
    the records and tokenizer through fork and return only the compact rows.
    TABGYM_TOKENIZE_WORKERS overrides the worker count (1 disables the pool).
    """

    import os

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = int(os.environ.get("TABGYM_TOKENIZE_WORKERS", min(available, 64)))
    bounds = [(start, min(start + TOKENIZE_CHUNK, len(records)))
              for start in range(0, len(records), TOKENIZE_CHUNK)]
    if workers <= 1 or len(records) < PARALLEL_MIN_RECORDS:
        convert = prepare or (lambda item: item)
        for first, end in bounds:
            yield [_compact(convert(item).tokenized(tokenizer, max_length, formatter)) for item in records[first:end]]
        return
    _TOKENIZE_STATE.update(records=records, tokenizer=tokenizer, max_length=max_length, formatter=formatter,
                           prepare=prepare)
    try:
        yield from forked_map(_tokenize_slice, bounds, workers)
    finally:
        _TOKENIZE_STATE.clear()


#: Columns of a sparse row (``_compact``): the token ids, and the positions and
#: weights of the supervised tokens. The collator rebuilds the full row.
SPARSE_ANSWER_KEYS = ("answer_positions", "answer_weights")


def _compact(encoded: Any) -> dict[str, Any]:
    """One tokenized row as int32 / float32 arrays instead of Python lists.

    A Python int in a list costs about 36 bytes, so a million pretokenized
    episodes held as lists need several hundred GB before Arrow sees them. The
    collator casts ids and labels to long and weights to float32, so the values
    it trains on are unchanged.

    A weighted row (one with ``loss_weights``) is stored sparse: the token ids
    and, for each supervised token, its position and weight. Its attention mask
    is all ones, and its label is the token id where the weight is set and -100
    elsewhere, so the collator (``expand_sparse_answers``) rebuilds the row
    exactly. The cache of the max-k corpus then holds 4 bytes for each token in
    place of 16. A row that does not have this form keeps its full columns.
    """

    import numpy as np

    row = dict(encoded)
    if "loss_weights" in row and set(row) == {"input_ids", "attention_mask", "labels", "loss_weights"}:
        ids = np.asarray(row["input_ids"], dtype=np.int32)
        labels = np.asarray(row["labels"], dtype=np.int64)
        weights = np.asarray(row["loss_weights"], dtype=np.float32)
        positions = np.flatnonzero(weights != 0)
        rebuilt = np.full(len(ids), -100, dtype=np.int64)
        rebuilt[positions] = ids[positions]
        if np.all(np.asarray(row["attention_mask"]) == 1) and np.array_equal(rebuilt, labels):
            return {"input_ids": ids, "answer_positions": positions.astype(np.int32),
                    "answer_weights": weights[positions]}
    return {key: np.asarray(value, dtype=np.float32 if key == "loss_weights" else np.int32)
            for key, value in row.items()}