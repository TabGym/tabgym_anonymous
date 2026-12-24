"""Render a source episode without changing any sampling decision."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import multiprocessing
import os
from typing import Any
from collections.abc import Callable, Sequence

from tabgym.data.images import image_columns, image_ref_sha
from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable, canonical_cell
from tabgym.core.ids import stable_id
from tabgym.core.paths import resolve_artifact_path
from tabgym.core.targets import (
    ANSWER_TRANSFORMS, NUMERIC_NOTATIONS, AnswerTransform, RegressionTargetConfig, TaskType,
    render_numeric,
)
from tabgym.post_training.records import (
    ANSWER_MARKER,
    REASONING_MARKER,
    RenderedTrainingExample,
)
from tabgym.prompting.anonymize import (
    AnonymizeSpec, class_value_map, column_value_map, feature_name_map,
)


#: Natural-v2 body whose query row ends at REASONING_MARKER. The latent phase
#: trains on this prompt and fills the reasoning slot with latent thought steps.
LATENT_TEMPLATE_VERSION = "tabgym-natural-v2-latent"

#: Template versions that render the natural-v2 body (labeled examples, no `[Row]`).
NATURAL_TEMPLATE_VERSIONS = frozenset({"tabgym-natural-v2", LATENT_TEMPLATE_VERSION})

#: One header for every row, with its number: `[Row 1]` to `[Row k]` for the labeled rows and
#: `[Row k+1]` for the row to predict, and the task line names "the last row". The row to
#: predict has the format of every other row, so a prompt with k labeled rows holds, as its
#: prefixes, the prompt of each smaller k.
NUMBERED_ROW_TEMPLATE_VERSION = "tabgym-rows-v4"
#: The CSV template (tabgym.prompting.csv_template).
from tabgym.prompting.csv_template import CSV_TEMPLATE_VERSION  # noqa: E402

#: Prompt contracts the renderer actually implements. A version outside this set
#: is refused rather than silently rendered as the newest one.
SUPPORTED_TEMPLATE_VERSIONS = frozenset({
    "tabgym-natural-v2",
    "tabgym-row-causal-v3",
    # Row-causal support rows, but the query row ends at REASONING_MARKER and the
    # completion is a rationale plus one terminal `Answer: <symbol>` line. The
    # CoT arm of the 2x2 renders, trains and rolls out under this contract.
    "tabgym-row-causal-cot-v1",
    LATENT_TEMPLATE_VERSION,
    NUMBERED_ROW_TEMPLATE_VERSION,
    # The rows of a natural-v2 prompt as one CSV table. Its prompts come from
    # natural-v2 prompts by text (tabgym.prompting.csv_template); the renderer
    # refuses to write it (render_training_example).
    CSV_TEMPLATE_VERSION,
})

#: Template versions whose query row ends at the reasoning marker.
REASONING_TEMPLATE_VERSIONS = frozenset({"tabgym-row-causal-cot-v1", LATENT_TEMPLATE_VERSION})

#: How a classification answer is written after `Answer:`. "symbol" is the
#: per-episode permuted letter from `SourceEpisode.label_to_symbol` and lists
#: the classes as `- A = "no"`; "name" drops the indirection and both lists and
#: answers with the class value itself.
SUPPORTED_ANSWER_ENCODINGS = frozenset({"symbol", "name"})

#: What a numeric feature cell prints as under `mask_numeric_values`. One fixed
#: token rather than a dropped column, so the prompt keeps the plain arm's
#: shape: same columns, same order, same row count.
NUMERIC_MASK_TOKEN = "<NUMBER>"

#: What a string feature cell prints as under `mask_text_values`, by the same
#: rule: one fixed token in place of the value, so the prompt keeps the plain
#: arm's columns, order and row count.
TEXT_MASK_TOKEN = "<TEXT>"


def query_marker(template_version: str) -> str:
    return REASONING_MARKER if template_version in REASONING_TEMPLATE_VERSIONS else ANSWER_MARKER

#: The anonymization axes that the renderer implements, which are the four
#: that `AnonymizeSpec` parses; `AnonymizeSpec.from_str` refuses any other.
SUPPORTED_ANONYMIZE_AXES = frozenset({"names", "target", "values", "classes"})


@lru_cache(maxsize=8)
def _table_cards_at(path: str):
    """The manifest at `path` and its content id, computed once.

    The id canonicalizes every card (seconds for 256k tables), so it is
    cached with the file rather than recomputed per rendered episode.
    """

    from tabgym.data.table_cards import TableCardManifest
    manifest = TableCardManifest.load(path)
    return manifest, manifest.manifest_id


def load_table_cards(config: RenderingConfig):
    """The card manifest a config names, or None for a plain render.

    The file is read once per path. Its content id must equal the configured
    `table_card_manifest_id`: the id is what the contract hashes, so a file
    with other cards under the same path would otherwise render a corpus under
    an identity that does not describe it. The allowance the cards were cut at
    must equal `table_card_tokens` for the same reason.
    """

    if not config.table_card_manifest:
        return None
    manifest, manifest_id = _table_cards_at(str(resolve_artifact_path(config.table_card_manifest)))
    if manifest_id != config.table_card_manifest_id:
        raise ValueError(
            f"table card manifest id {manifest_id} does not match the configured "
            f"{config.table_card_manifest_id}"
        )
    cut_at = manifest.header.get("card_tokens")
    if cut_at is not None and int(cut_at) != config.table_card_tokens:
        raise ValueError(
            f"table cards were cut at an allowance of {cut_at} tokens; the config declares "
            f"{config.table_card_tokens}"
        )
    return manifest


load_table_cards.cache_clear = _table_cards_at.cache_clear  # type: ignore[attr-defined]


SUPPORTED_IMAGE_RENDERINGS = frozenset({"", "pixels", "drop", "embedding"})


#: Values of RenderingConfig.column_order.
COLUMN_ORDERS = ("", "original", "reversed")


def ordered_features(columns: Sequence[str], feature_ids: Sequence[str], column_order: str) -> tuple[str, ...]:
    """``feature_ids`` in the order that ``column_order`` names, given the table's stored ``columns``."""

    if not column_order:
        return tuple(feature_ids)
    keep = set(feature_ids)
    order = [str(c) for c in columns if str(c) in keep]
    if len(order) != len(keep):
        raise ValueError("the episode names features that the table does not have")
    return tuple(reversed(order)) if column_order == "reversed" else tuple(order)


@dataclass(frozen=True)
class RenderingConfig:
    #: Bump this whenever the emitted prompt changes in any way. The contract ID
    #: hashes this dataclass, not the code that renders, so an unbumped version
    #: makes two different prompt formats indistinguishable by identity. That
    #: happened: TabArena corpora rendered before the answer marker existed ended
    #: with "Return exactly one final line of the form `Answer: <answer>`." and a
    #: completion of "Answer: A", while later corpora ended at "\nAnswer:" with a
    #: completion of " A", and both recorded the same contract ID, so a scorer
    #: fed the wrong continuation and every untrained-LLM number was an artifact.
    #: test_prompt_contract.py pins the rendered text against this version.
    #:
    #: The version names the template skeleton: which sections appear, in what
    #: order, and where the completion starts. Fields below that change the
    #: emitted text carry their own branch and hash into contract_id themselves,
    #: so they do not need a new version string. A new version with no renderer
    #: behind it is never acceptable; that is the failure above.
    template_version: str = "tabgym-natural-v2"
    max_chars_per_cell: int = 400
    missing_token: str = "<MISSING>"
    numeric_significant_digits: int = 10
    #: How numbers (cells, demonstration answers and the completion) are written:
    #: "general" is Python's g format, "positional" keeps integers exact and
    #: writes rounded decimals in fixed notation (RegressionTargetConfig).
    numeric_notation: str = "general"
    #: Prompt token budget. When set, whole demonstrations are dropped from the
    #: end of the support order until the prompt fits (see enforce_token_budget).
    #: Unset means no enforcement, which is only safe when the trainer's
    #: max_length exceeds every rendered prompt.
    max_prompt_tokens: int | None = None
    #: Identity of the tokenizer the budget is measured with. Token counts are
    #: meaningless without it, so it is recorded in the contract.
    budget_tokenizer_name: str = ""
    budget_tokenizer_revision: str = ""
    #: Semantic text to strip, in `AnonymizeSpec.from_str` grammar (e.g.
    #: "names"). Empty means the semantic arm. The structural arm sets this and
    #: differs from its semantic sibling in this field alone, which is what makes
    #: the two corpora paired rather than merely similar.
    anonymize_axes: str = ""
    #: Drop the table's task description. Kept separate from the axes above
    #: because the description is not part of the (x, y) frame AnonymizeSpec
    #: describes.
    drop_task_description: bool = False
    #: One of SUPPORTED_ANSWER_ENCODINGS. A rendering decision rather than a
    #: sampling one, so the same episodes render under both encodings and the
    #: two arms are episode-paired like the semantic and structural arms.
    answer_encoding: str = "symbol"
    #: Print every integer and float feature cell as NUMERIC_MASK_TOKEN. Text,
    #: categorical, boolean and missing cells, the column names and the answers
    #: are untouched, so the arm measures the numeric channel alone. A rendering
    #: decision, so it is episode-paired with the plain render like the axes above.
    mask_numeric_values: bool = False
    #: Print every string feature cell as TEXT_MASK_TOKEN, including the short
    #: categorical strings, which is the mirror of mask_numeric_values masking
    #: short integer codes. Numbers, booleans, missing cells, the column names,
    #: the class list and the answers are untouched, so the arm measures the
    #: string channel alone and is episode-paired with the plain render.
    mask_text_values: bool = False
    #: Schema-card arm. `table_card_manifest` is the artifact-root-relative path
    #: of a TableCardManifest (tabgym.data.table_cards); `table_card_manifest_id`
    #: is that manifest's content id and `table_card_tokens` the card's own
    #: token allowance. The renderer budgets the body under max_prompt_tokens as
    #: the plain render does and then replaces the generic task line with the
    #: card, so the two arms show the same demonstrations by construction. The
    #: id and the allowance enter the contract; the path is where the file
    #: happens to live and does not.
    table_card_manifest: str = ""
    table_card_manifest_id: str = ""
    table_card_tokens: int = 0
    #: Wrong-names arm. Each class is listed under the name of the next class in
    #: the table's sorted class order (a cyclic shift, so no class keeps its own
    #: name), while the support rows, the symbols and the gold answer stay. The
    #: names and the rows then point to different classes. The renderer budgets
    #: the prompt with the true names, so the arm shows the demonstrations of the
    #: plain render.
    derange_class_names: bool = False
    #: Image-tabular tables. "" renders an image marker like any string cell.
    #: "pixels" prints the bare marker `<image:SHA16>`, and the scorer swaps it
    #: for the picture. "drop" leaves the image columns out of every row. Both
    #: arms render the same source episodes, so they are episode-paired.
    #: "embedding" prints each image cell as `image_embedding_components` lines
    #: `- "<column>_e<i>": <number>`, read from `NormalizedTable.image_embeddings`.
    image_rendering: str = ""
    #: Number of embedding lines per image cell. It must be above 0 when
    #: `image_rendering` is "embedding", and 0 otherwise.
    image_embedding_components: int = 0
    #: Target-name arm. The corpus builders store every target column as
    #: "target"; set to the content id of tabgym/data/reference/target_names.json,
    #: the task line names the upstream target instead. The renderer budgets the
    #: body with "target" and then swaps the name in, so the arm shows the
    #: demonstrations of the plain render (tabgym.data.target_names).
    target_name_map_id: str = ""
    #: Column-order arm. "" writes the features in the episode's order, which the
    #: evaluation sampler draws at random for every episode. "original" writes
    #: them in the table's stored column order, and "reversed" in the reverse of
    #: that order. Only the order of the feature lines changes, so a model that
    #: recognizes a table by its published column order scores higher on
    #: "original" (tabgym.data.column_order).
    column_order: str = ""
    #: Regression answer arm, one of tabgym.core.targets.ANSWER_TRANSFORMS. "" writes
    #: the raw target under the digit rule above. "zscore" writes the target in
    #: support units ((value - support median) / support scale, two decimals),
    #: "bins100" the index of the nearest of 100 sinh-spaced centres of that z,
    #: and "mantissa" the raw value with three significant digits and an
    #: explicit exponent. Only the demonstration answers, the completion and the
    #: task line change; the feature cells keep numeric_config, so the arm's
    #: feature text is byte-identical to the plain render and the arms are
    #: episode-paired. The statistics are the episode's own support median and
    #: scale, and the scorer inverts the answer before measuring error.
    target_transform: str = ""
    #: Rows of the per-query block of nearest labeled rows. With m > 0 the
    #: prompt repeats, after the shared support block and before the query row,
    #: the m support rows nearest to the query row under ``Most similar labeled
    #: examples:``, each with its own example number and answer. The block adds
    #: no information, only an order by distance (``nearest_support_order``). It
    #: follows the shared block, so the shared prefix of a support set stays the
    #: same for every query (``vllm_scoring.split_query``). The budget counts it.
    nearest_support_rows: int = 0

    def validate(self) -> None:
        if not self.template_version:
            raise ValueError("template_version cannot be empty")
        if self.target_transform not in ANSWER_TRANSFORMS:
            raise ValueError(f"target_transform must be one of {ANSWER_TRANSFORMS}")
        card_fields = (bool(self.table_card_manifest), bool(self.table_card_manifest_id),
                       self.table_card_tokens > 0)
        if any(card_fields) and not all(card_fields):
            raise ValueError(
                "table_card_manifest, table_card_manifest_id and table_card_tokens "
                "must be set together; a card arm without one of them cannot be "
                "rendered or identified"
            )
        if self.table_card_tokens < 0:
            raise ValueError("table_card_tokens cannot be negative")
        if self.answer_encoding not in SUPPORTED_ANSWER_ENCODINGS:
            raise ValueError(
                f"unsupported answer_encoding {self.answer_encoding!r}; "
                f"the renderer implements {sorted(SUPPORTED_ANSWER_ENCODINGS)}"
            )
        if self.derange_class_names and (self.answer_encoding != "symbol" or self.anonymize_spec().classes):
            # Under the name encoding the answer is the name, and under anonymized
            # classes there is no name to move: either one would change the answers.
            raise ValueError("derange_class_names needs answer_encoding 'symbol' and named classes")
        if self.template_version not in SUPPORTED_TEMPLATE_VERSIONS:
            # An unsupported version would render the current format under a
            # name that does not describe it. To support an old contract, add a
            # renderer for it and list it here.
            raise ValueError(
                f"unsupported template_version {self.template_version!r}; "
                f"the renderer implements {sorted(SUPPORTED_TEMPLATE_VERSIONS)}"
            )
        if self.target_name_map_id and self.anonymize_spec().target:
            raise ValueError("target_name_map_id names the target that the target axis anonymizes")
        if self.image_rendering not in SUPPORTED_IMAGE_RENDERINGS:
            raise ValueError(
                f"unsupported image_rendering {self.image_rendering!r}; "
                f"the renderer implements {sorted(SUPPORTED_IMAGE_RENDERINGS)}"
            )
        if (self.image_rendering == "embedding") != (self.image_embedding_components > 0):
            raise ValueError(
                "image_embedding_components must be above 0 exactly when "
                "image_rendering is 'embedding'"
            )
        if self.image_embedding_components < 0:
            raise ValueError("image_embedding_components cannot be negative")
        if self.column_order not in COLUMN_ORDERS:
            raise ValueError(f"column_order must be one of {COLUMN_ORDERS}")
        if self.numeric_notation not in NUMERIC_NOTATIONS:
            raise ValueError(f"numeric_notation must be one of {NUMERIC_NOTATIONS}")
        if self.max_chars_per_cell < 1 or self.numeric_significant_digits < 1:
            raise ValueError("rendering length and precision must be positive")
        if self.max_prompt_tokens is not None and self.max_prompt_tokens < 1:
            raise ValueError("max_prompt_tokens must be positive when set")
        if self.nearest_support_rows < 0:
            raise ValueError("nearest_support_rows cannot be negative")
        if self.nearest_support_rows and self.template_version not in NATURAL_TEMPLATE_VERSIONS:
            raise ValueError("nearest_support_rows needs a natural-v2 template")
        # Refuses an unknown axis; the renderer implements every axis it parses.
        self.anonymize_spec()

    @property
    def numeric_config(self) -> RegressionTargetConfig:
        return RegressionTargetConfig(
            significant_digits=self.numeric_significant_digits, notation=self.numeric_notation,
        )

    def anonymize_spec(self) -> AnonymizeSpec:
        return AnonymizeSpec.from_str(self.anonymize_axes)

    @property
    def contract_id(self) -> str:
        self.validate()
        # The marker is where the prompt stops and the scored completion starts,
        # so it defines the contract as much as any configured field does.
        payload = asdict(self)
        # The card file's location is operational; its content id is what
        # identifies the prompt.
        payload.pop("table_card_manifest")
        # Arm fields at their defaults are dropped so every corpus
        # materialized before they existed keeps its ID.
        for field_name, default in (
            ("anonymize_axes", ""),
            ("drop_task_description", False),
            ("answer_encoding", "symbol"),
            ("numeric_notation", "general"),
            ("mask_numeric_values", False),
            ("mask_text_values", False),
            ("table_card_manifest_id", ""),
            ("table_card_tokens", 0),
            ("derange_class_names", False),
            ("image_rendering", ""),
            ("image_embedding_components", 0),
            ("target_name_map_id", ""),
            ("column_order", ""),
            ("target_transform", ""),
            ("nearest_support_rows", 0),
        ):
            if payload[field_name] == default:
                payload.pop(field_name)
        return stable_id("rendering", {**payload, "answer_marker": ANSWER_MARKER})


def deranged_class_names(labels) -> dict[str, str]:
    """``{label: shown name}``: each class takes the name of the next class in sorted order."""

    labels = sorted(set(labels))
    return {label: labels[(index + 1) % len(labels)] for index, label in enumerate(labels)}


def render_cell(value: Any, config: RenderingConfig, value_map: dict | None = None) -> str:
    cell = canonical_cell(value)
    kind, normalized = cell["type"], cell["value"]
    if kind == "missing":
        return config.missing_token
    if kind not in {"boolean", "integer", "number", "non_finite"} and config.mask_text_values:
        # Before the value map: an anonymized replacement is still a string
        # cell, and this arm hides the string channel whatever it says.
        return TEXT_MASK_TOKEN
    if config.image_rendering == "pixels" and image_ref_sha(normalized) is not None:
        return normalized
    if value_map:
        # Only a categorical cell has a replacement; a number keeps the
        # ordering a model legitimately reads, as in anonymize_xy.
        replacement = value_map.get(normalized)
        if replacement is None:
            replacement = value_map.get(str(normalized))
        if replacement is not None:
            return json.dumps(replacement, ensure_ascii=False)
    if kind == "boolean":
        return "true" if normalized else "false"
    if kind in {"integer", "number"}:
        if config.mask_numeric_values:
            return NUMERIC_MASK_TOKEN
        return render_numeric(float(normalized), config.numeric_config)
    if kind == "non_finite":
        return f"<{str(normalized).upper()}>"
    text = str(normalized).replace("\r\n", "\n").replace("\r", "\n")
    text = text[:config.max_chars_per_cell]
    return json.dumps(text, ensure_ascii=False)


#: The rendered lines of the rows of one table under one config:
#: (table, config, {row id: {feature: line}}, number of lines).
_ROW_LINES: list = [None, None, {}, 0]
#: The cache stops at this number of lines (about 100 bytes each).
_ROW_LINES_LIMIT = 400_000


def nearest_support_order(table: NormalizedTable, support_row_ids: Sequence[str], query_row_id: str,
                          feature_ids: Sequence[str]) -> list[int]:
    """Support positions from the nearest to the farthest row from the query row.

    A numeric column adds the squared difference in units of the support
    rows' standard deviation (a constant column adds nothing). Any other
    column adds 1 when the two cells differ. A missing cell on either side
    adds 1. Ties keep the support order. Only the support rows set the
    scale, so the query row changes nothing but its own distance.
    """

    import numpy as np
    import pandas as pd

    support = table.features.loc[list(support_row_ids), list(feature_ids)]
    query = table.features.loc[query_row_id, list(feature_ids)]
    distance = np.zeros(len(support))
    for column in feature_ids:
        values = pd.to_numeric(support[column], errors="coerce")
        point = pd.to_numeric(pd.Series([query[column]]), errors="coerce").iloc[0]
        if values.notna().any() and pd.notna(point) and values.notna().sum() == support[column].notna().sum():
            spread = values.std(ddof=0)
            gap = ((values - point) / spread) ** 2 if spread and np.isfinite(spread) else values * 0.0
            distance += gap.fillna(1.0).to_numpy()
        else:
            same = support[column].astype(str).eq(str(query[column])) & support[column].notna() & pd.notna(query[column])
            distance += (~same).to_numpy().astype(float)
    return [int(i) for i in np.argsort(distance, kind="stable")]


def _render_row(
    table: NormalizedTable,
    row_id: str,
    feature_ids: Sequence[str],
    config: RenderingConfig,
    name_map: dict | None = None,
    value_maps: dict | None = None,
) -> str:
    # A suite table has a small pool of rows, and each row is in many
    # episodes. The line of a cell depends on the table and the config only
    # (the maps come from both), so one table keeps its lines between episodes.
    if _ROW_LINES[0] is not table or _ROW_LINES[1] is not config:
        _ROW_LINES[:] = [table, config, {}, 0]
    cached = _ROW_LINES[2].get(row_id)
    if cached is None:
        cached = {}
        if _ROW_LINES[3] < _ROW_LINES_LIMIT:
            _ROW_LINES[2][row_id] = cached
    if all(feature in cached for feature in feature_ids):
        return "\n".join(cached[feature] for feature in feature_ids)
    row = table.features.loc[row_id]
    names = name_map or {}
    values = value_maps or {}
    # The value is still looked up by the original column; only the printed name
    # changes, so the structural arm renders the same cells in the same order.
    embeddings = table.image_embeddings or {}
    lines: list[str] = []
    for feature in feature_ids:
        line = cached.get(feature)
        if line is None:
            shown = names.get(feature, feature)
            if config.image_rendering == "embedding" and feature in embeddings:
                frame = embeddings[feature]
                line = "\n".join(
                    f"- {json.dumps(f'{shown}_e{i}', ensure_ascii=False)}: "
                    f"{render_cell(float(frame.at[row_id, f'e{i}']), config)}"
                    for i in range(1, config.image_embedding_components + 1)
                )
            else:
                line = (
                    f"- {json.dumps(shown, ensure_ascii=False)}: "
                    f"{render_cell(row[feature], config, values.get(feature))}"
                )
            cached[feature] = line
            _ROW_LINES[3] += 1
        lines.append(line)
    return "\n".join(lines)


#: A prompt with more characters than this number per budget token is over
#: the budget in practice (a token of these prompts has 2 to 3 characters).
#: The search does not rely on that: it only decides where the search starts.
_FAR_OVER_CHARS_PER_TOKEN = 4
_FIRST_GUESS_CHARS_PER_TOKEN = 3


def _fit_to_budget(
    assemble: Callable[[int], str],
    token_counter: Callable[[str], int],
    available: int,
    budget: int,
) -> tuple[int, str, int]:
    """Return the largest demonstration prefix whose prompt fits the budget.

    Prompt length is monotonically non-decreasing in the number of demonstrations,
    so a search finds the boundary in O(log K) tokenizations instead of the
    O(K) a linear scan would need. When even the demonstration-free prompt exceeds
    the budget the caller is told, rather than raising: the episode is still
    rendered, and the truncation rate is reported so the condition is visible.

    A prompt many times the budget is not tokenized whole: the search starts at
    the count that its character length predicts, and each decision uses an
    exact token count. The result is the same largest fitting prefix.
    """

    measured: dict[int, tuple[str, int]] = {}

    def fits(keep: int) -> bool:
        if keep not in measured:
            text = assemble(keep)
            measured[keep] = (text, token_counter(text))
        return measured[keep][1] <= budget

    full = assemble(available)
    far_over = (available > 0 and isinstance(full, str)
                and len(full) > _FAR_OVER_CHARS_PER_TOKEN * budget)
    # Each count up to `low` fits, or `low` is the floor 0. No count above `high` fits.
    low, high = 0, available
    if far_over:
        guess = min(available - 1, available * budget * _FIRST_GUESS_CHARS_PER_TOKEN // len(full))
    else:
        full_tokens = token_counter(full)
        measured[available] = (full, full_tokens)
        if full_tokens <= budget:
            return available, full, full_tokens
        high = available - 1
        guess = min(high, budget * available // full_tokens)
    if high >= 0 and guess >= 0:
        first_fits = fits(guess)
        if first_fits:
            low = guess
        else:
            high = guess - 1
        if far_over and guess > 0:
            # The measured length of the first probe gives a better second probe.
            second = min(high, guess * budget // max(1, measured[guess][1]))
            if low < second <= high:
                if fits(second):
                    low = second
                else:
                    high = second - 1
        step = 1
        if first_fits:
            while low < high:
                probe = min(high, low + step)
                if not fits(probe):
                    high = probe - 1
                    break
                low = probe
                step *= 2
        else:
            while high > low:
                probe = max(low, high - step + 1)
                if fits(probe):
                    low = probe
                    break
                high = probe - 1
                step *= 2
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
    fits(low)
    return low, *measured[low]


def _support_class_counts(episode: SourceEpisode, retained: int) -> dict[str, int]:
    """Class counts among the demonstrations that survived the token budget."""

    return dict(Counter(str(label) for label in (episode.support_targets or ())[:retained]))


@dataclass(frozen=True)
class _TableContext:
    """What every episode of one table shares under one anonymization spec."""

    row_ids: frozenset[str]
    name_map: Any
    value_maps: dict[str, Any]
    label_map: Any


_TABLE_CONTEXTS: dict[tuple[int, str], tuple[Any, _TableContext]] = {}
_TABLE_CONTEXT_LIMIT = 8


def _table_context(table: NormalizedTable, cfg: RenderingConfig) -> _TableContext:
    """Validate the table and build its maps once; every episode of it reuses them.

    Keyed on the table's canonical column order, never on episode.feature_ids,
    which is a per-episode permutation that would give one column a different
    letter in every episode and break the paired comparison. The value maps
    are keyed on the table's full columns and target for the same reason.
    """

    key = (id(table), cfg.anonymize_axes)
    hit = _TABLE_CONTEXTS.get(key)
    if hit is not None and hit[0] is table:
        return hit[1]
    table.validate()
    spec = cfg.anonymize_spec()
    context = _TableContext(
        row_ids=frozenset(table.row_ids),
        name_map=feature_name_map(table.features.columns, spec),
        value_maps={
            str(column): column_value_map(table.features[column], spec)
            for column in table.features.columns
        } if spec.values else {},
        label_map=class_value_map(table.target.astype(str), spec),
    )
    if len(_TABLE_CONTEXTS) >= _TABLE_CONTEXT_LIMIT:
        _TABLE_CONTEXTS.clear()
    # The table itself is kept, so the id cannot be reused by another object.
    _TABLE_CONTEXTS[key] = (table, context)
    return context


def _require_episode_of_table(table: NormalizedTable, episode: SourceEpisode, row_ids: frozenset[str]) -> None:
    if (
        table.table_id != episode.table_id
        or table.source_family_id != episode.source_family_id
        or table.task_type != episode.task_type
    ):
        raise ValueError("source episode does not belong to the normalized table")
    unknown_rows = (set(episode.support_row_ids) | {episode.query_row_id}) - row_ids
    if unknown_rows:
        raise ValueError("source episode references rows absent from the normalized table")
    if tuple(episode.feature_ids) and set(episode.feature_ids) != set(table.features.columns):
        raise ValueError("source episode feature set does not match the normalized table")


def _fit_prompt(
    assemble: Callable[[int], str],
    cfg: RenderingConfig,
    token_counter: Callable[[str], int] | None,
    available: int,
    retain_support: int | None,
) -> tuple[int, str, int | None, bool]:
    """Choose how many demonstrations to keep; returns (retained, prompt, tokens, exceeds)."""

    token_count: int | None = None
    exceeds_budget = False
    if retain_support is not None:
        if not 0 <= retain_support <= available:
            raise ValueError("retain_support must lie within the episode's support size")
        prompt = assemble(retain_support)
        if token_counter is not None:
            token_count = token_counter(prompt)
            if cfg.max_prompt_tokens is not None:
                exceeds_budget = token_count > cfg.max_prompt_tokens
        return retain_support, prompt, token_count, exceeds_budget
    if cfg.max_prompt_tokens is None:
        prompt = assemble(available)
        if token_counter is not None:
            token_count = token_counter(prompt)
        return available, prompt, token_count, exceeds_budget
    if token_counter is None:
        raise ValueError(
            "a token counter is required when max_prompt_tokens is set"
        )
    retained, prompt, token_count = _fit_to_budget(
        assemble, token_counter, available, cfg.max_prompt_tokens
    )
    return retained, prompt, token_count, token_count > cfg.max_prompt_tokens


def render_training_example(
    table: NormalizedTable,
    episode: SourceEpisode,
    config: RenderingConfig | None = None,
    *,
    reasoning_completion: str | None = None,
    token_counter: Callable[[str], int] | None = None,
    retain_support: int | None = None,
    episode_support_labels: bool = False,
) -> RenderedTrainingExample:
    """Render one episode.

    The CSV template is refused: its prompts come from natural-v2 prompts by text
    (``tabgym.prompting.csv_template.convert_natural_v2``), so that a CSV twin shows
    the rows of its natural-v2 render.

    `retain_support` fixes how many demonstrations are kept instead of fitting
    the token budget. A paired rendering under another template uses it so both
    arms show the same demonstrations: budget fitting counts tokens, and the two
    query markers do not tokenize alike.

    `episode_support_labels` writes each classification demonstration with the
    label in `episode.support_targets`, not with the label of the table. The
    label-flip children of `tabgym.benchmark.support_attribution` use it.
    """

    cfg = config or RenderingConfig()
    if cfg.template_version == CSV_TEMPLATE_VERSION:
        raise ValueError("tabgym-csv-v1 prompts come from natural-v2 prompts by text "
                         "(tabgym.prompting.csv_template.convert_natural_v2); the renderer does not write them")
    cfg.validate()
    context = _table_context(table, cfg)
    episode.validate()
    _require_episode_of_table(table, episode, context.row_ids)

    spec = cfg.anonymize_spec()
    name_map, value_maps, label_map = context.name_map, context.value_maps, context.label_map
    # The episode lists every class of the table in sorted order, so the shift is
    # the same in every episode of a table and the shown names stay a permutation.
    shown_map = deranged_class_names(episode.class_choices) if cfg.derange_class_names else label_map

    feature_ids = ordered_features(table.features.columns, episode.feature_ids, cfg.column_order)
    if cfg.image_rendering == "embedding":
        embedded = table.image_embeddings or {}
        missing = [c for c in image_columns(table.features) if c not in embedded]
        if missing:
            raise ValueError(
                f"{table.table_id}: the embedding render needs table.image_embeddings "
                f"for the image columns {missing}"
            )
    if cfg.image_rendering == "drop":
        hidden = set(image_columns(table.features))
        feature_ids = tuple(f for f in feature_ids if f not in hidden)

    parts: list[str] = []
    if table.task_description and not cfg.drop_task_description:
        parts.append(table.task_description.strip())
    cards = load_table_cards(cfg)
    card_text: str | None = None
    if cards is not None:
        card = cards.card_for(table.table_id)  # KeyError: a table without a card is a defect
        if not card.fallback:
            card_text = card.text
    target_name = "Y" if spec.target else table.target_name
    numbered = cfg.template_version == NUMBERED_ROW_TEMPLATE_VERSION
    parts.append(f"Task: predict {json.dumps(target_name, ensure_ascii=False)} "
                 f"for the {'last' if numbered else 'query'} row.")
    symbols = dict(episode.label_to_symbol)
    if cfg.answer_encoding == "name":
        mapping = {label: label_map.get(label, label) for label in episode.class_choices}
    else:
        mapping = symbols
    answer_transform = AnswerTransform(cfg.target_transform)

    def regression_answer(target: float) -> tuple[str, bool]:
        """A regression target as written after `Answer:`, and whether it was clipped."""

        return answer_transform.forward(
            target, loc=episode.regression_fallback, scale=episode.regression_scale,
            config=cfg.numeric_config,
        )

    label_to_answer = (
        tuple((label, mapping[label]) for label in episode.class_choices)
        if episode.task_type == TaskType.CLASSIFICATION else None
    )
    if episode.task_type == TaskType.CLASSIFICATION and cfg.answer_encoding == "name":
        # The symbol arm randomizes which option is listed first through the
        # per-episode symbol permutation. Names carry no symbol, so the option
        # order follows that permutation instead, keeping the position
        # randomization the paired symbol rendering has.
        ordered = sorted(episode.class_choices, key=lambda label: symbols[label])
        parts.append("Allowed answers:\n" + "\n".join(f"- {mapping[label]}" for label in ordered))
    elif episode.task_type == TaskType.CLASSIFICATION:
        def options(names: dict) -> str:
            return "Allowed answer symbols:\n" + "\n".join(
                f"- {mapping[label]} = {json.dumps(names.get(label, label), ensure_ascii=False)}"
                for label in episode.class_choices
            )

        parts.append(options(label_map))
    else:
        parts.append(answer_transform.task_line())
    # The prompt sections with the names the model sees; they differ from parts
    # only in the wrong-names arm, which is budgeted on parts.
    shown_parts = list(parts)
    if shown_map is not label_map and episode.task_type == TaskType.CLASSIFICATION:
        shown_parts[-1] = options(shown_map)

    row_header = "[Row]" if cfg.template_version not in NATURAL_TEMPLATE_VERSIONS else None
    marker = query_marker(cfg.template_version)
    demonstrations: list[str] = []
    for index, row_id in enumerate(episode.support_row_ids, start=1):
        target = table.target.loc[row_id]
        if episode_support_labels and episode.task_type == TaskType.CLASSIFICATION:
            target = episode.support_targets[index - 1]
        answer = (
            mapping[str(target)]
            if episode.task_type == TaskType.CLASSIFICATION
            else regression_answer(float(target))[0]
        )
        demonstrations.append(
            f"{f'[Row {index}]' if numbered else row_header or f'[Labeled example {index}]'}\n"
            f"{_render_row(table, row_id, feature_ids, cfg, name_map, value_maps)}\n"
            f"Answer: {answer}"
        )
    query_body = _render_row(table, episode.query_row_id, feature_ids, cfg, name_map, value_maps)
    query_part = f"{row_header or '[Query row]'}\n{query_body}"
    nearest = (nearest_support_order(table, episode.support_row_ids, episode.query_row_id, feature_ids)
               if cfg.nearest_support_rows else [])

    def assemble(keep: int, sections_before: list[str] = parts) -> str:
        """Render the prompt retaining the first `keep` demonstrations."""

        sections = list(sections_before)
        if keep:
            rendered_support = "\n\n".join(demonstrations[:keep])
            if cfg.template_version in NATURAL_TEMPLATE_VERSIONS:
                rendered_support = "Labeled examples:\n\n" + rendered_support
            sections.append(rendered_support)
            closest = [i for i in nearest if i < keep][:cfg.nearest_support_rows]
            if closest:
                sections.append("Most similar labeled examples:\n\n" + "\n\n".join(demonstrations[i] for i in closest))
        # The numbered query row follows the labeled rows that the prompt keeps.
        sections.append(f"[Row {keep + 1}]\n{query_body}" if numbered else query_part)
        # The prompt stops immediately before the answer, so completion-only loss
        # covers the answer token alone rather than a fixed "Answer:" prefix that
        # the model learns in a handful of steps and that then dominates the loss.
        # The CoT template stops at the reasoning marker instead, so the same
        # supervision covers the rationale and its terminal answer line.
        return "\n\n".join(sections) + marker

    retained, body, token_count, exceeds_budget = _fit_prompt(
        assemble, cfg, token_counter, len(demonstrations), retain_support
    )
    # The body is budgeted exactly as the plain render budgets it, so the
    # demonstrations match; the card then takes the generic line's place and
    # exceeds_budget keeps the body's (plain-arm) meaning.
    if shown_parts != parts:
        body = assemble(retained, shown_parts)
        if token_counter is not None:
            token_count = token_counter(body)
    prompt = body
    if card_text is not None:
        generic = table.task_description.strip() if not cfg.drop_task_description else ""
        if generic and body.startswith(generic):
            prompt = card_text + body[len(generic):]
        else:
            prompt = card_text + "\n\n" + body
        if token_counter is not None:
            token_count = token_counter(prompt)
    if cfg.target_name_map_id:
        from tabgym.data.target_names import STORED_NAME, load_target_names, swap_target_name

        if table.target_name != STORED_NAME:
            raise ValueError(f"{table.table_id}: the target-name arm needs a target stored as {STORED_NAME!r}")
        prompt = swap_target_name(prompt, episode.source_family_id, load_target_names(cfg.target_name_map_id))
        if token_counter is not None:
            token_count = token_counter(prompt)
    # The regression answer is written the way the demonstrations are, so the
    # digits the model is supervised on match the prompt; the episode keeps the
    # full-precision target and the scorer measures error against that, after
    # inverting the answer transform.
    answer_clipped = False
    if episode.task_type == TaskType.CLASSIFICATION:
        gold_answer = mapping[episode.query_target]
    else:
        gold_answer, answer_clipped = regression_answer(float(episode.query_target))
    example = RenderedTrainingExample(
        source_episode=episode,
        rendering_contract_id=cfg.contract_id,
        prompt=prompt,
        # Byte-identical to the continuation evaluation scores: a leading space
        # then the answer, with no prefix tokens.
        direct_completion=f" {gold_answer}",
        reasoning_completion=reasoning_completion,
        realized_support_count=retained,
        dropped_support_row_ids=tuple(episode.support_row_ids[retained:]),
        # The drop rule removes a suffix, so it can remove every example of a
        # class and leave a prompt that cannot support the correct answer.
        # Recording the surviving counts makes that visible.
        realized_support_class_counts=(
            _support_class_counts(episode, retained)
            if episode.task_type == TaskType.CLASSIFICATION else None
        ),
        prompt_token_count=token_count,
        exceeds_budget=exceeds_budget,
        label_to_answer=label_to_answer,
        answer_transform=cfg.target_transform,
        answer_clipped=answer_clipped,
    )
    example.validate()
    return example


def render_training_corpus(
    tables: Sequence[NormalizedTable],
    episodes: Sequence[SourceEpisode],
    config: RenderingConfig | None = None,
    *,
    token_counter: Callable[[str], int] | None = None,
    workers: int | None = None,
) -> list[RenderedTrainingExample]:
    """Render each episode, in the order of ``episodes``.

    ``workers`` processes share the work (default: TABGYM_RENDER_WORKERS, or 1).
    """

    by_id = {table.table_id: table for table in tables}
    if len(by_id) != len(tables):
        raise ValueError("normalized table collection contains duplicate IDs")
    if workers is None:
        workers = int(os.environ.get("TABGYM_RENDER_WORKERS", "1"))
    if workers <= 1 or len(episodes) < 2 * workers:
        return _render_range(by_id, episodes, config, token_counter, 0, len(episodes))
    # An episode renders from its table and its own seed only, so the workers
    # give the same examples in the same order as one process. Each worker
    # gets a run of adjacent episodes, which usually share a table.
    global _POOL_STATE
    size = max(1, min(256, -(-len(episodes) // (workers * 4))))
    bounds = [(start, min(start + size, len(episodes))) for start in range(0, len(episodes), size)]
    _POOL_STATE = (by_id, episodes, config, token_counter)
    try:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            return [example for part in pool.imap(_render_pool_range, bounds) for example in part]
    finally:
        _POOL_STATE = None


#: The arguments of render_training_corpus, which the forked workers read.
_POOL_STATE: tuple | None = None


def _render_range(by_id, episodes, config, token_counter, start: int, stop: int) -> list[RenderedTrainingExample]:
    return [
        render_training_example(
            by_id[episodes[index].table_id], episodes[index], config, token_counter=token_counter
        )
        for index in range(start, stop)
    ]


def _render_pool_range(bounds: tuple[int, int]) -> list[RenderedTrainingExample]:
    # A fork of a process that used the Rust tokenizer threads must not use them.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return _render_range(*_POOL_STATE, *bounds)
