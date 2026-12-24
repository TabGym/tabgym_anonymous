"""Detect that a T4 table is a copy of an evaluation table, by content.

T4 is web-scraped, so a benchmark table can arrive under an arbitrary filename
with arbitrary column names and an arbitrary subset of rows. Name-based
exclusion sees none of that.

The previous signal hashed the lexicographically smallest 200 distinct values of
each column and compared hashes for equality. That is exact-or-nothing: drop one
row from the bottom of a column's value order and the hash moves, so a row-subset
copy scored zero overlap. Combined with renamed columns -- which defeats the
schema hash -- a partial copy was invisible.

A bottom-k sketch fixes the failure directly. Take the k smallest values of a
keyed hash over a column's distinct values; the sketch of a subset is still drawn
from the same hash order, so two sketches overlap in proportion to how much of
the value set the copy kept. Comparing by estimated Jaccard rather than equality
turns a binary signal into a graded one, and a 50% row subset still scores about
0.5 instead of 0.

Two guards keep that sensitivity from producing false positives:

* Generic columns are not evidence. A contiguous integer range (a row index, an
  id, a year column) matches across completely unrelated tables. Low-cardinality
  columns were already dropped for the same reason.
* One column is not evidence either. A single coincidental match blocks a
  legitimate T4 table; requiring agreement across several columns of the *same*
  evaluation table makes coincidence far less likely while a real copy, which
  matches on every column it kept, clears the bar easily.
"""

from __future__ import annotations

from collections import Counter
from hashlib import blake2b
from math import ceil

#: Sketch width. Estimated Jaccard has standard error about 1/sqrt(k), so 64
#: resolves the difference between a half-kept column (~0.5) and a coincidence
#: (~0) with room to spare, at 64 integers per column of storage.
SKETCH_SIZE = 64

#: Fixed key, so sketches computed by different runs are comparable. Changing it
#: invalidates every stored sketch.
SKETCH_KEY = b"tabgym-overlap-v1"

#: A column needs this many distinct values to say anything. Yes/No columns and
#: small category sets hash alike across unrelated tables: on an early pass one
#: survey's low-cardinality columns matched 81 unrelated T4 tables.
MIN_DISTINCT_VALUES = 25

#: Per-column similarity above which two columns are considered the same data.
#: Set below the 0.5 a half-kept column scores, so row subsetting stays visible.
COLUMN_MATCH_THRESHOLD = 0.30

#: Matching columns required before a table is called a copy. One column is
#: coincidence; several columns of the same evaluation table is not.
MIN_MATCHING_COLUMNS = 2


def _hash(value: str) -> int:
    return int.from_bytes(blake2b(value.encode("utf-8"), digest_size=8, key=SKETCH_KEY).digest(), "big")


def is_generic_integer_column(values) -> bool:
    """Whether a column is a contiguous integer range, and so matches anything.

    Row indices, sequential ids and dense year columns are identical across
    unrelated tables. They are high-cardinality, so the distinct-count floor does
    not catch them, and they would otherwise supply free evidence of a copy.
    """

    integers = []
    for value in values:
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            return False
        integers.append(number)
    if len(integers) < 2:
        return False
    ordered = sorted(set(integers))
    # Contiguous, or nearly so: a scraped copy of an index column may miss rows.
    span = ordered[-1] - ordered[0] + 1
    return span > 0 and len(ordered) / span >= 0.9


def column_sketch(values, size: int = SKETCH_SIZE) -> list[int] | None:
    """Bottom-k sketch of a column's distinct values, or None if uninformative."""

    distinct = {str(v) for v in values}
    if len(distinct) < MIN_DISTINCT_VALUES:
        return None
    if is_generic_integer_column(distinct):
        return None
    return sorted(_hash(v) for v in distinct)[:size]


def sketch_jaccard(left: list[int], right: list[int]) -> float:
    """Estimate the Jaccard similarity of two value sets from their sketches.

    Over the k smallest hashes of the union, the fraction present in both
    sketches estimates |A n B| / |A u B|. Restricting to that prefix is what
    makes the estimate valid when the two sets differ in size -- which is exactly
    the row-subset case this exists to catch.
    """

    if not left or not right:
        return 0.0
    width = min(len(left), len(right))
    union = sorted(set(left) | set(right))[:width]
    if not union:
        return 0.0
    shared = set(left) & set(right)
    return sum(1 for value in union if value in shared) / len(union)


class OverlapIndex:
    """Look up which evaluation table a candidate table is a copy of."""

    def __init__(self, threshold: float = COLUMN_MATCH_THRESHOLD,
                 min_columns: int = MIN_MATCHING_COLUMNS) -> None:
        self.threshold = threshold
        self.min_columns = min_columns
        self._schemas: dict[str, str] = {}
        self._sketches: list[tuple[str, list[int]]] = []
        # Inverted index over individual hashes. Similar sets share small hashes,
        # so this reduces comparison from every-pair to a short candidate list.
        self._by_hash: dict[int, set[int]] = {}

    def add_table(self, table_id: str, schema: str | None, sketches) -> None:
        if schema:
            self._schemas[schema] = table_id
        for sketch in sketches:
            if not sketch:
                continue
            position = len(self._sketches)
            self._sketches.append((table_id, list(sketch)))
            for value in sketch:
                self._by_hash.setdefault(value, set()).add(position)

    @property
    def size(self) -> int:
        return len(self._sketches)

    def match_schema(self, schema: str) -> str | None:
        return self._schemas.get(schema)

    def match_columns(self, sketches) -> dict[str, int]:
        """How many columns of the candidate match each evaluation table."""

        hits: dict[str, int] = {}
        for sketch in sketches:
            if not sketch:
                continue
            shared_hashes: Counter[int] = Counter()
            for value in sketch:
                shared_hashes.update(self._by_hash.get(value, ()))
            best: dict[str, float] = {}
            for position, shared_count in shared_hashes.items():
                table_id, other = self._sketches[position]
                # The Jaccard denominator contains at least the shorter sketch.
                # A score at or above the threshold therefore needs this many
                # shared hashes, even before the union prefix is examined.
                if shared_count < ceil(self.threshold * min(len(sketch), len(other))):
                    continue
                score = sketch_jaccard(sketch, other)
                if score > best.get(table_id, 0.0):
                    best[table_id] = score
            # One column can only vouch for a table once, however many of that
            # table's columns it happens to resemble.
            for table_id, score in best.items():
                if score >= self.threshold:
                    hits[table_id] = hits.get(table_id, 0) + 1
        return hits

    def blocking_table(self, schema: str | None, sketches) -> tuple[str, str] | None:
        """The evaluation table this candidate copies, with the reason, or None."""

        if schema:
            exact = self.match_schema(schema)
            if exact is not None:
                return exact, "schema"
        hits = self.match_columns(sketches)
        if not hits:
            return None
        table_id, count = max(hits.items(), key=lambda item: (item[1], item[0]))
        if count >= self.min_columns:
            return table_id, f"content:{count}-columns"
        return None
