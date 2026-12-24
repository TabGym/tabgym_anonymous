"""Find copies of evaluation tables in a candidate table by its rows, not only by column sketches.

`content_overlap` compares bottom-k sketches of column values with an estimated Jaccard
similarity. On 2026-12-02 an audit of the 256k training corpora found 17 evaluation datasets
with copied rows in training prompts that this gate did not block, for three reasons:

* A column counts only if it has 25 or more distinct values. Some evaluation tables have no
  such column, or only one, and the gate needs two (student_portuguese_performance,
  early_stage_diabetes_risk_prediction).
* The Jaccard similarity of a small copy and a large table, or of a small table and a large
  web table that holds it, is far below the threshold even when every row is equal.
* The sketch hashes the text of each value, so 9.58 and 9.579999923706055 do not match.

This module compares a candidate table with the full evaluation tables. Each cell becomes a
64-bit hash of a canonical value: a number rounded to six significant digits, or a text in
lower case with single spaces. Four checks run on the hashes:

* rare rows (``rows``): a candidate row and an evaluation row share three or more rare values.
  A rare value is a number with four or more significant digits, or a text of six or more
  characters, that at most three evaluation tables and at most 20 rows of its table hold.
  One of the shared values must be a number or a text of 15 or more characters. Column names
  do not matter.
* schema rows (``schema``): the candidate has four or more column names of an evaluation
  table, at least half of its columns, and its rows are equal to rows of that table on the
  shared columns whose values agree (four or more). This check finds copies of tables that
  have no rare values, and copies that store a column in another form (a log target).
* row multisets (``multiset``): the sorted values of a candidate row with five or more values
  are equal to those of an evaluation row. This check finds a copy with other column names
  and no rare values.
* value alignment (``aligned``): each candidate column is aligned with the evaluation column
  that holds its values, and the rows are compared on the aligned columns (two or more).
  This check finds a copy with other column names, dropped columns and no rare values.
* column containment (``columns``): most distinct values of a candidate column are in one
  column of an evaluation table, for two or more columns. The measure is containment, not
  Jaccard similarity, so the sizes of the two tables do not matter. This check does not
  block: generic columns (dates, prices) fall inside the large value sets of wide tables.

The schema check compares its equal rows with a chance rate: the share of the rows of one half
of the evaluation table that the other half holds on the same columns. It blocks when the
equal rows exceed the chance level by at least 10 rows and 10% of the candidate rows, and
the equal rows hold at least 10 distinct tuples.

``RowOverlapIndex.check`` gives one ``Finding`` for each evaluation table with evidence. A
finding ``blocks`` when the evidence is strong enough to remove the candidate from a
training corpus without a review. A finding that does not block is a case for review.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HASH_KEY = "tabgym-rows-v001"  # 16 characters, as pandas needs
NUMBER = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
MISSING = {"", "nan", "none", "null", "na", "n/a", "<missing>", "<na>", "?", "-"}
#: A candidate table is read up to this many rows. A copy shows in any part of its rows.
CANDIDATE_ROWS = 5_000
#: An evaluation table keeps this many rows for the row checks; its column value sets use every row.
EVALUATION_ROWS = 100_000
RARE_TABLES, RARE_ROWS, RARE_PER_ROW = 3, 20, 24
SHARED_RARE = 3
MIN_DISTINCT = 25
#: A value in more evaluation columns than this is not evidence for the column check.
COMMON_COLUMNS = 20
CONTAINMENT = 0.8
#: Value alignment: a candidate column with ALIGN_DISTINCT or more distinct values is aligned
#: with the evaluation column that holds ALIGN_CONTAINMENT of a sample of its values. A value
#: in more than ALIGN_COMMON evaluation columns is not used. Rows are compared on the aligned
#: columns when there are ALIGN_COLUMNS or more (two: the shuffle test of `calibrated_check` gives the chance level).
ALIGN_DISTINCT, ALIGN_CONTAINMENT, ALIGN_COMMON, ALIGN_COLUMNS, ALIGN_SAMPLE = 4, 0.9, 500, 2, 64
#: The aligned columns must be this share of the candidate columns with ALIGN_DISTINCT or more
#: values, and a matched row must occur at most ALIGN_REPEATS times in the evaluation table.
ALIGN_COVERAGE, ALIGN_REPEATS = 0.5, 3
MIN_SHARED_NAMES = 4
#: A shared column agrees if at least this share of the distinct values of one side is in the other side.
AGREEING_VALUES = 0.5
MULTISET_VALUES = 5
#: Distinctive cells: a number with four or more significant digits or a text of 15 or more
#: characters is STRONG; a text of 6 to 14 characters is WEAK. A rare-row match needs a strong
#: value, because three short words (grape names, a region) can be shared by unrelated rows.
WEAK, STRONG = 1, 2


def _mix(values: np.ndarray) -> np.ndarray:
    """A 64-bit mixing function (splitmix64) on unsigned integers."""

    x = values.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        x += np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def _round_significant(x: np.ndarray, digits: int) -> np.ndarray:
    out = x.copy()
    # Very small and very large numbers keep their value: the scale would overflow.
    usual = np.isfinite(x) & (np.abs(x) > 1e-250) & (np.abs(x) < 1e250)
    magnitude = np.floor(np.log10(np.abs(x[usual])))
    scale = 10.0 ** (digits - 1 - magnitude)
    out[usual] = np.round(x[usual] * scale) / scale
    out[out == 0] = 0.0  # one zero, not two
    return out


def _member(sorted_keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Whether each value is in a sorted array (np.isin sorts both sides each time)."""

    if not len(sorted_keys):
        return np.zeros(len(values), dtype=bool)
    position = np.clip(np.searchsorted(sorted_keys, values), 0, len(sorted_keys) - 1)
    return sorted_keys[position] == values


def _numbers(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hashes of finite numbers, and whether each needs four or more significant digits."""

    six = _round_significant(values, 6)
    three = _round_significant(values, 3)
    hashes = _mix(six.view(np.uint64)) | np.uint64(1)
    return hashes, six != three


def _value_hashes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hashes and distinctive flags of an object array of distinct values."""

    n = len(values)
    hashes = np.zeros(n, dtype=np.uint64)
    distinctive = np.zeros(n, dtype=bool)
    numbers = np.full(n, np.nan)
    words = np.empty(n, dtype=object)
    for i, value in enumerate(values):
        if value is None or isinstance(value, bool) or isinstance(value, np.bool_):
            words[i] = None if value is None else str(bool(value)).lower()
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            numbers[i] = float(value)
            continue
        text = " ".join(str(value).split()).strip("\"'").lower()[:60]
        if text in MISSING:
            continue
        if NUMBER.match(text):
            numbers[i] = float(text)
        else:
            words[i] = text
    ok = np.isfinite(numbers)
    if ok.any():
        hashes[ok], distinctive[ok] = _numbers(numbers[ok])
    distinctive = distinctive.astype(np.uint8) * STRONG
    has_word = np.array([w is not None for w in words], dtype=bool)
    if has_word.any():
        found = words[has_word]
        hashes[has_word] = pd.util.hash_array(found, hash_key=HASH_KEY, categorize=False) | np.uint64(1)
        distinctive[has_word] = np.array([STRONG if len(w) >= 15 else (WEAK if len(w) >= 6 else 0) for w in found],
                                         dtype=np.uint8)
    return hashes, distinctive


def column_hashes(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """One hash for each cell (0 for a missing cell), and whether each cell is distinctive."""

    n = len(column)
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        hashes = np.zeros(n, dtype=np.uint64)
        distinctive = np.zeros(n, dtype=np.uint8)
        values = column.to_numpy(dtype=float, na_value=np.nan)
        ok = np.isfinite(values)
        hashes[ok], flags = _numbers(values[ok])
        distinctive[ok] = flags.astype(np.uint8) * STRONG
        return hashes, distinctive
    # Hash each distinct value once.
    codes, uniques = pd.factorize(column, use_na_sentinel=True)
    unique_hashes, unique_distinctive = _value_hashes(np.asarray(uniques, dtype=object))
    present = codes >= 0
    hashes = np.zeros(n, dtype=np.uint64)
    distinctive = np.zeros(n, dtype=np.uint8)
    hashes[present] = unique_hashes[codes[present]]
    distinctive[present] = unique_distinctive[codes[present]]
    return hashes, distinctive


def frame_hashes(frame: pd.DataFrame, max_rows: int | None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The normalized column names, the cell hash matrix and the distinctive-cell matrix."""

    if max_rows is not None and len(frame) > max_rows:
        frame = frame.iloc[:max_rows]
    names = [name_key(c) for c in frame.columns]
    if not len(frame.columns):
        return names, np.zeros((len(frame), 0), np.uint64), np.zeros((len(frame), 0), bool)
    pairs = [column_hashes(frame.iloc[:, i]) for i in range(frame.shape[1])]
    return names, np.stack([p[0] for p in pairs], axis=1), np.stack([p[1] for p in pairs], axis=1)


def _hash_one(frame: pd.DataFrame):
    return frame_hashes(frame, None)


def _hash_tables(items, workers: int):
    if workers <= 1:
        return [frame_hashes(frame, None) for _, frame in items]
    from multiprocessing import Pool

    with Pool(workers) as pool:
        return pool.map(_hash_one, [frame for _, frame in items], chunksize=1)


def name_key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def multiset_hashes(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A hash of the sorted values of each row, and whether the row has enough values."""

    if matrix.shape[1] == 0:
        return np.zeros(len(matrix), np.uint64), np.zeros(len(matrix), bool)
    ordered = -np.sort(-matrix.astype(np.int64).view(np.uint64), axis=1)  # missing (0) last
    powers = _mix(np.arange(1, matrix.shape[1] + 1, dtype=np.uint64))
    with np.errstate(over="ignore"):
        hashes = (ordered * powers).sum(axis=1, dtype=np.uint64)
    return _mix(hashes), (matrix != 0).sum(axis=1) >= MULTISET_VALUES


def tuple_hashes(matrix: np.ndarray) -> np.ndarray:
    """A hash of each row in column order."""

    powers = _mix(np.arange(1, matrix.shape[1] + 1, dtype=np.uint64) * np.uint64(7))
    with np.errstate(over="ignore"):
        return _mix((matrix * powers).sum(axis=1, dtype=np.uint64))


def is_generic_integer(hashes_unique: int, values: pd.Series) -> bool:
    """A dense integer range (an index, an id, a year) matches unrelated tables.

    The parse goes value by value: pandas.to_numeric crashes on some STRABLE text columns.
    """

    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        numbers = np.unique(numbers[np.isfinite(numbers)])
    else:
        numbers = []
        for value in pd.unique(values.dropna()):
            text = str(value).strip()
            if not NUMBER.match(text):
                return False
            numbers.append(float(text))
        numbers = np.unique(np.array(numbers, dtype=float))
    if len(numbers) < 2 or not np.all(np.mod(numbers, 1) == 0):
        return False
    span = numbers[-1] - numbers[0] + 1
    return span > 0 and len(numbers) / span >= 0.9


@dataclass
class Finding:
    """The evidence that a candidate table copies one evaluation table."""

    table_id: str
    rare_rows: int = 0
    schema_rows: int = 0
    schema_columns: int = 0
    multiset_rows: int = 0
    multiset_distinct_rows: int = 0
    aligned_rows: int = 0
    aligned_columns: int = 0
    pair_rows: int = 0
    schema_chance: float = 0.0
    schema_distinct: int = 0
    schema_coverage: float = 0.0
    contained_columns: int = 0
    candidate_rows: int = 0
    examples: list = field(default_factory=list)

    @property
    def blocks(self) -> bool:
        # Column containment and pairs of shared values do not block: in the audit of
        # 2026-12-02 they came mostly from generic columns (dates, prices, measurements)
        # that fall inside the large value sets of wide evaluation tables. They are cases
        # for review.
        rows = max(self.candidate_rows, 1)
        return (self.rare_rows >= 3
                or (self.schema_rows - self.schema_chance * rows >= max(10, 0.1 * rows)
                    and self.schema_distinct >= 10)
                or (self.multiset_rows >= 10 and self.multiset_rows / rows >= 0.6)
                or self.multiset_distinct_rows >= 10)

    @property
    def reason(self) -> str:
        parts = [f"{name}={value}" for name, value in (
            ("rare_rows", self.rare_rows), ("pair_rows", self.pair_rows), ("schema_rows", self.schema_rows),
            ("multiset_rows", self.multiset_rows),
            ("multiset_rare_rows", self.multiset_distinct_rows), ("aligned_rows", self.aligned_rows), ("contained_columns", self.contained_columns)) if value]
        return f"evaluation_rows:{self.table_id}:" + ",".join(parts) + f":of_{self.candidate_rows}"


class RowOverlapIndex:
    """The hashed evaluation tables, and the four checks of a candidate against them."""

    def __init__(self) -> None:
        self.table_ids: list[str] = []
        self.names: list[list[str]] = []
        self.matrices: list[np.ndarray] = []
        self.rare_keys = self.rare_rows = self.row_table = self.row_rare = None
        self.multiset_keys = self.multiset_table = None
        self.column_keys = self.column_ids = self.column_table = self.common = None
        self.align_keys = self.align_ids = self.align_table = self.align_local = self.align_common = None
        self.name_tables: dict[str, list[int]] = {}

    @classmethod
    def build(cls, tables: dict[str, pd.DataFrame], progress=None, workers: int = 1) -> "RowOverlapIndex":
        index = cls()
        rare_parts, multiset_parts, column_parts, align_parts = [], [], [], []
        align_tables, align_locals = [], []
        offset = 0
        row_tables, column_tables = [], []
        items = sorted(tables.items())
        hashed = _hash_tables(items, workers)
        for t, (table_id, frame) in enumerate(items):
            names, matrix, distinctive = hashed[t]
            index.table_ids.append(table_id)
            index.names.append(names)
            for name in set(names):
                index.name_tables.setdefault(name, []).append(t)
            # Column value sets use every row.
            for c in range(matrix.shape[1]):
                values = np.unique(matrix[:, c][matrix[:, c] != 0])
                if len(values) >= ALIGN_DISTINCT:
                    align_parts.append((values, len(align_tables)))
                    align_tables.append(t)
                    align_locals.append(c)
                if len(values) >= MIN_DISTINCT and not is_generic_integer(len(values), frame.iloc[:, c]):
                    column_parts.append((values, len(column_tables)))
                    column_tables.append(t)
            if len(matrix) > EVALUATION_ROWS:
                keep = np.random.default_rng(t).choice(len(matrix), EVALUATION_ROWS, replace=False)
                matrix, distinctive = matrix[np.sort(keep)], distinctive[np.sort(keep)]
            index.matrices.append(matrix)
            multisets, enough = multiset_hashes(matrix)
            multiset_parts.append((np.unique(multisets[enough]), t))
            rows, cols = np.nonzero(distinctive)
            # A value twice in one row counts twice here; that is rare and only makes a value less rare.
            rare_parts.append((matrix[rows, cols], rows.astype(np.int64) + offset, t))
            row_tables.append(np.full(len(matrix), t, dtype=np.int32))
            offset += len(matrix)
            if progress:
                progress(table_id, len(frame))
        index.row_table = np.concatenate(row_tables)
        # Rare values: at most RARE_TABLES tables and at most RARE_ROWS rows of a table.
        holders = np.unique(np.concatenate([np.unique(v) for v, _, _ in rare_parts]), return_counts=True)
        many = holders[0][holders[1] > RARE_TABLES]
        keys, rows = [], []
        for values, global_rows, _ in rare_parts:
            unique, counts = np.unique(values, return_counts=True)
            keep = np.isin(values, unique[counts <= RARE_ROWS]) & ~np.isin(values, many)
            keys.append(values[keep])
            rows.append(global_rows[keep])
        keys, rows = np.concatenate(keys), np.concatenate(rows)
        # At most RARE_PER_ROW rare values of a row, so a very wide row does not dominate.
        order = np.lexsort((keys, rows))
        keys, rows = keys[order], rows[order]
        first = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
        rank = np.arange(len(rows)) - np.repeat(first, np.diff(np.r_[first, len(rows)]))
        keys, rows = keys[rank < RARE_PER_ROW], rows[rank < RARE_PER_ROW]
        index.row_rare = np.bincount(rows, minlength=len(index.row_table))
        order = np.argsort(keys, kind="stable")
        index.rare_keys, index.rare_rows = keys[order], rows[order]
        keys = np.concatenate([k for k, _ in multiset_parts])
        tables_ = np.concatenate([np.full(len(k), t, np.int32) for k, t in multiset_parts])
        order = np.argsort(keys, kind="stable")
        index.multiset_keys, index.multiset_table = keys[order], tables_[order]
        keys = np.concatenate([v for v, _ in column_parts]) if column_parts else np.zeros(0, np.uint64)
        ids = np.concatenate([np.full(len(v), c, np.int32) for v, c in column_parts]) if column_parts \
            else np.zeros(0, np.int32)
        unique, counts = np.unique(keys, return_counts=True)
        index.common = unique[counts > COMMON_COLUMNS]
        keep = ~np.isin(keys, index.common)
        order = np.argsort(keys[keep], kind="stable")
        index.column_keys, index.column_ids = keys[keep][order], ids[keep][order]
        index.column_table = np.array(column_tables, dtype=np.int32)
        keys = np.concatenate([v for v, _ in align_parts])
        ids = np.concatenate([np.full(len(v), c, np.int32) for v, c in align_parts])
        unique, counts = np.unique(keys, return_counts=True)
        index.align_common = unique[counts > ALIGN_COMMON]
        keep = ~_member(index.align_common, keys)
        order = np.argsort(keys[keep], kind="stable")
        index.align_keys, index.align_ids = keys[keep][order], ids[keep][order]
        index.align_table = np.array(align_tables, dtype=np.int32)
        index.align_local = np.array(align_locals, dtype=np.int32)
        return index

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self, protocol=5))

    @staticmethod
    def load(path: Path) -> "RowOverlapIndex":
        return pickle.loads(Path(path).read_bytes())

    def check(self, frame: pd.DataFrame) -> list[Finding]:
        """The findings of one candidate table, strongest first."""

        names, matrix, distinctive = frame_hashes(frame, CANDIDATE_ROWS)
        n = len(matrix)
        if not hasattr(self, "_chance"):
            self._chance = {}
        findings: dict[int, Finding] = {}

        def finding(t: int) -> Finding:
            return findings.setdefault(t, Finding(self.table_ids[t], candidate_rows=n))

        # Rare rows.
        rows, cols = np.nonzero(distinctive)
        if len(rows):
            pairs = np.unique(np.stack([matrix[rows, cols], rows.astype(np.uint64),
                                        distinctive[rows, cols].astype(np.uint64)], axis=1), axis=0)
            left = np.searchsorted(self.rare_keys, pairs[:, 0], "left")
            right = np.searchsorted(self.rare_keys, pairs[:, 0], "right")
            hit = right > left
            if hit.any():
                lengths = (right - left)[hit]
                candidate = np.repeat(pairs[hit, 1].astype(np.int64), lengths)
                positions = np.concatenate([np.arange(a, b) for a, b in zip(left[hit], right[hit])])
                evaluation = self.rare_rows[positions]
                values = np.repeat(pairs[hit, 0], lengths).view(np.int64)
                strength = np.repeat(pairs[hit, 2], lengths).astype(np.int64)
                # Count distinct shared values: an evaluation row can hold one value in many
                # columns (a minimum, a maximum and a mean that are equal).
                triples = np.unique(np.stack([candidate, evaluation, values, strength], axis=1), axis=0)
                both, inverse, counts = np.unique(triples[:, :2], axis=0, return_inverse=True, return_counts=True)
                has_strong = np.zeros(len(both), dtype=bool)
                np.logical_or.at(has_strong, inverse.ravel(), triples[:, 3] == STRONG)
                both, counts = both[has_strong], counts[has_strong]
                # Two shared rare values: a case for review. Three: a copy.
                for minimum, attribute in ((2, "pair_rows"), (SHARED_RARE, "rare_rows")):
                    strong = both[counts >= minimum]
                    for t in np.unique(self.row_table[strong[:, 1]]) if len(strong) else ():
                        mine = strong[self.row_table[strong[:, 1]] == t]
                        setattr(finding(int(t)), attribute, int(len(np.unique(mine[:, 0]))))
                        if attribute == "rare_rows":
                            finding(int(t)).examples.append(("rare", [int(r) for r in np.unique(mine[:, 0])[:3]]))
        # Schema rows.
        counts: dict[int, int] = {}
        for name in set(names):
            for t in self.name_tables.get(name, ()):
                counts[t] = counts.get(t, 0) + 1
        for t, shared in counts.items():
            if shared < MIN_SHARED_NAMES or shared < 0.5 * len(set(self.names[t])):
                continue
            # Compare rows only on the shared columns whose values agree. A copy can store one
            # column in another form (a log target, 0/1 for No/Yes), and that column alone
            # would make every row differ.
            agree = []
            for c in sorted(set(names) & set(self.names[t])):
                mine_c = np.unique(matrix[:, names.index(c)])
                theirs_c = np.unique(self.matrices[t][:, self.names[t].index(c)])
                mine_c, theirs_c = mine_c[mine_c != 0], theirs_c[theirs_c != 0]
                # Either side can be the larger table, so the test runs in both directions.
                if len(mine_c) and len(theirs_c) and max(_member(theirs_c, mine_c).mean(),
                                                          _member(mine_c, theirs_c).mean()) >= AGREEING_VALUES:
                    agree.append(c)
            if len(agree) < MIN_SHARED_NAMES:
                continue
            mine = matrix[:, [names.index(c) for c in agree]]
            theirs = self.matrices[t][:, [self.names[t].index(c) for c in agree]]
            # Equal rows count only if chance cannot explain them: the agreeing columns must
            # allow many more value combinations than the evaluation table has rows.
            # The chance rate: the share of the rows of one half of the evaluation table that
            # the other half also holds on these columns. Common value combinations (wine
            # reviews: country, points, price, variety) give a high rate.
            key = (t, tuple(agree))
            if key not in self._chance:
                tuples = tuple_hashes(theirs)
                half = _member(np.unique(tuples[0::2]), tuples[1::2]).mean() if len(tuples) > 1 else 0.0
                self._chance[key] = float(1 - (1 - half) ** 2)
            mine_tuples = tuple_hashes(mine)
            equal = _member(np.unique(tuple_hashes(theirs)), mine_tuples)
            f = finding(t)
            f.schema_rows, f.schema_columns = int(equal.sum()), len(agree)
            f.schema_coverage = len(agree) / max(len(set(self.names[t])), 1)
            # One repeated tuple (all zeros) is not a copy.
            f.schema_distinct = int(len(np.unique(mine_tuples[equal])))
            f.schema_chance = self._chance[key]
            f.examples.append(("schema", [int(r) for r in np.flatnonzero(equal)[:3]], agree))
        # Row multisets.
        multisets, enough = multiset_hashes(matrix)
        if enough.any():
            values = multisets[enough]
            left = np.searchsorted(self.multiset_keys, values, "left")
            right = np.searchsorted(self.multiset_keys, values, "right")
            hit = right > left
            if hit.any():
                lengths = (right - left)[hit]
                candidate = np.repeat(np.flatnonzero(hit), lengths)
                positions = np.concatenate([np.arange(a, b) for a, b in zip(left[hit], right[hit])])
                pairs = np.unique(np.stack([candidate, self.multiset_table[positions].astype(np.int64)], axis=1),
                                  axis=0)
                tables_, rows_ = np.unique(pairs[:, 1], return_counts=True)
                for t, count in zip(tables_, rows_):
                    finding(int(t)).multiset_rows = int(count)
                # A matched row with a rare value is strong evidence in a table of any size.
                candidate_rows = matrix[np.flatnonzero(enough)]
                with_distinctive = _member(self.rare_keys, candidate_rows.ravel()).reshape(
                    candidate_rows.shape).any(axis=1)
                keep = with_distinctive[pairs[:, 0]]
                tables_, rows_ = np.unique(pairs[keep, 1], return_counts=True)
                for t, count in zip(tables_, rows_):
                    finding(int(t)).multiset_distinct_rows = int(count)
        # Value alignment: rows equal on the columns whose values lie in one evaluation column.
        if getattr(self, "align_keys", None) is not None:
            options: dict[int, dict[int, list]] = {}
            informative = 0
            for c in range(matrix.shape[1]):
                values = np.unique(matrix[:, c][matrix[:, c] != 0])
                if len(values) < ALIGN_DISTINCT:
                    continue
                informative += 1
                values = values[~_member(self.align_common, values)]
                if len(values) < 3:
                    continue
                if len(values) > ALIGN_SAMPLE:
                    values = values[:: len(values) // ALIGN_SAMPLE][:ALIGN_SAMPLE]
                left = np.searchsorted(self.align_keys, values, "left")
                right = np.searchsorted(self.align_keys, values, "right")
                if not (right > left).any():
                    continue
                ids, hits = np.unique(np.concatenate([self.align_ids[a:b] for a, b in zip(left, right)]),
                                      return_counts=True)
                for column_id, count in zip(ids[hits >= ALIGN_CONTAINMENT * len(values)],
                                            hits[hits >= ALIGN_CONTAINMENT * len(values)]):
                    options.setdefault(int(self.align_table[column_id]), {}).setdefault(c, []).append(
                        (int(count), int(self.align_local[column_id])))
            for t, by_column in options.items():
                if len(by_column) < ALIGN_COLUMNS:
                    continue
                pairs, taken_e = [], set()
                for c, found in sorted(by_column.items(), key=lambda kv: len(kv[1])):
                    best = max(count for count, _ in found)
                    top = [e for count, e in found if count == best and e not in taken_e]
                    # Two evaluation columns that hold the values equally well: the same name decides.
                    same_name = [e for e in top if self.names[t][e] == names[c]]
                    choice = same_name[0] if same_name else top[0] if len(top) == 1 else None
                    if choice is not None:
                        pairs.append((c, choice))
                        taken_e.add(choice)
                # The aligned columns must be most of the candidate. Two columns of a wide table
                # (a city and its state) match rows of any table about the same places.
                if len(pairs) < ALIGN_COLUMNS or len(pairs) < ALIGN_COVERAGE * informative:
                    continue
                mine = tuple_hashes(matrix[:, [c for c, _ in pairs]])
                theirs, times = np.unique(tuple_hashes(self.matrices[t][:, [e for _, e in pairs]]), return_counts=True)
                # A matched row counts only if it is a specific row of the evaluation table: its
                # values on the aligned columns occur there at most ALIGN_REPEATS times.
                specific = theirs[times <= ALIGN_REPEATS]
                f = finding(t)
                f.aligned_rows, f.aligned_columns = int(_member(specific, mine).sum()), len(pairs)
                f.examples.append(("aligned", [(c, e) for c, e in pairs]))
        # Column containment.
        contained: dict[int, set[int]] = {}
        for c in range(matrix.shape[1]):
            values = np.unique(matrix[:, c][matrix[:, c] != 0])
            values = values[~_member(self.common, values)]
            if len(values) < MIN_DISTINCT or is_generic_integer(len(values), frame.iloc[:min(n, len(frame)), c]):
                continue
            left = np.searchsorted(self.column_keys, values, "left")
            right = np.searchsorted(self.column_keys, values, "right")
            if not (right > left).any():
                continue
            ids, hits = np.unique(np.concatenate([self.column_ids[a:b] for a, b in zip(left, right)]),
                                  return_counts=True)
            for column_id in ids[hits >= CONTAINMENT * len(values)]:
                contained.setdefault(int(self.column_table[column_id]), set()).add(c)
        self._last_contained = {t: sorted(c) for t, c in contained.items()}
        for t, columns in contained.items():
            if len(columns) >= 2:
                finding(t).contained_columns = len(columns)
                finding(t).examples.append(("columns", sorted(columns)))
        result = [f for f in findings.values()
                  if f.rare_rows or f.pair_rows >= 3 or f.schema_rows or f.multiset_rows >= 3 or f.contained_columns
                  or f.schema_columns >= TWIN_COLUMNS or f.aligned_rows]
        return sorted(result, key=lambda f: (not f.blocks, -f.rare_rows, -f.schema_rows, -f.multiset_rows))


#: The row statistics that the calibrated decision tests. Column containment is not in the
#: list: a shuffle of the columns does not change it, so it is no evidence about rows.
CALIBRATED = ("pair_rows", "schema_rows", "multiset_rows", "aligned_rows")
#: A schema twin: the candidate has this many columns of an evaluation table, by name and with
#: agreeing values, and they are this share of the columns of that table. A copy whose other
#: columns are transformed (a log, a scale) has no row evidence left; the schema is the evidence.
TWIN_COLUMNS, TWIN_COVERAGE = 5, 0.6
PERMUTATIONS = 3
#: Value alignment as the only row evidence needs this many aligned columns and this share of the rows.
ALIGNED_ALONE_COLUMNS, ALIGNED_ALONE_SHARE = 4, 0.5
MIN_Z = 6.0


def shuffled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The frame with each column permuted independently: the same values, other rows."""

    rng = np.random.default_rng(seed)
    return pd.DataFrame({i: frame.iloc[:, i].to_numpy()[rng.permutation(len(frame))]
                         for i in range(frame.shape[1])}).set_axis(frame.columns, axis=1)


def calibrated_check(index: RowOverlapIndex, frame: pd.DataFrame, seed: int = 0) -> list[dict]:
    """The evaluation tables whose rows the candidate holds more often than chance.

    Each row statistic of `RowOverlapIndex.check` is compared with the same statistic on
    copies of the candidate whose columns are shuffled independently. A shuffled copy keeps
    every value and every column, so it matches an evaluation table as often as an unrelated
    table with the same values does. A decision needs no threshold for the size of the tables
    or for the number of distinct values. A table is flagged when a statistic is at least
    five rows and 1% of the rows above its shuffled mean, with a z value of MIN_Z or more.

    ``kind`` is "copy" when whole rows match (shared column names or equal sorted values, or
    three shared rare values), "entities" when the rows share two rare values only, and
    "schema" for a schema twin without row evidence (TWIN_COLUMNS, TWIN_COVERAGE).
    """

    frame = frame.iloc[:CANDIDATE_ROWS]
    n = len(frame)
    observed = {f.table_id: f for f in index.check(frame)}
    if not observed or n < 5:
        return []
    null: dict[str, dict[str, float]] = {t: dict.fromkeys(CALIBRATED + ("rare_rows",), 0.0) for t in observed}
    for p in range(PERMUTATIONS):
        for f in index.check(shuffled(frame, seed + p)):
            if f.table_id in null:
                for name in null[f.table_id]:
                    null[f.table_id][name] += getattr(f, name)
    flagged = []
    for table_id, f in observed.items():
        tests = {}
        for name in CALIBRATED + ("rare_rows",):
            p0 = (null[table_id][name] + 0.5) / (PERMUTATIONS * n + 1)
            excess = getattr(f, name) - n * p0
            tests[name] = (excess, excess / max((n * p0 * (1 - p0)) ** 0.5, 1e-9))
        significant = [name for name, (excess, z) in tests.items() if excess >= max(5, 0.01 * n) and z >= MIN_Z]
        if significant == ["aligned_rows"] and not (
                f.aligned_columns >= ALIGNED_ALONE_COLUMNS and tests["aligned_rows"][0] >= ALIGNED_ALONE_SHARE * n):
            # Aligned columns alone also match lists of places and tables of prices. Without
            # other row evidence they count only for most rows of a table, on several columns.
            significant = []
        if set(significant) <= {"pair_rows"}:
            # Shared pairs of values alone also come from structure inside a row (two near
            # dates). They count only when they are far above the shuffled level.
            if getattr(f, "pair_rows") < 3 * null[table_id]["pair_rows"] / PERMUTATIONS + 5:
                significant = []
        twin = f.schema_columns >= TWIN_COLUMNS and f.schema_coverage >= TWIN_COVERAGE
        if not significant and not twin:
            continue
        kind = "schema" if not significant else "entities" if set(significant) <= {"pair_rows"} else "copy"
        flagged.append({"evaluation": table_id, "kind": kind, "significant": significant, "rows": n,
                        "observed": {name: int(getattr(f, name)) for name in tests},
                        "shuffled_mean": {name: round(null[table_id][name] / PERMUTATIONS, 2) for name in tests}})
    return flagged
