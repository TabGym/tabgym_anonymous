"""The CSV template (``tabgym-csv-v1``): the rows of a natural-v2 prompt as one CSV table.

A CSV prompt keeps the opening of its natural-v2 prompt (the description, the
task line, the allowed answers), with the task line ending "for the last row."
in place of "for the query row.". The rows follow as one CSV table: a header
line with the feature names in natural-v2's order and the target name last,
one line for each labeled row that ends in ``, <answer>``, and the query row as
the last line, which ends in ``,``. The completion is ``" <answer>"``, so the
answer of a labeled row and the answer of the query are the same token after
the comma.

Cells are the natural-v2 cell text without its JSON quotes: a string cell is the
decoded string with each line break written as the two characters ``\\n`` (as
natural-v2 shows it; a column name likewise), a number or a boolean stays as written, and a missing cell
(the rendering's missing token) is an empty field, as is an empty string. A field
that holds a comma or a double quote is quoted the CSV way (RFC 4180), with its
double quotes doubled. Each row is one physical line, so the answer of a labeled
row is the last field of its line.

The prompts come from natural-v2 prompts by text (``convert_natural_v2``,
``tools/convert_template_parallel.py --template tabgym-csv-v1``), so the CSV twin
of a render shows the same rows of the same episodes. The renderer does not
write this template itself.
"""

from __future__ import annotations

import csv
import io
import json
import re

CSV_TEMPLATE_VERSION = "tabgym-csv-v1"

#: The opening of the labeled rows and the header of each row in a natural-v2 prompt.
_SUPPORT_HEADER = "\n\nLabeled examples:\n\n"
_BLOCK_HEADER = re.compile(r"^\[(?:Labeled example \d+|Query row)\]$")
_FEATURE_LINE = re.compile(r'^- ("(?:[^"\\]|\\.)*"): (.*)$')
_TASK_LINE = re.compile(r"(?m)^(Task: predict .*) for the query row\.$")
#: The answer of a labeled row in a CSV prompt: the last field of a data line, after ", ".
CSV_ANSWER = re.compile(r"(?m),( [^\r\n,\"]+)$")


def is_csv_prompt(prompt: str) -> bool:
    """Whether a direct prompt is a CSV prompt: it ends at the comma before the query answer."""

    return prompt.endswith(",") and "\nAnswer:" not in prompt


def _cell(text: str, missing_token: str) -> str:
    text = text.strip()
    if text == missing_token:
        return ""
    if text.startswith('"'):
        return json.loads(text).replace("\n", "\\n")
    return text


def _rows(body: str, missing_token: str) -> tuple[list[str], list[list[str]]]:
    """(feature names, one list of fields per row, with the answer last) of the row blocks of a prompt."""

    names: list[str] | None = None
    rows: list[list[str]] = []
    for block in body.split("\n\n"):
        lines = block.split("\n")
        if not _BLOCK_HEADER.match(lines[0]):
            raise ValueError(f"expected a row header, found {lines[0][:60]!r}")
        if not lines[-1].startswith("Answer:"):
            raise ValueError("expected each row block to end with its Answer line")
        features = []
        for line in lines[1:-1]:
            match = _FEATURE_LINE.match(line)
            if match is None:
                raise ValueError(f"expected a feature line, found {line[:60]!r}")
            features.append((json.loads(match.group(1)).replace("\n", "\\n"), _cell(match.group(2), missing_token)))
        block_names = [name for name, _ in features]
        if names is None:
            names = block_names
        elif block_names != names:
            raise ValueError("the rows of a prompt must list the same features in the same order")
        answer = lines[-1][len("Answer:"):].strip()
        if "," in answer or '"' in answer:
            raise ValueError(f"an answer with a comma or a double quote cannot be a CSV answer field: {answer!r}")
        rows.append([value for _, value in features] + [answer])
    return names or [], rows


def _line(fields: list[str]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="", quoting=csv.QUOTE_MINIMAL).writerow(fields)
    return out.getvalue()


def convert_natural_v2(prompt: str, support_count: int, missing_token: str = "<MISSING>") -> str:
    """The CSV prompt of a natural-v2 direct prompt with ``support_count`` labeled rows."""

    if not prompt.endswith("\nAnswer:"):
        raise ValueError("expected a natural-v2 direct prompt that ends at 'Answer:'")
    opening, task_lines = _TASK_LINE.subn(r"\1 for the last row.", prompt, count=1)
    if task_lines != 1:
        raise ValueError("expected one task line")
    target = re.search(r'(?m)^Task: predict ("(?:[^"\\]|\\.)*") for the last row\.$', opening)
    if support_count:
        head, marker, body = opening.partition(_SUPPORT_HEADER)
        if not marker:
            raise ValueError("expected the labeled examples opening")
    else:
        head, marker, body = opening.rpartition("\n\n[Query row]\n")
        if not marker:
            raise ValueError("expected the query row header")
        body = "[Query row]\n" + body
    names, rows = _rows(body, missing_token)
    if len(rows) != support_count + 1:
        raise ValueError(f"expected {support_count} labeled rows and the query row, found {len(rows)} rows")
    if rows[-1][-1]:
        raise ValueError("the query row must end at its empty answer")
    lines = [_line(names + [json.loads(target.group(1)).replace("\n", "\\n")])]
    lines += [_line(row[:-1]) + ", " + row[-1] for row in rows[:-1]]
    lines.append(_line(rows[-1][:-1]) + ",")
    return head + "\n\n" + "\n".join(lines)
