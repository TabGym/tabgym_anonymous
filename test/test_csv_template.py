"""Tests of the CSV template (tabgym.prompting.csv_template) and the code that reads its prompts."""

import pytest

from tabgym.benchmark.vllm_scoring import split_query
from tabgym.prompting.csv_template import CSV_ANSWER, convert_natural_v2, is_csv_prompt
from tabgym.post_training.records import require_prompt_ending

NATURAL = '''A tabular prediction task drawn from web tables.

Task: predict "Age Group" for the query row.

Allowed answer symbols:
- B = "19 to 64 Years"
- A = "65 to 84 Years"

Labeled examples:

[Labeled example 1]
- "Gender": "Female"
- "Isolate Id": 211276
- "Source": "Smith, \\"J\\"\\nnext line"
- "Drug": <MISSING>
Answer: B

[Labeled example 2]
- "Gender": "Male"
- "Isolate Id": 2.5
- "Source": "INT: Wound"
- "Drug": "Ampicillin"
Answer: A

[Query row]
- "Gender": "Female"
- "Isolate Id": 3
- "Source": "x"
- "Drug": "Imipenem"
Answer:'''

CSV = '''A tabular prediction task drawn from web tables.

Task: predict "Age Group" for the last row.

Allowed answer symbols:
- B = "19 to 64 Years"
- A = "65 to 84 Years"

Gender,Isolate Id,Source,Drug,Age Group
Female,211276,"Smith, ""J""\\nnext line",, B
Male,2.5,INT: Wound,Ampicillin, A
Female,3,x,Imipenem,'''


def test_convert_keeps_the_opening_and_writes_one_line_per_row():
    assert convert_natural_v2(NATURAL, 2) == CSV


def test_zero_shot_prompt_has_the_header_and_the_query_row():
    zero = NATURAL.split("\n\nLabeled examples:")[0] + '''

[Query row]
- "Gender": "Female"
- "Drug": "x, y"
Answer:'''
    assert convert_natural_v2(zero, 0).endswith('Gender,Drug,Age Group\nFemale,"x, y",')


def test_wrong_support_count_is_refused():
    with pytest.raises(ValueError):
        convert_natural_v2(NATURAL, 3)


def test_answers_of_labeled_rows_are_found_with_their_space():
    assert [m.group(1) for m in CSV_ANSWER.finditer(CSV)] == [" B", " A"]
    assert is_csv_prompt(CSV) and not is_csv_prompt(NATURAL)


def test_csv_prompt_passes_the_direct_ending_check():
    require_prompt_ending(CSV, "direct", purpose="test")
    with pytest.raises(ValueError):
        require_prompt_ending(CSV, "reasoning", purpose="test")


def test_shared_prefix_split_is_before_the_query_line():
    head, marker, tail = split_query(CSV)
    assert marker == "\n" and tail == "Female,3,x,Imipenem," and head + marker + tail == CSV


def test_renderer_refuses_the_csv_template():
    from tabgym.prompting.render import RenderingConfig, render_training_example

    with pytest.raises(ValueError, match="tabgym-csv-v1"):
        render_training_example(None, None, RenderingConfig(template_version="tabgym-csv-v1"))


def test_a_line_break_in_a_column_name_stays_on_the_header_line():
    named = NATURAL.replace('"Source"', '"Source\\nof sample"')
    converted = convert_natural_v2(named, 2)
    assert "Source\\nof sample" in converted
    assert [m.group(1) for m in CSV_ANSWER.finditer(converted)] == [" B", " A"]
