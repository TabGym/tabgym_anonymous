import math

import pytest

from tabgym.core.targets import (
    RegressionTargetConfig,
    parse_numeric,
    regression_reference,
    render_numeric,
)


@pytest.mark.parametrize("value", [-1.25, 0.0, 1.0, 1.2e20, 3.4e-12])
def test_numeric_render_parse_round_trip(value):
    rendered = render_numeric(value, RegressionTargetConfig(significant_digits=12))
    parsed = parse_numeric(rendered)
    assert parsed.valid
    assert parsed.value == pytest.approx(value, rel=1e-11, abs=1e-14)


@pytest.mark.parametrize("text", ["", "value=3", "3 kg", "nan", "inf", "1 2"])
def test_numeric_parser_rejects_noncanonical_answers(text):
    assert not parse_numeric(text).valid


def test_regression_reference_uses_robust_support_scale():
    ref = regression_reference([0.0, 1.0, 2.0, 3.0])
    assert ref.scale_kind == "iqr"
    assert ref.scale > 0



def test_nonfinite_targets_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        render_numeric(math.inf)
    with pytest.raises(ValueError, match="finite"):
        regression_reference([1.0, math.nan])


@pytest.mark.parametrize("value, expected", [
    (142142.0, "142142"),          # integer-valued: exact, not 1.4214e+05
    (2021.0, "2021"),
    (-7.0, "-7"),
    (2158899.2, "2158900"),        # rounded to five digits, fixed notation
    (99.87921922, "99.879"),
    (-0.40426275, "-0.40426"),
    (0.00516571, "0.0051657"),
    (3.4e-12, "3.4e-12"),          # below 1e-4: scientific
    (1.2e20, "1.2e+20"),           # at or above 1e15: scientific
    (0.0, "0"),
])
def test_positional_notation_keeps_integers_exact_and_avoids_scientific(value, expected):
    cfg = RegressionTargetConfig(significant_digits=5, notation="positional")
    rendered = render_numeric(value, cfg)
    assert rendered == expected
    assert parse_numeric(rendered).valid


def test_general_notation_is_unchanged():
    assert render_numeric(142142.0, RegressionTargetConfig(significant_digits=5)) == "1.4214e+05"
    assert render_numeric(2158899.2) == "2158899.2"
