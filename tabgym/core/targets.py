"""Task-specific target contracts shared by prompting, training, and evaluation.

Regression targets remain continuous. The helpers in this module do not bin
values and never estimate scale or fallback statistics from query targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
import re
from collections.abc import Iterable

import numpy as np


class TaskType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


_NUMERIC_PATTERN = re.compile(
    r"^[\t ]*([+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?)[\t ]*$"
)


NUMERIC_NOTATIONS = ("general", "positional")
#: Positional notation switches to scientific outside this magnitude range, where
#: a fixed-point string would be mostly zeros.
_POSITIONAL_MIN, _POSITIONAL_MAX = 1e-4, 1e15


@dataclass(frozen=True)
class RegressionTargetConfig:
    """Frozen rendering, parsing, and reward settings for continuous targets.

    ``general`` renders with Python's ``g`` format at ``significant_digits``:
    exact for short numbers, scientific once the exponent reaches the digit
    count, so at five digits 142142 becomes 1.4214e+05. ``positional`` keeps an
    integer-valued number exact (identifiers, years and counts stay readable),
    rounds any other number to ``significant_digits`` and writes it in fixed
    notation, falling back to scientific only below 1e-4 or at 1e15 and above.
    """

    significant_digits: int = 10
    scale_epsilon: float = 1e-8
    notation: str = "general"

    def __post_init__(self) -> None:
        if self.significant_digits < 1:
            raise ValueError("significant_digits must be positive")
        if not math.isfinite(self.scale_epsilon) or self.scale_epsilon <= 0:
            raise ValueError("scale_epsilon must be finite and positive")
        if self.notation not in NUMERIC_NOTATIONS:
            raise ValueError(f"notation must be one of {NUMERIC_NOTATIONS}")


@dataclass(frozen=True)
class NumericParseResult:
    value: float | None
    valid: bool
    reason: str | None = None


@dataclass(frozen=True)
class RegressionReference:
    """Statistics estimated solely from a support or training target vector."""

    median: float
    scale: float
    scale_kind: str
    count: int


def render_numeric(value: float, config: RegressionTargetConfig | None = None) -> str:
    """Render one finite number with a locale-independent, deterministic grammar."""

    cfg = config or RegressionTargetConfig()
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("regression targets must be finite")
    if number == 0:
        number = 0.0  # avoid emitting a semantically meaningless '-0'
    if cfg.notation == "positional":
        magnitude = abs(number)
        if number.is_integer() and magnitude < _POSITIONAL_MAX:
            return str(int(number))
        rounded = float(format(number, f".{cfg.significant_digits}g"))
        if rounded == 0 or _POSITIONAL_MIN <= abs(rounded) < _POSITIONAL_MAX:
            return np.format_float_positional(rounded, trim="-")
        return format(rounded, f".{cfg.significant_digits}g")
    return format(number, f".{cfg.significant_digits}g")


#: How a regression answer is written after `Answer:` (RenderingConfig.target_transform).
#: "" is the raw target under the render's digit rule. The other three move only
#: the answer channel; feature cells keep numeric_config, so an arm's feature
#: text is byte-identical to the plain render and the arms are episode-paired.
#: The bin rulers: 100 centres on BIN_CLIP*sinh(c*u)/sinh(c), u evenly spaced in
#: [-1, 1], with the curve c of each name ("bins100" is c = 3). c = 0 is the limit
#: BIN_CLIP*u: evenly spaced centres. The bin-curve ablation of 2026-12-06 trains
#: one run on each ruler.
BIN_TRANSFORMS = {"bins100": 3.0, "bins100-linear": 0.0, "bins100-sinh1": 1.0,
                  "bins100-sinh2": 2.0, "bins100-sinh4": 4.0}
ANSWER_TRANSFORMS = ("", "zscore", *BIN_TRANSFORMS, "mantissa")

#: zscore writes (value - support median) / support scale with two decimals. The
#: clip only matters for an epsilon-scale support (constant targets), where z
#: would otherwise be unbounded; the rendered example records the clip.
ZSCORE_CLIP = 99.99
ZSCORE_DECIMALS = 2

#: bins100 is RagPFN's ruler: 100 centres on 10*sinh(3u)/sinh(3), u evenly spaced
#: in [-1, 1], so bins are about 0.06 z apart near zero and 0.6 z apart at the
#: tails, and z is clipped to +-10 before the nearest centre is taken.
BIN_COUNT = 100
BIN_CURVE = 3.0
BIN_CLIP = 10.0

#: mantissa writes the raw value as [-]d.dde[+-]dd: three significant digits and
#: an explicit exponent, so every answer has one shape and the scale is one
#: exponent token rather than the digit count.
MANTISSA_DIGITS = 3


def is_bin_transform(name: str | None) -> bool:
    """True for a bin ruler of BIN_TRANSFORMS: the answer is a two-digit bin index."""

    return name in BIN_TRANSFORMS


def bin_centres(transform: str = "bins100") -> np.ndarray:
    """The BIN_COUNT centres of a bin ruler of BIN_TRANSFORMS, in z units."""

    curve = BIN_TRANSFORMS[transform]
    u = np.linspace(-1.0, 1.0, BIN_COUNT)
    if curve == 0:
        return BIN_CLIP * u
    return BIN_CLIP * np.sinh(curve * u) / math.sinh(curve)


_BIN_CENTRES = {name: bin_centres(name) for name in BIN_TRANSFORMS}


@dataclass(frozen=True)
class AnswerTransform:
    """Forward and inverse of one ANSWER_TRANSFORMS entry.

    ``loc`` and ``scale`` are the episode's support median and support scale
    (SourceEpisode.regression_fallback and regression_scale), estimated from the
    support alone. The raw and mantissa transforms ignore them.
    """

    name: str = ""

    def __post_init__(self) -> None:
        if self.name not in ANSWER_TRANSFORMS:
            raise ValueError(f"target_transform must be one of {ANSWER_TRANSFORMS}")

    @property
    def uses_support_statistics(self) -> bool:
        return self.name == "zscore" or is_bin_transform(self.name)

    def _z(self, value: float, loc: float, scale: float) -> float:
        if not math.isfinite(loc) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("the answer transform needs a finite location and a positive scale")
        return (float(value) - float(loc)) / float(scale)

    def forward(
        self, value: float, *, loc: float | None = None, scale: float | None = None,
        config: RegressionTargetConfig | None = None,
    ) -> tuple[str, bool]:
        """The answer string for a target, and whether the clip changed it."""

        number = float(value)
        if not math.isfinite(number):
            raise ValueError("regression targets must be finite")
        if self.name == "":
            return render_numeric(number, config), False
        if self.name == "mantissa":
            if number == 0:
                number = 0.0
            return format(number, f".{MANTISSA_DIGITS - 1}e"), False
        if loc is None or scale is None:
            raise ValueError(f"the {self.name} transform needs the support median and scale")
        z = self._z(number, loc, scale)
        if self.name == "zscore":
            clipped = abs(z) > ZSCORE_CLIP
            z = max(-ZSCORE_CLIP, min(ZSCORE_CLIP, z))
            text = format(z, f".{ZSCORE_DECIMALS}f")
            if float(text) == 0:
                text = format(0.0, f".{ZSCORE_DECIMALS}f")  # no "-0.00"
            return text, clipped
        clipped = abs(z) > BIN_CLIP
        z = max(-BIN_CLIP, min(BIN_CLIP, z))
        index = int(np.argmin(np.abs(_BIN_CENTRES[self.name] - z)))
        return f"{index:02d}", clipped

    def invert(
        self, parsed: float, *, loc: float | None = None, scale: float | None = None,
    ) -> float:
        """The target-unit value of a parsed answer."""

        value = float(parsed)
        if not math.isfinite(value):
            raise ValueError("a parsed answer must be finite")
        if self.name in {"", "mantissa"}:
            return value
        if loc is None or scale is None:
            raise ValueError(f"the {self.name} transform needs the support median and scale")
        if not math.isfinite(loc) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("the answer transform needs a finite location and a positive scale")
        if self.name == "zscore":
            return value * float(scale) + float(loc)
        index = int(round(value))
        index = max(0, min(BIN_COUNT - 1, index))
        return float(_BIN_CENTRES[self.name][index]) * float(scale) + float(loc)

    def task_line(self) -> str:
        """The prompt line that says what the answer is."""

        if self.name == "zscore":
            return (
                "The answer is the target in support units: (value - support median) "
                "/ support spread, written with two decimals."
            )
        if is_bin_transform(self.name):
            return "The answer is a two-digit bin index from 00 to 99 on the support scale."
        if self.name == "mantissa":
            return (
                "The answer must be one finite number in scientific notation with "
                "three significant digits."
            )
        return "The answer must be one finite number in decimal or scientific notation."


def parse_numeric(text: str) -> NumericParseResult:
    """Strictly parse a complete numeric answer; surrounding prose is invalid."""

    match = _NUMERIC_PATTERN.fullmatch(text)
    if match is None:
        return NumericParseResult(None, False, "invalid_numeric_grammar")
    value = float(match.group(1))
    if not math.isfinite(value):
        return NumericParseResult(None, False, "non_finite")
    return NumericParseResult(value, True)


def regression_reference(
    support_targets: Iterable[float],
    config: RegressionTargetConfig | None = None,
) -> RegressionReference:
    """Median fallback and scale, estimated from support/training targets only.

    IQR is preferred. Constant or nearly constant supports fall back to standard
    deviation and then to an epsilon floor, with the chosen rule recorded.
    """

    cfg = config or RegressionTargetConfig()
    values = np.asarray(list(support_targets), dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("support_targets must contain at least one value")
    if not np.isfinite(values).all():
        raise ValueError("support_targets must all be finite")

    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    if iqr > cfg.scale_epsilon:
        scale, scale_kind = iqr, "iqr"
    else:
        std = float(np.std(values))
        if std > cfg.scale_epsilon:
            scale, scale_kind = std, "std"
        else:
            scale, scale_kind = cfg.scale_epsilon, "epsilon"
    return RegressionReference(
        median=float(np.median(values)),
        scale=scale,
        scale_kind=scale_kind,
        count=int(values.size),
    )
