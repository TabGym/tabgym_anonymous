"""How a regression point estimate is read from the decoder.

``greedy`` takes the greedy string, which is what every cell scored before
2026-11 did. A digit-by-digit decoder is multimodal and its mode is not the
RMSE-optimal point: on the sampling spike of 2026-10-23 (9B chat regression
256k, MulTaBench five-digit renders, 16 samples at temperature 1) the median of
the samples beat the greedy string on R² by +0.056 at k=32 and +0.115 at k=4.
``sample_median`` draws ``samples`` answers at ``temperature`` and takes the
median of the parsed values. The median commutes with the monotone answer
transforms (tabgym.core.targets.AnswerTransform), so it is taken in the answer space
and inverted once. ``expected_bin`` is for the bins100 transform only: it scores
the 100 bin strings as candidates and takes the expectation of the bin centres
under the softmax, the Bayes estimate for the squared-error metric.

The mode enters ``EvaluationJobConfig.evaluation_id`` and the episode_llm
record when it is not greedy, so a greedy cell is never resumed or reused by a
sampled one.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any
from collections.abc import Sequence

import numpy as np

REGRESSION_DECODINGS = ("greedy", "sample_median", "expected_bin")
DEFAULT_SAMPLES = 16
DEFAULT_TEMPERATURE = 1.0


@dataclass(frozen=True)
class RegressionDecoding:
    mode: str = "greedy"
    samples: int = DEFAULT_SAMPLES
    temperature: float = DEFAULT_TEMPERATURE

    def __post_init__(self) -> None:
        if self.mode not in REGRESSION_DECODINGS:
            raise ValueError(f"regression_decoding must be one of {REGRESSION_DECODINGS}")
        if self.samples < 1:
            raise ValueError("regression_samples must be positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("regression_temperature must be positive")

    @property
    def is_greedy(self) -> bool:
        return self.mode == "greedy"

    def identity(self) -> dict[str, Any]:
        """The fields that enter an evaluation identity; empty for greedy."""

        if self.is_greedy:
            return {}
        if self.mode == "expected_bin":
            return {"regression_decoding": self.mode}
        return {
            "regression_decoding": self.mode,
            "regression_samples": self.samples,
            "regression_temperature": self.temperature,
        }

    def record(self) -> dict[str, Any]:
        """The fields written into a prediction row or an output payload."""

        return {"decoding": self.mode, **{k: v for k, v in self.identity().items()
                                          if k != "regression_decoding"}}

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> RegressionDecoding:
        mode = row.get("decoding", "greedy")
        return cls(mode, row.get("regression_samples", DEFAULT_SAMPLES),
                   row.get("regression_temperature", DEFAULT_TEMPERATURE))


def sample_seed(episode_id: str) -> int:
    """A per-episode sampling seed, so a rescore draws the same samples."""

    digest = hashlib.sha256(episode_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31 - 1)


def combine_samples(values: Sequence[float | None]) -> tuple[float | None, dict[str, Any]]:
    """The median of the parsed samples, and what the samples looked like.

    ``None`` when no sample parsed; the caller then applies the frozen
    support-median fallback as it does for a greedy parse failure.
    """

    parsed = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    stats = {"sample_count": len(values), "samples_parsed": int(parsed.size)}
    if parsed.size == 0:
        return None, {**stats, "sample_iqr": None}
    q25, q75 = np.percentile(parsed, [25, 75])
    return float(np.median(parsed)), {**stats, "sample_iqr": float(q75 - q25)}
