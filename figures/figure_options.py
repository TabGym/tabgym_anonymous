"""Figure-wide switches for what every results figure draws.

Both are off by default: figures show lines, bars and points without interval
bands or error bars, and every point is a plain dot rather than a per-series
marker shape. Set the environment variable to
``1`` to turn one back on for a run, e.g.

    TABGYM_FIGURE_INTERVALS=1 TABGYM_FIGURE_MARKERS=1 ops/refresh_figures.sh

``SHOW_INTERVALS`` gates drawing only. Scripts still compute their bootstrap
intervals, so tables and captions that report an interval as a number keep it.
``SHOW_MARKERS`` gates the marker shapes (squares, triangles, diamonds...);
with it off every marker is a circle, so the dots on lines stay.
"""

from __future__ import annotations

import os

import matplotlib


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


SHOW_INTERVALS = _flag("TABGYM_FIGURE_INTERVALS")
SHOW_MARKERS = _flag("TABGYM_FIGURE_MARKERS")


def marker(shape: str) -> str:
    """``shape`` when marker shapes are on, otherwise a dot (no marker stays none)."""

    return shape if SHOW_MARKERS or not shape else "o"

# PDF figures embed text as TrueType (Type 42), never as Type 3 outlines: the
# ICML style accepts only Type 1 and TrueType fonts in the final PDF.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
