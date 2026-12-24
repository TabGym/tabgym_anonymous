"""Print sizes and fonts for the figures that the manuscript includes.

ICML sets a column at 3.25 in and the text at 6.75 in. A figure drawn at its
print width with 7 to 8 pt fonts keeps those fonts when LaTeX scales it by
one, so the PNG in ``results/figures`` and the PDF in the paper show the same
layout. A script calls ``paper_fonts()`` before it makes its figure and takes
its size from ``COLUMN`` or ``TEXT``.
"""

from __future__ import annotations

import matplotlib

#: Print widths in inches.
COLUMN = 3.25
TEXT = 6.75
#: Font sizes in points: body text, ticks and legend.
BODY = 8.0
SMALL = 7.0


def paper_fonts() -> None:
    """Set the matplotlib font sizes to the print sizes."""

    matplotlib.rcParams.update({
        "font.size": BODY,
        "axes.titlesize": BODY,
        "axes.labelsize": BODY,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def column_size(height: float = 2.9) -> tuple[float, float]:
    """A single-column figure of ``height`` inches."""

    return (COLUMN, height)


def text_size(height: float = 2.6) -> tuple[float, float]:
    """A full-width figure of ``height`` inches."""

    return (TEXT, height)


def size_shades(base: str, sizes) -> dict:
    """One shade of the hex colour ``base`` for each model size in ``sizes``.

    All sizes of one LLM family share a hue. The smallest size gets the lightest
    shade and the largest the darkest. The model explorer page uses the same
    formula (``assignShades``), so a family has the same shades in both. One
    size keeps ``base``.
    """

    sizes = sorted(set(sizes))
    if len(sizes) < 2:
        return {size: base for size in sizes}
    span = min(0.9, 0.55 + 0.15 * (len(sizes) - 2))
    value = int(base.lstrip("#"), 16)
    channels = (value >> 16, (value >> 8) & 255, value & 255)
    out = {}
    for index, size in enumerate(sizes):
        t = -span / 2 + span * index / (len(sizes) - 1)
        target = 255 if t < 0 else 0
        out[size] = "#" + "".join(f"{round(c + (target - c) * abs(t)):02x}" for c in channels)
    return out


#: Words that stay in lower case inside an axis title.
_SMALL_WORDS = frozenset({"a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "per", "vs", "by", "at"})


def axis_title(text: str) -> str:
    """``text`` in title case, for an axis title.

    Each line starts with a capital letter. A word that has a capital letter, a digit or
    math in it (``nRMSE``, ``1000s``, ``$k$``) and the symbol ``k`` keep their form."""

    def word(token: str, first: bool) -> str:
        lead = len(token) - len(token.lstrip("("))
        core = token[lead:]
        if not core or core.rstrip("),") == "k" or any(c.isupper() or c.isdigit() or c == "$" for c in core):
            return token
        if not first and core.rstrip("),").lower() in _SMALL_WORDS:
            return token
        return token[:lead] + core[0].upper() + core[1:]

    return "\n".join(
        " ".join(word(token, index == 0) for index, token in enumerate(line.split(" "))) for line in text.split("\n")
    )
