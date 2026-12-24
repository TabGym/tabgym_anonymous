"""Legend order for every results figure: the strongest model first.

A figure
script computes one score per model at the ranking point (k=4 when the figure
has a k dimension), and this module turns those scores into the legend order.
The order comes from the data, so a result sync that changes the ranking also
changes the legend on the next redraw.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TypeVar

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)


def _usable(value: float | None) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def strongest_first(
    scores: Mapping[K, float | None],
    *,
    higher_is_better: bool = True,
    fallback: Mapping[K, float | None] | None = None,
    extras: Iterable[K] = (),
) -> list[K]:
    """Return the keys of ``scores`` from the strongest to the weakest.

    ``scores`` holds each model's value at the ranking point. A model with no
    usable score goes after the ranked models, in order of its ``fallback``
    value (for example its value at the smallest k it has), and a model with
    neither goes last. ``extras`` are entries that are not models (an anchor
    line, chance, a style key); they come after all models, in the given order.
    Ties keep a stable order by the key's string form.
    """

    sign = -1.0 if higher_is_better else 1.0
    extras = [key for key in extras if key not in scores]
    fallback = fallback or {}
    ranked = [key for key in scores if _usable(scores[key])]
    backed = [key for key in scores if not _usable(scores[key]) and _usable(fallback.get(key))]
    rest = [key for key in scores if not _usable(scores[key]) and not _usable(fallback.get(key))]
    ranked.sort(key=lambda key: (sign * float(scores[key]), str(key)))
    backed.sort(key=lambda key: (sign * float(fallback[key]), str(key)))
    rest.sort(key=str)
    return ranked + backed + rest + extras


def column_major(items: Sequence[T], ncol: int) -> list[T]:
    """Reorder ``items`` so a legend with ``ncol`` columns reads row by row.

    Matplotlib fills a legend column by column, with the first ``n % ncol``
    columns one entry longer. This function gives the order that puts
    ``items[r * ncol + c]`` in row ``r`` of column ``c``, so the reading order,
    left to right and then top to bottom, is the order of ``items``.
    """

    items = list(items)
    ncol = max(1, min(int(ncol), len(items) or 1))
    return [items[index] for column in range(ncol) for index in range(column, len(items), ncol)]


def ordered_legend(
    handles: Sequence[T],
    labels: Sequence[str],
    order: Sequence[str],
    *,
    ncol: int = 1,
) -> tuple[list[T], list[str]]:
    """Sort ``handles`` and ``labels`` into ``order``, ready for ``legend(...)``.

    Labels that ``order`` does not name keep their relative order after the
    named ones. With ``ncol > 1`` the result is also reordered by
    :func:`column_major`, so the legend reads from left to right.
    """

    position = {label: index for index, label in enumerate(order)}
    pairs = sorted(
        zip(handles, labels),
        key=lambda pair: (position.get(pair[1], len(position)),),
    )
    pairs = column_major(pairs, ncol)
    return [handle for handle, _ in pairs], [label for _, label in pairs]
