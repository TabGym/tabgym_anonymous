"""Draw a figure that the model explorer page saved as a matplotlib spec.

The explorer page (``tools/export_model_explorer.py``) has a "Save matplotlib
spec" button. It writes a JSON file with the plotted lines, the reference lines,
the axis ticks and labels, and the chosen print width. This script draws that
spec with matplotlib in the paper style of ``figures/paper_style.py``: 8 pt
labels, 7 pt ticks and legend, at the 3.25 in column width or the 6.75 in text
width. The legend is above the axes, in the spec's order (the page orders it
from the strongest to the weakest at the smallest plotted x). The figure has
at most a one-line title.

A spec of kind ``breakdown`` (the Breakdown view) is drawn as two panels: the
anonymization cost as horizontal stacked bars in two removal orders, and a
forest plot of every other effect with its 95% interval. They sit side by side
at text width and one above the other at column width. Each bar segment has an
outline and a capped whisker for its interval. A spec with several k puts the
bars of each k under a "k = ..." head and gives each forest row one dot per k,
in the colour of its k.

The page's "Send" button stores the same spec as a document of the
page's database (``figures/<name>``, the spec as text under ``spec``). This
script also takes a saved copy of that document.

The output is ``results/figures/<benchmark>/explorer/<name>.pdf`` and a 300 dpi
PNG next to it, or the paths that ``--output`` gives.

Several spec files give one figure at text width, with one panel for each
spec, the titles of ``--titles`` and one legend. All the specs must plot the
same models. ``--rename OLD NEW`` changes a legend name, and ``--no-title``
removes the figure title. ``--legend-suffix SEP`` keeps only the text after the
last ``SEP`` of each legend name, so panels of different models that plot the
same k share one legend. ``--columns N`` puts N panels in each row.
``--share-y`` gives all panels one y axis, and ``--share-y row`` one y axis in
each row. ``--union-legend`` lets the panels plot different models.

A figure of one spec with many lines has these options. ``--end-labels`` writes
each name at the right end of its line, in the colour of the line, and draws no
legend. ``--bands NAME ...`` keeps the interval band of the named lines only.
``--color NAME HEX`` and ``--dash NAME PATTERN`` set the colour and the dash
pattern of a line, ``--size`` sets the print width, and
``--label-offset NAME DX DY`` moves an end label by DX and DY points. A NAME is
the legend name after ``--rename``.

Usage: python figures/plot_explorer_figure.py SPEC.json [SPEC.json ...] [--titles ...] [--output PATH.pdf]
"""

from __future__ import annotations

import argparse
import re
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter

from figures.figure_paths import output_path
from figures.paper_style import BODY, COLUMN, SMALL, TEXT, axis_title, paper_fonts

SURFACE, INK, MUTED, GRID, SPINE = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe8", "#c9c8c4"
AXES_HEIGHT = 1.9
LINE_WIDTH = 1.5
REF_DASH = (0, (3.7, 1.6))


def title_size(title: str, width: float) -> float:
    """The one-line title's font size: the body size, shrunk to at most 6 pt so it fits ``width`` inches."""

    needed = TextPath((0, 0), title, size=BODY).get_extents().width
    room = width * 72 - 16
    return BODY if needed <= room else max(6.0, BODY * room / needed)


#: The dash of an untrained LLM, the page's UNTRAINED_DASH, for specs saved before the page drew it.
UNTRAINED_DASH = "6 3"
UNTRAINED = re.compile(r"\b(untrained|pre-SFT)\b")


def dash_of(pattern: str):
    """The page's dash pattern (pixels at a 2 px line) as a matplotlib linestyle."""

    if not pattern:
        return "-"
    # Print lengths are 0.75 of the page's; matplotlib scales dashes by the line width.
    return (0, tuple(float(v) * 0.75 / LINE_WIDTH for v in pattern.split()))


def formatter(spec: dict) -> FuncFormatter:
    fmt = spec["yformat"]
    return FuncFormatter(lambda value, _: format(value, fmt))


def legend_rows(names: list[str], width: float) -> tuple[int, int]:
    """``(columns, rows)`` of the widest legend of ``names`` that fits ``width`` inches.

    matplotlib fills a legend column by column, and each column is as wide as
    its longest entry: a handle of 2.6 em, a 0.8 em pad, the text and a 1.2 em
    gap to the next column."""

    texts = [TextPath((0, 0), name, size=SMALL).get_extents().width for name in names]
    extra = (2.6 + 0.8 + 1.2) * SMALL
    for columns in range(len(names), 0, -1):
        rows = math.ceil(len(names) / columns)
        widths = [max(texts[i:i + rows]) + extra for i in range(0, len(names), rows)]
        if sum(widths) <= width * 72 - 4:
            return columns, rows
    return 1, len(names)


def is_multi(spec: dict) -> bool:
    return len(spec.get("ks") or []) > 1


def stack_rows(spec: dict) -> list[dict]:
    """The rows of the stack panel, top to bottom: a ``k = ...`` head per k when there are several, then one bar per removal order."""

    rows = []
    for k in dict.fromkeys(stack.get("k") for stack in spec["stacks"]):
        if is_multi(spec):
            rows.append({"head": f"k = {k}"})
        rows += [stack for stack in spec["stacks"] if stack.get("k") == k]
    return rows


def draw_stacks(ax, spec: dict) -> None:
    """The anonymization cost in two removal orders, as horizontal stacked bars from zero.

    Each segment has a dark outline. The 95% interval of the level after a
    segment is a capped whisker in the colour of that segment. The channel key
    is a framed legend above the axes."""

    fmt = spec["yformat"]
    rows = stack_rows(spec)
    heights = [0.7 if "head" in row else 1.0 for row in rows]
    tops = [sum(heights[:i]) for i in range(len(rows))]
    total_height = sum(heights)
    positions = [total_height - top - height / 2 for top, height in zip(tops, heights)]
    values = [v for stack in spec["stacks"] for seg in stack["segments"]
              for v in (seg["from"], seg["to"], *((seg["lo"], seg["hi"]) if spec.get("bands") else ())) if v is not None]
    span = (max(values + [0]) - min(values + [0])) or 1
    seen = {}
    for y, row in zip(positions, rows):
        if "head" in row:
            continue
        for seg in row["segments"]:
            low, high = sorted((seg["from"], seg["to"]))
            ax.barh(y, high - low, left=low, height=0.6, color=seg["color"], alpha=0.55, zorder=3,
                    label=None if seg["label"] in seen else seg["label"])
            ax.barh(y, high - low, left=low, height=0.6, fill=False, edgecolor=INK, linewidth=0.6, zorder=3)
            seen[seg["label"]] = seg["color"]
            # A segment under 12% of the axis gets no label; it would not fit.
            # With intervals on, the whiskers cross the bar, so a segment gets no value label.
            if high - low >= 0.12 * span and not spec.get("bands"):
                ax.text((low + high) / 2, y, format(seg["to"] - seg["from"], fmt), ha="center", va="center",
                        fontsize=SMALL - 1, color=INK, zorder=4)
            if spec.get("bands") and seg["lo"] is not None:
                ax.errorbar(seg["to"], y, xerr=[[seg["to"] - seg["lo"]], [seg["hi"] - seg["to"]]], fmt="none",
                            ecolor=seg["color"], elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=4)
        last = row["segments"][-1]
        total = last["to"]
        has_ci = spec.get("bands") and last["lo"] is not None
        edge = min(total, last["lo"]) if total < 0 and has_ci else max(total, last["hi"]) if has_ci else total
        ax.annotate(format(total, fmt), (edge, y), xytext=(-2.5 if total < 0 else 2.5, 0), textcoords="offset points",
                    ha="right" if total < 0 else "left", va="center", fontsize=SMALL - 0.5, color=INK, zorder=4)
    ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_yticks(positions)
    labels = ax.set_yticklabels([row.get("head", row.get("label")) for row in rows])
    for label, row in zip(labels, rows):
        if "head" in row:
            label.set_fontweight("bold")
            label.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.1, total_height + 0.1)
    low, high = min(values + [0]), max(values + [0])
    # The side where the totals sit gets room for their labels past the whiskers.
    totals = [stack["segments"][-1]["to"] for stack in spec["stacks"]]
    ax.set_xlim(low - (0.3 if min(totals) < 0 else 0.08) * span, high + (0.3 if max(totals) > 0 else 0.08) * span)
    ax.xaxis.set_major_formatter(formatter(spec))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid(axis="x", color=SPINE, linewidth=0.5, linestyle=(0, (2, 2)), zorder=0)
    ax.set_xlabel(axis_title(spec["ylabel"]), color=INK)
    handles = [Patch(facecolor=color, alpha=0.55, edgecolor=INK, linewidth=0.5) for color in seen.values()]
    ax.legend(handles, list(seen), loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=len(seen) if spec.get("size") == "text" else 2, frameon=True, edgecolor=SPINE, fancybox=False, fontsize=SMALL - 0.5,
              handlelength=1.0, columnspacing=0.8, borderaxespad=0)


def draw_forest(ax, spec: dict) -> None:
    """Every other effect on its own: a dot and its 95% interval, grouped, against the plain prompt."""

    rows, previous = [], None
    for row in spec["forest"]:
        if row["group"] != previous:
            rows.append({"head": row["group"]})
            previous = row["group"]
        rows.append(row)
    ks, multi = spec.get("ks") or [], is_multi(spec)
    # With several k, a row is taller and its dots sit one under the other, the smallest k on top.
    step = 0.22
    arm = max(1.0, step * len(ks) + 0.2) if multi else 1.0
    heights = [1.0 if "head" in row else arm for row in rows]
    tops = [sum(heights[:i]) for i in range(len(rows))]
    total = sum(heights)
    positions = [total - top - height / 2 for top, height in zip(tops, heights)]
    for y, row in zip(positions, rows):
        if "head" in row:
            continue
        for point in row.get("points", [row]):
            offset = (ks.index(point["k"]) - (len(ks) - 1) / 2) * step if multi else 0.0
            py = y - offset
            if spec.get("bands") and point["lo"] is not None:
                ax.plot([point["lo"], point["hi"]], [py, py], color=point["color"], linewidth=1.1, zorder=3)
            ax.plot(point["v"], py, "o", color=point["color"], markersize=3.0 if multi else 3.5, markeredgewidth=0, zorder=4)
        if multi:
            ax.axhline(y - arm / 2, color=GRID, linewidth=0.6, zorder=1)
    if multi:
        handles = [Line2D([], [], marker="o", linestyle="", color=color, markersize=3.5, markeredgewidth=0)
                   for color in spec["kcolors"]]
        ax.legend(handles, [f"k = {k}" for k in ks], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ks),
                  frameon=False, fontsize=SMALL - 0.5, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
    # An absolute scale (the Bagging view) has no zero line.
    if spec.get("zero", True):
        ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_yticks(positions)
    labels = ax.set_yticklabels([row.get("head", row.get("label")) for row in rows])
    for label, row in zip(labels, rows):
        if "head" in row:
            label.set_fontweight("bold")
            label.set_color(MUTED)
    ax.set_ylim(-0.2, total + 0.2)
    ax.xaxis.set_major_formatter(formatter(spec))
    ax.set_xlabel(axis_title(spec["ylabel"]), color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.8, length=3.5)


def draw_breakdown(spec: dict):
    """The Breakdown view: stacked decomposition and forest, side by side at text width, stacked at column width."""

    paper_fonts()
    width = TEXT if spec.get("size") == "text" else COLUMN
    has_stacks, has_forest = bool(spec["stacks"]), bool(spec["forest"])
    rows_per_arm = max(1.0, 0.22 * len(spec["ks"]) + 0.2) if is_multi(spec) else 1.0
    forest_rows = rows_per_arm * len(spec["forest"]) + len({row["group"] for row in spec["forest"]})
    forest_height = 0.45 + 0.13 * forest_rows + (0.15 if is_multi(spec) else 0.0)
    title_height = 0.2 if spec.get("showTitle") and spec.get("title") else 0.0
    side = width == TEXT and has_stacks and has_forest
    stack_height = 0.75 + 0.2 * sum(0.7 if "head" in row else 1.0 for row in stack_rows(spec))
    # Constrained layout on subfigures: each panel gets its own margins, so the forest's long
    # labels do not push the bars to the right.
    if side:
        height = max(stack_height, forest_height) + title_height
        fig = plt.figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
        # Several k put eight bars and a longer key in the stack panel, so it gets more of the width.
        parts = fig.subfigures(1, 2, width_ratios=(1.15, 1.5) if is_multi(spec) else (1, 1.5))
    elif has_stacks and has_forest:
        height = stack_height + forest_height + title_height
        fig = plt.figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
        parts = fig.subfigures(2, 1, height_ratios=(stack_height, forest_height))
    else:
        height = (stack_height if has_stacks else forest_height) + title_height
        fig = plt.figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
        parts = [fig]
    axes = [part.subplots() for part in parts]
    for part in parts:
        part.set_facecolor(SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        style_axes(ax)
    if has_stacks:
        draw_stacks(axes[0], spec)
    if has_forest:
        draw_forest(axes[-1], spec)
    if title_height:
        fig.suptitle(spec["title"], x=0.01, ha="left", fontsize=title_size(spec["title"], width), color=INK)
    return fig


def plot_lines(ax, spec: dict) -> list:
    """Draw the lines, bands and reference lines of ``spec`` on ``ax``, and return the legend handles."""

    ax.set_facecolor(SURFACE)
    if not spec.get("xlinear"):
        ax.set_xscale("log", base=2)
    # The page shades the gap between a paired curve and its reference: rows of [x, reference, child].
    for gap in spec.get("gaps", []):
        ax.fill_between([p[0] for p in gap["points"]], [p[1] for p in gap["points"]], [p[2] for p in gap["points"]],
                        color=gap["color"], alpha=0.16, linewidth=0, zorder=1)
    handles = []
    for entry in spec["entries"]:
        color = entry["color"]
        if entry.get("ref"):
            value, low, high = entry["value"]
            if spec.get("bands") and low is not None:
                ax.axhspan(low, high, color=color, alpha=0.08, linewidth=0, zorder=1)
            ax.axhline(value, color=color, linewidth=1, linestyle=REF_DASH, zorder=2)
            handles.append(Line2D([], [], color=color, linewidth=1, linestyle=REF_DASH, label=entry["name"]))
            continue
        xs = [point[0] for point in entry["points"]]
        ys = [point[1] for point in entry["points"]]
        if spec.get("bands") and len(xs) > 1 and all(point[2] is not None for point in entry["points"]):
            ax.fill_between(xs, [point[2] for point in entry["points"]], [point[3] for point in entry["points"]],
                            color=color, alpha=0.13, linewidth=0, zorder=1)
        # An untrained LLM is dashed, also in a spec saved before the page drew it so.
        dash = entry.get("dash", "") or (UNTRAINED_DASH if UNTRAINED.search(entry["name"]) else "")
        style = dash_of(dash)
        ax.plot(xs, ys, color=color, linewidth=LINE_WIDTH, linestyle=style, marker="o", markersize=3.5,
                markeredgewidth=0, zorder=3)
        handles.append(Line2D([], [], color=color, linewidth=LINE_WIDTH, linestyle=style, marker="o",
                              markersize=3.5, markeredgewidth=0, label=entry["name"]))
    if spec.get("zero"):
        ax.axhline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_xticks(spec["xticks"])
    ax.set_xticklabels(spec["xticklabels"])
    ax.minorticks_off()
    ax.set_xlim(*spec["xlim"])
    ax.yaxis.set_major_formatter(formatter(spec))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    style_axes(ax)
    ax.set_xlabel(axis_title(spec["xlabel"]), color=INK)
    return handles


def draw(spec: dict):
    if spec.get("kind") == "breakdown":
        return draw_breakdown(spec)
    paper_fonts()
    width = TEXT if spec.get("size") == "text" else COLUMN
    entries = spec["entries"]
    columns, rows = legend_rows([entry["name"] for entry in entries], width) if entries else (1, 0)
    end_labels = bool(spec.get("endLabels"))
    if end_labels:
        rows = 0
    title_height = 0.2 if spec.get("showTitle") and spec.get("title") else 0.0
    legend_height = rows * 0.135 + (0.05 if rows else 0.0)
    height = AXES_HEIGHT + 0.55 + title_height + legend_height
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    handles = plot_lines(ax, spec)
    if end_labels:
        handles = []
    ax.set_ylabel(axis_title(spec["ylabel"]), color=INK)
    top = 0.04 / height
    if title_height:
        fig.text(0.01, 1 - top, spec["title"], ha="left", va="top", fontsize=title_size(spec["title"], width), color=INK)
        top += title_height / height
    if handles:
        fig.legend(handles=reading_order(handles, columns), loc="upper left", bbox_to_anchor=(0.005, 1 - top), ncol=columns, frameon=False,
                   fontsize=SMALL, handlelength=2.6, columnspacing=1.2, borderaxespad=0)
        top += legend_height / height
    right = 1.0
    if end_labels:
        # The right margin holds the longest name and a gap of 6 pt.
        longest = max(TextPath((0, 0), entry["name"], size=SMALL).get_extents().width for entry in entries)
        right = 1 - (longest + 6) / 72 / width
    fig.tight_layout(rect=(0, 0, right, 1 - top), pad=0.3)
    if end_labels:
        label_line_ends(ax, spec)
    return fig


def label_line_ends(ax, spec: dict) -> None:
    """Write the name of each line at its last point, in the colour of the line.

    A line that reaches the largest x gets its name in the right margin. Names that
    would overlap there move apart, from the lowest line up. A line that stops before
    the largest x gets its name below and left of its last point. ``labelOffsets`` in
    the spec moves a name by ``(dx, dy)`` points.
    """

    fig = ax.figure
    fig.canvas.draw()
    lines = [entry for entry in spec["entries"] if not entry.get("ref")]
    last_x = max(entry["points"][-1][0] for entry in lines)
    offsets = spec.get("labelOffsets", {})
    to_points = 72 / fig.dpi
    margin = []
    for entry in lines:
        x, y = entry["points"][-1][:2]
        dx, dy = offsets.get(entry["name"], (0, 0))
        if x < last_x:
            ax.annotate(entry["name"], xy=(x, y), xytext=(-3 + dx, -4 + dy), textcoords="offset points",
                        ha="right", va="top", fontsize=SMALL, color=entry["color"], annotation_clip=False)
        else:
            margin.append([ax.transData.transform((x, y))[1], entry, dx, dy])
    margin.sort(key=lambda item: item[0])
    placed = spread([item[0] for item in margin], SMALL * 1.2 / to_points)
    for (pixel, entry, dx, dy), y_pixel in zip(margin, placed):
        ax.annotate(entry["name"], xy=entry["points"][-1][:2],
                    xytext=(5 + dx, (y_pixel - pixel) * to_points + dy), textcoords="offset points",
                    ha="left", va="center", fontsize=SMALL, color=entry["color"], annotation_clip=False)


def spread(positions: list[float], gap: float) -> list[float]:
    """Move sorted ``positions`` apart until neighbours are ``gap`` apart, and keep each group centred.

    Positions that are too close join into a block. The block keeps the mean of the
    positions that it holds, so a label stays as near to its line as its neighbours allow.
    """

    blocks = []  # each block: [sum of wanted positions, count]
    for position in positions:
        blocks.append([position, 1])
        while len(blocks) > 1:
            (total, count), (below_total, below_count) = blocks[-1], blocks[-2]
            top_of_below = below_total / below_count + (below_count - 1) * gap / 2
            bottom_of_this = total / count - (count - 1) * gap / 2
            if bottom_of_this - top_of_below >= gap:
                break
            blocks[-2:] = [[total + below_total, count + below_count]]
    placed = []
    for total, count in blocks:
        start = total / count - (count - 1) * gap / 2
        placed += [start + index * gap for index in range(count)]
    return placed


def reading_order(handles: list, columns: int) -> list:
    """Reorder ``handles`` so that a legend of ``columns`` columns reads left to right, then top to bottom.

    matplotlib fills a legend column by column. Its first ``len % columns`` columns get one more row.
    """

    rows, extra = divmod(len(handles), columns)
    grid = [[handles[row * columns + column] for column in range(columns)] for row in range(rows)]
    last = handles[rows * columns:]
    order = []
    for column in range(columns):
        order += [grid[row][column] for row in range(rows)]
        if column < extra:
            order.append(last[column])
    return order


def draw_panels(specs: list[dict], titles: list[str], per_row: int | None = None, share_y: bool | str = False,
                union_legend: bool = False):
    """Draw several line specs as panels at text width, with one panel title each and one legend.

    The legend comes from the first spec, so all specs must plot the same models. Each
    spec's lines are put in the order of the first spec. With ``union_legend``, the panels
    can plot different models: the legend has each name one time, and lines of the same
    name must have the same colour and dash in every panel. ``per_row`` panels go in each
    row (default: one row). ``share_y`` is ``"all"`` (or true) for one y axis over all
    panels, or ``"row"`` for one y axis in each row.
    """

    names = [[entry["name"] for entry in spec["entries"]] for spec in specs]
    same = all(sorted(other) == sorted(names[0]) for other in names[1:])
    if not same and not union_legend:
        raise SystemExit(f"the panels plot different models: {names}")
    if same:
        for spec in specs[1:]:
            spec["entries"].sort(key=lambda entry: names[0].index(entry["name"]))
    # The legend names: those of the first panel, then each new name of a later panel.
    legend_names = list(dict.fromkeys(name for panel in names for name in panel))
    paper_fonts()
    columns, rows = legend_rows(legend_names, TEXT)
    # Full rows: the reading order moves entries between columns, so a column must not get wider.
    columns = math.ceil(len(legend_names) / rows)
    legend_height = rows * 0.135 + 0.05
    title_height = 0.17
    per_row = per_row or len(specs)
    grid_rows = math.ceil(len(specs) / per_row)
    # A grid of several rows uses lower panels, so that it fits on one page.
    axes_height = AXES_HEIGHT if grid_rows == 1 else 0.95
    height = grid_rows * (axes_height + 0.55 + title_height) + legend_height
    fig, grid = plt.subplots(grid_rows, per_row, figsize=(TEXT, height), facecolor=SURFACE,
                             sharey={True: "all", False: "none"}.get(share_y, share_y), squeeze=False)
    axes = grid.ravel()
    for ax in axes[len(specs):]:
        ax.set_visible(False)
    by_name = {}
    for index, (ax, spec, title) in enumerate(zip(axes, specs, titles)):
        for handle in plot_lines(ax, spec):
            by_name.setdefault(handle.get_label(), handle)
        ax.set_title(title, fontsize=BODY, color=INK, pad=4)
        if index % per_row == 0:
            ax.set_ylabel(axis_title(spec["ylabel"]), color=INK)
        if index + per_row < len(specs):
            # Only the lowest panel of each column names the x axis.
            ax.set_xlabel("")
    handles = [by_name[name] for name in legend_names]
    top = 0.04 / height
    fig.legend(handles=reading_order(handles, columns), loc="upper center", bbox_to_anchor=(0.5, 1 - top), ncol=columns, frameon=False,
               fontsize=SMALL, handlelength=2.6, columnspacing=1.2, borderaxespad=0)
    top += legend_height / height
    fig.tight_layout(rect=(0, 0, 1, 1 - top), pad=0.3, w_pad=0.8, h_pad=1.0 if grid_rows > 1 else None)
    return fig


def read_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    # A figure sent with the page's "Send" button is a database document that
    # holds the spec as text, either bare or under the reader's "data" key.
    spec = spec.get("data", spec) if "spec" not in spec and "entries" not in spec else spec
    if "spec" in spec:
        spec = json.loads(spec["spec"]) if isinstance(spec["spec"], str) else spec["spec"]
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path, nargs="+",
                        help="the JSON file that the explorer page saved; several files give one panel each")
    parser.add_argument("--titles", nargs="+", default=None, help="one panel title for each spec file")
    parser.add_argument("--rename", nargs=2, action="append", default=[], metavar=("OLD", "NEW"),
                        help="show the legend name OLD as NEW")
    parser.add_argument("--no-title", action="store_true", help="draw no figure title")
    parser.add_argument("--legend-suffix", default=None, metavar="SEP",
                        help="show only the text after the last SEP of each legend name")
    parser.add_argument("--columns", type=int, default=None, help="panels in each row (default: one row)")
    parser.add_argument("--share-y", nargs="?", const="all", default=False, choices=("all", "row"),
                        help="give all panels one y axis, or with 'row' one y axis in each row")
    parser.add_argument("--union-legend", action="store_true",
                        help="let the panels plot different models, with each name one time in the legend")
    parser.add_argument("--end-labels", action="store_true",
                        help="write each name at the right end of its line, with no legend")
    parser.add_argument("--bands", nargs="+", default=None, metavar="NAME",
                        help="keep the interval band of these lines only")
    parser.add_argument("--color", nargs=2, action="append", default=[], metavar=("NAME", "HEX"))
    parser.add_argument("--dash", nargs=2, action="append", default=[], metavar=("NAME", "PATTERN"),
                        help="the dash pattern of a line, as lengths on the page, for example '6 3'")
    parser.add_argument("--size", choices=("column", "text"), default=None, help="the print width")
    parser.add_argument("--label-offset", nargs=3, action="append", default=[], metavar=("NAME", "DX", "DY"),
                        help="move an end label by DX and DY points")
    parser.add_argument("--output", type=Path, default=None,
                        help="default results/figures/<benchmark>/explorer/<name>.pdf; a PNG goes next to it")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    specs = [read_spec(path) for path in args.spec]
    renames = dict(args.rename)
    for spec in specs:
        if args.no_title:
            spec["showTitle"] = False
        for entry in spec.get("entries", []):
            entry["name"] = renames.get(entry["name"], entry["name"])
            if args.legend_suffix:
                entry["name"] = entry["name"].rsplit(args.legend_suffix, 1)[-1]
            entry["color"] = dict(args.color).get(entry["name"], entry.get("color"))
            entry["dash"] = dict(args.dash).get(entry["name"], entry.get("dash", ""))
            if args.bands is not None and entry["name"] not in args.bands and "points" in entry:
                entry["points"] = [[point[0], point[1], None, None] for point in entry["points"]]
        if args.size:
            spec["size"] = args.size
        if args.end_labels:
            spec["endLabels"] = True
            spec["labelOffsets"] = {name: (float(dx), float(dy)) for name, dx, dy in args.label_offset}
    if len(specs) > 1 and (not args.titles or len(args.titles) != len(specs)):
        raise SystemExit("give one --titles entry for each spec file")
    name = specs[0]["name"] if specs[0]["name"].startswith("explorer-") else f"explorer-{specs[0]['name']}"
    if len(specs) > 1:
        name += "-panels"
    pdf = output_path(args.output, f"{name}.pdf", args.results)
    fig = (draw_panels(specs, args.titles, args.columns, args.share_y, args.union_legend) if len(specs) > 1 else draw(specs[0]))
    fig.savefig(pdf, facecolor=SURFACE)
    fig.savefig(pdf.with_suffix(".png"), dpi=300, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {pdf} and {pdf.with_suffix('.png')}")


if __name__ == "__main__":
    main()
