"""The one place that decides where a results figure goes.

Every figure script writes through ``figure_path``. The function puts a figure
in ``<results>/figures/<benchmark>/<group>/<name>``:

- The group comes from the first rule in ``GROUPS`` whose prefix starts the
  file name.
- The benchmark is the suite that the file name names as a hyphen-separated
  token (``beyondarena``, ``strable``, ``multabench``, ``multabench-image`` or ``aggregate``). A
  name with no suite token takes the default benchmark of its rule.

``aggregate`` holds the figures that pool the games of the three suites into
one fit. ``cross-suite`` holds the figures that show the suites side by side,
one panel per suite. ``legacy`` holds the figures of the old TabArena and
LLM-benchmark pipeline. A name that no rule covers is an error, so a new figure
needs a rule here before it can be written. Sidecar files (``.caption.txt``,
``-tables.csv``, ``.coverage.json``) go next to their figure, because the
scripts derive them from the figure path.

``output_path`` gives a script's output: the default ``figure_path``, or an
explicit ``--output`` after ``checked_output`` accepts it. ``checked_output``
guards an explicit ``--output``. A path inside the results tree must be the
path that ``figure_path`` gives for its name. A path outside the results tree
(a scratch preview) is accepted as it is.

    figure_path("elo-vs-k-strable-classification.png")
    -> results/figures/strable/elo-vs-k/elo-vs-k-strable-classification.png
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

SUITES = ("beyondarena", "strable", "multabench")
AGGREGATE = "aggregate"
CROSS_SUITE = "cross-suite"
LEGACY = "legacy"
#: The image half of MulTaBench, a board of its own. It is not in SUITES: no
#: pooled figure draws it.
IMAGE_SUITE = "multabench-image"
BENCHMARKS = (*SUITES, IMAGE_SUITE, AGGREGATE, CROSS_SUITE, LEGACY)
#: A suite token in a file name: the suite name between hyphens or before the extension.
_SUITE_TOKEN = re.compile(r"(?:^|-)(" + "|".join((IMAGE_SUITE, *SUITES, AGGREGATE)) + r")(?=$|[-.])")

#: (file-name prefix, group directory, default benchmark), first match wins:
#: put a longer prefix before a shorter one that it starts with. The default
#: benchmark applies only to a name with no suite token.
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("baseline-leaderboard", "leaderboard", CROSS_SUITE),
    ("leaderboard_scaling_", "leaderboard-cache", LEGACY),
    ("tabgym_", "tabgym-eval-slice", LEGACY),
    ("elo-vs-k-", "elo-vs-k", CROSS_SUITE),
    ("auc-vs-k-", "elo-vs-k", CROSS_SUITE),
    ("llm-lead-", "elo-vs-k", CROSS_SUITE),
    ("elo-", "elo", CROSS_SUITE),
    ("scale-ladder-", "scale-ladder", "beyondarena"),
    ("ensemble-weight-", "ensemble", AGGREGATE),
    ("model-size-ladder-", "model-size", CROSS_SUITE),
    ("model-family-", "model-size", CROSS_SUITE),
    ("lora-rank-gap", "lora-rank", CROSS_SUITE),
    ("lora-vs-full-finetune", "training-recipe", CROSS_SUITE),
    ("template-format-", "training-recipe", CROSS_SUITE),
    ("anonymization-", "anonymization", "beyondarena"),
    ("numeric-gap-", "masked-channels", "multabench"),
    ("text-gap-", "masked-channels", "multabench"),
    ("image-gap-", "image-gap", IMAGE_SUITE),
    ("image-embedding-gap-", "image-gap", IMAGE_SUITE),
    ("schema-card-", "schema-cards", CROSS_SUITE),
    ("self-card-", "schema-cards", CROSS_SUITE),
    ("sft-evidence-", "sft-evidence", CROSS_SUITE),
    ("tabula-real-target-", "tabula", CROSS_SUITE),
    ("beyondarena-tabula-", "tabula", "beyondarena"),
    ("strable-tabula-", "tabula", "strable"),
    ("multabench-tabula-", "tabula", "multabench"),
    ("aggregate-tabula-", "tabula", AGGREGATE),
    ("too-wide-", "too-wide", "beyondarena"),
    ("epoch-study", "training-recipe", "beyondarena"),
    ("instruct-vs-base", "training-recipe", "beyondarena"),
    ("support-bagging-paired-suites-", "training-recipe", CROSS_SUITE),
    ("support-bagging-", "training-recipe", "beyondarena"),
    ("training-data-arms-", "training-recipe", AGGREGATE),
    ("kmix128-vs-", "training-recipe", CROSS_SUITE),
    ("regression-tail-filter", "training-recipe", CROSS_SUITE),
    ("label-diagnostics-", "labels", "beyondarena"),
    ("product-sentiment-name-reliance", "labels", "multabench"),
    ("wrong-class-names", "labels", AGGREGATE),
    ("class-coverage-", "labels", AGGREGATE),
    ("calibration-", "calibration", "aggregate"),
    ("conclusions-", "conclusions", "beyondarena"),
    ("explorer-", "explorer", CROSS_SUITE),
    ("protocol-metrics", "protocols", CROSS_SUITE),
    ("regression-readout", "protocols", CROSS_SUITE),
    ("regression-mantissa", "protocols", CROSS_SUITE),
    ("regression-bin-ruler", "protocols", CROSS_SUITE),
    ("regression-bins-vs-plain", "protocols", CROSS_SUITE),
    ("training-cost-", "compute", CROSS_SUITE),
    ("training-config", "compute", CROSS_SUITE),
    ("inference-time-", "compute", CROSS_SUITE),
)


def _rule(name: str) -> tuple[str, str, str]:
    for rule in GROUPS:
        if name.startswith(rule[0]):
            return rule
    raise ValueError(f"no figure group for {name!r}: add a rule to GROUPS in figures/figure_paths.py")


def figure_group(name: str) -> str:
    """The group directory of the figure file ``name``."""

    return _rule(name)[1]


def figure_benchmark(name: str) -> str:
    """The benchmark directory of the figure file ``name``."""

    default = _rule(name)[2]
    found = _SUITE_TOKEN.search(name)
    return found.group(1) if found else default


def figure_dir(name: str) -> Path:
    """``<benchmark>/<group>``, relative to ``<results>/figures``."""

    return Path(figure_benchmark(name)) / figure_group(name)


def figure_path(name: str, results: Path | str | None = None) -> Path:
    """The path of the figure file ``name`` (or a sidecar of it) under ``results``.

    The function makes the directory, so the caller can write at once.
    """

    if Path(name).name != name:
        raise ValueError(f"figure_path takes a file name, not a path: {name!r}")
    root = Path(results) if results is not None else RESULTS
    path = root / "figures" / figure_dir(name) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def checked_output(path: Path | str, results: Path | str | None = None) -> Path:
    """``path`` if it is the right place for its figure, else a ``SystemExit``."""

    path = Path(path)
    root = (Path(results) if results is not None else RESULTS).resolve()
    if not path.resolve().is_relative_to(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    expected = figure_path(path.name, root)
    if path.resolve() != expected.resolve():
        raise SystemExit(f"{path} is not the place for this figure; write it to {expected} "
                         "(figures/figure_paths.py) or to a path outside the results tree")
    return path


def output_path(given: Path | str | None, name: str, results: Path | str | None = None) -> Path:
    """The ``--output`` the user gave, checked, or else ``figure_path(name)``."""

    if given is None:
        return figure_path(name, results)
    return checked_output(given, results)
