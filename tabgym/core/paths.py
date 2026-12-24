"""One artifact root, so a config file runs unchanged on any machine.

The three machines this project runs on mount the artifact tree under different
prefixes (``/home/user`` on Cluster, ``/data/home/user`` on box-a).
Configs spell the prefix ``${TABGYM_ARTIFACT_ROOT}``, or ``${TABGYM_REPO}`` for
the few paths that point into the checkout. Both expand at load time, and
``TrainingJobConfig.job_id`` hashes the root-relative form, so one recipe has
one identity on every host.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

#: Environment variable naming this machine's artifact tree; ``ops/env.sh``
#: exports it.
ARTIFACT_ROOT_ENV = "TABGYM_ARTIFACT_ROOT"

#: Environment variable naming this machine's checkout. Evaluation configs point
#: at the training config that produced the adapter, which lives in the
#: repository. ``ops/env.sh`` exports this one too.
REPO_ROOT_ENV = "TABGYM_REPO"

#: The literal prefix a portable config writes. Spelled with braces so it is
#: unambiguous in a path and greppable in a JSON file.
ARTIFACT_ROOT_TOKEN = "${" + ARTIFACT_ROOT_ENV + "}"
REPO_ROOT_TOKEN = "${" + REPO_ROOT_ENV + "}"

DEFAULT_ARTIFACT_ROOT_DIRNAME = "tabgym-artifacts"

#: Absolute prefixes this project has already written artifacts and configs
#: under. They are recognized so an identity computed from a pre-migration
#: config, a migrated config, and a config resolved on the other machine all
#: agree. Removing an entry silently changes the identity of every job that
#: referenced it, so they are pinned rather than derived.
LEGACY_ARTIFACT_ROOTS: tuple[str, ...] = (
    "/home/user/tabgym-artifacts",
    "/data/home/user/tabgym-artifacts",
)

#: The same, for checkouts. A sweep may submit from a dated throw-away clone, so
#: this cannot enumerate every checkout; it only has to recognize the two the
#: committed configs were written against.
LEGACY_REPO_ROOTS: tuple[str, ...] = (
    "/home/user/tabgym",
    "/data/home/user/tabgym",
)


def repo_root() -> Path:
    """This machine's checkout of the project.

    Derived from this module's own location by default, so it is right in a
    throw-away dated worktree without anything being exported.
    """

    declared = os.environ.get(REPO_ROOT_ENV, "").strip()
    if declared:
        return Path(declared).expanduser()
    return Path(__file__).resolve().parents[2]


def artifact_root() -> Path:
    """This machine's artifact tree.

    ``$TABGYM_ARTIFACT_ROOT`` when set, otherwise ``~/tabgym-artifacts``,
    which is what every machine's default already resolved to.
    """

    declared = os.environ.get(ARTIFACT_ROOT_ENV, "").strip()
    if declared:
        return Path(declared).expanduser()
    return Path.home() / DEFAULT_ARTIFACT_ROOT_DIRNAME


def _roots() -> tuple[tuple[str, Path], ...]:
    """The portable tokens, paired with what they mean on this machine.

    The artifact tree comes first: a checkout that happens to sit inside the
    artifact tree must still resolve its artifacts as artifacts.
    """

    return (
        (ARTIFACT_ROOT_TOKEN, artifact_root()),
        (REPO_ROOT_TOKEN, repo_root()),
    )


def _split_token(value: str) -> tuple[str, str] | None:
    """Return ``(token, remainder)`` for a leading root token, or None.

    A bare ``$TABGYM_ARTIFACT_ROOT`` is accepted on input for the same reason a
    shell accepts it, but is never written back out.
    """

    for token, _ in _roots():
        bare = "$" + token[2:-1]
        for spelling in (token, bare):
            if value == spelling:
                return token, ""
            if value.startswith(spelling + "/"):
                return token, value[len(spelling) + 1:]
    return None


def resolve_artifact_path(value: str | os.PathLike | None) -> str | None:
    """Expand a config path against this machine's artifact root.

    ``${TABGYM_ARTIFACT_ROOT}/x`` and ``~/x`` expand. Anything else, absolute or
    relative, is returned unchanged, so a path outside the artifact tree and a
    one-off command-line argument keep meaning exactly what they say.
    """

    if value is None:
        return None
    text = os.fspath(value)
    if not text:
        return text
    split = _split_token(text)
    if split is not None:
        token, remainder = split
        base = dict(_roots())[token]
        return str(base / remainder) if remainder else str(base)
    if text.startswith("~"):
        return str(Path(text).expanduser())
    return text


def _known_roots() -> tuple[tuple[str, str], ...]:
    """Every ``(token, absolute prefix)`` pair, longest prefix first.

    Longest first for two reasons: ``/data/home/...`` and ``/home/...`` are
    distinct artifact roots and the shorter must not shadow the longer, and a
    checkout nested inside the artifact tree must match as a checkout only when
    no artifact prefix is a better fit.
    """

    pairs = [
        (ARTIFACT_ROOT_TOKEN, str(artifact_root()).rstrip("/")),
        (REPO_ROOT_TOKEN, str(repo_root()).rstrip("/")),
        *((ARTIFACT_ROOT_TOKEN, root.rstrip("/")) for root in LEGACY_ARTIFACT_ROOTS),
        *((REPO_ROOT_TOKEN, root.rstrip("/")) for root in LEGACY_REPO_ROOTS),
    ]
    seen: dict[str, str] = {}
    for token, prefix in pairs:
        seen.setdefault(prefix, token)
    return tuple(
        sorted(((token, prefix) for prefix, token in seen.items()),
               key=lambda pair: len(pair[1]), reverse=True)
    )


def _relative_to_root(text: str) -> tuple[str, str] | None:
    """Return ``(token, relative part)`` for a path under a known root."""

    split = _split_token(text)
    if split is not None:
        return split
    candidate = str(Path(text).expanduser()) if text.startswith("~") else text
    for token, prefix in _known_roots():
        if candidate == prefix:
            return token, ""
        if candidate.startswith(prefix + "/"):
            return token, candidate[len(prefix) + 1:]
    return None


def portable_artifact_path(value: str | os.PathLike | None) -> str | None:
    """Rewrite a path inside the artifact tree back to its portable spelling.

    The inverse of :func:`resolve_artifact_path`, used by the tools that emit
    configs so a generated job is no more machine-bound than a handwritten one.
    A path outside the tree is returned unchanged: it is not ours to relocate.
    """

    if value is None:
        return None
    text = os.fspath(value)
    if not text:
        return text
    resolved = _relative_to_root(text)
    if resolved is None:
        return text
    token, relative = resolved
    return f"{token}/{relative}" if relative else token


def identity_artifact_path(value: str | os.PathLike | None) -> str | None:
    """The form of a path that enters a content-addressed identity.

    A path inside the artifact tree contributes only its position within that
    tree, so a recipe hashes the same on every machine. A path outside the tree
    contributes verbatim: it names something whose location we do not control,
    and pretending otherwise would merge two different jobs.
    """

    if value is None:
        return None
    text = os.fspath(value)
    if not text:
        return text
    resolved = _relative_to_root(text)
    if resolved is None:
        return text
    token, relative = resolved
    return str(PurePosixPath(token) / relative) if relative else token


def resolve_path_fields(payload: dict, fields) -> dict:
    """Expand the named path fields of a config payload, in place.

    Config dataclasses declare which of their string fields are filesystem
    paths. Model names are deliberately not among them: ``Qwen/Qwen3.5-9B`` is a
    Hub identifier that happens to contain a slash, and expanding it would
    invent a directory.
    """

    for field in fields:
        if field in payload:
            payload[field] = resolve_artifact_path(payload[field])
    return payload
