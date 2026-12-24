"""This repository has no dataset registry, so it has no registry tables to fingerprint."""

from __future__ import annotations


def registry_fingerprints(test_set):
    raise RuntimeError("This repository has no dataset registry. Run the command with `--skip-registry`.")
