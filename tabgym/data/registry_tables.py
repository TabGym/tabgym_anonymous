"""Tables come from a packaged corpus. This repository has no dataset registry."""

from __future__ import annotations


def load_manifest_tables(*args, **kwargs):
    raise RuntimeError(
        "No corpus manifest. Give the manifest of a packaged corpus: `t4_corpus_manifest` in a "
        "config, or `--corpus-manifest` on the command line."
    )
