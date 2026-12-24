"""A prompt-contract version must describe the prompt it labels.

Nothing in the renderer branches on `template_version` -- it is an identity
label that feeds `contract_id`. So declaring an old version does not render the
old format; it renders the current one and files it under a name that no longer
describes it. That already cost us a result: TabArena corpora rendered before
the answer marker existed shared a contract ID with corpora rendered after, a
scorer was fed the wrong continuation, and every untrained-LLM number was an
artifact.

The renderer cannot detect that, so the config must refuse it.
"""

import json
import pathlib

import pytest

from tabgym.prompting.render import SUPPORTED_TEMPLATE_VERSIONS, RenderingConfig

CONFIGS = sorted(pathlib.Path("configs/benchmark").glob("*.json"))


def test_the_supported_set_is_what_the_renderer_implements():
    assert SUPPORTED_TEMPLATE_VERSIONS == {
        "tabgym-natural-v2", "tabgym-natural-v2-latent", "tabgym-row-causal-v3", "tabgym-row-causal-cot-v1",
        "tabgym-rows-v4", "tabgym-csv-v1",
    }
    assert RenderingConfig().template_version in SUPPORTED_TEMPLATE_VERSIONS


@pytest.mark.parametrize("version", ["tabgym-natural-v1", "tabgym-natural-v3", "natural", "v2"])
def test_an_unsupported_version_is_refused_not_silently_reused(version):
    with pytest.raises(ValueError, match="unsupported template_version"):
        RenderingConfig(template_version=version).validate()


def test_an_unsupported_version_has_no_contract_id():
    """Identity must not be mintable for a contract the renderer cannot honour."""

    with pytest.raises(ValueError, match="unsupported template_version"):
        _ = RenderingConfig(template_version="tabgym-natural-v1").contract_id


def test_no_shipped_config_declares_an_unsupported_contract():
    """The repository-wide guard: a stale config is the way this reappears."""

    offenders = []
    for path in CONFIGS:
        payload = json.loads(path.read_text())
        version = (payload.get("rendering") or {}).get("template_version")
        if version is not None and version not in SUPPORTED_TEMPLATE_VERSIONS:
            offenders.append(f"{path.name}: {version}")
    assert not offenders, "configs declare unsupported prompt contracts: " + ", ".join(offenders)


def test_every_shipped_rendering_config_validates():
    for path in CONFIGS:
        payload = json.loads(path.read_text())
        rendering = payload.get("rendering")
        if rendering is None:
            continue
        RenderingConfig(**rendering).validate()
