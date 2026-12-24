"""Adding the structural-arm fields must not move any existing contract ID.

contract_id hashes RenderingConfig, and that ID flows into
RenderedExampleManifest.manifest_id, then eval_manifest_id, then evaluation_id.
If a new field with a default changed the hash, every already-materialized
corpus would become unreachable: re-materializing raises "incompatible rendered
artifact", and five BeyondArena corpora plus the T4 training corpora would have
to be rebuilt on the cluster.

The IDs below were captured from the tree immediately before the structural arm
was added. They are not free to change.
"""

import glob
import json

import pytest

from tabgym.prompting.render import (
    SUPPORTED_ANONYMIZE_AXES,
    SUPPORTED_TEMPLATE_VERSIONS,
    RenderingConfig,
)

#: RenderingConfig() with every field at its default.
DEFAULTS_CONTRACT_ID = "rendering-447bb42a7aabc8ecce28"

#: The block every production corpus ships: budgeted at 16384 tokens against the
#: pinned Qwen2.5 tokenizer. Shared by the BeyondArena k4/8/16/32/64 corpora and
#: every T4 training corpus.
PRODUCTION_BLOCK = {
    "template_version": "tabgym-natural-v2",
    "max_chars_per_cell": 400,
    "missing_token": "<MISSING>",
    "numeric_significant_digits": 10,
    "max_prompt_tokens": 16384,
    "budget_tokenizer_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "budget_tokenizer_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
PRODUCTION_CONTRACT_ID = "rendering-171c1e041ee818845168"


def test_default_config_keeps_its_contract_id():
    assert RenderingConfig().contract_id == DEFAULTS_CONTRACT_ID


def test_production_corpora_keep_their_contract_id():
    assert RenderingConfig(**PRODUCTION_BLOCK).contract_id == PRODUCTION_CONTRACT_ID


def test_new_fields_at_defaults_are_absent_from_the_hash():
    # Stated as behaviour rather than implementation: explicitly passing the
    # defaults must be indistinguishable from not having the fields at all.
    explicit = RenderingConfig(
        **PRODUCTION_BLOCK, anonymize_axes="", drop_task_description=False
    )
    assert explicit.contract_id == PRODUCTION_CONTRACT_ID


def test_every_shipped_config_still_validates_and_hashes():
    blocks = [
        (path, json.load(open(path)).get("rendering"))
        for path in sorted(glob.glob("configs/benchmark/*.json"))
    ]
    shipped = [(path, block) for path, block in blocks if block]
    assert shipped, "no shipped rendering blocks found"
    for path, block in shipped:
        assert RenderingConfig(**block).contract_id.startswith("rendering-"), path


def test_the_structural_arm_is_a_different_artifact():
    semantic = RenderingConfig(**PRODUCTION_BLOCK)
    structural = RenderingConfig(**PRODUCTION_BLOCK, anonymize_axes="names")
    assert structural.contract_id != semantic.contract_id


def test_supported_versions_keep_the_legacy_contract_and_name_the_new_renderer():
    assert SUPPORTED_TEMPLATE_VERSIONS == {
        "tabgym-natural-v2", "tabgym-row-causal-v3", "tabgym-row-causal-cot-v1",
        "tabgym-natural-v2-latent", "tabgym-rows-v4", "tabgym-csv-v1",
    }
    assert RenderingConfig(anonymize_axes="names").template_version == "tabgym-natural-v2"


@pytest.mark.parametrize("axis", sorted({"names", "target", "values", "classes"}))
def test_every_declared_axis_is_implemented_and_changes_the_contract(axis):
    """The renderer implements all four axes; an unimplemented one is refused.

    The guard matters because nothing downstream branches on the string: an
    axis the renderer ignored would render a semantic corpus under a name that
    says it is anonymized.
    """

    assert axis in SUPPORTED_ANONYMIZE_AXES
    config = RenderingConfig(**PRODUCTION_BLOCK, anonymize_axes=axis)
    config.validate()
    assert config.contract_id != RenderingConfig(**PRODUCTION_BLOCK).contract_id


def test_an_axis_the_renderer_does_not_implement_is_refused():
    with pytest.raises(ValueError, match="Unknown anonymize axis"):
        RenderingConfig(anonymize_axes="rows").validate()
