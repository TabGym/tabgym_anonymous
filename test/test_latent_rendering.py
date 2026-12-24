from tabgym.data.sampling import EpisodeSamplingConfig, sample_table_episode
from tabgym.prompting.render import (
    LATENT_TEMPLATE_VERSION, NATURAL_TEMPLATE_VERSIONS, RenderingConfig,
    query_marker, render_training_example,
)
from tabgym.post_training.records import ANSWER_MARKER, REASONING_MARKER
from test.test_tables_sampling import _classification


def _render(version, **kw):
    table = _classification()
    episode = sample_table_episode(
        table, split_manifest_id="split", config=EpisodeSamplingConfig(1, support_size=3),
        episode_index=2,
    )
    return render_training_example(
        table, episode, RenderingConfig(template_version=version), **kw
    )


def test_latent_render_differs_from_natural_v2_only_in_marker():
    plain = _render("tabgym-natural-v2")
    latent = _render(LATENT_TEMPLATE_VERSION)
    assert LATENT_TEMPLATE_VERSION == "tabgym-natural-v2-latent"
    assert LATENT_TEMPLATE_VERSION in NATURAL_TEMPLATE_VERSIONS
    assert query_marker(LATENT_TEMPLATE_VERSION) == REASONING_MARKER
    assert plain.prompt.endswith(ANSWER_MARKER) and latent.prompt.endswith(REASONING_MARKER)
    assert plain.prompt[:-len(ANSWER_MARKER)] == latent.prompt[:-len(REASONING_MARKER)]
    assert "[Labeled example 1]" in latent.prompt and "[Row]" not in latent.prompt
    assert plain.rendering_contract_id != latent.rendering_contract_id


def test_latent_to_sft_reasoning_target():
    direct = _render(LATENT_TEMPLATE_VERSION)
    trace = f" because.\nAnswer:{direct.direct_completion}"
    latent = _render(LATENT_TEMPLATE_VERSION, reasoning_completion=trace)
    assert latent.to_sft("reasoning").completion.endswith(trace[-len("\nAnswer: A"):])
    assert latent.to_sft("reasoning").completion == trace
