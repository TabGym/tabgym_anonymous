"""Write a regression answer-transform render from its finished plain twin.

The arm differs from the plain render in the answer channel alone
(RenderingConfig.target_transform): the task line, the demonstration answers
and the completion. The feature text and the retained demonstrations are the
plain render's own, so the two arms are episode-paired by construction. Each
demonstration answer comes from the episode's frozen ``support_targets``, in
support order, and the completion from ``query_target``; nothing is read from
a table file.

Usage:
    python -m tabgym.data.answer_transform_render --plain DIR --output DIR --rendering FILE

``--from-transform NAME`` reads a render of another answer transform in place of
the plain twin (for example a bins100 render, for a bin ruler of another curve).
Each of its answers must be that transform of the frozen target.

``--rendering`` is the arm's RenderingConfig JSON, or a materialization config
that holds one under ``rendering``. With ``target_transform`` cleared it must
give the plain render's contract, which is checked.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import re
from collections.abc import Iterator

from tabgym.prompting.render import RenderingConfig
from tabgym.core.targets import AnswerTransform, TaskType, parse_numeric
from tabgym.post_training.materialize import (
    iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
)
from tabgym.post_training.records import RenderedTrainingExample

_ANSWER_LINE = re.compile(r"(?m)^Answer: ([^\r\n]+)$")

#: Share of episodes a render may drop because their plain answers do not
#: match their frozen support targets (sentinel targets of a few T4 tables).
MAX_UNMATCHED_FRACTION = 1e-3


class UnmatchedAnswer(ValueError):
    """A plain demonstration answer that is not the episode's support target."""


def transform_example(
    example: RenderedTrainingExample, arm: RenderingConfig, contract: str,
    count=None, source: str = "",
) -> RenderedTrainingExample:
    """The arm rendering of one example of the ``source`` transform (plain by default)."""

    if example.source_episode.task_type != TaskType.REGRESSION:
        return replace(example, rendering_contract_id=contract)
    episode = example.source_episode
    transform = AnswerTransform(arm.target_transform)
    old_transform = AnswerTransform(source)
    plain_line = old_transform.task_line()
    prompt = example.prompt
    if prompt.count(plain_line) != 1:
        raise ValueError(f"{episode.episode_id}: the prompt has {prompt.count(plain_line)} task lines")
    prompt = prompt.replace(plain_line, transform.task_line())
    kept = (example.realized_support_count if example.realized_support_count is not None
            else len(episode.support_row_ids))
    targets = list(episode.support_targets)[:kept]
    if len(targets) != kept:
        raise ValueError(f"{episode.episode_id}: the episode has no frozen support targets")
    matches = list(_ANSWER_LINE.finditer(prompt))
    if len(matches) != kept:
        raise ValueError(f"{episode.episode_id}: {len(matches)} answer lines for {kept} demonstrations")
    pieces, at = [], 0
    for match, target in zip(matches, targets):
        if source:
            expected, _ = old_transform.forward(
                float(target), loc=episode.regression_fallback, scale=episode.regression_scale,
                config=arm.numeric_config,
            )
            matched = match.group(1) == expected
        else:
            old = parse_numeric(match.group(1))
            matched = old.valid and math.isclose(old.value, float(target), rel_tol=1e-3, abs_tol=1e-9)
        if not matched:
            # A T4 table with a sentinel target (about 1.8e308 renders as
            # "-inf" in the plain prompt) has no answer the arm can write.
            raise UnmatchedAnswer(f"{episode.episode_id}: demonstration answer {match.group(1)!r} "
                                  f"is not the support target {target}")
        answer, _ = transform.forward(
            float(target), loc=episode.regression_fallback, scale=episode.regression_scale,
            config=arm.numeric_config,
        )
        pieces.append(prompt[at:match.start(1)])
        pieces.append(answer)
        at = match.end(1)
    pieces.append(prompt[at:])
    prompt = "".join(pieces)
    gold, clipped = transform.forward(
        float(episode.query_target), loc=episode.regression_fallback,
        scale=episode.regression_scale, config=arm.numeric_config,
    )
    return replace(
        example, prompt=prompt, direct_completion=f" {gold}", rendering_contract_id=contract,
        answer_transform=arm.target_transform, answer_clipped=clipped,
        prompt_token_count=count(prompt) if count is not None else example.prompt_token_count,
    )


def render_arm(plain_dir: Path, output_dir: Path, arm: RenderingConfig, *, shard_size: int = 10_000,
               source: str = ""):
    """Write the arm render of ``arm`` under ``output_dir`` from the render of the ``source`` transform."""

    from tabgym.data.pipeline import build_token_counter

    arm.validate()
    if not arm.target_transform:
        raise ValueError("the rendering has no target_transform")
    plain = replace(arm, target_transform=source)
    manifest = load_rendered_manifest(plain_dir)
    if manifest.rendering_contract_id != plain.contract_id:
        raise ValueError(
            f"{plain_dir} has contract {manifest.rendering_contract_id}; the arm's plain "
            f"twin is {plain.contract_id}"
        )
    count = build_token_counter(arm)
    contract = arm.contract_id
    dropped: list[str] = []

    def examples() -> Iterator[RenderedTrainingExample]:
        for example in iter_rendered_examples(plain_dir, manifest):
            try:
                yield transform_example(example, arm, contract, count, source)
            except UnmatchedAnswer as error:
                dropped.append(str(error))
                if len(dropped) > MAX_UNMATCHED_FRACTION * manifest.example_count:
                    raise ValueError(f"{len(dropped)} episodes with unmatched answers: {dropped[:3]}") from error

    written = materialize_rendered_examples(
        examples(), output_dir,
        source_episode_manifest_id=manifest.source_episode_manifest_id,
        rendering_contract_id=contract,
        trace_manifest_id=manifest.trace_manifest_id,
        shard_size=shard_size,
        parent_source_episode_manifest_id=manifest.parent_source_episode_manifest_id,
    )
    if dropped:
        (Path(output_dir) / "dropped-episodes.json").write_text(json.dumps(dropped, indent=1) + "\n")
        print(f"{output_dir}: dropped {len(dropped)} episodes with unmatched plain answers")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plain", type=Path, required=True, help="the plain render's rendered directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rendering", type=Path, required=True, help="the arm's RenderingConfig JSON")
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--from-transform", default="",
                        help="the answer transform of the --plain render (default: plain)")
    args = parser.parse_args()
    payload = json.loads(args.rendering.read_text())
    # A materialization config carries its RenderingConfig under "rendering".
    arm = RenderingConfig(**payload.get("rendering", payload))
    written = render_arm(args.plain, args.output, arm, shard_size=args.shard_size, source=args.from_transform)
    print(f"{args.output}: {written.example_count} examples ({written.regression_count} regression) "
          f"contract={written.rendering_contract_id} manifest={written.manifest_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
