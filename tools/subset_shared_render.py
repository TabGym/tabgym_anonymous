#!/usr/bin/env python
"""Write a shared-support corpus with S support sets from the corpus with more sets.

Set s of a task has the episode seed stable_seed(global_seed, task, s), the
same in every corpus of one sampling config, so sets 0..S-1 of an 8-set corpus
are the S-set corpus. The script keeps the episodes of those sets, in order,
and writes the source episodes and the rendered examples under the S-set
config's own manifests. It reads the rendered examples as a stream, so a large
render does not need to fit in memory.

    python tools/subset_shared_render.py \\
        --from configs/benchmark/beyondarena_shared8_real_target_budget64k_k64.json \\
        --to configs/benchmark/beyondarena_shared4_real_target_budget64k_k64.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="source", required=True, type=Path, help="render config of the larger corpus")
    parser.add_argument("--to", dest="target", required=True, type=Path, help="render config of the subset")
    args = parser.parse_args()

    from dataclasses import replace

    from tabgym.core.artifacts import load_typed_json, write_json_atomic
    from tabgym.benchmark.budget_reuse import SUBSET_RECORD
    from tabgym.data.materialize import iter_source_episodes, materialize_source_episodes
    from tabgym.data.pipeline import MaterializationJobConfig
    from tabgym.core.ids import stable_seed
    from tabgym.core.manifests import TableSplitManifest
    from tabgym.post_training.materialize import (
        iter_rendered_examples, load_rendered_manifest, materialize_rendered_examples,
    )

    source = MaterializationJobConfig.from_json(args.source)
    target = MaterializationJobConfig.from_json(args.target)
    big, small = source.evaluation_sampling, target.evaluation_sampling
    if replace(big, shared_support_sets=0) != replace(small, shared_support_sets=0):
        raise ValueError("the two configs differ in more than the number of support sets")
    if not 0 < small.shared_support_sets <= big.shared_support_sets:
        raise ValueError("the subset needs between 1 and the source's number of support sets")
    if source.rendering.contract_id != target.rendering.contract_id:
        raise ValueError("the two configs have different rendering contracts")

    def kept(episode) -> bool:
        return episode.episode_seed in {stable_seed(small.global_seed, episode.table_id, s)
                                        for s in range(small.shared_support_sets)}

    split_manifest = load_typed_json(target.split_manifest_path, TableSplitManifest.from_dict)
    episodes = [e for e in iter_source_episodes(source.source_output_dir) if kept(e)]
    source_manifest = materialize_source_episodes(
        episodes, target.source_output_dir, split_manifest_id=split_manifest.manifest_id,
        episode_config_id=small.config_id, shard_size=target.shard_size,
    )
    wanted = [e.episode_id for e in episodes]
    rendered_dir = Path(source.rendered_output_dir)
    manifest = load_rendered_manifest(rendered_dir)
    if manifest.rendering_contract_id != target.rendering.contract_id:
        raise ValueError(f"{rendered_dir} has contract {manifest.rendering_contract_id}, "
                         f"not {target.rendering.contract_id}")
    examples = [r for r in iter_rendered_examples(rendered_dir, manifest) if kept(r.source_episode)]
    if [r.source_episode.episode_id for r in examples] != wanted:
        raise ValueError("the rendered examples do not match the kept source episodes")
    rendered = materialize_rendered_examples(
        examples, target.rendered_output_dir, source_episode_manifest_id=source_manifest.manifest_id,
        rendering_contract_id=target.rendering.contract_id, shard_size=target.shard_size,
    )
    # The record lets budget_reuse copy predictions between the corpora of
    # one family (tabgym/benchmark/budget_reuse.py, SUBSET_RECORD).
    write_json_atomic(Path(target.rendered_output_dir).parent / SUBSET_RECORD, {
        "source_episode_manifest_id": manifest.source_episode_manifest_id,
        "rendered_manifest_id": manifest.manifest_id,
        "shared_support_sets": small.shared_support_sets,
        "source_shared_support_sets": big.shared_support_sets,
    })
    print(f"kept {len(episodes)} episodes ({small.shared_support_sets} of {big.shared_support_sets} sets): "
          f"{source_manifest.manifest_id} -> {rendered.manifest_id}", flush=True)


if __name__ == "__main__":
    main()
