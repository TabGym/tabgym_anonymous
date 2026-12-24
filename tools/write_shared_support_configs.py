#!/usr/bin/env python
"""Write the shared-support twins of the real-target 64k render configs.

Each twin keeps the rendering contract and the query rows of its source config
and sets `evaluation_sampling.shared_support_sets` to SETS: every query row of
a task meets each of SETS support draws. For each k of SETS_BY_K with fewer
sets, it also writes the config of that subset. A twin goes under the corpus
root of its source with `-shared<S>` after the corpus name, apart from the
reported renders.

Usage: python tools/write_shared_support_configs.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs/benchmark"
SETS = 8
SHOTS = (4, 8, 16, 32, 64, 128)
#: Support sets per k of the reported shared-support arm:
#: 8 up to k=32 and 4 at k=64 and k=128. A config with fewer than SETS
#: sets is a subset of the 8-set corpus (sets 0..S-1); tools/subset_shared_render.py
#: writes it from the 8-set render.
SETS_BY_K = {4: 8, 8: 8, 16: 8, 32: 8, 64: 4, 128: 4}
#: (source config stem, corpus root of the source, corpus root of the twin).
#: Classification is scored on the plain real-target render and regression on
#: the 5-digit render. The MulTaBench classification render is the full corpus
#: (native and binned tasks); its regression tasks are in the core corpus.
RENDERS = (
    ("beyondarena_real_target", "beyondarena-core-real-target-budget64k",
     "beyondarena-core-shared8-real-target-budget64k"),
    ("beyondarena_5digit_qwen35_real_target", "beyondarena-core-real-target-budget64k",
     "beyondarena-core-shared8-real-target-budget64k"),
    # STRABLE renders on its own target-name map, which names each transformed
    # regression target as stored (the v2 configs); the shared map refuses it.
    ("strable_real_target_v2", "strable-core-real-target-v2-budget64k",
     "strable-core-shared8-real-target-v2-budget64k"),
    ("strable_5digit_qwen35_real_target_v2", "strable-core-real-target-v2-budget64k",
     "strable-core-shared8-real-target-v2-budget64k"),
    ("multabench_full_real_target", "multabench-full-real-target-budget64k",
     "multabench-full-shared8-real-target-budget64k"),
    ("multabench_5digit_qwen35_real_target", "multabench-core-real-target-budget64k",
     "multabench-core-shared8-real-target-budget64k"),
)


def write(stem: str, old_root: str, new_root: str, k: int, sets: int) -> None:
    config = json.loads((CONFIGS / f"{stem}_budget64k_k{k}.json").read_text())
    root = new_root.replace("-shared8-", f"-shared{sets}-")
    for key in ("source_output_dir", "rendered_output_dir"):
        leaf = config[key].split(f"{old_root}/", 1)[1]
        config[key] = f"${{TABGYM_ARTIFACT_ROOT}}/{root}/{leaf}"
    config["evaluation_sampling"]["shared_support_sets"] = sets
    name = stem.replace("_real_target", f"_shared{sets}_real_target")
    (CONFIGS / f"{name}_budget64k_k{k}.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    count = 0
    for stem, old_root, new_root in RENDERS:
        for k in SHOTS:
            write(stem, old_root, new_root, k, SETS)
            count += 1
            if SETS_BY_K[k] != SETS:
                write(stem, old_root, new_root, k, SETS_BY_K[k])
                count += 1
    print(f"wrote {count} configs")


if __name__ == "__main__":
    main()
