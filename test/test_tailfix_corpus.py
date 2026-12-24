"""New training configs read the tail-fixed max-k regression corpora.

The max-k regression corpora had 3,102 heavy-tailed tables
(``tools/trim_heavy_tail_splice.py``). The ``-tailfix`` corpora keep the first 32,000 tables
and fix the others. Every new run trains on a ``-tailfix`` corpus. The configs in
OLD_CORPUS_CONFIGS trained on the old corpora before the fix and keep them; their runs
continue through branch configs on the tailfix corpus.
"""

import json
import re
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "benchmark"
OLD_CORPUS = re.compile(r"regression-256k-maxk512-[a-z0-9-]+-tail100-final-nested-bins100$")
OLD_CORPUS_CONFIGS = {
    "qwen35_2b_regression_tail100_maxk512_262k_gbs4_blocks_wsds_bins100_chat.json",
    "qwen35_4b_regression_tail100_maxk512_262k_gbs4_blocks_wsds_bins100_chat.json",
}


def test_new_configs_use_the_tailfix_corpora():
    old = []
    for path in sorted(CONFIGS.glob("*.json")):
        try:
            config = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(config, dict):
            continue
        corpus = str(config.get("train_artifact_dir", "")).rstrip("/").split("/")[-1]
        if OLD_CORPUS.search(corpus) and path.name not in OLD_CORPUS_CONFIGS:
            old.append(path.name)
    assert not old, f"train on the -tailfix corpus in {old}"
