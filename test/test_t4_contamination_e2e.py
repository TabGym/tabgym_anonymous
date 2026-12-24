"""An evaluation table must not reach the training corpus, however it arrives.

The unit tests check the detector. This checks the pipeline: fingerprint an
evaluation table, plant a disguised copy of it in a T4 tree alongside a
legitimate table, run the real selection, and confirm the copy is blocked, the
clean table survives, and the manifest records what blocked what.

The disguise is the one that used to work: a row subset with every column
renamed, which moved the content hash and the schema hash at the same time.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from tabgym.data.t4.content_overlap import column_sketch
from tabgym.data.t4.eval_fingerprints import schema_signature


def _eval_table(rows=3000, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "account": [f"acct-{rng.randint(0, 10 ** 9)}-{i}" for i in range(rows)],
        "balance": rng.randn(rows).round(6),
        "region": [f"region-{i % 350}" for i in range(rows)],
        "defaulted": rng.choice(["yes", "no"], size=rows),
    })


def _fingerprint_artifact(path, frame, table_id="eval:secret"):
    columns = []
    for name in frame.columns:
        sketch = column_sketch(frame[name].dropna().tolist())
        columns.append({"hash": f"h-{name}", "n_distinct": frame[name].nunique(),
                        "sketch": sketch})
    path.write_text(json.dumps({
        "format_version": "eval-fingerprints-v1",
        "tables": [{
            "table_id": table_id, "source": "test", "is_test_set": True,
            "row_count": len(frame),
            "schema": schema_signature(frame.columns),
            "columns": columns,
        }],
    }))
    return str(path)


def _clean_table(rows=3000, seed=99):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "sensor": [f"sensor-{rng.randint(0, 10 ** 9)}-{i}" for i in range(rows)],
        "reading": rng.randn(rows).round(6),
        "site": [f"site-{i % 280}" for i in range(rows)],
        "faulty": rng.choice(["yes", "no"], size=rows),
    })


def _select(root, out, artifact):
    result = subprocess.run(
        [sys.executable, "-m", "tabgym.data.t4.select_corpus",
         "--root", str(root), "--output", str(out), "--scan", "50",
         "--workers", "1", "--eval-fingerprints", artifact],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return json.loads((out / "manifest.json").read_text())


def test_a_disguised_copy_is_blocked_and_a_clean_table_survives(tmp_path):
    secret = _eval_table()
    artifact = _fingerprint_artifact(tmp_path / "fp.json", secret)

    root = tmp_path / "t4"
    root.mkdir()
    # The evasion that used to work: half the rows, every column renamed.
    disguised = secret.sample(frac=0.5, random_state=7).rename(
        columns={c: f"c{i}" for i, c in enumerate(secret.columns)}
    )
    disguised.to_parquet(root / "scraped_copy.parquet", index=False)
    _clean_table().to_parquet(root / "unrelated.parquet", index=False)

    manifest = _select(root, tmp_path / "corpus", artifact)

    accepted = {t["path"].split("/")[-1] for t in manifest["tables"]}
    assert not any("scraped_copy" in path for path in accepted), (
        "a renamed half-row copy of an evaluation table entered the training corpus"
    )
    assert any("unrelated" in path for path in accepted), (
        "the clean table was blocked; the filter is over-blocking"
    )


def test_the_manifest_records_what_blocked_the_copy(tmp_path):
    """Decontamination must be auditable after the fact, not trusted."""

    secret = _eval_table(seed=3)
    artifact = _fingerprint_artifact(tmp_path / "fp.json", secret)
    root = tmp_path / "t4"
    root.mkdir()
    secret.to_parquet(root / "exact_copy.parquet", index=False)
    _clean_table(seed=4).to_parquet(root / "unrelated.parquet", index=False)

    manifest = _select(root, tmp_path / "corpus", artifact)

    assert manifest["blocked_by_test_set"], "nothing was recorded as blocked"
    entry = manifest["blocked_by_test_set"][0]
    assert entry["blocked_by"] == "eval:secret"
    assert "evidence" in entry
    assert manifest["rejection_reasons"].get("evaluation_overlap", 0) >= 1


def test_without_an_artifact_nothing_is_blocked(tmp_path):
    """The filter is only as good as the artifact it is given.

    This is why the production gate refuses a run whose contamination artifact
    does not exist: an absent filter looks exactly like a clean corpus.
    """

    secret = _eval_table(seed=5)
    root = tmp_path / "t4"
    root.mkdir()
    secret.to_parquet(root / "exact_copy.parquet", index=False)

    manifest = _select(root, tmp_path / "corpus", "")
    assert not manifest["blocked_by_test_set"]
