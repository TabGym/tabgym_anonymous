#!/usr/bin/env python
"""Package a T4 corpus into one archive for transfer to the cluster.

T4 lives as ~4M individual parquet files on a machine the cluster cannot see.
Copying selected tables one by one over the network is dominated by per-file
latency, so the chosen tables are collected into a single archive with a manifest
whose paths are rewritten relative to the archive root. The cluster then holds a
self-contained corpus that does not reference the original tree.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, help="directory for the archive")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    tables = manifest["tables"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or Path(args.manifest).stem
    staging = out / name
    (staging / "tables").mkdir(parents=True, exist_ok=True)

    print(f"packaging {len(tables)} tables ...", flush=True)
    rewritten = []
    missing = 0
    for index, table in enumerate(tables):
        source = Path(table["path"])
        if not source.exists():
            missing += 1
            continue
        # Flat names keyed by index keep the archive free of the original tree's
        # 4M-file directory structure.
        local = f"tables/{index:06d}.parquet"
        shutil.copy2(source, staging / local)
        entry = dict(table)
        entry["original_path"] = table["path"]
        entry["path"] = local
        rewritten.append(entry)
        if (index + 1) % 250 == 0:
            print(f"  {index + 1}/{len(tables)}", flush=True)

    packaged = dict(manifest)
    packaged["tables"] = rewritten
    packaged["packaged_count"] = len(rewritten)
    packaged["missing_source_files"] = missing
    packaged["path_root"] = "relative-to-archive"
    (staging / "manifest.json").write_text(json.dumps(packaged, indent=2))

    archive = out / f"{name}.tar"
    print(f"writing {archive} ...", flush=True)
    with tarfile.open(archive, "w") as tar:
        tar.add(staging, arcname=name)
    shutil.rmtree(staging)

    size_mb = archive.stat().st_size / 1e6
    print(f"packaged {len(rewritten)} tables ({missing} missing) -> {archive} "
          f"({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
