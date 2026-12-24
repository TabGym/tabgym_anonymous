"""DINOv3-S embeddings of a corpus's cached images, written once and read by the baselines.

`python -m tabgym.data.image_embeddings --corpus <corpus dir>` encodes every
`<corpus>/images/<sha16>.png` and writes `<corpus>/image-embeddings/dinov3-vits16.parquet`
(column `sha16`, then `d0` to `d383`) and a JSON sidecar with the model id, the
revision, the dimension and the image count. The fitted baselines read the file
and never load the encoder, so their venvs need no torchvision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE_EMBEDDING_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE_EMBEDDING_REVISION = "114c1379950215c8b35dfcd4e90a5c251dde0d32"
IMAGE_EMBEDDING_BATCH = 64
EMBEDDING_DIR = "image-embeddings"
EMBEDDING_FILE = "dinov3-vits16.parquet"
SIDECAR_FILE = "dinov3-vits16.json"


def embedding_paths(corpus_dir) -> tuple[Path, Path]:
    """The parquet file and the sidecar of a corpus."""

    base = Path(corpus_dir) / EMBEDDING_DIR
    return base / EMBEDDING_FILE, base / SIDECAR_FILE


def load_encoder():
    """The DINOv3-S encoder: a function from a list of PIL images to an (n, 384) array."""

    import numpy as np
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(
        IMAGE_EMBEDDING_MODEL, revision=IMAGE_EMBEDDING_REVISION, use_fast=True)
    model = AutoModel.from_pretrained(IMAGE_EMBEDDING_MODEL, revision=IMAGE_EMBEDDING_REVISION).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            return model(**inputs).last_hidden_state[:, 0, :].float().cpu().numpy().astype(np.float32)

    return encode


def write_embeddings(corpus_dir, encoder=None, *, model_id=IMAGE_EMBEDDING_MODEL,
                     revision=IMAGE_EMBEDDING_REVISION, batch_size=IMAGE_EMBEDDING_BATCH) -> dict:
    """Encode the corpus's images into the parquet file; skip if it holds every image.

    An existing file keeps its rows; only the images it lacks are encoded.
    """

    import numpy as np
    import pandas as pd

    from tabgym.data.images import load_cached_image

    corpus_dir = Path(corpus_dir)
    shas = sorted(path.stem for path in (corpus_dir / "images").glob("*.png"))
    table_path, sidecar_path = embedding_paths(corpus_dir)
    old = pd.read_parquet(table_path) if table_path.exists() else None
    if old is not None and sidecar_path.exists():
        meta = json.loads(sidecar_path.read_text())
        if meta.get("revision") != revision:
            old = None
    done = set(old["sha16"]) if old is not None else set()
    todo = [sha for sha in shas if sha not in done]
    if todo:
        encoder = encoder or load_encoder()
        parts = [old] if old is not None else []
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vectors = np.asarray(encoder([load_cached_image(sha, corpus_dir / "images") for sha in batch]),
                                 dtype=np.float32)
            frame = pd.DataFrame(vectors, columns=[f"d{i}" for i in range(vectors.shape[1])])
            frame.insert(0, "sha16", batch)
            parts.append(frame)
        table = pd.concat(parts, ignore_index=True)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = table_path.with_suffix(".tmp")
        table.to_parquet(temporary, index=False)
        temporary.replace(table_path)
        dim = table.shape[1] - 1
    else:
        dim = old.shape[1] - 1 if old is not None else 0
    meta = {"model": model_id, "revision": revision, "dim": dim, "images": len(shas)}
    sidecar_path.write_text(json.dumps(meta, indent=2))
    return meta


def read_embeddings(corpus_dir) -> tuple[dict, dict]:
    """The sha16 -> float32 vector map and the sidecar of a corpus; raise if the file is missing."""

    import numpy as np
    import pandas as pd

    table_path, sidecar_path = embedding_paths(corpus_dir)
    if not table_path.exists() or not sidecar_path.exists():
        raise FileNotFoundError(
            f"no image embeddings under {table_path.parent}; run "
            f"`python -m tabgym.data.image_embeddings --corpus {corpus_dir}`")
    table = pd.read_parquet(table_path)
    values = table.drop(columns="sha16").to_numpy(dtype=np.float32)
    return dict(zip(table["sha16"], values, strict=True)), json.loads(sidecar_path.read_text())


def embed_tables_for_render(tables, corpus_dir, row_partitions, components):
    """Give each table with image columns PCA features of its DINOv3 vectors.

    Each image column gets its own projection. The scaler and the PCA fit on
    the train rows of `row_partitions[table_id][0]`, or on every row if the
    table has no entry. A missing vector takes the train mean. A table without
    an image column is returned as it is.
    """

    from dataclasses import replace

    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from tabgym.data.images import image_columns, image_ref_sha
    from tabgym.core.constants import SEED

    vectors_by_sha = None
    result = []
    for table in tables:
        columns = image_columns(table.features)
        if not columns:
            result.append(table)
            continue
        if vectors_by_sha is None:
            vectors_by_sha, _ = read_embeddings(corpus_dir)
        partition = (row_partitions or {}).get(table.table_id)
        fit_mask = (table.features.index.isin(list(partition[0])) if partition is not None
                    else np.ones(len(table.features), dtype=bool))
        embeddings = {}
        for column in columns:
            shas = [image_ref_sha(value) for value in table.features[column].tolist()]
            width = len(next(iter(vectors_by_sha.values())))
            vectors = np.full((len(shas), width), np.nan, np.float32)
            for i, sha in enumerate(shas):
                if sha:
                    vectors[i] = vectors_by_sha[sha]
            fit_vectors = vectors[fit_mask]
            if not np.isfinite(fit_vectors).all(axis=1).any():
                raise ValueError(f"{table.table_id}: no train row has an image in column {column}")
            mean = np.nanmean(fit_vectors, axis=0)
            vectors = np.where(np.isnan(vectors), mean, vectors)
            scaler = StandardScaler().fit(vectors[fit_mask])
            pca = PCA(n_components=components, random_state=SEED).fit(
                scaler.transform(vectors[fit_mask]))
            reduced = pca.transform(scaler.transform(vectors)).astype(np.float32)
            embeddings[column] = pd.DataFrame(
                reduced, index=table.features.index,
                columns=[f"e{i + 1}" for i in range(components)])
        result.append(replace(table, image_embeddings=embeddings))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="corpus directory holding images/")
    args = parser.parse_args()
    print(json.dumps(write_embeddings(args.corpus)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
