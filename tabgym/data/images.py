"""Content-addressed image cache for image-tabular corpora.

A corpus stores each image as a 448 x 448 RGB PNG named by the first 16 hex
digits of the sha256 of the PNG bytes. A table cell holds the marker
`<image:<sha16>>`. The scorer reads the PNG back with `load_cached_image`.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

IMAGE_SIZE = 448
#: Visual tokens of one image: (448 / 32)^2 = 196, plus the start and end markers.
IMAGE_PROMPT_TOKENS = 198
IMAGE_REF_PATTERN = re.compile(r"^<image:([0-9a-f]{16})>$")


def cache_image(source: Path, cache_dir: Path) -> str | None:
    """Pad one image to a square, save it in `cache_dir` and return its marker.

    The image keeps its aspect ratio, sits in the middle of a black canvas
    and grows if it is smaller than the canvas. The function returns None for a missing or unreadable file.
    """

    from PIL import Image, ImageOps

    try:
        with Image.open(source) as opened:
            canvas = ImageOps.pad(opened.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), color=(0, 0, 0))
    except Exception:
        return None
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    data = buffer.getvalue()
    sha = hashlib.sha256(data).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{sha}.png"
    if not target.exists():
        target.write_bytes(data)
    return f"<image:{sha}>"


def is_readable_image(source: Path) -> bool:
    """True if the file exists and PIL can verify it. The function does not decode the pixels."""

    from PIL import Image

    try:
        with Image.open(source) as opened:
            opened.verify()
    except Exception:
        return False
    return True


def image_ref_sha(value) -> str | None:
    """The sha16 of an image marker, or None for any other value."""

    if not isinstance(value, str):
        return None
    match = IMAGE_REF_PATTERN.match(value)
    return match.group(1) if match else None


def image_columns(frame) -> list[str]:
    """The columns whose non-missing values are all image markers."""

    columns = []
    for column in frame.columns:
        values = frame[column].dropna()
        if len(values) and all(image_ref_sha(v) for v in values):
            columns.append(column)
    return columns


def load_cached_image(sha16: str, image_root: Path):
    """Open the cached PNG of `sha16`; raise FileNotFoundError if it is missing."""

    from PIL import Image

    path = Path(image_root) / f"{sha16}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as opened:
        return opened.convert("RGB")
