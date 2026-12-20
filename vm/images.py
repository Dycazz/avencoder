"""Prepare images for the reader."""

from __future__ import annotations

import base64
import io
import mimetypes
from dataclasses import dataclass
from pathlib import Path

MAX_SIDE = 1280  # same as the frames ffmpeg will save


@dataclass
class EncodedImage:
    data_url: str
    width: int | None
    height: int | None
    note: str = ""


def encode(path: str | Path, max_side: int = MAX_SIDE, quality: int = 90) -> EncodedImage:
    """Rotate by EXIF, shrink to max_side and encode as JPEG, like a saved frame."""
    path = Path(path)
    try:
        from PIL import Image, ImageOps
    except ImportError:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        raw = path.read_bytes()
        return EncodedImage(
            f"data:{mime};base64,{base64.b64encode(raw).decode()}",
            None,
            None,
            "Pillow not installed: sent as-is, not rotated or resized",
        )
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        return EncodedImage(
            f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}",
            im.width,
            im.height,
        )
