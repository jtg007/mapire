"""Lazy, disk-cached material thumbnail generator using existing VPK + NumPy VTF readers.

Zero startup cost: thumbnails are only decoded when requested (e.g., when a slot
or visible VPK browser row renders) and saved atomically as PNGs under
``~/.cache/terrain_generator/material_thumbnails/<fingerprint>/``.
For ``WorldVertexTransition`` blends with two textures, a clean diagonal split
shows both ``$basetexture`` (top-left) and ``$basetexture2`` (bottom-right).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from core.app_paths import user_cache_dir

from .material_catalog import MaterialCatalog, vmt_parameters
from .terrain_materials import custom_terrain_vmt_text
from .texture_synthesis import synthesize_texture_rgb
from .vtf_read import VTFError, read_vtf_mip

DEFAULT_THUMBNAIL_SIZE_PX = 64


def default_thumbnail_cache_root() -> Path:
    """Default per-user disk cache directory for decoded VPK material thumbnails."""

    return user_cache_dir("terrain_generator") / "material_thumbnails"


def _normalize(name: str) -> str:
    clean = name.strip().replace("\\", "/").lower().lstrip("/")
    if clean.startswith("materials/"):
        clean = clean[len("materials/") :]
    if clean.endswith(".vmt"):
        clean = clean[:-4]
    return clean


class MaterialThumbnailCache:
    """Lazy, disk-cached PNG thumbnail provider for one ``MaterialCatalog``."""

    def __init__(
        self,
        catalog: MaterialCatalog,
        *,
        cache_root: str | Path | None = None,
        size_px: int = DEFAULT_THUMBNAIL_SIZE_PX,
    ) -> None:
        self.catalog = catalog
        self.size_px = max(16, int(size_px))
        root = Path(cache_root) if cache_root is not None else default_thumbnail_cache_root()
        self.cache_dir = root / f"{catalog.vpk_fingerprint()}_{self.size_px}"
        self._memory_paths: dict[str, Path | None] = {}

    def thumbnail_path(self, material_name: str) -> Path:
        """Deterministic disk cache path for ``material_name``."""

        key = _normalize(material_name)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{digest}.png"

    def _read_vmt_text(self, key: str) -> str | None:
        raw = self.catalog.read_file(f"materials/{key}.vmt")
        if raw is not None:
            return raw.decode("latin-1", errors="replace")
        return custom_terrain_vmt_text(key)

    def _decode_vtf_rgb(self, texture_name: str) -> np.ndarray | None:
        tex_key = _normalize(texture_name)
        raw = self.catalog.read_file(f"materials/{tex_key}.vtf")
        if raw is None:
            generated = synthesize_texture_rgb(tex_key, self.catalog.read_file, max_size=max(64, self.size_px * 2))
            if generated is None:
                return None
            image = Image.fromarray(generated).resize((self.size_px, self.size_px), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8)
        try:
            rgba = read_vtf_mip(raw, min_size=min(16, self.size_px), max_size=max(64, self.size_px * 2))
        except VTFError:
            return None
        img = Image.fromarray(rgba[..., :3], mode="RGB")
        if img.size != (self.size_px, self.size_px):
            img = img.resize((self.size_px, self.size_px), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def _render_rgb(self, key: str) -> np.ndarray | None:
        vmt_text = self._read_vmt_text(key)
        if vmt_text is None:
            return None
        params = vmt_parameters(vmt_text)
        base1 = params.get("$basetexture")
        if not base1:
            return None
        rgb1 = self._decode_vtf_rgb(base1)
        if rgb1 is None:
            return None
        base2 = params.get("$basetexture2")
        if not base2:
            return rgb1
        rgb2 = self._decode_vtf_rgb(base2)
        if rgb2 is None:
            return rgb1
        # Diagonal split: top-left = base1, bottom-right = base2 with subtle 1px divider.
        n = self.size_px
        yy, xx = np.mgrid[0:n, 0:n]
        composite = np.where((xx + yy)[..., None] >= n, rgb2, rgb1).copy()
        diag = np.abs((xx + yy) - n) <= 0
        composite[diag] = (composite[diag].astype(np.int32) * 3 // 4).astype(np.uint8)
        return composite

    def get_thumbnail_path(self, material_name: str) -> Path | None:
        """Return cached PNG path for ``material_name``, generating lazily on first miss."""

        key = _normalize(material_name)
        if not key:
            return None
        if key in self._memory_paths:
            cached = self._memory_paths[key]
            if cached is None or cached.is_file():
                return cached
        target = self.thumbnail_path(key)
        if target.is_file():
            self._memory_paths[key] = target
            return target
        rgb = self._render_rgb(key)
        if rgb is None:
            self._memory_paths[key] = None
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".png", dir=self.cache_dir)
            os.close(fd)
            try:
                Image.fromarray(rgb, mode="RGB").save(tmp_name, format="PNG", optimize=False)
                os.replace(tmp_name, target)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except OSError:
            return None
        self._memory_paths[key] = target
        return target


__all__ = [
    "DEFAULT_THUMBNAIL_SIZE_PX",
    "MaterialThumbnailCache",
    "default_thumbnail_cache_root",
]
