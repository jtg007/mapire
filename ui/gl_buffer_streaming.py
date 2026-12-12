"""Zero-copy GPU buffer streaming & partial 2D texture sub-rect uploads (Etappe 2.1).

Eliminates full-array ``.tobytes()`` CPU copies on VBO/IBO uploads via ``VoidPtr``
and supports partial ``glTexSubImage2D`` updates for live Texture-Alpha-Painting
instead of destroying and reallocating a full 1024x1024 RGBA GPU texture per tick.

Boundary rules: zero ``source.*`` or ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture
from shiboken6 import VoidPtr

GL_TEXTURE_2D = 0x0DE1
GL_RGBA = 0x1908
GL_UNSIGNED_BYTE = 0x1401
GL_UNPACK_ALIGNMENT = 0x0CF5


def upload_buffer_zero_copy(
    buf: QOpenGLBuffer | Any,
    arr: np.ndarray,
    *,
    offset_bytes: int = 0,
    reallocate: bool = True,
) -> int:
    """Upload *arr* into *buf* via zero-copy ``VoidPtr`` (no ``.tobytes()`` allocation).

    Returns the number of bytes transferred.
    """

    contig = np.ascontiguousarray(arr)
    nbytes = int(contig.nbytes)
    if nbytes <= 0:
        return 0
    ptr = VoidPtr(contig.ctypes.data)
    if reallocate:
        buf.allocate(ptr, nbytes)
    else:
        buf.write(int(offset_bytes), ptr, nbytes)
    return nbytes


def compute_splat_dirty_rects(
    strokes: Sequence[Any],
    world_width_hu: float,
    world_height_hu: float,
    tex_width: int,
    tex_height: int,
    *,
    margin_px: int = 2,
) -> tuple[tuple[int, int, int, int], ...]:
    """Compute per-stroke north-up pixel dirty rects ``(x0, y0, x1, y1)`` for ``splat_rgba``.

    Matches ``core/texture_paint.py::_grid_bbox_indices(..., y_top_down=True)`` so
    symmetry strokes on opposite sides of the map upload two small patches rather than
    one full-map bounding box.
    """

    cols = int(tex_width)
    rows = int(tex_height)
    if not strokes or cols < 2 or rows < 2 or world_width_hu <= 0.0 or world_height_hu <= 0.0:
        return ()
    half_w = float(world_width_hu) * 0.5
    half_h = float(world_height_hu) * 0.5
    px_x = float(world_width_hu) / float(cols)
    px_y = float(world_height_hu) / float(rows)
    pad = max(1, int(margin_px))

    rects: list[tuple[int, int, int, int]] = []
    for st in strokes:
        pts = getattr(st, "points", ())
        radius = float(getattr(st, "radius_hu", 0.0))
        if not pts or radius <= 0.0:
            continue
        xs = [float(p.x) for p in pts]
        ys = [float(p.y) for p in pts]
        min_x = min(xs) - radius
        max_x = max(xs) + radius
        min_y = min(ys) - radius
        max_y = max(ys) + radius
        x0 = max(0, int(math.floor((min_x + half_w) / px_x - 0.5)) - pad)
        x1 = min(cols, int(math.ceil((max_x + half_w) / px_x - 0.5)) + 1 + pad)
        y0 = max(0, int(math.floor((half_h - max_y) / px_y - 0.5)) - pad)
        y1 = min(rows, int(math.ceil((half_h - min_y) / px_y - 0.5)) + 1 + pad)
        if x0 < x1 and y0 < y1:
            rects.append((x0, y0, x1, y1))
    return tuple(rects)


def upload_2d_texture_subrects(
    gl: Any,
    tex: QOpenGLTexture | None,
    full_rgba: np.ndarray,
    dirty_rects: Sequence[tuple[int, int, int, int]] | None,
) -> bool:
    """Update only *dirty_rects* of an existing RGBA8 ``QOpenGLTexture`` via ``glTexSubImage2D``.

    Returns ``True`` if all rects were streamed in-place on the GPU, or ``False`` if the
    caller must fall back to a full ``upload_2d_texture`` (e.g. texture not yet created,
    resized, or missing ``glTexSubImage2D``).
    """

    if gl is None or tex is None or not dirty_rects:
        return False
    if not hasattr(gl, "glTexSubImage2D"):
        return False
    if full_rgba.ndim != 3 or full_rgba.shape[2] != 4:
        return False
    h, w = int(full_rgba.shape[0]), int(full_rgba.shape[1])
    if hasattr(tex, "isCreated") and not tex.isCreated():
        return False
    if int(tex.width()) != w or int(tex.height()) != h:
        return False

    tex.bind()
    try:
        if hasattr(gl, "glPixelStorei"):
            gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        for rx0, ry0, rx1, ry1 in dirty_rects:
            x0 = max(0, min(w, int(rx0)))
            y0 = max(0, min(h, int(ry0)))
            x1 = max(x0, min(w, int(rx1)))
            y1 = max(y0, min(h, int(ry1)))
            if x1 <= x0 or y1 <= y0:
                continue
            sub = np.ascontiguousarray(full_rgba[y0:y1, x0:x1], dtype=np.uint8)
            gl.glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                VoidPtr(sub.ctypes.data),
            )
    finally:
        tex.release()
    return True


__all__ = [
    "GL_RGBA",
    "GL_TEXTURE_2D",
    "GL_UNPACK_ALIGNMENT",
    "GL_UNSIGNED_BYTE",
    "compute_splat_dirty_rects",
    "upload_2d_texture_subrects",
    "upload_buffer_zero_copy",
]
