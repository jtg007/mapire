"""Pure-CPU VMF 2D top-down relief & vectorized Z-Cutaway heightfield rasterizer (Wave 2.1).

Separates top-down cache keys strictly by geometry domain (``surface_topdown_key`` vs.
``prop_topdown_key``) so pure entity, light, KV, I/O, volume, zone, or route edits NEVER
invalidate CPU top-down renders, cutaway heightfields, or GL terrain uploads.

Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtGui import QImage

from core.scene import SceneBackend, SceneBounds

from .map_overlay import terrain_shade_rgb


def compute_topdown_dimensions(bounds: SceneBounds, max_size_px: int = 1536) -> tuple[int, int]:
    """Return aspect-preserving ``(width, height)`` pixel dimensions for ``bounds``."""
    max_px = max(128, int(max_size_px))
    aspect = float(bounds.width_hu) / max(1.0, float(bounds.height_hu))
    if aspect >= 1.0:
        return max_px, max(64, int(round(max_px / aspect)))
    return max(64, int(round(max_px * aspect))), max_px


def build_surface_topdown_key(
    backend: SceneBackend,
    package: Any | None = None,
    *,
    cutaway_z: float | None = None,
) -> tuple[object, ...]:
    """Build a surface-only top-down cache key decoupled from entity/light/KV/I/O edits.

    Depends strictly on world/terrain/displacement geometry, material/solid-visibility state,
    preview package identity, and Z-Cutaway plane height.
    """
    disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
    mat_rev = int(getattr(backend, "material_revision", 0))
    solid_vis_rev = int(
        getattr(backend, "solid_visibility_revision", getattr(backend, "visgroup_revision", 0))
    )
    pkg_id = id(package) if package is not None else 0
    cut_key = None if cutaway_z is None else round(float(cutaway_z), 2)
    return (
        id(backend),
        pkg_id,
        int(backend.surface.terrain_revision),
        disp_rev,
        mat_rev,
        solid_vis_rev,
        cut_key,
    )


def build_prop_topdown_key(
    backend: SceneBackend,
    *,
    show_props: bool,
) -> tuple[object, ...]:
    """Build a GL-only prop/structure/mprefab top-down invalidation key.

    Invalidates ONLY when 3D-renderable prop/structure/mprefab models, transforms, or
    visgroup/quick-hide entity visibility changed (ignored in pure CPU fallback mode).
    """
    want_props = bool(show_props)
    if not want_props:
        return (False, 0, 0, 0, 0)
    dom = getattr(backend, "overlay_domain_revisions", None)
    if dom is not None:
        props_rev = int(dom.props_3d)
        struct_rev = int(dom.structures_instances)
        mprefab_rev = int(dom.mprefabs)
    else:
        ov_rev = int(backend.objects.overlay_revision)
        props_rev, struct_rev, mprefab_rev = ov_rev, 0, 0
    vg_rev = int(getattr(backend, "visgroup_revision", 0))
    return (True, props_rev, struct_rev, mprefab_rev, vg_rev)


def rasterize_cutaway_heightfield_cpu(
    backend: Any,
    cutaway_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy rasterization of highest visible triangle Z ``<= cutaway_z`` (south-up).

    Returns ``(heights_2d, valid_mask_2d)`` so roofs above ``cutaway_z`` are cleanly sliced
    away to reveal interior bunker/building floors underneath even in CPU/offscreen mode.
    """
    field = backend.surface.primary_heightfield
    base_h = np.asarray(field.values, dtype=np.float64)
    rows, cols = base_h.shape
    mesh = backend.surface.triangle_mesh
    cz_lim = float(cutaway_z) + 1e-3
    if mesh is None or mesh.triangle_count == 0 or rows < 2 or cols < 2:
        valid = base_h <= cz_lim
        return np.where(valid, base_h, float(np.min(base_h)) if base_h.size else 0.0), valid

    bounds = backend.surface.bounds
    min_x, max_x = float(bounds.min_x), float(bounds.max_x)
    min_y, max_y = float(bounds.min_y), float(bounds.max_y)
    dx = (max_x - min_x) / max(cols - 1, 1)
    dy = (max_y - min_y) / max(rows - 1, 1)
    if dx <= 1e-6 or dy <= 1e-6:
        return base_h, base_h <= cz_lim

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.indices, dtype=np.int32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    tri_min_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    e1x = v1[:, 0] - v0[:, 0]
    e1y = v1[:, 1] - v0[:, 1]
    e2x = v2[:, 0] - v0[:, 0]
    e2y = v2[:, 1] - v0[:, 1]
    area2 = e1x * e2y - e2x * e1y
    keep = (tri_min_z <= cz_lim) & (np.abs(area2) > 1e-3)
    if not np.any(keep):
        return np.full((rows, cols), float(bounds.min_z), dtype=np.float64), np.zeros((rows, cols), dtype=bool)

    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    e1x, e1y = e1x[keep], e1y[keep]
    e2x, e2y = e2x[keep], e2y[keep]
    e1z = v1[:, 2] - v0[:, 2]
    e2z = v2[:, 2] - v0[:, 2]
    inv_a = 1.0 / area2[keep]

    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    tri_min_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_max_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_min_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tri_max_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    c0s = np.clip(np.ceil((tri_min_x - min_x) * inv_dx - 1e-3).astype(np.int32), 0, cols - 1)
    c1s = np.clip(np.floor((tri_max_x - min_x) * inv_dx + 1e-3).astype(np.int32), 0, cols - 1)
    r0s = np.clip(np.ceil((tri_min_y - min_y) * inv_dy - 1e-3).astype(np.int32), 0, rows - 1)
    r1s = np.clip(np.floor((tri_max_y - min_y) * inv_dy + 1e-3).astype(np.int32), 0, rows - 1)

    has_cells = (c1s >= c0s) & (r1s >= r0s)
    z_buf = np.full((rows, cols), -np.inf, dtype=np.float64)

    if np.any(has_cells):
        v0 = v0[has_cells]
        e1x, e1y, e1z = e1x[has_cells], e1y[has_cells], e1z[has_cells]
        e2x, e2y, e2z = e2x[has_cells], e2y[has_cells], e2z[has_cells]
        inv_a = inv_a[has_cells]
        c0s, c1s, r0s, r1s = c0s[has_cells], c1s[has_cells], r0s[has_cells], r1s[has_cells]

        cx = (c1s - c0s + 1).astype(np.int64)
        cy = (r1s - r0s + 1).astype(np.int64)
        areas = cx * cy

        # Path A: Vectorized batch expansion for normal/small triangles (<= 64 grid samples).
        small = areas <= 64
        if np.any(small):
            s_idx = np.nonzero(small)[0]
            s_areas = areas[small]
            chunk_start = 0
            n_small = int(s_idx.size)
            while chunk_start < n_small:
                cum = np.cumsum(s_areas[chunk_start:])
                cut = int(np.searchsorted(cum, 500_000, side="right"))
                chunk_end = max(chunk_start + 1, chunk_start + cut)
                sub = s_idx[chunk_start:chunk_end]
                sub_areas = s_areas[chunk_start:chunk_end]
                total = int(sub_areas.sum())
                tri_rep = np.repeat(sub, sub_areas)
                starts = np.cumsum(sub_areas) - sub_areas
                local = np.arange(total, dtype=np.int64) - np.repeat(starts, sub_areas)
                cx_rep = np.repeat(cx[sub], sub_areas)
                dr = local // cx_rep
                dc = local - dr * cx_rep
                gr = (np.repeat(r0s[sub], sub_areas) + dr).astype(np.int32)
                gc = (np.repeat(c0s[sub], sub_areas) + dc).astype(np.int32)

                px = (min_x + gc * dx) - v0[tri_rep, 0]
                py = (min_y + gr * dy) - v0[tri_rep, 1]
                ia = inv_a[tri_rep]
                u = (px * e2y[tri_rep] - py * e2x[tri_rep]) * ia
                v = (e1x[tri_rep] * py - e1y[tri_rep] * px) * ia
                inside = (u >= -1e-4) & (v >= -1e-4) & ((u + v) <= 1.0 + 1e-4)
                if np.any(inside):
                    tr_in = tri_rep[inside]
                    zp = v0[tr_in, 2] + u[inside] * e1z[tr_in] + v[inside] * e2z[tr_in]
                    ok = zp <= cz_lim
                    if np.any(ok):
                        np.maximum.at(z_buf, (gr[inside][ok], gc[inside][ok]), zp[ok])
                chunk_start = chunk_end

        # Path B: Vectorized tile meshgrid per large brush face (> 64 grid samples).
        large = np.nonzero(~small)[0]
        if large.size > 0:
            xs = min_x + np.arange(cols, dtype=np.float64) * dx
            ys = min_y + np.arange(rows, dtype=np.float64) * dy
            for tid in large.tolist():
                c0, c1, r0, r1 = int(c0s[tid]), int(c1s[tid]), int(r0s[tid]), int(r1s[tid])
                px = xs[c0 : c1 + 1][None, :] - float(v0[tid, 0])
                py = ys[r0 : r1 + 1][:, None] - float(v0[tid, 1])
                ia = float(inv_a[tid])
                u = (px * float(e2y[tid]) - py * float(e2x[tid])) * ia
                v = (float(e1x[tid]) * py - float(e1y[tid]) * px) * ia
                inside = (u >= -1e-4) & (v >= -1e-4) & ((u + v) <= 1.0 + 1e-4)
                if not np.any(inside):
                    continue
                zp = float(v0[tid, 2]) + u * float(e1z[tid]) + v * float(e2z[tid])
                ok = inside & (zp <= cz_lim)
                if np.any(ok):
                    patch = z_buf[r0 : r1 + 1, c0 : c1 + 1]
                    patch[ok] = np.maximum(patch[ok], zp[ok])

    valid = np.isfinite(z_buf)
    fill_z = float(np.min(z_buf[valid])) if np.any(valid) else float(bounds.min_z)
    return np.where(valid, z_buf, fill_z), valid


def render_vmf_topdown_cpu(
    backend: SceneBackend,
    package: Any | None = None,
    *,
    cutaway_z: float | None = None,
) -> QImage:
    """Fast pure-CPU water-aware relief render for offscreen/non-GL environments."""
    field = backend.surface.primary_heightfield
    valid_mask: np.ndarray | None = None
    if hasattr(backend, "has_active_solid_vis_filter"):
        has_solid_vis_filter = bool(backend.has_active_solid_vis_filter)
    else:
        has_solid_vis_filter = bool(
            getattr(backend, "quick_hide_active", False) or getattr(backend, "visgroup_filter_active", False)
        )
    if cutaway_z is not None:
        heights, valid_mask = rasterize_cutaway_heightfield_cpu(backend, float(cutaway_z))
    elif has_solid_vis_filter:
        heights, valid_mask = rasterize_cutaway_heightfield_cpu(
            backend, float(backend.surface.bounds.max_z) + 128.0
        )
    else:
        heights = np.asarray(field.values, dtype=np.float64)
    rgb = np.array(terrain_shade_rgb(heights), dtype=np.uint8, copy=True)

    # Tint water volumes / submerged terrain so coastal & island maps read clearly even without GL.
    water_level: float | None = None
    tropical = False
    if package is not None and package.water is not None:
        water_level = float(package.water.water_level_hu)
        tropical = bool(package.water.tropical)
    else:
        water_vols = [v for v in backend.inspection_volumes() if v.category == "water"]
        if water_vols:
            water_level = float(max(v.bounds_max[2] for v in water_vols))
            tropical = any("tropic" in (getattr(v, "label", "") or "").lower() for v in water_vols)

    if water_level is not None and heights.size > 0 and (cutaway_z is None or water_level <= float(cutaway_z)):
        # rgb is north-up (row 0 = max_y), heights is south-up (row 0 = min_y).
        h_north = heights[::-1, :]
        depth = water_level - h_north
        under = depth > 0.0
        if valid_mask is not None:
            under &= valid_mask[::-1, :]
        if np.any(under):
            d_pos = np.clip(depth, 0.0, 1000.0)
            depth_t = 1.0 - np.exp(-d_pos / 140.0)
            shallow = np.array([42.0, 148.0, 162.0] if tropical else [36.0, 104.0, 132.0])
            deep = np.array([14.0, 60.0, 98.0] if tropical else [14.0, 44.0, 74.0])
            water_col = shallow[None, None, :] * (1.0 - depth_t[..., None]) + deep[None, None, :] * depth_t[..., None]
            # Crisp shoreline foam band (0..18 HU depth)
            foam = np.clip((18.0 - d_pos) / 18.0, 0.0, 1.0) * 0.42
            water_col = water_col * (1.0 - foam[..., None]) + 228.0 * foam[..., None]
            alpha = np.clip(0.52 + 0.44 * depth_t, 0.52, 0.96)[..., None]
            blended = rgb.astype(np.float64) * (1.0 - alpha) + water_col * alpha
            rgb = np.where(under[..., None], np.clip(blended, 0.0, 255.0).astype(np.uint8), rgb)

    if valid_mask is not None:
        valid_north = valid_mask[::-1, :]
        rgb = np.where(valid_north[..., None], rgb, np.array([26, 32, 40], dtype=np.uint8))

    contiguous = np.ascontiguousarray(rgb)
    return QImage(
        contiguous.data,
        contiguous.shape[1],
        contiguous.shape[0],
        contiguous.strides[0],
        QImage.Format.Format_RGB888,
    ).convertToFormat(QImage.Format.Format_RGB32)


def qimage_to_rgb_array(image: QImage | None) -> np.ndarray | None:
    """Convert a ``QImage`` into a detached contiguous ``(H, W, 3)`` ``uint8`` RGB array."""
    if image is None or image.isNull():
        return None
    rgb_img = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = int(rgb_img.width()), int(rgb_img.height())
    if w <= 0 or h <= 0:
        return None
    bpl = int(rgb_img.bytesPerLine())
    raw = bytes(rgb_img.constBits())[: h * bpl]
    if len(raw) < h * bpl:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, bpl))
    return np.ascontiguousarray(arr[:, : w * 3].reshape((h, w, 3)).copy())


def capture_vmf_topdown_rgb(
    renderer: Any,
    backend: Any,
    package: Any,
    *,
    show_props: bool = True,
) -> np.ndarray | None:
    """Render & detach the GPU top-down RGB image on the Qt main thread for true-to-game minimap export."""
    if renderer is None or backend is None or package is None or not package.material_batches:
        return None
    qimg = renderer.render(backend, package, show_props=show_props)
    if not renderer.last_used_gpu or qimg.isNull():
        return None
    return qimage_to_rgb_array(qimg)


__all__ = [
    "build_prop_topdown_key",
    "build_surface_topdown_key",
    "capture_vmf_topdown_rgb",
    "compute_topdown_dimensions",
    "qimage_to_rgb_array",
    "rasterize_cutaway_heightfield_cpu",
    "render_vmf_topdown_cpu",
]
