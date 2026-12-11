"""Lightweight 3D live VMF light uniform sync & selected spotlight cone gizmo builder.

Syncs active VMF ``light`` and ``light_spot`` entities directly into ``AccentLights3DState``
and builds a tiny dedicated wireframe cone/halo gizmo layer (``"vmf_light_gizmo"``) for
selected light entities so ``OverlayHistory.preview`` slider/transform drags never trigger
VMF mesh, prop, or BVH rebuilds.

Boundary rules: zero ``source.*`` imports, zero ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Iterable, Sequence

import numpy as np

from core.scene.vmf_lights import VmfLiveLight, extract_vmf_live_lights

from .mesh_3d import ColoredMesh


def _append_bar(
    chunks: list[np.ndarray],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    half_width: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a thin 3D rectangular beam segment between *p0* and *p1* (8 triangles)."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    if seg_len <= 1e-4:
        return
    ux, uy, uz = dx / seg_len, dy / seg_len, dz / seg_len
    ref = (0.0, 0.0, 1.0) if abs(uz) < 0.92 else (1.0, 0.0, 0.0)
    # s = normalize(u x ref)
    sx = uy * ref[2] - uz * ref[1]
    sy = uz * ref[0] - ux * ref[2]
    sz = ux * ref[1] - uy * ref[0]
    sm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if sm <= 1e-6:
        return
    sx, sy, sz = (sx / sm) * half_width, (sy / sm) * half_width, (sz / sm) * half_width
    # t = u x s_unit * half_width
    tx = (uy * sz - uz * sy)
    ty = (uz * sx - ux * sz)
    tz = (ux * sy - uy * sx)

    c0 = (p0[0] + sx, p0[1] + sy, p0[2] + sz)
    c1 = (p0[0] - sx, p0[1] - sy, p0[2] - sz)
    c2 = (p1[0] + sx, p1[1] + sy, p1[2] + sz)
    c3 = (p1[0] - sx, p1[1] - sy, p1[2] - sz)

    d0 = (p0[0] + tx, p0[1] + ty, p0[2] + tz)
    d1 = (p0[0] - tx, p0[1] - ty, p0[2] - tz)
    d2 = (p1[0] + tx, p1[1] + ty, p1[2] + tz)
    d3 = (p1[0] - tx, p1[1] - ty, p1[2] - tz)

    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    tris = (
        (c0, c1, c2, (0.0, 0.0, 1.0)),
        (c2, c1, c3, (0.0, 0.0, 1.0)),
        (d0, d1, d2, (0.0, 0.0, 1.0)),
        (d2, d1, d3, (0.0, 0.0, 1.0)),
    )
    arr = np.empty((12, 9), dtype=np.float32)
    idx = 0
    for a, b_pt, c, n in tris:
        for v in (a, b_pt, c):
            arr[idx, 0:3] = v
            arr[idx, 3:6] = n
            arr[idx, 6:9] = (r, g, b)
            idx += 1
    chunks.append(arr)


def _basis_for_direction(dir_xyz: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    dx, dy, dz = dir_xyz
    ref = (0.0, 0.0, 1.0) if abs(dz) < 0.92 else (1.0, 0.0, 0.0)
    rx = dy * ref[2] - dz * ref[1]
    ry = dz * ref[0] - dx * ref[2]
    rz = dx * ref[1] - dy * ref[0]
    rm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rm <= 1e-6:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    rx, ry, rz = rx / rm, ry / rm, rz / rm
    ux = dy * rz - dz * ry
    uy = dz * rx - dx * rz
    uz = dx * ry - dy * rx
    return ((rx, ry, rz), (ux, uy, uz))


def build_selected_vmf_light_gizmo_mesh(lights: Sequence[VmfLiveLight]) -> ColoredMesh:
    """Build lightweight 3D spotlight cone / point-light halo gizmos for selected lights only."""
    selected = [lt for lt in lights if lt.is_selected]
    if not selected:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)

    chunks: list[np.ndarray] = []
    for lt in selected:
        ox, oy, oz = lt.origin
        cr = max(0.35, lt.color_rgb[0] / 255.0)
        cg = max(0.35, lt.color_rgb[1] / 255.0)
        cb = max(0.35, lt.color_rgb[2] / 255.0)
        outer_rgb = (cr, cg, cb)
        inner_rgb = (min(1.0, cr * 1.15 + 0.15), min(1.0, cg * 1.15 + 0.15), min(1.0, cb * 1.15 + 0.15))

        if lt.is_spot:
            length = max(96.0, min(512.0, lt.zero_percent_distance * 0.45))
            dx, dy, dz = lt.dir_xyz
            tip = (ox + dx * length, oy + dy * length, oz + dz * length)
            _append_bar(chunks, (ox, oy, oz), tip, 3.0, inner_rgb)

            right, up = _basis_for_direction(lt.dir_xyz)
            outer_r = math.tan(math.radians(min(82.0, max(2.0, lt.outer_cone)))) * length
            outer_r = min(outer_r, length * 2.2)
            inner_r = math.tan(math.radians(min(80.0, max(0.5, lt.inner_cone)))) * length
            inner_r = min(inner_r, outer_r)

            segs = 12
            outer_pts: list[tuple[float, float, float]] = []
            inner_pts: list[tuple[float, float, float]] = []
            for i in range(segs):
                ang = (2.0 * math.pi * i) / segs
                ca, sa = math.cos(ang), math.sin(ang)
                bx = right[0] * ca + up[0] * sa
                by = right[1] * ca + up[1] * sa
                bz = right[2] * ca + up[2] * sa
                outer_pts.append((tip[0] + bx * outer_r, tip[1] + by * outer_r, tip[2] + bz * outer_r))
                inner_pts.append((tip[0] + bx * inner_r, tip[1] + by * inner_r, tip[2] + bz * inner_r))

            for i in range(segs):
                p_cur = outer_pts[i]
                p_nxt = outer_pts[(i + 1) % segs]
                _append_bar(chunks, p_cur, p_nxt, 2.5, outer_rgb)
                if i % 3 == 0:
                    _append_bar(chunks, (ox, oy, oz), p_cur, 2.5, outer_rgb)
                if inner_r > 4.0:
                    _append_bar(chunks, inner_pts[i], inner_pts[(i + 1) % segs], 2.0, inner_rgb)
        else:
            rad = max(48.0, min(220.0, lt.zero_percent_distance * 0.28))
            segs = 12
            for plane in (
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ):
                u_ax, v_ax = plane
                ring: list[tuple[float, float, float]] = []
                for i in range(segs):
                    ang = (2.0 * math.pi * i) / segs
                    ca, sa = math.cos(ang), math.sin(ang)
                    ring.append(
                        (
                            ox + (u_ax[0] * ca + v_ax[0] * sa) * rad,
                            oy + (u_ax[1] * ca + v_ax[1] * sa) * rad,
                            oz + (u_ax[2] * ca + v_ax[2] * sa) * rad,
                        )
                    )
                for i in range(segs):
                    _append_bar(chunks, ring[i], ring[(i + 1) % segs], 2.2, outer_rgb)

    if not chunks:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    stacked = np.vstack(chunks)
    return ColoredMesh(stacked, int(stacked.shape[0]))


def _request_canvas_gl_redraw(canvas: Any) -> None:
    """Force a genuine OpenGL FBO re-render (``_frame_dirty = True``), never a stale blit."""
    if hasattr(canvas, "_mark_dirty_and_update"):
        canvas._mark_dirty_and_update()
    else:
        canvas.update()


def sync_vmf_live_lights_3d(
    canvas: Any,
    backend: Any,
    selected_ids: Iterable[str] = (),
    *,
    update_canvas: bool = True,
) -> int:
    """Upload active VMF ``light``/``light_spot`` entities to ``canvas._accent_lights`` + gizmo layer.

    Lightweight O(L) operation — touches ZERO VMF triangle meshes, prop instances, or BVH structures.
    """
    if backend is None:
        canvas._accent_lights.clear()
        canvas._pending_colored["vmf_light_gizmo"] = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        if update_canvas:
            _request_canvas_gl_redraw(canvas)
        return 0
    sel_tuple = tuple(str(x) for x in selected_ids if x)
    live_lights = extract_vmf_live_lights(backend, selected_ids=sel_tuple)
    count = canvas._accent_lights.set_live_lights(
        tuple(lt.to_static_accent_light() for lt in live_lights),
        priority_ids=frozenset(lt.object_id for lt in live_lights if lt.is_selected),
    )
    gizmo = build_selected_vmf_light_gizmo_mesh(live_lights)
    canvas._pending_colored["vmf_light_gizmo"] = gizmo
    if update_canvas:
        _request_canvas_gl_redraw(canvas)
    return count


def sync_vmf_light_only_canvas_3d(
    canvas: Any,
    backend: Any,
    selected_object_id: str | None = None,
    selected_object_ids: Iterable[str] = (),
    *,
    selected_refs: tuple[Any, ...] | None = None,
) -> int:
    """Update live GPU lights, cone gizmo, and selection marker with ZERO mesh/prop/BVH rebuild.

    Also keeps ``canvas._scene_overlay_key`` synchronized with ``backend.objects.overlay_revision``
    so subsequent view syncs do not redundantly rebuild unchanged static props or brush meshes.
    """
    sel_tuple = tuple(str(x) for x in selected_object_ids if x)
    if selected_object_id and selected_object_id not in sel_tuple:
        sel_tuple = (str(selected_object_id), *sel_tuple)
    count = sync_vmf_live_lights_3d(canvas, backend, sel_tuple, update_canvas=False)
    if backend is not None and hasattr(canvas, "_scene_zones_and_selection_to_colored"):
        canvas._selected_scene_object_id = selected_object_id
        canvas._selected_scene_object_ids = sel_tuple
        if selected_refs is not None:
            canvas._selected_vmf_refs = tuple(selected_refs)
        canvas._pending_colored["scene_zones"] = canvas._scene_zones_and_selection_to_colored(
            backend, selected_object_id, sel_tuple
        )
        from .viewport_3d_scene_sync import SceneOverlaySyncKey

        cur_key = getattr(canvas, "_scene_overlay_key", None)
        if isinstance(cur_key, SceneOverlaySyncKey) and cur_key.backend_id == id(backend):
            dom = getattr(backend, "overlay_domain_revisions", None)
            ov_rev = int(backend.objects.overlay_revision)
            eff_refs = tuple(selected_refs) if selected_refs is not None else cur_key.selected_refs
            canvas._scene_overlay_key = replace(
                cur_key,
                lights_visual_rev=int(dom.lights_visual) if dom is not None else ov_rev,
                entities_metadata_rev=int(dom.entities_metadata) if dom is not None else ov_rev,
                visgroup_rev=int(getattr(backend, "visgroup_revision", cur_key.visgroup_rev)),
                selected_object_id=selected_object_id,
                selected_object_ids=sel_tuple,
                selected_refs=eff_refs,
                overlay_revision=ov_rev,
            )
    _request_canvas_gl_redraw(canvas)
    return count


__all__ = [
    "build_selected_vmf_light_gizmo_mesh",
    "sync_vmf_light_only_canvas_3d",
    "sync_vmf_live_lights_3d",
]
