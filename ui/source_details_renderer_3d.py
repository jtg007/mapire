"""OpenGL 3.3 Core 3D renderer for Etappe 4c Source Details (Ropes, Tracktrains & 4-Corner Overlays).

Strictly honors all Mapire OpenGL 3.3 Core Profile contracts:
- Uses ``canvas._color_prog`` with :func:`bind_mvp_z_and_cutaway_3d` and ``uLayerAlpha``,
  plus ``canvas._vmf_mat_prog`` for resident-GPU textured ``info_overlay`` quads (0 main-thread I/O).
- Explicitly binds ``canvas._vao`` around all color-shader draw calls and cleans up every
  owned VBO/VAO in :meth:`destroy_gl` (0 GL errors, 0 orphaned GPU resources).
- **0.0% idle overhead:** zero QTimers, zero polling; returns immediately when a scene has
  no ropes, ``path_track``/``func_tracktrain``, or ``info_overlay`` entities, and only
  rebuilds GPU buffers when the scene/selection revision key changes.
- Supports interactive 4-corner handle picking & drag distortion on any selected ``info_overlay``.
- Zero ``source.*``, ``tools.*``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.brush_entities import BrushEntityRecord
from core.convex_brush import ConvexBrush
from core.rope_catenary import RopeSpanRenderSpec, extract_rope_spans_for_render
from core.surface_overlays import (
    ResolvedSurfaceOverlay,
    parse_surface_overlay_from_kvs,
    update_overlay_corner_world_kvs,
)
from core.tracktrain_builder import (
    TrackSegmentRenderSpec,
    TracktrainBowRenderSpec,
    extract_tracktrain_render_data,
)

from .brush_renderer_3d import _lookup_existing_gpu_texture
from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_program_cache import GLProgramCache, bind_vmf_batch_vao
from .gl_scene_3d import (
    GL_BLEND,
    GL_FLOAT,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    GLVmfMaterialBatch,
)
from .gl_shadows_3d import GL_POLYGON_OFFSET_FILL

GL_LINES = 0x0001
GL_CULL_FACE = 0x0B44
GL_DEPTH_TEST = 0x0B71

_ROPE_RGB: tuple[float, float, float] = (0.14, 0.16, 0.20)
_ROPE_HIGHLIGHT_RGB: tuple[float, float, float] = (0.94, 0.72, 0.28)
_TRACK_PRIMARY_RGB: tuple[float, float, float] = (0.20, 0.88, 0.98)
_TRACK_ALT_RGB: tuple[float, float, float] = (0.92, 0.36, 0.88)
_TRAIN_BOW_TURNING_RGB: tuple[float, float, float] = (0.28, 0.96, 0.42)
_TRAIN_BOW_FIXED_RGB: tuple[float, float, float] = (0.48, 0.76, 0.98)
_OVERLAY_FALLBACK_RGB: tuple[float, float, float] = (0.86, 0.48, 0.20)
_OVERLAY_EDGE_RGB: tuple[float, float, float] = (0.28, 0.90, 0.82)
_OVERLAY_SEL_EDGE_RGB: tuple[float, float, float] = (1.0, 0.84, 0.22)
_HANDLE_RGB: tuple[float, float, float] = (1.0, 0.90, 0.24)
_HANDLE_ACTIVE_RGB: tuple[float, float, float] = (1.0, 0.36, 0.18)


def _kv_ci(raw: Any) -> dict[str, str]:
    if isinstance(raw, Mapping):
        return {str(k).strip().lower(): str(v) for k, v in raw.items()}
    return {str(k).strip().lower(): str(v) for k, v in (raw or ())}


def _append_ribbon_segment(
    tris: list[np.ndarray],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    half_width: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a camera-agnostic crossed 2-plane 3D ribbon between *a* and *b* (4 triangles)."""
    pa = np.array(a, dtype=np.float64)
    pb = np.array(b, dtype=np.float64)
    d = pb - pa
    dlen = float(np.linalg.norm(d))
    if dlen < 1e-4:
        return
    t = d / dlen
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(t[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    side1 = np.cross(t, up)
    side1 /= max(1e-9, float(np.linalg.norm(side1)))
    side2 = np.cross(t, side1)
    side2 /= max(1e-9, float(np.linalg.norm(side2)))

    out = np.empty((12, 9), dtype=np.float32)
    ti = 0
    for s_vec, n_vec in ((side1, side2), (side2, side1)):
        o = s_vec * float(half_width)
        q = (pa - o, pa + o, pb + o, pb - o)
        n3 = (float(n_vec[0]), float(n_vec[1]), float(n_vec[2]))
        for idx in (0, 1, 2, 0, 2, 3):
            out[ti, 0:3] = q[idx]
            out[ti, 3:6] = n3
            out[ti, 6:9] = rgb
            ti += 1
    tris.append(out)


def _append_diamond_marker(
    tris: list[np.ndarray],
    center: tuple[float, float, float],
    radius: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append an 8-triangle octahedron marker centered at *center*."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r = float(radius)
    pts = (
        (cx, cy, cz + r), (cx, cy, cz - r),
        (cx + r, cy, cz), (cx, cy + r, cz), (cx - r, cy, cz), (cx, cy - r, cz),
    )
    faces = (
        (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 2),
        (1, 3, 2), (1, 4, 3), (1, 5, 4), (1, 2, 5),
    )
    arr = np.empty((24, 9), dtype=np.float32)
    ti = 0
    for ia, ib, ic in faces:
        va = np.array(pts[ia], dtype=np.float64)
        vb = np.array(pts[ib], dtype=np.float64)
        vc = np.array(pts[ic], dtype=np.float64)
        n = np.cross(vb - va, vc - va)
        nl = float(np.linalg.norm(n))
        n = n / nl if nl > 1e-9 else np.array([0.0, 0.0, 1.0])
        for v in (va, vb, vc):
            arr[ti, 0:3] = v
            arr[ti, 3:6] = n
            arr[ti, 6:9] = rgb
            ti += 1
    tris.append(arr)


def _append_arrow_3d(
    tris: list[np.ndarray],
    lines: list[np.ndarray],
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    shaft_radius: float = 2.0,
    head_len: float = 22.0,
    head_width: float = 10.0,
) -> None:
    """Append a bold 3D directional arrow (shaft ribbon + 2 crossed arrowhead fins + crisp line)."""
    pa = np.array(start, dtype=np.float64)
    pb = np.array(end, dtype=np.float64)
    d = pb - pa
    dlen = float(np.linalg.norm(d))
    if dlen < 1e-3:
        return
    t = d / dlen
    hl = min(float(head_len), dlen * 0.45)
    hw = min(float(head_width), hl * 0.6)
    base = pb - t * hl
    _append_ribbon_segment(tris, start, tuple(base.tolist()), shaft_radius, rgb)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(t[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    s1 = np.cross(t, up)
    s1 /= max(1e-9, float(np.linalg.norm(s1)))
    s2 = np.cross(t, s1)
    s2 /= max(1e-9, float(np.linalg.norm(s2)))

    head = np.empty((6, 9), dtype=np.float32)
    ti = 0
    for side_v, norm_v in ((s1, s2), (s2, s1)):
        for pt in (pb, base + side_v * hw, base - side_v * hw):
            head[ti, 0:3] = pt
            head[ti, 3:6] = norm_v
            head[ti, 6:9] = rgb
            ti += 1
    tris.append(head)

    larr = np.empty((6, 6), dtype=np.float32)
    larr[0, 0:3], larr[1, 0:3] = pa, pb
    larr[2, 0:3], larr[3, 0:3] = pb, base + s1 * hw
    larr[4, 0:3], larr[5, 0:3] = pb, base - s1 * hw
    larr[:, 3:6] = rgb
    lines.append(larr)


@dataclass(frozen=True)
class SourceDetailsCpuBuffers:
    """Interleaved CPU vertex arrays ready for zero-copy OpenGL 3.3 upload."""

    solid_tris_9f: np.ndarray        # Ropes + path_track arrows + +X bow + corner handles
    overlay_fallback_9f: np.ndarray  # Translucent quads for uncached info_overlay materials
    lines_6f: np.ndarray             # Rope strands + track rails + overlay borders
    textured_overlays: tuple[tuple[str, np.ndarray], ...]  # (material, verts_9f[N,9])
    overlays: tuple[ResolvedSurfaceOverlay, ...]

    @property
    def has_geometry(self) -> bool:
        return (
            self.solid_tris_9f.shape[0] > 0
            or self.overlay_fallback_9f.shape[0] > 0
            or self.lines_6f.shape[0] > 0
            or bool(self.textured_overlays)
        )


def build_source_details_cpu_buffers(
    *,
    point_entities: Sequence[tuple[str, str, tuple[float, float, float], Mapping[str, str]]],
    brush_entities: Sequence[BrushEntityRecord],
    brushes: Sequence[ConvexBrush] = (),
    selected_entity_ids: frozenset[str] = frozenset(),
    active_corner_drag: tuple[str, int, tuple[float, float, float]] | None = None,
    has_gpu_texture_fn: Any = None,
) -> SourceDetailsCpuBuffers:
    """Build GPU-ready interleaved arrays for ropes, tracktrain routes, and 4-corner ``info_overlay``s."""
    solid_tris: list[np.ndarray] = []
    ov_fallback: list[np.ndarray] = []
    lines: list[np.ndarray] = []
    tex_chunks: dict[str, list[np.ndarray]] = {}
    resolved_overlays: list[ResolvedSurfaceOverlay] = []

    # 1) Hanging cable parabolas (move_rope -> keyframe_rope)
    rope_spans: tuple[RopeSpanRenderSpec, ...] = extract_rope_spans_for_render(point_entities, samples_per_span=16)
    rope_anchor_pts: set[tuple[float, float, float]] = set()
    for span in rope_spans:
        pts = span.samples_xyz
        if len(pts) < 2:
            continue
        is_sel = (span.start_entity_id in selected_entity_ids) or (span.end_entity_id in selected_entity_ids)
        rgb = _ROPE_HIGHLIGHT_RGB if is_sel else (0.28, 0.34, 0.42)
        strand_rgb = (1.0, 0.85, 0.32) if is_sel else (0.74, 0.80, 0.88)
        hw = max(1.8, 0.65 * float(span.width_hu))
        n_seg = len(pts) - 1
        larr = np.empty((n_seg * 2, 6), dtype=np.float32)
        for i in range(n_seg):
            _append_ribbon_segment(solid_tris, pts[i], pts[i + 1], hw, rgb)
            larr[i * 2, 0:3] = pts[i]
            larr[i * 2 + 1, 0:3] = pts[i + 1]
        larr[:, 3:6] = strand_rgb
        lines.append(larr)
        rope_anchor_pts.add((round(span.start_hu[0], 1), round(span.start_hu[1], 1), round(span.start_hu[2], 1)))
        rope_anchor_pts.add((round(span.end_hu[0], 1), round(span.end_hu[1], 1), round(span.end_hu[2], 1)))
    for ap in sorted(rope_anchor_pts):
        _append_diamond_marker(solid_tris, ap, 5.5, _ROPE_HIGHLIGHT_RGB)

    # 2) path_track route polylines + direction arrows + func_tracktrain +X bow arrows
    t_segs, t_nodes, t_bows = extract_tracktrain_render_data(
        point_entities=point_entities, brush_entities=brush_entities, brushes=brushes,
    )
    for seg in t_segs:
        rgb = _TRACK_ALT_RGB if seg.is_altpath else _TRACK_PRIMARY_RGB
        pa = np.array(seg.start_hu, dtype=np.float64)
        pb = np.array(seg.end_hu, dtype=np.float64)
        mid = tuple((0.5 * (pa + pb)).tolist())
        _append_ribbon_segment(solid_tris, seg.start_hu, seg.end_hu, 2.5, rgb)
        _append_arrow_3d(solid_tris, lines, seg.start_hu, mid, rgb, shaft_radius=2.2, head_len=26.0, head_width=13.0)
        larr = np.array([[*seg.start_hu, *rgb], [*seg.end_hu, *rgb]], dtype=np.float32)
        lines.append(larr)
    for node_p in t_nodes:
        _append_diamond_marker(solid_tris, node_p, 9.0, (1.0, 0.72, 0.18))
    for bow in t_bows:
        rgb = _TRAIN_BOW_FIXED_RGB if bow.is_fixed_orientation else _TRAIN_BOW_TURNING_RGB
        ox, oy, oz = bow.origin_hu
        fx, fy, fz = bow.forward_dir
        tip = (ox + fx * bow.length_hu, oy + fy * bow.length_hu, oz + fz * bow.length_hu)
        _append_arrow_3d(solid_tris, lines, bow.origin_hu, tip, rgb, shaft_radius=4.5, head_len=36.0, head_width=18.0)
        _append_diamond_marker(solid_tris, bow.origin_hu, 10.0, rgb)

    # 3) Surface-conforming 4-corner info_overlay quads (+ 4 grabbable corner handles when selected)
    for eid, cname, orig, kvs in point_entities:
        if cname.strip().lower() != "info_overlay":
            continue
        ov = parse_surface_overlay_from_kvs(eid, orig, kvs)
        if ov is None:
            continue
        corners = list(ov.world_corners_hu)
        drag_cidx = -1
        if active_corner_drag is not None and active_corner_drag[0] == eid:
            drag_cidx = int(active_corner_drag[1])
            if 0 <= drag_cidx < 4:
                corners[drag_cidx] = active_corner_drag[2]
        resolved_overlays.append(ov)

        nx, ny, nz = ov.basis_normal
        bias = 1.5
        lifted = [(c[0] + nx * bias, c[1] + ny * bias, c[2] + nz * bias) for c in corners]
        is_sel = eid in selected_entity_ids

        # Textured quad if resident on GPU (0 disk I/O), else crisp translucent fallback decal quad
        use_tex = bool(callable(has_gpu_texture_fn) and has_gpu_texture_fn(ov.material))
        if use_tex:
            uv_corners = (
                (ov.start_u, ov.start_v),
                (ov.start_u, ov.end_v),
                (ov.end_u, ov.end_v),
                (ov.end_u, ov.start_v),
            )
            arr9 = np.empty((6, 9), dtype=np.float32)
            for ti, idx in enumerate((0, 1, 2, 0, 2, 3)):
                arr9[ti, 0:3] = lifted[idx]
                arr9[ti, 3:6] = (nx, ny, nz)
                arr9[ti, 6:8] = uv_corners[idx]
                arr9[ti, 8] = 0.0
            tex_chunks.setdefault(ov.material.lower(), []).append(arr9)
        else:
            q_rgb = (0.98, 0.64, 0.24) if is_sel else _OVERLAY_FALLBACK_RGB
            arr9 = np.empty((6, 9), dtype=np.float32)
            for ti, idx in enumerate((0, 1, 2, 0, 2, 3)):
                arr9[ti, 0:3] = lifted[idx]
                arr9[ti, 3:6] = (nx, ny, nz)
                arr9[ti, 6:9] = q_rgb
            ov_fallback.append(arr9)

        # Crisp quad border + inner diagonals when selected
        e_rgb = _OVERLAY_SEL_EDGE_RGB if is_sel else _OVERLAY_EDGE_RGB
        segs = [(0, 1), (1, 2), (2, 3), (3, 0)]
        if is_sel or not use_tex:
            segs.extend([(0, 2), (1, 3)])
        earr = np.empty((len(segs) * 2, 6), dtype=np.float32)
        for si, (a_i, b_i) in enumerate(segs):
            earr[si * 2, 0:3] = lifted[a_i]
            earr[si * 2 + 1, 0:3] = lifted[b_i]
        earr[:, 3:6] = e_rgb
        lines.append(earr)

        # 4 grabbable 3D corner handles when selected
        if is_sel:
            for ci, cpt in enumerate(lifted):
                h_rgb = _HANDLE_ACTIVE_RGB if ci == drag_cidx else _HANDLE_RGB
                _append_diamond_marker(solid_tris, cpt, 7.5, h_rgb)

    solid_arr = np.ascontiguousarray(np.vstack(solid_tris), dtype=np.float32) if solid_tris else np.zeros((0, 9), dtype=np.float32)
    ov_fb_arr = np.ascontiguousarray(np.vstack(ov_fallback), dtype=np.float32) if ov_fallback else np.zeros((0, 9), dtype=np.float32)
    line_arr = np.ascontiguousarray(np.vstack(lines), dtype=np.float32) if lines else np.zeros((0, 6), dtype=np.float32)
    tex_out = tuple((mat, np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)) for mat, chunks in sorted(tex_chunks.items()))
    return SourceDetailsCpuBuffers(
        solid_tris_9f=solid_arr,
        overlay_fallback_9f=ov_fb_arr,
        lines_6f=line_arr,
        textured_overlays=tex_out,
        overlays=tuple(resolved_overlays),
    )


class SourceDetailsRenderer3D:
    """OpenGL 3.3 Core overlay renderer & 4-corner drag helper for Etappe 4c Source Details."""

    def __init__(self) -> None:
        self._solid_vbo: QOpenGLBuffer | None = None
        self._solid_count: int = 0
        self._ov_fb_vbo: QOpenGLBuffer | None = None
        self._ov_fb_count: int = 0
        self._line_vbo: QOpenGLBuffer | None = None
        self._line_count: int = 0
        self._tex_batches: list[GLVmfMaterialBatch] = []
        self._cache_key: tuple[Any, ...] | None = None
        self._fast_guard: tuple[Any, ...] | None = None
        self._cached_overlays: tuple[ResolvedSurfaceOverlay, ...] = ()
        self._active_corner_drag: tuple[str, int, tuple[float, float, float]] | None = None
        self._drag_overlay: ResolvedSurfaceOverlay | None = None

    @property
    def is_dragging_corner(self) -> bool:
        return self._active_corner_drag is not None

    def invalidate(self) -> None:
        self._cache_key = None
        self._fast_guard = None

    def _clear_tex_batches(self) -> None:
        for batch in self._tex_batches:
            if batch.vao is not None:
                batch.vao.destroy()
            if batch.vbo is not None:
                batch.vbo.destroy()
        self._tex_batches.clear()

    def destroy_gl(self) -> None:
        """Release all owned OpenGL VBOs/VAOs cleanly (0 orphaned GL resources)."""
        self._clear_tex_batches()
        for attr in ("_solid_vbo", "_ov_fb_vbo", "_line_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)
        self._solid_count = 0
        self._ov_fb_count = 0
        self._line_count = 0
        self._cache_key = None

    # ------------------------------------------------------------------ Interactive 4-Corner Drag

    def pick_selected_overlay_corner(
        self,
        ray_origin: Sequence[float],
        ray_dir: Sequence[float],
        selected_ids: frozenset[str],
        *,
        pick_radius_hu: float = 18.0,
    ) -> tuple[str, int, ResolvedSurfaceOverlay] | None:
        """Hit-test the 4 corner handles of any selected ``info_overlay`` against a 3D world ray."""
        if not selected_ids or not self._cached_overlays:
            return None
        ro = np.asarray(ray_origin, dtype=np.float64).reshape(3)
        rd = np.asarray(ray_dir, dtype=np.float64).reshape(3)
        rd_len = float(np.linalg.norm(rd))
        if rd_len < 1e-9:
            return None
        rd = rd / rd_len
        best: tuple[float, str, int, ResolvedSurfaceOverlay] | None = None
        r2 = float(pick_radius_hu) ** 2
        for ov in self._cached_overlays:
            if ov.entity_id not in selected_ids:
                continue
            for ci, cpt in enumerate(ov.world_corners_hu):
                p = np.array(cpt, dtype=np.float64)
                t = float(np.dot(p - ro, rd))
                if t <= 0.0:
                    continue
                closest = ro + rd * t
                d2 = float(np.sum((p - closest) ** 2))
                if d2 <= r2 and (best is None or t < best[0]):
                    best = (t, ov.entity_id, ci, ov)
        return (best[1], best[2], best[3]) if best is not None else None

    def begin_corner_drag(self, entity_id: str, corner_index: int, overlay: ResolvedSurfaceOverlay) -> None:
        self._drag_overlay = overlay
        self._active_corner_drag = (entity_id, int(corner_index), overlay.world_corners_hu[int(corner_index)])
        self.invalidate()

    def update_corner_drag(self, ray_origin: Sequence[float], ray_dir: Sequence[float]) -> tuple[float, float, float] | None:
        """Intersect *ray* with the overlay's tangent plane and update live preview corner position."""
        if self._active_corner_drag is None or self._drag_overlay is None:
            return None
        ov = self._drag_overlay
        ro = np.asarray(ray_origin, dtype=np.float64).reshape(3)
        rd = np.asarray(ray_dir, dtype=np.float64).reshape(3)
        n = np.array(ov.basis_normal, dtype=np.float64)
        denom = float(np.dot(rd, n))
        if abs(denom) < 1e-6:
            return None
        bo = np.array(ov.basis_origin, dtype=np.float64)
        t = float(np.dot(bo - ro, n)) / denom
        if t <= 0.0:
            return None
        hit = ro + rd * t
        pt = (round(float(hit[0]), 3), round(float(hit[1]), 3), round(float(hit[2]), 3))
        self._active_corner_drag = (self._active_corner_drag[0], self._active_corner_drag[1], pt)
        self.invalidate()
        return pt

    def cancel_corner_drag(self) -> None:
        self._active_corner_drag = None
        self._drag_overlay = None
        self.invalidate()

    def finish_corner_drag(self) -> tuple[str, int, tuple[float, float, float]] | None:
        drag = self._active_corner_drag
        self._active_corner_drag = None
        self._drag_overlay = None
        self.invalidate()
        return drag

    def _selected_ids_for_canvas(self, canvas: Any) -> frozenset[str]:
        sel_ids = frozenset(str(x) for x in (getattr(canvas, "_selected_scene_object_ids", ()) or ()))
        if getattr(canvas, "_selected_scene_object_id", None):
            sel_ids = sel_ids | {str(canvas._selected_scene_object_id)}
        return sel_ids

    def hover_overlay_corner_3d(self, canvas: Any, pos: Any) -> bool:
        """Return True when *pos* hovers a corner handle of a selected ``info_overlay``."""
        sel_ids = self._selected_ids_for_canvas(canvas)
        if not sel_ids or not self._cached_overlays:
            return False
        from .vmf_picking_3d import ray_world_from_canvas

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True, require_sized=True)
        if ray is None:
            return False
        return self.pick_selected_overlay_corner(ray[0], ray[1], sel_ids) is not None

    def try_begin_corner_drag_3d(self, canvas: Any, pos: Any) -> bool:
        """Start an interactive 4-corner drag if *pos* hits a selected ``info_overlay`` corner handle."""
        sel_ids = self._selected_ids_for_canvas(canvas)
        if not sel_ids or not self._cached_overlays:
            return False
        from .vmf_picking_3d import ray_world_from_canvas

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True, require_sized=True)
        if ray is None:
            return False
        hit = self.pick_selected_overlay_corner(ray[0], ray[1], sel_ids)
        if hit is None:
            return False
        self.begin_corner_drag(hit[0], hit[1], hit[2])
        canvas.update()
        return True

    def handle_corner_drag_move_3d(self, canvas: Any, pos: Any) -> bool:
        """Advance an active ``info_overlay`` corner drag along its tangent plane."""
        if not self.is_dragging_corner:
            return False
        from .vmf_picking_3d import ray_world_from_canvas

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True, require_sized=True)
        if ray is not None:
            self.update_corner_drag(ray[0], ray[1])
            canvas.update()
        return True

    def handle_corner_drag_release_3d(self, canvas: Any) -> bool:
        """Commit an active ``info_overlay`` corner drag in 1 atomic Undo step."""
        if not self.is_dragging_corner:
            return False
        drag = self.finish_corner_drag()
        if drag is not None:
            win = canvas.window() if hasattr(canvas, "window") else None
            if win is not None and hasattr(win, "session") and hasattr(win, "project_controller"):
                commit_overlay_corner_drag_for_window(win, drag[0], drag[1], drag[2])
        canvas.update()
        return True

    def cancel_corner_drag_3d(self, canvas: Any) -> bool:
        """Cancel an active ``info_overlay`` corner drag without mutating the scene."""
        if not self.is_dragging_corner:
            return False
        self.cancel_corner_drag()
        canvas.update()
        return True

    # ------------------------------------------------------------------ Scene Sync & OpenGL 3.3 Draw

    @staticmethod
    def _quick_guard(canvas: Any) -> tuple[Any, ...]:
        be = getattr(canvas, "_scene_backend", None)
        if be is not None and not be.capabilities.supports_procedural_generation:
            sel_ids = frozenset(str(x) for x in (getattr(canvas, "_selected_scene_object_ids", ()) or ()))
            if getattr(canvas, "_selected_scene_object_id", None):
                sel_ids = sel_ids | {str(canvas._selected_scene_object_id)}
            return ("vmf", id(be.overlay), sel_ids)
        vp = canvas.parent()
        ctrl = getattr(vp, "controller", None) if vp is not None else None
        if ctrl is None:
            return ("empty",)
        return ("proc", id(ctrl.draft_state))

    @staticmethod
    def _collect_scene_inputs(
        canvas: Any,
    ) -> tuple[
        tuple[Any, ...],
        list[tuple[str, str, tuple[float, float, float], Mapping[str, str]]],
        tuple[BrushEntityRecord, ...],
        tuple[ConvexBrush, ...],
        frozenset[str],
    ]:
        be = getattr(canvas, "_scene_backend", None)
        if be is not None and not be.capabilities.supports_procedural_generation:
            doc = be.overlay
            sel_ids = frozenset(str(x) for x in (getattr(canvas, "_selected_scene_object_ids", ()) or ()))
            if getattr(canvas, "_selected_scene_object_id", None):
                sel_ids = sel_ids | {str(canvas._selected_scene_object_id)}
            pts: list[tuple[str, str, tuple[float, float, float], Mapping[str, str]]] = []
            for obj in be.objects.active_objects():
                cl = str(obj.classname or "").strip().lower()
                if cl in ("move_rope", "keyframe_rope", "path_track", "info_overlay"):
                    pts.append((str(obj.object_id), cl, obj.origin, _kv_ci(obj.kv)))
            pts_sig = tuple((p[0], p[1], p[2], tuple(sorted(p[3].items()))) for p in pts)
            key = ("vmf", pts_sig, doc.brush_entities, doc.convex_brushes, sel_ids)
            return key, pts, doc.brush_entities, doc.convex_brushes, sel_ids

        vp = canvas.parent()
        ctrl = getattr(vp, "controller", None) if vp is not None else None
        if ctrl is None:
            return ("empty",), [], (), (), frozenset()
        st = ctrl.draft_state
        added = getattr(st, "added_entities", ())
        pts = [
            (e.entity_id, e.classname.strip().lower(), e.origin, _kv_ci(e.keyvalues))
            for e in added
            if e.classname.strip().lower() in ("move_rope", "keyframe_rope", "path_track", "info_overlay")
        ]
        sel_ids = frozenset()
        key = ("proc", added, st.brush_entities, st.convex_brushes, sel_ids)
        return key, pts, st.brush_entities, st.convex_brushes, sel_ids

    @staticmethod
    def _upload_vbo(vbo: QOpenGLBuffer | None, arr: np.ndarray) -> tuple[QOpenGLBuffer | None, int]:
        cnt = int(arr.shape[0])
        if cnt <= 0:
            return vbo, 0
        if vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                return None, 0
        vbo.bind()
        upload_buffer_zero_copy(vbo, arr, reallocate=True)
        vbo.release()
        return vbo, cnt

    def _sync_gpu(self, canvas: Any) -> None:
        guard = (*self._quick_guard(canvas), self._active_corner_drag)
        if guard == self._fast_guard and self._cache_key is not None:
            return
        base_key, pts, bents, brushes, sel_ids = self._collect_scene_inputs(canvas)
        full_key = (*base_key, self._active_corner_drag)
        self._fast_guard = guard
        if full_key == self._cache_key:
            return
        self._cache_key = full_key
        has_trains = any(be.classname.strip().lower() == "func_tracktrain" for be in bents)
        if not pts and not has_trains:
            self._solid_count = 0
            self._ov_fb_count = 0
            self._line_count = 0
            self._clear_tex_batches()
            self._cached_overlays = ()
            return

        bufs = build_source_details_cpu_buffers(
            point_entities=pts,
            brush_entities=bents,
            brushes=brushes,
            selected_entity_ids=sel_ids,
            active_corner_drag=self._active_corner_drag,
            has_gpu_texture_fn=lambda m: _lookup_existing_gpu_texture(canvas, m)[0] is not None,
        )
        self._cached_overlays = bufs.overlays
        self._solid_vbo, self._solid_count = self._upload_vbo(self._solid_vbo, bufs.solid_tris_9f)
        self._ov_fb_vbo, self._ov_fb_count = self._upload_vbo(self._ov_fb_vbo, bufs.overlay_fallback_9f)
        self._line_vbo, self._line_count = self._upload_vbo(self._line_vbo, bufs.lines_6f)

        self._clear_tex_batches()
        for mat, arr9 in bufs.textured_overlays:
            tex, _inv = _lookup_existing_gpu_texture(canvas, mat)
            if tex is None or arr9.shape[0] <= 0:
                continue
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                continue
            vbo.bind()
            upload_buffer_zero_copy(vbo, arr9, reallocate=True)
            vbo.release()
            self._tex_batches.append(
                GLVmfMaterialBatch(
                    material_name=mat,
                    vbo=vbo,
                    vertex_count=int(arr9.shape[0]),
                    tex0=tex,
                    tex0_inv_size=(1.0, 1.0),
                    scale0=1.0,
                )
            )

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, sun_vec: Any) -> None:
        """Draw ropes, path_track routes, +X bow arrows & 4-corner info_overlays on OpenGL 3.3 Core."""
        self._sync_gpu(canvas)
        if (
            self._solid_count <= 0
            and self._ov_fb_count <= 0
            and self._line_count <= 0
            and not self._tex_batches
        ):
            return

        # 1) Textured info_overlay quads (when VTF already resident on GPU)
        vprog = getattr(canvas, "_vmf_mat_prog", None)
        if vprog is not None and self._tex_batches:
            from .viewport_3d_vmf_mesh import upload_cutaway_uniforms_3d

            pcache = getattr(canvas, "_prog_cache", None)
            locs = pcache.for_program(vprog) if pcache is not None else GLProgramCache().for_program(vprog)
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDisable(GL_CULL_FACE)
            gl.glEnable(GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(-1.0, -1.0)
            gl.glDepthMask(False)
            vprog.bind()
            try:
                locs.set_mat4("uMVP", q_mvp)
                locs.set_float(gl, "uZScale", float(canvas.z_scale))
                locs.set_vec3_obj(gl, "uSunDir", sun_vec)
                locs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
                locs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
                locs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
                locs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
                locs.set_int(gl, "uUseFog", 0)
                locs.set_int(gl, "uShowWireframe", 0)
                locs.set_int(gl, "uFastTriplanar", 0)
                locs.set_int(gl, "uShadowsEnabled", 0)
                upload_cutaway_uniforms_3d(gl, vprog, canvas, locs=locs)
                loc_t0 = locs.uniform("uTex0")
                loc_h0 = locs.uniform("uHasTex0")
                loc_h1 = locs.uniform("uHasTex1")
                loc_inv0 = locs.uniform("uTex0InvSize")
                loc_s0 = locs.uniform("uScale0")
                loc_seam = locs.uniform("uSeamlessScale")
                loc_tint = locs.uniform("uTintRgb")
                for batch in self._tex_batches:
                    if batch.vertex_count <= 0 or batch.tex0 is None:
                        continue
                    batch.tex0.bind(0)
                    gl.glUniform1i(loc_t0, 0)
                    gl.glUniform1i(loc_h0, 1)
                    gl.glUniform1i(loc_h1, 0)
                    gl.glUniform2f(loc_inv0, 1.0, 1.0)
                    gl.glUniform1f(loc_s0, 1.0)
                    gl.glUniform1f(loc_seam, 0.0)
                    gl.glUniform3f(loc_tint, 1.0, 1.0, 1.0)
                    bvao = bind_vmf_batch_vao(batch, locs, shadow_only=False)
                    if bvao is not None:
                        gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                        bvao.release()
            finally:
                vprog.release()
                gl.glDepthMask(True)
                gl.glDisable(GL_POLYGON_OFFSET_FILL)
                gl.glDisable(GL_BLEND)

        # 2) Color-shaded ropes, track arrows, +X bow arrows, fallback info_overlay quads & lines
        cprog = getattr(canvas, "_color_prog", None)
        if cprog is None:
            return
        from .viewport_3d_vmf_mesh import bind_mvp_z_and_cutaway_3d

        vao = getattr(canvas, "_vao", None)
        if vao is not None:
            vao.bind()
        cprog.bind()
        try:
            bind_mvp_z_and_cutaway_3d(gl, cprog, q_mvp, canvas)
            pcache = getattr(canvas, "_prog_cache", None)
            clocs = pcache.for_program(cprog) if pcache is not None else None
            if clocs is not None:
                clocs.set_vec3_obj(gl, "uSunDir", sun_vec)
                clocs.set_int(gl, "uUseFog", 0)
                clocs.set_int(gl, "uShadowsEnabled", 0)
                clocs.set_int(gl, "uReceiveShadows", 0)
            else:
                gl.glUniform3f(cprog.uniformLocation("uSunDir"), float(sun_vec.x()), float(sun_vec.y()), float(sun_vec.z()))
                gl.glUniform1i(cprog.uniformLocation("uUseFog"), 0)
                gl.glUniform1i(cprog.uniformLocation("uShadowsEnabled"), 0)
                gl.glUniform1i(cprog.uniformLocation("uReceiveShadows"), 0)
            if hasattr(canvas, "_accent_lights"):
                canvas._accent_lights.clear_uniforms(gl, cprog)
            loc_alpha = clocs.uniform("uLayerAlpha") if clocs is not None else cprog.uniformLocation("uLayerAlpha")
            a_pos = cprog.attributeLocation("aPos")
            a_nrm = cprog.attributeLocation("aNormal")
            a_col = cprog.attributeLocation("aColor")

            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDisable(GL_CULL_FACE)

            if self._solid_vbo is not None and self._solid_count > 0:
                gl.glDepthMask(True)
                gl.glUniform1f(loc_alpha, 0.96)
                self._solid_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.enableAttributeArray(a_nrm)
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
                cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._solid_count)
                self._solid_vbo.release()

            if self._ov_fb_vbo is not None and self._ov_fb_count > 0:
                gl.glEnable(GL_POLYGON_OFFSET_FILL)
                gl.glPolygonOffset(-1.0, -1.0)
                gl.glDepthMask(False)
                gl.glUniform1f(loc_alpha, 0.72)
                self._ov_fb_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.enableAttributeArray(a_nrm)
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
                cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._ov_fb_count)
                self._ov_fb_vbo.release()
                gl.glDepthMask(True)
                gl.glDisable(GL_POLYGON_OFFSET_FILL)

            if self._line_vbo is not None and self._line_count > 0:
                gl.glUniform1f(loc_alpha, 0.98)
                self._line_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.disableAttributeArray(a_nrm)
                cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDrawArrays(GL_LINES, 0, self._line_count)
                self._line_vbo.release()

            cprog.disableAttributeArray(a_pos)
            cprog.disableAttributeArray(a_nrm)
            cprog.disableAttributeArray(a_col)
        finally:
            gl.glDepthMask(True)
            gl.glDisable(GL_POLYGON_OFFSET_FILL)
            gl.glDisable(GL_BLEND)
            cprog.release()
            if vao is not None:
                vao.release()


def commit_overlay_corner_drag_for_window(
    window: Any,
    entity_id: str,
    corner_index: int,
    new_world_pt: tuple[float, float, float],
) -> bool:
    """Commit an interactive 3D ``info_overlay`` corner drag in 1 atomic Undo step."""
    from dataclasses import replace as _dc_replace

    if window.session.is_vmf_overlay_mode and window.scene_controller.vmf_backend is not None:
        be = window.scene_controller.vmf_backend
        doc = be.overlay
        added = next((e for e in doc.added_entities if e.entity_id == entity_id), None)
        if added is not None:
            new_kvs = update_overlay_corner_world_kvs(entity_id, added.origin, added.keyvalues, corner_index, new_world_pt)
            be.apply_overlay(doc.with_added_entity(_dc_replace(added, keyvalues=new_kvs)), record_history=True)
            window._vmf_presenter.sync_views(refresh_panel=True)
            return True
        obj = be.objects.get(entity_id)
        if obj is not None and obj.hammer_id is not None:
            new_kvs = update_overlay_corner_world_kvs(entity_id, obj.origin, obj.kv, corner_index, new_world_pt)
            patch = dict(new_kvs)
            patch["sides"] = ""
            be.apply_overlay(doc.with_entity_kv(obj.hammer_id, patch), record_history=True)
            window._vmf_presenter.sync_views(refresh_panel=True)
            return True
        return False

    ctrl = window.project_controller
    added_list = list(ctrl.state.added_entities)
    for idx, ent in enumerate(added_list):
        if ent.entity_id == entity_id:
            new_kvs = update_overlay_corner_world_kvs(entity_id, ent.origin, ent.keyvalues, corner_index, new_world_pt)
            added_list[idx] = _dc_replace(ent, keyvalues=new_kvs)
            from core.convex_brush_commands import ReplaceAddedEntities

            ctrl.execute(ReplaceAddedEntities(tuple(added_list)))
            return True
    return False


__all__ = [
    "SourceDetailsCpuBuffers",
    "SourceDetailsRenderer3D",
    "build_source_details_cpu_buffers",
    "commit_overlay_corner_drag_for_window",
]
