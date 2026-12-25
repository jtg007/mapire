"""Context-sensitive 3D Sub-Object Gizmo (Face Push/Pull, Edge Deform/Bevel, Vertex Hull) &
Alt+RMB UV Edge-Wrap for :class:`ConvexBrush` (Etappe 3B.2).

Design invariants:
- Works seamlessly in BOTH 3D Perspective and F6/F7/F8 Ortho-Snap views, and identically in
  Procedural and VMF Overlay workflows (0 mode clutter: hover any face, edge, or corner of the
  selected ConvexBrush to manipulate directly).
- All drags snap to the active Hammer Grid (1..512 HU; Alt = 1 HU fine + nearby brush plane snap),
  update ``preview_key`` and dynamic ``brush_bvh`` in real time, set ``is_dragging = True``
  (protecting live MCP with ``STUDIO_BUSY_ACTIVE_GESTURE``), commit as 1 atomic Undo step on
  release, and discard cleanly via ``cancel_preview()`` on ``Esc`` (0 history entries).
- ``Alt + Right-Click`` wraps material & Valve-220 UVs seamlessly around shared edges
  (``Shift + Alt + Right-Click`` = planar) without conflicting with normal RMB camera look.
- 0 % idle GPU load (draws strictly inside ``paintGL``), 0 main-thread disk I/O, zero
  ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.convex_brush import ConvexBrush, upsert_convex_brush
from core.convex_brush_commands import UpdateConvexBrush
from core.convex_brush_csg_safe import OpeningSpec, compute_opening_preview_quad
from core.convex_brush_edit import (
    BrushEditError,
    BrushTopology,
    bevel_brush_edge,
    deform_brush_edge_delta,
    deform_brush_vertices_convex,
    extract_brush_topology,
    push_pull_brush_face,
    wrap_brush_face_uv_on_brush,
)

from .brush_workplane_3d import snap_value_hu
from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_scene_3d import GL_BLEND, GL_FLOAT, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_TRIANGLES
from .tools import EditorTool
from .vmf_picking_3d import ray_world_from_canvas

GL_LINES = 0x0001

SubObjectKind = Literal["face", "edge", "vertex"]


@dataclass(frozen=True)
class SubObjectHit:
    """Resolved hover/active sub-object handle on a selected :class:`ConvexBrush`."""

    kind: SubObjectKind
    brush_id: str
    index: int  # face_index, edge_index, or vertex_index
    anchor_xyz: tuple[float, float, float]
    normal_xyz: tuple[float, float, float]
    extra_xyz: tuple[float, float, float] | None = None  # edge p1 when kind=='edge'


def _project_world_to_screen(
    canvas: Any,
    pt_world: Sequence[float],
) -> tuple[float, float, float] | None:
    """Project world ``(x, y, z_hu)`` to viewport pixel ``(sx, sy, ndc_z)`` using active camera."""
    w = max(1, int(canvas.width()))
    h = max(1, int(canvas.height()))
    zs = float(getattr(canvas, "z_scale", 1.0))
    view = canvas.camera.view_matrix()
    proj = canvas.camera.projection_matrix(w / float(h))
    mvp = proj @ view
    v = np.array([float(pt_world[0]), float(pt_world[1]), float(pt_world[2]) * zs, 1.0], dtype=np.float64)
    clip = mvp @ v
    cw = float(clip[3])
    if abs(cw) < 1e-6 or cw < 0.0:
        return None
    ndc_x = float(clip[0]) / cw
    ndc_y = float(clip[1]) / cw
    ndc_z = float(clip[2]) / cw
    if ndc_z < -1.05 or ndc_z > 1.05:
        return None
    sx = (ndc_x * 0.5 + 0.5) * float(w)
    sy = (0.5 - ndc_y * 0.5) * float(h)
    return (sx, sy, ndc_z)


def _point_to_segment_2d_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def _closest_param_on_axis_to_ray(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    axis_o: np.ndarray,
    axis_d: np.ndarray,
) -> float | None:
    """Solve closest parameter *s* on ``axis_o + s * axis_d`` to 3D ray ``ray_o + t * ray_d``."""
    w0 = axis_o - ray_o
    a = float(np.dot(axis_d, axis_d))
    b = float(np.dot(axis_d, ray_d))
    c = float(np.dot(ray_d, ray_d))
    d = float(np.dot(axis_d, w0))
    e = float(np.dot(ray_d, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-8:
        return None
    return (b * e - c * d) / denom


def _intersect_ray_plane(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    plane_o: np.ndarray,
    plane_n: np.ndarray,
) -> np.ndarray | None:
    denom = float(np.dot(ray_d, plane_n))
    if abs(denom) < 1e-7:
        return None
    t = float(np.dot(plane_o - ray_o, plane_n)) / denom
    if t < 0.0:
        return None
    return ray_o + ray_d * t


def _snap_scalar_with_brush_planes(
    value: float,
    axis_dir: np.ndarray,
    grid_hu: int,
    *,
    alt_fine: bool,
    other_brushes: Sequence[ConvexBrush],
) -> float:
    """Snap scalar coordinate to active Hammer Grid (or nearby brush planes within 8 HU when Alt held)."""
    snapped = snap_value_hu(value, grid_hu, alt_fine=alt_fine)
    if not alt_fine or not other_brushes:
        return snapped
    best_val = snapped
    best_err = 8.0
    for br in other_brushes:
        for f in br.faces:
            fn = np.array(f.normal, dtype=np.float64)
            dot = float(np.dot(fn, axis_dir))
            if abs(dot) > 0.999:
                cand = float(f.dist) if dot > 0.0 else -float(f.dist)
                err = abs(cand - value)
                if err < best_err:
                    best_err = err
                    best_val = cand
    return best_val


def _camera_forward_world(canvas: Any) -> np.ndarray:
    zs = max(1e-4, float(getattr(canvas, "z_scale", 1.0)))
    eye = canvas.camera.eye()
    tgt = canvas.camera.target
    fwd = np.array([tgt[0] - eye[0], tgt[1] - eye[1], (tgt[2] - eye[2]) / zs], dtype=np.float64)
    n = float(np.linalg.norm(fwd))
    return fwd / n if n > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


class BrushSubObjectGizmo3D:
    """Context-sensitive 3D sub-object manipulator (Face Push/Pull, Edge Deform/Bevel, Vertex Hull)."""

    def __init__(self) -> None:
        self.texture_lock: bool = True
        self.hover: SubObjectHit | None = None
        self.active: SubObjectHit | None = None
        self.active_bevel_mode: bool = False
        self.orig_brush: ConvexBrush | None = None
        self.preview_brush: ConvexBrush | None = None
        self.last_reference_face: tuple[str, int] | None = None
        self.last_status_text: str = ""
        self._drag_start_param: float = 0.0
        self._drag_start_pt: np.ndarray | None = None
        self._drag_plane_n: np.ndarray | None = None
        self._drag_delta_hu: float = 0.0
        self._drag_delta_vec: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._tri_vbo: QOpenGLBuffer | None = None
        self._line_vbo: QOpenGLBuffer | None = None
        # Optional live Opening Preview frame (set by Opening dialog)
        self.opening_preview_brush_id: str | None = None
        self.opening_preview_spec: OpeningSpec | None = None

    @property
    def is_dragging(self) -> bool:
        return self.active is not None and self.orig_brush is not None

    def set_opening_preview(self, brush_id: str | None, spec: OpeningSpec | None) -> None:
        self.opening_preview_brush_id = brush_id
        self.opening_preview_spec = spec

    def clear_opening_preview(self) -> None:
        self.opening_preview_brush_id = None
        self.opening_preview_spec = None

    def destroy_gl(self) -> None:
        for attr in ("_tri_vbo", "_line_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)

    def _active_selected_brush(self, canvas: Any) -> ConvexBrush | None:
        from .viewport_3d_brush_ops import active_convex_brushes_for_canvas, selected_brush_ids_for_canvas

        sel_ids = selected_brush_ids_for_canvas(canvas)
        if len(sel_ids) != 1:
            return None
        bid = next(iter(sel_ids))
        brushes = active_convex_brushes_for_canvas(canvas)
        return next((b for b in brushes if b.brush_id == bid), None)

    def _can_interact_in_tool(self, canvas: Any) -> bool:
        if getattr(canvas, "_playtest_active", False) or getattr(canvas, "in_game_mode", False):
            return False
        tool = getattr(canvas, "_edit_tool", None)
        return tool in (EditorTool.SELECT, EditorTool.BRUSH_BLOCKOUT)

    def pick_subobject(self, canvas: Any, pos: QPointF) -> SubObjectHit | None:
        """Context-sensitive hover pick: Vertex (11 px) -> Edge (9 px) -> Face Normal Handle / Face."""
        if not self._can_interact_in_tool(canvas):
            return None
        brush = self._active_selected_brush(canvas)
        if brush is None:
            return None
        topo: BrushTopology = extract_brush_topology(brush)
        px, py = float(pos.x()), float(pos.y())

        # 1) Vertex handles (highest precision priority)
        best_v: tuple[float, int, tuple[float, float, float]] | None = None
        for vi in range(int(topo.vertices.shape[0])):
            pt = topo.vertices[vi]
            scr = _project_world_to_screen(canvas, pt)
            if scr is None:
                continue
            d = math.hypot(px - scr[0], py - scr[1])
            if d <= 11.0 and (best_v is None or d < best_v[0]):
                best_v = (d, vi, (float(pt[0]), float(pt[1]), float(pt[2])))
        if best_v is not None:
            _d, vi, anchor = best_v
            # Average outward normal of adjacent faces at vertex
            n_sum = np.zeros(3, dtype=np.float64)
            for fi, loop in enumerate(topo.face_vertex_indices):
                if vi in loop:
                    n_sum += np.array(brush.faces[fi].normal, dtype=np.float64)
            n_len = float(np.linalg.norm(n_sum))
            n_tup = (float(n_sum[0] / n_len), float(n_sum[1] / n_len), float(n_sum[2] / n_len)) if n_len > 1e-6 else (0.0, 0.0, 1.0)
            return SubObjectHit("vertex", brush.brush_id, vi, anchor, n_tup)

        # 2) Edge handles
        best_e: tuple[float, int] | None = None
        for edge in topo.edges:
            s0 = _project_world_to_screen(canvas, edge.p0)
            s1 = _project_world_to_screen(canvas, edge.p1)
            if s0 is None or s1 is None:
                continue
            d = _point_to_segment_2d_dist(px, py, s0[0], s0[1], s1[0], s1[1])
            if d <= 9.0 and (best_e is None or d < best_e[0]):
                best_e = (d, edge.edge_index)
        if best_e is not None:
            edge = topo.edges[best_e[1]]
            na = np.array(brush.faces[edge.face_a].normal, dtype=np.float64)
            nb = np.array(brush.faces[edge.face_b].normal, dtype=np.float64)
            bis = na + nb
            bl = float(np.linalg.norm(bis))
            bn = (float(bis[0] / bl), float(bis[1] / bl), float(bis[2] / bl)) if bl > 1e-6 else (0.0, 0.0, 1.0)
            return SubObjectHit("edge", brush.brush_id, edge.edge_index, edge.p0, bn, extra_xyz=edge.p1)

        # 3) Face Push/Pull normal handle tip (14 px) or direct face raycast on the selected brush
        geom = brush.geometry()
        best_handle: tuple[float, int] | None = None
        handle_len = max(24.0, min(96.0, float(min(brush.size_hu)) * 0.35))
        for rec in geom.faces:
            c = rec.vertices.mean(axis=0)
            tip = c + np.array(rec.normal, dtype=np.float64) * handle_len
            sc = _project_world_to_screen(canvas, c)
            st = _project_world_to_screen(canvas, tip)
            if sc is None or st is None:
                continue
            d = min(math.hypot(px - st[0], py - st[1]), _point_to_segment_2d_dist(px, py, sc[0], sc[1], st[0], st[1]))
            if d <= 14.0 and (best_handle is None or d < best_handle[0]):
                best_handle = (d, rec.face_index)
        if best_handle is not None:
            fi = best_handle[1]
            c = geom.faces[fi].vertices.mean(axis=0)
            return SubObjectHit("face", brush.brush_id, fi, (float(c[0]), float(c[1]), float(c[2])), brush.faces[fi].normal)

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
        if ray is not None:
            ro, rd = ray
            hit = brush.raycast_face(ro, rd)
            if hit is not None:
                t, fi, nrm = hit
                hx = ro[0] + rd[0] * t
                hy = ro[1] + rd[1] * t
                hz = ro[2] + rd[2] * t
                return SubObjectHit("face", brush.brush_id, fi, (hx, hy, hz), nrm)
        return None

    def update_hover(self, canvas: Any, pos: QPointF) -> bool:
        prev = self.hover
        self.hover = self.pick_subobject(canvas, pos)
        if self.hover != prev:
            if self.hover is not None:
                canvas.setCursor(Qt.CursorShape.SizeAllCursor)
            canvas.update()
        return self.hover is not None

    def try_begin_drag(self, canvas: Any, pos: QPointF, mods: Any) -> bool:
        """Start Face Push/Pull, Edge Deform/Bevel, or Vertex Hull drag if hovering a handle."""
        hit = self.pick_subobject(canvas, pos)
        if hit is None:
            return False
        brush = self._active_selected_brush(canvas)
        if brush is None or brush.brush_id != hit.brush_id:
            return False

        # In SELECT tool, clicking the interior of a face without hitting the normal handle only starts
        # face push/pull if we're hovering the face handle OR holding no conflicting drag — wait:
        # allow direct drag on face/edge/vertex of the ALREADY-selected brush (TrenchBroom style!),
        # and record last_reference_face for Alt+RMB UV Edge-Wrap!
        if hit.kind == "face":
            self.last_reference_face = (brush.brush_id, hit.index)

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
        if ray is None:
            return False
        ro = np.asarray(ray[0], dtype=np.float64)
        rd = np.asarray(ray[1], dtype=np.float64)

        self.active = hit
        self.hover = hit
        self.orig_brush = brush
        self.preview_brush = brush
        self.active_bevel_mode = hit.kind == "edge" and bool(mods & Qt.KeyboardModifier.ShiftModifier)
        self._drag_delta_hu = 0.0
        self._drag_delta_vec = (0.0, 0.0, 0.0)
        self.last_status_text = ""

        anchor = np.array(hit.anchor_xyz, dtype=np.float64)
        if hit.kind == "edge" and hit.extra_xyz is not None:
            anchor = 0.5 * (anchor + np.array(hit.extra_xyz, dtype=np.float64))

        if hit.kind == "face" or self.active_bevel_mode:
            axis_d = np.array(hit.normal_xyz, dtype=np.float64)
            s0 = _closest_param_on_axis_to_ray(ro, rd, anchor, axis_d)
            self._drag_start_param = 0.0 if s0 is None else float(s0)
            self._drag_start_pt = anchor
            self._drag_plane_n = None
        else:
            # Drag on camera-facing plane through anchor (exact 2D plane in Ortho views!)
            plane_n = _camera_forward_world(canvas)
            ip = _intersect_ray_plane(ro, rd, anchor, plane_n)
            self._drag_plane_n = plane_n
            self._drag_start_pt = anchor if ip is None else ip

        canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
        canvas.update()
        return True

    def update_drag(self, canvas: Any, pos: QPointF, mods: Any) -> bool:
        """Update live preview geometry, ``preview_key``, and dynamic ``brush_bvh`` during drag."""
        if not self.is_dragging or self.active is None or self.orig_brush is None:
            return False
        ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
        if ray is None:
            return True
        ro = np.asarray(ray[0], dtype=np.float64)
        rd = np.asarray(ray[1], dtype=np.float64)

        alt_fine = bool(mods & Qt.KeyboardModifier.AltModifier)
        blockout = getattr(canvas, "_brush_blockout", None)
        grid_hu = int(blockout.grid_hu) if blockout is not None else 16

        from .viewport_3d_brush_ops import active_convex_brushes_for_canvas

        others = [b for b in active_convex_brushes_for_canvas(canvas) if b.brush_id != self.orig_brush.brush_id]
        hit = self.active
        cand: ConvexBrush | None = None

        if hit.kind == "face":
            axis_d = np.array(hit.normal_xyz, dtype=np.float64)
            anchor = self._drag_start_pt if self._drag_start_pt is not None else np.array(hit.anchor_xyz, dtype=np.float64)
            s = _closest_param_on_axis_to_ray(ro, rd, anchor, axis_d)
            if s is None:
                return True
            raw_delta = float(s) - self._drag_start_param
            orig_dist = float(self.orig_brush.faces[hit.index].dist)
            target_dist = _snap_scalar_with_brush_planes(
                orig_dist + raw_delta, axis_d, grid_hu, alt_fine=alt_fine, other_brushes=others
            )
            snapped_delta = target_dist - orig_dist
            cand = push_pull_brush_face(
                self.orig_brush,
                hit.index,
                snapped_delta,
                texture_lock=self.texture_lock,
                clamp=True,
            )
            actual_delta = float(cand.faces[hit.index].dist) - orig_dist
            self._drag_delta_hu = actual_delta
            self.last_status_text = (
                f"Push/Pull Face #{hit.index}: {actual_delta:+.0f} HU · "
                f"TexLock {'ON' if self.texture_lock else 'OFF'} · Grid {1 if alt_fine else grid_hu} HU"
            )
        elif hit.kind == "edge" and self.active_bevel_mode:
            axis_d = np.array(hit.normal_xyz, dtype=np.float64)
            anchor = self._drag_start_pt if self._drag_start_pt is not None else np.array(hit.anchor_xyz, dtype=np.float64)
            s = _closest_param_on_axis_to_ray(ro, rd, anchor, axis_d)
            if s is None:
                return True
            inset = snap_value_hu(max(0.0, -(float(s) - self._drag_start_param)), grid_hu, alt_fine=alt_fine)
            self._drag_delta_hu = inset
            if inset >= 1.0:
                try:
                    cand = bevel_brush_edge(
                        self.orig_brush,
                        hit.index,
                        inset,
                        texture_lock=self.texture_lock,
                        clamp=True,
                    )
                    self.last_status_text = f"Bevel Edge #{hit.index}: {inset:.0f} HU (45°) · {len(cand.faces)} faces"
                except BrushEditError:
                    cand = self.orig_brush
            else:
                cand = self.orig_brush
                self.last_status_text = f"Bevel Edge #{hit.index}: drag inward (>= 1 HU)"
        else:
            plane_n = self._drag_plane_n if self._drag_plane_n is not None else _camera_forward_world(canvas)
            start_pt = self._drag_start_pt if self._drag_start_pt is not None else np.array(hit.anchor_xyz, dtype=np.float64)
            ip = _intersect_ray_plane(ro, rd, start_pt, plane_n)
            if ip is None:
                return True
            raw_vec = ip - start_pt
            dx = snap_value_hu(float(raw_vec[0]), grid_hu, alt_fine=alt_fine)
            dy = snap_value_hu(float(raw_vec[1]), grid_hu, alt_fine=alt_fine)
            dz = snap_value_hu(float(raw_vec[2]), grid_hu, alt_fine=alt_fine)
            self._drag_delta_vec = (dx, dy, dz)
            if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(dz) < 1e-4:
                cand = self.orig_brush
            else:
                try:
                    if hit.kind == "edge":
                        cand = deform_brush_edge_delta(
                            self.orig_brush,
                            hit.index,
                            (dx, dy, dz),
                            texture_lock=self.texture_lock,
                        )
                        self.last_status_text = (
                            f"Edge Deform ({dx:+.0f}, {dy:+.0f}, {dz:+.0f} HU) -> {len(cand.faces)} flat faces"
                        )
                    else:
                        new_pt = (
                            hit.anchor_xyz[0] + dx,
                            hit.anchor_xyz[1] + dy,
                            hit.anchor_xyz[2] + dz,
                        )
                        cand = deform_brush_vertices_convex(
                            self.orig_brush,
                            {hit.index: new_pt},
                            texture_lock=self.texture_lock,
                        )
                        self.last_status_text = (
                            f"Vertex Convex Hull ({dx:+.0f}, {dy:+.0f}, {dz:+.0f} HU) -> {len(cand.faces)} faces"
                        )
                except BrushEditError:
                    cand = self.preview_brush or self.orig_brush

        if cand is not None and cand != self.preview_brush:
            self.preview_brush = cand
            self._push_live_preview(canvas, cand)
        canvas.update()
        return True

    @staticmethod
    def _refresh_clearance_if_enabled(canvas: Any, preview_brush: ConvexBrush | None = None) -> None:
        gauge = getattr(canvas, "_clearance_gauge_3d", None)
        if gauge is not None and gauge.enabled:
            gauge.refresh_live_for_canvas(canvas, preview_brush_override=preview_brush)

    def _push_live_preview(self, canvas: Any, brush: ConvexBrush) -> None:
        from .viewport_3d_brush_ops import is_vmf_canvas

        if is_vmf_canvas(canvas):
            be = canvas._scene_backend
            new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, brush))
            be.apply_overlay(new_doc, record_history=False, preview_key=f"brush_subobj:{brush.brush_id}")
        canvas._brush_renderer.invalidate()
        self._refresh_clearance_if_enabled(canvas, preview_brush=brush)

    def finish_drag(self, canvas: Any) -> bool:
        """Commit active sub-object drag as exactly 1 atomic Undo step (or no-op if unchanged)."""
        if not self.is_dragging or self.orig_brush is None:
            return False
        final_brush = self.preview_brush
        orig = self.orig_brush
        status = self.last_status_text
        self._reset_drag_state()
        canvas.setCursor(Qt.CursorShape.ArrowCursor)

        if final_brush is None or final_brush == orig:
            self._cancel_vmf_preview_if_needed(canvas)
            canvas._brush_renderer.invalidate()
            canvas.update()
            return True

        from .viewport_3d_brush_ops import is_vmf_canvas

        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
        if is_vmf_canvas(canvas):
            be = canvas._scene_backend
            new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, final_brush))
            be.apply_overlay(new_doc, record_history=True, preview_key=f"brush_subobj:{final_brush.brush_id}")
            canvas._brush_renderer.invalidate()
            self._refresh_clearance_if_enabled(canvas)
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status(f"{status or f'Edited {final_brush.brush_id}'}. Ctrl+Z undoes.")
            canvas.update()
            return True

        if parent is not None and hasattr(parent, "controller"):
            ok = bool(parent._try(lambda: parent.controller.execute(UpdateConvexBrush(final_brush))))
            if ok:
                canvas._brush_renderer.invalidate()
                self._refresh_clearance_if_enabled(canvas)
                parent._emit_status(f"{status or f'Edited {final_brush.brush_id}'}. Ctrl+Z undoes.")
                canvas.update()
            return ok
        return True

    def cancel_drag(self, canvas: Any) -> bool:
        """Abort active sub-object drag via ``cancel_preview()`` with 0 history writes."""
        if not self.is_dragging:
            return False
        self._reset_drag_state()
        self._cancel_vmf_preview_if_needed(canvas)
        canvas.setCursor(Qt.CursorShape.ArrowCursor)
        canvas._brush_renderer.invalidate()
        self._refresh_clearance_if_enabled(canvas)
        canvas.update()
        return True

    def _cancel_vmf_preview_if_needed(self, canvas: Any) -> None:
        from .viewport_3d_brush_ops import is_vmf_canvas

        if is_vmf_canvas(canvas):
            be = canvas._scene_backend
            if hasattr(be, "cancel_overlay_preview"):
                be.cancel_overlay_preview()

    def _reset_drag_state(self) -> None:
        self.active = None
        self.orig_brush = None
        self.preview_brush = None
        self.active_bevel_mode = False
        self._drag_start_pt = None
        self._drag_plane_n = None
        self._drag_delta_hu = 0.0
        self._drag_delta_vec = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ Alt+RMB UV Edge-Wrap

    def handle_alt_rmb_wrap(self, canvas: Any, pos: QPointF, mods: Any) -> bool:
        """``Alt+RMB`` wraps reference face material & UVs around edge; ``Shift+Alt+RMB`` copies planar UVs."""
        if not bool(mods & Qt.KeyboardModifier.AltModifier):
            return False
        from .viewport_3d_brush_ops import (
            active_convex_brushes_for_canvas,
            is_vmf_canvas,
            pick_convex_brush_face_3d,
        )

        picked = pick_convex_brush_face_3d(canvas, pos)
        if picked is None:
            return False
        dst_brush, dst_face_idx, _t, _xyz, _nrm = picked
        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None

        brushes_by_id = {b.brush_id: b for b in active_convex_brushes_for_canvas(canvas)}
        ref = self.last_reference_face
        if ref is None or ref[0] not in brushes_by_id or ref == (dst_brush.brush_id, dst_face_idx):
            self.last_reference_face = (dst_brush.brush_id, dst_face_idx)
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status(
                    f"UV Reference set: {dst_brush.brush_id} face #{dst_face_idx} ({dst_brush.faces[dst_face_idx].material}) · Alt+RMB neighbor to wrap."
                )
            return True

        src_brush = brushes_by_id[ref[0]]
        src_face_idx = min(ref[1], len(src_brush.faces) - 1)
        mode = "planar" if bool(mods & Qt.KeyboardModifier.ShiftModifier) else "edge_wrap"
        updated = wrap_brush_face_uv_on_brush(src_brush, src_face_idx, dst_brush, dst_face_idx, mode=mode)
        self.last_reference_face = (updated.brush_id, dst_face_idx)

        if is_vmf_canvas(canvas):
            be = canvas._scene_backend
            new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, updated))
            be.apply_overlay(new_doc, record_history=True)
            canvas._brush_renderer.invalidate()
            canvas.update()
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status(
                    f"UV {mode} -> {updated.brush_id} face #{dst_face_idx} ({updated.faces[dst_face_idx].material}). Ctrl+Z undoes."
                )
            return True

        if parent is not None and hasattr(parent, "controller"):
            ok = bool(parent._try(lambda: parent.controller.execute(UpdateConvexBrush(updated))))
            if ok:
                canvas._brush_renderer.invalidate()
                canvas.update()
                parent._emit_status(
                    f"UV {mode} -> {updated.brush_id} face #{dst_face_idx} ({updated.faces[dst_face_idx].material}). Ctrl+Z undoes."
                )
            return ok
        return False

    # ------------------------------------------------------------------ GL 3.3 Core & 2D HUD Draw

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, sun_vec: QVector3D) -> None:
        """Render sub-object highlights (face quad + normal pull handle, edge glow, vertex handles, opening frame)."""
        cprog = getattr(canvas, "_color_prog", None)
        if cprog is None:
            return
        brush = self.preview_brush if self.is_dragging else self._active_selected_brush(canvas)
        has_opening = self.opening_preview_brush_id is not None and self.opening_preview_spec is not None
        if brush is None and not has_opening:
            return

        tri_chunks: list[np.ndarray] = []
        line_chunks: list[np.ndarray] = []

        if brush is not None and self._can_interact_in_tool(canvas):
            geom = brush.geometry()
            topo = extract_brush_topology(brush)
            focus = self.active or self.hover
            h_len = max(24.0, min(96.0, float(min(brush.size_hu)) * 0.35))

            # Draw subtle vertex crosshairs on selected brush corners
            v_sz = max(3.0, min(8.0, h_len * 0.14))
            for vi in range(int(topo.vertices.shape[0])):
                is_hot = focus is not None and focus.kind == "vertex" and focus.index == vi
                rgb = (1.0, 0.85, 0.18) if is_hot else (0.55, 0.88, 1.0)
                pt = topo.vertices[vi]
                s = v_sz * (1.7 if is_hot else 1.0)
                cross = np.array(
                    [
                        [pt[0] - s, pt[1], pt[2], *rgb], [pt[0] + s, pt[1], pt[2], *rgb],
                        [pt[0], pt[1] - s, pt[2], *rgb], [pt[0], pt[1] + s, pt[2], *rgb],
                        [pt[0], pt[1], pt[2] - s, *rgb], [pt[0], pt[1], pt[2] + s, *rgb],
                    ],
                    dtype=np.float32,
                )
                line_chunks.append(cross)

            if focus is not None and focus.brush_id == brush.brush_id:
                if focus.kind == "face" and 0 <= focus.index < len(geom.faces):
                    rec = geom.faces[focus.index]
                    verts = rec.vertices
                    nrm = np.array(rec.normal, dtype=np.float64)
                    lift = verts + nrm * 0.6
                    k = int(verts.shape[0])
                    rgb_f = (0.28, 0.92, 0.84) if self.is_dragging else (0.36, 0.80, 1.0)
                    tris = np.empty(((k - 2) * 3, 9), dtype=np.float32)
                    for ti in range(k - 2):
                        tris[ti * 3 + 0, 0:3] = lift[0]
                        tris[ti * 3 + 1, 0:3] = lift[ti + 1]
                        tris[ti * 3 + 2, 0:3] = lift[ti + 2]
                    tris[:, 3:6] = rec.normal
                    tris[:, 6:9] = rgb_f
                    tri_chunks.append(tris)
                    # Normal push/pull handle stem + cross tip
                    c = verts.mean(axis=0)
                    tip = c + nrm * h_len
                    stem = np.array([[*c, 1.0, 0.90, 0.25], [*tip, 1.0, 0.90, 0.25]], dtype=np.float32)
                    line_chunks.append(stem)
                elif focus.kind == "edge" and 0 <= focus.index < len(topo.edges):
                    edge = topo.edges[focus.index]
                    rgb_e = (1.0, 0.54, 0.16) if self.active_bevel_mode else (0.32, 0.96, 0.72)
                    seg = np.array([[*edge.p0, *rgb_e], [*edge.p1, *rgb_e]], dtype=np.float32)
                    line_chunks.append(seg)

        # Live Opening Preview rectangle on targeted wall face
        if has_opening and self.opening_preview_spec is not None:
            from .viewport_3d_brush_ops import active_convex_brushes_for_canvas

            op_br = next((b for b in active_convex_brushes_for_canvas(canvas) if b.brush_id == self.opening_preview_brush_id), None)
            if op_br is not None:
                quad, valid, _msg = compute_opening_preview_quad(op_br, self.opening_preview_spec)
                if quad.shape == (4, 3):
                    rgb_o = (0.24, 0.96, 0.56) if valid else (0.98, 0.26, 0.28)
                    frame_lines = np.array(
                        [
                            [*quad[0], *rgb_o], [*quad[1], *rgb_o],
                            [*quad[1], *rgb_o], [*quad[2], *rgb_o],
                            [*quad[2], *rgb_o], [*quad[3], *rgb_o],
                            [*quad[3], *rgb_o], [*quad[0], *rgb_o],
                            [*quad[0], *rgb_o], [*quad[2], *rgb_o],
                            [*quad[1], *rgb_o], [*quad[3], *rgb_o],
                        ],
                        dtype=np.float32,
                    )
                    line_chunks.append(frame_lines)

        if not tri_chunks and not line_chunks:
            return

        from .viewport_3d_vmf_mesh import bind_mvp_z_and_cutaway_3d

        vao = getattr(canvas, "_vao", None)
        if vao is not None:
            vao.bind()
        cprog.bind()
        try:
            bind_mvp_z_and_cutaway_3d(gl, cprog, q_mvp, canvas)
            gl.glUniform3f(cprog.uniformLocation("uSunDir"), float(sun_vec.x()), float(sun_vec.y()), float(sun_vec.z()))
            gl.glUniform1i(cprog.uniformLocation("uUseFog"), 0)
            gl.glUniform1i(cprog.uniformLocation("uShadowsEnabled"), 0)
            gl.glUniform1i(cprog.uniformLocation("uReceiveShadows"), 0)
            if hasattr(canvas, "_accent_lights"):
                canvas._accent_lights.clear_uniforms(gl, cprog)
            loc_alpha = cprog.uniformLocation("uLayerAlpha")
            a_pos = cprog.attributeLocation("aPos")
            a_nrm = cprog.attributeLocation("aNormal")
            a_col = cprog.attributeLocation("aColor")

            if tri_chunks:
                packed = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.float32)
                self._tri_vbo = self._upload(self._tri_vbo, packed)
                if self._tri_vbo is not None:
                    gl.glEnable(GL_BLEND)
                    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                    gl.glDepthMask(False)
                    gl.glUniform1f(loc_alpha, 0.34)
                    self._tri_vbo.bind()
                    cprog.enableAttributeArray(a_pos)
                    cprog.enableAttributeArray(a_nrm)
                    cprog.enableAttributeArray(a_col)
                    cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
                    cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
                    cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
                    gl.glDrawArrays(GL_TRIANGLES, 0, int(packed.shape[0]))
                    self._tri_vbo.release()
                    gl.glDepthMask(True)

            if line_chunks:
                packed_l = np.ascontiguousarray(np.vstack(line_chunks), dtype=np.float32)
                self._line_vbo = self._upload(self._line_vbo, packed_l)
                if self._line_vbo is not None:
                    gl.glEnable(GL_BLEND)
                    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                    gl.glUniform1f(loc_alpha, 0.96)
                    self._line_vbo.bind()
                    cprog.enableAttributeArray(a_pos)
                    cprog.disableAttributeArray(a_nrm)
                    cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
                    cprog.enableAttributeArray(a_col)
                    cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                    cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                    gl.glDrawArrays(GL_LINES, 0, int(packed_l.shape[0]))
                    self._line_vbo.release()

            cprog.disableAttributeArray(a_pos)
            cprog.disableAttributeArray(a_nrm)
            cprog.disableAttributeArray(a_col)
        finally:
            cprog.release()
            if vao is not None:
                vao.release()

    @staticmethod
    def _upload(vbo: QOpenGLBuffer | None, arr: np.ndarray) -> QOpenGLBuffer | None:
        if arr.shape[0] <= 0:
            return vbo
        if vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                return None
        vbo.bind()
        upload_buffer_zero_copy(vbo, arr, reallocate=True)
        vbo.release()
        return vbo

    def hud_pill_text(self) -> tuple[str, QColor] | None:
        """Return compact HUD pill ``(text, color)`` when actively dragging or hovering a sub-object."""
        if self.is_dragging and self.last_status_text:
            return (self.last_status_text, QColor("#67e3b7"))
        if self.hover is not None:
            h = self.hover
            if h.kind == "face":
                return (
                    f"Face #{h.index} · Drag Push/Pull · Alt+RMB UV Wrap · Shift+X Clip",
                    QColor("#7fd8ff"),
                )
            if h.kind == "edge":
                return (
                    f"Edge #{h.index} · Drag Slope/Wedge · Shift+Drag Bevel (45°)",
                    QColor("#ffbe6b"),
                )
            return (f"Vertex #{h.index} · Drag 3D Convex Hull", QColor("#ffe074"))
        return None


__all__ = [
    "BrushSubObjectGizmo3D",
    "SubObjectHit",
    "SubObjectKind",
]
