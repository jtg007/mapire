"""3D Laser Clip tool (``Shift+X``), Zero-Overlap Hollow dialog, and Opening Stamp dialog (Etappe 3B.2).

Design invariants:
- ``Shift+X`` toggles 3D Laser Clip on selected :class:`ConvexBrush` objects; pressing ``Shift+X``
  again cycles ``Split Both -> Keep Front -> Keep Back``.
- Click 2 points (works in Perspective AND F6/F7/F8 Ortho views) or optional 3rd point for oblique
  planes; renders a glowing 3D laser plane + translucent red discard ghost; ``Enter`` commits 1
  atomic Undo step (VMF & Procedural); ``Esc`` cancels cleanly with 0 history writes.
- 1-Click ``Hollow Brush…`` (Grid wall thickness 16/32/64/custom HU) and ``Punch Opening…``
  (Empires Door / Double Door / Bunker Embrasure / Heavy Tank Hangar Gate presets + custom sizes
  with live 3D green/red wall frame preview!).
- 0 % idle GPU load, 0 main-thread disk I/O, zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)

from core.convex_brush import ConvexBrush, remove_convex_brushes, upsert_convex_brush
from core.convex_brush_commands import ReplaceConvexBrushes, UpdateConvexBrush
from core.convex_brush_csg_safe import (
    OPENING_PRESETS,
    ClipKeepMode,
    OpeningSpec,
    clip_convex_brush_detailed,
    hollow_convex_brush_detailed,
    punch_brush_opening_detailed,
)
from core.convex_brush_edit import BrushEditError, bevel_brush_edge
from core.convex_brush_uv import TOOL_NODRAW
from core.scene.vmf_selection import VmfSelectionRef

from .brush_workplane_3d import snap_value_hu
from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_scene_3d import GL_BLEND, GL_FLOAT, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_TRIANGLES
from .tools import Selection
from .vmf_picking_3d import ray_world_from_canvas

GL_LINES = 0x0001

_CLIP_KEEP_CYCLE: tuple[ClipKeepMode, ...] = ("both", "front", "back")
_CLIP_KEEP_LABELS: dict[ClipKeepMode, str] = {
    "both": "Split Both",
    "front": "Keep Front",
    "back": "Keep Back",
}


def _apply_brush_replacement_1_undo(
    canvas: Any,
    *,
    remove_ids: Sequence[str],
    add_brushes: Sequence[ConvexBrush],
    status_message: str,
) -> bool:
    """Atomically replace *remove_ids* with *add_brushes* in exactly 1 Undo step (VMF & Procedural)."""
    from .viewport_3d_brush_ops import is_vmf_canvas

    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        cur = remove_convex_brushes(be.overlay.convex_brushes, remove_ids)
        for br in add_brushes:
            cur = upsert_convex_brush(cur, br)
        new_doc = replace(be.overlay, convex_brushes=cur)
        be.apply_overlay(new_doc, record_history=True)
        canvas._brush_renderer.invalidate()
        if add_brushes:
            canvas._selection_3d.vmf_ref_selected.emit("convex_brush", add_brushes[0].brush_id)
        if parent is not None and hasattr(parent, "_emit_status"):
            parent._emit_status(f"{status_message} Ctrl+Z undoes.")
        canvas.update()
        return True

    if parent is not None and hasattr(parent, "controller"):
        cur = remove_convex_brushes(parent.controller.draft_state.convex_brushes, remove_ids)
        for br in add_brushes:
            cur = upsert_convex_brush(cur, br)
        ok = bool(parent._try(lambda: parent.controller.execute(ReplaceConvexBrushes(cur))))
        if ok:
            canvas._brush_renderer.invalidate()
            if add_brushes:
                parent._set_selection_3d(Selection.convex_brush(add_brushes[0].brush_id))
            parent._emit_status(f"{status_message} Ctrl+Z undoes.")
            canvas.update()
        return ok
    return False


class BrushClipTool3D:
    """Interactive ``Shift+X`` 3D Laser Clip state machine & GL 3.3 Core preview renderer."""

    def __init__(self) -> None:
        self.active: bool = False
        self.keep_mode: ClipKeepMode = "both"
        self.target_ids: tuple[str, ...] = ()
        self.points: list[tuple[float, float, float]] = []
        self.hover_pt: tuple[float, float, float] | None = None
        self.plane_point: tuple[float, float, float] | None = None
        self.plane_normal: tuple[float, float, float] | None = None
        self._tri_vbo: QOpenGLBuffer | None = None
        self._line_vbo: QOpenGLBuffer | None = None

    @property
    def is_active(self) -> bool:
        return self.active

    def destroy_gl(self) -> None:
        for attr in ("_tri_vbo", "_line_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)

    def activate_or_cycle(self, canvas: Any) -> bool:
        """``Shift+X``: activate clip on selected brushes, or cycle ``both -> front -> back``."""
        from .viewport_3d_brush_ops import selected_brush_ids_for_canvas

        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
        if self.active:
            idx = _CLIP_KEEP_CYCLE.index(self.keep_mode)
            self.keep_mode = _CLIP_KEEP_CYCLE[(idx + 1) % len(_CLIP_KEEP_CYCLE)]
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status(f"3D Laser Clip mode: {_CLIP_KEEP_LABELS[self.keep_mode]}")
            canvas.update()
            return True

        sel_ids = tuple(sorted(selected_brush_ids_for_canvas(canvas)))
        if not sel_ids:
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status("Select a ConvexBrush first, then press Shift+X to 3D Laser-Clip.")
            return False

        self.active = True
        self.keep_mode = "both"
        self.target_ids = sel_ids
        self.points.clear()
        self.hover_pt = None
        self.plane_point = None
        self.plane_normal = None
        canvas.setCursor(Qt.CursorShape.CrossCursor)
        if parent is not None and hasattr(parent, "_emit_status"):
            parent._emit_status(
                f"3D Laser Clip active ({len(sel_ids)} brush) · Click 2 points · Shift+X cycle mode · Enter commit · Esc cancel"
            )
        canvas.update()
        return True

    def cancel(self, canvas: Any) -> bool:
        if not self.active:
            return False
        self.active = False
        self.target_ids = ()
        self.points.clear()
        self.hover_pt = None
        self.plane_point = None
        self.plane_normal = None
        canvas.setCursor(Qt.CursorShape.ArrowCursor)
        canvas.update()
        return True

    def _sample_clip_point(self, canvas: Any, pos: QPointF, *, alt_fine: bool) -> tuple[float, float, float] | None:
        from .viewport_3d_brush_ops import (
            active_convex_brushes_for_canvas,
            pick_convex_brush_face_3d,
        )

        blockout = getattr(canvas, "_brush_blockout", None)
        grid_hu = int(blockout.grid_hu) if blockout is not None else 16

        picked = pick_convex_brush_face_3d(canvas, pos)
        if picked is not None:
            hit_xyz = picked[3]
            return (
                snap_value_hu(hit_xyz[0], grid_hu, alt_fine=alt_fine),
                snap_value_hu(hit_xyz[1], grid_hu, alt_fine=alt_fine),
                snap_value_hu(hit_xyz[2], grid_hu, alt_fine=alt_fine),
            )

        ray = ray_world_from_canvas(canvas, pos, unscale_z=True)
        if ray is None:
            return None
        ro = np.asarray(ray[0], dtype=np.float64)
        rd = np.asarray(ray[1], dtype=np.float64)

        # Intersect plane perpendicular to camera view passing through target brush center
        brushes = [b for b in active_convex_brushes_for_canvas(canvas) if b.brush_id in self.target_ids]
        center = np.array(brushes[0].center_xyz, dtype=np.float64) if brushes else np.zeros(3, dtype=np.float64)
        zs = max(1e-4, float(getattr(canvas, "z_scale", 1.0)))
        eye = canvas.camera.eye()
        tgt = canvas.camera.target
        fwd = np.array([tgt[0] - eye[0], tgt[1] - eye[1], (tgt[2] - eye[2]) / zs], dtype=np.float64)
        fn = float(np.linalg.norm(fwd))
        fwd = fwd / fn if fn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        denom = float(np.dot(rd, fwd))
        if abs(denom) < 1e-6:
            return None
        t = float(np.dot(center - ro, fwd)) / denom
        if t < 0.0:
            return None
        pt = ro + rd * t
        return (
            snap_value_hu(float(pt[0]), grid_hu, alt_fine=alt_fine),
            snap_value_hu(float(pt[1]), grid_hu, alt_fine=alt_fine),
            snap_value_hu(float(pt[2]), grid_hu, alt_fine=alt_fine),
        )

    def _recompute_plane(self, canvas: Any) -> None:
        pts = list(self.points)
        if len(pts) == 1 and self.hover_pt is not None:
            pts.append(self.hover_pt)
        if len(pts) < 2:
            self.plane_point = None
            self.plane_normal = None
            return
        p0 = np.array(pts[0], dtype=np.float64)
        p1 = np.array(pts[1], dtype=np.float64)
        e1 = p1 - p0
        if float(np.linalg.norm(e1)) < 1e-3:
            self.plane_point = None
            self.plane_normal = None
            return
        if len(pts) >= 3:
            p2 = np.array(pts[2], dtype=np.float64)
            n = np.cross(e1, p2 - p0)
        else:
            zs = max(1e-4, float(getattr(canvas, "z_scale", 1.0)))
            eye = canvas.camera.eye()
            tgt = canvas.camera.target
            fwd = np.array([tgt[0] - eye[0], tgt[1] - eye[1], (tgt[2] - eye[2]) / zs], dtype=np.float64)
            fn = float(np.linalg.norm(fwd))
            fwd = fwd / fn if fn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
            n = np.cross(e1, fwd)
        nl = float(np.linalg.norm(n))
        if nl < 1e-5:
            self.plane_point = None
            self.plane_normal = None
            return
        n /= nl
        self.plane_point = (float(p0[0]), float(p0[1]), float(p0[2]))
        self.plane_normal = (float(n[0]), float(n[1]), float(n[2]))

    def handle_press(self, canvas: Any, pos: QPointF, mods: Any) -> bool:
        if not self.active:
            return False
        alt_fine = bool(mods & Qt.KeyboardModifier.AltModifier)
        pt = self._sample_clip_point(canvas, pos, alt_fine=alt_fine)
        if pt is None:
            return True
        if len(self.points) >= 3:
            self.points = [pt]
        elif len(self.points) == 2 and not bool(mods & Qt.KeyboardModifier.ShiftModifier):
            self.points = [pt]
        else:
            self.points.append(pt)
        self._recompute_plane(canvas)
        canvas.update()
        return True

    def handle_move(self, canvas: Any, pos: QPointF, mods: Any) -> bool:
        if not self.active:
            return False
        alt_fine = bool(mods & Qt.KeyboardModifier.AltModifier)
        self.hover_pt = self._sample_clip_point(canvas, pos, alt_fine=alt_fine)
        if len(self.points) == 1:
            self._recompute_plane(canvas)
        canvas.setCursor(Qt.CursorShape.CrossCursor)
        canvas.update()
        return True

    def commit(self, canvas: Any) -> bool:
        """Execute active 3D Laser Clip across target brushes as 1 atomic Undo step."""
        if not self.active:
            return False
        parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
        if self.plane_point is None or self.plane_normal is None:
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status("3D Laser Clip needs at least 2 distinct points before Enter.")
            return True

        from .viewport_3d_brush_ops import active_convex_brushes_for_canvas

        all_brushes = active_convex_brushes_for_canvas(canvas)
        targets = [b for b in all_brushes if b.brush_id in self.target_ids]
        if not targets:
            self.cancel(canvas)
            return True

        remove_ids: list[str] = []
        created: list[ConvexBrush] = []
        cur_pool = list(all_brushes)
        any_clipped = False
        try:
            for br in targets:
                res = clip_convex_brush_detailed(
                    br,
                    self.plane_point,
                    self.plane_normal,
                    keep=self.keep_mode,
                    existing_brushes=cur_pool,
                )
                if res.clipped:
                    any_clipped = True
                    remove_ids.append(br.brush_id)
                    created.extend(res.brushes)
                    cur_pool = [x for x in cur_pool if x.brush_id != br.brush_id] + list(res.brushes)
        except BrushEditError as exc:
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status(f"3D Laser Clip rejected [{exc.code}]: {exc.message}")
            return True

        self.cancel(canvas)
        if not any_clipped:
            if parent is not None and hasattr(parent, "_emit_status"):
                parent._emit_status("3D Laser Clip plane lay outside selected brush(es) (no-op).")
            return True

        return _apply_brush_replacement_1_undo(
            canvas,
            remove_ids=remove_ids,
            add_brushes=created,
            status_message=f"3D Laser Clip ({_CLIP_KEEP_LABELS[self.keep_mode]}): {len(created)} piece(s).",
        )

    def hud_pill_text(self) -> tuple[str, QColor] | None:
        if not self.active:
            return None
        mode_lbl = _CLIP_KEEP_LABELS[self.keep_mode]
        pts_n = len(self.points)
        if self.plane_point is not None and self.plane_normal is not None:
            return (
                f"3D LASER CLIP [{mode_lbl}] · {pts_n} pts · Shift+X cycle · Enter commit · Esc cancel",
                QColor("#52f0ff"),
            )
        return (
            f"3D LASER CLIP [{mode_lbl}] · Click point {pts_n + 1}/2 · Shift+X cycle · Esc cancel",
            QColor("#52f0ff"),
        )

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, sun_vec: QVector3D) -> None:
        if not self.active:
            return
        cprog = getattr(canvas, "_color_prog", None)
        if cprog is None:
            return

        tri_chunks: list[np.ndarray] = []
        line_chunks: list[np.ndarray] = []

        # Glowing laser cut segment between placed points
        pts = list(self.points)
        if len(pts) == 1 and self.hover_pt is not None:
            pts.append(self.hover_pt)
        if len(pts) >= 2:
            for i in range(len(pts) - 1):
                line_chunks.append(
                    np.array([[*pts[i], 0.25, 0.96, 1.0], [*pts[i + 1], 0.25, 0.96, 1.0]], dtype=np.float32)
                )

        if self.plane_point is not None and self.plane_normal is not None:
            from .viewport_3d_brush_ops import active_convex_brushes_for_canvas

            p0 = np.array(self.plane_point, dtype=np.float64)
            n = np.array(self.plane_normal, dtype=np.float64)
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(n[2]) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            u = np.cross(ref, n)
            u /= float(np.linalg.norm(u))
            v = np.cross(n, u)
            v /= float(np.linalg.norm(v))

            targets = [b for b in active_convex_brushes_for_canvas(canvas) if b.brush_id in self.target_ids]
            span = max((max(b.size_hu) for b in targets), default=256.0) * 0.9 + 64.0
            ctr = np.array(targets[0].center_xyz, dtype=np.float64) if targets else p0
            # Project brush center onto the clip plane for clean centered laser quad
            q_ctr = ctr - n * (float(np.dot(ctr - p0, n)))
            c0 = q_ctr - u * span - v * span
            c1 = q_ctr + u * span - v * span
            c2 = q_ctr + u * span + v * span
            c3 = q_ctr - u * span + v * span
            quad = np.array(
                [
                    [*c0, *n, 0.16, 0.88, 1.0], [*c1, *n, 0.16, 0.88, 1.0], [*c2, *n, 0.16, 0.88, 1.0],
                    [*c0, *n, 0.16, 0.88, 1.0], [*c2, *n, 0.16, 0.88, 1.0], [*c3, *n, 0.16, 0.88, 1.0],
                ],
                dtype=np.float32,
            )
            tri_chunks.append(quad)
            line_chunks.append(
                np.array(
                    [
                        [*c0, 0.25, 0.95, 1.0], [*c1, 0.25, 0.95, 1.0],
                        [*c1, 0.25, 0.95, 1.0], [*c2, 0.25, 0.95, 1.0],
                        [*c2, 0.25, 0.95, 1.0], [*c3, 0.25, 0.95, 1.0],
                        [*c3, 0.25, 0.95, 1.0], [*c0, 0.25, 0.95, 1.0],
                    ],
                    dtype=np.float32,
                )
            )

            # Translucent red preview of the discarded side when keep_mode is 'front' or 'back'
            if self.keep_mode in ("front", "back"):
                discard_side: ClipKeepMode = "back" if self.keep_mode == "front" else "front"
                for br in targets:
                    try:
                        dres = clip_convex_brush_detailed(br, self.plane_point, self.plane_normal, keep=discard_side)
                    except BrushEditError:
                        continue
                    if dres.clipped and dres.brushes:
                        g = dres.brushes[0].geometry()
                        nt = int(g.indices.shape[0])
                        if nt > 0:
                            arr = np.empty((nt * 3, 9), dtype=np.float32)
                            arr[0::3, 0:3] = g.vertices[g.indices[:, 0]]
                            arr[1::3, 0:3] = g.vertices[g.indices[:, 1]]
                            arr[2::3, 0:3] = g.vertices[g.indices[:, 2]]
                            arr[0::3, 3:6] = g.normals[g.indices[:, 0]]
                            arr[1::3, 3:6] = g.normals[g.indices[:, 1]]
                            arr[2::3, 3:6] = g.normals[g.indices[:, 2]]
                            arr[:, 6:9] = (0.98, 0.24, 0.24)
                            tri_chunks.append(arr)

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
                    gl.glUniform1f(loc_alpha, 0.30)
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
                    gl.glUniform1f(loc_alpha, 0.98)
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


# ======================================================================
# 1-Click Studio Actions: Hollow Brush, Punch Opening (Live Preview), Quick Bevel
# ======================================================================


def prompt_and_hollow_selected_brush_3d(vp: Any) -> bool:
    """Open compact Hollow Brush dialog (16/32/64/custom HU) and apply zero-overlap hollow in 1 Undo."""
    canvas = getattr(vp, "canvas", None)
    if canvas is None:
        return False
    from .viewport_3d_brush_ops import active_convex_brushes_for_canvas, selected_brush_ids_for_canvas

    sel_ids = sorted(selected_brush_ids_for_canvas(canvas))
    if not sel_ids:
        if hasattr(vp, "_emit_status"):
            vp._emit_status("Select a ConvexBrush first to Hollow.")
        return False
    all_brushes = active_convex_brushes_for_canvas(canvas)
    target = next((b for b in all_brushes if b.brush_id == sel_ids[0]), None)
    if target is None:
        return False

    dlg = QDialog(vp)
    dlg.setWindowTitle(f"Hollow Brush — {target.brush_id}")
    lay = QVBoxLayout(dlg)
    form = QFormLayout()
    thick_spin = QDoubleSpinBox(dlg)
    thick_spin.setRange(1.0, 512.0)
    thick_spin.setSingleStep(16.0)
    thick_spin.setDecimals(1)
    thick_spin.setValue(32.0)
    thick_spin.setSuffix(" HU")
    form.addRow("Wall Thickness:", thick_spin)

    preset_combo = QComboBox(dlg)
    for label, val in (("Thin Wall (16 HU)", 16.0), ("Bunker Standard (32 HU)", 32.0), ("Reinforced (64 HU)", 64.0)):
        preset_combo.addItem(label, val)
    preset_combo.setCurrentIndex(1)
    preset_combo.currentIndexChanged.connect(lambda _i: thick_spin.setValue(float(preset_combo.currentData())))
    form.addRow("Preset:", preset_combo)
    lay.addLayout(form)
    lay.addWidget(QLabel("Creates strictly non-overlapping butt-jointed walls/floor/roof (0 corner overlap).", dlg))
    btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    lay.addWidget(btns)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return False

    try:
        res = hollow_convex_brush_detailed(target, float(thick_spin.value()), existing_brushes=all_brushes)
    except BrushEditError as exc:
        if hasattr(vp, "_emit_status"):
            vp._emit_status(f"Hollow rejected [{exc.code}]: {exc.message}")
        return False

    return _apply_brush_replacement_1_undo(
        canvas,
        remove_ids=(target.brush_id,),
        add_brushes=res.brushes,
        status_message=f"Hollowed {target.brush_id} ({thick_spin.value():.0f} HU walls -> {len(res.brushes)} non-overlapping slabs).",
    )


def prompt_and_punch_opening_3d(vp: Any) -> bool:
    """Open Punch Opening dialog with Empires presets & live 3D wall frame preview; commit 1 Undo."""
    canvas = getattr(vp, "canvas", None)
    if canvas is None:
        return False
    from .viewport_3d_brush_ops import active_convex_brushes_for_canvas, selected_brush_ids_for_canvas

    sel_ids = sorted(selected_brush_ids_for_canvas(canvas))
    if not sel_ids:
        if hasattr(vp, "_emit_status"):
            vp._emit_status("Select a flat wall ConvexBrush first to Punch Opening.")
        return False
    all_brushes = active_convex_brushes_for_canvas(canvas)
    target = next((b for b in all_brushes if b.brush_id == sel_ids[0]), None)
    if target is None:
        return False

    subobj = getattr(canvas, "_brush_subobj", None)
    default_face = "+x"
    if subobj is not None and subobj.last_reference_face is not None and subobj.last_reference_face[0] == target.brush_id:
        default_face = str(subobj.last_reference_face[1])
    else:
        sx, sy, _sz = target.size_hu
        default_face = "+x" if sx <= sy else "+y"

    dlg = QDialog(vp)
    dlg.setWindowTitle(f"Punch Opening — {target.brush_id}")
    lay = QVBoxLayout(dlg)
    form = QFormLayout()

    preset_combo = QComboBox(dlg)
    for p in OPENING_PRESETS:
        preset_combo.addItem(p.label, p.preset_id)
    preset_combo.addItem("Custom Dimensions", "custom")
    form.addRow("Empires Preset:", preset_combo)

    face_combo = QComboBox(dlg)
    for f_lbl, f_sel in (
        ("+X (East Wall Face)", "+x"),
        ("-X (West Wall Face)", "-x"),
        ("+Y (North Wall Face)", "+y"),
        ("-Y (South Wall Face)", "-y"),
    ):
        face_combo.addItem(f_lbl, f_sel)
    f_idx = face_combo.findData(default_face)
    if f_idx >= 0:
        face_combo.setCurrentIndex(f_idx)
    form.addRow("Wall Face:", face_combo)

    w_spin = QDoubleSpinBox(dlg)
    w_spin.setRange(16.0, 2048.0)
    w_spin.setSingleStep(16.0)
    w_spin.setValue(OPENING_PRESETS[0].width_hu)
    w_spin.setSuffix(" HU")
    form.addRow("Width:", w_spin)

    h_spin = QDoubleSpinBox(dlg)
    h_spin.setRange(16.0, 2048.0)
    h_spin.setSingleStep(16.0)
    h_spin.setValue(OPENING_PRESETS[0].height_hu)
    h_spin.setSuffix(" HU")
    form.addRow("Height:", h_spin)

    sill_spin = QDoubleSpinBox(dlg)
    sill_spin.setRange(0.0, 1024.0)
    sill_spin.setSingleStep(8.0)
    sill_spin.setValue(OPENING_PRESETS[0].sill_offset_hu)
    sill_spin.setSuffix(" HU")
    form.addRow("Sill Offset:", sill_spin)

    lat_spin = QDoubleSpinBox(dlg)
    lat_spin.setRange(-4096.0, 4096.0)
    lat_spin.setSingleStep(16.0)
    lat_spin.setValue(0.0)
    lat_spin.setSuffix(" HU")
    form.addRow("Lateral Offset:", lat_spin)

    rev_combo = QComboBox(dlg)
    rev_combo.addItem("Match Wall Material", None)
    rev_combo.addItem("tools/toolsnodraw", TOOL_NODRAW)
    form.addRow("Reveal Material:", rev_combo)

    lay.addLayout(form)
    btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    lay.addWidget(btns)

    def _current_spec() -> OpeningSpec:
        return OpeningSpec(
            face_selector=str(face_combo.currentData() or "+x"),
            width_hu=float(w_spin.value()),
            height_hu=float(h_spin.value()),
            sill_offset_hu=float(sill_spin.value()),
            lateral_offset_hu=float(lat_spin.value()),
            reveal_material=rev_combo.currentData(),
        )

    def _sync_preview() -> None:
        if subobj is not None:
            subobj.set_opening_preview(target.brush_id, _current_spec())
            canvas.update()

    def _on_preset_changed() -> None:
        pid = preset_combo.currentData()
        match = next((p for p in OPENING_PRESETS if p.preset_id == pid), None)
        if match is not None:
            w_spin.setValue(match.width_hu)
            h_spin.setValue(match.height_hu)
            sill_spin.setValue(match.sill_offset_hu)
        _sync_preview()

    preset_combo.currentIndexChanged.connect(_on_preset_changed)
    face_combo.currentIndexChanged.connect(_sync_preview)
    w_spin.valueChanged.connect(_sync_preview)
    h_spin.valueChanged.connect(_sync_preview)
    sill_spin.valueChanged.connect(_sync_preview)
    lat_spin.valueChanged.connect(_sync_preview)
    _sync_preview()

    try:
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        spec = _current_spec()
    finally:
        if subobj is not None:
            subobj.clear_opening_preview()
            canvas.update()

    try:
        res = punch_brush_opening_detailed(target, spec, existing_brushes=all_brushes)
    except BrushEditError as exc:
        if hasattr(vp, "_emit_status"):
            vp._emit_status(f"Punch Opening rejected [{exc.code}]: {exc.message}")
        return False

    return _apply_brush_replacement_1_undo(
        canvas,
        remove_ids=(target.brush_id,),
        add_brushes=res.brushes,
        status_message=f"Punched {spec.width_hu:.0f}×{spec.height_hu:.0f} HU opening -> {len(res.brushes)} clean boxes.",
    )


def apply_quick_bevel_selected_edge_3d(vp: Any, *, inset_hu: float | None = None) -> bool:
    """Apply a 45° bevel to the currently hovered edge (or top front edge) of the selected brush."""
    canvas = getattr(vp, "canvas", None)
    if canvas is None:
        return False
    from .viewport_3d_brush_ops import active_convex_brushes_for_canvas, is_vmf_canvas, selected_brush_ids_for_canvas

    sel_ids = sorted(selected_brush_ids_for_canvas(canvas))
    if not sel_ids:
        return False
    target = next((b for b in active_convex_brushes_for_canvas(canvas) if b.brush_id == sel_ids[0]), None)
    if target is None:
        return False
    subobj = getattr(canvas, "_brush_subobj", None)
    edge_spec: Any = ("+z", "+x")
    if subobj is not None and subobj.hover is not None and subobj.hover.kind == "edge" and subobj.hover.brush_id == target.brush_id:
        edge_spec = subobj.hover.index
    blockout = getattr(canvas, "_brush_blockout", None)
    inset = float(inset_hu) if inset_hu is not None else float(max(4, min(64, int(blockout.grid_hu) if blockout is not None else 16)))
    tex_lock = bool(subobj.texture_lock) if subobj is not None else True
    try:
        beveled = bevel_brush_edge(target, edge_spec, inset, texture_lock=tex_lock, clamp=True)
    except BrushEditError as exc:
        if hasattr(vp, "_emit_status"):
            vp._emit_status(f"Bevel rejected [{exc.code}]: {exc.message}")
        return False

    if is_vmf_canvas(canvas):
        be = canvas._scene_backend
        new_doc = replace(be.overlay, convex_brushes=upsert_convex_brush(be.overlay.convex_brushes, beveled))
        be.apply_overlay(new_doc, record_history=True)
        canvas._brush_renderer.invalidate()
        canvas.update()
        if hasattr(vp, "_emit_status"):
            vp._emit_status(f"Beveled {target.brush_id} ({inset:.0f} HU). Ctrl+Z undoes.")
        return True
    if hasattr(vp, "controller"):
        ok = bool(vp._try(lambda: vp.controller.execute(UpdateConvexBrush(beveled))))
        if ok:
            canvas._brush_renderer.invalidate()
            canvas.update()
            vp._emit_status(f"Beveled {target.brush_id} ({inset:.0f} HU). Ctrl+Z undoes.")
        return ok
    return False


__all__ = [
    "BrushClipTool3D",
    "apply_quick_bevel_selected_edge_3d",
    "prompt_and_hollow_selected_brush_3d",
    "prompt_and_punch_opening_3d",
]
