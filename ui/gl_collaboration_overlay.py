"""OpenGL 3.3 Core 3D collaboration overlay: Chalk Marks, Cyan Change Pulse & Vehicle Traces (Etappe 3B).

Renders both directions of human <-> agent 3D visual teamwork strictly as volatile
Studio overlays (NEVER exported to ``.vmf`` or ``vbsp.exe`` — 0 VIS-splitters, 0 edicts).
Zero ``source.*``, ``tools.*``, ``srctools``, or ``mapire_native`` imports.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.chalk_annotations import (
    CHALK_COLOR_HEX,
    ChalkAnnotationStore,
    ChalkBox,
    ChalkColor,
    ChalkPin,
    ChalkStroke,
)

from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_collaboration_mesh import (
    AABB6,
    Vec3,
    VehicleTraceOverlay,
    build_clearance_trace_from_guardians,
    build_collaboration_buffers,
    build_vehicle_trace_from_probe,
)
from .gl_scene_3d import GL_BLEND, GL_FLOAT, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_TRIANGLES
from .gl_shadows_3d import GL_POLYGON_OFFSET_FILL

GL_LINES = 0x0001
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44


class CollaborationOverlay3D:
    """OpenGL 3.3 Core overlay renderer for Chalk Marks, Cyan Change Pulse & Vehicle Traces."""

    def __init__(self) -> None:
        self._store: ChalkAnnotationStore | None = None
        self._show_chalk: bool = True
        self._show_traces: bool = True
        self._draft_kind: str | None = None
        self._draft_color: ChalkColor = "red"
        self._draft_radius: float = 192.0
        self._draft_points: list[Vec3] = []
        self._pulse_bounds: AABB6 | None = None
        self._pulse_started_mono: float = 0.0
        self._pulse_duration_s: float = 3.5
        self._hover_bounds: AABB6 | None = None
        self._traces: list[VehicleTraceOverlay] = []
        self._canvas_repaint_cb: Callable[[], None] | None = None
        self._pulse_timer: QTimer | None = None
        self._pulse_timer_parent: Any = None
        self._dirty: bool = True
        self._fill_vbo: QOpenGLBuffer | None = None
        self._line_vbo: QOpenGLBuffer | None = None
        self._pulse_fill_vbo: QOpenGLBuffer | None = None
        self._pulse_line_vbo: QOpenGLBuffer | None = None
        self._fill_count = self._line_count = self._pulse_fill_count = self._pulse_line_count = 0

    def bind_store(
        self,
        store: ChalkAnnotationStore,
        *,
        on_repaint: Callable[[], None] | None = None,
        timer_parent: Any = None,
    ) -> None:
        if self._store is not None:
            self._store.unsubscribe(self._on_store_changed)
        self._store = store
        self._canvas_repaint_cb = on_repaint
        self._pulse_timer_parent = timer_parent
        store.subscribe(self._on_store_changed)
        self._dirty = True

    def _request_repaint(self) -> None:
        if self._canvas_repaint_cb is None:
            return
        try:
            self._canvas_repaint_cb()
        except RuntimeError:
            self.stop_pulse_timer()
            self._canvas_repaint_cb = None

    def stop_pulse_timer(self) -> None:
        if self._pulse_timer is not None:
            try:
                self._pulse_timer.stop()
            except RuntimeError:
                pass
            self._pulse_timer = None

    def _on_store_changed(self, _store: ChalkAnnotationStore) -> None:
        self._dirty = True
        self._request_repaint()

    @property
    def show_chalk(self) -> bool: return self._show_chalk
    @show_chalk.setter
    def show_chalk(self, value: bool) -> None:
        if self._show_chalk != bool(value):
            self._show_chalk = bool(value)
            self._dirty = True

    @property
    def show_traces(self) -> bool: return self._show_traces
    @show_traces.setter
    def show_traces(self, value: bool) -> None:
        if self._show_traces != bool(value):
            self._show_traces = bool(value)
            self._dirty = True
            self._request_repaint()

    @property
    def traces(self) -> tuple[VehicleTraceOverlay, ...]: return tuple(self._traces)

    def set_live_draft(self, kind: str | None, points: Sequence[Vec3], *, color: ChalkColor = "red", radius_hu: float = 192.0) -> None:
        self._draft_kind, self._draft_color, self._draft_radius = kind, color, float(radius_hu)
        self._draft_points = list(points)
        self._dirty = True

    def clear_live_draft(self) -> None:
        if self._draft_kind is not None or self._draft_points:
            self._draft_kind = None
            self._draft_points.clear()
            self._dirty = True

    def trigger_change_pulse(self, bounds_hu: Sequence[float] | None, *, duration_s: float = 3.5) -> None:
        if not bounds_hu or len(bounds_hu) != 6:
            return
        self._pulse_bounds = tuple(float(v) for v in bounds_hu)  # type: ignore[assignment]
        self._pulse_started_mono = time.monotonic()
        self._pulse_duration_s = max(0.5, float(duration_s))
        self._dirty = True
        if self._canvas_repaint_cb is not None:
            self._request_repaint()
            if self._pulse_timer is None:
                self._pulse_timer = QTimer(self._pulse_timer_parent)
                self._pulse_timer.setInterval(75)
                self._pulse_timer.timeout.connect(self._on_pulse_tick)
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()

    def _on_pulse_tick(self) -> None:
        if self.active_pulse_alpha() <= 0.0:
            self._pulse_bounds = None
            self.stop_pulse_timer()
            self._dirty = True
        self._request_repaint()

    def set_hover_bounds(self, bounds_hu: Sequence[float] | None) -> None:
        nxt = tuple(float(v) for v in bounds_hu) if (bounds_hu and len(bounds_hu) == 6) else None
        if nxt != self._hover_bounds:
            self._hover_bounds = nxt  # type: ignore[assignment]
            self._dirty = True
            self._request_repaint()

    def active_pulse_alpha(self, *, now_mono: float | None = None) -> float:
        if self._hover_bounds is not None:
            return 0.85
        if self._pulse_bounds is None:
            return 0.0
        elapsed = (time.monotonic() if now_mono is None else float(now_mono)) - self._pulse_started_mono
        if elapsed < 0.0 or elapsed >= self._pulse_duration_s:
            return 0.0
        t = elapsed / self._pulse_duration_s
        return max(0.0, (1.0 - t) * (0.65 + 0.35 * math.sin(elapsed * 5.0)))

    def set_vehicle_probe_result(self, probe_result: Mapping[str, Any]) -> None:
        trace = build_vehicle_trace_from_probe(probe_result)
        if trace is not None:
            self._traces = [t for t in self._traces if not t.segments] + [trace]
            self._dirty = True
            self._request_repaint()

    def set_clearance_guardian_result(self, guardian_result: Mapping[str, Any]) -> None:
        trace = build_clearance_trace_from_guardians(guardian_result)
        if trace is not None:
            self._traces = [t for t in self._traces if not t.clearance_boxes] + [trace]
            self._dirty = True
            self._request_repaint()

    def clear_traces(self) -> None:
        if self._traces:
            self._traces.clear()
            self._dirty = True
            self._request_repaint()

    def has_active_hud(self) -> bool:
        has_chalk = self._show_chalk and self._store is not None and self._store.count > 0
        has_draft = self._show_chalk and self._draft_kind is not None and bool(self._draft_points)
        has_trace = self._show_traces and any(t.stuck_point_hu is not None for t in self._traces)
        return bool(has_chalk or has_draft or has_trace)

    @staticmethod
    def _upload(vbo: QOpenGLBuffer | None, arr: np.ndarray) -> tuple[QOpenGLBuffer | None, int]:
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

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, sun_vec: Any) -> None:
        pulse_alpha = self.active_pulse_alpha()
        if self._dirty:
            self._dirty = False
            active_box = self._hover_bounds or (self._pulse_bounds if pulse_alpha > 0.0 else None)
            f9, l6, pf9, pl6 = build_collaboration_buffers(
                store=self._store, show_chalk=self._show_chalk, show_traces=self._show_traces,
                draft_kind=self._draft_kind, draft_points=self._draft_points,
                draft_color=self._draft_color, draft_radius=self._draft_radius,
                traces=self._traces, active_pulse_box=active_box,
            )
            self._fill_vbo, self._fill_count = self._upload(self._fill_vbo, f9)
            self._line_vbo, self._line_count = self._upload(self._line_vbo, l6)
            self._pulse_fill_vbo, self._pulse_fill_count = self._upload(self._pulse_fill_vbo, pf9)
            self._pulse_line_vbo, self._pulse_line_count = self._upload(self._pulse_line_vbo, pl6)
        if self._fill_count <= 0 and self._line_count <= 0 and (pulse_alpha <= 0.0 or (self._pulse_fill_count <= 0 and self._pulse_line_count <= 0)):
            return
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
            if hasattr(canvas, "_accent_lights"):
                canvas._accent_lights.clear_uniforms(gl, cprog)
            loc_alpha = clocs.uniform("uLayerAlpha") if clocs is not None else cprog.uniformLocation("uLayerAlpha")
            a_pos, a_nrm, a_col = cprog.attributeLocation("aPos"), cprog.attributeLocation("aNormal"), cprog.attributeLocation("aColor")

            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDisable(GL_CULL_FACE)
            gl.glDepthMask(False)
            gl.glEnable(GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(-1.5, -2.5)

            for vbo, cnt, alpha in (
                (self._fill_vbo, self._fill_count, 0.36),
                (self._pulse_fill_vbo, self._pulse_fill_count if pulse_alpha > 0.0 else 0, 0.28 * pulse_alpha),
            ):
                if vbo is not None and cnt > 0:
                    gl.glUniform1f(loc_alpha, float(alpha))
                    vbo.bind()
                    cprog.enableAttributeArray(a_pos); cprog.enableAttributeArray(a_nrm); cprog.enableAttributeArray(a_col)
                    cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
                    cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
                    cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
                    gl.glDrawArrays(GL_TRIANGLES, 0, cnt)
                    vbo.release()

            gl.glDisable(GL_POLYGON_OFFSET_FILL)
            cprog.disableAttributeArray(a_nrm)
            cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))

            if self._line_vbo is not None and self._line_count > 0:
                gl.glUniform1f(loc_alpha, 0.96)
                self._line_vbo.bind()
                cprog.enableAttributeArray(a_pos); cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDrawArrays(GL_LINES, 0, self._line_count)
                self._line_vbo.release()

            if pulse_alpha > 0.0 and self._pulse_line_vbo is not None and self._pulse_line_count > 0:
                self._pulse_line_vbo.bind()
                cprog.enableAttributeArray(a_pos); cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDisable(GL_DEPTH_TEST)
                gl.glUniform1f(loc_alpha, 0.50 * pulse_alpha)
                gl.glDrawArrays(GL_LINES, 0, self._pulse_line_count)
                gl.glEnable(GL_DEPTH_TEST)
                gl.glUniform1f(loc_alpha, 0.98 * pulse_alpha)
                gl.glDrawArrays(GL_LINES, 0, self._pulse_line_count)
                self._pulse_line_vbo.release()

            cprog.disableAttributeArray(a_pos); cprog.disableAttributeArray(a_col)
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)
        finally:
            cprog.release()
            if vao is not None:
                vao.release()

    def destroy_gl(self) -> None:
        self.stop_pulse_timer()
        for attr in ("_fill_vbo", "_line_vbo", "_pulse_fill_vbo", "_pulse_line_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)
        self._fill_count = self._line_count = self._pulse_fill_count = self._pulse_line_count = 0
        self._dirty = True


def _project_world_to_screen(mvp: np.ndarray, pt: Vec3, w: float, h: float) -> tuple[float, float] | None:
    clip = mvp @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
    if clip[3] <= 1e-4:
        return None
    ndc_x, ndc_y, ndc_z = clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]
    if ndc_z < -1.0 or ndc_z > 1.0 or abs(ndc_x) > 1.2 or abs(ndc_y) > 1.2:
        return None
    return ((ndc_x * 0.5 + 0.5) * w, (0.5 - ndc_y * 0.5) * h)


def draw_collaboration_hud_3d(vp: Any, painter: QPainter, width: int, height: int) -> None:
    """Paint crisp projected labels for active Chalk Pins/Boxes/Strokes and red Stuck markers."""
    canvas = getattr(vp, "canvas", None)
    ov: CollaborationOverlay3D | None = getattr(canvas, "_collab_overlay_3d", None) if canvas is not None else None
    if ov is None or not ov.has_active_hud():
        return
    w, h = max(float(width), 1.0), max(float(height), 1.0)
    mvp = canvas.camera.mvp_matrix(w / h).astype(np.float64)
    if canvas.z_scale != 1.0:
        mvp[:, 2] *= float(canvas.z_scale)

    tags: list[tuple[Vec3, str, str]] = []
    if ov._show_chalk and ov._store is not None:
        for it in ov._store.annotations:
            hx = CHALK_COLOR_HEX[it.color]
            if isinstance(it, ChalkPin):
                yaw_s = f" {it.facing_yaw_deg:.0f}°" if it.facing_yaw_deg is not None else ""
                tags.append(((it.origin_hu[0], it.origin_hu[1], it.origin_hu[2] + 172.0), f"{it.label}{yaw_s}", hx))
            elif isinstance(it, ChalkBox):
                tags.append(((it.center_hu[0], it.center_hu[1], it.mean_z_hu + 56.0), f"{it.label} · {it.width_hu:.0f} × {it.depth_hu:.0f} HU", hx))
            elif isinstance(it, ChalkStroke):
                if it.kind == "line" and it.centerline_hu:
                    mid = it.centerline_hu[len(it.centerline_hu) // 2]
                    tags.append(((mid[0], mid[1], mid[2] + 48.0), f"{it.label} · {it.valley_side}", hx))
                elif it.region_polygon_hu:
                    cx = sum(p[0] for p in it.region_polygon_hu) / len(it.region_polygon_hu)
                    cy = sum(p[1] for p in it.region_polygon_hu) / len(it.region_polygon_hu)
                    tags.append(((cx, cy, it.mean_z_hu + 48.0), it.label, hx))
    if ov._show_traces:
        for tr in ov._traces:
            if tr.stuck_point_hu is not None:
                sx, sy, sz = tr.stuck_point_hu
                tags.append(((sx, sy, sz + 230.0), f"✕ {tr.unit_label}: {tr.stuck_reason or 'STUCK'}", "#FF4A4A"))

    if not tags:
        return
    painter.save()
    font = QFont(painter.font())
    font.setPointSizeF(8.5)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = QFontMetricsF(font)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for world_pt, text, hex_col in tags:
        scr = _project_world_to_screen(mvp, world_pt, w, h)
        if scr is None:
            continue
        bw, bh = fm.horizontalAdvance(text) + 14.0, fm.height() + 6.0
        rect = QRectF(scr[0] - bw * 0.5, scr[1] - bh * 0.5, bw, bh)
        painter.setBrush(QColor(14, 18, 24, 210))
        painter.setPen(QPen(QColor(hex_col), 1.2))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(hex_col))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


__all__ = [
    "CollaborationOverlay3D",
    "VehicleTraceOverlay",
    "build_clearance_trace_from_guardians",
    "build_vehicle_trace_from_probe",
    "draw_collaboration_hud_3d",
]
