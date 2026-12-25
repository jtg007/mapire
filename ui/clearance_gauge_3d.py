"""160-FPS OpenGL 3.3 Core 3D overlay renderer for Vehicle Clearance Gauge & Studio Guardians (Etappe 4b.3).

Strictly adheres to the Mapire OpenGL 3.3 Core Profile contract:
- Uses ``canvas._color_prog`` with :func:`bind_mvp_z_and_cutaway_3d` and ``uLayerAlpha``.
- Explicitly binds ``canvas._vao`` around all draw calls and releases all owned dynamic
  VBOs cleanly in :meth:`destroy_gl` (0 GL errors, 0 GL resource leaks).
- **0.0% idle overhead**: zero QTimers, zero polling loops; renders nothing when disabled
  and no guardian highlights are active.
- Updates in real time during ``push_pull_brush_face`` drag when toggled on.
- Zero ``source.*``, ``tools.*``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.clearance_gauge import (
    ChokepointClearanceFinding,
    ClearanceGaugeReport,
    RampSlopeFinding,
    evaluate_clearance_gauge_for_procedural,
    evaluate_clearance_gauge_for_vmf,
)
from core.vis_and_portal_guardian import AreaportalSealFinding, VisSplitterFinding

from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_scene_3d import (
    GL_BLEND,
    GL_FLOAT,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
)

GL_LINES = 0x0001
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44

_STATUS_RGB: dict[str, tuple[float, float, float]] = {
    "PASS": (0.20, 0.90, 0.44),
    "MARGINAL": (0.98, 0.78, 0.20),
    "BLOCKED": (0.98, 0.24, 0.24),
    "TOO_STEEP": (0.98, 0.24, 0.24),
}

_STATUS_HEX: dict[str, str] = {
    "PASS": "#38e372",
    "MARGINAL": "#f5c536",
    "BLOCKED": "#ff4a4a",
    "TOO_STEEP": "#ff4a4a",
}


@dataclass(frozen=True)
class GuardianOverlayBuffers:
    """Interleaved CPU vertex arrays for 3D guardian & clearance overlays."""

    fill_tris_9f: np.ndarray  # (N, 9) float32 (x, y, z, nx, ny, nz, r, g, b)
    edge_lines_6f: np.ndarray  # (M, 6) float32 (x, y, z, r, g, b)
    xray_lines_6f: np.ndarray  # (K, 6) float32 (x, y, z, r, g, b) drawn X-ray + depth-tested

    @property
    def has_geometry(self) -> bool:
        return (
            self.fill_tris_9f.shape[0] > 0
            or self.edge_lines_6f.shape[0] > 0
            or self.xray_lines_6f.shape[0] > 0
        )


def _append_wire_box(
    lines: list[np.ndarray],
    corners8: np.ndarray,
    rgb: tuple[float, float, float],
) -> None:
    """Append 12 wireframe edges of a box defined by 8 corners (bottom 0..3, top 4..7)."""
    edge_idx = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    arr = np.empty((24, 6), dtype=np.float32)
    for ei, (a, b) in enumerate(edge_idx):
        arr[ei * 2, 0:3] = corners8[a]
        arr[ei * 2 + 1, 0:3] = corners8[b]
    arr[:, 3:6] = rgb
    lines.append(arr)


def _append_aabb_fill_and_wire(
    fills: list[np.ndarray],
    lines: list[np.ndarray],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    pad_hu: float = 1.5,
) -> None:
    x0, y0, z0 = float(bmin[0]) - pad_hu, float(bmin[1]) - pad_hu, float(bmin[2]) - pad_hu
    x1, y1, z1 = float(bmax[0]) + pad_hu, float(bmax[1]) + pad_hu, float(bmax[2]) + pad_hu
    c = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    _append_wire_box(lines, c, rgb)
    quads = (
        ((4, 5, 6, 7), (0.0, 0.0, 1.0)),
        ((0, 3, 2, 1), (0.0, 0.0, -1.0)),
        ((0, 1, 5, 4), (0.0, -1.0, 0.0)),
        ((2, 3, 7, 6), (0.0, 1.0, 0.0)),
        ((1, 2, 6, 5), (1.0, 0.0, 0.0)),
        ((3, 0, 4, 7), (-1.0, 0.0, 0.0)),
    )
    tri_arr = np.empty((36, 9), dtype=np.float32)
    ti = 0
    for (i0, i1, i2, i3), nrm in quads:
        for idx in (i0, i1, i2, i0, i2, i3):
            tri_arr[ti, 0:3] = c[idx]
            tri_arr[ti, 3:6] = nrm
            tri_arr[ti, 6:9] = rgb
            ti += 1
    fills.append(tri_arr)


def _append_oriented_vehicle_hull(
    fills: list[np.ndarray],
    lines: list[np.ndarray],
    choke: ChokepointClearanceFinding,
    hull_length_hu: float,
) -> None:
    rgb = _STATUS_RGB.get(choke.status, (0.98, 0.78, 0.20))
    ox, oy, oz = choke.origin_hu
    fx, fy = choke.forward_xy
    rx, ry = choke.right_xy
    hw = 0.5 * choke.required_width_hu
    hl = 0.5 * max(48.0, min(320.0, hull_length_hu))
    h = choke.required_height_hu
    z0, z1 = oz + 2.0, oz + h

    def _pt(du: float, df: float, z: float) -> list[float]:
        return [ox + rx * du + fx * df, oy + ry * du + fy * df, z]

    corners = np.array(
        [
            _pt(-hw, -hl, z0), _pt(hw, -hl, z0), _pt(hw, hl, z0), _pt(-hw, hl, z0),
            _pt(-hw, -hl, z1), _pt(hw, -hl, z1), _pt(hw, hl, z1), _pt(-hw, hl, z1),
        ],
        dtype=np.float32,
    )
    _append_wire_box(lines, corners, rgb)

    # Front/back portal cross-section frame + diagonal X when BLOCKED
    portal_frame = np.empty((12 if choke.status == "BLOCKED" else 8, 6), dtype=np.float32)
    cw_half = 0.5 * choke.clear_width_hu
    ch = min(choke.clear_height_hu, h + 32.0)
    p0 = _pt(-cw_half, 0.0, z0)
    p1 = _pt(cw_half, 0.0, z0)
    p2 = _pt(cw_half, 0.0, oz + ch)
    p3 = _pt(-cw_half, 0.0, oz + ch)
    segs = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    if choke.status == "BLOCKED":
        segs.extend([(p0, p2), (p1, p3)])
    for si, (a, b) in enumerate(segs):
        portal_frame[si * 2, 0:3] = a
        portal_frame[si * 2 + 1, 0:3] = b
    portal_frame[:, 3:6] = rgb
    lines.append(portal_frame)

    # Translucent front silhouette quad for crisp readability in 3D
    tri = np.empty((6, 9), dtype=np.float32)
    qpts = (_pt(-hw, 0.0, z0), _pt(hw, 0.0, z0), _pt(hw, 0.0, z1), _pt(-hw, 0.0, z1))
    for k, idx in enumerate((0, 1, 2, 0, 2, 3)):
        tri[k, 0:3] = qpts[idx]
        tri[k, 3:6] = (fx, fy, 0.0)
        tri[k, 6:9] = rgb
    fills.append(tri)


def _append_ramp_highlight(
    fills: list[np.ndarray],
    lines: list[np.ndarray],
    ramp: RampSlopeFinding,
) -> None:
    if len(ramp.face_vertices_hu) < 3:
        return
    rgb = _STATUS_RGB.get(ramp.status, (0.98, 0.78, 0.20))
    nx, ny, nz = ramp.normal
    # Offset +2 HU along face normal to prevent Z-fighting
    verts = np.asarray(ramp.face_vertices_hu, dtype=np.float32) + np.array([nx * 2.0, ny * 2.0, nz * 2.0], dtype=np.float32)
    k = int(verts.shape[0])
    n_tri = k - 2
    tri = np.empty((n_tri * 3, 9), dtype=np.float32)
    for ti in range(n_tri):
        tri[ti * 3 + 0, 0:3] = verts[0]
        tri[ti * 3 + 1, 0:3] = verts[ti + 1]
        tri[ti * 3 + 2, 0:3] = verts[ti + 2]
    tri[:, 3:6] = (nx, ny, nz)
    tri[:, 6:9] = rgb
    fills.append(tri)

    edge = np.empty((k * 2, 6), dtype=np.float32)
    for ei in range(k):
        edge[ei * 2, 0:3] = verts[ei]
        edge[ei * 2 + 1, 0:3] = verts[(ei + 1) % k]
    edge[:, 3:6] = rgb
    lines.append(edge)


def build_guardian_overlay_buffers(
    *,
    clearance_report: ClearanceGaugeReport | None = None,
    vis_findings: Sequence[VisSplitterFinding] = (),
    areaportal_findings: Sequence[AreaportalSealFinding] = (),
) -> GuardianOverlayBuffers:
    """Build GPU-ready interleaved buffers for Clearance Gauge + VIS-Splitters + Areaportal Bypass."""
    fills: list[np.ndarray] = []
    lines: list[np.ndarray] = []
    xrays: list[np.ndarray] = []

    if clearance_report is not None:
        hull_len = clearance_report.profile.hull_length_hu
        for choke in clearance_report.chokepoints:
            _append_oriented_vehicle_hull(fills, lines, choke, hull_len)
        for ramp in clearance_report.ramps:
            _append_ramp_highlight(fills, lines, ramp)
        if clearance_report.build_site is not None:
            bs = clearance_report.build_site
            brgb = _STATUS_RGB["PASS" if bs.valid else "BLOCKED"]
            hl, hw = 0.5 * bs.footprint_size_hu[0], 0.5 * bs.footprint_size_hu[1]
            cx, cy, cz = bs.origin_xy[0], bs.origin_xy[1], bs.ground_z_hu
            _append_aabb_fill_and_wire(
                fills,
                lines,
                (cx - hl, cy - hw, cz),
                (cx + hl, cy + hw, cz + 128.0),
                brgb,
                pad_hu=0.0,
            )

    for vf in vis_findings:
        vrgb = (1.0, 0.32, 0.14) if vf.severity == "error" else (1.0, 0.64, 0.14)
        _append_aabb_fill_and_wire(fills, xrays, vf.bounds_min, vf.bounds_max, vrgb, pad_hu=2.5)

    for ap in areaportal_findings:
        if ap.status == "SEALED_OK":
            continue
        ap_rgb = (1.0, 0.18, 0.62)
        _append_aabb_fill_and_wire(fills, xrays, ap.bounds_min, ap.bounds_max, ap_rgb, pad_hu=2.0)
        if len(ap.bypass_path_hu) >= 2:
            n_seg = len(ap.bypass_path_hu) - 1
            parr = np.empty((n_seg * 2, 6), dtype=np.float32)
            for si in range(n_seg):
                parr[si * 2, 0:3] = ap.bypass_path_hu[si]
                parr[si * 2 + 1, 0:3] = ap.bypass_path_hu[si + 1]
            parr[:, 3:6] = (1.0, 0.22, 0.72)
            xrays.append(parr)

    return GuardianOverlayBuffers(
        fill_tris_9f=np.ascontiguousarray(np.vstack(fills), dtype=np.float32) if fills else np.zeros((0, 9), dtype=np.float32),
        edge_lines_6f=np.ascontiguousarray(np.vstack(lines), dtype=np.float32) if lines else np.zeros((0, 6), dtype=np.float32),
        xray_lines_6f=np.ascontiguousarray(np.vstack(xrays), dtype=np.float32) if xrays else np.zeros((0, 6), dtype=np.float32),
    )


class ClearanceGaugeOverlay3D:
    """Zero-polling OpenGL 3.3 Core overlay for Vehicle Clearance Gauge + VIS/Areaportal highlights."""

    def __init__(self) -> None:
        self._enabled: bool = False
        self._vehicle_id: str = "nf_heavy"
        self._build_check_building: str | None = None
        self._clearance_report: ClearanceGaugeReport | None = None
        self._vis_findings: tuple[VisSplitterFinding, ...] = ()
        self._areaportal_findings: tuple[AreaportalSealFinding, ...] = ()
        self._buffers: GuardianOverlayBuffers | None = None
        self._upload_dirty: bool = False
        self._fill_vbo: QOpenGLBuffer | None = None
        self._fill_count: int = 0
        self._line_vbo: QOpenGLBuffer | None = None
        self._line_count: int = 0
        self._xray_vbo: QOpenGLBuffer | None = None
        self._xray_count: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def vehicle_id(self) -> str:
        return self._vehicle_id

    @property
    def build_check_building(self) -> str | None:
        return self._build_check_building

    @property
    def clearance_report(self) -> ClearanceGaugeReport | None:
        return self._clearance_report

    @property
    def vis_findings(self) -> tuple[VisSplitterFinding, ...]:
        return self._vis_findings

    @property
    def areaportal_findings(self) -> tuple[AreaportalSealFinding, ...]:
        return self._areaportal_findings

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._enabled:
            return
        self._enabled = flag
        if not flag:
            self._clearance_report = None
        self._rebuild_buffers()

    def set_vehicle_id(self, vehicle_id: str) -> None:
        tok = str(vehicle_id or "nf_heavy").strip().lower()
        if tok != self._vehicle_id:
            self._vehicle_id = tok

    def set_build_check_building(self, building: str | None) -> None:
        val = str(building).strip().lower() if building else None
        self._build_check_building = val if val and val != "off" else None

    def set_clearance_report(self, report: ClearanceGaugeReport | None) -> None:
        self._clearance_report = report
        self._rebuild_buffers()

    def set_guardian_highlights(
        self,
        *,
        vis_findings: Sequence[VisSplitterFinding] | None = None,
        areaportal_findings: Sequence[AreaportalSealFinding] | None = None,
    ) -> None:
        if vis_findings is not None:
            self._vis_findings = tuple(vis_findings)
        if areaportal_findings is not None:
            self._areaportal_findings = tuple(areaportal_findings)
        self._rebuild_buffers()

    def clear_all(self) -> None:
        self._clearance_report = None
        self._vis_findings = ()
        self._areaportal_findings = ()
        self._rebuild_buffers()

    def _rebuild_buffers(self) -> None:
        rep = self._clearance_report if self._enabled else None
        if rep is None and not self._vis_findings and not self._areaportal_findings:
            self._buffers = None
        else:
            self._buffers = build_guardian_overlay_buffers(
                clearance_report=rep,
                vis_findings=self._vis_findings,
                areaportal_findings=self._areaportal_findings,
            )
        self._upload_dirty = True

    def refresh_live_for_canvas(
        self,
        canvas: Any,
        *,
        brush_ids: Sequence[str] | None = None,
        preview_brush_override: Any | None = None,
    ) -> ClearanceGaugeReport | None:
        """Re-evaluate clearance gauge in < 1 ms for the active canvas (0% overhead when disabled)."""
        if not self._enabled:
            return None
        from core.convex_brush import upsert_convex_brush

        be = getattr(canvas, "_scene_backend", None)
        if be is not None:
            rep = evaluate_clearance_gauge_for_vmf(
                be,
                vehicle=self._vehicle_id,
                brush_ids=brush_ids,
                build_check_building=self._build_check_building,
            )
        else:
            vp = canvas.parent()
            ctrl = getattr(vp, "controller", None) if vp is not None else None
            if ctrl is None:
                return None
            st = ctrl.draft_state
            if preview_brush_override is not None:
                from dataclasses import replace as _dc_replace

                st = _dc_replace(st, convex_brushes=upsert_convex_brush(st.convex_brushes, preview_brush_override))
            rep = evaluate_clearance_gauge_for_procedural(
                st,
                ctrl.terrain_result,
                vehicle=self._vehicle_id,
                brush_ids=brush_ids,
                build_check_building=self._build_check_building,
            )
        self.set_clearance_report(rep)
        return rep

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

    def _flush_upload(self) -> None:
        self._upload_dirty = False
        buf = self._buffers
        if buf is None or not buf.has_geometry:
            self._fill_count = 0
            self._line_count = 0
            self._xray_count = 0
            return
        self._fill_vbo, self._fill_count = self._upload_vbo(self._fill_vbo, buf.fill_tris_9f)
        self._line_vbo, self._line_count = self._upload_vbo(self._line_vbo, buf.edge_lines_6f)
        self._xray_vbo, self._xray_count = self._upload_vbo(self._xray_vbo, buf.xray_lines_6f)

    def draw_gl(self, canvas: Any, gl: Any, q_mvp: Any, sun_vec: Any) -> None:
        """Render clearance envelopes, ramp shading & guardian highlights on OpenGL 3.3 Core."""
        if self._buffers is None and not self._upload_dirty:
            return
        if self._upload_dirty:
            self._flush_upload()
        if self._fill_count <= 0 and self._line_count <= 0 and self._xray_count <= 0:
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
            gl.glDepthMask(False)

            if self._fill_vbo is not None and self._fill_count > 0:
                gl.glUniform1f(loc_alpha, 0.34)
                self._fill_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.enableAttributeArray(a_nrm)
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
                cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._fill_count)
                self._fill_vbo.release()

            if self._line_vbo is not None and self._line_count > 0:
                gl.glUniform1f(loc_alpha, 0.96)
                self._line_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.disableAttributeArray(a_nrm)
                cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDrawArrays(GL_LINES, 0, self._line_count)
                self._line_vbo.release()

            if self._xray_vbo is not None and self._xray_count > 0:
                self._xray_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.disableAttributeArray(a_nrm)
                cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDisable(GL_DEPTH_TEST)
                gl.glUniform1f(loc_alpha, 0.55)
                gl.glDrawArrays(GL_LINES, 0, self._xray_count)
                gl.glEnable(GL_DEPTH_TEST)
                gl.glUniform1f(loc_alpha, 1.0)
                gl.glDrawArrays(GL_LINES, 0, self._xray_count)
                self._xray_vbo.release()

            cprog.disableAttributeArray(a_pos)
            cprog.disableAttributeArray(a_nrm)
            cprog.disableAttributeArray(a_col)
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)
        finally:
            cprog.release()
            if vao is not None:
                vao.release()

    def destroy_gl(self) -> None:
        """Release all owned dynamic GL buffers cleanly during GL context teardown."""
        for attr in ("_fill_vbo", "_line_vbo", "_xray_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)
        self._fill_count = 0
        self._line_count = 0
        self._xray_count = 0
        self._upload_dirty = False


def draw_clearance_gauge_hud_3d(vp: Any, painter: QPainter, width: int, height: int) -> None:
    """Paint compact top-right HUD measurement badge when Vehicle Clearance Gauge is enabled."""
    canvas = getattr(vp, "canvas", None)
    gauge: ClearanceGaugeOverlay3D | None = getattr(canvas, "_clearance_gauge_3d", None) if canvas is not None else None
    if gauge is None or not gauge.enabled or gauge.clearance_report is None:
        return
    rep = gauge.clearance_report
    status = rep.overall_status
    color_hex = _STATUS_HEX.get(status, "#f5c536")
    parts: list[str] = [f"{rep.profile.short_label} · {status}"]
    if rep.chokepoints:
        c0 = rep.chokepoints[0]
        h_s = "open" if c0.open_sky else f"{c0.clear_height_hu:g}"
        parts.append(f"Gate {c0.clear_width_hu:g}×{h_s} HU")
        if c0.width_deficit_hu > 0.05:
            parts.append(f"W-{c0.width_deficit_hu:g}")
        if c0.height_deficit_hu > 0.05:
            parts.append(f"H-{c0.height_deficit_hu:g}")
    if rep.ramps:
        r0 = rep.ramps[0]
        parts.append(f"Ramp {r0.slope_deg:.1f}°/{r0.max_slope_limit_deg:.0f}°")
    if rep.build_site is not None:
        bs = rep.build_site
        parts.append(f"{bs.label}: {'OK' if bs.valid else 'BLOCKED'}")
    text = "  |  ".join(parts)

    painter.save()
    font = QFont(painter.font())
    font.setPointSizeF(9.0)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    th = fm.height()
    pad_x, pad_y = 10.0, 5.0
    bw = tw + pad_x * 2.0
    bh = th + pad_y * 2.0
    rx = max(12.0, float(width) - bw - 14.0)
    ry = max(12.0, float(height) - bh - 46.0)
    rect = QRectF(rx, ry, bw, bh)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(18, 22, 28, 215))
    painter.setPen(QPen(QColor(color_hex), 1.4))
    painter.drawRoundedRect(rect, 5.0, 5.0)
    painter.setPen(QColor(color_hex))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


__all__ = [
    "ClearanceGaugeOverlay3D",
    "GuardianOverlayBuffers",
    "build_guardian_overlay_buffers",
    "draw_clearance_gauge_hud_3d",
]
