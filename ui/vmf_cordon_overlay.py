"""AAA 2D & OpenGL 3.3 Core 3D draggable Cordon-Box overlay renderer & drag controller.

Renders the persisted Region-Compile :class:`core.scene.VmfCordonBox`:
- 2D ``MapEditor``: subtle exterior slate vignette, double-stroke architectural amber dashed
  frame, crisp corner L-ticks, 8 interactive resize handles (4 corners + 4 edges), and a
  floating dark-glass dimension pill (``CORDON · W × D × H HU``).
- 3D ``TerrainViewport3D``: translucent amber Fresnel-calm wall tint, crisp 3D corner brackets
  and box wireframe, plus 6 interactive diamond face handles (``±X``, ``±Y``, ``±Z``) that
  resize directly in 3D space snapped to the 64 HU Source grid.

Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram

from core import Point2D
from core.scene import (
    CordonHandleKind,
    VmfCordonBox,
    cordon_2d_handles,
    cordon_3d_face_handles,
    drag_cordon_handle_2d,
    drag_cordon_handle_3d,
    hit_test_cordon_handle_2d,
    hit_test_cordon_handle_3d,
)

from .gl_scene_3d import GL_BLEND, GL_CULL_FACE, GL_DEPTH_TEST, GL_FLOAT, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_TRIANGLES
from .vmf_picking_3d import ray_world_from_canvas

GL_LINES = 0x0001

_EMPTY = np.zeros((0, 7), dtype=np.float32)

_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uMVP;
uniform float uZScale;
out vec4 vColor;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    gl_Position = uMVP * vec4(p, 1.0);
    vColor = aColor;
}
"""

_FRAG_SRC = """#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""


def cursor_for_cordon_handle_2d(handle: CordonHandleKind | None) -> Qt.CursorShape:
    if handle in ("min_x", "max_x"):
        return Qt.CursorShape.SizeHorCursor
    if handle in ("min_y", "max_y"):
        return Qt.CursorShape.SizeVerCursor
    if handle in ("min_x_min_y", "max_x_max_y"):
        return Qt.CursorShape.SizeBDiagCursor
    if handle in ("max_x_min_y", "min_x_max_y"):
        return Qt.CursorShape.SizeFDiagCursor
    if handle == "move":
        return Qt.CursorShape.SizeAllCursor
    return Qt.CursorShape.ArrowCursor


# ------------------------------------------------------------------ 2D Renderer & Drag Controller


def draw_vmf_cordon_2d(
    painter: QPainter,
    transform: Any,
    cordon: VmfCordonBox | None,
    *,
    hovered_handle: CordonHandleKind | None = None,
    active_handle: CordonHandleKind | None = None,
    canvas_width: int = 0,
    canvas_height: int = 0,
) -> None:
    """Draw the Region-Compile Cordon Box with subtle exterior dimming, amber frame & handles."""
    if cordon is None or not cordon.enabled:
        return
    x0, y0, _z0 = cordon.min_xyz
    x1, y1, _z1 = cordon.max_xyz
    p_bl = transform.world_to_screen(Point2D(x0, y0))
    p_tr = transform.world_to_screen(Point2D(x1, y1))
    left = min(float(p_bl.x), float(p_tr.x))
    right = max(float(p_bl.x), float(p_tr.x))
    top = min(float(p_bl.y), float(p_tr.y))
    bottom = max(float(p_bl.y), float(p_tr.y))
    box = QRectF(left, top, max(4.0, right - left), max(4.0, bottom - top))

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # 1) Subtle exterior studio vignette outside the cordon slice (non-overlapping 4 strips)
    w_px = float(canvas_width) if canvas_width > 0 else max(right + 200.0, 2000.0)
    h_px = float(canvas_height) if canvas_height > 0 else max(bottom + 200.0, 2000.0)
    dim = QColor(10, 14, 20, 82)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(dim))
    if top > 0.0:
        painter.drawRect(QRectF(0.0, 0.0, w_px, top))
    if bottom < h_px:
        painter.drawRect(QRectF(0.0, bottom, w_px, max(0.0, h_px - bottom)))
    if left > 0.0:
        painter.drawRect(QRectF(0.0, max(0.0, top), left, max(0.0, min(h_px, bottom) - max(0.0, top))))
    if right < w_px:
        painter.drawRect(QRectF(right, max(0.0, top), max(0.0, w_px - right), max(0.0, min(h_px, bottom) - max(0.0, top))))

    # 2) Double-stroke architectural amber frame (dark halo + vibrant dashed amber)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    halo_pen = QPen(QColor(12, 16, 22, 210), 4.2)
    painter.setPen(halo_pen)
    painter.drawRect(box)

    amber = QColor("#fde047") if active_handle is not None else QColor("#fbbf24")
    dash_pen = QPen(amber, 2.0, Qt.PenStyle.DashLine)
    dash_pen.setDashPattern([7.0, 4.0])
    painter.setPen(dash_pen)
    painter.drawRect(box)

    # 3) Crisp corner L-brackets
    tick = min(18.0, box.width() * 0.18, box.height() * 0.18)
    bracket_pen = QPen(QColor("#fef08a"), 2.4)
    painter.setPen(bracket_pen)
    for cx, cy, sx, sy in (
        (box.left(), box.top(), 1.0, 1.0),
        (box.right(), box.top(), -1.0, 1.0),
        (box.right(), box.bottom(), -1.0, -1.0),
        (box.left(), box.bottom(), 1.0, -1.0),
    ):
        painter.drawLine(QPointF(cx, cy), QPointF(cx + sx * tick, cy))
        painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * tick))

    # 4) 8 Interactive square resize handles (4 corners + 4 edges)
    for key, (hx, hy) in cordon_2d_handles(cordon).items():
        sp = transform.world_to_screen(Point2D(hx, hy))
        is_act = active_handle == key
        is_hov = hovered_handle == key
        half = 5.5 if (is_act or is_hov) else 4.2
        fill_col = QColor("#fef08a") if is_act else (QColor("#38bdf8") if is_hov else QColor("#f59e0b"))
        painter.setPen(QPen(QColor("#0f172a"), 1.6))
        painter.setBrush(QBrush(fill_col))
        painter.drawRect(QRectF(sp.x - half, sp.y - half, half * 2.0, half * 2.0))

    # 5) Sleek dark-glass dimension pill anchored at top-left of box
    label = f"CORDON  {cordon.width_hu:.0f} × {cordon.depth_hu:.0f} × {cordon.height_hu:.0f} HU"
    font = QFont("Sans", 8)
    font.setBold(True)
    painter.setFont(font)
    fm = painter.fontMetrics()
    pill_w = fm.horizontalAdvance(label) + 16.0
    pill_h = fm.height() + 6.0
    pill_x = max(8.0, box.left() + 6.0)
    pill_y = max(8.0, box.top() - pill_h - 6.0) if box.top() > pill_h + 14.0 else (box.top() + 8.0)
    pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
    painter.setPen(QPen(QColor(251, 191, 36, 180), 1.0))
    painter.setBrush(QBrush(QColor(15, 20, 28, 215)))
    painter.drawRoundedRect(pill_rect, 5.0, 5.0)
    painter.setPen(QColor("#fde68a"))
    painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

    painter.restore()


@dataclass
class VmfCordonDrag2DController:
    """Interactive 2D handle hover & resize drag state for ``MapEditor``."""

    cordon: VmfCordonBox | None = None
    hovered_handle: CordonHandleKind | None = None
    active_handle: CordonHandleKind | None = None
    drag_base: VmfCordonBox | None = None
    drag_start_xy: tuple[float, float] | None = None
    drag_latest: VmfCordonBox | None = None

    @property
    def is_dragging(self) -> bool:
        return self.active_handle is not None and self.drag_base is not None

    def set_cordon(self, cordon: VmfCordonBox | None) -> None:
        self.cordon = cordon
        if cordon is None or not cordon.enabled:
            self.cancel()

    def cancel(self) -> None:
        if self.drag_base is not None:
            self.cordon = self.drag_base
        self.active_handle = None
        self.drag_base = None
        self.drag_start_xy = None
        self.drag_latest = None
        self.hovered_handle = None

    def _radius_hu(self, transform: Any) -> float:
        scale = max(1e-5, float(getattr(transform, "scale", 0.05)))
        return max(32.0, min(512.0, 12.0 / scale))

    def try_begin_press(self, world: Point2D, transform: Any) -> bool:
        if self.cordon is None or not self.cordon.enabled:
            return False
        hit = hit_test_cordon_handle_2d(
            self.cordon, float(world.x), float(world.y), handle_radius_hu=self._radius_hu(transform)
        )
        if hit is None:
            return False
        self.active_handle = hit
        self.hovered_handle = hit
        self.drag_base = self.cordon
        self.drag_start_xy = (float(world.x), float(world.y))
        self.drag_latest = self.cordon
        return True

    def handle_move(self, world: Point2D, transform: Any) -> tuple[bool, VmfCordonBox | None, Qt.CursorShape | None]:
        """Return ``(consumed, updated_cordon_preview, cursor_override)``."""
        if self.is_dragging and self.drag_base is not None and self.drag_start_xy is not None and self.active_handle is not None:
            nxt = drag_cordon_handle_2d(
                self.drag_base, self.active_handle, self.drag_start_xy, (float(world.x), float(world.y))
            )
            changed = nxt != self.drag_latest
            self.drag_latest = nxt
            self.cordon = nxt
            return True, (nxt if changed else None), cursor_for_cordon_handle_2d(self.active_handle)
        if self.cordon is None or not self.cordon.enabled:
            self.hovered_handle = None
            return False, None, None
        hit = hit_test_cordon_handle_2d(
            self.cordon, float(world.x), float(world.y), handle_radius_hu=self._radius_hu(transform)
        )
        self.hovered_handle = hit
        return False, None, (cursor_for_cordon_handle_2d(hit) if hit is not None else None)

    def handle_release(self) -> VmfCordonBox | None:
        if not self.is_dragging:
            return None
        final = self.drag_latest or self.drag_base
        self.active_handle = None
        self.drag_base = None
        self.drag_start_xy = None
        self.drag_latest = None
        return final


# ------------------------------------------------------------------ 3D OpenGL Renderer & Drag Controller


def _append_shaded_box_rgba(
    rows: list[tuple[float, float, float, float, float, float, float]],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    rgb: tuple[float, float, float],
    alpha: float,
) -> None:
    """Append a directionally shaded 12-triangle solid studio bar to *rows*."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    r, g, b = rgb
    shaded_faces = (
        (1.06, ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
        (0.58, ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))),
        (0.78, ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
        (0.92, ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))),
        (0.74, ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))),
        (0.88, ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))),
    )
    for k, (p0, p1, p2, p3) in shaded_faces:
        cr, cg, cb = min(1.0, r * k), min(1.0, g * k), min(1.0, b * k)
        for pt in (p0, p1, p2, p0, p2, p3):
            rows.append((pt[0], pt[1], pt[2], cr, cg, cb, alpha))


def _build_cordon_3d_buffers(
    cordon: VmfCordonBox | None,
    *,
    hovered_handle: CordonHandleKind | None = None,
    active_handle: CordonHandleKind | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(solid_tris, translucent_wall_tris, anchor_lines)`` ``(N, 7)`` float32 buffers."""
    if cordon is None or not cordon.enabled:
        return _EMPTY, _EMPTY, _EMPTY
    x0, y0, z0 = cordon.min_xyz
    x1, y1, z1 = cordon.max_xyz
    solid_rows: list[tuple[float, float, float, float, float, float, float]] = []
    wall_rows: list[tuple[float, float, float, float, float, float, float]] = []
    line_rows: list[tuple[float, float, float, float, float, float, float]] = []

    span = max(cordon.width_hu, cordon.depth_hu, cordon.height_hu)
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)

    # 1) Ultra-calm translucent amber wall tint; active/hovered face gently illuminates
    ar, ag, ab = (0.98, 0.76, 0.18)
    wall_defs = (
        ("max_z", ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), 0.028),
        ("min_z", ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), 0.028),
        ("min_y", ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), 0.044),
        ("max_y", ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), 0.044),
        ("max_x", ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), 0.044),
        ("min_x", ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), 0.044),
    )
    for key, (p0, p1, p2, p3), base_a in wall_defs:
        hi = active_handle == key or hovered_handle == key
        alpha = 0.12 if hi else base_a
        wr, wg, wb = (1.0, 0.88, 0.36) if active_handle == key else (ar, ag, ab)
        for pt in (p0, p1, p2, p0, p2, p3):
            wall_rows.append((pt[0], pt[1], pt[2], wr, wg, wb, alpha))

    # 2) Crisp 3D architectural perimeter edge beams + reinforced golden corner L-brackets
    beam_r = max(3.0, min(7.5, span * 0.0020))
    edge_rgb = (1.0, 0.90, 0.40) if active_handle is not None else (0.98, 0.76, 0.22)
    for zy in (z0, z1):
        _append_shaded_box_rgba(solid_rows, (x0, y0 - beam_r, zy - beam_r), (x1, y0 + beam_r, zy + beam_r), edge_rgb, 0.92)
        _append_shaded_box_rgba(solid_rows, (x0, y1 - beam_r, zy - beam_r), (x1, y1 + beam_r, zy + beam_r), edge_rgb, 0.92)
        _append_shaded_box_rgba(solid_rows, (x0 - beam_r, y0, zy - beam_r), (x0 + beam_r, y1, zy + beam_r), edge_rgb, 0.92)
        _append_shaded_box_rgba(solid_rows, (x1 - beam_r, y0, zy - beam_r), (x1 + beam_r, y1, zy + beam_r), edge_rgb, 0.92)
    for sx in (x0, x1):
        for sy in (y0, y1):
            _append_shaded_box_rgba(solid_rows, (sx - beam_r, sy - beam_r, z0), (sx + beam_r, sy + beam_r, z1), edge_rgb, 0.92)

    br = beam_r * 1.75
    arm_x = max(48.0, min(180.0, cordon.width_hu * 0.11))
    arm_y = max(48.0, min(180.0, cordon.depth_hu * 0.11))
    arm_z = max(48.0, min(180.0, cordon.height_hu * 0.14))
    corner_rgb = (1.0, 0.91, 0.42)
    for sx_i, sx in ((1, x0), (-1, x1)):
        for sy_i, sy in ((1, y0), (-1, y1)):
            for sz_i, sz in ((1, z0), (-1, z1)):
                xa0, xa1 = (sx - br, sx + arm_x) if sx_i > 0 else (sx - arm_x, sx + br)
                ya0, ya1 = (sy - br, sy + arm_y) if sy_i > 0 else (sy - arm_y, sy + br)
                za0, za1 = (sz - br, sz + arm_z) if sz_i > 0 else (sz - arm_z, sz + br)
                _append_shaded_box_rgba(solid_rows, (xa0, sy - br, sz - br), (xa1, sy + br, sz + br), corner_rgb, 1.0)
                _append_shaded_box_rgba(solid_rows, (sx - br, ya0, sz - br), (sx + br, ya1, sz + br), corner_rgb, 1.0)
                _append_shaded_box_rgba(solid_rows, (sx - br, sy - br, za0), (sx + br, sy + br, za1), corner_rgb, 1.0)

    # 3) 6 directionally shaded 3D faceted octahedron face handles + subtle face crosshair anchors
    hr = max(22.0, min(52.0, span * 0.015))
    key_l = np.array((0.44, 0.56, 0.70), dtype=np.float64)
    key_l /= float(np.linalg.norm(key_l))
    anchor_segments: dict[str, tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]] = {
        "min_x": (((x0, y0, cz), (x0, y1, cz)), ((x0, cy, z0), (x0, cy, z1))),
        "max_x": (((x1, y0, cz), (x1, y1, cz)), ((x1, cy, z0), (x1, cy, z1))),
        "min_y": (((x0, y0, cz), (x1, y0, cz)), ((cx, y0, z0), (cx, y0, z1))),
        "max_y": (((x0, y1, cz), (x1, y1, cz)), ((cx, y1, z0), (cx, y1, z1))),
        "min_z": (((x0, cy, z0), (x1, cy, z0)), ((cx, y0, z0), (cx, y1, z0))),
        "max_z": (((x0, cy, z1), (x1, cy, z1)), ((cx, y0, z1), (cx, y1, z1))),
    }
    for key, (hx, hy, hz) in cordon_3d_face_handles(cordon).items():
        is_act = active_handle == key
        is_hov = hovered_handle == key
        r_cur = hr * (1.26 if (is_act or is_hov) else 1.0)
        br_c, bg_c, bb_c = (
            (1.0, 0.94, 0.46)
            if is_act
            else ((0.28, 0.84, 1.0) if is_hov else (0.98, 0.72, 0.20))
        )
        # Subtle face-crosshair anchoring each face handle to its face borders
        la = 0.72 if (is_act or is_hov) else 0.34
        for a, b in anchor_segments.get(key, ()):
            line_rows.append((a[0], a[1], a[2], br_c, bg_c, bb_c, la))
            line_rows.append((b[0], b[1], b[2], br_c, bg_c, bb_c, la))

        px_p, px_n = (hx + r_cur, hy, hz), (hx - r_cur, hy, hz)
        py_p, py_n = (hx, hy + r_cur, hz), (hx, hy - r_cur, hz)
        pz_p, pz_n = (hx, hy, hz + r_cur), (hx, hy, hz - r_cur)
        octa_tris = (
            (pz_p, px_p, py_p), (pz_p, py_p, px_n), (pz_p, px_n, py_n), (pz_p, py_n, px_p),
            (pz_n, py_p, px_p), (pz_n, px_n, py_p), (pz_n, py_n, px_n), (pz_n, px_p, py_n),
        )
        for p0, p1, p2 in octa_tris:
            e1 = np.array((p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]), dtype=np.float64)
            e2 = np.array((p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]), dtype=np.float64)
            nrm = np.cross(e1, e2)
            nlen = float(np.linalg.norm(nrm))
            ndot = float(np.dot(nrm / nlen, key_l)) if nlen > 1e-8 else 0.5
            shade = 0.56 + 0.48 * max(0.0, ndot) + 0.12 * max(0.0, -ndot)
            cr, cg, cb = min(1.0, br_c * shade), min(1.0, bg_c * shade), min(1.0, bb_c * shade)
            for pt in (p0, p1, p2):
                solid_rows.append((pt[0], pt[1], pt[2], cr, cg, cb, 1.0))

    solid_arr = np.asarray(solid_rows, dtype=np.float32) if solid_rows else _EMPTY
    wall_arr = np.asarray(wall_rows, dtype=np.float32) if wall_rows else _EMPTY
    line_arr = np.asarray(line_rows, dtype=np.float32) if line_rows else _EMPTY
    return solid_arr, wall_arr, line_arr


class VmfCordonOverlay3DRenderer:
    """OpenGL 3.3 Core Cordon-Box overlay renderer + 3D face-handle resize controller."""

    def __init__(self) -> None:
        self._cordon: VmfCordonBox | None = None
        self._hovered_handle: CordonHandleKind | None = None
        self._active_handle: CordonHandleKind | None = None
        self._drag_base: VmfCordonBox | None = None
        self._drag_start_ray: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self._drag_latest: VmfCordonBox | None = None
        self._solid_data: np.ndarray = _EMPTY
        self._fill_data: np.ndarray = _EMPTY
        self._line_data: np.ndarray = _EMPTY
        self._dirty: bool = False
        self._prog: QOpenGLShaderProgram | None = None
        self._solid_vbo: QOpenGLBuffer | None = None
        self._fill_vbo: QOpenGLBuffer | None = None
        self._line_vbo: QOpenGLBuffer | None = None
        self._solid_count: int = 0
        self._fill_count: int = 0
        self._line_count: int = 0

    @property
    def is_dragging(self) -> bool:
        return self._active_handle is not None and self._drag_base is not None

    def set_cordon(self, cordon: VmfCordonBox | None) -> None:
        self._cordon = cordon
        if cordon is None or not cordon.enabled:
            self.cancel_drag()
        self._rebuild_cpu()

    def clear(self) -> None:
        self._cordon = None
        self.cancel_drag()
        self._solid_data = _EMPTY
        self._fill_data = _EMPTY
        self._line_data = _EMPTY
        self._dirty = True

    def cancel_drag(self) -> None:
        if self._drag_base is not None:
            self._cordon = self._drag_base
        self._active_handle = None
        self._drag_base = None
        self._drag_start_ray = None
        self._drag_latest = None
        self._hovered_handle = None
        self._rebuild_cpu()

    def _rebuild_cpu(self) -> None:
        self._solid_data, self._fill_data, self._line_data = _build_cordon_3d_buffers(
            self._cordon,
            hovered_handle=self._hovered_handle,
            active_handle=self._active_handle,
        )
        self._dirty = True

    def _ray_unscaled(self, canvas: Any, pos: QPointF) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        return ray_world_from_canvas(canvas, pos, unscale_z=True, require_sized=True)

    def _pick_radius_hu(self, canvas: Any) -> float:
        dist = float(getattr(canvas.camera, "distance_hu", 2400.0))
        return max(80.0, min(280.0, dist * 0.055))

    def handle_hover_3d(self, canvas: Any, pos: QPointF) -> bool:
        if self._cordon is None or not self._cordon.enabled:
            return False
        ray = self._ray_unscaled(canvas, pos)
        hit = (
            hit_test_cordon_handle_3d(self._cordon, ray[0], ray[1], handle_radius_hu=self._pick_radius_hu(canvas))
            if ray is not None
            else None
        )
        if hit != self._hovered_handle:
            self._hovered_handle = hit
            self._rebuild_cpu()
            canvas._mark_dirty_and_update()
        return hit is not None

    def try_begin_drag_3d(self, canvas: Any, pos: QPointF) -> bool:
        if self._cordon is None or not self._cordon.enabled:
            return False
        ray = self._ray_unscaled(canvas, pos)
        if ray is None:
            return False
        hit = hit_test_cordon_handle_3d(self._cordon, ray[0], ray[1], handle_radius_hu=self._pick_radius_hu(canvas))
        if hit is None:
            return False
        self._active_handle = hit
        self._hovered_handle = hit
        self._drag_base = self._cordon
        self._drag_start_ray = ray
        self._drag_latest = self._cordon
        self._rebuild_cpu()
        canvas._mark_dirty_and_update()
        return True

    def handle_move_3d(self, canvas: Any, pos: QPointF) -> bool:
        if not self.is_dragging or self._drag_base is None or self._drag_start_ray is None or self._active_handle is None:
            return False
        ray = self._ray_unscaled(canvas, pos)
        if ray is None:
            return True
        nxt = drag_cordon_handle_3d(
            self._drag_base,
            self._active_handle,
            self._drag_start_ray[0],
            self._drag_start_ray[1],
            ray[0],
            ray[1],
        )
        if nxt != self._drag_latest:
            self._drag_latest = nxt
            self._cordon = nxt
            self._rebuild_cpu()
            canvas.vmf_cordon_changed.emit(nxt, False)
            canvas._mark_dirty_and_update()
        return True

    def handle_release_3d(self, canvas: Any) -> bool:
        if not self.is_dragging:
            return False
        final = self._drag_latest or self._drag_base
        self._active_handle = None
        self._drag_base = None
        self._drag_start_ray = None
        self._drag_latest = None
        self._rebuild_cpu()
        if final is not None:
            canvas.vmf_cordon_changed.emit(final, True)
        canvas._mark_dirty_and_update()
        return True

    def _ensure_gl(self) -> bool:
        if self._prog is None:
            prog = QOpenGLShaderProgram()
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERT_SRC):
                return False
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SRC):
                return False
            if not prog.link():
                return False
            self._prog = prog
        if self._dirty:
            self._solid_count = self._upload_vbo("_solid_vbo", self._solid_data)
            self._fill_count = self._upload_vbo("_fill_vbo", self._fill_data)
            self._line_count = self._upload_vbo("_line_vbo", self._line_data)
            self._dirty = False
        return self._solid_count > 0 or self._fill_count > 0 or self._line_count > 0

    def _upload_vbo(self, attr: str, arr: np.ndarray) -> int:
        vbo: QOpenGLBuffer | None = getattr(self, attr)
        if arr.shape[0] <= 0:
            return 0
        if vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            setattr(self, attr, vbo)
        raw = np.ascontiguousarray(arr, dtype=np.float32)
        vbo.bind()
        vbo.allocate(raw.tobytes(), raw.nbytes)
        vbo.release()
        return int(raw.shape[0])

    def paint(self, gl: Any, q_mvp: Any, z_scale: float) -> None:
        if self._cordon is None or not self._cordon.enabled:
            return
        if not self._ensure_gl() or self._prog is None:
            return
        prog = self._prog
        prog.bind()
        prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(prog.uniformLocation("uZScale"), float(z_scale))
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDisable(GL_CULL_FACE)
        stride = 7 * 4
        # Pass 1: Solid shaded beams, corner L-brackets & faceted octahedron handles (depth-written)
        if self._solid_vbo is not None and self._solid_count > 0:
            gl.glDepthMask(True)
            self._solid_vbo.bind()
            prog.enableAttributeArray(0)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 4, stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._solid_count)
            prog.disableAttributeArray(0)
            prog.disableAttributeArray(1)
            self._solid_vbo.release()
        # Pass 2: Subtle face crosshair anchors & ultra-calm translucent amber walls (depth-mask off)
        gl.glDepthMask(False)
        if self._line_vbo is not None and self._line_count > 0:
            self._line_vbo.bind()
            prog.enableAttributeArray(0)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 4, stride)
            gl.glDrawArrays(GL_LINES, 0, self._line_count)
            prog.disableAttributeArray(0)
            prog.disableAttributeArray(1)
            self._line_vbo.release()
        if self._fill_vbo is not None and self._fill_count > 0:
            self._fill_vbo.bind()
            prog.enableAttributeArray(0)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(1, GL_FLOAT, 12, 4, stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._fill_count)
            prog.disableAttributeArray(0)
            prog.disableAttributeArray(1)
            self._fill_vbo.release()
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
        prog.release()

    def destroy(self) -> None:
        for attr in ("_solid_vbo", "_fill_vbo", "_line_vbo"):
            vbo: QOpenGLBuffer | None = getattr(self, attr)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)
        self._prog = None
        self._solid_count = 0
        self._fill_count = 0
        self._line_count = 0


__all__ = [
    "VmfCordonDrag2DController",
    "VmfCordonOverlay3DRenderer",
    "cursor_for_cordon_handle_2d",
    "draw_vmf_cordon_2d",
]
