"""Zero-VBO-rebuild OpenGL 3.3 live collision ghost renderer and hover/drag controller.

Uploads ONE static unit wireframe hull VBO once per GL context lifetime and updates ONLY
shader uniforms (``uOrigin``, ``uHalfSize``, ``uYawRad``, ``uColor``) on every
``mouseMoveEvent`` so 3D hover/drag stays silky at high FPS with zero per-frame GPU buffer
allocations.

Strictly enforces target-raycast vs. physical-hull separation:
- Target raycast uses :func:`pick_vmf_surface_hit_3d` (respects Z-Cutaway & Quick-Hide).
- Physical hull check uses :func:`evaluate_vmf_entity_placement_hull` (checks full unfiltered
  ``TriangleBVH`` & physical volumes, ignoring Quick-Hide and Z-Cutaway).

Boundary rules: zero ``source.*`` imports, zero ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram

from core.empires_build_rules import EmpiresBuildContext
from core.scene.vmf_collision_ghost import (
    CollisionGhostEvaluation,
    evaluate_vmf_entity_placement_hull,
)

from .gl_scene_3d import GL_FLOAT
from .tools import EditorTool
from .vmf_picking_3d import pick_vmf_surface_hit_3d

GL_LINES: int = 0x0001

_GHOST_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 aUnitPos;
uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uOrigin;
uniform vec3 uHalfSize;
uniform float uYawRad;

void main() {
    float c = cos(uYawRad);
    float s = sin(uYawRad);
    vec2 localXY = vec2(aUnitPos.x * uHalfSize.x, aUnitPos.y * uHalfSize.y);
    vec2 rotXY = vec2(localXY.x * c - localXY.y * s, localXY.x * s + localXY.y * c);
    vec3 worldPos = vec3(
        uOrigin.x + rotXY.x,
        uOrigin.y + rotXY.y,
        (uOrigin.z + aUnitPos.z * uHalfSize.z) * uZScale
    );
    gl_Position = uMVP * vec4(worldPos, 1.0);
}
"""

_GHOST_FRAG_SRC = """#version 330 core
uniform vec3 uColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(uColor, 0.96);
}
"""


def _build_unit_hull_lines() -> np.ndarray:
    """Static unit wireframe box ``[-1..1, -1..1, 0..1]`` + base X + forward arrow (+X)."""
    segs = (
        # Bottom rectangle (z = 0)
        ((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0)),
        ((1.0, -1.0, 0.0), (1.0, 1.0, 0.0)),
        ((1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)),
        ((-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)),
        # Top rectangle (z = 1)
        ((-1.0, -1.0, 1.0), (1.0, -1.0, 1.0)),
        ((1.0, -1.0, 1.0), (1.0, 1.0, 1.0)),
        ((1.0, 1.0, 1.0), (-1.0, 1.0, 1.0)),
        ((-1.0, 1.0, 1.0), (-1.0, -1.0, 1.0)),
        # 4 vertical corners
        ((-1.0, -1.0, 0.0), (-1.0, -1.0, 1.0)),
        ((1.0, -1.0, 0.0), (1.0, -1.0, 1.0)),
        ((1.0, 1.0, 0.0), (1.0, 1.0, 1.0)),
        ((-1.0, 1.0, 0.0), (-1.0, 1.0, 1.0)),
        # Base diagonal cross
        ((-1.0, -1.0, 0.02), (1.0, 1.0, 0.02)),
        ((1.0, -1.0, 0.02), (-1.0, 1.0, 0.02)),
        # Forward facing arrow (+X) at mid-low height
        ((0.0, 0.0, 0.25), (1.45, 0.0, 0.25)),
        ((1.45, 0.0, 0.25), (1.12, 0.24, 0.25)),
        ((1.45, 0.0, 0.25), (1.12, -0.24, 0.25)),
    )
    arr = np.empty((len(segs) * 2, 3), dtype=np.float32)
    idx = 0
    for a, b in segs:
        arr[idx] = a
        arr[idx + 1] = b
        idx += 2
    return arr


_UNIT_HULL_VERTS: np.ndarray = _build_unit_hull_lines()


class CollisionGhostRenderer3D:
    """Static-VBO uniform-driven OpenGL 3.3 wireframe ghost + 2D cursor reason HUD."""

    def __init__(self) -> None:
        self._prog: QOpenGLShaderProgram | None = None
        self._vbo: QOpenGLBuffer | None = None
        self._vertex_count: int = 0
        self._vbo_upload_count: int = 0
        self._evaluation: CollisionGhostEvaluation | None = None
        self._cursor_pos: QPointF | None = None
        self._last_surface_hit: Any = None
        self._last_cursor_pos: QPointF | None = None
        self._build_ctx_key: tuple[int, int, int] | None = None
        self._build_ctx: EmpiresBuildContext | None = None

    @property
    def evaluation(self) -> CollisionGhostEvaluation | None:
        return self._evaluation

    @property
    def vbo_upload_count(self) -> int:
        return self._vbo_upload_count

    def set_evaluation(
        self,
        evaluation: CollisionGhostEvaluation | None,
        *,
        cursor_pos: QPointF | None = None,
        surface_hit: Any = None,
    ) -> None:
        """Update uniform state ONLY — strictly ZERO OpenGL buffer allocations or rebuilds."""
        self._evaluation = evaluation
        self._cursor_pos = cursor_pos
        if cursor_pos is not None:
            self._last_cursor_pos = cursor_pos
        if surface_hit is not None:
            self._last_surface_hit = surface_hit

    def remember_hover_anchor(self, surface_hit: Any, cursor_pos: QPointF | None) -> None:
        """Remember the last 3D surface hover hit for live option-strip preview refreshes."""
        if surface_hit is not None:
            self._last_surface_hit = surface_hit
        if cursor_pos is not None:
            self._last_cursor_pos = cursor_pos

    def clear(self, *, preserve_anchor: bool = False) -> None:
        self._evaluation = None
        self._cursor_pos = None
        if not preserve_anchor:
            self._last_surface_hit = None
            self._last_cursor_pos = None

    def cached_build_context(self, backend: Any) -> EmpiresBuildContext:
        key = (
            id(backend),
            int(backend.objects.overlay_revision),
            int(backend.surface.terrain_revision),
        )
        if self._build_ctx is not None and self._build_ctx_key == key:
            return self._build_ctx
        self._build_ctx = EmpiresBuildContext(None, None, scene_backend=backend)
        self._build_ctx_key = key
        return self._build_ctx

    def invalidate_cache(self) -> None:
        self._build_ctx = None
        self._build_ctx_key = None
        self._last_surface_hit = None
        self._last_cursor_pos = None

    def _ensure_gl(self) -> bool:
        if self._prog is not None and self._vbo is not None:
            return True
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _GHOST_VERT_SRC):
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _GHOST_FRAG_SRC):
            return False
        if not prog.link():
            return False
        vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
        if not vbo.create():
            return False
        vbo.bind()
        vbo.allocate(_UNIT_HULL_VERTS.tobytes(), _UNIT_HULL_VERTS.nbytes)
        vbo.release()
        self._prog = prog
        self._vbo = vbo
        self._vertex_count = int(_UNIT_HULL_VERTS.shape[0])
        self._vbo_upload_count += 1
        return True

    def draw_gl(self, gl: Any, q_mvp: Any, z_scale: float) -> None:
        """Render active wireframe collision hull via per-frame uniforms (0 VBO allocations)."""
        ev = self._evaluation
        if ev is None:
            return
        if not self._ensure_gl():
            return
        assert self._prog is not None and self._vbo is not None
        prog = self._prog
        prog.bind()
        prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(prog.uniformLocation("uZScale"), float(z_scale))
        prog.setUniformValue("uOrigin", QVector3D(*ev.origin_xyz))
        prog.setUniformValue(
            "uHalfSize",
            QVector3D(float(ev.half_extents_xy[0]), float(ev.half_extents_xy[1]), float(ev.height_hu)),
        )
        gl.glUniform1f(prog.uniformLocation("uYawRad"), math.radians(float(ev.yaw_degrees)))
        prog.setUniformValue("uColor", QVector3D(*ev.color_rgb))
        self._vbo.bind()
        prog.enableAttributeArray(0)
        prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 12)
        gl.glLineWidth(2.0)
        gl.glDrawArrays(GL_LINES, 0, self._vertex_count)
        gl.glLineWidth(1.0)
        prog.disableAttributeArray(0)
        self._vbo.release()
        prog.release()

    def draw_hud_2d(self, painter: QPainter, canvas: Any) -> None:
        """Draw crisp green/red placement status pill next to cursor during hover or drag."""
        ev = self._evaluation
        pos = self._cursor_pos
        if ev is None or pos is None:
            return
        prefix = "✓ " if ev.ok else "✗ "
        text = f"{prefix}{ev.reason}"
        painter.save()
        font = QFont(painter.font())
        font.setPointSize(9)
        font.setBold(not ev.ok)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text) + 16
        th = fm.height() + 10
        x = min(max(8.0, float(pos.x()) + 16.0), max(8.0, float(canvas.width()) - tw - 8.0))
        y = min(max(8.0, float(pos.y()) + 18.0), max(8.0, float(canvas.height()) - th - 8.0))
        rect = QRectF(x, y, tw, th)
        bg = QColor(18, 42, 26, 224) if ev.ok else QColor(62, 18, 18, 232)
        border = QColor(56, 228, 112, 230) if ev.ok else QColor(246, 78, 70, 240)
        fg = QColor(214, 250, 224) if ev.ok else QColor(255, 224, 220)
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.2))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(fg)
        painter.drawText(rect.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()

    def destroy(self) -> None:
        if self._vbo is not None:
            self._vbo.destroy()
            self._vbo = None
        if self._prog is not None:
            self._prog.deleteLater()
            self._prog = None
        self._vertex_count = 0
        self.clear()
        self.invalidate_cache()


def _resolve_vmf_options_strip(canvas: Any) -> Any | None:
    parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
    bar = getattr(parent, "tool_options_bar", None) if parent is not None else None
    return getattr(bar, "vmf_options_strip", None) if bar is not None else None


def _resolve_active_catalog_subject(canvas: Any) -> tuple[str, str, tuple[float, float, float] | None] | None:
    """Return ``(classname, display_name, half_extents_xyz)`` for active VMF placement tool, or None."""
    strip = _resolve_vmf_options_strip(canvas)
    if strip is None or getattr(strip, "prop_mode", "single") != "single":
        return None
    entry = strip.active_catalog_entry()
    if entry is None:
        return None
    cname = str(getattr(entry, "classname", "") or "").strip()
    if not cname:
        return None
    label = str(getattr(entry, "label", "") or getattr(entry, "display_name", "") or cname)
    return (cname, label, None)


def update_vmf_collision_ghost_3d(
    canvas: Any,
    pos: QPointF,
    *,
    drag_object_id: str | None = None,
    surface_hit: Any = None,
) -> CollisionGhostEvaluation | None:
    """Evaluate & update ``canvas._collision_ghost_3d`` on hover/drag with ZERO GL buffer rebuilds."""
    renderer: CollisionGhostRenderer3D | None = getattr(canvas, "_collision_ghost_3d", None)
    if renderer is None:
        return None
    be = getattr(canvas, "_scene_backend", None)
    if be is None or be.capabilities.supports_procedural_generation:
        renderer.clear()
        return None

    classname = ""
    label = ""
    yaw_deg = 0.0
    z_offset_hu = 0.0
    half_extents: tuple[float, float, float] | None = None
    ignore_oid: str | None = None

    if drag_object_id is not None:
        obj = be.objects.get(drag_object_id)
        if obj is None:
            renderer.clear()
            return None
        classname = str(obj.classname or "")
        label = str(obj.label or classname)
        yaw_deg = float(obj.angles[1]) if len(obj.angles) >= 2 else 0.0
        if obj.bounds_min is not None and obj.bounds_max is not None:
            half_extents = (
                0.5 * abs(float(obj.bounds_max[0]) - float(obj.bounds_min[0])),
                0.5 * abs(float(obj.bounds_max[1]) - float(obj.bounds_min[1])),
                0.5 * abs(float(obj.bounds_max[2]) - float(obj.bounds_min[2])),
            )
        ignore_oid = drag_object_id
    elif canvas._edit_tool is EditorTool.PROP:
        subj = _resolve_active_catalog_subject(canvas)
        if subj is None:
            renderer.clear(preserve_anchor=(surface_hit is not None or renderer._last_surface_hit is not None))
            if surface_hit is not None:
                renderer.remember_hover_anchor(surface_hit, pos)
            return None
        classname, label, half_extents = subj
        strip = _resolve_vmf_options_strip(canvas)
        if strip is not None:
            yaw_deg = float(getattr(strip, "prop_yaw_degrees", 0.0))
            z_offset_hu = float(getattr(strip, "prop_z_offset_hu", 0.0))
            if classname.strip().lower() == "prop_static":
                p_scale = float(getattr(strip, "prop_scale", 1.0))
                if abs(p_scale - 1.0) >= 1e-6:
                    from core.scene.vmf_collision_ghost import resolve_entity_footprint_half_extents
                    hx, hy, hz = half_extents if half_extents is not None else resolve_entity_footprint_half_extents(classname)
                    half_extents = (hx * p_scale, hy * p_scale, hz * p_scale)
    else:
        renderer.clear()
        return None

    # Target raycast respects Z-Cutaway & Quick-Hide so mappers can aim into interiors.
    hit = surface_hit if surface_hit is not None else pick_vmf_surface_hit_3d(canvas, pos)
    if hit is None:
        renderer.clear()
        return None
    origin_xyz = (float(hit.x), float(hit.y), float(hit.z) + z_offset_hu)

    # Physical hull check ALWAYS evaluates against the FULL unfiltered TriangleBVH!
    build_ctx = renderer.cached_build_context(be) if classname.lower().startswith("emp_building") else None
    ev = evaluate_vmf_entity_placement_hull(
        be,
        classname,
        origin_xyz,
        yaw_degrees=yaw_deg,
        half_extents_xyz=half_extents,
        ignore_object_id=ignore_oid,
        build_context=build_ctx,
        label=label,
    )
    renderer.set_evaluation(ev, cursor_pos=pos, surface_hit=hit)
    if hasattr(canvas, "_mark_dirty_and_update"):
        canvas._mark_dirty_and_update()
    else:
        canvas.update()
    return ev


class _AnchorPoint:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


def refresh_vmf_tool_options_preview_3d(viewport: Any) -> bool:
    """Refresh active 3D VMF placement ghosts & preview meshes when ``VmfToolOptionsStrip`` changes."""
    canvas = getattr(viewport, "canvas", None)
    if canvas is None:
        return False
    be = getattr(canvas, "_scene_backend", None)
    if be is None or be.capabilities.supports_procedural_generation:
        return False

    bar = getattr(viewport, "tool_options_bar", None)
    strip = getattr(bar, "vmf_options_strip", None) if bar is not None else None
    if strip is None:
        return False

    tool = getattr(canvas, "_edit_tool", EditorTool.SELECT)
    if tool is EditorTool.PROP:
        mp_bridge = getattr(canvas, "_mprefab_3d", None)
        if mp_bridge is not None and mp_bridge.is_placing:
            return False
        renderer: CollisionGhostRenderer3D | None = getattr(canvas, "_collision_ghost_3d", None)
        if strip.prop_mode == "single":
            canvas.set_tool_overlay_mesh(None)
            if renderer is not None:
                anchor_hit = renderer._last_surface_hit
                if anchor_hit is None and getattr(canvas, "_vmf_hover_xyz", None) is not None:
                    hx, hy, hz = canvas._vmf_hover_xyz
                    anchor_hit = _AnchorPoint(hx, hy, hz)
                if anchor_hit is not None:
                    anchor_pos = renderer._last_cursor_pos or QPointF(canvas.width() * 0.5, canvas.height() * 0.5)
                    update_vmf_collision_ghost_3d(canvas, anchor_pos, surface_hit=anchor_hit)
                else:
                    had_eval = renderer._evaluation is not None
                    renderer.clear(preserve_anchor=True)
                    if had_eval:
                        canvas.update()
        else:
            if renderer is not None:
                renderer.clear(preserve_anchor=True)
            canvas._update_vmf_brush_overlay()
            if hasattr(canvas, "_mark_dirty_and_update"):
                canvas._mark_dirty_and_update()
            else:
                canvas.update()
        viewport.context_changed.emit()
        return True

    if tool is EditorTool.STRUCTURE:
        canvas._update_vmf_brush_overlay()
        if hasattr(canvas, "_mark_dirty_and_update"):
            canvas._mark_dirty_and_update()
        else:
            canvas.update()
        viewport.context_changed.emit()
        return True

    if tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
        viewport._refresh_tool_overlay()
        viewport.context_changed.emit()
        return True

    return False


__all__ = [
    "CollisionGhostRenderer3D",
    "refresh_vmf_tool_options_preview_3d",
    "update_vmf_collision_ghost_3d",
]
