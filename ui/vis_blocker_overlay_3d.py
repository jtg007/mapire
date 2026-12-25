"""3D debug overlay mesh & OpenGL 3.3 renderer for buried VVIS mountain cores & horizontal hint plane.

Reads the exact retained ``ProjectState`` and ``TerrainResult`` via
:func:`source.export.plan_preview_vis_optimization` (``Preview = Export``) so mappers can
inspect how high the buried ``tools/toolsnodraw`` mountain cores and horizontal
``tools/toolshint`` plane sit inside their mountains before running VBSP/VVIS.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core import ProjectState, TerrainResult
from source.export import plan_preview_vis_optimization
from source.vis_optimization import VisBoxSpec, VisOptimizationPlan

_EMPTY_VERTS = np.zeros((0, 7), dtype=np.float32)

_VIS_OVERLAY_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uMVP;
uniform float uZScale;
uniform float uAlphaScale;
out vec4 vColor;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    gl_Position = uMVP * vec4(p, 1.0);
    vColor = vec4(aColor.rgb, aColor.a * uAlphaScale);
}
"""

_VIS_OVERLAY_FRAG = """#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""


@dataclass(frozen=True)
class VisBlockerOverlayMesh:
    """Interleaved ``(N, 7)`` float32 ``(x, y, z, r, g, b, a)`` buffers for VIS debug rendering."""

    fill_vertices: np.ndarray
    line_vertices: np.ndarray
    hint_fill_vertices: np.ndarray
    hint_line_vertices: np.ndarray
    blocker_count: int = 0
    hint_plane_z_hu: float | None = None
    max_blocker_top_z_hu: float | None = None
    min_clearance_hu: float | None = None

    @property
    def has_geometry(self) -> bool:
        return (
            self.fill_vertices.shape[0] > 0
            or self.line_vertices.shape[0] > 0
            or self.hint_fill_vertices.shape[0] > 0
            or self.hint_line_vertices.shape[0] > 0
        )


def _append_box_geometry(
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    box: VisBoxSpec,
    *,
    base_rgb: tuple[float, float, float],
    fill_alpha: float,
    line_rgba: tuple[float, float, float, float],
) -> None:
    x0, x1 = float(box.min_x_hu), float(box.max_x_hu)
    y0, y1 = float(box.min_y_hu), float(box.max_y_hu)
    z0, z1 = float(box.min_z_hu), float(box.max_z_hu)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return

    r, g, b = base_rgb
    # Subtle per-face shading so nested stepped AABB tiers read clearly in 3D.
    faces = (
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), 1.00),  # +Z top
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), 0.58),  # -Z bottom
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), 0.82),  # -Y south
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), 0.74),  # +Y north
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), 0.88),  # +X east
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), 0.68),  # -X west
    )
    for (p0, p1, p2, p3), shade in faces:
        cr, cg, cb = min(1.0, r * shade), min(1.0, g * shade), min(1.0, b * shade)
        for pt in (p0, p1, p2, p0, p2, p3):
            fill_out.append((pt[0], pt[1], pt[2], cr, cg, cb, fill_alpha))

    lr, lg, lb, la = line_rgba
    edges = (
        ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x0, y1, z0)), ((x0, y1, z0), (x0, y0, z0)),
        ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)),
        ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)),
        ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1)),
    )
    for a, b_pt in edges:
        line_out.append((a[0], a[1], a[2], lr, lg, lb, la))
        line_out.append((b_pt[0], b_pt[1], b_pt[2], lr, lg, lb, la))


def _append_hint_plane_geometry(
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    hint_box: VisBoxSpec,
    *,
    grid_step_hu: float = 2048.0,
) -> None:
    x0, x1 = float(hint_box.min_x_hu), float(hint_box.max_x_hu)
    y0, y1 = float(hint_box.min_y_hu), float(hint_box.max_y_hu)
    z = float(hint_box.min_z_hu)
    if x1 <= x0 or y1 <= y0:
        return

    # Subtle translucent cyan sheet at the exact horizontal toolshint cut plane Z.
    fr, fg, fb, fa = (0.14, 0.80, 0.96, 0.14)
    p0, p1, p2, p3 = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    for pt in (p0, p1, p2, p0, p2, p3):
        fill_out.append((pt[0], pt[1], pt[2], fr, fg, fb, fa))

    lr, lg, lb, la = (0.24, 0.92, 1.0, 0.62)
    step = max(512.0, float(grid_step_hu))
    # Perimeter outline + coarse interior grid lines so the cut height reads clearly across valleys.
    gx_start = math.ceil(x0 / step) * step
    gx = gx_start
    while gx < x1 - 1.0:
        line_out.append((gx, y0, z, lr, lg, lb, la * 0.65))
        line_out.append((gx, y1, z, lr, lg, lb, la * 0.65))
        gx += step
    gy_start = math.ceil(y0 / step) * step
    gy = gy_start
    while gy < y1 - 1.0:
        line_out.append((x0, gy, z, lr, lg, lb, la * 0.65))
        line_out.append((x1, gy, z, lr, lg, lb, la * 0.65))
        gy += step
    for a, b_pt in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
        line_out.append((a[0], a[1], a[2], lr, lg, lb, la))
        line_out.append((b_pt[0], b_pt[1], b_pt[2], lr, lg, lb, la))


def build_vis_blocker_overlay_mesh_from_plan(
    plan: VisOptimizationPlan | None,
    *,
    include_hint_plane: bool = True,
) -> VisBlockerOverlayMesh:
    """Convert a :class:`VisOptimizationPlan` into translucent 3D debug geometry buffers."""

    if plan is None or (not plan.blockers and (not include_hint_plane or not plan.hint_brushes)):
        return VisBlockerOverlayMesh(_EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS)

    fill_rows: list[tuple[float, float, float, float, float, float, float]] = []
    line_rows: list[tuple[float, float, float, float, float, float, float]] = []
    hint_fill_rows: list[tuple[float, float, float, float, float, float, float]] = []
    hint_line_rows: list[tuple[float, float, float, float, float, float, float]] = []

    for blocker in plan.blockers:
        _append_box_geometry(
            fill_rows,
            line_rows,
            blocker,
            base_rgb=(1.0, 0.56, 0.12),
            fill_alpha=0.34,
            line_rgba=(1.0, 0.78, 0.24, 0.88),
        )
    if include_hint_plane:
        for hint in plan.hint_brushes:
            _append_hint_plane_geometry(hint_fill_rows, hint_line_rows, hint)

    max_top = max((float(b.max_z_hu) for b in plan.blockers), default=None)
    return VisBlockerOverlayMesh(
        fill_vertices=np.asarray(fill_rows, dtype=np.float32) if fill_rows else _EMPTY_VERTS,
        line_vertices=np.asarray(line_rows, dtype=np.float32) if line_rows else _EMPTY_VERTS,
        hint_fill_vertices=np.asarray(hint_fill_rows, dtype=np.float32) if hint_fill_rows else _EMPTY_VERTS,
        hint_line_vertices=np.asarray(hint_line_rows, dtype=np.float32) if hint_line_rows else _EMPTY_VERTS,
        blocker_count=len(plan.blockers),
        hint_plane_z_hu=plan.hint_plane_z_hu if include_hint_plane else None,
        max_blocker_top_z_hu=max_top,
        min_clearance_hu=plan.min_blocker_clearance_hu,
    )


def build_vis_blocker_overlay_mesh(
    state: ProjectState,
    terrain: TerrainResult | None,
    *,
    include_hint_plane: bool = True,
) -> VisBlockerOverlayMesh:
    """Build exact ``Preview = Export`` buried VIS blocker + horizontal hint plane 3D overlay."""

    if terrain is None:
        return VisBlockerOverlayMesh(_EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS)
    plan = plan_preview_vis_optimization(state, terrain, include_hint_plane=include_hint_plane)
    return build_vis_blocker_overlay_mesh_from_plan(plan, include_hint_plane=include_hint_plane)


class VisBlockerOverlayRenderer:
    """Self-contained OpenGL 3.3 Core renderer for the 3D ``VIS Blockers`` overlay."""

    def __init__(self) -> None:
        self._scene_key: tuple[object, ...] | None = None
        self._mesh: VisBlockerOverlayMesh | None = None
        self._upload_dirty: bool = False
        self._prog: Any = None
        self._vbos: dict[str, tuple[Any, int]] = {}

    @property
    def mesh(self) -> VisBlockerOverlayMesh | None:
        return self._mesh

    def clear(self) -> None:
        self._scene_key = None
        self._mesh = None
        self._upload_dirty = True

    def sync_scene(
        self,
        state: ProjectState | None,
        terrain: TerrainResult | None,
        *,
        visible: bool,
    ) -> None:
        """Lazily build or invalidate the cached overlay mesh (zero CPU cost while toggled off)."""

        if state is None or terrain is None:
            self.clear()
            return
        key = (
            id(terrain),
            len(state.structures),
            tuple((s.structure_id, s.x, s.y, s.height_hu, s.z_offset_hu) for s in state.structures),
            tuple(
                (
                    m.instance_id,
                    m.asset_id,
                    m.x,
                    m.y,
                    m.z_offset_hu,
                    m.yaw_degrees,
                    float(getattr(m, "scale", 1.0)),
                    m.emit_vis_blockers,
                )
                for m in state.mprefab_instances
            ),
            tuple((d.asset_id, len(d.vis_blockers)) for d in state.mprefab_definitions),
            state.export_disp_power,
            float(state.export_tile_width_hu),
            float(state.export_brush_depth_hu),
            bool(state.enable_terrain_vis_blockers),
        )
        if not visible:
            if key != self._scene_key:
                self._scene_key = None
                self._mesh = None
                self._upload_dirty = True
            return
        if key == self._scene_key and self._mesh is not None:
            return
        self._scene_key = key
        try:
            self._mesh = build_vis_blocker_overlay_mesh(state, terrain, include_hint_plane=True)
        except Exception:
            self._mesh = VisBlockerOverlayMesh(_EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS)
        self._upload_dirty = True

    def _ensure_program(self) -> bool:
        if self._prog is not None:
            return True
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VIS_OVERLAY_VERT):
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _VIS_OVERLAY_FRAG):
            return False
        if not prog.link():
            return False
        self._prog = prog
        return True

    def _upload_buffers(self) -> None:
        from PySide6.QtOpenGL import QOpenGLBuffer

        self._upload_dirty = False
        mesh = self._mesh
        arrays = (
            ("fill", mesh.fill_vertices if mesh is not None else _EMPTY_VERTS),
            ("line", mesh.line_vertices if mesh is not None else _EMPTY_VERTS),
            ("hint_fill", mesh.hint_fill_vertices if mesh is not None else _EMPTY_VERTS),
            ("hint_line", mesh.hint_line_vertices if mesh is not None else _EMPTY_VERTS),
        )
        for name, arr in arrays:
            count = int(arr.shape[0])
            if count <= 0:
                if name in self._vbos:
                    self._vbos[name] = (self._vbos[name][0], 0)
                continue
            data = np.ascontiguousarray(arr, dtype=np.float32)
            vbo = self._vbos[name][0] if name in self._vbos else None
            if vbo is None:
                vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                vbo.create()
            vbo.bind()
            vbo.allocate(data.tobytes(), data.nbytes)
            vbo.release()
            self._vbos[name] = (vbo, count)

    def _draw_vbo(self, gl: Any, name: str, prim: int, *, alpha_scale: float) -> None:
        entry = self._vbos.get(name)
        if not entry or entry[1] <= 0 or self._prog is None:
            return
        vbo, count = entry
        gl.glUniform1f(self._prog.uniformLocation("uAlphaScale"), float(alpha_scale))
        vbo.bind()
        stride = 7 * 4
        a_pos = self._prog.attributeLocation("aPos")
        a_col = self._prog.attributeLocation("aColor")
        self._prog.enableAttributeArray(a_pos)
        self._prog.enableAttributeArray(a_col)
        self._prog.setAttributeBuffer(a_pos, 0x1406, 0, 3, stride)  # GL_FLOAT = 0x1406
        self._prog.setAttributeBuffer(a_col, 0x1406, 12, 4, stride)
        gl.glDrawArrays(prim, 0, count)
        self._prog.disableAttributeArray(a_pos)
        self._prog.disableAttributeArray(a_col)
        vbo.release()

    def paint(self, gl: Any, q_mvp: Any, z_scale: float) -> None:
        """Render buried mountain VIS cores (X-ray + depth-tested) and horizontal hint plane."""

        if self._mesh is None or not self._mesh.has_geometry:
            return
        if not self._ensure_program():
            return
        if self._upload_dirty:
            self._upload_buffers()

        GL_BLEND = 0x0BE2
        GL_SRC_ALPHA = 0x0302
        GL_ONE_MINUS_SRC_ALPHA = 0x0303
        GL_CULL_FACE = 0x0B44
        GL_DEPTH_TEST = 0x0B71
        GL_TRIANGLES = 0x0004
        GL_LINES = 0x0001

        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(False)
        gl.glDisable(GL_CULL_FACE)

        self._prog.bind()
        self._prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(self._prog.uniformLocation("uZScale"), float(z_scale))

        # Pass 1 (X-ray through terrain skin): buried toolsnodraw mountain cores stay visible inside peaks.
        gl.glDisable(GL_DEPTH_TEST)
        self._draw_vbo(gl, "fill", GL_TRIANGLES, alpha_scale=0.52)
        self._draw_vbo(gl, "line", GL_LINES, alpha_scale=0.55)

        # Pass 2 (Depth-tested): crisp highlight on exposed faces + horizontal toolshint cut plane.
        gl.glEnable(GL_DEPTH_TEST)
        self._draw_vbo(gl, "fill", GL_TRIANGLES, alpha_scale=0.75)
        self._draw_vbo(gl, "line", GL_LINES, alpha_scale=0.95)
        self._draw_vbo(gl, "hint_fill", GL_TRIANGLES, alpha_scale=1.0)
        self._draw_vbo(gl, "hint_line", GL_LINES, alpha_scale=1.0)

        self._prog.release()
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)

    def destroy(self) -> None:
        for vbo, _count in self._vbos.values():
            vbo.destroy()
        self._vbos.clear()
        self._prog = None


__all__ = [
    "VisBlockerOverlayMesh",
    "VisBlockerOverlayRenderer",
    "build_vis_blocker_overlay_mesh",
    "build_vis_blocker_overlay_mesh_from_plan",
]
