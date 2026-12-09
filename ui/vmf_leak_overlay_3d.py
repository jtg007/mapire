"""3D OpenGL 3.3 Core renderer for VBSP ``.lin`` leak pointfiles & live VMF atmosphere sync (VMF 2a + 2c).

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/viewport_3d.py`` at 0 net line growth
by encapsulating:
1. Pure-NumPy leak polyline + entity/void-breach marker mesh builder (:func:`build_vmf_leak_overlay_mesh`).
2. Self-contained 2-pass X-ray + depth-tested OpenGL 3.3 renderer (:class:`VmfLeakOverlayRenderer`).
3. Live VMF atmosphere synchronization (:func:`apply_vmf_atmosphere_to_canvas`) applying
   ``overlay.world_overrides`` directly to sun direction/color, ambient, and fog uniforms.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core.scene import VmfLeakPointfile, VmfOverlaySceneBackend, resolve_vmf_atmosphere

_EMPTY_VERTS = np.zeros((0, 7), dtype=np.float32)

_LEAK_OVERLAY_VERT = """#version 330 core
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

_LEAK_OVERLAY_FRAG = """#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""


@dataclass(frozen=True)
class VmfLeakOverlayMesh:
    """Interleaved ``(N, 7)`` float32 ``(x, y, z, r, g, b, a)`` GPU buffers for a ``.lin`` leak."""

    line_vertices: np.ndarray
    marker_fill_vertices: np.ndarray
    marker_line_vertices: np.ndarray
    point_count: int = 0
    segment_count: int = 0
    total_length_hu: float = 0.0

    @property
    def has_geometry(self) -> bool:
        return (
            self.line_vertices.shape[0] > 0
            or self.marker_fill_vertices.shape[0] > 0
            or self.marker_line_vertices.shape[0] > 0
        )


def _append_octahedron(
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    center: tuple[float, float, float],
    radius_hu: float,
    *,
    fill_rgb: tuple[float, float, float],
    fill_alpha: float,
    line_rgba: tuple[float, float, float, float],
) -> None:
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r = max(12.0, float(radius_hu))
    top = (cx, cy, cz + r * 1.35)
    bot = (cx, cy, cz - r * 1.35)
    px = (cx + r, cy, cz)
    nx = (cx - r, cy, cz)
    py = (cx, cy + r, cz)
    ny = (cx, cy - r, cz)

    fr, fg, fb = fill_rgb
    faces = (
        (top, px, py, 1.0),
        (top, py, nx, 0.86),
        (top, nx, ny, 0.78),
        (top, ny, px, 0.92),
        (bot, py, px, 0.70),
        (bot, nx, py, 0.62),
        (bot, ny, nx, 0.56),
        (bot, px, ny, 0.66),
    )
    for a, b, c, shade in faces:
        cr, cg, cb = min(1.0, fr * shade), min(1.0, fg * shade), min(1.0, fb * shade)
        for pt in (a, b, c):
            fill_out.append((pt[0], pt[1], pt[2], cr, cg, cb, fill_alpha))

    lr, lg, lb, la = line_rgba
    edges = (
        (top, px), (top, py), (top, nx), (top, ny),
        (bot, px), (bot, py), (bot, nx), (bot, ny),
        (px, py), (py, nx), (nx, ny), (ny, px),
    )
    for a, b in edges:
        line_out.append((a[0], a[1], a[2], lr, lg, lb, la))
        line_out.append((b[0], b[1], b[2], lr, lg, lb, la))

    # Ground-to-marker crosshair axes so exact origin reads cleanly from any camera angle
    axis = r * 1.9
    for a, b in (
        ((cx - axis, cy, cz), (cx + axis, cy, cz)),
        ((cx, cy - axis, cz), (cx, cy + axis, cz)),
        ((cx, cy, cz - axis), (cx, cy, cz + axis)),
    ):
        line_out.append((a[0], a[1], a[2], lr, lg, lb, la * 0.85))
        line_out.append((b[0], b[1], b[2], lr, lg, lb, la * 0.85))


def build_vmf_leak_overlay_mesh(pointfile: VmfLeakPointfile | None) -> VmfLeakOverlayMesh:
    """Build red 3D leak polyline + distinct Leak Entity / Void Breach markers from a ``.lin``."""

    if pointfile is None or len(pointfile.points) < 2:
        return VmfLeakOverlayMesh(_EMPTY_VERTS, _EMPTY_VERTS, _EMPTY_VERTS)

    line_rows: list[tuple[float, float, float, float, float, float, float]] = []
    fill_rows: list[tuple[float, float, float, float, float, float, float]] = []
    marker_line_rows: list[tuple[float, float, float, float, float, float, float]] = []

    pts = pointfile.points
    n_seg = len(pts) - 1
    for i in range(n_seg):
        a = pts[i]
        b = pts[i + 1]
        # Vibrant crimson-red line along the entire leak path (slightly warmer orange-red near entity)
        t0 = i / max(1, n_seg)
        t1 = (i + 1) / max(1, n_seg)
        line_rows.append((float(a[0]), float(a[1]), float(a[2]), 1.0, 0.12 + 0.14 * t0, 0.12, 1.0))
        line_rows.append((float(b[0]), float(b[1]), float(b[2]), 1.0, 0.12 + 0.14 * t1, 0.12, 1.0))

        # Subtle perpendicular node tick at intermediate vertices so turns in the leak path read clearly
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        dz = b[2] - a[2]
        seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if seg_len > 32.0 and i > 0:
            tick = 14.0
            line_rows.append((float(a[0]), float(a[1]), float(a[2] - tick), 1.0, 0.35, 0.20, 0.85))
            line_rows.append((float(a[0]), float(a[1]), float(a[2] + tick), 1.0, 0.35, 0.20, 0.85))

    # Leak entity marker: bright amber-red diamond + crosshair
    _append_octahedron(
        fill_rows,
        marker_line_rows,
        pointfile.entity_point,
        44.0,
        fill_rgb=(1.0, 0.28, 0.10),
        fill_alpha=0.55,
        line_rgba=(1.0, 0.78, 0.22, 1.0),
    )
    # Void breach marker: bright magenta-red diamond + crosshair
    _append_octahedron(
        fill_rows,
        marker_line_rows,
        pointfile.void_breach_point,
        52.0,
        fill_rgb=(1.0, 0.08, 0.45),
        fill_alpha=0.50,
        line_rgba=(1.0, 0.32, 0.72, 1.0),
    )

    return VmfLeakOverlayMesh(
        line_vertices=np.asarray(line_rows, dtype=np.float32) if line_rows else _EMPTY_VERTS,
        marker_fill_vertices=np.asarray(fill_rows, dtype=np.float32) if fill_rows else _EMPTY_VERTS,
        marker_line_vertices=np.asarray(marker_line_rows, dtype=np.float32) if marker_line_rows else _EMPTY_VERTS,
        point_count=len(pts),
        segment_count=n_seg,
        total_length_hu=float(pointfile.total_length_hu),
    )


class VmfLeakOverlayRenderer:
    """Self-contained OpenGL 3.3 Core renderer for red 3D VBSP ``.lin`` leak pointfiles."""

    def __init__(self) -> None:
        self._pointfile: VmfLeakPointfile | None = None
        self._mesh: VmfLeakOverlayMesh | None = None
        self._upload_dirty: bool = False
        self._prog: Any = None
        self._vbos: dict[str, tuple[Any, int]] = {}

    @property
    def pointfile(self) -> VmfLeakPointfile | None:
        return self._pointfile

    @property
    def mesh(self) -> VmfLeakOverlayMesh | None:
        return self._mesh

    def clear(self) -> None:
        self._pointfile = None
        self._mesh = None
        self._upload_dirty = True

    def set_pointfile(self, pointfile: VmfLeakPointfile | None) -> None:
        if pointfile == self._pointfile and self._mesh is not None:
            return
        self._pointfile = pointfile
        self._mesh = build_vmf_leak_overlay_mesh(pointfile) if pointfile is not None else None
        self._upload_dirty = True

    def _ensure_program(self) -> bool:
        if self._prog is not None:
            return True
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _LEAK_OVERLAY_VERT):
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _LEAK_OVERLAY_FRAG):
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
            ("line", mesh.line_vertices if mesh is not None else _EMPTY_VERTS),
            ("marker_fill", mesh.marker_fill_vertices if mesh is not None else _EMPTY_VERTS),
            ("marker_line", mesh.marker_line_vertices if mesh is not None else _EMPTY_VERTS),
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
        self._prog.setAttributeBuffer(a_pos, 0x1406, 0, 3, stride)
        self._prog.setAttributeBuffer(a_col, 0x1406, 12, 4, stride)
        gl.glDrawArrays(prim, 0, count)
        self._prog.disableAttributeArray(a_pos)
        self._prog.disableAttributeArray(a_col)
        vbo.release()

    def paint(self, gl: Any, q_mvp: Any, z_scale: float) -> None:
        """Render the red VBSP leak polyline and entity/void markers (X-ray + depth-tested)."""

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

        # Pass 1 (X-ray): red leak path stays traceable even behind displacements & brushes
        gl.glDisable(GL_DEPTH_TEST)
        self._draw_vbo(gl, "marker_fill", GL_TRIANGLES, alpha_scale=0.40)
        self._draw_vbo(gl, "line", GL_LINES, alpha_scale=0.55)
        self._draw_vbo(gl, "marker_line", GL_LINES, alpha_scale=0.55)

        # Pass 2 (Depth-tested): crisp full-opacity leak line & endpoint diamonds
        gl.glEnable(GL_DEPTH_TEST)
        self._draw_vbo(gl, "marker_fill", GL_TRIANGLES, alpha_scale=0.85)
        self._draw_vbo(gl, "line", GL_LINES, alpha_scale=1.0)
        self._draw_vbo(gl, "marker_line", GL_LINES, alpha_scale=1.0)

        self._prog.release()
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)

    def destroy(self) -> None:
        for vbo, _count in self._vbos.values():
            vbo.destroy()
        self._vbos.clear()
        self._prog = None


def apply_vmf_atmosphere_to_canvas(
    canvas: Any,
    backend: Any,
    preview_package: Any = None,
    *,
    apply_skybox: bool = False,
) -> None:
    """Apply resolved VMF atmosphere (base + ``overlay.world_overrides``) live to the 3D canvas."""

    if isinstance(backend, VmfOverlaySceneBackend):
        ov = backend.overlay.world_overrides
        if ov is not None and not ov.is_empty:
            resolved = resolve_vmf_atmosphere(backend)
            canvas._sun_dir = np.array(resolved.sun_dir, dtype=np.float64)
            canvas._gpu_sun_rgb = resolved.sun_rgb
            canvas._gpu_sun_gain = resolved.sun_gain
            canvas._gpu_ambient_rgb = resolved.ambient_rgb
            canvas._gpu_ambient_gain = resolved.ambient_gain
            canvas._fog_color = resolved.fog_rgb
            canvas._fog_color2 = resolved.fog_rgb2
            canvas._fog_max_density = resolved.fog_max_density if resolved.fog_enabled else 0.0
            canvas._zenith_color = resolved.zenith_rgb
            canvas._fog_start = resolved.fog_start_hu
            canvas._fog_end = resolved.fog_end_hu
            canvas._shadow_map.mark_dirty()
            if apply_skybox and preview_package is not None:
                canvas._pending_sky_cubemap = preview_package.skybox
                canvas._pending_sky_dirty = True
                canvas._loaded_sky_key = (
                    "vmf",
                    preview_package.skybox.skyname if preview_package.skybox is not None else None,
                )
            return

    if preview_package is not None:
        atm = preview_package.atmosphere
        canvas._sun_dir = np.array(atm.sun_dir, dtype=np.float64)
        canvas._gpu_sun_rgb = atm.sun_rgb
        canvas._gpu_sun_gain = atm.sun_gain
        canvas._gpu_ambient_rgb = atm.ambient_rgb
        canvas._gpu_ambient_gain = atm.ambient_gain
        canvas._fog_color = atm.fog_rgb
        canvas._fog_color2 = atm.fog_rgb
        canvas._fog_max_density = 0.70
        canvas._zenith_color = atm.zenith_rgb
        canvas._fog_start = atm.fog_start
        canvas._fog_end = atm.fog_end
        canvas._shadow_map.mark_dirty()
        if apply_skybox:
            canvas._pending_sky_cubemap = preview_package.skybox
            canvas._pending_sky_dirty = True
            canvas._loaded_sky_key = (
                "vmf",
                preview_package.skybox.skyname if preview_package.skybox is not None else None,
            )


__all__ = [
    "VmfLeakOverlayMesh",
    "VmfLeakOverlayRenderer",
    "apply_vmf_atmosphere_to_canvas",
    "build_vmf_leak_overlay_mesh",
]
