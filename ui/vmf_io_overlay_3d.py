"""3D OpenGL 3.3 Core renderer for VMF Entity I/O link arrows & Mirror Symmetry plane (VMF 4c + 4d).

Zero ``source.*`` or ``tools.*`` imports. Keeps ``ui/viewport_3d.py`` strictly within its
falling line-count ratchet by encapsulating:
1. Pure-NumPy arched dashed I/O arrow + arrowhead + broken-target halo + symmetry-axis
   geometry builder (:func:`build_vmf_io_overlay_mesh`).
2. Self-contained 2-pass X-ray + depth-tested OpenGL 3.3 Core renderer
   (:class:`VmfIoOverlayRenderer`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from core.scene import SceneBounds, VmfIoGraph, VmfMirrorAxis

_EMPTY_VERTS = np.zeros((0, 7), dtype=np.float32)

_IO_OVERLAY_VERT = """#version 330 core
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

_IO_OVERLAY_FRAG = """#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""


@dataclass(frozen=True)
class VmfIoOverlayMesh:
    """Interleaved ``(N, 7)`` float32 ``(x, y, z, r, g, b, a)`` GPU buffers for I/O arrows & mirror axis."""

    line_vertices: np.ndarray
    fill_vertices: np.ndarray
    link_count: int = 0
    broken_count: int = 0
    has_mirror_axis: bool = False

    @property
    def has_geometry(self) -> bool:
        return self.line_vertices.shape[0] > 0 or self.fill_vertices.shape[0] > 0


def _link_rgba(role: str, is_override: bool) -> tuple[float, float, float, float]:
    if is_override:
        return (0.31, 0.89, 0.54, 0.96)  # emerald green for Mapire-added/edited I/O
    if role == "outgoing":
        return (0.22, 0.85, 1.00, 0.96)  # bright cyan
    if role == "incoming":
        return (1.00, 0.72, 0.30, 0.94)  # warm amber-gold
    return (0.45, 0.76, 0.92, 0.72)      # calm steel-cyan for scene-wide links


def _append_dashed_arc(
    line_out: list[tuple[float, float, float, float, float, float, float]],
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    src: tuple[float, float, float],
    dst: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
) -> None:
    sx, sy, sz = float(src[0]), float(src[1]), float(src[2]) + 32.0
    tx, ty, tz = float(dst[0]), float(dst[1]), float(dst[2]) + 32.0
    dx, dy, dz = tx - sx, ty - sy, tz - sz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 4.0:
        return

    arc_lift = min(384.0, max(36.0, dist * 0.14))
    n_steps = max(10, min(40, int(dist / 96.0) * 2))
    r, g, b, a = rgba

    pts: list[tuple[float, float, float]] = []
    for i in range(n_steps + 1):
        t = i / float(n_steps)
        px = sx + dx * t
        py = sy + dy * t
        pz = sz + dz * t + 4.0 * arc_lift * t * (1.0 - t)
        pts.append((px, py, pz))

    # Dashed segments (draw even segments so direction & crossings stay crisp)
    for i in range(0, n_steps, 2):
        p0 = pts[i]
        p1 = pts[min(n_steps, i + 1)]
        line_out.append((p0[0], p0[1], p0[2], r, g, b, a))
        line_out.append((p1[0], p1[1], p1[2], r, g, b, a))

    # Arrowhead at target end (and midpoint chevron for long links)
    head_indices = [n_steps]
    if dist > 640.0:
        head_indices.append(n_steps // 2)

    for idx in head_indices:
        tip = pts[idx]
        prev = pts[max(0, idx - 1)]
        vx, vy, vz = tip[0] - prev[0], tip[1] - prev[1], tip[2] - prev[2]
        vmag = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vmag < 1e-4:
            continue
        ux, uy, uz = vx / vmag, vy / vmag, vz / vmag
        # Side vector perpendicular to (u) in horizontal plane
        hmag = math.hypot(ux, uy)
        if hmag > 1e-4:
            rx, ry, rz = -uy / hmag, ux / hmag, 0.0
        else:
            rx, ry, rz = 1.0, 0.0, 0.0
        head_len = min(48.0, max(20.0, dist * 0.06))
        wing_w = head_len * 0.45
        base_x = tip[0] - ux * head_len
        base_y = tip[1] - uy * head_len
        base_z = tip[2] - uz * head_len
        w1 = (base_x + rx * wing_w, base_y + ry * wing_w, base_z + rz * wing_w)
        w2 = (base_x - rx * wing_w, base_y - ry * wing_w, base_z - rz * wing_w)
        line_out.append((tip[0], tip[1], tip[2], r, g, b, a))
        line_out.append((w1[0], w1[1], w1[2], r, g, b, a))
        line_out.append((tip[0], tip[1], tip[2], r, g, b, a))
        line_out.append((w2[0], w2[1], w2[2], r, g, b, a))
        for p in (tip, w1, w2):
            fill_out.append((p[0], p[1], p[2], r, g, b, a * 0.65))


def _append_broken_halo(
    line_out: list[tuple[float, float, float, float, float, float, float]],
    origin: tuple[float, float, float],
) -> None:
    cx, cy, cz = float(origin[0]), float(origin[1]), float(origin[2]) + 44.0
    rad = 44.0
    r, g, b, a = (1.0, 0.23, 0.36, 0.98)
    segs = 12
    for i in range(segs):
        a0 = 2.0 * math.pi * i / segs
        a1 = 2.0 * math.pi * (i + 1) / segs
        line_out.append((cx + math.cos(a0) * rad, cy + math.sin(a0) * rad, cz, r, g, b, a))
        line_out.append((cx + math.cos(a1) * rad, cy + math.sin(a1) * rad, cz, r, g, b, a))
    # Vertical exclamation spike
    line_out.append((cx, cy, cz + 14.0, r, g, b, a))
    line_out.append((cx, cy, cz + 84.0, r, g, b, a))
    line_out.append((cx - 18.0, cy, cz + 48.0, r, g, b, a))
    line_out.append((cx + 18.0, cy, cz + 48.0, r, g, b, a))


def _append_mirror_axis_3d(
    line_out: list[tuple[float, float, float, float, float, float, float]],
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    axis: VmfMirrorAxis,
    bounds: SceneBounds | None,
) -> None:
    cx, cy = float(axis.center_x), float(axis.center_y)
    z0 = float(bounds.min_z) - 64.0 if bounds is not None else -256.0
    z1 = float(bounds.max_z) + 512.0 if bounds is not None else 1024.0
    z_mid = 0.5 * (z0 + z1)
    span = max(float(bounds.width_hu), float(bounds.height_hu), 2048.0) * 0.6 if bounds is not None else 4096.0
    r, g, b = (0.72, 0.45, 1.0)

    if axis.mode == "point_180":
        # Vertical center pivot pillar + crosshairs
        line_out.append((cx, cy, z0, r, g, b, 0.95))
        line_out.append((cx, cy, z1, r, g, b, 0.95))
        arm = min(384.0, span * 0.15)
        for dx, dy in ((arm, 0.0), (0.0, arm)):
            line_out.append((cx - dx, cy - dy, z_mid, r, g, b, 0.85))
            line_out.append((cx + dx, cy + dy, z_mid, r, g, b, 0.85))
        return

    ux, uy = axis.axis_direction_xy()
    p0 = (cx - ux * span, cy - uy * span)
    p1 = (cx + ux * span, cy + uy * span)

    # Translucent vertical plane ribbon
    v00 = (p0[0], p0[1], z0, r, g, b, 0.10)
    v10 = (p1[0], p1[1], z0, r, g, b, 0.10)
    v11 = (p1[0], p1[1], z1, r, g, b, 0.10)
    v01 = (p0[0], p0[1], z1, r, g, b, 0.10)
    fill_out.extend((v00, v10, v11, v00, v11, v01))

    # Dashed ridge & base lines
    dashes = 28
    for i in range(0, dashes, 2):
        t0 = i / float(dashes)
        t1 = min(1.0, (i + 1) / float(dashes))
        ax0 = p0[0] + (p1[0] - p0[0]) * t0
        ay0 = p0[1] + (p1[1] - p0[1]) * t0
        ax1 = p0[0] + (p1[0] - p0[0]) * t1
        ay1 = p0[1] + (p1[1] - p0[1]) * t1
        line_out.append((ax0, ay0, z_mid, r, g, b, 0.90))
        line_out.append((ax1, ay1, z_mid, r, g, b, 0.90))
        line_out.append((ax0, ay0, z1, r, g, b, 0.55))
        line_out.append((ax1, ay1, z1, r, g, b, 0.55))


def build_vmf_io_overlay_mesh(
    graph: VmfIoGraph | None,
    *,
    mirror_axis: VmfMirrorAxis | None = None,
    scene_bounds: SceneBounds | None = None,
) -> VmfIoOverlayMesh:
    """Build pure-NumPy 3D dashed I/O link arrows, broken-target halos & optional symmetry axis."""
    line_rows: list[tuple[float, float, float, float, float, float, float]] = []
    fill_rows: list[tuple[float, float, float, float, float, float, float]] = []

    link_count = 0
    broken_count = 0
    if graph is not None:
        for link in graph.links:
            rgba = _link_rgba(link.direction_role, link.is_override)
            _append_dashed_arc(line_rows, fill_rows, link.source_origin, link.target_origin, rgba)
            link_count += 1
        seen_broken: set[str] = set()
        for brk in graph.broken_outputs:
            if brk.source_object_id in seen_broken:
                continue
            seen_broken.add(brk.source_object_id)
            _append_broken_halo(line_rows, brk.source_origin)
            broken_count += 1

    has_axis = bool(mirror_axis is not None and mirror_axis.enabled)
    if has_axis and mirror_axis is not None:
        _append_mirror_axis_3d(line_rows, fill_rows, mirror_axis, scene_bounds)

    return VmfIoOverlayMesh(
        line_vertices=np.asarray(line_rows, dtype=np.float32) if line_rows else _EMPTY_VERTS,
        fill_vertices=np.asarray(fill_rows, dtype=np.float32) if fill_rows else _EMPTY_VERTS,
        link_count=link_count,
        broken_count=broken_count,
        has_mirror_axis=has_axis,
    )


class VmfIoOverlayRenderer:
    """Self-contained OpenGL 3.3 Core renderer for VMF Entity I/O links & Mirror Symmetry plane."""

    def __init__(self) -> None:
        self._mesh: VmfIoOverlayMesh | None = None
        self._upload_dirty: bool = False
        self._prog: Any = None
        self._vbos: dict[str, tuple[Any, int]] = {}

    @property
    def mesh(self) -> VmfIoOverlayMesh | None:
        return self._mesh

    def clear(self) -> None:
        self._mesh = None
        self._upload_dirty = True

    def set_overlay_data(
        self,
        graph: VmfIoGraph | None,
        *,
        mirror_axis: VmfMirrorAxis | None = None,
        scene_bounds: SceneBounds | None = None,
    ) -> None:
        self._mesh = build_vmf_io_overlay_mesh(graph, mirror_axis=mirror_axis, scene_bounds=scene_bounds)
        self._upload_dirty = True

    def _ensure_program(self) -> bool:
        if self._prog is not None:
            return True
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _IO_OVERLAY_VERT):
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _IO_OVERLAY_FRAG):
            return False
        if not prog.link():
            return False
        self._prog = prog
        return True

    def _upload_buffers(self) -> None:
        from PySide6.QtOpenGL import QOpenGLBuffer

        self._upload_dirty = False
        mesh = self._mesh
        for name, arr in (
            ("line", mesh.line_vertices if mesh is not None else _EMPTY_VERTS),
            ("fill", mesh.fill_vertices if mesh is not None else _EMPTY_VERTS),
        ):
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
        if self._mesh is None or not self._mesh.has_geometry:
            return
        if not self._ensure_program():
            return
        if self._upload_dirty:
            self._upload_buffers()

        gl.glEnable(0x0BE2)  # GL_BLEND
        gl.glBlendFunc(0x0302, 0x0303)
        gl.glDepthMask(False)
        gl.glDisable(0x0B44)  # GL_CULL_FACE

        self._prog.bind()
        self._prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(self._prog.uniformLocation("uZScale"), float(z_scale))

        # Pass 1: faint X-ray so connections remain traceable behind terrain/buildings
        gl.glDisable(0x0B71)  # GL_DEPTH_TEST
        self._draw_vbo(gl, "line", 0x0001, alpha_scale=0.38)
        self._draw_vbo(gl, "fill", 0x0004, alpha_scale=0.28)

        # Pass 2: crisp depth-tested foreground arrows & plane
        gl.glEnable(0x0B71)
        self._draw_vbo(gl, "fill", 0x0004, alpha_scale=0.72)
        self._draw_vbo(gl, "line", 0x0001, alpha_scale=1.0)

        self._prog.release()
        gl.glDepthMask(True)
        gl.glDisable(0x0BE2)

    def destroy(self) -> None:
        for vbo, _count in self._vbos.values():
            vbo.destroy()
        self._vbos.clear()
        self._prog = None


__all__ = [
    "VmfIoOverlayMesh",
    "VmfIoOverlayRenderer",
    "build_vmf_io_overlay_mesh",
]
