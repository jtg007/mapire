"""3D OpenGL 3.3 Core overlay renderer for non-destructive VMF VIS-Helper volumes (VMF 5c).

Zero ``source.*`` or ``tools.*`` imports — consumes pure :class:`core.scene.VmfVisHelperVolume`
entries directly from ``VmfOverlayDocument.vis_helper_volumes``:
- Buried ``tools/toolsnodraw`` VIS blockers: amber-orange translucent boxes (X-ray + depth-tested).
- Horizontal ``tools/toolshint`` planes: cyan translucent grid sheet at exact cut elevation Z.
- Upper-air ``func_viscluster`` volumes: violet translucent sky-layer boxes + crisp wireframe.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from core.scene import VmfVisHelperVolume

_EMPTY = np.zeros((0, 7), dtype=np.float32)

_VERT_SRC = """#version 330 core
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

_FRAG_SRC = """#version 330 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""


@dataclass(frozen=True)
class VmfVisOverlayMesh:
    """Interleaved ``(N, 7)`` float32 ``(x, y, z, r, g, b, a)`` buffers for VMF VIS helpers."""

    blocker_fill: np.ndarray
    blocker_line: np.ndarray
    hint_fill: np.ndarray
    hint_line: np.ndarray
    cluster_fill: np.ndarray
    cluster_line: np.ndarray

    @property
    def has_geometry(self) -> bool:
        return any(
            arr.shape[0] > 0
            for arr in (
                self.blocker_fill,
                self.blocker_line,
                self.hint_fill,
                self.hint_line,
                self.cluster_fill,
                self.cluster_line,
            )
        )


def _append_box(
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    rgb: tuple[float, float, float],
    fill_alpha: float,
    line_rgba: tuple[float, float, float, float],
) -> None:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return
    r, g, b = rgb
    faces = (
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), 1.00),
        (((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)), 0.58),
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), 0.82),
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), 0.74),
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), 0.88),
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), 0.68),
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


def _append_hint_sheet(
    fill_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    grid_step_hu: float = 2048.0,
) -> None:
    x0, y0, z = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1 = float(bmax[0]), float(bmax[1])
    if x1 <= x0 or y1 <= y0:
        return
    fr, fg, fb, fa = (0.14, 0.80, 0.96, 0.16)
    p0, p1, p2, p3 = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    for pt in (p0, p1, p2, p0, p2, p3):
        fill_out.append((pt[0], pt[1], pt[2], fr, fg, fb, fa))
    lr, lg, lb, la = (0.24, 0.92, 1.0, 0.68)
    step = max(512.0, float(grid_step_hu))
    gx = math.ceil(x0 / step) * step
    while gx < x1 - 1.0:
        line_out.append((gx, y0, z, lr, lg, lb, la * 0.6))
        line_out.append((gx, y1, z, lr, lg, lb, la * 0.6))
        gx += step
    gy = math.ceil(y0 / step) * step
    while gy < y1 - 1.0:
        line_out.append((x0, gy, z, lr, lg, lb, la * 0.6))
        line_out.append((x1, gy, z, lr, lg, lb, la * 0.6))
        gy += step
    for a, b_pt in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
        line_out.append((a[0], a[1], a[2], lr, lg, lb, la))
        line_out.append((b_pt[0], b_pt[1], b_pt[2], lr, lg, lb, la))


def build_vmf_vis_overlay_mesh(volumes: Sequence[VmfVisHelperVolume]) -> VmfVisOverlayMesh:
    """Build GPU-ready interleaved vertex buffers for VMF ``vis_helper_volumes``."""
    if not volumes:
        return VmfVisOverlayMesh(_EMPTY, _EMPTY, _EMPTY, _EMPTY, _EMPTY, _EMPTY)

    bf: list[tuple[float, float, float, float, float, float, float]] = []
    bl: list[tuple[float, float, float, float, float, float, float]] = []
    hf: list[tuple[float, float, float, float, float, float, float]] = []
    hl: list[tuple[float, float, float, float, float, float, float]] = []
    cf: list[tuple[float, float, float, float, float, float, float]] = []
    cl: list[tuple[float, float, float, float, float, float, float]] = []

    for vol in volumes:
        if vol.kind == "vis_blocker":
            _append_box(
                bf, bl, vol.bounds_min, vol.bounds_max,
                rgb=(1.0, 0.56, 0.12), fill_alpha=0.34, line_rgba=(1.0, 0.78, 0.24, 0.88),
            )
        elif vol.kind == "hint_plane":
            _append_hint_sheet(hf, hl, vol.bounds_min, vol.bounds_max)
        elif vol.kind == "func_viscluster":
            _append_box(
                cf, cl, vol.bounds_min, vol.bounds_max,
                rgb=(0.56, 0.48, 0.98), fill_alpha=0.10, line_rgba=(0.68, 0.60, 1.0, 0.72),
            )

    def _arr(rows: list[tuple[float, float, float, float, float, float, float]]) -> np.ndarray:
        return np.asarray(rows, dtype=np.float32) if rows else _EMPTY

    return VmfVisOverlayMesh(_arr(bf), _arr(bl), _arr(hf), _arr(hl), _arr(cf), _arr(cl))


class VmfVisOverlayRenderer:
    """Self-contained OpenGL 3.3 Core renderer for VMF ``vis_helper_volumes``."""

    def __init__(self) -> None:
        self._key: tuple[object, ...] | None = None
        self._visible: bool = True
        self._mesh: VmfVisOverlayMesh | None = None
        self._upload_dirty: bool = False
        self._prog: Any = None
        self._vbos: dict[str, tuple[Any, int]] = {}

    @property
    def mesh(self) -> VmfVisOverlayMesh | None:
        return self._mesh

    def clear(self) -> None:
        self._key = None
        self._mesh = None
        self._upload_dirty = True

    def set_volumes(
        self,
        volumes: Sequence[VmfVisHelperVolume] | None,
        *,
        visible: bool = True,
    ) -> None:
        vols = tuple(volumes) if volumes else ()
        self._visible = bool(visible)
        key = (self._visible, vols)
        if key == self._key:
            return
        self._key = key
        self._mesh = build_vmf_vis_overlay_mesh(vols) if (self._visible and vols) else None
        self._upload_dirty = True

    def _ensure_program(self) -> bool:
        if self._prog is not None:
            return True
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERT_SRC):
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SRC):
            return False
        if not prog.link():
            return False
        self._prog = prog
        return True

    def _upload_buffers(self) -> None:
        from PySide6.QtOpenGL import QOpenGLBuffer

        self._upload_dirty = False
        m = self._mesh
        arrays = (
            ("blocker_fill", m.blocker_fill if m is not None else _EMPTY),
            ("blocker_line", m.blocker_line if m is not None else _EMPTY),
            ("hint_fill", m.hint_fill if m is not None else _EMPTY),
            ("hint_line", m.hint_line if m is not None else _EMPTY),
            ("cluster_fill", m.cluster_fill if m is not None else _EMPTY),
            ("cluster_line", m.cluster_line if m is not None else _EMPTY),
        )
        for name, arr in arrays:
            cnt = int(arr.shape[0])
            if cnt <= 0:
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
            self._vbos[name] = (vbo, cnt)

    def _draw(self, gl: Any, name: str, prim: int, *, alpha_scale: float) -> None:
        entry = self._vbos.get(name)
        if not entry or entry[1] <= 0 or self._prog is None:
            return
        vbo, cnt = entry
        gl.glUniform1f(self._prog.uniformLocation("uAlphaScale"), float(alpha_scale))
        vbo.bind()
        stride = 7 * 4
        a_pos = self._prog.attributeLocation("aPos")
        a_col = self._prog.attributeLocation("aColor")
        self._prog.enableAttributeArray(a_pos)
        self._prog.enableAttributeArray(a_col)
        self._prog.setAttributeBuffer(a_pos, 0x1406, 0, 3, stride)
        self._prog.setAttributeBuffer(a_col, 0x1406, 12, 4, stride)
        gl.glDrawArrays(prim, 0, cnt)
        self._prog.disableAttributeArray(a_pos)
        self._prog.disableAttributeArray(a_col)
        vbo.release()

    def paint(self, gl: Any, q_mvp: Any, z_scale: float) -> None:
        if not self._visible or self._mesh is None or not self._mesh.has_geometry:
            return
        if not self._ensure_program():
            return
        if self._upload_dirty:
            self._upload_buffers()

        gl.glEnable(0x0BE2)  # GL_BLEND
        gl.glBlendFunc(0x0302, 0x0303)  # SRC_ALPHA, ONE_MINUS_SRC_ALPHA
        gl.glDepthMask(False)
        gl.glDisable(0x0B44)  # GL_CULL_FACE

        self._prog.bind()
        self._prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(self._prog.uniformLocation("uZScale"), float(z_scale))

        # Pass 1 (X-ray): buried toolsnodraw mountain cores remain visible through terrain skin
        gl.glDisable(0x0B71)  # GL_DEPTH_TEST
        self._draw(gl, "blocker_fill", 0x0004, alpha_scale=0.50)
        self._draw(gl, "blocker_line", 0x0001, alpha_scale=0.55)

        # Pass 2 (Depth-tested): blockers, hint sheet, and upper-air visclusters
        gl.glEnable(0x0B71)
        self._draw(gl, "blocker_fill", 0x0004, alpha_scale=0.75)
        self._draw(gl, "blocker_line", 0x0001, alpha_scale=0.95)
        self._draw(gl, "hint_fill", 0x0004, alpha_scale=1.0)
        self._draw(gl, "hint_line", 0x0001, alpha_scale=1.0)
        self._draw(gl, "cluster_fill", 0x0004, alpha_scale=1.0)
        self._draw(gl, "cluster_line", 0x0001, alpha_scale=1.0)

        self._prog.release()
        gl.glDepthMask(True)
        gl.glDisable(0x0BE2)

    def destroy(self) -> None:
        for vbo, _ in self._vbos.values():
            vbo.destroy()
        self._vbos.clear()
        self._prog = None


__all__ = [
    "VmfVisOverlayMesh",
    "VmfVisOverlayRenderer",
    "build_vmf_vis_overlay_mesh",
]
