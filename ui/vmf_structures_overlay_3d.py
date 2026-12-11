"""3D OpenGL 3.3 Core overlay renderer for VMF Structures (``func_detail``) & ``func_instance`` (VMF 6b).

Zero ``source.*`` or ``tools.*`` imports. Consumes :func:`core.scene.build_vmf_structure_geometry`
so every 3D prism matches the exported ``func_detail`` brushes 1:1 (``Preview = Export``), and
renders oriented translucent bounds + forward yaw arrows for ``func_instance`` references.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from core.scene import (
    VmfBrushStructure,
    VmfPrefabInstance,
    build_vmf_structure_geometry,
)
from core.structures import StructurePrism

_EMPTY = np.zeros((0, 7), dtype=np.float32)

_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uMVP;
uniform float uZScale;
out vec4 vColor;
out float vWorldZ;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    gl_Position = uMVP * vec4(p, 1.0);
    vColor = aColor;
    vWorldZ = aPos.z;
}
"""

_FRAG_SRC = """#version 330 core
in vec4 vColor;
in float vWorldZ;
uniform int uCutawayEnabled;
uniform float uCutawayZ;
out vec4 FragColor;
void main() {
    if (uCutawayEnabled == 1 && vWorldZ > uCutawayZ) discard;
    if (vColor.a <= 0.004) discard;
    FragColor = vColor;
}
"""

_ROLE_RGB: dict[str, tuple[float, float, float]] = {
    "road_deck": (0.37, 0.39, 0.42),
    "concrete_wall": (0.66, 0.63, 0.57),
    "concrete_roof": (0.50, 0.52, 0.54),
    "metal_rail": (0.32, 0.38, 0.46),
    "concrete_trim": (0.74, 0.71, 0.64),
}

_PRISM_QUADS: tuple[tuple[int, int, int, int], ...] = (
    (4, 5, 6, 7),  # top (+Z)
    (0, 3, 2, 1),  # bottom (-Z)
    (0, 1, 5, 4),  # south (-Y)
    (2, 3, 7, 6),  # north (+Y)
    (1, 2, 6, 5),  # east (+X)
    (3, 0, 4, 7),  # west (-X)
)

_PRISM_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass(frozen=True)
class VmfStructuresOverlayMesh:
    """Interleaved ``(N, 7)`` float32 ``(x, y, z, r, g, b, a)`` buffers for VMF structures & instances."""

    solid_tris: np.ndarray
    translucent_tris: np.ndarray
    lines: np.ndarray

    @property
    def has_geometry(self) -> bool:
        return (
            self.solid_tris.shape[0] > 0
            or self.translucent_tris.shape[0] > 0
            or self.lines.shape[0] > 0
        )


def _append_shaded_prism(
    tri_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    prism: StructurePrism,
    *,
    selected: bool = False,
    ghost: bool = False,
) -> None:
    base = _ROLE_RGB.get(prism.material_role, (0.64, 0.62, 0.58))
    if ghost:
        r, g, b = (0.32, 0.88, 0.78)
        alpha = 0.42
    elif selected:
        r = min(1.0, base[0] * 0.60 + 0.40 * 0.98)
        g = min(1.0, base[1] * 0.60 + 0.40 * 0.80)
        b = min(1.0, base[2] * 0.60 + 0.40 * 0.24)
        alpha = 1.0
    else:
        r, g, b = base
        alpha = 1.0

    pts = [np.asarray(pt, dtype=np.float64) for pt in prism.corners]
    sun = np.array([0.48, 0.34, 0.81], dtype=np.float64)
    for i0, i1, i2, i3 in _PRISM_QUADS:
        p0, p1, p2, p3 = pts[i0], pts[i1], pts[i2], pts[i3]
        n = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(n))
        if nl <= 1e-9:
            continue
        n /= nl
        shade = 0.52 + 0.48 * max(0.0, float(np.dot(n, sun)))
        cr, cg, cb = min(1.0, r * shade), min(1.0, g * shade), min(1.0, b * shade)
        for pt in (p0, p1, p2, p0, p2, p3):
            tri_out.append((float(pt[0]), float(pt[1]), float(pt[2]), cr, cg, cb, alpha))

    lr, lg, lb, la = (0.98, 0.82, 0.28, 0.95) if selected else ((0.38, 0.95, 0.84, 0.85) if ghost else (0.18, 0.20, 0.22, 0.55))
    for a_i, b_i in _PRISM_EDGES:
        pa, pb = prism.corners[a_i], prism.corners[b_i]
        line_out.append((float(pa[0]), float(pa[1]), float(pa[2]), lr, lg, lb, la))
        line_out.append((float(pb[0]), float(pb[1]), float(pb[2]), lr, lg, lb, la))


def _append_instance_box(
    trans_out: list[tuple[float, float, float, float, float, float, float]],
    line_out: list[tuple[float, float, float, float, float, float, float]],
    inst: VmfPrefabInstance,
    *,
    selected: bool = False,
) -> None:
    cx, cy, cz = inst.origin
    hx, hy, hz = inst.bounds_half_extents
    rad = math.radians(float(inst.angles[1]))
    cos_y, sin_y = math.cos(rad), math.sin(rad)

    def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * cos_y - ly * sin_y, cy + lx * sin_y + ly * cos_y, cz + lz)

    corners = (
        _to_world(-hx, -hy, 0.0),
        _to_world(hx, -hy, 0.0),
        _to_world(hx, hy, 0.0),
        _to_world(-hx, hy, 0.0),
        _to_world(-hx, -hy, hz * 2.0),
        _to_world(hx, -hy, hz * 2.0),
        _to_world(hx, hy, hz * 2.0),
        _to_world(-hx, hy, hz * 2.0),
    )
    fr, fg, fb, fa = (0.98, 0.78, 0.24, 0.24) if selected else (0.36, 0.68, 1.0, 0.18)
    for i0, i1, i2, i3 in _PRISM_QUADS:
        p0, p1, p2, p3 = corners[i0], corners[i1], corners[i2], corners[i3]
        for pt in (p0, p1, p2, p0, p2, p3):
            trans_out.append((pt[0], pt[1], pt[2], fr, fg, fb, fa))

    lr, lg, lb, la = (1.0, 0.86, 0.30, 0.96) if selected else (0.46, 0.78, 1.0, 0.90)
    for a_i, b_i in _PRISM_EDGES:
        pa, pb = corners[a_i], corners[b_i]
        line_out.append((pa[0], pa[1], pa[2], lr, lg, lb, la))
        line_out.append((pb[0], pb[1], pb[2], lr, lg, lb, la))

    # Forward (+X) yaw arrow at mid-height
    arrow_z = cz + max(24.0, hz * 0.5)
    p_start = _to_world(0.0, 0.0, arrow_z - cz)
    p_tip = _to_world(hx + 48.0, 0.0, arrow_z - cz)
    p_l = _to_world(hx + 22.0, 18.0, arrow_z - cz)
    p_r = _to_world(hx + 22.0, -18.0, arrow_z - cz)
    for pa, pb in ((p_start, p_tip), (p_tip, p_l), (p_tip, p_r)):
        line_out.append((pa[0], pa[1], pa[2], 1.0, 0.92, 0.45, 0.95))
        line_out.append((pb[0], pb[1], pb[2], 1.0, 0.92, 0.45, 0.95))


def build_vmf_structures_overlay_mesh(
    structures: Sequence[VmfBrushStructure],
    instances: Sequence[VmfPrefabInstance],
    *,
    selected_structure_id: str | None = None,
    selected_instance_id: str | None = None,
    ghost_structure: VmfBrushStructure | None = None,
) -> VmfStructuresOverlayMesh:
    """Build GPU-ready interleaved vertex buffers for VMF ``func_detail`` structures & ``func_instance``s."""
    if not structures and not instances and ghost_structure is None:
        return VmfStructuresOverlayMesh(_EMPTY, _EMPTY, _EMPTY)

    solid_rows: list[tuple[float, float, float, float, float, float, float]] = []
    trans_rows: list[tuple[float, float, float, float, float, float, float]] = []
    line_rows: list[tuple[float, float, float, float, float, float, float]] = []

    for st in structures:
        geom = build_vmf_structure_geometry(st)
        is_sel = st.structure_id == selected_structure_id
        for prism in geom.prisms:
            _append_shaded_prism(solid_rows, line_rows, prism, selected=is_sel, ghost=False)

    if ghost_structure is not None:
        geom_g = build_vmf_structure_geometry(ghost_structure)
        for prism in geom_g.prisms:
            _append_shaded_prism(trans_rows, line_rows, prism, selected=False, ghost=True)

    for inst in instances:
        _append_instance_box(
            trans_rows,
            line_rows,
            inst,
            selected=(inst.instance_id == selected_instance_id),
        )

    def _arr(rows: list[tuple[float, float, float, float, float, float, float]]) -> np.ndarray:
        return np.asarray(rows, dtype=np.float32) if rows else _EMPTY

    return VmfStructuresOverlayMesh(_arr(solid_rows), _arr(trans_rows), _arr(line_rows))


class VmfStructuresOverlay3DRenderer:
    """Self-contained OpenGL 3.3 Core renderer for VMF Structures & ``func_instance`` references."""

    def __init__(self) -> None:
        self._key: tuple[object, ...] | None = None
        self._mesh: VmfStructuresOverlayMesh | None = None
        self._upload_dirty: bool = False
        self._prog: Any = None
        self._vbos: dict[str, tuple[Any, int]] = {}

    @property
    def mesh(self) -> VmfStructuresOverlayMesh | None:
        return self._mesh

    def clear(self) -> None:
        self._key = None
        self._mesh = None
        self._upload_dirty = True

    def set_items(
        self,
        structures: Sequence[VmfBrushStructure] | None,
        instances: Sequence[VmfPrefabInstance] | None,
        *,
        selected_structure_id: str | None = None,
        selected_instance_id: str | None = None,
        ghost_structure: VmfBrushStructure | None = None,
    ) -> None:
        st_t = tuple(structures) if structures else ()
        in_t = tuple(instances) if instances else ()
        key = (st_t, in_t, selected_structure_id, selected_instance_id, ghost_structure)
        if key == self._key:
            return
        self._key = key
        self._mesh = (
            build_vmf_structures_overlay_mesh(
                st_t,
                in_t,
                selected_structure_id=selected_structure_id,
                selected_instance_id=selected_instance_id,
                ghost_structure=ghost_structure,
            )
            if (st_t or in_t or ghost_structure is not None)
            else None
        )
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
            ("solid", m.solid_tris if m is not None else _EMPTY),
            ("trans", m.translucent_tris if m is not None else _EMPTY),
            ("lines", m.lines if m is not None else _EMPTY),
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

    def _draw(self, gl: Any, name: str, prim: int) -> None:
        entry = self._vbos.get(name)
        if not entry or entry[1] <= 0 or self._prog is None:
            return
        vbo, cnt = entry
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

    def paint(self, gl: Any, q_mvp: Any, z_scale: float, *, cutaway_z: float | None = None) -> None:
        if self._mesh is None or not self._mesh.has_geometry:
            return
        if not self._ensure_program():
            return
        if self._upload_dirty:
            self._upload_buffers()

        gl.glEnable(0x0B71)  # GL_DEPTH_TEST
        gl.glDisable(0x0B44)  # GL_CULL_FACE
        self._prog.bind()
        self._prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(self._prog.uniformLocation("uZScale"), float(z_scale))
        loc_en = self._prog.uniformLocation("uCutawayEnabled")
        if loc_en >= 0:
            gl.glUniform1i(loc_en, 1 if cutaway_z is not None else 0)
        loc_z = self._prog.uniformLocation("uCutawayZ")
        if loc_z >= 0:
            gl.glUniform1f(loc_z, float(cutaway_z) if cutaway_z is not None else 1e9)

        # Opaque func_detail structure brushes
        gl.glDisable(0x0BE2)  # GL_BLEND
        gl.glDepthMask(True)
        self._draw(gl, "solid", 0x0004)  # GL_TRIANGLES

        # Translucent instances + ghosts + crisp wireframes
        gl.glEnable(0x0BE2)
        gl.glBlendFunc(0x0302, 0x0303)
        gl.glDepthMask(False)
        self._draw(gl, "trans", 0x0004)
        self._draw(gl, "lines", 0x0001)  # GL_LINES

        self._prog.release()
        gl.glDepthMask(True)
        gl.glDisable(0x0BE2)

    def destroy(self) -> None:
        for vbo, _ in self._vbos.values():
            vbo.destroy()
        self._vbos.clear()
        self._prog = None


__all__ = [
    "VmfStructuresOverlay3DRenderer",
    "VmfStructuresOverlayMesh",
    "build_vmf_structures_overlay_mesh",
]
