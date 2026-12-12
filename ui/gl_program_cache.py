"""OpenGL 3.3 Core program uniform/attribute cache, per-mesh VAOs, frustum & winding culling (Etappe 2.2).

Eliminates per-frame / per-submesh ``uniformLocation`` and ``attributeLocation`` string lookups
and repetitive vertex-attribute setup calls by caching integer locations keyed by OpenGL
``programId()`` and baking static VBO/IBO/instanced layouts into dedicated VAOs.

Boundary rules:
  - Zero ``source.*`` or ``tools.*`` imports.
  - Zero ``id(...)`` caching (keys strictly on OpenGL integer handles ``programId()`` / ``bufferId()``).
  - Strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6.QtOpenGL import QOpenGLVertexArrayObject

GL_CW = 0x0900
GL_CCW = 0x0901
GL_BACK = 0x0405
GL_CULL_FACE = 0x0B44
GL_FLOAT = 0x1406

_PROP_STRIDE_BYTES = 8 * 4
_VMF_STRIDE_BYTES = 9 * 4
_PROP_INSTANCE_STRIDE_BYTES = 13 * 4
_MAX_INST_VAOS_PER_SUBMESH = 16


class GLProgramLocations:
    """Cached uniform & attribute locations for one linked ``QOpenGLShaderProgram``."""

    __slots__ = ("program_id", "prog", "_uniforms", "_attribs")

    def __init__(self, program_id: int, prog: Any) -> None:
        self.program_id = int(program_id)
        self.prog = prog
        self._uniforms: dict[str, int] = {}
        self._attribs: dict[str, int] = {}

    def uniform(self, name: str) -> int:
        loc = self._uniforms.get(name)
        if loc is None:
            loc = int(self.prog.uniformLocation(name))
            self._uniforms[name] = loc
        return loc

    def attrib(self, name: str) -> int:
        loc = self._attribs.get(name)
        if loc is None:
            loc = int(self.prog.attributeLocation(name))
            self._attribs[name] = loc
        return loc

    def set_int(self, gl: Any, name: str, value: int) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            gl.glUniform1i(loc, int(value))

    def set_float(self, gl: Any, name: str, value: float) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            gl.glUniform1f(loc, float(value))

    def set_2f(self, gl: Any, name: str, x: float, y: float) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            gl.glUniform2f(loc, float(x), float(y))

    def set_3f(self, gl: Any, name: str, x: float, y: float, z: float) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            gl.glUniform3f(loc, float(x), float(y), float(z))

    def set_vec3_obj(self, gl: Any, name: str, vec: Any) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            gl.glUniform3f(loc, float(vec.x()), float(vec.y()), float(vec.z()))

    def set_mat3(self, name: str, mat: Any) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            self.prog.setUniformValue(loc, mat)

    def set_mat4(self, name: str, mat: Any) -> None:
        loc = self.uniform(name)
        if loc >= 0:
            self.prog.setUniformValue(loc, mat)


class GLProgramCache:
    """Cache of :class:`GLProgramLocations` keyed strictly by ``int(prog.programId())``."""

    def __init__(self) -> None:
        self._entries: dict[int, GLProgramLocations] = {}

    def for_program(self, prog: Any) -> GLProgramLocations:
        pid = int(prog.programId()) if hasattr(prog, "programId") else 0
        if pid > 0:
            cached = self._entries.get(pid)
            if cached is not None and cached.prog is prog:
                return cached
            entry = GLProgramLocations(pid, prog)
            self._entries[pid] = entry
            return entry
        return GLProgramLocations(0, prog)

    def clear(self) -> None:
        self._entries.clear()


def _safe_buffer_id(buf: Any) -> int:
    if buf is None:
        return 0
    return int(buf.bufferId()) if hasattr(buf, "bufferId") else 0


class GLMeshVaoCache:
    """Per-canvas cache of dedicated OpenGL 3.3 VAOs keyed by ``(mesh_key, program_id)``.

    Automatically recreates a VAO if the underlying VBO or IBO ``bufferId()`` changes.
    """

    def __init__(self) -> None:
        # (mesh_key, prog_id) -> (vbo_id, ibo_id, vao)
        self._vaos: dict[tuple[str, int], tuple[int, int, QOpenGLVertexArrayObject]] = {}

    def bind_mesh_vao(
        self,
        mesh_key: str,
        locs: GLProgramLocations,
        vbo: Any,
        attribs: Sequence[tuple[str, int, int]],
        *,
        stride_bytes: int,
        ibo: Any = None,
        parent: Any = None,
    ) -> QOpenGLVertexArrayObject | None:
        """Bind (or create & record) a dedicated VAO for ``(mesh_key, locs.program_id)``."""

        vbo_id = _safe_buffer_id(vbo)
        ibo_id = _safe_buffer_id(ibo)
        key = (mesh_key, locs.program_id)
        if locs.program_id > 0 and vbo_id > 0:
            cached = self._vaos.get(key)
            if cached is not None:
                c_vbo, c_ibo, c_vao = cached
                if c_vbo == vbo_id and c_ibo == ibo_id and c_vao.isCreated():
                    c_vao.bind()
                    return c_vao
                if c_vao.isCreated():
                    c_vao.destroy()
                self._vaos.pop(key, None)

        vao = QOpenGLVertexArrayObject(parent)
        if not vao.create():
            return None
        prog = locs.prog
        vao.bind()
        vbo.bind()
        if ibo is not None:
            ibo.bind()
        for attr_name, comp_count, byte_offset in attribs:
            loc = locs.attrib(attr_name)
            if loc >= 0:
                prog.enableAttributeArray(loc)
                prog.setAttributeBuffer(loc, GL_FLOAT, int(byte_offset), int(comp_count), int(stride_bytes))
        vbo.release()
        # Keep IBO bound inside VAO state (ELEMENT_ARRAY_BUFFER binding is VAO-local in GL 3.3 Core).
        if locs.program_id > 0 and vbo_id > 0:
            self._vaos[key] = (vbo_id, ibo_id, vao)
        return vao

    def destroy_all(self) -> None:
        """Destroy every cached VAO while the OpenGL context is current."""

        for _vbo_id, _ibo_id, vao in self._vaos.values():
            if vao.isCreated():
                vao.destroy()
        self._vaos.clear()


def bind_vmf_batch_vao(
    batch: Any,
    locs: GLProgramLocations,
    *,
    shadow_only: bool = False,
) -> QOpenGLVertexArrayObject | None:
    """Bind (or lazily create) the dedicated VAO for one :class:`GLVmfMaterialBatch`."""

    vbo = batch.vbo
    vbo_id = _safe_buffer_id(vbo)
    prog_id = locs.program_id
    vao_attr = "shadow_vao" if shadow_only else "vao"
    key_attr = "shadow_vao_key" if shadow_only else "vao_key"

    existing = getattr(batch, vao_attr, None)
    existing_key = getattr(batch, key_attr, (0, 0))
    if existing is not None and existing_key == (prog_id, vbo_id) and existing.isCreated():
        existing.bind()
        return existing
    if existing is not None and existing.isCreated():
        existing.destroy()

    vao = QOpenGLVertexArrayObject()
    if not vao.create():
        return None
    prog = locs.prog
    vao.bind()
    vbo.bind()
    attribs: tuple[tuple[str, int, int], ...] = (
        (("aPos", 3, 0),)
        if shadow_only
        else (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24), ("aAlpha", 1, 32))
    )
    for attr_name, comp_count, byte_offset in attribs:
        loc = locs.attrib(attr_name)
        if loc >= 0:
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, GL_FLOAT, byte_offset, comp_count, _VMF_STRIDE_BYTES)
    vbo.release()
    setattr(batch, vao_attr, vao)
    setattr(batch, key_attr, (prog_id, vbo_id))
    return vao


def bind_prop_submesh_vao(
    sub: Any,
    locs: GLProgramLocations,
    *,
    gl: Any = None,
    inst_vbo: Any = None,
    include_normal: bool = True,
) -> QOpenGLVertexArrayObject | None:
    """Bind (or lazily create) a per-submesh VAO (non-instanced or instanced with divisors baked in)."""

    prog_id = locs.program_id
    if inst_vbo is None:
        vaos = getattr(sub, "vaos", None)
        if isinstance(vaos, dict):
            existing = vaos.get(prog_id)
            if existing is not None and existing.isCreated():
                existing.bind()
                return existing
        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            return None
        prog = locs.prog
        vao.bind()
        sub.vbo.bind()
        sub.ibo.bind()
        attribs = (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)) if include_normal else (("aPos", 3, 0), ("aUv", 2, 24))
        for attr_name, comp_count, byte_offset in attribs:
            loc = locs.attrib(attr_name)
            if loc >= 0:
                prog.enableAttributeArray(loc)
                prog.setAttributeBuffer(loc, GL_FLOAT, byte_offset, comp_count, _PROP_STRIDE_BYTES)
        sub.vbo.release()
        if isinstance(vaos, dict) and prog_id > 0:
            vaos[prog_id] = vao
        return vao

    inst_vbo_id = _safe_buffer_id(inst_vbo)
    inst_vaos = getattr(sub, "inst_vaos", None)
    key = (prog_id, inst_vbo_id)
    if isinstance(inst_vaos, dict) and prog_id > 0 and inst_vbo_id > 0:
        existing = inst_vaos.get(key)
        if existing is not None and existing.isCreated():
            existing.bind()
            return existing

    vao = QOpenGLVertexArrayObject()
    if not vao.create():
        return None
    prog = locs.prog
    vao.bind()
    sub.vbo.bind()
    sub.ibo.bind()
    attribs = (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)) if include_normal else (("aPos", 3, 0), ("aUv", 2, 24))
    for attr_name, comp_count, byte_offset in attribs:
        loc = locs.attrib(attr_name)
        if loc >= 0:
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, GL_FLOAT, byte_offset, comp_count, _PROP_STRIDE_BYTES)
    sub.vbo.release()

    inst_vbo.bind()
    for attr_name, comp_count, byte_offset in (
        ("aInstPosScale", 4, 0),
        ("aInstRot0", 3, 16),
        ("aInstRot1", 3, 28),
        ("aInstRot2", 3, 40),
    ):
        loc = locs.attrib(attr_name)
        if loc >= 0:
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, GL_FLOAT, byte_offset, comp_count, _PROP_INSTANCE_STRIDE_BYTES)
            if gl is not None and hasattr(gl, "glVertexAttribDivisor"):
                gl.glVertexAttribDivisor(loc, 1)
    inst_vbo.release()

    if isinstance(inst_vaos, dict) and prog_id > 0 and inst_vbo_id > 0:
        if len(inst_vaos) >= _MAX_INST_VAOS_PER_SUBMESH:
            oldest_key = next(iter(inst_vaos))
            old_vao = inst_vaos.pop(oldest_key)
            if old_vao.isCreated():
                old_vao.destroy()
        inst_vaos[key] = vao
    return vao


def extract_frustum_planes(mvp: np.ndarray) -> tuple[tuple[float, float, float, float], ...]:
    """Extract 6 normalized Gribb-Hartmann frustum planes ``(a, b, c, d)`` from a row-major 4x4 MVP."""

    m = np.asarray(mvp, dtype=np.float64)
    if m.shape != (4, 4):
        return ()
    r0, r1, r2, r3 = m[0], m[1], m[2], m[3]
    raw = (
        r3 + r0,  # Left
        r3 - r0,  # Right
        r3 + r1,  # Bottom
        r3 - r1,  # Top
        r3 + r2,  # Near
        r3 - r2,  # Far
    )
    planes: list[tuple[float, float, float, float]] = []
    for p in raw:
        nlen = float(np.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]))
        if nlen <= 1e-12:
            continue
        inv = 1.0 / nlen
        planes.append((float(p[0] * inv), float(p[1] * inv), float(p[2] * inv), float(p[3] * inv)))
    return tuple(planes)


def aabb_intersects_frustum(
    planes: Sequence[tuple[float, float, float, float]],
    bounds_min: tuple[float, float, float] | None,
    bounds_max: tuple[float, float, float] | None,
    *,
    z_scale: float = 1.0,
) -> bool:
    """Return True if the world-space AABB intersects or lies inside ``planes``."""

    if not planes or bounds_min is None or bounds_max is None:
        return True
    x0 = float(bounds_min[0])
    y0 = float(bounds_min[1])
    x1 = float(bounds_max[0])
    y1 = float(bounds_max[1])
    zs = float(z_scale)
    za = float(bounds_min[2]) * zs
    zb = float(bounds_max[2]) * zs
    z0, z1 = (za, zb) if za <= zb else (zb, za)
    for a, b, c, d in planes:
        px = x1 if a >= 0.0 else x0
        py = y1 if b >= 0.0 else y0
        pz = z1 if c >= 0.0 else z0
        if a * px + b * py + c * pz + d < 0.0:
            return False
    return True


def detect_mesh_winding_cull_mode(
    vertices: np.ndarray,
    indices: np.ndarray | None = None,
    *,
    stride_floats: int = 8,
    min_agreement: float = 0.98,
    max_sample_tris: int = 2048,
) -> int:
    """Determine consistent outward triangle winding against vertex normals.

    Returns:
      - ``GL_CCW`` (``0x0901``) if >= ``min_agreement`` of triangles wind CCW outward,
      - ``GL_CW`` (``0x0900``) if >= ``min_agreement`` of triangles wind CW outward,
      - ``0`` if winding is mixed, degenerate, or double-sided (keep backface culling off).
    """

    arr = np.asarray(vertices, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size < stride_floats * 3:
            return 0
        arr = arr.reshape(-1, stride_floats)
    if arr.ndim != 2 or arr.shape[1] < 6 or arr.shape[0] < 3:
        return 0

    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64).ravel()
        tri_count = idx.size // 3
        if tri_count <= 0:
            return 0
        tris = idx[: tri_count * 3].reshape(-1, 3)
        if tri_count > max_sample_tris:
            step = max(1, tri_count // max_sample_tris)
            tris = tris[::step]
        v0 = arr[tris[:, 0], 0:3]
        v1 = arr[tris[:, 1], 0:3]
        v2 = arr[tris[:, 2], 0:3]
        n_avg = arr[tris[:, 0], 3:6] + arr[tris[:, 1], 3:6] + arr[tris[:, 2], 3:6]
    else:
        tri_count = arr.shape[0] // 3
        if tri_count <= 0:
            return 0
        tarr = arr[: tri_count * 3].reshape(-1, 3, arr.shape[1])
        if tri_count > max_sample_tris:
            step = max(1, tri_count // max_sample_tris)
            tarr = tarr[::step]
        v0 = tarr[:, 0, 0:3]
        v1 = tarr[:, 1, 0:3]
        v2 = tarr[:, 2, 0:3]
        n_avg = tarr[:, 0, 3:6] + tarr[:, 1, 3:6] + tarr[:, 2, 3:6]

    face_n = np.cross(v1 - v0, v2 - v0)
    dots = np.einsum("ij,ij->i", face_n, n_avg)
    valid = np.abs(dots) > 1e-6
    total = int(np.count_nonzero(valid))
    if total == 0:
        return 0
    pos = int(np.count_nonzero(dots[valid] > 0.0))
    neg = total - pos
    ratio_pos = pos / float(total)
    ratio_neg = neg / float(total)
    if ratio_pos >= min_agreement:
        return GL_CCW
    if ratio_neg >= min_agreement:
        return GL_CW
    return 0


__all__ = [
    "GLMeshVaoCache",
    "GLProgramCache",
    "GLProgramLocations",
    "GL_BACK",
    "GL_CCW",
    "GL_CULL_FACE",
    "GL_CW",
    "aabb_intersects_frustum",
    "bind_prop_submesh_vao",
    "bind_vmf_batch_vao",
    "detect_mesh_winding_cull_mode",
    "extract_frustum_planes",
]
