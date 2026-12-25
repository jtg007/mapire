"""OpenGL 3.3 Core shaders and GPU asset upload helpers for true-to-game 3D preview (D-158).

Uses pure ``PySide6.QtOpenGL`` (zero PyOpenGL dependency).  All shaders and GPU
resources degrade gracefully when no Empires game directory is present.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from shiboken6 import VoidPtr
from PySide6.QtGui import QImage, QMatrix3x3, QOpenGLContext
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture

from source.mdl_read import GameModelLibrary, ParsedModel, ScopedModelLibrary
from source.preview_assets import SkyboxCubemap

from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_program_cache import GL_CCW, detect_mesh_winding_cull_mode
from .gl_prop_instance_cache import (
    GLPropInstanceCache,
    PROP_INSTANCE_FLOATS,
    PROP_INSTANCE_STRIDE,
    pack_prop_instance_buffer,
)
from .gl_shaders_terrain_3d import (
    HORIZON_FRAG,
    HORIZON_VERT,
    SKYBOX_BOUNDS_FRAG,
    SKYBOX_BOUNDS_VERT,
    SKY_FRAG,
    SKY_VERT,
    TERRAIN_FRAG,
    TERRAIN_VERT,
    WATER_FRAG,
    WATER_VERT,
)
from .gl_shaders_world_3d import (
    COLOR_FRAG,
    COLOR_VERT,
    PROP_FRAG,
    PROP_VERT,
    VMF_MAT_FRAG,
    VMF_MAT_VERT,
)

# Standard OpenGL 3.3 Core numeric constants.
GL_TRIANGLES = 0x0004
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406
GL_DEPTH_TEST = 0x0B71
GL_LEQUAL = 0x0203
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE = 0x0001
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_CULL_FACE = 0x0B44
GL_TEXTURE_CUBE_MAP_SEAMLESS = 0x884F
GL_RGBA8 = 0x8058
GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100


# ------------------------------------------------------------------ Texture & Cubemap upload helpers


def upload_2d_texture(
    old_tex: QOpenGLTexture | None,
    img: np.ndarray,
    *,
    has_alpha: bool,
    repeat: bool = False,
    mipmaps: bool = True,
    max_anisotropy: float = 8.0,
) -> QOpenGLTexture:
    """Upload a contiguous uint8 RGB or RGBA array to a ``QOpenGLTexture``."""

    if old_tex is not None:
        old_tex.destroy()
    arr = np.ascontiguousarray(img)
    h, w = arr.shape[0], arr.shape[1]
    qfmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGB888
    qimg = QImage(arr.data, w, h, arr.strides[0], qfmt).copy()
    mip_mode = (
        QOpenGLTexture.MipMapGeneration.GenerateMipMaps
        if mipmaps
        else QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps
    )
    tex = QOpenGLTexture(qimg, mip_mode)
    tex.setMinificationFilter(
        QOpenGLTexture.Filter.LinearMipMapLinear if mipmaps else QOpenGLTexture.Filter.Linear
    )
    tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setWrapMode(QOpenGLTexture.WrapMode.Repeat if repeat else QOpenGLTexture.WrapMode.ClampToEdge)
    if mipmaps and max_anisotropy > 1.0:
        tex.setMaximumAnisotropy(float(max_anisotropy))
    return tex


def _rgb_to_rgba_u8(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255
    return np.ascontiguousarray(out)


def upload_skybox_cubemap(
    old_tex: QOpenGLTexture | None,
    cubemap: SkyboxCubemap,
) -> QOpenGLTexture:
    """Upload 6 oriented RGB faces into an OpenGL ``GL_TEXTURE_CUBE_MAP``."""

    if old_tex is not None:
        old_tex.destroy()
    size = int(cubemap.pos_x.shape[0])
    tex = QOpenGLTexture(QOpenGLTexture.Target.TargetCubeMap)
    tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
    tex.setSize(size, size)
    tex.setMipLevels(1)
    tex.allocateStorage()

    faces = (
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveX, cubemap.pos_x),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeX, cubemap.neg_x),
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveY, cubemap.pos_y),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeY, cubemap.neg_y),
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveZ, cubemap.pos_z),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeZ, cubemap.neg_z),
    )
    for face_enum, rgb in faces:
        rgba = _rgb_to_rgba_u8(rgb)
        tex.setData(
            0,
            0,
            face_enum,
            QOpenGLTexture.PixelFormat.RGBA,
            QOpenGLTexture.PixelType.UInt8,
            VoidPtr(rgba.ctypes.data),
        )
    tex.setMinificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
    return tex


# ------------------------------------------------------------------ GPU StudioMDL model cache


@dataclass
class GLPropSubmesh:
    vbo: QOpenGLBuffer
    ibo: QOpenGLBuffer
    index_count: int
    texture: QOpenGLTexture | None
    alpha_test: bool
    no_cull: bool
    tint_rgb: tuple[float, float, float]
    translucent: bool = False
    unlit: bool = False
    additive: bool = False
    vertex_alpha: bool = False
    alpha_scale: float = 1.0
    cull_front_face: int = 0
    front_face: int = 0
    vaos: dict[int, Any] = field(default_factory=dict)
    inst_vaos: dict[tuple[int, int], Any] = field(default_factory=dict)


@dataclass
class GLPropModel:
    model_path: str
    submeshes: tuple[GLPropSubmesh, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def source_angle_matrix_rows(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return row-major 3x3 rotation matrix matching Valve SDK ``AngleMatrix(pitch, yaw, roll)``."""
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    r = math.radians(float(roll_deg))
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    return (
        cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy,
        cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy,
        -sp,     sr * cp,                cr * cp,
    )


def source_angle_matrix_qmat3(pitch_deg: float, yaw_deg: float, roll_deg: float) -> QMatrix3x3:
    """Return a ``QMatrix3x3`` matching Valve SDK ``AngleMatrix(pitch, yaw, roll)``."""
    return QMatrix3x3(list(source_angle_matrix_rows(pitch_deg, yaw_deg, roll_deg)))


# GLPropInstanceCache & pack_prop_instance_buffer live in ui/gl_prop_instance_cache.py
# and are re-exported above for backward compatibility.


class GLPropCache:
    """Caches uploaded OpenGL VBO/IBO/textures for unique Empires/HL2/custom StudioMDL props."""

    def __init__(self) -> None:
        self._models: dict[tuple[str, str, int], GLPropModel | None] = {}
        self._staged: dict[tuple[str, str, int], ParsedModel | None] = {}
        self._deferred_destroy: list[GLPropModel] = []

    @staticmethod
    def _destroy_model(model: GLPropModel) -> None:
        for sub in model.submeshes:
            for vao in sub.vaos.values():
                if vao.isCreated():
                    vao.destroy()
            sub.vaos.clear()
            for vao in sub.inst_vaos.values():
                if vao.isCreated():
                    vao.destroy()
            sub.inst_vaos.clear()
            sub.vbo.destroy()
            sub.ibo.destroy()
            if sub.texture is not None:
                sub.texture.destroy()

    def drain_deferred_destroy(self) -> None:
        """Destroy models retired off-context once an OpenGL context is current."""

        if not self._deferred_destroy or QOpenGLContext.currentContext() is None:
            return
        for model in self._deferred_destroy:
            self._destroy_model(model)
        self._deferred_destroy.clear()

    @staticmethod
    def _norm_key(model_path: str, scope: str, skin: int) -> tuple[str, str, int]:
        key = model_path.replace("\\", "/").lstrip("/").lower()
        return (scope or "", key, max(0, int(skin)))

    def stage_parsed_model(
        self,
        model_path: str,
        parsed: ParsedModel | None,
        *,
        scope: str = "",
        skin: int = 0,
        force_replace: bool = False,
    ) -> None:
        """Stage an asynchronously decoded ``ParsedModel`` for zero-I/O GPU upload in ``paintGL``."""

        cache_key = self._norm_key(model_path, scope, skin)
        if force_replace and cache_key in self._models:
            old = self._models.pop(cache_key, None)
            if old is not None:
                if QOpenGLContext.currentContext() is not None:
                    self._destroy_model(old)
                else:
                    self._deferred_destroy.append(old)
        if parsed is None:
            self._staged.pop(cache_key, None)
            if cache_key not in self._models:
                self._models[cache_key] = None
            return
        self._staged[cache_key] = parsed
        if self._models.get(cache_key) is None:
            self._models.pop(cache_key, None)

    def clear_staged(self, *, preserve_scopes: tuple[str, ...] = ()) -> None:
        if not preserve_scopes:
            self._staged.clear()
            return
        keep = set(preserve_scopes)
        for key in [k for k in self._staged if k[0] not in keep]:
            self._staged.pop(key, None)

    def has_model(self, model_path: str, *, scope: str = "", skin: int = 0) -> bool:
        """True when the model is already uploaded to GPU or staged in RAM (0 disk I/O)."""

        cache_key = self._norm_key(model_path, scope, skin)
        if self._models.get(cache_key) is not None:
            return True
        return self._staged.get(cache_key) is not None

    def get_cached_bounds(
        self,
        model_path: str,
        *,
        scope: str = "",
        skin: int = 0,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """Return cached ``(bounds_min, bounds_max)`` from GPU or staged RAM without touching disk."""

        cache_key = self._norm_key(model_path, scope, skin)
        gl_model = self._models.get(cache_key)
        if gl_model is not None:
            return gl_model.bounds_min, gl_model.bounds_max
        staged = self._staged.get(cache_key)
        if staged is not None:
            return staged.bounds_min, staged.bounds_max
        return None

    def _upload_parsed(self, key: str, parsed: ParsedModel | None) -> GLPropModel | None:
        if parsed is None:
            return None
        gl_subs: list[GLPropSubmesh] = []
        for sub in parsed.submeshes:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not vbo.create():
                continue
            vbo.bind()
            upload_buffer_zero_copy(vbo, sub.vertices, reallocate=True)
            vbo.release()

            ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ibo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not ibo.create():
                vbo.destroy()
                continue
            ibo.bind()
            upload_buffer_zero_copy(ibo, sub.indices, reallocate=True)
            ibo.release()

            tex: QOpenGLTexture | None = None
            if sub.material.rgba is not None:
                tex = upload_2d_texture(
                    None,
                    sub.material.rgba,
                    has_alpha=True,
                    repeat=True,
                    mipmaps=True,
                    max_anisotropy=4.0,
                )
            is_unlit = bool(getattr(sub.material, "unlit", False))
            is_additive = bool(getattr(sub.material, "additive", False))
            is_vtx_alpha = bool(getattr(sub.material, "vertex_alpha", False))
            a_scale = float(getattr(sub.material, "alpha_scale", 1.0))
            is_alpha_test = bool(sub.material.alpha_test)
            is_soft_translucent = (bool(sub.material.translucent) or is_additive or is_vtx_alpha) and not is_alpha_test
            is_no_cull = bool(sub.material.no_cull or is_soft_translucent)
            detected_winding = detect_mesh_winding_cull_mode(sub.vertices, sub.indices)
            cull_face = 0 if (is_no_cull or is_alpha_test or is_soft_translucent) else detected_winding
            front_face = detected_winding or GL_CCW
            gl_subs.append(
                GLPropSubmesh(
                    vbo=vbo, ibo=ibo, index_count=int(sub.indices.size), texture=tex,
                    alpha_test=is_alpha_test, no_cull=is_no_cull, tint_rgb=sub.material.tint_rgb,
                    translucent=is_soft_translucent, unlit=is_unlit, additive=is_additive,
                    vertex_alpha=is_vtx_alpha, alpha_scale=a_scale,
                    cull_front_face=cull_face, front_face=front_face,
                )
            )
        if not gl_subs:
            return None
        return GLPropModel(
            model_path=key,
            submeshes=tuple(gl_subs),
            bounds_min=parsed.bounds_min,
            bounds_max=parsed.bounds_max,
        )

    def get_cached_by_scope(
        self,
        model_path: str,
        *,
        scope: str = "",
        skin: int = 0,
    ) -> GLPropModel | None:
        """Return an uploaded GPU model or upload a staged RAM model with 0 disk/VPK I/O."""

        self.drain_deferred_destroy()
        cache_key = self._norm_key(model_path, scope, skin)
        if cache_key in self._models:
            return self._models[cache_key]
        if cache_key in self._staged:
            parsed = self._staged.pop(cache_key)
            gl_model = self._upload_parsed(cache_key[1], parsed)
            self._models[cache_key] = gl_model
            return gl_model
        return None

    def get_or_upload(
        self,
        model_path: str,
        library: GameModelLibrary | ScopedModelLibrary,
        *,
        skin: int = 0,
    ) -> GLPropModel | None:
        self.drain_deferred_destroy()
        scope = getattr(library, "scope_id", "") or ""
        cache_key = self._norm_key(model_path, scope, skin)
        if cache_key in self._models:
            return self._models[cache_key]
        if cache_key in self._staged:
            parsed = self._staged.pop(cache_key)
        else:
            parsed = library.load_model(cache_key[1], skin=cache_key[2])
        gl_model = self._upload_parsed(cache_key[1], parsed)
        self._models[cache_key] = gl_model
        return gl_model

    def clear(self) -> None:
        self.drain_deferred_destroy()
        has_ctx = QOpenGLContext.currentContext() is not None
        for model in self._models.values():
            if model is None:
                continue
            if has_ctx:
                self._destroy_model(model)
            else:
                self._deferred_destroy.append(model)
        self._models.clear()
        self._staged.clear()


@dataclass
class GLVmfMaterialBatch:
    """Uploaded static/dynamic GPU VBO + textures for one VMF material group."""

    vbo: QOpenGLBuffer
    vertex_count: int
    tex0: QOpenGLTexture | None
    tex1: QOpenGLTexture | None
    tex0_inv_size: tuple[float, float]
    tex1_inv_size: tuple[float, float]
    scale0: float
    scale1: float
    seamless_scale: float
    tint_rgb: tuple[float, float, float]
    source_vertex_indices: np.ndarray | None = None
    vertices_buf: np.ndarray | None = None
    source_side_ids: np.ndarray | None = None
    base_vertices: np.ndarray | None = None
    side_id_set: frozenset[int] = frozenset()
    bounds_min: tuple[float, float, float] | None = None
    bounds_max: tuple[float, float, float] | None = None
    vao: Any = None
    vao_key: tuple[int, int] = (0, 0)
    shadow_vao: Any = None
    shadow_vao_key: tuple[int, int] = (0, 0)
    material_name: str = ""
    translucent: bool = False
    additive: bool = False
    unlit: bool = False
    alpha_scale: float = 1.0


__all__ = [
    "COLOR_FRAG",
    "COLOR_VERT",
    "GLPropCache",
    "GLPropInstanceCache",
    "GLPropModel",
    "GLPropSubmesh",
    "GLVmfMaterialBatch",
    "GL_BLEND",
    "GL_COLOR_BUFFER_BIT",
    "GL_CULL_FACE",
    "GL_DEPTH_BUFFER_BIT",
    "GL_DEPTH_TEST",
    "GL_FLOAT",
    "GL_LEQUAL",
    "GL_ONE",
    "GL_ONE_MINUS_SRC_ALPHA",
    "GL_RGBA8",
    "GL_SRC_ALPHA",
    "GL_TEXTURE_CUBE_MAP_SEAMLESS",
    "GL_TRIANGLES",
    "GL_UNSIGNED_INT",
    "HORIZON_FRAG",
    "HORIZON_VERT",
    "PROP_FRAG",
    "PROP_INSTANCE_FLOATS",
    "PROP_INSTANCE_STRIDE",
    "PROP_VERT",
    "SKYBOX_BOUNDS_FRAG",
    "SKYBOX_BOUNDS_VERT",
    "SKY_FRAG",
    "SKY_VERT",
    "TERRAIN_FRAG",
    "TERRAIN_VERT",
    "VMF_MAT_FRAG",
    "VMF_MAT_VERT",
    "WATER_FRAG",
    "WATER_VERT",
    "pack_prop_instance_buffer",
    "upload_2d_texture",
    "upload_skybox_cubemap",
]
