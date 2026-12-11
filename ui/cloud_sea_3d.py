"""OpenGL 3.3 Cloud Abyss & 1:16 Skybox Prop renderer (Preview = Export).

Renders distant 1:16 Matterhorn vista peaks (opaque, moonlit, depth-written) followed by
staggered translucent ``UnlitGeneric`` volumetric cloud banks sorted back-to-front with
soft alpha blending (``GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA``, ``glDepthMask(False)``)
for zero DX9/OpenGL sorting artifacts and crisp viewing rifts into the alpine abyss.

Layer boundary guardrail: ``ui/`` helper with **ZERO** ``source.*`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import weakref

import numpy as np
from PySide6.QtGui import QMatrix4x4, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture
from shiboken6 import VoidPtr

from core import TerrainStyle
from core.terrain.cloud_abyss_ring import (
    CLOUD_ABYSS_FOG_LAYERS,
    CloudAbyssFogLayer,
    compute_cloud_abyss_sea_extent_hu,
    synthesize_cloud_abyss_sea_rgba,
)

from .gl_scene_3d import source_angle_matrix_qmat3, upload_2d_texture

GL_BLEND = 0x0BE2
GL_CULL_FACE = 0x0B44
GL_FLOAT = 0x1406
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_SRC_ALPHA = 0x0302
GL_TRIANGLES = 0x0004
GL_UNSIGNED_INT = 0x1405

_UNIT_CLOUD_QUAD: np.ndarray = np.array(
    [
        # pos.xyz,           nrm.xyz,         uv.xy
        -1.0, -1.0, 0.0,     0.0, 0.0, 1.0,   0.0, 1.0,
         1.0, -1.0, 0.0,     0.0, 0.0, 1.0,   1.0, 1.0,
         1.0,  1.0, 0.0,     0.0, 0.0, 1.0,   1.0, 0.0,
        -1.0, -1.0, 0.0,     0.0, 0.0, 1.0,   0.0, 1.0,
         1.0,  1.0, 0.0,     0.0, 0.0, 1.0,   1.0, 0.0,
        -1.0,  1.0, 0.0,     0.0, 0.0, 1.0,   0.0, 0.0,
    ],
    dtype=np.float32,
)


class _CloudSeaGpuCache:
    """Per-canvas GL VBO + procedural cloud-sea textures (0 disk I/O, reused across frames)."""

    def __init__(self) -> None:
        self.vbo: QOpenGLBuffer | None = None
        self.fog_rgb: tuple[int, int, int] | None = None
        self.textures: dict[str, QOpenGLTexture] = {}

    def ensure_quad_vbo(self) -> QOpenGLBuffer:
        if self.vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.allocate(_UNIT_CLOUD_QUAD.tobytes(), _UNIT_CLOUD_QUAD.nbytes)
            vbo.release()
            self.vbo = vbo
        return self.vbo

    def ensure_textures(self, fog_rgb_u8: tuple[int, int, int]) -> dict[str, QOpenGLTexture]:
        if self.fog_rgb != fog_rgb_u8 or not self.textures:
            r, g, b = fog_rgb_u8
            for variant in ("deep", "wisp"):
                rgba = synthesize_cloud_abyss_sea_rgba(r, g, b, variant=variant)
                self.textures[variant] = upload_2d_texture(
                    self.textures.get(variant),
                    rgba,
                    has_alpha=True,
                    repeat=False,
                    mipmaps=True,
                )
            self.fog_rgb = fog_rgb_u8
        return self.textures

    def destroy(self) -> None:
        """Destroy cached cloud-sea textures and quad VBO (context must be current)."""
        for tex in self.textures.values():
            tex.destroy()
        self.textures.clear()
        if self.vbo is not None:
            self.vbo.destroy()
            self.vbo = None
        self.fog_rgb = None


_CANVAS_CLOUD_CACHE: weakref.WeakKeyDictionary[Any, _CloudSeaGpuCache] = weakref.WeakKeyDictionary()


def _get_cloud_sea_gpu_cache(canvas: Any) -> _CloudSeaGpuCache:
    cache = _CANVAS_CLOUD_CACHE.get(canvas)
    if cache is None:
        cache = _CloudSeaGpuCache()
        _CANVAS_CLOUD_CACHE[canvas] = cache
    return cache


def cleanup_canvas_cloud_sea_gpu_cache(canvas: Any) -> None:
    """Destroy and evict any procedural cloud-sea GL resources owned by ``canvas``."""

    cache = _CANVAS_CLOUD_CACHE.pop(canvas, None)
    if cache is not None:
        cache.destroy()


def is_cloud_sea_instance(model_path: str, instance: Any) -> bool:
    """Return True when ``instance`` is a translucent volumetric cloud-sea prop."""

    kind = str(getattr(instance, "kind_id", "") or "").lower()
    if kind == "skybox_cloud":
        return True
    low = str(model_path or "").lower()
    return "cloud_bank" in low


def split_sky_prop_groups(
    groups: Mapping[str, Sequence[Any]],
) -> tuple[dict[str, list[Any]], list[tuple[str, Any]]]:
    """Partition 3D-skybox props into ``(opaque_groups, translucent_cloud_items)``."""

    opaque: dict[str, list[Any]] = {}
    clouds: list[tuple[str, Any]] = []
    for model_path, instances in groups.items():
        if not instances:
            continue
        op_list: list[Any] = []
        for inst in instances:
            if is_cloud_sea_instance(model_path, inst):
                clouds.append((model_path, inst))
            else:
                op_list.append(inst)
        if op_list:
            opaque[model_path] = op_list
    return opaque, clouds


def sort_cloud_instances_back_to_front(
    cloud_items: Sequence[tuple[str, Any]],
    eye_xyz: tuple[float, float, float],
    *,
    z_scale: float = 1.0,
) -> list[tuple[str, Any]]:
    """Sort translucent cloud-bank instances strictly back-to-front from ``eye_xyz``."""

    ex, ey, ez = float(eye_xyz[0]), float(eye_xyz[1]), float(eye_xyz[2])
    zs = float(z_scale)

    def _dist_sq(item: tuple[str, Any]) -> float:
        inst = item[1]
        dx = float(inst.x) - ex
        dy = float(inst.y) - ey
        dz = float(inst.z) * zs - ez
        return dx * dx + dy * dy + dz * dz

    return sorted(cloud_items, key=_dist_sq, reverse=True)


def draw_cloud_sea_and_sky_props(
    gl: Any,
    groups: Mapping[str, Sequence[Any]],
    *,
    draw_opaque_fn: Callable[[dict[str, list[Any]]], bool],
    prop_prog: Any,
    prop_cache: Any,
    model_lib: Any,
    q_mvp: QMatrix4x4,
    z_scale: float,
    world_size_hu: tuple[float, float],
    sun_vec: QVector3D,
    sun_rgb: tuple[float, float, float],
    sun_gain: float,
    ambient_rgb: tuple[float, float, float],
    ambient_gain: float,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    fog_color2: tuple[float, float, float],
    fog_dir: tuple[float, float, float],
    fog_max_density: float,
    show_fog: bool,
    fog_start: float,
    fog_end: float,
    fog_layers: Sequence[CloudAbyssFogLayer] = (),
    cloud_sea_half_extent_hu: float = 0.0,
    cloud_gpu_cache: _CloudSeaGpuCache | None = None,
) -> bool:
    """Draw opaque 3D-skybox peaks/trees, 4-layer height-fog cloud sea, then sorted cloud banks."""

    if not groups and not fog_layers:
        return False
    opaque_groups, cloud_items = split_sky_prop_groups(groups) if groups else ({}, [])
    drew_any = False
    if opaque_groups:
        drew_any = bool(draw_opaque_fn(opaque_groups)) or drew_any

    has_fog_planes = bool(fog_layers) and cloud_gpu_cache is not None and cloud_sea_half_extent_hu > 0.0
    has_clouds = bool(cloud_items) and model_lib is not None
    if (not has_fog_planes and not has_clouds) or prop_prog is None:
        return drew_any

    sorted_clouds = (
        sort_cloud_instances_back_to_front(
            cloud_items,
            (float(eye_vec.x()), float(eye_vec.y()), float(eye_vec.z())),
            z_scale=float(z_scale),
        )
        if has_clouds
        else []
    )

    prog = prop_prog
    prog.bind()
    prog.setUniformValue("uMVP", q_mvp)
    gl.glUniform1f(prog.uniformLocation("uZScale"), float(z_scale))
    gl.glUniform2f(prog.uniformLocation("uWorldSize"), float(world_size_hu[0]), float(world_size_hu[1]))
    prog.setUniformValue("uSunDir", sun_vec)
    prog.setUniformValue("uSunRgb", QVector3D(*sun_rgb))
    gl.glUniform1f(prog.uniformLocation("uSunGain"), float(sun_gain))
    prog.setUniformValue("uAmbientRgb", QVector3D(*ambient_rgb))
    gl.glUniform1f(prog.uniformLocation("uAmbientGain"), float(ambient_gain))
    prog.setUniformValue("uEyePos", eye_vec)
    prog.setUniformValue("uFogColor", fog_vec)
    prog.setUniformValue("uFogColor2", QVector3D(*fog_color2))
    prog.setUniformValue("uFogDir", QVector3D(*fog_dir))
    gl.glUniform1f(prog.uniformLocation("uFogMaxDensity"), float(fog_max_density))
    gl.glUniform1i(prog.uniformLocation("uUseFog"), 1 if show_fog else 0)
    gl.glUniform1f(prog.uniformLocation("uFogStart"), float(fog_start))
    gl.glUniform1f(prog.uniformLocation("uFogEnd"), float(fog_end))
    gl.glUniform1i(prog.uniformLocation("uHasLightTex"), 0)
    gl.glUniform1i(prog.uniformLocation("uShadowsEnabled"), 0)
    loc_ghost_alpha = prog.uniformLocation("uGhostAlpha")
    gl.glUniform1f(loc_ghost_alpha, 1.0)
    gl.glUniform1f(prog.uniformLocation("uGhostMix"), 0.0)
    gl.glUniform1i(prog.uniformLocation("uUseInstancing"), 0)

    a_pos = prog.attributeLocation("aPos")
    a_nrm = prog.attributeLocation("aNormal")
    a_uv = prog.attributeLocation("aUv")
    loc_pos = prog.uniformLocation("uPos")
    loc_rot = prog.uniformLocation("uRotMat")
    loc_scale = prog.uniformLocation("uScale")
    loc_has_tex = prog.uniformLocation("uHasPropTex")
    loc_tex = prog.uniformLocation("uPropTex")
    loc_alpha = prog.uniformLocation("uAlphaTest")
    loc_trans = prog.uniformLocation("uTranslucent")
    loc_unlit = prog.uniformLocation("uUnlit")
    loc_tint = prog.uniformLocation("uTintRgb")
    stride = 8 * 4

    gl.glEnable(GL_BLEND)
    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(False)
    gl.glDisable(GL_CULL_FACE)

    try:
        # 1) Multi-layer faux-volumetric height-fog cloud sea (strictly bottom-to-top, Preview = Export).
        if has_fog_planes and cloud_gpu_cache is not None:
            fog_u8 = (
                max(0, min(255, int(round(float(fog_vec.x()) * 255.0)))),
                max(0, min(255, int(round(float(fog_vec.y()) * 255.0)))),
                max(0, min(255, int(round(float(fog_vec.z()) * 255.0)))),
            )
            textures = cloud_gpu_cache.ensure_textures(fog_u8)
            quad_vbo = cloud_gpu_cache.ensure_quad_vbo()
            quad_vbo.bind()
            prog.enableAttributeArray(a_pos)
            prog.enableAttributeArray(a_nrm)
            prog.enableAttributeArray(a_uv)
            prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
            prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
            prog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)
            gl.glUniform1i(loc_alpha, 0)
            gl.glUniform1i(loc_trans, 1)
            gl.glUniform1i(loc_unlit, 1)
            gl.glUniform1f(loc_scale, float(cloud_sea_half_extent_hu))
            # Compensate for prop_prog's 1.34x HDR unlit-translucent boost so OpenGL matches Source DX9.
            prog.setUniformValue(loc_tint, QVector3D(0.76, 0.76, 0.76))
            for layer in sorted(fog_layers, key=lambda item: item.z_hu):
                tex = textures.get(layer.variant)
                if tex is None:
                    continue
                drew_any = True
                gl.glUniform3f(loc_pos, 0.0, 0.0, float(layer.z_hu))
                prog.setUniformValue(
                    loc_rot,
                    source_angle_matrix_qmat3(0.0, 90.0 if layer.rotate_90 else 0.0, 0.0),
                )
                gl.glUniform1f(loc_ghost_alpha, float(layer.alpha))
                tex.bind(0)
                gl.glUniform1i(loc_tex, 0)
                gl.glUniform1i(loc_has_tex, 1)
                gl.glDrawArrays(GL_TRIANGLES, 0, 6)
                tex.release(0)
            prog.disableAttributeArray(a_pos)
            prog.disableAttributeArray(a_nrm)
            prog.disableAttributeArray(a_uv)
            quad_vbo.release()
            gl.glUniform1f(loc_ghost_alpha, 1.0)

        # 2) Billowing 3D volumetric cloud-bank props sorted strictly back-to-front.
        for model_path, inst in sorted_clouds:
            gl_model = prop_cache.get_or_upload(model_path, model_lib, skin=int(getattr(inst, "skin", 0)))
            if gl_model is None:
                continue
            drew_any = True
            gl.glUniform3f(loc_pos, float(inst.x), float(inst.y), float(inst.z))
            prog.setUniformValue(
                loc_rot,
                source_angle_matrix_qmat3(
                    float(getattr(inst, "pitch_degrees", 0.0)),
                    float(inst.yaw_degrees),
                    float(getattr(inst, "roll_degrees", 0.0)),
                ),
            )
            gl.glUniform1f(loc_scale, float(inst.scale))
            for sub in gl_model.submeshes:
                gl.glUniform1i(loc_alpha, 0)
                gl.glUniform1i(loc_trans, 1 if sub.translucent else 1)
                gl.glUniform1i(loc_unlit, 1 if sub.unlit else 1)
                prog.setUniformValue(loc_tint, QVector3D(*sub.tint_rgb))
                if sub.texture is not None:
                    sub.texture.bind(0)
                    gl.glUniform1i(loc_tex, 0)
                    gl.glUniform1i(loc_has_tex, 1)
                else:
                    gl.glUniform1i(loc_has_tex, 0)
                sub.vbo.bind()
                sub.ibo.bind()
                prog.enableAttributeArray(a_pos)
                prog.enableAttributeArray(a_nrm)
                prog.enableAttributeArray(a_uv)
                prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
                prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
                prog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)
                gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
                prog.disableAttributeArray(a_pos)
                prog.disableAttributeArray(a_nrm)
                prog.disableAttributeArray(a_uv)
                sub.ibo.release()
                sub.vbo.release()
                if sub.texture is not None:
                    sub.texture.release(0)
    finally:
        gl.glUniform1f(loc_ghost_alpha, 1.0)
        gl.glUniform1i(loc_trans, 0)
        gl.glUniform1i(loc_unlit, 0)
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
        prog.release()

    return drew_any


def draw_canvas_cloud_sea_and_sky_props(
    canvas: Any,
    gl: Any,
    q_mvp: QMatrix4x4,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    fog_start: float,
    fog_end: float,
    draw_opaque_fn: Callable[[dict[str, list[Any]]], bool],
) -> bool:
    """Viewport convenience wrapper dispatching opaque skybox props & multi-layer cloud sea."""

    groups = getattr(canvas, "_sky_tree_instances_by_model", None) or {}
    terrain = getattr(canvas, "_terrain_result", None)
    is_cloud_abyss = terrain is not None and getattr(terrain, "style", None) is TerrainStyle.MOUNTAIN_FORTRESS
    if not groups and not is_cloud_abyss:
        return False
    fog_layers: tuple[CloudAbyssFogLayer, ...] = CLOUD_ABYSS_FOG_LAYERS if is_cloud_abyss else ()
    sea_extent = (
        compute_cloud_abyss_sea_extent_hu(float(canvas._world_size_hu[0]), float(canvas._world_size_hu[1]))
        if is_cloud_abyss
        else 0.0
    )
    gpu_cache = _get_cloud_sea_gpu_cache(canvas) if is_cloud_abyss else None
    return draw_cloud_sea_and_sky_props(
        gl,
        groups,
        draw_opaque_fn=draw_opaque_fn,
        prop_prog=canvas._prop_prog,
        prop_cache=canvas._prop_cache,
        model_lib=canvas._get_model_library(),
        q_mvp=q_mvp,
        z_scale=float(canvas.z_scale),
        world_size_hu=canvas._world_size_hu,
        sun_vec=sun_vec,
        sun_rgb=canvas._gpu_sun_rgb,
        sun_gain=float(canvas._gpu_sun_gain),
        ambient_rgb=canvas._gpu_ambient_rgb,
        ambient_gain=float(canvas._gpu_ambient_gain),
        eye_vec=eye_vec,
        fog_vec=fog_vec,
        fog_color2=canvas._fog_color2,
        fog_dir=canvas._fog_dir,
        fog_max_density=float(canvas._fog_max_density),
        show_fog=bool(canvas.show_fog),
        fog_start=float(fog_start),
        fog_end=float(fog_end),
        fog_layers=fog_layers,
        cloud_sea_half_extent_hu=sea_extent,
        cloud_gpu_cache=gpu_cache,
    )


__all__ = [
    "cleanup_canvas_cloud_sea_gpu_cache",
    "draw_canvas_cloud_sea_and_sky_props",
    "draw_cloud_sea_and_sky_props",
    "is_cloud_sea_instance",
    "sort_cloud_instances_back_to_front",
    "split_sky_prop_groups",
]
