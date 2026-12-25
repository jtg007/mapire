"""OpenGL 3.3 Cloud Abyss & 1:16 Skybox Prop renderer (Preview = Export).

Renders distant 1:16 Matterhorn vista peaks (opaque, moonlit, depth-written) followed by
staggered translucent ``UnlitGeneric`` volumetric cloud banks sorted back-to-front with
soft alpha blending (``GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA``, ``glDepthMask(False)``).
Consecutive same-model/skin clouds in back-to-front order are hardware-instanced via
``glDrawElementsInstanced`` + per-submesh VAOs without violating painter's order.

Layer boundary guardrail: ``ui/`` helper with **ZERO** ``source.*`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import weakref

import numpy as np
from PySide6.QtGui import QMatrix4x4, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture, QOpenGLVertexArrayObject
from shiboken6 import VoidPtr

from core import TerrainStyle
from core.terrain.cloud_abyss_ring import (
    CLOUD_ABYSS_FOG_LAYERS,
    CloudAbyssFogLayer,
    compute_cloud_abyss_sea_extent_hu,
    synthesize_cloud_abyss_sea_rgba,
)

from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_program_cache import (
    GLProgramCache,
    aabb_intersects_frustum,
    bind_prop_submesh_vao,
)
from .gl_prop_instance_cache import pack_prop_instance_buffer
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
    """Per-canvas GL VBO/VAO + procedural cloud-sea textures + instanced cloud-run VBO pool."""

    def __init__(self) -> None:
        self.vbo: QOpenGLBuffer | None = None
        self.quad_vao: QOpenGLVertexArrayObject | None = None
        self.quad_vao_prog_id: int = 0
        self.fog_rgb: tuple[int, int, int] | None = None
        self.textures: dict[str, QOpenGLTexture] = {}
        self._run_vbos: list[tuple[QOpenGLBuffer, int]] = []

    def ensure_quad_vbo(self) -> QOpenGLBuffer:
        if self.vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            upload_buffer_zero_copy(vbo, _UNIT_CLOUD_QUAD, reallocate=True)
            vbo.release()
            self.vbo = vbo
        return self.vbo

    def bind_quad_vao(self, locs: Any) -> QOpenGLVertexArrayObject | None:
        quad_vbo = self.ensure_quad_vbo()
        pid = int(locs.program_id)
        if self.quad_vao is not None and self.quad_vao_prog_id == pid and self.quad_vao.isCreated():
            self.quad_vao.bind()
            return self.quad_vao
        if self.quad_vao is not None and self.quad_vao.isCreated():
            self.quad_vao.destroy()
        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            return None
        prog = locs.prog
        vao.bind()
        quad_vbo.bind()
        for attr_name, comp_count, byte_offset in (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)):
            loc = locs.attrib(attr_name)
            if loc >= 0:
                prog.enableAttributeArray(loc)
                prog.setAttributeBuffer(loc, GL_FLOAT, byte_offset, comp_count, 8 * 4)
        quad_vbo.release()
        self.quad_vao = vao
        self.quad_vao_prog_id = pid
        return vao

    def upload_cloud_run_vbo(self, run_idx: int, instances: Sequence[object]) -> QOpenGLBuffer | None:
        buf = pack_prop_instance_buffer(instances)
        if buf.size == 0:
            return None
        need_bytes = int(buf.nbytes)
        while len(self._run_vbos) <= run_idx:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                return None
            self._run_vbos.append((vbo, 0))
        vbo, cap_bytes = self._run_vbos[run_idx]
        vbo.bind()
        if cap_bytes >= need_bytes:
            upload_buffer_zero_copy(vbo, buf, offset_bytes=0, reallocate=False)
        else:
            upload_buffer_zero_copy(vbo, buf, reallocate=True)
            self._run_vbos[run_idx] = (vbo, need_bytes)
        vbo.release()
        return vbo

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
        """Destroy cached cloud-sea textures, quad VAO/VBO, and run instance VBOs (context current)."""
        for tex in self.textures.values():
            tex.destroy()
        self.textures.clear()
        if self.quad_vao is not None:
            if self.quad_vao.isCreated():
                self.quad_vao.destroy()
            self.quad_vao = None
            self.quad_vao_prog_id = 0
        if self.vbo is not None:
            self.vbo.destroy()
            self.vbo = None
        for vbo, _cap in self._run_vbos:
            vbo.destroy()
        self._run_vbos.clear()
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


def group_sorted_cloud_runs(
    sorted_clouds: Sequence[tuple[str, Any]],
) -> list[tuple[str, int, list[Any]]]:
    """Batch consecutive back-to-front clouds sharing ``(model_path, skin)`` for hardware instancing."""

    runs: list[tuple[str, int, list[Any]]] = []
    for model_path, inst in sorted_clouds:
        skin = int(getattr(inst, "skin", 0))
        if runs and runs[-1][0] == model_path and runs[-1][1] == skin:
            runs[-1][2].append(inst)
        else:
            runs.append((model_path, skin, [inst]))
    return runs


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
    prog_cache: GLProgramCache | None = None,
    frustum_planes: tuple = (),
) -> bool:
    """Draw opaque 3D-skybox peaks/trees, 4-layer height-fog cloud sea, then instanced sorted cloud banks."""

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
    cloud_runs = group_sorted_cloud_runs(sorted_clouds) if sorted_clouds else []

    prog = prop_prog
    pcache = prog_cache if prog_cache is not None else GLProgramCache()
    locs = pcache.for_program(prog)
    prog.bind()
    locs.set_mat4("uMVP", q_mvp)
    locs.set_float(gl, "uZScale", float(z_scale))
    locs.set_2f(gl, "uWorldSize", float(world_size_hu[0]), float(world_size_hu[1]))
    locs.set_vec3_obj(gl, "uSunDir", sun_vec)
    locs.set_3f(gl, "uSunRgb", *sun_rgb)
    locs.set_float(gl, "uSunGain", float(sun_gain))
    locs.set_3f(gl, "uAmbientRgb", *ambient_rgb)
    locs.set_float(gl, "uAmbientGain", float(ambient_gain))
    locs.set_vec3_obj(gl, "uEyePos", eye_vec)
    locs.set_vec3_obj(gl, "uFogColor", fog_vec)
    locs.set_3f(gl, "uFogColor2", *fog_color2)
    locs.set_3f(gl, "uFogDir", *fog_dir)
    locs.set_float(gl, "uFogMaxDensity", float(fog_max_density))
    locs.set_int(gl, "uUseFog", 1 if show_fog else 0)
    locs.set_float(gl, "uFogStart", float(fog_start))
    locs.set_float(gl, "uFogEnd", float(fog_end))
    locs.set_int(gl, "uHasLightTex", 0)
    locs.set_int(gl, "uShadowsEnabled", 0)
    loc_ghost_alpha = locs.uniform("uGhostAlpha")
    if loc_ghost_alpha >= 0:
        gl.glUniform1f(loc_ghost_alpha, 1.0)
    locs.set_float(gl, "uGhostMix", 0.0)
    loc_use_inst = locs.uniform("uUseInstancing")
    if loc_use_inst >= 0:
        gl.glUniform1i(loc_use_inst, 0)

    loc_pos = locs.uniform("uPos")
    loc_rot = locs.uniform("uRotMat")
    loc_scale = locs.uniform("uScale")
    loc_has_tex = locs.uniform("uHasPropTex")
    loc_tex = locs.uniform("uPropTex")
    loc_alpha = locs.uniform("uAlphaTest")
    loc_trans = locs.uniform("uTranslucent")
    loc_unlit = locs.uniform("uUnlit")
    loc_tint = locs.uniform("uTintRgb")
    can_instance = (
        cloud_gpu_cache is not None
        and hasattr(gl, "glDrawElementsInstanced")
        and hasattr(gl, "glVertexAttribDivisor")
        and locs.attrib("aInstPosScale") >= 0
        and locs.attrib("aInstRot0") >= 0
        and locs.attrib("aInstRot1") >= 0
        and locs.attrib("aInstRot2") >= 0
    )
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
            qvao = cloud_gpu_cache.bind_quad_vao(locs)
            if qvao is None:
                quad_vbo = cloud_gpu_cache.ensure_quad_vbo()
                quad_vbo.bind()
                a_pos, a_nrm, a_uv = locs.attrib("aPos"), locs.attrib("aNormal"), locs.attrib("aUv")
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
            gl.glUniform3f(loc_tint, 0.76, 0.76, 0.76)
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
            if qvao is not None:
                qvao.release()
            else:
                a_pos, a_nrm, a_uv = locs.attrib("aPos"), locs.attrib("aNormal"), locs.attrib("aUv")
                prog.disableAttributeArray(a_pos)
                prog.disableAttributeArray(a_nrm)
                prog.disableAttributeArray(a_uv)
                cloud_gpu_cache.ensure_quad_vbo().release()
            gl.glUniform1f(loc_ghost_alpha, 1.0)

        # 2) Billowing 3D volumetric cloud-bank props sorted strictly back-to-front (consecutive runs instanced).
        run_slot = 0
        for model_path, skin_idx, run_instances in cloud_runs:
            gl_model = prop_cache.get_or_upload(model_path, model_lib, skin=skin_idx)
            if gl_model is None:
                continue
            visible_run = run_instances
            if frustum_planes:
                rx = max(abs(float(gl_model.bounds_min[0])), abs(float(gl_model.bounds_max[0])))
                ry = max(abs(float(gl_model.bounds_min[1])), abs(float(gl_model.bounds_max[1])))
                rz = max(abs(float(gl_model.bounds_min[2])), abs(float(gl_model.bounds_max[2])))
                base_r = float(np.sqrt(rx * rx + ry * ry + rz * rz))
                visible_run = [
                    inst
                    for inst in run_instances
                    if aabb_intersects_frustum(
                        frustum_planes,
                        (float(inst.x) - base_r * abs(float(inst.scale)), float(inst.y) - base_r * abs(float(inst.scale)), float(inst.z) - base_r * abs(float(inst.scale))),
                        (float(inst.x) + base_r * abs(float(inst.scale)), float(inst.y) + base_r * abs(float(inst.scale)), float(inst.z) + base_r * abs(float(inst.scale))),
                        z_scale=float(z_scale),
                    )
                ]
                if not visible_run:
                    continue
            drew_any = True
            run_vbo = (
                cloud_gpu_cache.upload_cloud_run_vbo(run_slot, visible_run)
                if (can_instance and cloud_gpu_cache is not None and len(visible_run) > 1)
                else None
            )
            if run_vbo is not None:
                run_slot += 1
            for sub in gl_model.submeshes:
                gl.glUniform1i(loc_alpha, 0)
                gl.glUniform1i(loc_trans, 1)
                gl.glUniform1i(loc_unlit, 1)
                gl.glUniform3f(loc_tint, float(sub.tint_rgb[0]), float(sub.tint_rgb[1]), float(sub.tint_rgb[2]))
                if sub.texture is not None:
                    sub.texture.bind(0)
                    gl.glUniform1i(loc_tex, 0)
                    gl.glUniform1i(loc_has_tex, 1)
                else:
                    gl.glUniform1i(loc_has_tex, 0)

                svao = bind_prop_submesh_vao(sub, locs, gl=gl, inst_vbo=run_vbo, include_normal=True)
                if svao is not None:
                    if run_vbo is not None:
                        gl.glUniform1i(loc_use_inst, 1)
                        gl.glDrawElementsInstanced(
                            GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), len(visible_run)
                        )
                    else:
                        gl.glUniform1i(loc_use_inst, 0)
                        for inst in visible_run:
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
                            gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
                    svao.release()
                else:
                    a_pos, a_nrm, a_uv = locs.attrib("aPos"), locs.attrib("aNormal"), locs.attrib("aUv")
                    gl.glUniform1i(loc_use_inst, 0)
                    sub.vbo.bind()
                    sub.ibo.bind()
                    prog.enableAttributeArray(a_pos)
                    prog.enableAttributeArray(a_nrm)
                    prog.enableAttributeArray(a_uv)
                    prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
                    prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
                    prog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)
                    for inst in visible_run:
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
                        gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
                    prog.disableAttributeArray(a_pos)
                    prog.disableAttributeArray(a_nrm)
                    prog.disableAttributeArray(a_uv)
                    sub.ibo.release()
                    sub.vbo.release()
                if sub.texture is not None:
                    sub.texture.release(0)
    finally:
        if loc_use_inst >= 0:
            gl.glUniform1i(loc_use_inst, 0)
        if loc_ghost_alpha >= 0:
            gl.glUniform1f(loc_ghost_alpha, 1.0)
        if loc_trans >= 0:
            gl.glUniform1i(loc_trans, 0)
        if loc_unlit >= 0:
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
    *,
    frustum_planes: tuple = (),
) -> bool:
    """Viewport convenience wrapper dispatching opaque skybox props & instanced multi-layer cloud sea."""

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
    gpu_cache = _get_cloud_sea_gpu_cache(canvas)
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
        prog_cache=getattr(canvas, "_prog_cache", None),
        frustum_planes=frustum_planes,
    )


__all__ = [
    "cleanup_canvas_cloud_sea_gpu_cache",
    "draw_canvas_cloud_sea_and_sky_props",
    "draw_cloud_sea_and_sky_props",
    "group_sorted_cloud_runs",
    "is_cloud_sea_instance",
    "sort_cloud_instances_back_to_front",
    "split_sky_prop_groups",
]
