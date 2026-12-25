"""OpenGL 3.3 Core skybox, horizon ring, and main heightfield passes extracted from ``ui/viewport_3d.py``.

Behavior-neutral structural extraction (Etappe 3.0) preserving zero-growth headroom on
``ui/viewport_3d.py``. Zero ``source.*``, ``tools.*``, or ``mapire_native`` imports.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QMatrix4x4, QVector3D
from shiboken6 import VoidPtr

from .gl_program_cache import GL_BACK, GL_CCW
from .gl_scene_3d import (
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LEQUAL,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
)
from .accent_lights_3d import bind_gpu_terrain_uniforms
from .viewport_3d_vmf_mesh import bind_mvp_z_and_cutaway_3d


def _qmat4(mat) -> QMatrix4x4:
    return QMatrix4x4(*[float(v) for v in mat.ravel()])


def draw_sky_horizon_and_terrain_3d(
    canvas: Any,
    gl: Any,
    *,
    inv_vp: Any,
    q_mvp: QMatrix4x4,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    fog2_vec: QVector3D,
    fog_dir_vec: QVector3D,
    fog_max_d: float,
    dyn_fog_start: float,
    dyn_fog_end: float,
    shadows_on: bool,
    q_light_mvp: QMatrix4x4,
    shadow_texel: float,
    fast_triplanar: int,
    fast_pcf: int,
    frustum_planes: tuple = (),
) -> bool:
    """Render passes 1–3 (skybox, textured 3D horizon ring, terrain heightfield).

    Returns ``True`` when the textured 3D horizon ring was rendered.
    """

    # 1) Skybox (real 6-face Source cubemap when loaded, else procedural atmospheric gradient)
    gl.glDisable(GL_DEPTH_TEST)
    gl.glDepthMask(False)
    if canvas._sky_prog is not None and canvas._sky_vbo is not None:
        slocs = canvas._prog_cache.for_program(canvas._sky_prog)
        canvas._sky_prog.bind()
        slocs.set_mat4("uInvVP", _qmat4(inv_vp))
        slocs.set_vec3_obj(gl, "uSunDir", sun_vec)
        slocs.set_vec3_obj(gl, "uFogColor", fog_vec)
        slocs.set_3f(gl, "uZenithColor", *canvas._zenith_color)
        slocs.set_3f(gl, "uSunColor", *canvas._sun_color)
        has_cube = canvas._sky_cube_tex is not None
        slocs.set_int(gl, "uHasSkyCube", 1 if has_cube else 0)
        slocs.set_int(gl, "uShowSunDisc", 1 if canvas._env_sun_enabled else 0)
        if has_cube and canvas._sky_cube_tex is not None:
            canvas._sky_cube_tex.bind(0)
            slocs.set_int(gl, "uSkyCube", 0)
        svao = canvas._vao_cache.bind_mesh_vao(
            "sky", slocs, canvas._sky_vbo, (("aPos", 2, 0),), stride_bytes=8, parent=canvas
        )
        if svao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            svao.release()
        else:
            canvas._vao.bind()
            canvas._sky_vbo.bind()
            pos_loc = slocs.attrib("aPos")
            canvas._sky_prog.enableAttributeArray(pos_loc)
            canvas._sky_prog.setAttributeBuffer(pos_loc, GL_FLOAT, 0, 2, 8)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            canvas._sky_prog.disableAttributeArray(pos_loc)
            canvas._sky_vbo.release()
            canvas._vao.release()
        if has_cube and canvas._sky_cube_tex is not None:
            canvas._sky_cube_tex.release(0)
        canvas._sky_prog.release()

    gl.glDepthMask(True)
    gl.glEnable(GL_DEPTH_TEST)
    gl.glDepthFunc(GL_LEQUAL)

    # 2) Textured 3D-skybox mountain horizon ring (when GPU biome textures are available)
    used_textured_horizon = False
    if (
        canvas._scene_backend is None
        and canvas.show_horizon
        and canvas._horizon_prog is not None
        and canvas._horizon_vbo is not None
        and canvas._horizon_vert_count > 0
        and canvas._gpu_sky_tex0 is not None
        and canvas._gpu_sky_tex1 is not None
    ):
        used_textured_horizon = True
        hprog = canvas._horizon_prog
        hlocs = canvas._prog_cache.for_program(hprog)
        hprog.bind()
        hlocs.set_mat4("uMVP", q_mvp)
        hlocs.set_float(gl, "uZScale", float(canvas.z_scale))
        canvas._gpu_sky_tex0.bind(0)
        canvas._gpu_sky_tex1.bind(1)
        has_sky_sand = (
            canvas._gpu_water_level is not None
            and canvas._gpu_has_path
            and canvas._gpu_path_tex1 is not None
        )
        sand_tex = canvas._gpu_path_tex1 if has_sky_sand else canvas._gpu_sky_tex0
        sand_tex.bind(2)
        has_border_maps = (
            canvas._gpu_terrain_ready
            and canvas._gpu_light_tex is not None
            and canvas._gpu_splat_tex is not None
        )
        if has_border_maps:
            canvas._gpu_light_tex.bind(3)
            canvas._gpu_splat_tex.bind(4)
        for name, unit in (("uSkyTex0", 0), ("uSkyTex1", 1), ("uSkySandTex", 2), ("uLightTex", 3), ("uSplatTex", 4)):
            hlocs.set_int(gl, name, unit)
        hlocs.set_int(gl, "uHasBorderMaps", 1 if has_border_maps else 0)
        hlocs.set_float(gl, "uSkyScale0", float(canvas._gpu_sky_scale0))
        hlocs.set_float(gl, "uSkyScale1", float(canvas._gpu_sky_scale1))
        hlocs.set_float(gl, "uSkySandScale", float(canvas._gpu_path_scale1 if has_sky_sand else canvas._gpu_sky_scale0))
        hlocs.set_int(gl, "uHasSand", 1 if has_sky_sand else 0)
        hlocs.set_int(gl, "uHasWater", 1 if canvas._gpu_water_level is not None else 0)
        hlocs.set_float(gl, "uWaterLevel", float(canvas._gpu_water_level or 0.0))
        hlocs.set_2f(gl, "uMapHalfSize", float(canvas._world_size_hu[0]) * 0.5, float(canvas._world_size_hu[1]) * 0.5)
        hlocs.set_vec3_obj(gl, "uSunDir", sun_vec)
        hlocs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
        hlocs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
        hlocs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
        hlocs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
        hlocs.set_vec3_obj(gl, "uEyePos", eye_vec)
        hlocs.set_vec3_obj(gl, "uFogColor", fog_vec)
        hlocs.set_vec3_obj(gl, "uFogColor2", fog2_vec)
        hlocs.set_vec3_obj(gl, "uFogDir", fog_dir_vec)
        hlocs.set_float(gl, "uFogMaxDensity", fog_max_d)
        hlocs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
        hlocs.set_float(gl, "uFogStart", float(dyn_fog_start))
        hlocs.set_float(gl, "uFogEnd", float(dyn_fog_end))
        hlocs.set_int(gl, "uFastTriplanar", fast_triplanar)

        hvao = canvas._vao_cache.bind_mesh_vao(
            "horizon",
            hlocs,
            canvas._horizon_vbo,
            (("aPos", 3, 0), ("aNormal", 3, 12), ("aAlpha", 1, 24)),
            stride_bytes=28,
            parent=canvas,
        )
        if hvao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, canvas._horizon_vert_count)
            hvao.release()
        if has_border_maps:
            canvas._gpu_splat_tex.release(4)
            canvas._gpu_light_tex.release(3)
        sand_tex.release(2)
        canvas._gpu_sky_tex1.release(1)
        canvas._gpu_sky_tex0.release(0)
        hprog.release()

    # 3) Main terrain heightfield mesh (high-res GPU world-space tiling or fallback base texture)
    if (
        canvas._scene_backend is None
        and canvas._terrain_prog is not None
        and canvas._terrain_index_count > 0
        and canvas._base_tex is not None
        and canvas._terrain_vbo is not None
        and canvas._terrain_ibo is not None
    ):
        tprog = canvas._terrain_prog
        tlocs = canvas._prog_cache.for_program(tprog)
        tprog.bind()
        bind_mvp_z_and_cutaway_3d(gl, tprog, q_mvp, canvas, locs=tlocs)
        tlocs.set_vec3_obj(gl, "uSunDir", sun_vec)
        tlocs.set_vec3_obj(gl, "uEyePos", eye_vec)
        tlocs.set_vec3_obj(gl, "uFogColor", fog_vec)
        tlocs.set_vec3_obj(gl, "uFogColor2", fog2_vec)
        tlocs.set_vec3_obj(gl, "uFogDir", fog_dir_vec)
        tlocs.set_float(gl, "uFogMaxDensity", fog_max_d)
        tlocs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
        tlocs.set_float(gl, "uFogStart", float(dyn_fog_start))
        tlocs.set_float(gl, "uFogEnd", float(dyn_fog_end))
        tlocs.set_int(gl, "uPreLit", 1 if canvas._pre_lit else 0)
        tlocs.set_int(gl, "uUseOverlay", 1 if canvas._has_overlay_tex else 0)
        tlocs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
        tlocs.set_int(gl, "uShadowFastPcf", fast_pcf)
        tlocs.set_int(gl, "uFastTriplanar", fast_triplanar)
        tlocs.set_mat4("uLightMVP", q_light_mvp)
        tlocs.set_float(gl, "uShadowTexelSize", shadow_texel)
        if shadows_on:
            canvas._shadow_map.bind_texture(gl, 9)
            tlocs.set_int(gl, "uShadowMap", 9)

        use_gpu = (
            canvas._gpu_terrain_ready
            and canvas._gpu_main_tex0 is not None
            and canvas._gpu_main_tex1 is not None
            and canvas._gpu_splat_tex is not None
            and canvas._gpu_light_tex is not None
            and canvas._gpu_track_tex is not None
        )
        tlocs.set_int(gl, "uUseGpuTerrain", 1 if use_gpu else 0)
        tlocs.set_int(gl, "uShowWireframe", 1 if canvas.show_wireframe else 0)
        if canvas._terrain_result is not None:
            hf_wf = canvas._terrain_result.heightfield
            gx_c = float(max(1, hf_wf.grid_width - 1))
            gy_c = float(max(1, hf_wf.grid_height - 1))
            tlocs.set_2f(gl, "uGridCells", gx_c, gy_c)
            tlocs.set_2f(gl, "uTileCells", max(1.0, round(gx_c / 8.0)), max(1.0, round(gy_c / 8.0)))
        else:
            tlocs.set_2f(gl, "uGridCells", float(canvas._wireframe_grid_cells[0]), float(canvas._wireframe_grid_cells[1]))
            tlocs.set_2f(gl, "uTileCells", float(canvas._wireframe_tile_cells[0]), float(canvas._wireframe_tile_cells[1]))

        canvas._base_tex.bind(0)
        tlocs.set_int(gl, "uBaseTex", 0)
        if canvas._has_overlay_tex and canvas._overlay_tex is not None:
            canvas._overlay_tex.bind(1)
            tlocs.set_int(gl, "uOverlayTex", 1)

        if use_gpu:
            p0, p1 = bind_gpu_terrain_uniforms(gl, tprog, canvas, QVector3D, locs=tlocs)
            canvas._accent_lights.upload_uniforms(
                gl,
                tprog,
                z_scale=float(canvas.z_scale),
                focus_xyz=(float(eye_vec.x()), float(eye_vec.y()), float(eye_vec.z())),
                frustum_planes=frustum_planes,
            )

        cull_terrain = (
            (not canvas.show_vis_blockers)
            and (canvas.effective_cutaway_z() is None)
            and hasattr(gl, "glFrontFace")
            and hasattr(gl, "glCullFace")
        )
        if cull_terrain:
            gl.glEnable(GL_CULL_FACE)
            gl.glCullFace(GL_BACK)
            gl.glFrontFace(GL_CCW)
        tvao = canvas._vao_cache.bind_mesh_vao(
            "terrain",
            tlocs,
            canvas._terrain_vbo,
            (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)),
            stride_bytes=32,
            ibo=canvas._terrain_ibo,
            parent=canvas,
        )
        if tvao is not None:
            gl.glDrawElements(GL_TRIANGLES, canvas._terrain_index_count, GL_UNSIGNED_INT, VoidPtr(0))
            tvao.release()
        if cull_terrain:
            gl.glDisable(GL_CULL_FACE)
        if shadows_on:
            canvas._shadow_map.release_texture(gl, 9)
        if use_gpu:
            canvas._gpu_track_tex.release(8)
            canvas._gpu_light_tex.release(7)
            canvas._gpu_splat_tex.release(6)
            p1.release(5)
            p0.release(4)
            canvas._gpu_main_tex1.release(3)
            canvas._gpu_main_tex0.release(2)
        if canvas._has_overlay_tex and canvas._overlay_tex is not None:
            canvas._overlay_tex.release(1)
        canvas._base_tex.release(0)
        tprog.release()

    return used_textured_horizon


__all__ = ["draw_sky_horizon_and_terrain_3d"]
