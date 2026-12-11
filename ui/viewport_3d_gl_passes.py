"""OpenGL 3.3 shadow-map and StudioMDL prop-group render passes extracted from ``ui/viewport_3d.py``.

Behavior-neutral structural extraction keeping ``ui/viewport_3d.py`` well under its
falling line-count ratchet with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QMatrix4x4, QVector3D
from shiboken6 import VoidPtr

from .gl_scene_3d import (
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LEQUAL,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    PROP_INSTANCE_STRIDE,
    source_angle_matrix_qmat3,
)
from .gl_shadows_3d import GL_POLYGON_OFFSET_FILL, compute_sun_light_mvp
from .viewport_3d_vmf_mesh import bind_mvp_z_and_cutaway_3d


def _qmat4(arr) -> QMatrix4x4:
    return QMatrix4x4(*[float(v) for v in arr.ravel()])


def render_shadow_map_3d(canvas: Any, gl: Any) -> None:
    """Render directional sun shadow map for terrain, VMF brushes, structures, and StudioMDL props."""
    sm = canvas._shadow_map
    if not sm.available or sm.fbo is None or sm.terrain_prog is None or sm.prop_prog is None:
        return
    focus_center_xy, focus_radius_hu, focus_cell = canvas._desired_shadow_focus()
    canvas._shadow_focus_cell = focus_cell
    sm.light_mvp = compute_sun_light_mvp(
        canvas._sun_dir,
        canvas._shadow_bounds[0],
        canvas._shadow_bounds[1],
        z_scale=canvas.z_scale,
        shadow_map_size=sm.size,
        focus_center_xy=focus_center_xy,
        focus_radius_hu=focus_radius_hu,
    )
    q_light_mvp = _qmat4(sm.light_mvp)
    sm.fbo.bind()
    gl.glViewport(0, 0, sm.size, sm.size)
    gl.glClearColor(1.0, 1.0, 1.0, 1.0)
    gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    gl.glEnable(GL_DEPTH_TEST)
    gl.glDepthFunc(GL_LEQUAL)
    gl.glDepthMask(True)
    gl.glDisable(GL_BLEND)
    gl.glDisable(GL_CULL_FACE)
    gl.glEnable(GL_POLYGON_OFFSET_FILL)
    gl.glPolygonOffset(1.1, 2.0)

    # 1) Terrain heightfield shadow caster
    tprog = sm.terrain_prog
    tprog.bind()
    tprog.setUniformValue("uLightMVP", q_light_mvp)
    gl.glUniform1f(tprog.uniformLocation("uZScale"), float(canvas.z_scale))
    a_pos = tprog.attributeLocation("aPos")
    if (
        canvas._scene_backend is None
        and canvas._terrain_index_count > 0
        and canvas._terrain_vbo is not None
        and canvas._terrain_ibo is not None
    ):
        canvas._terrain_vbo.bind()
        canvas._terrain_ibo.bind()
        tprog.enableAttributeArray(a_pos)
        tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 8 * 4)
        gl.glDrawElements(GL_TRIANGLES, canvas._terrain_index_count, GL_UNSIGNED_INT, VoidPtr(0))
        tprog.disableAttributeArray(a_pos)
        canvas._terrain_ibo.release()
        canvas._terrain_vbo.release()

    # 2) VMF brush/displacement shadow casters
    if canvas._vmf_gl_batches and canvas._scene_backend is not None:
        for batch in canvas._vmf_gl_batches:
            batch.vbo.bind()
            tprog.enableAttributeArray(a_pos)
            tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
            gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
            tprog.disableAttributeArray(a_pos)
            batch.vbo.release()
    # 2b) Placed architectural structure prefabs (textured VBOs or fallback colored mesh)
    if canvas._scene_backend is None:
        if canvas._structure_gl_batches:
            for batch in canvas._structure_gl_batches:
                batch.vbo.bind()
                tprog.enableAttributeArray(a_pos)
                tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                tprog.disableAttributeArray(a_pos)
                batch.vbo.release()
        else:
            struct_entry = canvas._layer_vbos.get("structures")
            if struct_entry and struct_entry[1] > 0:
                svbo, scount = struct_entry
                svbo.bind()
                tprog.enableAttributeArray(a_pos)
                tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                gl.glDrawArrays(GL_TRIANGLES, 0, scount)
                tprog.disableAttributeArray(a_pos)
                svbo.release()
    # 2c) Fallback playtest vehicle box shadow caster when no real MDL is loaded
    if canvas._playtest_active and not canvas._playtest_vehicle_mdl_groups:
        veh_entry = canvas._layer_vbos.get("playtest_vehicle")
        if veh_entry and veh_entry[1] > 0:
            vvbo, vcount = veh_entry
            vvbo.bind()
            tprog.enableAttributeArray(a_pos)
            tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
            gl.glDrawArrays(GL_TRIANGLES, 0, vcount)
            tprog.disableAttributeArray(a_pos)
            vvbo.release()
    tprog.release()

    # 3) Real StudioMDL props & buildings (including alpha-tested foliage silhouettes)
    lib = canvas._get_model_library()
    if lib is not None:
        pprog = sm.prop_prog
        pprog.bind()
        pprog.setUniformValue("uLightMVP", q_light_mvp)
        gl.glUniform1f(pprog.uniformLocation("uZScale"), float(canvas.z_scale))
        pa_pos = pprog.attributeLocation("aPos")
        pa_uv = pprog.attributeLocation("aUv")
        pa_inst_ps = pprog.attributeLocation("aInstPosScale")
        pa_inst_r0 = pprog.attributeLocation("aInstRot0")
        pa_inst_r1 = pprog.attributeLocation("aInstRot1")
        pa_inst_r2 = pprog.attributeLocation("aInstRot2")
        loc_use_inst = pprog.uniformLocation("uUseInstancing")
        loc_pos = pprog.uniformLocation("uPos")
        loc_rot = pprog.uniformLocation("uRotMat")
        loc_scale = pprog.uniformLocation("uScale")
        loc_alpha = pprog.uniformLocation("uAlphaTest")
        loc_has_tex = pprog.uniformLocation("uHasPropTex")
        loc_tex = pprog.uniformLocation("uPropTex")
        can_instance = (
            hasattr(gl, "glDrawElementsInstanced")
            and hasattr(gl, "glVertexAttribDivisor")
            and pa_inst_ps >= 0
            and pa_inst_r0 >= 0
            and pa_inst_r1 >= 0
            and pa_inst_r2 >= 0
        )
        stride = 8 * 4
        caster_groups = []
        if canvas.show_props and canvas._prop_instances_by_model:
            caster_groups.append(canvas._prop_instances_by_model)
        if canvas._gameplay_instances_by_model and (
            canvas.show_props or canvas.in_game_mode or canvas._playtest_active or canvas.show_markers
        ):
            caster_groups.append(canvas._gameplay_instances_by_model)
        if canvas._scene_backend is None and canvas._structure_prop_instances_by_model:
            caster_groups.append(canvas._structure_prop_instances_by_model)
        if canvas._playtest_active and canvas._playtest_vehicle_mdl_groups:
            caster_groups.append(canvas._playtest_vehicle_mdl_groups)
        for groups in caster_groups:
            for model_path, instances in groups.items():
                by_skin: dict[int, list[Any]] = {}
                for inst in instances:
                    by_skin.setdefault(int(inst.skin), []).append(inst)
                for skin_idx, skin_instances in by_skin.items():
                    gl_model = canvas._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
                    if gl_model is None:
                        continue
                    inst_entry = (
                        canvas._prop_instance_cache.get_or_upload(groups, model_path, skin_idx, skin_instances)
                        if can_instance and len(skin_instances) > 1
                        else None
                    )
                    for sub in gl_model.submeshes:
                        gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                        if sub.alpha_test and sub.texture is not None:
                            sub.texture.bind(0)
                            gl.glUniform1i(loc_tex, 0)
                            gl.glUniform1i(loc_has_tex, 1)
                        else:
                            gl.glUniform1i(loc_has_tex, 0)
                        sub.vbo.bind()
                        sub.ibo.bind()
                        pprog.enableAttributeArray(pa_pos)
                        pprog.enableAttributeArray(pa_uv)
                        pprog.setAttributeBuffer(pa_pos, GL_FLOAT, 0, 3, stride)
                        pprog.setAttributeBuffer(pa_uv, GL_FLOAT, 24, 2, stride)
                        if inst_entry is not None:
                            inst_vbo, inst_count = inst_entry
                            gl.glUniform1i(loc_use_inst, 1)
                            inst_vbo.bind()
                            pprog.enableAttributeArray(pa_inst_ps)
                            pprog.enableAttributeArray(pa_inst_r0)
                            pprog.enableAttributeArray(pa_inst_r1)
                            pprog.enableAttributeArray(pa_inst_r2)
                            pprog.setAttributeBuffer(pa_inst_ps, GL_FLOAT, 0, 4, PROP_INSTANCE_STRIDE)
                            pprog.setAttributeBuffer(pa_inst_r0, GL_FLOAT, 16, 3, PROP_INSTANCE_STRIDE)
                            pprog.setAttributeBuffer(pa_inst_r1, GL_FLOAT, 28, 3, PROP_INSTANCE_STRIDE)
                            pprog.setAttributeBuffer(pa_inst_r2, GL_FLOAT, 40, 3, PROP_INSTANCE_STRIDE)
                            gl.glVertexAttribDivisor(pa_inst_ps, 1)
                            gl.glVertexAttribDivisor(pa_inst_r0, 1)
                            gl.glVertexAttribDivisor(pa_inst_r1, 1)
                            gl.glVertexAttribDivisor(pa_inst_r2, 1)
                            gl.glDrawElementsInstanced(
                                GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_count
                            )
                            gl.glVertexAttribDivisor(pa_inst_ps, 0)
                            gl.glVertexAttribDivisor(pa_inst_r0, 0)
                            gl.glVertexAttribDivisor(pa_inst_r1, 0)
                            gl.glVertexAttribDivisor(pa_inst_r2, 0)
                            pprog.disableAttributeArray(pa_inst_ps)
                            pprog.disableAttributeArray(pa_inst_r0)
                            pprog.disableAttributeArray(pa_inst_r1)
                            pprog.disableAttributeArray(pa_inst_r2)
                            inst_vbo.release()
                        else:
                            gl.glUniform1i(loc_use_inst, 0)
                            for inst in skin_instances:
                                gl.glUniform3f(loc_pos, inst.x, inst.y, inst.z)
                                pprog.setUniformValue(
                                    loc_rot,
                                    source_angle_matrix_qmat3(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees),
                                )
                                gl.glUniform1f(loc_scale, inst.scale)
                                gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
                        pprog.disableAttributeArray(pa_pos)
                        pprog.disableAttributeArray(pa_uv)
                        sub.ibo.release()
                        sub.vbo.release()
                        if sub.alpha_test and sub.texture is not None:
                            sub.texture.release(0)
        pprog.release()

    gl.glDisable(GL_POLYGON_OFFSET_FILL)
    sm.fbo.release()
    sm.dirty = False


def draw_mdl_prop_groups_3d(
    canvas: Any,
    gl: Any,
    groups: dict[str, list[Any]],
    q_mvp: QMatrix4x4,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    fog_start: float,
    fog_end: float,
    *,
    ghost_alpha: float = 1.0,
    ghost_tint: tuple[float, float, float] | None = None,
    cache_only: bool = False,
    scope_override: str | None = None,
) -> bool:
    """Draw grouped StudioMDL props or translucent ghosts on GPU."""
    if canvas._prop_prog is None or not groups:
        return False
    lib = None if cache_only else canvas._get_model_library()
    if not cache_only and lib is None:
        return False
    scope = (
        scope_override
        if scope_override is not None
        else (canvas._active_prop_scope() if cache_only else (getattr(lib, "scope_id", "") or ""))
    )

    prog = canvas._prop_prog
    prog.bind()
    bind_mvp_z_and_cutaway_3d(gl, prog, q_mvp, canvas)
    gl.glUniform2f(prog.uniformLocation("uWorldSize"), float(canvas._world_size_hu[0]), float(canvas._world_size_hu[1]))
    prog.setUniformValue("uSunDir", sun_vec)
    prog.setUniformValue("uSunRgb", QVector3D(*canvas._gpu_sun_rgb))
    gl.glUniform1f(prog.uniformLocation("uSunGain"), float(canvas._gpu_sun_gain))
    prog.setUniformValue("uAmbientRgb", QVector3D(*canvas._gpu_ambient_rgb))
    gl.glUniform1f(prog.uniformLocation("uAmbientGain"), float(canvas._gpu_ambient_gain))
    canvas._accent_lights.upload_uniforms(
        gl,
        prog,
        z_scale=float(canvas.z_scale),
        focus_xyz=(
            float(canvas.camera.target_x),
            float(canvas.camera.target_y),
            float(canvas.camera.target_z) * float(canvas.z_scale),
        ),
    )
    prog.setUniformValue("uEyePos", eye_vec)
    prog.setUniformValue("uFogColor", fog_vec)
    prog.setUniformValue("uFogColor2", QVector3D(*canvas._fog_color2))
    prog.setUniformValue("uFogDir", QVector3D(*canvas._fog_dir))
    gl.glUniform1f(prog.uniformLocation("uFogMaxDensity"), float(canvas._fog_max_density))
    gl.glUniform1i(prog.uniformLocation("uUseFog"), 1 if canvas.show_fog else 0)
    gl.glUniform1f(prog.uniformLocation("uFogStart"), float(fog_start))
    gl.glUniform1f(prog.uniformLocation("uFogEnd"), float(fog_end))

    has_light = canvas._gpu_light_tex is not None and canvas._scene_backend is None
    gl.glUniform1i(prog.uniformLocation("uHasLightTex"), 1 if has_light else 0)
    if has_light and canvas._gpu_light_tex is not None:
        canvas._gpu_light_tex.bind(1)
        gl.glUniform1i(prog.uniformLocation("uLightTex"), 1)
    shadows_on = canvas.show_shadows and canvas._shadow_map.available
    gl.glUniform1i(prog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
    prog.setUniformValue("uLightMVP", _qmat4(canvas._shadow_map.light_mvp))
    gl.glUniform1f(prog.uniformLocation("uShadowTexelSize"), float(canvas._shadow_map.texel_size))
    if shadows_on:
        canvas._shadow_map.bind_texture(gl, 2)
        gl.glUniform1i(prog.uniformLocation("uShadowMap"), 2)

    a_pos = prog.attributeLocation("aPos")
    a_nrm = prog.attributeLocation("aNormal")
    a_uv = prog.attributeLocation("aUv")
    a_inst_ps = prog.attributeLocation("aInstPosScale")
    a_inst_r0 = prog.attributeLocation("aInstRot0")
    a_inst_r1 = prog.attributeLocation("aInstRot1")
    a_inst_r2 = prog.attributeLocation("aInstRot2")
    loc_use_inst = prog.uniformLocation("uUseInstancing")
    loc_pos = prog.uniformLocation("uPos")
    loc_rot = prog.uniformLocation("uRotMat")
    loc_scale = prog.uniformLocation("uScale")
    loc_has_tex = prog.uniformLocation("uHasPropTex")
    loc_tex = prog.uniformLocation("uPropTex")
    loc_alpha = prog.uniformLocation("uAlphaTest")
    loc_tint = prog.uniformLocation("uTintRgb")
    is_ghost = ghost_alpha < 0.999
    gl.glUniform1f(prog.uniformLocation("uGhostAlpha"), float(ghost_alpha))
    if ghost_tint is not None:
        prog.setUniformValue("uGhostTint", QVector3D(*ghost_tint))
        gl.glUniform1f(prog.uniformLocation("uGhostMix"), 0.42 if is_ghost else 0.0)
    else:
        gl.glUniform1f(prog.uniformLocation("uGhostMix"), 0.0)
    if is_ghost:
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(False)
    can_instance = (
        hasattr(gl, "glDrawElementsInstanced")
        and hasattr(gl, "glVertexAttribDivisor")
        and a_inst_ps >= 0
        and a_inst_r0 >= 0
        and a_inst_r1 >= 0
        and a_inst_r2 >= 0
    )
    stride = 8 * 4

    drew_any = False
    for model_path, instances in groups.items():
        by_skin: dict[int, list[Any]] = {}
        for inst in instances:
            by_skin.setdefault(int(inst.skin), []).append(inst)
        for skin_idx, skin_instances in by_skin.items():
            gl_model = (
                canvas._prop_cache.get_cached_by_scope(model_path, scope=scope, skin=skin_idx)
                if cache_only
                else canvas._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
            )
            if gl_model is None:
                continue
            drew_any = True
            inst_entry = (
                canvas._prop_instance_cache.get_or_upload(groups, model_path, skin_idx, skin_instances)
                if can_instance and not is_ghost and len(skin_instances) > 1
                else None
            )
            for sub in gl_model.submeshes:
                gl.glDisable(GL_CULL_FACE)
                gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                gl.glUniform1i(prog.uniformLocation("uTranslucent"), 0)
                gl.glUniform1i(prog.uniformLocation("uUnlit"), 1 if getattr(sub, "unlit", False) else 0)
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

                if inst_entry is not None:
                    inst_vbo, inst_count = inst_entry
                    gl.glUniform1i(loc_use_inst, 1)
                    inst_vbo.bind()
                    prog.enableAttributeArray(a_inst_ps)
                    prog.enableAttributeArray(a_inst_r0)
                    prog.enableAttributeArray(a_inst_r1)
                    prog.enableAttributeArray(a_inst_r2)
                    prog.setAttributeBuffer(a_inst_ps, GL_FLOAT, 0, 4, PROP_INSTANCE_STRIDE)
                    prog.setAttributeBuffer(a_inst_r0, GL_FLOAT, 16, 3, PROP_INSTANCE_STRIDE)
                    prog.setAttributeBuffer(a_inst_r1, GL_FLOAT, 28, 3, PROP_INSTANCE_STRIDE)
                    prog.setAttributeBuffer(a_inst_r2, GL_FLOAT, 40, 3, PROP_INSTANCE_STRIDE)
                    gl.glVertexAttribDivisor(a_inst_ps, 1)
                    gl.glVertexAttribDivisor(a_inst_r0, 1)
                    gl.glVertexAttribDivisor(a_inst_r1, 1)
                    gl.glVertexAttribDivisor(a_inst_r2, 1)
                    gl.glDrawElementsInstanced(
                        GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_count
                    )
                    gl.glVertexAttribDivisor(a_inst_ps, 0)
                    gl.glVertexAttribDivisor(a_inst_r0, 0)
                    gl.glVertexAttribDivisor(a_inst_r1, 0)
                    gl.glVertexAttribDivisor(a_inst_r2, 0)
                    prog.disableAttributeArray(a_inst_ps)
                    prog.disableAttributeArray(a_inst_r0)
                    prog.disableAttributeArray(a_inst_r1)
                    prog.disableAttributeArray(a_inst_r2)
                    inst_vbo.release()
                else:
                    gl.glUniform1i(loc_use_inst, 0)
                    for inst in skin_instances:
                        gl.glUniform3f(loc_pos, inst.x, inst.y, inst.z)
                        prog.setUniformValue(
                            loc_rot,
                            source_angle_matrix_qmat3(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees),
                        )
                        gl.glUniform1f(loc_scale, inst.scale)
                        gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))

                prog.disableAttributeArray(a_pos)
                prog.disableAttributeArray(a_nrm)
                prog.disableAttributeArray(a_uv)
                sub.ibo.release()
                sub.vbo.release()
                if sub.texture is not None:
                    sub.texture.release(0)

    if is_ghost:
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
    if shadows_on:
        canvas._shadow_map.release_texture(gl, 2)
    if has_light and canvas._gpu_light_tex is not None:
        canvas._gpu_light_tex.release(1)
    prog.release()
    return drew_any


__all__ = [
    "draw_mdl_prop_groups_3d",
    "render_shadow_map_3d",
]
