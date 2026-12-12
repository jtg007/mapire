"""OpenGL 3.3 shadow-map and StudioMDL prop-group render passes extracted from ``ui/viewport_3d.py``.

Uses cached program locations, per-mesh / per-submesh VAOs, frustum culling, and winding-verified
backface culling with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtGui import QMatrix4x4, QVector3D
from shiboken6 import VoidPtr

from .gl_program_cache import (
    GLProgramCache,
    GL_BACK,
    GL_CCW,
    aabb_intersects_frustum,
    bind_prop_submesh_vao,
    bind_vmf_batch_vao,
    extract_frustum_planes,
)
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


def _draw_shadow_layer_vbo(canvas: Any, gl: Any, tlocs: Any, name: str, vbo: Any, count: int) -> None:
    lvao = canvas._vao_cache.bind_mesh_vao(
        f"shadow:{name}",
        tlocs,
        vbo,
        (("aPos", 3, 0),),
        stride_bytes=9 * 4,
        parent=canvas,
    )
    if lvao is not None:
        gl.glDrawArrays(GL_TRIANGLES, 0, count)
        lvao.release()
        return
    a_pos = tlocs.attrib("aPos")
    tprog = tlocs.prog
    vbo.bind()
    tprog.enableAttributeArray(a_pos)
    tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
    gl.glDrawArrays(GL_TRIANGLES, 0, count)
    tprog.disableAttributeArray(a_pos)
    vbo.release()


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
    light_frustum = extract_frustum_planes(sm.light_mvp)
    q_light_mvp = _qmat4(sm.light_mvp)
    z_scale = float(canvas.z_scale)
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
    tlocs = canvas._prog_cache.for_program(tprog)
    tprog.bind()
    tlocs.set_mat4("uLightMVP", q_light_mvp)
    tlocs.set_float(gl, "uZScale", z_scale)
    if (
        canvas._scene_backend is None
        and canvas._terrain_index_count > 0
        and canvas._terrain_vbo is not None
        and canvas._terrain_ibo is not None
    ):
        tvao = canvas._vao_cache.bind_mesh_vao(
            "terrain_shadow",
            tlocs,
            canvas._terrain_vbo,
            (("aPos", 3, 0),),
            stride_bytes=8 * 4,
            ibo=canvas._terrain_ibo,
            parent=canvas,
        )
        if tvao is not None:
            gl.glDrawElements(GL_TRIANGLES, canvas._terrain_index_count, GL_UNSIGNED_INT, VoidPtr(0))
            tvao.release()
        else:
            a_pos = tlocs.attrib("aPos")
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
            if batch.vertex_count <= 0:
                continue
            if not aabb_intersects_frustum(light_frustum, batch.bounds_min, batch.bounds_max, z_scale=z_scale):
                continue
            bvao = bind_vmf_batch_vao(batch, tlocs, shadow_only=True)
            if bvao is not None:
                gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                bvao.release()
            else:
                a_pos = tlocs.attrib("aPos")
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
                if batch.vertex_count <= 0:
                    continue
                if not aabb_intersects_frustum(light_frustum, batch.bounds_min, batch.bounds_max, z_scale=z_scale):
                    continue
                bvao = bind_vmf_batch_vao(batch, tlocs, shadow_only=True)
                if bvao is not None:
                    gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                    bvao.release()
                else:
                    a_pos = tlocs.attrib("aPos")
                    batch.vbo.bind()
                    tprog.enableAttributeArray(a_pos)
                    tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                    gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                    tprog.disableAttributeArray(a_pos)
                    batch.vbo.release()
        else:
            struct_entry = canvas._layer_vbos.get("structures")
            if struct_entry and struct_entry[1] > 0:
                _draw_shadow_layer_vbo(canvas, gl, tlocs, "structures", struct_entry[0], struct_entry[1])

    # 2c) Fallback playtest vehicle box shadow caster when no real MDL is loaded
    if canvas._playtest_active and not canvas._playtest_vehicle_mdl_groups:
        veh_entry = canvas._layer_vbos.get("playtest_vehicle")
        if veh_entry and veh_entry[1] > 0:
            _draw_shadow_layer_vbo(canvas, gl, tlocs, "playtest_vehicle", veh_entry[0], veh_entry[1])
    tprog.release()

    # 3) Real StudioMDL props & buildings (including alpha-tested foliage silhouettes)
    lib = canvas._get_model_library()
    if lib is not None:
        pprog = sm.prop_prog
        plocs = canvas._prog_cache.for_program(pprog)
        pprog.bind()
        plocs.set_mat4("uLightMVP", q_light_mvp)
        plocs.set_float(gl, "uZScale", z_scale)
        pa_inst_ps = plocs.attrib("aInstPosScale")
        pa_inst_r0 = plocs.attrib("aInstRot0")
        pa_inst_r1 = plocs.attrib("aInstRot1")
        pa_inst_r2 = plocs.attrib("aInstRot2")
        loc_use_inst = plocs.uniform("uUseInstancing")
        loc_pos = plocs.uniform("uPos")
        loc_rot = plocs.uniform("uRotMat")
        loc_scale = plocs.uniform("uScale")
        loc_alpha = plocs.uniform("uAlphaTest")
        loc_has_tex = plocs.uniform("uHasPropTex")
        loc_tex = plocs.uniform("uPropTex")
        can_instance = (
            hasattr(gl, "glDrawElementsInstanced")
            and hasattr(gl, "glVertexAttribDivisor")
            and pa_inst_ps >= 0
            and pa_inst_r0 >= 0
            and pa_inst_r1 >= 0
            and pa_inst_r2 >= 0
        )
        caster_groups: list[tuple[str, dict[str, list[Any]]]] = []
        if canvas.show_props and canvas._prop_instances_by_model:
            caster_groups.append(("props", canvas._prop_instances_by_model))
        if canvas._gameplay_instances_by_model and (
            canvas.show_props or canvas.in_game_mode or canvas._playtest_active or canvas.show_markers
        ):
            caster_groups.append(("gameplay", canvas._gameplay_instances_by_model))
        if canvas._scene_backend is None and canvas._structure_prop_instances_by_model:
            caster_groups.append(("structures", canvas._structure_prop_instances_by_model))
        if canvas._playtest_active and canvas._playtest_vehicle_mdl_groups:
            caster_groups.append(("playtest_vehicle", canvas._playtest_vehicle_mdl_groups))
        inst_cache = canvas._prop_instance_cache
        for group_slot, groups in caster_groups:
            for model_path, instances in groups.items():
                by_skin = inst_cache.get_skin_buckets(group_slot, model_path, instances)
                for skin_idx, skin_instances in by_skin.items():
                    gl_model = canvas._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
                    if gl_model is None:
                        continue
                    wbounds = inst_cache.get_skin_world_bounds(
                        group_slot, model_path, skin_idx, gl_model.bounds_min, gl_model.bounds_max, skin_instances
                    )
                    if wbounds is not None and not aabb_intersects_frustum(light_frustum, wbounds[0], wbounds[1], z_scale=z_scale):
                        continue
                    inst_entry = (
                        inst_cache.get_or_upload(group_slot, model_path, skin_idx, skin_instances)
                        if can_instance and len(skin_instances) > 1
                        else None
                    )
                    inst_vbo = inst_entry[0] if inst_entry is not None else None
                    for sub in gl_model.submeshes:
                        gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                        if sub.alpha_test and sub.texture is not None:
                            sub.texture.bind(0)
                            gl.glUniform1i(loc_tex, 0)
                            gl.glUniform1i(loc_has_tex, 1)
                        else:
                            gl.glUniform1i(loc_has_tex, 0)
                        svao = bind_prop_submesh_vao(sub, plocs, gl=gl, inst_vbo=inst_vbo, include_normal=False)
                        if svao is not None:
                            if inst_entry is not None:
                                gl.glUniform1i(loc_use_inst, 1)
                                gl.glDrawElementsInstanced(
                                    GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_entry[1]
                                )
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
                            svao.release()
                        else:
                            _draw_prop_submesh_fallback(
                                gl, pprog, plocs, sub, inst_entry, skin_instances,
                                include_normal=False, loc_use_inst=loc_use_inst,
                                loc_pos=loc_pos, loc_rot=loc_rot, loc_scale=loc_scale,
                            )
                        if sub.alpha_test and sub.texture is not None:
                            sub.texture.release(0)
        pprog.release()

    gl.glDisable(GL_POLYGON_OFFSET_FILL)
    sm.fbo.release()
    sm.dirty = False


def _draw_prop_submesh_fallback(
    gl: Any,
    prog: Any,
    locs: Any,
    sub: Any,
    inst_entry: tuple[Any, int] | None,
    skin_instances: list[Any],
    *,
    include_normal: bool,
    loc_use_inst: int,
    loc_pos: int,
    loc_rot: int,
    loc_scale: int,
) -> None:
    stride = 8 * 4
    a_pos = locs.attrib("aPos")
    a_uv = locs.attrib("aUv")
    a_nrm = locs.attrib("aNormal") if include_normal else -1
    sub.vbo.bind()
    sub.ibo.bind()
    prog.enableAttributeArray(a_pos)
    if include_normal and a_nrm >= 0:
        prog.enableAttributeArray(a_nrm)
    prog.enableAttributeArray(a_uv)
    prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
    if include_normal and a_nrm >= 0:
        prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
    prog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)
    if inst_entry is not None:
        inst_vbo, inst_count = inst_entry
        a_ips = locs.attrib("aInstPosScale")
        a_ir0 = locs.attrib("aInstRot0")
        a_ir1 = locs.attrib("aInstRot1")
        a_ir2 = locs.attrib("aInstRot2")
        gl.glUniform1i(loc_use_inst, 1)
        inst_vbo.bind()
        for loc, cnt, off in ((a_ips, 4, 0), (a_ir0, 3, 16), (a_ir1, 3, 28), (a_ir2, 3, 40)):
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, GL_FLOAT, off, cnt, PROP_INSTANCE_STRIDE)
            gl.glVertexAttribDivisor(loc, 1)
        gl.glDrawElementsInstanced(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_count)
        for loc in (a_ips, a_ir0, a_ir1, a_ir2):
            gl.glVertexAttribDivisor(loc, 0)
            prog.disableAttributeArray(loc)
        inst_vbo.release()
    else:
        gl.glUniform1i(loc_use_inst, 0)
        for inst in skin_instances:
            gl.glUniform3f(loc_pos, inst.x, inst.y, inst.z)
            prog.setUniformValue(loc_rot, source_angle_matrix_qmat3(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees))
            gl.glUniform1f(loc_scale, inst.scale)
            gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
    prog.disableAttributeArray(a_pos)
    if include_normal and a_nrm >= 0:
        prog.disableAttributeArray(a_nrm)
    prog.disableAttributeArray(a_uv)
    sub.ibo.release()
    sub.vbo.release()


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
    group_slot: str = "props",
    frustum_planes: tuple = (),
) -> bool:
    """Draw grouped StudioMDL props or translucent ghosts on GPU with VAOs, frustum & winding culling."""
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
    pcache = getattr(canvas, "_prog_cache", None)
    locs = pcache.for_program(prog) if pcache is not None else GLProgramCache().for_program(prog)
    prof = getattr(canvas, "resolved_graphics_profile", None)
    z_scale = float(canvas.z_scale)
    prog.bind()
    bind_mvp_z_and_cutaway_3d(gl, prog, q_mvp, canvas, locs=locs)
    locs.set_2f(gl, "uWorldSize", float(canvas._world_size_hu[0]), float(canvas._world_size_hu[1]))
    locs.set_vec3_obj(gl, "uSunDir", sun_vec)
    locs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
    locs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
    locs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
    locs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
    canvas._accent_lights.upload_uniforms(
        gl,
        prog,
        z_scale=z_scale,
        focus_xyz=(
            float(canvas.camera.target_x),
            float(canvas.camera.target_y),
            float(canvas.camera.target_z) * z_scale,
        ),
    )
    locs.set_vec3_obj(gl, "uEyePos", eye_vec)
    locs.set_vec3_obj(gl, "uFogColor", fog_vec)
    locs.set_3f(gl, "uFogColor2", *canvas._fog_color2)
    locs.set_3f(gl, "uFogDir", *canvas._fog_dir)
    locs.set_float(gl, "uFogMaxDensity", float(canvas._fog_max_density))
    locs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
    locs.set_float(gl, "uFogStart", float(fog_start))
    locs.set_float(gl, "uFogEnd", float(fog_end))

    has_light = canvas._gpu_light_tex is not None and canvas._scene_backend is None
    locs.set_int(gl, "uHasLightTex", 1 if has_light else 0)
    if has_light and canvas._gpu_light_tex is not None:
        canvas._gpu_light_tex.bind(1)
        locs.set_int(gl, "uLightTex", 1)
    shadows_on = canvas.show_shadows and canvas._shadow_map.available
    locs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
    locs.set_int(gl, "uShadowFastPcf", 1 if (prof is not None and prof.shadow_fast_pcf) else 0)
    locs.set_mat4("uLightMVP", _qmat4(canvas._shadow_map.light_mvp))
    locs.set_float(gl, "uShadowTexelSize", float(canvas._shadow_map.texel_size))
    if shadows_on:
        canvas._shadow_map.bind_texture(gl, 2)
        locs.set_int(gl, "uShadowMap", 2)

    a_inst_ps = locs.attrib("aInstPosScale")
    a_inst_r0 = locs.attrib("aInstRot0")
    a_inst_r1 = locs.attrib("aInstRot1")
    a_inst_r2 = locs.attrib("aInstRot2")
    loc_use_inst = locs.uniform("uUseInstancing")
    loc_pos = locs.uniform("uPos")
    loc_rot = locs.uniform("uRotMat")
    loc_scale = locs.uniform("uScale")
    loc_has_tex = locs.uniform("uHasPropTex")
    loc_tex = locs.uniform("uPropTex")
    loc_alpha = locs.uniform("uAlphaTest")
    loc_trans = locs.uniform("uTranslucent")
    loc_unlit = locs.uniform("uUnlit")
    loc_tint = locs.uniform("uTintRgb")
    is_ghost = ghost_alpha < 0.999
    cutaway_active = (canvas.effective_cutaway_z() is not None) if hasattr(canvas, "effective_cutaway_z") else False
    allow_cull = (not is_ghost) and (not cutaway_active) and hasattr(gl, "glFrontFace") and hasattr(gl, "glCullFace")
    locs.set_float(gl, "uGhostAlpha", float(ghost_alpha))
    if ghost_tint is not None:
        locs.set_3f(gl, "uGhostTint", *ghost_tint)
        locs.set_float(gl, "uGhostMix", 0.42 if is_ghost else 0.0)
    else:
        locs.set_float(gl, "uGhostMix", 0.0)
    if loc_trans >= 0:
        gl.glUniform1i(loc_trans, 0)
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

    inst_cache = canvas._prop_instance_cache
    cur_cull_face = 0
    gl.glDisable(GL_CULL_FACE)
    if allow_cull:
        gl.glCullFace(GL_BACK)

    drew_any = False
    for model_path, instances in groups.items():
        by_skin = inst_cache.get_skin_buckets(group_slot, model_path, instances)
        for skin_idx, skin_instances in by_skin.items():
            gl_model = (
                canvas._prop_cache.get_cached_by_scope(model_path, scope=scope, skin=skin_idx)
                if cache_only
                else canvas._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
            )
            if gl_model is None:
                continue
            drew_any = True
            if frustum_planes:
                wbounds = inst_cache.get_skin_world_bounds(
                    group_slot, model_path, skin_idx, gl_model.bounds_min, gl_model.bounds_max, skin_instances
                )
                if wbounds is not None and not aabb_intersects_frustum(frustum_planes, wbounds[0], wbounds[1], z_scale=z_scale):
                    continue
            inst_entry = (
                inst_cache.get_or_upload(group_slot, model_path, skin_idx, skin_instances)
                if can_instance and not is_ghost and len(skin_instances) > 1
                else None
            )
            inst_vbo = inst_entry[0] if inst_entry is not None else None
            for sub in gl_model.submeshes:
                want_cull = int(getattr(sub, "cull_front_face", 0)) if allow_cull else 0
                if want_cull != cur_cull_face:
                    if want_cull != 0:
                        if cur_cull_face == 0:
                            gl.glEnable(GL_CULL_FACE)
                        gl.glFrontFace(want_cull)
                    else:
                        gl.glDisable(GL_CULL_FACE)
                    cur_cull_face = want_cull
                gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                if loc_unlit >= 0:
                    gl.glUniform1i(loc_unlit, 1 if getattr(sub, "unlit", False) else 0)
                gl.glUniform3f(loc_tint, float(sub.tint_rgb[0]), float(sub.tint_rgb[1]), float(sub.tint_rgb[2]))
                if sub.texture is not None:
                    sub.texture.bind(0)
                    gl.glUniform1i(loc_tex, 0)
                    gl.glUniform1i(loc_has_tex, 1)
                else:
                    gl.glUniform1i(loc_has_tex, 0)

                svao = bind_prop_submesh_vao(sub, locs, gl=gl, inst_vbo=inst_vbo, include_normal=True)
                if svao is not None:
                    if inst_entry is not None:
                        gl.glUniform1i(loc_use_inst, 1)
                        gl.glDrawElementsInstanced(
                            GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_entry[1]
                        )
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
                    svao.release()
                else:
                    _draw_prop_submesh_fallback(
                        gl, prog, locs, sub, inst_entry, skin_instances,
                        include_normal=True, loc_use_inst=loc_use_inst,
                        loc_pos=loc_pos, loc_rot=loc_rot, loc_scale=loc_scale,
                    )
                if sub.texture is not None:
                    sub.texture.release(0)

    if cur_cull_face != 0:
        gl.glDisable(GL_CULL_FACE)
        if hasattr(gl, "glFrontFace"):
            gl.glFrontFace(GL_CCW)
    if is_ghost:
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
    if shadows_on:
        canvas._shadow_map.release_texture(gl, 2)
    if has_light and canvas._gpu_light_tex is not None:
        canvas._gpu_light_tex.release(1)
    prog.release()
    return drew_any


def draw_grass_pass_3d(
    canvas: Any,
    gl: Any,
    *,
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
    cam_dist: float,
    fast_pcf: int,
) -> None:
    """Render near-camera animated detail grass tufts using cached locations & dedicated VAO."""
    eye_x, eye_y = float(eye_vec.x()), float(eye_vec.y())
    eye_agl = float(cam_dist)
    if canvas._terrain_result is not None and canvas._scene_backend is None:
        hf = canvas._terrain_result.heightfield
        hx, hy = float(hf.world_width_hu) * 0.5, float(hf.world_height_hu) * 0.5
        gz_eye = float(hf.sample_world(max(-hx, min(hx, eye_x)), max(-hy, min(hy, eye_y))))
        eye_agl = max(0.0, float(eye_vec.z()) / max(0.05, float(canvas.z_scale)) - gz_eye)
        canvas._maybe_refresh_local_grass(eye_x, eye_y, eye_agl)
    if not (
        canvas.show_grass
        and canvas._grass_prog is not None
        and canvas._grass_vbo is not None
        and canvas._grass_vert_count > 0
        and canvas._scene_backend is None
        and (canvas._playtest_active or cam_dist < 4200.0 or eye_agl < 2400.0)
    ):
        return
    gl.glEnable(GL_BLEND)
    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    gprog = canvas._grass_prog
    glocs = canvas._prog_cache.for_program(gprog)
    gprog.bind()
    glocs.set_mat4("uMVP", q_mvp)
    glocs.set_float(gl, "uZScale", float(canvas.z_scale))
    glocs.set_vec3_obj(gl, "uEyePos", eye_vec)
    glocs.set_float(gl, "uTime", float(time.monotonic() - canvas._start_time))
    glocs.set_3f(gl, "uRootRgb", *canvas._grass_root_rgb)
    glocs.set_3f(gl, "uTipRgb", *canvas._grass_tip_rgb)
    glocs.set_vec3_obj(gl, "uSunDir", sun_vec)
    glocs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
    glocs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
    glocs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
    glocs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
    glocs.set_vec3_obj(gl, "uFogColor", fog_vec)
    glocs.set_vec3_obj(gl, "uFogColor2", fog2_vec)
    glocs.set_vec3_obj(gl, "uFogDir", fog_dir_vec)
    glocs.set_float(gl, "uFogMaxDensity", fog_max_d)
    glocs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
    glocs.set_float(gl, "uFogStart", float(dyn_fog_start))
    glocs.set_float(gl, "uFogEnd", float(dyn_fog_end))
    glocs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
    glocs.set_int(gl, "uShadowFastPcf", fast_pcf)
    glocs.set_mat4("uLightMVP", q_light_mvp)
    glocs.set_float(gl, "uShadowTexelSize", shadow_texel)
    if shadows_on:
        canvas._shadow_map.bind_texture(gl, 0)
        glocs.set_int(gl, "uShadowMap", 0)
    gvao = canvas._vao_cache.bind_mesh_vao(
        "grass", glocs, canvas._grass_vbo, (("aPos", 3, 0), ("aNormal", 3, 12), ("aMeta", 2, 24)), stride_bytes=32, parent=canvas
    )
    if gvao is not None:
        gl.glDrawArrays(GL_TRIANGLES, 0, canvas._grass_vert_count)
        gvao.release()
    if shadows_on:
        canvas._shadow_map.release_texture(gl, 0)
    gprog.release()
    gl.glDisable(GL_BLEND)


def draw_water_and_skybox_bounds_3d(
    canvas: Any,
    gl: Any,
    *,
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
    fast_pcf: int,
) -> None:
    """Render translucent 3D ocean surface and architectural skybox bounds using VAOs."""
    if canvas._water_prog is not None and canvas._water_vbo is not None and canvas._water_vert_count > 0:
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(False)
        wprog = canvas._water_prog
        wlocs = canvas._prog_cache.for_program(wprog)
        wprog.bind()
        bind_mvp_z_and_cutaway_3d(gl, wprog, q_mvp, canvas, locs=wlocs)
        has_cube = canvas._sky_cube_tex is not None
        wlocs.set_int(gl, "uHasSkyCube", 1 if has_cube else 0)
        wlocs.set_int(gl, "uSkyCube", 0)
        if has_cube and canvas._sky_cube_tex is not None:
            canvas._sky_cube_tex.bind(0)
        wlocs.set_vec3_obj(gl, "uSunDir", sun_vec)
        wlocs.set_3f(gl, "uSunColor", *canvas._sun_color)
        wlocs.set_vec3_obj(gl, "uFogColor", fog_vec)
        wlocs.set_vec3_obj(gl, "uFogColor2", fog2_vec)
        wlocs.set_vec3_obj(gl, "uFogDir", fog_dir_vec)
        wlocs.set_float(gl, "uFogMaxDensity", fog_max_d)
        wlocs.set_3f(gl, "uZenithColor", *canvas._zenith_color)
        wlocs.set_vec3_obj(gl, "uEyePos", eye_vec)
        wlocs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
        wlocs.set_float(gl, "uFogStart", float(dyn_fog_start))
        wlocs.set_float(gl, "uFogEnd", float(dyn_fog_end))
        wlocs.set_int(gl, "uTropical", 1 if canvas._water_tropical else 0)
        wlocs.set_float(gl, "uTime", float(time.monotonic() - canvas._start_time))
        wlocs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
        wlocs.set_int(gl, "uShadowFastPcf", fast_pcf)
        wlocs.set_mat4("uLightMVP", q_light_mvp)
        wlocs.set_float(gl, "uShadowTexelSize", shadow_texel)
        wlocs.set_int(gl, "uShadowMap", 1)
        if shadows_on:
            canvas._shadow_map.bind_texture(gl, 1)
        wvao = canvas._vao_cache.bind_mesh_vao(
            "water", wlocs, canvas._water_vbo, (("aPos", 3, 0), ("aDepth", 1, 12)), stride_bytes=16, parent=canvas
        )
        if wvao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, canvas._water_vert_count)
            wvao.release()
        if shadows_on:
            canvas._shadow_map.release_texture(gl, 1)
        if has_cube and canvas._sky_cube_tex is not None:
            canvas._sky_cube_tex.release(0)
        wprog.release()
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)

    if (
        canvas._scene_backend is None
        and canvas.show_skybox
        and not canvas.in_game_mode
        and not canvas._playtest_active
        and canvas._skybox_bounds_prog is not None
        and canvas._skybox_bounds_vbo is not None
        and canvas._skybox_bounds_vert_count > 0
    ):
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(False)
        gl.glDisable(GL_CULL_FACE)
        sprog = canvas._skybox_bounds_prog
        sblocs = canvas._prog_cache.for_program(sprog)
        sprog.bind()
        sblocs.set_mat4("uMVP", q_mvp)
        sblocs.set_float(gl, "uZScale", float(canvas.z_scale))
        sblocs.set_vec3_obj(gl, "uEyePos", eye_vec)
        sbvao = canvas._vao_cache.bind_mesh_vao(
            "skybox_bounds", sblocs, canvas._skybox_bounds_vbo, (("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)), stride_bytes=32, parent=canvas
        )
        if sbvao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, canvas._skybox_bounds_vert_count)
            sbvao.release()
        sprog.release()
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)


__all__ = [
    "draw_grass_pass_3d",
    "draw_mdl_prop_groups_3d",
    "draw_water_and_skybox_bounds_3d",
    "render_shadow_map_3d",
]
