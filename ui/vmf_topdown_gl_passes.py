"""Orthographic top-down OpenGL 3.3 Core draw passes and water shader for VMF 2D preview.

Behavior-neutral structural extraction from ``ui/vmf_topdown_renderer.py`` keeping
both modules well under their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtGui import QMatrix4x4, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShaderProgram, QOpenGLTexture
from shiboken6 import VoidPtr

from core.scene import SceneBounds

from .gl_scene_3d import (
    GL_BLEND,
    GL_CULL_FACE,
    GL_FLOAT,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    GLPropCache,
    GLVmfMaterialBatch,
    source_angle_matrix_qmat3,
)

# Orthographic top-down water fragment shader:
# - Uses parallel top-down view (0, 0, 1) so there is no radial specular hotspot at map corners.
# - Reads per-pixel water depth from a bilinear-filtered heightfield depth map instead of
#   coarse water-brush vertices, eliminating polygonal shoreline wedges on community VMFs.
TOPDOWN_WATER_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in float vDepth;
out vec4 fragColor;

uniform samplerCube uSkyCube;
uniform int uHasSkyCube;
uniform sampler2D uDepthTex;
uniform int uHasDepthTex;
uniform vec2 uBoundsMin;
uniform vec2 uBoundsInvSize;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uFogColor;
uniform vec3 uZenithColor;
uniform int uTropical;
uniform int uCutawayEnabled;
uniform float uCutawayZ;

vec3 sampleSky(vec3 dir) {
    if (uHasSkyCube == 1) {
        return texture(uSkyCube, vec3(dir.x, dir.z, dir.y)).rgb;
    }
    float h = clamp(dir.z, 0.0, 1.0);
    return mix(uFogColor, uZenithColor, pow(h, 0.52));
}

void main() {
    if (uCutawayEnabled == 1 && vRawPos.z > uCutawayZ) {
        discard;
    }
    float d = max(vDepth, 0.0);
    if (uHasDepthTex == 1) {
        vec2 uv = clamp((vRawPos.xy - uBoundsMin) * uBoundsInvSize, vec2(0.0), vec2(1.0));
        // uDepthTex row 0 is north (max_y), so flip V to match world +Y north.
        d = texture(uDepthTex, vec2(uv.x, 1.0 - uv.y)).r * 256.0;
    }

    vec2 p = vRawPos.xy;
    float w1 = sin(p.x * 0.0045 + p.y * 0.0032);
    float w2 = cos(p.x * 0.0085 - p.y * 0.0110);
    float w3 = sin(p.x * 0.0190 + p.y * 0.0145);
    vec3 n = normalize(vec3(
        (w1 * 0.022 + w2 * 0.016 + w3 * 0.010),
        (w2 * 0.020 - w1 * 0.015 - w3 * 0.010),
        1.0
    ));

    vec3 viewDir = vec3(0.0, 0.0, 1.0);
    vec3 sunDir = normalize(uSunDir);
    vec3 reflDir = reflect(-viewDir, n);
    reflDir.z = max(reflDir.z, 0.25);
    vec3 skyRefl = sampleSky(reflDir);

    vec3 shallowCol = (uTropical == 1) ? vec3(0.11, 0.48, 0.56) : vec3(0.09, 0.34, 0.46);
    vec3 deepCol    = (uTropical == 1) ? vec3(0.05, 0.22, 0.36) : vec3(0.05, 0.16, 0.28);
    float depthT = clamp(1.0 - exp(-d / 110.0), 0.0, 1.0);
    vec3 waterBody = mix(shallowCol, deepCol, depthT);

    // Subtle sky tint + gentle wave shimmer (no harsh corner specular hotspot)
    vec3 col = mix(waterBody, skyRefl, 0.14);
    float rippleShade = 0.96 + 0.06 * (w1 * 0.5 + w2 * 0.35 + w3 * 0.15);
    col *= rippleShade;

    // Smooth translucent turquoise shallows deepening naturally into ocean (hardware Z clips shoreline exactly)
    float alpha = clamp(0.56 + 0.36 * pow(depthT, 0.65), 0.56, 0.92);
    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""


def build_ortho_topdown_mvp(bounds: SceneBounds) -> QMatrix4x4:
    """Right-handed orthographic projection looking straight down ``-Z`` with ``+Y`` north."""
    x0, x1 = float(bounds.min_x), float(bounds.max_x)
    y0, y1 = float(bounds.min_y), float(bounds.max_y)
    dx = max(1.0, x1 - x0)
    dy = max(1.0, y1 - y0)
    z_pad = max(2048.0, float(bounds.max_z - bounds.min_z) * 0.15)
    z_bot = float(bounds.min_z) - z_pad
    z_top = float(bounds.max_z) + z_pad
    dz = max(1.0, z_top - z_bot)

    mat = np.array(
        [
            [2.0 / dx, 0.0, 0.0, -(x1 + x0) / dx],
            [0.0, 2.0 / dy, 0.0, -(y1 + y0) / dy],
            [0.0, 0.0, -2.0 / dz, (z_top + z_bot) / dz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return QMatrix4x4(*[float(v) for v in mat.ravel()])


def draw_topdown_vmf_batches(
    gl: Any,
    vprog: QOpenGLShaderProgram,
    gl_batches: list[GLVmfMaterialBatch],
    q_mvp: QMatrix4x4,
    atm: Any,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    *,
    cutaway_z: float | None = None,
) -> None:
    """Draw opaque VMF terrain displacements and world/detail brush batches."""
    if not gl_batches:
        return
    vprog.bind()
    vprog.setUniformValue("uMVP", q_mvp)
    gl.glUniform1f(vprog.uniformLocation("uZScale"), 1.0)
    vprog.setUniformValue("uSunDir", sun_vec)
    vprog.setUniformValue("uSunRgb", QVector3D(*atm.sun_rgb))
    gl.glUniform1f(vprog.uniformLocation("uSunGain"), float(atm.sun_gain))
    vprog.setUniformValue("uAmbientRgb", QVector3D(*atm.ambient_rgb))
    gl.glUniform1f(vprog.uniformLocation("uAmbientGain"), float(atm.ambient_gain))
    vprog.setUniformValue("uEyePos", eye_vec)
    vprog.setUniformValue("uFogColor", fog_vec)
    gl.glUniform1i(vprog.uniformLocation("uUseFog"), 0)
    gl.glUniform1f(vprog.uniformLocation("uFogStart"), 1e6)
    gl.glUniform1f(vprog.uniformLocation("uFogEnd"), 2e6)
    gl.glUniform1i(vprog.uniformLocation("uCutawayEnabled"), 1 if cutaway_z is not None else 0)
    gl.glUniform1f(vprog.uniformLocation("uCutawayZ"), float(cutaway_z) if cutaway_z is not None else 1e9)

    a_pos = vprog.attributeLocation("aPos")
    a_nrm = vprog.attributeLocation("aNormal")
    a_uv = vprog.attributeLocation("aUv")
    a_alp = vprog.attributeLocation("aAlpha")
    loc_t0 = vprog.uniformLocation("uTex0")
    loc_t1 = vprog.uniformLocation("uTex1")
    loc_h0 = vprog.uniformLocation("uHasTex0")
    loc_h1 = vprog.uniformLocation("uHasTex1")
    loc_inv0 = vprog.uniformLocation("uTex0InvSize")
    loc_inv1 = vprog.uniformLocation("uTex1InvSize")
    loc_s0 = vprog.uniformLocation("uScale0")
    loc_s1 = vprog.uniformLocation("uScale1")
    loc_seam = vprog.uniformLocation("uSeamlessScale")
    loc_tint = vprog.uniformLocation("uTintRgb")
    v_stride = 9 * 4

    for batch in gl_batches:
        if batch.vertex_count <= 0:
            continue
        if batch.tex0 is not None:
            batch.tex0.bind(0)
            gl.glUniform1i(loc_t0, 0)
            gl.glUniform1i(loc_h0, 1)
        else:
            gl.glUniform1i(loc_h0, 0)
        if batch.tex1 is not None:
            batch.tex1.bind(1)
            gl.glUniform1i(loc_t1, 1)
            gl.glUniform1i(loc_h1, 1)
        else:
            gl.glUniform1i(loc_h1, 0)
        gl.glUniform2f(loc_inv0, float(batch.tex0_inv_size[0]), float(batch.tex0_inv_size[1]))
        gl.glUniform2f(loc_inv1, float(batch.tex1_inv_size[0]), float(batch.tex1_inv_size[1]))
        gl.glUniform1f(loc_s0, float(batch.scale0))
        gl.glUniform1f(loc_s1, float(batch.scale1))
        gl.glUniform1f(loc_seam, float(batch.seamless_scale))
        vprog.setUniformValue(loc_tint, QVector3D(*batch.tint_rgb))

        batch.vbo.bind()
        vprog.enableAttributeArray(a_pos)
        vprog.enableAttributeArray(a_nrm)
        vprog.enableAttributeArray(a_uv)
        vprog.enableAttributeArray(a_alp)
        vprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, v_stride)
        vprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, v_stride)
        vprog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, v_stride)
        vprog.setAttributeBuffer(a_alp, GL_FLOAT, 32, 1, v_stride)
        gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
        vprog.disableAttributeArray(a_pos)
        vprog.disableAttributeArray(a_nrm)
        vprog.disableAttributeArray(a_uv)
        vprog.disableAttributeArray(a_alp)
        batch.vbo.release()
        if batch.tex1 is not None:
            batch.tex1.release(1)
        if batch.tex0 is not None:
            batch.tex0.release(0)
    vprog.release()


def draw_topdown_props(
    gl: Any,
    prog: QOpenGLShaderProgram | None,
    prop_cache: GLPropCache,
    model_lib: Any,
    prop_groups: dict[str, tuple[Any, ...]],
    q_mvp: QMatrix4x4,
    bounds: SceneBounds,
    atm: Any,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    *,
    cutaway_z: float | None = None,
) -> None:
    """Draw StudioMDL 3D props into the orthographic top-down FBO."""
    if prog is None or model_lib is None or not prop_groups:
        return
    prog.bind()
    prog.setUniformValue("uMVP", q_mvp)
    gl.glUniform1f(prog.uniformLocation("uZScale"), 1.0)
    gl.glUniform1i(prog.uniformLocation("uCutawayEnabled"), 1 if cutaway_z is not None else 0)
    gl.glUniform1f(prog.uniformLocation("uCutawayZ"), float(cutaway_z) if cutaway_z is not None else 1e9)
    gl.glUniform2f(prog.uniformLocation("uWorldSize"), float(bounds.width_hu), float(bounds.height_hu))
    prog.setUniformValue("uSunDir", sun_vec)
    prog.setUniformValue("uSunRgb", QVector3D(*atm.sun_rgb))
    gl.glUniform1f(prog.uniformLocation("uSunGain"), float(atm.sun_gain))
    prog.setUniformValue("uAmbientRgb", QVector3D(*atm.ambient_rgb))
    gl.glUniform1f(prog.uniformLocation("uAmbientGain"), float(atm.ambient_gain))
    prog.setUniformValue("uEyePos", eye_vec)
    prog.setUniformValue("uFogColor", QVector3D(*atm.fog_rgb))
    gl.glUniform1i(prog.uniformLocation("uUseFog"), 0)
    gl.glUniform1f(prog.uniformLocation("uFogStart"), 1e6)
    gl.glUniform1f(prog.uniformLocation("uFogEnd"), 2e6)
    gl.glUniform1i(prog.uniformLocation("uHasLightTex"), 0)

    a_pos = prog.attributeLocation("aPos")
    a_nrm = prog.attributeLocation("aNormal")
    a_uv = prog.attributeLocation("aUv")
    loc_pos = prog.uniformLocation("uPos")
    loc_rot = prog.uniformLocation("uRotMat")
    loc_scale = prog.uniformLocation("uScale")
    loc_has_tex = prog.uniformLocation("uHasPropTex")
    loc_tex = prog.uniformLocation("uPropTex")
    loc_alpha = prog.uniformLocation("uAlphaTest")
    loc_tint = prog.uniformLocation("uTintRgb")
    stride = 8 * 4

    gl.glDisable(GL_CULL_FACE)
    for model_path, instances in prop_groups.items():
        by_skin: dict[int, list] = {}
        for inst in instances:
            by_skin.setdefault(int(inst.skin), []).append(inst)
        for skin_idx, skin_instances in by_skin.items():
            gl_model = prop_cache.get_or_upload(model_path, model_lib, skin=skin_idx)
            if gl_model is None:
                continue
            for sub in gl_model.submeshes:
                gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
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
    prog.release()


def draw_topdown_water(
    gl: Any,
    wprog: QOpenGLShaderProgram | None,
    water_vbo: QOpenGLBuffer | None,
    water_vert_count: int,
    *,
    sky_cube_tex: QOpenGLTexture | None,
    water_depth_tex: QOpenGLTexture | None,
    water_tropical: bool,
    q_mvp: QMatrix4x4,
    bounds: SceneBounds,
    atm: Any,
    sun_vec: QVector3D,
    fog_vec: QVector3D,
    cutaway_z: float | None = None,
) -> None:
    """Draw translucent orthographic water pass over submerged seabed & shorelines."""
    if wprog is None or water_vbo is None or water_vert_count <= 0:
        return
    gl.glEnable(GL_BLEND)
    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(False)
    wprog.bind()
    wprog.setUniformValue("uMVP", q_mvp)
    gl.glUniform1f(wprog.uniformLocation("uZScale"), 1.0)
    has_cube = sky_cube_tex is not None
    gl.glUniform1i(wprog.uniformLocation("uHasSkyCube"), 1 if has_cube else 0)
    gl.glUniform1i(wprog.uniformLocation("uSkyCube"), 0)
    if has_cube and sky_cube_tex is not None:
        sky_cube_tex.bind(0)
    has_depth = water_depth_tex is not None
    gl.glUniform1i(wprog.uniformLocation("uHasDepthTex"), 1 if has_depth else 0)
    gl.glUniform1i(wprog.uniformLocation("uDepthTex"), 1)
    if has_depth and water_depth_tex is not None:
        water_depth_tex.bind(1)
    gl.glUniform2f(wprog.uniformLocation("uBoundsMin"), float(bounds.min_x), float(bounds.min_y))
    gl.glUniform2f(
        wprog.uniformLocation("uBoundsInvSize"),
        1.0 / max(1.0, float(bounds.width_hu)),
        1.0 / max(1.0, float(bounds.height_hu)),
    )
    wprog.setUniformValue("uSunDir", sun_vec)
    wprog.setUniformValue("uSunColor", QVector3D(*atm.sun_rgb))
    wprog.setUniformValue("uFogColor", fog_vec)
    wprog.setUniformValue("uZenithColor", QVector3D(*atm.zenith_rgb))
    gl.glUniform1i(wprog.uniformLocation("uTropical"), 1 if water_tropical else 0)
    gl.glUniform1i(wprog.uniformLocation("uCutawayEnabled"), 1 if cutaway_z is not None else 0)
    gl.glUniform1f(wprog.uniformLocation("uCutawayZ"), float(cutaway_z) if cutaway_z is not None else 1e9)

    water_vbo.bind()
    a_pos = wprog.attributeLocation("aPos")
    a_dep = wprog.attributeLocation("aDepth")
    w_stride = 4 * 4
    wprog.enableAttributeArray(a_pos)
    wprog.enableAttributeArray(a_dep)
    wprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, w_stride)
    wprog.setAttributeBuffer(a_dep, GL_FLOAT, 12, 1, w_stride)
    gl.glDrawArrays(GL_TRIANGLES, 0, water_vert_count)
    wprog.disableAttributeArray(a_pos)
    wprog.disableAttributeArray(a_dep)
    water_vbo.release()
    if has_depth and water_depth_tex is not None:
        water_depth_tex.release(1)
    if has_cube and sky_cube_tex is not None:
        sky_cube_tex.release(0)
    wprog.release()
    gl.glDepthMask(True)
    gl.glDisable(GL_BLEND)


__all__ = [
    "TOPDOWN_WATER_FRAG",
    "build_ortho_topdown_mvp",
    "draw_topdown_props",
    "draw_topdown_vmf_batches",
    "draw_topdown_water",
]
