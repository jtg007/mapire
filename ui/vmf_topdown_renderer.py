"""True-to-game orthographic top-down 2D renderer for loaded Source VMFs (D-163).

Mirrors the D-160b 3D OpenGL 3.3 Core pipeline (``VMF_MAT_VERT``/``VMF_MAT_FRAG``,
``WATER_VERT``/``WATER_FRAG``, ``PROP_VERT``/``PROP_FRAG``) into an offscreen FBO
with a top-down orthographic camera so the 2D Terrain view shows the exact VMT/VTF
textures, dual-blend displacements, world/detail brushes, buildings, water, and
StudioMDL props of the loaded VMF — matching the normal editor's true-to-game 2D look.

Falls back cleanly to a water-aware CPU heightfield relief render when OpenGL 3.3 is
unavailable (e.g. ``QT_QPA_PLATFORM=offscreen`` test runs or software-only displays).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtGui import (
    QColor,
    QImage,
    QMatrix4x4,
    QOffscreenSurface,
    QOpenGLContext,
    QSurfaceFormat,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
)
from PySide6.QtWidgets import QApplication
from shiboken6 import VoidPtr

from core.scene import SceneBackend, SceneBounds, filter_material_batch_vertices_by_side_ids

from .gl_scene_3d import (
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LEQUAL,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA8,
    GL_SRC_ALPHA,
    GL_TEXTURE_CUBE_MAP_SEAMLESS,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    GLPropCache,
    GLVmfMaterialBatch,
    PROP_FRAG,
    PROP_VERT,
    VMF_MAT_FRAG,
    VMF_MAT_VERT,
    WATER_VERT,
    source_angle_matrix_qmat3,
    upload_2d_texture,
    upload_skybox_cubemap,
)
from .vmf_topdown_cpu import (
    build_prop_topdown_key, build_surface_topdown_key, capture_vmf_topdown_rgb,
    compute_topdown_dimensions, qimage_to_rgb_array,
    rasterize_cutaway_heightfield_cpu, render_vmf_topdown_cpu,
)

# Orthographic top-down water fragment shader:
# - Uses parallel top-down view (0, 0, 1) so there is no radial specular hotspot at map corners.
# - Reads per-pixel water depth from a bilinear-filtered heightfield depth map instead of
#   coarse water-brush vertices, eliminating polygonal shoreline wedges on community VMFs.
_TOPDOWN_WATER_FRAG = """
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

if TYPE_CHECKING:
    from source.mdl_read import GameModelLibrary, ScopedModelLibrary
    from source.preview_assets import PropInstance
    from source.vmf_scene.vmf_preview_assets import VmfPreviewPackage


def build_ortho_topdown_mvp(bounds: SceneBounds) -> QMatrix4x4:
    """Right-handed orthographic projection looking straight down ``-Z`` with ``+Y`` north.

    Maps:
    - ``x`` in ``[min_x, max_x]`` -> NDC ``[-1, +1]``
    - ``y`` in ``[min_y, max_y]`` -> NDC ``[-1, +1]`` (``fbo.toImage()`` flips row 0 = north)
    - ``z`` in ``[min_z - pad, max_z + pad]`` -> NDC ``[+1, -1]`` (higher Z = smaller depth)
    """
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


class VmfTopDownRenderer:
    """Offscreen OpenGL 3.3 Core orthographic renderer for VMF 2D Terrain mode."""

    def __init__(self, *, max_size_px: int = 1536, allow_offscreen_gl: bool = False) -> None:
        self._max_size_px = max(256, int(max_size_px))
        self._allow_offscreen_gl = bool(allow_offscreen_gl)

        self._gl_init_attempted = False
        self._gl_ready = False
        self._gl_error: str | None = None
        self._gl_ctx: QOpenGLContext | None = None
        self._gl_surface: QOffscreenSurface | None = None
        self._gl_funcs = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._fbo: QOpenGLFramebufferObject | None = None
        self._fbo_size: tuple[int, int] = (0, 0)

        self._vmf_mat_prog: QOpenGLShaderProgram | None = None
        self._water_prog: QOpenGLShaderProgram | None = None
        self._prop_prog: QOpenGLShaderProgram | None = None

        self._uploaded_backend_id: int | None = None
        self._uploaded_pkg_id: int | None = None
        self._uploaded_disp_rev: int = -1
        self._uploaded_prop_key: tuple[object, ...] | None = None
        self._uploaded_solid_vis_rev: int = -1
        self._gl_batches: list[GLVmfMaterialBatch] = []
        self._water_vbo: QOpenGLBuffer | None = None
        self._water_vert_count: int = 0
        self._water_tropical: bool = False
        self._water_level_hu: float | None = None
        self._water_depth_tex: QOpenGLTexture | None = None
        self._sky_cube_tex: QOpenGLTexture | None = None
        self._prop_cache = GLPropCache()
        self._prop_groups: dict[str, tuple["PropInstance", ...]] = {}
        self._model_lib: "ScopedModelLibrary | GameModelLibrary | None" = None

        self._cached_key: tuple | None = None
        self._cached_image: QImage | None = None
        self._last_used_gpu: bool = False

    @property
    def last_used_gpu(self) -> bool:
        return self._last_used_gpu

    @property
    def gl_error(self) -> str | None:
        return self._gl_error

    def _compile_program(self, vert_src: str, frag_src: str) -> QOpenGLShaderProgram | None:
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
            self._gl_error = f"Top-down vertex shader: {prog.log()}"
            return None
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            self._gl_error = f"Top-down fragment shader: {prog.log()}"
            return None
        if not prog.link():
            self._gl_error = f"Top-down shader link: {prog.log()}"
            return None
        return prog

    def _ensure_gl(self) -> bool:
        if self._gl_ready:
            return True
        if self._gl_init_attempted:
            return False
        self._gl_init_attempted = True
        app = QApplication.instance()
        if app is not None and app.platformName() == "offscreen" and not self._allow_offscreen_gl:
            self._gl_error = "OpenGL disabled in offscreen test platform"
            return False
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setAlphaBufferSize(0)
        ctx = QOpenGLContext()
        ctx.setFormat(fmt)
        if not ctx.create():
            self._gl_error = "Could not create OpenGL 3.3 context for 2D top-down render"
            return False
        surface = QOffscreenSurface()
        surface.setFormat(ctx.format())
        surface.create()
        if not surface.isValid() or not ctx.makeCurrent(surface):
            self._gl_error = "Could not activate offscreen OpenGL surface for 2D top-down render"
            return False
        try:
            prof = QOpenGLVersionProfile()
            prof.setVersion(3, 3)
            prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            funcs = QOpenGLVersionFunctionsFactory.get(prof, ctx)
            if funcs is None or not funcs.initializeOpenGLFunctions():
                self._gl_error = "Could not load OpenGL 3.3 Core functions"
                return False
            self._vmf_mat_prog = self._compile_program(VMF_MAT_VERT, VMF_MAT_FRAG)
            self._water_prog = self._compile_program(WATER_VERT, _TOPDOWN_WATER_FRAG)
            if self._water_prog is not None:
                # Assign distinct texture units to samplerCube (uSkyCube) and sampler2D (uDepthTex)
                # so OpenGL 3.3 Core never raises GL_INVALID_OPERATION when uDepthTex is absent.
                self._water_prog.bind()
                funcs.glUniform1i(self._water_prog.uniformLocation("uSkyCube"), 0)
                funcs.glUniform1i(self._water_prog.uniformLocation("uDepthTex"), 1)
                self._water_prog.release()
            self._prop_prog = self._compile_program(PROP_VERT, PROP_FRAG)
            if not (self._vmf_mat_prog and self._water_prog and self._prop_prog):
                return False
            funcs.glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)
            vao = QOpenGLVertexArrayObject()
            if not vao.create():
                self._gl_error = "Could not create OpenGL VAO"
                return False
            self._gl_ctx = ctx
            self._gl_surface = surface
            self._gl_funcs = funcs
            self._vao = vao
            self._gl_ready = True
            if app is not None:
                app.aboutToQuit.connect(self.cleanup)
            return True
        finally:
            ctx.doneCurrent()

    def _destroy_batches(self) -> None:
        for batch in self._gl_batches:
            batch.vbo.destroy()
            if batch.tex0 is not None:
                batch.tex0.destroy()
            if batch.tex1 is not None:
                batch.tex1.destroy()
        self._gl_batches.clear()

    def _ensure_fbo(self, w: int, h: int) -> QOpenGLFramebufferObject | None:
        if self._fbo is not None and self._fbo_size == (w, h):
            return self._fbo
        if self._fbo is not None:
            del self._fbo
            self._fbo = None
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
        fmt.setInternalTextureFormat(GL_RGBA8)
        fbo = QOpenGLFramebufferObject(w, h, fmt)
        if not fbo.isValid():
            return None
        self._fbo = fbo
        self._fbo_size = (w, h)
        return fbo

    def _upload_package_current(self, backend: SceneBackend, package: "VmfPreviewPackage") -> None:
        """Upload base batches, water, skybox cubemap, and props (context MUST be current)."""
        self._destroy_batches()
        for batch in package.material_batches:
            if batch.vertex_count <= 0:
                continue
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            src_sids = getattr(batch, "source_side_ids", None)
            vbo.setUsagePattern(
                QOpenGLBuffer.UsagePattern.DynamicDraw
                if (batch.source_vertex_indices is not None or src_sids is not None)
                else QOpenGLBuffer.UsagePattern.StaticDraw
            )
            if not vbo.create():
                continue
            vbo.bind()
            vbo.allocate(batch.vertices.tobytes(), batch.vertices.nbytes)
            vbo.release()
            tex0 = (
                upload_2d_texture(None, batch.rgba0, has_alpha=True, repeat=True, mipmaps=True)
                if batch.rgba0 is not None
                else None
            )
            tex1 = (
                upload_2d_texture(None, batch.rgba1, has_alpha=True, repeat=True, mipmaps=True)
                if batch.rgba1 is not None
                else None
            )
            self._gl_batches.append(
                GLVmfMaterialBatch(
                    vbo=vbo,
                    vertex_count=batch.vertex_count,
                    tex0=tex0,
                    tex1=tex1,
                    tex0_inv_size=batch.tex0_inv_size,
                    tex1_inv_size=batch.tex1_inv_size,
                    scale0=batch.scale0,
                    scale1=batch.scale1,
                    seamless_scale=batch.seamless_scale,
                    tint_rgb=batch.tint_rgb,
                    source_vertex_indices=batch.source_vertex_indices,
                    vertices_buf=(
                        np.array(batch.vertices, dtype=np.float32, copy=True)
                        if batch.source_vertex_indices is not None
                        else None
                    ),
                    source_side_ids=src_sids,
                    base_vertices=batch.vertices if (src_sids is not None and batch.source_vertex_indices is None) else None,
                )
            )

        if package.skybox is not None:
            self._sky_cube_tex = upload_skybox_cubemap(self._sky_cube_tex, package.skybox)
        elif self._sky_cube_tex is not None:
            self._sky_cube_tex.destroy()
            self._sky_cube_tex = None

        if package.water is not None and package.water.vertex_count > 0:
            if self._water_vbo is None:
                wvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                wvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                if wvbo.create():
                    self._water_vbo = wvbo
            if self._water_vbo is not None:
                self._water_vbo.bind()
                self._water_vbo.allocate(package.water.vertices.tobytes(), package.water.vertices.nbytes)
                self._water_vbo.release()
                self._water_vert_count = int(package.water.vertex_count)
                self._water_tropical = bool(package.water.tropical)
                self._water_level_hu = float(package.water.water_level_hu)
                self._upload_water_depth_tex_current(backend, self._water_level_hu)
        else:
            self._water_vert_count = 0
            self._water_level_hu = None
            if self._water_depth_tex is not None:
                self._water_depth_tex.destroy()
                self._water_depth_tex = None

        self._model_lib = package.model_library
        self._prop_groups = dict(package.prop_groups)
        self._uploaded_backend_id = id(backend)
        self._uploaded_pkg_id = id(package)
        self._uploaded_disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        self._uploaded_prop_key = build_prop_topdown_key(backend, show_props=True)
        self._uploaded_solid_vis_rev = int(
            getattr(backend, "solid_visibility_revision", getattr(backend, "visgroup_revision", 0))
        )
        if getattr(backend, "has_active_solid_vis_filter", getattr(backend, "quick_hide_active", False) or getattr(backend, "visgroup_filter_active", False)):
            self._refresh_visibility_current(backend)

    def _refresh_visibility_current(self, backend: SceneBackend) -> None:
        hidden_sides = backend.effective_hidden_side_ids() if hasattr(backend, "effective_hidden_side_ids") else frozenset()
        iso_sides = backend.effective_isolated_side_ids() if hasattr(backend, "effective_isolated_side_ids") else None
        for batch in self._gl_batches:
            src_verts = batch.vertices_buf if batch.vertices_buf is not None else batch.base_vertices
            if src_verts is None or batch.source_side_ids is None:
                continue
            filtered, vcount = filter_material_batch_vertices_by_side_ids(
                src_verts, batch.source_side_ids, hidden_side_ids=hidden_sides, isolated_side_ids=iso_sides
            )
            batch.vbo.bind()
            if vcount > 0:
                batch.vbo.allocate(filtered.tobytes(), filtered.nbytes)
            batch.vbo.release()
            batch.vertex_count = vcount

    def _upload_water_depth_tex_current(self, backend: SceneBackend, water_level_hu: float) -> None:
        """Upload a north-up RGB8 depth map encoding ``clamp((water_z - height)/256, 0, 1)``."""
        heights = np.asarray(backend.surface.primary_heightfield.values, dtype=np.float32)
        if heights.size == 0:
            return
        # Flip vertically so row 0 = north (max_y), then apply a gentle 3x3 smooth to remove grid steps.
        depth_norm = np.clip((float(water_level_hu) - heights[::-1, :]) / 256.0, 0.0, 1.0)
        if depth_norm.shape[0] >= 3 and depth_norm.shape[1] >= 3:
            p = np.pad(depth_norm, 1, mode="edge")
            depth_norm = (
                p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
                + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
                + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
            ) * (1.0 / 16.0)
        d8 = np.clip(depth_norm * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        rgb = np.ascontiguousarray(np.repeat(d8[..., None], 3, axis=-1))
        self._water_depth_tex = upload_2d_texture(
            self._water_depth_tex, rgb, has_alpha=False, repeat=False, mipmaps=False
        )

    def _refresh_displacements_current(self, backend: SceneBackend) -> None:
        """Fast in-place displacement VBO update after Wave-3 sculpting (context MUST be current)."""
        disp_eng = getattr(backend, "displacement_engine", None)
        if disp_eng is None or not self._gl_batches:
            return
        verts_arr, norms_arr, alphas_arr = disp_eng.current_channels_readonly()
        for batch in self._gl_batches:
            fi = batch.source_vertex_indices
            buf = batch.vertices_buf
            if fi is None or buf is None or buf.shape[0] != fi.size:
                continue
            buf[:, 0:3] = verts_arr[fi]
            buf[:, 3:6] = norms_arr[fi]
            buf[:, 8] = alphas_arr[fi]
            batch.vbo.bind()
            batch.vbo.write(0, buf.tobytes(), buf.nbytes)
            batch.vbo.release()
        if self._water_level_hu is not None and self._water_vert_count > 0:
            self._upload_water_depth_tex_current(backend, self._water_level_hu)

    def _draw_props_current(
        self,
        gl,
        q_mvp: QMatrix4x4,
        bounds: SceneBounds,
        package: "VmfPreviewPackage",
        sun_vec: QVector3D,
        eye_vec: QVector3D,
        *,
        cutaway_z: float | None = None,
    ) -> None:
        if self._prop_prog is None or self._model_lib is None or not self._prop_groups:
            return
        atm = package.atmosphere
        prog = self._prop_prog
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
        for model_path, instances in self._prop_groups.items():
            by_skin: dict[int, list] = {}
            for inst in instances:
                by_skin.setdefault(int(inst.skin), []).append(inst)
            for skin_idx, skin_instances in by_skin.items():
                gl_model = self._prop_cache.get_or_upload(model_path, self._model_lib, skin=skin_idx)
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

    def will_use_gpu(self, package: "VmfPreviewPackage | None" = None) -> bool:
        """Return True iff the GPU offscreen FBO pipeline will be used for *package*."""
        return bool(package is not None and package.material_batches and self._ensure_gl())

    def render(
        self,
        backend: SceneBackend,
        package: "VmfPreviewPackage | None" = None,
        *,
        show_props: bool = True,
        cutaway_z: float | None = None,
    ) -> QImage:
        """Return a cached north-up ``Format_RGB32`` top-down render of ``backend``."""
        disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        surface_key = build_surface_topdown_key(backend, package, cutaway_z=cutaway_z)
        want_props = bool(show_props)
        use_gpu = self.will_use_gpu(package)

        if use_gpu and package is not None:
            prop_key = build_prop_topdown_key(backend, show_props=want_props)
            key: tuple[object, ...] = ("gpu", surface_key, prop_key)
            if self._cached_key == key and self._cached_image is not None and not self._cached_image.isNull():
                return self._cached_image
            img = self._render_gpu(
                backend, package, disp_rev, prop_key, show_props=want_props, cutaway_z=cutaway_z
            )
            if img is not None and not img.isNull():
                self._cached_key = key
                self._cached_image = img
                self._last_used_gpu = True
                return img

        # Pure CPU fallback does NOT draw 3D props -> strictly ignore prop_topdown_key / overlay_revision!
        cpu_key: tuple[object, ...] = ("cpu", surface_key)
        if self._cached_key == cpu_key and self._cached_image is not None and not self._cached_image.isNull():
            return self._cached_image

        img = render_vmf_topdown_cpu(backend, package, cutaway_z=cutaway_z)
        self._cached_key = cpu_key
        self._cached_image = img
        self._last_used_gpu = False
        return img

    def _render_gpu(
        self,
        backend: SceneBackend,
        package: "VmfPreviewPackage",
        disp_rev: int,
        prop_key: tuple[object, ...],
        *,
        show_props: bool = True,
        cutaway_z: float | None = None,
    ) -> QImage | None:
        if self._gl_ctx is None or self._gl_surface is None or self._gl_funcs is None or self._vao is None:
            return None
        bounds = backend.surface.bounds
        pw, ph = compute_topdown_dimensions(bounds, self._max_size_px)

        if not self._gl_ctx.makeCurrent(self._gl_surface):
            return None
        try:
            self._prop_cache.drain_deferred_destroy()
            fbo = self._ensure_fbo(pw, ph)
            if fbo is None:
                return None

            need_upload = self._uploaded_backend_id != id(backend) or self._uploaded_pkg_id != id(package)
            solid_vis_rev = int(
                getattr(backend, "solid_visibility_revision", getattr(backend, "visgroup_revision", 0))
            )
            if need_upload:
                self._upload_package_current(backend, package)
            else:
                if self._uploaded_disp_rev != disp_rev:
                    self._uploaded_disp_rev = disp_rev
                    self._refresh_displacements_current(backend)
                if self._uploaded_solid_vis_rev != solid_vis_rev:
                    self._uploaded_solid_vis_rev = solid_vis_rev
                    self._refresh_visibility_current(backend)
                if show_props and self._uploaded_prop_key != prop_key:
                    self._uploaded_prop_key = prop_key
                    try:
                        from source.vmf_scene.vmf_preview_assets import build_vmf_prop_overlay

                        prop_groups, _fb, _cnt = build_vmf_prop_overlay(
                            backend, model_library=self._model_lib
                        )
                        self._prop_groups = dict(prop_groups)
                    except Exception:
                        pass

            gl = self._gl_funcs
            fbo.bind()
            self._vao.bind()
            gl.glViewport(0, 0, pw, ph)

            # Clear to deep ocean tint if water is present, else clean slate matching the 2D editor.
            if self._water_vert_count > 0:
                if self._water_tropical:
                    gl.glClearColor(0.04, 0.22, 0.36, 1.0)
                else:
                    gl.glClearColor(0.05, 0.16, 0.27, 1.0)
            else:
                gl.glClearColor(0.10, 0.14, 0.17, 1.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDepthFunc(GL_LEQUAL)
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)
            gl.glDisable(GL_CULL_FACE)

            q_mvp = build_ortho_topdown_mvp(bounds)
            atm = package.atmosphere
            sun_vec = QVector3D(float(atm.sun_dir[0]), float(atm.sun_dir[1]), float(atm.sun_dir[2]))
            # Place virtual eye high overhead so Fresnel water reflection stays crisp & anti-tiling reads naturally.
            eye_z = float(bounds.max_z) + max(8000.0, max(float(bounds.width_hu), float(bounds.height_hu)) * 0.45)
            eye_vec = QVector3D(float(bounds.center_x), float(bounds.center_y), eye_z)
            fog_vec = QVector3D(*atm.fog_rgb)

            # 1) Opaque VMF terrain displacements + world/detail brushes with real VMT/VTF textures
            if self._vmf_mat_prog is not None and self._gl_batches:
                vprog = self._vmf_mat_prog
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

                for batch in self._gl_batches:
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

            # 2) Real StudioMDL 3D props (trees, rocks, ships, buildings, vehicles, crates)
            if show_props:
                self._draw_props_current(gl, q_mvp, bounds, package, sun_vec, eye_vec, cutaway_z=cutaway_z)

            # 3) Reflective translucent water pass over submerged seabed & shorelines
            if self._water_prog is not None and self._water_vbo is not None and self._water_vert_count > 0:
                gl.glEnable(GL_BLEND)
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                gl.glDepthMask(False)
                wprog = self._water_prog
                wprog.bind()
                wprog.setUniformValue("uMVP", q_mvp)
                gl.glUniform1f(wprog.uniformLocation("uZScale"), 1.0)
                has_cube = self._sky_cube_tex is not None
                gl.glUniform1i(wprog.uniformLocation("uHasSkyCube"), 1 if has_cube else 0)
                gl.glUniform1i(wprog.uniformLocation("uSkyCube"), 0)
                if has_cube and self._sky_cube_tex is not None:
                    self._sky_cube_tex.bind(0)
                has_depth = self._water_depth_tex is not None
                gl.glUniform1i(wprog.uniformLocation("uHasDepthTex"), 1 if has_depth else 0)
                gl.glUniform1i(wprog.uniformLocation("uDepthTex"), 1)
                if has_depth and self._water_depth_tex is not None:
                    self._water_depth_tex.bind(1)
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
                gl.glUniform1i(wprog.uniformLocation("uTropical"), 1 if self._water_tropical else 0)
                gl.glUniform1i(wprog.uniformLocation("uCutawayEnabled"), 1 if cutaway_z is not None else 0)
                gl.glUniform1f(wprog.uniformLocation("uCutawayZ"), float(cutaway_z) if cutaway_z is not None else 1e9)

                self._water_vbo.bind()
                a_pos = wprog.attributeLocation("aPos")
                a_dep = wprog.attributeLocation("aDepth")
                w_stride = 4 * 4
                wprog.enableAttributeArray(a_pos)
                wprog.enableAttributeArray(a_dep)
                wprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, w_stride)
                wprog.setAttributeBuffer(a_dep, GL_FLOAT, 12, 1, w_stride)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._water_vert_count)
                wprog.disableAttributeArray(a_pos)
                wprog.disableAttributeArray(a_dep)
                self._water_vbo.release()
                if has_depth and self._water_depth_tex is not None:
                    self._water_depth_tex.release(1)
                if has_cube and self._sky_cube_tex is not None:
                    self._sky_cube_tex.release(0)
                wprog.release()
                gl.glDepthMask(True)
                gl.glDisable(GL_BLEND)

            self._vao.release()
            fbo.release()
            img = fbo.toImage().convertToFormat(QImage.Format.Format_RGB32)
            return img
        finally:
            self._gl_ctx.doneCurrent()

    def clear_cache(self) -> None:
        self._cached_key = None
        self._cached_image = None
        self._uploaded_backend_id = None
        self._uploaded_pkg_id = None
        self._uploaded_disp_rev = -1
        self._uploaded_prop_key = None
        self._uploaded_solid_vis_rev = -1
        self._prop_groups = {}
        self._model_lib = None

    def cleanup(self) -> None:
        self.clear_cache()
        if not self._gl_ready or self._gl_ctx is None or self._gl_surface is None:
            return
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.disconnect(self.cleanup)
            except (RuntimeError, TypeError):
                pass
        if self._gl_ctx.makeCurrent(self._gl_surface):
            try:
                self._destroy_batches()
                self._prop_cache.clear()
                if self._sky_cube_tex is not None:
                    self._sky_cube_tex.destroy()
                    self._sky_cube_tex = None
                if self._water_depth_tex is not None:
                    self._water_depth_tex.destroy()
                    self._water_depth_tex = None
                if self._water_vbo is not None:
                    self._water_vbo.destroy()
                    self._water_vbo = None
                if self._vao is not None:
                    self._vao.destroy()
                    self._vao = None
                if self._fbo is not None:
                    del self._fbo
                    self._fbo = None
            finally:
                self._gl_ctx.doneCurrent()
        self._gl_ready = False
