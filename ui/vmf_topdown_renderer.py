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
from .vmf_topdown_gl_passes import (
    TOPDOWN_WATER_FRAG as _TOPDOWN_WATER_FRAG,
    build_ortho_topdown_mvp,
    draw_topdown_props,
    draw_topdown_vmf_batches,
    draw_topdown_water,
)

if TYPE_CHECKING:
    from source.mdl_read import GameModelLibrary, ScopedModelLibrary
    from source.preview_assets import PropInstance
    from source.vmf_scene.vmf_preview_assets import VmfPreviewPackage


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
        draw_topdown_props(
            gl,
            self._prop_prog,
            self._prop_cache,
            self._model_lib,
            self._prop_groups,
            q_mvp,
            bounds,
            package.atmosphere,
            sun_vec,
            eye_vec,
            cutaway_z=cutaway_z,
        )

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
                draw_topdown_vmf_batches(
                    gl, self._vmf_mat_prog, self._gl_batches, q_mvp, atm, sun_vec, eye_vec, fog_vec,
                    cutaway_z=cutaway_z,
                )

            # 2) Real StudioMDL 3D props (trees, rocks, ships, buildings, vehicles, crates)
            if show_props:
                self._draw_props_current(gl, q_mvp, bounds, package, sun_vec, eye_vec, cutaway_z=cutaway_z)

            # 3) Reflective translucent water pass over submerged seabed & shorelines
            draw_topdown_water(
                gl, self._water_prog, self._water_vbo, self._water_vert_count,
                sky_cube_tex=self._sky_cube_tex, water_depth_tex=self._water_depth_tex,
                water_tropical=self._water_tropical, q_mvp=q_mvp, bounds=bounds,
                atm=atm, sun_vec=sun_vec, fog_vec=fog_vec, cutaway_z=cutaway_z,
            )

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
