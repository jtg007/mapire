"""Direct GPU QOpenGLWidget surface & platform presentation selector for 3D Viewport (Etappe 2.1).

Eliminates per-frame synchronous ``fbo.toImage()`` (``glReadPixels``) CPU readbacks on
regular desktop OpenGL platforms (Windows ``windows``, Linux X11 ``xcb``, etc.) by hosting
a dedicated ``QOpenGLWidget`` child that renders directly into its GPU default framebuffer
(or hardware-blits via ``glBlitFramebuffer`` when DPR-capped on Laptop/iGPU profiles).

Retains the private ``QOffscreenSurface`` + ``QOpenGLFramebufferObject`` + ``toImage()`` path
strictly for:
  1. Headless/offscreen test platforms (``QT_QPA_PLATFORM=offscreen`` / ``minimal``),
  2. Explicit screenshot/thumbnail grabs (``grabFramebuffer()`` on hidden canvases), and
  3. Wayland/KWin sessions (``wayland*``) where ``QOpenGLWidget`` inside ``QMainWindow``
     causes EGL backingstore hijacking / alpha bleed-through (opt-in via ``MAPIRE_GL_PRESENT=direct``).

Boundary rules: zero ``source.*`` or ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
import os
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QOffscreenSurface, QOpenGLContext, QPainter, QSurfaceFormat
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget

from .cloud_sea_3d import cleanup_canvas_cloud_sea_gpu_cache
from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_scene_3d import (
    COLOR_FRAG,
    COLOR_VERT,
    GL_RGBA8,
    GL_TEXTURE_CUBE_MAP_SEAMLESS,
    HORIZON_FRAG,
    HORIZON_VERT,
    PROP_FRAG,
    PROP_VERT,
    SKYBOX_BOUNDS_FRAG,
    SKYBOX_BOUNDS_VERT,
    SKY_FRAG,
    SKY_VERT,
    TERRAIN_FRAG,
    TERRAIN_VERT,
    VMF_MAT_FRAG,
    VMF_MAT_VERT,
    WATER_FRAG,
    WATER_VERT,
)
from .gl_shadows_3d import GRASS_FRAG, GRASS_VERT

GL_FRAMEBUFFER = 0x8D40
GL_READ_FRAMEBUFFER = 0x8CA8
GL_DRAW_FRAMEBUFFER = 0x8CA9
GL_COLOR_BUFFER_BIT = 0x00004000
GL_LINEAR = 0x2601
GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01


class GLPresentMode(str, Enum):
    """Live 3D presentation transport selected per Qt platform."""

    DIRECT_GPU = "direct_gpu"
    OFFSCREEN_FBO = "offscreen_fbo"


_HEADLESS_PLATFORMS = frozenset({"", "offscreen", "minimal", "minimalegl", "vnc", "linuxfb"})


def select_gl_present_mode(
    platform_name: str,
    env: Mapping[str, str] | None = None,
) -> GLPresentMode:
    """Choose pure-GPU direct rendering vs bounded offscreen-FBO fallback for *platform_name*.

    - ``MAPIRE_GL_PRESENT=direct|gpu`` forces ``DIRECT_GPU`` (except on headless platforms).
    - ``MAPIRE_GL_PRESENT=offscreen|fbo`` forces ``OFFSCREEN_FBO``.
    - Headless platforms (``offscreen``, ``minimal``, etc.) always use ``OFFSCREEN_FBO``.
    - ``wayland*`` defaults to ``OFFSCREEN_FBO`` to keep ``QMainWindow`` on a native opaque
      raster backingstore under KWin/Wayland (D-146/D-147).
    - Windows (``windows``), X11 (``xcb``), and other desktop GL platforms use ``DIRECT_GPU``.
    """

    plat = str(platform_name or "").strip().lower()
    if plat in _HEADLESS_PLATFORMS:
        return GLPresentMode.OFFSCREEN_FBO
    active_env = os.environ if env is None else env
    override = str(active_env.get("MAPIRE_GL_PRESENT", "") or "").strip().lower()
    if override in ("offscreen", "fbo", "readback"):
        return GLPresentMode.OFFSCREEN_FBO
    if override in ("direct", "gpu", "widget"):
        return GLPresentMode.DIRECT_GPU
    if plat.startswith("wayland"):
        return GLPresentMode.OFFSCREEN_FBO
    return GLPresentMode.DIRECT_GPU


def build_gl_core_surface_format() -> QSurfaceFormat:
    """Return the standard OpenGL 3.3 Core surface format used by Mapire."""

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setAlphaBufferSize(0)
    return fmt


def query_gl_renderer_strings(gl: Any) -> tuple[str, str]:
    """Safely read ``(vendor, renderer)`` strings from an active GL 3.3 context."""

    if gl is None or not hasattr(gl, "glGetString"):
        return ("", "")
    try:
        vendor_raw = gl.glGetString(GL_VENDOR)
        renderer_raw = gl.glGetString(GL_RENDERER)
        vendor = vendor_raw.decode("utf-8", errors="replace") if isinstance(vendor_raw, bytes) else str(vendor_raw or "")
        renderer = (
            renderer_raw.decode("utf-8", errors="replace")
            if isinstance(renderer_raw, bytes)
            else str(renderer_raw or "")
        )
        return (vendor.strip(), renderer.strip())
    except Exception:
        return ("", "")


class DirectGLHudOverlayWidget(QWidget):
    """Lightweight transparent child overlay painting 2D HUD elements above ``DirectGLSurfaceWidget``."""

    def __init__(self, canvas: Any) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API name
        canvas = self._canvas
        if not canvas._has_active_2d_hud():
            return
        painter = QPainter(self)
        try:
            canvas._paint_2d_hud_overlays(painter)
        finally:
            painter.end()


class DirectGLSurfaceWidget(QOpenGLWidget):
    """Hosted OpenGL 3.3 Core widget presenting frames directly on the GPU without ``fbo.toImage()``."""

    def __init__(self, canvas: Any) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._gl_initialized = False
        self._gl_failed = False
        self._direct_paint_count = 0
        self._blit_paint_count = 0
        self.setFormat(build_gl_core_surface_format())
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    @property
    def is_gl_ready(self) -> bool:
        return self._gl_initialized and not self._gl_failed and bool(self._canvas._gl_ready)

    @property
    def direct_paint_count(self) -> int:
        return self._direct_paint_count

    @property
    def blit_paint_count(self) -> int:
        return self._blit_paint_count

    def initializeGL(self) -> None:  # noqa: N802 - Qt API name
        ctx = self.context()
        if ctx is None:
            self._fail_to_offscreen("Could not obtain QOpenGLWidget OpenGL 3.3 context")
            return
        prof = QOpenGLVersionProfile()
        prof.setVersion(3, 3)
        prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        funcs = QOpenGLVersionFunctionsFactory.get(prof, ctx)
        if funcs is None or not funcs.initializeOpenGLFunctions():
            self._fail_to_offscreen("Could not load OpenGL 3.3 Core functions on widget context")
            return
        if not self._canvas._init_gl_in_current_context(ctx, funcs, surface=None):
            self._fail_to_offscreen(self._canvas._gl_error or "Direct OpenGL initialization failed")
            return
        try:
            ctx.aboutToBeDestroyed.connect(self._canvas._cleanup_gl)
        except (RuntimeError, TypeError):
            pass
        self._gl_initialized = True
        self._gl_failed = False

    def _fail_to_offscreen(self, reason: str) -> None:
        self._gl_failed = True
        self._gl_initialized = False
        self._canvas._fallback_from_direct_gl(reason)

    def paintGL(self) -> None:  # noqa: N802 - Qt API name
        if not self.is_gl_ready:
            return
        canvas = self._canvas
        gl = canvas._gl_funcs
        if gl is None:
            return
        widget_dpr = max(1.0, float(self.devicePixelRatioF()))
        fb_w = max(2, int(round(self.width() * widget_dpr)))
        fb_h = max(2, int(round(self.height() * widget_dpr)))
        eff_dpr = canvas._effective_render_dpr(widget_dpr)
        rw = max(2, int(round(self.width() * eff_dpr)))
        rh = max(2, int(round(self.height() * eff_dpr)))
        default_fbo = int(self.defaultFramebufferObject())

        canvas._prepare_gl_frame()
        use_scaled_blit = (rw != fb_w or rh != fb_h) and hasattr(gl, "glBlitFramebuffer")
        if use_scaled_blit:
            fbo = canvas._ensure_fbo(rw, rh)
            if fbo is not None:
                fbo.bind()
                canvas._draw_gl_scene(rw, rh)
                fbo.release()
                gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, int(fbo.handle()))
                gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, default_fbo)
                gl.glBlitFramebuffer(0, 0, rw, rh, 0, 0, fb_w, fb_h, GL_COLOR_BUFFER_BIT, GL_LINEAR)
                gl.glBindFramebuffer(GL_FRAMEBUFFER, default_fbo)
                self._blit_paint_count += 1
            else:
                gl.glBindFramebuffer(GL_FRAMEBUFFER, default_fbo)
                canvas._draw_gl_scene(fb_w, fb_h)
                self._direct_paint_count += 1
        else:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, default_fbo)
            canvas._draw_gl_scene(fb_w, fb_h)
            self._direct_paint_count += 1

        canvas._frame_dirty = False
        canvas._last_render_time = time.monotonic()

    def grab_opaque_image(self) -> QImage:
        """Read back the GPU framebuffer ONLY for explicit screenshot / export requests."""
        img = self.grabFramebuffer()
        if not img.isNull():
            img = img.copy()
            img.reinterpretAsFormat(QImage.Format.Format_RGB32)
        return img


def init_canvas_gl_resources(canvas: Any, ctx: Any, funcs: Any, *, surface: Any = None) -> bool:
    """Compile all 3D viewport GLSL 330 programs, create shared VAO/sky VBO, and read GL_RENDERER."""

    vendor, renderer = query_gl_renderer_strings(funcs)
    canvas._gl_vendor_str = vendor
    canvas._gl_renderer_str = renderer
    if hasattr(canvas, "_refresh_resolved_graphics_profile"):
        canvas._refresh_resolved_graphics_profile(request_redraw=False)
    target_shadow = int(getattr(getattr(canvas, "_resolved_graphics_profile", None), "shadow_map_size", canvas._shadow_map.size))
    canvas._shadow_map.size = max(256, target_shadow)

    canvas._sky_prog = canvas._compile_program(SKY_VERT, SKY_FRAG)
    canvas._terrain_prog = canvas._compile_program(TERRAIN_VERT, TERRAIN_FRAG)
    canvas._horizon_prog = canvas._compile_program(HORIZON_VERT, HORIZON_FRAG)
    canvas._water_prog = canvas._compile_program(WATER_VERT, WATER_FRAG)
    if canvas._water_prog is not None:
        canvas._water_prog.bind()
        funcs.glUniform1i(canvas._water_prog.uniformLocation("uSkyCube"), 0)
        funcs.glUniform1i(canvas._water_prog.uniformLocation("uShadowMap"), 1)
        canvas._water_prog.release()
    canvas._prop_prog = canvas._compile_program(PROP_VERT, PROP_FRAG)
    canvas._color_prog = canvas._compile_program(COLOR_VERT, COLOR_FRAG)
    canvas._vmf_mat_prog = canvas._compile_program(VMF_MAT_VERT, VMF_MAT_FRAG)
    canvas._skybox_bounds_prog = canvas._compile_program(SKYBOX_BOUNDS_VERT, SKYBOX_BOUNDS_FRAG)
    canvas._grass_prog = canvas._compile_program(GRASS_VERT, GRASS_FRAG)
    canvas._shadow_map.initialize(canvas, funcs)
    if not (
        canvas._sky_prog
        and canvas._terrain_prog
        and canvas._horizon_prog
        and canvas._water_prog
        and canvas._prop_prog
        and canvas._color_prog
        and canvas._vmf_mat_prog
        and canvas._skybox_bounds_prog
    ):
        canvas._gl_error = "GLSL shader compilation failed"
        return False
    funcs.glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)
    vao = QOpenGLVertexArrayObject(canvas)
    if not vao.create():
        canvas._gl_error = "Could not create OpenGL VAO"
        return False
    vao.bind()
    quad = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    sky_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
    sky_vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
    if not sky_vbo.create():
        vao.release()
        canvas._gl_error = "Could not create OpenGL sky buffer"
        return False
    sky_vbo.bind()
    upload_buffer_zero_copy(sky_vbo, quad, reallocate=True)
    sky_vbo.release()
    vao.release()
    canvas._gl_ctx = ctx
    canvas._gl_surface = surface
    canvas._gl_funcs = funcs
    canvas._vao = vao
    canvas._sky_vbo = sky_vbo
    canvas._gl_ready = True
    app = QApplication.instance()
    if app is not None:
        try:
            app.aboutToQuit.connect(canvas._cleanup_gl)
        except (RuntimeError, TypeError):
            pass
    return True


def destroy_canvas_gl_resources_in_context(canvas: Any) -> None:
    """Destroy all textures, caches, overlays, VBOs, VAOs, and FBO while GL context is current."""

    for tex_attr in (
        "_base_tex", "_overlay_tex", "_sky_cube_tex",
        "_gpu_main_tex0", "_gpu_main_tex1", "_gpu_path_tex0", "_gpu_path_tex1",
        "_gpu_sky_tex0", "_gpu_sky_tex1", "_gpu_splat_tex", "_gpu_light_tex", "_gpu_track_tex",
    ):
        tex = getattr(canvas, tex_attr, None)
        if tex is not None:
            tex.destroy()
            setattr(canvas, tex_attr, None)
    cleanup_canvas_cloud_sea_gpu_cache(canvas)
    if hasattr(canvas, "_vao_cache"):
        canvas._vao_cache.destroy_all()
    if hasattr(canvas, "_prog_cache"):
        canvas._prog_cache.clear()
    if hasattr(canvas, "_accent_lights") and hasattr(canvas._accent_lights, "clear_location_cache"):
        canvas._accent_lights.clear_location_cache()
    canvas._has_overlay_tex = False
    canvas._gpu_terrain_ready = False
    canvas._terrain_grid_shape = None
    canvas._terrain_ibo_shape = None
    canvas._prop_cache.clear()
    canvas._prop_instance_cache.clear()
    canvas._destroy_structure_gl_batches()
    canvas._destroy_vmf_gl_batches()
    for vbo, _count in canvas._layer_vbos.values():
        vbo.destroy()
    canvas._layer_vbos.clear()
    for overlay in (
        canvas._shadow_map, canvas._vis_overlay, canvas._leak_overlay, canvas._io_overlay,
        canvas._vmf_vis_overlay, canvas._vmf_cordon_overlay, canvas._vmf_structures_overlay,
        canvas._collision_ghost_3d, canvas._transform_gizmo_3d,
    ):
        overlay.destroy()
    for brush_attr in ("_brush_renderer", "_brush_subobj", "_brush_clip", "_clearance_gauge_3d", "_source_details_3d", "_collab_overlay_3d"):
        obj = getattr(canvas, brush_attr, None)
        if obj is not None:
            obj.destroy_gl()
    for buf_attr in (
        "_terrain_vbo", "_terrain_ibo", "_sky_vbo", "_horizon_vbo",
        "_water_vbo", "_skybox_bounds_vbo", "_grass_vbo", "_vao",
    ):
        buf = getattr(canvas, buf_attr, None)
        if buf is not None:
            buf.destroy()
            setattr(canvas, buf_attr, None)
    if canvas._gl_fbo is not None:
        del canvas._gl_fbo
        canvas._gl_fbo = None
        canvas._gl_fbo_size = (0, 0)


def ensure_offscreen_gl_context(canvas: Any) -> bool:
    """Create the private offscreen OpenGL 3.3 Core context (used for offscreen/Wayland/hidden grabs)."""

    if canvas._gl_ready:
        return True
    if canvas._gl_init_attempted:
        return False
    canvas._gl_init_attempted = True
    app = QApplication.instance()
    if app is not None and app.platformName() == "offscreen":
        canvas._gl_error = "OpenGL disabled in offscreen test platform"
        return False
    ctx = QOpenGLContext(canvas)
    ctx.setFormat(build_gl_core_surface_format())
    if not ctx.create():
        canvas._gl_error = "Could not create OpenGL 3.3 context"
        return False
    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        canvas._gl_error = "Could not activate offscreen OpenGL surface"
        return False
    try:
        prof = QOpenGLVersionProfile()
        prof.setVersion(3, 3)
        prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        funcs = QOpenGLVersionFunctionsFactory.get(prof, ctx)
        if funcs is None or not funcs.initializeOpenGLFunctions():
            canvas._gl_error = "Could not load OpenGL 3.3 Core functions"
            return False
        return canvas._init_gl_in_current_context(ctx, funcs, surface=surface)
    finally:
        ctx.doneCurrent()
        if not canvas._gl_ready:
            surface.destroy()


def ensure_canvas_fbo(canvas: Any, w: int, h: int) -> QOpenGLFramebufferObject | None:
    """Create or resize *canvas*'s RGBA8 + depth/stencil FBO."""

    if canvas._gl_fbo is not None and canvas._gl_fbo_size == (w, h):
        return canvas._gl_fbo
    if canvas._gl_fbo is not None:
        del canvas._gl_fbo
        canvas._gl_fbo = None
    fbo_fmt = QOpenGLFramebufferObjectFormat()
    fbo_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
    fbo_fmt.setInternalTextureFormat(GL_RGBA8)
    fbo = QOpenGLFramebufferObject(QSize(w, h), fbo_fmt)
    if not fbo.isValid():
        return None
    canvas._gl_fbo = fbo
    canvas._gl_fbo_size = (w, h)
    return fbo


def cleanup_canvas_gl_lifecycle(canvas: Any) -> None:
    """Release all GL resources cleanly across both DIRECT_GPU and OFFSCREEN_FBO modes."""

    canvas._frame_timer.stop()
    canvas._fly_timer.stop()
    canvas._shutdown_horizon_workers()
    if not canvas._gl_ready or canvas._gl_ctx is None:
        if canvas._gl_surface is not None:
            canvas._gl_surface.destroy()
            canvas._gl_surface = None
        return
    app = QApplication.instance()
    if app is not None:
        try:
            app.aboutToQuit.disconnect(canvas._cleanup_gl)
        except (RuntimeError, TypeError):
            pass
    if canvas._direct_gl_widget is not None and canvas._direct_gl_widget.is_gl_ready:
        canvas._direct_gl_widget.makeCurrent()
        try:
            destroy_canvas_gl_resources_in_context(canvas)
        finally:
            canvas._direct_gl_widget.doneCurrent()
    elif canvas._gl_surface is not None and canvas._gl_ctx.makeCurrent(canvas._gl_surface):
        try:
            destroy_canvas_gl_resources_in_context(canvas)
        finally:
            canvas._gl_ctx.doneCurrent()
    if canvas._gl_surface is not None:
        canvas._gl_surface.destroy()
    canvas._gl_surface = canvas._gl_ctx = canvas._gl_funcs = None
    canvas._gl_ready = False


__all__ = [
    "DirectGLHudOverlayWidget",
    "DirectGLSurfaceWidget",
    "GLPresentMode",
    "GL_COLOR_BUFFER_BIT",
    "GL_DRAW_FRAMEBUFFER",
    "GL_FRAMEBUFFER",
    "GL_LINEAR",
    "GL_READ_FRAMEBUFFER",
    "GL_RENDERER",
    "GL_VENDOR",
    "build_gl_core_surface_format",
    "cleanup_canvas_gl_lifecycle",
    "destroy_canvas_gl_resources_in_context",
    "ensure_canvas_fbo",
    "ensure_offscreen_gl_context",
    "init_canvas_gl_resources",
    "query_gl_renderer_strings",
    "select_gl_present_mode",
]
