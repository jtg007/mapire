"""Dynamic OpenGL 3.3 Core renderer for :class:`ConvexBrush`, Smart Workplane grid, and blockout preview (Etappe 3A.3).

Performance & architecture guarantees:
- **Zero base-VMF VBO rebuilds**: maintains its own dynamic ``GLVmfMaterialBatch`` list for
  world-material faces and translucent ``ColoredMesh`` / wireframe batches for tool textures
  (``toolsnodraw``, ``toolsplayerclip``, ``toolsclip``, ``toolsskybox``, ``toolstrigger``,
  ``toolshint``, ``toolsskip``), updated ONLY when the brush tuple or filter changes.
- **Zero main-thread disk I/O**: reuses already-loaded GPU ``QOpenGLTexture`` instances from
  the viewport's existing material batches / async VPK texture cache, gracefully falling back
  to shaded material tints when a VTF is not yet loaded.
- **0 % idle GPU load**: zero timers, zero background redraw loops; draws strictly inside
  ``paintGL``.
- Zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.abyss_cloud_ops import synthesize_canyon_mist_card_rgba
from core.convex_brush import ConvexBrush
from core.convex_brush_uv import (
    is_clip_tool_material,
    is_tool_material,
    material_basename,
    normalize_brush_material,
    tool_material_rgba,
)
from core.terrain.cloud_abyss_ring import CLOUD_ABYSS_FOG_LAYERS, synthesize_cloud_abyss_sea_rgba

from .brush_workplane_3d import (
    BrushBlockoutSession,
    SmartWorkplane3D,
    build_workplane_grid_vertices,
)
from .gl_buffer_streaming import upload_buffer_zero_copy
from .gl_program_cache import GLProgramCache, bind_vmf_batch_vao
from .gl_scene_3d import (
    GL_BLEND,
    GL_FLOAT,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    GLVmfMaterialBatch,
    upload_2d_texture,
)

_CLOUD_SEA_MAT_RE = re.compile(r"cloud_abyss_sea_l([0-3])_([0-9a-f]{6})")
_MIST_CARD_MAT_RE = re.compile(r"canyon_mist_card_([0-9a-f]{6})")


def _classify_and_synth_cloud_brush_mat(mat: str) -> tuple[bool, bool, bool, float, np.ndarray | None]:
    low = str(mat or "").lower()
    m_mist = _MIST_CARD_MAT_RE.search(low)
    if m_mist:
        hx = m_mist.group(1)
        rgba = synthesize_canyon_mist_card_rgba(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        return True, True, True, 0.85, rgba
    m_sea = _CLOUD_SEA_MAT_RE.search(low)
    if m_sea:
        li, hx = int(m_sea.group(1)), m_sea.group(2)
        layer = CLOUD_ABYSS_FOG_LAYERS[max(0, min(len(CLOUD_ABYSS_FOG_LAYERS) - 1, li))]
        rgba = synthesize_cloud_abyss_sea_rgba(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), variant=layer.variant)
        return True, False, True, float(layer.alpha), rgba
    return False, False, False, 1.0, None
from .mesh_3d import ColoredMesh

GL_LINES = 0x0001

# Clean architectural fallback RGB tints when a world VTF is not yet resident on GPU.
_WORLD_MAT_FALLBACK_RGB: tuple[float, float, float] = (0.64, 0.66, 0.69)
_WORLD_MAT_SEALER_RGB: tuple[float, float, float] = (0.56, 0.64, 0.72)


def _lookup_existing_gpu_texture(
    canvas: Any,
    material: str,
) -> tuple[Any | None, tuple[float, float]]:
    """Find an already-uploaded ``QOpenGLTexture`` on *canvas* for *material* with 0 disk I/O."""
    norm = material.strip().replace("\\", "/").lower()
    base = material_basename(norm)
    for attr in ("_vmf_gl_batches", "_structure_gl_batches"):
        batches = getattr(canvas, attr, None)
        if not batches:
            continue
        for batch in batches:
            bmat = str(getattr(batch, "material_name", "") or "").strip().replace("\\", "/").lower()
            if (bmat == norm or material_basename(bmat) == base) and getattr(batch, "tex0", None) is not None:
                return batch.tex0, tuple(getattr(batch, "tex0_inv_size", (1.0 / 512.0, 1.0 / 512.0)))
    tex_cache = getattr(canvas, "_brush_vtf_tex_cache", None)
    if isinstance(tex_cache, Mapping):
        hit = tex_cache.get(norm)
        if hit is not None:
            return hit
    return None, (1.0 / 512.0, 1.0 / 512.0)


def build_convex_brush_cpu_batches(
    brushes: Sequence[ConvexBrush],
    *,
    hide_clip_volumes: bool = False,
    hide_all_tool_volumes: bool = False,
    hide_unselected_edges: bool = False,
    hidden_brush_ids: frozenset[str] = frozenset(),
    selected_brush_ids: frozenset[str] = frozenset(),
) -> tuple[
    dict[str, tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Partition visible ``ConvexBrush`` faces into GPU-ready CPU arrays (pure numpy, Qt-free).

    Returns ``(world_batches_by_mat, tool_tris_10f, edge_lines_6f, selected_edges_6f)`` where:
    - ``world_batches_by_mat[mat] = (verts_9f[N,9], bmin, bmax)`` matching ``VMF_MAT_VERT`` layout
      ``(px, py, pz, nx, ny, nz, u, v, alpha=0)``.
    - ``tool_tris_10f`` has rows ``(px, py, pz, nx, ny, nz, r, g, b, a)`` for translucent tool faces.
    - ``edge_lines_6f`` and ``selected_edges_6f`` have rows ``(px, py, pz, r, g, b)`` for ``GL_LINES``.
    """
    world_chunks: dict[str, list[np.ndarray]] = {}
    tool_chunks: list[np.ndarray] = []
    edge_chunks: list[np.ndarray] = []
    sel_edge_chunks: list[np.ndarray] = []

    for brush in brushes:
        if brush.brush_id in hidden_brush_ids:
            continue
        if hide_all_tool_volumes and all(is_tool_material(f.material) for f in brush.faces):
            continue
        if hide_clip_volumes and all(is_clip_tool_material(f.material) for f in brush.faces):
            continue
        geom = brush.geometry()
        is_sel = brush.brush_id in selected_brush_ids
        is_worldspawn = brush.target_class == "worldspawn"

        for rec in geom.faces:
            mat = rec.material
            if hide_all_tool_volumes and is_tool_material(mat):
                continue
            if hide_clip_volumes and is_clip_tool_material(mat):
                continue
            verts = rec.vertices
            k = int(verts.shape[0])
            if k < 3:
                continue
            nx, ny, nz = float(rec.normal[0]), float(rec.normal[1]), float(rec.normal[2])
            tool_rgba = tool_material_rgba(mat)

            # Edge wireframe (crisp silhouette + clear readability for clips/nodraw/selected)
            if is_sel or not hide_unselected_edges:
                edge_rgb = (
                    (0.98, 0.86, 0.24)
                    if is_sel
                    else (
                        (tool_rgba[0], tool_rgba[1], tool_rgba[2])
                        if tool_rgba is not None
                        else ((0.38, 0.82, 0.96) if is_worldspawn else (0.16, 0.19, 0.24))
                    )
                )
                face_edges = np.empty((k * 2, 6), dtype=np.float32)
                for ei in range(k):
                    a = verts[ei]
                    b = verts[(ei + 1) % k]
                    face_edges[ei * 2, 0:3] = a
                    face_edges[ei * 2 + 1, 0:3] = b
                    face_edges[ei * 2, 3:6] = edge_rgb
                    face_edges[ei * 2 + 1, 3:6] = edge_rgb
                if is_sel:
                    sel_edge_chunks.append(face_edges)
                else:
                    edge_chunks.append(face_edges)

            # Triangulate convex polygon fan (k - 2 triangles)
            n_tri = k - 2
            if tool_rgba is not None:
                arr10 = np.empty((n_tri * 3, 10), dtype=np.float32)
                for ti in range(n_tri):
                    arr10[ti * 3 + 0, 0:3] = verts[0]
                    arr10[ti * 3 + 1, 0:3] = verts[ti + 1]
                    arr10[ti * 3 + 2, 0:3] = verts[ti + 2]
                arr10[:, 3:6] = (nx, ny, nz)
                arr10[:, 6:10] = tool_rgba
                tool_chunks.append(arr10)
            else:
                arr9 = np.empty((n_tri * 3, 9), dtype=np.float32)
                uvs = rec.uvs
                for ti in range(n_tri):
                    arr9[ti * 3 + 0, 0:3] = verts[0]
                    arr9[ti * 3 + 1, 0:3] = verts[ti + 1]
                    arr9[ti * 3 + 2, 0:3] = verts[ti + 2]
                    arr9[ti * 3 + 0, 6:8] = uvs[0]
                    arr9[ti * 3 + 1, 6:8] = uvs[ti + 1]
                    arr9[ti * 3 + 2, 6:8] = uvs[ti + 2]
                arr9[:, 3:6] = (nx, ny, nz)
                arr9[:, 8] = 0.0
                world_chunks.setdefault(mat, []).append(arr9)

    world_out: dict[str, tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]] = {}
    for mat, chunks in sorted(world_chunks.items()):
        stacked = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
        pos = stacked[:, 0:3]
        bmin = (float(pos[:, 0].min()), float(pos[:, 1].min()), float(pos[:, 2].min()))
        bmax = (float(pos[:, 0].max()), float(pos[:, 1].max()), float(pos[:, 2].max()))
        world_out[mat] = (stacked, bmin, bmax)

    tool_arr = (
        np.ascontiguousarray(np.vstack(tool_chunks), dtype=np.float32)
        if tool_chunks
        else np.zeros((0, 10), dtype=np.float32)
    )
    edge_arr = (
        np.ascontiguousarray(np.vstack(edge_chunks), dtype=np.float32)
        if edge_chunks
        else np.zeros((0, 6), dtype=np.float32)
    )
    sel_arr = (
        np.ascontiguousarray(np.vstack(sel_edge_chunks), dtype=np.float32)
        if sel_edge_chunks
        else np.zeros((0, 6), dtype=np.float32)
    )
    return world_out, tool_arr, edge_arr, sel_arr


class ConvexBrushRenderer3D:
    """Dynamic GL 3.3 Core batch manager for ``ConvexBrush`` objects, workplane grid & live preview."""

    def __init__(self) -> None:
        self._world_batches: list[GLVmfMaterialBatch] = []
        self._tool_vbo: QOpenGLBuffer | None = None
        self._tool_vert_count: int = 0
        self._edge_vbo: QOpenGLBuffer | None = None
        self._edge_vert_count: int = 0
        self._sel_vbo: QOpenGLBuffer | None = None
        self._sel_vert_count: int = 0
        self._grid_vbo: QOpenGLBuffer | None = None
        self._preview_vbo: QOpenGLBuffer | None = None
        self._aux_vbo: QOpenGLBuffer | None = None
        self._cache_key: tuple[Any, ...] | None = None
        self._staged_textures: dict[str, tuple[np.ndarray, int, int]] = {}
        self._owned_gl_textures: dict[str, tuple[Any, tuple[float, float]]] = {}

    def stage_material_rgba(self, material: str, rgba_u8: np.ndarray) -> None:
        """Stage a decoded RGBA texture from an async worker for lazy GPU upload on next paint."""
        norm = normalize_brush_material(material)
        arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            self._staged_textures[norm] = (arr, int(arr.shape[1]), int(arr.shape[0]))
            self._cache_key = None

    def invalidate(self) -> None:
        self._cache_key = None

    def destroy_gl(self) -> None:
        """Release all owned dynamic GL buffers and textures safely during GL context teardown."""
        for batch in self._world_batches:
            if batch.vao is not None:
                batch.vao.destroy()
            if batch.vbo is not None:
                batch.vbo.destroy()
        self._world_batches.clear()
        for attr in ("_tool_vbo", "_edge_vbo", "_sel_vbo", "_grid_vbo", "_preview_vbo", "_aux_vbo"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                vbo.destroy()
                setattr(self, attr, None)
        for tex, _inv in self._owned_gl_textures.values():
            if tex is not None:
                tex.destroy()
        self._owned_gl_textures.clear()
        self._tool_vert_count = 0
        self._edge_vert_count = 0
        self._sel_vert_count = 0
        self._cache_key = None

    def _upload_staged_textures(self) -> None:
        if not self._staged_textures:
            return
        for norm, (rgba, w, h) in list(self._staged_textures.items()):
            old = self._owned_gl_textures.get(norm)
            old_tex = old[0] if old is not None else None
            tex = upload_2d_texture(old_tex, rgba, has_alpha=True, repeat=True, mipmaps=True, max_anisotropy=4.0)
            self._owned_gl_textures[norm] = (tex, (1.0 / max(1, w), 1.0 / max(1, h)))
        self._staged_textures.clear()

    def _sync_brushes_gpu(
        self,
        canvas: Any,
        brushes: Sequence[ConvexBrush],
        *,
        hide_clip_volumes: bool,
        hide_all_tool_volumes: bool = False,
        hide_unselected_edges: bool = False,
        hidden_brush_ids: frozenset[str],
        selected_brush_ids: frozenset[str],
    ) -> None:
        self._upload_staged_textures()
        key = (
            tuple(id(b) for b in brushes),
            bool(hide_clip_volumes),
            bool(hide_all_tool_volumes),
            bool(hide_unselected_edges),
            hidden_brush_ids,
            selected_brush_ids,
            len(getattr(canvas, "_vmf_gl_batches", ())),
            len(self._owned_gl_textures),
        )
        if key == self._cache_key:
            return
        self._cache_key = key

        for batch in self._world_batches:
            if batch.vao is not None:
                batch.vao.destroy()
            if batch.vbo is not None:
                batch.vbo.destroy()
        self._world_batches.clear()

        if not brushes:
            self._tool_vert_count = 0
            self._edge_vert_count = 0
            self._sel_vert_count = 0
            return

        world_map, tool_arr, edge_arr, sel_arr = build_convex_brush_cpu_batches(
            brushes,
            hide_clip_volumes=hide_clip_volumes,
            hide_all_tool_volumes=hide_all_tool_volumes,
            hide_unselected_edges=hide_unselected_edges,
            hidden_brush_ids=hidden_brush_ids,
            selected_brush_ids=selected_brush_ids,
        )

        for mat, (verts9, bmin, bmax) in world_map.items():
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                continue
            vbo.bind()
            upload_buffer_zero_copy(vbo, verts9, reallocate=True)
            vbo.release()

            is_tr, is_add, is_un, a_sc, synth_rgba = _classify_and_synth_cloud_brush_mat(mat)
            owned = self._owned_gl_textures.get(mat)
            if owned is not None:
                tex0, inv0 = owned
            elif synth_rgba is not None:
                tex0 = upload_2d_texture(None, synth_rgba, has_alpha=True, repeat=False, mipmaps=True)
                inv0 = (1.0 / max(1, int(synth_rgba.shape[1])), 1.0 / max(1, int(synth_rgba.shape[0])))
                self._owned_gl_textures[mat] = (tex0, inv0)
            else:
                tex0, inv0 = _lookup_existing_gpu_texture(canvas, mat)

            self._world_batches.append(
                GLVmfMaterialBatch(
                    vbo=vbo,
                    vertex_count=int(verts9.shape[0]),
                    tex0=tex0,
                    tex1=None,
                    tex0_inv_size=inv0,
                    tex1_inv_size=(1.0, 1.0),
                    scale0=1.0,
                    scale1=1.0,
                    seamless_scale=0.0,
                    tint_rgb=(1.0, 1.0, 1.0) if is_tr else _WORLD_MAT_FALLBACK_RGB,
                    bounds_min=bmin,
                    bounds_max=bmax,
                    material_name=mat,
                    translucent=is_tr,
                    additive=is_add,
                    unlit=is_un,
                    alpha_scale=a_sc,
                )
            )

        self._tool_vbo, self._tool_vert_count = self._upload_dynamic_vbo(self._tool_vbo, tool_arr)
        self._edge_vbo, self._edge_vert_count = self._upload_dynamic_vbo(self._edge_vbo, edge_arr)
        self._sel_vbo, self._sel_vert_count = self._upload_dynamic_vbo(self._sel_vbo, sel_arr)

    @staticmethod
    def _upload_dynamic_vbo(
        vbo: QOpenGLBuffer | None,
        arr: np.ndarray,
    ) -> tuple[QOpenGLBuffer | None, int]:
        count = int(arr.shape[0])
        if count <= 0:
            return vbo, 0
        if vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            if not vbo.create():
                return None, 0
        vbo.bind()
        upload_buffer_zero_copy(vbo, arr, reallocate=True)
        vbo.release()
        return vbo, count

    def draw(
        self,
        canvas: Any,
        gl: Any,
        *,
        brushes: Sequence[ConvexBrush],
        blockout: BrushBlockoutSession | None,
        show_workplane: bool,
        hidden_brush_ids: frozenset[str],
        selected_brush_ids: frozenset[str],
        q_mvp: Any,
        sun_vec: QVector3D,
        eye_vec: QVector3D,
        fog_vec: QVector3D,
        fog2_vec: QVector3D,
        fog_dir_vec: QVector3D,
        fog_max_d: float,
        dyn_fog_start: float,
        dyn_fog_end: float,
        frustum_planes: tuple = (),
    ) -> None:
        """Render dynamic convex brushes (textured + translucent tools) and active workplane/preview."""
        in_game_clean = bool(getattr(canvas, "in_game_mode", False) or getattr(canvas, "_playtest_active", False))
        hide_clips = in_game_clean or (bool(blockout.hide_clip_volumes) if blockout is not None else False)
        self._sync_brushes_gpu(
            canvas,
            brushes,
            hide_clip_volumes=hide_clips,
            hide_all_tool_volumes=in_game_clean,
            hide_unselected_edges=in_game_clean,
            hidden_brush_ids=hidden_brush_ids,
            selected_brush_ids=selected_brush_ids,
        )

        # 1) Opaque textured world-material faces via shared VMF_MAT_VERT/FRAG shader
        vprog = getattr(canvas, "_vmf_mat_prog", None)
        if vprog is not None and self._world_batches:
            pcache = getattr(canvas, "_prog_cache", None)
            locs = pcache.for_program(vprog) if pcache is not None else GLProgramCache().for_program(vprog)
            vprog.bind()
            locs.set_mat4("uMVP", q_mvp)
            locs.set_float(gl, "uZScale", float(canvas.z_scale))
            locs.set_vec3_obj(gl, "uSunDir", sun_vec)
            locs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
            locs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
            locs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
            locs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
            locs.set_vec3_obj(gl, "uEyePos", eye_vec)
            locs.set_vec3_obj(gl, "uFogColor", fog_vec)
            locs.set_vec3_obj(gl, "uFogColor2", fog2_vec)
            locs.set_vec3_obj(gl, "uFogDir", fog_dir_vec)
            locs.set_float(gl, "uFogMaxDensity", fog_max_d)
            locs.set_int(gl, "uUseDirFog", 1)
            locs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
            locs.set_float(gl, "uFogStart", float(dyn_fog_start))
            locs.set_float(gl, "uFogEnd", float(dyn_fog_end))
            locs.set_int(gl, "uShowWireframe", 1 if canvas.show_wireframe else 0)
            locs.set_int(gl, "uFastTriplanar", 0)
            locs.set_int(gl, "uShadowFastPcf", 0)
            locs.set_int(gl, "uShadowsEnabled", 0)
            from .viewport_3d_vmf_mesh import upload_cutaway_uniforms_3d

            upload_cutaway_uniforms_3d(gl, vprog, canvas, locs=locs)
            if hasattr(canvas, "_accent_lights"):
                canvas._accent_lights.upload_uniforms(
                    gl,
                    vprog,
                    z_scale=float(canvas.z_scale),
                    focus_xyz=(float(eye_vec.x()), float(eye_vec.y()), float(eye_vec.z())),
                    frustum_planes=frustum_planes,
                )
            loc_t0 = locs.uniform("uTex0")
            loc_h0 = locs.uniform("uHasTex0")
            loc_h1 = locs.uniform("uHasTex1")
            loc_inv0 = locs.uniform("uTex0InvSize")
            loc_s0 = locs.uniform("uScale0")
            loc_seam = locs.uniform("uSeamlessScale")
            loc_tint = locs.uniform("uTintRgb")
            loc_tr = locs.uniform("uTranslucent")
            loc_ad = locs.uniform("uAdditive")
            loc_un = locs.uniform("uUnlit")
            loc_as = locs.uniform("uAlphaScale")
            if loc_tr >= 0: gl.glUniform1i(loc_tr, 0)
            if loc_ad >= 0: gl.glUniform1i(loc_ad, 0)
            if loc_un >= 0: gl.glUniform1i(loc_un, 0)
            if loc_as >= 0: gl.glUniform1f(loc_as, 1.0)
            op_batches = [b for b in self._world_batches if b.vertex_count > 0 and not (b.translucent or b.additive)]
            tr_batches = [b for b in self._world_batches if b.vertex_count > 0 and (b.translucent or b.additive)]
            for batch in op_batches:
                if batch.tex0 is not None:
                    batch.tex0.bind(0)
                    gl.glUniform1i(loc_t0, 0)
                    gl.glUniform1i(loc_h0, 1)
                else:
                    gl.glUniform1i(loc_h0, 0)
                gl.glUniform1i(loc_h1, 0)
                gl.glUniform2f(loc_inv0, float(batch.tex0_inv_size[0]), float(batch.tex0_inv_size[1]))
                gl.glUniform1f(loc_s0, float(batch.scale0))
                gl.glUniform1f(loc_seam, 0.0)
                gl.glUniform3f(loc_tint, *batch.tint_rgb)
                bvao = bind_vmf_batch_vao(batch, locs, shadow_only=False)
                if bvao is not None:
                    gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                    bvao.release()
            if tr_batches:
                gl.glEnable(GL_BLEND)
                gl.glDepthMask(False)
                for batch in tr_batches:
                    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE if batch.additive else GL_ONE_MINUS_SRC_ALPHA)
                    if loc_tr >= 0: gl.glUniform1i(loc_tr, 1)
                    if loc_ad >= 0: gl.glUniform1i(loc_ad, 1 if batch.additive else 0)
                    if loc_un >= 0: gl.glUniform1i(loc_un, 1 if batch.unlit else 0)
                    if loc_as >= 0: gl.glUniform1f(loc_as, float(batch.alpha_scale))
                    if batch.tex0 is not None:
                        batch.tex0.bind(0)
                        gl.glUniform1i(loc_t0, 0)
                        gl.glUniform1i(loc_h0, 1)
                    else:
                        gl.glUniform1i(loc_h0, 0)
                    gl.glUniform1i(loc_h1, 0)
                    gl.glUniform2f(loc_inv0, float(batch.tex0_inv_size[0]), float(batch.tex0_inv_size[1]))
                    gl.glUniform1f(loc_s0, float(batch.scale0))
                    gl.glUniform1f(loc_seam, 0.0)
                    gl.glUniform3f(loc_tint, *batch.tint_rgb)
                    bvao = bind_vmf_batch_vao(batch, locs, shadow_only=False)
                    if bvao is not None:
                        gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                        bvao.release()
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                gl.glDepthMask(True)
                gl.glDisable(GL_BLEND)
                if loc_tr >= 0: gl.glUniform1i(loc_tr, 0)
                if loc_ad >= 0: gl.glUniform1i(loc_ad, 0)
                if loc_un >= 0: gl.glUniform1i(loc_un, 0)
                if loc_as >= 0: gl.glUniform1f(loc_as, 1.0)
            vprog.release()

        # 2) Translucent color-coded tool faces + edge wireframes + workplane grid + live preview
        cprog = getattr(canvas, "_color_prog", None)
        if cprog is None:
            return
        from .viewport_3d_vmf_mesh import bind_mvp_z_and_cutaway_3d

        vao = getattr(canvas, "_vao", None)
        if vao is not None:
            vao.bind()
        cprog.bind()
        try:
            bind_mvp_z_and_cutaway_3d(gl, cprog, q_mvp, canvas)
            pcache = getattr(canvas, "_prog_cache", None)
            clocs = pcache.for_program(cprog) if pcache is not None else None
            if clocs is not None:
                clocs.set_vec3_obj(gl, "uSunDir", sun_vec)
                clocs.set_vec3_obj(gl, "uEyePos", eye_vec)
                clocs.set_vec3_obj(gl, "uFogColor", fog_vec)
                clocs.set_int(gl, "uUseFog", 0)
                clocs.set_int(gl, "uShadowsEnabled", 0)
                clocs.set_int(gl, "uReceiveShadows", 0)
            else:
                gl.glUniform3f(cprog.uniformLocation("uSunDir"), float(sun_vec.x()), float(sun_vec.y()), float(sun_vec.z()))
                gl.glUniform1i(cprog.uniformLocation("uUseFog"), 0)
                gl.glUniform1i(cprog.uniformLocation("uShadowsEnabled"), 0)
                gl.glUniform1i(cprog.uniformLocation("uReceiveShadows"), 0)
            if hasattr(canvas, "_accent_lights"):
                canvas._accent_lights.clear_uniforms(gl, cprog)
            loc_alpha = clocs.uniform("uLayerAlpha") if clocs is not None else cprog.uniformLocation("uLayerAlpha")
            a_pos = cprog.attributeLocation("aPos")
            a_nrm = cprog.attributeLocation("aNormal")
            a_col = cprog.attributeLocation("aColor")

            # 2a) Tool-texture faces (semi-transparent, depth-tested, depth-write off)
            if self._tool_vbo is not None and self._tool_vert_count > 0:
                gl.glEnable(GL_BLEND)
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                gl.glDepthMask(False)
                gl.glUniform1f(loc_alpha, 0.52)
                self._tool_vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.enableAttributeArray(a_nrm)
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 40)
                cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 40)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 40)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._tool_vert_count)
                self._tool_vbo.release()
                gl.glDepthMask(True)

            # 2b) Edge outlines (unselected + bright gold selected)
            for vbo, count, alpha in (
                (self._edge_vbo, self._edge_vert_count, 0.72),
                (self._sel_vbo, self._sel_vert_count, 0.98),
            ):
                if vbo is None or count <= 0:
                    continue
                gl.glEnable(GL_BLEND)
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                gl.glUniform1f(loc_alpha, alpha)
                vbo.bind()
                cprog.enableAttributeArray(a_pos)
                cprog.disableAttributeArray(a_nrm)
                cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
                cprog.enableAttributeArray(a_col)
                cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
                cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
                gl.glDrawArrays(GL_LINES, 0, count)
                vbo.release()

            # 2c) Local 3D Smart Workplane grid + live 2-click preview brush
            if show_workplane and blockout is not None:
                plane = blockout.active_plane or blockout.hover_plane
                self._draw_workplane_grid(gl, cprog, a_pos, a_nrm, a_col, plane, blockout.grid_hu, loc_alpha)
                preview_brush = blockout.build_preview_brush("live_preview")
                if preview_brush is not None:
                    self._draw_preview_brush(gl, cprog, a_pos, a_nrm, a_col, preview_brush, loc_alpha)

            # 2d) Selected BrushEntity 3D pivot markers + hovered base-VMF solid thaw highlight (Etappe 3C.3)
            self._draw_pivot_and_base_solid_overlays(
                canvas, gl, cprog, a_pos, a_nrm, a_col,
                brushes=brushes, selected_brush_ids=selected_brush_ids, loc_alpha=loc_alpha,
            )

            cprog.disableAttributeArray(a_pos)
            cprog.disableAttributeArray(a_nrm)
            cprog.disableAttributeArray(a_col)
        finally:
            cprog.release()
            if vao is not None:
                vao.release()

    def _draw_workplane_grid(
        self,
        gl: Any,
        cprog: Any,
        a_pos: int,
        a_nrm: int,
        a_col: int,
        plane: SmartWorkplane3D,
        grid_hu: int,
        loc_alpha: int,
    ) -> None:
        minor, major = build_workplane_grid_vertices(plane, grid_hu=grid_hu, half_cells=8)
        chunks: list[np.ndarray] = []
        if minor.shape[0] > 0:
            arr = np.empty((minor.shape[0], 6), dtype=np.float32)
            arr[:, 0:3] = minor
            arr[:, 3:6] = (0.34, 0.72, 0.96)
            chunks.append(arr)
        if major.shape[0] > 0:
            arr = np.empty((major.shape[0], 6), dtype=np.float32)
            arr[:, 0:3] = major
            arr[:, 3:6] = (0.62, 0.92, 1.0)
            chunks.append(arr)
        if not chunks:
            return
        packed = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
        self._grid_vbo, cnt = self._upload_dynamic_vbo(self._grid_vbo, packed)
        if self._grid_vbo is None or cnt <= 0:
            return
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glUniform1f(loc_alpha, 0.45)
        self._grid_vbo.bind()
        cprog.enableAttributeArray(a_pos)
        cprog.disableAttributeArray(a_nrm)
        cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
        cprog.enableAttributeArray(a_col)
        cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
        cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
        gl.glDrawArrays(GL_LINES, 0, cnt)
        self._grid_vbo.release()

    def _draw_preview_brush(
        self,
        gl: Any,
        cprog: Any,
        a_pos: int,
        a_nrm: int,
        a_col: int,
        brush: ConvexBrush,
        loc_alpha: int,
    ) -> None:
        geom = brush.geometry()
        n_t = int(geom.indices.shape[0])
        if n_t <= 0:
            return
        v = geom.vertices
        n = geom.normals
        idx = geom.indices
        arr = np.empty((n_t * 3, 9), dtype=np.float32)
        arr[0::3, 0:3] = v[idx[:, 0]]
        arr[1::3, 0:3] = v[idx[:, 1]]
        arr[2::3, 0:3] = v[idx[:, 2]]
        arr[0::3, 3:6] = n[idx[:, 0]]
        arr[1::3, 3:6] = n[idx[:, 1]]
        arr[2::3, 3:6] = n[idx[:, 2]]
        rgba = tool_material_rgba(brush.faces[0].material)
        rgb = rgba[:3] if rgba is not None else (0.30, 0.88, 0.72)
        arr[:, 6:9] = rgb
        self._preview_vbo, cnt = self._upload_dynamic_vbo(self._preview_vbo, arr)
        if self._preview_vbo is None or cnt <= 0:
            return
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(False)
        gl.glUniform1f(loc_alpha, 0.56)
        self._preview_vbo.bind()
        cprog.enableAttributeArray(a_pos)
        cprog.enableAttributeArray(a_nrm)
        cprog.enableAttributeArray(a_col)
        cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 36)
        cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, 36)
        cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, 36)
        gl.glDrawArrays(GL_TRIANGLES, 0, cnt)
        self._preview_vbo.release()
        gl.glDepthMask(True)

    def _draw_pivot_and_base_solid_overlays(
        self,
        canvas: Any,
        gl: Any,
        cprog: Any,
        a_pos: int,
        a_nrm: int,
        a_col: int,
        *,
        brushes: Sequence[ConvexBrush],
        selected_brush_ids: frozenset[str],
        loc_alpha: int,
    ) -> None:
        """Render 3D pivot/origin crosshairs for selected BrushEntities & hovered base-VMF solid AABB."""
        line_chunks: list[np.ndarray] = []

        # 1) Selected BrushEntity pivot markers (origin_hu)
        if selected_brush_ids:
            be = getattr(canvas, "_scene_backend", None)
            if be is not None and not be.capabilities.supports_procedural_generation:
                ents = getattr(be.overlay, "brush_entities", ())
            else:
                parent = canvas.parentWidget() if hasattr(canvas, "parentWidget") else None
                st = parent.controller.draft_state if (parent is not None and hasattr(parent, "controller")) else getattr(canvas, "_scene_state", None)
                ents = getattr(st, "brush_entities", ()) if st is not None else ()
            if ents:
                sel_eids = {b.brush_entity_id for b in brushes if b.brush_id in selected_brush_ids and b.brush_entity_id}
                arm = 20.0
                for rec in ents:
                    if rec.brush_entity_id not in sel_eids or rec.origin_hu is None:
                        continue
                    ox, oy, oz = rec.origin_hu
                    pts = np.asarray(
                        [
                            [ox - arm, oy, oz, 1.0, 0.35, 0.25], [ox + arm, oy, oz, 1.0, 0.35, 0.25],
                            [ox, oy - arm, oz, 0.32, 0.96, 0.45], [ox, oy + arm, oz, 0.32, 0.96, 0.45],
                            [ox, oy, oz - arm, 0.35, 0.72, 1.0], [ox, oy, oz + arm, 0.35, 0.72, 1.0],
                            [ox - arm * 0.5, oy, oz, 1.0, 0.78, 0.16], [ox, oy + arm * 0.5, oz, 1.0, 0.78, 0.16],
                            [ox, oy + arm * 0.5, oz, 1.0, 0.78, 0.16], [ox + arm * 0.5, oy, oz, 1.0, 0.78, 0.16],
                            [ox + arm * 0.5, oy, oz, 1.0, 0.78, 0.16], [ox, oy - arm * 0.5, oz, 1.0, 0.78, 0.16],
                            [ox, oy - arm * 0.5, oz, 1.0, 0.78, 0.16], [ox - arm * 0.5, oy, oz, 1.0, 0.78, 0.16],
                        ],
                        dtype=np.float32,
                    )
                    line_chunks.append(pts)

        # 2) Hovered base-VMF solid wireframe highlight (amber/red if sealer-protected, cyan if safe)
        hov_sid = getattr(canvas, "_hovered_base_solid_id", None)
        be = getattr(canvas, "_scene_backend", None)
        if hov_sid is not None and be is not None and hasattr(be, "base_solid_by_id"):
            snap = be.base_solid_by_id(int(hov_sid))
            if snap is not None and snap.solid_id not in be.overlay.replaced_world_solid_ids:
                sealer = getattr(canvas, "_hovered_base_solid_sealer", None)
                rgb = (1.0, 0.40, 0.16) if sealer else (0.24, 0.90, 1.0)
                x0, y0, z0 = snap.bounds_min
                x1, y1, z1 = snap.bounds_max
                c = [
                    (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                    (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                ]
                edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
                box_arr = np.empty((len(edges) * 2, 6), dtype=np.float32)
                for ei, (ia, ib) in enumerate(edges):
                    box_arr[ei * 2, 0:3] = c[ia]
                    box_arr[ei * 2 + 1, 0:3] = c[ib]
                    box_arr[ei * 2, 3:6] = rgb
                    box_arr[ei * 2 + 1, 3:6] = rgb
                line_chunks.append(box_arr)

        if not line_chunks:
            return
        packed = np.ascontiguousarray(np.vstack(line_chunks), dtype=np.float32)
        self._aux_vbo, cnt = self._upload_dynamic_vbo(self._aux_vbo, packed)
        if self._aux_vbo is None or cnt <= 0:
            return
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glUniform1f(loc_alpha, 0.95)
        self._aux_vbo.bind()
        cprog.enableAttributeArray(a_pos)
        cprog.disableAttributeArray(a_nrm)
        cprog.setAttributeValue(a_nrm, QVector3D(0.0, 0.0, 1.0))
        cprog.enableAttributeArray(a_col)
        cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 24)
        cprog.setAttributeBuffer(a_col, GL_FLOAT, 12, 3, 24)
        gl.glDrawArrays(GL_LINES, 0, cnt)
        self._aux_vbo.release()


__all__ = [
    "ConvexBrushRenderer3D",
    "build_convex_brush_cpu_batches",
]

