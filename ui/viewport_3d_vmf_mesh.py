"""3D viewport GL buffer/texture upload, VMF material batch draw, and colored mesh builders.

Behavior-neutral structural extraction from ``ui/viewport_3d.py`` so ``TerrainViewport3D``
maintains generous falling-ratchet headroom with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer

from core.scene import SceneBackend, TriangleMeshData, filter_material_batch_vertices_by_side_ids

from .gl_buffer_streaming import upload_2d_texture_subrects, upload_buffer_zero_copy
from .gl_program_cache import GLProgramCache, aabb_intersects_frustum, bind_vmf_batch_vao
from .gl_scene_3d import (
    GL_BLEND,
    GL_FLOAT,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    GLVmfMaterialBatch,
    upload_2d_texture,
    upload_skybox_cubemap,
)
from .mesh_3d import ColoredMesh
from .sculpt_controller_3d import append_aabb_box
from .map_zone_visuals import append_vmf_zone_volume_mesh


def triangle_mesh_to_colored_3d(tmesh: TriangleMeshData | None) -> ColoredMesh:
    """Convert a pure-core ``TriangleMeshData`` into an interleaved colored-triangle mesh."""
    if tmesh is None or tmesh.triangle_count == 0:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    verts = tmesh.vertices
    idx = tmesh.indices
    v0 = verts[idx[:, 0]]
    v1 = verts[idx[:, 1]]
    v2 = verts[idx[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(
        nlen > 1e-6,
        nrm / np.maximum(nlen, 1e-6),
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
    )
    if tmesh.face_colors is not None and tmesh.face_colors.shape == (tmesh.triangle_count, 3):
        cols = tmesh.face_colors
    else:
        cols = np.full((tmesh.triangle_count, 3), 0.52, dtype=np.float32)
    m = tmesh.triangle_count
    out = np.empty((m * 3, 9), dtype=np.float32)
    out[0::3, 0:3] = v0
    out[1::3, 0:3] = v1
    out[2::3, 0:3] = v2
    out[0::3, 3:6] = nrm
    out[1::3, 3:6] = nrm
    out[2::3, 3:6] = nrm
    out[0::3, 6:9] = cols
    out[1::3, 6:9] = cols
    out[2::3, 6:9] = cols
    return ColoredMesh(out, int(out.shape[0]))


def scene_objects_to_colored_3d(objects) -> ColoredMesh:
    """Build fallback/marker colored AABB boxes for VMF ``SceneObject`` instances."""
    chunks: list[np.ndarray] = []
    for obj in objects:
        if obj.kind not in ("prop", "commander", "resource", "cap_point", "building"):
            continue
        ox, oy, oz = obj.origin
        if obj.bounds_min is not None and obj.bounds_max is not None:
            bmin = (ox + obj.bounds_min[0], oy + obj.bounds_min[1], oz + obj.bounds_min[2])
            bmax = (ox + obj.bounds_max[0], oy + obj.bounds_max[1], oz + obj.bounds_max[2])
        else:
            bmin = (ox - 24.0, oy - 24.0, oz)
            bmax = (ox + 24.0, oy + 24.0, oz + 48.0)
        if obj.kind == "commander":
            rgb = (0.24, 0.58, 1.0) if obj.faction == "BE" else (1.0, 0.35, 0.35)
        elif obj.kind == "resource":
            rgb = (0.96, 0.78, 0.25)
        elif obj.kind == "cap_point":
            rgb = (0.28, 0.85, 0.72)
        elif obj.bounds_is_fallback:
            rgb = (1.0, 0.62, 0.18)  # Visible amber marker for missing .mdl fallback box
        else:
            rgb = (0.34, 0.64, 0.40)
        append_aabb_box(chunks, bmin, bmax, rgb)
    if not chunks:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    stacked = np.vstack(chunks)
    return ColoredMesh(stacked, int(stacked.shape[0]))


def scene_props_to_colored_3d(backend: SceneBackend) -> ColoredMesh:
    """Build fallback boxes for visible active VMF scene objects (honoring visgroups/quick-hide)."""
    hidden_vg = (
        backend.visgroup_hidden_object_ids()
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )
    objs = (
        tuple(o for o in backend.objects.active_objects() if o.object_id not in hidden_vg)
        if hidden_vg
        else backend.objects.active_objects()
    )
    return scene_objects_to_colored_3d(objs)


def scene_volumes_to_colored_3d(backend: SceneBackend, enabled: frozenset[str]) -> ColoredMesh:
    """Build colored AABB/polygon meshes for enabled VMF inspection layers and Mapire block volumes."""
    palette = {
        "playerclip": (0.92, 0.36, 0.65),
        "clip": (0.86, 0.29, 0.43),
        "blockbullets": (1.0, 0.58, 0.20),
        "trigger": (0.94, 0.82, 0.24),
        "comm_restrict": (1.0, 0.27, 0.27),
        "eng_restrict": (1.0, 0.47, 0.27),
        "areaportal": (0.29, 0.88, 0.92),
        "occluder": (0.68, 0.43, 0.94),
        "hint": (0.47, 0.92, 0.47),
        "func_instance": (1.0, 0.88, 0.35),
        "water": (0.20, 0.59, 0.90),
    }
    chunks: list[np.ndarray] = []
    if enabled:
        vols = (
            backend.visible_inspection_volumes()
            if hasattr(backend, "visible_inspection_volumes")
            else backend.inspection_volumes()
        )
        for vol in vols:
            if vol.category not in enabled or vol.volume_id.startswith("block_"):
                continue
            append_aabb_box(chunks, vol.bounds_min, vol.bounds_max, palette.get(vol.category, (0.8, 0.8, 0.8)))
    overlay = getattr(backend, "overlay", None)
    if overlay is not None:
        from core.scene import VmfSelectionRef

        qh = getattr(backend, "quick_hide_state", None)
        for bvol in overlay.block_volumes():
            if qh is not None and qh.is_ref_hidden(VmfSelectionRef("block_volume", bvol.volume_id)):
                continue
            append_vmf_zone_volume_mesh(chunks, bvol, append_aabb_box)
    if not chunks:
        return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
    stacked = np.vstack(chunks)
    return ColoredMesh(stacked, int(stacked.shape[0]))


def _vertices_aabb(verts: np.ndarray | None) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if verts is None:
        return None, None
    arr = np.asarray(verts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return None, None
    xyz = arr[:, 0:3]
    mn = xyz.min(axis=0)
    mx = xyz.max(axis=0)
    return (float(mn[0]), float(mn[1]), float(mn[2])), (float(mx[0]), float(mx[1]), float(mx[2]))


def destroy_gl_batches_3d(batches: list[GLVmfMaterialBatch]) -> None:
    """Release VBOs, VAOs, and textures owned by a list of :class:`GLVmfMaterialBatch` items."""
    for batch in batches:
        if batch.vao is not None and batch.vao.isCreated():
            batch.vao.destroy()
        batch.vao = None
        if batch.shadow_vao is not None and batch.shadow_vao.isCreated():
            batch.shadow_vao.destroy()
        batch.shadow_vao = None
        batch.vbo.destroy()
        if batch.tex0 is not None:
            batch.tex0.destroy()
        if batch.tex1 is not None:
            batch.tex1.destroy()
    batches.clear()


def _apply_batch_visibility_filter_gl(
    batches: list[GLVmfMaterialBatch],
    backend: Any,
    *,
    dirty_side_ids: frozenset[int] | None = None,
) -> None:
    """Refresh textured VMF batch VBOs in O(M) for Quick-Hide / Visgroups without reloading VTFs."""
    if not batches or backend is None:
        return
    hidden_sides = backend.effective_hidden_side_ids() if hasattr(backend, "effective_hidden_side_ids") else frozenset()
    iso_sides = backend.effective_isolated_side_ids() if hasattr(backend, "effective_isolated_side_ids") else None
    for batch in batches:
        src_verts = batch.vertices_buf if batch.vertices_buf is not None else batch.base_vertices
        if src_verts is None or batch.source_side_ids is None:
            continue
        if dirty_side_ids is not None and batch.side_id_set and batch.side_id_set.isdisjoint(dirty_side_ids):
            continue
        filtered, vcount = filter_material_batch_vertices_by_side_ids(
            src_verts,
            batch.source_side_ids,
            hidden_side_ids=hidden_sides,
            isolated_side_ids=iso_sides,
        )
        batch.vbo.bind()
        if vcount > 0:
            upload_buffer_zero_copy(batch.vbo, filtered, reallocate=True)
            batch.bounds_min, batch.bounds_max = _vertices_aabb(filtered)
        else:
            batch.bounds_min, batch.bounds_max = None, None
        batch.vbo.release()
        batch.vertex_count = vcount


def flush_canvas_uploads_3d(canvas: Any) -> None:
    """Upload all pending meshes, textures, material batches, and live displacement VBOs onto *canvas*."""
    if canvas._pending_sky_dirty:
        canvas._pending_sky_dirty = False
        if canvas._pending_sky_cubemap is not None:
            canvas._sky_cube_tex = upload_skybox_cubemap(canvas._sky_cube_tex, canvas._pending_sky_cubemap)
        elif canvas._sky_cube_tex is not None:
            canvas._sky_cube_tex.destroy()
            canvas._sky_cube_tex = None
        canvas._pending_sky_cubemap = None

    if canvas._pending_gpu_dirty:
        canvas._pending_gpu_dirty = False
        assets = canvas._pending_gpu_assets
        canvas._pending_gpu_assets = None
        if assets is not None:
            canvas._gpu_main_tex0 = upload_2d_texture(
                canvas._gpu_main_tex0,
                assets.main_slot0.gpu_array,
                has_alpha=assets.main_slot0.has_blend_modulate,
                repeat=True,
                mipmaps=True,
            )
            canvas._gpu_main_tex1 = upload_2d_texture(
                canvas._gpu_main_tex1,
                assets.main_slot1.gpu_array,
                has_alpha=assets.main_slot1.has_blend_modulate,
                repeat=True,
                mipmaps=True,
            )
            canvas._gpu_main_scale0 = float(assets.main_slot0.uv_per_hu)
            canvas._gpu_main_scale1 = float(assets.main_slot1.uv_per_hu)
            canvas._gpu_main_seamless0 = 1 if assets.main_slot0.seamless else 0
            canvas._gpu_main_seamless1 = 1 if assets.main_slot1.seamless else 0

            if assets.path_slot0 is not None and assets.path_slot1 is not None:
                canvas._gpu_path_tex0 = upload_2d_texture(
                    canvas._gpu_path_tex0,
                    assets.path_slot0.gpu_array,
                    has_alpha=assets.path_slot0.has_blend_modulate,
                    repeat=True,
                    mipmaps=True,
                )
                canvas._gpu_path_tex1 = upload_2d_texture(
                    canvas._gpu_path_tex1,
                    assets.path_slot1.gpu_array,
                    has_alpha=assets.path_slot1.has_blend_modulate,
                    repeat=True,
                    mipmaps=True,
                )
                canvas._gpu_path_scale0 = float(assets.path_slot0.uv_per_hu)
                canvas._gpu_path_scale1 = float(assets.path_slot1.uv_per_hu)
                canvas._gpu_path_seamless0 = 1 if assets.path_slot0.seamless else 0
                canvas._gpu_path_seamless1 = 1 if assets.path_slot1.seamless else 0
                canvas._gpu_has_path = True
            else:
                canvas._gpu_has_path = False

            sky0 = assets.skybox_slot0 or assets.main_slot0
            sky1 = assets.skybox_slot1 or assets.main_slot1
            canvas._gpu_sky_tex0 = upload_2d_texture(
                canvas._gpu_sky_tex0, sky0.gpu_array, has_alpha=sky0.has_blend_modulate, repeat=True, mipmaps=True
            )
            canvas._gpu_sky_tex1 = upload_2d_texture(
                canvas._gpu_sky_tex1, sky1.gpu_array, has_alpha=sky1.has_blend_modulate, repeat=True, mipmaps=True
            )
            canvas._gpu_sky_scale0 = float(sky0.uv_per_hu)
            canvas._gpu_sky_scale1 = float(sky1.uv_per_hu)

            canvas._gpu_splat_tex = upload_2d_texture(
                canvas._gpu_splat_tex, assets.splat_rgba, has_alpha=True, repeat=False, mipmaps=False
            )
            canvas._gpu_light_tex = upload_2d_texture(
                canvas._gpu_light_tex, assets.light_rgba, has_alpha=True, repeat=False, mipmaps=False
            )
            canvas._gpu_track_tex = upload_2d_texture(
                canvas._gpu_track_tex, assets.track_rgba, has_alpha=True, repeat=False, mipmaps=True
            )
            canvas._gpu_sun_rgb = assets.sun_rgb
            canvas._gpu_sun_gain = float(assets.sun_gain)
            canvas._gpu_ambient_rgb = assets.ambient_rgb
            canvas._gpu_ambient_gain = float(assets.ambient_gain)
            canvas._gpu_water_level = assets.water_level_hu
            canvas._gpu_water_tropical = bool(assets.water_tropical)
            canvas._gpu_terrain_ready = True
        else:
            canvas._gpu_terrain_ready = False

    if canvas._pending_splat_preview_rgba is not None:
        splat_arr = canvas._pending_splat_preview_rgba
        dirty_rects = getattr(canvas, "_pending_splat_dirty_rects", None)
        canvas._pending_splat_preview_rgba = None
        canvas._pending_splat_dirty_rects = None
        if canvas._gpu_terrain_ready:
            used_subrect = (
                dirty_rects is not None
                and upload_2d_texture_subrects(canvas._gl_funcs, canvas._gpu_splat_tex, splat_arr, dirty_rects)
            )
            if not used_subrect:
                canvas._gpu_splat_tex = upload_2d_texture(
                    canvas._gpu_splat_tex, splat_arr, has_alpha=True, repeat=False, mipmaps=False
                )

    if canvas._pending_horizon_mesh is not None:
        hmesh = canvas._pending_horizon_mesh
        canvas._pending_horizon_mesh = None
        if canvas._horizon_vbo is None:
            hvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            hvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            hvbo.create()
            canvas._horizon_vbo = hvbo
        if hmesh.vertex_count > 0:
            canvas._horizon_vbo.bind()
            upload_buffer_zero_copy(canvas._horizon_vbo, hmesh.vertices, reallocate=True)
            canvas._horizon_vbo.release()
        canvas._horizon_vert_count = hmesh.vertex_count

    if canvas._pending_water_dirty:
        canvas._pending_water_dirty = False
        wmesh = canvas._pending_water_mesh
        canvas._pending_water_mesh = None
        if wmesh is not None and wmesh.vertex_count > 0:
            if canvas._water_vbo is None:
                wvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                wvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                wvbo.create()
                canvas._water_vbo = wvbo
            canvas._water_vbo.bind()
            upload_buffer_zero_copy(canvas._water_vbo, wmesh.vertices, reallocate=True)
            canvas._water_vbo.release()
            canvas._water_vert_count = wmesh.vertex_count
            canvas._water_tropical = bool(wmesh.tropical)
        else:
            canvas._water_vert_count = 0

    if canvas._pending_skybox_bounds_dirty:
        canvas._pending_skybox_bounds_dirty = False
        smesh = canvas._pending_skybox_bounds_mesh
        canvas._pending_skybox_bounds_mesh = None
        if smesh is not None and smesh.vertex_count > 0:
            if canvas._skybox_bounds_vbo is None:
                svbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                svbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                svbo.create()
                canvas._skybox_bounds_vbo = svbo
            canvas._skybox_bounds_vbo.bind()
            upload_buffer_zero_copy(canvas._skybox_bounds_vbo, smesh.vertices, reallocate=True)
            canvas._skybox_bounds_vbo.release()
            canvas._skybox_bounds_vert_count = smesh.vertex_count
        else:
            canvas._skybox_bounds_vert_count = 0

    if canvas._pending_terrain_mesh is not None:
        mesh = canvas._pending_terrain_mesh
        canvas._pending_terrain_mesh = None
        canvas._pending_terrain_row_patches = []
        if canvas._terrain_vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            vbo.create()
            canvas._terrain_vbo = vbo
        if canvas._terrain_ibo is None:
            ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ibo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            ibo.create()
            canvas._terrain_ibo = ibo
        mesh_shape = getattr(mesh, "grid_shape", (0, 0))
        prev_vbo_shape = getattr(canvas, "_terrain_grid_shape", None)
        prev_ibo_shape = getattr(canvas, "_terrain_ibo_shape", None)
        canvas._terrain_vbo.bind()
        if prev_vbo_shape == mesh_shape and mesh_shape != (0, 0):
            upload_buffer_zero_copy(canvas._terrain_vbo, mesh.vertices, offset_bytes=0, reallocate=False)
        else:
            upload_buffer_zero_copy(canvas._terrain_vbo, mesh.vertices, reallocate=True)
            canvas._terrain_grid_shape = mesh_shape
        canvas._terrain_vbo.release()
        if prev_ibo_shape != mesh_shape or mesh_shape == (0, 0) or canvas._terrain_index_count != mesh.index_count:
            canvas._terrain_ibo.bind()
            upload_buffer_zero_copy(canvas._terrain_ibo, mesh.indices, reallocate=True)
            canvas._terrain_ibo.release()
            canvas._terrain_ibo_shape = mesh_shape
        canvas._terrain_index_count = mesh.index_count
        if canvas._pending_terrain_mark_shadows_dirty:
            canvas._shadow_map.mark_dirty()
        canvas._pending_terrain_mark_shadows_dirty = True

    if getattr(canvas, "_pending_terrain_row_patches", None):
        patches = canvas._pending_terrain_row_patches
        canvas._pending_terrain_row_patches = []
        if canvas._terrain_vbo is not None:
            canvas._terrain_vbo.bind()
            for patch in patches:
                if getattr(canvas, "_terrain_grid_shape", None) == patch.grid_shape:
                    upload_buffer_zero_copy(
                        canvas._terrain_vbo,
                        patch.vertices,
                        offset_bytes=patch.byte_offset,
                        reallocate=False,
                    )
            canvas._terrain_vbo.release()
        if canvas._pending_terrain_mark_shadows_dirty:
            canvas._shadow_map.mark_dirty()
        canvas._pending_terrain_mark_shadows_dirty = True

    if canvas._pending_grass_dirty:
        canvas._pending_grass_dirty = False
        gmesh = canvas._pending_grass_mesh
        canvas._pending_grass_mesh = None
        if gmesh is not None and gmesh.vertex_count > 0:
            if canvas._grass_vbo is None:
                gvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                gvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                gvbo.create()
                canvas._grass_vbo = gvbo
            canvas._grass_vbo.bind()
            upload_buffer_zero_copy(canvas._grass_vbo, gmesh.vertices, reallocate=True)
            canvas._grass_vbo.release()
            canvas._grass_vert_count = gmesh.vertex_count
            canvas._grass_root_rgb = gmesh.root_rgb
            canvas._grass_tip_rgb = gmesh.tip_rgb
        else:
            canvas._grass_vert_count = 0

    if canvas._pending_base_rgb is not None:
        canvas._base_tex = canvas._upload_texture(canvas._base_tex, canvas._pending_base_rgb, has_alpha=False)
        canvas._pending_base_rgb = None

    if canvas._pending_overlay_dirty:
        canvas._pending_overlay_dirty = False
        if canvas._pending_overlay_rgba is not None:
            canvas._overlay_tex = canvas._upload_texture(
                canvas._overlay_tex, canvas._pending_overlay_rgba, has_alpha=True
            )
            canvas._has_overlay_tex = True
        else:
            canvas._has_overlay_tex = False
        canvas._pending_overlay_rgba = None

    if canvas._pending_colored:
        for name, mesh in canvas._pending_colored.items():
            old = canvas._layer_vbos.get(name)
            if old is not None:
                vbo = old[0]
            else:
                vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                vbo.create()
            if mesh.vertex_count > 0:
                vbo.bind()
                upload_buffer_zero_copy(vbo, mesh.vertices, reallocate=True)
                vbo.release()
            canvas._layer_vbos[name] = (vbo, mesh.vertex_count)
        canvas._pending_colored = {}

    if canvas._pending_structure_batches_dirty:
        canvas._pending_structure_batches_dirty = False
        canvas._shadow_map.mark_dirty()
        destroy_gl_batches_3d(canvas._structure_gl_batches)
        pending_s = canvas._pending_structure_batches or ()
        canvas._pending_structure_batches = None
        for batch in pending_s:
            if batch.vertex_count <= 0:
                continue
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not vbo.create():
                continue
            vbo.bind()
            upload_buffer_zero_copy(vbo, batch.vertices, reallocate=True)
            vbo.release()
            tex0 = (
                upload_2d_texture(None, batch.texture_rgba, has_alpha=True, repeat=True, mipmaps=True)
                if batch.texture_rgba is not None
                else None
            )
            bmin, bmax = _vertices_aabb(batch.vertices)
            canvas._structure_gl_batches.append(
                GLVmfMaterialBatch(
                    vbo=vbo,
                    vertex_count=batch.vertex_count,
                    tex0=tex0,
                    tex1=None,
                    tex0_inv_size=batch.tex_inv_size,
                    tex1_inv_size=(1.0, 1.0),
                    scale0=1.0,
                    scale1=1.0,
                    seamless_scale=0.0,
                    tint_rgb=batch.tint_rgb,
                    bounds_min=bmin,
                    bounds_max=bmax,
                    material_name=str(getattr(batch, "material_name", "") or getattr(batch, "material", "")),
                )
            )

    if canvas._pending_vmf_batches_dirty:
        canvas._pending_vmf_batches_dirty = False
        canvas._vmf_uploaded_vg_rev = -1
        canvas._shadow_map.mark_dirty()
        destroy_gl_batches_3d(canvas._vmf_gl_batches)
        pending = canvas._pending_vmf_batches or ()
        canvas._pending_vmf_batches = None
        for batch in pending:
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
            upload_buffer_zero_copy(vbo, batch.vertices, reallocate=True)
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
            bmin, bmax = _vertices_aabb(batch.vertices)
            canvas._vmf_gl_batches.append(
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
                    side_id_set=(
                        frozenset(int(x) for x in np.unique(src_sids).tolist())
                        if src_sids is not None and src_sids.size > 0
                        else frozenset()
                    ),
                    material_name=str(getattr(batch, "material_name", "") or getattr(batch, "material", "")),
                    bounds_min=bmin,
                    bounds_max=bmax,
                )
            )
        be_vis = canvas._scene_backend
        if be_vis is not None and canvas._vmf_gl_batches:
            vg_rev_now = int(getattr(be_vis, "visgroup_revision", 0))
            if getattr(be_vis, "quick_hide_active", False) or getattr(be_vis, "visgroup_filter_active", False) or getattr(be_vis, "has_active_solid_vis_filter", False):
                _apply_batch_visibility_filter_gl(canvas._vmf_gl_batches, be_vis)
            canvas._vmf_uploaded_vg_rev = vg_rev_now

    if canvas._pending_vmf_disp_refresh:
        be = canvas._scene_backend
        disp_eng = getattr(be, "displacement_engine", None) if be is not None else None
        if disp_eng is not None and canvas._vmf_gl_batches:
            canvas._pending_vmf_disp_refresh = False
            canvas._shadow_map.mark_dirty()
            verts_arr, norms_arr, alphas_arr = disp_eng.current_channels_readonly()
            dirty_sides = (
                disp_eng.consume_dirty_side_ids() if hasattr(disp_eng, "consume_dirty_side_ids") else None
            )
            vis_active = bool(getattr(be, "quick_hide_active", False) or getattr(be, "visgroup_filter_active", False) or getattr(be, "has_active_solid_vis_filter", False))
            for batch in canvas._vmf_gl_batches:
                fi = batch.source_vertex_indices
                buf = batch.vertices_buf
                if fi is None or buf is None or buf.shape[0] != fi.size:
                    continue
                if dirty_sides is not None and len(dirty_sides) > 0 and batch.side_id_set and batch.side_id_set.isdisjoint(dirty_sides):
                    continue
                buf[:, 0:3] = verts_arr[fi]
                buf[:, 3:6] = norms_arr[fi]
                buf[:, 8] = alphas_arr[fi]
                batch.bounds_min, batch.bounds_max = _vertices_aabb(buf)
                if not vis_active:
                    batch.vbo.bind()
                    upload_buffer_zero_copy(batch.vbo, buf, offset_bytes=0, reallocate=False)
                    batch.vbo.release()
            if vis_active:
                _apply_batch_visibility_filter_gl(canvas._vmf_gl_batches, be, dirty_side_ids=dirty_sides)
        elif (not getattr(canvas, "_vmf_has_textured_base", False)) or be is None or disp_eng is None:
            canvas._pending_vmf_disp_refresh = False

    be_cur = canvas._scene_backend
    if be_cur is not None and canvas._vmf_gl_batches:
        vg_rev_cur = int(getattr(be_cur, "visgroup_revision", 0))
        if getattr(canvas, "_vmf_uploaded_vg_rev", -1) != vg_rev_cur:
            canvas._vmf_uploaded_vg_rev = vg_rev_cur
            _apply_batch_visibility_filter_gl(canvas._vmf_gl_batches, be_cur)
            canvas._shadow_map.mark_dirty()


def upload_cutaway_uniforms_3d(gl: Any, prog: Any, canvas: Any, *, locs: Any = None) -> None:
    """Bind view-only ``uCutawayEnabled`` and ``uCutawayZ`` uniforms using cached locations."""
    cut_z = canvas.effective_cutaway_z() if hasattr(canvas, "effective_cutaway_z") else None
    if locs is None:
        pcache = getattr(canvas, "_prog_cache", None)
        locs = pcache.for_program(prog) if pcache is not None else None
    if locs is not None:
        locs.set_int(gl, "uCutawayEnabled", 1 if cut_z is not None else 0)
        locs.set_float(gl, "uCutawayZ", float(cut_z) if cut_z is not None else 1e9)
        return
    loc_en = prog.uniformLocation("uCutawayEnabled")
    if loc_en >= 0:
        gl.glUniform1i(loc_en, 1 if cut_z is not None else 0)
    loc_z = prog.uniformLocation("uCutawayZ")
    if loc_z >= 0:
        gl.glUniform1f(loc_z, float(cut_z) if cut_z is not None else 1e9)


def bind_mvp_z_and_cutaway_3d(gl: Any, prog: Any, q_mvp: Any, canvas: Any, *, locs: Any = None) -> None:
    """Bind ``uMVP``, ``uZScale``, and Z-Cutaway uniforms onto an already-bound 3D shader."""
    if locs is None:
        pcache = getattr(canvas, "_prog_cache", None)
        locs = pcache.for_program(prog) if pcache is not None else None
    if locs is not None:
        locs.set_mat4("uMVP", q_mvp)
        locs.set_float(gl, "uZScale", float(canvas.z_scale))
        upload_cutaway_uniforms_3d(gl, prog, canvas, locs=locs)
        return
    prog.setUniformValue("uMVP", q_mvp)
    gl.glUniform1f(prog.uniformLocation("uZScale"), float(canvas.z_scale))
    upload_cutaway_uniforms_3d(gl, prog, canvas)


def draw_vmf_material_batches_3d(
    canvas: Any,
    gl: Any,
    *,
    q_mvp: Any,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    fog2_vec: QVector3D,
    fog_dir_vec: QVector3D,
    fog_max_d: float,
    dyn_fog_start: float,
    dyn_fog_end: float,
    shadows_on: bool,
    q_light_mvp: Any,
    shadow_texel: float,
    frustum_planes: tuple = (),
) -> None:
    """Render textured VMF material batches or procedural textured Structure Prefabs."""
    active_mat_batches = (
        canvas._vmf_gl_batches
        if (canvas._scene_backend is not None and canvas._vmf_gl_batches)
        else (canvas._structure_gl_batches if (canvas._scene_backend is None and canvas._structure_gl_batches) else [])
    )
    if canvas._vmf_mat_prog is None or not active_mat_batches:
        return
    vprog = canvas._vmf_mat_prog
    pcache = getattr(canvas, "_prog_cache", None)
    locs = pcache.for_program(vprog) if pcache is not None else GLProgramCache().for_program(vprog)
    prof = getattr(canvas, "resolved_graphics_profile", None)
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
    locs.set_int(gl, "uFastTriplanar", 1 if (prof is not None and prof.fast_triplanar) else 0)
    locs.set_int(gl, "uShadowFastPcf", 1 if (prof is not None and prof.shadow_fast_pcf) else 0)
    upload_cutaway_uniforms_3d(gl, vprog, canvas, locs=locs)
    canvas._accent_lights.upload_uniforms(
        gl,
        vprog,
        z_scale=float(canvas.z_scale),
        focus_xyz=(float(eye_vec.x()), float(eye_vec.y()), float(eye_vec.z())),
        frustum_planes=frustum_planes,
    )
    locs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
    locs.set_mat4("uLightMVP", q_light_mvp)
    locs.set_float(gl, "uShadowTexelSize", shadow_texel)
    if shadows_on:
        canvas._shadow_map.bind_texture(gl, 2)
        locs.set_int(gl, "uShadowMap", 2)

    loc_t0 = locs.uniform("uTex0")
    loc_t1 = locs.uniform("uTex1")
    loc_h0 = locs.uniform("uHasTex0")
    loc_h1 = locs.uniform("uHasTex1")
    loc_inv0 = locs.uniform("uTex0InvSize")
    loc_inv1 = locs.uniform("uTex1InvSize")
    loc_s0 = locs.uniform("uScale0")
    loc_s1 = locs.uniform("uScale1")
    loc_seam = locs.uniform("uSeamlessScale")
    loc_tint = locs.uniform("uTintRgb")
    loc_tr = locs.uniform("uTranslucent")
    loc_ad = locs.uniform("uAdditive")
    loc_un = locs.uniform("uUnlit")
    loc_as = locs.uniform("uAlphaScale")
    z_scale = float(canvas.z_scale)
    if loc_tr >= 0: gl.glUniform1i(loc_tr, 0)
    if loc_ad >= 0: gl.glUniform1i(loc_ad, 0)
    if loc_un >= 0: gl.glUniform1i(loc_un, 0)
    if loc_as >= 0: gl.glUniform1f(loc_as, 1.0)

    def _is_trans_batch(b: Any) -> tuple[bool, bool, bool, float]:
        low = str(getattr(b, "material_name", "") or "").lower()
        is_add = bool(getattr(b, "additive", False)) or "canyon_mist_card" in low
        is_tr = bool(getattr(b, "translucent", False)) or is_add or "cloud_abyss_sea" in low
        is_un = bool(getattr(b, "unlit", False)) or is_add or "cloud_abyss_sea" in low
        return is_tr, is_add, is_un, float(getattr(b, "alpha_scale", 1.0))

    opaque_b, trans_b = [], []
    for batch in active_mat_batches:
        if batch.vertex_count <= 0:
            continue
        if frustum_planes and not aabb_intersects_frustum(frustum_planes, batch.bounds_min, batch.bounds_max, z_scale=z_scale):
            continue
        flags = _is_trans_batch(batch)
        (trans_b if flags[0] else opaque_b).append((batch, flags))

    def _draw_one(batch: Any) -> None:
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
        gl.glUniform3f(loc_tint, float(batch.tint_rgb[0]), float(batch.tint_rgb[1]), float(batch.tint_rgb[2]))
        bvao = bind_vmf_batch_vao(batch, locs, shadow_only=False)
        if bvao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
            bvao.release()
        else:
            a_pos, a_nrm, a_uv, a_alp = locs.attrib("aPos"), locs.attrib("aNormal"), locs.attrib("aUv"), locs.attrib("aAlpha")
            batch.vbo.bind()
            for a, n, off in ((a_pos, 3, 0), (a_nrm, 3, 12), (a_uv, 2, 24), (a_alp, 1, 32)):
                vprog.enableAttributeArray(a)
                vprog.setAttributeBuffer(a, GL_FLOAT, off, n, 36)
            gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
            for a in (a_pos, a_nrm, a_uv, a_alp):
                vprog.disableAttributeArray(a)
            batch.vbo.release()
        if batch.tex1 is not None:
            batch.tex1.release(1)
        if batch.tex0 is not None:
            batch.tex0.release(0)

    for batch, _ in opaque_b:
        _draw_one(batch)
    if trans_b:
        gl.glEnable(GL_BLEND)
        gl.glDepthMask(False)
        for batch, (_tr, is_add, is_un, asc) in trans_b:
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE if is_add else GL_ONE_MINUS_SRC_ALPHA)
            if loc_tr >= 0: gl.glUniform1i(loc_tr, 1)
            if loc_ad >= 0: gl.glUniform1i(loc_ad, 1 if is_add else 0)
            if loc_un >= 0: gl.glUniform1i(loc_un, 1 if is_un else 0)
            if loc_as >= 0: gl.glUniform1f(loc_as, asc)
            _draw_one(batch)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
        if loc_tr >= 0: gl.glUniform1i(loc_tr, 0)
        if loc_ad >= 0: gl.glUniform1i(loc_ad, 0)
        if loc_un >= 0: gl.glUniform1i(loc_un, 0)
        if loc_as >= 0: gl.glUniform1f(loc_as, 1.0)
    if shadows_on:
        canvas._shadow_map.release_texture(gl, 2)
    vprog.release()


def draw_colored_layers_3d(
    canvas: Any,
    gl: Any,
    *,
    q_mvp: Any,
    sun_vec: QVector3D,
    eye_vec: QVector3D,
    fog_vec: QVector3D,
    dyn_fog_start: float,
    dyn_fog_end: float,
    shadows_on: bool,
    q_light_mvp: Any,
    shadow_texel: float,
    used_textured_horizon: bool,
    used_real_props: bool,
    used_real_vehicle: bool,
    frustum_planes: tuple = (),
) -> None:
    """Render colored 3D scene/fallback/overlay layers (extracted from ``ui/viewport_3d.py``)."""
    layers_to_draw = []
    clean_view = canvas.in_game_mode or canvas._playtest_active
    if canvas._scene_backend is not None and not canvas._scene_backend.capabilities.supports_procedural_generation:
        layers_to_draw.append("scene_mesh")
        if canvas.show_props:
            layers_to_draw.append("scene_props")
        layers_to_draw.append("mprefabs")
        if not clean_view:
            if canvas.show_markers:
                layers_to_draw.append("scene_zones")
                layers_to_draw.append("vmf_light_gizmo")
            layers_to_draw.append("scene_volumes")
            layers_to_draw.append("tool_overlay")
            layers_to_draw.append("tactical_overlay")
    else:
        if canvas.show_horizon and not used_textured_horizon:
            layers_to_draw.append("horizon")
        if canvas.show_props and not used_real_props:
            layers_to_draw.append("props")
        if not canvas._structure_gl_batches:
            layers_to_draw.append("structures")
        layers_to_draw.append("mprefabs")
        if canvas.show_markers and not clean_view:
            layers_to_draw.append("markers")
        if canvas.show_routes and not clean_view:
            layers_to_draw.append("routes")
        if not clean_view:
            layers_to_draw.append("tool_overlay")
            layers_to_draw.append("tactical_overlay")
    if canvas._playtest_active and not used_real_vehicle:
        layers_to_draw.append("playtest_vehicle")

    if canvas._color_prog is None or not layers_to_draw:
        return
    cprog = canvas._color_prog
    pcache = getattr(canvas, "_prog_cache", None)
    locs = pcache.for_program(cprog) if pcache is not None else GLProgramCache().for_program(cprog)
    prof = getattr(canvas, "resolved_graphics_profile", None)
    vao_cache = getattr(canvas, "_vao_cache", None)
    cprog.bind()
    bind_mvp_z_and_cutaway_3d(gl, cprog, q_mvp, canvas, locs=locs)
    locs.set_vec3_obj(gl, "uSunDir", sun_vec)
    locs.set_vec3_obj(gl, "uEyePos", eye_vec)
    locs.set_vec3_obj(gl, "uFogColor", fog_vec)
    locs.set_int(gl, "uUseFog", 1 if canvas.show_fog else 0)
    locs.set_float(gl, "uFogStart", float(dyn_fog_start))
    locs.set_float(gl, "uFogEnd", float(dyn_fog_end * 1.25))
    locs.set_int(gl, "uShadowsEnabled", 1 if shadows_on else 0)
    locs.set_int(gl, "uShadowFastPcf", 1 if (prof is not None and prof.shadow_fast_pcf) else 0)
    locs.set_mat4("uLightMVP", q_light_mvp)
    locs.set_float(gl, "uShadowTexelSize", shadow_texel)
    loc_recv_shadow = locs.uniform("uReceiveShadows")
    loc_layer_alpha = locs.uniform("uLayerAlpha")
    if shadows_on:
        canvas._shadow_map.bind_texture(gl, 0)
        locs.set_int(gl, "uShadowMap", 0)

    layer_attribs = (("aPos", 3, 0), ("aNormal", 3, 12), ("aColor", 3, 24))
    stride = 9 * 4
    lit_layers = frozenset(("scene_mesh", "scene_props", "props", "structures", "mprefabs", "playtest_vehicle"))
    overlay_alphas = {
        "routes": 0.56,
        "markers": 0.60,
        "tool_overlay": 0.80,
        "tactical_overlay": 0.72,
    }
    accent_bound: bool | None = None
    blend_active = False
    focus_xyz = (float(eye_vec.x()), float(eye_vec.y()), float(eye_vec.z()))
    for name in layers_to_draw:
        entry = canvas._layer_vbos.get(name)
        if not entry or entry[1] <= 0:
            continue
        want_accent = name in lit_layers
        if accent_bound is not want_accent:
            if want_accent:
                canvas._accent_lights.upload_uniforms(
                    gl,
                    cprog,
                    z_scale=float(canvas.z_scale),
                    focus_xyz=focus_xyz,
                    frustum_planes=frustum_planes,
                )
            else:
                canvas._accent_lights.clear_uniforms(gl, cprog)
            accent_bound = want_accent
        layer_alpha = overlay_alphas.get(name, 1.0)
        want_blend = layer_alpha < 0.999
        if want_blend != blend_active:
            if want_blend:
                gl.glEnable(GL_BLEND)
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                gl.glDepthMask(False)
            else:
                gl.glDepthMask(True)
                gl.glDisable(GL_BLEND)
            blend_active = want_blend
        if loc_layer_alpha >= 0:
            gl.glUniform1f(loc_layer_alpha, float(layer_alpha))
        gl.glUniform1i(loc_recv_shadow, 1 if name in ("structures", "mprefabs", "playtest_vehicle") else 0)
        vbo, count = entry
        lvao = (
            vao_cache.bind_mesh_vao(f"layer:{name}", locs, vbo, layer_attribs, stride_bytes=stride, parent=canvas)
            if vao_cache is not None
            else None
        )
        if lvao is not None:
            gl.glDrawArrays(GL_TRIANGLES, 0, count)
            lvao.release()
        else:
            a_pos = locs.attrib("aPos")
            a_nrm = locs.attrib("aNormal")
            a_col = locs.attrib("aColor")
            vbo.bind()
            cprog.enableAttributeArray(a_pos)
            cprog.enableAttributeArray(a_nrm)
            cprog.enableAttributeArray(a_col)
            cprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
            cprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
            cprog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, count)
            cprog.disableAttributeArray(a_pos)
            cprog.disableAttributeArray(a_nrm)
            cprog.disableAttributeArray(a_col)
            vbo.release()
    if blend_active:
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
    if loc_layer_alpha >= 0:
        gl.glUniform1f(loc_layer_alpha, 1.0)
    if shadows_on:
        canvas._shadow_map.release_texture(gl, 0)
    cprog.release()
    if not clean_view:
        ghost = getattr(canvas, "_collision_ghost_3d", None)
        if ghost is not None:
            if canvas._vao is not None:
                canvas._vao.bind()
            ghost.draw_gl(gl, q_mvp, float(canvas.z_scale))


__all__ = [
    "bind_mvp_z_and_cutaway_3d",
    "destroy_gl_batches_3d",
    "draw_colored_layers_3d",
    "draw_vmf_material_batches_3d",
    "flush_canvas_uploads_3d",
    "scene_objects_to_colored_3d",
    "scene_props_to_colored_3d",
    "scene_volumes_to_colored_3d",
    "triangle_mesh_to_colored_3d",
    "upload_cutaway_uniforms_3d",
]
