use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{Aabb, Face, Map, is_hidden_limit, is_overlay_or_decal};
use serde::{Deserialize, Serialize};

use crate::decals::image_origin;
use crate::displacement_seams::{
    PendingDispPatch, flush_pending_displacements, smooth_displacement_seam_normals,
};
use crate::entity_bounds::{append_point_entity_icon, entity_color, entity_local_bounds};
use crate::fgd_helpers::append_fgd_helper_edges;
use crate::gizmo_scene::append_scene_gizmos;
use crate::instancing::{ModelInstancePlacement, build_model_placement};
use crate::mesh_block::{append_block_geometry, is_hidden_tool_entity};
use crate::model_mesh::{
    ViewModelAsset, append_instanced_entity_overlays, entity_model_lookup_key, parse_source_angles,
    rotated_bounds_aabb,
};
use crate::overlay_chalk_81::append_chalk_overlays;
use crate::overlay_compile::{
    append_cordon_box, append_instance_preview_edges, append_portal_edges,
    append_road_spline_preview, append_sculpt_brush_preview, append_water_depth_markers,
};
use crate::overlay_ghost_81::append_ghost_preview;
use crate::overlay_playtest::append_playtest_overlay;
use crate::overlay_tactical::{
    append_collision_ghost_brushes, append_collision_ghost_hulls, append_emp_tactical_overlays,
    append_heatmap_cells,
};
use crate::overlay_tactics_62::{
    append_artillery_rings, append_sightlines, append_symmetry_axis, append_zone_preview,
};
use crate::overlays::{
    OverlayState, append_box_preview, append_clip_preview, append_grid_lines, append_leak_polyline,
};
use crate::textures::UNLIT_MATERIAL_KEY;
use crate::vertex::{LineVertex, SolidVertex};

/// Editor selection and visibility mask passed into mesh construction and picking.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionState {
    pub selected_blocks: BTreeSet<String>,
    pub selected_faces: BTreeSet<(String, usize)>,
    pub selected_entities: BTreeSet<String>,
    pub hidden_ids: BTreeSet<String>,
}

/// Contiguous index slice in `SceneMesh::solid_indices` sharing one canonical material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialBatch {
    pub material: String,
    pub first_index: u32,
    pub index_count: u32,
}

/// Contiguous translucent brush face slice sorted back-to-front per viewport pass.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslucentBrushBatch {
    pub material: String,
    pub world_center: [f32; 3],
    pub first_index: u32,
    pub index_count: u32,
}

/// CPU-side canonical geometry buffers ready for GPU upload (`f32` vertices converted from `f64`).
#[derive(Debug, Clone, Default)]
pub struct SceneMesh {
    pub solid_vertices: Vec<SolidVertex>,
    pub solid_indices: Vec<u32>,
    pub solid_batches: Vec<MaterialBatch>,
    pub translucent_brush_batches: Vec<TranslucentBrushBatch>,
    pub model_instances: Vec<ModelInstancePlacement>,
    pub line_vertices: Vec<LineVertex>,
    pub wireframe_vertices: Vec<LineVertex>,
    pub overlay_solid_vertices: Vec<SolidVertex>,
    pub overlay_solid_indices: Vec<u32>,
    pub gizmo_solid_vertices: Vec<SolidVertex>,
    pub gizmo_solid_indices: Vec<u32>,
    pub gizmo_blend_indices: Vec<u32>,
    pub gizmo_line_vertices: Vec<LineVertex>,
    pub bounds: Option<Aabb>,
    pub solid_triangle_count: usize,
}

/// Exact Hammer UV computation matching Source Engine BSP/VMF texel projection:
/// `u = dot(pos, u_axis.axis) / u_axis.scale / tex_w + u_axis.offset / tex_w`
/// `v = dot(pos, v_axis.axis) / v_axis.scale / tex_h + v_axis.offset / tex_h`
#[inline]
pub fn compute_hammer_uv(face: &Face, pos: DVec3, tex_w: u32, tex_h: u32) -> [f32; 2] {
    crate::displacement::compute_uv_axes(face.u_axis, face.v_axis, pos, tex_w, tex_h)
}

/// Builds GPU-ready meshes directly from `omni_map::Block::reconstruct()` ("Eine Karte").
pub struct SceneMeshBuilder;

impl SceneMeshBuilder {
    /// Builds solid batches, wireframe edges, entity icons, grid lines, and overlays for `map`.
    ///
    /// Pass `include_wireframe = true` when rendering `DisplayMode::Wireframe`.
    pub fn build(
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        texture_dims: &BTreeMap<String, [u32; 2]>,
        include_wireframe: bool,
    ) -> SceneMesh {
        Self::build_with_models(
            map,
            selection,
            overlays,
            texture_dims,
            &BTreeMap::new(),
            include_wireframe,
        )
    }

    /// Builds solid batches including real 3D StudioMDL entity meshes, Power-2/3/4 displacements,
    /// see-through `TOOLS/TOOLSSKYBOX` wireframe boundaries, wireframe edges, and overlays.
    pub fn build_with_models(
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        texture_dims: &BTreeMap<String, [u32; 2]>,
        models: &BTreeMap<String, ViewModelAsset>,
        include_wireframe: bool,
    ) -> SceneMesh {
        Self::build_with_options(
            map,
            selection,
            overlays,
            texture_dims,
            models,
            include_wireframe,
            false,
        )
    }

    /// Like [`SceneMeshBuilder::build_with_models`], optionally rendering `TOOLS/TOOLSSKYBOX` and
    /// `TOOLS/TOOLSNODRAW` faces as translucent glass overlays when `show_tool_brushes` is enabled.
    pub fn build_with_options(
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        texture_dims: &BTreeMap<String, [u32; 2]>,
        models: &BTreeMap<String, ViewModelAsset>,
        include_wireframe: bool,
        show_tool_brushes: bool,
    ) -> SceneMesh {
        Self::build_internal(
            map,
            selection,
            overlays,
            texture_dims,
            models,
            include_wireframe,
            show_tool_brushes,
            false,
            true,
            true,
        )
    }

    /// Internal builder used by `ViewRenderer` to keep displacement tiles inside `DispChunkStore`
    /// and dynamic 3D sculpt/playtest overlays inside dedicated GPU line buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_for_renderer(
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        texture_dims: &BTreeMap<String, [u32; 2]>,
        models: &BTreeMap<String, ViewModelAsset>,
        include_wireframe: bool,
        show_tool_brushes: bool,
        exclude_displacements: bool,
    ) -> SceneMesh {
        Self::build_internal(
            map,
            selection,
            overlays,
            texture_dims,
            models,
            include_wireframe,
            show_tool_brushes,
            exclude_displacements,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_internal(
        map: &Map,
        selection: &SelectionState,
        overlays: &OverlayState,
        texture_dims: &BTreeMap<String, [u32; 2]>,
        models: &BTreeMap<String, ViewModelAsset>,
        include_wireframe: bool,
        show_tool_brushes: bool,
        exclude_displacements: bool,
        emit_brush_preview: bool,
        emit_playtest_overlay: bool,
    ) -> SceneMesh {
        let mut solid_vertices = Vec::with_capacity(if exclude_displacements {
            256
        } else {
            map.blocks.len() * 24
        });
        let mut batches_by_mat: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut translucent_brush_faces: Vec<(String, [f32; 3], Vec<u32>)> = Vec::new();
        let mut pending_disps: Option<Vec<PendingDispPatch<'_>>> =
            (!exclude_displacements).then(Vec::new);
        let mut model_instances: Vec<ModelInstancePlacement> = Vec::new();
        let mut line_vertices = Vec::new();
        let mut wireframe_vertices = Vec::new();
        let mut overlay_solid_vertices = Vec::new();
        let mut overlay_solid_indices = Vec::new();
        let mut single_face_handle: Option<(DVec3, DVec3, f64)> = None;
        let single_face_mode = selection.selected_faces.len() == 1
            && selection.selected_blocks.is_empty()
            && selection.selected_entities.is_empty();
        let preview_move = if single_face_mode {
            DVec3::ZERO
        } else {
            overlays
                .move_preview_delta
                .filter(|d| d.is_finite())
                .unwrap_or(DVec3::ZERO)
        };
        let mut bmin = DVec3::splat(f64::INFINITY);
        let mut bmax = DVec3::splat(f64::NEG_INFINITY);
        let mut has_bounds = false;

        append_grid_lines(overlays, &mut line_vertices);

        for block in &map.blocks {
            if selection.hidden_ids.contains(&block.id) {
                continue;
            }
            let block_selected = selection.selected_blocks.contains(&block.id);
            let block_offset = if block_selected {
                preview_move
            } else {
                DVec3::ZERO
            };
            append_block_geometry(
                block,
                block_selected,
                block_offset,
                None,
                &selection.selected_faces,
                &overlays.disp_overrides,
                texture_dims,
                include_wireframe,
                show_tool_brushes,
                &mut solid_vertices,
                &mut batches_by_mat,
                &mut translucent_brush_faces,
                pending_disps.as_mut(),
                &mut line_vertices,
                &mut wireframe_vertices,
                &mut overlay_solid_vertices,
                &mut overlay_solid_indices,
                single_face_mode.then_some(&mut single_face_handle),
                &mut bmin,
                &mut bmax,
                &mut has_bounds,
            );
        }

        let mut unlit_indices = batches_by_mat
            .remove(UNLIT_MATERIAL_KEY)
            .unwrap_or_default();

        let playtest_active = overlays.playtest_overlay.as_ref().is_some_and(|p| p.active);
        for entity in &map.entities {
            if selection.hidden_ids.contains(&entity.id) {
                continue;
            }
            let ent_selected = selection.selected_entities.contains(&entity.id);
            if !ent_selected
                && (is_hidden_limit(entity)
                    || is_hidden_tool_entity(entity, show_tool_brushes, &selection.selected_blocks))
            {
                continue;
            }
            let accent = entity_color(&entity.classname);
            if entity.is_brush_entity() {
                // `func_detail` is static visual detail geometry (trim, stairs, faceted rocks);
                // keep it visually clean like worldspawn unless selected or in Wireframe mode.
                let is_visual_detail = entity.classname.eq_ignore_ascii_case("func_detail");
                let outline = if ent_selected {
                    [0.361, 0.612, 0.902, 1.0]
                } else {
                    accent
                };
                let entity_outline =
                    (!playtest_active && (ent_selected || !is_visual_detail)).then_some(outline);
                for block in &entity.blocks {
                    if selection.hidden_ids.contains(&block.id) {
                        continue;
                    }
                    let block_selected =
                        ent_selected || selection.selected_blocks.contains(&block.id);
                    let block_offset = if block_selected {
                        preview_move
                    } else {
                        DVec3::ZERO
                    };
                    append_block_geometry(
                        block,
                        block_selected,
                        block_offset,
                        entity_outline,
                        &selection.selected_faces,
                        &overlays.disp_overrides,
                        texture_dims,
                        include_wireframe,
                        show_tool_brushes,
                        &mut solid_vertices,
                        &mut batches_by_mat,
                        &mut translucent_brush_faces,
                        pending_disps.as_mut(),
                        &mut line_vertices,
                        &mut wireframe_vertices,
                        &mut overlay_solid_vertices,
                        &mut overlay_solid_indices,
                        single_face_mode.then_some(&mut single_face_handle),
                        &mut bmin,
                        &mut bmax,
                        &mut has_bounds,
                    );
                }
            } else if is_overlay_or_decal(entity) {
                // Drawn on its surface by `decals.rs`, which also marks images without a surface.
                if let Some(origin) = image_origin(entity) {
                    bmin = bmin.min(origin);
                    bmax = bmax.max(origin);
                    has_bounds = true;
                }
            } else if let Some(origin) = entity.origin() {
                let angles = parse_source_angles(&entity.properties);
                let draw_origin = if ent_selected {
                    origin + preview_move
                } else {
                    origin
                };
                let model_key = entity_model_lookup_key(entity);
                if let Some(asset) = models.get(&model_key) {
                    model_instances.push(build_model_placement(
                        &asset.key,
                        draw_origin,
                        angles,
                        asset.bounds_min,
                        asset.bounds_max,
                        ent_selected,
                    ));
                    append_instanced_entity_overlays(
                        asset,
                        draw_origin,
                        angles,
                        ent_selected,
                        include_wireframe,
                        &mut line_vertices,
                        &mut wireframe_vertices,
                        &mut bmin,
                        &mut bmax,
                        &mut has_bounds,
                    );
                } else {
                    let (lmin, lmax) = entity_local_bounds(&entity.classname);
                    let wbb = rotated_bounds_aabb(draw_origin, lmin, lmax, angles);
                    bmin = bmin.min(wbb.min);
                    bmax = bmax.max(wbb.max);
                    has_bounds = true;
                    let yaw = entity_facing_yaw(&entity.classname, &entity.properties);
                    append_point_entity_icon(
                        draw_origin,
                        lmin,
                        lmax,
                        angles,
                        accent,
                        yaw,
                        ent_selected,
                        &mut line_vertices,
                        &mut solid_vertices,
                        &mut unlit_indices,
                    );
                }
            }
        }

        if let Some(mut patches) = pending_disps
            && !patches.is_empty()
        {
            smooth_displacement_seam_normals(&mut patches);
            flush_pending_displacements(
                &patches,
                include_wireframe,
                &mut solid_vertices,
                &mut batches_by_mat,
                &mut line_vertices,
                &mut wireframe_vertices,
                &mut overlay_solid_vertices,
                &mut overlay_solid_indices,
                &mut bmin,
                &mut bmax,
                &mut has_bounds,
            );
        }

        if let Some(aabb) = overlays.box_preview {
            append_box_preview(aabb, &mut line_vertices);
        }
        if let Some(clip) = &overlays.clip_plane_preview {
            append_clip_preview(
                clip,
                &mut line_vertices,
                &mut solid_vertices,
                &mut unlit_indices,
            );
        }
        if !overlays.leak_polyline.is_empty() {
            append_leak_polyline(
                &overlays.leak_polyline,
                &mut line_vertices,
                &mut solid_vertices,
                &mut unlit_indices,
            );
        }
        if !overlays.portal_edges.is_empty() {
            append_portal_edges(&overlays.portal_edges, &mut line_vertices);
        }
        if let Some((cordon_min, cordon_max)) = overlays.cordon_box {
            append_cordon_box(
                cordon_min,
                cordon_max,
                overlays.cordon_active,
                &mut line_vertices,
            );
        }
        if !overlays.instance_preview_edges.is_empty() {
            append_instance_preview_edges(&overlays.instance_preview_edges, &mut line_vertices);
        }
        if !overlays.fgd_helper_edges.is_empty() {
            append_fgd_helper_edges(&overlays.fgd_helper_edges, &mut line_vertices);
        }
        if !overlays.water_depth_markers.is_empty() {
            append_water_depth_markers(&overlays.water_depth_markers, &mut line_vertices);
        }
        if !overlays.road_spline_preview.is_empty() {
            append_road_spline_preview(&overlays.road_spline_preview, &mut line_vertices);
        }
        if !overlays.heatmap_cells.is_empty() {
            append_heatmap_cells(&overlays.heatmap_cells, &mut line_vertices);
        }
        if !overlays.emp_tactical_overlays.is_empty() {
            append_emp_tactical_overlays(&overlays.emp_tactical_overlays, &mut line_vertices);
        }
        if !overlays.artillery_rings.is_empty() {
            append_artillery_rings(&overlays.artillery_rings, &mut line_vertices);
        }
        if !overlays.sightline_overlays.is_empty() {
            append_sightlines(&overlays.sightline_overlays, &mut line_vertices);
        }
        if let Some(axis) = &overlays.symmetry_axis {
            append_symmetry_axis(axis, &mut line_vertices);
        }
        if let Some(zone) = &overlays.zone_preview {
            append_zone_preview(zone, &mut line_vertices);
        }
        if emit_playtest_overlay && let Some(playtest) = &overlays.playtest_overlay {
            append_playtest_overlay(playtest, &mut line_vertices);
        }
        if overlays.show_collision_ghost {
            append_collision_ghost_brushes(
                map,
                &overlays.collision_ghost_blocked_ids,
                &mut line_vertices,
            );
            append_collision_ghost_hulls(&overlays.collision_ghost_hulls, &mut line_vertices);
        }
        if emit_brush_preview && let Some(brush) = &overlays.sculpt_brush_preview {
            append_sculpt_brush_preview(brush, &mut line_vertices);
        }
        if !overlays.chalk_overlays.is_empty() {
            append_chalk_overlays(
                &overlays.chalk_overlays,
                &mut line_vertices,
                &mut solid_vertices,
                &mut translucent_brush_faces,
            );
        }
        if let Some(ghost) = &overlays.ghost_preview {
            append_ghost_preview(
                ghost,
                &mut line_vertices,
                &mut solid_vertices,
                &mut translucent_brush_faces,
            );
        }

        if !unlit_indices.is_empty() {
            batches_by_mat.insert(UNLIT_MATERIAL_KEY.to_owned(), unlit_indices);
        }

        let opaque_index_count: usize = batches_by_mat.values().map(Vec::len).sum();
        let trans_index_count: usize = translucent_brush_faces
            .iter()
            .map(|(_, _, i)| i.len())
            .sum();
        let mut solid_indices = Vec::with_capacity(opaque_index_count + trans_index_count);
        let mut solid_batches = Vec::with_capacity(batches_by_mat.len());
        for (material, mut indices) in batches_by_mat {
            if indices.is_empty() {
                continue;
            }
            let first_index = solid_indices.len() as u32;
            let index_count = indices.len() as u32;
            solid_indices.append(&mut indices);
            solid_batches.push(MaterialBatch {
                material,
                first_index,
                index_count,
            });
        }

        let mut translucent_brush_batches = Vec::with_capacity(translucent_brush_faces.len());
        for (material, world_center, mut indices) in translucent_brush_faces {
            if indices.is_empty() {
                continue;
            }
            let first_index = solid_indices.len() as u32;
            let index_count = indices.len() as u32;
            solid_indices.append(&mut indices);
            translucent_brush_batches.push(TranslucentBrushBatch {
                material,
                world_center,
                first_index,
                index_count,
            });
        }

        let bounds = if has_bounds {
            Aabb::new(bmin, bmax).ok()
        } else {
            None
        };
        let solid_triangle_count = solid_indices.len() / 3;

        let mut gizmo_solid_vertices = Vec::new();
        let mut gizmo_solid_indices = Vec::new();
        let mut gizmo_blend_indices = Vec::new();
        let mut gizmo_line_vertices = Vec::new();
        append_scene_gizmos(
            map,
            selection,
            overlays,
            models,
            single_face_handle,
            &mut line_vertices,
            &mut gizmo_solid_vertices,
            &mut gizmo_solid_indices,
            &mut gizmo_blend_indices,
            &mut gizmo_line_vertices,
        );

        SceneMesh {
            solid_vertices,
            solid_indices,
            solid_batches,
            translucent_brush_batches,
            model_instances,
            line_vertices,
            wireframe_vertices,
            overlay_solid_vertices,
            overlay_solid_indices,
            gizmo_solid_vertices,
            gizmo_solid_indices,
            gizmo_blend_indices,
            gizmo_line_vertices,
            bounds,
            solid_triangle_count,
        }
    }
}

pub use crate::entity_bounds::{
    compute_selection_bounds, compute_selection_bounds_with_model_bounds,
    compute_selection_bounds_with_models,
};
use crate::mesh_block::entity_facing_yaw;
