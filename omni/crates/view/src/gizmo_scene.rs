//! Scene-level gizmo orchestration extracted from `gizmo.rs`.
//!
//! Emits active selection transform gizmos, Smart Block-Cage face/vertex/edge handles, drag
//! wireframes, and elevation drop-line for `SceneMeshBuilder`.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Aabb, Map};

use crate::gizmo::{append_face_pull_gizmo, append_move_gizmo};
use crate::gizmo_cage::{
    GizmoMode, append_block_cage_face_handles, append_deformed_block_preview, append_edge_handles,
    append_rotate_gizmo, append_rotated_preview_wireframe, append_vertex_handles,
};
use crate::gizmo_pick::{GizmoHandle, move_gizmo_radius};
use crate::mesh::{SelectionState, compute_selection_bounds_with_models};
use crate::model_mesh::ViewModelAsset;
use crate::overlays::{OverlayState, append_elevation_drop_line, append_wire_aabb};
use crate::vertex::{LineVertex, SolidVertex};

/// Emits active selection transform gizmos, Smart Block-Cage face/vertex/edge handles, drag
/// wireframes, and elevation drop-line for `SceneMeshBuilder`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_scene_gizmos(
    map: &Map,
    selection: &SelectionState,
    overlays: &OverlayState,
    models: &BTreeMap<String, ViewModelAsset>,
    single_face_handle: Option<(DVec3, DVec3, f64)>,
    line_vertices: &mut Vec<LineVertex>,
    gizmo_solid_vertices: &mut Vec<SolidVertex>,
    gizmo_solid_indices: &mut Vec<u32>,
    gizmo_blend_indices: &mut Vec<u32>,
    gizmo_line_vertices: &mut Vec<LineVertex>,
) {
    if let Some((face_center, face_normal, face_radius)) = single_face_handle {
        if overlays.render_3d_gizmo_handles {
            let pull_origin = overlays
                .move_preview_delta
                .map_or(face_center, |d| face_center + d);
            let eff_radius = if overlays.gizmo_scale_hu > 1.0 {
                overlays.gizmo_scale_hu
            } else {
                face_radius
            };
            append_face_pull_gizmo(
                pull_origin,
                face_normal,
                eff_radius,
                overlays.active_gizmo == Some(GizmoHandle::FacePull),
                gizmo_solid_vertices,
                gizmo_solid_indices,
                gizmo_line_vertices,
            );
        }
        return;
    }

    let Some(sel_bounds) = compute_selection_bounds_with_models(map, selection, models) else {
        return;
    };
    let preview_bounds = if let Some(delta) = overlays.move_preview_delta {
        let shifted = Aabb {
            min: sel_bounds.min + delta,
            max: sel_bounds.max + delta,
        };
        append_wire_aabb(shifted, [0.36, 0.85, 0.98, 0.95], line_vertices);
        shifted
    } else {
        sel_bounds
    };
    if let Some((piv, ax, deg)) = overlays.rotate_preview {
        append_rotated_preview_wireframe(
            sel_bounds,
            DVec3::from_array(piv),
            DVec3::from_array(ax),
            deg,
            gizmo_line_vertices,
        );
    }
    append_elevation_drop_line(preview_bounds, overlays.grid_plane_z, line_vertices);
    if !overlays.show_move_gizmo {
        return;
    }

    let radius = if overlays.gizmo_scale_hu > 1.0 {
        overlays.gizmo_scale_hu
    } else {
        move_gizmo_radius(&sel_bounds)
    };
    let single_block = crate::gizmo_subobj::find_selected_editable_block(map, selection);
    let draw_3d = overlays.render_3d_gizmo_handles;

    match overlays.gizmo_mode {
        GizmoMode::Universal => {
            if draw_3d {
                append_move_gizmo(
                    preview_bounds.center(),
                    radius,
                    overlays.active_gizmo,
                    gizmo_solid_vertices,
                    gizmo_solid_indices,
                    gizmo_blend_indices,
                    gizmo_line_vertices,
                );
            }
            if let Some(blk) = single_block {
                append_block_cage_face_handles(
                    blk,
                    overlays.active_gizmo,
                    overlays.face_resize_preview,
                    radius,
                    draw_3d,
                    gizmo_solid_vertices,
                    gizmo_solid_indices,
                    gizmo_blend_indices,
                    gizmo_line_vertices,
                );
            }
        }
        GizmoMode::Rotate if draw_3d => {
            append_rotate_gizmo(
                preview_bounds.center(),
                radius,
                overlays.active_gizmo,
                gizmo_solid_vertices,
                gizmo_solid_indices,
                gizmo_line_vertices,
            );
        }
        GizmoMode::Vertex | GizmoMode::Edge => {
            if let Some(blk) = single_block {
                if draw_3d {
                    if overlays.gizmo_mode == GizmoMode::Vertex {
                        append_vertex_handles(
                            blk,
                            overlays.active_gizmo,
                            radius,
                            gizmo_solid_vertices,
                            gizmo_solid_indices,
                            gizmo_line_vertices,
                        );
                    } else {
                        append_edge_handles(
                            blk,
                            overlays.active_gizmo,
                            radius,
                            gizmo_solid_vertices,
                            gizmo_solid_indices,
                            gizmo_line_vertices,
                        );
                    }
                }
                append_deformed_block_preview(
                    blk,
                    &overlays.deform_preview_moves,
                    gizmo_line_vertices,
                );
            } else if draw_3d {
                append_move_gizmo(
                    preview_bounds.center(),
                    radius,
                    overlays.active_gizmo,
                    gizmo_solid_vertices,
                    gizmo_solid_indices,
                    gizmo_blend_indices,
                    gizmo_line_vertices,
                );
            }
        }
        GizmoMode::Rotate => {}
    }
}
