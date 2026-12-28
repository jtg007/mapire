//! Brush block geometry emission extracted from `mesh.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, is_hidden_helper, is_water_material};

use crate::displacement::{
    block_has_displacement, displacement_world_bounds, effective_displacement,
    triangulate_displacement_grid,
};
use crate::displacement_seams::PendingDispPatch;
use crate::gizmo_pick::face_pull_gizmo_radius;
use crate::mesh::compute_hammer_uv;
use crate::model_mesh::{
    is_non_solid_tool_material, is_skybox_material, is_tool_material_no_shadow,
};
use crate::overlays::{append_face_glow, append_selection_cage, push_line};
use crate::skybox::append_translucent_tool_face;
use crate::textures::{DEFAULT_TEXTURE_SIZE, canonical_material_key};
use crate::vertex::{LineVertex, SolidVertex};

/// Sky walls around a map are thinner than this.
const SKY_SHELL_MAX_HU: f64 = 128.0;

const WATER_FACE_TINT: [f32; 4] = [0.42, 0.72, 0.86, 0.72];

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_block_geometry<'a>(
    block: &'a Block,
    block_selected: bool,
    preview_offset: DVec3,
    entity_outline_color: Option<[f32; 4]>,
    selected_faces: &BTreeSet<(String, usize)>,
    disp_overrides: &'a BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    texture_dims: &BTreeMap<String, [u32; 2]>,
    include_wireframe: bool,
    show_tool_brushes: bool,
    solid_vertices: &mut Vec<SolidVertex>,
    batches_by_mat: &mut BTreeMap<String, Vec<u32>>,
    translucent_brush_faces: &mut Vec<(String, [f32; 3], Vec<u32>)>,
    mut pending_disps: Option<&mut Vec<PendingDispPatch<'a>>>,
    line_vertices: &mut Vec<LineVertex>,
    wireframe_vertices: &mut Vec<LineVertex>,
    overlay_solid_vertices: &mut Vec<SolidVertex>,
    overlay_solid_indices: &mut Vec<u32>,
    mut single_face_handle: Option<&mut Option<(DVec3, DVec3, f64)>>,
    bmin: &mut DVec3,
    bmax: &mut DVec3,
    has_bounds: &mut bool,
) {
    let has_disp = block_has_displacement(block);
    // When `DispChunkStore` owns displacements (`pending_disps.is_none()`), skip displacement
    // blocks entirely (Source VBSP discards all non-displacement faces on displacement brushes).
    if has_disp && pending_disps.is_none() {
        return;
    }

    let Ok(reconstructed) = block.reconstruct() else {
        return;
    };
    *bmin = bmin.min(reconstructed.bounds.min);
    *bmax = bmax.max(reconstructed.bounds.max);
    *has_bounds = true;

    let sel_outline = [0.361, 0.612, 0.902, 0.90];
    let wire_default = [0.76, 0.80, 0.86, 0.90];
    let sky_wire = [0.42, 0.68, 0.94, 0.28];

    if block_selected {
        let mut sel_bb = displacement_world_bounds(block).unwrap_or(reconstructed.bounds);
        sel_bb.min += preview_offset;
        sel_bb.max += preview_offset;
        append_selection_cage(sel_bb, false, line_vertices);
    }

    let clip_wall = is_hidden_helper(block);
    // Sky above roofs only stops the game from drawing what lies behind; its lines would cover the map.
    let is_sky_shell = reconstructed.bounds.size().min_element() <= SKY_SHELL_MAX_HU;
    for rface in &reconstructed.faces {
        if rface.vertices.len() < 3 {
            continue;
        }
        let Some(src_face) = block.faces.get(rface.face_index) else {
            continue;
        };
        let eff_disp =
            effective_displacement(&block.id, rface.face_index, src_face, disp_overrides);
        // Source VBSP discards non-displacement sides (TOOLSNODRAW backing) on displacement brushes.
        if has_disp && eff_disp.is_none() {
            continue;
        }

        let mat_key = canonical_material_key(&src_face.material);
        let tex_sz = texture_dims
            .get(&mat_key)
            .copied()
            .unwrap_or(DEFAULT_TEXTURE_SIZE);
        let face_selected = selected_faces.contains(&(block.id.clone(), rface.face_index));
        let tint = if block_selected {
            [0.97, 0.985, 1.0, 1.0]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        let outline_col = if block_selected {
            Some(sel_outline)
        } else {
            entity_outline_color
        };

        if let Some(disp) = eff_disp
            && let Some(grid) =
                triangulate_displacement_grid(disp, &rface.vertices, rface.normal_out)
        {
            if let Some(patches) = pending_disps.as_deref_mut() {
                patches.push(PendingDispPatch {
                    block_id: &block.id,
                    face_index: rface.face_index,
                    grid,
                    mat_key,
                    tex_dims: tex_sz,
                    tint,
                    outline_col,
                    face_selected,
                    src_face_ref: src_face,
                });
            }
            continue;
        }

        let shifted_verts: Vec<DVec3>;
        let draw_verts: &[DVec3] = if preview_offset.length_squared() > 1e-12 {
            shifted_verts = rface.vertices.iter().map(|&p| p + preview_offset).collect();
            &shifted_verts
        } else {
            &rface.vertices
        };
        let is_skybox = is_skybox_material(&mat_key);
        if clip_wall || is_non_solid_tool_material(&mat_key) {
            if show_tool_brushes {
                let edge = append_translucent_tool_face(
                    draw_verts,
                    rface.normal_out,
                    is_skybox,
                    block_selected || face_selected,
                    outline_col,
                    overlay_solid_vertices,
                    overlay_solid_indices,
                );
                append_polygon_edges(draw_verts, edge, line_vertices);
            } else if is_skybox && is_sky_shell || block_selected || face_selected {
                let col = outline_col.unwrap_or(sky_wire);
                append_polygon_edges(draw_verts, col, line_vertices);
            }
            if include_wireframe {
                let col = outline_col.unwrap_or(if is_skybox { sky_wire } else { wire_default });
                append_polygon_edges(draw_verts, col, wireframe_vertices);
            }
            if face_selected {
                append_face_glow(
                    draw_verts,
                    rface.normal_out,
                    overlay_solid_vertices,
                    overlay_solid_indices,
                    line_vertices,
                );
                if let Some(slot) = single_face_handle.as_deref_mut()
                    && slot.is_none()
                {
                    let inv_n = 1.0 / (draw_verts.len() as f64);
                    let center = draw_verts.iter().copied().sum::<DVec3>() * inv_n;
                    *slot = Some((
                        center,
                        rface.normal_out,
                        reconstructed.bounds.size().max_element().max(16.0),
                    ));
                }
            }
            continue;
        }

        let [tex_w, tex_h] = tex_sz;
        let normal = rface.normal_out.as_vec3().to_array();
        let base_vertex = solid_vertices.len() as u32;
        let is_water = is_water_material(&mat_key);
        let face_tint = if is_water {
            WATER_FACE_TINT
        } else if is_tool_material_no_shadow(&mat_key) {
            // Nobody sees clips and triggers in the game, so they must not hide what they cover.
            [tint[0], tint[1], tint[2], HELPER_FACE_ALPHA]
        } else {
            tint
        };
        let is_translucent =
            is_water || face_tint[3] < 0.99 || is_translucent_brush_material(&mat_key);
        let mat_kind = if is_water {
            5u32
        } else if is_translucent {
            4u32
        } else {
            0u32
        };

        for (&orig_pos, &pos) in rface.vertices.iter().zip(draw_verts.iter()) {
            let uv = compute_hammer_uv(src_face, orig_pos, tex_w, tex_h);
            solid_vertices.push(SolidVertex {
                position: pos.as_vec3().to_array(),
                normal,
                uv,
                color: face_tint,
                tex_index: mat_kind,
            });
        }

        if is_translucent {
            let mut face_indices = Vec::with_capacity((draw_verts.len() - 2) * 3);
            for k in 1..(draw_verts.len() - 1) {
                face_indices.push(base_vertex);
                face_indices.push(base_vertex + k as u32);
                face_indices.push(base_vertex + (k + 1) as u32);
            }
            let inv_n = 1.0 / (draw_verts.len() as f64);
            let center = (draw_verts.iter().copied().sum::<DVec3>() * inv_n)
                .as_vec3()
                .to_array();
            translucent_brush_faces.push((mat_key, center, face_indices));
        } else {
            let batch = batches_by_mat.entry(mat_key).or_default();
            for k in 1..(draw_verts.len() - 1) {
                batch.push(base_vertex);
                batch.push(base_vertex + k as u32);
                batch.push(base_vertex + (k + 1) as u32);
            }
        }

        if face_selected {
            append_face_glow(
                draw_verts,
                rface.normal_out,
                overlay_solid_vertices,
                overlay_solid_indices,
                line_vertices,
            );
            if let Some(slot) = single_face_handle.as_deref_mut()
                && slot.is_none()
            {
                let inv_n = 1.0 / (draw_verts.len() as f64);
                let center = draw_verts.iter().copied().sum::<DVec3>() * inv_n;
                *slot = Some((
                    center,
                    rface.normal_out,
                    face_pull_gizmo_radius(draw_verts, center),
                ));
            }
        }

        if let Some(col) = outline_col {
            append_polygon_edges(draw_verts, col, line_vertices);
        }
        if include_wireframe {
            let col = outline_col.unwrap_or(wire_default);
            append_polygon_edges(draw_verts, col, wireframe_vertices);
        }
    }
}

fn append_polygon_edges(verts: &[DVec3], color: [f32; 4], out: &mut Vec<LineVertex>) {
    let n = verts.len();
    for i in 0..n {
        let a = verts[i].as_vec3().to_array();
        let b = verts[(i + 1) % n].as_vec3().to_array();
        push_line(out, a, b, color);
    }
}

/// Returns `true` for brush entities that are pure VIS/culling optimization volumes
/// (`func_viscluster`, `func_occluder`) hidden unless "Show Tool Brushes" is enabled or selected.
pub(crate) fn is_hidden_tool_entity(
    entity: &Entity,
    show_tool_brushes: bool,
    selected_blocks: &BTreeSet<String>,
) -> bool {
    !show_tool_brushes
        && (entity.classname.eq_ignore_ascii_case("func_viscluster")
            || entity.classname.eq_ignore_ascii_case("func_occluder"))
        && !entity
            .blocks
            .iter()
            .any(|b| selected_blocks.contains(&b.id))
}

const HELPER_FACE_ALPHA: f32 = 0.3;

/// Returns `true` for brush materials rendered in the sorted translucent pass (water / glass).
fn is_translucent_brush_material(mat_key: &str) -> bool {
    is_water_material(mat_key)
        || mat_key == "glass"
        || mat_key.contains("/glass")
        || mat_key.contains("glass_")
        || mat_key.contains("/window")
}

pub(crate) fn entity_facing_yaw(classname: &str, props: &BTreeMap<String, String>) -> Option<f64> {
    let low = classname.to_ascii_lowercase();
    let directional = low.contains("commander")
        || low.contains("player")
        || low.starts_with("emp_building_")
        || low.starts_with("prop_")
        || low == "light_spot"
        || low.contains("turret");
    if !directional {
        return None;
    }
    let yaw = props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("angles"))
        .and_then(|(_, raw)| raw.split_whitespace().nth(1))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    Some(yaw)
}
