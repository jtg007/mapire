//! Paket 8.1 translucent Agent Ghost Preview overlay renderer.
//!
//! Renders proposed `added_blocks` (including sculpted displacements) and `added_entities` as
//! translucent cyan/emerald ghost glass + crisp cyan wireframes, and `deleted_aabbs` as
//! translucent crimson warning volumes + red wireframe cages, without mutating base map geometry.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Aabb, Block, Entity};
use serde::{Deserialize, Serialize};

use crate::displacement::{
    append_disp_grid_edges, block_has_displacement, triangulate_displacement_grid,
};
use crate::entity_bounds::entity_local_bounds;
use crate::model_mesh::{parse_source_angles, source_angle_matrix};
use crate::overlay_chalk_81::{aabb_corners, append_unlit_box_faces};
use crate::overlays::{append_wire_aabb, push_line};
use crate::textures::UNLIT_MATERIAL_KEY;
use crate::vertex::{LineVertex, SolidVertex};

/// Crisp cyan wireframe color for proposed added/modified ghost geometry.
pub(crate) const GHOST_ADD_WIRE_COLOR: [f32; 4] = [0.22, 0.92, 1.0, 0.95];
/// Translucent cyan/emerald glass fill for proposed added/modified ghost geometry.
pub(crate) const GHOST_ADD_FACE_COLOR: [f32; 4] = [0.16, 0.88, 0.92, 0.28];
/// Crisp crimson wireframe color for proposed deleted volume cages.
pub(crate) const GHOST_DEL_WIRE_COLOR: [f32; 4] = [0.96, 0.28, 0.34, 0.90];
/// Translucent crimson fill for proposed deleted warning volumes.
pub(crate) const GHOST_DEL_FACE_COLOR: [f32; 4] = [0.96, 0.22, 0.28, 0.24];

/// Tiny outward offset on deleted cages so they never Z-fight with original map geometry.
const DELETE_CAGE_PAD_HU: f64 = 0.5;

const BOX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Non-destructive diff preview rendered directly over the live 3D map before accepting an edit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GhostPreviewOverlay {
    /// New or modified blocks rendered as translucent cyan/emerald ghost glass.
    #[serde(default)]
    pub added_blocks: Vec<Block>,
    /// New or modified point or brush entities rendered as translucent cyan/emerald ghosts.
    #[serde(default)]
    pub added_entities: Vec<Entity>,
    /// Removed blocks/entities rendered as translucent crimson warning volumes + wireframe cages.
    #[serde(default)]
    pub deleted_aabbs: Vec<([f64; 3], [f64; 3])>,
    /// Optional resolved local `(min, max)` bounds keyed by `entity.id` (e.g. scaled StudioMDL bounds).
    #[serde(default)]
    pub added_entity_bounds: BTreeMap<String, ([f64; 3], [f64; 3])>,
}

/// Emits translucent ghost solids into `translucent_faces` and cyan/crimson wireframes into `lines`.
pub(crate) fn append_ghost_preview(
    ghost: &GhostPreviewOverlay,
    lines: &mut Vec<LineVertex>,
    solid_verts: &mut Vec<SolidVertex>,
    translucent_faces: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    for block in &ghost.added_blocks {
        append_ghost_block(block, lines, solid_verts, translucent_faces);
    }
    for entity in &ghost.added_entities {
        if entity.is_brush_entity() {
            for block in &entity.blocks {
                append_ghost_block(block, lines, solid_verts, translucent_faces);
            }
        } else if let Some(origin) = entity.origin()
            && origin.is_finite()
        {
            append_ghost_point_entity(
                entity,
                origin,
                &ghost.added_entity_bounds,
                lines,
                solid_verts,
                translucent_faces,
            );
        }
    }
    for &(min_raw, max_raw) in &ghost.deleted_aabbs {
        append_deleted_aabb(min_raw, max_raw, lines, solid_verts, translucent_faces);
    }
}

fn append_ghost_block(
    block: &Block,
    lines: &mut Vec<LineVertex>,
    solid_verts: &mut Vec<SolidVertex>,
    translucent_faces: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let Ok(reconstructed) = block.reconstruct() else {
        return;
    };
    let has_disp = block_has_displacement(block);
    let mut brush_indices = Vec::new();
    let mut brush_center_acc = DVec3::ZERO;
    let mut brush_vert_count = 0usize;

    for rface in &reconstructed.faces {
        if rface.vertices.len() < 3 {
            continue;
        }
        let Some(src_face) = block.faces.get(rface.face_index) else {
            continue;
        };
        if let Some(disp) = src_face.displacement.as_deref() {
            if let Some(grid) =
                triangulate_displacement_grid(disp, &rface.vertices, rface.normal_out)
            {
                let mut disp_indices = Vec::with_capacity(grid.indices.len() * 2);
                let mut sum = DVec3::ZERO;
                let base = solid_verts.len() as u32;
                for i in 0..grid.positions.len() {
                    let p = grid.positions[i];
                    sum += p;
                    solid_verts.push(SolidVertex {
                        position: p.as_vec3().to_array(),
                        normal: grid.normals[i].as_vec3().to_array(),
                        uv: [0.0, 0.0],
                        color: GHOST_ADD_FACE_COLOR,
                        tex_index: 2,
                    });
                }
                // Double-sided so displaced ghost sheets stay legible from above and below.
                for tri in grid.indices.chunks_exact(3) {
                    let (a, b, c) = (base + tri[0], base + tri[1], base + tri[2]);
                    disp_indices.extend_from_slice(&[a, b, c, a, c, b]);
                }
                let center = if grid.positions.is_empty() {
                    [0.0; 3]
                } else {
                    (sum / (grid.positions.len() as f64)).as_vec3().to_array()
                };
                translucent_faces.push((UNLIT_MATERIAL_KEY.to_owned(), center, disp_indices));
                append_disp_grid_edges(&grid, GHOST_ADD_WIRE_COLOR, lines);
            }
            continue;
        }
        if has_disp {
            continue;
        }

        let n = rface.normal_out.as_vec3().to_array();
        let base = solid_verts.len() as u32;
        for &p in &rface.vertices {
            brush_center_acc += p;
            brush_vert_count += 1;
            solid_verts.push(SolidVertex {
                position: p.as_vec3().to_array(),
                normal: n,
                uv: [0.0, 0.0],
                color: GHOST_ADD_FACE_COLOR,
                tex_index: 2,
            });
        }
        for k in 1..(rface.vertices.len() - 1) {
            brush_indices.push(base);
            brush_indices.push(base + k as u32);
            brush_indices.push(base + (k + 1) as u32);
        }
        let count = rface.vertices.len();
        for i in 0..count {
            push_line(
                lines,
                rface.vertices[i].as_vec3().to_array(),
                rface.vertices[(i + 1) % count].as_vec3().to_array(),
                GHOST_ADD_WIRE_COLOR,
            );
        }
    }

    if !brush_indices.is_empty() {
        let center = (brush_center_acc / (brush_vert_count.max(1) as f64))
            .as_vec3()
            .to_array();
        translucent_faces.push((UNLIT_MATERIAL_KEY.to_owned(), center, brush_indices));
    }
}

fn append_ghost_point_entity(
    entity: &Entity,
    origin: DVec3,
    entity_bounds: &BTreeMap<String, ([f64; 3], [f64; 3])>,
    lines: &mut Vec<LineVertex>,
    solid_verts: &mut Vec<SolidVertex>,
    translucent_faces: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let (lmin, lmax) = entity_bounds
        .get(&entity.id)
        .copied()
        .and_then(|(mn, mx)| {
            let (a, b) = (DVec3::from_array(mn), DVec3::from_array(mx));
            (a.is_finite() && b.is_finite()).then(|| (a.min(b), a.max(b)))
        })
        .unwrap_or_else(|| {
            let (mn, mx) = entity_local_bounds(&entity.classname);
            let scale = parse_model_scale(&entity.properties);
            (mn * scale, mx * scale)
        });
    let angles = parse_source_angles(&entity.properties);
    let rot = source_angle_matrix(angles[0], angles[1], angles[2]);
    let corners = aabb_corners(lmin, lmax).map(|local| origin + rot * local);

    for (a, b) in BOX_EDGES {
        push_line(
            lines,
            corners[a].as_vec3().to_array(),
            corners[b].as_vec3().to_array(),
            GHOST_ADD_WIRE_COLOR,
        );
    }

    let mut indices = Vec::with_capacity(36);
    append_unlit_box_faces(
        &corners,
        GHOST_ADD_FACE_COLOR,
        false,
        solid_verts,
        &mut indices,
    );
    let center = (origin + rot * ((lmin + lmax) * 0.5)).as_vec3().to_array();
    translucent_faces.push((UNLIT_MATERIAL_KEY.to_owned(), center, indices));
}

fn append_deleted_aabb(
    min_raw: [f64; 3],
    max_raw: [f64; 3],
    lines: &mut Vec<LineVertex>,
    solid_verts: &mut Vec<SolidVertex>,
    translucent_faces: &mut Vec<(String, [f32; 3], Vec<u32>)>,
) {
    let a = DVec3::from_array(min_raw);
    let b = DVec3::from_array(max_raw);
    if !a.is_finite() || !b.is_finite() {
        return;
    }
    let pad = DVec3::splat(DELETE_CAGE_PAD_HU);
    let mn = a.min(b) - pad;
    let mx = a.max(b) + pad;
    if let Ok(aabb) = Aabb::new(mn, mx) {
        append_wire_aabb(aabb, GHOST_DEL_WIRE_COLOR, lines);
    }
    let corners = aabb_corners(mn, mx);
    let mut indices = Vec::with_capacity(36);
    append_unlit_box_faces(
        &corners,
        GHOST_DEL_FACE_COLOR,
        false,
        solid_verts,
        &mut indices,
    );
    let center = ((mn + mx) * 0.5).as_vec3().to_array();
    translucent_faces.push((UNLIT_MATERIAL_KEY.to_owned(), center, indices));
}

fn parse_model_scale(props: &BTreeMap<String, String>) -> f64 {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("modelscale"))
        .and_then(|(_, raw)| raw.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(0.1, 16.0))
        .unwrap_or(1.0)
}
