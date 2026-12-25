//! Sub-object column grouping (Ortho stacked vertices/edges), compact 3D mini-axis picking,
//! and editable block resolution across world blocks and brush entities.
//!
//! Pure `f64` math with zero `std::f64` trig for deterministic Linux/Windows behavior.

use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use omni_map::{Block, Map};

use crate::camera::Camera;
use crate::gizmo_pick::{COLLINEAR_AXIS_COS, GizmoHandle};
use crate::gizmo_pick_screen::{cursor_px, point_segment_dist_2d, view_ray_dir_to, world_to_px};
use crate::mesh::SelectionState;

const COLUMN_MATCH_EPS_HU: f64 = 1.0;
const COLUMN_PICK_TOL_PX: f64 = 13.0;
const SUB_AXIS_START_FRAC: f64 = 0.10;
const SUB_AXIS_END_FRAC: f64 = 0.68;
const SUB_AXIS_PICK_TOL_PX: f64 = 11.0;

/// One vertex or a front-to-back Ortho column of stacked vertices sharing `(right, up)`.
#[derive(Debug, Clone, PartialEq)]
pub struct VertexColumn {
    pub indices: Vec<usize>,
    pub points: Vec<DVec3>,
    pub front_point: DVec3,
    pub is_column: bool,
}

/// One edge or a front-to-back Ortho column of stacked/end-on edges sharing projected endpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeColumn {
    pub edge_indices: Vec<usize>,
    pub endpoints: Vec<DVec3>,
    pub front_a: DVec3,
    pub front_b: DVec3,
    pub is_column: bool,
}

/// Groups unique block vertices into view-space columns in Ortho views (`<= 1.0 HU` tolerance),
/// sorted front-to-back along the camera forward axis. Returns individual non-columns in 3D.
pub fn vertex_columns_in_view(camera: &Camera, block: &Block) -> Vec<VertexColumn> {
    let Ok((verts, _)) = block.unique_vertices_and_edges() else {
        return Vec::new();
    };
    if !camera.kind.is_ortho() {
        return verts
            .into_iter()
            .enumerate()
            .map(|(idx, pt)| VertexColumn {
                indices: vec![idx],
                points: vec![pt],
                front_point: pt,
                is_column: false,
            })
            .collect();
    }

    struct VertexItem {
        idx: usize,
        pt: DVec3,
        depth: f64,
    }

    let (fwd, right, up) = camera.basis();
    let mut groups: Vec<(DVec2, Vec<VertexItem>)> = Vec::new();
    for (idx, pt) in verts.into_iter().enumerate() {
        let rel = pt - camera.position;
        let p2 = DVec2::new(rel.dot(right), rel.dot(up));
        let depth = rel.dot(fwd);
        let item = VertexItem { idx, pt, depth };
        if let Some((_, members)) = groups
            .iter_mut()
            .find(|(rep, _)| p2.distance(*rep) <= COLUMN_MATCH_EPS_HU)
        {
            members.push(item);
        } else {
            groups.push((p2, vec![item]));
        }
    }

    groups
        .into_iter()
        .map(|(_, mut members)| {
            members.sort_by(|a, b| a.depth.total_cmp(&b.depth).then_with(|| a.idx.cmp(&b.idx)));
            let indices: Vec<usize> = members.iter().map(|m| m.idx).collect();
            let points: Vec<DVec3> = members.iter().map(|m| m.pt).collect();
            let front_point = points[0];
            let is_column = indices.len() >= 2;
            VertexColumn {
                indices,
                points,
                front_point,
                is_column,
            }
        })
        .collect()
}

/// Groups unique block edges into view-space columns in Ortho views (`<= 1.0 HU` unordered
/// endpoint match), sorted front-to-back by midpoint depth. End-on edges parallel to the Ortho
/// view ray also set `is_column = true`. Returns individual non-columns in `Perspective3D`.
pub fn edge_columns_in_view(camera: &Camera, block: &Block) -> Vec<EdgeColumn> {
    let Ok((verts, edges)) = block.unique_vertices_and_edges() else {
        return Vec::new();
    };
    if !camera.kind.is_ortho() {
        return edges
            .into_iter()
            .enumerate()
            .map(|(edge_idx, (a, b))| {
                let pa = verts[a];
                let pb = verts[b];
                EdgeColumn {
                    edge_indices: vec![edge_idx],
                    endpoints: vec![pa, pb],
                    front_a: pa,
                    front_b: pb,
                    is_column: false,
                }
            })
            .collect();
    }

    let (fwd, right, up) = camera.basis();
    let project_2d = |pt: DVec3| {
        let rel = pt - camera.position;
        DVec2::new(rel.dot(right), rel.dot(up))
    };

    struct EdgeItem {
        edge_idx: usize,
        va: usize,
        vb: usize,
        pa: DVec3,
        pb: DVec3,
        depth: f64,
    }

    let mut groups: Vec<(DVec2, DVec2, Vec<EdgeItem>)> = Vec::new();
    for (edge_idx, (va, vb)) in edges.into_iter().enumerate() {
        let pa = verts[va];
        let pb = verts[vb];
        let a2 = project_2d(pa);
        let b2 = project_2d(pb);
        let depth = ((pa + pb) * 0.5 - camera.position).dot(fwd);
        let item = EdgeItem {
            edge_idx,
            va,
            vb,
            pa,
            pb,
            depth,
        };
        if let Some((_, _, members)) = groups.iter_mut().find(|(ga, gb, _)| {
            (a2.distance(*ga) <= COLUMN_MATCH_EPS_HU && b2.distance(*gb) <= COLUMN_MATCH_EPS_HU)
                || (a2.distance(*gb) <= COLUMN_MATCH_EPS_HU
                    && b2.distance(*ga) <= COLUMN_MATCH_EPS_HU)
        }) {
            members.push(item);
        } else {
            groups.push((a2, b2, vec![item]));
        }
    }

    groups
        .into_iter()
        .map(|(_, _, mut members)| {
            members.sort_by(|a, b| {
                a.depth
                    .total_cmp(&b.depth)
                    .then_with(|| a.edge_idx.cmp(&b.edge_idx))
            });
            let front_a = members[0].pa;
            let front_b = members[0].pb;
            let edge_indices: Vec<usize> = members.iter().map(|m| m.edge_idx).collect();
            let mut seen_verts = BTreeSet::new();
            let mut endpoints = Vec::new();
            let mut any_end_on = false;
            for m in &members {
                if (m.pa - m.pb).cross(fwd).length() < COLUMN_MATCH_EPS_HU {
                    any_end_on = true;
                }
                if seen_verts.insert(m.va) {
                    endpoints.push(m.pa);
                }
                if seen_verts.insert(m.vb) {
                    endpoints.push(m.pb);
                }
            }
            let is_column = edge_indices.len() >= 2 || any_end_on;
            EdgeColumn {
                edge_indices,
                endpoints,
                front_a,
                front_b,
                is_column,
            }
        })
        .collect()
}

/// Screen-space hit-test (`<= 13.0 px`) against block vertex columns. When `single_only` is
/// `true`, returns only the front-most single vertex (`indices[..1]`, `points[..1]`).
pub fn pick_block_vertex_column_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    block: &Block,
    single_only: bool,
) -> Option<VertexColumn> {
    let cur = cursor_px(norm, aspect, pane_h_px);
    let mut best: Option<(VertexColumn, f64, f64)> = None;
    for col in vertex_columns_in_view(camera, block) {
        let Some((px, depth)) = world_to_px(camera, col.front_point, aspect, pane_h_px) else {
            continue;
        };
        let px_dist = cur.distance(px);
        if px_dist <= COLUMN_PICK_TOL_PX
            && best.as_ref().is_none_or(|(_, bd, bdepth)| {
                px_dist + 3.0 < *bd || ((px_dist - *bd).abs() <= 3.0 && depth < *bdepth)
            })
        {
            best = Some((col, px_dist, depth));
        }
    }
    let mut winner = best?.0;
    if single_only && winner.indices.len() > 1 {
        winner.indices.truncate(1);
        winner.points.truncate(1);
        winner.is_column = false;
    }
    Some(winner)
}

/// Screen-space hit-test (`<= 13.0 px`) against edge-column midpoints, with segment fallback for
/// long edges. When `single_only` is `true`, returns only the front-most edge.
pub fn pick_block_edge_column_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    block: &Block,
    single_only: bool,
) -> Option<EdgeColumn> {
    let cur = cursor_px(norm, aspect, pane_h_px);
    let mut best_mid: Option<(EdgeColumn, f64, f64)> = None;
    let mut best_seg: Option<(EdgeColumn, f64, f64)> = None;

    for col in edge_columns_in_view(camera, block) {
        let mid = (col.front_a + col.front_b) * 0.5;
        if let Some((mid_px, mid_depth)) = world_to_px(camera, mid, aspect, pane_h_px) {
            let mid_dist = cur.distance(mid_px);
            if mid_dist <= COLUMN_PICK_TOL_PX
                && best_mid.as_ref().is_none_or(|(_, bd, bdepth)| {
                    mid_dist + 3.0 < *bd || ((mid_dist - *bd).abs() <= 3.0 && mid_depth < *bdepth)
                })
            {
                best_mid = Some((col.clone(), mid_dist, mid_depth));
            }
        }
        if let (Some((pa_px, dep_a)), Some((pb_px, dep_b))) = (
            world_to_px(camera, col.front_a, aspect, pane_h_px),
            world_to_px(camera, col.front_b, aspect, pane_h_px),
        ) {
            let seg_dist = point_segment_dist_2d(cur, pa_px, pb_px);
            let seg_depth = (dep_a + dep_b) * 0.5;
            if seg_dist <= COLUMN_PICK_TOL_PX
                && best_seg.as_ref().is_none_or(|(_, bd, bdepth)| {
                    seg_dist + 3.0 < *bd || ((seg_dist - *bd).abs() <= 3.0 && seg_depth < *bdepth)
                })
            {
                best_seg = Some((col, seg_dist, seg_depth));
            }
        }
    }

    let mut winner = best_mid.or(best_seg)?.0;
    if single_only {
        winner.edge_indices.truncate(1);
        winner.endpoints = vec![winner.front_a, winner.front_b];
        winner.is_column = false;
    }
    Some(winner)
}

/// Screen-space hit-test (`<= 11.0 px`) against the compact 3D sub-element mini-axis triad
/// (`SubAxisX`, `SubAxisY`, `SubAxisZ`, length `r * 0.68`), skipping view-collinear axes.
pub fn pick_sub_axis_gizmo_in_view(
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    pane_h_px: f64,
    anchor: DVec3,
    radius: f64,
) -> Option<GizmoHandle> {
    let r = radius.clamp(14.0, 2400.0);
    let cur = cursor_px(norm, aspect, pane_h_px);
    let ray_dir = view_ray_dir_to(camera, anchor);
    let mut best: Option<(GizmoHandle, f64, f64)> = None;

    for (handle, dir) in [
        (GizmoHandle::SubAxisX, DVec3::X),
        (GizmoHandle::SubAxisY, DVec3::Y),
        (GizmoHandle::SubAxisZ, DVec3::Z),
    ] {
        if ray_dir.dot(dir).abs() > COLLINEAR_AXIS_COS {
            continue;
        }
        let Some((p0, _)) = world_to_px(
            camera,
            anchor + dir * (r * SUB_AXIS_START_FRAC),
            aspect,
            pane_h_px,
        ) else {
            continue;
        };
        let Some((p1, depth)) = world_to_px(
            camera,
            anchor + dir * (r * SUB_AXIS_END_FRAC),
            aspect,
            pane_h_px,
        ) else {
            continue;
        };
        let dist = point_segment_dist_2d(cur, p0, p1);
        if dist <= SUB_AXIS_PICK_TOL_PX
            && best.is_none_or(|(_, bd, bdepth)| {
                dist + 2.5 < bd || ((dist - bd).abs() <= 2.5 && depth < bdepth)
            })
        {
            best = Some((handle, dist, depth));
        }
    }

    best.map(|(h, _, _)| h)
}

/// Resolves EITHER a single selected world block OR a single selected brush entity's block
/// (preferring a matching ID in `selection.selected_blocks` if present, else `&entity.blocks[0]`).
pub fn find_selected_editable_block<'a>(
    map: &'a Map,
    selection: &SelectionState,
) -> Option<&'a Block> {
    if selection.selected_entities.is_empty() {
        if selection.selected_blocks.len() != 1 {
            return None;
        }
        let bid = selection.selected_blocks.iter().next()?;
        return map.blocks.iter().find(|b| &b.id == bid).or_else(|| {
            map.entities
                .iter()
                .filter(|e| e.is_brush_entity())
                .flat_map(|e| &e.blocks)
                .find(|b| &b.id == bid)
        });
    }
    if selection.selected_entities.len() != 1 {
        return None;
    }
    let eid = selection.selected_entities.iter().next()?;
    let entity = map.entities.iter().find(|e| &e.id == eid)?;
    if !entity.is_brush_entity() || entity.blocks.is_empty() {
        return None;
    }
    if selection.selected_blocks.is_empty() {
        return entity.blocks.first();
    }
    if selection.selected_blocks.len() == 1 {
        let bid = selection.selected_blocks.iter().next()?;
        return entity.blocks.iter().find(|b| &b.id == bid);
    }
    None
}
