//! Pure-`f64` Safe-CSG (`Hollow`, `Opening Stamp`, `Convex Merge`), thickness validation, and
//! Structural-Grid verification (`Paket 4.1a`).
//!
//! Every emitted solid is verified closed-manifold, strictly convex, and `>= 1.0 HU` thick along
//! every face normal so VBSP never receives micro-slivers or inverted polyhedra.

use std::collections::BTreeSet;

use glam::DVec3;

use crate::deform::{compute_convex_hull_planes, inherit_face_for_plane, intern_vertex};
use crate::error::GeometryError;
use crate::geometry::{BlockMetrics, Plane};
use crate::model::{Block, Face};

/// Minimum allowed thickness (HU) for every CSG-produced convex solid along every face normal.
pub const MIN_CSG_SOLID_THICKNESS_HU: f64 = 1.0;

const COPLANAR_DUST_THICKNESS_HU: f64 = 1e-2;
const THICKNESS_EPS: f64 = 1e-4;
const VERTEX_MERGE_EPS: f64 = 0.1;
const MAX_HULL_VERTICES: usize = 64;
const GRID_TOL_HU: f64 = 0.25;

/// Returns `true` when any face of `block` carries Source displacement data.
pub fn block_has_displacement(block: &Block) -> bool {
    block.faces.iter().any(|f| f.displacement.is_some())
}

/// Computes the minimum thickness (HU) of a convex block across every surviving face normal
/// (and its AABB axes), detecting thin rotated/oblique micro-slivers accurately.
pub fn block_min_thickness_hu(block: &Block) -> Result<f64, GeometryError> {
    let rec = block.reconstruct()?;
    let (verts, _) = block.unique_vertices_and_edges()?;
    if verts.len() < 4 {
        return Err(GeometryError::UnboundedOrEmpty);
    }
    let mut min_t = rec.bounds.size().min_element();
    for rf in &rec.faces {
        let n = rf.normal_out.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &verts {
            let p = v.dot(n);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let span = hi - lo;
        if span.is_finite() {
            min_t = min_t.min(span);
        }
    }
    Ok(min_t)
}

/// Validates that `block` is closed, strictly convex, and `>= 1.0 HU` thick along every face.
pub fn validate_csg_solid(block: &Block) -> Result<BlockMetrics, GeometryError> {
    let metrics = block.validate()?;
    if metrics.is_micro {
        return Err(GeometryError::MicroSolid);
    }
    let min_t = block_min_thickness_hu(block)?;
    if !min_t.is_finite() || min_t < MIN_CSG_SOLID_THICKNESS_HU - THICKNESS_EPS {
        return Err(GeometryError::MicroSolid);
    }
    Ok(metrics)
}

/// Returns `true` when every reconstructed corner vertex of `block` aligns to `grid_hu`
/// (within `0.25 HU`). Always returns `true` when `grid_hu == 0`.
pub fn is_block_on_structural_grid(block: &Block, grid_hu: u32) -> bool {
    if grid_hu == 0 {
        return true;
    }
    let Ok((verts, _)) = block.unique_vertices_and_edges() else {
        return false;
    };
    let step = f64::from(grid_hu);
    verts.iter().all(|v| {
        let dx = (v.x - (v.x / step).round() * step).abs();
        let dy = (v.y - (v.y / step).round() * step).abs();
        let dz = (v.z - (v.z / step).round() * step).abs();
        dx <= GRID_TOL_HU && dy <= GRID_TOL_HU && dz <= GRID_TOL_HU
    })
}

/// Safe-CSG Hollow: converts any convex block into disjoint, watertight, `>= 1 HU` convex walls.
///
/// - Positive `wall_thickness`: hollows inward (outer bounds stay identical).
/// - Negative `wall_thickness`: builds an outward shell wrapping around the original interior box.
pub fn hollow_block(block: &Block, wall_thickness: f64) -> Result<Vec<Block>, GeometryError> {
    if block_has_displacement(block) {
        return Err(GeometryError::DegenerateBounds);
    }
    if !wall_thickness.is_finite()
        || wall_thickness.abs() < MIN_CSG_SOLID_THICKNESS_HU - THICKNESS_EPS
    {
        return Err(GeometryError::MicroSolid);
    }
    validate_csg_solid(block)?;

    let (outer, inner_planes) = if wall_thickness > 0.0 {
        let mut inner_test = block.clone();
        inner_test.clear_vmf_ids();
        for f in &mut inner_test.faces {
            f.plane.distance -= wall_thickness;
        }
        validate_csg_solid(&inner_test)?;
        let planes: Vec<(Plane, Face)> = block
            .faces
            .iter()
            .map(|f| {
                let mut p = f.plane;
                p.distance -= wall_thickness;
                (p, f.clone())
            })
            .collect();
        let mut clean_outer = block.clone();
        clean_outer.clear_vmf_ids();
        (clean_outer, planes)
    } else {
        let expand = -wall_thickness;
        let mut expanded = block.clone();
        expanded.clear_vmf_ids();
        for f in &mut expanded.faces {
            f.plane.distance += expand;
        }
        validate_csg_solid(&expanded)?;
        let planes: Vec<(Plane, Face)> = block.faces.iter().map(|f| (f.plane, f.clone())).collect();
        (expanded, planes)
    };

    // Order Z planes first (full-footprint floor/ceiling), then X, then Y, then oblique.
    let mut ordered = inner_planes;
    ordered.sort_by(|(pa, _), (pb, _)| {
        plane_axis_priority(pa.normal)
            .cmp(&plane_axis_priority(pb.normal))
            .then_with(|| pa.normal.z.total_cmp(&pb.normal.z))
            .then_with(|| pa.normal.x.total_cmp(&pb.normal.x))
            .then_with(|| pa.normal.y.total_cmp(&pb.normal.y))
    });

    let mut remaining = outer;
    let mut walls = Vec::with_capacity(ordered.len());

    for (inner_plane, template_face) in ordered {
        let inverted = Plane {
            normal: -inner_plane.normal,
            distance: -inner_plane.distance,
        };
        match clip_block_checked(
            &remaining,
            inverted,
            &template_face.material,
            Some(&template_face),
        ) {
            ClipPiece::Valid(wall) => walls.push(*wall),
            ClipPiece::MicroSliver => return Err(GeometryError::MicroSolid),
            ClipPiece::Empty => {}
        }
        match clip_block_raw(
            &remaining,
            inner_plane,
            &template_face.material,
            Some(&template_face),
        ) {
            Some(next_rem) => remaining = next_rem,
            None => break,
        }
    }

    if walls.is_empty() {
        return Err(GeometryError::UnboundedOrEmpty);
    }
    for w in &walls {
        validate_csg_solid(w)?;
    }
    Ok(walls)
}

/// Safe-CSG Opening Stamp (`wall \ cutter`): punches a convex doorway, window, or gate through
/// `wall` into minimal watertight convex solids, rejecting any `< 1 HU` micro-sliver atomically.
pub fn stamp_opening(
    wall: &Block,
    cutter: &Block,
    cap_material: Option<&str>,
) -> Result<Vec<Block>, GeometryError> {
    if block_has_displacement(wall) {
        return Err(GeometryError::DegenerateBounds);
    }
    validate_csg_solid(wall)?;
    cutter.validate()?;

    let wall_bb = wall.bounds()?;
    let cut_bb = cutter.bounds()?;
    if !aabbs_strictly_overlap(wall_bb.min, wall_bb.max, cut_bb.min, cut_bb.max) {
        return Ok(vec![wall.clone()]);
    }

    let mut inter = wall.clone();
    inter.clear_vmf_ids();
    let fallback_mat = cap_material
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| wall.faces.first().map(|f| f.material.as_str()))
        .unwrap_or("DEV/DEV_MEASUREWALL01A");
    for cf in &cutter.faces {
        match clip_block_raw(&inter, cf.plane, fallback_mat, None) {
            Some(next) => inter = next,
            None => return Ok(vec![wall.clone()]),
        }
    }
    if block_min_thickness_hu(&inter).unwrap_or(0.0) < COPLANAR_DUST_THICKNESS_HU {
        return Ok(vec![wall.clone()]);
    }

    let wall_size = wall_bb.size();
    let mut cut_planes: Vec<Plane> = cutter.faces.iter().map(|f| f.plane).collect();
    cut_planes.sort_by(|a, b| {
        let sa = cutter_plane_score(a.normal, wall_size);
        let sb = cutter_plane_score(b.normal, wall_size);
        sb.total_cmp(&sa)
            .then_with(|| a.normal.x.total_cmp(&b.normal.x))
            .then_with(|| a.normal.y.total_cmp(&b.normal.y))
            .then_with(|| a.normal.z.total_cmp(&b.normal.z))
    });

    let mut remaining = wall.clone();
    remaining.clear_vmf_ids();
    let mut pieces = Vec::new();

    for cp in cut_planes {
        let outside_plane = Plane {
            normal: -cp.normal,
            distance: -cp.distance,
        };
        let template = wall.faces.iter().max_by(|a, b| {
            a.plane
                .normal
                .dot(outside_plane.normal)
                .total_cmp(&b.plane.normal.dot(outside_plane.normal))
        });
        let mat = cap_material
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| template.map(|f| f.material.as_str()))
            .unwrap_or(fallback_mat);

        match clip_block_checked(&remaining, outside_plane, mat, template) {
            ClipPiece::Valid(piece) => pieces.push(*piece),
            ClipPiece::MicroSliver => return Err(GeometryError::MicroSolid),
            ClipPiece::Empty => {}
        }

        match clip_block_raw(&remaining, cp, mat, template) {
            Some(next_rem) => remaining = next_rem,
            None => break,
        }
    }

    if pieces.is_empty() {
        return Err(GeometryError::UnboundedOrEmpty);
    }

    let merged = greedy_convex_merge_pieces(pieces);
    for piece in &merged {
        validate_csg_solid(piece)?;
    }
    Ok(merged)
}

/// Safe-CSG Convex Merge: combines 2+ convex blocks into one single convex solid **only** when
/// their exact geometric union is strictly convex (zero L-shape concavities or gaps).
pub fn convex_merge_blocks(blocks: &[Block]) -> Result<Block, GeometryError> {
    if blocks.len() < 2 {
        return Err(GeometryError::DegenerateBounds);
    }
    let mut all_verts = Vec::new();
    let mut all_faces = Vec::new();
    for blk in blocks {
        if block_has_displacement(blk) {
            return Err(GeometryError::DegenerateBounds);
        }
        validate_csg_solid(blk)?;
        let (verts, _) = blk.unique_vertices_and_edges()?;
        for pt in verts {
            let _ = intern_vertex(&mut all_verts, pt, VERTEX_MERGE_EPS);
        }
        all_faces.extend(blk.faces.iter().cloned());
    }
    if all_verts.len() < 4 || all_verts.len() > MAX_HULL_VERTICES {
        return Err(GeometryError::DegenerateBounds);
    }

    let hull_planes = compute_convex_hull_planes(&all_verts)?;
    if hull_planes.len() < 4 {
        return Err(GeometryError::UnboundedOrEmpty);
    }
    let centroid = all_verts.iter().copied().sum::<DVec3>() / (all_verts.len() as f64);
    let mut claimed = vec![false; all_faces.len()];
    let new_faces: Vec<Face> = hull_planes
        .into_iter()
        .map(|plane| {
            let mut face = inherit_face_for_plane(plane, centroid, &all_faces, &mut claimed);
            face.vmf_side_id = None;
            face
        })
        .collect();

    let mut candidate = blocks[0].clone();
    candidate.clear_vmf_ids();
    candidate.faces = new_faces;
    let hull_metrics = validate_csg_solid(&candidate)?;

    let union_vol = exact_convex_union_volume(blocks)?;
    let vol_tol = (0.5_f64).max(1e-4 * hull_metrics.volume);
    if hull_metrics.volume > union_vol + vol_tol {
        return Err(GeometryError::NonConvex {
            max_concavity_hu: (hull_metrics.volume - union_vol).cbrt(),
        });
    }

    Ok(candidate)
}

enum ClipPiece {
    Valid(Box<Block>),
    MicroSliver,
    Empty,
}

fn clip_block_raw(
    block: &Block,
    plane: Plane,
    cap_material: &str,
    template: Option<&Face>,
) -> Option<Block> {
    if !plane.normal.is_finite() || !plane.distance.is_finite() {
        return None;
    }
    let len = plane.normal.length();
    if !len.is_finite() || len < 1e-7 {
        return None;
    }
    let norm_plane = Plane {
        normal: plane.normal / len,
        distance: plane.distance / len,
    };
    let mut candidate = block.clone();
    candidate.clear_vmf_ids();
    let mut cap_face = Face::new(norm_plane, cap_material);
    if let Some(src) = template {
        cap_face.u_axis.scale = src.u_axis.scale;
        cap_face.v_axis.scale = src.v_axis.scale;
        cap_face.lightmap_scale = src.lightmap_scale;
        cap_face.smoothing_groups = src.smoothing_groups;
    }
    candidate.faces.push(cap_face);

    let rec = candidate.reconstruct().ok()?;
    let surviving: BTreeSet<usize> = rec.faces.iter().map(|f| f.face_index).collect();
    let mut pruned = Vec::with_capacity(surviving.len());
    for (idx, face) in candidate.faces.into_iter().enumerate() {
        if surviving.contains(&idx) {
            pruned.push(face);
        }
    }
    candidate.faces = pruned;
    (candidate.faces.len() >= 4).then_some(candidate)
}

fn clip_block_checked(
    block: &Block,
    plane: Plane,
    cap_material: &str,
    template: Option<&Face>,
) -> ClipPiece {
    let Some(piece) = clip_block_raw(block, plane, cap_material, template) else {
        return ClipPiece::Empty;
    };
    let Ok(min_t) = block_min_thickness_hu(&piece) else {
        return ClipPiece::Empty;
    };
    if min_t < COPLANAR_DUST_THICKNESS_HU {
        return ClipPiece::Empty;
    }
    if min_t < MIN_CSG_SOLID_THICKNESS_HU - THICKNESS_EPS {
        return ClipPiece::MicroSliver;
    }
    match piece.validate() {
        Ok(m) if !m.is_micro => ClipPiece::Valid(Box::new(piece)),
        _ => ClipPiece::MicroSliver,
    }
}

fn exact_convex_union_volume(blocks: &[Block]) -> Result<f64, GeometryError> {
    let mut disjoint: Vec<Block> = Vec::new();
    for blk in blocks {
        let mut fragments = vec![blk.clone()];
        for prev in &disjoint {
            let mut next_frags = Vec::new();
            for frag in fragments {
                subtract_raw_pieces(&frag, prev, &mut next_frags);
            }
            fragments = next_frags;
            if fragments.is_empty() {
                break;
            }
        }
        disjoint.extend(fragments);
    }
    let mut total = 0.0f64;
    for piece in &disjoint {
        if let Ok(rec) = piece.reconstruct() {
            total += rec.volume;
        }
    }
    Ok(total)
}

fn subtract_raw_pieces(subject: &Block, cutter: &Block, out: &mut Vec<Block>) {
    let (Ok(sbb), Ok(cbb)) = (subject.bounds(), cutter.bounds()) else {
        return;
    };
    if !aabbs_strictly_overlap(sbb.min, sbb.max, cbb.min, cbb.max) {
        out.push(subject.clone());
        return;
    }
    let mut rem = subject.clone();
    let mut emitted = Vec::new();
    for cf in &cutter.faces {
        let inv = Plane {
            normal: -cf.plane.normal,
            distance: -cf.plane.distance,
        };
        if let Some(piece) = clip_block_raw(&rem, inv, "TOOLS/TOOLSNODRAW", None)
            && block_min_thickness_hu(&piece).unwrap_or(0.0) >= COPLANAR_DUST_THICKNESS_HU
        {
            emitted.push(piece);
        }
        match clip_block_raw(&rem, cf.plane, "TOOLS/TOOLSNODRAW", None) {
            Some(next) => rem = next,
            None => {
                out.push(subject.clone());
                return;
            }
        }
    }
    out.extend(emitted);
}

fn greedy_convex_merge_pieces(mut pieces: Vec<Block>) -> Vec<Block> {
    let mut changed = true;
    while changed && pieces.len() >= 2 {
        changed = false;
        'outer: for i in 0..pieces.len() {
            for j in (i + 1)..pieces.len() {
                if let Ok(merged) = convex_merge_blocks(&[pieces[i].clone(), pieces[j].clone()]) {
                    pieces.remove(j);
                    pieces[i] = merged;
                    changed = true;
                    break 'outer;
                }
            }
        }
    }
    pieces
}

fn plane_axis_priority(n: DVec3) -> u8 {
    let a = n.abs();
    if a.z > 0.99 {
        0
    } else if a.x > 0.99 {
        1
    } else if a.y > 0.99 {
        2
    } else {
        3
    }
}

fn cutter_plane_score(n: DVec3, wall_size: DVec3) -> f64 {
    let a = n.abs();
    let axial_bonus = if a.max_element() > 0.99 {
        100_000.0
    } else {
        0.0
    };
    axial_bonus + a.x * wall_size.x + a.y * wall_size.y + a.z * wall_size.z * 0.5
}

fn aabbs_strictly_overlap(a_min: DVec3, a_max: DVec3, b_min: DVec3, b_max: DVec3) -> bool {
    let eps = COPLANAR_DUST_THICKNESS_HU;
    a_max.x > b_min.x + eps
        && b_max.x > a_min.x + eps
        && a_max.y > b_min.y + eps
        && b_max.y > a_min.y + eps
        && a_max.z > b_min.z + eps
        && b_max.z > a_min.z + eps
}
