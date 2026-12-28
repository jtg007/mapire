//! Gives area portals and occluders their brushes back.
//!
//! The compiler keeps only the outline of both. A portal brush lies among the blocks of the world
//! without a hint to its entity; an occluder brush is gone and is rebuilt from its outline.

use glam::DVec3;
use omni_map::{Block, Face, Map, Plane};

use crate::bsp_decompile_geom::newell_normal;
use crate::bsp_decompile_lumps::{
    BspPlane, CONTENTS_AREAPORTAL, LUMP_AREAPORTALS, LUMP_OCCLUSION, LUMP_PORTAL_CORNERS,
    ParsedBspLumps, r_f32, raw_lump_slice, read_i32, read_u16,
};
use crate::bsp_pak::BspLumpDirEntry;

/// Outline of an area portal or of one side of an occluder.
#[derive(Debug, Clone)]
pub(crate) struct BspSightPolygon {
    /// Number of the portal or occluder, which the entity names too.
    pub owner: usize,
    pub normal: DVec3,
    pub points: Vec<DVec3>,
}

const PORTAL_MATERIAL: &str = "TOOLS/TOOLSAREAPORTAL";
const OCCLUDER_MATERIAL: &str = "TOOLS/TOOLSOCCLUDER";
const NODRAW: &str = "TOOLS/TOOLSNODRAW";
const REBUILT_DEPTH_HU: f64 = 8.0;

/// `true` for a brush that only cuts the map into areas and belongs to a portal entity.
pub(crate) fn is_portal_brush(contents: u32) -> bool {
    (contents & CONTENTS_AREAPORTAL) != 0
}

/// Fills portal and occluder entities of `map`. `portal_blocks` are the portal brushes that were
/// found in the world. Entities nothing is left of are removed, because they stop the compiler.
pub(crate) fn restore_sight_blockers(
    map: &mut Map,
    lumps: &ParsedBspLumps,
    mut portal_blocks: Vec<Block>,
    next_side_id: &mut u64,
    warnings: &mut Vec<String>,
) {
    let mut lost = 0usize;
    map.entities.retain_mut(|ent| {
        let class = ent.classname.to_ascii_lowercase();
        let is_portal = matches!(class.as_str(), "func_areaportal" | "func_areaportalwindow");
        if !is_portal && class != "func_occluder" {
            return true;
        }
        let key = if is_portal {
            "portalnumber"
        } else {
            "occludernumber"
        };
        let number = ent
            .properties
            .remove(key)
            .and_then(|n| n.trim().parse().ok());
        if ent.properties.get("model").is_some_and(|m| m.is_empty()) {
            ent.properties.remove("model");
        }
        if !ent.blocks.is_empty() {
            return true;
        }
        let outlines = if is_portal {
            &lumps.portals
        } else {
            &lumps.occluders
        };
        let mut own = outlines.iter().filter(|o| Some(o.owner) == number);
        if is_portal {
            let Some(outline) = own.next() else {
                lost += 1;
                return false;
            };
            if let Some(found) = nearest_block(&portal_blocks, &outline.points) {
                ent.blocks.push(portal_blocks.remove(found));
            } else {
                let id = format!("{}_portal", ent.id);
                ent.blocks.extend(slab(
                    id,
                    outline,
                    PORTAL_MATERIAL,
                    PORTAL_MATERIAL,
                    next_side_id,
                ));
            }
        } else {
            let id = ent.id.clone();
            ent.blocks
                .extend(own.enumerate().filter_map(|(i, outline)| {
                    let id = format!("{id}_occluder_{i}");
                    slab(id, outline, OCCLUDER_MATERIAL, NODRAW, next_side_id)
                }));
        }
        lost += usize::from(ent.blocks.is_empty());
        !ent.blocks.is_empty()
    });
    if lost > 0 {
        warnings.push(format!(
            "{lost} area portal(s) or occluder(s) could not be restored and are left out."
        ));
    }
}

/// The block that surrounds the middle of `outline`, the closest one if several do.
fn nearest_block(blocks: &[Block], outline: &[DVec3]) -> Option<usize> {
    let middle = outline.iter().sum::<DVec3>() / outline.len().max(1) as f64;
    let distance = |block: &Block| {
        let bounds = block.reconstruct().ok()?.bounds;
        let (min, max) = (bounds.min - DVec3::ONE, bounds.max + DVec3::ONE);
        let inside = middle.cmpge(min).all() && middle.cmple(max).all();
        inside.then(|| middle.distance_squared((min + max) * 0.5))
    };
    let candidates = blocks.iter().enumerate();
    candidates
        .filter_map(|(i, b)| Some((i, distance(b)?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// A thin block whose front is `outline`.
fn slab(
    id: String,
    outline: &BspSightPolygon,
    front: &str,
    others: &str,
    next_side_id: &mut u64,
) -> Option<Block> {
    let mut points = outline.points.clone();
    let normal = outline.normal.normalize_or_zero();
    if points.len() < 3 || normal.length_squared() < 0.5 || !points.iter().all(|p| p.is_finite()) {
        return None;
    }
    if newell_normal(&points).dot(normal) < 0.0 {
        points.reverse();
    }
    let mut planes = vec![(normal, points[0], front)];
    for (i, &point) in points.iter().enumerate() {
        let edge = points[(i + 1) % points.len()] - point;
        let side = edge.cross(normal).normalize_or_zero();
        let known = planes.iter().any(|(n, _, _)| n.dot(side) > 0.9999);
        if side.length_squared() > 0.5 && !known {
            planes.push((side, point, others));
        }
    }
    planes.push((-normal, points[0] - normal * REBUILT_DEPTH_HU, others));
    let mut faces = Vec::with_capacity(planes.len());
    for (normal, point, material) in planes {
        let plane = Plane::from_normal_distance(normal, normal.dot(point)).ok()?;
        let mut face = Face::new(plane, material);
        face.vmf_side_id = Some(*next_side_id);
        *next_side_id += 1;
        faces.push(face);
    }
    let block = Block {
        id,
        name: None,
        faces,
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    block.reconstruct().is_ok().then_some(block)
}

pub(crate) fn parse_portals(
    data: &[u8],
    lumps: &[BspLumpDirEntry],
    planes: &[BspPlane],
) -> Vec<BspSightPolygon> {
    let part = |index: usize| raw_lump_slice(data, lumps[index], "portals").unwrap_or(&[]);
    let corners: Vec<DVec3> = part(LUMP_PORTAL_CORNERS)
        .chunks_exact(12)
        .map(|b| DVec3::from([0, 4, 8].map(|at| f64::from(r_f32(b, at)))))
        .collect();
    let read = |b: &[u8]| {
        let (first, count) = (usize::from(read_u16(b, 4)), usize::from(read_u16(b, 6)));
        Some(BspSightPolygon {
            owner: usize::from(read_u16(b, 0)),
            normal: planes.get(usize::try_from(read_i32(b, 8)).ok()?)?.normal,
            points: corners.get(first..first + count)?.to_vec(),
        })
    };
    let records = part(LUMP_AREAPORTALS).chunks_exact(12);
    records
        .filter_map(read)
        .filter(|p| p.points.len() >= 3)
        .collect()
}

pub(crate) fn parse_occluders(
    data: &[u8],
    lumps: &[BspLumpDirEntry],
    planes: &[BspPlane],
    vertexes: &[DVec3],
) -> Vec<BspSightPolygon> {
    let raw = raw_lump_slice(data, lumps[LUMP_OCCLUSION], "occluders").unwrap_or(&[]);
    // Three lists follow each other, each with its length in front.
    let list = |at: usize, record: usize| -> Option<(&[u8], usize)> {
        let count = usize::try_from(read_i32(raw.get(at..at + 4)?, 0)).ok()?;
        let end = (at + 4).checked_add(count.checked_mul(record)?)?;
        Some((raw.get(at + 4..end)?, end))
    };
    let read = || {
        let (occluders, end) = list(0, 40)?;
        let (sides, end) = list(end, 12)?;
        let (corners, _) = list(end, 4)?;
        let corner = |i: usize| {
            let index = usize::try_from(read_i32(corners.get(i * 4..i * 4 + 4)?, 0)).ok()?;
            vertexes.get(index).copied()
        };
        let mut out = Vec::new();
        for (owner, o) in occluders.chunks_exact(40).enumerate() {
            let first = usize::try_from(read_i32(o, 4)).ok()?;
            let count = usize::try_from(read_i32(o, 8)).ok()?;
            for side in sides.chunks_exact(12).skip(first).take(count) {
                let start = usize::try_from(read_i32(side, 0)).ok()?;
                let len = usize::try_from(read_i32(side, 4)).ok()?.min(64);
                let plane = usize::try_from(read_i32(side, 8)).ok()?;
                out.push(BspSightPolygon {
                    owner,
                    normal: planes.get(plane)?.normal,
                    points: (start..start + len).map(corner).collect::<Option<_>>()?,
                });
            }
        }
        Some(out)
    };
    read().unwrap_or_default()
}
