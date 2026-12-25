//! Pure-Rust 3D spatial raycast & surface sampler (`Paket 8.1`).
//!
//! Queries world brushes, brush entities, exact triangulated Power-2/3/4 displacements, water
//! volumes, and rotated/scaled `prop_static` / `prop_dynamic` `.phy` convex hulls (`glam`/`libm`).

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::collision_sat::points_aabb;
use crate::csg::block_has_displacement;
use crate::disp_qhull::cell_tris;
use crate::empires_rules::PhyModelHulls;
use crate::model::{Block, Entity, Map};
use crate::playtest_bvh_geom::{ray_hits_aabb, ray_hits_tri};
use crate::spatial_query_geom::{
    PROP_CLS, classify_ford, collect_water, hit_slope_deg, in_xy, is_skipped_shell,
    is_solid_brush_ent, map_z_span, orient_tri, resolve_prop_xform, xform_vert,
};

const HIT_T_MIN: f64 = 1e-4;
const INF_SLOPE_MAX: f64 = 45.0;
const VEH_SLOPE_MAX: f64 = 28.0;

/// Geometry category hit by [`raycast_map`] or [`sample_map_surface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialHitKind {
    Block,
    EntityBrush,
    Displacement,
    PropHull,
}

/// Closest exact 3D surface hit returned by [`raycast_map`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialHit {
    pub kind: SpatialHitKind,
    pub id: String,
    pub face_index: Option<usize>,
    pub material: Option<String>,
    pub classname: Option<String>,
    pub position: [f64; 3],
    pub normal: [f64; 3],
    pub distance_hu: f64,
    pub slope_deg: f64,
    pub walkable: bool,
    pub vehicle_passable: bool,
}

/// Vertical ground, water-ford, and ceiling-clearance sample at `(x, y)`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SurfaceSample {
    pub query_xy: [f64; 2],
    pub ground_z: Option<f64>,
    pub normal: Option<[f64; 3]>,
    pub slope_deg: Option<f64>,
    pub walkable: bool,
    pub vehicle_passable: bool,
    pub hit_id: Option<String>,
    pub hit_kind: Option<SpatialHitKind>,
    pub material: Option<String>,
    pub water_z: Option<f64>,
    pub water_depth_hu: Option<f64>,
    pub ford_class: Option<String>,
    pub ceiling_z: Option<f64>,
    pub clearance_hu: Option<f64>,
}

#[derive(Clone, Copy)]
struct Meta<'a>(
    SpatialHitKind,
    &'a str,
    Option<usize>,
    Option<&'a str>,
    Option<&'a str>,
);

struct RayCtx {
    orig: DVec3,
    dir: DVec3,
    include_tools: bool,
    best_t: f64,
    best: Option<SpatialHit>,
}

impl RayCtx {
    fn hit(&mut self, v0: DVec3, v1: DVec3, v2: DVec3, n: DVec3, m: Meta<'_>) {
        let denom = n.dot(self.dir);
        if m.0 == SpatialHitKind::Displacement {
            if denom.abs() < 1e-9 {
                return;
            }
        } else if denom >= -1e-9 {
            return;
        }
        let Some(t) = ray_hits_tri(self.orig, self.dir, v0, v1, v2, self.best_t) else {
            return;
        };
        if t < HIT_T_MIN {
            return;
        }
        self.best_t = t;
        let slope = hit_slope_deg(n);
        self.best = Some(SpatialHit {
            kind: m.0,
            id: m.1.to_owned(),
            face_index: m.2,
            material: m.3.map(str::to_owned),
            classname: m.4.map(str::to_owned),
            position: (self.orig + self.dir * t).to_array(),
            normal: n.to_array(),
            distance_hu: t,
            slope_deg: slope,
            walkable: n.z > 0.0 && slope <= INF_SLOPE_MAX,
            vehicle_passable: n.z > 0.0 && slope <= VEH_SLOPE_MAX,
        });
    }
}

/// Casts a deterministic 3D ray against world solids, exact displacements, brush entities, and
/// `prop_static` / `prop_dynamic` `.phy` convex hulls (`t` in `[1e-4, max_dist_hu]`).
pub fn raycast_map(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist_hu: f64,
    include_tools: bool,
) -> Result<Option<SpatialHit>, String> {
    let (orig, raw) = (DVec3::from_array(origin), DVec3::from_array(dir));
    if !orig.is_finite() || !raw.is_finite() || !max_dist_hu.is_finite() || max_dist_hu <= 0.0 {
        return Err("raycast requires finite origin/dir and max_dist_hu > 0".into());
    }
    let len = raw.length();
    if !len.is_finite() || len <= 1e-9 {
        return Err("raycast dir must be non-zero".into());
    }
    let mut rq = RayCtx {
        orig,
        dir: raw / len,
        include_tools,
        best_t: max_dist_hu,
        best: None,
    };
    for blk in &map.blocks {
        cast_block(&mut rq, blk, SpatialHitKind::Block, &blk.id, None);
    }
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if ent.is_brush_entity() && (include_tools || is_solid_brush_ent(&cls, ent)) {
            let cname = Some(ent.classname.as_str());
            for blk in &ent.blocks {
                cast_block(&mut rq, blk, SpatialHitKind::EntityBrush, &ent.id, cname);
            }
        } else if PROP_CLS.contains(&cls.as_str()) {
            cast_prop_hulls(&mut rq, ent, phy_hulls);
        }
    }
    Ok(rq.best)
}

/// Samples the floor at `(x, y)` from `start_z` (or `map_max_z + 256`), plus any water volume
/// above `ground_z` (Empires ford class) and overhead ceiling clearance.
pub fn sample_map_surface(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    x: f64,
    y: f64,
    start_z: Option<f64>,
) -> Result<SurfaceSample, String> {
    if !x.is_finite() || !y.is_finite() || start_z.is_some_and(|z| !z.is_finite()) {
        return Err("sample_map_surface coordinates must be finite".into());
    }
    let mut out = SurfaceSample {
        query_xy: [x, y],
        ..Default::default()
    };
    let Some((min_z, max_z)) = map_z_span(map, phy_hulls) else {
        return Ok(out);
    };
    let pz = start_z.unwrap_or(max_z + 256.0);
    let down = (pz - min_z + 512.0).max(1024.0);
    let ground = raycast_map(map, phy_hulls, [x, y, pz], [0.0, 0.0, -1.0], down, false)?;
    let (water, pt) = (collect_water(map), DVec2::new(x, y));
    let Some(hit) = ground else {
        out.water_z = water
            .iter()
            .filter(|w| w.0 <= pz && in_xy(pt, &w.2))
            .map(|w| w.1)
            .reduce(f64::max);
        return Ok(out);
    };
    let gz = hit.position[2];
    let up = (max_z - gz + 512.0).max(1024.0);
    let cz = raycast_map(map, phy_hulls, [x, y, gz + 2.0], [0.0, 0.0, 1.0], up, false)?
        .map(|c| c.position[2]);
    let wz = water
        .iter()
        .filter(|w| w.0 <= gz + 1e-3 && w.1 > gz + 1e-3 && in_xy(pt, &w.2))
        .map(|w| w.1)
        .reduce(f64::max);
    out.ground_z = Some(gz);
    out.normal = Some(hit.normal);
    out.slope_deg = Some(hit.slope_deg);
    out.walkable = hit.walkable;
    out.vehicle_passable = hit.vehicle_passable;
    out.hit_id = Some(hit.id);
    out.hit_kind = Some(hit.kind);
    out.material = hit.material;
    out.ceiling_z = cz;
    out.clearance_hu = cz.map(|c| c - gz);
    if let Some(w_z) = wz {
        let depth = (w_z - gz).max(0.0);
        out.water_z = Some(w_z);
        out.water_depth_hu = Some(depth);
        out.ford_class = Some(classify_ford(depth).into());
    }
    Ok(out)
}

fn cast_block(rq: &mut RayCtx, blk: &Block, kind: SpatialHitKind, id: &str, cls: Option<&str>) {
    let has_disp = block_has_displacement(blk);
    if blk.faces.is_empty() || (!has_disp && !rq.include_tools && is_skipped_shell(blk)) {
        return;
    }
    let Ok(rec) = blk.reconstruct() else { return };
    if has_disp {
        for rf in &rec.faces {
            let fi = rf.face_index;
            let Some(d) = blk.faces[fi].displacement.as_deref() else {
                continue;
            };
            let Some((pos, _)) = d.eval_world_positions(&rf.vertices, rf.normal_out) else {
                continue;
            };
            if pos.is_empty() || !ray_hits_aabb(rq.orig, rq.dir, points_aabb(&pos), rq.best_t) {
                continue;
            }
            let mat = Some(blk.faces[fi].material.as_str());
            let meta = Meta(SpatialHitKind::Displacement, id, Some(fi), mat, cls);
            let s = d.side();
            for r in 0..s.saturating_sub(1) {
                for c in 0..s.saturating_sub(1) {
                    for (i0, i1, i2) in cell_tris(r, c, s) {
                        if let Some((v1, v2, n)) =
                            orient_tri(pos[i0], pos[i1], pos[i2], rf.normal_out)
                        {
                            rq.hit(pos[i0], v1, v2, n, meta);
                        }
                    }
                }
            }
        }
        return;
    }
    if !ray_hits_aabb(rq.orig, rq.dir, rec.bounds, rq.best_t) {
        return;
    }
    for rf in &rec.faces {
        if rf.vertices.len() < 3 || rf.normal_out.dot(rq.dir) >= -1e-9 {
            continue;
        }
        let fi = rf.face_index;
        let meta = Meta(kind, id, Some(fi), Some(&blk.faces[fi].material), cls);
        for i in 1..(rf.vertices.len() - 1) {
            let (v1, v2) = (rf.vertices[i], rf.vertices[i + 1]);
            rq.hit(rf.vertices[0], v1, v2, rf.normal_out, meta);
        }
    }
}

fn cast_prop_hulls(rq: &mut RayCtx, ent: &Entity, phy_hulls: &BTreeMap<String, PhyModelHulls>) {
    let Some((phy, orig, rot, sc)) = resolve_prop_xform(ent, phy_hulls) else {
        return;
    };
    let meta = Meta(
        SpatialHitKind::PropHull,
        &ent.id,
        None,
        None,
        Some(&ent.classname),
    );
    for hull in &phy.hulls {
        let verts: Vec<DVec3> = hull
            .vertices
            .iter()
            .map(|&v| xform_vert(v, orig, rot, sc))
            .collect();
        if verts.len() < 3 || !verts.iter().all(|v| v.is_finite()) {
            continue;
        }
        if !ray_hits_aabb(rq.orig, rq.dir, points_aabb(&verts), rq.best_t) {
            continue;
        }
        let ctr = verts.iter().copied().fold(DVec3::ZERO, |a, b| a + b) / verts.len() as f64;
        for &[a, b, c] in &hull.triangles {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                verts.get(a as usize),
                verts.get(b as usize),
                verts.get(c as usize),
            ) else {
                continue;
            };
            if let Some((v1, v2, n)) = orient_tri(pa, pb, pc, pa - ctr) {
                rq.hit(pa, v1, v2, n, meta);
            }
        }
    }
}
