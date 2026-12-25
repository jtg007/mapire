//! Pure-Rust Playtest Collision World & AABB-BVH (`Paket 7.2`).
//!
//! Indexes solid worldspawn brushes, solid brush entities (skipping `open_door_ids` and non-solid
//! volumes), Power-2/3/4 displacements, water surfaces, and rotated/scaled `.phy` convex hulls.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::collision_sat::{SAT_EPS, aabb_overlaps};
use crate::disp_road_bench::slope_deg;
use crate::empires_rules::PhyModelHulls;
use crate::geometry::Aabb;
use crate::model::Map;
use crate::playtest_bvh_build::{
    BvhSource, MASK_BUILD_CURSOR, MASK_INFANTRY, MASK_VEHICLE, WorldBuilder,
};
use crate::playtest_bvh_geom::{
    BvhNode, BvhTri, SolidHull, WaterVolume, build_bvh_node, compute_world_bounds, obb_hits_tri,
    point_inside_hull, ray_hits_aabb, ray_hits_tri,
};

const WALKABLE_COS_45: f64 = core::f64::consts::FRAC_1_SQRT_2;
const VEHICLE_WALL_NZ_MAX: f64 = 0.65;

/// Collision query mask separating Infantry, Vehicle, and Commander Build Cursor traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollisionMask {
    Infantry,
    Vehicle,
    BuildCursor,
}

impl CollisionMask {
    #[inline]
    pub(crate) const fn bit(self) -> u8 {
        match self {
            Self::Infantry => MASK_INFANTRY,
            Self::Vehicle => MASK_VEHICLE,
            Self::BuildCursor => MASK_BUILD_CURSOR,
        }
    }
}

/// Closest triangle hit returned by [`PlaytestWorld::raycast`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestRayHit {
    pub t: f64,
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub source_id: String,
    pub is_door_or_prop: bool,
}

/// Vertical surface sample returned by [`PlaytestWorld::sample_ground`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlaytestGroundSample {
    pub z_hu: f64,
    pub normal: [f64; 3],
    pub slope_deg: f64,
    pub found: bool,
}

/// AABB-pruned triangle BVH powering playtest raycasts and ground sampling.
pub struct PlaytestBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

/// Pure-Rust playtest collision scene compiled from a [`Map`], `.phy` hulls, and open door IDs.
pub struct PlaytestWorld {
    sources: Vec<BvhSource>,
    pub bvh: PlaytestBvh,
    hulls: Vec<SolidHull>,
    water: Vec<WaterVolume>,
    world_bounds: Option<Aabb>,
}

impl PlaytestBvh {
    fn build(mut tris: Vec<BvhTri>) -> Self {
        let mut nodes = Vec::with_capacity(tris.len());
        if !tris.is_empty() {
            let n = tris.len();
            build_bvh_node(&mut tris, &mut nodes, 0, n);
        }
        Self { tris, nodes }
    }

    fn raycast_raw(&self, orig: DVec3, dir: DVec3, max_t: f64, mask: u8) -> Option<(f64, &BvhTri)> {
        if self.nodes.is_empty() || max_t <= 0.0 {
            return None;
        }
        let (mut best_t, mut best_tri) = (max_t, None);
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if (node.mask_union & mask) == 0 || !ray_hits_aabb(orig, dir, node.bounds, best_t) {
                continue;
            }
            if node.count > 0 {
                for tri in &self.tris[node.start..node.start + node.count] {
                    if (tri.mask & mask) == 0 || tri.normal.dot(dir) >= -1e-9 {
                        continue;
                    }
                    if let Some(t) = ray_hits_tri(orig, dir, tri.v0, tri.v1, tri.v2, best_t) {
                        best_t = t;
                        best_tri = Some(tri);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        best_tri.map(|tri| (best_t, tri))
    }
}

impl PlaytestWorld {
    /// Builds a complete collision world from `map`, resolved `.phy` hulls, and open door IDs.
    pub fn build(
        map: &Map,
        phy_hulls: &BTreeMap<String, PhyModelHulls>,
        open_door_ids: &BTreeSet<String>,
    ) -> Self {
        let b = WorldBuilder::from_map(map, phy_hulls, open_door_ids);
        let world_bounds = compute_world_bounds(&b.tris, &b.water);
        Self {
            sources: b.sources,
            bvh: PlaytestBvh::build(b.tris),
            hulls: b.hulls,
            water: b.water,
            world_bounds,
        }
    }

    /// Returns playable world AABB spanning indexed collision triangles and water volumes.
    pub fn bounds(&self) -> Option<Aabb> {
        self.world_bounds
    }

    /// Casts a ray `(origin + t * dir)` against surfaces matching `mask`.
    pub fn raycast(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        max_t: f64,
        mask: CollisionMask,
    ) -> Option<PlaytestRayHit> {
        let (orig, d) = (DVec3::from_array(origin), DVec3::from_array(dir));
        let len = d.length();
        if !orig.is_finite() || !d.is_finite() || len < 1e-9 || !max_t.is_finite() || max_t <= 0.0 {
            return None;
        }
        let unit = d / len;
        let (dist, tri) = self.bvh.raycast_raw(orig, unit, max_t * len, mask.bit())?;
        let src = &self.sources[tri.source_idx as usize];
        Some(PlaytestRayHit {
            t: dist / len,
            point: (orig + unit * dist).to_array(),
            normal: tri.normal.to_array(),
            source_id: src.id.clone(),
            is_door_or_prop: src.is_door_or_prop,
        })
    }

    /// Samples the highest upward-facing solid surface beneath `ref_z + 96 HU` matching `mask`.
    pub fn sample_ground(
        &self,
        x: f64,
        y: f64,
        ref_z: f64,
        mask: CollisionMask,
    ) -> PlaytestGroundSample {
        let miss = PlaytestGroundSample {
            z_hu: ref_z,
            normal: [0.0, 0.0, 1.0],
            slope_deg: 0.0,
            found: false,
        };
        if !x.is_finite() || !y.is_finite() || !ref_z.is_finite() {
            return miss;
        }
        let start_z = ref_z + 96.0;
        let min_z = self
            .world_bounds
            .map_or(ref_z - 4096.0, |b| b.min.z.min(ref_z - 4096.0));
        let max_t = (start_z - min_z + 64.0).max(256.0);
        let origin = DVec3::new(x, y, start_z);
        let Some((dist, tri)) = self.bvh.raycast_raw(origin, -DVec3::Z, max_t, mask.bit()) else {
            return miss;
        };
        if tri.normal.z <= 0.05 {
            return miss;
        }
        PlaytestGroundSample {
            z_hu: start_z - dist,
            normal: tri.normal.to_array(),
            slope_deg: slope_deg(tri.normal),
            found: true,
        }
    }

    /// Returns the highest water brush surface Z covering `(x, y)` near/above `ref_z`, if any.
    pub fn sample_water_z(&self, x: f64, y: f64, ref_z: f64) -> Option<f64> {
        if !x.is_finite() || !y.is_finite() || !ref_z.is_finite() {
            return None;
        }
        self.water
            .iter()
            .filter(|w| {
                x >= w.bounds.min.x
                    && x <= w.bounds.max.x
                    && y >= w.bounds.min.y
                    && y <= w.bounds.max.y
                    && ref_z >= w.bounds.min.z - 16.0
                    && ref_z <= w.top_z + 16.0
            })
            .map(|w| w.top_z)
            .reduce(f64::max)
    }

    /// Sweeps and slides an upright infantry cylinder (`radius`, `height`, `step_h`) in XY.
    pub fn resolve_infantry_move(
        &self,
        pos: [f64; 3],
        target_xy: [f64; 2],
        radius: f64,
        height: f64,
        step_h: f64,
    ) -> ([f64; 2], bool, Option<String>) {
        let cur = DVec3::new(pos[0], pos[1], 0.0);
        let delta = DVec3::new(target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0);
        let dist = delta.length();
        let ar = radius.max(4.0);
        let z_lo = pos[2] + step_h + 1.0;
        let z_hi = pos[2] + (height - 2.0).max(step_h + 4.0);
        let zs = [z_lo, 0.5 * (z_lo + z_hi), z_hi];
        let (mut out, mut hit_wall, mut blocker) = (cur, false, None);

        if dist > 1e-6 {
            let dir = delta / dist;
            let right = DVec3::new(-dir.y, dir.x, 0.0);
            let probes = [(0.0, ar), (-ar * 0.70, ar * 0.714), (ar * 0.70, ar * 0.714)];
            let (mut best_allow, mut best_norm) = (dist, None);
            for &(lat, fwd_ext) in &probes {
                for &pz in &zs {
                    let orig = DVec3::new(cur.x, cur.y, pz) + right * lat;
                    let max_d = dist + fwd_ext + 1.0;
                    if let Some((d, tri)) = self.bvh.raycast_raw(orig, dir, max_d, MASK_INFANTRY)
                        && tri.normal.z.abs() < WALKABLE_COS_45
                    {
                        let allow = (d - fwd_ext - 0.5).max(0.0);
                        if allow < best_allow {
                            best_allow = allow;
                            let n_xy = DVec3::new(tri.normal.x, tri.normal.y, 0.0);
                            best_norm = Some(n_xy.normalize_or_zero());
                            blocker = Some(self.sources[tri.source_idx as usize].id.clone());
                        }
                    }
                }
            }
            out = cur + dir * best_allow;
            if let Some(wn) = best_norm {
                hit_wall = true;
                let rem = (dist - best_allow).max(0.0);
                if rem > 1e-4 && wn.length_squared() > 0.25 {
                    let slide = (dir * rem) - wn * (dir * rem).dot(wn);
                    let slen = slide.length();
                    let sdir = if slen > 1e-3 { slide / slen } else { DVec3::X };
                    let clear = slen > 1e-3
                        && zs.iter().all(|&pz| {
                            let orig = DVec3::new(out.x, out.y, pz);
                            self.bvh
                                .raycast_raw(orig, sdir, slen + ar + 0.5, MASK_INFANTRY)
                                .is_none_or(|(_, t)| t.normal.z.abs() >= WALKABLE_COS_45)
                        });
                    if clear {
                        out += slide;
                    }
                }
            }
        }
        if let Some((px, py, id)) = self.push_circle_out_of_hulls(out.x, out.y, z_lo, z_hi, ar) {
            out = DVec3::new(px, py, 0.0);
            hit_wall = true;
            if blocker.is_none() {
                blocker = Some(id);
            }
        }
        ([out.x, out.y], hit_wall, blocker)
    }

    /// Resolves a yaw-oriented vehicle OBB move against steep walls, closed doors, and `.phy` hulls.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_vehicle_obb_xy(
        &self,
        pos: [f64; 3],
        target_xy: [f64; 2],
        yaw_deg: f64,
        half_w: f64,
        half_l: f64,
        height: f64,
        step_h: f64,
    ) -> ([f64; 2], bool, Option<String>) {
        let cs = DVec2::from_angle(yaw_deg.to_radians());
        let axes = [
            DVec3::new(cs.x, -cs.y, 0.0),
            DVec3::new(cs.y, cs.x, 0.0),
            DVec3::Z,
        ];
        let z_lo = pos[2] + step_h + 2.0;
        let z_hi = pos[2] + height.max(step_h + 16.0);
        let zc = 0.5 * (z_lo + z_hi);
        let half = DVec3::new(half_w.max(8.0), half_l.max(8.0), (z_hi - z_lo) * 0.5);
        let cand = DVec3::new(target_xy[0], target_xy[1], zc);
        if let Some(id) = self.obb_blocker(cand, axes, half) {
            let try_x = DVec3::new(target_xy[0], pos[1], zc);
            if (target_xy[0] - pos[0]).abs() > 1e-3 && self.obb_blocker(try_x, axes, half).is_none()
            {
                return ([target_xy[0], pos[1]], true, Some(id));
            }
            let try_y = DVec3::new(pos[0], target_xy[1], zc);
            if (target_xy[1] - pos[1]).abs() > 1e-3 && self.obb_blocker(try_y, axes, half).is_none()
            {
                return ([pos[0], target_xy[1]], true, Some(id));
            }
            return ([pos[0], pos[1]], true, Some(id));
        }
        (target_xy, false, None)
    }

    /// Returns `true` when `query` overlaps any solid hull interior or triangle matching `mask`.
    pub(crate) fn aabb_hits_solid(&self, query: Aabb, mask: CollisionMask) -> bool {
        let bit = mask.bit();
        let center = query.center();
        let half = query.size() * 0.5;
        for hull in &self.hulls {
            if (hull.mask & bit) != 0
                && aabb_overlaps(hull.bounds, query)
                && point_inside_hull(center, &hull.planes)
            {
                return true;
            }
        }
        if self.bvh.nodes.is_empty() {
            return false;
        }
        let axes = [DVec3::X, DVec3::Y, DVec3::Z];
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.bvh.nodes[ni];
            if (node.mask_union & bit) == 0 || !aabb_overlaps(node.bounds, query) {
                continue;
            }
            if node.count > 0 {
                for tri in &self.bvh.tris[node.start..node.start + node.count] {
                    if (tri.mask & bit) != 0
                        && aabb_overlaps(tri.bounds, query)
                        && obb_hits_tri(center, axes, half, tri.v0, tri.v1, tri.v2, tri.normal)
                    {
                        return true;
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        false
    }

    /// Tests steep wall triangles (`|nz| < 0.65`) and interior hull containment so sloped driveable
    /// ramps (`<= 49°`) never false-block a vehicle's horizontal bumper corners.
    fn obb_blocker(&self, center: DVec3, axes: [DVec3; 3], half: DVec3) -> Option<String> {
        let ext = axes[0].abs() * half.x + axes[1].abs() * half.y + axes[2].abs() * half.z;
        let query = Aabb {
            min: center - ext,
            max: center + ext,
        };
        for hull in &self.hulls {
            if (hull.mask & MASK_VEHICLE) != 0
                && aabb_overlaps(hull.bounds, query)
                && point_inside_hull(center, &hull.planes)
            {
                return Some(self.sources[hull.source_idx as usize].id.clone());
            }
        }
        let mut stack = if self.bvh.nodes.is_empty() {
            Vec::new()
        } else {
            vec![0usize]
        };
        while let Some(ni) = stack.pop() {
            let node = &self.bvh.nodes[ni];
            if (node.mask_union & MASK_VEHICLE) == 0 || !aabb_overlaps(node.bounds, query) {
                continue;
            }
            if node.count > 0 {
                for tri in &self.bvh.tris[node.start..node.start + node.count] {
                    if (tri.mask & MASK_VEHICLE) == 0 || tri.normal.z.abs() >= VEHICLE_WALL_NZ_MAX {
                        continue;
                    }
                    if aabb_overlaps(tri.bounds, query)
                        && obb_hits_tri(center, axes, half, tri.v0, tri.v1, tri.v2, tri.normal)
                    {
                        return Some(self.sources[tri.source_idx as usize].id.clone());
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        None
    }

    fn push_circle_out_of_hulls(
        &self,
        mut x: f64,
        mut y: f64,
        z_lo: f64,
        z_hi: f64,
        r: f64,
    ) -> Option<(f64, f64, String)> {
        let mut hit_id = None;
        for _ in 0..2 {
            let query = Aabb {
                min: DVec3::new(x - r, y - r, z_lo),
                max: DVec3::new(x + r, y + r, z_hi),
            };
            let (c, h) = (query.center(), query.size() * 0.5);
            for hull in &self.hulls {
                if (hull.mask & MASK_INFANTRY) == 0 || !aabb_overlaps(hull.bounds, query) {
                    continue;
                }
                let (mut inside, mut best_pen, mut best_n) = (true, f64::INFINITY, DVec3::ZERO);
                for &(n, d) in &hull.planes {
                    let rad = if n.z >= WALKABLE_COS_45 {
                        0.0
                    } else {
                        n.x.abs() * h.x + n.y.abs() * h.y + n.z.abs() * h.z
                    };
                    let pen = d + rad - n.dot(c);
                    if pen <= SAT_EPS {
                        inside = false;
                        break;
                    }
                    if n.z.abs() < WALKABLE_COS_45 && pen < best_pen {
                        best_pen = pen;
                        best_n = n;
                    }
                }
                if inside && best_pen.is_finite() {
                    let hn = DVec3::new(best_n.x, best_n.y, 0.0).normalize_or_zero();
                    x += hn.x * best_pen;
                    y += hn.y * best_pen;
                    hit_id = Some(self.sources[hull.source_idx as usize].id.clone());
                }
            }
        }
        hit_id.map(|id| (x, y, id))
    }
}
