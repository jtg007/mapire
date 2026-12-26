//! Raycast per-prop auto-fade, buried/unseen face `TOOLSNODRAW` stripping, and rare material batching.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::csg::block_has_displacement;
use crate::disp_stitch::DispHeightIndex;
use crate::disp_water::is_water_material;
use crate::empires_rules::{recommended_prop_fade, shadow_outlives_prop};
use crate::lightmap_smooth::{NodrawBlockRole, nodraw_hidden_faces_scoped};
use crate::map_opt_vis::is_vis_core_block;
use crate::model::Map;
use crate::skybox_ring_geom::is_skybox_ring_block;
use crate::vis_helpers::{is_tool_material, is_tool_skybox};

const S2: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// Precomputed 16 unit XY + 8 elevated (+12 deg) ray directions (zero stdlib float trig!).
const RAY_DIRS_24: [[f64; 3]; 24] = [
    [1.0, 0.0, 0.0],
    [0.923_879_5, 0.382_683_4, 0.0],
    [S2, S2, 0.0],
    [0.382_683_4, 0.923_879_5, 0.0],
    [0.0, 1.0, 0.0],
    [-0.382_683_4, 0.923_879_5, 0.0],
    [-S2, S2, 0.0],
    [-0.923_879_5, 0.382_683_4, 0.0],
    [-1.0, 0.0, 0.0],
    [-0.923_879_5, -0.382_683_4, 0.0],
    [-S2, -S2, 0.0],
    [-0.382_683_4, -0.923_879_5, 0.0],
    [0.0, -1.0, 0.0],
    [0.382_683_4, -0.923_879_5, 0.0],
    [S2, -S2, 0.0],
    [0.923_879_5, -0.382_683_4, 0.0],
    [0.976_677, 0.0, 0.214_716],
    [0.690_615, 0.690_615, 0.214_716],
    [0.0, 0.976_677, 0.214_716],
    [-0.690_615, 0.690_615, 0.214_716],
    [-0.976_677, 0.0, 0.214_716],
    [-0.690_615, -0.690_615, 0.214_716],
    [0.0, -0.976_677, 0.214_716],
    [0.690_615, -0.690_615, 0.214_716],
];

/// Summary of rare materials and rare static prop models impacting DX9 draw-call batching.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MaterialBatchReport {
    pub unique_brush_materials: usize,
    pub rare_materials: Vec<(String, usize)>,
    pub unique_prop_models: usize,
    pub rare_prop_models: Vec<(String, usize)>,
}

/// Planned raycast-tightened fade update for one `prop_static`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropFadeUpdate {
    pub entity_id: String,
    pub fade_min: i32,
    pub fade_max: u32,
    pub disable_shadows: bool,
}

/// Deterministic O(1)-grid raycast per-prop auto-fade using only canonical `Map` geometry.
pub fn plan_raycast_prop_fades(map: &Map, max_fog_cull_hu: Option<f64>) -> Vec<PropFadeUpdate> {
    let fog_cap = max_fog_cull_hu
        .filter(|v| v.is_finite() && *v >= 1_200.0)
        .or_else(|| opaque_fog_end_hu(map));
    let sky_origin = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin());
    let occ = OcclusionHeightGrid::from_map(map);
    let mut out = Vec::new();

    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("prop_static") {
            continue;
        }
        let Some(origin) = ent.origin() else { continue };
        if sky_origin.is_some_and(|s| origin.distance_squared(s) < 2048.0 * 2048.0) {
            continue;
        }
        let model = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let (tier_min, tier_max) = recommended_prop_fade(model, 160.0);
        if tier_min < 0 && tier_max == 0 {
            continue;
        }
        let current_max = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("fademaxdist"))
            .and_then(|(_, v)| v.trim().parse::<f64>().ok())
            .filter(|&v| v > 0.0)
            .unwrap_or(f64::from(tier_max));

        let probe_orig = [origin.x, origin.y, origin.z + 48.0];
        let max_probe = fog_cap.map_or(current_max, |fc| current_max.min(fc));
        let mut max_los = 0.0_f64;
        for dir in RAY_DIRS_24 {
            match occ.ray_distance(probe_orig, dir, max_probe) {
                Some(hit_d) => max_los = max_los.max(hit_d),
                None => {
                    max_los = max_probe;
                    break;
                }
            }
        }
        let target_max =
            ((max_los * 1.15 + 384.0).round() as u32).clamp(1_200, tier_max.max(1_200));
        if f64::from(target_max) <= current_max * 0.85 {
            let target_min = ((target_max * 3) / 4).max(800) as i32;
            out.push(PropFadeUpdate {
                entity_id: ent.id.clone(),
                fade_min: target_min,
                fade_max: target_max,
                disable_shadows: shadow_outlives_prop(model, target_max),
            });
        }
    }
    out
}

/// Fast 2D terrain heightfield + opaque brush AABB accelerator for prop LOS raycasts.
struct OcclusionHeightGrid {
    min_x: f64,
    min_y: f64,
    step: f64,
    nx: usize,
    ny: usize,
    terrain_z: Vec<f64>,
    wall_boxes: Vec<([f64; 3], [f64; 3])>,
}

impl OcclusionHeightGrid {
    fn from_map(map: &Map) -> Self {
        let mut wall_boxes = Vec::new();
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        let disp_blocks: Vec<&crate::model::Block> = map
            .blocks
            .iter()
            .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
            .collect();
        for b in &disp_blocks {
            if let Ok(aabb) = b.bounds() {
                min_x = min_x.min(aabb.min.x);
                min_y = min_y.min(aabb.min.y);
                max_x = max_x.max(aabb.max.x);
                max_y = max_y.max(aabb.max.y);
            }
        }
        let all_opaque = map.blocks.iter().chain(
            map.entities
                .iter()
                .filter(|e| {
                    e.classname.eq_ignore_ascii_case("func_detail")
                        || e.classname.eq_ignore_ascii_case("func_occluder")
                })
                .flat_map(|e| e.blocks.iter()),
        );
        for b in all_opaque {
            if block_has_displacement(b)
                || is_vis_core_block(b)
                || is_skybox_ring_block(b)
                || b.faces.iter().all(|f| {
                    is_tool_material(&f.material)
                        || is_tool_skybox(&f.material)
                        || is_water_material(&f.material)
                })
            {
                continue;
            }
            if let Ok(aabb) = b.bounds()
                && (aabb.max.z - aabb.min.z) >= 32.0
            {
                wall_boxes.push((
                    [aabb.min.x, aabb.min.y, aabb.min.z],
                    [aabb.max.x, aabb.max.y, aabb.max.z],
                ));
            }
        }

        let (nx, ny, step, terrain_z) = if min_x.is_finite() && max_x > min_x && max_y > min_y {
            let step = 128.0;
            let nx = (((max_x - min_x) / step).ceil() as usize + 1).clamp(1, 256);
            let ny = (((max_y - min_y) / step).ceil() as usize + 1).clamp(1, 256);
            let step_x = (max_x - min_x) / (nx.saturating_sub(1).max(1) as f64);
            let step_y = (max_y - min_y) / (ny.saturating_sub(1).max(1) as f64);
            let actual_step = step_x.max(step_y).max(step);
            let idx = DispHeightIndex::from_blocks(
                &map.blocks,
                DVec2::new(min_x - 64.0, min_y - 64.0),
                DVec2::new(max_x + 64.0, max_y + 64.0),
            );
            let mut tz = vec![f64::NEG_INFINITY; nx * ny];
            for iy in 0..ny {
                let y = min_y + iy as f64 * actual_step;
                for ix in 0..nx {
                    let x = min_x + ix as f64 * actual_step;
                    if let Some(h) = idx.sample_z(x, y) {
                        tz[iy * nx + ix] = h;
                    }
                }
            }
            (nx, ny, actual_step, tz)
        } else {
            (0, 0, 128.0, Vec::new())
        };

        Self {
            min_x: if min_x.is_finite() { min_x } else { 0.0 },
            min_y: if min_y.is_finite() { min_y } else { 0.0 },
            step,
            nx,
            ny,
            terrain_z,
            wall_boxes,
        }
    }

    fn ray_distance(&self, orig: [f64; 3], dir: [f64; 3], max_t: f64) -> Option<f64> {
        let mut best_t: Option<f64> = None;
        for &(bmin, bmax) in &self.wall_boxes {
            if orig[0] >= bmin[0]
                && orig[0] <= bmax[0]
                && orig[1] >= bmin[1]
                && orig[1] <= bmax[1]
                && orig[2] >= bmin[2]
                && orig[2] <= bmax[2]
            {
                continue;
            }
            let cap = best_t.unwrap_or(max_t);
            if let Some(t) = ray_aabb_hit(orig, dir, cap, bmin, bmax) {
                best_t = Some(t);
            }
        }
        if self.nx > 0 && self.ny > 0 {
            let cap = best_t.unwrap_or(max_t);
            let mut t = self.step;
            while t <= cap {
                let px = orig[0] + dir[0] * t;
                let py = orig[1] + dir[1] * t;
                let pz = orig[2] + dir[2] * t;
                let ix = ((px - self.min_x) / self.step).round() as isize;
                let iy = ((py - self.min_y) / self.step).round() as isize;
                if ix >= 0 && iy >= 0 && (ix as usize) < self.nx && (iy as usize) < self.ny {
                    let h = self.terrain_z[iy as usize * self.nx + ix as usize];
                    if h.is_finite() && pz <= h {
                        best_t = Some(t);
                        break;
                    }
                }
                t += self.step;
            }
        }
        best_t
    }
}

fn ray_aabb_hit(
    orig: [f64; 3],
    dir: [f64; 3],
    max_t: f64,
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> Option<f64> {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for a in 0..3 {
        if dir[a].abs() < 1e-9 {
            if orig[a] < bmin[a] || orig[a] > bmax[a] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[a];
            let mut t1 = (bmin[a] - orig[a]) * inv;
            let mut t2 = (bmax[a] - orig[a]) * inv;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if tmin >= 0.0 && tmin <= max_t {
        Some(tmin)
    } else {
        None
    }
}

/// Finds guaranteed-unseen textured faces (coplanar internal seams + faces buried under terrain).
pub fn find_unseen_faces_for_nodraw(map: &Map) -> Vec<(String, usize)> {
    let mut unseen: BTreeSet<(String, usize)> = BTreeSet::new();

    let mut scratch_blocks = Vec::with_capacity(map.blocks.len() + 32);
    let mut roles = Vec::new();
    for b in &map.blocks {
        scratch_blocks.push(b.clone());
        roles.push(NodrawBlockRole::World);
    }
    for ent in &map.entities {
        let is_detail = ent.classname.eq_ignore_ascii_case("func_detail");
        for b in &ent.blocks {
            scratch_blocks.push(b.clone());
            roles.push(if is_detail {
                NodrawBlockRole::StaticDetail
            } else {
                NodrawBlockRole::DynamicEntity
            });
        }
    }
    let before_mats: Vec<Vec<String>> = scratch_blocks
        .iter()
        .map(|b| b.faces.iter().map(|f| f.material.clone()).collect())
        .collect();
    nodraw_hidden_faces_scoped(&mut scratch_blocks, &roles);
    for (bi, blk) in scratch_blocks.iter().enumerate() {
        for (fi, face) in blk.faces.iter().enumerate() {
            if face.material != before_mats[bi][fi] {
                unseen.insert((blk.id.clone(), fi));
            }
        }
    }

    let disp_bounds = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
        .filter_map(|b| b.bounds().ok())
        .reduce(|a, b| crate::Aabb {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        });
    if let Some(db) = disp_bounds {
        let h_idx = DispHeightIndex::from_blocks(
            &map.blocks,
            db.min.truncate() - DVec2::splat(64.0),
            db.max.truncate() + DVec2::splat(64.0),
        );
        let inspect = map.blocks.iter().chain(
            map.entities
                .iter()
                .filter(|e| e.classname.eq_ignore_ascii_case("func_detail"))
                .flat_map(|e| e.blocks.iter()),
        );
        for blk in inspect {
            if block_has_displacement(blk) || is_skybox_ring_block(blk) || is_vis_core_block(blk) {
                continue;
            }
            let Ok(rec) = blk.reconstruct() else { continue };
            // Protect subterranean tunnels, caves, and underground bunkers: only strip buried
            // foundation faces on blocks that actually emerge above the terrain surface.
            let bc = rec.bounds.center();
            let emerges_above_terrain = h_idx
                .sample_z(bc.x, bc.y)
                .is_some_and(|gz| rec.bounds.max.z > gz + 8.0);
            if !emerges_above_terrain {
                continue;
            }
            for rf in &rec.faces {
                let face = &blk.faces[rf.face_index];
                if face.displacement.is_some()
                    || is_tool_material(&face.material)
                    || is_tool_skybox(&face.material)
                    || is_water_material(&face.material)
                    || rf.vertices.len() < 3
                {
                    continue;
                }
                let mut centroid = DVec3::ZERO;
                for &v in &rf.vertices {
                    centroid += v;
                }
                centroid /= rf.vertices.len() as f64;
                let all_buried = rf
                    .vertices
                    .iter()
                    .copied()
                    .chain(std::iter::once(centroid))
                    .all(|p| h_idx.sample_z(p.x, p.y).is_some_and(|gz| p.z <= gz - 12.0));
                if all_buried {
                    unseen.insert((blk.id.clone(), rf.face_index));
                }
            }
        }
    }
    unseen.into_iter().collect()
}

/// Analyzes single/rare-use non-tool materials and `prop_static` models for DX9 batching.
pub fn analyze_material_and_prop_batching(map: &Map, max_uses: usize) -> MaterialBatchReport {
    let cap = max_uses.clamp(1, 8);
    let mut mat_counts: BTreeMap<String, usize> = BTreeMap::new();
    let all_blocks = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()));
    for blk in all_blocks {
        if is_skybox_ring_block(blk) {
            continue;
        }
        for f in &blk.faces {
            if is_tool_material(&f.material) || is_water_material(&f.material) {
                continue;
            }
            *mat_counts
                .entry(f.material.to_ascii_uppercase())
                .or_insert(0) += 1;
        }
    }
    let mut prop_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("prop_static") {
            continue;
        }
        if let Some((_, m)) = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
        {
            let key = m.trim().replace('\\', "/").to_ascii_lowercase();
            if !key.is_empty() {
                *prop_counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    MaterialBatchReport {
        unique_brush_materials: mat_counts.len(),
        rare_materials: mat_counts
            .iter()
            .filter(|(_, c)| **c <= cap)
            .map(|(m, c)| (m.clone(), *c))
            .collect(),
        unique_prop_models: prop_counts.len(),
        rare_prop_models: prop_counts
            .iter()
            .filter(|(_, c)| **c <= cap)
            .map(|(m, c)| (m.clone(), *c))
            .collect(),
    }
}

fn is_blend_or_synth_material(mat_upper: &str) -> bool {
    mat_upper.contains("BLEND") || mat_upper.starts_with("OMNI_SYNTH/")
}

/// Plans replacing rare (`<= max_uses`) brush materials with the dominant material (`>= 8` faces)
/// in the same top-level material folder (`CONCRETE/`, `METAL/`, etc.).
/// Never touches displacement faces or `WorldVertexTransition` blend materials.
pub fn plan_consolidate_rare_materials(map: &Map, max_uses: usize) -> Vec<(String, usize, String)> {
    let cap = max_uses.clamp(1, 8);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let all_blocks = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()));
    for blk in all_blocks.clone() {
        if is_skybox_ring_block(blk) {
            continue;
        }
        for f in &blk.faces {
            if f.displacement.is_some()
                || is_tool_material(&f.material)
                || is_water_material(&f.material)
            {
                continue;
            }
            let up = f.material.to_ascii_uppercase();
            if is_blend_or_synth_material(&up) {
                continue;
            }
            *counts.entry(up).or_insert(0) += 1;
        }
    }
    let mut dominant_by_folder: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for (mat, &cnt) in &counts {
        if cnt < 8 {
            continue;
        }
        if let Some((folder, _)) = mat.split_once('/') {
            let entry = dominant_by_folder
                .entry(folder.to_owned())
                .or_insert_with(|| (mat.clone(), 0));
            if cnt > entry.1 {
                *entry = (mat.clone(), cnt);
            }
        }
    }
    let mut updates = Vec::new();
    for blk in all_blocks {
        if is_skybox_ring_block(blk) {
            continue;
        }
        for (fi, f) in blk.faces.iter().enumerate() {
            if f.displacement.is_some()
                || is_tool_material(&f.material)
                || is_water_material(&f.material)
            {
                continue;
            }
            let up = f.material.to_ascii_uppercase();
            if is_blend_or_synth_material(&up) || counts.get(&up).copied().unwrap_or(0) > cap {
                continue;
            }
            if let Some((folder, _)) = up.split_once('/')
                && let Some((dom, _)) = dominant_by_folder.get(folder)
                && dom != &up
            {
                updates.push((blk.id.clone(), fi, dom.clone()));
            }
        }
    }
    updates
}

fn opaque_fog_end_hu(map: &Map) -> Option<f64> {
    let fog = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))?;
    let density = fog
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("fogmaxdensity"))
        .and_then(|(_, v)| v.trim().parse::<f64>().ok())
        .unwrap_or(1.0);
    if density < 0.98 {
        return None;
    }
    fog.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("fogend"))
        .and_then(|(_, v)| v.trim().parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v >= 1_200.0)
}
