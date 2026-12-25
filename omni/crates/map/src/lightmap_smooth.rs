//! 32-group Auto-Smooth (`<= 45°`), roof-aware 64-player MP lightmap optimization with strict
//! `<= 126` luxels-per-face guarantee, and hidden-face `TOOLS/TOOLSNODRAW` conversion (`Paket 4.1c`).

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_water::is_water_material;
use crate::face_uv::{normalized_face_axes, project_bounds};
use crate::model::{Block, Face, Map};
use crate::skybox_ring_geom::is_skybox_ring_block;

/// Source Engine / VBSP hard limit on lightmap luxels per face axis.
pub const MAX_SOURCE_LUXELS_PER_FACE: f64 = 126.0;

const LIGHTMAP_TIERS: [u32; 7] = [8, 16, 32, 64, 128, 256, 512];
const TOOL_NODRAW_MATERIAL: &str = "TOOLS/TOOLSNODRAW";
const COPLANAR_NORMAL_DOT: f64 = -0.999;
const COPLANAR_DIST_TOL_HU: f64 = 0.5;
const SHARED_VERT_TOL_HU: f64 = 0.5;
const ROOF_OFFSET_ABOVE_PLAYABLE_HU: f64 = 192.0;
const ROOF_NORMAL_Z_THRESHOLD: f64 = 0.7;
const ROOF_COARSE_SPAN_THRESHOLD_HU: f64 = 512.0;
const DETAIL_MAX_SPAN_HU: f64 = 128.0;
const SPAWN_XY_PAD_HU: f64 = 16.0;
const SPAWN_Z_BELOW_TOL_HU: f64 = 8.0;
const SPAWN_Z_ABOVE_TOL_HU: f64 = 96.0;

const TOOL_LIGHTMAP_TOKENS: &[&str] = &[
    "toolsskybox",
    "toolsnodraw",
    "toolsclip",
    "toolsplayerclip",
    "toolsnpcclip",
    "toolstrigger",
    "toolshint",
    "toolsskip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsinvisible",
    "toolsblockbullets",
    "toolsblocklight",
    "toolsblocklos",
    "toolsfog",
    "toolsblack",
];

const NON_OCCLUDING_TOOL_TOKENS: &[&str] = &[
    "toolsskybox",
    "toolsclip",
    "toolsplayerclip",
    "toolsnpcclip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsinvisible",
    "toolsblockbullets",
    "toolstrigger",
    "toolshint",
    "toolsskip",
];

/// Summary statistics emitted by [`optimize_lightmaps_64p`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LightmapOptReport {
    pub faces_updated: usize,
    pub roof_faces_coarsened: usize,
    pub tool_faces_coarsened: usize,
    pub clamped_over_126: usize,
    pub max_luxels_after: u32,
}

/// Computes `(u_luxels, v_luxels)` for a face using normalized UV axes and `face.lightmap_scale`.
pub fn face_luxel_dimensions(face: &Face, verts: &[DVec3]) -> (f64, f64) {
    let (u_span, v_span) = face_axis_spans(face, verts);
    let scale = f64::from(face.lightmap_scale.max(1));
    (u_span / scale + 1.0, v_span / scale + 1.0)
}

/// Returns the smallest power-of-two lightmap scale `>= preferred.max(8)` guaranteeing
/// `(max_span / scale + 1.0) <= MAX_SOURCE_LUXELS_PER_FACE`.
pub fn min_safe_lightmap_scale(u_span: f64, v_span: f64, preferred: u32) -> u32 {
    let floor = preferred.max(8);
    let max_span = u_span.max(v_span).max(0.0);
    for &tier in &LIGHTMAP_TIERS {
        if tier >= floor && max_span / f64::from(tier) + 1.0 <= MAX_SOURCE_LUXELS_PER_FACE {
            return tier;
        }
    }
    let mut tier = LIGHTMAP_TIERS[LIGHTMAP_TIERS.len() - 1].max(floor.next_power_of_two());
    while max_span / f64::from(tier) + 1.0 > MAX_SOURCE_LUXELS_PER_FACE && tier < (1 << 20) {
        tier = tier.saturating_mul(2);
    }
    tier
}

/// Assigns up to 32 smoothing-group bitmasks across connected face components whose shared edges
/// meet at dihedral angle `<= max_angle_deg`, leaving isolated hard-edge faces at `0`.
///
/// Returns the number of faces assigned a non-zero smoothing group.
pub fn auto_smooth_blocks(blocks: &mut [Block], max_angle_deg: f64) -> usize {
    for block in blocks.iter_mut() {
        for face in &mut block.faces {
            face.smoothing_groups = 0;
        }
    }
    if !max_angle_deg.is_finite() || max_angle_deg < 0.0 {
        return 0;
    }
    let entries = collect_face_entries(blocks);
    let n = entries.len();
    if n < 2 {
        return 0;
    }
    let mut dsu = DisjointSet::new(n);
    for i in 0..n {
        for j in (i + 1)..n {
            if !aabbs_touch(&entries[i], &entries[j], SHARED_VERT_TOL_HU) {
                continue;
            }
            let cross_len = entries[i].normal.cross(entries[j].normal).length();
            let dot = entries[i].normal.dot(entries[j].normal);
            // DVec2::to_angle uses glam's libm-backed atan2 (no std::f64::acos).
            let angle_deg = DVec2::new(dot, cross_len).to_angle().to_degrees();
            if angle_deg <= max_angle_deg + 1e-6
                && faces_share_edge(&entries[i].verts, &entries[j].verts, SHARED_VERT_TOL_HU)
            {
                dsu.union(i, j);
            }
        }
    }
    let mut comp_sizes = vec![0usize; n];
    for idx in 0..n {
        comp_sizes[dsu.find(idx)] += 1;
    }
    let (mut root_to_bit, mut next_group, mut smoothed) = (vec![0u32; n], 0usize, 0usize);
    for (idx, entry) in entries.iter().enumerate() {
        let root = dsu.find(idx);
        if comp_sizes[root] < 2 {
            continue;
        }
        if root_to_bit[root] == 0 {
            root_to_bit[root] = 1u32 << ((next_group % 32) as u32);
            next_group += 1;
        }
        blocks[entry.block_idx].faces[entry.face_idx].smoothing_groups = root_to_bit[root];
        smoothed += 1;
    }
    smoothed
}

/// Optimizes lightmap scales across all worldspawn and brush-entity blocks for 64-player MP maps,
/// coarsening tool and unoccupied roof faces while enforcing `<= 126` luxels per face everywhere.
pub fn optimize_lightmaps_64p(map: &mut Map) -> LightmapOptReport {
    let spawn_origins: Vec<DVec3> = map
        .entities
        .iter()
        .filter(|e| {
            let cls = e.classname.to_ascii_lowercase();
            cls.starts_with("info_player_") || cls.starts_with("emp_info_player_")
        })
        .filter_map(|e| e.origin())
        .collect();

    let roof_z = estimate_roof_elevation(&map.blocks);
    let mut report = LightmapOptReport {
        faces_updated: 0,
        roof_faces_coarsened: 0,
        tool_faces_coarsened: 0,
        clamped_over_126: 0,
        max_luxels_after: 0,
    };

    optimize_block_slice(&mut map.blocks, roof_z, &spawn_origins, &mut report);
    for entity in &mut map.entities {
        if !entity.blocks.is_empty() {
            optimize_block_slice(&mut entity.blocks, roof_z, &spawn_origins, &mut report);
        }
    }

    report
}

/// Occlusion role of a block during [`nodraw_hidden_faces_scoped`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodrawBlockRole {
    /// Structural worldspawn brush: can occlude worldspawn & static detail, and is only nodrawed
    /// when occluded by another worldspawn brush (never behind `func_detail` or moving doors).
    World,
    /// Static detail brush (`func_detail`): may be nodrawed behind worldspawn or `func_detail`,
    /// but never punches nodraw holes into structural worldspawn faces.
    StaticDetail,
    /// Dynamic / movable / trigger brush entity (`func_door`, `func_button`, etc.): never
    /// occludes neighboring brushes and is never nodrawed against them.
    DynamicEntity,
}

/// Marks non-displacement, non-tool faces completely occluded by a coplanar opposite-facing face
/// of another block as `"TOOLS/TOOLSNODRAW"`. Returns the number of converted faces.
pub fn nodraw_hidden_faces(blocks: &mut [Block]) -> usize {
    let roles = vec![NodrawBlockRole::World; blocks.len()];
    nodraw_hidden_faces_scoped(blocks, &roles)
}

/// Role-aware variant of [`nodraw_hidden_faces`] that respects Source Engine worldspawn vs.
/// `func_detail` vs. dynamic entity occlusion boundaries (preventing VRAD light-leak or moving
/// door void holes on worldspawn brushes).
pub fn nodraw_hidden_faces_scoped(blocks: &mut [Block], roles: &[NodrawBlockRole]) -> usize {
    let entries = collect_face_entries(blocks);
    let mut to_convert: Vec<(usize, usize)> = Vec::new();

    for (i, f) in entries.iter().enumerate() {
        let f_role = roles
            .get(f.block_idx)
            .copied()
            .unwrap_or(NodrawBlockRole::World);
        if f_role == NodrawBlockRole::DynamicEntity {
            continue;
        }
        let face = &blocks[f.block_idx].faces[f.face_idx];
        if face.displacement.is_some() || is_tools_prefix_material(&face.material) {
            continue;
        }
        let occluded = entries.iter().enumerate().any(|(j, g)| {
            if i == j || f.block_idx == g.block_idx {
                return false;
            }
            let g_role = roles
                .get(g.block_idx)
                .copied()
                .unwrap_or(NodrawBlockRole::World);
            if g_role == NodrawBlockRole::DynamicEntity {
                return false;
            }
            if f_role == NodrawBlockRole::World && g_role != NodrawBlockRole::World {
                return false;
            }
            let g_face = &blocks[g.block_idx].faces[g.face_idx];
            if g_face.displacement.is_some() || is_non_occluding_tool_material(&g_face.material) {
                return false;
            }
            if !aabbs_touch(f, g, COPLANAR_DIST_TOL_HU) {
                return false;
            }
            if f.normal.dot(g.normal) >= COPLANAR_NORMAL_DOT
                || (f.plane_dist + g.plane_dist).abs() >= COPLANAR_DIST_TOL_HU
            {
                return false;
            }
            polygon_contains_all_points(g, &f.verts, COPLANAR_DIST_TOL_HU)
        });
        if occluded {
            to_convert.push((f.block_idx, f.face_idx));
        }
    }

    for &(block_idx, face_idx) in &to_convert {
        blocks[block_idx].faces[face_idx].material = TOOL_NODRAW_MATERIAL.to_owned();
    }
    to_convert.len()
}

struct FaceEntry {
    block_idx: usize,
    face_idx: usize,
    normal: DVec3,
    plane_dist: f64,
    verts: Vec<DVec3>,
    aabb_min: DVec3,
    aabb_max: DVec3,
}

fn collect_face_entries(blocks: &[Block]) -> Vec<FaceEntry> {
    let mut entries = Vec::new();
    for (block_idx, block) in blocks.iter().enumerate() {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in rec.faces.into_iter().filter(|f| f.vertices.len() >= 3) {
            let (mut bmin, mut bmax) =
                (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
            for &pt in &rf.vertices {
                bmin = bmin.min(pt);
                bmax = bmax.max(pt);
            }
            entries.push(FaceEntry {
                block_idx,
                face_idx: rf.face_index,
                normal: rf.normal_out,
                plane_dist: block.faces[rf.face_index].plane.distance,
                verts: rf.vertices,
                aabb_min: bmin,
                aabb_max: bmax,
            });
        }
    }
    entries
}

fn optimize_block_slice(
    blocks: &mut [Block],
    roof_z: f64,
    spawn_origins: &[DVec3],
    report: &mut LightmapOptReport,
) {
    for block in blocks.iter_mut() {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in rec.faces {
            let face = &mut block.faces[rf.face_index];
            let old_scale = face.lightmap_scale;
            let (u_span, v_span) = face_axis_spans(face, &rf.vertices);
            let max_span = u_span.max(v_span);
            let (min_z, max_z) = z_range(&rf.vertices);
            let is_tool = is_tool_lightmap_material(&face.material);
            let is_roof = !is_tool
                && rf.normal_out.z > ROOF_NORMAL_Z_THRESHOLD
                && min_z >= roof_z
                && !has_spawn_on_face(spawn_origins, &rf.vertices, max_z);

            let preferred = if is_tool {
                64
            } else if is_roof {
                if max_span >= ROOF_COARSE_SPAN_THRESHOLD_HU {
                    64
                } else {
                    32
                }
            } else if max_span <= DETAIL_MAX_SPAN_HU && min_z < roof_z {
                8
            } else {
                16
            };

            if max_span / f64::from(preferred.max(1)) + 1.0 > MAX_SOURCE_LUXELS_PER_FACE {
                report.clamped_over_126 += 1;
            }
            let safe_scale = min_safe_lightmap_scale(u_span, v_span, preferred);
            face.lightmap_scale = safe_scale;
            if safe_scale != old_scale {
                report.faces_updated += 1;
            }
            if is_roof && safe_scale > old_scale {
                report.roof_faces_coarsened += 1;
            }
            if is_tool && safe_scale > old_scale {
                report.tool_faces_coarsened += 1;
            }

            let (lu, lv) = face_luxel_dimensions(face, &rf.vertices);
            let peak = lu.max(lv).ceil().max(0.0) as u32;
            report.max_luxels_after = report.max_luxels_after.max(peak);
        }
    }
}

pub(crate) fn estimate_roof_elevation(blocks: &[Block]) -> f64 {
    let mut min_upward_z = f64::INFINITY;
    let mut min_any_z = f64::INFINITY;
    for block in blocks {
        if is_skybox_ring_block(block) {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let has_playable_face = rec.faces.iter().any(|rf| {
            let mat = &block.faces[rf.face_index].material;
            !is_tool_lightmap_material(mat) && !is_water_material(mat)
        });
        if !has_playable_face {
            continue;
        }
        min_any_z = min_any_z.min(rec.bounds.min.z);
        for rf in rec.faces {
            let mat = &block.faces[rf.face_index].material;
            if is_tool_lightmap_material(mat) || is_water_material(mat) {
                continue;
            }
            if rf.normal_out.z > ROOF_NORMAL_Z_THRESHOLD {
                let (lo, _) = z_range(&rf.vertices);
                min_upward_z = min_upward_z.min(lo);
            }
        }
    }
    let playable_min_z = if min_upward_z.is_finite() {
        min_upward_z
    } else if min_any_z.is_finite() {
        min_any_z
    } else {
        0.0
    };
    playable_min_z + ROOF_OFFSET_ABOVE_PLAYABLE_HU
}

pub(crate) fn face_axis_spans(face: &Face, verts: &[DVec3]) -> (f64, f64) {
    let (u_dir, v_dir) = normalized_face_axes(face);
    let Some((u_min, u_max, v_min, v_max)) = project_bounds(verts.iter().copied(), u_dir, v_dir)
    else {
        return (0.0, 0.0);
    };
    ((u_max - u_min).max(0.0), (v_max - v_min).max(0.0))
}

pub(crate) fn z_range(verts: &[DVec3]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for pt in verts.iter().copied().filter(|p| p.is_finite()) {
        lo = lo.min(pt.z);
        hi = hi.max(pt.z);
    }
    if lo.is_finite() { (lo, hi) } else { (0.0, 0.0) }
}

pub(crate) fn has_spawn_on_face(spawns: &[DVec3], verts: &[DVec3], face_max_z: f64) -> bool {
    if spawns.is_empty() || verts.is_empty() {
        return false;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for v in verts {
        x0 = x0.min(v.x);
        x1 = x1.max(v.x);
        y0 = y0.min(v.y);
        y1 = y1.max(v.y);
    }
    spawns.iter().any(|s| {
        s.z >= face_max_z - SPAWN_Z_BELOW_TOL_HU
            && s.z <= face_max_z + SPAWN_Z_ABOVE_TOL_HU
            && s.x >= x0 - SPAWN_XY_PAD_HU
            && s.x <= x1 + SPAWN_XY_PAD_HU
            && s.y >= y0 - SPAWN_XY_PAD_HU
            && s.y <= y1 + SPAWN_XY_PAD_HU
    })
}

fn aabbs_touch(a: &FaceEntry, b: &FaceEntry, tol: f64) -> bool {
    a.aabb_max.x + tol >= b.aabb_min.x
        && b.aabb_max.x + tol >= a.aabb_min.x
        && a.aabb_max.y + tol >= b.aabb_min.y
        && b.aabb_max.y + tol >= a.aabb_min.y
        && a.aabb_max.z + tol >= b.aabb_min.z
        && b.aabb_max.z + tol >= a.aabb_min.z
}

fn faces_share_edge(a: &[DVec3], b: &[DVec3], tol: f64) -> bool {
    let mut matched = 0usize;
    let mut first_b: Option<usize> = None;
    for &va in a {
        for (bi, &vb) in b.iter().enumerate() {
            if Some(bi) == first_b {
                continue;
            }
            if (va - vb).length() <= tol {
                matched += 1;
                if matched >= 2 {
                    return true;
                }
                first_b = Some(bi);
                break;
            }
        }
    }
    false
}

fn polygon_contains_all_points(poly: &FaceEntry, pts: &[DVec3], tol: f64) -> bool {
    let n = poly.verts.len();
    if n < 3 {
        return false;
    }
    let centroid = poly
        .verts
        .iter()
        .copied()
        .fold(DVec3::ZERO, |acc, v| acc + v)
        / (n as f64);
    for i in 0..n {
        let a = poly.verts[i];
        let b = poly.verts[(i + 1) % n];
        let edge = b - a;
        let len = edge.length();
        if len <= 1e-6 {
            continue;
        }
        let mut out_dir = edge.cross(poly.normal) / len;
        if (centroid - a).dot(out_dir) > 0.0 {
            out_dir = -out_dir;
        }
        for &pt in pts {
            if (pt - a).dot(out_dir) > tol {
                return false;
            }
        }
    }
    true
}

fn normalize_mat(mat: &str) -> String {
    mat.trim().replace('\\', "/").to_ascii_lowercase()
}

pub(crate) fn is_tool_lightmap_material(mat: &str) -> bool {
    let norm = normalize_mat(mat);
    TOOL_LIGHTMAP_TOKENS.iter().any(|tok| norm.contains(tok))
}

fn is_non_occluding_tool_material(mat: &str) -> bool {
    let norm = normalize_mat(mat);
    NON_OCCLUDING_TOOL_TOKENS
        .iter()
        .any(|tok| norm.contains(tok))
}

fn is_tools_prefix_material(mat: &str) -> bool {
    normalize_mat(mat).starts_with("tools/")
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi] = lo;
        }
    }
}
