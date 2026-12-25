//! Pure-Rust 3D AABB-BVH collision engine and Empires spawn-stuck detector (`Paket 6.1a`).
//!
//! Indexes solid worldspawn brushes, solid brush entities, displaced terrain triangles (with
//! backside floor thickness), and solid `prop_static` `.phy` convex hulls (or `model_bounds` OBB
//! fallback), using `glam` libm `DVec2::from_angle` for Source QAngle rotation.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::collision_sat::{
    DISP_THICKNESS_HU, PrimShape, SAT_EPS, aabb_overlaps, is_non_solid_player_tool, points_aabb,
    prim_hits_aabb, source_qangle_mat3,
};
use crate::csg::block_has_displacement;
use crate::disp_qhull::cell_tris;
use crate::disp_water::is_water_material;
use crate::empires_rules::{CheckContext, PhyModelHulls, normalize_model_path};
use crate::geometry::Aabb;
use crate::model::{Block, Entity, Map};

/// Half-width / half-depth of the standing Empires player collision hull in Hammer Units.
pub const EMPIRES_PLAYER_HULL_HALF_XY: f64 = 16.0;
/// Standing height of the Empires player collision hull in Hammer Units.
pub const EMPIRES_PLAYER_HULL_HEIGHT: f64 = 72.0;

const SPAWN_CLEAR_XY: f64 = EMPIRES_PLAYER_HULL_HALF_XY - 0.5;
const SPAWN_CLEAR_Z_MIN: f64 = 1.0;
const SPAWN_CLEAR_Z_MAX: f64 = EMPIRES_PLAYER_HULL_HEIGHT - 0.5;
const BVH_LEAF_SIZE: usize = 4;

const SOLID_BRUSH_ENTITIES: &[&str] = &[
    "func_detail",
    "func_brush",
    "func_wall",
    "func_door",
    "func_movelinear",
    "func_tracktrain",
];

const SPAWN_CLASSES: &[&str] = &[
    "emp_info_player_imp",
    "emp_info_player_nf",
    "info_player_start",
];

/// Collision hit reported when a player spawn hull intersects solid map geometry or prop hulls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpawnStuckHit {
    pub entity_id: String,
    pub classname: String,
    pub origin: [f64; 3],
    pub blocker_id: String,
    pub blocker_kind: String,
}

struct BvhPrimitive {
    bounds: Aabb,
    blocker_id: String,
    blocker_kind: &'static str,
    shape: PrimShape,
}

struct BvhNode {
    bounds: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

struct CollisionBvh {
    prims: Vec<BvhPrimitive>,
    nodes: Vec<BvhNode>,
}

impl CollisionBvh {
    fn build(mut prims: Vec<BvhPrimitive>) -> Self {
        let mut nodes = Vec::with_capacity(prims.len());
        if !prims.is_empty() {
            let len = prims.len();
            build_node(&mut prims, &mut nodes, 0, len);
        }
        Self { prims, nodes }
    }

    fn query_hits(&self, query: Aabb) -> Vec<(&str, &'static str)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if !aabb_overlaps(node.bounds, query) {
                continue;
            }
            if node.count > 0 {
                for prim in &self.prims[node.start..node.start + node.count] {
                    if aabb_overlaps(prim.bounds, query) && prim_hits_aabb(&prim.shape, query) {
                        out.push((prim.blocker_id.as_str(), prim.blocker_kind));
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        out
    }
}

fn build_node(
    prims: &mut [BvhPrimitive],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    end: usize,
) -> usize {
    let bounds = slice_bounds(&prims[start..end]);
    let count = end - start;
    let my_idx = nodes.len();
    nodes.push(BvhNode {
        bounds,
        left: 0,
        right: 0,
        start,
        count: 0,
    });
    if count <= BVH_LEAF_SIZE {
        nodes[my_idx].count = count;
        return my_idx;
    }
    let size = bounds.size();
    let axis = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    prims[start..end].select_nth_unstable_by(mid - start, |a, b| {
        a.bounds.center()[axis].total_cmp(&b.bounds.center()[axis])
    });
    let left = build_node(prims, nodes, start, mid);
    let right = build_node(prims, nodes, mid, end);
    nodes[my_idx].left = left;
    nodes[my_idx].right = right;
    my_idx
}

/// Checks every Empires/Source player spawn against a 3D AABB-BVH of solid map geometry and
/// resolved `.phy` / `model_bounds` prop hulls using a `32x32x72 HU` hull with floor/wall slack.
pub fn find_stuck_spawns_3d_bvh(map: &Map, ctx: &CheckContext) -> Vec<SpawnStuckHit> {
    let bvh = CollisionBvh::build(collect_primitives(map, ctx));
    let mut hits = Vec::new();
    for ent in &map.entities {
        let cls_low = ent.classname.trim().to_ascii_lowercase();
        if !SPAWN_CLASSES.contains(&cls_low.as_str()) {
            continue;
        }
        let Some(origin) = ent.origin() else {
            continue;
        };
        let query = Aabb {
            min: DVec3::new(
                origin.x - SPAWN_CLEAR_XY,
                origin.y - SPAWN_CLEAR_XY,
                origin.z + SPAWN_CLEAR_Z_MIN,
            ),
            max: DVec3::new(
                origin.x + SPAWN_CLEAR_XY,
                origin.y + SPAWN_CLEAR_XY,
                origin.z + SPAWN_CLEAR_Z_MAX,
            ),
        };
        let mut seen = BTreeSet::new();
        for (blocker_id, blocker_kind) in bvh.query_hits(query) {
            if seen.insert((blocker_id.to_owned(), blocker_kind)) {
                hits.push(SpawnStuckHit {
                    entity_id: ent.id.clone(),
                    classname: ent.classname.clone(),
                    origin: origin.to_array(),
                    blocker_id: blocker_id.to_owned(),
                    blocker_kind: blocker_kind.to_owned(),
                });
            }
        }
    }
    hits.sort_by(|a, b| {
        a.entity_id
            .cmp(&b.entity_id)
            .then_with(|| a.blocker_id.cmp(&b.blocker_id))
            .then_with(|| a.blocker_kind.cmp(&b.blocker_kind))
    });
    hits
}

/// Transforms a model's `.phy` convex hulls into deduplicated world-space wireframe edges in HU
/// using Source QAngle rotation (`[pitch, yaw, roll]` degrees) backed by `glam` libm trig.
pub fn transform_phy_hull_world_edges(
    hulls: &PhyModelHulls,
    origin: DVec3,
    angles_deg: DVec3,
) -> Vec<([f64; 3], [f64; 3])> {
    if !origin.is_finite() || !angles_deg.is_finite() {
        return Vec::new();
    }
    let rot = source_qangle_mat3(angles_deg);
    let mut edges = Vec::new();
    for hull in &hulls.hulls {
        let world_verts: Vec<DVec3> = hull
            .vertices
            .iter()
            .map(|&v| origin + rot * DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
            .collect();
        let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
        for &[a, b, c] in &hull.triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (lo, hi) = (u.min(v), u.max(v));
                if lo == hi || !seen.insert((lo, hi)) {
                    continue;
                }
                let (Some(&p0), Some(&p1)) =
                    (world_verts.get(lo as usize), world_verts.get(hi as usize))
                else {
                    continue;
                };
                if p0.is_finite() && p1.is_finite() {
                    edges.push((p0.to_array(), p1.to_array()));
                }
            }
        }
    }
    edges
}

fn collect_primitives(map: &Map, ctx: &CheckContext) -> Vec<BvhPrimitive> {
    let mut prims = Vec::new();
    for blk in &map.blocks {
        if block_has_displacement(blk) {
            append_displacement_prims(blk, &blk.id, &mut prims);
        } else if let Some(p) = brush_primitive(blk, &blk.id, "world_brush") {
            prims.push(p);
        }
    }
    for ent in &map.entities {
        let cls_low = ent.classname.trim().to_ascii_lowercase();
        if ent.is_brush_entity() && SOLID_BRUSH_ENTITIES.contains(&cls_low.as_str()) {
            let never_solid = cls_low == "func_brush"
                && get_prop_ci(&ent.properties, "Solidity").is_some_and(|v| v.trim() == "1");
            if never_solid {
                continue;
            }
            for blk in &ent.blocks {
                if block_has_displacement(blk) {
                    append_displacement_prims(blk, &ent.id, &mut prims);
                } else if let Some(p) = brush_primitive(blk, &ent.id, "brush_entity") {
                    prims.push(p);
                }
            }
        } else if cls_low == "prop_static" {
            append_static_prop_prims(ent, ctx, &mut prims);
        }
    }
    prims
}

fn brush_primitive(
    block: &Block,
    blocker_id: &str,
    blocker_kind: &'static str,
) -> Option<BvhPrimitive> {
    if block.faces.is_empty()
        || block
            .faces
            .iter()
            .any(|f| is_non_solid_player_tool(&f.material) || is_water_material(&f.material))
    {
        return None;
    }
    let rec = block.reconstruct().ok()?;
    let is_aabb = rec.faces.len() == 6
        && rec
            .faces
            .iter()
            .all(|f| f.normal_out.abs().max_element() > 1.0 - 1e-5);
    let planes = rec
        .faces
        .iter()
        .filter_map(|f| Some((f.normal_out, f.normal_out.dot(*f.vertices.first()?))))
        .collect();
    let mut verts = Vec::new();
    for f in &rec.faces {
        for &v in &f.vertices {
            if !verts.iter().any(|&e: &DVec3| e.distance_squared(v) < 1e-6) {
                verts.push(v);
            }
        }
    }
    Some(BvhPrimitive {
        bounds: rec.bounds,
        blocker_id: blocker_id.to_owned(),
        blocker_kind,
        shape: PrimShape::Brush {
            planes,
            verts,
            is_aabb,
        },
    })
}

fn append_displacement_prims(block: &Block, blocker_id: &str, prims: &mut Vec<BvhPrimitive>) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    for rf in &rec.faces {
        let Some(disp) = block.faces[rf.face_index].displacement.as_deref() else {
            continue;
        };
        let Some((positions, _)) = disp.eval_world_positions(&rf.vertices, rf.normal_out) else {
            continue;
        };
        let side = disp.side();
        for r in 0..side.saturating_sub(1) {
            for c in 0..side.saturating_sub(1) {
                for (i0, i1, i2) in cell_tris(r, c, side) {
                    let (a, b, d) = (positions[i0], positions[i1], positions[i2]);
                    let raw_n = (b - a).cross(d - a);
                    let len = raw_n.length();
                    if !len.is_finite() || len < 1e-6 {
                        continue;
                    }
                    let n = if raw_n.dot(rf.normal_out) < 0.0 {
                        -(raw_n / len)
                    } else {
                        raw_n / len
                    };
                    let back = -n * DISP_THICKNESS_HU;
                    let verts = [a, b, d, a + back, b + back, d + back];
                    prims.push(BvhPrimitive {
                        bounds: points_aabb(&verts),
                        blocker_id: blocker_id.to_owned(),
                        blocker_kind: "displacement",
                        shape: PrimShape::TrianglePrism {
                            verts,
                            top: [a, b, d],
                            normal: n,
                        },
                    });
                }
            }
        }
    }
}

fn append_static_prop_prims(ent: &Entity, ctx: &CheckContext, prims: &mut Vec<BvhPrimitive>) {
    if get_prop_ci(&ent.properties, "solid").is_some_and(|v| v.trim() == "0") {
        return;
    }
    let Some(origin) = ent.origin() else {
        return;
    };
    let Some(raw_model) = get_prop_ci(&ent.properties, "model") else {
        return;
    };
    let norm = normalize_model_path(raw_model);
    let rot = source_qangle_mat3(
        get_prop_ci(&ent.properties, "angles")
            .map(parse_angles_deg)
            .unwrap_or(DVec3::ZERO),
    );

    if let Some(phy) = ctx
        .model_phy_hulls
        .get(&norm)
        .or_else(|| ctx.model_phy_hulls.get(raw_model))
    {
        for hull in &phy.hulls {
            let verts: Vec<DVec3> = hull
                .vertices
                .iter()
                .map(|&v| {
                    origin + rot * DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
                })
                .collect();
            if verts.len() < 3 || !verts.iter().all(|v| v.is_finite()) {
                continue;
            }
            let tris: Vec<[usize; 3]> = hull
                .triangles
                .iter()
                .filter_map(|&[a, b, c]| {
                    let (a, b, c) = (a as usize, b as usize, c as usize);
                    (a < verts.len() && b < verts.len() && c < verts.len()).then_some([a, b, c])
                })
                .collect();
            if tris.is_empty() {
                continue;
            }
            let centroid =
                verts.iter().copied().fold(DVec3::ZERO, |acc, v| acc + v) / (verts.len() as f64);
            let mut outward_planes = Vec::with_capacity(tris.len());
            for &[a, b, c] in &tris {
                let raw_n = (verts[b] - verts[a]).cross(verts[c] - verts[a]);
                let len = raw_n.length();
                if len > 1e-6 {
                    let n = if raw_n.dot(verts[a] - centroid) < 0.0 {
                        -(raw_n / len)
                    } else {
                        raw_n / len
                    };
                    outward_planes.push((n, n.dot(verts[a])));
                }
            }
            let closed_convex = !outward_planes.is_empty()
                && outward_planes
                    .iter()
                    .all(|&(n, d)| n.dot(centroid) <= d + SAT_EPS);
            prims.push(BvhPrimitive {
                bounds: points_aabb(&verts),
                blocker_id: ent.id.clone(),
                blocker_kind: "prop_phy",
                shape: PrimShape::PhyHull {
                    verts,
                    tris,
                    outward_planes,
                    closed_convex,
                },
            });
        }
        return;
    }

    if let Some(mb) = ctx
        .model_bounds
        .get(&norm)
        .or_else(|| ctx.model_bounds.get(raw_model))
    {
        let center = origin + rot * ((mb.min + mb.max) * 0.5);
        let half_extents = (mb.max - mb.min) * 0.5;
        let axes = [rot.x_axis, rot.y_axis, rot.z_axis];
        let ext_world = axes[0].abs() * half_extents.x
            + axes[1].abs() * half_extents.y
            + axes[2].abs() * half_extents.z;
        prims.push(BvhPrimitive {
            bounds: Aabb {
                min: center - ext_world,
                max: center + ext_world,
            },
            blocker_id: ent.id.clone(),
            blocker_kind: "prop_aabb",
            shape: PrimShape::Obb {
                center,
                axes,
                half_extents,
            },
        });
    }
}

fn slice_bounds(prims: &[BvhPrimitive]) -> Aabb {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for p in prims {
        min = min.min(p.bounds.min);
        max = max.max(p.bounds.max);
    }
    Aabb { min, max }
}

fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .get(key)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

fn parse_angles_deg(raw: &str) -> DVec3 {
    let mut it = raw.split_whitespace();
    let next = |it: &mut std::str::SplitWhitespace<'_>| {
        it.next()
            .and_then(|s| s.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .unwrap_or(0.0)
    };
    DVec3::new(next(&mut it), next(&mut it), next(&mut it))
}
