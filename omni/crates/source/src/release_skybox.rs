//! 3D-skybox compartment exclusion helper shared by [`crate::release`] and [`crate::minimap_render`].

use std::collections::HashSet;

use glam::DVec3;
use omni_map::{Aabb, Block, Map};

use crate::vmf::map_geometry_bounds;

const SKYBOX_CLUSTER_GAP_HU: f64 = 256.0;
/// Farther away than any part of a battlefield from the next.
const REMOTE_ROOM_HU: f64 = 4096.0;
const SKYBOX_FALLBACK_DIST_HU: f64 = 2048.0;

pub(crate) struct PlayableGeometryFilter {
    pub(crate) excluded_world_blocks: HashSet<usize>,
    pub(crate) excluded_entity_blocks: HashSet<(usize, usize)>,
    skybox_aabbs: Vec<Aabb>,
}

impl PlayableGeometryFilter {
    pub(crate) fn is_inside_excluded_skybox(&self, point: DVec3) -> bool {
        self.skybox_aabbs.iter().any(|a| point_in_aabb(point, *a))
    }

    pub(crate) fn excluded_count(&self) -> usize {
        self.excluded_world_blocks.len() + self.excluded_entity_blocks.len()
    }
}

/// Return `true` if `point` lies inside a detached 3D-skybox compartment around `sky_camera`.
pub fn is_point_in_3d_skybox(map: &Map, point: [f64; 3]) -> bool {
    let p = DVec3::from_array(point);
    p.is_finite() && classify_playable_geometry(map).is_inside_excluded_skybox(p)
}

/// Compute detached 3D-skybox compartment AABBs (`(min_xyz, max_xyz)`) once for O(1) per-item checks.
pub fn skybox_exclusion_aabbs(map: &Map) -> Vec<([f64; 3], [f64; 3])> {
    classify_playable_geometry(map)
        .skybox_aabbs
        .into_iter()
        .map(|a| (a.min.to_array(), a.max.to_array()))
        .collect()
}

/// Compute playable world bounds excluding any detached 3D-skybox compartment around `sky_camera`.
pub fn compute_playable_bounds_excluding_skybox(map: &Map) -> (Option<Aabb>, usize) {
    let filter = classify_playable_geometry(map);
    (
        compute_playable_bounds_with_filter(map, &filter),
        filter.excluded_count(),
    )
}

pub(crate) fn compute_playable_bounds_with_filter(
    map: &Map,
    filter: &PlayableGeometryFilter,
) -> Option<Aabb> {
    if filter.excluded_count() == 0 {
        return map_geometry_bounds(map);
    }

    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for (bi, blk) in map.blocks.iter().enumerate() {
        if !filter.excluded_world_blocks.contains(&bi)
            && let Ok(b) = blk.bounds()
        {
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    for (ei, ent) in map.entities.iter().enumerate() {
        for (bi, blk) in ent.blocks.iter().enumerate() {
            if !filter.excluded_entity_blocks.contains(&(ei, bi))
                && let Ok(b) = blk.bounds()
            {
                min = min.min(b.min);
                max = max.max(b.max);
                any = true;
            }
        }
    }
    any.then_some(Aabb { min, max })
}

pub(crate) fn classify_playable_geometry(map: &Map) -> PlayableGeometryFilter {
    let outer_box: HashSet<usize> = (0..map.blocks.len())
        .filter(|&bi| is_outer_box(&map.blocks[bi]))
        .collect();
    let empty = PlayableGeometryFilter {
        excluded_world_blocks: outer_box.clone(),
        excluded_entity_blocks: HashSet::new(),
        skybox_aabbs: Vec::new(),
    };
    let cam_pos = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin());

    enum BlockRef {
        World(usize),
        Entity(usize, usize),
    }

    let mut refs = Vec::new();
    let mut boxes = Vec::new();
    for (bi, blk) in map.blocks.iter().enumerate() {
        if outer_box.contains(&bi) {
            continue;
        }
        if let Ok(b) = blk.bounds() {
            refs.push(BlockRef::World(bi));
            boxes.push(b);
        }
    }
    for (ei, ent) in map.entities.iter().enumerate() {
        for (bi, blk) in ent.blocks.iter().enumerate() {
            if let Ok(b) = blk.bounds() {
                refs.push(BlockRef::Entity(ei, bi));
                boxes.push(b);
            }
        }
    }
    let n = boxes.len();
    if n < 2 {
        return empty;
    }

    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    // Sort indices by `min.x` so the sweep stops as soon as the X-axis gap exceeds threshold.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| boxes[a].min.x.total_cmp(&boxes[b].min.x));
    for (pos_i, &i) in order.iter().enumerate() {
        let bi = boxes[i];
        let x_limit = bi.max.x + SKYBOX_CLUSTER_GAP_HU;
        for &j in &order[pos_i + 1..] {
            let bj = boxes[j];
            if bj.min.x > x_limit {
                break;
            }
            if bj.min.y > bi.max.y + SKYBOX_CLUSTER_GAP_HU
                || bi.min.y > bj.max.y + SKYBOX_CLUSTER_GAP_HU
                || bj.min.z > bi.max.z + SKYBOX_CLUSTER_GAP_HU
                || bi.min.z > bj.max.z + SKYBOX_CLUSTER_GAP_HU
            {
                continue;
            }
            if aabb_gap(bi, bj) <= SKYBOX_CLUSTER_GAP_HU {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut comp_ids = Vec::new();
    let mut comp_boxes: Vec<Aabb> = Vec::new();
    let mut comp_map: Vec<usize> = Vec::with_capacity(n);
    for (i, &b) in boxes.iter().enumerate() {
        let r = find(&mut parent, i);
        let cid = if let Some(pos) = comp_ids.iter().position(|&id| id == r) {
            comp_boxes[pos].min = comp_boxes[pos].min.min(b.min);
            comp_boxes[pos].max = comp_boxes[pos].max.max(b.max);
            pos
        } else {
            comp_ids.push(r);
            comp_boxes.push(b);
            comp_ids.len() - 1
        };
        comp_map.push(cid);
    }
    if comp_boxes.len() < 2 {
        return empty;
    }

    let largest_comp = (0..comp_boxes.len())
        .max_by(|&a, &b| aabb_volume(comp_boxes[a]).total_cmp(&aabb_volume(comp_boxes[b])))
        .unwrap_or(0);
    let sky_comp = cam_pos.and_then(|cam_pos| {
        let containing = (0..comp_boxes.len())
            .filter(|&c| point_in_aabb(cam_pos, comp_boxes[c]))
            .min_by(|&a, &b| aabb_volume(comp_boxes[a]).total_cmp(&aabb_volume(comp_boxes[b])));
        containing.or_else(|| {
            (0..comp_boxes.len())
                .filter(|&c| c != largest_comp)
                .map(|c| (c, aabb_point_dist(comp_boxes[c], cam_pos)))
                .filter(|&(_, d)| d <= SKYBOX_FALLBACK_DIST_HU)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(c, _)| c)
        })
    });
    let sky_cid = sky_comp.filter(|&c| c != largest_comp);
    let sky_aabb = sky_cid.map(|c| comp_boxes[c]);
    let remote = remote_rooms(map, &comp_boxes, largest_comp);

    let mut excluded_world_blocks = outer_box;
    let mut excluded_entity_blocks = HashSet::new();
    for (i, r) in refs.into_iter().enumerate() {
        let cid = comp_map[i];
        let in_sky = sky_aabb.is_some_and(|sky| aabb_contained_in(comp_boxes[cid], sky));
        if in_sky || remote[cid] {
            match r {
                BlockRef::World(bi) => {
                    excluded_world_blocks.insert(bi);
                }
                BlockRef::Entity(ei, bi) => {
                    excluded_entity_blocks.insert((ei, bi));
                }
            }
        }
    }
    PlayableGeometryFilter {
        excluded_world_blocks,
        excluded_entity_blocks,
        skybox_aabbs: sky_aabb.into_iter().collect(),
    }
}

/// Rooms far away from everything where nobody plays, such as the one a camera shows between
/// rounds. They would make the rest of the map tiny on the minimap.
fn remote_rooms(map: &Map, rooms: &[Aabb], largest: usize) -> Vec<bool> {
    let played: Vec<DVec3> = map
        .entities
        .iter()
        .filter(|e| {
            let class = e.classname.to_ascii_lowercase();
            class.starts_with("emp_") || class.starts_with("info_player")
        })
        .filter_map(|e| {
            e.origin()
                .or_else(|| Some(e.blocks.first()?.bounds().ok()?.min))
        })
        .collect();
    let main = rooms[largest];
    let area = |a: Aabb| (a.max.x - a.min.x) * (a.max.y - a.min.y);
    rooms
        .iter()
        .map(|&room| {
            !played.is_empty()
                && aabb_gap(room, main) > REMOTE_ROOM_HU
                && area(room) * 4.0 < area(main)
                && !played
                    .iter()
                    .any(|p| aabb_point_dist(room, *p) < REMOTE_ROOM_HU)
        })
        .collect()
}

/// Walls a rescue puts around a map with holes are not part of the map.
fn is_outer_box(block: &Block) -> bool {
    let sky = |m: &str| m.to_ascii_lowercase().contains("toolsskybox");
    block
        .name
        .as_deref()
        .is_some_and(|n| n.starts_with("outer_box_"))
        && block.faces.iter().all(|f| sky(&f.material))
}

#[inline]
fn aabb_gap(a: Aabb, b: Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn aabb_point_dist(a: Aabb, p: DVec3) -> f64 {
    let dx = (a.min.x - p.x).max(p.x - a.max.x).max(0.0);
    let dy = (a.min.y - p.y).max(p.y - a.max.y).max(0.0);
    let dz = (a.min.z - p.z).max(p.z - a.max.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn point_in_aabb(p: DVec3, a: Aabb) -> bool {
    p.x >= a.min.x
        && p.x <= a.max.x
        && p.y >= a.min.y
        && p.y <= a.max.y
        && p.z >= a.min.z
        && p.z <= a.max.z
}

#[inline]
fn aabb_contained_in(inner: Aabb, outer: Aabb) -> bool {
    inner.min.x >= outer.min.x
        && inner.max.x <= outer.max.x
        && inner.min.y >= outer.min.y
        && inner.max.y <= outer.max.y
        && inner.min.z >= outer.min.z
        && inner.max.z <= outer.max.z
}

#[inline]
fn aabb_volume(a: Aabb) -> f64 {
    let s = a.size();
    s.x.max(0.0) * s.y.max(0.0) * s.z.max(0.0)
}
