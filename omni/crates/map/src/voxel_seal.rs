//! Pure-Rust 3D watertight voxel-barrier leak radar and areaportal seal engine (`Paket 6.1a`).
//!
//! Uses sub-HU origin jitter, exact Cyrus-Beck face-crossing segment barriers (`block_x/y/z`),
//! and 6-connected wavefront BFS so thin `16 HU` walls never leak diagonally or skip across cells.

use std::collections::{BTreeMap, VecDeque};

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::geometry::Aabb;
use crate::model::{Entity, Map};
use crate::voxel_seal_grid::{
    PLANE_EPS, SealingSolid, VoxelGrid, aabb_contains, aabb_overlaps_pad, active_cordon_bounds,
    append_cordon_slabs, choose_cell, point_inside, sealing_solid_from_world_block,
    simplify_polyline, solid_from_block_unfiltered, union_solid_bounds,
};

// Fits full 8192x8192x2048 HU Empires bounds (+ 16 HU walls & 2-cell void padding = 654,499) at <= 64 HU.
const MAX_VOXELS: usize = 700_000;
const AREAPORTAL_MAX_LOCAL_CELL_HU: f64 = 64.0;
const AREAPORTAL_FULL_WORLD_MAX_CELL_HU: f64 = 32.0;
const CORDON_SLAB_MIN_THICKNESS_HU: f64 = 32.0;
const COMPARTMENT_PAD_HU: f64 = 64.0;
const NO_PARENT: u32 = u32::MAX;

/// Result of running the 3D watertight voxel-barrier leak radar on a [`Map`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelLeakResult {
    pub leaked: bool,
    pub leaking_entity_id: Option<String>,
    pub leaking_classname: Option<String>,
    pub leak_exit_hu: Option<[f64; 3]>,
    pub leak_path_hu: Vec<[f64; 3]>,
    pub grid_cell_hu: f64,
    pub sealing_solid_count: usize,
    pub tested_entity_count: usize,
}

struct SeedEntity<'a> {
    entity: &'a Entity,
    origin: DVec3,
    is_sky_camera: bool,
}

/// Runs the 3D watertight voxel-barrier leak radar against `map`.
pub fn run_3d_voxel_leak_radar(map: &Map) -> VoxelLeakResult {
    let mut sealing_solids: Vec<SealingSolid> = map
        .blocks
        .iter()
        .filter_map(sealing_solid_from_world_block)
        .collect();
    let mut seeds: Vec<SeedEntity<'_>> = map
        .entities
        .iter()
        .filter(|e| !e.is_brush_entity() && !e.classname.eq_ignore_ascii_case("prop_static"))
        .filter_map(|e| {
            Some(SeedEntity {
                entity: e,
                origin: e.origin()?,
                is_sky_camera: e.classname.eq_ignore_ascii_case("sky_camera"),
            })
        })
        .collect();
    seeds.sort_by(|a, b| a.entity.id.cmp(&b.entity.id));

    if let Some(cordon) = active_cordon_bounds(map) {
        sealing_solids.retain(|s| aabb_overlaps_pad(s.bounds, cordon, 16.0));
        append_cordon_slabs(&mut sealing_solids, cordon, CORDON_SLAB_MIN_THICKNESS_HU);
        seeds.retain(|s| aabb_contains(cordon, s.origin));
        let refs: Vec<&SeedEntity<'_>> = seeds.iter().collect();
        return run_compartment_bfs(
            &sealing_solids,
            &refs,
            cordon,
            sealing_solids.len(),
            refs.len(),
        );
    }

    let sealing_count = sealing_solids.len();
    if sealing_count == 0 {
        let tested = seeds.len();
        if tested == 0 {
            return sealed_result(16.0, 0, 0);
        }
        let first = &seeds[0];
        let exit = (first.origin + DVec3::new(64.0, 0.0, 0.0)).to_array();
        return VoxelLeakResult {
            leaked: true,
            leaking_entity_id: Some(first.entity.id.clone()),
            leaking_classname: Some(first.entity.classname.clone()),
            leak_exit_hu: Some(exit),
            leak_path_hu: vec![first.origin.to_array(), exit],
            grid_cell_hu: 16.0,
            sealing_solid_count: 0,
            tested_entity_count: tested,
        };
    }

    // Entities outside the sealing worldspawn AABB are reported separately by
    // `entity_outside_world`, so keep them from masking an interior wall leak.
    if let Some(world_bounds) = union_solid_bounds(&sealing_solids) {
        seeds.retain(|s| aabb_contains(world_bounds, s.origin));
    }
    let tested = seeds.len();
    if tested == 0 {
        return sealed_result(16.0, sealing_count, 0);
    }

    let mut max_cell = 16.0f64;
    for (solid_idxs, seed_idxs) in partition_compartments(&sealing_solids, &seeds) {
        if seed_idxs.is_empty() {
            continue;
        }
        let local_solids: Vec<SealingSolid> = solid_idxs
            .iter()
            .map(|&i| sealing_solids[i].clone())
            .collect();
        let local_seeds: Vec<&SeedEntity<'_>> = seed_idxs.iter().map(|&i| &seeds[i]).collect();
        let bounds = union_solid_bounds(&local_solids).unwrap_or(Aabb {
            min: local_seeds[0].origin,
            max: local_seeds[0].origin,
        });
        let res = run_compartment_bfs(&local_solids, &local_seeds, bounds, sealing_count, tested);
        max_cell = max_cell.max(res.grid_cell_hu);
        if res.leaked {
            return res;
        }
    }
    sealed_result(max_cell, sealing_count, tested)
}

/// Checks whether a `func_areaportal` or `func_areaportalwindow` brush entity is watertightly
/// sealed against air wrapping around it from its `+n` face to its `-n` face.
///
/// Returns `Some(bypass_path_hu)` when an air path leaks around the portal, or `None` if sealed.
pub fn check_areaportal_seal_3d(map: &Map, portal_entity: &Entity) -> Option<Vec<[f64; 3]>> {
    if portal_entity.blocks.is_empty() {
        return None;
    }
    let portal_solids: Vec<SealingSolid> = portal_entity
        .blocks
        .iter()
        .filter_map(solid_from_block_unfiltered)
        .collect();
    if portal_solids.is_empty() {
        return None;
    }
    let portal_bounds = union_solid_bounds(&portal_solids)?;
    let (normal, half_t, u_axis, half_u, v_axis, half_v) = portal_frame(portal_bounds);
    let center = portal_bounds.center();

    let mut barriers: Vec<SealingSolid> = map
        .blocks
        .iter()
        .filter_map(sealing_solid_from_world_block)
        .collect();
    for ent in &map.entities {
        if ent.id == portal_entity.id || !is_areaportal_class(&ent.classname) {
            continue;
        }
        barriers.extend(ent.blocks.iter().filter_map(solid_from_block_unfiltered));
    }
    barriers.extend(portal_solids.iter().cloned());

    let world_bounds = union_solid_bounds(&barriers)?;
    let full_cell = choose_cell(world_bounds.size(), MAX_VOXELS);
    let (grid_bounds, cell) = if full_cell <= AREAPORTAL_FULL_WORLD_MAX_CELL_HU {
        (world_bounds, full_cell)
    } else {
        let margin = portal_bounds
            .size()
            .max_element()
            .mul_add(2.0, 0.0)
            .max(512.0);
        let local = Aabb {
            min: (portal_bounds.min - DVec3::splat(margin)).max(world_bounds.min),
            max: (portal_bounds.max + DVec3::splat(margin)).min(world_bounds.max),
        };
        let c = choose_cell(local.size(), MAX_VOXELS).min(AREAPORTAL_MAX_LOCAL_CELL_HU);
        (local, c)
    };

    let mut grid = VoxelGrid::new(grid_bounds, cell);
    for b in &barriers {
        if aabb_overlaps_pad(b.bounds, grid_bounds, cell * 2.0) {
            grid.rasterize(b);
        }
    }

    let (mut pos_seeds, mut neg_seeds) = (Vec::new(), Vec::new());
    let reach = half_t + cell * 1.5;
    let total = grid.nx * grid.ny * grid.nz;
    for idx in 0..total {
        let (ix, iy, iz) = grid.coords(idx);
        let p = grid.center(ix, iy, iz);
        let rel = p - center;
        if rel.dot(u_axis).abs() > half_u + cell * 0.25
            || rel.dot(v_axis).abs() > half_v + cell * 0.25
        {
            continue;
        }
        let dn = rel.dot(normal);
        if dn > half_t + PLANE_EPS && dn <= reach {
            if !barriers.iter().any(|s| point_inside(p, s)) {
                pos_seeds.push(idx);
            }
        } else if dn < -half_t - PLANE_EPS
            && dn >= -reach
            && !barriers.iter().any(|s| point_inside(p, s))
        {
            neg_seeds.push(idx);
        }
    }
    if pos_seeds.is_empty() || neg_seeds.is_empty() {
        return None;
    }

    let mut is_neg = vec![false; total];
    for &s in &neg_seeds {
        is_neg[s] = true;
    }
    let mut parent = vec![NO_PARENT; total];
    let mut visited = vec![false; total];
    let mut q = VecDeque::with_capacity(pos_seeds.len() * 4);
    for &s in &pos_seeds {
        visited[s] = true;
        q.push_back(s);
    }

    let mut nbrs = [0usize; 6];
    let mut hit = None;
    while let Some(cur) = q.pop_front() {
        if is_neg[cur] {
            hit = Some(cur);
            break;
        }
        let cnt = grid.push_open_neighbors(cur, &mut nbrs);
        for &next in &nbrs[..cnt] {
            if !visited[next] {
                visited[next] = true;
                parent[next] = cur as u32;
                q.push_back(next);
            }
        }
    }

    let mut cur = hit?;
    let mut path = Vec::new();
    while cur != NO_PARENT as usize {
        let (ix, iy, iz) = grid.coords(cur);
        path.push(grid.center(ix, iy, iz).to_array());
        cur = parent[cur] as usize;
    }
    path.reverse();
    Some(simplify_polyline(path))
}

fn run_compartment_bfs(
    solids: &[SealingSolid],
    seeds: &[&SeedEntity<'_>],
    bounds: Aabb,
    sealing_count: usize,
    tested: usize,
) -> VoxelLeakResult {
    let cell = choose_cell(bounds.size(), MAX_VOXELS);
    let mut grid = VoxelGrid::new(bounds, cell);
    for s in solids {
        grid.rasterize(s);
    }

    let total = grid.nx * grid.ny * grid.nz;
    let mut parent = vec![NO_PARENT; total];
    let mut visited = vec![false; total];
    let mut q = VecDeque::new();
    for iz in 0..grid.nz {
        for iy in 0..grid.ny {
            for ix in 0..grid.nx {
                if ix == 0
                    || iy == 0
                    || iz == 0
                    || ix + 1 == grid.nx
                    || iy + 1 == grid.ny
                    || iz + 1 == grid.nz
                {
                    let i = grid.idx(ix, iy, iz);
                    visited[i] = true;
                    q.push_back(i);
                }
            }
        }
    }

    let mut nbrs = [0usize; 6];
    while let Some(cur) = q.pop_front() {
        let cnt = grid.push_open_neighbors(cur, &mut nbrs);
        for &next in &nbrs[..cnt] {
            if !visited[next] {
                visited[next] = true;
                parent[next] = cur as u32;
                q.push_back(next);
            }
        }
    }

    for seed in seeds {
        let Some((ix, iy, iz)) = grid.world_to_voxel(seed.origin) else {
            let exit = (seed.origin + DVec3::new(cell, 0.0, 0.0)).to_array();
            return VoxelLeakResult {
                leaked: true,
                leaking_entity_id: Some(seed.entity.id.clone()),
                leaking_classname: Some(seed.entity.classname.clone()),
                leak_exit_hu: Some(exit),
                leak_path_hu: vec![seed.origin.to_array(), exit],
                grid_cell_hu: cell,
                sealing_solid_count: sealing_count,
                tested_entity_count: tested,
            };
        };
        let start = grid.idx(ix, iy, iz);
        if !visited[start] {
            continue;
        }
        let mut path = vec![seed.origin.to_array()];
        let mut cur = start;
        let mut exit = seed.origin.to_array();
        while cur != NO_PARENT as usize {
            let (cx, cy, cz) = grid.coords(cur);
            let p = grid.center(cx, cy, cz).to_array();
            exit = p;
            path.push(p);
            cur = parent[cur] as usize;
        }
        return VoxelLeakResult {
            leaked: true,
            leaking_entity_id: Some(seed.entity.id.clone()),
            leaking_classname: Some(seed.entity.classname.clone()),
            leak_exit_hu: Some(exit),
            leak_path_hu: simplify_polyline(path),
            grid_cell_hu: cell,
            sealing_solid_count: sealing_count,
            tested_entity_count: tested,
        };
    }

    sealed_result(cell, sealing_count, tested)
}

fn sealed_result(
    cell: f64,
    sealing_solid_count: usize,
    tested_entity_count: usize,
) -> VoxelLeakResult {
    VoxelLeakResult {
        leaked: false,
        leaking_entity_id: None,
        leaking_classname: None,
        leak_exit_hu: None,
        leak_path_hu: Vec::new(),
        grid_cell_hu: cell,
        sealing_solid_count,
        tested_entity_count,
    }
}

fn partition_compartments(
    solids: &[SealingSolid],
    seeds: &[SeedEntity<'_>],
) -> Vec<(Vec<usize>, Vec<usize>)> {
    if !seeds.iter().any(|s| s.is_sky_camera) {
        return vec![((0..solids.len()).collect(), (0..seeds.len()).collect())];
    }
    let n = solids.len();
    let mut uf: Vec<usize> = (0..n).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if aabb_overlaps_pad(solids[i].bounds, solids[j].bounds, COMPARTMENT_PAD_HU) {
                let (ri, rj) = (find(&mut uf, i), find(&mut uf, j));
                if ri != rj {
                    uf[rj] = ri;
                }
            }
        }
    }
    let mut root_map = BTreeMap::<usize, (Vec<usize>, Vec<usize>, Option<Aabb>)>::new();
    for (i, s) in solids.iter().enumerate() {
        let entry = root_map
            .entry(find(&mut uf, i))
            .or_insert_with(|| (Vec::new(), Vec::new(), None));
        entry.0.push(i);
        entry.2 = Some(match entry.2 {
            Some(bb) => Aabb {
                min: bb.min.min(s.bounds.min),
                max: bb.max.max(s.bounds.max),
            },
            None => s.bounds,
        });
    }
    let mut comps: Vec<(Vec<usize>, Aabb)> = root_map
        .into_values()
        .filter_map(|(ss, _, bb)| Some((ss, bb?)))
        .collect();
    // Merge interior building/pillar compartments whose union AABBs lie inside or overlap an
    // enclosing room (e.g. a bunker standing on displacements inside the playable skybox shell),
    // while keeping a physically disjoint 3D skybox compartment cleanly separated.
    loop {
        let mut merged = false;
        'outer: for i in 0..comps.len() {
            for j in (i + 1)..comps.len() {
                if aabb_overlaps_pad(comps[i].1, comps[j].1, COMPARTMENT_PAD_HU) {
                    let (mut rhs_solids, rhs_bb) = comps.remove(j);
                    comps[i].0.append(&mut rhs_solids);
                    comps[i].1 = Aabb {
                        min: comps[i].1.min.min(rhs_bb.min),
                        max: comps[i].1.max.max(rhs_bb.max),
                    };
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }

    let mut seeded: Vec<(Vec<usize>, Vec<usize>, Aabb)> = comps
        .into_iter()
        .map(|(ss, bb)| (ss, Vec::new(), bb))
        .collect();
    let mut orphan_seeds = Vec::new();
    for (si, seed) in seeds.iter().enumerate() {
        let target = seeded
            .iter_mut()
            .find(|(_, _, bb)| aabb_contains(*bb, seed.origin));
        if let Some((_, svec, _)) = target {
            svec.push(si);
        } else {
            orphan_seeds.push(si);
        }
    }
    let mut out: Vec<(Vec<usize>, Vec<usize>)> =
        seeded.into_iter().map(|(ss, es, _)| (ss, es)).collect();
    if !orphan_seeds.is_empty() {
        out.push((Vec::new(), orphan_seeds));
    }
    out
}

fn portal_frame(bounds: Aabb) -> (DVec3, f64, DVec3, f64, DVec3, f64) {
    let size = bounds.size();
    if size.x <= size.y && size.x <= size.z {
        (
            DVec3::X,
            size.x * 0.5,
            DVec3::Y,
            size.y * 0.5,
            DVec3::Z,
            size.z * 0.5,
        )
    } else if size.y <= size.z {
        (
            DVec3::Y,
            size.y * 0.5,
            DVec3::X,
            size.x * 0.5,
            DVec3::Z,
            size.z * 0.5,
        )
    } else {
        (
            DVec3::Z,
            size.z * 0.5,
            DVec3::X,
            size.x * 0.5,
            DVec3::Y,
            size.y * 0.5,
        )
    }
}

fn is_areaportal_class(classname: &str) -> bool {
    classname.eq_ignore_ascii_case("func_areaportal")
        || classname.eq_ignore_ascii_case("func_areaportalwindow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Block;

    fn aabb_box(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
        Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
    }

    #[test]
    fn interior_open_bunker_inside_sealed_arena_does_not_false_leak_with_sky_camera() {
        let mut map = Map::new();
        // Sealed outer playable room (`-1024..1024`, `z = 0..512`)
        for (id, lo, hi) in [
            ("floor", [-1024.0, -1024.0, -16.0], [1024.0, 1024.0, 0.0]),
            ("ceil", [-1024.0, -1024.0, 512.0], [1024.0, 1024.0, 528.0]),
            ("w", [-1040.0, -1024.0, -16.0], [-1024.0, 1024.0, 528.0]),
            ("e", [1024.0, -1024.0, -16.0], [1040.0, 1024.0, 528.0]),
            ("s", [-1024.0, -1040.0, -16.0], [1024.0, -1024.0, 528.0]),
            ("n", [-1024.0, 1024.0, -16.0], [1024.0, 1040.0, 528.0]),
            // Floating/elevated open-sided bunker inside the room (>64 HU from walls/floor)
            (
                "bunker_floor",
                [-128.0, -128.0, 128.0],
                [128.0, 128.0, 144.0],
            ),
            (
                "bunker_roof",
                [-128.0, -128.0, 272.0],
                [128.0, 128.0, 288.0],
            ),
            (
                "bunker_west",
                [-128.0, -128.0, 144.0],
                [-112.0, 128.0, 272.0],
            ),
            // Disjoint sealed 3D skybox compartment at `z = -4096`
            ("sky_f", [-256.0, -256.0, -4224.0], [256.0, 256.0, -4208.0]),
            ("sky_c", [-256.0, -256.0, -3968.0], [256.0, 256.0, -3952.0]),
            ("sky_w", [-272.0, -256.0, -4224.0], [-256.0, 256.0, -3952.0]),
            ("sky_e", [256.0, -256.0, -4224.0], [272.0, 256.0, -3952.0]),
            ("sky_s", [-256.0, -272.0, -4224.0], [256.0, -256.0, -3952.0]),
            ("sky_n", [-256.0, 256.0, -4224.0], [256.0, 272.0, -3952.0]),
        ] {
            map.blocks.push(aabb_box(id, lo, hi, "TOOLS/TOOLSSKYBOX"));
        }
        map.entities
            .push(Entity::point("bunker_light", "light").with_property("origin", "0 0 208"));
        map.entities
            .push(Entity::point("sky_cam", "sky_camera").with_property("origin", "0 0 -4096"));

        let res = run_3d_voxel_leak_radar(&map);
        assert!(
            !res.leaked,
            "open bunker inside sealed arena must merge into enclosing room (got {:?})",
            res
        );
    }
}
