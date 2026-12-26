//! Terrain, water & server-physics optimizers: buried under-terrain water trimmer +
//! `water_lod_control`, adaptive Power-3 -> Power-2 displacement LOD + outer collision flags,
//! and static-prop `solid = 0` physics diet for 64-player Empires maps.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::{DVec2, DVec3};

use crate::boundary_wall::BOUNDARY_WALL_PREFIX;
use crate::csg::block_has_displacement;
use crate::disp_grid::{DisplacementGrid, clean_alpha, sanitize_face_normal};
use crate::disp_stitch::{DispHeightIndex, stitch_displacement_seams};
use crate::disp_water::is_water_material;
use crate::empires_rules::{is_foliage_model, is_tree_model};
use crate::hill_blockers::merge;
use crate::hill_limits::HILL_LIMIT_PREFIX;
use crate::model::{Block, Entity, Map, format_origin};
use crate::skybox_ring_geom::{is_skybox_ring_block, snap_down_16, snap_up_16};
use crate::vis_helpers::TOOL_NODRAW;

/// Source SDK 2013 `dispinfo.flags` bits (`public/bspfile.h`).
pub const DISP_FLAG_NO_PHYSICS_COLL: u32 = 2;
pub const DISP_FLAG_NO_HULL_COLL: u32 = 4;
pub const DISP_FLAG_NO_RAY_COLL: u32 = 8;
pub const DISP_FLAGS_SKYBOX_NO_COLL: u32 =
    DISP_FLAG_NO_PHYSICS_COLL | DISP_FLAG_NO_HULL_COLL | DISP_FLAG_NO_RAY_COLL;

const WATER_CELL_HU: f64 = 256.0;
const WATER_MIN_TRIM_SPAN_HU: f64 = 1024.0;
const WATER_WET_SHARE_CUTOFF: f64 = 0.80;

/// Planned replacement of oversized buried water brushes plus optional `water_lod_control`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WaterTrimPlan {
    pub removed_block_ids: Vec<String>,
    pub replacement_blocks: Vec<Block>,
    pub ensure_water_lod_control: Option<Entity>,
    pub buried_pct: f64,
}

/// Planned Power-3 -> Power-2 downsamples and outer-displacement collision flag updates.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DispLodPlan {
    pub downgraded_tiles: usize,
    pub triangles_saved: usize,
    pub flags_updated_tiles: usize,
    pub updated_blocks: Vec<Block>,
}

/// Plans trimming oversized water brushes that run buried beneath dry hills/mountains.
pub fn plan_trim_buried_water(map: &Map, shore_margin_hu: f64) -> WaterTrimPlan {
    let margin = if shore_margin_hu.is_finite() {
        shore_margin_hu.clamp(0.0, 1024.0)
    } else {
        256.0
    };
    let dilate = (margin / WATER_CELL_HU).ceil() as usize;
    let mut plan = WaterTrimPlan::default();
    let mut total_cells = 0usize;
    let mut buried_cells = 0usize;
    let mut has_any_water = false;
    let mut first_water_center: Option<DVec3> = None;

    for blk in &map.blocks {
        if block_has_displacement(blk) || is_skybox_ring_block(blk) {
            continue;
        }
        let Some(top_face) = blk
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9 && is_water_material(&f.material))
        else {
            continue;
        };
        has_any_water = true;
        let Ok(bb) = blk.bounds() else { continue };
        if first_water_center.is_none() {
            first_water_center = Some(DVec3::new(bb.center().x, bb.center().y, bb.max.z + 64.0));
        }
        let sz = bb.size();
        if sz.x < WATER_MIN_TRIM_SPAN_HU && sz.y < WATER_MIN_TRIM_SPAN_HU {
            continue;
        }
        let cols = ((sz.x / WATER_CELL_HU).ceil() as usize).clamp(1, 128);
        let rows = ((sz.y / WATER_CELL_HU).ceil() as usize).clamp(1, 128);
        let (dx, dy) = (sz.x / cols as f64, sz.y / rows as f64);
        let h_idx = DispHeightIndex::from_blocks(
            &map.blocks,
            bb.min.truncate() - DVec2::splat(64.0),
            bb.max.truncate() + DVec2::splat(64.0),
        );
        let mut raw_wet = vec![false; cols * rows];
        let mut sampled_any = false;
        for r in 0..rows {
            for c in 0..cols {
                let x0 = bb.min.x + c as f64 * dx;
                let y0 = bb.min.y + r as f64 * dy;
                let mut min_g = f64::INFINITY;
                for sy in [0.15, 0.5, 0.85] {
                    for sx in [0.15, 0.5, 0.85] {
                        if let Some(gz) = h_idx.sample_z(x0 + dx * sx, y0 + dy * sy) {
                            min_g = min_g.min(gz);
                            sampled_any = true;
                        }
                    }
                }
                if !min_g.is_finite() || min_g <= bb.max.z + 8.0 {
                    raw_wet[r * cols + c] = true;
                }
            }
        }
        if !sampled_any {
            continue;
        }
        let wet = dilate_mask(&raw_wet, cols, rows, dilate);
        let wet_count = wet.iter().filter(|&&w| w).count();
        let cell_total = cols * rows;
        total_cells += cell_total;
        buried_cells += cell_total.saturating_sub(wet_count);
        if wet_count == 0 || (wet_count as f64 / cell_total as f64) >= WATER_WET_SHARE_CUTOFF {
            continue;
        }
        let rects = merge_any_rects(wet, cols);
        if rects.is_empty() {
            continue;
        }
        let base_name = blk.name.as_deref().unwrap_or(&blk.id);
        let mut pieces = Vec::new();
        for (i, (xs, ys)) in rects.into_iter().enumerate() {
            let x0 = snap_down_16(bb.min.x + xs.start as f64 * dx).max(bb.min.x);
            let x1 = snap_up_16(bb.min.x + xs.end as f64 * dx).min(bb.max.x);
            let y0 = snap_down_16(bb.min.y + ys.start as f64 * dy).max(bb.min.y);
            let y1 = snap_up_16(bb.min.y + ys.end as f64 * dy).min(bb.max.y);
            if x1 - x0 < 16.0 || y1 - y0 < 16.0 {
                continue;
            }
            let pname = format!("{base_name}_trim_{i}");
            if let Ok(mut piece) = Block::from_aabb(
                pname.clone(),
                DVec3::new(x0, y0, bb.min.z),
                DVec3::new(x1, y1, bb.max.z),
                TOOL_NODRAW,
            ) {
                piece.name = Some(pname);
                if let Some(tf) = piece.faces.iter_mut().find(|f| f.plane.normal.z > 0.9) {
                    tf.material = top_face.material.clone();
                    tf.u_axis = top_face.u_axis;
                    tf.v_axis = top_face.v_axis;
                    tf.lightmap_scale = top_face.lightmap_scale;
                    if i == 0 {
                        tf.vmf_side_id = top_face.vmf_side_id;
                    }
                }
                pieces.push(piece);
            }
        }
        if !pieces.is_empty() {
            plan.removed_block_ids.push(blk.id.clone());
            plan.replacement_blocks.extend(pieces);
        }
    }

    if total_cells > 0 {
        plan.buried_pct = (buried_cells as f64 / total_cells as f64) * 100.0;
    }
    let has_water_lod = map
        .entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"));
    if !has_water_lod && has_any_water {
        let center = plan
            .replacement_blocks
            .first()
            .and_then(|b| b.bounds().ok())
            .map(|b| DVec3::new(b.center().x, b.center().y, b.max.z + 64.0))
            .or(first_water_center)
            .unwrap_or(DVec3::new(0.0, 0.0, 64.0));
        plan.ensure_water_lod_control = Some(
            Entity::point("water_lod_control_opt", "water_lod_control")
                .with_name("water_lod_control_opt")
                .with_property("origin", format_origin(center))
                .with_property("cheapwaterstartdistance", "1500")
                .with_property("cheapwaterenddistance", "2500"),
        );
    }
    plan
}

/// Counts distinct non-cheap reflective water `+Z` elevations (`> 4 HU` apart).
pub fn distinct_expensive_water_heights(map: &Map) -> Vec<f64> {
    let mut heights: Vec<f64> = Vec::new();
    for blk in &map.blocks {
        if block_has_displacement(blk) || is_skybox_ring_block(blk) {
            continue;
        }
        let has_expensive_top = blk.faces.iter().any(|f| {
            f.plane.normal.z > 0.9
                && is_water_material(&f.material)
                && !f.material.to_ascii_lowercase().contains("cheap")
        });
        if !has_expensive_top {
            continue;
        }
        let Ok(bb) = blk.bounds() else { continue };
        if !heights.iter().any(|&z| (z - bb.max.z).abs() <= 4.0) {
            heights.push(bb.max.z);
        }
    }
    heights.sort_by(f64::total_cmp);
    heights
}

/// Downsamples flat or unreachable outer Power-3 displacements to Power-2, stitches seams,
/// and optionally applies outer/skybox `dispinfo.flags` collision stripping.
pub fn plan_adaptive_displacement_lod(
    map: &Map,
    flatness_tol_hu: f64,
    strip_outer_hull_coll: bool,
) -> DispLodPlan {
    let tol = if flatness_tol_hu.is_finite() {
        flatness_tol_hu.clamp(0.5, 48.0)
    } else {
        6.0
    };
    let outer_clips = collect_unreachable_hill_aabbs(map);
    let mut blocks = map.blocks.clone();
    let mut downgraded_ids = Vec::new();
    let mut downgraded_tiles = 0usize;
    let mut flags_updated_tiles = 0usize;

    for blk in &mut blocks {
        if !block_has_displacement(blk) {
            continue;
        }
        let is_sky = is_skybox_ring_block(blk);
        let is_outer_clip = blk.bounds().ok().is_some_and(|bb| {
            is_covered_by_aabbs(bb.min.truncate(), bb.max.truncate(), &outer_clips)
        });
        let Ok(rec) = blk.reconstruct() else { continue };
        let mut blk_downgraded = false;

        for rf in &rec.faces {
            let fi = rf.face_index;
            let Some(old_arc) = blk.faces.get(fi).and_then(|f| f.displacement.clone()) else {
                continue;
            };
            let mut working = (*old_arc).clone();
            let mut changed = false;

            if working.power == 3
                && (is_sky
                    || is_outer_clip
                    || is_power3_reducible_to_power2(&working, &rf.vertices, rf.normal_out, tol))
                && let Some(p2) = downsample_power3_to_2(&working, &rf.vertices, rf.normal_out)
            {
                working = p2;
                downgraded_tiles += 1;
                blk_downgraded = true;
                changed = true;
            }
            if strip_outer_hull_coll {
                let want_bits = if is_sky {
                    DISP_FLAGS_SKYBOX_NO_COLL
                } else if is_outer_clip {
                    DISP_FLAG_NO_HULL_COLL
                } else {
                    0
                };
                if want_bits != 0 && (working.flags & want_bits) != want_bits {
                    working.flags |= want_bits;
                    flags_updated_tiles += 1;
                    changed = true;
                }
            }
            if changed {
                blk.faces[fi].displacement = Some(Arc::new(working));
            }
        }
        if blk_downgraded {
            downgraded_ids.push(blk.id.clone());
        }
    }

    if !downgraded_ids.is_empty() {
        let all_disp_ids: Vec<String> = blocks
            .iter()
            .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
            .map(|b| b.id.clone())
            .collect();
        stitch_displacement_seams(&mut blocks, &all_disp_ids);
    }

    let updated_blocks: Vec<Block> = blocks
        .into_iter()
        .zip(map.blocks.iter())
        .filter_map(|(next, prev)| (next != *prev).then_some(next))
        .collect();
    // Each Power-3 (8×8×2 = 128 tris) -> Power-2 (4×4×2 = 32 tris) saves 96 triangles.
    DispLodPlan {
        downgraded_tiles,
        triangles_saved: downgraded_tiles * 96,
        flags_updated_tiles,
        updated_blocks,
    }
}

/// Identifies `prop_static` entities safe to set `"solid" = "0"` (outer border, small foliage,
/// 3D skybox, or unreachable high roof props).
pub fn plan_prop_physics_diet(map: &Map) -> Vec<String> {
    let sky_origin = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin());
    let unreachable = collect_unreachable_hill_aabbs(map);
    let disp_bounds = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
        .filter_map(|b| b.bounds().ok())
        .reduce(|a, b| crate::Aabb {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        });
    let h_idx = disp_bounds.map(|db| {
        DispHeightIndex::from_blocks(
            &map.blocks,
            db.min.truncate() - DVec2::splat(64.0),
            db.max.truncate() + DVec2::splat(64.0),
        )
    });
    let spawns: Vec<DVec3> = map
        .entities
        .iter()
        .filter(|e| {
            let c = e.classname.to_ascii_lowercase();
            c.starts_with("info_player_")
                || c.starts_with("emp_info_player_")
                || c.contains("commander")
        })
        .filter_map(|e| e.origin())
        .collect();

    let mut ids = Vec::new();
    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("prop_static") {
            continue;
        }
        let already_nonsolid = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("solid"))
            .is_some_and(|(_, v)| v.trim() == "0");
        if already_nonsolid {
            continue;
        }
        let Some(origin) = ent.origin() else { continue };
        let model = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let in_skybox = sky_origin.is_some_and(|s| origin.distance_squared(s) < 2048.0 * 2048.0);
        let in_unreachable = unreachable.iter().any(|u| {
            origin.x >= u.min.x && origin.x <= u.max.x && origin.y >= u.min.y && origin.y <= u.max.y
        });
        let small_foliage = is_foliage_model(model) && !is_tree_model(model);
        let high_roof_decor = h_idx
            .as_ref()
            .and_then(|idx| idx.sample_z(origin.x, origin.y))
            .is_some_and(|gz| {
                origin.z > gz + 320.0
                    && !spawns
                        .iter()
                        .any(|sp| sp.distance_squared(origin) < 256.0 * 256.0)
            });
        if in_skybox || in_unreachable || small_foliage || high_roof_decor {
            ids.push(ent.id.clone());
        }
    }
    ids
}

fn is_power3_reducible_to_power2(
    grid: &DisplacementGrid,
    quad_ccw: &[DVec3],
    face_n: DVec3,
    tol_hu: f64,
) -> bool {
    if grid.power != 3 || grid.validate().is_err() {
        return false;
    }
    let Some((pos, _)) = grid.eval_world_positions(quad_ccw, sanitize_face_normal(face_n)) else {
        return false;
    };
    if pos.len() != 81 {
        return false;
    }
    for r in 0..9 {
        for c in 0..9 {
            if (r % 2) == 0 && (c % 2) == 0 {
                continue;
            }
            let r0 = (r / 2) * 2;
            let c0 = (c / 2) * 2;
            let r1 = (r0 + 2).min(8);
            let c1 = (c0 + 2).min(8);
            let tr = if r1 == r0 {
                0.0
            } else {
                (r - r0) as f64 / (r1 - r0) as f64
            };
            let tc = if c1 == c0 {
                0.0
            } else {
                (c - c0) as f64 / (c1 - c0) as f64
            };
            let p00 = pos[r0 * 9 + c0];
            let p10 = pos[r0 * 9 + c1];
            let p01 = pos[r1 * 9 + c0];
            let p11 = pos[r1 * 9 + c1];
            let interp = p00.lerp(p10, tc).lerp(p01.lerp(p11, tc), tr);
            if pos[r * 9 + c].distance(interp) > tol_hu {
                return false;
            }
            let a00 = f64::from(grid.alphas[r0 * 9 + c0]);
            let a10 = f64::from(grid.alphas[r0 * 9 + c1]);
            let a01 = f64::from(grid.alphas[r1 * 9 + c0]);
            let a11 = f64::from(grid.alphas[r1 * 9 + c1]);
            let ai = (a00 + (a10 - a00) * tc) * (1.0 - tr) + (a01 + (a11 - a01) * tc) * tr;
            if (f64::from(grid.alphas[r * 9 + c]) - ai).abs() > 16.0 {
                return false;
            }
        }
    }
    true
}

fn downsample_power3_to_2(
    old: &DisplacementGrid,
    quad_ccw: &[DVec3],
    face_n: DVec3,
) -> Option<DisplacementGrid> {
    if old.power != 3 || old.validate().is_err() {
        return None;
    }
    old.eval_world_positions(quad_ccw, sanitize_face_normal(face_n))?;
    let mut g = DisplacementGrid::flat(2, old.start_pos).ok()?;
    g.elevation = old.elevation;
    g.subdiv = old.subdiv;
    g.flags = old.flags;
    g.allowed_verts = old.allowed_verts;
    g.extra_vmf_blocks = old.extra_vmf_blocks.clone();
    for r in 0..5 {
        for c in 0..5 {
            let (src, dst) = ((r * 2) * 9 + c * 2, r * 5 + c);
            g.normals[dst] = old.normals[src];
            g.distances[dst] = old.distances[src];
            g.offsets[dst] = old.offsets[src];
            g.offset_normals[dst] = old.offset_normals[src];
            g.alphas[dst] = clean_alpha(old.alphas[src]);
        }
    }
    Some(g)
}

fn collect_unreachable_hill_aabbs(map: &Map) -> Vec<crate::Aabb> {
    let mut out = Vec::new();
    for b in &map.blocks {
        let is_outer = b.name.as_deref().is_some_and(|n| {
            n.starts_with(HILL_LIMIT_PREFIX) || n.starts_with(BOUNDARY_WALL_PREFIX)
        });
        if is_outer && let Ok(bb) = b.bounds() {
            out.push(bb);
        }
    }
    for e in &map.entities {
        if e.name
            .as_deref()
            .is_some_and(|n| n.starts_with(HILL_LIMIT_PREFIX))
        {
            for b in &e.blocks {
                if let Ok(bb) = b.bounds() {
                    out.push(bb);
                }
            }
        }
    }
    out
}

fn is_covered_by_aabbs(lo: DVec2, hi: DVec2, aabbs: &[crate::Aabb]) -> bool {
    if aabbs.is_empty() {
        return false;
    }
    let samples = [
        lo.lerp(hi, 0.5),
        DVec2::new(lo.x + (hi.x - lo.x) * 0.25, lo.y + (hi.y - lo.y) * 0.25),
        DVec2::new(lo.x + (hi.x - lo.x) * 0.75, lo.y + (hi.y - lo.y) * 0.25),
        DVec2::new(lo.x + (hi.x - lo.x) * 0.25, lo.y + (hi.y - lo.y) * 0.75),
        DVec2::new(lo.x + (hi.x - lo.x) * 0.75, lo.y + (hi.y - lo.y) * 0.75),
    ];
    samples.iter().all(|p| {
        aabbs
            .iter()
            .any(|a| p.x >= a.min.x && p.x <= a.max.x && p.y >= a.min.y && p.y <= a.max.y)
    })
}

fn dilate_mask(src: &[bool], cols: usize, rows: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut dst = vec![false; src.len()];
    let r = radius as isize;
    for y in 0..rows {
        for x in 0..cols {
            if !src[y * cols + x] {
                continue;
            }
            for dy in -r..=r {
                let ny = y as isize + dy;
                if ny < 0 || ny >= rows as isize {
                    continue;
                }
                for dx in -r..=r {
                    let nx = x as isize + dx;
                    if nx >= 0 && nx < cols as isize {
                        dst[ny as usize * cols + nx as usize] = true;
                    }
                }
            }
        }
    }
    dst
}

fn merge_any_rects(
    mask: Vec<bool>,
    cols: usize,
) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let mut rects = merge(mask.clone(), cols);
    let mut covered = BTreeSet::new();
    for (xs, ys) in &rects {
        for y in ys.clone() {
            for x in xs.clone() {
                covered.insert(y * cols + x);
            }
        }
    }
    let rows = mask.len() / cols;
    for y in 0..rows {
        let mut x = 0;
        while x < cols {
            if mask[y * cols + x] && !covered.contains(&(y * cols + x)) {
                let x0 = x;
                while x < cols && mask[y * cols + x] && !covered.contains(&(y * cols + x)) {
                    x += 1;
                }
                rects.push((x0..x, y..y + 1));
            } else {
                x += 1;
            }
        }
    }
    rects
}
