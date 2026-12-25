//! Geometry & VMF block builders for the 3-ring 1:16 3D-skybox generator:
//! Power-3/Power-2 tile sculpting, T-junction seam stitching, sealed skybox shell slabs,
//! cheap `$forcecheap 1` ocean brush, interior underlay, and cloud-sea sheets.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::{DVec2, DVec3};

use crate::blend_layers::BlendLayers;
use crate::disp_grid::{DisplacementGrid, clean_alpha, sanitize_face_normal};
use crate::disp_stitch::create_displacement_on_block;
use crate::disp_water::is_water_material;
use crate::model::{Block, Entity, Map};
use crate::skybox_ring::{SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL};
use crate::skybox_ring_field::SkyboxField;

pub(crate) const SKYBOX_SCALE: f64 = 16.0;
pub(crate) const BLOCK_PREFIX: &str = "sky3d_";
pub(crate) const TOOL_SKYBOX: &str = "TOOLS/TOOLSSKYBOX";
pub(crate) const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
/// Source dispinfo collision-disable bitmask: `2 (NO_PHYSICS) | 4 (NO_HULL) | 8 (NO_RAY) = 14`.
pub(crate) const DISP_FLAGS_NO_COLLISION: u32 = 14;
const SHELL_WALL_THICKNESS_HU: f64 = 16.0;

/// Grid specification for one 1:16-scale 3D-skybox displacement tile.
pub(crate) struct RingTileSpec {
    pub(crate) col: usize,
    pub(crate) row: usize,
    pub(crate) ring_index: usize,
    pub(crate) power: u8,
    pub(crate) x0_sky: f64,
    pub(crate) x1_sky: f64,
    pub(crate) y0_sky: f64,
    pub(crate) y1_sky: f64,
    pub(crate) sew_w: bool,
    pub(crate) sew_e: bool,
    pub(crate) sew_s: bool,
    pub(crate) sew_n: bool,
    pub(crate) seam_rock_w: bool,
    pub(crate) seam_rock_e: bool,
    pub(crate) seam_rock_s: bool,
    pub(crate) seam_rock_n: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sculpted_ring_tile(
    spec: &RingTileSpec,
    sky_origin: DVec3,
    tile_bot_z: f64,
    base_sky_z: f64,
    ring_mat: &str,
    layers: BlendLayers,
    is_alpine_snow: bool,
    side_id: u64,
    field: &SkyboxField,
) -> Result<(Block, f64, f64), String> {
    let id = format!(
        "{BLOCK_PREFIX}tile_r{}_{}_{}",
        spec.ring_index, spec.col, spec.row
    );
    let lo = DVec3::new(spec.x0_sky, spec.y0_sky, tile_bot_z);
    let hi = DVec3::new(spec.x1_sky, spec.y1_sky, base_sky_z);
    let mut blk = Block::from_aabb(&id, lo, hi, TOOL_NODRAW).map_err(|e| e.to_string())?;
    blk.name = Some(id.clone());
    let top_idx = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .ok_or_else(|| format!("missing +Z face on skybox tile {id}"))?;
    let uv_scale = match spec.ring_index {
        1 => 0.25 / SKYBOX_SCALE,
        2 => 0.50 / SKYBOX_SCALE,
        _ => 1.0 / SKYBOX_SCALE,
    };
    let span_max = (spec.x1_sky - spec.x0_sky).max(spec.y1_sky - spec.y0_sky);
    let base_lm = match spec.ring_index {
        1 => 4u32,
        2 => 16u32,
        _ => 64u32,
    };
    let safe_lm = ((span_max / 112.0).ceil() as u32).max(base_lm);
    blk.faces[top_idx].material = ring_mat.to_owned();
    blk.faces[top_idx].u_axis.scale = uv_scale;
    blk.faces[top_idx].v_axis.scale = uv_scale;
    blk.faces[top_idx].lightmap_scale = safe_lm.next_power_of_two().clamp(4, 128);
    blk.faces[top_idx].vmf_side_id = Some(side_id);

    create_displacement_on_block(&mut blk, &[top_idx], spec.power).map_err(|e| e.to_string())?;
    let rec = blk.reconstruct().map_err(|e| e.to_string())?;
    let rf = rec
        .faces
        .iter()
        .find(|f| f.face_index == top_idx)
        .ok_or_else(|| format!("missing reconstructed top face on {id}"))?;
    let face_n = sanitize_face_normal(rf.normal_out);

    let grid_arc = blk.faces[top_idx]
        .displacement
        .as_mut()
        .ok_or_else(|| format!("missing displacement grid on {id}"))?;
    let grid = Arc::make_mut(grid_arc);
    grid.flags = DISP_FLAGS_NO_COLLISION;
    let (_, base_positions) = grid
        .eval_world_positions(&rf.vertices, face_n)
        .ok_or_else(|| format!("failed to evaluate skybox tile base positions on {id}"))?;
    let side = grid.side();
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut world_zs = Vec::with_capacity(base_positions.len());

    for (i, &bp) in base_positions.iter().enumerate() {
        let wx = (bp.x - sky_origin.x) * SKYBOX_SCALE;
        let wy = (bp.y - sky_origin.y) * SKYBOX_SCALE;
        let s = field.eval(wx, wy, true);
        let tz = sky_origin.z + s.world_z / SKYBOX_SCALE;
        min_z = min_z.min(tz);
        max_z = max_z.max(tz);
        let tp = DVec3::new(bp.x, bp.y, tz);
        grid.set_vertex_world_pos(i / side, i % side, bp, face_n, tp);
        world_zs.push(tz);

        let on_w = (bp.x - spec.x0_sky).abs() <= 1e-3;
        let on_e = (bp.x - spec.x1_sky).abs() <= 1e-3;
        let on_s = (bp.y - spec.y0_sky).abs() <= 1e-3;
        let on_n = (bp.y - spec.y1_sky).abs() <= 1e-3;
        let force_rock = (spec.seam_rock_w && on_w)
            || (spec.seam_rock_e && on_e)
            || (spec.seam_rock_s && on_s)
            || (spec.seam_rock_n && on_n);
        let alpha = field.eval_alpha(wx, wy, &s, layers, is_alpine_snow, force_rock);
        grid.alphas[i] = clean_alpha(alpha);
    }

    // Enforce exact T-junction collinearity on Power-3 Ring-2 edges bordering Power-2 Ring-3.
    if spec.power > 2 && (spec.sew_w || spec.sew_e || spec.sew_s || spec.sew_n) {
        sew_edge_midpoints(grid, &base_positions, spec, face_n, &mut world_zs);
    }
    Ok((blk, min_z, max_z))
}

fn sew_edge_midpoints(
    grid: &mut DisplacementGrid,
    base_positions: &[DVec3],
    spec: &RingTileSpec,
    face_n: DVec3,
    world_zs: &mut [f64],
) {
    let side = grid.side();
    let mut fix_edge = |indices: Vec<usize>| {
        let mut idx = 1usize;
        while idx + 1 < indices.len() {
            let (i_prev, i_mid, i_next) = (indices[idx - 1], indices[idx], indices[idx + 1]);
            let avg_z = 0.5 * (world_zs[i_prev] + world_zs[i_next]);
            world_zs[i_mid] = avg_z;
            let bp = base_positions[i_mid];
            grid.set_vertex_world_pos(
                i_mid / side,
                i_mid % side,
                bp,
                face_n,
                DVec3::new(bp.x, bp.y, avg_z),
            );
            grid.alphas[i_mid] = clean_alpha(0.5 * (grid.alphas[i_prev] + grid.alphas[i_next]));
            idx += 2;
        }
    };
    let collect_sorted = |pred: &dyn Fn(DVec3) -> bool, by_y: bool| -> Vec<usize> {
        let mut v: Vec<(f64, usize)> = base_positions
            .iter()
            .enumerate()
            .filter(|(_, p)| pred(**p))
            .map(|(i, p)| (if by_y { p.y } else { p.x }, i))
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v.into_iter().map(|(_, i)| i).collect()
    };
    if spec.sew_w {
        fix_edge(collect_sorted(&|p| (p.x - spec.x0_sky).abs() <= 1e-3, true));
    }
    if spec.sew_e {
        fix_edge(collect_sorted(&|p| (p.x - spec.x1_sky).abs() <= 1e-3, true));
    }
    if spec.sew_s {
        fix_edge(collect_sorted(
            &|p| (p.y - spec.y0_sky).abs() <= 1e-3,
            false,
        ));
    }
    if spec.sew_n {
        fix_edge(collect_sorted(
            &|p| (p.y - spec.y1_sky).abs() <= 1e-3,
            false,
        ));
    }
}

pub(crate) fn build_skybox_shell(min: DVec3, max: DVec3) -> Result<Vec<Block>, String> {
    let t = SHELL_WALL_THICKNESS_HU;
    let specs = [
        (
            "floor",
            [min.x - t, min.y - t, min.z - t],
            [max.x + t, max.y + t, min.z],
        ),
        (
            "ceiling",
            [min.x - t, min.y - t, max.z],
            [max.x + t, max.y + t, max.z + t],
        ),
        ("west", [min.x - t, min.y, min.z], [min.x, max.y, max.z]),
        ("east", [max.x, min.y, min.z], [max.x + t, max.y, max.z]),
        (
            "south",
            [min.x - t, min.y - t, min.z],
            [max.x + t, min.y, max.z],
        ),
        (
            "north",
            [min.x - t, max.y, min.z],
            [max.x + t, max.y + t, max.z],
        ),
    ];
    let mut out = Vec::with_capacity(6);
    for (name, lo, hi) in specs {
        let id = format!("{BLOCK_PREFIX}shell_{name}");
        let mut b = Block::from_aabb(
            &id,
            DVec3::from_array(lo),
            DVec3::from_array(hi),
            TOOL_SKYBOX,
        )
        .map_err(|e| e.to_string())?;
        b.name = Some(id);
        out.push(b);
    }
    Ok(out)
}

/// Builds tiled non-overlapping 1:16 ocean perimeter strips outside `in_min..in_max` (with a
/// 2 HU tuck beneath the playable water rim) so VBSP never splits a single water side into >64
/// overlay faces and never wastes water geometry under the playable center.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ocean_water_strips(
    in_min: DVec2,
    in_max: DVec2,
    sea_min: DVec2,
    sea_max: DVec2,
    bot_z: f64,
    top_z: f64,
    water_mat: &str,
    south: bool,
    north: bool,
    west: bool,
    east: bool,
    next_side_id: &mut u64,
) -> Result<(Vec<Block>, Vec<u64>), String> {
    const MAX_STRIP_SPAN_SKY: f64 = 3072.0;
    let tuck = 2.0; // 32 world-HU overlap beneath playable rim prevents hairline cracks
    let mut rects: Vec<(f64, f64, f64, f64)> = Vec::new();
    let y_mid_lo = if south { in_min.y + tuck } else { sea_min.y };
    let y_mid_hi = if north { in_max.y - tuck } else { sea_max.y };
    if south && in_min.y + tuck > sea_min.y + 4.0 {
        rects.push((sea_min.x, sea_max.x, sea_min.y, in_min.y + tuck));
    }
    if north && sea_max.y > in_max.y - tuck + 4.0 {
        rects.push((sea_min.x, sea_max.x, in_max.y - tuck, sea_max.y));
    }
    if west && in_min.x + tuck > sea_min.x + 4.0 && y_mid_hi > y_mid_lo + 4.0 {
        rects.push((sea_min.x, in_min.x + tuck, y_mid_lo, y_mid_hi));
    }
    if east && sea_max.x > in_max.x - tuck + 4.0 && y_mid_hi > y_mid_lo + 4.0 {
        rects.push((in_max.x - tuck, sea_max.x, y_mid_lo, y_mid_hi));
    }

    let mut blocks = Vec::new();
    let mut side_ids = Vec::new();
    for (x0, x1, y0, y1) in rects {
        let nx = (((x1 - x0) / MAX_STRIP_SPAN_SKY).ceil() as usize).max(1);
        let ny = (((y1 - y0) / MAX_STRIP_SPAN_SKY).ceil() as usize).max(1);
        for iy in 0..ny {
            let sy0 = y0 + (y1 - y0) * (iy as f64 / ny as f64);
            let sy1 = y0 + (y1 - y0) * ((iy + 1) as f64 / ny as f64);
            for ix in 0..nx {
                let sx0 = x0 + (x1 - x0) * (ix as f64 / nx as f64);
                let sx1 = x0 + (x1 - x0) * ((ix + 1) as f64 / nx as f64);
                let sid = *next_side_id;
                *next_side_id = next_side_id.saturating_add(1);
                let idx = blocks.len();
                let id = format!("{BLOCK_PREFIX}water_sea_{idx}");
                let mut b = Block::from_aabb(
                    &id,
                    DVec3::new(sx0, sy0, bot_z),
                    DVec3::new(sx1, sy1, top_z),
                    TOOL_NODRAW,
                )
                .map_err(|e| e.to_string())?;
                b.name = Some(id);
                if let Some(top) = b.faces.iter_mut().find(|f| f.plane.normal.z > 0.9) {
                    top.material = water_mat.to_owned();
                    top.u_axis.scale = 0.25 / SKYBOX_SCALE;
                    top.v_axis.scale = 0.25 / SKYBOX_SCALE;
                    top.lightmap_scale = 64;
                    top.vmf_side_id = Some(sid);
                }
                blocks.push(b);
                side_ids.push(sid);
            }
        }
    }
    Ok((blocks, side_ids))
}

pub(crate) fn build_cloud_sheet(
    idx: usize,
    out_min: DVec2,
    out_max: DVec2,
    bot_z: f64,
    top_z: f64,
    mat: &str,
) -> Result<Entity, String> {
    let bid = format!("{BLOCK_PREFIX}cloud_sea_{idx}");
    let mut b = Block::from_aabb(
        &bid,
        DVec3::new(out_min.x, out_min.y, bot_z),
        DVec3::new(out_max.x, out_max.y, top_z),
        TOOL_NODRAW,
    )
    .map_err(|e| e.to_string())?;
    b.name = Some(bid.clone());
    if let Some(top) = b.faces.iter_mut().find(|f| f.plane.normal.z > 0.9) {
        let span_max = (out_max.x - out_min.x).max(out_max.y - out_min.y);
        top.material = mat.to_owned();
        top.lightmap_scale = ((span_max / 112.0).ceil() as u32)
            .next_power_of_two()
            .clamp(16, 128);
    }
    Ok(Entity::brush(&bid, "func_detail", vec![b])
        .with_name(bid)
        .with_property(SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL))
}

/// Returns `true` when `block` belongs to a generated 1:16-scale 3D-skybox compartment.
pub fn is_skybox_ring_block(block: &Block) -> bool {
    let tagged_name = |s: &str| s.starts_with(BLOCK_PREFIX) || s.contains("_omni_skybox_ring");
    if tagged_name(&block.id) || block.name.as_deref().is_some_and(tagged_name) {
        return true;
    }
    block.editor_meta.as_ref().is_some_and(|meta| {
        meta.extra_properties.iter().any(|(k, v)| {
            (k.eq_ignore_ascii_case(SKYBOX_RING_TAG_KEY) && v == SKYBOX_RING_TAG_VAL)
                || k.eq_ignore_ascii_case("_omni_skybox_ring")
        })
    })
}

pub(crate) fn detect_playable_water(playable: &[&Block]) -> Option<(f64, String)> {
    let mut best: Option<(f64, String)> = None;
    for b in playable {
        let Some(wf) = b
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9 && is_water_material(&f.material))
        else {
            continue;
        };
        if let Ok(aabb) = b.bounds()
            && best.as_ref().is_none_or(|(z, _)| aabb.max.z > *z)
        {
            best = Some((aabb.max.z, wf.material.clone()));
        }
    }
    best
}

pub(crate) fn collect_playable_xy_bounds(
    playable: &[&Block],
    disps: &[Block],
) -> Option<(DVec2, DVec2)> {
    if !disps.is_empty() {
        let refs: Vec<&Block> = disps.iter().collect();
        if let Some(b) = collect_xy_bounds(&refs) {
            return Some(b);
        }
    }
    let non_sky: Vec<&Block> = playable
        .iter()
        .copied()
        .filter(|b| {
            !b.faces.iter().all(|f| {
                f.material
                    .trim()
                    .to_ascii_lowercase()
                    .contains("toolsskybox")
            })
        })
        .collect();
    if !non_sky.is_empty()
        && let Some(b) = collect_xy_bounds(&non_sky)
    {
        return Some(b);
    }
    collect_xy_bounds(playable)
}

pub(crate) fn collect_xy_bounds(blocks: &[&Block]) -> Option<(DVec2, DVec2)> {
    let (mut mn, mut mx) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    let mut any = false;
    for b in blocks {
        if let Ok(aabb) = b.bounds() {
            mn = mn.min(aabb.min.truncate());
            mx = mx.max(aabb.max.truncate());
            any = true;
        }
    }
    (any && mn.is_finite() && mx.is_finite()).then_some((mn, mx))
}

pub(crate) fn compute_fallback_border_z(playable: &[&Block], disps: &[Block]) -> f64 {
    if let Some(first) = disps.first()
        && let Ok(aabb) = first.bounds()
    {
        return aabb.max.z;
    }
    playable
        .iter()
        .filter(|b| {
            !b.faces.iter().all(|f| {
                f.material
                    .trim()
                    .to_ascii_lowercase()
                    .contains("toolsskybox")
            })
        })
        .filter_map(|b| b.bounds().ok())
        .map(|a| a.max.z)
        .reduce(f64::min)
        .unwrap_or(0.0)
}

pub(crate) fn max_side_id(map: &Map) -> u64 {
    let used: BTreeSet<u64> = map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
        .flat_map(|b| b.faces.iter())
        .filter_map(|f| f.vmf_side_id)
        .collect();
    used.into_iter().next_back().unwrap_or(0)
}

pub(crate) fn parse_rgb_u8(raw: &str, fallback: [u8; 3]) -> [u8; 3] {
    let nums: Vec<u8> = raw
        .split_whitespace()
        .filter_map(|tok| tok.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 255.0).round() as u8)
        .take(3)
        .collect();
    if nums.len() == 3 {
        [nums[0], nums[1], nums[2]]
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn snap_down_16(v: f64) -> f64 {
    (v / 16.0).floor() * 16.0
}
#[inline]
pub(crate) fn snap_up_16(v: f64) -> f64 {
    (v / 16.0).ceil() * 16.0
}
#[inline]
pub(crate) fn finite_or(v: f64, fb: f64) -> f64 {
    if v.is_finite() { v } else { fb }
}
