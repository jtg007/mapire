//! Manual VIS polygon hill cores, Max-Safe-Z terrain snapping & height unification,
//! 2-click vertical valley hint curtains, puncture detection, and instant Live VIS X-Ray.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::disp_stitch::DispHeightIndex;
use crate::hill_blockers::{HILL_HINT_NAME, trim_hill_core};
use crate::map_opt_vis::{
    CELL_HU, DEFAULT_COVER_HU, MANUAL_CHOKE_HINT_PREFIX, MANUAL_HILL_CORE_PREFIX,
    build_sky_hint_block, collect_playable_terrain_cells, evaluate_vis_plane_benefit,
    is_choke_hint_block, is_vis_core_block,
};
use crate::map_opt_vis_choke::{best_plane_z, mark_existing_cores, solid_mask};
use crate::model::{Block, Map};
use crate::polygon_decomp::{extrude_convex_ccw_xy, extrude_polygon_2d};
use crate::skybox_ring_geom::{snap_down_16, snap_up_16};
use crate::vis_helpers::{TOOL_HINT, TOOL_NODRAW, TOOL_SKIP};

/// Result of snapping or unifying manual/auto hill cores safely below terrain.
#[derive(Debug, Clone, PartialEq)]
pub struct ManualCoreSnapPlan {
    pub replacements: Vec<(String, Vec<Block>)>,
    pub hint_plane: Option<Block>,
    pub plane_z: Option<f64>,
}

/// Instant editor-side VIS X-Ray preview snapshot from an observer camera position.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct VisXraySnapshot {
    pub observer_pos: [f64; 3],
    pub plane_z: Option<f64>,
    pub hidden_pct: f64,
    /// `(center_xyz, half_extent_hu, class: 0=hidden green, 1=partial amber, 2=visible red)`.
    pub cells: Vec<([f64; 3], f32, u8)>,
    /// Unblocked ridge-leak rays `[(start, end)]` showing where visibility escapes over a hill.
    pub leak_rays: Vec<([f64; 3], [f64; 3])>,
}

/// Builds a manual convex `TOOLS/TOOLSNODRAW` hill core extruded safely below terrain.
pub fn build_manual_hill_core_polygon(
    map: &Map,
    points_xy: &[[f64; 2]],
    cover_hu: f64,
    target_top_z: Option<f64>,
) -> Result<(Vec<Block>, f64), String> {
    if points_xy.len() < 3 {
        return Err("manual hill polygon requires at least 3 points".to_owned());
    }
    let cover = if cover_hu.is_finite() {
        cover_hu.clamp(16.0, 256.0)
    } else {
        DEFAULT_COVER_HU
    };
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for &[x, y] in points_xy {
        if !x.is_finite() || !y.is_finite() {
            return Err("manual hill polygon coordinates must be finite".to_owned());
        }
        lo = lo.min(DVec2::new(x, y));
        hi = hi.max(DVec2::new(x, y));
    }
    let h_idx = DispHeightIndex::from_blocks(
        &map.blocks,
        lo - DVec2::splat(64.0),
        hi + DVec2::splat(64.0),
    );
    let min_ground = sample_min_ground_in_polygon(points_xy, lo, hi, &h_idx)
        .ok_or_else(|| "no playable displacement terrain found inside polygon".to_owned())?;
    let max_safe_z = snap_down_16(min_ground - cover);
    let bottom_z = collect_playable_terrain_cells(map)
        .map_or_else(|| snap_down_16(min_ground - 512.0), |(_, a)| a.bottom_z);
    let z_max = target_top_z
        .filter(|z| z.is_finite())
        .map_or(max_safe_z, |z| snap_down_16(z).min(max_safe_z));
    if z_max - bottom_z < 16.0 {
        return Err("terrain inside polygon is too low to fit a buried nodraw core".to_owned());
    }
    let mut blocks =
        extrude_polygon_2d(points_xy, bottom_z, z_max, TOOL_NODRAW).map_err(|e| e.to_string())?;
    let existing = map
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with(MANUAL_HILL_CORE_PREFIX))
        })
        .count();
    for (i, blk) in blocks.iter_mut().enumerate() {
        blk.name = Some(format!("{MANUAL_HILL_CORE_PREFIX}{}", existing + i));
    }
    Ok((blocks, z_max))
}

/// Snaps selected (or all) hill cores safely below terrain, optionally unifying height & sky hint.
pub fn snap_hill_cores_below_terrain(
    map: &Map,
    targets: &[String],
    cover_hu: f64,
    unify_and_cap_hint: bool,
) -> Result<ManualCoreSnapPlan, String> {
    let cover = if cover_hu.is_finite() {
        cover_hu.clamp(16.0, 256.0)
    } else {
        DEFAULT_COVER_HU
    };
    let cores: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| {
            if targets.is_empty() {
                is_vis_core_block(b)
            } else {
                targets
                    .iter()
                    .any(|t| t == &b.id || b.name.as_deref() == Some(t.as_str()))
            }
        })
        .collect();
    if cores.is_empty() {
        return Err("no hill core blocks found to snap".to_owned());
    }
    let area = collect_playable_terrain_cells(map).map(|(_, a)| a);
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for c in &cores {
        if let Ok(bb) = c.bounds() {
            lo = lo.min(bb.min.truncate());
            hi = hi.max(bb.max.truncate());
        }
    }
    let h_idx = DispHeightIndex::from_blocks(
        &map.blocks,
        lo - DVec2::splat(64.0),
        hi + DVec2::splat(64.0),
    );
    let mut safe_tops = Vec::with_capacity(cores.len());
    for c in &cores {
        let bb = c.bounds().map_err(|e| e.to_string())?;
        let min_g = sample_min_ground_in_aabb(bb.min.truncate(), bb.max.truncate(), &h_idx)
            .unwrap_or(bb.max.z + cover);
        safe_tops.push((c, bb, snap_down_16(min_g - cover)));
    }
    let unified_z = if unify_and_cap_hint {
        let z = safe_tops
            .iter()
            .map(|(_, _, sz)| *sz)
            .fold(f64::INFINITY, f64::min);
        z.is_finite().then_some(z)
    } else {
        None
    };

    let mut replacements = Vec::new();
    for (core, bb, safe_z) in safe_tops {
        let target_z = unified_z.unwrap_or(safe_z);
        if target_z <= bb.min.z + 16.0 {
            replacements.push((core.id.clone(), trim_hill_core(map, core)));
            continue;
        }
        let mut updated = (*core).clone();
        for face in &mut updated.faces {
            if face.plane.normal.z > 0.9 {
                face.plane.distance = target_z;
            }
        }
        if updated.validate().is_ok() {
            replacements.push((core.id.clone(), vec![updated]));
        }
    }
    let hint_plane = match (unify_and_cap_hint, unified_z, area) {
        (true, Some(uz), Some(a)) => build_sky_hint_block(&a, uz),
        _ => None,
    };
    Ok(ManualCoreSnapPlan {
        replacements,
        hint_plane,
        plane_z: unified_z,
    })
}

/// Builds a `16 HU`-thick vertical `TOOLSSKIP` curtain with 1 vertical `TOOLSHINT` face.
pub fn build_vertical_hint_curtain(
    map: &Map,
    start_xy: [f64; 2],
    end_xy: [f64; 2],
    plane_z_override: Option<f64>,
) -> Result<Block, String> {
    let (a, b) = (DVec2::from_array(start_xy), DVec2::from_array(end_xy));
    if !a.is_finite() || !b.is_finite() {
        return Err("curtain endpoints must be finite".to_owned());
    }
    let d = b - a;
    let len = d.length();
    if len < 32.0 {
        return Err("vertical hint curtain must span at least 32 HU".to_owned());
    }
    let right = DVec2::new(d.y / len, -d.x / len);
    let pts = [
        a + right * 8.0,
        b + right * 8.0,
        b - right * 8.0,
        a - right * 8.0,
    ];
    let existing_hint_z = map
        .blocks
        .iter()
        .find(|blk| blk.name.as_deref() == Some(HILL_HINT_NAME))
        .and_then(|blk| blk.bounds().ok().map(|bb| bb.min.z));
    let (lo, hi) = (a.min(b) - DVec2::splat(64.0), a.max(b) + DVec2::splat(64.0));
    let h_idx = DispHeightIndex::from_blocks(&map.blocks, lo, hi);
    let (mut min_g, mut max_g) = (f64::INFINITY, f64::NEG_INFINITY);
    let steps = ((len / 64.0).ceil() as usize).clamp(4, 64);
    for i in 0..=steps {
        let p = a.lerp(b, i as f64 / steps as f64);
        if let Some(gz) = h_idx.sample_z(p.x, p.y) {
            min_g = min_g.min(gz);
            max_g = max_g.max(gz);
        }
    }
    let z_min = if min_g.is_finite() {
        snap_down_16(min_g - 16.0)
    } else {
        0.0
    };
    let z_max = plane_z_override
        .filter(|z| z.is_finite())
        .or(existing_hint_z)
        .or_else(|| evaluate_vis_plane_benefit(map, None).map(|(z, _)| z))
        .unwrap_or_else(|| {
            snap_up_16(if max_g.is_finite() {
                max_g + 384.0
            } else {
                z_min + 512.0
            })
        });
    if z_max - z_min < 32.0 {
        return Err("vertical hint curtain top Z must sit at least 32 HU above ground".to_owned());
    }
    let idx = map
        .blocks
        .iter()
        .filter(|blk| {
            blk.name
                .as_deref()
                .is_some_and(|n| n.starts_with(MANUAL_CHOKE_HINT_PREFIX))
        })
        .count();
    let name = format!("{MANUAL_CHOKE_HINT_PREFIX}{idx}");
    let mut blk =
        extrude_convex_ccw_xy(&name, &pts, z_min, z_max, TOOL_SKIP).map_err(|e| e.to_string())?;
    blk.name = Some(name);
    for face in &mut blk.faces {
        if face.plane.normal.truncate().dot(right) > 0.9 {
            face.material = TOOL_HINT.to_owned();
            break;
        }
    }
    Ok(blk)
}

/// Detects hill cores that poke within `< min_cover_hu` of (or above) displacement terrain.
pub fn detect_poking_vis_cores(map: &Map, min_cover_hu: f64) -> Vec<(String, [f64; 3])> {
    let cores: Vec<&Block> = map.blocks.iter().filter(|b| is_vis_core_block(b)).collect();
    if cores.is_empty() {
        return Vec::new();
    }
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for c in &cores {
        if let Ok(bb) = c.bounds() {
            lo = lo.min(bb.min.truncate());
            hi = hi.max(bb.max.truncate());
        }
    }
    let h_idx = DispHeightIndex::from_blocks(
        &map.blocks,
        lo - DVec2::splat(64.0),
        hi + DVec2::splat(64.0),
    );
    let tol = min_cover_hu.clamp(0.0, 64.0);
    let mut out = Vec::new();
    for c in cores {
        let Ok(bb) = c.bounds() else { continue };
        let size = bb.max.truncate() - bb.min.truncate();
        let nx = ((size.x / 128.0).ceil() as usize).clamp(2, 16);
        let ny = ((size.y / 128.0).ceil() as usize).clamp(2, 16);
        'probe: for iy in 0..=ny {
            let y = bb.min.y + size.y * (iy as f64 / ny as f64);
            for ix in 0..=nx {
                let x = bb.min.x + size.x * (ix as f64 / nx as f64);
                if let Some(gz) = h_idx.sample_z(x, y)
                    && bb.max.z > gz - tol
                {
                    out.push((c.id.clone(), [x, y, bb.max.z.max(gz) + 8.0]));
                    break 'probe;
                }
            }
        }
    }
    out
}

/// Instant editor-side VIS X-Ray visibility map from `observer_pos` (no VBSP/VVIS needed).
pub fn compute_live_vis_xray(
    map: &Map,
    observer_pos: [f64; 3],
    preview_plane_z: Option<f64>,
) -> VisXraySnapshot {
    let Some((cells, area)) = collect_playable_terrain_cells(map) else {
        return VisXraySnapshot {
            observer_pos,
            ..Default::default()
        };
    };
    let plane_z = preview_plane_z
        .filter(|z| z.is_finite())
        .or_else(|| {
            map.blocks
                .iter()
                .find(|b| b.name.as_deref() == Some(HILL_HINT_NAME))
                .and_then(|b| b.bounds().ok().map(|bb| bb.min.z))
        })
        .or_else(|| best_plane_z(&cells, &area, DEFAULT_COVER_HU));
    let Some(pz) = plane_z else {
        return VisXraySnapshot {
            observer_pos,
            ..Default::default()
        };
    };
    let cores: Vec<&Block> = map.blocks.iter().filter(|b| is_vis_core_block(b)).collect();
    let choke_segs: Vec<(DVec2, DVec2)> = map
        .blocks
        .iter()
        .filter(|b| is_choke_hint_block(b))
        .filter_map(choke_curtain_segment_xy)
        .collect();
    let mut blocked = vec![false; cells.cols * cells.rows];
    if cores.is_empty() {
        blocked = solid_mask(&cells, pz, DEFAULT_COVER_HU);
    } else {
        mark_existing_cores(&cells, &area, &cores, &mut blocked);
    }
    let obs = DVec3::from_array(observer_pos);
    let ox = ((obs.x / CELL_HU) - cells.first.x)
        .floor()
        .clamp(0.0, (cells.cols - 1) as f64) as usize;
    let oy = ((obs.y / CELL_HU) - cells.first.y)
        .floor()
        .clamp(0.0, (cells.rows - 1) as f64) as usize;
    let obs_above = obs.z >= pz;

    let stride = (cells.cols.max(cells.rows) / 28).max(1);
    let half_ext = (CELL_HU * stride as f64 * 0.44) as f32;
    let mut out_cells = Vec::new();
    let mut leak_rays = Vec::new();
    let (mut open_total, mut hidden_total) = (0usize, 0usize);

    for y in (0..cells.rows).step_by(stride) {
        for x in (0..cells.cols).step_by(stride) {
            let (low, high) = cells.range[y * cells.cols + x];
            if !low.is_finite() || blocked[y * cells.cols + x] {
                continue;
            }
            open_total += 1;
            let ctr = cells.cell_center(x, y, &area);
            let target_above = high >= pz;
            let mut is_hidden = false;
            let mut choke_crossings = 0usize;
            if !obs_above && !target_above {
                let steps = ox.abs_diff(x).max(oy.abs_diff(y)).max(1);
                is_hidden = (1..steps).any(|s| {
                    let cx = (ox * (steps - s) + x * s + steps / 2) / steps;
                    let cy = (oy * (steps - s) + y * s + steps / 2) / steps;
                    blocked[cy * cells.cols + cx]
                });
                if !is_hidden && !choke_segs.is_empty() {
                    let o2 = obs.truncate();
                    choke_crossings = choke_segs
                        .iter()
                        .filter(|&&(a, b)| segments_cross_2d(o2, ctr, a, b))
                        .count();
                }
            }
            let class = if is_hidden || choke_crossings >= 2 {
                hidden_total += 1;
                0u8
            } else if target_above || obs_above || choke_crossings == 1 {
                1u8
            } else {
                if leak_rays.len() < 16 && ox.abs_diff(x) + oy.abs_diff(y) >= 6 {
                    let obs_z = cells.range[oy * cells.cols + ox]
                        .1
                        .max(obs.z)
                        .min(pz - 16.0);
                    leak_rays.push(([obs.x, obs.y, obs_z + 32.0], [ctr.x, ctr.y, high + 32.0]));
                }
                2u8
            };
            out_cells.push(([ctr.x, ctr.y, high + 12.0], half_ext, class));
        }
    }
    let hidden_pct = if open_total == 0 {
        0.0
    } else {
        (hidden_total as f64 / open_total as f64) * 100.0
    };
    VisXraySnapshot {
        observer_pos,
        plane_z: Some(pz),
        hidden_pct,
        cells: out_cells,
        leak_rays,
    }
}

fn sample_min_ground_in_polygon(
    pts: &[[f64; 2]],
    lo: DVec2,
    hi: DVec2,
    h_idx: &DispHeightIndex,
) -> Option<f64> {
    let mut min_z = f64::INFINITY;
    for i in 0..pts.len() {
        let a = DVec2::from_array(pts[i]);
        let b = DVec2::from_array(pts[(i + 1) % pts.len()]);
        for s in 0..=4 {
            let p = a.lerp(b, s as f64 * 0.25);
            if let Some(gz) = h_idx.sample_z(p.x, p.y) {
                min_z = min_z.min(gz);
            }
        }
    }
    let span = hi - lo;
    let nx = ((span.x / 96.0).ceil() as usize).clamp(3, 32);
    let ny = ((span.y / 96.0).ceil() as usize).clamp(3, 32);
    for iy in 0..=ny {
        let y = lo.y + span.y * (iy as f64 / ny as f64);
        for ix in 0..=nx {
            let x = lo.x + span.x * (ix as f64 / nx as f64);
            if point_in_poly_xy(DVec2::new(x, y), pts)
                && let Some(gz) = h_idx.sample_z(x, y)
            {
                min_z = min_z.min(gz);
            }
        }
    }
    min_z.is_finite().then_some(min_z)
}

fn sample_min_ground_in_aabb(lo: DVec2, hi: DVec2, h_idx: &DispHeightIndex) -> Option<f64> {
    let mut min_z = f64::INFINITY;
    let span = hi - lo;
    let nx = ((span.x / 96.0).ceil() as usize).clamp(2, 24);
    let ny = ((span.y / 96.0).ceil() as usize).clamp(2, 24);
    for iy in 0..=ny {
        let y = lo.y + span.y * (iy as f64 / ny as f64);
        for ix in 0..=nx {
            let x = lo.x + span.x * (ix as f64 / nx as f64);
            if let Some(gz) = h_idx.sample_z(x, y) {
                min_z = min_z.min(gz);
            }
        }
    }
    min_z.is_finite().then_some(min_z)
}

fn point_in_poly_xy(p: DVec2, poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if ((a[1] > p.y) != (b[1] > p.y))
            && (p.x < (b[0] - a[0]) * (p.y - a[1]) / (b[1] - a[1]) + a[0])
        {
            inside = !inside;
        }
    }
    inside
}

fn choke_curtain_segment_xy(blk: &Block) -> Option<(DVec2, DVec2)> {
    let bb = blk.bounds().ok()?;
    let sz = bb.size();
    let mid = bb.center().truncate();
    if sz.x >= sz.y {
        Some((DVec2::new(bb.min.x, mid.y), DVec2::new(bb.max.x, mid.y)))
    } else {
        Some((DVec2::new(mid.x, bb.min.y), DVec2::new(mid.x, bb.max.y)))
    }
}

fn segments_cross_2d(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let cross =
        |p: DVec2, q: DVec2, r: DVec2| (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
    let d1 = cross(a, b, c);
    let d2 = cross(a, b, d);
    let d3 = cross(c, d, a);
    let d4 = cross(c, d, b);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}
