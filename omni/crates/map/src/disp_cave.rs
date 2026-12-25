//! 3D cave chamber generator, backside `TOOLS/TOOLSNODRAW` sealing, and Power-4 `qhull` safety.

use std::collections::BTreeSet;
use std::sync::Arc;

use glam::DVec3;

use crate::disp_alpha_stitch::stitch_displacement_alphas;
use crate::disp_grid::{clean_alpha, sanitize_face_normal};
use crate::disp_stitch::{
    bounds_of, create_displacement_on_block, overlaps_3d, stitch_displacement_seams,
};
use crate::error::GeometryError;
use crate::model::Block;

const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
const CAVE_SEAL_PREFIX: &str = "cave_seal_";
const GRID_HU: f64 = 16.0;
const MIN_SEAL_THICK_HU: f64 = 16.0;
const COVER_TOL_HU: f64 = 0.5;

/// Builds a sculptable, watertight 3D cave chamber: 5 inward-facing Power-3 displacement walls
/// (6 when `!open_south`) with rocky relief/alpha variation, backed by overlapping 16-HU structural
/// `TOOLS/TOOLSNODRAW` sealing shell brushes.
pub fn build_cave_shell_blocks(
    center: DVec3,
    size: [f64; 3],
    wall_thickness_hu: f64,
    material: &str,
    open_south: bool,
) -> Result<Vec<Block>, GeometryError> {
    if !center.is_finite()
        || !size.iter().all(|v| v.is_finite() && *v > 0.0)
        || !wall_thickness_hu.is_finite()
    {
        return Err(GeometryError::DegenerateBounds);
    }
    let mat = if material.trim().is_empty() {
        "NATURE/ROCKWALL006A"
    } else {
        material.trim()
    };
    let half = DVec3::from_array(size) * 0.5;
    let mut lo = (center - half).map(|v| snap_floor(v, GRID_HU));
    let mut hi = (center + half).map(|v| snap_ceil(v, GRID_HU));
    for ax in 0..3 {
        if hi[ax] - lo[ax] < 64.0 {
            lo[ax] = snap_floor((lo[ax] + hi[ax]) * 0.5 - 32.0, GRID_HU);
            hi[ax] = lo[ax] + 64.0;
        }
    }
    let t = snap_ceil(wall_thickness_hu.max(32.0), GRID_HU);
    let (x0, y0, z0, x1, y1, z1) = (lo.x, lo.y, lo.z, hi.x, hi.y, hi.z);
    let mut walls = vec![
        (
            "cave_disp_floor",
            DVec3::new(x0, y0, z0 - t),
            DVec3::new(x1, y1, z0),
            DVec3::Z,
            1u64,
        ),
        (
            "cave_disp_ceiling",
            DVec3::new(x0, y0, z1),
            DVec3::new(x1, y1, z1 + t),
            -DVec3::Z,
            2,
        ),
        (
            "cave_disp_west",
            DVec3::new(x0 - t, y0, z0),
            DVec3::new(x0, y1, z1),
            DVec3::X,
            3,
        ),
        (
            "cave_disp_east",
            DVec3::new(x1, y0, z0),
            DVec3::new(x1 + t, y1, z1),
            -DVec3::X,
            4,
        ),
        (
            "cave_disp_north",
            DVec3::new(x0, y1, z0),
            DVec3::new(x1, y1 + t, z1),
            -DVec3::Y,
            5,
        ),
    ];
    if !open_south {
        walls.push((
            "cave_disp_south",
            DVec3::new(x0, y0 - t, z0),
            DVec3::new(x1, y0, z1),
            DVec3::Y,
            6,
        ));
    }
    let mut blocks = Vec::with_capacity(walls.len() * 2);
    let mut disp_ids = Vec::with_capacity(walls.len());
    for &(id, bmin, bmax, n, seed) in &walls {
        let mut blk = Block::from_aabb(id, bmin, bmax, mat)?;
        blk.name = Some(id.to_owned());
        let fi = blk
            .faces
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.plane.normal.dot(n).total_cmp(&b.plane.normal.dot(n)))
            .map(|(i, _)| i)
            .ok_or(GeometryError::DegenerateBounds)?;
        create_displacement_on_block(&mut blk, &[fi], 3)?;
        apply_cave_relief(&mut blk, fi, n, seed);
        disp_ids.push(id.to_owned());
        blocks.push(blk);
    }
    stitch_displacement_seams(&mut blocks, &disp_ids);
    stitch_displacement_alphas(&mut blocks, &disp_ids);

    let (ox0, oy0, oz0) = (x0 - t, if open_south { y0 } else { y0 - t }, z0 - t);
    let (ox1, oy1, oz1) = (x1 + t, y1 + t, z1 + t);
    let sy0 = if open_south { oy0 } else { oy0 - t };
    let mut seals = vec![
        (
            "cave_seal_cave_disp_floor",
            DVec3::new(ox0 - t, sy0, oz0 - t),
            DVec3::new(ox1 + t, oy1 + t, oz0),
        ),
        (
            "cave_seal_cave_disp_ceiling",
            DVec3::new(ox0 - t, sy0, oz1),
            DVec3::new(ox1 + t, oy1 + t, oz1 + t),
        ),
        (
            "cave_seal_cave_disp_west",
            DVec3::new(ox0 - t, sy0, oz0 - t),
            DVec3::new(ox0, oy1 + t, oz1 + t),
        ),
        (
            "cave_seal_cave_disp_east",
            DVec3::new(ox1, sy0, oz0 - t),
            DVec3::new(ox1 + t, oy1 + t, oz1 + t),
        ),
        (
            "cave_seal_cave_disp_north",
            DVec3::new(ox0 - t, oy1, oz0 - t),
            DVec3::new(ox1 + t, oy1 + t, oz1 + t),
        ),
    ];
    if !open_south {
        seals.push((
            "cave_seal_cave_disp_south",
            DVec3::new(ox0 - t, oy0 - t, oz0 - t),
            DVec3::new(ox1 + t, oy0, oz1 + t),
        ));
    }
    for (id, smin, smax) in seals {
        let mut seal = Block::from_aabb(id, smin, smax, TOOL_NODRAW)?;
        seal.name = Some(id.to_owned());
        blocks.push(seal);
    }
    Ok(blocks)
}

/// Generates 16-HU snapped backside `TOOLS/TOOLSNODRAW` sealing slabs strictly behind each
/// targeted displacement's 3D bounds (plus lateral skirts when sculpted vertices protrude).
pub fn seal_displacement_backsides(
    blocks: &[Block],
    target_ids: &[String],
    thickness_hu: f64,
    margin_hu: f64,
) -> Vec<Block> {
    let filter: Option<BTreeSet<&str>> =
        (!target_ids.is_empty()).then(|| target_ids.iter().map(String::as_str).collect());
    let t = snap_ceil(
        if thickness_hu.is_finite() {
            thickness_hu
        } else {
            32.0
        }
        .max(MIN_SEAL_THICK_HU),
        GRID_HU,
    );
    let m = if margin_hu.is_finite() {
        margin_hu.max(0.0)
    } else {
        0.0
    };
    let mut jobs = Vec::new();
    for block in blocks {
        if filter
            .as_ref()
            .is_some_and(|set| !set.contains(block.id.as_str()))
        {
            continue;
        }
        let disp_faces: Vec<usize> = block
            .faces
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.displacement.is_some().then_some(i))
            .collect();
        if disp_faces.is_empty() {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let multi = disp_faces.len() > 1;
        for fi in disp_faces {
            let Some((rf, grid)) = rec
                .faces
                .iter()
                .find(|f| f.face_index == fi)
                .zip(block.faces[fi].displacement.as_ref())
            else {
                continue;
            };
            let fn_out = sanitize_face_normal(rf.normal_out);
            let Some((pos, base)) = grid.eval_world_positions(&rf.vertices, fn_out) else {
                continue;
            };
            let (Some((bmin, bmax)), Some((pmin, pmax))) = (bounds_of(&base), bounds_of(&pos))
            else {
                continue;
            };
            let (wmin, wmax) = (bmin.min(pmin), bmax.max(pmax));
            let (ax, u, v) = dominant_and_tangent_axes(fn_out);
            jobs.push((
                block.id.as_str(),
                fi,
                multi,
                fn_out,
                bmin,
                bmax,
                wmin,
                wmax,
                ax,
                u,
                v,
            ));
        }
    }
    let mut out = Vec::new();
    for &(bid, fi, multi, fn_out, bmin, bmax, wmin, wmax, ax, u, v) in &jobs {
        // Union tangential coverage across touching perpendicular cave faces so deep outward
        // carves on one wall never open corner gaps against adjacent floor/ceiling/side slabs.
        let (mut cmin, mut cmax) = (wmin, wmax);
        for &(_, _, _, _, nbmin, nbmax, nwmin, nwmax, nax, _, _) in &jobs {
            if nax != ax && overlaps_3d(bmin, bmax, nbmin, nbmax, 1.0) {
                cmin = cmin.min(nwmin);
                cmax = cmax.max(nwmax);
            }
        }
        let (mut smin, mut smax) = (DVec3::ZERO, DVec3::ZERO);
        for k in [u, v] {
            smin[k] = snap_floor(cmin[k] - m - t, GRID_HU);
            smax[k] = snap_ceil(cmax[k] + m + t, GRID_HU);
        }
        if fn_out[ax] >= 0.0 {
            smax[ax] = snap_floor(wmin[ax] - m, GRID_HU);
            smin[ax] = smax[ax] - t;
        } else {
            smin[ax] = snap_ceil(wmax[ax] + m, GRID_HU);
            smax[ax] = smin[ax] + t;
        }
        let base_id = if multi {
            format!("{CAVE_SEAL_PREFIX}{bid}_f{fi}")
        } else {
            format!("{CAVE_SEAL_PREFIX}{bid}")
        };
        push_nodraw(&mut out, &base_id, smin, smax);
        for (tag, tax, is_neg) in [
            ("neg_u", u, true),
            ("pos_u", u, false),
            ("neg_v", v, true),
            ("pos_v", v, false),
        ] {
            let protrudes = if is_neg {
                wmin[tax] < bmin[tax] - COVER_TOL_HU
            } else {
                wmax[tax] > bmax[tax] + COVER_TOL_HU
            };
            if !protrudes {
                continue;
            }
            let (mut kmin, mut kmax) = (smin, smax);
            kmax[ax] = smax[ax].max(snap_ceil(wmax[ax] + m, GRID_HU));
            kmin[ax] = smin[ax].min(snap_floor(wmin[ax] - m, GRID_HU));
            if is_neg {
                kmax[tax] = snap_floor(wmin[tax] - m, GRID_HU);
                kmin[tax] = kmax[tax] - t;
            } else {
                kmin[tax] = snap_ceil(wmax[tax] + m, GRID_HU);
                kmax[tax] = kmin[tax] + t;
            }
            push_nodraw(&mut out, &format!("{base_id}_skirt_{tag}"), kmin, kmax);
        }
    }
    out
}

/// Returns `true` when `block` is a `cave_seal_*` solid with all faces `TOOLS/TOOLSNODRAW`.
pub fn is_cave_seal_block(block: &Block) -> bool {
    block
        .name
        .as_deref()
        .is_some_and(|n| n.starts_with(CAVE_SEAL_PREFIX))
        && is_all_nodraw_solid(block)
}

/// Returns `true` when every displacement face on `disp_block` is backed by a structural all-
/// `TOOLS/TOOLSNODRAW` brush covering its full 3D sculpted bounds (`>= 16 HU` thick).
pub fn has_backside_nodraw_seal(blocks: &[Block], disp_block: &Block) -> bool {
    let disp_faces: Vec<usize> = disp_block
        .faces
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.displacement.is_some().then_some(i))
        .collect();
    if disp_faces.is_empty() {
        return true;
    }
    let Ok(rec) = disp_block.reconstruct() else {
        return false;
    };
    let seals: Vec<(DVec3, DVec3)> = blocks
        .iter()
        .filter(|b| b.id != disp_block.id && is_all_nodraw_solid(b))
        .filter_map(|b| b.reconstruct().ok().map(|r| (r.bounds.min, r.bounds.max)))
        .collect();
    disp_faces.into_iter().all(|fi| {
        let Some((rf, grid)) = rec
            .faces
            .iter()
            .find(|f| f.face_index == fi)
            .zip(disp_block.faces[fi].displacement.as_ref())
        else {
            return false;
        };
        let fn_out = sanitize_face_normal(rf.normal_out);
        let Some((pos, base)) = grid.eval_world_positions(&rf.vertices, fn_out) else {
            return false;
        };
        let (Some((bmin, bmax)), Some((pmin, pmax))) = (bounds_of(&base), bounds_of(&pos)) else {
            return false;
        };
        let (wmin, wmax) = (bmin.min(pmin), bmax.max(pmax));
        const MAX_SEAL_GAP_HU: f64 = 512.0;
        let (ax, u, v) = dominant_and_tangent_axes(fn_out);
        seals.iter().any(|&(smin, smax)| {
            smin[u] <= wmin[u] + COVER_TOL_HU
                && smax[u] >= wmax[u] - COVER_TOL_HU
                && smin[v] <= wmin[v] + COVER_TOL_HU
                && smax[v] >= wmax[v] - COVER_TOL_HU
                && smax[ax] - smin[ax] >= MIN_SEAL_THICK_HU - COVER_TOL_HU
                && if fn_out[ax] >= 0.0 {
                    smax[ax] <= wmin[ax] + COVER_TOL_HU && wmin[ax] - smax[ax] <= MAX_SEAL_GAP_HU
                } else {
                    smin[ax] >= wmax[ax] - COVER_TOL_HU && smin[ax] - wmax[ax] <= MAX_SEAL_GAP_HU
                }
        })
    })
}

fn is_all_nodraw_solid(block: &Block) -> bool {
    !block.faces.is_empty()
        && block
            .faces
            .iter()
            .all(|f| f.displacement.is_none() && f.material.eq_ignore_ascii_case(TOOL_NODRAW))
}

fn push_nodraw(out: &mut Vec<Block>, id: &str, min: DVec3, max: DVec3) {
    if let Ok(mut b) = Block::from_aabb(id, min, max, TOOL_NODRAW) {
        b.name = Some(id.to_owned());
        out.push(b);
    }
}

fn apply_cave_relief(block: &mut Block, fi: usize, inward_n: DVec3, seed: u64) {
    let Some(grid) = block.faces[fi].displacement.as_mut() else {
        return;
    };
    let g = Arc::make_mut(grid);
    let (s, n) = (g.side(), sanitize_face_normal(inward_n));
    for r in 0..s {
        for c in 0..s {
            let i = r * s + c;
            let h = (r as u64)
                .wrapping_mul(17)
                .wrapping_add((c as u64).wrapping_mul(31))
                .wrapping_add(seed.wrapping_mul(13));
            if r > 0 && r + 1 < s && c > 0 && c + 1 < s {
                g.normals[i] = n.to_array();
                g.distances[i] = (h % 11) as f64;
            }
            g.alphas[i] = clean_alpha(((h % 7) * 28) as f32);
        }
    }
}

#[inline]
fn dominant_and_tangent_axes(n: DVec3) -> (usize, usize, usize) {
    let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
    if ax >= ay && ax >= az {
        (0, 1, 2)
    } else if ay >= az {
        (1, 0, 2)
    } else {
        (2, 0, 1)
    }
}
#[inline]
fn snap_floor(v: f64, step: f64) -> f64 {
    (v / step).floor() * step
}
#[inline]
fn snap_ceil(v: f64, step: f64) -> f64 {
    (v / step).ceil() * step
}
