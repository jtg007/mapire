//! Foldback-free lateral 3D cliff overhang displacement offsets for Power-3 terrain tiles.

use std::f64::consts::PI;
use std::sync::Arc;

use glam::{DVec2, DVec3};
use omni_map::{Block, validate_disp_qhull_safety};

use crate::landscape::{RampCorridorSpec, ResolvedPocket};
use crate::noise::fbm_2d;

const RAD_TO_DEG: f64 = 180.0 / PI;
const MIN_TRI_NORMAL_SQ: f64 = 1e-8;
const MAX_SAFE_DISPLACEMENT_HU: f64 = 2000.0;

/// Applies deterministic lateral 3D cliff overhang offsets to interior steep vertices
/// (`slope >= 40 deg`, outside `protected_xy`), backing off any offset that would fold triangles
/// and guaranteeing `validate_disp_qhull_safety` remains clean.
pub fn apply_cliff_overhangs(
    blocks: &mut [Block],
    depth_hu: f64,
    seed: u64,
    protected_xy: &[(DVec2, f64)],
) -> usize {
    if !depth_hu.is_finite() || depth_hu <= 0.0 {
        return 0;
    }
    let max_depth = depth_hu.clamp(4.0, 48.0);
    let mut total_modified = 0usize;
    let scales = [1.0, 0.75, 0.5, 0.25, 0.125];

    for block in blocks.iter_mut() {
        if !block.faces.iter().any(|f| f.displacement.is_some()) {
            continue;
        }
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let block_backup = block.clone();
        let mut block_modified = 0usize;

        for fi in 0..block.faces.len() {
            let Some(rf) = rec.faces.iter().find(|f| f.face_index == fi) else {
                continue;
            };
            let Some(grid_ref) = block.faces[fi].displacement.as_deref() else {
                continue;
            };
            let side = grid_ref.side();
            if side < 3 || grid_ref.validate().is_err() {
                continue;
            }
            let Some((orig_pos, base_pos)) =
                grid_ref.eval_world_positions(&rf.vertices, rf.normal_out)
            else {
                continue;
            };

            let mut curr_pos = orig_pos.clone();
            let mut added_offsets = vec![[0.0f64; 3]; orig_pos.len()];
            let mut face_modified = 0usize;

            for r in 1..(side - 1) {
                for c in 1..(side - 1) {
                    let idx = r * side + c;
                    let p = orig_pos[idx];
                    let pxy = DVec2::new(p.x, p.y);
                    if protected_xy
                        .iter()
                        .any(|&(center, rad)| pxy.distance_squared(center) <= rad * rad)
                    {
                        continue;
                    }
                    let Some((out_dir, slope_deg)) = cliff_outward_dir(&orig_pos, side, r, c)
                    else {
                        continue;
                    };
                    if slope_deg < 40.0 {
                        continue;
                    }
                    let n = fbm_2d(p.x * 0.008, p.y * 0.008, seed ^ 0xC1FF_5EED, 2, 2.0, 0.5);
                    let factor = (0.45 + 0.55 * (n * 0.5 + 0.5)).clamp(0.25, 1.0);
                    let shift = DVec3::new(
                        out_dir.x * max_depth * factor,
                        out_dir.y * max_depth * factor,
                        0.0,
                    );

                    for scale in scales {
                        let delta = shift * scale;
                        let cand = p + delta;
                        if cand.distance(base_pos[idx]) > MAX_SAFE_DISPLACEMENT_HU {
                            continue;
                        }
                        if !would_fold_local(&orig_pos, &curr_pos, side, r, c, cand) {
                            curr_pos[idx] = cand;
                            added_offsets[idx] = [delta.x, delta.y, delta.z];
                            face_modified += 1;
                            break;
                        }
                    }
                }
            }

            if face_modified > 0
                && let Some(grid_arc) = block.faces[fi].displacement.as_mut()
            {
                let grid = Arc::make_mut(grid_arc);
                for (dst, add) in grid.offsets.iter_mut().zip(added_offsets.iter()) {
                    dst[0] += add[0];
                    dst[1] += add[1];
                    dst[2] += add[2];
                }
                block_modified += face_modified;
            }
        }

        if block_modified > 0 {
            if validate_disp_qhull_safety(std::slice::from_ref(block)).is_empty() {
                total_modified += block_modified;
            } else {
                *block = block_backup;
            }
        }
    }
    total_modified
}

pub(crate) fn collect_protected_zones(
    pockets: &[ResolvedPocket],
    corridors: &[RampCorridorSpec],
) -> Vec<(DVec2, f64)> {
    let mut zones: Vec<(DVec2, f64)> = pockets
        .iter()
        .map(|p| {
            (
                DVec2::new(p.origin_hu[0], p.origin_hu[1]),
                p.radius_hu + 64.0,
            )
        })
        .collect();
    for c in corridors {
        let a = DVec2::new(c.start[0], c.start[1]);
        let b = DVec2::new(c.end[0], c.end[1]);
        let rad = (c.width_hu * 0.5).max(32.0) + 64.0;
        let steps = ((a.distance(b) / (rad * 0.75)).ceil() as usize).max(1);
        for i in 0..=steps {
            let t = (i as f64) / (steps as f64);
            zones.push((a.lerp(b, t), rad));
        }
    }
    zones
}

fn cliff_outward_dir(pos: &[DVec3], side: usize, r: usize, c: usize) -> Option<(DVec2, f64)> {
    let dx = pos[r * side + (c + 1)] - pos[r * side + (c - 1)];
    let dy = pos[(r + 1) * side + c] - pos[(r - 1) * side + c];
    let span_x = (dx.x * dx.x + dx.y * dx.y).sqrt();
    let span_y = (dy.x * dy.x + dy.y * dy.y).sqrt();
    if span_x <= 1e-6 || span_y <= 1e-6 {
        return None;
    }
    let dz_dx = dx.z / span_x;
    let dz_dy = dy.z / span_y;
    let grad_mag = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
    if grad_mag <= 1e-6 {
        return None;
    }
    let slope_deg = DVec2::new(1.0, grad_mag).to_angle() * RAD_TO_DEG;
    Some((DVec2::new(-dz_dx / grad_mag, -dz_dy / grad_mag), slope_deg))
}

#[inline]
fn cell_tris(r: usize, c: usize, side: usize) -> [(usize, usize, usize); 2] {
    let (i00, i10, i01, i11) = (
        r * side + c,
        r * side + c + 1,
        (r + 1) * side + c,
        (r + 1) * side + c + 1,
    );
    if ((r + c) & 1) == 0 {
        [(i00, i10, i11), (i00, i11, i01)]
    } else {
        [(i00, i10, i01), (i10, i11, i01)]
    }
}

fn would_fold_local(
    orig: &[DVec3],
    curr: &[DVec3],
    side: usize,
    vr: usize,
    vc: usize,
    cand: DVec3,
) -> bool {
    let target = vr * side + vc;
    let pos_at = |idx: usize| if idx == target { cand } else { curr[idx] };
    let mut normals = Vec::with_capacity(8);
    for r in vr.saturating_sub(1)..(vr + 1).min(side - 1) {
        for c in vc.saturating_sub(1)..(vc + 1).min(side - 1) {
            for (a, b, d) in cell_tris(r, c, side) {
                let nn = (pos_at(b) - pos_at(a)).cross(pos_at(d) - pos_at(a));
                let l2 = nn.length_squared();
                if a == target || b == target || d == target {
                    if l2 <= MIN_TRI_NORMAL_SQ {
                        return true;
                    }
                    let on = (orig[b] - orig[a]).cross(orig[d] - orig[a]);
                    let ol2 = on.length_squared();
                    if ol2 > MIN_TRI_NORMAL_SQ && (on / ol2.sqrt()).dot(nn / l2.sqrt()) <= 0.12 {
                        return true;
                    }
                }
                if l2 > MIN_TRI_NORMAL_SQ {
                    normals.push(([a, b, d], nn / l2.sqrt()));
                }
            }
        }
    }
    normals.iter().enumerate().any(|(i, (t0, n0))| {
        normals[(i + 1)..].iter().any(|(t1, n1)| {
            t0.iter().filter(|v| t1.contains(v)).count() == 2 && n0.dot(*n1) <= -0.92
        })
    })
}
