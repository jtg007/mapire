//! Fast single & batch ray-OBB picking matching `core/scene/vmf_non_entity_pick_index.py`.
//!
//! Flat row layout (`17 * f64` per OBB):
//! `[wx0, wy0, wz0, wx1, wy1, wz1, ox, oy, oz, cos_nyaw, sin_nyaw, hx, hy, z_lo, z_hi, mp_cut_z, is_mprefab]`

use rayon::prelude::*;

const MAX_RAY_T: f64 = 240_000.0;

#[inline]
fn ray_aabb_t(
    rox: f64,
    roy: f64,
    roz: f64,
    rdx: f64,
    rdy: f64,
    rdz: f64,
    bx0: f64,
    by0: f64,
    bz0: f64,
    bx1: f64,
    by1: f64,
    bz1: f64,
    t_hi: f64,
) -> Option<f64> {
    let mut t_min = 0.0f64;
    let mut t_max = t_hi;

    if rdx > -1e-9 && rdx < 1e-9 {
        if rox < bx0 || rox > bx1 {
            return None;
        }
    } else {
        let inv = 1.0 / rdx;
        let t1 = (bx0 - rox) * inv;
        let t2 = (bx1 - rox) * inv;
        let lo = t1.min(t2);
        let hi = t1.max(t2);
        if lo > t_min {
            t_min = lo;
        }
        if hi < t_max {
            t_max = hi;
        }
        if t_min > t_max {
            return None;
        }
    }

    if rdy > -1e-9 && rdy < 1e-9 {
        if roy < by0 || roy > by1 {
            return None;
        }
    } else {
        let inv = 1.0 / rdy;
        let t1 = (by0 - roy) * inv;
        let t2 = (by1 - roy) * inv;
        let lo = t1.min(t2);
        let hi = t1.max(t2);
        if lo > t_min {
            t_min = lo;
        }
        if hi < t_max {
            t_max = hi;
        }
        if t_min > t_max {
            return None;
        }
    }

    if rdz > -1e-9 && rdz < 1e-9 {
        if roz < bz0 || roz > bz1 {
            return None;
        }
    } else {
        let inv = 1.0 / rdz;
        let t1 = (bz0 - roz) * inv;
        let t2 = (bz1 - roz) * inv;
        let lo = t1.min(t2);
        let hi = t1.max(t2);
        if lo > t_min {
            t_min = lo;
        }
        if hi < t_max {
            t_max = hi;
        }
        if t_min > t_max {
            return None;
        }
    }

    Some(t_min)
}

#[allow(clippy::too_many_arguments)]
pub fn pick_obbs_ray_single_core(
    rox: f64,
    roy: f64,
    roz: f64,
    rdx: f64,
    rdy: f64,
    rdz: f64,
    obbs: &[f64],
    cut_z: Option<f64>,
    hidden_mask: Option<&[u8]>,
) -> (i32, f64) {
    let n = obbs.len() / 17;
    if n == 0 {
        return (-1, f64::INFINITY);
    }
    let mut best_t = MAX_RAY_T + 1.0;
    let mut best_idx = -1i32;

    for i in 0..n {
        if let Some(hm) = hidden_mask {
            if hm[i] != 0 {
                continue;
            }
        }
        let b = i * 17;
        let wx0 = obbs[b];
        let wy0 = obbs[b + 1];
        let wz0 = obbs[b + 2];
        let wx1 = obbs[b + 3];
        let wy1 = obbs[b + 4];
        let wz1 = obbs[b + 5];

        let broad_hi = best_t.min(MAX_RAY_T);
        if ray_aabb_t(rox, roy, roz, rdx, rdy, rdz, wx0, wy0, wz0, wx1, wy1, wz1, broad_hi).is_none()
        {
            continue;
        }

        let ox = obbs[b + 6];
        let oy = obbs[b + 7];
        let oz = obbs[b + 8];
        let c = obbs[b + 9];
        let s = obbs[b + 10];
        let hx = obbs[b + 11];
        let hy = obbs[b + 12];
        let z_lo = obbs[b + 13];
        let mut eff_z_hi = obbs[b + 14];
        let mp_cut_z = obbs[b + 15];
        let is_mp = obbs[b + 16] != 0.0;

        if let Some(cz) = cut_z {
            if is_mp {
                if mp_cut_z > cz && oz > cz {
                    continue;
                }
            } else if oz > cz {
                continue;
            }
            let clipped = cz - oz;
            if clipped < eff_z_hi {
                eff_z_hi = clipped;
            }
            if eff_z_hi < z_lo {
                continue;
            }
        }

        let dx = rox - ox;
        let dy = roy - oy;
        let dz = roz - oz;
        let l_rox = dx * c - dy * s;
        let l_roy = dx * s + dy * c;
        let l_rdx = rdx * c - rdy * s;
        let l_rdy = rdx * s + rdy * c;
        if let Some(t) = ray_aabb_t(
            l_rox, l_roy, dz, l_rdx, l_rdy, rdz, -hx, -hy, z_lo, hx, hy, eff_z_hi, best_t,
        ) {
            if t < best_t {
                best_t = t;
                best_idx = i as i32;
            }
        }
    }

    if best_idx < 0 {
        (-1, f64::INFINITY)
    } else {
        (best_idx, best_t)
    }
}

pub fn pick_obbs_ray_batch_core(
    origins: &[f32],
    dirs: &[f32],
    obbs: &[f64],
    cut_z: Option<f64>,
    hidden_mask: Option<&[u8]>,
) -> (Vec<i32>, Vec<f64>) {
    let n_rays = origins.len() / 3;
    let eval = |i: usize| -> (i32, f64) {
        let b = i * 3;
        pick_obbs_ray_single_core(
            origins[b] as f64,
            origins[b + 1] as f64,
            origins[b + 2] as f64,
            dirs[b] as f64,
            dirs[b + 1] as f64,
            dirs[b + 2] as f64,
            obbs,
            cut_z,
            hidden_mask,
        )
    };
    let pairs: Vec<(i32, f64)> = if n_rays >= 128 {
        (0..n_rays).into_par_iter().map(eval).collect()
    } else {
        (0..n_rays).map(eval).collect()
    };
    let mut idxs = Vec::with_capacity(n_rays);
    let mut ts = Vec::with_capacity(n_rays);
    for (idx, t) in pairs {
        idxs.push(idx);
        ts.push(t);
    }
    (idxs, ts)
}
