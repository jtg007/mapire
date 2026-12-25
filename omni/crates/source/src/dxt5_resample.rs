//! Resampling, normal preparation, metallic lift, and mipmap downsampling helpers for `dxt5_write`.

/// Snap `dim` to the nearest power of two (`>= 1`), capped at the largest PoT `<= max_dim`.
pub fn nearest_pot_capped(dim: u32, max_dim: u32) -> u32 {
    let cap_in = max_dim.max(1);
    let max_pot = 1u32 << (31 - cap_in.leading_zeros());
    let d = dim.max(1);
    let lo = 1u32 << (31 - d.leading_zeros());
    let chosen = if d == lo {
        lo
    } else {
        let hi = lo.saturating_mul(2);
        if u64::from(d - lo) * 2 >= u64::from(hi - lo) {
            hi
        } else {
            lo
        }
    };
    chosen.clamp(1, max_pot)
}

/// Deterministic separable area-averaging (downsample) / bilinear (upsample) `RGBA8` resizer.
pub fn resize_rgba8(
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, String> {
    let need = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("resize source overflow")?;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgba.len() != need {
        return Err(format!(
            "invalid resize buffer for {src_w}x{src_h} -> {dst_w}x{dst_h}"
        ));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgba.to_vec());
    }
    let src_f: Vec<f32> = rgba.iter().map(|&b| f32::from(b)).collect();
    let mid = resample_axis(&src_f, src_w as usize, src_h as usize, dst_w as usize, true);
    let out_f = resample_axis(&mid, dst_w as usize, src_h as usize, dst_h as usize, false);
    Ok(out_f
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect())
}

/// Renormalize tangent-space normalmap RGB pixels and optionally invert OpenGL `+Y` -> DirectX `-Y`.
pub fn prepare_normal_rgba8(rgba: &mut [u8], invert_green: bool, renormalize: bool) {
    for px in rgba.chunks_exact_mut(4) {
        if invert_green {
            px[1] = 255 - px[1];
        }
        if renormalize {
            let (ux, uy, uz) =
                renormalize_rgb(f32::from(px[0]), f32::from(px[1]), f32::from(px[2]));
            px[0] = ((ux * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[1] = ((uy * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[2] = ((uz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Apply DX9 metallic albedo lift (`c = c + lift * (255 - c)`).
pub fn apply_metallic_lift_rgba8(rgba: &mut [u8], lift: f32) {
    let l = lift.clamp(0.0, 1.0);
    if l <= 0.0 {
        return;
    }
    for px in rgba.chunks_exact_mut(4) {
        for c in &mut px[..3] {
            let v = f32::from(*c);
            *c = (v + l * (255.0 - v)).round().clamp(0.0, 255.0) as u8;
        }
    }
}

pub(crate) fn downsample_mip_f32(
    cur: &[f32],
    w: u32,
    h: u32,
    premul: bool,
    normal_map: bool,
) -> (u32, u32, Vec<f32>) {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0.0f32; nw as usize * nh as usize * 4];
    for y in 0..nh as usize {
        let (y0, y1) = ((y * 2).min(h as usize - 1), (y * 2 + 1).min(h as usize - 1));
        for x in 0..nw as usize {
            let (x0, x1) = ((x * 2).min(w as usize - 1), (x * 2 + 1).min(w as usize - 1));
            let idxs = [
                (y0 * w as usize + x0) * 4,
                (y0 * w as usize + x1) * 4,
                (y1 * w as usize + x0) * 4,
                (y1 * w as usize + x1) * 4,
            ];
            let dst = (y * nw as usize + x) * 4;
            let a_sum: f32 = idxs.iter().map(|&i| cur[i + 3]).sum();
            let a_avg = a_sum * 0.25;
            if premul && !normal_map && a_avg > 2.55 {
                for c in 0..3 {
                    let wsum: f32 = idxs.iter().map(|&i| cur[i + c] * cur[i + 3]).sum();
                    out[dst + c] = (wsum / a_sum).clamp(0.0, 255.0);
                }
            } else {
                for c in 0..3 {
                    let sum: f32 = idxs.iter().map(|&i| cur[i + c]).sum();
                    out[dst + c] = (sum * 0.25).clamp(0.0, 255.0);
                }
            }
            out[dst + 3] = a_avg.clamp(0.0, 255.0);
            if normal_map {
                let (ux, uy, uz) = renormalize_rgb(out[dst], out[dst + 1], out[dst + 2]);
                out[dst] = ((ux * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0);
                out[dst + 1] = ((uy * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0);
                out[dst + 2] = ((uz * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0);
            }
        }
    }
    (nw, nh, out)
}

#[inline]
fn renormalize_rgb(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (nx, ny, nz) = (
        r * (2.0 / 255.0) - 1.0,
        g * (2.0 / 255.0) - 1.0,
        b * (2.0 / 255.0) - 1.0,
    );
    let l2 = nx * nx + ny * ny + nz * nz;
    if l2 >= 1e-10 {
        let inv = 1.0 / l2.sqrt();
        (nx * inv, ny * inv, nz * inv)
    } else {
        (0.0, 0.0, 1.0)
    }
}

fn resample_weights(in_n: usize, out_n: usize, idx: usize) -> Vec<(usize, f32)> {
    let scale = in_n as f64 / out_n as f64;
    if out_n < in_n {
        let (s0, s1) = (idx as f64 * scale, (idx + 1) as f64 * scale);
        let i0 = s0.floor() as usize;
        let i1 = (s1.ceil() as usize).min(in_n);
        let mut weights = Vec::with_capacity(i1.saturating_sub(i0));
        let mut wsum = 0.0f64;
        for i in i0..i1 {
            let wt = (s1.min((i + 1) as f64) - s0.max(i as f64)).max(0.0);
            if wt > 0.0 {
                weights.push((i, wt as f32));
                wsum += wt;
            }
        }
        if wsum > 0.0 {
            let inv = (1.0 / wsum) as f32;
            for (_, wt) in &mut weights {
                *wt *= inv;
            }
        }
        weights
    } else {
        let pos = ((idx as f64 + 0.5) * scale - 0.5).clamp(0.0, (in_n - 1) as f64);
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(in_n - 1);
        let t = (pos - i0 as f64) as f32;
        vec![(i0, 1.0 - t), (i1, t)]
    }
}

fn resample_axis(src: &[f32], w: usize, h: usize, out_n: usize, horizontal: bool) -> Vec<f32> {
    let in_n = if horizontal { w } else { h };
    if in_n == out_n {
        return src.to_vec();
    }
    if horizontal {
        let mut out = vec![0.0f32; out_n * h * 4];
        for x in 0..out_n {
            let weights = resample_weights(w, out_n, x);
            for y in 0..h {
                let dst = (y * out_n + x) * 4;
                for &(sx, wt) in &weights {
                    let s = (y * w + sx) * 4;
                    for c in 0..4 {
                        out[dst + c] += src[s + c] * wt;
                    }
                }
            }
        }
        out
    } else {
        let mut out = vec![0.0f32; w * out_n * 4];
        for y in 0..out_n {
            let weights = resample_weights(h, out_n, y);
            for &(sy, wt) in &weights {
                for x in 0..w * 4 {
                    out[y * w * 4 + x] += src[sy * w * 4 + x] * wt;
                }
            }
        }
        out
    }
}
