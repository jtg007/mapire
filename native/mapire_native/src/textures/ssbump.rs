//! Fast, low-RAM Source-2013 HL2 3-basis `$ssbump` generator matching
//! `source/texture_synthesis.py::compute_ssbump_from_albedo`.

use rayon::prelude::*;

/// Compute target square size matching Python's `while size > max(64, int(out_size)): size //= 2`.
pub fn ssbump_output_size(in_size: usize, out_size: usize) -> usize {
    let target = out_size.max(64);
    let mut s = in_size;
    while s > target && s % 2 == 0 {
        s /= 2;
    }
    s
}

/// Periodic 1D box blur pass along rows (axis=1) using exact `f64` sliding window (zero per-row modulo).
fn periodic_box_blur_horizontal(src: &[f32], dst: &mut [f32], size: usize, radius: usize) {
    let width = 2 * radius + 1;
    let inv_w = 1.0f64 / (width as f64);

    if width <= size {
        // Common fast path (always true for radius <= size/24): zero modulo ops, zero heap allocs!
        dst.par_chunks_mut(size)
            .enumerate()
            .for_each(|(y, out_row)| {
                let in_row = &src[y * size..(y + 1) * size];
                // Initial window for x = 0 covers [-radius ..= +radius] wrapped.
                let mut sum = 0.0f64;
                for &v in &in_row[size - radius..size] {
                    sum += v as f64;
                }
                for &v in &in_row[0..=radius] {
                    sum += v as f64;
                }
                out_row[0] = (sum * inv_w) as f32;

                // Left boundary: x in 1..=radius (leaving pixel wraps from tail, entering pixel is in-bounds).
                let left_end = radius.min(size - 1);
                for x in 1..=left_end {
                    let out_idx = size - radius + x - 1;
                    let in_idx = x + radius;
                    sum += (in_row[in_idx] as f64) - (in_row[out_idx] as f64);
                    out_row[x] = (sum * inv_w) as f32;
                }

                // Interior: x in (radius + 1)..(size - radius) — 100% branchless contiguous slices!
                let mid_start = radius + 1;
                let mid_end = size.saturating_sub(radius);
                if mid_start < mid_end {
                    for x in mid_start..mid_end {
                        sum += (in_row[x + radius] as f64) - (in_row[x - radius - 1] as f64);
                        out_row[x] = (sum * inv_w) as f32;
                    }
                }

                // Right boundary: x in max(mid_start, mid_end)..size (entering pixel wraps to head).
                let right_start = mid_start.max(mid_end);
                for x in right_start..size {
                    let out_idx = x - radius - 1;
                    let in_idx = x + radius - size;
                    sum += (in_row[in_idx] as f64) - (in_row[out_idx] as f64);
                    out_row[x] = (sum * inv_w) as f32;
                }
            });
    } else {
        // General fallback when radius >= size (only tiny debug textures < 16px).
        dst.par_chunks_mut(size)
            .enumerate()
            .for_each(|(y, out_row)| {
                let in_row = &src[y * size..(y + 1) * size];
                let mut prefix = vec![0.0f64; size + width];
                let mut acc = 0.0f64;
                for k in 0..(size + width) {
                    let idx = (k + size - (radius + 1) % size) % size;
                    acc += in_row[idx] as f64;
                    prefix[k] = acc;
                }
                for x in 0..size {
                    out_row[x] = ((prefix[x + width] - prefix[x]) * inv_w) as f32;
                }
            });
    }
}

/// Cache-blocked 2D transpose (`BLOCK = 32`) for fast vertical passes.
fn transpose_f32(src: &[f32], dst: &mut [f32], size: usize) {
    const BLK: usize = 32;
    if size >= BLK && size % BLK == 0 {
        let strips = size / BLK;
        dst.par_chunks_mut(BLK * size)
            .enumerate()
            .for_each(|(bx, dst_strip)| {
                let x0 = bx * BLK;
                for by in 0..strips {
                    let y0 = by * BLK;
                    for dy in 0..BLK {
                        let sy = y0 + dy;
                        let src_off = sy * size + x0;
                        for dx in 0..BLK {
                            dst_strip[dx * size + sy] = src[src_off + dx];
                        }
                    }
                }
            });
    } else {
        dst.par_chunks_mut(size)
            .enumerate()
            .for_each(|(x, col)| {
                for y in 0..size {
                    col[y] = src[y * size + x];
                }
            });
    }
}

/// Exact 3-pass wrapped vertical + 3-pass wrapped horizontal box blur into `out`,
/// reusing a single scratch buffer (`tmp`) to minimize peak RAM.
fn periodic_blur_2d_into(input: &[f32], out: &mut [f32], tmp: &mut [f32], size: usize, radius: usize) {
    // 1) Transpose input -> tmp (so columns become contiguous rows)
    transpose_f32(input, tmp, size);
    // 2) 3 vertical passes (as horizontal passes on transposed data): tmp -> out -> tmp -> out
    periodic_box_blur_horizontal(tmp, out, size, radius);
    periodic_box_blur_horizontal(out, tmp, size, radius);
    periodic_box_blur_horizontal(tmp, out, size, radius);
    // 3) Transpose back: out -> tmp
    transpose_f32(out, tmp, size);
    // 4) 3 horizontal passes: tmp -> out -> tmp -> out
    periodic_box_blur_horizontal(tmp, out, size, radius);
    periodic_box_blur_horizontal(out, tmp, size, radius);
    periodic_box_blur_horizontal(tmp, out, size, radius);
}

/// Compute Source-2013 energy-conserving HL2 3-basis `$ssbump` directly into `out` `(size, size, 3)` u8.
pub fn compute_ssbump_from_albedo_into(
    src_rgb: &[u8],
    in_size: usize,
    strength: f32,
    ao_strength: f32,
    out_size: usize,
    out: &mut [u8],
) {
    let size = ssbump_output_size(in_size, out_size);
    debug_assert_eq!(out.len(), size * size * 3);
    let factor = in_size / size;
    debug_assert_eq!(factor * size, in_size);

    // Step 1: Compute box-downsampled luminance directly from zero-copy u8 RGB input!
    // Linear dot product commutes with linear box averaging -> 0 full-res float RGB allocation.
    let mut luma = vec![0.0f32; size * size];
    let inv_area = 1.0f32 / ((factor * factor) as f32);
    luma.par_chunks_mut(size)
        .enumerate()
        .for_each(|(y, row)| {
            let y0 = y * factor;
            for x in 0..size {
                let x0 = x * factor;
                let mut sum_r = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                for dy in 0..factor {
                    let base = (y0 + dy) * in_size * 3;
                    for dx in 0..factor {
                        let o = base + (x0 + dx) * 3;
                        sum_r += src_rgb[o] as f32;
                        sum_g += src_rgb[o + 1] as f32;
                        sum_b += src_rgb[o + 2] as f32;
                    }
                }
                row[x] = (0.299f32 * sum_r + 0.587f32 * sum_g + 0.114f32 * sum_b) * inv_area;
            }
        });

    // Step 2: Band-pass relief height using exact 3-pass periodic box blurs,
    // reusing only 2 scratch buffers (`blur_out`, `blur_tmp`) + `height` -> <= 16 MB total at 1024².
    let n_pix = size * size;
    let mut blur_out = vec![0.0f32; n_pix];
    let mut blur_tmp = vec![0.0f32; n_pix];
    let mut height = vec![0.0f32; n_pix];

    // fine = luma - blur(luma, max(2, size/64)) -> height = 0.65 * fine
    periodic_blur_2d_into(&luma, &mut blur_out, &mut blur_tmp, size, (size / 64).max(2));
    for i in 0..n_pix {
        height[i] = 0.65f32 * (luma[i] - blur_out[i]);
    }
    // mid += 0.35 * blur(luma, max(1, size/256))
    periodic_blur_2d_into(&luma, &mut blur_out, &mut blur_tmp, size, (size / 256).max(1));
    for i in 0..n_pix {
        height[i] += 0.35f32 * blur_out[i];
    }
    // mid -= 0.35 * blur(luma, max(4, size/24))
    periodic_blur_2d_into(&luma, &mut blur_out, &mut blur_tmp, size, (size / 24).max(4));
    for i in 0..n_pix {
        height[i] -= 0.35f32 * blur_out[i];
    }
    drop(blur_out);
    drop(blur_tmp);
    drop(luma);

    // Deterministic sequential f64 std calculation (identical across thread counts & platforms).
    let n = (size * size) as f64;
    let mut sum = 0.0f64;
    for &h in &height {
        sum += h as f64;
    }
    let mean = sum / n;
    let mut var_sum = 0.0f64;
    for &h in &height {
        let d = (h as f64) - mean;
        var_sum += d * d;
    }
    let std = (var_sum / n).sqrt().max(1e-3);
    let inv_std = (1.0 / std) as f32;
    for h in &mut height {
        *h = (*h * inv_std).clamp(-3.5, 3.5);
    }

    // Step 3: Fused periodic central differences -> tangent normal -> HL2 3-basis -> crevice AO -> u8 RGB.
    const B0X: f32 = 0.81649658;
    const B0Y: f32 = 0.0;
    const B0Z: f32 = 0.57735027;
    const B1X: f32 = -0.40824829;
    const B1Y: f32 = 0.70710678;
    const B1Z: f32 = 0.57735027;
    const B2X: f32 = -0.40824829;
    const B2Y: f32 = -0.70710678;
    const B2Z: f32 = 0.57735027;

    let row_bytes = size * 3;
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, out_row)| {
            let y_up = if y == 0 { size - 1 } else { y - 1 };
            let y_dn = if y + 1 == size { 0 } else { y + 1 };
            let r_cur = &height[y * size..(y + 1) * size];
            let r_up = &height[y_up * size..(y_up + 1) * size];
            let r_dn = &height[y_dn * size..(y_dn + 1) * size];

            for x in 0..size {
                let x_lt = if x == 0 { size - 1 } else { x - 1 };
                let x_rt = if x + 1 == size { 0 } else { x + 1 };

                let gx = 0.5f32 * (r_cur[x_rt] - r_cur[x_lt]);
                let gy = 0.5f32 * (r_dn[x] - r_up[x]);

                let nx0 = -gx * strength;
                let ny0 = -gy * strength;
                let nz0 = 1.0f32;
                let inv_len = 1.0f32 / (nx0 * nx0 + ny0 * ny0 + nz0 * nz0).sqrt();
                let nx = nx0 * inv_len;
                let ny = ny0 * inv_len;
                let nz = nz0 * inv_len;

                let d0 = (nx * B0X + ny * B0Y + nz * B0Z).max(0.0);
                let d1 = (nx * B1X + ny * B1Y + nz * B1Z).max(0.0);
                let d2 = (nx * B2X + ny * B2Y + nz * B2Z).max(0.0);
                let mut w0 = d0 * d0;
                let mut w1 = d1 * d1;
                let mut w2 = d2 * d2;
                let wsum = (w0 + w1 + w2).max(1e-6);
                w0 /= wsum;
                w1 /= wsum;
                w2 /= wsum;

                let crevice = (-r_cur[x] * 0.25f32).clamp(0.0, 1.0);
                let ao = (0.95f32 - ao_strength * crevice).clamp(0.62, 0.98);

                let o = x * 3;
                out_row[o] = (w0 * ao * 255.0f32).clamp(0.0, 255.0).round_ties_even() as u8;
                out_row[o + 1] = (w1 * ao * 255.0f32).clamp(0.0, 255.0).round_ties_even() as u8;
                out_row[o + 2] = (w2 * ao * 255.0f32).clamp(0.0, 255.0).round_ties_even() as u8;
            }
        });
}
