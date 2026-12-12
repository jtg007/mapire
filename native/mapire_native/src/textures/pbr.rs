//! Deterministic PBR texture preparation for Source Engine DX9 / VTF pipelines:
//! - Power-of-Two resizing (separable area-box downscale / bilinear upscale / exact copy)
//! - OpenGL (+Y) -> DirectX (-Y) normal map green-channel inversion (`G = 255 - G`)
//! - Optional unit-length tangent normal renormalization
//! - Optional alpha-channel packing & roughness inversion (`$phong` gloss)
//! - Optional DX9 metallic albedo lift

use rayon::prelude::*;

/// Snap `dim` to the nearest power of two (`>= 1`), capped at the largest power of two `<= max_dim`.
pub fn nearest_pot_capped(dim: usize, max_dim: usize) -> usize {
    let cap_in = max_dim.max(1);
    let max_pot = 1usize << (usize::BITS - 1 - cap_in.leading_zeros());
    let d = dim.max(1);
    let lo = 1usize << (usize::BITS - 1 - d.leading_zeros());
    let chosen = if d == lo {
        lo
    } else {
        let hi = lo.saturating_mul(2);
        if (d - lo).saturating_mul(2) >= (hi - lo) {
            hi
        } else {
            lo
        }
    };
    chosen.min(max_pot).max(1)
}

#[inline(always)]
fn round_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round_ties_even() as u8
}

/// Resample a 1D row of `in_w` RGBA pixels (f32x4) to `out_w` pixels using:
/// - Exact area-box integration when `out_w < in_w`
/// - Aligned-center bilinear interpolation when `out_w > in_w`
/// - Exact copy when `out_w == in_w`
fn resample_1d_rgba_row(src: &[f32], in_w: usize, dst: &mut [f32], out_w: usize) {
    if out_w == in_w {
        dst.copy_from_slice(src);
        return;
    }
    if out_w < in_w {
        let scale = (in_w as f64) / (out_w as f64);
        for x in 0..out_w {
            let start = (x as f64) * scale;
            let end = ((x + 1) as f64) * scale;
            let i_start = start.floor() as usize;
            let i_end = (end.ceil() as usize).min(in_w);
            let mut acc = [0.0f64; 4];
            let mut wsum = 0.0f64;
            for i in i_start..i_end {
                let lo = start.max(i as f64);
                let hi = end.min((i + 1) as f64);
                let w = (hi - lo).max(0.0);
                if w > 0.0 {
                    let off = i * 4;
                    acc[0] += (src[off] as f64) * w;
                    acc[1] += (src[off + 1] as f64) * w;
                    acc[2] += (src[off + 2] as f64) * w;
                    acc[3] += (src[off + 3] as f64) * w;
                    wsum += w;
                }
            }
            let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
            let o = x * 4;
            dst[o] = (acc[0] * inv) as f32;
            dst[o + 1] = (acc[1] * inv) as f32;
            dst[o + 2] = (acc[2] * inv) as f32;
            dst[o + 3] = (acc[3] * inv) as f32;
        }
    } else {
        let scale = (in_w as f64) / (out_w as f64);
        let max_idx = (in_w - 1) as isize;
        for x in 0..out_w {
            let pos = ((x as f64) + 0.5) * scale - 0.5;
            let i0_raw = pos.floor() as isize;
            let frac = (pos - (i0_raw as f64)) as f32;
            let i0 = i0_raw.clamp(0, max_idx) as usize;
            let i1 = (i0_raw + 1).clamp(0, max_idx) as usize;
            let w0 = 1.0f32 - frac;
            let w1 = frac;
            let o0 = i0 * 4;
            let o1 = i1 * 4;
            let o = x * 4;
            dst[o] = src[o0] * w0 + src[o1] * w1;
            dst[o + 1] = src[o0 + 1] * w0 + src[o1 + 1] * w1;
            dst[o + 2] = src[o0 + 2] * w0 + src[o1 + 2] * w1;
            dst[o + 3] = src[o0 + 3] * w0 + src[o1 + 3] * w1;
        }
    }
}

/// Resample a single-channel 2D plane `(in_h, in_w)` extracted at `(stride, ch_offset)` to `(out_h, out_w)` u8.
fn resample_single_channel_u8(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    channels: usize,
    ch_offset: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    if in_w == out_w && in_h == out_h {
        let mut out = vec![0u8; out_w * out_h];
        if channels == 1 {
            out.copy_from_slice(src);
        } else {
            for (dst, px) in out.iter_mut().zip(src.chunks_exact(channels)) {
                *dst = px[ch_offset];
            }
        }
        return out;
    }

    // Horizontal pass -> (in_h, out_w) f32
    let mut horiz = vec![0.0f32; in_h * out_w];
    let scale_x = (in_w as f64) / (out_w as f64);
    horiz
        .par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let row_base = y * in_w * channels;
            if out_w == in_w {
                for x in 0..out_w {
                    dst_row[x] = src[row_base + x * channels + ch_offset] as f32;
                }
            } else if out_w < in_w {
                for x in 0..out_w {
                    let start = (x as f64) * scale_x;
                    let end = ((x + 1) as f64) * scale_x;
                    let i_start = start.floor() as usize;
                    let i_end = (end.ceil() as usize).min(in_w);
                    let mut acc = 0.0f64;
                    let mut wsum = 0.0f64;
                    for i in i_start..i_end {
                        let w = (end.min((i + 1) as f64) - start.max(i as f64)).max(0.0);
                        if w > 0.0 {
                            acc += (src[row_base + i * channels + ch_offset] as f64) * w;
                            wsum += w;
                        }
                    }
                    dst_row[x] = if wsum > 0.0 { (acc / wsum) as f32 } else { 0.0 };
                }
            } else {
                let max_idx = (in_w - 1) as isize;
                for x in 0..out_w {
                    let pos = ((x as f64) + 0.5) * scale_x - 0.5;
                    let i0_raw = pos.floor() as isize;
                    let frac = (pos - (i0_raw as f64)) as f32;
                    let i0 = i0_raw.clamp(0, max_idx) as usize;
                    let i1 = (i0_raw + 1).clamp(0, max_idx) as usize;
                    let v0 = src[row_base + i0 * channels + ch_offset] as f32;
                    let v1 = src[row_base + i1 * channels + ch_offset] as f32;
                    dst_row[x] = v0 * (1.0 - frac) + v1 * frac;
                }
            }
        });

    // Vertical pass -> (out_h, out_w) u8
    let mut out = vec![0u8; out_h * out_w];
    let scale_y = (in_h as f64) / (out_h as f64);
    out.par_chunks_mut(out_w).enumerate().for_each(|(y, dst_row)| {
        if out_h == in_h {
            let src_row = &horiz[y * out_w..(y + 1) * out_w];
            for x in 0..out_w {
                dst_row[x] = round_u8(src_row[x]);
            }
        } else if out_h < in_h {
            let start = (y as f64) * scale_y;
            let end = ((y + 1) as f64) * scale_y;
            let i_start = start.floor() as usize;
            let i_end = (end.ceil() as usize).min(in_h);
            for x in 0..out_w {
                let mut acc = 0.0f64;
                let mut wsum = 0.0f64;
                for i in i_start..i_end {
                    let w = (end.min((i + 1) as f64) - start.max(i as f64)).max(0.0);
                    if w > 0.0 {
                        acc += (horiz[i * out_w + x] as f64) * w;
                        wsum += w;
                    }
                }
                dst_row[x] = if wsum > 0.0 { round_u8((acc / wsum) as f32) } else { 0 };
            }
        } else {
            let max_idx = (in_h - 1) as isize;
            let pos = ((y as f64) + 0.5) * scale_y - 0.5;
            let i0_raw = pos.floor() as isize;
            let frac = (pos - (i0_raw as f64)) as f32;
            let i0 = i0_raw.clamp(0, max_idx) as usize;
            let i1 = (i0_raw + 1).clamp(0, max_idx) as usize;
            let row0 = &horiz[i0 * out_w..(i0 + 1) * out_w];
            let row1 = &horiz[i1 * out_w..(i1 + 1) * out_w];
            for x in 0..out_w {
                dst_row[x] = round_u8(row0[x] * (1.0 - frac) + row1[x] * frac);
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_pbr_texture_into(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    in_channels: usize,
    out_w: usize,
    out_h: usize,
    invert_green: bool,
    renormalize_normal: bool,
    alpha_src: Option<(&[u8], usize, usize, usize, usize)>,
    invert_alpha: bool,
    metallic_lift: f32,
    out: &mut [u8],
) {
    debug_assert!(in_channels == 3 || in_channels == 4);
    debug_assert_eq!(out.len(), out_w * out_h * 4);

    // Optional resized external alpha plane (only allocated if alpha_src is provided).
    let packed_alpha: Option<Vec<u8>> = alpha_src.map(|(abuf, aw, ah, ach, aidx)| {
        resample_single_channel_u8(abuf, aw, ah, ach, aidx, out_w, out_h)
    });

    let lift = metallic_lift.clamp(0.0, 1.0);

    // Fast path when no resizing is needed: single-pass pixel transform with zero scratch!
    if in_w == out_w && in_h == out_h {
        let out_row_bytes = out_w * 4;
        let in_row_bytes = in_w * in_channels;
        out.par_chunks_mut(out_row_bytes)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &src[y * in_row_bytes..(y + 1) * in_row_bytes];
                let alpha_row = packed_alpha.as_ref().map(|a| &a[y * out_w..(y + 1) * out_w]);
                for x in 0..out_w {
                    let s = x * in_channels;
                    let mut r = src_row[s];
                    let mut g = src_row[s + 1];
                    let mut b = src_row[s + 2];
                    let mut a = match alpha_row {
                        Some(ar) => ar[x],
                        None => {
                            if in_channels == 4 {
                                src_row[s + 3]
                            } else {
                                255
                            }
                        }
                    };
                    if invert_green {
                        g = 255u8 - g;
                    }
                    if invert_alpha {
                        a = 255u8 - a;
                    }
                    if renormalize_normal {
                        let nx = (r as f32) * (2.0 / 255.0) - 1.0;
                        let ny = (g as f32) * (2.0 / 255.0) - 1.0;
                        let nz = (b as f32) * (2.0 / 255.0) - 1.0;
                        let len_sq = nx * nx + ny * ny + nz * nz;
                        if len_sq < 1e-10 {
                            r = 128;
                            g = 128;
                            b = 255;
                        } else {
                            let inv = 1.0 / len_sq.sqrt();
                            r = round_u8(((nx * inv) * 0.5 + 0.5) * 255.0);
                            g = round_u8(((ny * inv) * 0.5 + 0.5) * 255.0);
                            b = round_u8(((nz * inv) * 0.5 + 0.5) * 255.0);
                        }
                    } else if lift > 0.0 {
                        r = round_u8((r as f32) + lift * (255.0 - (r as f32)));
                        g = round_u8((g as f32) + lift * (255.0 - (g as f32)));
                        b = round_u8((b as f32) + lift * (255.0 - (b as f32)));
                    }
                    let d = x * 4;
                    dst_row[d] = r;
                    dst_row[d + 1] = g;
                    dst_row[d + 2] = b;
                    dst_row[d + 3] = a;
                }
            });
        return;
    }

    // Separable resize path: horizontal pass (in_h x out_w x 4 f32), then vertical pass directly into out.
    let mut horiz = vec![0.0f32; in_h * out_w * 4];
    let in_row_bytes = in_w * in_channels;
    horiz
        .par_chunks_mut(out_w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * in_row_bytes..(y + 1) * in_row_bytes];
            let mut row_f32 = vec![0.0f32; in_w * 4];
            if in_channels == 4 {
                for x in 0..in_w {
                    let s = x * 4;
                    row_f32[s] = src_row[s] as f32;
                    row_f32[s + 1] = src_row[s + 1] as f32;
                    row_f32[s + 2] = src_row[s + 2] as f32;
                    row_f32[s + 3] = src_row[s + 3] as f32;
                }
            } else {
                for x in 0..in_w {
                    let s = x * 3;
                    let d = x * 4;
                    row_f32[d] = src_row[s] as f32;
                    row_f32[d + 1] = src_row[s + 1] as f32;
                    row_f32[d + 2] = src_row[s + 2] as f32;
                    row_f32[d + 3] = 255.0;
                }
            }
            resample_1d_rgba_row(&row_f32, in_w, dst_row, out_w);
        });

    let scale_y = (in_h as f64) / (out_h as f64);
    let out_row_bytes = out_w * 4;
    out.par_chunks_mut(out_row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let alpha_row = packed_alpha.as_ref().map(|a| &a[y * out_w..(y + 1) * out_w]);
            for x in 0..out_w {
                let rgba: [f32; 4] = if out_h == in_h {
                    let o = (y * out_w + x) * 4;
                    [horiz[o], horiz[o + 1], horiz[o + 2], horiz[o + 3]]
                } else if out_h < in_h {
                    let start = (y as f64) * scale_y;
                    let end = ((y + 1) as f64) * scale_y;
                    let i_start = start.floor() as usize;
                    let i_end = (end.ceil() as usize).min(in_h);
                    let mut acc = [0.0f64; 4];
                    let mut wsum = 0.0f64;
                    for i in i_start..i_end {
                        let w = (end.min((i + 1) as f64) - start.max(i as f64)).max(0.0);
                        if w > 0.0 {
                            let o = (i * out_w + x) * 4;
                            acc[0] += (horiz[o] as f64) * w;
                            acc[1] += (horiz[o + 1] as f64) * w;
                            acc[2] += (horiz[o + 2] as f64) * w;
                            acc[3] += (horiz[o + 3] as f64) * w;
                            wsum += w;
                        }
                    }
                    let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
                    [
                        (acc[0] * inv) as f32,
                        (acc[1] * inv) as f32,
                        (acc[2] * inv) as f32,
                        (acc[3] * inv) as f32,
                    ]
                } else {
                    let max_idx = (in_h - 1) as isize;
                    let pos = ((y as f64) + 0.5) * scale_y - 0.5;
                    let i0_raw = pos.floor() as isize;
                    let frac = (pos - (i0_raw as f64)) as f32;
                    let i0 = i0_raw.clamp(0, max_idx) as usize;
                    let i1 = (i0_raw + 1).clamp(0, max_idx) as usize;
                    let w0 = 1.0f32 - frac;
                    let o0 = (i0 * out_w + x) * 4;
                    let o1 = (i1 * out_w + x) * 4;
                    [
                        horiz[o0] * w0 + horiz[o1] * frac,
                        horiz[o0 + 1] * w0 + horiz[o1 + 1] * frac,
                        horiz[o0 + 2] * w0 + horiz[o1 + 2] * frac,
                        horiz[o0 + 3] * w0 + horiz[o1 + 3] * frac,
                    ]
                };

                let mut r = round_u8(rgba[0]);
                let mut g = round_u8(rgba[1]);
                let mut b = round_u8(rgba[2]);
                let mut a = match alpha_row {
                    Some(ar) => ar[x],
                    None => round_u8(rgba[3]),
                };
                if invert_green {
                    g = 255u8 - g;
                }
                if invert_alpha {
                    a = 255u8 - a;
                }
                if renormalize_normal {
                    let nx = (r as f32) * (2.0 / 255.0) - 1.0;
                    let ny = (g as f32) * (2.0 / 255.0) - 1.0;
                    let nz = (b as f32) * (2.0 / 255.0) - 1.0;
                    let len_sq = nx * nx + ny * ny + nz * nz;
                    if len_sq < 1e-10 {
                        r = 128;
                        g = 128;
                        b = 255;
                    } else {
                        let inv = 1.0 / len_sq.sqrt();
                        r = round_u8(((nx * inv) * 0.5 + 0.5) * 255.0);
                        g = round_u8(((ny * inv) * 0.5 + 0.5) * 255.0);
                        b = round_u8(((nz * inv) * 0.5 + 0.5) * 255.0);
                    }
                } else if lift > 0.0 {
                    r = round_u8((r as f32) + lift * (255.0 - (r as f32)));
                    g = round_u8((g as f32) + lift * (255.0 - (g as f32)));
                    b = round_u8((b as f32) + lift * (255.0 - (b as f32)));
                }
                let d = x * 4;
                dst_row[d] = r;
                dst_row[d + 1] = g;
                dst_row[d + 2] = b;
                dst_row[d + 3] = a;
            }
        });
}
