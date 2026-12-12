//! Deterministic, streaming DXT1 / DXT5 / BGRA8888 VTF v7.2 block encoders.
//!
//! All mipmap downsampling uses strip-based streaming (`STRIP_H = 16`) so that:
//! - Peak scratch RAM stays < 1 MB at 2048² and < 4 MB at 4096² (vs 546 MB / >2.1 GB in NumPy).
//! - Continuous `f32` mipmap math matches the Python reference without u8 rounding drift.
//! - Multi-threaded `rayon` strip encoding produces 100% bit-identical bytes across any thread count.

use rayon::prelude::*;

pub const VTF_FMT_BGRA8888: i32 = 12;
pub const VTF_FMT_DXT1: i32 = 13;
pub const VTF_FMT_DXT5: i32 = 15;
pub const VTF_FMT_NONE: i32 = -1;
pub const VTF_HEADER_SIZE: usize = 80;

pub const DEFAULT_DXT1_FLAGS: u32 = 0x0002 | 0x0010; // TRILINEAR | ANISOTROPIC
pub const DEFAULT_DXT5_FLAGS: u32 = 0x0002 | 0x0010 | 0x2000; // TRILINEAR | ANISOTROPIC | EIGHTBITALPHA
pub const DEFAULT_BGRA8888_FLAGS: u32 = 0x0002 | 0x0008 | 0x0010 | 0x2000;

const STRIP_H: usize = 16;

#[inline]
pub fn is_power_of_two_nonzero(v: usize) -> bool {
    v >= 1 && (v & (v - 1)) == 0
}

#[inline]
pub fn mip_count_for(width: usize, height: usize) -> usize {
    let max_dim = width.max(height);
    (usize::BITS - max_dim.leading_zeros()) as usize
}

#[inline]
pub fn mip_dims(width: usize, height: usize, level: usize) -> (usize, usize) {
    ((width >> level).max(1), (height >> level).max(1))
}

#[inline]
pub fn dxt_mip_bytes(width: usize, height: usize, block_bytes: usize) -> usize {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    bw * bh * block_bytes
}

#[inline]
pub fn lowres_dims(width: usize, height: usize, lowres_max: usize) -> Option<(usize, usize, usize)> {
    if lowres_max == 0 {
        return None;
    }
    let count = mip_count_for(width, height);
    for level in 0..count {
        let (mw, mh) = mip_dims(width, height, level);
        if mw <= lowres_max && mh <= lowres_max {
            return Some((level, mw, mh));
        }
    }
    let last = count - 1;
    let (mw, mh) = mip_dims(width, height, last);
    Some((last, mw, mh))
}

/// Precomputed RGB565 quantization LUTs matching `np.round(v * (31.0 / 255.0))` (ties-to-even).
const fn build_pack5_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        // Exact rational: i * 31 / 255, round ties to even (255 is odd so no exact 0.5 tie occurs!)
        let num = i * 31;
        let q = num / 255;
        let rem = num % 255;
        lut[i] = if rem * 2 > 255 { (q + 1) as u16 } else { q as u16 };
        i += 1;
    }
    lut
}

const fn build_pack6_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        // 63 / 255 = 21 / 85 (odd denominator, so no exact 0.5 tie occurs!)
        let num = i * 63;
        let q = num / 255;
        let rem = num % 255;
        lut[i] = if rem * 2 > 255 { (q + 1) as u16 } else { q as u16 };
        i += 1;
    }
    lut
}

const PACK5_LUT: [u16; 256] = build_pack5_lut();
const PACK6_LUT: [u16; 256] = build_pack6_lut();

#[inline(always)]
fn pack565_u8(r: u8, g: u8, b: u8) -> u16 {
    (PACK5_LUT[r as usize] << 11) | (PACK6_LUT[g as usize] << 5) | PACK5_LUT[b as usize]
}

#[inline(always)]
fn unpack565_f32(c: u16) -> [f32; 3] {
    let r = ((c >> 11) & 31) as f32 * (255.0 / 31.0);
    let g = ((c >> 5) & 63) as f32 * (255.0 / 63.0);
    let b = (c & 31) as f32 * (255.0 / 31.0);
    [r, g, b]
}

/// Encode one 4x4 RGB block (`16` pixels `[r, g, b]` as `u8`) into 8 DXT1 bytes.
///
/// Mirrors `source/skybox_2d.py::encode_dxt1`: luminance-axis endpoint selection,
/// 4-color opaque mode (`c0 >= c1`), and perceptual RGB distance (`2*dr² + 4*dg² + db²`).
#[inline(always)]
pub fn encode_dxt1_color_block(block: &[[u8; 3]; 16], out: &mut [u8]) {
    let mut max_luma = -1.0f32;
    let mut min_luma = f32::INFINITY;
    let mut idx_max = 0usize;
    let mut idx_min = 0usize;

    for (i, px) in block.iter().enumerate() {
        let luma = 0.299f32 * (px[0] as f32) + 0.587f32 * (px[1] as f32) + 0.114f32 * (px[2] as f32);
        if luma > max_luma {
            max_luma = luma;
            idx_max = i;
        }
        if luma < min_luma {
            min_luma = luma;
            idx_min = i;
        }
    }

    let hi = block[idx_max];
    let lo = block[idx_min];
    let mut c0 = pack565_u8(hi[0], hi[1], hi[2]);
    let mut c1 = pack565_u8(lo[0], lo[1], lo[2]);
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }

    out[0] = (c0 & 0xFF) as u8;
    out[1] = (c0 >> 8) as u8;
    out[2] = (c1 & 0xFF) as u8;
    out[3] = (c1 >> 8) as u8;

    if c0 == c1 {
        out[4] = 0;
        out[5] = 0;
        out[6] = 0;
        out[7] = 0;
        return;
    }

    let p0 = unpack565_f32(c0);
    let p1 = unpack565_f32(c1);
    let p2 = [
        (2.0 * p0[0] + p1[0]) / 3.0,
        (2.0 * p0[1] + p1[1]) / 3.0,
        (2.0 * p0[2] + p1[2]) / 3.0,
    ];
    let p3 = [
        (p0[0] + 2.0 * p1[0]) / 3.0,
        (p0[1] + 2.0 * p1[1]) / 3.0,
        (p0[2] + 2.0 * p1[2]) / 3.0,
    ];
    let palette = [p0, p1, p2, p3];

    let mut bitfield = 0u32;
    for (i, px) in block.iter().enumerate() {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let b = px[2] as f32;
        let mut best_idx = 0u32;
        let mut best_dist = f32::INFINITY;
        for (p_idx, pal) in palette.iter().enumerate() {
            let dr = r - pal[0];
            let dg = g - pal[1];
            let db = b - pal[2];
            let d = 2.0 * dr * dr + 4.0 * dg * dg + db * db;
            if d < best_dist {
                best_dist = d;
                best_idx = p_idx as u32;
            }
        }
        bitfield |= best_idx << (i * 2);
    }

    let bf = bitfield.to_le_bytes();
    out[4..8].copy_from_slice(&bf);
}

/// Encode one 4x4 alpha block (`16` alpha values) into 8 DXT5 bytes.
///
/// Evaluates both the 8-level interpolated mode (`a0 > a1`) and—when exact 0/255 cutouts
/// coexist with interior alphas—the 6-level + {0, 255} mode (`a0 <= a1`), picking the lower
/// squared error deterministically.
#[inline(always)]
pub fn encode_dxt5_alpha_block(alphas: &[u8; 16], out: &mut [u8]) {
    let mut min_a = 255u8;
    let mut max_a = 0u8;
    let mut min_inner = 255u8;
    let mut max_inner = 0u8;
    let mut has_extreme = false;

    for &a in alphas.iter() {
        if a < min_a {
            min_a = a;
        }
        if a > max_a {
            max_a = a;
        }
        if a == 0 || a == 255 {
            has_extreme = true;
        } else {
            if a < min_inner {
                min_inner = a;
            }
            if a > max_inner {
                max_inner = a;
            }
        }
    }

    if min_a == max_a {
        out[0] = max_a;
        out[1] = min_a;
        out[2..8].fill(0);
        return;
    }

    // Mode 1: 8-level interpolation (a0 > a1).
    let (a0_8, a1_8) = (max_a, min_a);
    let pal8 = build_alpha_palette_8(a0_8, a1_8);
    let (err8, bits8) = quantize_alpha_block(alphas, &pal8);

    let mut best_a0 = a0_8;
    let mut best_a1 = a1_8;
    let mut best_bits = bits8;

    // Mode 2: 6-level interpolation + exact {0, 255} (a0 <= a1), useful for sharp cutouts with smooth fringes.
    if has_extreme && min_inner <= max_inner {
        let (a0_6, a1_6) = (min_inner, max_inner);
        let pal6 = build_alpha_palette_6(a0_6, a1_6);
        let (err6, bits6) = quantize_alpha_block(alphas, &pal6);
        if err6 < err8 {
            best_a0 = a0_6;
            best_a1 = a1_6;
            best_bits = bits6;
        }
    }

    out[0] = best_a0;
    out[1] = best_a1;
    let le = best_bits.to_le_bytes();
    out[2..8].copy_from_slice(&le[0..6]);
}

#[inline(always)]
fn build_alpha_palette_8(a0: u8, a1: u8) -> [i32; 8] {
    let x0 = a0 as i32;
    let x1 = a1 as i32;
    [
        x0,
        x1,
        (6 * x0 + x1) / 7,
        (5 * x0 + 2 * x1) / 7,
        (4 * x0 + 3 * x1) / 7,
        (3 * x0 + 4 * x1) / 7,
        (2 * x0 + 5 * x1) / 7,
        (x0 + 6 * x1) / 7,
    ]
}

#[inline(always)]
fn build_alpha_palette_6(a0: u8, a1: u8) -> [i32; 8] {
    let x0 = a0 as i32;
    let x1 = a1 as i32;
    [
        x0,
        x1,
        (4 * x0 + x1) / 5,
        (3 * x0 + 2 * x1) / 5,
        (2 * x0 + 3 * x1) / 5,
        (x0 + 4 * x1) / 5,
        0,
        255,
    ]
}

#[inline(always)]
fn quantize_alpha_block(alphas: &[u8; 16], pal: &[i32; 8]) -> (u32, u64) {
    let mut total_err = 0u32;
    let mut bits = 0u64;
    for (i, &a) in alphas.iter().enumerate() {
        let av = a as i32;
        let mut best_idx = 0u64;
        let mut best_err = i32::MAX;
        for (p_idx, &pv) in pal.iter().enumerate() {
            let d = av - pv;
            let e = d * d;
            if e < best_err {
                best_err = e;
                best_idx = p_idx as u64;
            }
        }
        total_err += best_err as u32;
        bits |= best_idx << (i * 3);
    }
    (total_err, bits)
}

#[inline(always)]
fn round_f32_to_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round_ties_even() as u8
}

#[inline(always)]
fn truncate_plus_half_to_u8(v: f32) -> u8 {
    (v + 0.5).clamp(0.0, 255.0) as u8
}

/// Renormalize an RGB tangent-space normal stored in `[0, 255]` float range.
#[inline(always)]
fn renormalize_normal_rgb(r: f32, g: f32, b: f32) -> [f32; 3] {
    let nx = r * (2.0 / 255.0) - 1.0;
    let ny = g * (2.0 / 255.0) - 1.0;
    let nz = b * (2.0 / 255.0) - 1.0;
    let len_sq = nx * nx + ny * ny + nz * nz;
    if len_sq < 1e-10 {
        return [127.5, 127.5, 255.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [
        ((nx * inv) * 0.5 + 0.5) * 255.0,
        ((ny * inv) * 0.5 + 0.5) * 255.0,
        ((nz * inv) * 0.5 + 0.5) * 255.0,
    ]
}

/// Encode a single RGB u8 image `(height, width, 3)` into raw DXT1 bytes (parallel by block-row).
pub fn encode_dxt1_u8_into(src: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 8;
    debug_assert_eq!(out.len(), bh * row_bytes);

    let encode_block_row = |by: usize, out_row: &mut [u8]| {
        let y0 = by * 4;
        let mut block = [[0u8; 3]; 16];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 3;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 3;
                    block[dy * 4 + dx] = [src[off], src[off + 1], src[off + 2]];
                }
            }
            encode_dxt1_color_block(&block, &mut out_row[bx * 8..bx * 8 + 8]);
        }
    };

    if bh * bw >= 1024 {
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(by, out_row)| encode_block_row(by, out_row));
    } else {
        for (by, out_row) in out.chunks_mut(row_bytes).enumerate() {
            encode_block_row(by, out_row);
        }
    }
}

/// Encode a single RGBA u8 image `(height, width, 4)` into raw DXT5 bytes (parallel by block-row).
pub fn encode_dxt5_u8_into(src: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 16;
    debug_assert_eq!(out.len(), bh * row_bytes);

    let encode_block_row = |by: usize, out_row: &mut [u8]| {
        let y0 = by * 4;
        let mut rgb_block = [[0u8; 3]; 16];
        let mut alpha_block = [0u8; 16];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 4;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 4;
                    let idx = dy * 4 + dx;
                    rgb_block[idx] = [src[off], src[off + 1], src[off + 2]];
                    alpha_block[idx] = src[off + 3];
                }
            }
            let dst = &mut out_row[bx * 16..bx * 16 + 16];
            encode_dxt5_alpha_block(&alpha_block, &mut dst[0..8]);
            encode_dxt1_color_block(&rgb_block, &mut dst[8..16]);
        }
    };

    if bh * bw >= 1024 {
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(by, out_row)| encode_block_row(by, out_row));
    } else {
        for (by, out_row) in out.chunks_mut(row_bytes).enumerate() {
            encode_block_row(by, out_row);
        }
    }
}

fn encode_dxt1_f32_into(src: &[f32], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 8;
    let mut block = [[0u8; 3]; 16];
    for by in 0..bh {
        let y0 = by * 4;
        let out_row = &mut out[by * row_bytes..(by + 1) * row_bytes];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 3;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 3;
                    block[dy * 4 + dx] = [
                        round_f32_to_u8(src[off]),
                        round_f32_to_u8(src[off + 1]),
                        round_f32_to_u8(src[off + 2]),
                    ];
                }
            }
            encode_dxt1_color_block(&block, &mut out_row[bx * 8..bx * 8 + 8]);
        }
    }
}

fn encode_dxt5_f32_into(src: &[f32], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 16;
    let mut rgb_block = [[0u8; 3]; 16];
    let mut alpha_block = [0u8; 16];
    for by in 0..bh {
        let y0 = by * 4;
        let out_row = &mut out[by * row_bytes..(by + 1) * row_bytes];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 4;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 4;
                    let idx = dy * 4 + dx;
                    rgb_block[idx] = [
                        round_f32_to_u8(src[off]),
                        round_f32_to_u8(src[off + 1]),
                        round_f32_to_u8(src[off + 2]),
                    ];
                    alpha_block[idx] = round_f32_to_u8(src[off + 3]);
                }
            }
            let dst = &mut out_row[bx * 16..bx * 16 + 16];
            encode_dxt5_alpha_block(&alpha_block, &mut dst[0..8]);
            encode_dxt1_color_block(&rgb_block, &mut dst[8..16]);
        }
    }
}

fn encode_dxt1_from_rgba_f32_into(src: &[f32], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 8;
    let mut block = [[0u8; 3]; 16];
    for by in 0..bh {
        let y0 = by * 4;
        let out_row = &mut out[by * row_bytes..(by + 1) * row_bytes];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 4;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 4;
                    block[dy * 4 + dx] = [
                        round_f32_to_u8(src[off]),
                        round_f32_to_u8(src[off + 1]),
                        round_f32_to_u8(src[off + 2]),
                    ];
                }
            }
            encode_dxt1_color_block(&block, &mut out_row[bx * 8..bx * 8 + 8]);
        }
    }
}

fn encode_dxt1_from_rgba_u8_into(src: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);
    let row_bytes = bw * 8;
    let mut block = [[0u8; 3]; 16];
    for by in 0..bh {
        let y0 = by * 4;
        let out_row = &mut out[by * row_bytes..(by + 1) * row_bytes];
        for bx in 0..bw {
            let x0 = bx * 4;
            for dy in 0..4 {
                let sy = (y0 + dy).min(height - 1);
                let row_off = sy * width * 4;
                for dx in 0..4 {
                    let sx = (x0 + dx).min(width - 1);
                    let off = row_off + sx * 4;
                    block[dy * 4 + dx] = [src[off], src[off + 1], src[off + 2]];
                }
            }
            encode_dxt1_color_block(&block, &mut out_row[bx * 8..bx * 8 + 8]);
        }
    }
}

/// Exact deterministic integer RGB mean reflectivity `(mean_r / 255, mean_g / 255, mean_b / 255)`.
fn compute_reflectivity_u8(src: &[u8], width: usize, height: usize, channels: usize) -> [f32; 3] {
    let row_stride = width * channels;
    let row_sums: Vec<[u64; 3]> = if height >= 64 {
        src.par_chunks(row_stride)
            .map(|row| {
                let mut r = 0u64;
                let mut g = 0u64;
                let mut b = 0u64;
                for px in row.chunks_exact(channels) {
                    r += px[0] as u64;
                    g += px[1] as u64;
                    b += px[2] as u64;
                }
                [r, g, b]
            })
            .collect()
    } else {
        src.chunks(row_stride)
            .map(|row| {
                let mut r = 0u64;
                let mut g = 0u64;
                let mut b = 0u64;
                for px in row.chunks_exact(channels) {
                    r += px[0] as u64;
                    g += px[1] as u64;
                    b += px[2] as u64;
                }
                [r, g, b]
            })
            .collect()
    };

    // Integer u64 addition is exact and associative.
    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    for s in row_sums {
        sr += s[0];
        sg += s[1];
        sb += s[2];
    }
    let denom = (width as f64) * (height as f64) * 255.0;
    [(sr as f64 / denom) as f32, (sg as f64 / denom) as f32, (sb as f64 / denom) as f32]
}

fn write_vtf_72_header(
    out: &mut [u8],
    width: usize,
    height: usize,
    flags: u32,
    reflectivity: [f32; 3],
    high_format: i32,
    mip_count: usize,
    low_format: i32,
    low_w: usize,
    low_h: usize,
) {
    out[0..VTF_HEADER_SIZE].fill(0);
    out[0..4].copy_from_slice(b"VTF\0");
    out[4..8].copy_from_slice(&7u32.to_le_bytes());
    out[8..12].copy_from_slice(&2u32.to_le_bytes());
    out[12..16].copy_from_slice(&(VTF_HEADER_SIZE as u32).to_le_bytes());
    out[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    out[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    out[20..24].copy_from_slice(&flags.to_le_bytes());
    out[24..26].copy_from_slice(&1u16.to_le_bytes()); // frames
    out[26..28].copy_from_slice(&0u16.to_le_bytes()); // firstFrame
    out[32..36].copy_from_slice(&reflectivity[0].to_le_bytes());
    out[36..40].copy_from_slice(&reflectivity[1].to_le_bytes());
    out[40..44].copy_from_slice(&reflectivity[2].to_le_bytes());
    out[48..52].copy_from_slice(&1.0f32.to_le_bytes()); // bumpmapScale
    out[52..56].copy_from_slice(&high_format.to_le_bytes());
    out[56] = mip_count as u8;
    out[57..61].copy_from_slice(&low_format.to_le_bytes());
    out[61] = low_w as u8;
    out[62] = low_h as u8;
    out[63..65].copy_from_slice(&1u16.to_le_bytes()); // depth
}

/// Compute exact byte offsets `(start, end)` for every mip level `0` (largest) .. `mip_count - 1` (1x1).
/// VTF stores mips smallest-first right after `header + lowres`.
pub fn compute_vtf_layout(
    width: usize,
    height: usize,
    high_format: i32,
    lowres_max: usize,
) -> (usize, Option<(usize, usize, usize, usize, usize)>, Vec<(usize, usize)>) {
    let count = mip_count_for(width, height);
    let (low_info, low_bytes) = if let Some((lvl, lw, lh)) = lowres_dims(width, height, lowres_max) {
        let lb = dxt_mip_bytes(lw, lh, 8);
        (Some((lvl, lw, lh, VTF_HEADER_SIZE, VTF_HEADER_SIZE + lb)), lb)
    } else {
        (None, 0)
    };

    let mut offsets = vec![(0usize, 0usize); count];
    let mut cursor = VTF_HEADER_SIZE + low_bytes;
    for level in (0..count).rev() {
        let (mw, mh) = mip_dims(width, height, level);
        let sz = match high_format {
            VTF_FMT_DXT1 => dxt_mip_bytes(mw, mh, 8),
            VTF_FMT_DXT5 => dxt_mip_bytes(mw, mh, 16),
            VTF_FMT_BGRA8888 => mw * mh * 4,
            _ => unreachable!(),
        };
        offsets[level] = (cursor, cursor + sz);
        cursor += sz;
    }
    (cursor, low_info, offsets)
}

#[inline(always)]
fn downsample_2x2_rgb_u8_to_f32(
    src: &[u8],
    src_w: usize,
    dst: &mut [f32],
    dst_h: usize,
    normal_map: bool,
) {
    let dst_w = src_w / 2;
    for y in 0..dst_h {
        let r0 = (2 * y) * src_w * 3;
        let r1 = (2 * y + 1) * src_w * 3;
        let out_row = y * dst_w * 3;
        for x in 0..dst_w {
            let c0 = 2 * x * 3;
            let c1 = c0 + 3;
            let mut r = 0.25f32
                * (src[r0 + c0] as f32
                    + src[r1 + c0] as f32
                    + src[r0 + c1] as f32
                    + src[r1 + c1] as f32);
            let mut g = 0.25f32
                * (src[r0 + c0 + 1] as f32
                    + src[r1 + c0 + 1] as f32
                    + src[r0 + c1 + 1] as f32
                    + src[r1 + c1 + 1] as f32);
            let mut b = 0.25f32
                * (src[r0 + c0 + 2] as f32
                    + src[r1 + c0 + 2] as f32
                    + src[r0 + c1 + 2] as f32
                    + src[r1 + c1 + 2] as f32);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            let o = out_row + x * 3;
            dst[o] = r;
            dst[o + 1] = g;
            dst[o + 2] = b;
        }
    }
}

#[inline(always)]
fn downsample_2x2_rgb_f32(
    src: &[f32],
    src_w: usize,
    dst: &mut [f32],
    dst_h: usize,
    normal_map: bool,
) {
    let dst_w = src_w / 2;
    for y in 0..dst_h {
        let r0 = (2 * y) * src_w * 3;
        let r1 = (2 * y + 1) * src_w * 3;
        let out_row = y * dst_w * 3;
        for x in 0..dst_w {
            let c0 = 2 * x * 3;
            let c1 = c0 + 3;
            let mut r = 0.25f32 * (src[r0 + c0] + src[r1 + c0] + src[r0 + c1] + src[r1 + c1]);
            let mut g =
                0.25f32 * (src[r0 + c0 + 1] + src[r1 + c0 + 1] + src[r0 + c1 + 1] + src[r1 + c1 + 1]);
            let mut b =
                0.25f32 * (src[r0 + c0 + 2] + src[r1 + c0 + 2] + src[r0 + c1 + 2] + src[r1 + c1 + 2]);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            let o = out_row + x * 3;
            dst[o] = r;
            dst[o + 1] = g;
            dst[o + 2] = b;
        }
    }
}

fn downsample_step_rgb_f32(src: &[f32], w: usize, h: usize, normal_map: bool) -> (Vec<f32>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0.0f32; nw * nh * 3];
    if w > 1 && h > 1 {
        downsample_2x2_rgb_f32(src, w, &mut dst, nh, normal_map);
    } else if h > 1 {
        for y in 0..nh {
            let i0 = (2 * y) * 3;
            let i1 = (2 * y + 1) * 3;
            let mut r = 0.5f32 * (src[i0] + src[i1]);
            let mut g = 0.5f32 * (src[i0 + 1] + src[i1 + 1]);
            let mut b = 0.5f32 * (src[i0 + 2] + src[i1 + 2]);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            dst[y * 3] = r;
            dst[y * 3 + 1] = g;
            dst[y * 3 + 2] = b;
        }
    } else {
        for x in 0..nw {
            let i0 = (2 * x) * 3;
            let i1 = (2 * x + 1) * 3;
            let mut r = 0.5f32 * (src[i0] + src[i1]);
            let mut g = 0.5f32 * (src[i0 + 1] + src[i1 + 1]);
            let mut b = 0.5f32 * (src[i0 + 2] + src[i1 + 2]);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            dst[x * 3] = r;
            dst[x * 3 + 1] = g;
            dst[x * 3 + 2] = b;
        }
    }
    (dst, nw, nh)
}

#[inline(always)]
fn downsample_2x2_rgba_pixel(
    p00: [f32; 4],
    p10: [f32; 4],
    p01: [f32; 4],
    p11: [f32; 4],
    premul_alpha: bool,
    normal_map: bool,
) -> [f32; 4] {
    if premul_alpha && !normal_map {
        let inv255 = 1.0f32 / 255.0f32;
        let a00 = p00[3] * inv255;
        let a10 = p10[3] * inv255;
        let a01 = p01[3] * inv255;
        let a11 = p11[3] * inv255;
        let a_ds = 0.25f32 * (a00 + a10 + a01 + a11);
        let out_a = (a_ds * 255.0f32).clamp(0.0, 255.0);
        if a_ds > 0.01f32 {
            let safe_a = a_ds.max(1e-4f32);
            let r_ds = 0.25f32 * (p00[0] * a00 + p10[0] * a10 + p01[0] * a01 + p11[0] * a11);
            let g_ds = 0.25f32 * (p00[1] * a00 + p10[1] * a10 + p01[1] * a01 + p11[1] * a11);
            let b_ds = 0.25f32 * (p00[2] * a00 + p10[2] * a10 + p01[2] * a01 + p11[2] * a11);
            [
                (r_ds / safe_a).clamp(0.0, 255.0),
                (g_ds / safe_a).clamp(0.0, 255.0),
                (b_ds / safe_a).clamp(0.0, 255.0),
                out_a,
            ]
        } else {
            [
                (0.25f32 * (p00[0] + p10[0] + p01[0] + p11[0])).clamp(0.0, 255.0),
                (0.25f32 * (p00[1] + p10[1] + p01[1] + p11[1])).clamp(0.0, 255.0),
                (0.25f32 * (p00[2] + p10[2] + p01[2] + p11[2])).clamp(0.0, 255.0),
                out_a,
            ]
        }
    } else {
        let mut r = 0.25f32 * (p00[0] + p10[0] + p01[0] + p11[0]);
        let mut g = 0.25f32 * (p00[1] + p10[1] + p01[1] + p11[1]);
        let mut b = 0.25f32 * (p00[2] + p10[2] + p01[2] + p11[2]);
        let a = 0.25f32 * (p00[3] + p10[3] + p01[3] + p11[3]);
        if normal_map {
            let n = renormalize_normal_rgb(r, g, b);
            r = n[0];
            g = n[1];
            b = n[2];
        }
        [r.clamp(0.0, 255.0), g.clamp(0.0, 255.0), b.clamp(0.0, 255.0), a.clamp(0.0, 255.0)]
    }
}

#[inline(always)]
fn downsample_2x2_rgba_u8_to_f32(
    src: &[u8],
    src_w: usize,
    dst: &mut [f32],
    dst_h: usize,
    premul_alpha: bool,
    normal_map: bool,
) {
    let dst_w = src_w / 2;
    for y in 0..dst_h {
        let r0 = (2 * y) * src_w * 4;
        let r1 = (2 * y + 1) * src_w * 4;
        let out_row = y * dst_w * 4;
        for x in 0..dst_w {
            let c0 = 2 * x * 4;
            let c1 = c0 + 4;
            let p00 = [src[r0 + c0] as f32, src[r0 + c0 + 1] as f32, src[r0 + c0 + 2] as f32, src[r0 + c0 + 3] as f32];
            let p10 = [src[r1 + c0] as f32, src[r1 + c0 + 1] as f32, src[r1 + c0 + 2] as f32, src[r1 + c0 + 3] as f32];
            let p01 = [src[r0 + c1] as f32, src[r0 + c1 + 1] as f32, src[r0 + c1 + 2] as f32, src[r0 + c1 + 3] as f32];
            let p11 = [src[r1 + c1] as f32, src[r1 + c1 + 1] as f32, src[r1 + c1 + 2] as f32, src[r1 + c1 + 3] as f32];
            let res = downsample_2x2_rgba_pixel(p00, p10, p01, p11, premul_alpha, normal_map);
            let o = out_row + x * 4;
            dst[o..o + 4].copy_from_slice(&res);
        }
    }
}

#[inline(always)]
fn downsample_2x2_rgba_f32(
    src: &[f32],
    src_w: usize,
    dst: &mut [f32],
    dst_h: usize,
    premul_alpha: bool,
    normal_map: bool,
) {
    let dst_w = src_w / 2;
    for y in 0..dst_h {
        let r0 = (2 * y) * src_w * 4;
        let r1 = (2 * y + 1) * src_w * 4;
        let out_row = y * dst_w * 4;
        for x in 0..dst_w {
            let c0 = 2 * x * 4;
            let c1 = c0 + 4;
            let p00 = [src[r0 + c0], src[r0 + c0 + 1], src[r0 + c0 + 2], src[r0 + c0 + 3]];
            let p10 = [src[r1 + c0], src[r1 + c0 + 1], src[r1 + c0 + 2], src[r1 + c0 + 3]];
            let p01 = [src[r0 + c1], src[r0 + c1 + 1], src[r0 + c1 + 2], src[r0 + c1 + 3]];
            let p11 = [src[r1 + c1], src[r1 + c1 + 1], src[r1 + c1 + 2], src[r1 + c1 + 3]];
            let res = downsample_2x2_rgba_pixel(p00, p10, p01, p11, premul_alpha, normal_map);
            let o = out_row + x * 4;
            dst[o..o + 4].copy_from_slice(&res);
        }
    }
}

fn downsample_step_rgba_f32(
    src: &[f32],
    w: usize,
    h: usize,
    premul_alpha: bool,
    normal_map: bool,
) -> (Vec<f32>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0.0f32; nw * nh * 4];
    if w > 1 && h > 1 {
        downsample_2x2_rgba_f32(src, w, &mut dst, nh, premul_alpha, normal_map);
    } else if h > 1 {
        for y in 0..nh {
            let i0 = (2 * y) * 4;
            let i1 = (2 * y + 1) * 4;
            let mut r = 0.5f32 * (src[i0] + src[i1]);
            let mut g = 0.5f32 * (src[i0 + 1] + src[i1 + 1]);
            let mut b = 0.5f32 * (src[i0 + 2] + src[i1 + 2]);
            let a = 0.5f32 * (src[i0 + 3] + src[i1 + 3]);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            let o = y * 4;
            dst[o] = r;
            dst[o + 1] = g;
            dst[o + 2] = b;
            dst[o + 3] = a;
        }
    } else {
        for x in 0..nw {
            let i0 = (2 * x) * 4;
            let i1 = (2 * x + 1) * 4;
            let mut r = 0.5f32 * (src[i0] + src[i1]);
            let mut g = 0.5f32 * (src[i0 + 1] + src[i1 + 1]);
            let mut b = 0.5f32 * (src[i0 + 2] + src[i1 + 2]);
            let a = 0.5f32 * (src[i0 + 3] + src[i1 + 3]);
            if normal_map {
                let n = renormalize_normal_rgb(r, g, b);
                r = n[0];
                g = n[1];
                b = n[2];
            }
            let o = x * 4;
            dst[o] = r;
            dst[o + 1] = g;
            dst[o + 2] = b;
            dst[o + 3] = a;
        }
    }
    (dst, nw, nh)
}

#[inline(always)]
fn rgba_u8_to_bgra_into(src: &[u8], out: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

#[inline(always)]
fn rgba_f32_to_bgra_into(src: &[f32], out: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        d[0] = truncate_plus_half_to_u8(s[2]);
        d[1] = truncate_plus_half_to_u8(s[1]);
        d[2] = truncate_plus_half_to_u8(s[0]);
        d[3] = truncate_plus_half_to_u8(s[3]);
    }
}

/// Encode a power-of-two RGB image `(height, width, 3)` into a complete VTF 7.2 DXT1 file buffer.
pub fn encode_vtf_dxt1_mipmapped_into(
    src: &[u8],
    width: usize,
    height: usize,
    flags: u32,
    lowres_max: usize,
    normal_map: bool,
    out: &mut [u8],
) {
    let (total_len, low_info, offsets) = compute_vtf_layout(width, height, VTF_FMT_DXT1, lowres_max);
    debug_assert_eq!(out.len(), total_len);
    let reflectivity = compute_reflectivity_u8(src, width, height, 3);
    let (low_fmt, low_w, low_h) = match low_info {
        Some((_, lw, lh, _, _)) => (VTF_FMT_DXT1, lw, lh),
        None => (VTF_FMT_NONE, 0, 0),
    };
    write_vtf_72_header(out, width, height, flags, reflectivity, VTF_FMT_DXT1, offsets.len(), low_fmt, low_w, low_h);

    if width >= 16 && height >= 16 {
        // Strip-streaming path: process mip 0, 1, 2 in 16-row strips (98.44% of pixels),
        // keeping only mip 3 (W/8 x H/8 x 3 f32) in memory for the tiny tail.
        let (m0_start, m0_end) = offsets[0];
        let (m1_start, m1_end) = offsets[1];
        let (m2_start, m2_end) = offsets[2];
        debug_assert!(m2_end == m1_start && m1_end == m0_start);

        let w1 = width / 2;
        let w2 = width / 4;
        let w3 = width / 8;
        let h3 = height / 8;
        let num_strips = height / STRIP_H;

        let m0_strip_bytes = (STRIP_H / 4) * (width / 4) * 8;
        let m1_strip_bytes = (STRIP_H / 8) * (w1 / 4) * 8;
        let m2_strip_bytes = (STRIP_H / 16) * (w2 / 4) * 8;
        let src_strip_bytes = STRIP_H * width * 3;
        let m3_strip_floats = (STRIP_H / 8) * w3 * 3;

        let mut mip3_f32 = vec![0.0f32; h3 * w3 * 3];

        // Split `out` into non-overlapping mutable slices for mips 2, 1, 0 (stored smallest-first).
        let (_, tail_from_m2) = out.split_at_mut(m2_start);
        let (out_m2, rest_after_m2) = tail_from_m2.split_at_mut(m2_end - m2_start);
        let (out_m1, out_m0) = rest_after_m2.split_at_mut(m1_end - m1_start);
        debug_assert_eq!(out_m0.len(), m0_end - m0_start);

        src.par_chunks(src_strip_bytes)
            .zip(out_m0.par_chunks_mut(m0_strip_bytes))
            .zip(out_m1.par_chunks_mut(m1_strip_bytes))
            .zip(out_m2.par_chunks_mut(m2_strip_bytes))
            .zip(mip3_f32.par_chunks_mut(m3_strip_floats))
            .for_each(|((((src_strip, dst_m0), dst_m1), dst_m2), dst_m3)| {
                // Mip 0: directly from zero-copy u8 input strip.
                encode_dxt1_u8_into(src_strip, width, STRIP_H, dst_m0);

                // Mip 1: 8 x (W/2) f32 scratch (~96 KB at 2048, ~192 KB at 4096).
                let mut m1_buf = vec![0.0f32; (STRIP_H / 2) * w1 * 3];
                downsample_2x2_rgb_u8_to_f32(src_strip, width, &mut m1_buf, STRIP_H / 2, normal_map);
                encode_dxt1_f32_into(&m1_buf, w1, STRIP_H / 2, dst_m1);

                // Mip 2: 4 x (W/4) f32 scratch.
                let mut m2_buf = vec![0.0f32; (STRIP_H / 4) * w2 * 3];
                downsample_2x2_rgb_f32(&m1_buf, w1, &mut m2_buf, STRIP_H / 4, normal_map);
                encode_dxt1_f32_into(&m2_buf, w2, STRIP_H / 4, dst_m2);

                // Mip 3: 2 x (W/8) f32 output into compact mip3_f32 buffer.
                downsample_2x2_rgb_f32(&m2_buf, w2, dst_m3, STRIP_H / 8, normal_map);
            });
        debug_assert_eq!(num_strips * (STRIP_H / 8), h3);

        // Sequential tail for mip 3 .. 1x1 (<= 1.56% of total work).
        let mut cur = mip3_f32;
        let mut cw = w3;
        let mut ch = h3;
        for level in 3..offsets.len() {
            let (s, e) = offsets[level];
            encode_dxt1_f32_into(&cur, cw, ch, &mut out[s..e]);
            if level + 1 < offsets.len() {
                let (next, nw, nh) = downsample_step_rgb_f32(&cur, cw, ch, normal_map);
                cur = next;
                cw = nw;
                ch = nh;
            }
        }
    } else {
        // Tiny image (< 16 px in width or height): simple sequential path (< 4 KB scratch).
        let (s0, e0) = offsets[0];
        encode_dxt1_u8_into(src, width, height, &mut out[s0..e0]);
        if offsets.len() > 1 {
            let mut cur: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            let mut cw = width;
            let mut ch = height;
            for level in 1..offsets.len() {
                let (next, nw, nh) = downsample_step_rgb_f32(&cur, cw, ch, normal_map);
                cur = next;
                cw = nw;
                ch = nh;
                let (s, e) = offsets[level];
                encode_dxt1_f32_into(&cur, cw, ch, &mut out[s..e]);
            }
        }
    }

    // Copy the matching mip's already-encoded DXT1 bytes into the low-res thumbnail slot.
    if let Some((low_level, _, _, low_start, low_end)) = low_info {
        let (ms, me) = offsets[low_level];
        debug_assert_eq!(me - ms, low_end - low_start);
        out.copy_within(ms..me, low_start);
    }
}

/// Encode a power-of-two RGBA image `(height, width, 4)` into a complete VTF 7.2 DXT5 file buffer.
pub fn encode_vtf_dxt5_mipmapped_into(
    src: &[u8],
    width: usize,
    height: usize,
    flags: u32,
    premul_alpha: bool,
    lowres_max: usize,
    normal_map: bool,
    out: &mut [u8],
) {
    let (total_len, low_info, offsets) = compute_vtf_layout(width, height, VTF_FMT_DXT5, lowres_max);
    debug_assert_eq!(out.len(), total_len);
    let reflectivity = compute_reflectivity_u8(src, width, height, 4);
    let (low_fmt, low_w, low_h) = match low_info {
        Some((_, lw, lh, _, _)) => (VTF_FMT_DXT1, lw, lh),
        None => (VTF_FMT_NONE, 0, 0),
    };
    write_vtf_72_header(out, width, height, flags, reflectivity, VTF_FMT_DXT5, offsets.len(), low_fmt, low_w, low_h);

    if width >= 16 && height >= 16 {
        let (m0_start, m0_end) = offsets[0];
        let (m1_start, m1_end) = offsets[1];
        let (m2_start, m2_end) = offsets[2];
        debug_assert!(m2_end == m1_start && m1_end == m0_start);

        let w1 = width / 2;
        let w2 = width / 4;
        let w3 = width / 8;
        let h3 = height / 8;

        let m0_strip_bytes = (STRIP_H / 4) * (width / 4) * 16;
        let m1_strip_bytes = (STRIP_H / 8) * (w1 / 4) * 16;
        let m2_strip_bytes = (STRIP_H / 16) * (w2 / 4) * 16;
        let src_strip_bytes = STRIP_H * width * 4;
        let m3_strip_floats = (STRIP_H / 8) * w3 * 4;

        let mut mip3_f32 = vec![0.0f32; h3 * w3 * 4];

        let (_, tail_from_m2) = out.split_at_mut(m2_start);
        let (out_m2, rest_after_m2) = tail_from_m2.split_at_mut(m2_end - m2_start);
        let (out_m1, out_m0) = rest_after_m2.split_at_mut(m1_end - m1_start);
        debug_assert_eq!(out_m0.len(), m0_end - m0_start);

        src.par_chunks(src_strip_bytes)
            .zip(out_m0.par_chunks_mut(m0_strip_bytes))
            .zip(out_m1.par_chunks_mut(m1_strip_bytes))
            .zip(out_m2.par_chunks_mut(m2_strip_bytes))
            .zip(mip3_f32.par_chunks_mut(m3_strip_floats))
            .for_each(|((((src_strip, dst_m0), dst_m1), dst_m2), dst_m3)| {
                encode_dxt5_u8_into(src_strip, width, STRIP_H, dst_m0);

                let mut m1_buf = vec![0.0f32; (STRIP_H / 2) * w1 * 4];
                downsample_2x2_rgba_u8_to_f32(src_strip, width, &mut m1_buf, STRIP_H / 2, premul_alpha, normal_map);
                encode_dxt5_f32_into(&m1_buf, w1, STRIP_H / 2, dst_m1);

                let mut m2_buf = vec![0.0f32; (STRIP_H / 4) * w2 * 4];
                downsample_2x2_rgba_f32(&m1_buf, w1, &mut m2_buf, STRIP_H / 4, premul_alpha, normal_map);
                encode_dxt5_f32_into(&m2_buf, w2, STRIP_H / 4, dst_m2);

                downsample_2x2_rgba_f32(&m2_buf, w2, dst_m3, STRIP_H / 8, premul_alpha, normal_map);
            });

        // If low-res thumbnail is at level 0, 1, or 2 (e.g. a 16x16 texture!), encode it from src/mip.
        let mut wrote_lowres = false;
        if let Some((low_level, lw, lh, low_start, low_end)) = low_info {
            if low_level == 0 {
                encode_dxt1_from_rgba_u8_into(src, lw, lh, &mut out[low_start..low_end]);
                wrote_lowres = true;
            } else if low_level < 3 {
                // Only happens for small textures (max dim 32 or 64) where lowres_max >= 16.
                let mut tmp: Vec<f32> = src.iter().map(|&v| v as f32).collect();
                let mut tw = width;
                let mut th = height;
                for _ in 0..low_level {
                    let (next, nw, nh) = downsample_step_rgba_f32(&tmp, tw, th, premul_alpha, normal_map);
                    tmp = next;
                    tw = nw;
                    th = nh;
                }
                encode_dxt1_from_rgba_f32_into(&tmp, lw, lh, &mut out[low_start..low_end]);
                wrote_lowres = true;
            }
        }

        let mut cur = mip3_f32;
        let mut cw = w3;
        let mut ch = h3;
        for level in 3..offsets.len() {
            let (s, e) = offsets[level];
            encode_dxt5_f32_into(&cur, cw, ch, &mut out[s..e]);
            if !wrote_lowres {
                if let Some((low_level, lw, lh, low_start, low_end)) = low_info {
                    if level == low_level {
                        encode_dxt1_from_rgba_f32_into(&cur, lw, lh, &mut out[low_start..low_end]);
                        wrote_lowres = true;
                    }
                }
            }
            if level + 1 < offsets.len() {
                let (next, nw, nh) = downsample_step_rgba_f32(&cur, cw, ch, premul_alpha, normal_map);
                cur = next;
                cw = nw;
                ch = nh;
            }
        }
    } else {
        let (s0, e0) = offsets[0];
        encode_dxt5_u8_into(src, width, height, &mut out[s0..e0]);
        if let Some((low_level, lw, lh, low_start, low_end)) = low_info {
            if low_level == 0 {
                encode_dxt1_from_rgba_u8_into(src, lw, lh, &mut out[low_start..low_end]);
            }
        }
        if offsets.len() > 1 {
            let mut cur: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            let mut cw = width;
            let mut ch = height;
            for level in 1..offsets.len() {
                let (next, nw, nh) = downsample_step_rgba_f32(&cur, cw, ch, premul_alpha, normal_map);
                cur = next;
                cw = nw;
                ch = nh;
                let (s, e) = offsets[level];
                encode_dxt5_f32_into(&cur, cw, ch, &mut out[s..e]);
                if let Some((low_level, lw, lh, low_start, low_end)) = low_info {
                    if level == low_level {
                        encode_dxt1_from_rgba_f32_into(&cur, lw, lh, &mut out[low_start..low_end]);
                    }
                }
            }
        }
    }
}

/// Encode a power-of-two RGBA image `(height, width, 4)` into a VTF 7.2 BGRA8888 file buffer.
///
/// Uses strip-streaming (`STRIP_H = 16`) with exact `f32` premultiplied-alpha mipmap math
/// matching `source/procedural_textures.py::encode_vtf_bgra8888_mipmapped` bit-for-bit.
pub fn encode_vtf_bgra8888_mipmapped_into(
    src: &[u8],
    width: usize,
    height: usize,
    flags: u32,
    out: &mut [u8],
) {
    let (total_len, _low_info, offsets) = compute_vtf_layout(width, height, VTF_FMT_BGRA8888, 0);
    debug_assert_eq!(out.len(), total_len);
    let reflectivity = compute_reflectivity_u8(src, width, height, 4);
    write_vtf_72_header(
        out,
        width,
        height,
        flags,
        reflectivity,
        VTF_FMT_BGRA8888,
        offsets.len(),
        VTF_FMT_NONE,
        0,
        0,
    );

    if width >= 16 && height >= 16 {
        let (m0_start, m0_end) = offsets[0];
        let (m1_start, m1_end) = offsets[1];
        let (m2_start, m2_end) = offsets[2];
        debug_assert!(m2_end == m1_start && m1_end == m0_start);

        let w1 = width / 2;
        let w2 = width / 4;
        let w3 = width / 8;
        let h3 = height / 8;

        let m0_strip_bytes = STRIP_H * width * 4;
        let m1_strip_bytes = (STRIP_H / 2) * w1 * 4;
        let m2_strip_bytes = (STRIP_H / 4) * w2 * 4;
        let m3_strip_floats = (STRIP_H / 8) * w3 * 4;

        let mut mip3_f32 = vec![0.0f32; h3 * w3 * 4];

        let (_, tail_from_m2) = out.split_at_mut(m2_start);
        let (out_m2, rest_after_m2) = tail_from_m2.split_at_mut(m2_end - m2_start);
        let (out_m1, out_m0) = rest_after_m2.split_at_mut(m1_end - m1_start);
        debug_assert_eq!(out_m0.len(), m0_end - m0_start);

        src.par_chunks(m0_strip_bytes)
            .zip(out_m0.par_chunks_mut(m0_strip_bytes))
            .zip(out_m1.par_chunks_mut(m1_strip_bytes))
            .zip(out_m2.par_chunks_mut(m2_strip_bytes))
            .zip(mip3_f32.par_chunks_mut(m3_strip_floats))
            .for_each(|((((src_strip, dst_m0), dst_m1), dst_m2), dst_m3)| {
                rgba_u8_to_bgra_into(src_strip, dst_m0);

                let mut m1_buf = vec![0.0f32; (STRIP_H / 2) * w1 * 4];
                downsample_2x2_rgba_u8_to_f32(src_strip, width, &mut m1_buf, STRIP_H / 2, true, false);
                rgba_f32_to_bgra_into(&m1_buf, dst_m1);

                let mut m2_buf = vec![0.0f32; (STRIP_H / 4) * w2 * 4];
                downsample_2x2_rgba_f32(&m1_buf, w1, &mut m2_buf, STRIP_H / 4, true, false);
                rgba_f32_to_bgra_into(&m2_buf, dst_m2);

                downsample_2x2_rgba_f32(&m2_buf, w2, dst_m3, STRIP_H / 8, true, false);
            });

        let mut cur = mip3_f32;
        let mut cw = w3;
        let mut ch = h3;
        for level in 3..offsets.len() {
            let (s, e) = offsets[level];
            rgba_f32_to_bgra_into(&cur, &mut out[s..e]);
            if level + 1 < offsets.len() {
                let (next, nw, nh) = downsample_step_rgba_f32(&cur, cw, ch, true, false);
                cur = next;
                cw = nw;
                ch = nh;
            }
        }
    } else {
        let (s0, e0) = offsets[0];
        rgba_u8_to_bgra_into(src, &mut out[s0..e0]);
        if offsets.len() > 1 {
            let mut cur: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            let mut cw = width;
            let mut ch = height;
            for level in 1..offsets.len() {
                let (next, nw, nh) = downsample_step_rgba_f32(&cur, cw, ch, true, false);
                cur = next;
                cw = nw;
                ch = nh;
                let (s, e) = offsets[level];
                rgba_f32_to_bgra_into(&cur, &mut out[s..e]);
            }
        }
    }
}
