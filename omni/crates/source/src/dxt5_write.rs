//! Pure-Rust DXT1/DXT5 (BC1/BC3) block encoders and VTF 7.2 DXT1/DXT5 mipmapped writers
//! (zero `unsafe`, Paket 7.1a). Resampling and normal helpers live in `dxt5_resample`.

use crate::dxt::{FORMAT_DXT1, FORMAT_DXT5};
use crate::dxt5_resample::downsample_mip_f32;
pub use crate::dxt5_resample::{
    apply_metallic_lift_rgba8, nearest_pot_capped, prepare_normal_rgba8, resize_rgba8,
};

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const VTF_72_HEADER_SIZE: usize = 80;
const VTF_FMT_NONE: i32 = -1;

/// Source SDK 2013 `TEXTUREFLAGS_NORMAL`.
pub const VTF_FLAG_NORMAL: u32 = 0x0080;
/// Source SDK 2013 `TEXTUREFLAGS_SSBUMP` (do NOT combine with `VTF_FLAG_NORMAL`).
pub const VTF_FLAG_SSBUMP: u32 = 0x0800_0000;
/// `TRILINEAR | ANISOTROPIC`.
pub const VTF_DXT1_FLAGS: u32 = 0x0002 | 0x0010;
/// `TRILINEAR | ANISOTROPIC | EIGHTBITALPHA`.
pub const VTF_DXT5_FLAGS: u32 = 0x0002 | 0x0010 | 0x2000;

/// Encode tightly packed `RGB8` pixels into raw DXT1 (BC1) 8-byte blocks (4-color opaque mode).
pub fn encode_dxt1_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return Err(format!("DXT1 input mismatch for {width}x{height}"));
    }
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let mut out = Vec::with_capacity(bw * bh * 8);
    for by in 0..bh {
        for bx in 0..bw {
            let mut block = [[0u8; 3]; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    let off = (sy * w + sx) * 3;
                    block[py * 4 + px] = [rgb[off], rgb[off + 1], rgb[off + 2]];
                }
            }
            out.extend_from_slice(&encode_dxt1_color_block(&block));
        }
    }
    Ok(out)
}

/// Encode tightly packed `RGBA8` pixels into raw DXT5 (BC3) 16-byte blocks (8-level + 6-level alpha).
pub fn encode_dxt5_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(format!("DXT5 input mismatch for {width}x{height}"));
    }
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    let mut out = Vec::with_capacity(bw * bh * 16);
    for by in 0..bh {
        for bx in 0..bw {
            let mut colors = [[0u8; 3]; 16];
            let mut alphas = [0u8; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    let off = (sy * w + sx) * 4;
                    let i = py * 4 + px;
                    colors[i] = [rgba[off], rgba[off + 1], rgba[off + 2]];
                    alphas[i] = rgba[off + 3];
                }
            }
            out.extend_from_slice(&encode_dxt5_alpha_block(&alphas));
            out.extend_from_slice(&encode_dxt1_color_block(&colors));
        }
    }
    Ok(out)
}

/// Encode a power-of-two `RGB8` texture as VTF 7.2 DXT1 with full mip chain and explicit `flags`.
pub fn encode_vtf_72_dxt1_mipmapped_with_flags(
    width: u32,
    height: u32,
    rgb: &[u8],
    flags: u32,
    lowres_max: u32,
) -> Result<Vec<u8>, String> {
    validate_pot(width, height)?;
    if rgb.len() != width as usize * height as usize * 3 {
        return Err(format!("VTF DXT1 RGB length mismatch for {width}x{height}"));
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for px in rgb.chunks_exact(3) {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    encode_vtf_72_dxt_core(
        width,
        height,
        &rgba,
        FORMAT_DXT1,
        flags,
        false,
        lowres_max,
        false,
    )
}

/// Encode a power-of-two `RGB8` texture as VTF 7.2 DXT1 with default `TRILINEAR | ANISOTROPIC`.
pub fn encode_vtf_72_dxt1_mipmapped(
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<Vec<u8>, String> {
    encode_vtf_72_dxt1_mipmapped_with_flags(width, height, rgb, VTF_DXT1_FLAGS, 16)
}

/// Encode a power-of-two `RGBA8` texture as VTF 7.2 DXT5 with full mip chain and optional thumbnail.
pub fn encode_vtf_72_dxt5_mipmapped(
    width: u32,
    height: u32,
    rgba: &[u8],
    flags: u32,
    premul_alpha: bool,
    lowres_max: u32,
    normal_map: bool,
) -> Result<Vec<u8>, String> {
    validate_pot(width, height)?;
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "VTF DXT5 RGBA length mismatch for {width}x{height}"
        ));
    }
    encode_vtf_72_dxt_core(
        width,
        height,
        rgba,
        FORMAT_DXT5,
        flags,
        premul_alpha,
        lowres_max,
        normal_map,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_vtf_72_dxt_core(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: i32,
    flags: u32,
    premul_alpha: bool,
    lowres_max: u32,
    normal_map: bool,
) -> Result<Vec<u8>, String> {
    let reflectivity = mean_rgb_reflectivity(rgba);
    let (mut cur_w, mut cur_h) = (width, height);
    let mut cur_f: Vec<f32> = rgba.iter().map(|&b| f32::from(b)).collect();
    let mut mips: Vec<Vec<u8>> = Vec::new();
    let mut lowres = (VTF_FMT_NONE, 0u8, 0u8, Vec::<u8>::new());
    let mut first = true;

    loop {
        let mip_u8 = if first {
            rgba.to_vec()
        } else {
            cur_f
                .iter()
                .map(|&v| v.round().clamp(0.0, 255.0) as u8)
                .collect()
        };
        first = false;
        let encoded = if format == FORMAT_DXT5 {
            encode_dxt5_rgba(cur_w, cur_h, &mip_u8)?
        } else {
            let rgb: Vec<u8> = mip_u8
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            encode_dxt1_rgb(cur_w, cur_h, &rgb)?
        };
        if lowres_max > 0 && lowres.0 == VTF_FMT_NONE && cur_w <= lowres_max && cur_h <= lowres_max
        {
            let rgb: Vec<u8> = mip_u8
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            lowres = (
                FORMAT_DXT1,
                cur_w as u8,
                cur_h as u8,
                encode_dxt1_rgb(cur_w, cur_h, &rgb)?,
            );
        }
        mips.push(encoded);
        if cur_w == 1 && cur_h == 1 {
            break;
        }
        let (nw, nh, next_f) = downsample_mip_f32(&cur_f, cur_w, cur_h, premul_alpha, normal_map);
        cur_w = nw;
        cur_h = nh;
        cur_f = next_f;
    }

    let mip_bytes: usize = mips.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + lowres.3.len() + mip_bytes);
    let mut hdr = [0u8; VTF_72_HEADER_SIZE];
    hdr[0..4].copy_from_slice(VTF_MAGIC);
    hdr[4..8].copy_from_slice(&7u32.to_le_bytes());
    hdr[8..12].copy_from_slice(&2u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&(VTF_72_HEADER_SIZE as u32).to_le_bytes());
    hdr[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[20..24].copy_from_slice(&flags.to_le_bytes());
    hdr[24..26].copy_from_slice(&1u16.to_le_bytes());
    hdr[32..36].copy_from_slice(&reflectivity[0].to_le_bytes());
    hdr[36..40].copy_from_slice(&reflectivity[1].to_le_bytes());
    hdr[40..44].copy_from_slice(&reflectivity[2].to_le_bytes());
    hdr[48..52].copy_from_slice(&1.0f32.to_le_bytes());
    hdr[52..56].copy_from_slice(&format.to_le_bytes());
    hdr[56] = mips.len() as u8;
    hdr[57..61].copy_from_slice(&lowres.0.to_le_bytes());
    hdr[61] = lowres.1;
    hdr[62] = lowres.2;
    hdr[63..65].copy_from_slice(&1u16.to_le_bytes()); // depth = 1
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&lowres.3);
    for mip in mips.iter().rev() {
        out.extend_from_slice(mip);
    }
    Ok(out)
}

fn encode_dxt5_alpha_block(a: &[u8; 16]) -> [u8; 8] {
    let min_a = *a.iter().min().unwrap_or(&0);
    let max_a = *a.iter().max().unwrap_or(&0);
    if min_a == max_a {
        return [max_a, min_a, 0, 0, 0, 0, 0, 0];
    }
    let pal8 = alpha_palette_8(max_a, min_a);
    let (mut best_a0, mut best_a1) = (max_a, min_a);
    let (best_err, mut best_bits) = eval_alpha_palette(a, &pal8);

    let has_ext = a.iter().any(|&v| v == 0 || v == 255);
    let inner: Vec<u8> = a.iter().copied().filter(|&v| v > 0 && v < 255).collect();
    if has_ext && !inner.is_empty() {
        let a0_6 = *inner.iter().min().unwrap();
        let a1_6 = *inner.iter().max().unwrap();
        if a0_6 <= a1_6 {
            let (err6, bits6) = eval_alpha_palette(a, &alpha_palette_6(a0_6, a1_6));
            if err6 < best_err {
                best_a0 = a0_6;
                best_a1 = a1_6;
                best_bits = bits6;
            }
        }
    }
    let mut out = [0u8; 8];
    out[0] = best_a0;
    out[1] = best_a1;
    for i in 0..6 {
        out[2 + i] = ((best_bits >> (8 * i)) & 0xFF) as u8;
    }
    out
}

fn alpha_palette_8(a0: u8, a1: u8) -> [i32; 8] {
    let (x, y) = (i32::from(a0), i32::from(a1));
    [
        x,
        y,
        (6 * x + y) / 7,
        (5 * x + 2 * y) / 7,
        (4 * x + 3 * y) / 7,
        (3 * x + 4 * y) / 7,
        (2 * x + 5 * y) / 7,
        (x + 6 * y) / 7,
    ]
}

fn alpha_palette_6(a0: u8, a1: u8) -> [i32; 8] {
    let (x, y) = (i32::from(a0), i32::from(a1));
    [
        x,
        y,
        (4 * x + y) / 5,
        (3 * x + 2 * y) / 5,
        (2 * x + 3 * y) / 5,
        (x + 4 * y) / 5,
        0,
        255,
    ]
}

fn eval_alpha_palette(a: &[u8; 16], pal: &[i32; 8]) -> (i64, u64) {
    let (mut err, mut bits) = (0i64, 0u64);
    for (i, &v) in a.iter().enumerate() {
        let vi = i32::from(v);
        let (mut best_k, mut best_d) = (0usize, i64::MAX);
        for (k, &p) in pal.iter().enumerate() {
            let sq = i64::from(vi - p) * i64::from(vi - p);
            if sq < best_d {
                best_d = sq;
                best_k = k;
            }
        }
        err += best_d;
        bits |= (best_k as u64) << (3 * i);
    }
    (err, bits)
}

fn encode_dxt1_color_block(pixels: &[[u8; 3]; 16]) -> [u8; 8] {
    let (mut mn, mut mx) = ([255u8; 3], [0u8; 3]);
    let mut mid = [0.0f32; 3];
    for p in pixels {
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
            mid[c] += f32::from(p[c]);
        }
    }
    if pack_rgb565(mx) == pack_rgb565(mn) {
        let c = pack_rgb565(mx);
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&c.to_le_bytes());
        out[2..4].copy_from_slice(&c.to_le_bytes());
        return out;
    }
    for m in &mut mid {
        *m /= 16.0;
    }
    let (mut best_span, mut ep) = (-1.0f32, (mx, mn));
    for &(sx, sy, sz) in &[
        (1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ] {
        let (mut lo_d, mut hi_d, mut lo_p, mut hi_p) = (f32::MAX, f32::MIN, mn, mx);
        for &p in pixels {
            let d = (f32::from(p[0]) - mid[0]) * sx
                + (f32::from(p[1]) - mid[1]) * sy
                + (f32::from(p[2]) - mid[2]) * sz;
            if d < lo_d {
                lo_d = d;
                lo_p = p;
            }
            if d > hi_d {
                hi_d = d;
                hi_p = p;
            }
        }
        if hi_d - lo_d > best_span {
            best_span = hi_d - lo_d;
            ep = (hi_p, lo_p);
        }
    }
    let (mut c0, mut c1) = (pack_rgb565(ep.0), pack_rgb565(ep.1));
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    if c0 == c1 {
        return out;
    }
    let pal = dxt1_pal4(c0, c1);
    let mut bits = 0u32;
    for (i, p) in pixels.iter().enumerate() {
        let (mut best_k, mut best_d) = (0u32, i32::MAX);
        for (k, q) in pal.iter().enumerate() {
            let dr = i32::from(p[0]) - i32::from(q[0]);
            let dg = i32::from(p[1]) - i32::from(q[1]);
            let db = i32::from(p[2]) - i32::from(q[2]);
            let dist = dr * dr + dg * dg + db * db;
            if dist < best_d {
                best_d = dist;
                best_k = k as u32;
            }
        }
        bits |= best_k << (2 * i);
    }
    out[4..8].copy_from_slice(&bits.to_le_bytes());
    out
}

#[inline]
fn pack_rgb565(rgb: [u8; 3]) -> u16 {
    let r = (u16::from(rgb[0]) * 31 + 127) / 255;
    let g = (u16::from(rgb[1]) * 63 + 127) / 255;
    let b = (u16::from(rgb[2]) * 31 + 127) / 255;
    (r << 11) | (g << 5) | b
}

#[inline]
fn dxt1_pal4(c0: u16, c1: u16) -> [[u8; 3]; 4] {
    let unpack = |c: u16| -> [u8; 3] {
        let (r, g, b) = (
            ((c >> 11) & 0x1F) as u8,
            ((c >> 5) & 0x3F) as u8,
            (c & 0x1F) as u8,
        );
        [
            (r << 3) | (r >> 2),
            (g << 2) | (g >> 4),
            (b << 3) | (b >> 2),
        ]
    };
    let (p0, p1) = (unpack(c0), unpack(c1));
    [
        p0,
        p1,
        [
            ((2 * u16::from(p0[0]) + u16::from(p1[0]) + 1) / 3) as u8,
            ((2 * u16::from(p0[1]) + u16::from(p1[1]) + 1) / 3) as u8,
            ((2 * u16::from(p0[2]) + u16::from(p1[2]) + 1) / 3) as u8,
        ],
        [
            ((u16::from(p0[0]) + 2 * u16::from(p1[0]) + 1) / 3) as u8,
            ((u16::from(p0[1]) + 2 * u16::from(p1[1]) + 1) / 3) as u8,
            ((u16::from(p0[2]) + 2 * u16::from(p1[2]) + 1) / 3) as u8,
        ],
    ]
}

fn validate_pot(w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 || w > 4096 || h > 4096 || !w.is_power_of_two() || !h.is_power_of_two() {
        return Err(format!(
            "VTF DXT dimensions {w}x{h} must be power-of-two in 1..=4096"
        ));
    }
    Ok(())
}

fn mean_rgb_reflectivity(rgba: &[u8]) -> [f32; 3] {
    let scale = 1.0 / ((rgba.len() / 4).max(1) as f64 * 255.0);
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for px in rgba.chunks_exact(4) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
    }
    [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vtf::{decode_vtf_rgba8, parse_vtf_header};

    #[test]
    fn encodes_and_decodes_vtf72_dxt1_and_dxt5_with_flags() {
        assert_eq!(nearest_pot_capped(300, 1024), 256);
        assert_eq!(nearest_pot_capped(1500, 1024), 1024);
        let mut rgba = vec![0u8; 32 * 32 * 4];
        for y in 0..32u32 {
            for x in 0..32u32 {
                let off = (y as usize * 32 + x as usize) * 4;
                rgba[off] = (x * 8) as u8;
                rgba[off + 1] = 128;
                rgba[off + 2] = (y * 8) as u8;
                rgba[off + 3] = if x == 0 {
                    0
                } else if x == 31 {
                    255
                } else {
                    140
                };
            }
        }
        let vtf5 = encode_vtf_72_dxt5_mipmapped(
            32,
            32,
            &rgba,
            VTF_DXT5_FLAGS | VTF_FLAG_NORMAL,
            false,
            16,
            true,
        )
        .expect("vtf5");
        let hdr = parse_vtf_header(&vtf5).expect("hdr");
        assert_eq!(hdr.format, FORMAT_DXT5);
        assert_eq!(hdr.flags, VTF_DXT5_FLAGS | VTF_FLAG_NORMAL);
        assert_eq!(hdr.lowres_width, 16);
        let dec = decode_vtf_rgba8(&vtf5).expect("decode5");
        assert_eq!(
            (dec.width, dec.rgba8[3], dec.rgba8[31 * 4 + 3]),
            (32, 0, 255)
        );
        let vtf1 = encode_vtf_72_dxt1_mipmapped_with_flags(
            16,
            16,
            &vec![85u8; 16 * 16 * 3],
            VTF_DXT1_FLAGS | VTF_FLAG_SSBUMP,
            16,
        )
        .expect("vtf1");
        let hdr1 = parse_vtf_header(&vtf1).expect("hdr1");
        assert_eq!(
            (
                hdr1.format,
                hdr1.flags & VTF_FLAG_SSBUMP,
                hdr1.flags & VTF_FLAG_NORMAL
            ),
            (FORMAT_DXT1, VTF_FLAG_SSBUMP, 0)
        );
    }
}
