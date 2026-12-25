//! Pure-Rust VTF 7.2 HDR (`RGBA16161616F`), skybox `BGR888`, and mipmapped `BGRA8888` encoders,
//! plus IEEE-754 half-float conversion helpers (zero `unsafe`, Paket 6.3b).

use crate::dxt::FORMAT_BGR888;

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const VTF_VERSION_MAJOR: u32 = 7;
const VTF_VERSION_MINOR: u32 = 2;
/// Standard 16-byte-aligned Valve VTF 7.2 header (`depth = 1u16` at bytes 63..65, zero-padded to 79).
const VTF_72_HEADER_SIZE: usize = 80;
const MIN_VTF_DIM: u32 = 4;
const MAX_VTF_DIM: u32 = 2048;

/// Source SDK 2013 `IMAGE_FORMAT_RGBA16161616F`.
pub const FORMAT_RGBA16161616F: u32 = 24;
/// Source SDK 2013 `IMAGE_FORMAT_BGRA8888`.
pub const FORMAT_BGRA8888: u32 = 12;
/// `CLAMPS | CLAMPT | NOMIP` for 2D skybox face VTFs.
pub const VTF_SKYBOX_FLAGS: u32 = 0x0004 | 0x0008 | 0x0100;
/// `TRILINEAR | CLAMPS | CLAMPT | EIGHTBITALPHA` for detail/fade/cloud sprite sheets.
pub const VTF_DETAIL_FLAGS: u32 = 0x0002 | 0x0004 | 0x0008 | 0x2000;
/// `CLAMPS | CLAMPT | ENVMAP` for 7-face Source Engine sky/water cubemaps.
pub const VTF_CUBEMAP_FLAGS: u32 = 0x0004 | 0x0008 | 0x4000;

/// Convert IEEE-754 `f32` to binary16 (`u16`) with round-to-nearest-even (zero `unsafe`).
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u16) << 10;
        let half_mant = (mant >> 13) as u16;
        let round_bit = mant & 0x1000;
        let sticky = mant & 0x0FFF;
        let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0));
        return sign | ((half_exp | half_mant).wrapping_add(inc));
    }
    if unbiased >= -24 {
        let shift = (-14 - unbiased) as u32;
        let total_shift = 13 + shift;
        let full_mant = mant | 0x0080_0000;
        let half_mant = (full_mant >> total_shift) as u16;
        let round_bit = 1u32 << (total_shift - 1);
        let sticky = full_mant & (round_bit - 1);
        let inc = u16::from((full_mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0));
        return sign | half_mant.wrapping_add(inc);
    }
    sign
}

/// Convert IEEE-754 binary16 (`u16`) back to `f32` handling normal, subnormal, Inf, and NaN.
#[inline]
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let exp = (half >> 10) & 0x1F;
    let mant = half & 0x03FF;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = u32::from(mant);
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (u32::from(mant) << 13))
        };
    }
    let f32_exp = ((i32::from(exp) - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f32_exp | (u32::from(mant) << 13))
}

/// Encode a single-mip HDR `RGBA16161616F` VTF 7.2 texture (`80 + width * height * 8` bytes).
pub fn encode_vtf_72_rgba16f(
    width: u32,
    height: u32,
    rgba_f32: &[f32],
    flags: u32,
) -> Result<Vec<u8>, String> {
    let px_count = validate_pow2_dims(width, height)?;
    let expected = px_count
        .checked_mul(4)
        .ok_or_else(|| "RGBA16F buffer size overflow".to_owned())?;
    if rgba_f32.len() != expected {
        return Err(format!(
            "RGBA16F float buffer length mismatch for {width}x{height}: expected {expected}, got {}",
            rgba_f32.len()
        ));
    }

    let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + expected * 2);
    out.resize(VTF_72_HEADER_SIZE, 0);

    for px in rgba_f32.chunks_exact(4) {
        let r = sanitize_hdr_channel(px[0]);
        let g = sanitize_hdr_channel(px[1]);
        let b = sanitize_hdr_channel(px[2]);
        let a = if px[3].is_finite() {
            px[3].clamp(0.0, 1.0)
        } else {
            1.0
        };
        sr += f64::from(r.min(1.0));
        sg += f64::from(g.min(1.0));
        sb += f64::from(b.min(1.0));
        out.extend_from_slice(&f32_to_f16(r).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(g).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(b).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(a).to_le_bytes());
    }

    let inv = 1.0 / (px_count.max(1) as f64);
    let refl = [(sr * inv) as f32, (sg * inv) as f32, (sb * inv) as f32];
    write_vtf_72_header(
        &mut out[..VTF_72_HEADER_SIZE],
        width,
        height,
        flags,
        FORMAT_RGBA16161616F,
        1,
        refl,
    );
    Ok(out)
}

/// Encode a single-mip LDR `BGR888` skybox face VTF 7.2 with `VTF_SKYBOX_FLAGS`.
pub fn encode_vtf_72_bgr888_skybox(
    width: u32,
    height: u32,
    rgb8: &[u8],
) -> Result<Vec<u8>, String> {
    let px_count = validate_pow2_dims(width, height)?;
    let expected = px_count
        .checked_mul(3)
        .ok_or_else(|| "BGR888 buffer size overflow".to_owned())?;
    if rgb8.len() != expected {
        return Err(format!(
            "BGR888 byte length mismatch for {width}x{height}: expected {expected}, got {}",
            rgb8.len()
        ));
    }

    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + expected);
    out.resize(VTF_72_HEADER_SIZE, 0);
    for px in rgb8.chunks_exact(3) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
    }
    let scale = 1.0 / (px_count.max(1) as f64 * 255.0);
    let refl = [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ];
    write_vtf_72_header(
        &mut out[..VTF_72_HEADER_SIZE],
        width,
        height,
        VTF_SKYBOX_FLAGS,
        FORMAT_BGR888 as u32,
        1,
        refl,
    );
    Ok(out)
}

/// Encode a full `1x1..WxH` 2x2 box-filtered mipmapped `BGRA8888` VTF 7.2 texture.
pub fn encode_vtf_72_bgra8888_mipmapped(
    width: u32,
    height: u32,
    rgba8: &[u8],
    flags: u32,
) -> Result<Vec<u8>, String> {
    let px_count = validate_pow2_dims(width, height)?;
    let expected = px_count
        .checked_mul(4)
        .ok_or_else(|| "BGRA8888 buffer size overflow".to_owned())?;
    if rgba8.len() != expected {
        return Err(format!(
            "BGRA8888 byte length mismatch for {width}x{height}: expected {expected}, got {}",
            rgba8.len()
        ));
    }

    let mips = build_rgba8_mips(width, height, rgba8);
    let total_bytes: usize = mips.iter().map(Vec::len).sum();
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for px in rgba8.chunks_exact(4) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
    }
    let scale = 1.0 / (px_count.max(1) as f64 * 255.0);
    let refl = [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ];

    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + total_bytes);
    out.resize(VTF_72_HEADER_SIZE, 0);
    write_vtf_72_header(
        &mut out[..VTF_72_HEADER_SIZE],
        width,
        height,
        flags,
        FORMAT_BGRA8888,
        mips.len() as u8,
        refl,
    );
    for mip in mips.iter().rev() {
        for px in mip.chunks_exact(4) {
            out.push(px[2]);
            out.push(px[1]);
            out.push(px[0]);
            out.push(px[3]);
        }
    }
    Ok(out)
}

/// Encode a 7-face (`+X, -X, +Y, -Y, +Z, -Z, spheremap`) mipmapped `BGRA8888` VTF 7.2 cubemap
/// (`VTF_CUBEMAP_FLAGS`) so `$forcecheap 1` water always has clean sky reflections without
/// requiring an in-client `buildcubemaps` pass.
pub fn encode_vtf_72_cubemap_bgra8888(
    size: u32,
    faces_rgba8: &[Vec<u8>; 7],
) -> Result<Vec<u8>, String> {
    let px_count = validate_pow2_dims(size, size)?;
    let expected = px_count
        .checked_mul(4)
        .ok_or_else(|| "cubemap BGRA8888 buffer size overflow".to_owned())?;
    for (idx, face) in faces_rgba8.iter().enumerate() {
        if face.len() != expected {
            return Err(format!(
                "cubemap face {idx} byte length mismatch for {size}x{size}: expected {expected}, got {}",
                face.len()
            ));
        }
    }
    let face_mips: Vec<Vec<Vec<u8>>> = faces_rgba8
        .iter()
        .map(|f| build_rgba8_mips(size, size, f))
        .collect();
    let mip_count = face_mips[0].len();
    let total_bytes: usize = face_mips
        .iter()
        .flat_map(|ms| ms.iter())
        .map(Vec::len)
        .sum();
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for px in faces_rgba8[4].chunks_exact(4) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
    }
    let scale = 1.0 / (px_count.max(1) as f64 * 255.0);
    let refl = [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ];
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + total_bytes);
    out.resize(VTF_72_HEADER_SIZE, 0);
    write_vtf_72_header(
        &mut out[..VTF_72_HEADER_SIZE],
        size,
        size,
        VTF_CUBEMAP_FLAGS,
        FORMAT_BGRA8888,
        mip_count as u8,
        refl,
    );
    // VTF stores smallest mip first; within each mip all 7 cubemap faces in Source order.
    for mip_idx in (0..mip_count).rev() {
        for face in &face_mips {
            for px in face[mip_idx].chunks_exact(4) {
                out.push(px[2]);
                out.push(px[1]);
                out.push(px[0]);
                out.push(px[3]);
            }
        }
    }
    Ok(out)
}

/// Decode a `FORMAT_RGBA16161616F` surface to previewable sRGB RGBA8 via ACES filmic tonemapping.
pub(crate) fn decode_rgba16f_to_rgba8(
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let px_count = (width.max(1) as usize)
        .checked_mul(height.max(1) as usize)
        .ok_or_else(|| "RGBA16F decode pixel count overflow".to_owned())?;
    let expected = px_count
        .checked_mul(8)
        .ok_or_else(|| "RGBA16F decode byte size overflow".to_owned())?;
    if data.len() < expected {
        return Err(format!(
            "truncated RGBA16F surface: need {expected} bytes, got {}",
            data.len()
        ));
    }

    let mut lumas = Vec::with_capacity((px_count / 4).max(1));
    let mut max_luma = 0.0f32;
    let mut float_px = Vec::with_capacity(px_count * 4);
    for (i, raw) in data[..expected].chunks_exact(8).enumerate() {
        let r = sanitize_hdr_channel(f16_to_f32(u16::from_le_bytes([raw[0], raw[1]])));
        let g = sanitize_hdr_channel(f16_to_f32(u16::from_le_bytes([raw[2], raw[3]])));
        let b = sanitize_hdr_channel(f16_to_f32(u16::from_le_bytes([raw[4], raw[5]])));
        let a = f16_to_f32(u16::from_le_bytes([raw[6], raw[7]]));
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if luma > max_luma {
            max_luma = luma;
        }
        if i % 4 == 0 && luma > 1e-5 {
            lumas.push(luma);
        }
        float_px.extend_from_slice(&[
            r,
            g,
            b,
            if a.is_finite() {
                a.clamp(0.0, 1.0)
            } else {
                1.0
            },
        ]);
    }

    let exposure = if max_luma > 1.5 && !lumas.is_empty() {
        lumas.sort_by(f32::total_cmp);
        let med = lumas[lumas.len() / 2];
        (0.36 / med.max(1e-4)).clamp(0.02, 16.0)
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(px_count * 4);
    for px in float_px.chunks_exact(4) {
        let r = linear_to_srgb_u8(aces_tonemap(px[0] * exposure));
        let g = linear_to_srgb_u8(aces_tonemap(px[1] * exposure));
        let b = linear_to_srgb_u8(aces_tonemap(px[2] * exposure));
        let a = (px[3] * 255.0).round().clamp(0.0, 255.0) as u8;
        out.extend_from_slice(&[r, g, b, a]);
    }
    Ok(out)
}

#[inline]
pub(crate) fn aces_tonemap(x: f32) -> f32 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
pub(crate) fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        (1.055 * c.max(1e-7).powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    (linear_to_srgb_f32(v) * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn sanitize_hdr_channel(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 65_504.0)
    } else {
        0.0
    }
}

fn validate_pow2_dims(width: u32, height: u32) -> Result<usize, String> {
    let ok = |d: u32| (MIN_VTF_DIM..=MAX_VTF_DIM).contains(&d) && d.is_power_of_two();
    if !ok(width) || !ok(height) {
        return Err(format!(
            "VTF dimensions {width}x{height} must be powers of two in {MIN_VTF_DIM}..={MAX_VTF_DIM}"
        ));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "VTF pixel count overflow".to_owned())
}

fn write_vtf_72_header(
    hdr: &mut [u8],
    width: u32,
    height: u32,
    flags: u32,
    format: u32,
    mipmap_count: u8,
    reflectivity: [f32; 3],
) {
    hdr.fill(0);
    hdr[0..4].copy_from_slice(VTF_MAGIC);
    hdr[4..8].copy_from_slice(&VTF_VERSION_MAJOR.to_le_bytes());
    hdr[8..12].copy_from_slice(&VTF_VERSION_MINOR.to_le_bytes());
    hdr[12..16].copy_from_slice(&(VTF_72_HEADER_SIZE as u32).to_le_bytes());
    hdr[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[20..24].copy_from_slice(&flags.to_le_bytes());
    hdr[24..26].copy_from_slice(&1u16.to_le_bytes());
    hdr[26..28].copy_from_slice(&0u16.to_le_bytes());
    hdr[32..36].copy_from_slice(&reflectivity[0].to_le_bytes());
    hdr[36..40].copy_from_slice(&reflectivity[1].to_le_bytes());
    hdr[40..44].copy_from_slice(&reflectivity[2].to_le_bytes());
    hdr[48..52].copy_from_slice(&1.0f32.to_le_bytes());
    hdr[52..56].copy_from_slice(&format.to_le_bytes());
    hdr[56] = mipmap_count;
    hdr[57..61].copy_from_slice(&(-1i32).to_le_bytes());
    hdr[63..65].copy_from_slice(&1u16.to_le_bytes());
}

fn build_rgba8_mips(width: u32, height: u32, base: &[u8]) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity((width.max(height).trailing_zeros() + 1) as usize);
    mips.push(base.to_vec());
    let (mut cw, mut ch) = (width as usize, height as usize);
    while cw > 1 || ch > 1 {
        let (nw, nh) = ((cw / 2).max(1), (ch / 2).max(1));
        let prev = mips.last().expect("mip 0 exists");
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            let (y0, y1) = ((y * 2).min(ch - 1), (y * 2 + 1).min(ch - 1));
            for x in 0..nw {
                let (x0, x1) = ((x * 2).min(cw - 1), (x * 2 + 1).min(cw - 1));
                let i00 = (y0 * cw + x0) * 4;
                let i10 = (y0 * cw + x1) * 4;
                let i01 = (y1 * cw + x0) * 4;
                let i11 = (y1 * cw + x1) * 4;
                let dst = (y * nw + x) * 4;
                let a0 = u32::from(prev[i00 + 3]);
                let a1 = u32::from(prev[i10 + 3]);
                let a2 = u32::from(prev[i01 + 3]);
                let a3 = u32::from(prev[i11 + 3]);
                let a_sum = a0 + a1 + a2 + a3;
                for c in 0..3 {
                    let weighted = u32::from(prev[i00 + c]) * a0
                        + u32::from(prev[i10 + c]) * a1
                        + u32::from(prev[i01 + c]) * a2
                        + u32::from(prev[i11 + c]) * a3;
                    next[dst + c] = (weighted + a_sum / 2)
                        .checked_div(a_sum)
                        .unwrap_or_else(|| {
                            let sum = u32::from(prev[i00 + c])
                                + u32::from(prev[i10 + c])
                                + u32::from(prev[i01 + c])
                                + u32::from(prev[i11 + c]);
                            (sum + 2) / 4
                        }) as u8;
                }
                next[dst + 3] = ((a_sum + 2) / 4) as u8;
            }
        }
        mips.push(next);
        cw = nw;
        ch = nh;
    }
    mips
}
