//! Pure-Rust DXT1 / DXT3 / DXT5 and uncompressed VTF pixel decoders to RGBA8 (Paket 2.5 / 5.1b).

pub const FORMAT_RGBA8888: i32 = 0;
pub const FORMAT_ABGR8888: i32 = 1;
pub const FORMAT_RGB888: i32 = 2;
pub const FORMAT_BGR888: i32 = 3;
pub const FORMAT_RGB565: i32 = 4;
pub const FORMAT_I8: i32 = 5;
pub const FORMAT_IA88: i32 = 6;
pub const FORMAT_A8: i32 = 8;
pub const FORMAT_RGB888_BLUESCREEN: i32 = 9;
pub const FORMAT_BGR888_BLUESCREEN: i32 = 10;
pub const FORMAT_ARGB8888: i32 = 11;
pub const FORMAT_BGRA8888: i32 = 12;
pub const FORMAT_DXT1: i32 = 13;
pub const FORMAT_DXT3: i32 = 14;
pub const FORMAT_DXT5: i32 = 15;
pub const FORMAT_BGRX8888: i32 = 16;
pub const FORMAT_BGR565: i32 = 17;
pub const FORMAT_BGRX5551: i32 = 18;
pub const FORMAT_BGRA4444: i32 = 19;
pub const FORMAT_DXT1_ONEBITALPHA: i32 = 20;
pub const FORMAT_BGRA5551: i32 = 21;
pub const FORMAT_UV88: i32 = 22;
const FORMAT_RGBA16161616F: i32 = 24;

/// Compute the byte size of one 2D image surface of `(width, height)` in `format`.
pub fn surface_byte_size(width: u32, height: u32, format: i32) -> Option<usize> {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    match format {
        FORMAT_I8 | FORMAT_A8 => w.checked_mul(h),
        FORMAT_RGB565 | FORMAT_IA88 | FORMAT_BGR565 | FORMAT_BGRX5551 | FORMAT_BGRA4444
        | FORMAT_BGRA5551 | FORMAT_UV88 => w.checked_mul(h)?.checked_mul(2),
        FORMAT_RGBA8888 | FORMAT_ABGR8888 | FORMAT_ARGB8888 | FORMAT_BGRA8888 | FORMAT_BGRX8888 => {
            w.checked_mul(h)?.checked_mul(4)
        }
        FORMAT_RGB888 | FORMAT_BGR888 | FORMAT_RGB888_BLUESCREEN | FORMAT_BGR888_BLUESCREEN => {
            w.checked_mul(h)?.checked_mul(3)
        }
        FORMAT_DXT1 | FORMAT_DXT1_ONEBITALPHA => {
            let bw = w.div_ceil(4).max(1);
            let bh = h.div_ceil(4).max(1);
            bw.checked_mul(bh)?.checked_mul(8)
        }
        FORMAT_DXT3 | FORMAT_DXT5 => {
            let bw = w.div_ceil(4).max(1);
            let bh = h.div_ceil(4).max(1);
            bw.checked_mul(bh)?.checked_mul(16)
        }
        FORMAT_RGBA16161616F => w.checked_mul(h)?.checked_mul(8),
        _ => None,
    }
}

/// Decode one 2D VTF mip surface into tightly packed `width * height * 4` RGBA8 bytes.
pub fn decode_surface(
    data: &[u8],
    width: u32,
    height: u32,
    format: i32,
) -> Result<Vec<u8>, String> {
    let expected = surface_byte_size(width, height, format)
        .ok_or_else(|| format!("unsupported VTF image format {format}"))?;
    if data.len() < expected {
        return Err(format!(
            "truncated VTF surface: need {expected} bytes, got {}",
            data.len()
        ));
    }
    let slice = &data[..expected];
    let w = width as usize;
    let h = height as usize;

    match format {
        FORMAT_RGBA8888 => Ok(slice.to_vec()),
        FORMAT_ABGR8888 => Ok(swizzle_4(slice, [3, 2, 1, 0], false)),
        FORMAT_ARGB8888 => Ok(swizzle_4(slice, [1, 2, 3, 0], false)),
        FORMAT_BGRA8888 => Ok(swizzle_4(slice, [2, 1, 0, 3], false)),
        FORMAT_BGRX8888 => Ok(swizzle_4(slice, [2, 1, 0, 3], true)),
        FORMAT_RGB888 => Ok(expand_3(slice, [0, 1, 2], false)),
        FORMAT_BGR888 => Ok(expand_3(slice, [2, 1, 0], false)),
        FORMAT_RGB888_BLUESCREEN => Ok(expand_3(slice, [0, 1, 2], true)),
        FORMAT_BGR888_BLUESCREEN => Ok(expand_3(slice, [2, 1, 0], true)),
        FORMAT_I8 => Ok(expand_1(slice, false)),
        FORMAT_A8 => Ok(expand_1(slice, true)),
        FORMAT_IA88 => Ok(expand_2_with(slice, |px| [px[0], px[0], px[0], px[1]])),
        FORMAT_UV88 => Ok(expand_2_with(slice, |px| [px[0], px[1], 128, 255])),
        FORMAT_RGB565 => Ok(decode_packed_16(slice, |c| {
            let p = unpack_rgb565(c);
            [p[0], p[1], p[2], 255]
        })),
        FORMAT_BGR565 => Ok(decode_packed_16(slice, |c| {
            let p = unpack_rgb565(c);
            [p[2], p[1], p[0], 255]
        })),
        FORMAT_BGRX5551 => Ok(decode_packed_16(slice, |c| unpack_bgra5551(c, false))),
        FORMAT_BGRA5551 => Ok(decode_packed_16(slice, |c| unpack_bgra5551(c, true))),
        FORMAT_BGRA4444 => Ok(decode_packed_16(slice, unpack_bgra4444)),
        FORMAT_DXT1 => Ok(decode_dxt1(slice, w, h, false)),
        FORMAT_DXT1_ONEBITALPHA => Ok(decode_dxt1(slice, w, h, true)),
        FORMAT_DXT3 => Ok(decode_dxt3(slice, w, h)),
        FORMAT_DXT5 => Ok(decode_dxt5(slice, w, h)),
        FORMAT_RGBA16161616F => crate::vtf_hdr_write::decode_rgba16f_to_rgba8(slice, width, height),
        other => Err(format!("unsupported VTF image format {other}")),
    }
}

fn swizzle_4(src: &[u8], map: [usize; 4], opaque_alpha: bool) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        dst[0] = px[map[0]];
        dst[1] = px[map[1]];
        dst[2] = px[map[2]];
        dst[3] = if opaque_alpha { 255 } else { px[map[3]] };
    }
    out
}

fn expand_1(src: &[u8], copy_alpha: bool) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 4];
    for (dst, &v) in out.chunks_exact_mut(4).zip(src.iter()) {
        dst[0] = v;
        dst[1] = v;
        dst[2] = v;
        dst[3] = if copy_alpha { v } else { 255 };
    }
    out
}

fn expand_2_with(src: &[u8], f: impl Fn([u8; 2]) -> [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; (src.len() / 2) * 4];
    for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(2)) {
        dst.copy_from_slice(&f([px[0], px[1]]));
    }
    out
}

fn decode_packed_16(src: &[u8], f: impl Fn(u16) -> [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; (src.len() / 2) * 4];
    for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(2)) {
        dst.copy_from_slice(&f(u16::from_le_bytes([px[0], px[1]])));
    }
    out
}

fn expand_3(src: &[u8], map: [usize; 3], bluescreen: bool) -> Vec<u8> {
    let mut out = vec![0u8; (src.len() / 3) * 4];
    for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(3)) {
        let r = px[map[0]];
        let g = px[map[1]];
        let b = px[map[2]];
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = if bluescreen && r == 0 && g == 0 && b == 255 {
            0
        } else {
            255
        };
    }
    out
}

#[inline]
fn expand_5(v: u16) -> u8 {
    let b = (v & 0x1F) as u8;
    (b << 3) | (b >> 2)
}

#[inline]
fn expand_4(v: u16) -> u8 {
    let b = (v & 0x0F) as u8;
    (b << 4) | b
}

#[inline]
fn unpack_bgra5551(c: u16, has_alpha: bool) -> [u8; 4] {
    let a = if !has_alpha || (c & 0x8000) != 0 {
        255
    } else {
        0
    };
    [expand_5(c >> 10), expand_5(c >> 5), expand_5(c), a]
}

#[inline]
fn unpack_bgra4444(c: u16) -> [u8; 4] {
    [
        expand_4(c >> 8),
        expand_4(c >> 4),
        expand_4(c),
        expand_4(c >> 12),
    ]
}

#[inline]
fn unpack_rgb565(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1F) as u8;
    let g = ((c >> 5) & 0x3F) as u8;
    let b = (c & 0x1F) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

#[inline]
fn dxt_color_palette(c0: u16, c1: u16, four_color_always: bool) -> [[u8; 4]; 4] {
    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    if four_color_always || c0 > c1 {
        let p2 = [
            ((2 * p0[0] as u16 + p1[0] as u16 + 1) / 3) as u8,
            ((2 * p0[1] as u16 + p1[1] as u16 + 1) / 3) as u8,
            ((2 * p0[2] as u16 + p1[2] as u16 + 1) / 3) as u8,
        ];
        let p3 = [
            ((p0[0] as u16 + 2 * p1[0] as u16 + 1) / 3) as u8,
            ((p0[1] as u16 + 2 * p1[1] as u16 + 1) / 3) as u8,
            ((p0[2] as u16 + 2 * p1[2] as u16 + 1) / 3) as u8,
        ];
        [
            [p0[0], p0[1], p0[2], 255],
            [p1[0], p1[1], p1[2], 255],
            [p2[0], p2[1], p2[2], 255],
            [p3[0], p3[1], p3[2], 255],
        ]
    } else {
        let p2 = [
            ((p0[0] as u16 + p1[0] as u16) / 2) as u8,
            ((p0[1] as u16 + p1[1] as u16) / 2) as u8,
            ((p0[2] as u16 + p1[2] as u16) / 2) as u8,
        ];
        [
            [p0[0], p0[1], p0[2], 255],
            [p1[0], p1[1], p1[2], 255],
            [p2[0], p2[1], p2[2], 255],
            [0, 0, 0, 0],
        ]
    }
}

fn decode_dxt1(src: &[u8], width: usize, height: usize, one_bit_alpha: bool) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);

    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 8;
            let c0 = u16::from_le_bytes([src[off], src[off + 1]]);
            let c1 = u16::from_le_bytes([src[off + 2], src[off + 3]]);
            let bits = u32::from_le_bytes([src[off + 4], src[off + 5], src[off + 6], src[off + 7]]);
            let pal = dxt_color_palette(c0, c1, !one_bit_alpha && c0 > c1);

            for py in 0..4 {
                let y = by * 4 + py;
                if y >= height {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= width {
                        continue;
                    }
                    let idx = ((bits >> (2 * (py * 4 + px))) & 0x3) as usize;
                    let mut col = pal[idx];
                    if !one_bit_alpha {
                        col[3] = 255;
                    }
                    let dst = (y * width + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&col);
                }
            }
        }
    }
    out
}

fn decode_dxt3(src: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);

    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 16;
            let alpha_bits = u64::from_le_bytes([
                src[off],
                src[off + 1],
                src[off + 2],
                src[off + 3],
                src[off + 4],
                src[off + 5],
                src[off + 6],
                src[off + 7],
            ]);
            let c0 = u16::from_le_bytes([src[off + 8], src[off + 9]]);
            let c1 = u16::from_le_bytes([src[off + 10], src[off + 11]]);
            let bits =
                u32::from_le_bytes([src[off + 12], src[off + 13], src[off + 14], src[off + 15]]);
            let pal = dxt_color_palette(c0, c1, true);

            for py in 0..4 {
                let y = by * 4 + py;
                if y >= height {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= width {
                        continue;
                    }
                    let pix = py * 4 + px;
                    let c_idx = ((bits >> (2 * pix)) & 0x3) as usize;
                    let a4 = ((alpha_bits >> (4 * pix)) & 0xF) as u8;
                    let mut col = pal[c_idx];
                    col[3] = (a4 << 4) | a4;
                    let dst = (y * width + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&col);
                }
            }
        }
    }
    out
}

fn decode_dxt5(src: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    let bw = width.div_ceil(4).max(1);
    let bh = height.div_ceil(4).max(1);

    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 16;
            let a0 = src[off];
            let a1 = src[off + 1];
            let mut alphas = [0u8; 8];
            alphas[0] = a0;
            alphas[1] = a1;
            if a0 > a1 {
                for i in 1..=6 {
                    alphas[i + 1] =
                        (((7 - i) as u16 * a0 as u16 + i as u16 * a1 as u16 + 3) / 7) as u8;
                }
            } else {
                for i in 1..=4 {
                    alphas[i + 1] =
                        (((5 - i) as u16 * a0 as u16 + i as u16 * a1 as u16 + 2) / 5) as u8;
                }
                alphas[6] = 0;
                alphas[7] = 255;
            }
            let a_bits: u64 = (src[off + 2] as u64)
                | ((src[off + 3] as u64) << 8)
                | ((src[off + 4] as u64) << 16)
                | ((src[off + 5] as u64) << 24)
                | ((src[off + 6] as u64) << 32)
                | ((src[off + 7] as u64) << 40);

            let c0 = u16::from_le_bytes([src[off + 8], src[off + 9]]);
            let c1 = u16::from_le_bytes([src[off + 10], src[off + 11]]);
            let bits =
                u32::from_le_bytes([src[off + 12], src[off + 13], src[off + 14], src[off + 15]]);
            let pal = dxt_color_palette(c0, c1, true);

            for py in 0..4 {
                let y = by * 4 + py;
                if y >= height {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= width {
                        continue;
                    }
                    let pix = py * 4 + px;
                    let c_idx = ((bits >> (2 * pix)) & 0x3) as usize;
                    let a_idx = ((a_bits >> (3 * pix)) & 0x7) as usize;
                    let mut col = pal[c_idx];
                    col[3] = alphas[a_idx];
                    let dst = (y * width + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&col);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_solid_dxt1_and_dxt5_blocks() {
        // RGB565 pure red = 0xF800, pure green = 0x07E0.
        let mut dxt1 = [0u8; 8];
        dxt1[0..2].copy_from_slice(&0xF800u16.to_le_bytes());
        dxt1[2..4].copy_from_slice(&0x07E0u16.to_le_bytes());
        dxt1[4..8].copy_from_slice(&0u32.to_le_bytes()); // all index 0 -> red
        let rgba = decode_surface(&dxt1, 4, 4, FORMAT_DXT1).expect("dxt1");
        assert_eq!(rgba.len(), 64);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);

        let mut dxt5 = [0u8; 16];
        dxt5[0] = 200; // a0
        dxt5[1] = 100; // a1
        // alpha indices all 0 -> 200
        dxt5[8..10].copy_from_slice(&0x07E0u16.to_le_bytes());
        dxt5[10..12].copy_from_slice(&0x001Fu16.to_le_bytes());
        let rgba5 = decode_surface(&dxt5, 4, 4, FORMAT_DXT5).expect("dxt5");
        assert_eq!(rgba5.len(), 64);
        assert_eq!(&rgba5[0..4], &[0, 255, 0, 200]);
    }

    #[test]
    fn decodes_luminance_alpha_packed16_bluescreen_and_uv88() {
        assert_eq!(
            decode_surface(&[42, 200], 2, 1, FORMAT_I8).unwrap(),
            vec![42, 42, 42, 255, 200, 200, 200, 255]
        );
        assert_eq!(
            decode_surface(&[17, 255], 2, 1, FORMAT_A8).unwrap(),
            vec![17, 17, 17, 17, 255, 255, 255, 255]
        );
        assert_eq!(
            decode_surface(&[80, 190], 1, 1, FORMAT_IA88).unwrap(),
            vec![80, 80, 80, 190]
        );
        assert_eq!(
            decode_surface(&[12, 240], 1, 1, FORMAT_UV88).unwrap(),
            vec![12, 240, 128, 255]
        );

        let rgb565 = 0xF800u16.to_le_bytes(); // pure red
        assert_eq!(
            decode_surface(&rgb565, 1, 1, FORMAT_RGB565).unwrap(),
            vec![255, 0, 0, 255]
        );
        assert_eq!(
            decode_surface(&rgb565, 1, 1, FORMAT_BGR565).unwrap(),
            vec![0, 0, 255, 255]
        );

        let bgrx = 0x7C00u16.to_le_bytes(); // a=0 ignored, r=31
        assert_eq!(
            decode_surface(&bgrx, 1, 1, FORMAT_BGRX5551).unwrap(),
            vec![255, 0, 0, 255]
        );
        assert_eq!(
            decode_surface(&bgrx, 1, 1, FORMAT_BGRA5551).unwrap(),
            vec![255, 0, 0, 0]
        );
        let bgra_opaque = 0x801Fu16.to_le_bytes(); // a=1, b=31
        assert_eq!(
            decode_surface(&bgra_opaque, 1, 1, FORMAT_BGRA5551).unwrap(),
            vec![0, 0, 255, 255]
        );

        let bgra4444 = 0xAF05u16.to_le_bytes(); // a=A, r=F, g=0, b=5
        assert_eq!(
            decode_surface(&bgra4444, 1, 1, FORMAT_BGRA4444).unwrap(),
            vec![0xFF, 0x00, 0x55, 0xAA]
        );

        assert_eq!(
            decode_surface(&[0, 0, 255, 10, 20, 30], 2, 1, FORMAT_RGB888_BLUESCREEN).unwrap(),
            vec![0, 0, 255, 0, 10, 20, 30, 255]
        );
        assert_eq!(
            decode_surface(&[255, 0, 0, 30, 20, 10], 2, 1, FORMAT_BGR888_BLUESCREEN).unwrap(),
            vec![0, 0, 255, 0, 10, 20, 30, 255]
        );
    }
}
