//! Pure-Rust equirectangular panorama decoders: Radiance `.hdr` (RGBE + RLE), PNG, TGA, and PPM.

use std::fs;
use std::path::Path;

use crate::png_decode::{PNG_SIGNATURE, decode_png_rgb8};

const MAX_PANO_DIM: u32 = 8192;
const MAX_PANO_PIXELS: usize = 4096 * 8192;

/// Linear floating-point RGB equirectangular panorama (`width * height * 3`, row-major top-down).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPanorama {
    pub width: u32,
    pub height: u32,
    pub linear_rgb: Vec<f32>,
    pub is_hdr: bool,
}

/// Convert packed sRGB `RGB8` pixels into a linear [`DecodedPanorama`] (`is_hdr = false`).
pub fn panorama_from_srgb_rgb8(
    width: u32,
    height: u32,
    rgb8: &[u8],
) -> Result<DecodedPanorama, String> {
    let px_count = validate_pano_dims(width, height)?;
    let expected = px_count
        .checked_mul(3)
        .ok_or_else(|| "panorama RGB8 buffer overflow".to_owned())?;
    if rgb8.len() != expected {
        return Err(format!(
            "panorama RGB8 length mismatch for {width}x{height}: expected {expected}, got {}",
            rgb8.len()
        ));
    }
    let mut linear_rgb = Vec::with_capacity(expected);
    for &b in rgb8 {
        linear_rgb.push(srgb_u8_to_linear(b));
    }
    Ok(DecodedPanorama {
        width,
        height,
        linear_rgb,
        is_hdr: false,
    })
}

/// Decode panorama bytes from Radiance `.hdr`, PNG, TGA (24/32-bit raw/RLE), or binary PPM (`P6`).
pub fn load_panorama_bytes(bytes: &[u8], ext_hint: &str) -> Result<DecodedPanorama, String> {
    let ext = ext_hint.trim().trim_start_matches('.').to_ascii_lowercase();
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") || ext == "hdr" {
        return decode_radiance_hdr(bytes);
    }
    if bytes.starts_with(PNG_SIGNATURE) || ext == "png" {
        let (w, h, rgb) = decode_png_rgb8(bytes)?;
        return panorama_from_srgb_rgb8(w, h, &rgb);
    }
    if ext == "ppm" || (bytes.len() >= 3 && &bytes[0..2] == b"P6" && bytes[2].is_ascii_whitespace())
    {
        return decode_ppm_p6(bytes);
    }
    if ext == "tga" {
        return decode_tga(bytes);
    }
    Err(format!(
        "unsupported panorama format (extension hint `{ext_hint}`); expected .hdr, .png, .tga, or .ppm"
    ))
}

/// Read and decode an equirectangular panorama file from disk.
pub fn load_panorama_file(path: &Path) -> Result<DecodedPanorama, String> {
    let bytes =
        fs::read(path).map_err(|err| format!("failed to read `{}`: {err}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    load_panorama_bytes(&bytes, ext)
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn validate_pano_dims(width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 || width > MAX_PANO_DIM || height > MAX_PANO_DIM {
        return Err(format!(
            "panorama dimensions {width}x{height} out of range 1..={MAX_PANO_DIM}"
        ));
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "panorama pixel count overflow".to_owned())?;
    if count > MAX_PANO_PIXELS {
        return Err(format!(
            "panorama pixel count {count} exceeds {MAX_PANO_PIXELS}"
        ));
    }
    Ok(count)
}

fn decode_radiance_hdr(bytes: &[u8]) -> Result<DecodedPanorama, String> {
    if !bytes.starts_with(b"#?RADIANCE") && !bytes.starts_with(b"#?RGBE") {
        return Err("invalid Radiance HDR magic".to_owned());
    }
    let mut pos = 0usize;
    loop {
        let rel_nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| "truncated Radiance HDR header".to_owned())?;
        let line_end = pos + rel_nl;
        let line = &bytes[pos..line_end];
        pos = line_end + 1;
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            break;
        }
    }

    let rel_nl = bytes[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| "missing Radiance HDR resolution line".to_owned())?;
    let res_str = std::str::from_utf8(&bytes[pos..pos + rel_nl])
        .map_err(|_| "invalid UTF-8 in Radiance HDR resolution line".to_owned())?
        .trim();
    pos += rel_nl + 1;
    let (width, height) = parse_hdr_resolution(res_str)?;
    let px_count = validate_pano_dims(width, height)?;
    let (w, h) = (width as usize, height as usize);

    let mut rgbe = vec![0u8; px_count * 4];
    for y in 0..h {
        let row_base = y * w * 4;
        if pos + 4 > bytes.len() {
            return Err(format!("truncated Radiance HDR scanline {y}"));
        }
        let (b0, b1, b2, b3) = (bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
        let rle_width = (usize::from(b2) << 8) | usize::from(b3);
        if b0 == 2 && b1 == 2 && rle_width == w && (8..=0x7FFF).contains(&w) {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < w {
                    let code = *bytes
                        .get(pos)
                        .ok_or_else(|| format!("truncated HDR RLE on row {y}"))?;
                    pos += 1;
                    if code > 128 {
                        let run = usize::from(code - 128);
                        if x + run > w {
                            return Err(format!("HDR RLE run overflow on row {y}"));
                        }
                        let val = *bytes
                            .get(pos)
                            .ok_or_else(|| format!("truncated HDR RLE value on row {y}"))?;
                        pos += 1;
                        for dx in 0..run {
                            rgbe[row_base + (x + dx) * 4 + ch] = val;
                        }
                        x += run;
                    } else {
                        let run = usize::from(code);
                        if run == 0 || x + run > w || pos + run > bytes.len() {
                            return Err(format!("invalid HDR RLE literal run on row {y}"));
                        }
                        for dx in 0..run {
                            rgbe[row_base + (x + dx) * 4 + ch] = bytes[pos + dx];
                        }
                        pos += run;
                        x += run;
                    }
                }
            }
        } else {
            let row_bytes = w * 4;
            if pos + row_bytes > bytes.len() {
                return Err(format!("truncated uncompressed HDR scanline {y}"));
            }
            rgbe[row_base..row_base + row_bytes].copy_from_slice(&bytes[pos..pos + row_bytes]);
            pos += row_bytes;
        }
    }

    let mut linear_rgb = Vec::with_capacity(px_count * 3);
    for px in rgbe.chunks_exact(4) {
        if px[3] == 0 {
            linear_rgb.extend_from_slice(&[0.0, 0.0, 0.0]);
        } else {
            let scale = 2.0f32.powi(i32::from(px[3]) - 136);
            let r = ((f32::from(px[0]) + 0.5) * scale).max(0.0);
            let g = ((f32::from(px[1]) + 0.5) * scale).max(0.0);
            let b = ((f32::from(px[2]) + 0.5) * scale).max(0.0);
            linear_rgb.extend_from_slice(&[
                if r.is_finite() { r } else { 0.0 },
                if g.is_finite() { g } else { 0.0 },
                if b.is_finite() { b } else { 0.0 },
            ]);
        }
    }
    Ok(DecodedPanorama {
        width,
        height,
        linear_rgb,
        is_hdr: true,
    })
}

fn parse_hdr_resolution(line: &str) -> Result<(u32, u32), String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        return Err(format!("unsupported HDR orientation/resolution `{line}`"));
    }
    let height = parts[1]
        .parse::<u32>()
        .map_err(|_| format!("invalid HDR height in `{line}`"))?;
    let width = parts[3]
        .parse::<u32>()
        .map_err(|_| format!("invalid HDR width in `{line}`"))?;
    Ok((width, height))
}

fn decode_tga(bytes: &[u8]) -> Result<DecodedPanorama, String> {
    if bytes.len() < 18 {
        return Err("truncated TGA header".to_owned());
    }
    let id_len = usize::from(bytes[0]);
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    let width = u32::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let height = u32::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let bpp = usize::from(bytes[16]);
    let descriptor = bytes[17];

    if color_map_type != 0 {
        return Err("paletted TGA panoramas are not supported".to_owned());
    }
    if !matches!(image_type, 2 | 10) || !matches!(bpp, 24 | 32) {
        return Err(format!(
            "unsupported TGA type {image_type} / {bpp}bpp (expected 24/32-bit uncompressed or RLE)"
        ));
    }
    let px_count = validate_pano_dims(width, height)?;
    let bytes_per_px = bpp / 8;
    let mut pos = 18usize + id_len;
    if pos > bytes.len() {
        return Err("truncated TGA image ID".to_owned());
    }

    let mut raw_bgr = Vec::with_capacity(px_count * 3);
    if image_type == 2 {
        let need = px_count
            .checked_mul(bytes_per_px)
            .ok_or_else(|| "TGA size overflow".to_owned())?;
        if pos + need > bytes.len() {
            return Err("truncated uncompressed TGA pixel data".to_owned());
        }
        for px in bytes[pos..pos + need].chunks_exact(bytes_per_px) {
            raw_bgr.extend_from_slice(&[px[2], px[1], px[0]]);
        }
    } else {
        let mut decoded_px = 0usize;
        while decoded_px < px_count {
            let hdr = *bytes
                .get(pos)
                .ok_or_else(|| "truncated TGA RLE packet".to_owned())?;
            pos += 1;
            let count = usize::from(hdr & 0x7F) + 1;
            if decoded_px + count > px_count {
                return Err("TGA RLE packet exceeds image bounds".to_owned());
            }
            if (hdr & 0x80) != 0 {
                if pos + bytes_per_px > bytes.len() {
                    return Err("truncated TGA RLE color".to_owned());
                }
                let (b, g, r) = (bytes[pos], bytes[pos + 1], bytes[pos + 2]);
                pos += bytes_per_px;
                for _ in 0..count {
                    raw_bgr.extend_from_slice(&[r, g, b]);
                }
            } else {
                let need = count * bytes_per_px;
                if pos + need > bytes.len() {
                    return Err("truncated TGA RLE literal run".to_owned());
                }
                for px in bytes[pos..pos + need].chunks_exact(bytes_per_px) {
                    raw_bgr.extend_from_slice(&[px[2], px[1], px[0]]);
                }
                pos += need;
            }
            decoded_px += count;
        }
    }

    let top_origin = (descriptor & 0x20) != 0;
    if !top_origin {
        let (w, h) = (width as usize, height as usize);
        let row_bytes = w * 3;
        let mut flipped = vec![0u8; px_count * 3];
        for y in 0..h {
            let src = (h - 1 - y) * row_bytes;
            let dst = y * row_bytes;
            flipped[dst..dst + row_bytes].copy_from_slice(&raw_bgr[src..src + row_bytes]);
        }
        return panorama_from_srgb_rgb8(width, height, &flipped);
    }
    panorama_from_srgb_rgb8(width, height, &raw_bgr)
}

fn decode_ppm_p6(bytes: &[u8]) -> Result<DecodedPanorama, String> {
    let mut pos = 0usize;
    let mut tokens = Vec::with_capacity(4);
    while tokens.len() < 4 {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'#' {
            pos += 1;
        }
        if start == pos {
            return Err("truncated PPM header".to_owned());
        }
        let tok = std::str::from_utf8(&bytes[start..pos])
            .map_err(|_| "invalid UTF-8 in PPM header".to_owned())?;
        tokens.push(tok);
    }
    if tokens[0] != "P6" {
        return Err(format!(
            "unsupported PPM magic `{}` (expected P6)",
            tokens[0]
        ));
    }
    let width = tokens[1]
        .parse::<u32>()
        .map_err(|_| "invalid PPM width".to_owned())?;
    let height = tokens[2]
        .parse::<u32>()
        .map_err(|_| "invalid PPM height".to_owned())?;
    let maxval = tokens[3]
        .parse::<u32>()
        .map_err(|_| "invalid PPM maxval".to_owned())?;
    if maxval != 255 {
        return Err(format!("unsupported PPM maxval {maxval} (expected 255)"));
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let px_count = validate_pano_dims(width, height)?;
    let need = px_count
        .checked_mul(3)
        .ok_or_else(|| "PPM pixel buffer overflow".to_owned())?;
    if pos + need > bytes.len() {
        return Err("truncated PPM P6 pixel payload".to_owned());
    }
    panorama_from_srgb_rgb8(width, height, &bytes[pos..pos + need])
}
