//! Pure-Rust exact sRGB `RGBA8` decoder (PNG 8/16-bit, TGA 24/32 raw+RLE, PPM P6) and
//! deterministic stored-zlib PNG encoder (reused by `pbr_brush_ssbump`, `glb_io`, and `glb_compile`).

use crate::png_decode::{PNG_SIGNATURE, inflate_deflate};
use crate::zip_io::crc32_ieee;

const MAX_IMG_DIM: u32 = 4096;
const MAX_IMG_RAW: usize = 64 * 1024 * 1024;

/// Decoded tightly packed row-major `RGBA8` image (`width * height * 4` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedRgba8 {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Decode exact `RGBA8` pixels (preserving alpha!) from PNG, TGA (24/32 raw/RLE), or PPM `P6`.
pub(crate) fn decode_image_rgba8(bytes: &[u8], hint: &str) -> Result<DecodedRgba8, String> {
    let low = hint.trim().trim_start_matches('.').to_ascii_lowercase();
    if bytes.starts_with(PNG_SIGNATURE) || low == "png" || low.contains("png") {
        return decode_png_rgba8(bytes);
    }
    if low == "ppm" || (bytes.len() >= 3 && &bytes[0..2] == b"P6" && bytes[2].is_ascii_whitespace())
    {
        return decode_ppm_p6_rgba8(bytes);
    }
    if low == "tga"
        || bytes.len() >= 18 && matches!(bytes[2], 2 | 10) && matches!(bytes[16], 24 | 32)
    {
        return decode_tga_rgba8(bytes);
    }
    Err(format!(
        "unsupported image format (hint `{hint}`); expected PNG, TGA 24/32, or PPM P6"
    ))
}

/// Encode tightly packed `RGBA8` pixels as a valid lossless non-interlaced PNG (stored zlib blocks).
pub(crate) fn encode_png_rgba8(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "PNG encode size overflow".to_owned())?;
    if width == 0 || height == 0 || rgba8.len() != expected {
        return Err(format!(
            "PNG encode dimensions/buffer mismatch for {width}x{height}: got {} bytes",
            rgba8.len()
        ));
    }
    let row_bytes = width as usize * 4;
    let mut raw = Vec::with_capacity(height as usize * (row_bytes + 1));
    for y in 0..height as usize {
        raw.push(0); // filter type None
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba8[start..start + row_bytes]);
    }
    let z = zlib_store(&raw);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    let mut out = Vec::with_capacity(8 + 25 + z.len() + 24);
    out.extend_from_slice(PNG_SIGNATURE);
    push_png_chunk(&mut out, *b"IHDR", &ihdr);
    push_png_chunk(&mut out, *b"IDAT", &z);
    push_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn push_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(body);
    let mut crc_buf = Vec::with_capacity(4 + body.len());
    crc_buf.extend_from_slice(&kind);
    crc_buf.extend_from_slice(body);
    out.extend_from_slice(&crc32_ieee(&crc_buf).to_be_bytes());
}

fn zlib_store(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + raw.len() + (raw.len() / 65_535 + 1) * 5);
    out.extend_from_slice(&[0x78, 0x01]); // CMF=8/32K, FLG valid mod 31
    let mut pos = 0usize;
    loop {
        let take = (raw.len() - pos).min(65_535);
        let bfinal = u8::from(pos + take >= raw.len());
        out.push(bfinal); // BTYPE = 00 (stored)
        let len = take as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if bfinal != 0 {
            break;
        }
    }
    let adler = adler32(raw);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn decode_png_rgba8(data: &[u8]) -> Result<DecodedRgba8, String> {
    if data.len() < 8 || &data[0..8] != PNG_SIGNATURE {
        return Err("invalid PNG signature".to_owned());
    }
    let (mut pos, mut idat, mut ihdr, mut saw_iend) = (8usize, Vec::new(), None, false);
    while pos + 12 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let body_start = pos + 8;
        let body_end = body_start.checked_add(len).ok_or("PNG chunk overflow")?;
        if body_end + 4 > data.len() {
            return Err("truncated PNG chunk".to_owned());
        }
        let body = &data[body_start..body_end];
        pos = body_end + 4;
        match &kind {
            b"IHDR" if len == 13 => {
                let w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                let h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let bd = body[8];
                let ct = body[9];
                let ch = match ct {
                    0 => 1usize,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    _ => return Err(format!("unsupported PNG color type {ct}")),
                };
                if w == 0 || h == 0 || w > MAX_IMG_DIM || h > MAX_IMG_DIM {
                    return Err(format!("PNG {w}x{h} out of range 1..={MAX_IMG_DIM}"));
                }
                if (bd != 8 && bd != 16) || body[10] != 0 || body[11] != 0 || body[12] != 0 {
                    return Err("unsupported PNG depth, filter, or interlacing".to_owned());
                }
                ihdr = Some((w, h, bd, ct, ch));
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    let (w, h, bd, ct, ch) = ihdr.ok_or("missing PNG IHDR")?;
    if !saw_iend || idat.len() < 6 {
        return Err("incomplete PNG stream".to_owned());
    }
    let bpp = ch * usize::from(bd / 8);
    let row_bytes = w as usize * bpp;
    let raw_len = (h as usize)
        .checked_mul(row_bytes + 1)
        .filter(|&n| n <= MAX_IMG_RAW)
        .ok_or("PNG raw image size exceeds limit")?;
    let expected_adler = u32::from_be_bytes([
        idat[idat.len() - 4],
        idat[idat.len() - 3],
        idat[idat.len() - 2],
        idat[idat.len() - 1],
    ]);
    let raw = inflate_deflate(&idat[2..idat.len() - 4], raw_len)?;
    if raw.len() != raw_len || adler32(&raw) != expected_adler {
        return Err("PNG IDAT length or Adler-32 mismatch".to_owned());
    }
    let pixels = unfilter_png(&raw, h as usize, row_bytes, bpp)?;
    let mut rgba8 = Vec::with_capacity(w as usize * h as usize * 4);
    let stride = bpp;
    let hi = |px: &[u8], c: usize| if bd == 8 { px[c] } else { px[c * 2] };
    for px in pixels.chunks_exact(stride) {
        let out_px = match ct {
            0 => [hi(px, 0), hi(px, 0), hi(px, 0), 255],
            2 => [hi(px, 0), hi(px, 1), hi(px, 2), 255],
            4 => [hi(px, 0), hi(px, 0), hi(px, 0), hi(px, 1)],
            _ => [hi(px, 0), hi(px, 1), hi(px, 2), hi(px, 3)],
        };
        rgba8.extend_from_slice(&out_px);
    }
    Ok(DecodedRgba8 {
        width: w,
        height: h,
        rgba8,
    })
}

fn unfilter_png(
    raw: &[u8],
    height: usize,
    row_bytes: usize,
    bpp: usize,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; height * row_bytes];
    let stride = row_bytes + 1;
    for y in 0..height {
        let f = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + stride];
        let dst = y * row_bytes;
        let prev = dst.saturating_sub(row_bytes);
        for x in 0..row_bytes {
            let a = if x >= bpp { out[dst + x - bpp] } else { 0 };
            let b = if y > 0 { out[prev + x] } else { 0 };
            let c = if y > 0 && x >= bpp {
                out[prev + x - bpp]
            } else {
                0
            };
            out[dst + x] = match f {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => {
                    let (ai, bi, ci) = (i32::from(a), i32::from(b), i32::from(c));
                    let p = ai + bi - ci;
                    let (pa, pb, pc) = ((p - ai).abs(), (p - bi).abs(), (p - ci).abs());
                    let pred = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    src[x].wrapping_add(pred)
                }
                _ => return Err(format!("invalid PNG filter {f}")),
            };
        }
    }
    Ok(out)
}

fn decode_tga_rgba8(bytes: &[u8]) -> Result<DecodedRgba8, String> {
    if bytes.len() < 18 {
        return Err("truncated TGA header".to_owned());
    }
    let (id_len, cmap, kind) = (usize::from(bytes[0]), bytes[1], bytes[2]);
    let w = u32::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let h = u32::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let bpp = usize::from(bytes[16]);
    let top_origin = (bytes[17] & 0x20) != 0;
    if cmap != 0 || !matches!(kind, 2 | 10) || !matches!(bpp, 24 | 32) {
        return Err("unsupported TGA format (expected 24/32-bit uncompressed or RLE)".to_owned());
    }
    if w == 0 || h == 0 || w > MAX_IMG_DIM || h > MAX_IMG_DIM {
        return Err(format!("TGA {w}x{h} out of range 1..={MAX_IMG_DIM}"));
    }
    let px_count = w as usize * h as usize;
    let step = bpp / 8;
    let mut pos = 18 + id_len;
    let mut rgba8 = Vec::with_capacity(px_count * 4);
    if kind == 2 {
        let need = px_count * step;
        if pos + need > bytes.len() {
            return Err("truncated TGA pixel data".to_owned());
        }
        for px in bytes[pos..pos + need].chunks_exact(step) {
            let a = if step == 4 { px[3] } else { 255 };
            rgba8.extend_from_slice(&[px[2], px[1], px[0], a]);
        }
    } else {
        while rgba8.len() < px_count * 4 {
            let hdr = *bytes.get(pos).ok_or("truncated TGA RLE packet")?;
            pos += 1;
            let count = usize::from(hdr & 0x7F) + 1;
            if (hdr & 0x80) != 0 {
                if pos + step > bytes.len() {
                    return Err("truncated TGA RLE pixel".to_owned());
                }
                let a = if step == 4 { bytes[pos + 3] } else { 255 };
                let col = [bytes[pos + 2], bytes[pos + 1], bytes[pos], a];
                pos += step;
                for _ in 0..count {
                    rgba8.extend_from_slice(&col);
                }
            } else {
                let need = count * step;
                if pos + need > bytes.len() {
                    return Err("truncated TGA RLE run".to_owned());
                }
                for px in bytes[pos..pos + need].chunks_exact(step) {
                    let a = if step == 4 { px[3] } else { 255 };
                    rgba8.extend_from_slice(&[px[2], px[1], px[0], a]);
                }
                pos += need;
            }
        }
    }
    rgba8.truncate(px_count * 4);
    if !top_origin {
        let row = w as usize * 4;
        let mut flipped = vec![0u8; px_count * 4];
        for y in 0..h as usize {
            let src = (h as usize - 1 - y) * row;
            flipped[y * row..(y + 1) * row].copy_from_slice(&rgba8[src..src + row]);
        }
        rgba8 = flipped;
    }
    Ok(DecodedRgba8 {
        width: w,
        height: h,
        rgba8,
    })
}

fn decode_ppm_p6_rgba8(bytes: &[u8]) -> Result<DecodedRgba8, String> {
    let mut pos = 0usize;
    let mut toks = Vec::with_capacity(4);
    while toks.len() < 4 {
        while pos < bytes.len() {
            if bytes[pos].is_ascii_whitespace() {
                pos += 1;
            } else if bytes[pos] == b'#' {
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
        toks.push(std::str::from_utf8(&bytes[start..pos]).map_err(|_| "bad PPM UTF-8")?);
    }
    if toks[0] != "P6" || toks[3] != "255" {
        return Err("unsupported PPM (expected P6 maxval 255)".to_owned());
    }
    let w = toks[1].parse::<u32>().map_err(|_| "bad PPM width")?;
    let h = toks[2].parse::<u32>().map_err(|_| "bad PPM height")?;
    if w == 0 || h == 0 || w > MAX_IMG_DIM || h > MAX_IMG_DIM {
        return Err(format!("PPM {w}x{h} out of range 1..={MAX_IMG_DIM}"));
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let need = w as usize * h as usize * 3;
    if pos + need > bytes.len() {
        return Err("truncated PPM P6 payload".to_owned());
    }
    let mut rgba8 = Vec::with_capacity(w as usize * h as usize * 4);
    for px in bytes[pos..pos + need].chunks_exact(3) {
        rgba8.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    Ok(DecodedRgba8 {
        width: w,
        height: h,
        rgba8,
    })
}
