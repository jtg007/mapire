use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::error::ViewError;

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Encodes an RGBA8 image into a compressed PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, ViewError> {
    if width == 0 || height == 0 {
        return Err(ViewError::InvalidDimensions { width, height });
    }
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or(ViewError::InvalidDimensions { width, height })?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or(ViewError::InvalidDimensions { width, height })?;
    if rgba.len() != expected {
        return Err(ViewError::Render(format!(
            "RGBA pixel buffer length {} does not match {}x{}x4 ({})",
            rgba.len(),
            width,
            height,
            expected
        )));
    }

    // Raw scanlines: filter byte + filtered RGBA row.
    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(height as usize) {
        let start = y * row_bytes;
        let above = (y > 0).then(|| &rgba[start - row_bytes..start]);
        push_filtered_row(&mut raw, &rgba[start..start + row_bytes], above);
    }

    let zlib = compress_zlib(&raw)?;

    let mut out = Vec::with_capacity(PNG_SIGNATURE.len() + 25 + zlib.len() + 24);
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type: RGBA
    ihdr[10] = 0; // compression: deflate
    ihdr[11] = 0; // filter: adaptive
    ihdr[12] = 0; // interlace: none
    write_chunk(&mut out, *b"IHDR", &ihdr);
    write_chunk(&mut out, *b"IDAT", &zlib);
    write_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

/// Writes one scanline with the PNG filter that leaves the smallest numbers behind.
fn push_filtered_row(raw: &mut Vec<u8>, row: &[u8], above: Option<&[u8]>) {
    const BPP: usize = 4;
    let filtered = |filter: u8| -> Vec<u8> {
        row.iter()
            .enumerate()
            .map(|(i, &value)| {
                let left = if i >= BPP { row[i - BPP] } else { 0 };
                let up = above.map_or(0, |r| r[i]);
                match filter {
                    1 => value.wrapping_sub(left),
                    2 => value.wrapping_sub(up),
                    _ => value,
                }
            })
            .collect()
    };
    let cost = |bytes: &[u8]| -> u64 {
        bytes
            .iter()
            .map(|&b| u64::from(b.min(b.wrapping_neg())))
            .sum()
    };
    let (filter, best) = (0u8..=2)
        .map(|filter| (filter, filtered(filter)))
        .min_by_key(|(_, bytes)| cost(bytes))
        .unwrap_or_else(|| (0, row.to_vec()));
    raw.push(filter);
    raw.extend_from_slice(&best);
}

fn compress_zlib(raw: &[u8]) -> Result<Vec<u8>, ViewError> {
    let mut encoder = ZlibEncoder::new(Vec::with_capacity(raw.len() / 4), Compression::new(6));
    encoder
        .write_all(raw)
        .and_then(|()| encoder.finish())
        .map_err(|err| ViewError::Render(format!("compress PNG: {err}")))
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_chunk(&chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Computes IEEE 802.3 CRC32 over PNG chunk type followed by chunk payload.
pub(crate) fn crc32_chunk(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
