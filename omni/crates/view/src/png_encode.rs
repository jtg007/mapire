use crate::error::ViewError;

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_DEFLATE_BLOCK: usize = 65_535;
const ADLER_MOD: u32 = 65_521;

/// Encodes an RGBA8 image into a valid PNG byte stream using pure `std`
/// (uncompressed zlib stored blocks + IEEE CRC32 + RFC 1950 Adler-32).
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

    // Build raw scanlines: filter byte 0x00 + RGBA row.
    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(height as usize) {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    let zlib = wrap_zlib_stored(&raw);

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

fn wrap_zlib_stored(raw: &[u8]) -> Vec<u8> {
    let block_count = raw.len().div_ceil(MAX_DEFLATE_BLOCK).max(1);
    let mut out = Vec::with_capacity(2 + raw.len() + block_count * 5 + 4);
    // Zlib header: CMF = 0x78 (deflate, 32K window), FLG = 0x01 (check bits: (0x7801 % 31) == 0).
    out.push(0x78);
    out.push(0x01);

    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(MAX_DEFLATE_BLOCK);
        let is_final = pos + len >= raw.len();
        out.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = len as u16;
        let nlen_u16 = !len_u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&nlen_u16.to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }

    let adler = adler32(raw);
    out.extend_from_slice(&adler.to_be_bytes());
    out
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

/// Computes RFC 1950 Adler-32 checksum over raw scanline bytes.
pub(crate) fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % ADLER_MOD;
        s2 = (s2 + s1) % ADLER_MOD;
    }
    (s2 << 16) | s1
}
