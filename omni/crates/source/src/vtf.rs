//! Pure-Rust Valve Texture Format (VTF 7.0–7.5) reader decoding largest mip to RGBA8 (Paket 2.5).

use std::collections::BTreeMap;

use crate::dxt::{decode_surface, surface_byte_size};

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const FLAG_ENVMAP: u32 = 0x4000;
const RES_TAG_SPRITESHEET: [u8; 3] = [0x10, 0x00, 0x00];
const RES_TAG_HIGHRES: [u8; 3] = [0x30, 0x00, 0x00];
const RES_FLAG_INLINE: u8 = 0x02;
const MAX_SHEET_SEQUENCES: usize = 64;
const MAX_SHEET_FRAMES: usize = 256;

/// Parsed VTF 7.3+ `[0x10, 0x00, 0x00]` particle sprite-sheet UV sequences.
/// Each frame stores `[u_min, v_min, u_max, v_max]`.
#[derive(Debug, Clone, PartialEq)]
pub struct VtfSpriteSheet {
    pub sequences: BTreeMap<u32, Vec<[f32; 4]>>,
}

/// Decoded RGBA8 image extracted from a VTF file's full-resolution (mip 0) surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VtfImage {
    pub width: u32,
    pub height: u32,
    pub format: i32,
    pub rgba8: Vec<u8>,
}

/// Parsed VTF header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VtfHeader {
    pub version_major: u32,
    pub version_minor: u32,
    pub header_size: usize,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub frames: usize,
    pub first_frame: u16,
    pub format: i32,
    pub mipmap_count: usize,
    pub lowres_format: i32,
    pub lowres_width: u32,
    pub lowres_height: u32,
    pub depth: usize,
    pub highres_offset: usize,
}

/// Parse VTF header (7.0–7.5) and compute the byte offset of the high-resolution image lump.
pub fn parse_vtf_header(data: &[u8]) -> Result<VtfHeader, String> {
    if data.len() < 63 {
        return Err(format!("VTF too small ({} bytes)", data.len()));
    }
    if &data[0..4] != VTF_MAGIC {
        return Err("invalid VTF magic (expected `VTF\\0`)".to_owned());
    }
    let version_major = read_u32(data, 4);
    let version_minor = read_u32(data, 8);
    if version_major != 7 || version_minor > 5 {
        return Err(format!(
            "unsupported VTF version {version_major}.{version_minor}"
        ));
    }
    let header_size = read_u32(data, 12) as usize;
    if header_size < 63 || header_size > data.len() {
        return Err(format!("invalid VTF header_size {header_size}"));
    }

    let width = read_u16(data, 16) as u32;
    let height = read_u16(data, 18) as u32;
    if width == 0 || height == 0 {
        return Err(format!("degenerate VTF dimensions {width}x{height}"));
    }
    let flags = read_u32(data, 20);
    let frames = (read_u16(data, 24) as usize).max(1);
    let first_frame = read_u16(data, 26);
    let format = read_i32(data, 52);
    let mipmap_count = (data[56] as usize).max(1);
    let lowres_format = read_i32(data, 57);
    let lowres_width = data[61] as u32;
    let lowres_height = data[62] as u32;
    let depth = if (version_minor >= 2) && header_size >= 65 {
        (read_u16(data, 63) as usize).max(1)
    } else {
        1
    };

    let highres_offset = if version_minor >= 3 && header_size >= 80 {
        find_highres_resource_offset(data, header_size)?
    } else {
        let lowres_bytes = if lowres_format >= 0 && lowres_width > 0 && lowres_height > 0 {
            surface_byte_size(lowres_width, lowres_height, lowres_format).unwrap_or(0)
        } else {
            0
        };
        header_size + lowres_bytes
    };

    if highres_offset > data.len() {
        return Err(format!(
            "VTF highres_offset {highres_offset} exceeds file length {}",
            data.len()
        ));
    }

    Ok(VtfHeader {
        version_major,
        version_minor,
        header_size,
        width,
        height,
        flags,
        frames,
        first_frame,
        format,
        mipmap_count,
        lowres_format,
        lowres_width,
        lowres_height,
        depth,
        highres_offset,
    })
}

/// Decode the full-resolution (mip 0, frame 0, face 0, slice 0) RGBA8 image from raw VTF bytes.
pub fn decode_vtf_rgba8(data: &[u8]) -> Result<VtfImage, String> {
    let hdr = parse_vtf_header(data)?;
    let faces = if (hdr.flags & FLAG_ENVMAP) != 0 {
        if hdr.version_minor < 5 && hdr.first_frame != 0xFFFF {
            7usize
        } else {
            6usize
        }
    } else {
        1usize
    };

    // VTF stores mipmaps from smallest (level = mipmap_count - 1) to largest (level = 0).
    let mut offset = hdr.highres_offset;
    for level in (1..hdr.mipmap_count).rev() {
        let mw = (hdr.width >> level).max(1);
        let mh = (hdr.height >> level).max(1);
        let md = (hdr.depth >> level).max(1);
        let slice_bytes = surface_byte_size(mw, mh, hdr.format)
            .ok_or_else(|| format!("unsupported VTF format {}", hdr.format))?;
        let mip_bytes = slice_bytes
            .checked_mul(hdr.frames)
            .and_then(|v| v.checked_mul(faces))
            .and_then(|v| v.checked_mul(md))
            .ok_or_else(|| "VTF mip size overflow".to_owned())?;
        offset = offset
            .checked_add(mip_bytes)
            .ok_or_else(|| "VTF offset overflow".to_owned())?;
    }

    if offset >= data.len() {
        return Err(format!(
            "VTF mip 0 offset {offset} out of bounds (len={})",
            data.len()
        ));
    }

    let rgba8 = decode_surface(&data[offset..], hdr.width, hdr.height, hdr.format)?;
    Ok(VtfImage {
        width: hdr.width,
        height: hdr.height,
        format: hdr.format,
        rgba8,
    })
}

/// Parse optional VTF 7.3+ sprite-sheet resource (`[0x10, 0x00, 0x00]`), supporting sheet v0
/// (1 float4/frame) and v1 (4 float4/frame; uses frame UV rect 0). Returns `None` if absent or malformed.
pub fn parse_vtf_sprite_sheet(data: &[u8]) -> Option<VtfSpriteSheet> {
    let hdr = parse_vtf_header(data).ok()?;
    if hdr.version_major != 7 || hdr.version_minor < 3 || hdr.header_size < 80 {
        return None;
    }
    let off = find_resource_offset(data, hdr.header_size, RES_TAG_SPRITESHEET)?;
    let len_end = off.checked_add(4)?;
    if len_end > data.len() {
        return None;
    }
    let sheet_len = read_u32(data, off) as usize;
    let payload_end = len_end.checked_add(sheet_len)?;
    let payload = data.get(len_end..payload_end)?;
    if payload.len() < 8 {
        return None;
    }
    let sheet_ver = read_u32(payload, 0);
    if sheet_ver > 1 {
        return None;
    }
    let seq_count = read_u32(payload, 4) as usize;
    if seq_count == 0 || seq_count > MAX_SHEET_SEQUENCES {
        return None;
    }
    let frame_uv_bytes = if sheet_ver == 0 { 16usize } else { 64usize };
    let frame_stride = 4usize.checked_add(frame_uv_bytes)?;

    let mut pos = 8usize;
    let mut sequences = BTreeMap::new();
    for _ in 0..seq_count {
        let seq_hdr_end = pos.checked_add(16)?;
        if seq_hdr_end > payload.len() {
            return None;
        }
        let seq_id = read_u32(payload, pos);
        let frame_count = read_u32(payload, pos + 8) as usize;
        pos = seq_hdr_end;
        if frame_count > MAX_SHEET_FRAMES {
            return None;
        }
        let frames_bytes = frame_count.checked_mul(frame_stride)?;
        if pos
            .checked_add(frames_bytes)
            .is_none_or(|e| e > payload.len())
        {
            return None;
        }
        let mut frames = Vec::with_capacity(frame_count);
        for _ in 0..frame_count {
            let u0 = read_f32(payload, pos + 4);
            let v0 = read_f32(payload, pos + 8);
            let u1 = read_f32(payload, pos + 12);
            let v1 = read_f32(payload, pos + 16);
            if ![u0, v0, u1, v1].iter().all(|v| v.is_finite()) {
                return None;
            }
            frames.push([u0, v0, u1, v1]);
            pos += frame_stride;
        }
        if !frames.is_empty() {
            sequences.entry(seq_id).or_insert(frames);
        }
    }
    (!sequences.is_empty()).then_some(VtfSpriteSheet { sequences })
}

fn find_highres_resource_offset(data: &[u8], header_size: usize) -> Result<usize, String> {
    let num_resources = read_u32(data, 68) as usize;
    let table_start = 80usize;
    let table_end = table_start
        .checked_add(num_resources.saturating_mul(8))
        .ok_or_else(|| "VTF resource table overflow".to_owned())?;
    if table_end > data.len() || table_end > header_size {
        return Err("truncated VTF 7.3+ resource table".to_owned());
    }
    Ok(find_resource_offset(data, header_size, RES_TAG_HIGHRES).unwrap_or(header_size))
}

fn find_resource_offset(data: &[u8], header_size: usize, tag: [u8; 3]) -> Option<usize> {
    let num_resources = read_u32(data, 68) as usize;
    let table_start = 80usize;
    let table_end = table_start.checked_add(num_resources.checked_mul(8)?)?;
    if table_end > data.len() || table_end > header_size {
        return None;
    }
    for i in 0..num_resources {
        let entry = table_start + i * 8;
        if data[entry..entry + 3] == tag && (data[entry + 3] & RES_FLAG_INLINE) == 0 {
            return Some(read_u32(data, entry + 4) as usize);
        }
    }
    None
}

#[inline]
fn read_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

#[inline]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_i32(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_f32(data: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxt::{FORMAT_BGRA8888, FORMAT_DXT1};

    #[test]
    fn decodes_synthetic_vtf_72_and_74() {
        // VTF 7.2, 2x2 BGRA8888, 1 mip, no lowres.
        let mut vtf72 = vec![0u8; 64 + 16];
        vtf72[0..4].copy_from_slice(b"VTF\0");
        vtf72[4..8].copy_from_slice(&7u32.to_le_bytes());
        vtf72[8..12].copy_from_slice(&2u32.to_le_bytes());
        vtf72[12..16].copy_from_slice(&64u32.to_le_bytes());
        vtf72[16..18].copy_from_slice(&2u16.to_le_bytes());
        vtf72[18..20].copy_from_slice(&2u16.to_le_bytes());
        vtf72[24..26].copy_from_slice(&1u16.to_le_bytes());
        vtf72[52..56].copy_from_slice(&FORMAT_BGRA8888.to_le_bytes());
        vtf72[56] = 1;
        vtf72[57..61].copy_from_slice(&(-1i32).to_le_bytes());
        // Pixel 0: BGRA = (10, 20, 30, 255) -> RGBA = (30, 20, 10, 255)
        vtf72[64..68].copy_from_slice(&[10, 20, 30, 255]);
        let img = decode_vtf_rgba8(&vtf72).expect("vtf72");
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(&img.rgba8[0..4], &[30, 20, 10, 255]);

        // VTF 7.4 with resource entry pointing to DXT1 4x4 image at offset 88.
        let mut vtf74 = vec![0u8; 88 + 8];
        vtf74[0..4].copy_from_slice(b"VTF\0");
        vtf74[4..8].copy_from_slice(&7u32.to_le_bytes());
        vtf74[8..12].copy_from_slice(&4u32.to_le_bytes());
        vtf74[12..16].copy_from_slice(&88u32.to_le_bytes());
        vtf74[16..18].copy_from_slice(&4u16.to_le_bytes());
        vtf74[18..20].copy_from_slice(&4u16.to_le_bytes());
        vtf74[24..26].copy_from_slice(&1u16.to_le_bytes());
        vtf74[52..56].copy_from_slice(&FORMAT_DXT1.to_le_bytes());
        vtf74[56] = 1;
        vtf74[57..61].copy_from_slice(&(-1i32).to_le_bytes());
        vtf74[63..65].copy_from_slice(&1u16.to_le_bytes());
        vtf74[68..72].copy_from_slice(&1u32.to_le_bytes());
        vtf74[80..83].copy_from_slice(&RES_TAG_HIGHRES);
        vtf74[84..88].copy_from_slice(&88u32.to_le_bytes());
        vtf74[88..90].copy_from_slice(&0x001Fu16.to_le_bytes()); // blue
        vtf74[90..92].copy_from_slice(&0x0000u16.to_le_bytes());
        let img4 = decode_vtf_rgba8(&vtf74).expect("vtf74");
        assert_eq!((img4.width, img4.height), (4, 4));
        assert_eq!(&img4.rgba8[0..4], &[0, 0, 255, 255]);
    }
}
