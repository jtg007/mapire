//! Pure-Rust multi-frame Valve Texture Format (VTF 7.2) RGBA8 encoder and frame decoder.
//!
//! Produces Source SDK 2013 compliant animated/multi-frame VTF 7.2 textures (`header_size = 80`,
//! `frames = N`, mip levels smallest -> largest, frames `0..N-1` within each mip level).

use crate::dxt::{FORMAT_RGBA8888, decode_surface, surface_byte_size};
use crate::vtf::{VtfImage, parse_vtf_header};

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const VTF_VERSION_MAJOR: u32 = 7;
const VTF_VERSION_MINOR: u32 = 2;
const VTF_72_HEADER_SIZE: usize = 80;
const MIN_VTF_DIM: u32 = 4;
const MAX_VTF_DIM: u32 = 2048;

/// Trilinear texture filtering flag.
pub const VTF_FLAG_TRILINEAR: u32 = 0x0002;
/// Clamp U/S texture coordinate.
pub const VTF_FLAG_CLAMP_S: u32 = 0x0004;
/// Clamp V/T texture coordinate.
pub const VTF_FLAG_CLAMP_T: u32 = 0x0008;
/// Anisotropic texture filtering flag.
pub const VTF_FLAG_ANISOTROPIC: u32 = 0x0010;
/// Do not generate or sample mipmaps.
pub const VTF_FLAG_NOMIP: u32 = 0x0100;
/// Ignore `mat_picmip` texture LOD downscaling.
pub const VTF_FLAG_NOLOD: u32 = 0x0200;
/// Texture carries meaningful 8-bit alpha.
pub const VTF_FLAG_EIGHTBITALPHA: u32 = 0x2000;

/// Encode `frames.len()` power-of-two RGBA8 frames (`4..=2048`) into a single VTF 7.2 file.
///
/// Layout per the Valve VTF 7.2 specification:
/// - 80-byte aligned header (`frames = frames.len() as u16`, `depth = 1`, `lowres_format = -1`).
/// - Mip levels stored smallest (`1x1`) to largest (`width x height`) when `!no_mip`, or a single
///   mip level (`width x height`) with `VTF_FLAG_NOMIP | VTF_FLAG_NOLOD` when `no_mip`.
/// - Within every mip level, frames are emitted sequentially `0..N-1`.
pub fn encode_vtf_72_rgba8_frames(
    width: u32,
    height: u32,
    frames: &[&[u8]],
    clamp_uv: bool,
    no_mip: bool,
) -> Result<Vec<u8>, String> {
    validate_frames_input(width, height, frames)?;

    let frame_chains: Vec<Vec<Vec<u8>>> = if no_mip {
        frames.iter().map(|f| vec![(*f).to_vec()]).collect()
    } else {
        frames
            .iter()
            .map(|f| build_box_mip_chain(width, height, f))
            .collect()
    };

    let mip_count = frame_chains[0].len();
    let has_alpha = frames
        .iter()
        .any(|f| f.chunks_exact(4).any(|px| px[3] < 255));

    let mut flags = 0u32;
    if clamp_uv {
        flags |= VTF_FLAG_CLAMP_S | VTF_FLAG_CLAMP_T;
    }
    if no_mip {
        flags |= VTF_FLAG_NOMIP | VTF_FLAG_NOLOD;
    } else {
        flags |= VTF_FLAG_TRILINEAR | VTF_FLAG_ANISOTROPIC;
    }
    if has_alpha {
        flags |= VTF_FLAG_EIGHTBITALPHA;
    }

    let reflectivity = compute_reflectivity(frames[0]);
    let total_mip_bytes: usize = frame_chains
        .iter()
        .flat_map(|chain| chain.iter())
        .map(Vec::len)
        .sum();
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + total_mip_bytes);

    let mut hdr = [0u8; VTF_72_HEADER_SIZE];
    hdr[0..4].copy_from_slice(VTF_MAGIC);
    hdr[4..8].copy_from_slice(&VTF_VERSION_MAJOR.to_le_bytes());
    hdr[8..12].copy_from_slice(&VTF_VERSION_MINOR.to_le_bytes());
    hdr[12..16].copy_from_slice(&(VTF_72_HEADER_SIZE as u32).to_le_bytes());
    hdr[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[20..24].copy_from_slice(&flags.to_le_bytes());
    hdr[24..26].copy_from_slice(&(frames.len() as u16).to_le_bytes());
    hdr[26..28].copy_from_slice(&0u16.to_le_bytes()); // first_frame
    hdr[32..36].copy_from_slice(&reflectivity[0].to_le_bytes());
    hdr[36..40].copy_from_slice(&reflectivity[1].to_le_bytes());
    hdr[40..44].copy_from_slice(&reflectivity[2].to_le_bytes());
    hdr[48..52].copy_from_slice(&1.0f32.to_le_bytes()); // bumpmap_scale
    hdr[52..56].copy_from_slice(&FORMAT_RGBA8888.to_le_bytes());
    hdr[56] = mip_count as u8;
    hdr[57..61].copy_from_slice(&(-1i32).to_le_bytes()); // no lowres thumbnail
    hdr[61] = 0;
    hdr[62] = 0;
    hdr[63..65].copy_from_slice(&1u16.to_le_bytes()); // depth = 1

    out.extend_from_slice(&hdr);
    for mip_idx in (0..mip_count).rev() {
        for chain in &frame_chains {
            out.extend_from_slice(&chain[mip_idx]);
        }
    }
    Ok(out)
}

/// Decode one specific frame (`0..hdr.frames`) of mip 0 from a VTF file to RGBA8.
pub fn decode_vtf_frame_rgba8(data: &[u8], frame_idx: usize) -> Result<VtfImage, String> {
    let hdr = parse_vtf_header(data)?;
    if frame_idx >= hdr.frames {
        return Err(format!(
            "VTF frame index {frame_idx} out of range (frames={})",
            hdr.frames
        ));
    }
    let faces = if (hdr.flags & 0x4000) != 0 {
        if hdr.version_minor < 5 && hdr.first_frame != 0xFFFF {
            7usize
        } else {
            6usize
        }
    } else {
        1usize
    };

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
            .ok_or_else(|| "VTF mip offset overflow".to_owned())?;
        offset = offset
            .checked_add(mip_bytes)
            .ok_or_else(|| "VTF offset overflow".to_owned())?;
    }

    let mip0_slice = surface_byte_size(hdr.width, hdr.height, hdr.format)
        .ok_or_else(|| format!("unsupported VTF format {}", hdr.format))?;
    let frame_stride = mip0_slice
        .checked_mul(faces)
        .and_then(|v| v.checked_mul(hdr.depth))
        .ok_or_else(|| "VTF frame stride overflow".to_owned())?;
    let frame_offset = offset
        .checked_add(
            frame_stride
                .checked_mul(frame_idx)
                .ok_or_else(|| "VTF frame offset overflow".to_owned())?,
        )
        .ok_or_else(|| "VTF frame offset overflow".to_owned())?;

    if frame_offset >= data.len() {
        return Err(format!(
            "VTF mip 0 frame {frame_idx} offset {frame_offset} out of bounds (len={})",
            data.len()
        ));
    }

    let rgba8 = decode_surface(&data[frame_offset..], hdr.width, hdr.height, hdr.format)?;
    Ok(VtfImage {
        width: hdr.width,
        height: hdr.height,
        format: hdr.format,
        rgba8,
    })
}

fn validate_frames_input(width: u32, height: u32, frames: &[&[u8]]) -> Result<(), String> {
    let ok_dim = |d: u32| (MIN_VTF_DIM..=MAX_VTF_DIM).contains(&d) && d.is_power_of_two();
    if !ok_dim(width) || !ok_dim(height) {
        return Err(format!(
            "VTF dimensions {width}x{height} must be powers of two in {MIN_VTF_DIM}..={MAX_VTF_DIM}"
        ));
    }
    if frames.is_empty() || frames.len() > u16::MAX as usize {
        return Err(format!(
            "VTF frame count {} must be in 1..={}",
            frames.len(),
            u16::MAX
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "VTF buffer size overflow".to_owned())?;
    for (idx, frame) in frames.iter().enumerate() {
        if frame.len() != expected {
            return Err(format!(
                "VTF frame {idx} RGBA8 length mismatch for {width}x{height}: expected {expected}, got {}",
                frame.len()
            ));
        }
    }
    Ok(())
}

fn build_box_mip_chain(width: u32, height: u32, base_rgba8: &[u8]) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity((width.max(height).trailing_zeros() + 1) as usize);
    mips.push(base_rgba8.to_vec());
    let mut cw = width as usize;
    let mut ch = height as usize;

    while cw > 1 || ch > 1 {
        let nw = (cw / 2).max(1);
        let nh = (ch / 2).max(1);
        let prev = mips.last().expect("mip 0 exists");
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            let y0 = (y * 2).min(ch - 1);
            let y1 = (y * 2 + 1).min(ch - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(cw - 1);
                let x1 = (x * 2 + 1).min(cw - 1);
                let i00 = (y0 * cw + x0) * 4;
                let i10 = (y0 * cw + x1) * 4;
                let i01 = (y1 * cw + x0) * 4;
                let i11 = (y1 * cw + x1) * 4;
                let dst = (y * nw + x) * 4;
                for c in 0..4 {
                    let sum = u16::from(prev[i00 + c])
                        + u16::from(prev[i10 + c])
                        + u16::from(prev[i01 + c])
                        + u16::from(prev[i11 + c]);
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        mips.push(next);
        cw = nw;
        ch = nh;
    }
    mips
}

fn compute_reflectivity(rgba8: &[u8]) -> [f32; 3] {
    let pixels = (rgba8.len() / 4).max(1) as f64;
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for px in rgba8.chunks_exact(4) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
    }
    let scale = 1.0 / (pixels * 255.0);
    [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vtf::decode_vtf_rgba8;

    fn solid_rgba8(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&px);
        }
        buf
    }

    #[test]
    fn encodes_and_decodes_multiframe_no_mip_and_mipmapped() {
        let f0 = solid_rgba8(16, 16, [240, 20, 10, 255]);
        let f1 = solid_rgba8(16, 16, [10, 220, 40, 255]);
        let f2 = solid_rgba8(16, 16, [30, 50, 250, 128]);
        let refs = [f0.as_slice(), f1.as_slice(), f2.as_slice()];

        let no_mip = encode_vtf_72_rgba8_frames(16, 16, &refs, true, true).expect("no_mip");
        let hdr = parse_vtf_header(&no_mip).expect("hdr");
        assert_eq!((hdr.version_major, hdr.version_minor), (7, 2));
        assert_eq!(hdr.header_size, 80);
        assert_eq!(hdr.frames, 3);
        assert_eq!(hdr.mipmap_count, 1);
        assert_eq!(
            hdr.flags & (VTF_FLAG_CLAMP_S | VTF_FLAG_CLAMP_T | VTF_FLAG_NOMIP | VTF_FLAG_NOLOD),
            VTF_FLAG_CLAMP_S | VTF_FLAG_CLAMP_T | VTF_FLAG_NOMIP | VTF_FLAG_NOLOD
        );
        assert_eq!(no_mip.len(), 80 + 3 * 16 * 16 * 4);
        assert_eq!(decode_vtf_rgba8(&no_mip).unwrap().rgba8, f0);
        assert_eq!(decode_vtf_frame_rgba8(&no_mip, 1).unwrap().rgba8, f1);
        assert_eq!(decode_vtf_frame_rgba8(&no_mip, 2).unwrap().rgba8, f2);

        let mipped = encode_vtf_72_rgba8_frames(16, 16, &refs, false, false).expect("mipped");
        let mhdr = parse_vtf_header(&mipped).expect("mhdr");
        assert_eq!(mhdr.frames, 3);
        assert_eq!(mhdr.mipmap_count, 5); // 16, 8, 4, 2, 1
        assert_eq!(mhdr.flags & (VTF_FLAG_NOMIP | VTF_FLAG_NOLOD), 0);
        assert_eq!(mhdr.flags & VTF_FLAG_EIGHTBITALPHA, VTF_FLAG_EIGHTBITALPHA);
        // Expected mip sum per frame: (1 + 4 + 16 + 64 + 256) * 4 = 1364 bytes
        assert_eq!(mipped.len(), 80 + 3 * 1364);
        // Verify smallest mip (1x1) sits right after header in frame order 0, 1, 2.
        assert_eq!(&mipped[80..84], &[240, 20, 10, 255]);
        assert_eq!(&mipped[84..88], &[10, 220, 40, 255]);
        assert_eq!(&mipped[88..92], &[30, 50, 250, 128]);
        assert_eq!(decode_vtf_frame_rgba8(&mipped, 0).unwrap().rgba8, f0);
        assert_eq!(decode_vtf_frame_rgba8(&mipped, 1).unwrap().rgba8, f1);
        assert_eq!(decode_vtf_frame_rgba8(&mipped, 2).unwrap().rgba8, f2);
    }

    #[test]
    fn rejects_invalid_dimensions_or_empty_frames() {
        let empty: [&[u8]; 0] = [];
        assert!(encode_vtf_72_rgba8_frames(16, 16, &empty, true, true).is_err());
        let bad = vec![0u8; 12 * 12 * 4];
        assert!(encode_vtf_72_rgba8_frames(12, 12, &[&bad], true, true).is_err());
        let short = vec![0u8; 16];
        assert!(encode_vtf_72_rgba8_frames(16, 16, &[&short], true, true).is_err());
    }
}
