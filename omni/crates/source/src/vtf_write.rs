//! Pure-Rust VTF 7.2 mipmapped RGBA8 encoder and `_vN`-versioned material writer (Paket 5.2).

use std::fs;
use std::path::{Path, PathBuf};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::dxt::FORMAT_RGBA8888;
use crate::vpk::{AssetError, is_safe_rel_asset_path};

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const VTF_VERSION_MAJOR: u32 = 7;
const VTF_VERSION_MINOR: u32 = 2;
/// Standard Valve VTF 7.2 header size (65 bytes padded to 16-byte alignment).
/// Keeps `depth` (`u16` at 63..65) zero-padded through byte 79 so real Source Engine
/// never reads mip payload byte 0 as the high byte of `depth`.
const VTF_72_HEADER_SIZE: usize = 80;
const FLAG_TRILINEAR: u32 = 0x0002;
const FLAG_ANISOTROPIC: u32 = 0x0010;
const MIN_VTF_DIM: u32 = 16;
const MAX_VTF_DIM: u32 = 2048;

/// Encode a power-of-two RGBA8 texture (`16..=2048`) as a lossless mipmapped VTF 7.2 file.
///
/// Stores a full 2x2 box-filter mipmap chain from smallest (`1x1`) to largest (`width x height`)
/// per the Valve VTF 7.2 spec, with `FORMAT_RGBA8888`, `TRILINEAR | ANISOTROPIC`, and no low-res
/// thumbnail (`lowres_format = -1`, `0x0`).
pub fn encode_vtf_72_rgba8(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>, String> {
    validate_vtf_dimensions(width, height, rgba8)?;

    let mips = build_mipmap_chain(width, height, rgba8);
    let reflectivity = compute_reflectivity(rgba8);
    let total_mip_bytes: usize = mips.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + total_mip_bytes);

    let mut hdr = [0u8; VTF_72_HEADER_SIZE];
    hdr[0..4].copy_from_slice(VTF_MAGIC);
    hdr[4..8].copy_from_slice(&VTF_VERSION_MAJOR.to_le_bytes());
    hdr[8..12].copy_from_slice(&VTF_VERSION_MINOR.to_le_bytes());
    hdr[12..16].copy_from_slice(&(VTF_72_HEADER_SIZE as u32).to_le_bytes());
    hdr[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[20..24].copy_from_slice(&(FLAG_TRILINEAR | FLAG_ANISOTROPIC).to_le_bytes());
    hdr[24..26].copy_from_slice(&1u16.to_le_bytes()); // frames
    hdr[26..28].copy_from_slice(&0u16.to_le_bytes()); // first_frame
    hdr[32..36].copy_from_slice(&reflectivity[0].to_le_bytes());
    hdr[36..40].copy_from_slice(&reflectivity[1].to_le_bytes());
    hdr[40..44].copy_from_slice(&reflectivity[2].to_le_bytes());
    hdr[48..52].copy_from_slice(&1.0f32.to_le_bytes()); // bumpmap_scale
    hdr[52..56].copy_from_slice(&FORMAT_RGBA8888.to_le_bytes());
    hdr[56] = mips.len() as u8;
    hdr[57..61].copy_from_slice(&(-1i32).to_le_bytes()); // no lowres thumbnail
    hdr[61] = 0; // lowres_width
    hdr[62] = 0; // lowres_height
    hdr[63..65].copy_from_slice(&1u16.to_le_bytes()); // depth

    out.extend_from_slice(&hdr);
    for mip in mips.iter().rev() {
        out.extend_from_slice(mip);
    }
    Ok(out)
}

/// Validate paths & `_v<digits>` texture suffixes, encode all 3 VTF 7.2 textures, and atomically
/// write the 3 `.vtf` files plus UTF-8 `.vmt` under `materials_root`.
#[allow(clippy::too_many_arguments)]
pub fn write_synthesized_material_files(
    materials_root: &Path,
    material_rel: &str,
    base1_rel: &str,
    base1: (u32, u32, &[u8]),
    base2_rel: &str,
    base2: (u32, u32, &[u8]),
    mod_rel: &str,
    modulate: (u32, u32, &[u8]),
    vmt_text: &str,
) -> Result<Vec<PathBuf>, AssetError> {
    let vmt_rel = sanitize_asset_rel(material_rel, "vmt", true)?;
    let b1_rel = sanitize_asset_rel(base1_rel, "vtf", true)?;
    let b2_rel = sanitize_asset_rel(base2_rel, "vtf", true)?;
    let m_rel = sanitize_asset_rel(mod_rel, "vtf", true)?;

    // Encode all three VTFs before touching disk so failures leave no partial material set.
    let b1_bytes =
        encode_vtf_72_rgba8(base1.0, base1.1, base1.2).map_err(AssetError::InvalidFormat)?;
    let b2_bytes =
        encode_vtf_72_rgba8(base2.0, base2.1, base2.2).map_err(AssetError::InvalidFormat)?;
    let m_bytes = encode_vtf_72_rgba8(modulate.0, modulate.1, modulate.2)
        .map_err(AssetError::InvalidFormat)?;

    let files: [(String, &[u8]); 4] = [
        (vmt_rel, vmt_text.as_bytes()),
        (b1_rel, &b1_bytes),
        (b2_rel, &b2_bytes),
        (m_rel, &m_bytes),
    ];

    let mut written = Vec::with_capacity(files.len());
    for (rel, bytes) in files {
        let full = materials_root.join(&rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_bytes(&full, bytes)?;
        written.push(full);
    }
    Ok(written)
}

fn validate_vtf_dimensions(width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let ok_dim = |d: u32| (MIN_VTF_DIM..=MAX_VTF_DIM).contains(&d) && d.is_power_of_two();
    if !ok_dim(width) || !ok_dim(height) {
        return Err(format!(
            "VTF dimensions {width}x{height} must be powers of two in {MIN_VTF_DIM}..={MAX_VTF_DIM}"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "VTF buffer size overflow".to_owned())?;
    if rgba8.len() != expected {
        return Err(format!(
            "VTF RGBA8 length mismatch for {width}x{height}: expected {expected}, got {}",
            rgba8.len()
        ));
    }
    Ok(())
}

fn build_mipmap_chain(width: u32, height: u32, base_rgba8: &[u8]) -> Vec<Vec<u8>> {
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
                    let sum = prev[i00 + c] as u16
                        + prev[i10 + c] as u16
                        + prev[i01 + c] as u16
                        + prev[i11 + c] as u16;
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
        sr += px[0] as u64;
        sg += px[1] as u64;
        sb += px[2] as u64;
    }
    let scale = 1.0 / (pixels * 255.0);
    [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ]
}

fn sanitize_asset_rel(raw: &str, ext: &str, require_version: bool) -> Result<String, AssetError> {
    let normalized = raw.trim().replace('\\', "/").to_ascii_lowercase();
    if !is_safe_rel_asset_path(&normalized) {
        return Err(AssetError::InvalidFormat(format!(
            "unsafe synthesized asset path `{raw}`"
        )));
    }
    let rel = normalized.strip_prefix("materials/").unwrap_or(&normalized);
    if !is_safe_rel_asset_path(rel) {
        return Err(AssetError::InvalidFormat(format!(
            "unsafe synthesized asset path `{raw}`"
        )));
    }
    let dot_ext = format!(".{ext}");
    let stem_path = rel.strip_suffix(&dot_ext).unwrap_or(rel);
    if !is_safe_rel_asset_path(stem_path) {
        return Err(AssetError::InvalidFormat(format!(
            "invalid synthesized asset path `{raw}`"
        )));
    }
    if require_version {
        let file_stem = stem_path.rsplit('/').next().unwrap_or(stem_path);
        if !has_version_suffix(file_stem) {
            return Err(AssetError::InvalidFormat(format!(
                "synthesized texture `{raw}` must carry a `_v<digits>` version suffix"
            )));
        }
    }
    Ok(format!("{stem_path}{dot_ext}"))
}

fn has_version_suffix(stem: &str) -> bool {
    let Some((prefix, digits)) = stem.rsplit_once("_v") else {
        return false;
    };
    !prefix.is_empty() && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}
