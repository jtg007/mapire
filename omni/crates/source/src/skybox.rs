//! Source Engine 6-face 2D Skybox discovery & uniform cubemap decoder (`omni-source`).
//!
//! Face order `[ft, bk, up, dn, rt, lf]` maps directly (zero pixel rotation/flip) onto WebGPU /
//! Vulkan / D3D12 `texture_cube` layers `[+X, -X, +Y, -Y, +Z, -Z]` when sampled with Source world
//! ray `vec3(dir.x, dir.z, dir.y)` (empirically verified across all 12 seams on Empires & HL2 VPKs).

use std::collections::BTreeSet;

use crate::vmt::MaterialLibrary;
use crate::vmt_parse::{parse_vmt_hdrbasetexture, parse_vmt_sky_half_height};
use crate::vpk::{AssetError, is_safe_rel_asset_path};
use crate::vtf::decode_vtf_rgba8;

/// Source skybox face suffixes ordered for WebGPU cubemap layers `[+X, -X, +Y, -Y, +Z, -Z]`.
pub const SKYBOX_CUBE_SUFFIXES: [&str; 6] = ["ft", "bk", "up", "dn", "rt", "lf"];

/// Maximum per-face resolution for decoded GPU skybox cubemaps (512² × 6 × 4 = 6 MiB).
const MAX_SKYBOX_FACE_PX: u32 = 512;
const MIN_SKYBOX_FACE_PX: u32 = 64;

/// Decoded 6-face Source skybox cubemap with uniform square RGBA8 faces ready for GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSkybox {
    pub skyname: String,
    pub face_size: u32,
    /// Faces in WebGPU cubemap order: `[ft (+X), bk (-X), up (+Y), dn (-Y), rt (+Z), lf (-Z)]`.
    pub faces_rgba8: [Vec<u8>; 6],
}

impl MaterialLibrary {
    /// Lists all complete 6-face skyboxes (`materials/skybox/<name>{ft,bk,up,dn,rt,lf}.vmt`)
    /// mounted in Empires/HL2 VPKs and loose `materials/skybox/`.
    ///
    /// Redundant `*_hdr` / `*_hdr_` variants are omitted when their canonical LDR base skybox
    /// already exists (Source Engine `worldspawn.skyname` expects the base name without `_hdr`).
    /// Empires-native skyboxes (`empsky_*`, `sky134`, `sky20`, `sky92`, `cloudy_*`) sort first.
    pub fn list_skyboxes(&self) -> Vec<String> {
        let mut sky_vmts = BTreeSet::new();
        for mat in self.all_materials() {
            if let Some(rest) = mat.strip_prefix("skybox/")
                && !rest.contains('/')
            {
                sky_vmts.insert(rest.to_ascii_lowercase());
            }
        }

        let mut bases = BTreeSet::new();
        for stem in &sky_vmts {
            for suf in SKYBOX_CUBE_SUFFIXES {
                if let Some(base) = stem.strip_suffix(suf)
                    && !base.is_empty()
                {
                    bases.insert(base.to_owned());
                }
            }
        }

        let complete: BTreeSet<String> = bases
            .into_iter()
            .filter(|base| {
                SKYBOX_CUBE_SUFFIXES
                    .iter()
                    .all(|suf| sky_vmts.contains(&format!("{base}{suf}")))
            })
            .collect();

        let mut list: Vec<String> = complete
            .iter()
            .filter(|name| {
                if let Some(ldr) = strip_hdr_suffix(name) {
                    !complete.contains(&ldr)
                } else {
                    true
                }
            })
            .cloned()
            .collect();

        list.sort_by(|a, b| {
            (!self.is_custom_skybox(a))
                .cmp(&!self.is_custom_skybox(b))
                .then_with(|| skybox_rank(a).cmp(&skybox_rank(b)))
                .then_with(|| a.cmp(b))
        });
        list
    }

    /// Returns `true` when `skyname` originates from a mounted custom root or loose directory
    /// rather than stock Empires/HL2 VPK archives (for UI `CUSTOM` skybox badges).
    pub fn is_custom_skybox(&self, skyname: &str) -> bool {
        let clean = skyname
            .trim()
            .replace('\\', "/")
            .trim_matches('/')
            .to_ascii_lowercase();
        if clean.is_empty() || clean.contains('/') {
            return false;
        }
        let rel = format!("materials/skybox/{clean}ft.vmt");
        is_safe_rel_asset_path(&rel) && self.is_custom_asset(&rel)
    }

    /// Loads and decodes all 6 faces of Source skybox `skyname` into a uniform square RGBA8 cubemap.
    ///
    /// Automatically honors half-height (`scale 1 2` / `2:1`) Source side faces by mapping the
    /// upper hemisphere to `[0..face_size/2)` and clamping the lower hemisphere to the horizon row.
    pub fn load_skybox_cubemap(&self, skyname: &str) -> Result<DecodedSkybox, AssetError> {
        let clean = skyname
            .trim()
            .replace('\\', "/")
            .trim_matches('/')
            .to_ascii_lowercase();
        if clean.is_empty()
            || clean.contains('/')
            || !is_safe_rel_asset_path(&format!("materials/skybox/{clean}ft.vmt"))
        {
            return Err(AssetError::InvalidFormat(format!(
                "invalid skyname `{skyname}`"
            )));
        }

        let mut raw_faces: Vec<(u32, u32, Vec<u8>, bool)> = Vec::with_capacity(6);
        let mut max_dim = MIN_SKYBOX_FACE_PX;
        for (idx, suf) in SKYBOX_CUBE_SUFFIXES.iter().enumerate() {
            let mat = format!("skybox/{clean}{suf}");
            let vmt_text = self.read_vmt(&mat)?;
            let hints = self.read_vmt_hints(&mat)?;
            let tex_path = hints
                .basetexture
                .or(hints.basetexture2)
                .filter(|t| self.has_asset(&format!("materials/{t}.vtf")))
                .or_else(|| parse_vmt_hdrbasetexture(&vmt_text))
                .unwrap_or_else(|| mat.clone());
            let vtf_bytes = self.read_asset_bytes(&format!("materials/{tex_path}.vtf"))?;
            let img = decode_vtf_rgba8(&vtf_bytes).map_err(AssetError::InvalidFormat)?;
            let is_side = matches!(idx, 0 | 1 | 4 | 5);
            let half_height =
                is_side && (parse_vmt_sky_half_height(&vmt_text) || img.width == img.height * 2);
            max_dim = max_dim.max(img.width).max(img.height);
            raw_faces.push((img.width, img.height, img.rgba8, half_height));
        }

        let face_size = max_dim.clamp(MIN_SKYBOX_FACE_PX, MAX_SKYBOX_FACE_PX);
        let mut iter = raw_faces
            .into_iter()
            .map(|(w, h, rgba, half_h)| resample_skybox_face(&rgba, w, h, face_size, half_h));
        let faces_rgba8 = [
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
        ];

        Ok(DecodedSkybox {
            skyname: clean,
            face_size,
            faces_rgba8,
        })
    }
}

fn strip_hdr_suffix(name: &str) -> Option<String> {
    if let Some(stem) = name.strip_suffix("_hdr_") {
        Some(format!("{stem}_"))
    } else {
        name.strip_suffix("_hdr").map(str::to_owned)
    }
}

fn skybox_rank(name: &str) -> u8 {
    if name.starts_with("empsky_") {
        0
    } else if name.starts_with("sky1")
        || name.starts_with("sky2")
        || name.starts_with("sky9")
        || name.starts_with("cloudy_")
    {
        1
    } else if name.starts_with("sky_day") {
        2
    } else {
        3
    }
}

/// Resamples a decoded RGBA8 skybox face into a square `dst_size × dst_size` RGBA8 buffer with
/// bilinear interpolation. When `half_height` is `true`, `[0..dst_size/2)` covers the full source
/// image and `[dst_size/2..dst_size)` clamps to the source bottom (horizon) row.
pub(crate) fn resample_skybox_face(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_size: u32,
    half_height: bool,
) -> Vec<u8> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let ds = dst_size.max(1) as usize;
    if !half_height && sw == ds && sh == ds && src.len() >= ds * ds * 4 {
        return src[..ds * ds * 4].to_vec();
    }

    let mut out = vec![0u8; ds * ds * 4];
    let sw_max = (sw - 1) as f32;
    let sh_max = (sh - 1) as f32;
    let ds_f = ds as f32;

    for dy in 0..ds {
        let v_norm = (dy as f32 + 0.5) / ds_f;
        let v_src = if half_height {
            (v_norm * 2.0).clamp(0.0, 1.0)
        } else {
            v_norm.clamp(0.0, 1.0)
        };
        let fy = (v_src * sh as f32 - 0.5).clamp(0.0, sh_max);
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;

        for dx in 0..ds {
            let u_norm = (dx as f32 + 0.5) / ds_f;
            let fx = (u_norm * sw as f32 - 0.5).clamp(0.0, sw_max);
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let dst_i = (dy * ds + dx) * 4;
            for c in 0..4 {
                let c00 = f32::from(src.get(i00 + c).copied().unwrap_or(0));
                let c10 = f32::from(src.get(i10 + c).copied().unwrap_or(0));
                let c01 = f32::from(src.get(i01 + c).copied().unwrap_or(0));
                let c11 = f32::from(src.get(i11 + c).copied().unwrap_or(0));
                let top = c00 + (c10 - c00) * tx;
                let bot = c01 + (c11 - c01) * tx;
                let val = top + (bot - top) * ty;
                out[dst_i + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_height_resampler_clamps_lower_hemisphere_to_horizon_row() {
        // 2x2 source: top row = sky blue (20, 80, 220), bottom row = horizon tan (210, 180, 120).
        let src = vec![
            20, 80, 220, 255, 20, 80, 220, 255, // row 0
            210, 180, 120, 255, 210, 180, 120, 255, // row 1 (horizon)
        ];
        let out = resample_skybox_face(&src, 2, 2, 8, true);
        assert_eq!(out.len(), 8 * 8 * 4);
        // Row 0 (top) must be blue; rows 4..8 (lower hemisphere) must clamp to horizon tan.
        assert_eq!(&out[0..3], &[20, 80, 220]);
        for y in 4..8 {
            let px = (y * 8 + 3) * 4;
            assert_eq!(&out[px..px + 3], &[210, 180, 120]);
        }
    }

    #[test]
    fn parses_basetexturetransform_half_height_and_strips_hdr_suffix() {
        let vmt = "\"UnlitGeneric\" {\n \"$basetexturetransform \" \"center 0 0 scale 1 2 rotate 0 translate 0 0\"\n}";
        assert!(parse_vmt_sky_half_height(vmt));
        assert!(!parse_vmt_sky_half_height(
            "\"UnlitGeneric\" { \"$basetexture\" \"skybox/empsky_day1ft\" }"
        ));
        assert_eq!(
            strip_hdr_suffix("sky_day01_01_hdr").as_deref(),
            Some("sky_day01_01")
        );
        assert_eq!(
            strip_hdr_suffix("empsky_day3_hdr_").as_deref(),
            Some("empsky_day3_")
        );
        assert_eq!(strip_hdr_suffix("empsky_day1"), None);
    }
}
