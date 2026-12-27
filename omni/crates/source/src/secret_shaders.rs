//! Procedural zero-edict animated VMT + VTF shader pack generator for Source SDK 2013.
//!
//! Generates `_v1`-versioned materials under `<asset_root>/materials/custom/<namespace>/`
//! using purely isotropic/radial/diagonal patterns (never horizontal rock strata) and `glam`
//! `libm`-backed angle math (zero stdlib float trig).

use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use glam::DVec2;
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::vpk::AssetError;
use crate::vtf_frames::encode_vtf_72_rgba8_frames;
use crate::vtf_write::encode_vtf_72_rgba8;

const SHADER_TEX_DIM: u32 = 128;
const STATUS_STRIP_W: u32 = 128;
const STATUS_STRIP_H: u32 = 64;

/// Supported zero-edict procedural animated Source shader archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretShaderKind {
    /// `UnlitGeneric` glowing chevron conduit with `TextureScroll` + `MaterialModify`.
    EnergyConduitScroll,
    /// `Refract` radial-ripple veil normal map with `TextureScroll` and `$nocull 1`.
    PortalRefractVeil,
    /// `$forcecheap 1` scrolling flood/rapids `Water` with procedural foam & ripple normal VTFs.
    CheapFloodWater,
    /// Multi-frame `UnlitGeneric` segmented LED status strip with `ToggleTexture` proxy.
    StatusStripToggle,
}

/// Specification for generating one versioned custom animated shader pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecretShaderSpec {
    pub namespace: String,
    pub name: String,
    pub kind: SecretShaderKind,
    pub primary_rgb: [u8; 3],
    pub secondary_rgb: [u8; 3],
    #[serde(default = "default_scroll_rate")]
    pub scroll_rate: f64,
    #[serde(default)]
    pub scroll_angle: f64,
    #[serde(default = "default_frame_count")]
    pub frame_count: u16,
}

fn default_scroll_rate() -> f64 {
    0.35
}

fn default_frame_count() -> u16 {
    8
}

/// Output paths and Source material reference produced by [`write_secret_shader`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretShaderWriteResult {
    /// Material name for VMF faces / `material_modify_control` (e.g. `custom/my_map/conduit_v1`).
    pub material_name: String,
    pub vmt_path: PathBuf,
    pub vtf_paths: Vec<PathBuf>,
}

/// Generate and atomically write `_v1`-versioned VMT and VTF files for `spec` under
/// `<asset_root>/materials/custom/<namespace>/`.
pub fn write_secret_shader(
    asset_root: &Path,
    spec: &SecretShaderSpec,
) -> Result<SecretShaderWriteResult, AssetError> {
    let ns = sanitize_segment(&spec.namespace, "namespace")?;
    let base_name = strip_version_suffix(&sanitize_segment(&spec.name, "name")?);
    let versioned = format!("{base_name}_v1");
    let mat_rel_dir = format!("custom/{ns}");
    let material_name = format!("{mat_rel_dir}/{versioned}");
    let out_dir = asset_root.join("materials").join("custom").join(&ns);
    fs::create_dir_all(&out_dir)?;

    let rate = if spec.scroll_rate.is_finite() {
        spec.scroll_rate.clamp(-32.0, 32.0)
    } else {
        0.35
    };
    let angle = if spec.scroll_angle.is_finite() {
        spec.scroll_angle.rem_euclid(360.0)
    } else {
        0.0
    };

    let mut vtf_paths = Vec::new();
    let vmt_text = match spec.kind {
        SecretShaderKind::EnergyConduitScroll => {
            let rgba =
                gen_energy_conduit_rgba8(SHADER_TEX_DIM, spec.primary_rgb, spec.secondary_rgb);
            let vtf = encode_vtf_72_rgba8(SHADER_TEX_DIM, SHADER_TEX_DIM, &rgba)
                .map_err(AssetError::InvalidFormat)?;
            let vtf_path = out_dir.join(format!("{versioned}.vtf"));
            atomic_write_bytes(&vtf_path, &vtf)?;
            vtf_paths.push(vtf_path);
            let [r, g, b] = rgb_norm_f64(spec.primary_rgb);
            format!(
                "\"UnlitGeneric\"\n\
                 {{\n\
                 \t\"$basetexture\"\t\t\"{material_name}\"\n\
                 \t\"$selfillum\"\t\t\"1\"\n\
                 \t\"$color2\"\t\t\"[{r:.3} {g:.3} {b:.3}]\"\n\
                 \t\"$surfaceprop\"\t\t\"glass\"\n\
                 \t\"Proxies\"\n\
                 \t{{\n\
                 \t\t\"TextureScroll\"\n\
                 \t\t{{\n\
                 \t\t\t\"texturescrollvar\"\t\"$basetexturetransform\"\n\
                 \t\t\t\"texturescrollrate\"\t\"{rate:.3}\"\n\
                 \t\t\t\"texturescrollangle\"\t\"{angle:.1}\"\n\
                 \t\t}}\n\
                 \t\t\"MaterialModify\"\n\
                 \t\t{{\n\
                 \t\t}}\n\
                 \t}}\n\
                 }}\n"
            )
        }
        SecretShaderKind::PortalRefractVeil => {
            let normal_stem = format!("{base_name}_normal_v1");
            let normal_rel = format!("{mat_rel_dir}/{normal_stem}");
            let normal_rgba = gen_radial_ripple_normal_rgba8(SHADER_TEX_DIM);
            let vtf = encode_vtf_72_rgba8(SHADER_TEX_DIM, SHADER_TEX_DIM, &normal_rgba)
                .map_err(AssetError::InvalidFormat)?;
            let vtf_path = out_dir.join(format!("{normal_stem}.vtf"));
            atomic_write_bytes(&vtf_path, &vtf)?;
            vtf_paths.push(vtf_path);
            let [r, g, b] = rgb_norm_f64(spec.primary_rgb);
            format!(
                "\"Refract\"\n\
                 {{\n\
                 \t\"$normalmap\"\t\t\"{normal_rel}\"\n\
                 \t\"$refractamount\"\t\"0.08\"\n\
                 \t\"$refracttint\"\t\t\"[{r:.3} {g:.3} {b:.3}]\"\n\
                 \t\"$bluramount\"\t\t\"1\"\n\
                 \t\"$nocull\"\t\t\"1\"\n\
                 \t\"$surfaceprop\"\t\t\"glass\"\n\
                 \t\"Proxies\"\n\
                 \t{{\n\
                 \t\t\"TextureScroll\"\n\
                 \t\t{{\n\
                 \t\t\t\"texturescrollvar\"\t\"$bumpTransform\"\n\
                 \t\t\t\"texturescrollrate\"\t\"{rate:.3}\"\n\
                 \t\t\t\"texturescrollangle\"\t\"{angle:.1}\"\n\
                 \t\t}}\n\
                 \t}}\n\
                 }}\n"
            )
        }
        SecretShaderKind::CheapFloodWater => {
            let normal_stem = format!("{base_name}_normal_v1");
            let normal_rel = format!("{mat_rel_dir}/{normal_stem}");
            let (diffuse_rgba, normal_rgba) =
                gen_cheap_water_pair_rgba8(SHADER_TEX_DIM, spec.primary_rgb, spec.secondary_rgb);
            let diff_vtf = encode_vtf_72_rgba8(SHADER_TEX_DIM, SHADER_TEX_DIM, &diffuse_rgba)
                .map_err(AssetError::InvalidFormat)?;
            let norm_vtf = encode_vtf_72_rgba8(SHADER_TEX_DIM, SHADER_TEX_DIM, &normal_rgba)
                .map_err(AssetError::InvalidFormat)?;
            let diff_path = out_dir.join(format!("{versioned}.vtf"));
            let norm_path = out_dir.join(format!("{normal_stem}.vtf"));
            atomic_write_bytes(&diff_path, &diff_vtf)?;
            atomic_write_bytes(&norm_path, &norm_vtf)?;
            vtf_paths.push(diff_path);
            vtf_paths.push(norm_path);
            let [r, g, b] = rgb_norm_f64(spec.secondary_rgb);
            let [fr, fg, fb] = spec.primary_rgb;
            format!(
                "\"Water\"\n\
                 {{\n\
                 \t\"$basetexture\"\t\t\t\"{material_name}\"\n\
                 \t\"$normalmap\"\t\t\t\"{normal_rel}\"\n\
                 \t\"$forcecheap\"\t\t\t\"1\"\n\
                 \t\"$cheapwaterstartdistance\"\t\"0\"\n\
                 \t\"$cheapwaterenddistance\"\t\"1\"\n\
                 \t\"$envmap\"\t\t\t\"env_cubemap\"\n\
                 \t\"$reflecttint\"\t\t\t\"[{r:.3} {g:.3} {b:.3}]\"\n\
                 \t\"$fogenable\"\t\t\t\"1\"\n\
                 \t\"$fogcolor\"\t\t\t\"{{{fr} {fg} {fb}}}\"\n\
                 \t\"$fogstart\"\t\t\t\"0\"\n\
                 \t\"$fogend\"\t\t\t\"256\"\n\
                 \t\"$surfaceprop\"\t\t\t\"water\"\n\
                 \t\"%compilewater\"\t\t\t\"1\"\n\
                 \t\"Proxies\"\n\
                 \t{{\n\
                 \t\t\"TextureScroll\"\n\
                 \t\t{{\n\
                 \t\t\t\"texturescrollvar\"\t\"$bumptransform\"\n\
                 \t\t\t\"texturescrollrate\"\t\"{rate:.3}\"\n\
                 \t\t\t\"texturescrollangle\"\t\"{angle:.1}\"\n\
                 \t\t}}\n\
                 \t}}\n\
                 }}\n"
            )
        }
        SecretShaderKind::StatusStripToggle => {
            let count = spec.frame_count.clamp(2, 32) as usize;
            let frames = gen_status_strip_frames(
                STATUS_STRIP_W,
                STATUS_STRIP_H,
                count,
                spec.primary_rgb,
                spec.secondary_rgb,
            );
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let vtf =
                encode_vtf_72_rgba8_frames(STATUS_STRIP_W, STATUS_STRIP_H, &refs, true, false)
                    .map_err(AssetError::InvalidFormat)?;
            let vtf_path = out_dir.join(format!("{versioned}.vtf"));
            atomic_write_bytes(&vtf_path, &vtf)?;
            vtf_paths.push(vtf_path);
            format!(
                "\"UnlitGeneric\"\n\
                 {{\n\
                 \t\"$basetexture\"\t\t\"{material_name}\"\n\
                 \t\"$selfillum\"\t\t\"1\"\n\
                 \t\"$surfaceprop\"\t\t\"metal\"\n\
                 \t\"Proxies\"\n\
                 \t{{\n\
                 \t\t\"ToggleTexture\"\n\
                 \t\t{{\n\
                 \t\t\t\"toggleTextureVar\"\t\t\"$basetexture\"\n\
                 \t\t\t\"toggleTextureFrameNumVar\"\t\"$frame\"\n\
                 \t\t\t\"toggleTextureShouldWrap\"\t\"0\"\n\
                 \t\t}}\n\
                 \t}}\n\
                 }}\n"
            )
        }
    };

    let vmt_path = out_dir.join(format!("{versioned}.vmt"));
    atomic_write_bytes(&vmt_path, vmt_text.as_bytes())?;

    Ok(SecretShaderWriteResult {
        material_name,
        vmt_path,
        vtf_paths,
    })
}

fn gen_energy_conduit_rgba8(dim: u32, primary: [u8; 3], secondary: [u8; 3]) -> Vec<u8> {
    let sz = dim as usize;
    let mut out = vec![0u8; sz * sz * 4];
    let inv = 1.0 / dim as f64;
    for y in 0..sz {
        let v = (y as f64 + 0.5) * inv;
        for x in 0..sz {
            let u = (x as f64 + 0.5) * inv;
            // Diagonal chevron bands (symmetric around u = 0.5, zero horizontal strata).
            let chevron = ((u - 0.5).abs() * 2.0 + v * 2.0).rem_euclid(1.0);
            let pulse = 0.5 + 0.5 * DVec2::from_angle(chevron * TAU).x;
            let band = pulse.powf(3.0);
            let edge_rail = if !(0.09..=0.91).contains(&u) {
                0.85
            } else {
                0.0
            };
            let mix = (band * 0.85 + edge_rail * 0.45).clamp(0.0, 1.0);
            let core_boost = if band > 0.82 {
                (band - 0.82) * 2.2
            } else {
                0.0
            };
            let idx = (y * sz + x) * 4;
            for c in 0..3 {
                let base = f64::from(secondary[c]) * (1.0 - mix) + f64::from(primary[c]) * mix;
                let lit = base + core_boost * 90.0;
                out[idx + c] = lit.round().clamp(0.0, 255.0) as u8;
            }
            out[idx + 3] = 255;
        }
    }
    out
}

fn gen_radial_ripple_normal_rgba8(dim: u32) -> Vec<u8> {
    let sz = dim as usize;
    let mut out = vec![0u8; sz * sz * 4];
    let inv = 1.0 / dim as f64;
    for y in 0..sz {
        let v = (y as f64 + 0.5) * inv;
        for x in 0..sz {
            let u = (x as f64 + 0.5) * inv;
            // Seamless periodic radial + diagonal interference ripples.
            let dx = u - 0.5;
            let dy = v - 0.5;
            let r = (dx * dx + dy * dy).sqrt().max(1e-5);
            let radial = DVec2::from_angle(r * TAU * 4.0);
            let diag1 = DVec2::from_angle((u + v) * TAU * 2.0);
            let diag2 = DVec2::from_angle((u - v) * TAU * 2.0);
            let nx = (dx / r) * radial.x * 0.42 + (diag1.x + diag2.x) * 0.16;
            let ny = (dy / r) * radial.x * 0.42 + (diag1.x - diag2.x) * 0.16;
            let nz = (1.0 - (nx * nx + ny * ny).min(0.85)).sqrt();
            let idx = (y * sz + x) * 4;
            out[idx] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[idx + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[idx + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[idx + 3] = 255;
        }
    }
    out
}

fn gen_cheap_water_pair_rgba8(
    dim: u32,
    deep_rgb: [u8; 3],
    foam_rgb: [u8; 3],
) -> (Vec<u8>, Vec<u8>) {
    let sz = dim as usize;
    let mut diffuse = vec![0u8; sz * sz * 4];
    let mut normal = vec![0u8; sz * sz * 4];
    let inv = 1.0 / dim as f64;
    // Four non-axial integer-periodic wave vectors so the texture tiles cleanly without horizontal strata.
    let waves: [(f64, f64, f64); 4] = [
        (2.0, 3.0, 0.35),
        (-3.0, 2.0, 0.30),
        (5.0, -3.0, 0.20),
        (-2.0, -5.0, 0.15),
    ];

    for y in 0..sz {
        let v = (y as f64 + 0.5) * inv;
        for x in 0..sz {
            let u = (x as f64 + 0.5) * inv;
            let mut h = 0.0;
            let mut dh_du = 0.0;
            let mut dh_dv = 0.0;
            for &(kx, ky, amp) in &waves {
                let cs = DVec2::from_angle((kx * u + ky * v) * TAU);
                h += amp * cs.y;
                dh_du += amp * kx * cs.x;
                dh_dv += amp * ky * cs.x;
            }
            let crest = ((h * 0.5 + 0.5).clamp(0.0, 1.0)).powf(2.4);
            let idx = (y * sz + x) * 4;
            for c in 0..3 {
                let col = f64::from(deep_rgb[c]) * (1.0 - crest) + f64::from(foam_rgb[c]) * crest;
                diffuse[idx + c] = col.round().clamp(0.0, 255.0) as u8;
            }
            diffuse[idx + 3] = 255;

            let nx = (-dh_du * 0.12).clamp(-0.65, 0.65);
            let ny = (-dh_dv * 0.12).clamp(-0.65, 0.65);
            let nz = (1.0 - (nx * nx + ny * ny).min(0.85)).sqrt();
            normal[idx] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal[idx + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal[idx + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }
    (diffuse, normal)
}

fn gen_status_strip_frames(
    w: u32,
    h: u32,
    frame_count: usize,
    lit_rgb: [u8; 3],
    unlit_rgb: [u8; 3],
) -> Vec<Vec<u8>> {
    let wu = w as usize;
    let hu = h as usize;
    let segments = frame_count.saturating_sub(1).max(1);
    let mut frames = Vec::with_capacity(frame_count);

    for f in 0..frame_count {
        let mut buf = vec![0u8; wu * hu * 4];
        for y in 0..hu {
            let border_y = y < 6 || y >= hu - 6;
            for x in 0..wu {
                let idx = (y * wu + x) * 4;
                if border_y || x < 4 || x >= wu - 4 {
                    buf[idx..idx + 4].copy_from_slice(&[24, 28, 34, 255]);
                    continue;
                }
                let inner_w = (wu - 8).max(1);
                let rel_x = x - 4;
                let seg_idx = (rel_x * segments) / inner_w;
                let seg_start = (seg_idx * inner_w) / segments;
                let seg_end = ((seg_idx + 1) * inner_w) / segments;
                let gap = rel_x == seg_start || rel_x + 1 >= seg_end;
                if gap {
                    buf[idx..idx + 4].copy_from_slice(&[18, 22, 26, 255]);
                } else if seg_idx < f {
                    let y_glow = 1.0 - ((y as f64 / hu as f64) - 0.5).abs() * 0.6;
                    for c in 0..3 {
                        buf[idx + c] =
                            (f64::from(lit_rgb[c]) * y_glow).round().clamp(0.0, 255.0) as u8;
                    }
                    buf[idx + 3] = 255;
                } else {
                    buf[idx..idx + 4].copy_from_slice(&[
                        unlit_rgb[0],
                        unlit_rgb[1],
                        unlit_rgb[2],
                        255,
                    ]);
                }
            }
        }
        frames.push(buf);
    }
    frames
}

fn rgb_norm_f64(rgb: [u8; 3]) -> [f64; 3] {
    [
        f64::from(rgb[0]) / 255.0,
        f64::from(rgb[1]) / 255.0,
        f64::from(rgb[2]) / 255.0,
    ]
}

fn sanitize_segment(raw: &str, label: &str) -> Result<String, AssetError> {
    let clean: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean = clean.trim_matches('_').to_owned();
    if clean.is_empty() {
        return Err(AssetError::InvalidFormat(format!(
            "invalid secret shader {label} `{raw}`"
        )));
    }
    Ok(clean)
}

fn strip_version_suffix(stem: &str) -> String {
    if let Some((prefix, digits)) = stem.rsplit_once("_v")
        && !prefix.is_empty()
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return prefix.to_owned();
    }
    stem.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsp_autopak_scan::extract_vmt_asset_refs;
    use crate::vtf::parse_vtf_header;

    #[test]
    fn generates_all_four_versioned_secret_shaders_with_valid_vmt_and_vtf() {
        let tmp = std::env::temp_dir().join(format!("omni_secret_shaders_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let cases = [
            (
                SecretShaderKind::EnergyConduitScroll,
                "conduit_gold",
                1usize,
                "TextureScroll",
                "MaterialModify",
            ),
            (
                SecretShaderKind::PortalRefractVeil,
                "portal_veil",
                1usize,
                "\"Refract\"",
                "$nocull",
            ),
            (
                SecretShaderKind::CheapFloodWater,
                "spillway_rapids",
                2usize,
                "$forcecheap",
                "$cheapwaterenddistance",
            ),
            (
                SecretShaderKind::StatusStripToggle,
                "reactor_gauge",
                1usize,
                "ToggleTexture",
                "$basetexture",
            ),
        ];

        for (kind, name, expected_vtfs, must_have_a, must_have_b) in cases {
            let spec = SecretShaderSpec {
                namespace: "vault_test".to_owned(),
                name: name.to_owned(),
                kind,
                primary_rgb: [255, 196, 48],
                secondary_rgb: [28, 42, 64],
                scroll_rate: 0.5,
                scroll_angle: 90.0,
                frame_count: 6,
            };
            let res = write_secret_shader(&tmp, &spec).expect("write shader");
            assert!(res.material_name.ends_with("_v1"));
            assert!(res.vmt_path.is_file());
            assert_eq!(res.vtf_paths.len(), expected_vtfs);

            let vmt = fs::read_to_string(&res.vmt_path).unwrap();
            assert!(vmt.contains(must_have_a), "{kind:?} missing {must_have_a}");
            assert!(vmt.contains(must_have_b), "{kind:?} missing {must_have_b}");

            // Every referenced texture in the VMT must exist on disk and decode as valid VTF 7.2.
            let (textures, _) = extract_vmt_asset_refs(&vmt);
            assert_eq!(textures.len(), expected_vtfs);
            for vtf_path in &res.vtf_paths {
                assert!(
                    vtf_path
                        .file_stem()
                        .unwrap()
                        .to_string_lossy()
                        .ends_with("_v1")
                );
                let bytes = fs::read(vtf_path).unwrap();
                let hdr = parse_vtf_header(&bytes).unwrap();
                assert_eq!((hdr.version_major, hdr.version_minor), (7, 2));
                if kind == SecretShaderKind::StatusStripToggle {
                    assert_eq!(hdr.frames, 6);
                }
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
