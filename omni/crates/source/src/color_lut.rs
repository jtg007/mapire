//! Procedural 32x32x32 `.raw` 3D color-correction LUT generator for Source SDK 2013
//! `color_correction` / `color_correction_volume` entities.
//!
//! Pure deterministic `f64` math with zero stdlib float trig (`98,304` exact output bytes,
//! index layout `((b * 32 + g) * 32 + r) * 3`).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::vpk::AssetError;

/// Source Engine 3D color-correction lookup cube dimension (`32 x 32 x 32`).
pub const COLOR_LUT_DIM: usize = 32;
/// Exact byte size of a Source Engine `.raw` color-correction LUT (`32^3 * 3 = 98,304`).
pub const COLOR_LUT_BYTES: usize = COLOR_LUT_DIM * COLOR_LUT_DIM * COLOR_LUT_DIM * 3;

/// Built-in artistic grading presets tailored for Empires battlefields and dynamic phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorLutPreset {
    /// Exact identity LUT (no color shift).
    #[default]
    Neutral,
    /// Warm sun-drenched desert highlights with golden midtones and crisp shadows.
    SolDesert,
    /// Deep indigo shadow lift with cool twilight contrast.
    UmbraIndigo,
    /// Overcast slate-cyan storm atmosphere with steel-blue shadows.
    HydroStorm,
    /// Rich Art-Deco amber/gold highlights and deep warm obsidian shadows.
    GoldVault,
    /// High-tension crimson overdrive alert tint with punchy contrast.
    OverdriveCrimson,
    /// Glacial blue-white highlights and crisp alpine steel midtones.
    AlpineSteel,
}

/// Parameters controlling procedural 3D LUT generation.
///
/// Any `Some(...)` override replaces the preset's corresponding grading component while preserving
/// all other preset characteristics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ColorLutParams {
    #[serde(default)]
    pub preset: ColorLutPreset,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint_rgb: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift_rgb: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_rgb: Option<[f64; 3]>,
}

impl ColorLutParams {
    /// Create parameters initialized to `preset` with no manual overrides.
    pub fn from_preset(preset: ColorLutPreset) -> Self {
        Self {
            preset,
            ..Self::default()
        }
    }
}

/// Output metadata returned by [`write_color_lut`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorLutWriteResult {
    pub file_path: PathBuf,
    /// Relative Source game path (`materials/correction/<name>.raw`) ready for `color_correction.filename`.
    pub game_rel_path: String,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy)]
struct GradeCurve {
    tint_rgb: [f64; 3],
    contrast: f64,
    saturation: f64,
    gamma: f64,
    lift_rgb: [f64; 3],
    gain_rgb: [f64; 3],
}

fn preset_curve(preset: ColorLutPreset) -> GradeCurve {
    match preset {
        ColorLutPreset::Neutral => GradeCurve {
            tint_rgb: [1.0, 1.0, 1.0],
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            lift_rgb: [0.0, 0.0, 0.0],
            gain_rgb: [1.0, 1.0, 1.0],
        },
        ColorLutPreset::SolDesert => GradeCurve {
            tint_rgb: [1.06, 1.00, 0.88],
            contrast: 1.08,
            saturation: 1.12,
            gamma: 1.02,
            lift_rgb: [0.02, 0.01, -0.01],
            gain_rgb: [1.05, 1.01, 0.94],
        },
        ColorLutPreset::UmbraIndigo => GradeCurve {
            tint_rgb: [0.91, 0.94, 1.12],
            contrast: 1.14,
            saturation: 0.92,
            gamma: 0.93,
            lift_rgb: [0.015, 0.012, 0.055],
            gain_rgb: [0.95, 0.97, 1.06],
        },
        ColorLutPreset::HydroStorm => GradeCurve {
            tint_rgb: [0.89, 1.00, 1.08],
            contrast: 1.10,
            saturation: 0.82,
            gamma: 0.96,
            lift_rgb: [-0.01, 0.015, 0.03],
            gain_rgb: [0.94, 1.00, 1.04],
        },
        ColorLutPreset::GoldVault => GradeCurve {
            tint_rgb: [1.08, 0.99, 0.82],
            contrast: 1.16,
            saturation: 1.08,
            gamma: 0.98,
            lift_rgb: [0.01, 0.005, -0.015],
            gain_rgb: [1.08, 1.02, 0.89],
        },
        ColorLutPreset::OverdriveCrimson => GradeCurve {
            tint_rgb: [1.14, 0.88, 0.85],
            contrast: 1.22,
            saturation: 1.15,
            gamma: 0.95,
            lift_rgb: [0.035, -0.01, -0.01],
            gain_rgb: [1.10, 0.92, 0.90],
        },
        ColorLutPreset::AlpineSteel => GradeCurve {
            tint_rgb: [0.94, 1.00, 1.08],
            contrast: 1.07,
            saturation: 0.90,
            gamma: 1.03,
            lift_rgb: [0.0, 0.01, 0.025],
            gain_rgb: [0.98, 1.01, 1.05],
        },
    }
}

fn sanitize_finite(v: f64, fallback: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn sanitize_rgb(rgb: [f64; 3], fallback: [f64; 3], lo: f64, hi: f64) -> [f64; 3] {
    [
        sanitize_finite(rgb[0], fallback[0], lo, hi),
        sanitize_finite(rgb[1], fallback[1], lo, hi),
        sanitize_finite(rgb[2], fallback[2], lo, hi),
    ]
}

fn resolve_curve(params: &ColorLutParams) -> GradeCurve {
    let base = preset_curve(params.preset);
    GradeCurve {
        tint_rgb: params
            .tint_rgb
            .map_or(base.tint_rgb, |v| sanitize_rgb(v, base.tint_rgb, 0.0, 4.0)),
        contrast: params.contrast.map_or(base.contrast, |v| {
            sanitize_finite(v, base.contrast, 0.0, 4.0)
        }),
        saturation: params.saturation.map_or(base.saturation, |v| {
            sanitize_finite(v, base.saturation, 0.0, 4.0)
        }),
        gamma: params
            .gamma
            .map_or(base.gamma, |v| sanitize_finite(v, base.gamma, 0.1, 10.0)),
        lift_rgb: params
            .lift_rgb
            .map_or(base.lift_rgb, |v| sanitize_rgb(v, base.lift_rgb, -1.0, 1.0)),
        gain_rgb: params
            .gain_rgb
            .map_or(base.gain_rgb, |v| sanitize_rgb(v, base.gain_rgb, 0.0, 4.0)),
    }
}

/// Generate a deterministic `98,304`-byte (`32 x 32 x 32 x 3`) Source `.raw` color-correction LUT.
///
/// Layout: `idx = ((b * 32 + g) * 32 + r) * 3` (R fastest, B slowest).
pub fn generate_color_lut_bytes(params: &ColorLutParams) -> Vec<u8> {
    let curve = resolve_curve(params);
    let inv_gamma = 1.0 / curve.gamma;
    let apply_gamma = (curve.gamma - 1.0).abs() > 1e-9;
    let inv_max = 1.0 / (COLOR_LUT_DIM - 1) as f64;

    let mut out = vec![0u8; COLOR_LUT_BYTES];
    for b in 0..COLOR_LUT_DIM {
        let bf = b as f64 * inv_max;
        for g in 0..COLOR_LUT_DIM {
            let gf = g as f64 * inv_max;
            for r in 0..COLOR_LUT_DIM {
                let rf = r as f64 * inv_max;

                let mut ch = [
                    (rf * curve.gain_rgb[0] + curve.lift_rgb[0]).clamp(0.0, 1.0),
                    (gf * curve.gain_rgb[1] + curve.lift_rgb[1]).clamp(0.0, 1.0),
                    (bf * curve.gain_rgb[2] + curve.lift_rgb[2]).clamp(0.0, 1.0),
                ];

                if apply_gamma {
                    for c in &mut ch {
                        *c = c.powf(inv_gamma).clamp(0.0, 1.0);
                    }
                }

                for c in &mut ch {
                    *c = ((*c - 0.5) * curve.contrast + 0.5).clamp(0.0, 1.0);
                }

                let luma = 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
                for (i, c) in ch.iter_mut().enumerate() {
                    let sat = (luma + (*c - luma) * curve.saturation).clamp(0.0, 1.0);
                    *c = (sat * curve.tint_rgb[i]).clamp(0.0, 1.0);
                }

                let idx = ((b * COLOR_LUT_DIM + g) * COLOR_LUT_DIM + r) * 3;
                out[idx] = (ch[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                out[idx + 1] = (ch[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                out[idx + 2] = (ch[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Generate and atomically write `<asset_root>/materials/correction/<name>.raw`.
pub fn write_color_lut(
    asset_root: &Path,
    lut_name: &str,
    params: &ColorLutParams,
) -> Result<ColorLutWriteResult, AssetError> {
    let clean = sanitize_lut_name(lut_name)?;
    let bytes = generate_color_lut_bytes(params);
    let game_rel_path = format!("materials/correction/{clean}.raw");
    let file_path = asset_root
        .join("materials")
        .join("correction")
        .join(format!("{clean}.raw"));
    if let Some(parent) = file_path.parent() {
        fs::create_dir_all(parent)?;
    }
    atomic_write_bytes(&file_path, &bytes)?;
    Ok(ColorLutWriteResult {
        file_path,
        game_rel_path,
        byte_len: bytes.len(),
    })
}

fn sanitize_lut_name(raw: &str) -> Result<String, AssetError> {
    let trimmed = raw.trim().replace('\\', "/");
    let base = trimmed
        .rsplit('/')
        .next()
        .unwrap_or(&trimmed)
        .to_ascii_lowercase();
    let stem = base.strip_suffix(".raw").unwrap_or(&base);
    let clean: String = stem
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
            "invalid color-correction LUT name `{raw}`"
        )));
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_preset_is_exact_identity_and_98304_bytes() {
        let lut = generate_color_lut_bytes(&ColorLutParams::from_preset(ColorLutPreset::Neutral));
        assert_eq!(lut.len(), COLOR_LUT_BYTES);
        assert_eq!(lut.len(), 98_304);
        // Corner (0,0,0) -> (0,0,0), corner (31,31,31) -> (255,255,255)
        assert_eq!(&lut[0..3], &[0, 0, 0]);
        let max_idx = ((31 * 32 + 31) * 32 + 31) * 3;
        assert_eq!(&lut[max_idx..max_idx + 3], &[255, 255, 255]);
        // Pure red axis (r=31, g=0, b=0) -> (255, 0, 0)
        let red_idx = 31 * 3;
        assert_eq!(&lut[red_idx..red_idx + 3], &[255, 0, 0]);
        // Pure blue axis (r=0, g=0, b=31) -> (0, 0, 255)
        let blue_idx = (31 * 32 * 32) * 3;
        assert_eq!(&lut[blue_idx..blue_idx + 3], &[0, 0, 255]);
    }

    #[test]
    fn presets_produce_distinct_deterministic_luts_and_atomic_write() {
        let all = [
            ColorLutPreset::Neutral,
            ColorLutPreset::SolDesert,
            ColorLutPreset::UmbraIndigo,
            ColorLutPreset::HydroStorm,
            ColorLutPreset::GoldVault,
            ColorLutPreset::OverdriveCrimson,
            ColorLutPreset::AlpineSteel,
        ];
        let mid_idx = ((16 * 32 + 16) * 32 + 16) * 3;
        let neutral =
            generate_color_lut_bytes(&ColorLutParams::from_preset(ColorLutPreset::Neutral));

        for preset in all {
            let a = generate_color_lut_bytes(&ColorLutParams::from_preset(preset));
            let b = generate_color_lut_bytes(&ColorLutParams::from_preset(preset));
            assert_eq!(a, b, "determinism failed for {preset:?}");
            assert_eq!(a.len(), COLOR_LUT_BYTES);
            if preset != ColorLutPreset::Neutral {
                assert_ne!(a, neutral, "{preset:?} must differ from Neutral");
            }
        }

        // OverdriveCrimson should bias mid-gray toward red over blue.
        let crimson = generate_color_lut_bytes(&ColorLutParams::from_preset(
            ColorLutPreset::OverdriveCrimson,
        ));
        assert!(crimson[mid_idx] > crimson[mid_idx + 2]);

        // Test override + atomic file write.
        let tmp = std::env::temp_dir().join(format!("omni_color_lut_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let params = ColorLutParams {
            preset: ColorLutPreset::GoldVault,
            saturation: Some(0.0),
            ..Default::default()
        };
        let res = write_color_lut(&tmp, "vault_phase_1.raw", &params).expect("write lut");
        assert_eq!(res.game_rel_path, "materials/correction/vault_phase_1.raw");
        assert_eq!(res.byte_len, 98_304);
        assert!(res.file_path.is_file());
        let on_disk = fs::read(&res.file_path).expect("read lut");
        assert_eq!(on_disk.len(), 98_304);
        let _ = fs::remove_dir_all(&tmp);
    }
}
