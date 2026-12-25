//! Loads materials the way they look as a decal or overlay on a surface: modulating shaders are
//! converted to an alpha-blended picture and the natural world size is resolved.

use crate::vmt::{DecodedTexture, MaterialLibrary};
use crate::vmt_parse::{
    normalize_material_ref, parse_vmt_include, split_vmt_kv, strip_vmt_comment,
};
use crate::vpk::AssetError;

/// Decal-ready texture plus its natural size in Hammer Units (`pixels * $decalscale`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedDecal {
    pub texture: DecodedTexture,
    pub size_hu: [f64; 2],
    /// `true` when the material sets `$decalscale` itself.
    pub has_own_scale: bool,
}

/// How a shader combines its texture with the surface below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecalBlend {
    /// Uses the alpha channel when the material asks for transparency, else covers fully.
    Alpha,
    /// `DecalModulate`: `surface * texture * 2`.
    ModulateTwice,
    /// `Modulate`: `surface * texture`.
    Modulate,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct DecalKeys {
    shader: String,
    scale: Option<f64>,
    mod2x: bool,
    material: Option<String>,
    pos: Option<[u32; 2]>,
    size: Option<[u32; 2]>,
}

impl MaterialLibrary {
    /// Loads `material` for use on an `info_overlay` or `infodecal`.
    pub fn load_decal(&self, material: &str) -> Result<DecodedDecal, AssetError> {
        let norm = normalize_material_ref(material);
        let keys = self.decal_keys(&norm)?;
        let (mut texture, mut scale) = if keys.shader == "subrect" {
            let sheet = keys.material.as_deref().ok_or_else(|| {
                AssetError::InvalidFormat(format!("Subrect VMT `{norm}` has no `$Material`"))
            })?;
            let sheet_keys = self.decal_keys(sheet)?;
            let full = self.load_decal_pixels(sheet, &sheet_keys)?;
            let cropped = crop(&full, keys.pos.unwrap_or([0, 0]), keys.size);
            (cropped, keys.scale.or(sheet_keys.scale))
        } else {
            (self.load_decal_pixels(&norm, &keys)?, keys.scale)
        };
        texture.material = norm;
        let has_own_scale = scale.is_some();
        let scale = scale.take().unwrap_or(1.0);
        Ok(DecodedDecal {
            size_hu: [
                f64::from(texture.width) * scale,
                f64::from(texture.height) * scale,
            ],
            texture,
            has_own_scale,
        })
    }

    fn load_decal_pixels(
        &self,
        material: &str,
        keys: &DecalKeys,
    ) -> Result<DecodedTexture, AssetError> {
        let mut texture = self.load_rgba(material)?;
        let blend = match keys.shader.as_str() {
            "decalmodulate" => DecalBlend::ModulateTwice,
            "modulate" | "shadow" if keys.mod2x => DecalBlend::ModulateTwice,
            "modulate" | "shadow" => DecalBlend::Modulate,
            _ => DecalBlend::Alpha,
        };
        let hints = self.read_vmt_hints(material)?;
        convert_pixels(
            &mut texture.rgba8,
            blend,
            hints.translucent || hints.alpha_test,
        );
        Ok(texture)
    }

    /// Shader and decal keys, following `Patch` includes up to 4 hops (outer values win).
    fn decal_keys(&self, material: &str) -> Result<DecalKeys, AssetError> {
        let mut merged: Option<DecalKeys> = None;
        let mut next = material.to_owned();
        for _ in 0..5 {
            let text = self.read_vmt(&next)?;
            let keys = parse_decal_keys(&text);
            merged = Some(match merged {
                None => keys,
                Some(outer) => DecalKeys {
                    shader: keys.shader,
                    scale: outer.scale.or(keys.scale),
                    mod2x: outer.mod2x || keys.mod2x,
                    material: outer.material.or(keys.material),
                    pos: outer.pos.or(keys.pos),
                    size: outer.size.or(keys.size),
                },
            });
            match parse_vmt_include(&text) {
                Some(include) => next = include,
                None => break,
            }
        }
        Ok(merged.unwrap_or_default())
    }

    /// Material names that are meant for decals or overlays, judged by their folder and name.
    pub fn decal_materials(&self) -> Vec<String> {
        self.all_materials()
            .iter()
            .filter(|m| is_decal_material_name(m))
            .cloned()
            .collect()
    }
}

/// Returns `true` for names like `decals/...`, `overlays/...`, `signs/...` or `..._decal01`,
/// without the engine's internal helpers and model-only variants.
pub fn is_decal_material_name(material: &str) -> bool {
    const SKIPPED_ROOTS: [&str; 11] = [
        "models", "vgui", "effects", "editor", "debug", "engine", "dev", "sprites", "particle",
        "hud", "console",
    ];
    let norm = normalize_material_ref(material);
    let parts: Vec<&str> = norm.split('/').collect();
    let Some((name, folders)) = parts.split_last() else {
        return false;
    };
    if folders.first().is_some_and(|r| SKIPPED_ROOTS.contains(r)) || folders.contains(&"models") {
        return false;
    }
    if name.ends_with("_subrect") || name.contains("rendershadow") || *name == "simpleshadow" {
        return false;
    }
    let decal_folder = folders
        .iter()
        .any(|f| matches!(*f, "decals" | "overlays" | "signs" | "decal" | "overlay"));
    if decal_folder {
        return !(name.ends_with("model") || name.starts_with("rendermodel"));
    }
    name.contains("decal") || name.contains("overlay")
}

fn parse_decal_keys(text: &str) -> DecalKeys {
    let mut keys = DecalKeys::default();
    for raw in text.lines() {
        let line = strip_vmt_comment(raw).trim();
        if keys.shader.is_empty() {
            let shader = line.trim_matches(['"', '{', ' ', '\t']);
            if !shader.is_empty() {
                keys.shader = shader.to_ascii_lowercase();
            }
            continue;
        }
        let Some((key, value)) = split_vmt_kv(line) else {
            continue;
        };
        match key.to_ascii_lowercase().as_str() {
            "$decalscale" => {
                keys.scale = value
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0);
            }
            "$mod2x" => keys.mod2x = value.trim() == "1",
            "$material" => keys.material = Some(normalize_material_ref(&value)),
            "$pos" => keys.pos = parse_pair(&value),
            "$size" => keys.size = parse_pair(&value),
            _ => {}
        }
    }
    keys
}

fn parse_pair(raw: &str) -> Option<[u32; 2]> {
    let mut parts = raw
        .trim_matches(['[', ']', ' '])
        .split_whitespace()
        .map(|p| p.parse::<f64>().ok().map(|v| v.max(0.0) as u32));
    Some([parts.next()??, parts.next()??])
}

fn crop(full: &DecodedTexture, pos: [u32; 2], size: Option<[u32; 2]>) -> DecodedTexture {
    let x0 = pos[0].min(full.width.saturating_sub(1));
    let y0 = pos[1].min(full.height.saturating_sub(1));
    let [want_w, want_h] = size.unwrap_or([full.width, full.height]);
    let width = want_w.clamp(1, full.width - x0);
    let height = want_h.clamp(1, full.height - y0);
    let mut rgba8 = Vec::with_capacity((width * height * 4) as usize);
    for y in y0..y0 + height {
        let start = ((y * full.width + x0) * 4) as usize;
        rgba8.extend_from_slice(&full.rgba8[start..start + (width * 4) as usize]);
    }
    DecodedTexture {
        material: full.material.clone(),
        width,
        height,
        rgba8,
    }
}

/// Rewrites pixels so plain alpha blending looks like the original shader on a mid-gray surface.
fn convert_pixels(rgba: &mut [u8], blend: DecalBlend, uses_alpha: bool) {
    let gain = match blend {
        DecalBlend::Alpha => {
            if !uses_alpha {
                rgba.chunks_exact_mut(4).for_each(|px| px[3] = 255);
            }
            return;
        }
        DecalBlend::ModulateTwice => 2.0,
        DecalBlend::Modulate => 1.0,
    };
    for px in rgba.chunks_exact_mut(4) {
        let factor = [px[0], px[1], px[2]].map(|c| f32::from(c) / 255.0 * gain);
        let low = factor[0].min(factor[1]).min(factor[2]);
        let high = factor[0].max(factor[1]).max(factor[2]);
        let (color, alpha) = if low < 1.0 {
            // Solve `0.5 * (1 - alpha) + color * alpha == 0.5 * factor` per channel.
            let alpha = 1.0 - low;
            (factor.map(|f| 0.5 * (f - low) / alpha), alpha)
        } else {
            ([1.0; 3], (high - 1.0) * 0.5)
        };
        // Texture compression leaves neutral areas a few steps off gray; keep them invisible.
        let alpha = if alpha < 0.03 { 0.0 } else { alpha };
        for (out, c) in px.iter_mut().zip(color) {
            *out = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        px[3] = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_filtered_without_reading_files() {
        for yes in [
            "decals/blood1",
            "overlays/darkedge",
            "common/overlays/bloodstain01",
            "johnshandy/signs/sign_ad_gofood01",
            "metal/metalvent014a_decal",
            "nature/terrain/road01a_overlay",
        ] {
            assert!(is_decal_material_name(yes), "{yes}");
        }
        for no in [
            "decals/blood1_subrect",
            "decals/bigshot1model",
            "models/props/sign_decal",
            "effects/stealth_overlay",
            "nature/grass",
            "common/models/highwaysign01_diffuse001",
        ] {
            assert!(!is_decal_material_name(no), "{no}");
        }
    }

    #[test]
    fn decal_keys_read_scale_and_subrect() {
        let keys = parse_decal_keys(
            "// comment\n\"Subrect\"\n{\n \"$Material\" \"Decals/decals_lit\"\n \"$Pos\" \"256 128\"\n \"$Size\" \"64 32\"\n \"$decalscale\" 0.25 // small\n}",
        );
        assert_eq!(keys.shader, "subrect");
        assert_eq!(keys.material.as_deref(), Some("decals/decals_lit"));
        assert_eq!((keys.pos, keys.size), (Some([256, 128]), Some([64, 32])));
        assert_eq!(keys.scale, Some(0.25));
    }

    #[test]
    fn modulate_becomes_transparent_on_gray_and_dark_on_black() {
        let mut px = [
            128, 128, 128, 255, 0, 0, 0, 0, 102, 5, 5, 0, 255, 255, 255, 0,
        ];
        convert_pixels(&mut px, DecalBlend::ModulateTwice, false);
        assert_eq!(px[3], 0, "neutral gray leaves the surface untouched");
        assert_eq!(&px[4..8], &[0, 0, 0, 255]);
        assert!(
            px[8] > 90 && px[9] == 0 && px[11] > 230,
            "dark red stays red"
        );
        assert_eq!(&px[12..16], &[255, 255, 255, 128]);
    }

    #[test]
    fn opaque_materials_ignore_their_alpha_channel() {
        let mut px = [10, 20, 30, 0];
        convert_pixels(&mut px, DecalBlend::Alpha, false);
        assert_eq!(px, [10, 20, 30, 255]);
        let mut px = [10, 20, 30, 40];
        convert_pixels(&mut px, DecalBlend::Alpha, true);
        assert_eq!(px, [10, 20, 30, 40]);
    }

    #[test]
    fn crop_stays_inside_the_sheet() {
        let full = DecodedTexture {
            material: "s".into(),
            width: 4,
            height: 2,
            rgba8: (0..32).collect(),
        };
        let part = crop(&full, [2, 1], Some([10, 10]));
        assert_eq!((part.width, part.height), (2, 1));
        assert_eq!(part.rgba8, (24..32).collect::<Vec<u8>>());
    }
}
