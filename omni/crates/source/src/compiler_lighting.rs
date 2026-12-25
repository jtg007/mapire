//! Selectable Source / VRAD++ baked lighting quality presets & zero-FPS-cost flag builder.
//!
//! All baked lighting methods emitted here produce 100% standard Source BSP v20 lightmaps
//! (`rgbe`) and static-prop vertex colors compatible with stock Empires 2.39 — zero client mods
//! and zero runtime FPS overhead (`-final`, `-ao`, `-softsun`, `-propambient`,
//! `-worldtextureshadows`, `-translucentshadows`, `-StaticPropLighting`, `-StaticPropPolys`,
//! `-TextureShadows`). VRAD++-only flags are automatically gated on `is_plusplus` so compiles
//! with stock Empires `vrad.exe` never fail.

use omni_map::LightmapQualityPreset;
use serde::{Deserialize, Serialize};

use crate::compiler::NativeCompileProfile;

/// Selectable offline baked lighting quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightingQualityPreset {
    /// Quick iteration lighting (no `-final`, no AO, no prop polygon shadows).
    Draft,
    /// Clean classic release (`-final`, static prop lighting/polys/texture shadows, subtle AO on `++`).
    Standard,
    /// Recommended zero-FPS AAA bake (`-final`, baked AO, soft sun penumbra, prop ambient cubes,
    /// world & translucent texture shadows, modern prop bounce on `vrad++`).
    AaaBaked,
    /// Maximum offline raytracing density (higher sky/soft/AO/prop ray counts; still 0 FPS cost).
    UltraCinematic,
}

impl LightingQualityPreset {
    pub const ALL: [Self; 4] = [
        Self::Draft,
        Self::Standard,
        Self::AaaBaked,
        Self::UltraCinematic,
    ];

    pub const fn default_for_profile(profile: NativeCompileProfile) -> Self {
        match profile {
            NativeCompileProfile::FinalLdrHdr => Self::AaaBaked,
            NativeCompileProfile::VbspOnly
            | NativeCompileProfile::Fast
            | NativeCompileProfile::CordonOnly => Self::Draft,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Standard => "standard",
            Self::AaaBaked => "aaa_baked",
            Self::UltraCinematic => "ultra_cinematic",
        }
    }
}

/// Static prop indirect/ambient bounce algorithm in `vrad++` (`-StaticPropIndirectMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropIndirectMode {
    /// `0`: Modern balanced prop bounce matching surrounding brush ambient (CS:GO style).
    Modern,
    /// `1`: Classic Source SDK 2013 / TF2 prop bounce (darker ambient term).
    #[default]
    Sdk2013,
    /// `2`: Bright Orange Box prop bounce.
    OrangeBox,
}

impl PropIndirectMode {
    pub const ALL: [Self; 3] = [Self::Modern, Self::Sdk2013, Self::OrangeBox];

    pub const fn cli_value(self) -> &'static str {
        match self {
            Self::Modern => "0",
            Self::Sdk2013 => "1",
            Self::OrangeBox => "2",
        }
    }
}

/// User-selectable baked lighting & adaptive lightmap options for native compilation.
///
/// Leaving `preset` and individual overrides at `None` preserves automatic profile defaults
/// (`Draft` for `Fast`/`CordonOnly`, `AaaBaked` for `FinalLdrHdr`, `KeepManual` lightmaps).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompileLightingOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<LightingQualityPreset>,
    pub lightmap_preset: LightmapQualityPreset,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_quality: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub static_prop_lighting: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ambient_occlusion: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ao_radius: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ao_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_sun_deg: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prop_ambient: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub world_texture_shadows: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translucent_shadows: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prop_indirect_mode: Option<PropIndirectMode>,
}

impl CompileLightingOptions {
    /// Creates options pinned to `preset` while keeping the chosen `lightmap_preset`.
    pub fn from_preset(
        preset: LightingQualityPreset,
        lightmap_preset: LightmapQualityPreset,
    ) -> Self {
        Self {
            preset: Some(preset),
            lightmap_preset,
            ..Self::default()
        }
    }

    /// Returns `true` when any individual per-feature override is active on top of the preset.
    pub fn has_overrides(&self) -> bool {
        self.final_quality.is_some()
            || self.static_prop_lighting.is_some()
            || self.ambient_occlusion.is_some()
            || self.ao_radius.is_some()
            || self.ao_scale.is_some()
            || self.soft_sun_deg.is_some()
            || self.prop_ambient.is_some()
            || self.world_texture_shadows.is_some()
            || self.translucent_shadows.is_some()
            || self.prop_indirect_mode.is_some()
    }

    /// Resolves all optional overrides against `preset` (or the default for `profile`).
    pub fn resolve(&self, profile: NativeCompileProfile) -> ResolvedLightingOptions {
        let preset = self
            .preset
            .unwrap_or_else(|| LightingQualityPreset::default_for_profile(profile));
        let mut base = ResolvedLightingOptions::for_preset(preset);
        if let Some(v) = self.final_quality {
            base.final_quality = v;
        }
        if let Some(v) = self.static_prop_lighting {
            base.static_prop_lighting = v;
        }
        if let Some(v) = self.ambient_occlusion {
            base.ambient_occlusion = v;
        }
        if let Some(v) = self.ao_radius {
            base.ao_radius = v.clamp(8, 256);
        }
        if let Some(v) = self.ao_scale
            && v.is_finite()
        {
            base.ao_scale = v.clamp(0.05, 2.0);
        }
        if let Some(v) = self.soft_sun_deg
            && v.is_finite()
        {
            base.soft_sun_deg = v.clamp(0.0, 15.0);
        }
        if let Some(v) = self.prop_ambient {
            base.prop_ambient = v;
        }
        if let Some(v) = self.world_texture_shadows {
            base.world_texture_shadows = v;
        }
        if let Some(v) = self.translucent_shadows {
            base.translucent_shadows = v;
        }
        if let Some(v) = self.prop_indirect_mode {
            base.prop_indirect_mode = v;
        }
        base
    }
}

/// Concrete resolved VRAD lighting switches ready for CLI flag generation & UI display.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedLightingOptions {
    pub preset: LightingQualityPreset,
    pub final_quality: bool,
    pub static_prop_lighting: bool,
    pub ambient_occlusion: bool,
    pub ao_radius: u32,
    pub ao_scale: f32,
    pub soft_sun_deg: f32,
    pub prop_ambient: bool,
    pub world_texture_shadows: bool,
    pub translucent_shadows: bool,
    pub prop_indirect_mode: PropIndirectMode,
    pub ultra_ray_boost: bool,
}

impl ResolvedLightingOptions {
    pub const fn for_preset(preset: LightingQualityPreset) -> Self {
        match preset {
            LightingQualityPreset::Draft => Self {
                preset,
                final_quality: false,
                static_prop_lighting: false,
                ambient_occlusion: false,
                ao_radius: 40,
                ao_scale: 0.50,
                soft_sun_deg: 0.0,
                prop_ambient: false,
                world_texture_shadows: false,
                translucent_shadows: false,
                prop_indirect_mode: PropIndirectMode::Sdk2013,
                ultra_ray_boost: false,
            },
            LightingQualityPreset::Standard => Self {
                preset,
                final_quality: true,
                static_prop_lighting: true,
                ambient_occlusion: true,
                ao_radius: 40,
                ao_scale: 0.35,
                soft_sun_deg: 0.0,
                prop_ambient: true,
                world_texture_shadows: false,
                translucent_shadows: false,
                prop_indirect_mode: PropIndirectMode::Sdk2013,
                ultra_ray_boost: false,
            },
            LightingQualityPreset::AaaBaked => Self {
                preset,
                final_quality: true,
                static_prop_lighting: true,
                ambient_occlusion: true,
                ao_radius: 48,
                ao_scale: 0.55,
                soft_sun_deg: 0.0,
                prop_ambient: true,
                world_texture_shadows: true,
                translucent_shadows: true,
                prop_indirect_mode: PropIndirectMode::Modern,
                ultra_ray_boost: false,
            },
            LightingQualityPreset::UltraCinematic => Self {
                preset,
                final_quality: true,
                static_prop_lighting: true,
                ambient_occlusion: true,
                ao_radius: 56,
                ao_scale: 0.70,
                soft_sun_deg: 0.0,
                prop_ambient: true,
                world_texture_shadows: true,
                translucent_shadows: true,
                prop_indirect_mode: PropIndirectMode::Modern,
                ultra_ray_boost: true,
            },
        }
    }

    /// Appends validated VRAD flags for `self` onto `args`, gating `vrad++`-only features on
    /// `is_plusplus` and skipping any flag explicitly overridden in `extra_vrad`.
    pub fn append_vrad_args(
        &self,
        args: &mut Vec<String>,
        profile: NativeCompileProfile,
        is_plusplus: bool,
        extra_vrad: &[String],
    ) {
        let has_extra = |flag: &str| extra_vrad.iter().any(|t| t.eq_ignore_ascii_case(flag));

        if self.final_quality && !has_extra("-final") && !has_extra("-fast") {
            args.push("-final".to_owned());
        }
        if self.static_prop_lighting {
            if !has_extra("-StaticPropPolys") {
                args.push("-StaticPropPolys".to_owned());
            }
            if !has_extra("-StaticPropLighting") {
                args.push("-StaticPropLighting".to_owned());
            }
            if !has_extra("-TextureShadows") && !has_extra("-notextureshadows") {
                args.push("-TextureShadows".to_owned());
            }
        }

        if is_plusplus {
            if !has_extra("-StaticPropIndirectMode") {
                args.push("-StaticPropIndirectMode".to_owned());
                args.push(self.prop_indirect_mode.cli_value().to_owned());
            }
            if self.ambient_occlusion && !has_extra("-ao") && !has_extra("-ambientocclusion") {
                args.push("-ao".to_owned());
                if !has_extra("-aoradius") {
                    args.push("-aoradius".to_owned());
                    args.push(self.ao_radius.to_string());
                }
                if !has_extra("-aoscale") {
                    args.push("-aoscale".to_owned());
                    args.push(format_compact_f32(self.ao_scale));
                }
            }
            if self.soft_sun_deg > 0.05 && !has_extra("-softsun") {
                args.push("-softsun".to_owned());
                args.push(format_compact_f32(self.soft_sun_deg));
            }
            if self.prop_ambient && !has_extra("-propambient") {
                args.push("-propambient".to_owned());
            }
            if self.world_texture_shadows
                && !has_extra("-worldtextureshadows")
                && !has_extra("-notextureshadows")
            {
                if !self.static_prop_lighting && !has_extra("-TextureShadows") {
                    args.push("-TextureShadows".to_owned());
                }
                args.push("-worldtextureshadows".to_owned());
            }
            if self.translucent_shadows
                && !has_extra("-translucentshadows")
                && !has_extra("-notextureshadows")
            {
                args.push("-translucentshadows".to_owned());
            }
            if self.ultra_ray_boost && self.final_quality && !has_extra("-fast") {
                for (flag, val) in [
                    ("-extrasky", "16"),
                    ("-extrasoft", "8"),
                    ("-StaticPropSampleScale", "8"),
                ] {
                    if !has_extra(flag) {
                        args.push(flag.to_owned());
                        args.push(val.to_owned());
                    }
                }
                if self.ambient_occlusion {
                    for (flag, val) in [("-aofacesamples", "128"), ("-aopropsamples", "48")] {
                        if !has_extra(flag) {
                            args.push(flag.to_owned());
                            args.push(val.to_owned());
                        }
                    }
                }
            }
        } else if matches!(
            profile,
            NativeCompileProfile::Fast | NativeCompileProfile::CordonOnly
        ) && !self.final_quality
            && !has_extra("-fast")
        {
            // Only pass `-fast` to legacy CPU `vrad.exe` when in draft lighting: GPU `vrad++`
            // runs full hemisphere sky lighting in ~1s whereas `vrad++ -fast` leaves black holes.
            args.push("-fast".to_owned());
        }
    }

    /// Lists requested `vrad++`-only features that had to be skipped because stock `vrad` is active.
    pub fn skipped_plusplus_features(&self, is_plusplus: bool) -> Vec<&'static str> {
        if is_plusplus {
            return Vec::new();
        }
        let mut skipped = Vec::new();
        if self.ambient_occlusion {
            skipped.push("-ao");
        }
        if self.soft_sun_deg > 0.05 {
            skipped.push("-softsun");
        }
        if self.prop_ambient {
            skipped.push("-propambient");
        }
        if self.world_texture_shadows {
            skipped.push("-worldtextureshadows");
        }
        if self.translucent_shadows {
            skipped.push("-translucentshadows");
        }
        if self.ultra_ray_boost && self.final_quality {
            skipped.push("-extrasoft");
            skipped.push("-StaticPropSampleScale");
        }
        skipped
    }
}

fn format_compact_f32(v: f32) -> String {
    let s = format!("{v:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aaa_baked_emits_full_zero_fps_vrad_plusplus_flags_and_falls_back_cleanly_on_stock() {
        let opts = CompileLightingOptions::from_preset(
            LightingQualityPreset::AaaBaked,
            LightmapQualityPreset::AaaBalanced,
        );
        let res = opts.resolve(NativeCompileProfile::FinalLdrHdr);

        let mut pp_args = Vec::new();
        res.append_vrad_args(&mut pp_args, NativeCompileProfile::FinalLdrHdr, true, &[]);
        for expected in [
            "-final",
            "-StaticPropPolys",
            "-StaticPropLighting",
            "-TextureShadows",
            "-StaticPropIndirectMode",
            "0",
            "-ao",
            "-aoradius",
            "48",
            "-aoscale",
            "0.55",
            "-propambient",
            "-worldtextureshadows",
            "-translucentshadows",
        ] {
            assert!(
                pp_args.iter().any(|a| a == expected),
                "missing `{expected}` in {pp_args:?}"
            );
        }
        // Default `soft_sun_deg == 0` preserves each map's authored `SunSpreadAngle`.
        assert!(!pp_args.iter().any(|a| a == "-softsun"));

        let mut stock_args = Vec::new();
        res.append_vrad_args(
            &mut stock_args,
            NativeCompileProfile::FinalLdrHdr,
            false,
            &[],
        );
        assert!(stock_args.contains(&"-final".to_owned()));
        assert!(stock_args.contains(&"-StaticPropLighting".to_owned()));
        assert!(stock_args.contains(&"-StaticPropPolys".to_owned()));
        assert!(stock_args.contains(&"-TextureShadows".to_owned()));
        for forbidden in [
            "-ao",
            "-aoradius",
            "-aoscale",
            "-softsun",
            "-propambient",
            "-worldtextureshadows",
            "-translucentshadows",
            "-StaticPropIndirectMode",
        ] {
            assert!(
                !stock_args.iter().any(|a| a == forbidden),
                "stock vrad must never receive `{forbidden}`: {stock_args:?}"
            );
        }
        assert!(!res.skipped_plusplus_features(false).is_empty());
        assert!(res.skipped_plusplus_features(true).is_empty());
    }

    #[test]
    fn custom_vrad_flags_override_preset_without_duplication() {
        let res = CompileLightingOptions {
            preset: Some(LightingQualityPreset::AaaBaked),
            soft_sun_deg: Some(2.0),
            ..CompileLightingOptions::default()
        }
        .resolve(NativeCompileProfile::FinalLdrHdr);
        let extra = vec!["-softsun".to_owned(), "4.5".to_owned()];
        let mut args = Vec::new();
        res.append_vrad_args(&mut args, NativeCompileProfile::FinalLdrHdr, true, &extra);
        assert!(!args.contains(&"-softsun".to_owned()));

        // UltraCinematic with final_quality=false or ambient_occlusion=false must gate boost flags.
        let no_final = CompileLightingOptions {
            preset: Some(LightingQualityPreset::UltraCinematic),
            final_quality: Some(false),
            ambient_occlusion: Some(false),
            ..CompileLightingOptions::default()
        }
        .resolve(NativeCompileProfile::FinalLdrHdr);
        let mut nf_args = Vec::new();
        no_final.append_vrad_args(&mut nf_args, NativeCompileProfile::FinalLdrHdr, true, &[]);
        assert!(!nf_args.contains(&"-extrasky".to_owned()));
        assert!(!nf_args.contains(&"-aofacesamples".to_owned()));
    }
}
