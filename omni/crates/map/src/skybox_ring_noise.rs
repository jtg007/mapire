//! Pure-Rust deterministic noise, domain-warped ridged multifractals, and biome descriptors
//! for the 3-ring 1:16 3D-skybox horizon generator (zero `unsafe`, zero stdlib float trig).

use glam::DVec2;

use crate::model::Map;
use crate::terrain_palette::{TerrainLayer, terrain_materials_in};

/// Recognized Empires landscape biome for 3D-skybox geology, materials, and vegetation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkyboxBiome {
    Highlands,
    Alpine,
    Canyon,
    Mesa,
    Coast,
    Islands,
    Generic,
}

impl SkyboxBiome {
    /// Detects the active landscape biome from the playable terrain materials present in `map`.
    pub fn detect(map: &Map) -> Self {
        let Some(rock) = terrain_materials_in(map)
            .into_iter()
            .find(|m| m.layer == TerrainLayer::Rock)
        else {
            return Self::Generic;
        };
        if rock.name.contains("highlands") {
            Self::Highlands
        } else if rock.name.contains("alpine") {
            Self::Alpine
        } else if rock.name.contains("canyon") {
            Self::Canyon
        } else if rock.name.contains("mesa") {
            Self::Mesa
        } else if rock.name.contains("coast") {
            Self::Coast
        } else if rock.name.contains("islands") {
            Self::Islands
        } else {
            Self::Generic
        }
    }

    /// Unique biome-keyed `omni_sky/*` material name (prevents cross-map Source material cache
    /// pollution when a server switches between biomes in the same client session).
    pub const fn primary_material(self) -> &'static str {
        match self {
            Self::Highlands => "omni_sky/skybox_highlands_v1",
            Self::Alpine => "omni_sky/skybox_alpine_v1",
            Self::Canyon => "omni_sky/skybox_canyon_v1",
            Self::Mesa => "omni_sky/skybox_mesa_v1",
            Self::Coast => "omni_sky/skybox_coast_v1",
            Self::Islands => "omni_sky/skybox_islands_v1",
            Self::Generic => "omni_sky/skybox_forest_v1",
        }
    }

    /// Optional outer-ring material sharing the exact same rock layer at alpha 255 (snow-capped
    /// peaks on Alpine Ring 2/3 seamlessly joining Ring 1 foothills along `silk_rock9bb`).
    pub const fn outer_material(self) -> Option<&'static str> {
        match self {
            Self::Alpine => Some("omni_sky/skybox_alpine_snow_v1"),
            _ => None,
        }
    }

    /// Returns `true` when 1:16 3D-skybox conifer groves belong in this biome's valleys.
    pub const fn has_conifers(self) -> bool {
        !matches!(self, Self::Mesa)
    }

    /// Base distant mountain relief height in world HU before `ridge_scale`.
    pub const fn base_ridge_height_hu(self) -> f64 {
        match self {
            Self::Highlands => 3600.0,
            Self::Alpine => 5200.0,
            Self::Canyon => 3400.0,
            Self::Mesa => 2200.0,
            Self::Coast => 2600.0,
            Self::Islands => 2100.0,
            Self::Generic => 3200.0,
        }
    }
}

/// Returns the deterministic biome-matched 3D-skybox material name for `map`.
pub fn skybox_ring_material_for_map(map: &Map) -> String {
    SkyboxBiome::detect(map).primary_material().to_owned()
}

/// Deterministic cheap-water VMT name for 1:16 3D-skybox oceans (`$forcecheap 1`).
pub fn skybox_water_material_name(fog_color: &str) -> String {
    let [r, g, b] = crate::skybox_ring_geom::parse_rgb_u8(fog_color, [162, 166, 158]);
    format!("omni_sky/water_skybox_{r:02x}{g:02x}{b:02x}")
}

/// Smoothstep `0..1` with clamping (handles both ascending and descending edge ranges).
#[inline]
pub(crate) fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Fast deterministic 2D integer hash returning `[0, 1]`.
#[inline]
pub(crate) fn hash2(ix: i64, iy: i64, seed: u64) -> f64 {
    let mut h = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// C2-continuous quintic value noise in `[0, 1]` at world coordinates `(wx, wy)`.
pub(crate) fn value_noise(wx: f64, wy: f64, wavelength: f64, seed: u64) -> f64 {
    let inv = 1.0 / wavelength.max(1.0);
    let u = wx * inv;
    let v = wy * inv;
    let x0 = u.floor() as i64;
    let y0 = v.floor() as i64;
    let tx = quintic(u - x0 as f64);
    let ty = quintic(v - y0 as f64);
    let a = hash2(x0, y0, seed);
    let b = hash2(x0 + 1, y0, seed);
    let c = hash2(x0, y0 + 1, seed);
    let d = hash2(x0 + 1, y0 + 1, seed);
    let south = a + (b - a) * tx;
    let north = c + (d - c) * tx;
    south + (north - south) * ty
}

/// Rotates `p` by a deterministic angle using `glam::DVec2::from_angle` (no raw stdlib trig).
#[inline]
fn rotate_2d(p: DVec2, angle: f64) -> DVec2 {
    DVec2::from_angle(angle).rotate(p)
}

/// Asymmetric, domain-warped, rotated-frame ridged multifractal in `[0, 1]`.
///
/// Mirrors old Mapire's `domain_warped_ridged_multifractal`: two-stage coordinate warp breaks up
/// axis-aligned stripes, per-octave rotations eliminate cardinal pyramids, and C1 rounded crests
/// avoid sawtooth spikes on coarse outer rings.
pub(crate) fn ridged_multifractal(
    wx: f64,
    wy: f64,
    base_wavelength: f64,
    octaves: u32,
    warp_strength: f64,
    seed: u64,
) -> f64 {
    let w1_x = value_noise(wx, wy, base_wavelength * 0.95, seed ^ 0x101) - 0.5;
    let w1_y = value_noise(wx, wy, base_wavelength * 0.95, seed ^ 0x202) - 0.5;
    let p1 = DVec2::new(wx + w1_x * warp_strength, wy + w1_y * warp_strength);
    let w2_x = value_noise(p1.x, p1.y, base_wavelength * 0.48, seed ^ 0x303) - 0.5;
    let w2_y = value_noise(p1.x, p1.y, base_wavelength * 0.48, seed ^ 0x404) - 0.5;
    let mut p = DVec2::new(
        p1.x + w2_x * warp_strength * 0.45,
        p1.y + w2_y * warp_strength * 0.45,
    );

    let mut wl = base_wavelength.max(64.0);
    let mut amp = 1.0_f64;
    let mut weight = 1.0_f64;
    let mut sum = 0.0_f64;
    let mut norm = 0.0_f64;
    let base_rot = hash2(17, 29, seed) * std::f64::consts::TAU;

    for oct in 0..octaves.max(1) {
        let rot = base_rot + (oct as f64) * 0.91;
        let q = rotate_2d(p, rot);
        let n = value_noise(q.x, q.y, wl, seed.wrapping_add(u64::from(oct) * 97 + 13));
        let signed = 2.0 * n - 1.0;
        // C1-rounded ridge crest (avoids sharp V-cusp sawtooth teeth).
        let eps = 0.08_f64;
        let ridge = ((1.05 - (signed * signed + eps).sqrt()) / (1.05 - eps.sqrt())).clamp(0.0, 1.0);
        let signal = ridge * ridge * weight;
        weight = (signal * 1.65).clamp(0.20, 1.0);
        sum += signal * amp;
        norm += amp;
        amp *= 0.46;
        wl /= 2.05;
        p = DVec2::new(p.x + 137.0, p.y - 251.0);
    }
    if norm > 1e-9 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Smooth terraced step function for desert Mesa plateaus & flat-topped red-rock buttes.
pub(crate) fn mesa_terrace(height_0_1: f64, levels: f64) -> f64 {
    let scaled = height_0_1.clamp(0.0, 1.0) * levels;
    let base = scaled.floor();
    let frac = scaled - base;
    // Sharp cliff rise over 0.18..0.52, broad flat plateau top over 0.52..1.0.
    let step = smoothstep(0.18, 0.52, frac);
    ((base + step) / levels).clamp(0.0, 1.0)
}

/// Deterministic 1:16-scale Empires skybox conifer models verified in `models_legacy_dir.vpk`.
pub(crate) const SKYBOX_TREE_MODELS: &[&str] = &[
    "models/custom/rappe/props_foliage/trees/rappe_fir01_skybox.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_fir03_skybox.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_pine01_skybox.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_pine02_skybox.mdl",
];

/// Cheap 1:16 billboard skybox conifers for mid-distance Ring-2 slopes (`models_legacy_dir.vpk`).
pub(crate) const SKYBOX_CARD_MODELS: &[&str] = &[
    "models/custom/rappe/props_foliage/trees/rappe_fir01_skybox_cheap.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_fir02_skybox_cheap.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_fir03_skybox_cheap.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_pine01_skybox_cheap.mdl",
    "models/custom/rappe/props_foliage/trees/rappe_pine02_skybox_cheap.mdl",
];
