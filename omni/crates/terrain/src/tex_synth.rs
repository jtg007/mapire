//! Pure-algebraic isotropic seamless `WorldVertexTransition` texture synthesis (`_vN` suffix).
//!
//! Uses periodic 2D value and cellular (Worley) noise with identical X and Y frequencies and
//! weights so synthesized rock/cliff textures contain zero horizontal strata and remain safe under
//! Source Engine `$seamless_scale` 90-degree wall rotation. Zero `std::f64` trig or `std::fs`.

use serde::{Deserialize, Serialize};

/// Recipe version suffix appended to every synthesized material and VTF asset name.
pub const SYNTH_TEX_VERSION: u32 = 1;

/// Biomes / surface presets for deterministic Empires `WorldVertexTransition` synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthTexturePreset {
    AlpineGrassRock,
    CanyonSandstone,
    CoastSandGrass,
    IslandTropical,
    MesaTerracotta,
    FortressAlpineGranite,
}

impl SynthTexturePreset {
    pub const ALL: [Self; 6] = [
        Self::AlpineGrassRock,
        Self::CanyonSandstone,
        Self::CoastSandGrass,
        Self::IslandTropical,
        Self::MesaTerracotta,
        Self::FortressAlpineGranite,
    ];

    /// Stable lowercase identifier used in `omni_synth/<slug>_s<seed>_v<ver>` asset paths.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::AlpineGrassRock => "alpine_grass_rock",
            Self::CanyonSandstone => "canyon_sandstone",
            Self::CoastSandGrass => "coast_sand_grass",
            Self::IslandTropical => "island_tropical",
            Self::MesaTerracotta => "mesa_terracotta",
            Self::FortressAlpineGranite => "fortress_alpine_granite",
        }
    }

    const fn palette(self) -> PresetPalette {
        use SynthTexturePreset::*;
        match self {
            AlpineGrassRock => PresetPalette::new(
                [54., 74., 42.],
                [104., 118., 68.],
                [88., 78., 58.],
                [74., 76., 78.],
                [132., 134., 130.],
                [52., 54., 58.],
                "grass",
                "rock",
            ),
            CanyonSandstone => PresetPalette::new(
                [138., 102., 70.],
                [186., 146., 102.],
                [112., 80., 56.],
                [118., 70., 50.],
                [176., 116., 82.],
                [86., 52., 38.],
                "sand",
                "rock",
            ),
            CoastSandGrass => PresetPalette::new(
                [152., 140., 106.],
                [198., 186., 148.],
                [122., 110., 84.],
                [68., 88., 52.],
                [114., 128., 80.],
                [90., 96., 72.],
                "sand",
                "grass",
            ),
            IslandTropical => PresetPalette::new(
                [164., 152., 116.],
                [212., 200., 160.],
                [134., 122., 92.],
                [60., 84., 48.],
                [98., 118., 70.],
                [78., 76., 68.],
                "sand",
                "rock",
            ),
            MesaTerracotta => PresetPalette::new(
                [142., 92., 64.],
                [188., 134., 92.],
                [108., 68., 48.],
                [102., 56., 44.],
                [156., 94., 68.],
                [70., 40., 34.],
                "dirt",
                "rock",
            ),
            FortressAlpineGranite => PresetPalette::new(
                [72., 82., 62.],
                [118., 122., 96.],
                [92., 90., 78.],
                [66., 70., 76.],
                [144., 148., 154.],
                [44., 48., 56.],
                "dirt",
                "rock",
            ),
        }
    }
}

/// Deterministic synthesized RGBA8 texture triad and ready-to-write `WorldVertexTransition` VMT.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedTextureSet {
    pub material_name: String,
    pub base1_name: String,
    pub base2_name: String,
    pub modulate_name: String,
    pub size: u32,
    pub base1_rgba8: Vec<u8>,
    pub base2_rgba8: Vec<u8>,
    pub modulate_rgba8: Vec<u8>,
    pub vmt_text: String,
}

#[derive(Clone, Copy)]
struct PresetPalette {
    base1_lo: [f64; 3],
    base1_hi: [f64; 3],
    base1_detail: [f64; 3],
    base2_lo: [f64; 3],
    base2_hi: [f64; 3],
    base2_detail: [f64; 3],
    surfaceprop1: &'static str,
    surfaceprop2: &'static str,
}

impl PresetPalette {
    #[allow(clippy::too_many_arguments)]
    const fn new(
        base1_lo: [f64; 3],
        base1_hi: [f64; 3],
        base1_detail: [f64; 3],
        base2_lo: [f64; 3],
        base2_hi: [f64; 3],
        base2_detail: [f64; 3],
        surfaceprop1: &'static str,
        surfaceprop2: &'static str,
    ) -> Self {
        Self {
            base1_lo,
            base1_hi,
            base1_detail,
            base2_lo,
            base2_hi,
            base2_detail,
            surfaceprop1,
            surfaceprop2,
        }
    }
}

/// Deterministic `WorldVertexTransition` material path for `(preset, seed)` carrying `_vN`.
pub fn synth_material_name(preset: SynthTexturePreset, seed: u64) -> String {
    format!("omni_synth/{}_s{seed}_v{SYNTH_TEX_VERSION}", preset.slug())
}

/// Parses an `omni_synth/<slug>_s<seed>_v<ver>` material path and regenerates its bit-identical
/// [`SynthesizedTextureSet`] at `size` (`16..=1024`), or returns `None` for non-synthesized names.
pub fn synthesize_material_by_name(material: &str, size: u32) -> Option<SynthesizedTextureSet> {
    let norm = material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let stem = norm
        .strip_prefix("materials/")
        .unwrap_or(&norm)
        .strip_suffix(".vmt")
        .unwrap_or(norm.strip_prefix("materials/").unwrap_or(&norm));
    let tail = stem.strip_prefix("omni_synth/")?;
    let (prefix, ver_str) = tail.rsplit_once("_v")?;
    if ver_str.is_empty() || !ver_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (slug, seed_str) = prefix.rsplit_once("_s")?;
    let seed = seed_str.parse::<u64>().ok()?;
    let preset = SynthTexturePreset::ALL
        .into_iter()
        .find(|p| p.slug() == slug)?;
    Some(synthesize_textures(preset, seed, size))
}

/// Synthesizes deterministic, seamlessly tileable, isotropic RGBA8 textures (`base1`, `base2`,
/// and RG `$blendmodulatetexture`) plus a `WorldVertexTransition` VMT with `_vN` cache busting.
pub fn synthesize_textures(
    preset: SynthTexturePreset,
    seed: u64,
    size: u32,
) -> SynthesizedTextureSet {
    let dim = size.clamp(16, 1024);
    let slug = preset.slug();
    let material_name = synth_material_name(preset, seed);
    let base1_name = format!("omni_synth/{slug}_base1_s{seed}_v{SYNTH_TEX_VERSION}");
    let base2_name = format!("omni_synth/{slug}_base2_s{seed}_v{SYNTH_TEX_VERSION}");
    let modulate_name = format!("omni_synth/{slug}_mod_s{seed}_v{SYNTH_TEX_VERSION}");

    let pal = preset.palette();
    let pixel_count = (dim as usize) * (dim as usize);
    let mut base1_rgba8 = Vec::with_capacity(pixel_count * 4);
    let mut base2_rgba8 = Vec::with_capacity(pixel_count * 4);
    let mut modulate_rgba8 = Vec::with_capacity(pixel_count * 4);

    let inv = 1.0 / (dim as f64);
    let s1 = seed ^ 0x9E37_79B9_7F4A_7C15;
    let s2 = seed ^ 0xBF58_476D_1CE4_E5B9;
    let sm = seed ^ 0x94D0_49BB_1331_11EB;

    for y in 0..dim {
        let v = (y as f64) * inv;
        for x in 0..dim {
            let u = (x as f64) * inv;

            // Layer 1 (organic grass / sand / soil): strictly isotropic X/Y periodic octaves.
            let b1_macro = periodic_fbm(u, v, 4, 4, s1) * 0.5 + 0.5;
            let b1_micro = periodic_value_noise(u, v, 32, s1 ^ 0x1020_3040) * 0.5 + 0.5;
            let b1_cells = periodic_worley_edge(u, v, 8, s1 ^ 0x55AA_55AA);
            let b1_speck = (1.0 - b1_cells * 1.65).clamp(0.0, 1.0);
            let b1_t = (b1_macro * 0.72 + b1_micro * 0.28).clamp(0.0, 1.0);
            let c1 = mix_rgb(
                mix_rgb(pal.base1_lo, pal.base1_hi, b1_t),
                pal.base1_detail,
                b1_speck * 0.28,
            );
            push_rgba(&mut base1_rgba8, c1, 255);

            // Layer 2 (isotropic granite / sandstone / gravel): zero horizontal strata!
            let b2_macro = periodic_fbm(u, v, 4, 4, s2) * 0.5 + 0.5;
            let b2_cell_coarse = periodic_worley_edge(u, v, 6, s2 ^ 0x2233_4455);
            let b2_cell_fine = periodic_worley_edge(u, v, 14, s2 ^ 0x7788_99AA);
            let crack = (1.0 - (b2_cell_coarse * 3.8).clamp(0.0, 1.0)) * 0.65
                + (1.0 - (b2_cell_fine * 3.4).clamp(0.0, 1.0)) * 0.35;
            let b2_grain = periodic_value_noise(u, v, 24, s2 ^ 0xA1B2_C3D4) * 0.5 + 0.5;
            let b2_t = (b2_macro * 0.62 + b2_grain * 0.38).clamp(0.0, 1.0);
            let c2 = mix_rgb(
                mix_rgb(pal.base2_lo, pal.base2_hi, b2_t),
                pal.base2_detail,
                crack.clamp(0.0, 1.0) * 0.58,
            );
            push_rgba(&mut base2_rgba8, c2, 255);

            // Source `$blendmodulatetexture`: G = blend height noise, R = transition softness.
            let m_macro = periodic_fbm(u, v, 4, 4, sm) * 0.5 + 0.5;
            let m_cell = periodic_worley_edge(u, v, 6, sm ^ 0xCAFE_BABE);
            let g_val = (m_macro * 0.65 + (1.0 - m_cell).clamp(0.0, 1.0) * 0.35).clamp(0.0, 1.0);
            let r_val = (0.40 + 0.42 * (periodic_fbm(u, v, 8, 2, sm ^ 0xDEAD_BEEF) * 0.5 + 0.5))
                .clamp(0.0, 1.0);
            modulate_rgba8.push(to_u8(r_val * 255.0));
            modulate_rgba8.push(to_u8(g_val * 255.0));
            modulate_rgba8.push(0);
            modulate_rgba8.push(255);
        }
    }

    let vmt_text = format!(
        "\"WorldVertexTransition\"\n{{\n    \"$basetexture\" \"{base1_name}\"\n    \"$basetexture2\" \"{base2_name}\"\n    \"$blendmodulatetexture\" \"{modulate_name}\"\n    \"$seamless_scale\" \"0.0025\"\n    \"$surfaceprop\" \"{}\"\n    \"$surfaceprop2\" \"{}\"\n}}\n",
        pal.surfaceprop1, pal.surfaceprop2
    );

    SynthesizedTextureSet {
        material_name,
        base1_name,
        base2_name,
        modulate_name,
        size: dim,
        base1_rgba8,
        base2_rgba8,
        modulate_rgba8,
        vmt_text,
    }
}

#[inline]
fn periodic_lattice_u64(ix: i32, iy: i32, period: i32, seed: u64) -> u64 {
    let wx = ix.rem_euclid(period) as u64;
    let wy = iy.rem_euclid(period) as u64;
    let mut h =
        seed ^ wx.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ wy.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 27;
    h = h.wrapping_mul(0x3243_F6A8_885A_308D);
    h ^ (h >> 31)
}

#[inline]
fn u64_to_unit(h: u64) -> f64 {
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn periodic_value_noise(u: f64, v: f64, period: i32, seed: u64) -> f64 {
    let p = period.max(1);
    let x = u * (p as f64);
    let y = v * (p as f64);
    let fx = x.floor();
    let fy = y.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let ux = quintic(x - fx);
    let uy = quintic(y - fy);

    let v00 = u64_to_unit(periodic_lattice_u64(ix, iy, p, seed)) * 2.0 - 1.0;
    let v10 = u64_to_unit(periodic_lattice_u64(ix + 1, iy, p, seed)) * 2.0 - 1.0;
    let v01 = u64_to_unit(periodic_lattice_u64(ix, iy + 1, p, seed)) * 2.0 - 1.0;
    let v11 = u64_to_unit(periodic_lattice_u64(ix + 1, iy + 1, p, seed)) * 2.0 - 1.0;

    let nx0 = v00 + (v10 - v00) * ux;
    let nx1 = v01 + (v11 - v01) * ux;
    nx0 + (nx1 - nx0) * uy
}

fn periodic_fbm(u: f64, v: f64, base_period: i32, octaves: u32, seed: u64) -> f64 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amp = 1.0;
    let mut period = base_period.max(1);
    for oct in 0..octaves.clamp(1, 6) {
        let oct_seed = seed.wrapping_add(u64::from(oct).wrapping_mul(0x517C_C1B7_2722_0A95));
        sum += periodic_value_noise(u, v, period, oct_seed) * amp;
        norm += amp;
        amp *= 0.5;
        period = period.saturating_mul(2);
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Isotropic periodic Worley `F2 - F1` edge distance in `[0.0, ~1.0]`.
fn periodic_worley_edge(u: f64, v: f64, period: i32, seed: u64) -> f64 {
    let p = period.max(1);
    let x = u * (p as f64);
    let y = v * (p as f64);
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1_sq = f64::INFINITY;
    let mut f2_sq = f64::INFINITY;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let h1 = periodic_lattice_u64(cx, cy, p, seed);
            let h2 = periodic_lattice_u64(cx, cy, p, seed ^ 0x6C62_272E_07BB_0142);
            let px = (cx as f64) + 0.1 + 0.8 * u64_to_unit(h1);
            let py = (cy as f64) + 0.1 + 0.8 * u64_to_unit(h2);
            let rx = x - px;
            let ry = y - py;
            let d_sq = rx * rx + ry * ry;
            if d_sq < f1_sq {
                f2_sq = f1_sq;
                f1_sq = d_sq;
            } else if d_sq < f2_sq {
                f2_sq = d_sq;
            }
        }
    }
    (f2_sq.sqrt() - f1_sq.sqrt()).clamp(0.0, 1.0)
}

#[inline]
fn mix_rgb(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

#[inline]
fn to_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

#[inline]
fn push_rgba(out: &mut Vec<u8>, rgb: [f64; 3], alpha: u8) {
    out.push(to_u8(rgb[0]));
    out.push(to_u8(rgb[1]));
    out.push(to_u8(rgb[2]));
    out.push(alpha);
}
