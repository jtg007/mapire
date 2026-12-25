//! Procedural `1024x1024` `detailsprites_v2`, C2 horizon fade (`skyboxfade`), and `cloud_abyss_sea`
//! `BGRA8888` mipmapped VTF/VMT generators (zero raw CPU trig, Paket 6.3b).

use omni_map::{cloud_abyss_sea_material_name, skybox_fade_material_name, terrain_material};

use crate::detail_vbsp::COMBINED_DETAIL_MATERIAL;
use crate::vtf::decode_vtf_rgba8;
use crate::vtf_hdr_write::{
    VTF_DETAIL_FLAGS, encode_vtf_72_bgra8888_mipmapped, encode_vtf_72_cubemap_bgra8888,
};

/// Return the Source `UnlitGeneric` VMT for `omni_detail/detailsprites_v2`.
pub fn combined_detail_vmt_text() -> String {
    format!(
        "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"{COMBINED_DETAIL_MATERIAL}\"\n\t\"$translucent\" \"1\"\n\t\"$nocull\" \"1\"\n\t\"$vertexcolor\" \"1\"\n\t\"$vertexalpha\" \"1\"\n}}\n"
    )
}

/// Build the combined `1024x1024` mipmapped `BGRA8888` detail sprite sheet (`grass` top + `4 pines` bottom).
pub fn build_combined_detail_sprites_vtf(stock_vtf: Option<&[u8]>) -> Result<Vec<u8>, String> {
    const S: usize = 1024;
    let mut atlas = vec![0u8; S * S * 4];
    for px in atlas.chunks_exact_mut(4) {
        px.copy_from_slice(&[38, 52, 30, 0]);
    }

    if let Some(bytes) = stock_vtf
        && let Ok(img) = decode_vtf_rgba8(bytes)
    {
        let sw = img.width.max(1) as usize;
        let sh = img.height.max(1) as usize;
        for y in 0..512 {
            let sy = (y * sh / S).min(sh - 1);
            for x in 0..S {
                let sx = (x * sw / S).min(sw - 1);
                let src_i = (sy * sw + sx) * 4;
                let dst_i = (y * S + x) * 4;
                atlas[dst_i..dst_i + 4].copy_from_slice(&img.rgba8[src_i..src_i + 4]);
            }
        }
    } else {
        paint_procedural_meadow_top(&mut atlas, S);
    }

    struct ConiferSpec {
        x0: usize,
        seed: u32,
        crown_w: f32,
        tiers: u32,
        twin_offset: f32,
        top_rgb: [f32; 3],
        bot_rgb: [f32; 3],
    }
    let specs = [
        ConiferSpec {
            x0: 0,
            seed: 7101,
            crown_w: 0.62,
            tiers: 8,
            twin_offset: 0.0,
            top_rgb: [54.0, 70.0, 42.0],
            bot_rgb: [20.0, 32.0, 20.0],
        },
        ConiferSpec {
            x0: 256,
            seed: 7207,
            crown_w: 0.74,
            tiers: 7,
            twin_offset: 0.0,
            top_rgb: [50.0, 66.0, 40.0],
            bot_rgb: [18.0, 30.0, 19.0],
        },
        ConiferSpec {
            x0: 512,
            seed: 7309,
            crown_w: 0.66,
            tiers: 7,
            twin_offset: 0.26,
            top_rgb: [58.0, 72.0, 44.0],
            bot_rgb: [22.0, 34.0, 21.0],
        },
        ConiferSpec {
            x0: 768,
            seed: 7411,
            crown_w: 0.54,
            tiers: 9,
            twin_offset: 0.0,
            top_rgb: [46.0, 62.0, 38.0],
            bot_rgb: [17.0, 28.0, 18.0],
        },
    ];
    for s in specs {
        paint_conifer_card(
            &mut atlas,
            S,
            s.x0,
            512,
            256,
            512,
            s.seed,
            s.crown_w,
            s.tiers,
            s.twin_offset,
            s.top_rgb,
            s.bot_rgb,
        );
    }

    encode_vtf_72_bgra8888_mipmapped(S as u32, S as u32, &atlas, VTF_DETAIL_FLAGS)
}

/// Return `UnlitGeneric` `$nofog 1` translucent decal VMT for `omni_sky/skyboxfade_<rrggbb>`.
pub fn skybox_fade_vmt_text(fog_color: &str) -> String {
    let mat = skybox_fade_material_name(fog_color);
    format!(
        "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"{mat}\"\n\t\"$translucent\" \"1\"\n\t\"$decal\" \"1\"\n\t\"$nofog\" \"1\"\n}}\n"
    )
}

/// Generate a C2 quintic radial+Chebyshev horizon fade `BGRA8888` mipmapped VTF tinted to `fog_color`.
pub fn generate_skybox_fade_vtf(fog_color: &str, size: u32) -> Result<Vec<u8>, String> {
    let n = clamp_pow2_tex_size(size);
    let rgb = parse_fog_rgb(fog_color);
    let mut rgba = vec![0u8; (n * n * 4) as usize];
    for y in 0..n {
        let yy = (y as f32 / (n - 1).max(1) as f32) * 2.0 - 1.0;
        for x in 0..n {
            let xx = (x as f32 / (n - 1).max(1) as f32) * 2.0 - 1.0;
            let r_euclid = (xx * xx + yy * yy).sqrt();
            let r_cheb = xx.abs().max(yy.abs());
            let dist = 0.65 * r_euclid + 0.35 * r_cheb;
            // Ring 3 + outer ocean strips only: keep inner 62% transparent so Ring 3 mountain
            // shoulders stay sunlit while the outer perimeter (0.62..0.96) dissolves into horizon fog.
            let t = ((dist - 0.62) / (0.96 - 0.62)).clamp(0.0, 1.0);
            let alpha = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
            let dst = ((y * n + x) * 4) as usize;
            rgba[dst] = rgb[0];
            rgba[dst + 1] = rgb[1];
            rgba[dst + 2] = rgb[2];
            rgba[dst + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_vtf_72_bgra8888_mipmapped(n, n, &rgba, VTF_DETAIL_FLAGS)
}

/// Return `UnlitGeneric` translucent `$nofog 1` VMT for `omni_sky/cloud_abyss_sea_l<idx>_<rrggbb>`.
pub fn cloud_abyss_sea_vmt_text(fog_color: &str, layer_idx: usize) -> String {
    let mat = cloud_abyss_sea_material_name(fog_color, layer_idx);
    let alpha = if layer_idx == 0 { "0.78" } else { "0.46" };
    let angle = if layer_idx == 0 { "18.0" } else { "90.0" };
    let rate = if layer_idx == 0 { "0.0080" } else { "0.0120" };
    format!(
        "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"{mat}\"\n\t\"$translucent\" \"1\"\n\t\"$alpha\" \"{alpha}\"\n\t\"$nofog\" \"1\"\n\t\"$nocull\" \"1\"\n\t\"Proxies\"\n\t{{\n\t\t\"TextureScroll\"\n\t\t{{\n\t\t\t\"texturescrollvar\" \"$basetexturetransform\"\n\t\t\t\"texturescrollrate\" \"{rate}\"\n\t\t\t\"texturescrollangle\" \"{angle}\"\n\t\t}}\n\t}}\n}}\n"
    )
}

/// Generate a soft algebraic value-noise cloud sea `BGRA8888` mipmapped VTF.
pub fn generate_cloud_abyss_sea_vtf(
    fog_color: &str,
    layer_idx: usize,
    size: u32,
) -> Result<Vec<u8>, String> {
    let n = clamp_pow2_tex_size(size);
    let rgb = parse_fog_rgb(fog_color);
    let seed = 9103u32.wrapping_add((layer_idx as u32) * 199);
    let mut rgba = vec![0u8; (n * n * 4) as usize];
    for y in 0..n {
        let v = y as f32 / n as f32;
        for x in 0..n {
            let u = x as f32 / n as f32;
            let n1 = tileable_value_noise(u, v, 4, seed);
            let n2 = tileable_value_noise(u, v, 8, seed + 17);
            let n3 = tileable_value_noise(u, v, 16, seed + 53);
            let fbm = 0.55 * n1 + 0.30 * n2 + 0.15 * n3;
            let lift = 0.88 + 0.22 * fbm;
            let alpha = if layer_idx == 0 {
                (0.45 + 0.55 * smoothstep(0.25, 0.82, fbm)).clamp(0.0, 1.0)
            } else {
                smoothstep(0.38, 0.88, fbm)
            };
            let dst = ((y * n + x) * 4) as usize;
            rgba[dst] = (f32::from(rgb[0]) * lift).round().clamp(0.0, 255.0) as u8;
            rgba[dst + 1] = (f32::from(rgb[1]) * lift).round().clamp(0.0, 255.0) as u8;
            rgba[dst + 2] = (f32::from(rgb[2]) * lift).round().clamp(0.0, 255.0) as u8;
            rgba[dst + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    encode_vtf_72_bgra8888_mipmapped(n, n, &rgba, VTF_DETAIL_FLAGS)
}

/// Return a biome-specific `WorldVertexTransition` VMT for any `omni_sky/skybox_*_v1` material,
/// sourced directly from [`omni_map::TERRAIN_MATERIALS`] so 3D-skybox textures match playable
/// ground/rock/snow layers 1:1 with zero drift and unique per-biome paths.
pub fn skybox_biome_vmt_text(mat_name: &str) -> Option<String> {
    let key = mat_name
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let key = key.strip_suffix(".vmt").unwrap_or(&key);
    let playable_mat = match key {
        "omni_sky/skybox_highlands_v1" | "omni_sky/skybox_forest_v1" => {
            "omni/terrain/highlands_rock_v1"
        }
        "omni_sky/skybox_alpine_v1" => "omni/terrain/alpine_rock_v1",
        "omni_sky/skybox_alpine_snow_v1" => "omni/terrain/alpine_snow_v1",
        "omni_sky/skybox_canyon_v1" => "omni/terrain/canyon_rock_v1",
        "omni_sky/skybox_mesa_v1" => "omni/terrain/mesa_rock_v1",
        "omni_sky/skybox_coast_v1" => "omni/terrain/coast_rock_v1",
        "omni_sky/skybox_islands_v1" => "omni/terrain/islands_rock_v1",
        _ => return None,
    };
    let tm = terrain_material(playable_mat)?;
    Some(format!(
        "\"WorldVertexTransition\"\n{{\n\t\"$basetexture\" \"{}\"\n\t\"$basetexture2\" \"{}\"\n\t\"$seamless_scale\" \"0.008\"\n\t\"$surfaceprop\" \"{}\"\n\t\"$surfaceprop2\" \"{}\"\n}}\n",
        tm.ground, tm.cover, tm.ground_surface, tm.cover_surface
    ))
}

/// Deterministic sky-tinted cubemap texture name for 1:16 3D-skybox oceans.
pub fn water_cubemap_texture_name(fog_color: &str) -> String {
    format!("omni_sky/water_cubemap_{}", fog_hex(fog_color))
}

/// Generate a 32x32 7-face sky-tinted `BGRA8888` cubemap VTF graded purely by exact Source Z-up
/// world elevation (`dir.z`) using Direct3D9 `texCUBE` face-to-ray conventions so all 6 faces
/// join with mathematical zero-seam continuity on `$forcecheap 1` water without `buildcubemaps`.
pub fn generate_water_cubemap_vtf(fog_color: &str) -> Result<Vec<u8>, String> {
    const N: usize = 32;
    let rgb = parse_fog_rgb(fog_color);
    let hor_raw = [f32::from(rgb[0]), f32::from(rgb[1]), f32::from(rgb[2])];
    let luma = 0.2126 * hor_raw[0] + 0.7152 * hor_raw[1] + 0.0722 * hor_raw[2];
    let warm = hor_raw[0] - hor_raw[2];
    let (hor, mid_sky, zen, nad) = if luma < 75.0 {
        (
            hor_raw,
            [
                (hor_raw[0] * 0.60).clamp(6.0, 72.0),
                (hor_raw[1] * 0.70).clamp(8.0, 84.0),
                (hor_raw[2] * 0.88).clamp(12.0, 108.0),
            ],
            [
                (hor_raw[0] * 0.36).clamp(4.0, 56.0),
                (hor_raw[1] * 0.44).clamp(4.0, 56.0),
                (hor_raw[2] * 0.62).clamp(6.0, 70.0),
            ],
            [10.0, 18.0, 26.0],
        )
    } else if warm > 24.0 {
        (
            [
                (hor_raw[0] * 0.98).clamp(0.0, 255.0),
                (hor_raw[1] * 0.96).clamp(0.0, 255.0),
                (hor_raw[2] * 0.98).clamp(0.0, 255.0),
            ],
            [
                (hor_raw[0] * 0.82).clamp(0.0, 255.0),
                (hor_raw[1] * 0.88).clamp(0.0, 255.0),
                (hor_raw[2] * 1.06 + 18.0).clamp(0.0, 255.0),
            ],
            [
                (hor_raw[0] * 0.56).clamp(0.0, 255.0),
                (hor_raw[1] * 0.70).clamp(0.0, 255.0),
                (hor_raw[2] * 1.05 + 32.0).clamp(0.0, 255.0),
            ],
            [24.0, 42.0, 58.0],
        )
    } else {
        let overcast = (hor_raw[2] - hor_raw[0]).max(0.0) > 10.0 && luma > 180.0;
        let h_col = [
            (hor_raw[0] * 0.92 + 24.0).clamp(0.0, 245.0),
            (hor_raw[1] * 0.98 + 30.0).clamp(0.0, 248.0),
            (hor_raw[2] * 1.06 + 44.0).clamp(0.0, 255.0),
        ];
        let m_col = if overcast {
            [176.0, 192.0, 206.0]
        } else {
            [116.0, 174.0, 228.0]
        };
        let z_col = if overcast {
            [144.0, 166.0, 186.0]
        } else {
            [56.0, 132.0, 212.0]
        };
        (h_col, m_col, z_col, [22.0, 54.0, 78.0])
    };
    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [u8; 4] {
        let s = t.clamp(0.0, 1.0);
        [
            (a[0] + (b[0] - a[0]) * s).round().clamp(0.0, 255.0) as u8,
            (a[1] + (b[1] - a[1]) * s).round().clamp(0.0, 255.0) as u8,
            (a[2] + (b[2] - a[2]) * s).round().clamp(0.0, 255.0) as u8,
            255,
        ]
    };
    let shade_dz = |dz: f32| -> [u8; 4] {
        if dz >= 0.0 {
            if dz < 0.35 {
                lerp3(hor, mid_sky, (dz / 0.35).powf(0.75))
            } else {
                lerp3(mid_sky, zen, ((dz - 0.35) / 0.65).powf(0.85))
            }
        } else {
            lerp3(hor, nad, (-dz).powf(0.55))
        }
    };
    let mut faces: [Vec<u8>; 7] = std::array::from_fn(|_| vec![0u8; N * N * 4]);
    for (f_idx, buf) in faces.iter_mut().enumerate() {
        for y in 0..N {
            let v = 2.0 * ((y as f32 + 0.5) / N as f32) - 1.0;
            for x in 0..N {
                let u = 2.0 * ((x as f32 + 0.5) / N as f32) - 1.0;
                let px = if f_idx == 6 {
                    shade_dz(1.0 - (u * u + v * v).sqrt().clamp(0.0, 1.0))
                } else {
                    let (dx, dy, dz) = match f_idx {
                        0 => (1.0, -v, -u),
                        1 => (-1.0, -v, u),
                        2 => (u, 1.0, v),
                        3 => (u, -1.0, -v),
                        4 => (u, -v, 1.0),
                        _ => (-u, -v, -1.0),
                    };
                    shade_dz(dz / (dx * dx + dy * dy + dz * dz).sqrt())
                };
                let dst = (y * N + x) * 4;
                buf[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }
    encode_vtf_72_cubemap_bgra8888(N as u32, &faces)
}

/// Return a strictly cheap (`$forcecheap 1`) Source `Water` VMT for 1:16 3D-skybox ocean planes
/// referencing our packed sky-tinted cubemap so distant skybox oceans reflect the sky cleanly and
/// never compete with playable water's real-time `_rt_WaterReflection`.
pub fn cheap_skybox_water_vmt_text(fog_color: &str) -> String {
    let rgb = parse_fog_rgb(fog_color);
    let cubemap = water_cubemap_texture_name(fog_color);
    let wr = (f32::from(rgb[0]) * 0.20).round().clamp(18.0, 68.0) as u8;
    let wg = (f32::from(rgb[1]) * 0.36).round().clamp(34.0, 102.0) as u8;
    let wb = (f32::from(rgb[2]) * 0.50).round().clamp(52.0, 134.0) as u8;
    format!(
        "\"Water\"\n{{\n\t\"$forcecheap\" \"1\"\n\t\"$abovewater\" \"1\"\n\t\"%compilewater\" \"1\"\n\t\"$reflectentities\" \"0\"\n\t\"$envmap\" \"{cubemap}\"\n\t\"$reflectamount\" \"0.55\"\n\t\"$reflecttint\" \"[0.95 0.98 1.00]\"\n\t\"$scale\" \"[1 1]\"\n\t\"$bumpmap\" \"dev/water_dudv\"\n\t\"$normalmap\" \"nature/water/water_ocean_normal_anim\"\n\t\"%tooltexture\" \"nature/water/water_ocean_normal_anim\"\n\t\"$surfaceprop\" \"water\"\n\t\"$bottommaterial\" \"nature/water/water_ocean_beneath\"\n\t\"$bumpframe\" \"0\"\n\t\"$fogenable\" \"1\"\n\t\"$fogcolor\" \"{{{wr} {wg} {wb}}}\"\n\t\"$fogstart\" \"1\"\n\t\"$fogend\" \"340\"\n\t\"$scroll1\" \"[.01 .01]\"\n\t\"$scroll2\" \"[.04 .04]\"\n\t\"Proxies\"\n\t{{\n\t\t\"AnimatedTexture\"\n\t\t{{\n\t\t\t\"animatedtexturevar\" \"$normalmap\"\n\t\t\t\"animatedtextureframenumvar\" \"$bumpframe\"\n\t\t\t\"animatedtextureframerate\" \"24.00\"\n\t\t}}\n\t\t\"TextureScroll\"\n\t\t{{\n\t\t\t\"texturescrollvar\" \"$bumptransform\"\n\t\t\t\"texturescrollrate\" \".020\"\n\t\t\t\"texturescrollangle\" \"35.00\"\n\t\t}}\n\t}}\n}}\n"
    )
}

pub(crate) fn fog_hex(fog_color: &str) -> String {
    skybox_fade_material_name(fog_color)
        .rsplit('_')
        .next()
        .unwrap_or("b9cce2")
        .to_owned()
}

fn parse_fog_rgb(fog_color: &str) -> [u8; 3] {
    let nums: Vec<u8> = fog_color
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 255.0).round() as u8)
        .take(3)
        .collect();
    if nums.len() == 3 {
        [nums[0], nums[1], nums[2]]
    } else {
        [185, 204, 226]
    }
}

fn paint_procedural_meadow_top(atlas: &mut [u8], stride: usize) {
    let rects: [(u32, u32, u32, u32, u32); 7] = [
        (16, 16, 64, 64, 101),
        (96, 16, 64, 64, 202),
        (336, 16, 64, 64, 303),
        (16, 96, 64, 64, 404),
        (416, 96, 64, 64, 505),
        (176, 176, 64, 64, 606),
        (256, 176, 64, 64, 707),
    ];
    for (rx, ry, rw, rh, seed) in rects {
        let (x0, y0, w, h) = (
            rx as usize * 2,
            ry as usize * 2,
            rw as usize * 2,
            rh as usize * 2,
        );
        for ly in 0..h {
            let v = ly as f32 / h.max(1) as f32;
            for lx in 0..w {
                let u = (lx as f32 / w.max(1) as f32) * 2.0 - 1.0;
                let n = tileable_value_noise(lx as f32 / w as f32, v, 10, seed);
                let blades = 1.0 - ((u * 5.0 + (n - 0.5) * 1.4).rem_euclid(1.0) * 2.0 - 1.0).abs();
                let env = (1.0 - u.abs()).clamp(0.0, 1.0) * smoothstep(0.08, 0.92, v);
                let cov = (blades * env * (0.7 + 0.6 * n)).clamp(0.0, 1.0);
                if cov > 0.15 {
                    let dst = ((y0 + ly) * stride + (x0 + lx)) * 4;
                    atlas[dst] = (54.0 + 48.0 * (1.0 - v) + 22.0 * n).clamp(0.0, 255.0) as u8;
                    atlas[dst + 1] = (78.0 + 62.0 * (1.0 - v) + 24.0 * n).clamp(0.0, 255.0) as u8;
                    atlas[dst + 2] = (34.0 + 20.0 * (1.0 - v)).clamp(0.0, 255.0) as u8;
                    atlas[dst + 3] = (smoothstep(0.15, 0.55, cov) * 255.0).round() as u8;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_conifer_card(
    atlas: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    seed: u32,
    crown_w: f32,
    tiers: u32,
    twin_offset: f32,
    top_rgb: [f32; 3],
    bot_rgb: [f32; 3],
) {
    let single_cov = |u: f32,
                      v: f32,
                      cu: f32,
                      tv: f32,
                      bv: f32,
                      max_hw: f32,
                      ph: f32,
                      nc: f32,
                      nn: f32|
     -> (f32, f32) {
        let t = (v - tv) / (bv - tv).max(1e-4);
        if !(0.0..=1.0).contains(&t) {
            return (0.0, 0.0);
        }
        let tri = ((t * tiers as f32 + ph).rem_euclid(1.0) * 2.0 - 1.0).abs();
        let tier_wave = 0.64 + 0.36 * (tri * tri * (3.0 - 2.0 * tri));
        let taper = t.powf(0.80) * (1.0 - 0.18 * ((t - 0.85) / 0.15).clamp(0.0, 1.0));
        let half_w = max_hw * taper * tier_wave;
        let dist = half_w + (nc - 0.5) * 0.20 + (nn - 0.5) * 0.16 - (u - cu).abs();
        let mut cov = (dist / 0.028).clamp(0.0, 1.0);
        let tip = (1.0 - dist / (half_w * 0.50).max(0.06)).clamp(0.0, 1.0);
        cov *= (1.18 - tip * (1.0 - nn) * 0.78).clamp(0.0, 1.0);
        let sun = (0.55 - 0.35 * (u - cu) / max_hw.max(0.1)).clamp(0.15, 0.95);
        let shade = ((1.0 - 0.58 * t) * 0.65 + sun * 0.35 + (nn - 0.5) * 0.26).clamp(0.0, 1.0);
        (cov, shade)
    };

    for ly in 4..h - 4 {
        let v = ly as f32 / (h - 1) as f32;
        for lx in 4..w - 4 {
            let u = (lx as f32 / (w - 1) as f32) * 2.0 - 1.0;
            let nc = tileable_value_noise(lx as f32 / w as f32, v, 6, seed);
            let nn = tileable_value_noise(lx as f32 / w as f32, v, 24, seed + 31);
            let (f_cov, f_shade) = if twin_offset > 0.0 {
                let (c1, s1) =
                    single_cov(u, v, -twin_offset, 0.06, 0.88, crown_w * 0.76, 0.0, nc, nn);
                let (c2, s2) =
                    single_cov(u, v, twin_offset, 0.14, 0.90, crown_w * 0.72, 0.42, nc, nn);
                if c1 >= c2 { (c1, s1) } else { (c2, s2) }
            } else {
                single_cov(u, v, 0.0, 0.04, 0.88, crown_w, 0.08, nc, nn)
            };
            let trunk_w = 0.075 * (0.7 + 0.5 * ((v - 0.78) / 0.20).clamp(0.0, 1.0));
            let t_cov = if (0.76..=0.98).contains(&v) {
                ((trunk_w - u.abs()) / 0.03).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let alpha = f_cov.max(t_cov).clamp(0.0, 1.0);
            if alpha <= 0.004 {
                continue;
            }
            let dst = ((y0 + ly) * stride + (x0 + lx)) * 4;
            if t_cov > f_cov {
                let bark = 0.85 + 0.30 * nn;
                atlas[dst] = (38.0 * bark).clamp(0.0, 255.0) as u8;
                atlas[dst + 1] = (32.0 * bark).clamp(0.0, 255.0) as u8;
                atlas[dst + 2] = (26.0 * bark).clamp(0.0, 255.0) as u8;
            } else {
                let mod_c = 0.90 + 0.20 * nc;
                for c in 0..3 {
                    let v_c = (bot_rgb[c] + (top_rgb[c] - bot_rgb[c]) * f_shade) * mod_c;
                    atlas[dst + c] = v_c.round().clamp(0.0, 255.0) as u8;
                }
            }
            atlas[dst + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn clamp_pow2_tex_size(size: u32) -> u32 {
    let clamped = size.clamp(16, 1024);
    let mut p = 16;
    while p * 2 <= 1024 && p * 2 <= clamped {
        p *= 2;
    }
    p
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash_2d(x: u32, y: u32, seed: u32) -> f32 {
    let mut h =
        x.wrapping_mul(0x27D4_EB2D) ^ y.wrapping_mul(0x1656_67B1) ^ seed.wrapping_mul(0x9E37_79B9);
    h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn tileable_value_noise(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let p = period.max(1);
    let fx = u.rem_euclid(1.0) * p as f32;
    let fy = v.rem_euclid(1.0) * p as f32;
    let x0 = fx.floor() as u32 % p;
    let y0 = fy.floor() as u32 % p;
    let x1 = (x0 + 1) % p;
    let y1 = (y0 + 1) % p;
    let tx = smoothstep(0.0, 1.0, fx - fx.floor());
    let ty = smoothstep(0.0, 1.0, fy - fy.floor());
    let c00 = hash_2d(x0, y0, seed);
    let c10 = hash_2d(x1, y0, seed);
    let c01 = hash_2d(x0, y1, seed);
    let c11 = hash_2d(x1, y1, seed);
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}
