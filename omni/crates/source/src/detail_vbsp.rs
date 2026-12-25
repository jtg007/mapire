//! Combined `detail_omni.vbsp`, `1024x1024` `detailsprites_v2`, 3D-skybox horizon fade,
//! `cloud_abyss_sea`, and `skybox_forest_v1` generators (zero raw CPU trig, Paket 6.3b).

use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{DisplacementGrid, Map};
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::detail_sprites::{
    cheap_skybox_water_vmt_text, fog_hex, generate_water_cubemap_vtf, skybox_biome_vmt_text,
};
use crate::vpk::AssetError;

pub use crate::detail_sprites::{
    build_combined_detail_sprites_vtf, cloud_abyss_sea_vmt_text, combined_detail_vmt_text,
    generate_cloud_abyss_sea_vtf, generate_skybox_fade_vtf, skybox_fade_vmt_text,
};

pub const DETAIL_VBSP_FILENAME: &str = "detail_omni.vbsp";
pub const COMBINED_DETAIL_MATERIAL: &str = "omni_detail/detailsprites_v2";
pub const SKYBOX_TREES_DETAIL_TYPE: &str = "omni_skybox_trees";
pub const SKYBOX_FOREST_MATERIAL: &str = "omni_sky/skybox_forest_v1";
pub const DETAIL_SPRITE_HARD_CAP: usize = 65_535;
pub const DETAIL_SPRITE_SAFE_BUDGET: usize = 48_000;

const DETAIL_TYPES: &[&str] = &["grass02c", "tropicvendetta_grass01", "auto_grass_profile"];
const MESA_SCRUB_TYPE: &str = "auto_mesa_scrub";
const MESA_BASE_DENSITY: u32 = 45;
const MANAGED_BLOCK_NAMES: &[&str] = &[
    "grass02c",
    "tropicvendetta_grass01",
    "auto_grass_profile",
    "auto_mesa_scrub",
    "omni_skybox_trees",
];

type GrassSlot = (u32, u32, u32, u32, u32, u32, f32, f32, u32);
type TreeSlot = (u32, u32, u32, u32, u32, u32, f32, f32);

// (x, y, sw, sh, world_w_hu, world_h_hu, rand_scale, amount, orientation) in 512-ref sheet coords.
const MEADOW_SLOTS: &[GrassSlot] = &[
    (16, 16, 64, 64, 52, 26, 0.30, 0.20, 2),
    (96, 16, 64, 64, 54, 28, 0.28, 0.18, 2),
    (336, 16, 64, 64, 48, 26, 0.28, 0.18, 2),
    (16, 96, 64, 64, 46, 30, 0.26, 0.14, 2),
    (416, 96, 64, 64, 46, 24, 0.26, 0.10, 2),
    (176, 176, 64, 64, 38, 36, 0.26, 0.08, 2),
    (16, 176, 64, 64, 34, 32, 0.24, 0.07, 2),
    (96, 176, 64, 64, 32, 30, 0.24, 0.05, 2),
];
const EDGE_SLOTS: &[GrassSlot] = &[
    (416, 96, 64, 64, 36, 18, 0.25, 0.26, 2),
    (96, 16, 64, 64, 32, 16, 0.24, 0.18, 2),
    (256, 176, 64, 64, 26, 16, 0.22, 0.14, 2),
];
const MESA_SLOTS: &[GrassSlot] = &[
    (416, 96, 64, 64, 34, 18, 0.25, 0.35, 2),
    (256, 176, 64, 64, 26, 16, 0.22, 0.25, 2),
];
// Bottom-half 4 conifer slots (512-ref coords).
const SKYBOX_TREE_SLOTS: &[TreeSlot] = &[
    (8, 260, 112, 248, 10, 23, 0.22, 0.30),
    (136, 260, 112, 248, 12, 21, 0.22, 0.28),
    (264, 260, 112, 248, 13, 20, 0.20, 0.24),
    (392, 260, 112, 248, 9, 20, 0.24, 0.18),
];

/// Detail-sprite budget estimate and clamped target densities keeping VBSP strictly under 65,535.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetailBudgetReport {
    pub estimated_sprites: usize,
    pub grass_density: u32,
    pub skybox_tree_density: u32,
    pub clamped: bool,
    pub within_limit: bool,
}

/// File paths and budget telemetry written by [`write_paket_63b_world_assets`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Staged63bAssetsReport {
    pub detail_vbsp_path: PathBuf,
    pub detail_vtf_path: PathBuf,
    pub detail_vmt_path: PathBuf,
    pub skybox_fade_vtf: PathBuf,
    pub skybox_fade_vmt: PathBuf,
    pub cloud_abyss_vtfs: Vec<PathBuf>,
    pub cloud_abyss_vmts: Vec<PathBuf>,
    pub skybox_forest_vmt: PathBuf,
    pub budget: DetailBudgetReport,
}

/// Compute exact displacement areas + alpha-group weights across playable & 3D-skybox faces,
/// proportionally clamping densities whenever the estimate exceeds [`DETAIL_SPRITE_SAFE_BUDGET`].
pub fn estimate_and_clamp_detail_budget(
    map: &Map,
    target_grass_density: u32,
    target_skybox_tree_density: u32,
) -> DetailBudgetReport {
    let mut grass_area_weight = 0.0f64;
    let mut mesa_area_weight = 0.0f64;
    let mut skybox_tree_area_weight = 0.0f64;

    for blk in &map.blocks {
        let reconstructed = blk.reconstruct().ok();
        for (fi, face) in blk.faces.iter().enumerate() {
            let Some(disp) = face.displacement.as_deref() else {
                continue;
            };
            let mat = face.material.trim().replace('\\', "/").to_ascii_lowercase();
            if mat.starts_with("tools/")
                || mat.contains("water")
                || mat.ends_with("_nodetail")
                || mat.contains("_nodetail/")
            {
                continue;
            }
            let is_sky_forest = mat.contains("skybox3d_forest") || mat.contains("skybox_forest");
            if mat.contains("skybox") && !is_sky_forest {
                continue;
            }
            if !is_sky_forest && (disp.flags & 14) == 14 {
                continue;
            }
            let area = reconstructed
                .as_ref()
                .and_then(|r| r.faces.get(fi))
                .map(|rf| polygon_area_3d(&rf.vertices))
                .filter(|&a| a > 0.0)
                .unwrap_or_else(|| estimate_disp_grid_area(disp));
            if area <= 0.0 {
                continue;
            }
            if is_sky_forest {
                skybox_tree_area_weight += area * skybox_tree_alpha_weight(&disp.alphas);
            } else if mat.contains("mesa") {
                mesa_area_weight += area * grass_alpha_weight(&disp.alphas, true);
            } else {
                grass_area_weight += area * grass_alpha_weight(&disp.alphas, false);
            }
        }
    }

    let estimate = |g_dens: u32, t_dens: u32| -> usize {
        let m_dens = if target_grass_density == 0 {
            0.0
        } else {
            f64::from(MESA_BASE_DENSITY) * (f64::from(g_dens) / f64::from(target_grass_density))
        };
        let total = (grass_area_weight * f64::from(g_dens)
            + mesa_area_weight * m_dens
            + skybox_tree_area_weight * f64::from(t_dens))
            * 1e-6;
        total.max(0.0).ceil() as usize
    };

    let raw_est = estimate(target_grass_density, target_skybox_tree_density);
    if raw_est <= DETAIL_SPRITE_SAFE_BUDGET {
        return DetailBudgetReport {
            estimated_sprites: raw_est,
            grass_density: target_grass_density,
            skybox_tree_density: target_skybox_tree_density,
            clamped: false,
            within_limit: raw_est <= DETAIL_SPRITE_HARD_CAP,
        };
    }

    let scale = (DETAIL_SPRITE_SAFE_BUDGET as f64 / raw_est.max(1) as f64).clamp(0.0, 1.0);
    let mut g_clamped = ((f64::from(target_grass_density) * scale).floor() as u32)
        .max(u32::from(target_grass_density > 0));
    let mut t_clamped = ((f64::from(target_skybox_tree_density) * scale).floor() as u32)
        .max(u32::from(target_skybox_tree_density > 0));
    let mut est = estimate(g_clamped, t_clamped);
    while est > DETAIL_SPRITE_SAFE_BUDGET && (g_clamped > 0 || t_clamped > 0) {
        if g_clamped > 1 {
            g_clamped -= 1;
        } else if t_clamped > 1 {
            t_clamped -= 1;
        } else {
            g_clamped = g_clamped.saturating_sub(1);
            t_clamped = t_clamped.saturating_sub(1);
        }
        est = estimate(g_clamped, t_clamped);
    }

    DetailBudgetReport {
        estimated_sprites: est,
        grass_density: g_clamped,
        skybox_tree_density: t_clamped,
        clamped: true,
        within_limit: est <= DETAIL_SPRITE_HARD_CAP,
    }
}

/// Build `detail_omni.vbsp` preserving non-conflicting stock entries and defining Omni profiles.
pub fn build_detail_vbsp_text(
    base_stock_vbsp: Option<&str>,
    grass_density: u32,
    skybox_tree_density: u32,
) -> String {
    let base = base_stock_vbsp
        .filter(|s| s.contains('}'))
        .map(strip_managed_blocks)
        .unwrap_or_else(|| "detail\n{\n}\n".to_owned());
    let end = base.rfind('}').unwrap_or(base.len());
    let mesa_density = ((f64::from(grass_density) * f64::from(MESA_BASE_DENSITY)) / 120.0)
        .round()
        .max(if grass_density > 0 { 1.0 } else { 0.0 }) as u32;

    let mut blocks = String::new();
    for &name in DETAIL_TYPES {
        blocks.push_str(&format_grass_block(name, grass_density));
    }
    blocks.push_str(&format_mesa_block(mesa_density));
    blocks.push_str(&format_skybox_trees_block(skybox_tree_density));

    format!("{}\n{}{}", &base[..end], blocks, &base[end..])
}

/// Return the default `WorldVertexTransition` forest VMT referencing `%detailtype "omni_skybox_trees"`.
pub fn skybox_forest_vmt_text() -> String {
    format!(
        "\"WorldVertexTransition\"\n{{\n\t\"$basetexture\" \"common/terrain/grass_01\"\n\t\"$basetexture2\" \"silk/silk_rock_05b\"\n\t\"$seamless_scale\" \"0.008\"\n\t\"%detailtype\" \"{SKYBOX_TREES_DETAIL_TYPE}\"\n\t\"$surfaceprop\" \"dirt\"\n\t\"$surfaceprop2\" \"rock\"\n}}\n"
    )
}

/// Stage all Paket 6.3b world assets (`detail_omni.vbsp`, `detailsprites_v2`, `skyboxfade`,
/// `cloud_abyss_sea_l{0,1}`, and `skybox_forest_v1.vmt`) atomically under `output_root`.
pub fn write_paket_63b_world_assets(
    output_root: &Path,
    map: &Map,
    fog_color: &str,
    stock_detail_vbsp: Option<&str>,
    stock_detailsprites_vtf: Option<&[u8]>,
) -> Result<Staged63bAssetsReport, AssetError> {
    let budget = estimate_and_clamp_detail_budget(map, 120, 1400);
    let hex = fog_hex(fog_color);

    let detail_vbsp_path = output_root.join(DETAIL_VBSP_FILENAME);
    let detail_dir = output_root.join("materials").join("omni_detail");
    let sky_dir = output_root.join("materials").join("omni_sky");
    fs::create_dir_all(&detail_dir)?;
    fs::create_dir_all(&sky_dir)?;

    let vbsp_text = build_detail_vbsp_text(
        stock_detail_vbsp,
        budget.grass_density,
        budget.skybox_tree_density,
    );
    atomic_write_bytes(&detail_vbsp_path, vbsp_text.as_bytes())?;

    let detail_vtf = build_combined_detail_sprites_vtf(stock_detailsprites_vtf)
        .map_err(AssetError::InvalidFormat)?;
    let detail_vtf_path = detail_dir.join("detailsprites_v2.vtf");
    let detail_vmt_path = detail_dir.join("detailsprites_v2.vmt");
    atomic_write_bytes(&detail_vtf_path, &detail_vtf)?;
    atomic_write_bytes(&detail_vmt_path, combined_detail_vmt_text().as_bytes())?;

    let skybox_fade_vtf = sky_dir.join(format!("skyboxfade_{hex}.vtf"));
    let skybox_fade_vmt = sky_dir.join(format!("skyboxfade_{hex}.vmt"));
    let fade_bytes = generate_skybox_fade_vtf(fog_color, 256).map_err(AssetError::InvalidFormat)?;
    atomic_write_bytes(&skybox_fade_vtf, &fade_bytes)?;
    atomic_write_bytes(&skybox_fade_vmt, skybox_fade_vmt_text(fog_color).as_bytes())?;

    let mut cloud_abyss_vtfs = Vec::with_capacity(2);
    let mut cloud_abyss_vmts = Vec::with_capacity(2);
    for layer_idx in 0..2 {
        let vtf_p = sky_dir.join(format!("cloud_abyss_sea_l{layer_idx}_{hex}.vtf"));
        let vmt_p = sky_dir.join(format!("cloud_abyss_sea_l{layer_idx}_{hex}.vmt"));
        let bytes = generate_cloud_abyss_sea_vtf(fog_color, layer_idx, 256)
            .map_err(AssetError::InvalidFormat)?;
        atomic_write_bytes(&vtf_p, &bytes)?;
        atomic_write_bytes(
            &vmt_p,
            cloud_abyss_sea_vmt_text(fog_color, layer_idx).as_bytes(),
        )?;
        cloud_abyss_vtfs.push(vtf_p);
        cloud_abyss_vmts.push(vmt_p);
    }

    let skybox_forest_vmt = sky_dir.join("skybox_forest_v1.vmt");
    atomic_write_bytes(&skybox_forest_vmt, skybox_forest_vmt_text().as_bytes())?;
    stage_extra_referenced_sky_materials(&sky_dir, map, &hex)?;

    Ok(Staged63bAssetsReport {
        detail_vbsp_path,
        detail_vtf_path,
        detail_vmt_path,
        skybox_fade_vtf,
        skybox_fade_vmt,
        cloud_abyss_vtfs,
        cloud_abyss_vmts,
        skybox_forest_vmt,
        budget,
    })
}

fn stage_extra_referenced_sky_materials(
    sky_dir: &Path,
    map: &Map,
    primary_hex: &str,
) -> Result<(), AssetError> {
    let mut extra_fades = std::collections::BTreeSet::new();
    let mut extra_clouds = std::collections::BTreeSet::new();
    let mut extra_waters = std::collections::BTreeSet::new();
    let mut biome_mats = std::collections::BTreeSet::new();
    let mut collect_mat = |raw: &str| {
        let low = raw
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        let low = low.strip_suffix(".vmt").unwrap_or(&low);
        if let Some(hex) = low.strip_prefix("omni_sky/skyboxfade_")
            && hex.len() == 6
            && hex != primary_hex
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            extra_fades.insert(hex.to_owned());
        } else if let Some(rest) = low.strip_prefix("omni_sky/cloud_abyss_sea_l")
            && let Some((idx_s, hex)) = rest.split_once('_')
            && let Ok(idx) = idx_s.parse::<usize>()
            && hex.len() == 6
            && hex != primary_hex
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            extra_clouds.insert((idx, hex.to_owned()));
        } else if let Some(hex) = low.strip_prefix("omni_sky/water_skybox_")
            && hex.len() == 6
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            extra_waters.insert(hex.to_owned());
        } else if low.starts_with("omni_sky/skybox_") && skybox_biome_vmt_text(low).is_some() {
            biome_mats.insert(low.to_owned());
        }
    };
    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        for f in &blk.faces {
            collect_mat(&f.material);
        }
    }
    for ent in &map.entities {
        for (k, v) in &ent.properties {
            if k.eq_ignore_ascii_case("material") {
                collect_mat(v);
            }
        }
    }
    for mat in biome_mats {
        if let Some(stem) = mat.strip_prefix("omni_sky/")
            && let Some(text) = skybox_biome_vmt_text(&mat)
        {
            atomic_write_bytes(&sky_dir.join(format!("{stem}.vmt")), text.as_bytes())?;
        }
    }
    for hex in extra_waters {
        let Some(rgb_str) = rgb_string_from_hex(&hex) else {
            continue;
        };
        let vmt = sky_dir.join(format!("water_skybox_{hex}.vmt"));
        atomic_write_bytes(&vmt, cheap_skybox_water_vmt_text(&rgb_str).as_bytes())?;
        let cubemap_vtf = sky_dir.join(format!("water_cubemap_{hex}.vtf"));
        let cubemap_bytes =
            generate_water_cubemap_vtf(&rgb_str).map_err(AssetError::InvalidFormat)?;
        atomic_write_bytes(&cubemap_vtf, &cubemap_bytes)?;
    }
    for hex in extra_fades {
        let Some(rgb_str) = rgb_string_from_hex(&hex) else {
            continue;
        };
        let vtf = sky_dir.join(format!("skyboxfade_{hex}.vtf"));
        let vmt = sky_dir.join(format!("skyboxfade_{hex}.vmt"));
        let bytes = generate_skybox_fade_vtf(&rgb_str, 256).map_err(AssetError::InvalidFormat)?;
        atomic_write_bytes(&vtf, &bytes)?;
        atomic_write_bytes(&vmt, skybox_fade_vmt_text(&rgb_str).as_bytes())?;
    }
    for (idx, hex) in extra_clouds {
        let Some(rgb_str) = rgb_string_from_hex(&hex) else {
            continue;
        };
        let vtf = sky_dir.join(format!("cloud_abyss_sea_l{idx}_{hex}.vtf"));
        let vmt = sky_dir.join(format!("cloud_abyss_sea_l{idx}_{hex}.vmt"));
        let bytes =
            generate_cloud_abyss_sea_vtf(&rgb_str, idx, 256).map_err(AssetError::InvalidFormat)?;
        atomic_write_bytes(&vtf, &bytes)?;
        atomic_write_bytes(&vmt, cloud_abyss_sea_vmt_text(&rgb_str, idx).as_bytes())?;
    }
    Ok(())
}

fn rgb_string_from_hex(hex: &str) -> Option<String> {
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(format!("{r} {g} {b}"))
}

fn polygon_area_3d(verts: &[glam::DVec3]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let origin = verts[0];
    let mut area = 0.0;
    for pair in verts[1..].windows(2) {
        area += 0.5 * (pair[0] - origin).cross(pair[1] - origin).length();
    }
    area
}

fn estimate_disp_grid_area(disp: &DisplacementGrid) -> f64 {
    let s = disp.side();
    if s < 2 || disp.distances.len() < s * s {
        return 0.0;
    }
    // Fallback heuristic if planar reconstruction failed (typical power-3 patch = 1024x1024).
    1024.0 * 1024.0
}

fn grass_alpha_weight(alphas: &[f32], is_mesa: bool) -> f64 {
    let g1: f64 = if is_mesa {
        MESA_SLOTS.iter().map(|s| f64::from(s.7)).sum()
    } else {
        MEADOW_SLOTS.iter().map(|s| f64::from(s.7)).sum()
    };
    let g2: f64 = if is_mesa {
        0.0
    } else {
        EDGE_SLOTS.iter().map(|s| f64::from(s.7)).sum()
    };
    if alphas.is_empty() {
        return g1;
    }
    let mut sum = 0.0;
    for &raw in alphas {
        let a = f64::from(raw) / 255.0;
        if a < 0.15 {
            sum += g1;
        } else if !is_mesa && a < 0.40 {
            sum += g2;
        }
    }
    sum / alphas.len() as f64
}

fn skybox_tree_alpha_weight(alphas: &[f32]) -> f64 {
    let g1: f64 = SKYBOX_TREE_SLOTS.iter().map(|s| f64::from(s.7)).sum();
    let g2 = g1 * 0.45;
    if alphas.is_empty() {
        return g1;
    }
    let mut sum = 0.0;
    for &raw in alphas {
        let a = f64::from(raw) / 255.0;
        if a < 0.175 {
            sum += g1;
        } else if a < 0.475 {
            sum += g2;
        }
    }
    sum / alphas.len() as f64
}

fn format_grass_block(name: &str, density: u32) -> String {
    format!(
        "\t{name}\n\t{{\n\t\t\"density\" \"{density}\"\n\t\tGroup1\n\t\t{{\n\t\t\t\"alpha\" \"0.0\"\n{}\t\t}}\n\t\tGroup2\n\t\t{{\n\t\t\t\"alpha\" \"0.30\"\n{}\t\t}}\n\t\tGroup3\n\t\t{{\n\t\t\t\"alpha\" \"0.5\"\n\t\t}}\n\t}}\n",
        format_models(MEADOW_SLOTS),
        format_models(EDGE_SLOTS)
    )
}

fn format_mesa_block(density: u32) -> String {
    format!(
        "\t{MESA_SCRUB_TYPE}\n\t{{\n\t\t\"density\" \"{density}\"\n\t\tGroup1\n\t\t{{\n\t\t\t\"alpha\" \"0.0\"\n{}\t\t}}\n\t\tGroup2\n\t\t{{\n\t\t\t\"alpha\" \"0.30\"\n\t\t}}\n\t}}\n",
        format_models(MESA_SLOTS)
    )
}

fn format_models(slots: &[GrassSlot]) -> String {
    let mut out = String::new();
    for (idx, &(x, y, sw, sh, ww, wh, rscale, amount, orient)) in slots.iter().enumerate() {
        out.push_str(&format!(
            "\t\t\tModel{}\n\t\t\t{{\n\t\t\t\t\"sprite\" \"{x} {y} {sw} {sh} 512\"\n\t\t\t\t\"spritesize\" \"0.5 0.0 {ww} {wh}\"\n\t\t\t\t\"spriterandomscale\" \"{rscale:.2}\"\n\t\t\t\t\"amount\" \"{amount:.2}\"\n\t\t\t\t\"detailOrientation\" \"{orient}\"\n\t\t\t}}\n",
            idx + 1
        ));
    }
    out
}

fn format_skybox_trees_block(density: u32) -> String {
    let fmt_group = |scale: f32| -> String {
        let mut s = String::new();
        for (idx, &(x, y, sw, sh, ww, wh, rscale, amount)) in SKYBOX_TREE_SLOTS.iter().enumerate() {
            s.push_str(&format!(
                "\t\t\tModel{}\n\t\t\t{{\n\t\t\t\t\"sprite\" \"{x} {y} {sw} {sh} 512\"\n\t\t\t\t\"spritesize\" \"0.5 0.08 {ww} {wh}\"\n\t\t\t\t\"spriterandomscale\" \"{rscale:.2}\"\n\t\t\t\t\"detailOrientation\" \"2\"\n\t\t\t\t\"amount\" \"{:.3}\"\n\t\t\t\t\"upright\" \"1\"\n\t\t\t\t\"minangle\" \"0\"\n\t\t\t\t\"maxangle\" \"45\"\n\t\t\t}}\n",
                idx + 1,
                amount * scale
            ));
        }
        s
    };
    format!(
        "\t{SKYBOX_TREES_DETAIL_TYPE}\n\t{{\n\t\t\"density\" \"{density}\"\n\t\tGroup1\n\t\t{{\n\t\t\t\"alpha\" \"0.0\"\n{}\t\t}}\n\t\tGroup2\n\t\t{{\n\t\t\t\"alpha\" \"0.35\"\n{}\t\t}}\n\t\tGroup3\n\t\t{{\n\t\t\t\"alpha\" \"0.60\"\n\t\t}}\n\t}}\n",
        fmt_group(1.0),
        fmt_group(0.45)
    )
}

fn strip_managed_blocks(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut depth = 0i32;
    let mut skip_depth: Option<i32> = None;
    let mut pending_name: Option<String> = None;

    for line in src.lines() {
        let trimmed = line.split("//").next().unwrap_or("").trim();
        if let Some(sd) = skip_depth {
            depth += trimmed.chars().filter(|&c| c == '{').count() as i32;
            depth -= trimmed.chars().filter(|&c| c == '}').count() as i32;
            if depth < sd {
                skip_depth = None;
            }
            continue;
        }
        if depth == 1 && !trimmed.is_empty() && trimmed != "{" && trimmed != "}" {
            let head_raw = trimmed.split([' ', '\t', '{']).next().unwrap_or("");
            let head = head_raw.trim_matches('"').to_ascii_lowercase();
            if MANAGED_BLOCK_NAMES.contains(&head.as_str()) {
                if let Some(brace_pos) = trimmed.find('{') {
                    let opens = trimmed[brace_pos..].chars().filter(|&c| c == '{').count() as i32;
                    let closes = trimmed[brace_pos..].chars().filter(|&c| c == '}').count() as i32;
                    let new_depth = depth + opens - closes;
                    if new_depth > depth {
                        skip_depth = Some(depth + 1);
                        depth = new_depth;
                    }
                    continue;
                }
                if trimmed.trim_matches('"').to_ascii_lowercase() == head {
                    pending_name = Some(head);
                    continue;
                }
            }
        }
        if pending_name.is_some() && trimmed == "{" {
            pending_name = None;
            depth += 1;
            skip_depth = Some(depth);
            continue;
        }
        if let Some(old) = pending_name.take() {
            out.push_str(&format!("\t{old}\n"));
        }
        depth += trimmed.chars().filter(|&c| c == '{').count() as i32;
        depth -= trimmed.chars().filter(|&c| c == '}').count() as i32;
        out.push_str(line);
        out.push('\n');
    }
    out
}
