//! 3D-Skybox 3-ring biome terrain generator, `$forcecheap 1` ocean horizon, clustered conifer
//! groves, abyss cloud-sea sheets, and outer-ring `skyboxfade` overlay builder.
//!
//! Generates 1:16-scale sealed `TOOLS/TOOLSSKYBOX` enclosure slabs, 3 concentric sewn rings
//! (Ring 1 Power-3 border docking strip with `lightmap_scale = 4`, Ring 2 Power-3 sculpted
//! massifs, Ring 3 Power-2 distant horizon), optional 1:16 ocean & clustered conifer groves,
//! outer-ring `skyboxfade` overlays, and a `sky_camera` carrying **exact undivided** world
//! `fogstart`/`fogend` values.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::blend_layers::blend_layers;
use crate::disp_road_overlays::make_info_overlay;
use crate::model::{Block, Entity, Map, format_origin};
use crate::skybox_ring_field::SkyboxField;
use crate::skybox_ring_geom::{
    BLOCK_PREFIX, RingTileSpec, SKYBOX_SCALE, build_cloud_sheet, build_ocean_water_strips,
    build_sculpted_ring_tile, build_skybox_shell, collect_playable_xy_bounds,
    compute_fallback_border_z, detect_playable_water, finite_or, is_skybox_ring_block, max_side_id,
    parse_rgb_u8, snap_down_16, snap_up_16,
};
use crate::skybox_ring_noise::{SkyboxBiome, skybox_water_material_name};

/// Tag key stamped on entities emitted by [`build_3d_skybox_ring`] for idempotent replacement.
pub const SKYBOX_RING_TAG_KEY: &str = "_omni_63b_tag";
/// Tag value stamped on entities emitted by [`build_3d_skybox_ring`].
pub const SKYBOX_RING_TAG_VAL: &str = "skybox_3d_ring";
/// Safe maximum number of displacement side IDs attached to a single `info_overlay` (`<= 64`).
pub const MAX_OVERLAY_FACES: usize = 28;

const SHELL_PAD_XY_HU: f64 = 64.0;
const DEFAULT_RING_FOREST_MAT: &str = "omni_sky/skybox_forest_v1";
const DEFAULT_RING_TERRAIN_MAT: &str = "nature/blendrockgrass004a";
const DEFAULT_FOG_RGB: [u8; 3] = [185, 204, 226];
const DEFAULT_FOG_COLOR: &str = "185 204 226";
const DEFAULT_FOG_START: &str = "4096";
const DEFAULT_FOG_END: &str = "24576";
const DEFAULT_FOG_MAX_DENSITY: &str = "0.85";

/// Configuration for generating a 1:16-scale 3D-skybox outer ring around a playable map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkyboxRingConfig {
    pub sky_origin: [f64; 3],
    pub ridge_scale: f64,
    pub ring_extent_factor: f64,
    pub include_abyss_cloud_sea: bool,
    pub include_skybox_fade: bool,
    pub include_skybox_trees: bool,
    pub fog_color: String,
    pub ring_material: String,
}

impl Default for SkyboxRingConfig {
    fn default() -> Self {
        Self {
            sky_origin: [0.0, 0.0, -4096.0],
            ridge_scale: 1.0,
            ring_extent_factor: 4.5,
            include_abyss_cloud_sea: false,
            include_skybox_fade: true,
            include_skybox_trees: true,
            fog_color: DEFAULT_FOG_COLOR.to_owned(),
            ring_material: DEFAULT_RING_FOREST_MAT.to_owned(),
        }
    }
}

/// Generated blocks, entities, and summary counts returned by [`build_3d_skybox_ring`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkyboxRingOutput {
    pub blocks: Vec<Block>,
    pub entities: Vec<Entity>,
    pub ring_tile_count: usize,
    pub overlay_count: usize,
    pub cloud_layers: usize,
    pub sky_camera_id: String,
}

/// Deterministic `skyboxfade` material name derived from a fog RGB string (`"R G B"`).
pub fn skybox_fade_material_name(fog_color: &str) -> String {
    let [r, g, b] = parse_rgb_u8(fog_color, DEFAULT_FOG_RGB);
    format!("omni_sky/skyboxfade_{r:02x}{g:02x}{b:02x}")
}

/// Deterministic abyss cloud-sea layer material name derived from fog RGB and layer index.
pub fn cloud_abyss_sea_material_name(fog_color: &str, layer_idx: usize) -> String {
    let [r, g, b] = parse_rgb_u8(fog_color, DEFAULT_FOG_RGB);
    format!("omni_sky/cloud_abyss_sea_l{layer_idx}_{r:02x}{g:02x}{b:02x}")
}

/// Builds a sealed 1:16-scale 3-ring biome 3D-skybox compartment with seamless Ring-1 border
/// docking, sculpted alpine/mesa/canyon/coastal massifs, optional `$forcecheap 1` ocean horizon,
/// clustered 1:16 conifer groves, `sky_camera` (undivided world fog distances), optional abyss
/// cloud-sea sheets, and outer-ring `skyboxfade` overlays. Does not mutate `map`.
pub fn build_3d_skybox_ring(map: &Map, cfg: &SkyboxRingConfig) -> Result<SkyboxRingOutput, String> {
    let sky_origin = DVec3::from_array(cfg.sky_origin);
    if !sky_origin.is_finite() {
        return Err("sky_origin must be finite".to_owned());
    }
    let ridge_scale = finite_or(cfg.ridge_scale, 1.0).clamp(0.2, 2.5);
    let extent_factor = finite_or(cfg.ring_extent_factor, 4.5).clamp(1.2, 6.0);
    let playable_blocks: Vec<&Block> = map
        .blocks
        .iter()
        .filter(|b| !is_skybox_ring_block(b))
        .collect();
    if playable_blocks.is_empty() {
        return Err("map has no playable worldspawn blocks for 3D skybox ring".to_owned());
    }
    let disp_blocks: Vec<Block> = playable_blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        .map(|b| (*b).clone())
        .collect();
    let (w_min, w_max) = collect_playable_xy_bounds(&playable_blocks, &disp_blocks)
        .ok_or_else(|| "could not determine finite playable bounds".to_owned())?;
    let span = w_max - w_min;
    if span.x <= 16.0 || span.y <= 16.0 {
        return Err("playable bounds must exceed 16 HU in X and Y".to_owned());
    }

    let biome = SkyboxBiome::detect(map);
    let fallback_z = compute_fallback_border_z(&playable_blocks, &disp_blocks);
    let playable_water = detect_playable_water(&playable_blocks);
    let water_world_z = playable_water.as_ref().map(|(z, _)| *z);

    // 3 concentric world-HU ring widths: Ring 1 docks right onto ±half (1024 = 4*256 HU so vertex
    // #2 of Power-3 Ring 1 sits bit-exact on the playable rim), Ring 2 carries near/mid massifs,
    // Ring 3 reaches cleanly past fogend into distant horizon mist.
    let half_xy_w = span * 0.5;
    let overlap_w = if disp_blocks.is_empty() {
        0.0
    } else {
        256.0_f64.min(half_xy_w.x * 0.20).min(half_xy_w.y * 0.20)
    };
    let scale_reach = (extent_factor / 4.5).clamp(0.45, 1.6);
    let ring_widths_w = [
        1024.0_f64.min(half_xy_w.x.min(half_xy_w.y) * 0.65),
        5120.0 * scale_reach.min(1.15),
        16_384.0 * scale_reach,
    ];
    let inner_segs_x = if span.x >= 8192.0 { 8usize } else { 4usize };
    let inner_segs_y = if span.y >= 8192.0 { 8usize } else { 4usize };

    let mid_w = (w_min + w_max) * 0.5;
    let in_hx_w = half_xy_w.x - overlap_w;
    let in_hy_w = half_xy_w.y - overlap_w;
    let xs_w = ring_edges_1d(mid_w.x, in_hx_w, inner_segs_x, &ring_widths_w);
    let ys_w = ring_edges_1d(mid_w.y, in_hy_w, inner_segs_y, &ring_widths_w);
    let outer_half_w = DVec2::new(
        (xs_w[xs_w.len() - 1] - xs_w[0]) * 0.5,
        (ys_w[ys_w.len() - 1] - ys_w[0]) * 0.5,
    );

    let field = SkyboxField::new(
        biome,
        &disp_blocks,
        w_min,
        w_max,
        outer_half_w,
        overlap_w,
        ridge_scale,
        fallback_z,
        water_world_z,
    );

    let inv_scale = 1.0 / SKYBOX_SCALE;
    let xs_sky: Vec<f64> = xs_w.iter().map(|&x| sky_origin.x + x * inv_scale).collect();
    let ys_sky: Vec<f64> = ys_w.iter().map(|&y| sky_origin.y + y * inv_scale).collect();
    let out_min = DVec2::new(xs_sky[0], ys_sky[0]);
    let out_max = DVec2::new(xs_sky[xs_sky.len() - 1], ys_sky[ys_sky.len() - 1]);
    let mid_xy = (out_min + out_max) * 0.5;

    let base_sky_z = sky_origin.z + field.mean_perimeter_z() * inv_scale;
    let water_sky_z = water_world_z.map(|wz| sky_origin.z + wz * inv_scale);
    let tile_bot_z =
        snap_down_16(water_sky_z.map_or(base_sky_z - 32.0, |wz| base_sky_z.min(wz - 24.0) - 24.0));
    let (primary_mat, outer_mat) = resolve_ring_materials(cfg, biome);
    let primary_layers = blend_layers(&primary_mat);
    let outer_layers = outer_mat.as_deref().map(blend_layers);
    let has_outer_split = outer_mat.is_some();

    let n_rings = ring_widths_w.len();
    let in_c0 = n_rings;
    let in_c1 = n_rings + inner_segs_x;
    let in_r0 = n_rings;
    let in_r1 = n_rings + inner_segs_y;
    let cols_total = xs_sky.len() - 1;
    let rows_total = ys_sky.len() - 1;

    let mut next_side_id = max_side_id(map).saturating_add(1).max(1);
    let mut tile_blocks = Vec::new();
    let mut outer_fade_side_ids = Vec::new();
    let (mut min_ridge_z, mut max_ridge_z) = (base_sky_z, base_sky_z);

    for row in 0..rows_total {
        for col in 0..cols_total {
            if col >= in_c0 && col < in_c1 && row >= in_r0 && row < in_r1 {
                continue;
            }
            let ring_index = tile_ring_index(col, row, in_c0, in_c1, in_r0, in_r1);
            let power = if ring_index <= 2 { 3u8 } else { 2u8 };
            let use_outer = has_outer_split && ring_index >= 2;
            let mat = if use_outer {
                outer_mat.as_deref().unwrap_or(&primary_mat)
            } else {
                &primary_mat
            };
            let layers = if use_outer {
                outer_layers.unwrap_or(primary_layers)
            } else {
                primary_layers
            };
            let nbr_ring = |c: isize, r: isize| -> Option<usize> {
                if c < 0 || r < 0 || c as usize >= cols_total || r as usize >= rows_total {
                    return None;
                }
                let (cu, ru) = (c as usize, r as usize);
                if cu >= in_c0 && cu < in_c1 && ru >= in_r0 && ru < in_r1 {
                    return None;
                }
                Some(tile_ring_index(cu, ru, in_c0, in_c1, in_r0, in_r1))
            };
            let (ci, ri) = (col as isize, row as isize);
            let spec = RingTileSpec {
                col,
                row,
                ring_index,
                power,
                x0_sky: xs_sky[col],
                x1_sky: xs_sky[col + 1],
                y0_sky: ys_sky[row],
                y1_sky: ys_sky[row + 1],
                sew_w: power > 2 && nbr_ring(ci - 1, ri).is_some_and(|nr| nr > 2),
                sew_e: power > 2 && nbr_ring(ci + 1, ri).is_some_and(|nr| nr > 2),
                sew_s: power > 2 && nbr_ring(ci, ri - 1).is_some_and(|nr| nr > 2),
                sew_n: power > 2 && nbr_ring(ci, ri + 1).is_some_and(|nr| nr > 2),
                seam_rock_w: has_outer_split
                    && nbr_ring(ci - 1, ri).is_some_and(|nr| (nr >= 2) != use_outer),
                seam_rock_e: has_outer_split
                    && nbr_ring(ci + 1, ri).is_some_and(|nr| (nr >= 2) != use_outer),
                seam_rock_s: has_outer_split
                    && nbr_ring(ci, ri - 1).is_some_and(|nr| (nr >= 2) != use_outer),
                seam_rock_n: has_outer_split
                    && nbr_ring(ci, ri + 1).is_some_and(|nr| (nr >= 2) != use_outer),
            };
            let sid = next_side_id;
            next_side_id = next_side_id.saturating_add(1);
            let (blk, lo_z, hi_z) = build_sculpted_ring_tile(
                &spec,
                sky_origin,
                tile_bot_z,
                base_sky_z,
                mat,
                layers,
                use_outer && biome == SkyboxBiome::Alpine,
                sid,
                &field,
            )?;
            min_ridge_z = min_ridge_z.min(lo_z);
            max_ridge_z = max_ridge_z.max(hi_z);
            if ring_index == n_rings {
                outer_fade_side_ids.push(sid);
            }
            tile_blocks.push(blk);
        }
    }

    let effective_fog_color = resolve_effective_fog_color(map, &cfg.fog_color);
    let sky_camera_id = format!("{BLOCK_PREFIX}camera");
    let mut entities = vec![build_sky_camera(
        &sky_camera_id,
        sky_origin,
        map,
        &effective_fog_color,
    )];

    if cfg.include_skybox_trees {
        entities.extend(field.build_clustered_trees(sky_origin));
    }

    let (mut cloud_layers, mut min_content_z) = (0, tile_bot_z.min(min_ridge_z).min(sky_origin.z));
    if cfg.include_abyss_cloud_sea {
        for (idx, top_z) in [
            snap_down_16(base_sky_z - 16.0),
            snap_down_16(base_sky_z - 40.0),
        ]
        .into_iter()
        .enumerate()
        {
            min_content_z = min_content_z.min(top_z - 16.0);
            let mat = cloud_abyss_sea_material_name(&effective_fog_color, idx);
            entities.push(build_cloud_sheet(
                idx,
                out_min,
                out_max,
                top_z - 16.0,
                top_z,
                &mat,
            )?);
            cloud_layers += 1;
        }
    }

    // Extended `$forcecheap 1` 1:16 ocean perimeter strips reaching the visual horizon (+81,920
    // world HU) on open-sea sides so Coast and Islands never expose a lower skybox band beyond sea.
    // Note: Source `Water` sets `SURF_NO_DECALS`, so `skyboxfade` overlays stay on Ring-3 terrain
    // only while `sky_camera` distance fog smoothly blends the distant ocean into horizon mist.
    let mut water_blocks = Vec::new();
    let mut horizon_min = out_min;
    let mut horizon_max = out_max;
    let ocean_pad = 5120.0;
    if let Some((water_z, _)) = playable_water
        && field.open_sea.any()
    {
        let in_sky_min = DVec2::new(
            sky_origin.x + w_min.x * inv_scale,
            sky_origin.y + w_min.y * inv_scale,
        );
        let in_sky_max = DVec2::new(
            sky_origin.x + w_max.x * inv_scale,
            sky_origin.y + w_max.y * inv_scale,
        );
        let sea_min = DVec2::new(
            if field.open_sea.west || field.open_sea.south || field.open_sea.north {
                out_min.x - ocean_pad
            } else {
                out_min.x
            },
            if field.open_sea.south || field.open_sea.west || field.open_sea.east {
                out_min.y - ocean_pad
            } else {
                out_min.y
            },
        );
        let sea_max = DVec2::new(
            if field.open_sea.east || field.open_sea.south || field.open_sea.north {
                out_max.x + ocean_pad
            } else {
                out_max.x
            },
            if field.open_sea.north || field.open_sea.west || field.open_sea.east {
                out_max.y + ocean_pad
            } else {
                out_max.y
            },
        );
        horizon_min = horizon_min.min(sea_min);
        horizon_max = horizon_max.max(sea_max);
        let top_z = sky_origin.z + water_z * inv_scale;
        let bot_z = snap_down_16((top_z - 16.0).min(min_ridge_z - 4.0));
        min_content_z = min_content_z.min(bot_z);
        let water_mat = skybox_water_material_name(&effective_fog_color);
        let (w_blks, _) = build_ocean_water_strips(
            in_sky_min,
            in_sky_max,
            sea_min,
            sea_max,
            bot_z,
            top_z,
            &water_mat,
            field.open_sea.south,
            field.open_sea.north,
            field.open_sea.west,
            field.open_sea.east,
            &mut next_side_id,
        )?;
        water_blocks = w_blks;
    }

    let mut overlay_count = 0usize;
    if cfg.include_skybox_fade && !outer_fade_side_ids.is_empty() {
        let fade_mat = skybox_fade_material_name(&effective_fog_color);
        let orig = DVec3::new(mid_xy.x, mid_xy.y, base_sky_z);
        outer_fade_side_ids.sort_unstable();
        outer_fade_side_ids.dedup();
        let ring_half = (out_max - out_min) * 0.5;
        for chunk in outer_fade_side_ids.chunks(MAX_OVERLAY_FACES) {
            let mut ov = make_info_overlay(
                format!("{BLOCK_PREFIX}fade_ov_{overlay_count}"),
                &fade_mat,
                orig,
                DVec3::Z,
                DVec3::X,
                ring_half.x,
                ring_half.y,
                1.0,
                chunk,
            );
            ov.properties.insert(
                SKYBOX_RING_TAG_KEY.to_owned(),
                SKYBOX_RING_TAG_VAL.to_owned(),
            );
            entities.push(ov);
            overlay_count += 1;
        }
    }

    let shell_min = DVec3::new(
        snap_down_16((horizon_min.x - SHELL_PAD_XY_HU).min(sky_origin.x - SHELL_PAD_XY_HU)),
        snap_down_16((horizon_min.y - SHELL_PAD_XY_HU).min(sky_origin.y - SHELL_PAD_XY_HU)),
        snap_down_16(min_content_z - SHELL_PAD_XY_HU),
    );
    let shell_max = DVec3::new(
        snap_up_16((horizon_max.x + SHELL_PAD_XY_HU).max(sky_origin.x + SHELL_PAD_XY_HU)),
        snap_up_16((horizon_max.y + SHELL_PAD_XY_HU).max(sky_origin.y + SHELL_PAD_XY_HU)),
        snap_up_16(max_ridge_z.max(sky_origin.z) + 128.0),
    );
    let mut blocks = build_skybox_shell(shell_min, shell_max)?;
    let ring_tile_count = tile_blocks.len();
    blocks.extend(tile_blocks);
    blocks.extend(water_blocks);
    Ok(SkyboxRingOutput {
        blocks,
        entities,
        ring_tile_count,
        overlay_count,
        cloud_layers,
        sky_camera_id,
    })
}

fn ring_edges_1d(center: f64, inner_half: f64, inner_segs: usize, widths: &[f64]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(widths.len());
    let mut acc = 0.0;
    for &w in widths {
        acc += w;
        cum.push(acc);
    }
    let mut out = Vec::with_capacity(2 * widths.len() + inner_segs + 1);
    for &off in cum.iter().rev() {
        out.push(center - inner_half - off);
    }
    for i in 0..=inner_segs {
        let t = i as f64 / inner_segs.max(1) as f64;
        out.push(center - inner_half + 2.0 * inner_half * t);
    }
    for &off in &cum {
        out.push(center + inner_half + off);
    }
    out
}

fn tile_ring_index(
    col: usize,
    row: usize,
    in_c0: usize,
    in_c1: usize,
    in_r0: usize,
    in_r1: usize,
) -> usize {
    let dx = if col < in_c0 {
        in_c0 - col
    } else if col >= in_c1 {
        col - in_c1 + 1
    } else {
        0
    };
    let dy = if row < in_r0 {
        in_r0 - row
    } else if row >= in_r1 {
        row - in_r1 + 1
    } else {
        0
    };
    dx.max(dy).max(1)
}

fn build_sky_camera(id: &str, origin: DVec3, map: &Map, cfg_color: &str) -> Entity {
    let fallback_color = if cfg_color.trim().is_empty() {
        DEFAULT_FOG_COLOR
    } else {
        cfg_color.trim()
    };
    let ctrl = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"));
    let pick = |k, fb: &str| ctrl.and_then(|c| prop_ci(c, k)).unwrap_or(fb).to_owned();
    // Exact UNDIVIDED fogstart/fogend copied from env_fog_controller (Source divides internally).
    let mut cam = Entity::point(id, "sky_camera")
        .with_property("origin", format_origin(origin))
        .with_property("scale", "16")
        .with_property("fogenable", "1")
        .with_property("fogblend", pick("fogblend", "0"))
        .with_property("use_angles", pick("use_angles", "0"))
        .with_property("fogcolor", pick("fogcolor", fallback_color))
        .with_property("fogstart", pick("fogstart", DEFAULT_FOG_START))
        .with_property("fogend", pick("fogend", DEFAULT_FOG_END))
        .with_property(
            "fogmaxdensity",
            pick("fogmaxdensity", DEFAULT_FOG_MAX_DENSITY),
        )
        .with_property(SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL);
    if let Some(ctrl) = ctrl {
        for key in ["fogcolor2", "fogdir"] {
            if let Some(val) = prop_ci(ctrl, key) {
                cam = cam.with_property(key, val);
            }
        }
    }
    cam
}

fn resolve_ring_materials(cfg: &SkyboxRingConfig, biome: SkyboxBiome) -> (String, Option<String>) {
    let trimmed = cfg.ring_material.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(DEFAULT_RING_FOREST_MAT) {
        if !cfg.include_skybox_trees && biome == SkyboxBiome::Generic {
            return (DEFAULT_RING_TERRAIN_MAT.to_owned(), None);
        }
        return (
            biome.primary_material().to_owned(),
            biome.outer_material().map(str::to_owned),
        );
    }
    (trimmed.to_owned(), None)
}

fn resolve_effective_fog_color(map: &Map, cfg_color: &str) -> String {
    let trimmed = cfg_color.trim();
    if !trimmed.is_empty() && trimmed != DEFAULT_FOG_COLOR {
        return trimmed.to_owned();
    }
    map.entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
        .and_then(|c| prop_ci(c, "fogcolor"))
        .unwrap_or(DEFAULT_FOG_COLOR)
        .to_owned()
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
