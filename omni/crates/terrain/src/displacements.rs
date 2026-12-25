use std::sync::Arc;

use glam::{DVec2, DVec3};
use omni_map::{Block, DisplacementGrid, Entity};
use serde::{Deserialize, Serialize};

use crate::heightfield::HeightField;
use crate::roads::{RoadSpline, nearest_road_clearance};
use crate::vegetation::{ScatterConfig, scatter_props};

/// Always Power-3 (`9 x 9` vertices per patch — never Power-4 per Empires/Source guidelines).
pub const DISP_POWER: u32 = 3;
pub const DISP_SIDE_VERTS: usize = (1 << DISP_POWER) + 1; // 9

/// Kept below the 2048 HU at which the geometry check warns; overhangs and stitching need the rest.
const MAX_VERTEX_LIFT_HU: f64 = 1920.0;

/// Configuration for Power-3 VMF displacement patch generation and nodraw cavity sealing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplacementConfig {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub terrain_material: String,
    pub sealer_depth_hu: f64,
    pub road_alpha_blend: bool,
}

impl Default for DisplacementConfig {
    fn default() -> Self {
        Self {
            tiles_x: 4,
            tiles_y: 4,
            terrain_material: "COMMON/NATURE/BLEND_GRASS_MUD_003".to_owned(),
            sealer_depth_hu: 128.0,
            road_alpha_blend: true,
        }
    }
}

/// Stitch-verification metadata for one exported Power-3 displacement patch + nodraw sealer.
#[derive(Debug, Clone, PartialEq)]
pub struct DispPatchSummary {
    pub tile_x: usize,
    pub tile_y: usize,
    pub block_id: String,
    pub sealer_id: String,
    pub edge_heights_west: [f64; DISP_SIDE_VERTS],
    pub edge_heights_east: [f64; DISP_SIDE_VERTS],
    pub edge_heights_south: [f64; DISP_SIDE_VERTS],
    pub edge_heights_north: [f64; DISP_SIDE_VERTS],
    pub min_surface_z: f64,
    pub sealer_top_z: f64,
    pub sealer_bottom_z: f64,
}

/// Exports `hf` as seamlessly stitched Power-3 (`9x9`) VMF displacement blocks (`Face::displacement`)
/// paired with continuous `TOOLS/TOOLSNODRAW` sealing brushes underneath so VBSP never leaks.
pub fn build_displacement_patches(
    hf: &HeightField,
    roads: &[RoadSpline],
    cfg: &DisplacementConfig,
) -> Result<(Vec<Block>, Vec<DispPatchSummary>), String> {
    let tiles_x = cfg.tiles_x.max(1);
    let tiles_y = cfg.tiles_y.max(1);
    let span = hf.world_max - hf.world_min;
    if span.x <= 1.0 || span.y <= 1.0 {
        return Err("heightfield world bounds must have positive extent".to_owned());
    }

    let (global_min_z, global_max_z) = hf.min_max_height();
    // Sealers are structural brushes, so both faces stay on the 16 HU grid.
    let sealer_bottom_z = snap_down(global_min_z - cfg.sealer_depth_hu.max(64.0));
    // Vertices may not lie too far from their flat tile, so high mountains get theirs halfway up.
    let tallest = (global_max_z - hf.base_z).max(hf.base_z - global_min_z);
    let base_z = if tallest > MAX_VERTEX_LIFT_HU {
        snap_down((global_min_z + global_max_z) * 0.5)
    } else {
        hf.base_z
    };
    let disp_thickness = 16.0;

    let mut blocks = Vec::with_capacity(tiles_x * tiles_y * 2);
    let mut summaries = Vec::with_capacity(tiles_x * tiles_y);

    for ty in 0..tiles_y {
        let y0 = tile_coord(hf.world_min.y, hf.world_max.y, ty, tiles_y);
        let y1 = tile_coord(hf.world_min.y, hf.world_max.y, ty + 1, tiles_y);

        for tx in 0..tiles_x {
            let x0 = tile_coord(hf.world_min.x, hf.world_max.x, tx, tiles_x);
            let x1 = tile_coord(hf.world_min.x, hf.world_max.x, tx + 1, tiles_x);

            let mut heights_z = [0.0f64; DISP_SIDE_VERTS * DISP_SIDE_VERTS];
            let mut alphas = [0.0f32; DISP_SIDE_VERTS * DISP_SIDE_VERTS];
            let mut patch_min_z = f64::INFINITY;

            for r in 0..DISP_SIDE_VERTS {
                let y = interp_edge(y0, y1, r, DISP_SIDE_VERTS - 1);
                let row_offset = r * DISP_SIDE_VERTS;
                for c in 0..DISP_SIDE_VERTS {
                    let x = interp_edge(x0, x1, c, DISP_SIDE_VERTS - 1);
                    let z = hf.sample_height(x, y);
                    let idx = row_offset + c;
                    heights_z[idx] = z;
                    if z < patch_min_z {
                        patch_min_z = z;
                    }
                    if cfg.road_alpha_blend
                        && let Some((dist, half_w)) =
                            nearest_road_clearance(DVec2::new(x, y), roads)
                        && dist <= half_w + 64.0
                    {
                        let t = ((half_w + 64.0 - dist) / 64.0).clamp(0.0, 1.0);
                        alphas[idx] = (t * 255.0).round() as f32;
                    }
                }
            }

            let disp_id = format!("disp_{tx}_{ty}");
            let mut disp_block = Block::from_aabb(
                disp_id.clone(),
                DVec3::new(x0, y0, base_z - disp_thickness),
                DVec3::new(x1, y1, base_z),
                &cfg.terrain_material,
            )
            .map_err(|e| e.to_string())?;
            disp_block.name = Some(disp_id.clone());

            let disp = Arc::new(
                DisplacementGrid::from_height_grid(
                    DISP_POWER as u8,
                    [x0, y0, base_z],
                    base_z,
                    &heights_z,
                    &alphas,
                )
                .map_err(|e| e.to_string())?,
            );
            let safe_lm_scale = safe_displacement_lightmap_scale((x1 - x0).abs(), (y1 - y0).abs());
            // Attach displacement grid strictly to the +Z top face; set other 5 faces to TOOLSNODRAW.
            for face in &mut disp_block.faces {
                if face.plane.normal.z > 0.9 {
                    face.displacement = Some(Arc::clone(&disp));
                    face.lightmap_scale = safe_lm_scale;
                } else {
                    face.material = "TOOLS/TOOLSNODRAW".to_owned();
                }
            }

            // Solid TOOLS/TOOLSNODRAW cavity sealer sitting cleanly beneath this displacement tile
            // down to the shared `sealer_bottom_z` datum so adjacent tiles seal continuously.
            let sealer_top_z = snap_down(patch_min_z - 16.0).max(sealer_bottom_z + 16.0);
            let sealer_id = format!("disp_sealer_{tx}_{ty}");
            let mut sealer_block = Block::from_aabb(
                sealer_id.clone(),
                DVec3::new(x0, y0, sealer_bottom_z),
                DVec3::new(x1, y1, sealer_top_z),
                "TOOLS/TOOLSNODRAW",
            )
            .map_err(|e| e.to_string())?;
            sealer_block.name = Some(sealer_id.clone());

            let mut edge_west = [0.0; DISP_SIDE_VERTS];
            let mut edge_east = [0.0; DISP_SIDE_VERTS];
            let mut edge_south = [0.0; DISP_SIDE_VERTS];
            let mut edge_north = [0.0; DISP_SIDE_VERTS];
            let north_offset = (DISP_SIDE_VERTS - 1) * DISP_SIDE_VERTS;
            for i in 0..DISP_SIDE_VERTS {
                edge_west[i] = heights_z[i * DISP_SIDE_VERTS];
                edge_east[i] = heights_z[i * DISP_SIDE_VERTS + (DISP_SIDE_VERTS - 1)];
                edge_south[i] = heights_z[i];
                edge_north[i] = heights_z[north_offset + i];
            }

            summaries.push(DispPatchSummary {
                tile_x: tx,
                tile_y: ty,
                block_id: disp_id,
                sealer_id,
                edge_heights_west: edge_west,
                edge_heights_east: edge_east,
                edge_heights_south: edge_south,
                edge_heights_north: edge_north,
                min_surface_z: patch_min_z,
                sealer_top_z,
                sealer_bottom_z,
            });

            blocks.push(disp_block);
            blocks.push(sealer_block);
        }
    }

    Ok((blocks, summaries))
}

/// One-call builder producing ready-to-insert `omni_map` terrain blocks (Power-3 displacements +
/// nodraw cavity sealers) and terrain-snapped Empires-compliant `prop_static` entities.
pub fn build_terrain_map_layer(
    hf: &HeightField,
    roads: &[RoadSpline],
    disp_cfg: &DisplacementConfig,
    scatter_cfg: &ScatterConfig,
) -> Result<(Vec<Block>, Vec<Entity>), String> {
    let (blocks, _) = build_displacement_patches(hf, roads, disp_cfg)?;
    let props = scatter_props(hf, roads, scatter_cfg)?;
    Ok((blocks, props))
}

fn snap_down(z: f64) -> f64 {
    (z / 16.0).floor() * 16.0
}

fn tile_coord(min_v: f64, max_v: f64, index: usize, count: usize) -> f64 {
    if index == 0 {
        min_v
    } else if index == count {
        max_v
    } else {
        min_v + (max_v - min_v) * (index as f64) / (count as f64)
    }
}

#[inline]
fn interp_edge(v0: f64, v1: f64, step: usize, max_step: usize) -> f64 {
    if step == 0 {
        v0
    } else if step == max_step {
        v1
    } else {
        v0 + (v1 - v0) * (step as f64) / (max_step as f64)
    }
}

/// Steps displacement `lightmap_scale` (`16 -> 32 -> 64 -> 128`) up whenever tile span would
/// exceed Source VBSP's `MAX_DISP_LIGHTMAP_DIM_WITHOUT_BORDER` (`125`, guarded at `124.0`).
pub fn safe_displacement_lightmap_scale(span_x_hu: f64, span_y_hu: f64) -> u32 {
    let max_span = span_x_hu.abs().max(span_y_hu.abs());
    let mut scale = 16u32;
    while max_span / f64::from(scale) > 124.0 && scale < 128 {
        scale *= 2;
    }
    scale
}
