//! Unified landscape pipeline: custom heightmaps, prefab pockets, tank ramps/corridors,
//! slope/corridor blend alpha, optional cliff overhangs, and optional prop scattering.

use std::sync::Arc;

use glam::DVec2;
use omni_map::{BlendLayers, Block, DisplacementGrid, Entity, TrackMark, blend_layers};
use serde::{Deserialize, Serialize};

use crate::archetypes::LandscapeArchetype;
use crate::battlefield::{Around, Gardener, Painter, map_scale, shape_battlefield};
use crate::displacements::{DISP_SIDE_VERTS, DisplacementConfig, build_displacement_patches};
use crate::erosion::{ErosionConfig, MAX_CLEANLY_LIT_SLOPE_DEG, erode_heightfield, limit_slope};
use crate::heightfield::HeightField;
pub use crate::overhangs::apply_cliff_overhangs;
use crate::overhangs::collect_protected_zones;
pub use crate::pads::{apply_prefab_pockets, carve_ramps_and_corridors};
use crate::roads::RoadSpline;
use crate::terrain_base::terrain_base;
use crate::tex_synth::synth_material_name;
use crate::vegetation::{ScatterConfig, scatter_props};

/// Normalized `[0..1]` grayscale heightmap grid for deterministic bilinear resampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomHeightmapGrid {
    pub width: usize,
    pub height: usize,
    pub samples_norm: Vec<f32>,
}

/// Linear ramp/corridor grading specification linking two world XY points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RampCorridorSpec {
    pub start: [f64; 2],
    pub end: [f64; 2],
    pub width_hu: f64,
    pub start_z: Option<f64>,
    pub end_z: Option<f64>,
    pub bank_blend_hu: f64,
}

/// Circular flattened build pocket for prefab/base placement with smooth quintic apron blend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabPocketSpec {
    pub id: String,
    pub center: [f64; 2],
    pub radius_hu: f64,
    pub blend_hu: f64,
    pub target_z: Option<f64>,
    pub yaw_deg: f64,
}

/// Resolved world-space origin and yaw of a flattened prefab pocket after generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPocket {
    pub id: String,
    pub origin_hu: [f64; 3],
    pub radius_hu: f64,
    pub yaw_deg: f64,
}

/// Outer part of a landscape, on each side, that runs out to flat ground around it.
const RIM_SHARE: f64 = 0.16;

/// Full deterministic configuration for Empires landscape generation and Power-3 tile export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LandscapeConfig {
    pub archetype: LandscapeArchetype,
    pub width: usize,
    pub height: usize,
    pub world_min: DVec2,
    pub world_max: DVec2,
    pub base_z: f64,
    pub amplitude_hu: f64,
    pub seed: u64,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub terrain_material: String,
    pub erosion: ErosionConfig,
    pub cliff_overhangs: bool,
    pub cliff_overhang_depth_hu: f64,
    pub corridors: Vec<RampCorridorSpec>,
    pub pockets: Vec<PrefabPocketSpec>,
    pub custom_heightmap: Option<CustomHeightmapGrid>,
    pub scatter: Option<ScatterConfig>,
    pub auto_foundation_structures: bool,
    pub collar_width_hu: f64,
    pub synthesize_textures: bool,
    /// Height of flat ground around the landscape. Its edge then runs out level there instead of
    /// ending in mountains along the map border.
    #[serde(default)]
    pub rim_z: Option<f64>,
}

impl Default for LandscapeConfig {
    fn default() -> Self {
        let archetype = LandscapeArchetype::Highlands;
        Self {
            archetype,
            width: 65,
            height: 65,
            world_min: DVec2::new(-2048.0, -2048.0),
            world_max: DVec2::new(2048.0, 2048.0),
            base_z: 0.0,
            amplitude_hu: 512.0,
            seed: 42,
            tiles_x: 4,
            tiles_y: 4,
            terrain_material: archetype.default_material().to_owned(),
            erosion: ErosionConfig::default(),
            cliff_overhangs: false,
            cliff_overhang_depth_hu: 28.0,
            corridors: Vec::new(),
            pockets: Vec::new(),
            custom_heightmap: None,
            scatter: None,
            auto_foundation_structures: false,
            collar_width_hu: 128.0,
            synthesize_textures: false,
            rim_z: None,
        }
    }
}

impl LandscapeConfig {
    /// Water level that suits coast and island landscapes, on the 16 HU grid.
    pub fn shore_z(&self) -> f64 {
        self.base_z + (self.amplitude_hu * 0.03 / 16.0).round() * 16.0
    }
}

/// Complete output of `build_landscape_layer`.
#[derive(Debug, Clone, PartialEq)]
pub struct LandscapeBuildOutput {
    pub heightfield: HeightField,
    pub blocks: Vec<Block>,
    pub props: Vec<Entity>,
    pub pockets: Vec<ResolvedPocket>,
    /// Tracks along the routes where the ground material cannot show them.
    pub tracks: Vec<TrackMark>,
    pub overhang_vertices: usize,
}

/// Bilinearly resamples normalized `[0..1]` samples from `grid` into a `HeightField`.
pub fn heightfield_from_custom_grid(
    grid: &CustomHeightmapGrid,
    width: usize,
    height: usize,
    world_min: DVec2,
    world_max: DVec2,
    base_z: f64,
    amplitude_hu: f64,
) -> Result<HeightField, String> {
    if grid.width < 2 || grid.height < 2 {
        return Err("custom heightmap grid must be at least 2x2".to_owned());
    }
    let expected = grid
        .width
        .checked_mul(grid.height)
        .ok_or_else(|| "custom heightmap dimensions overflowed".to_owned())?;
    if grid.samples_norm.len() != expected {
        return Err(format!(
            "custom heightmap sample count mismatch: expected {expected}, got {}",
            grid.samples_norm.len()
        ));
    }
    validate_bounds_and_params(world_min, world_max, base_z, amplitude_hu)?;

    let mut hf = HeightField::flat(width, height, world_min, world_max, base_z);
    let src_max_x = (grid.width - 1) as f64;
    let src_max_y = (grid.height - 1) as f64;
    let dst_max_x = (hf.width - 1) as f64;
    let dst_max_y = (hf.height - 1) as f64;

    for gy in 0..hf.height {
        let sy = (gy as f64) / dst_max_y * src_max_y;
        let y0 = (sy.floor() as usize).min(grid.height - 1);
        let y1 = (y0 + 1).min(grid.height - 1);
        let ty = sy - (y0 as f64);
        for gx in 0..hf.width {
            let sx = (gx as f64) / dst_max_x * src_max_x;
            let x0 = (sx.floor() as usize).min(grid.width - 1);
            let x1 = (x0 + 1).min(grid.width - 1);
            let tx = sx - (x0 as f64);

            let s00 = read_norm_sample(grid, x0, y0)?;
            let s10 = read_norm_sample(grid, x1, y0)?;
            let s01 = read_norm_sample(grid, x0, y1)?;
            let s11 = read_norm_sample(grid, x1, y1)?;
            let norm = lerp(lerp(s00, s10, tx), lerp(s01, s11, tx), ty);
            hf.set(gx, gy, base_z + norm * amplitude_hu);
        }
    }
    Ok(hf)
}

/// Shapes the terrain around all corridors and pockets (or loads the custom heightmap), then
/// levels the pockets.
pub fn generate_landscape_heightfield(
    cfg: &LandscapeConfig,
) -> Result<(HeightField, Vec<ResolvedPocket>), String> {
    shape_landscape(cfg).map(|(hf, _, pockets)| (hf, pockets))
}

/// Terrain, distances around the routes (only for procedural terrain) and leveled pockets.
fn shape_landscape(
    cfg: &LandscapeConfig,
) -> Result<(HeightField, Vec<Around>, Vec<ResolvedPocket>), String> {
    validate_bounds_and_params(cfg.world_min, cfg.world_max, cfg.base_z, cfg.amplitude_hu)?;
    let (mut hf, around) = match &cfg.custom_heightmap {
        Some(grid) => {
            let mut hf = heightfield_from_custom_grid(
                grid,
                cfg.width,
                cfg.height,
                cfg.world_min,
                cfg.world_max,
                cfg.base_z,
                cfg.amplitude_hu,
            )?;
            erode_heightfield(&mut hf, &cfg.erosion);
            // Grade corridors first, then stamp prefab pockets so flat build pads stay dead-flat
            // even when a sloped ramp corridor meets the pocket apron.
            carve_ramps_and_corridors(&mut hf, &cfg.corridors);
            (hf, Vec::new())
        }
        None => {
            let mut hf = HeightField::flat(
                cfg.width,
                cfg.height,
                cfg.world_min,
                cfg.world_max,
                cfg.base_z,
            );
            let around = shape_battlefield(
                &mut hf,
                cfg.archetype,
                cfg.amplitude_hu,
                cfg.seed,
                &cfg.corridors,
                &cfg.pockets,
                &cfg.erosion,
                cfg.rim_z.is_some(),
            );
            limit_slope(&mut hf, MAX_CLEANLY_LIT_SLOPE_DEG);
            (hf, around)
        }
    };
    if let Some(z) = cfg.rim_z {
        run_out_level(&mut hf, z);
    }
    let pockets = apply_prefab_pockets(&mut hf, &cfg.pockets);
    if let Some(z) = cfg.rim_z {
        let (w, h) = (hf.width, hf.height);
        for (i, slot) in hf.heights.iter_mut().enumerate().take(w * h) {
            if i % w == 0 || i % w == w - 1 || i / w == 0 || i / w == h - 1 {
                *slot = z;
            }
        }
    }
    Ok((hf, around, pockets))
}

/// Leads the outer part of the terrain evenly to the height `z` at its edge.
fn run_out_level(hf: &mut HeightField, z: f64) {
    let (lo, hi) = (hf.world_min, hf.world_max);
    let width = (hi - lo).min_element() * RIM_SHARE;
    for gy in 0..hf.height {
        for gx in 0..hf.width {
            let p = hf.grid_to_world(gx, gy);
            let edge = (p - lo).min(hi - p).min_element();
            let t = (edge / width).clamp(0.0, 1.0);
            let share = t * t * (3.0 - 2.0 * t);
            hf.set(gx, gy, lerp(z, hf.get(gx, gy), share));
        }
    }
}

/// Builds the full terrain layer: heightfield, Power-3 displacements with slope/corridor blend
/// alphas, optional foldback-free cliff overhangs, and optional prop scattering.
pub fn build_landscape_layer(cfg: &LandscapeConfig) -> Result<LandscapeBuildOutput, String> {
    let (hf, around, pockets) = shape_landscape(cfg)?;
    let terrain_material = if cfg.synthesize_textures {
        synth_material_name(cfg.archetype.default_synth_preset(), cfg.seed)
    } else {
        cfg.terrain_material.clone()
    };
    let disp_cfg = DisplacementConfig {
        tiles_x: cfg.tiles_x,
        tiles_y: cfg.tiles_y,
        terrain_material: terrain_material.clone(),
        sealer_depth_hu: cfg.collar_width_hu.max(64.0),
        road_alpha_blend: false,
    };
    let (mut blocks, _) = build_displacement_patches(&hf, &[], &disp_cfg)?;
    let layers = match blend_layers(&terrain_material) {
        _ if cfg.synthesize_textures => BlendLayers::GroundThenRock,
        layers => layers,
    };
    let tracks = if terrain_material.eq_ignore_ascii_case(cfg.archetype.default_material()) {
        Painter {
            hf: &hf,
            archetype: cfg.archetype,
            tiles: (cfg.tiles_x.max(1), cfg.tiles_y.max(1)),
            amplitude_hu: cfg.amplitude_hu,
            shore_z: cfg.shore_z(),
            seed: cfg.seed,
            corridors: &cfg.corridors,
            pockets: &cfg.pockets,
        }
        .paint(&mut blocks)
    } else {
        enrich_displacement_alphas(&hf, &mut blocks, &cfg.corridors, layers, cfg.shore_z());
        Vec::new()
    };

    let overhang_vertices = if cfg.cliff_overhangs {
        let protected = collect_protected_zones(&pockets, &cfg.corridors);
        apply_cliff_overhangs(
            &mut blocks,
            cfg.cliff_overhang_depth_hu,
            cfg.seed,
            &protected,
        )
    } else {
        0
    };

    if let Some(scatter) = &cfg.scatter {
        scatter.props.check()?;
    }
    let props = if let Some(scatter_cfg) = &cfg.scatter
        && scatter_cfg.species.is_empty()
        && !around.is_empty()
    {
        Gardener {
            hf: &hf,
            around: &around,
            archetype: cfg.archetype,
            terrain_seed: cfg.seed,
            seed: scatter_cfg.seed,
            scale: map_scale(&hf),
            water_z: cfg.archetype.has_sea().then(|| cfg.shore_z()),
            pockets: &pockets,
            spacing_hu: scatter_cfg.spacing_hu.max(64.0),
            max_props: scatter_cfg.max_props,
            props: &scatter_cfg.props,
        }
        .plant()
    } else if let Some(scatter_cfg) = &cfg.scatter {
        let roads: Vec<RoadSpline> = cfg
            .corridors
            .iter()
            .map(|c| RoadSpline {
                points: vec![DVec2::from_array(c.start), DVec2::from_array(c.end)],
                width_hu: c.width_hu,
                shoulder_hu: c.bank_blend_hu,
                max_grade_deg: 28.0,
            })
            .collect();
        let mut scattered = scatter_props(&hf, &roads, scatter_cfg)?;
        scattered.retain(|ent| {
            let Some(origin) = ent.origin() else {
                return false;
            };
            let pxy = DVec2::new(origin.x, origin.y);
            !pockets.iter().any(|pk| {
                pxy.distance(DVec2::new(pk.origin_hu[0], pk.origin_hu[1])) <= pk.radius_hu
            })
        });
        scattered
    } else {
        Vec::new()
    };

    // One slab and a few large boxes instead of one sealing block per tile keep VVIS fast.
    let mut blocks: Vec<Block> = blocks.into_iter().step_by(2).collect();
    blocks.extend(terrain_base(
        &hf,
        cfg.collar_width_hu,
        cfg.archetype.has_sea().then(|| cfg.shore_z()),
    )?);

    Ok(LandscapeBuildOutput {
        heightfield: hf,
        blocks,
        props,
        pockets,
        tracks,
        overhang_vertices,
    })
}

fn enrich_displacement_alphas(
    hf: &HeightField,
    blocks: &mut [Block],
    corridors: &[RampCorridorSpec],
    layers: BlendLayers,
    shore_z: f64,
) {
    let steps = (DISP_SIDE_VERTS - 1) as f64;
    for block in blocks.iter_mut() {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        let (x0, x1) = (rec.bounds.min.x, rec.bounds.max.x);
        let (y0, y1) = (rec.bounds.min.y, rec.bounds.max.y);
        for face in &mut block.faces {
            let Some(grid_arc) = face.displacement.as_mut() else {
                continue;
            };
            let grid: &mut DisplacementGrid = Arc::make_mut(grid_arc);
            for r in 0..DISP_SIDE_VERTS {
                let y = lerp(y0, y1, (r as f64) / steps);
                for c in 0..DISP_SIDE_VERTS {
                    let x = lerp(x0, x1, (c as f64) / steps);
                    let slope_alpha = smoothstep(26.0, 44.0, hf.sample_slope_deg(x, y));
                    let mut corridor_alpha = 0.0f64;
                    let p = DVec2::new(x, y);
                    for cor in corridors {
                        let hw = (cor.width_hu * 0.5).max(16.0);
                        let (d, _) = point_to_segment(
                            p,
                            DVec2::from_array(cor.start),
                            DVec2::from_array(cor.end),
                        );
                        if d <= hw + 64.0 {
                            corridor_alpha = corridor_alpha.max(1.0 - smoothstep(hw, hw + 64.0, d));
                        }
                    }
                    let bare = slope_alpha.max(corridor_alpha).clamp(0.0, 1.0);
                    let combined = match layers {
                        BlendLayers::GroundThenRock => bare,
                        BlendLayers::RockThenGround => 1.0 - bare,
                        // Sand on the beach, on steep slopes and on the routes, grass inland.
                        BlendLayers::SandThenGrass => {
                            let inland =
                                smoothstep(shore_z + 40.0, shore_z + 176.0, hf.sample_height(x, y));
                            inland * (1.0 - bare * 0.85)
                        }
                    };
                    grid.alphas[r * DISP_SIDE_VERTS + c] = (combined * 255.0).round() as f32;
                }
            }
        }
    }
}

fn validate_bounds_and_params(
    world_min: DVec2,
    world_max: DVec2,
    base_z: f64,
    amplitude_hu: f64,
) -> Result<(), String> {
    if !world_min.is_finite()
        || !world_max.is_finite()
        || world_max.x <= world_min.x
        || world_max.y <= world_min.y
    {
        return Err("world bounds must be finite with positive X and Y span".to_owned());
    }
    if !base_z.is_finite() || !amplitude_hu.is_finite() {
        return Err("base_z and amplitude_hu must be finite".to_owned());
    }
    Ok(())
}

fn read_norm_sample(grid: &CustomHeightmapGrid, x: usize, y: usize) -> Result<f64, String> {
    let raw = f64::from(grid.samples_norm[y * grid.width + x]);
    if !raw.is_finite() {
        return Err(format!("non-finite custom heightmap sample at ({x}, {y})"));
    }
    Ok(raw.clamp(0.0, 1.0))
}

#[inline]
pub(crate) fn point_to_segment(p: DVec2, a: DVec2, b: DVec2) -> (f64, f64) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return (p.distance(a), 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p.distance(a + ab * t), t)
}

#[inline]
pub(crate) fn quintic(t: f64) -> f64 {
    let k = t.clamp(0.0, 1.0);
    k * k * k * (k * (k * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if (edge1 - edge0).abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    quintic((x - edge0) / (edge1 - edge0))
}

#[inline]
pub(crate) fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
