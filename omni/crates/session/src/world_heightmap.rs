//! Reads the whole ground from a height picture and writes it to one, for `file` of the MCP.

use std::path::{Path, PathBuf};

use glam::DVec2;
use omni_commands::{Command, ShapeTerrainSpec};
use omni_map::{BlendLayers, GroundGrid, HeightImage, blend_layers, read_ground};
use omni_terrain::{
    CustomHeightmapGrid, ErosionConfig, HeightField, LandscapeArchetype, LandscapeConfig,
    ScatterConfig, generate_landscape_heightfield, heightfield_from_custom_grid, rock_share,
    weather,
};
use serde::{Deserialize, Serialize};

use crate::describe::{DescribeResult, field};
use crate::error::SessionError;
use crate::flat_ground::flat_floor_area;
use crate::session::Session;
use crate::starter_options::{StarterGround, StarterOptions};
use crate::world_landscape::load_custom_heightmap_from_path;
use crate::world_landscape_standing::building_pads;

const DEFAULT_SIZE_HU: f64 = 16_384.0;
const TILE_HU: f64 = 640.0;
const MAX_PLANTS: usize = 2400;
/// Room to dig below the deepest valley.
const SEAL_DEPTH_HU: f64 = 512.0;

/// How to turn a picture into ground.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightmapOptions {
    /// Height of black.
    #[serde(default)]
    pub min_z: Option<f64>,
    /// Height of white.
    #[serde(default)]
    pub max_z: Option<f64>,
    /// 0..=1: water, falling rock and ledges shape the slopes.
    #[serde(default)]
    pub weather: Option<f64>,
    /// `changed` (default), `all`, `keep`, or the path of a picture for the second texture layer.
    #[serde(default)]
    pub paint: Option<String>,
    /// Only for maps without terrain: kind of land, as in `new_empires`.
    #[serde(default)]
    pub ground: Option<String>,
    /// Only for maps without terrain: length of a side.
    #[serde(default)]
    pub size_hu: Option<f64>,
    /// Only for maps without terrain: trees, bushes and rocks (default true).
    #[serde(default)]
    pub plants: Option<bool>,
    #[serde(default)]
    pub seed: Option<u64>,
}

pub(crate) fn is_heightmap_topic(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "import_heightmap" | "export_heightmap" | "heightmap"
    )
}

/// Help for the two picture operations of the `file` tool.
pub(crate) fn describe_heightmap() -> DescribeResult {
    let optional = |name, kind, note| field(name, kind, false, note);
    DescribeResult {
        kind: "command".to_owned(),
        name: "import_heightmap".to_owned(),
        summary:
            "Operations of the file tool, not of apply. export_heightmap writes the ground as \
                  16-bit .pgm (north on top) plus _paint.pgm and returns size and heights; \
                  import_heightmap shapes the whole ground after a gray PNG/PGM/R16 in 1 undo. \
                  Options in `terrain`:"
                .to_owned(),
        fields: vec![
            optional("min_z", "f64", "Height of black (default as now)"),
            optional("max_z", "f64", "Height of white; required without terrain"),
            optional(
                "weather",
                "0..1",
                "Turns drawn slopes into natural ones; 0.5 for rough pictures, 0 (default) keeps the picture",
            ),
            optional(
                "paint",
                "string",
                "changed (default)|all|keep|path of a picture for the second texture layer",
            ),
            optional(
                "ground",
                "string",
                "Without terrain: kind as in new_empires",
            ),
            optional("size_hu", "f64", "Without terrain: side length"),
            optional("plants", "bool", "Without terrain: default true"),
            optional("seed", "u64", ""),
        ],
        example: Some(serde_json::json!({
            "op": "import_heightmap",
            "path": "hills.png",
            "terrain": {"min_z": 0, "max_z": 1400, "weather": 0.5}
        })),
        ..DescribeResult::default()
    }
}

/// What a height picture covers and what its gray levels mean.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightmapSummary {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paint_path: Option<PathBuf>,
    /// Terrain points per side. A picture of this size hits every point exactly.
    pub points: [usize; 2],
    pub hu_per_point: f64,
    pub min: [f64; 2],
    pub max: [f64; 2],
    pub min_z: f64,
    pub max_z: f64,
    /// Share of the ground steeper than 35 degrees, where vehicles do not get up.
    pub steep_percent: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

fn invalid(message: impl Into<String>) -> SessionError {
    SessionError::InvalidConfig(message.into())
}

fn field_of(g: &GroundGrid) -> HeightField {
    let mut hf = HeightField::flat(g.width, g.height, g.min, g.max, 0.0);
    hf.heights.clone_from(&g.heights);
    hf
}

fn summary(path: &Path, hf: &HeightField) -> HeightmapSummary {
    let (min_z, max_z) = hf.min_max_height();
    let points = hf.width * hf.height;
    let steep = (0..points)
        .filter(|i| {
            let p = hf.grid_to_world(i % hf.width, i / hf.width);
            hf.sample_slope_deg(p.x, p.y) > 35.0
        })
        .count();
    HeightmapSummary {
        path: path.to_path_buf(),
        paint_path: None,
        points: [hf.width, hf.height],
        hu_per_point: hf.cell_size().x,
        min: hf.world_min.to_array(),
        max: hf.world_max.to_array(),
        min_z,
        max_z,
        steep_percent: (steep as f64 / points as f64 * 1000.0).round() / 10.0,
        note: String::new(),
    }
}

/// 16-bit gray picture, north on top.
fn write_pgm(path: &Path, width: usize, shares: &[f64]) -> Result<(), SessionError> {
    let height = shares.len() / width;
    let mut bytes = format!("P5\n{width} {height}\n65535\n").into_bytes();
    for row in shares.chunks_exact(width).rev() {
        for share in row {
            let gray = (share.clamp(0.0, 1.0) * 65_535.0).round() as u16;
            bytes.extend_from_slice(&gray.to_be_bytes());
        }
    }
    crate::atomic::atomic_write_bytes(path, &bytes)
}

impl Session {
    /// Writes the ground as a 16-bit gray picture (`.pgm`, north on top) and its paint next to it.
    pub fn export_heightmap(&self, path: &Path) -> Result<HeightmapSummary, SessionError> {
        let is_pgm = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pgm"));
        if !is_pgm {
            return Err(invalid("the height picture needs the ending .pgm"));
        }
        let ground = read_ground(self.map()).ok_or_else(|| invalid("the map has no terrain"))?;
        let mut out = summary(path, &field_of(&ground));
        let range = (out.max_z - out.min_z).max(1.0);
        let shares: Vec<f64> = ground
            .heights
            .iter()
            .map(|z| (z - out.min_z) / range)
            .collect();
        out.max_z = out.min_z + range;
        write_pgm(path, ground.width, &shares)?;
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("map");
        let paint_path = path.with_file_name(format!("{stem}_paint.pgm"));
        let paint: Vec<f64> = ground.paint.iter().map(|a| a / 255.0).collect();
        write_pgm(&paint_path, ground.width, &paint)?;
        out.paint_path = Some(paint_path);
        Ok(out)
    }

    /// Shapes the ground after a gray picture (north on top) in one undo step. Existing terrain
    /// keeps its tiles, textures, buildings and props; a map without terrain gets a landscape.
    pub fn import_heightmap(
        &mut self,
        path: &Path,
        options: &HeightmapOptions,
    ) -> Result<HeightmapSummary, SessionError> {
        let image = load_custom_heightmap_from_path(path)?;
        self.shape_ground_after(path, &image, options)
    }

    /// Like [`Session::import_heightmap`] with a picture that is already loaded.
    pub fn shape_ground_after(
        &mut self,
        path: &Path,
        image: &CustomHeightmapGrid,
        options: &HeightmapOptions,
    ) -> Result<HeightmapSummary, SessionError> {
        match read_ground(self.map()) {
            Some(ground) => self.reshape_ground(path, image, &ground, options),
            None => self.new_ground(path, image, options),
        }
    }

    fn reshape_ground(
        &mut self,
        path: &Path,
        image: &CustomHeightmapGrid,
        ground: &GroundGrid,
        options: &HeightmapOptions,
    ) -> Result<HeightmapSummary, SessionError> {
        let old = field_of(ground);
        let (low, high) = old.min_max_height();
        let shape = Shape {
            min: ground.min,
            max: ground.max,
            points: [ground.width, ground.height],
            low: options.min_z.unwrap_or(low),
            high: options.max_z.unwrap_or(high),
        };
        let mut cfg = shape.landscape(image, options)?;
        // Buildings keep the level ground they stand on, but only where the ground moves at all.
        let (plain, _) = generate_landscape_heightfield(&cfg).map_err(invalid)?;
        cfg.pockets = building_pads(self.map(), &cfg)?;
        cfg.pockets.retain(|pad| {
            let [x, y] = pad.center;
            (plain.sample_height(x, y) - old.sample_height(x, y)).abs() > 8.0
        });
        let hf = if cfg.pockets.is_empty() {
            plain
        } else {
            generate_landscape_heightfield(&cfg).map_err(invalid)?.0
        };
        let paint = new_paint(ground, &hf, options)?;
        let north_first = |values: &[f64], digits: f64| -> Vec<f64> {
            values
                .chunks_exact(ground.width)
                .rev()
                .flatten()
                .map(|v| (v * digits).round() / digits)
                .collect()
        };
        self.apply(&[Command::ShapeTerrain(Box::new(ShapeTerrainSpec {
            columns: ground.width,
            heights: north_first(&hf.heights, 100.0),
            paint: paint.map(|p| north_first(&p, 1.0)).unwrap_or_default(),
            min: Some(ground.min.to_array()),
            max: Some(ground.max.to_array()),
            add: false,
            blend_hu: Some(0.0),
        }))])?;
        let mut out = summary(path, &hf);
        out.note = "Houses made of blocks and water do not move along. Run check; optimize_map \
                    again if the hills changed."
            .to_owned();
        Ok(out)
    }

    fn new_ground(
        &mut self,
        path: &Path,
        image: &CustomHeightmapGrid,
        options: &HeightmapOptions,
    ) -> Result<HeightmapSummary, SessionError> {
        let high = options.max_z.ok_or_else(|| {
            invalid("the map has no terrain yet, so `max_z` (height of white) is needed")
        })?;
        let kind = options.ground.as_deref().unwrap_or("highlands");
        let archetype = match StarterOptions::parse(kind).map_err(invalid)?.ground {
            StarterGround::Landscape(archetype) => archetype,
            _ => LandscapeArchetype::Highlands,
        };
        let half = DVec2::splat(options.size_hu.unwrap_or(DEFAULT_SIZE_HU) * 0.5);
        if !(half.x.is_finite() && (1024.0..=16_384.0).contains(&half.x)) {
            return Err(invalid("`size_hu` must lie between 2048 and 32768"));
        }
        let (min, max) = match (options.size_hu, flat_floor_area(self.map())) {
            (None, Some(area)) => area,
            _ => (-half, half),
        };
        let tiles = ((max - min) / TILE_HU)
            .round()
            .clamp(DVec2::splat(4.0), DVec2::splat(32.0));
        let (tiles_x, tiles_y) = (tiles.x as usize, tiles.y as usize);
        let shape = Shape {
            min,
            max,
            points: [tiles_x * 8 + 1, tiles_y * 8 + 1],
            low: options.min_z.unwrap_or(0.0),
            high,
        };
        let seed = options.seed.unwrap_or(1);
        let cfg = LandscapeConfig {
            archetype,
            tiles_x,
            tiles_y,
            terrain_material: archetype.default_material().to_owned(),
            auto_foundation_structures: true,
            collar_width_hu: SEAL_DEPTH_HU,
            scatter: options.plants.unwrap_or(true).then(|| ScatterConfig {
                seed: seed.wrapping_add(1984),
                spacing_hu: 290.0,
                max_props: MAX_PLANTS,
                species: Vec::new(),
                ..ScatterConfig::default()
            }),
            ..shape.landscape(image, options)?
        };
        self.insert_landscape(&cfg)?;
        let ground = read_ground(self.map()).ok_or_else(|| invalid("no terrain was created"))?;
        let mut out = summary(path, &field_of(&ground));
        out.note = "Landscape created; it still needs bases, resource points and sky.".to_owned();
        Ok(out)
    }
}

/// Place, size and height range of the new ground.
struct Shape {
    min: DVec2,
    max: DVec2,
    points: [usize; 2],
    low: f64,
    high: f64,
}

impl Shape {
    /// Settings that build the picture's ground, already weathered at the size of the terrain.
    fn landscape(
        &self,
        image: &CustomHeightmapGrid,
        options: &HeightmapOptions,
    ) -> Result<LandscapeConfig, SessionError> {
        if !(self.low.is_finite() && self.high.is_finite() && self.high > self.low) {
            return Err(invalid("`max_z` must be higher than `min_z`"));
        }
        let [width, height] = self.points;
        let cfg = LandscapeConfig {
            width,
            height,
            world_min: self.min,
            world_max: self.max,
            base_z: self.low,
            amplitude_hu: self.high - self.low,
            seed: options.seed.unwrap_or(1),
            custom_heightmap: Some(image.clone()),
            ..LandscapeConfig::default()
        };
        weathered_landscape(cfg, options.weather.unwrap_or(0.0))
    }
}

/// Lets water and falling rock shape the height picture of `cfg` at the size of its terrain, in
/// place of the erosion for planned landscapes.
pub fn weathered_landscape(
    mut cfg: LandscapeConfig,
    strength: f64,
) -> Result<LandscapeConfig, SessionError> {
    let Some(image) = &cfg.custom_heightmap else {
        return Ok(cfg);
    };
    let (width, height) = (cfg.width, cfg.height);
    let mut hf = heightfield_from_custom_grid(
        image,
        width,
        height,
        cfg.world_min,
        cfg.world_max,
        cfg.base_z,
        cfg.amplitude_hu,
    )
    .map_err(invalid)?;
    weather(&mut hf, strength, cfg.seed);
    let (low, high) = hf.min_max_height();
    let range = (high - low).max(1.0);
    let shares = hf.heights.iter().map(|z| ((z - low) / range) as f32);
    cfg.custom_heightmap = Some(CustomHeightmapGrid {
        width,
        height,
        samples_norm: shares.collect(),
    });
    cfg.base_z = low;
    cfg.amplitude_hu = range;
    cfg.erosion = ErosionConfig {
        droplets: 0,
        thermal_iterations: 0,
        alpine_sharpen: 0.0,
        ..ErosionConfig::default()
    };
    Ok(cfg)
}

/// Paint for the reshaped ground, `None` when it stays as it is.
fn new_paint(
    ground: &GroundGrid,
    hf: &HeightField,
    options: &HeightmapOptions,
) -> Result<Option<Vec<f64>>, SessionError> {
    let mode = options.paint.as_deref().unwrap_or("changed").trim();
    if mode == "keep" {
        return Ok(None);
    }
    if mode != "changed" && mode != "all" {
        let mask = load_custom_heightmap_from_path(Path::new(mode))?;
        let values = mask.samples_norm.iter().map(|v| f64::from(*v) * 255.0);
        let mask = HeightImage::new(mask.width, mask.height, values.collect()).map_err(invalid)?;
        return Ok(Some(mask.resized(ground.width, ground.height).values));
    }
    let seed = options.seed.unwrap_or(1);
    let old_ground = field_of(ground);
    let (was, now) = (rock_share(&old_ground, seed), rock_share(hf, seed));
    let rock_paint = rock_paint(ground, &was);
    let paint = ground.paint.iter().enumerate().map(|(i, &old)| {
        let Some((level, steep)) = rock_paint[ground.material[i]] else {
            return old;
        };
        let wanted = level + (steep - level) * now[i];
        if mode == "all" {
            return wanted;
        }
        // Roads and rubble stay; only where a slope appeared or vanished the texture changes.
        let change = ((now[i] - was[i]).abs() * 2.5 - 0.25).clamp(0.0, 1.0);
        old + (wanted - old) * change
    });
    Ok(Some(paint.collect()))
}

/// Paint of level ground and of slopes for each material, read from the map as it is now, because
/// own textures may have rock in either layer. `None` for materials without rock.
fn rock_paint(ground: &GroundGrid, rock: &[f64]) -> Vec<Option<(f64, f64)>> {
    const ENOUGH: f64 = 24.0;
    const CLEAR: f64 = 60.0;
    let mean = |material: usize, share: &dyn Fn(f64) -> f64| {
        let (mut sum, mut weight) = (0.0, 0.0);
        for (i, rock) in rock.iter().enumerate() {
            if ground.material[i] == material {
                let w = share(*rock);
                sum += ground.paint[i] * w;
                weight += w;
            }
        }
        (weight >= ENOUGH).then(|| sum / weight)
    };
    let known = |name: &str| match blend_layers(name) {
        BlendLayers::GroundThenRock => (0.0, 255.0),
        _ => (255.0, 0.0),
    };
    ground
        .materials
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let level = mean(k, &|r| f64::from(r < 0.1));
            let steep = mean(k, &|r| f64::from(r > 0.9));
            match (level, steep) {
                (Some(l), Some(s)) if s - l > CLEAR => Some((0.0, 255.0)),
                (Some(l), Some(s)) if l - s > CLEAR => Some((255.0, 0.0)),
                (Some(_), Some(_)) => None,
                _ if name.to_ascii_lowercase().starts_with("omni_custom/") => None,
                _ => Some(known(name)),
            }
        })
        .collect()
}
