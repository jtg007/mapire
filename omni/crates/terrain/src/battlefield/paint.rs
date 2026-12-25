//! Chooses the ground material of every terrain tile and paints rock, tracks, sand and snow.
//!
//! All materials of one landscape show the same ground at alpha 0. Where two different materials
//! meet, both sides are painted with that shared layer, so the tile grid stays invisible.

use std::sync::Arc;

use glam::DVec2;
use omni_map::{Block, TrackMark};

use super::frame::{Frame, Piece, for_rows, smooth};
use super::map_scale;
use crate::archetypes::LandscapeArchetype;
use crate::displacements::DISP_SIDE_VERTS;
use crate::heightfield::HeightField;
use crate::landscape::{PrefabPocketSpec, RampCorridorSpec};

/// Built-in ground materials of one landscape (see `omni_map::TERRAIN_MATERIALS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundSet {
    pub rock: &'static str,
    pub path: Option<&'static str>,
    pub sand: Option<&'static str>,
    pub snow: Option<&'static str>,
}

impl LandscapeArchetype {
    pub const fn ground_set(self) -> GroundSet {
        const fn set(
            rock: &'static str,
            path: Option<&'static str>,
            sand: Option<&'static str>,
            snow: Option<&'static str>,
        ) -> GroundSet {
            GroundSet {
                rock,
                path,
                sand,
                snow,
            }
        }
        match self {
            Self::Canyon => set(
                "omni/terrain/canyon_rock_v1",
                Some("omni/terrain/canyon_path_v1"),
                None,
                None,
            ),
            Self::Coast => set(
                "omni/terrain/coast_rock_v1",
                Some("omni/terrain/coast_path_v1"),
                Some("omni/terrain/coast_sand_v1"),
                None,
            ),
            Self::Islands => set(
                "omni/terrain/islands_rock_v1",
                None,
                Some("omni/terrain/islands_sand_v1"),
                None,
            ),
            Self::Highlands => set(
                "omni/terrain/highlands_rock_v1",
                Some("omni/terrain/highlands_path_v1"),
                None,
                None,
            ),
            Self::Mesa => set(
                "omni/terrain/mesa_rock_v1",
                Some("omni/terrain/mesa_path_v1"),
                None,
                None,
            ),
            Self::MountainFortress => set(
                "omni/terrain/alpine_rock_v1",
                Some("omni/terrain/alpine_path_v1"),
                None,
                Some("omni/terrain/alpine_snow_v1"),
            ),
        }
    }
}

/// How strongly each layer shows at one vertex (`0..1`).
#[derive(Debug, Clone, Copy, Default)]
struct Cover {
    rock: f64,
    path: f64,
    sand: f64,
    /// The part of `sand` that lies above the water.
    beach: f64,
    snow: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layer {
    Rock,
    Path,
    Sand,
    Snow,
}

/// Everything the painter needs to know about a finished terrain.
pub(crate) struct Painter<'a> {
    pub hf: &'a HeightField,
    pub archetype: LandscapeArchetype,
    pub tiles: (usize, usize),
    pub amplitude_hu: f64,
    pub shore_z: f64,
    pub seed: u64,
    pub corridors: &'a [RampCorridorSpec],
    pub pockets: &'a [PrefabPocketSpec],
}

const STEPS: usize = DISP_SIDE_VERTS - 1;

impl Painter<'_> {
    /// Paints the blocks of `build_displacement_patches` (one surface and one sealer per tile).
    ///
    /// A tile can only show one layer besides the ground. Where a route crosses a tile with rock
    /// or sand, the returned marks continue the track.
    pub(crate) fn paint(&self, blocks: &mut [Block]) -> Vec<TrackMark> {
        let set = self.archetype.ground_set();
        let (tx, ty) = self.tiles;
        let (vx, vy) = (tx * STEPS + 1, ty * STEPS + 1);
        let frame = Frame::new(
            self.archetype,
            self.hf.world_min,
            self.hf.world_max,
            self.seed,
        );
        let pieces: Vec<(Piece, f64)> = self
            .corridors
            .iter()
            .map(|c| {
                let (a, b) = (DVec2::from_array(c.start), DVec2::from_array(c.end));
                (Piece::new(a, b, 0.0, 0.0), c.width_hu)
            })
            .collect();
        let span = self.hf.world_max - self.hf.world_min;
        let covers = for_rows(vy, |y| {
            (0..vx)
                .map(|x| {
                    let share = DVec2::new(x as f64 / (vx - 1) as f64, y as f64 / (vy - 1) as f64);
                    self.cover(&frame, &pieces, &set, self.hf.world_min + span * share)
                })
                .collect::<Vec<_>>()
        });
        let layers: Vec<Layer> = (0..tx * ty)
            .map(|i| choose(&covers, vx, i % tx, i / tx))
            .collect();

        for (i, block) in blocks.iter_mut().step_by(2).enumerate().take(tx * ty) {
            let (cx, cy) = (i % tx, i / tx);
            let layer = layers[i];
            let Some(face) = block.faces.iter_mut().find(|f| f.displacement.is_some()) else {
                continue;
            };
            face.material = match layer {
                Layer::Rock => set.rock,
                Layer::Path => set.path.or(set.sand).unwrap_or(set.rock),
                Layer::Sand => set.sand.unwrap_or(set.rock),
                Layer::Snow => set.snow.unwrap_or(set.rock),
            }
            .to_owned();
            let Some(grid) = face.displacement.as_mut().map(Arc::make_mut) else {
                continue;
            };
            for r in 0..=STEPS {
                for c in 0..=STEPS {
                    let v = covers[(cy * STEPS + r) * vx + cx * STEPS + c];
                    let own = match layer {
                        // Between snow and meadow lies bare rock, along the height and not
                        // along the tiles.
                        Layer::Rock | Layer::Path => {
                            let own = if layer == Layer::Rock {
                                // Rock and no grass below the water.
                                v.rock.max(v.sand - v.beach)
                            } else {
                                v.path
                            };
                            if v.snow > 0.0 {
                                own.max(smooth(0.0, 0.5, v.snow))
                            } else {
                                own
                            }
                        }
                        Layer::Snow => v.rock.max(smooth(1.0, 0.5, v.snow)),
                        Layer::Sand => v.sand,
                    };
                    let alpha = match seam(&layers, self.tiles, (cx, cy), (c, r)) {
                        Some(Layer::Snow) => 1.0,
                        Some(_) if layer == Layer::Snow => 1.0,
                        Some(_) => 0.0,
                        None => own,
                    };
                    grid.alphas[r * DISP_SIDE_VERTS + c] = (alpha * 255.0).round() as f32;
                }
            }
        }
        // Vertex-blended `*_path_v1` layers already render smooth organic dirt routes; skip hard-
        // edged rectangular `overlays/dirttrack01a` patches across rock/sand tiles by default.
        Vec::new()
    }

    fn cover(&self, frame: &Frame, pieces: &[(Piece, f64)], set: &GroundSet, p: DVec2) -> Cover {
        let hf = self.hf;
        let z = hf.sample_height(p.x, p.y);
        let slope = hf.sample_slope_deg(p.x, p.y);
        let rough = frame.noise(p, 420.0, 0x71, 2);
        let mut rock = smooth(29.0, 42.0, slope + rough * 7.0);
        // The mountains along the border are bare rock with a few green patches.
        let edge = frame.border_distance(p) / map_scale(hf);
        let high = smooth(260.0, 620.0, z - hf.base_z - self.amplitude_hu * 0.2);
        let patch = frame.noise(p, 1500.0, 0x74, 3);
        rock = rock.max(smooth(1500.0, 700.0, edge + patch * 700.0) * high);
        let mut cover = Cover::default();
        if set.sand.is_some() {
            let edge = self.shore_z + 118.0 + rough * 46.0;
            cover.sand = smooth(edge + 40.0, edge - 40.0, z);
            cover.beach = cover.sand * smooth(self.shore_z - 60.0, self.shore_z, z);
            // Below water only sand: the seabed is hardly visible anyway.
            rock *= smooth(self.shore_z - 90.0, self.shore_z + 10.0, z);
        }
        if set.snow.is_some() {
            let line = hf.base_z + self.amplitude_hu * (0.88 + 0.10 * rough);
            cover.snow = smooth(line - 110.0, line + 110.0, z);
        }
        cover.rock = rock;

        // Worn tracks along the routes and trampled ground on the pads.
        let mut track = 0.0f64;
        for (piece, width) in pieces {
            let half = (width * 0.115).clamp(48.0, 190.0);
            let (d, _) = piece.near(p);
            if d < (half + 130.0) * (half + 130.0) {
                track = track.max(smooth(half + 90.0, half * 0.55, d.sqrt()));
            }
        }
        for pad in self.pockets {
            let d = p.distance(DVec2::from_array(pad.center));
            if d < pad.radius_hu * 1.1 {
                let worn = smooth(-0.35, 0.45, frame.noise(p, 900.0, 0x72, 3));
                track = track.max(smooth(pad.radius_hu, pad.radius_hu * 0.62, d) * worn * 0.85);
            }
        }
        let wear = 0.72 + 0.28 * frame.noise(p, 640.0, 0x73, 2);
        cover.path = (track * wear * (1.0 - rock)).clamp(0.0, 1.0);
        if set.path.is_none() {
            cover.path = 0.0;
        }
        cover
    }
}

/// Picks the layer that matters most on one tile. Visible rock wins almost everywhere, so cliffs
/// are not cut off at a tile border, but a beach stays in one piece.
fn choose(covers: &[Cover], vx: usize, cx: usize, cy: usize) -> Layer {
    let (mut sum, mut top_rock) = (Cover::default(), 0.0f64);
    for r in 0..=STEPS {
        for c in 0..=STEPS {
            let v = covers[(cy * STEPS + r) * vx + cx * STEPS + c];
            sum.rock += v.rock;
            sum.path += v.path;
            sum.sand += v.sand;
            sum.beach += v.beach;
            sum.snow += v.snow;
            top_rock = top_rock.max(v.rock);
        }
    }
    let count = (DISP_SIDE_VERTS * DISP_SIDE_VERTS) as f64;
    if sum.snow > count * 0.5 {
        Layer::Snow
    } else if sum.beach > 3.0 && sum.rock < count * 0.45 {
        // Without this the sand would end at the borders of the tiles.
        Layer::Sand
    } else if sum.rock > 2.0 && sum.rock * 3.0 > sum.sand.max(sum.path) {
        Layer::Rock
    } else if sum.sand > sum.path && sum.sand > 0.0 {
        Layer::Sand
    } else if sum.path > 0.0 || top_rock <= 0.2 {
        Layer::Path
    } else {
        Layer::Rock
    }
}

/// Layer of a neighbour tile that shares this vertex but uses another material.
fn seam(
    layers: &[Layer],
    (tx, ty): (usize, usize),
    (cx, cy): (usize, usize),
    (c, r): (usize, usize),
) -> Option<Layer> {
    let side = |i: usize| match i {
        0 => [0, -1],
        STEPS => [0, 1],
        _ => [0, 0],
    };
    let own = layers[cy * tx + cx];
    let mut other = None;
    for dy in side(r) {
        for dx in side(c) {
            let (nx, ny) = (cx as i64 + dx, cy as i64 + dy);
            if nx < 0 || ny < 0 || nx >= tx as i64 || ny >= ty as i64 {
                continue;
            }
            let layer = layers[ny as usize * tx + nx as usize];
            if layer == Layer::Snow && own != Layer::Snow {
                return Some(Layer::Snow);
            }
            if layer != own {
                other = Some(layer);
            }
        }
    }
    other
}
