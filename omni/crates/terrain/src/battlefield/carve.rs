//! Carves the valleys of a route network into high ground and shapes what remains in between
//! into massifs, table mountains, beaches or islands.

use glam::DVec2;

use super::frame::{Frame, Piece, for_rows, lerp, smooth, smooth_min};
use super::style::{REFERENCE_REACH_HU, Style};
use crate::archetypes::LandscapeArchetype;
use crate::heightfield::HeightField;
use crate::landscape::{PrefabPocketSpec, RampCorridorSpec};

/// Distances around the network for every grid point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Around {
    /// Natural distance to the valley floor (negative on the floor).
    pub valley: f64,
    /// Exact distance to the kept-free lane (negative inside).
    pub lane: f64,
    /// Planned ground height nearby.
    pub floor: f64,
}

/// Consecutive ramp pieces that belong to one route.
struct Strand {
    pieces: Vec<Piece>,
    half_width: f64,
}

pub(crate) struct Carver<'a> {
    pub frame: Frame,
    pub style: Style,
    pub archetype: LandscapeArchetype,
    pub base_z: f64,
    pub amplitude: f64,
    /// Size of this map compared with the reference map.
    pub scale: f64,
    /// No mountains along the border.
    pub open_rim: bool,
    strands: Vec<Strand>,
    pads: &'a [PrefabPocketSpec],
    pad_z: Vec<f64>,
}

impl<'a> Carver<'a> {
    pub(crate) fn new(
        frame: Frame,
        archetype: LandscapeArchetype,
        base_z: f64,
        amplitude: f64,
        corridors: &[RampCorridorSpec],
        pads: &'a [PrefabPocketSpec],
    ) -> Self {
        let mut carver = Self {
            frame,
            style: Style::of(archetype),
            archetype,
            base_z,
            amplitude,
            scale: (frame.reach() / REFERENCE_REACH_HU).clamp(0.05, 1.4),
            open_rim: false,
            strands: Vec::new(),
            pads,
            pad_z: Vec::new(),
        };
        let open_floor = |p: DVec2| {
            base_z + amplitude * (0.16 + 0.08 * frame.noise(p, frame.reach() * 0.62, 0x11, 2))
        };
        carver.pad_z = pads
            .iter()
            .map(|p| {
                p.target_z
                    .filter(|z| z.is_finite())
                    .unwrap_or_else(|| open_floor(DVec2::from_array(p.center)))
            })
            .collect();
        for c in corridors {
            let (a, b) = (DVec2::from_array(c.start), DVec2::from_array(c.end));
            let half_width = (c.width_hu * 0.5).max(16.0);
            let z = |z: Option<f64>, p: DVec2| {
                z.filter(|z| z.is_finite()).unwrap_or_else(|| {
                    // Without a given height a route meets the pad it leads to.
                    let pad = pads
                        .iter()
                        .position(|k| DVec2::from_array(k.center).distance(p) <= k.radius_hu);
                    pad.map_or_else(|| open_floor(p), |i| carver.pad_z[i])
                })
            };
            let piece = Piece::new(a, b, z(c.start_z, a), z(c.end_z, b));
            match carver.strands.last_mut() {
                Some(s)
                    if s.half_width == half_width
                        && s.pieces.last().is_some_and(|l| l.end.distance(a) < 1.0) =>
                {
                    s.pieces.push(piece);
                }
                _ => carver.strands.push(Strand {
                    pieces: vec![piece],
                    half_width,
                }),
            }
        }
        carver
    }

    fn is_island(&self) -> bool {
        self.archetype == LandscapeArchetype::Islands
    }

    /// Water level shared with [`crate::LandscapeConfig::shore_z`].
    pub(crate) fn shore_z(&self) -> f64 {
        self.base_z + (self.amplitude * 0.03 / 16.0).round() * 16.0
    }

    fn around(&self, p: DVec2) -> Around {
        let wander = self.style.wander_hu * self.scale;
        let q = p
            + self.frame.warp(p, 3600.0 * self.scale, wander, 0x21)
            + self.frame.warp(p, 1300.0 * self.scale, wander * 0.34, 0x22);
        let blend = 900.0 * self.scale;
        let (mut valley, mut lane) = (f64::INFINITY, f64::INFINITY);
        let (mut weight, mut height) = (0.0, 0.0);
        let mut near = |d: f64, z: f64| {
            let w = 1.0 / (d.max(0.0) / (420.0 * self.scale) + 0.35);
            let w = w * w * w;
            weight += w;
            height += w * z;
        };
        for s in &self.strands {
            let (mut best, mut warped) = ((f64::INFINITY, 0.0), f64::INFINITY);
            // Compare squared distances; one square root per route is enough.
            for piece in &s.pieces {
                let (d, t) = piece.near(p);
                if d < best.0 {
                    best = (d, lerp(piece.start_z, piece.end_z, t));
                }
                warped = warped.min(piece.near(q).0);
            }
            best.0 = best.0.sqrt();
            let warped = warped.sqrt();
            lane = lane.min(best.0 - s.half_width * 0.62);
            valley = smooth_min(valley, warped - s.half_width, blend);
            near(best.0 - s.half_width * 0.4, best.1);
        }
        for (pad, &z) in self.pads.iter().zip(&self.pad_z) {
            let c = DVec2::from_array(pad.center);
            let d = p.distance(c) - pad.radius_hu;
            lane = lane.min(d - pad.blend_hu * 0.4);
            valley = smooth_min(valley, q.distance(c) - pad.radius_hu * 1.12, blend);
            near(d, z);
        }
        if weight <= 0.0 {
            // Without any route the noise itself decides where valleys run.
            let reach = self.frame.reach();
            let n = self.frame.noise(p, reach * 0.7, 0x23, 3);
            valley = (n.abs() - 0.22) * reach * 0.5;
            lane = f64::INFINITY;
            weight = 1.0;
            height = self.base_z + self.amplitude * 0.16;
        }
        // Small bays and spurs along the valley edges.
        let edge = self.frame.noise(p, 1500.0 * self.scale, 0x24, 2) * 0.68
            + self.frame.noise(p, 620.0 * self.scale, 0x25, 2) * 0.32;
        valley += edge * wander * 0.42;
        Around {
            valley: smooth_min(valley, lane, 160.0 * self.scale),
            lane,
            floor: height / weight,
        }
    }

    /// Distances for every grid point, row by row.
    pub(crate) fn surroundings(&self, hf: &HeightField) -> Vec<Around> {
        for_rows(hf.height, |gy| {
            (0..hf.width)
                .map(|gx| self.around(hf.grid_to_world(gx, gy)))
                .collect()
        })
    }

    /// Raw terrain: valley floor, walls, tops, border mountains, beach and seabed.
    pub(crate) fn raise(&self, hf: &mut HeightField, around: &[Around]) {
        let widths = local_widths(hf, around, 1500.0 * self.scale);
        let field = &*hf;
        let heights = for_rows(field.height, |gy| {
            (0..field.width)
                .map(|gx| {
                    let i = gy * field.width + gx;
                    self.height_at(field.grid_to_world(gx, gy), around[i], widths[i])
                })
                .collect()
        });
        hf.heights = heights;
    }

    fn height_at(&self, p: DVec2, a: Around, width: f64) -> f64 {
        let (st, k, f) = (self.style, self.scale, self.frame);
        let border = self.frame.border_distance(p);
        // Rolling floor, level on lanes' core so tanks keep their grade.
        let calm = smooth(-500.0 * k, 500.0 * k, a.lane);
        let roll = f.noise(p, 1900.0 * k, 0x31, 2) * lerp(0.35, 1.0, calm);
        let floor = a.floor + roll * st.floor_hills_hu * k;
        if self.is_island() {
            return self.island_height(p, a, floor, border);
        }

        let d = a.valley.max(0.0);
        let rim = if self.open_rim {
            0.0
        } else {
            smooth(2600.0 * k, 300.0 * k, border)
        };
        let width = width.max(rim * 1500.0 * k);
        // Wide massifs rise high, narrow ridges stay low enough to look natural.
        let vary = 0.80 + 0.32 * f.noise(p, 5200.0 * k, 0x32, 2);
        let top = (self.amplitude * st.massif * vary).min(width * st.narrow * 1.25);
        // Border mountains are too steep to climb in every landscape.
        let grade = lerp(st.wall_grade, st.wall_grade.max(2.4), rim);
        let run = (top * 1.5 / grade).max(1.0);
        let t = (d / run).clamp(0.0, 1.0);
        let soft = t * t * (3.0 - 2.0 * t);
        let sharp = t * (2.0 - t);
        let mut rise = top * lerp(sharp, soft, st.foot);

        // Rock ribs across the walls and hills on the tops.
        let wall = (t * (1.0 - t) * 4.0).clamp(0.0, 1.0);
        let ribs = f.ridges(p, 1500.0 * k, 0x33, 4) - 0.42;
        let crags = f.ridges(p, 620.0 * k, 0x34, 3) - 0.42;
        rise += top * st.ridges * (ribs * 1.1 + crags * 0.45) * (wall * 0.8 + t * 0.35);
        let plateau = smooth(0.75, 1.0, t);
        rise += self.amplitude * st.tops * plateau * f.noise(p, 2400.0 * k, 0x35, 3) * 0.5;

        // Mountains along the map border close the battlefield.
        let crest = 0.62 + 0.55 * f.ridges(p, 2600.0 * k, 0x36, 4);
        rise += self.amplitude * st.border * rim * crest * smooth(0.0, 700.0 * k, d);
        rise = self.terraces(p, rise.max(0.0), t);

        let land = floor + rise;
        if self.archetype == LandscapeArchetype::Coast {
            self.coast_height(p, a, floor, land)
        } else {
            land
        }
    }

    /// Rock steps with a slowly drifting height, never in the valley floor.
    fn terraces(&self, p: DVec2, rise: f64, t: f64) -> f64 {
        let st = self.style;
        if st.terrace <= 0.0 || rise <= 0.0 {
            return rise;
        }
        let step = (st.terrace_hu * self.scale.sqrt()).max(48.0);
        let drift = self.frame.noise(p, 3000.0 * self.scale, 0x41, 2) * 0.45;
        let level = rise / step + drift;
        let whole = level.floor();
        let stepped = (whole + smooth(0.34, 0.86, level - whole) - drift) * step;
        lerp(rise, stepped.max(0.0), st.terrace * smooth(0.02, 0.2, t))
    }

    /// Land falls over a beach into the sea in the south-east corner.
    fn coast_height(&self, p: DVec2, a: Around, floor: f64, land: f64) -> f64 {
        let k = self.scale;
        let n = self.frame.to_norm(p);
        let reach = self.frame.reach();
        // Distance to the shore line; positive in the sea.
        let shore = ((n.x - n.y) * 0.5 - 0.45) * reach * std::f64::consts::SQRT_2
            + self.frame.noise(p, 3400.0 * k, 0x51, 3) * 760.0 * k;
        // Lanes and pads stay dry.
        let shore = shore.min(a.lane.max(0.0) * 1.1 - 420.0 * k);
        let water = self.shore_z();
        let sand = water + 40.0;
        // Headlands reach the water as cliffs, elsewhere hills fade towards the beach.
        let cliff = smooth(0.05, 0.45, self.frame.noise(p, 2800.0 * k, 0x52, 2));
        let inland = smooth(
            lerp(-300.0, 0.0, cliff) * k,
            lerp(-2600.0, -500.0, cliff) * k,
            shore,
        );
        let hills = floor.max(sand) + (land - floor) * inland;
        let beach =
            smooth(-1500.0 * k, -250.0 * k, shore) * (1.0 - smooth(0.0, 300.0 * k, -a.lane));
        let land = lerp(
            hills,
            sand + (hills - sand) * 0.35,
            beach * (1.0 - cliff * inland),
        );
        let depth = 420.0 * (0.7 + 0.3 * k);
        let bed = sand
            - depth * smooth(-250.0 * k, 2600.0 * k, shore)
            - 72.0 * smooth(-160.0 * k, 260.0 * k, shore)
            + self.frame.noise(p, 1500.0 * k, 0x53, 2) * 24.0;
        lerp(land, bed, smooth(-420.0 * k, 120.0 * k, shore))
    }

    /// Islands follow the routes; between them lies the sea with rocky islets.
    fn island_height(&self, p: DVec2, a: Around, floor: f64, border: f64) -> f64 {
        let (st, k, f) = (self.style, self.scale, self.frame);
        let water = self.shore_z();
        // Land reaches further where islands should be wide.
        let wide = smooth(-0.25, 0.65, f.noise(p, 5200.0 * k, 0x61, 2));
        let edge = smooth(200.0 * k, 1500.0 * k, border);
        let reach = lerp(240.0, 1900.0, wide) * k * edge;
        let sea = a.valley - reach + f.noise(p, 1200.0 * k, 0x62, 2) * 260.0 * k;
        let sea = sea.min(a.lane.max(0.0) * 1.2 - 300.0 * k);
        // Rocky hills in the middle of wide land.
        let inner = (-sea).max(0.0).min(a.valley.max(0.0) * 1.15);
        let top = (self.amplitude * st.massif * (0.7 + 0.5 * f.noise(p, 3600.0 * k, 0x63, 2)))
            .min(inner * st.narrow * 1.7)
            .max(0.0);
        let ribs = f.ridges(p, 1300.0 * k, 0x64, 4) - 0.40;
        let t = (inner / (900.0 * k)).clamp(0.0, 1.0);
        let rise = self.terraces(p, (top * (1.0 + st.ridges * 2.2 * ribs)).max(0.0), t);
        let sand = water + 40.0;
        let land = lerp(floor + rise, sand, smooth(-420.0 * k, 0.0, sea));
        // Rock needles and islets out at sea, away from the lanes.
        let islet = smooth(0.52, 0.86, f.noise(p, 1900.0 * k, 0x65, 2))
            * smooth(900.0 * k, 1900.0 * k, a.lane)
            * edge;
        let bed = sand
            - 330.0 * (0.7 + 0.3 * k) * smooth(-60.0 * k, 1500.0 * k, sea)
            - 64.0 * smooth(-60.0 * k, 260.0 * k, sea)
            + islet * self.amplitude * 0.62 * (0.7 + 0.6 * f.ridges(p, 900.0 * k, 0x66, 3));
        lerp(land, bed, smooth(-160.0 * k, 160.0 * k, sea))
    }
}

/// For every point the half width of the massif it belongs to: the largest distance to a valley
/// within `radius`, smoothed so tops do not get creases.
fn local_widths(hf: &HeightField, around: &[Around], radius: f64) -> Vec<f64> {
    let cell = hf.cell_size();
    let raw: Vec<f64> = around.iter().map(|a| a.valley.max(0.0)).collect();
    let (rx, ry) = (
        (radius / cell.x.max(1.0)).round() as usize,
        (radius / cell.y.max(1.0)).round() as usize,
    );
    let wide = filter(&raw, hf.width, hf.height, rx, ry, f64::max, |m, _| m);
    let mean = |sum: f64, n: usize| sum / n as f64;
    filter(
        &wide,
        hf.width,
        hf.height,
        (rx * 2 / 3).max(1),
        (ry * 2 / 3).max(1),
        |a, b| a + b,
        mean,
    )
}

/// Separable window filter: folds each row window and then each column window.
fn filter(
    values: &[f64],
    width: usize,
    height: usize,
    rx: usize,
    ry: usize,
    fold: impl Fn(f64, f64) -> f64 + Sync + Copy,
    finish: impl Fn(f64, usize) -> f64 + Sync + Copy,
) -> Vec<f64> {
    let window = |i: usize, r: usize, len: usize| (i.saturating_sub(r), (i + r).min(len - 1));
    let rows = for_rows(height, |y| {
        (0..width)
            .map(|x| {
                let (from, to) = window(x, rx, width);
                let first = values[y * width + from];
                let sum = (from + 1..=to).fold(first, |m, i| fold(m, values[y * width + i]));
                finish(sum, to - from + 1)
            })
            .collect()
    });
    for_rows(height, |y| {
        let (from, to) = window(y, ry, height);
        (0..width)
            .map(|x| {
                let first = rows[from * width + x];
                let sum = (from + 1..=to).fold(first, |m, i| fold(m, rows[i * width + x]));
                finish(sum, to - from + 1)
            })
            .collect()
    })
}
