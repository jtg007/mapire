//! Fair coordinate frame of a battlefield: both teams get the same terrain.
//!
//! All noise is averaged with its counterpart on the other side, so every value is exactly
//! symmetric. Only algebraic `f64` operations are used (identical results on Windows and Linux).

use glam::DVec2;

use crate::archetypes::LandscapeArchetype;
use crate::noise::{fbm_2d, ridged_alpine_2d};

/// Averaging two independent noise values shrinks their spread; this brings it back.
const SPREAD: f64 = 1.36;

/// How one half of the map is carried over to the other half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Symmetry {
    /// Rotated by 180° around the center.
    Point,
    /// Mirrored across the north-west to south-east diagonal, so both teams share one sea side.
    Mirror,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Frame {
    pub center: DVec2,
    pub half: DVec2,
    pub symmetry: Symmetry,
    /// Both halves have the same ground, so they also get the same plants.
    pub paired: bool,
    pub seed: u64,
}

impl Frame {
    pub(crate) fn new(
        archetype: LandscapeArchetype,
        world_min: DVec2,
        world_max: DVec2,
        seed: u64,
    ) -> Self {
        Self {
            center: (world_min + world_max) * 0.5,
            half: ((world_max - world_min) * 0.5).max(DVec2::splat(1.0)),
            symmetry: match archetype {
                LandscapeArchetype::Coast => Symmetry::Mirror,
                _ => Symmetry::Point,
            },
            paired: true,
            seed,
        }
    }

    /// Shorter half extent: every width and radius is chosen from it.
    pub(crate) fn reach(&self) -> f64 {
        self.half.x.min(self.half.y)
    }

    /// Distance to the closest map border.
    pub(crate) fn border_distance(&self, p: DVec2) -> f64 {
        let d = (p - self.center).abs();
        (self.half.x - d.x).min(self.half.y - d.y)
    }

    /// `-1..1` map coordinates to world units.
    pub(crate) fn to_world(self, norm: DVec2) -> DVec2 {
        self.center + norm * self.half
    }

    pub(crate) fn to_norm(self, p: DVec2) -> DVec2 {
        (p - self.center) / self.half
    }

    fn carry(self, v: DVec2) -> DVec2 {
        match self.symmetry {
            Symmetry::Point => -v,
            Symmetry::Mirror => DVec2::new(-v.y, -v.x),
        }
    }

    /// The matching spot on the other team's side.
    pub(crate) fn partner(self, p: DVec2) -> DVec2 {
        self.to_world(self.carry(self.to_norm(p)))
    }

    /// Grid cell of the matching spot on a `width x height` grid over the whole map.
    pub(crate) fn partner_cell(
        self,
        gx: usize,
        gy: usize,
        width: usize,
        height: usize,
    ) -> (usize, usize) {
        match self.symmetry {
            Symmetry::Point => (width - 1 - gx, height - 1 - gy),
            Symmetry::Mirror if width == height => (width - 1 - gy, height - 1 - gx),
            Symmetry::Mirror => (gx, gy),
        }
    }

    fn sample(self, p: DVec2, wavelength: f64, salt: u64, octaves: u32) -> f64 {
        // Turned grid, so the noise lattice never lines up with walls and tiles.
        let q = (p - self.center) / wavelength.max(1.0);
        fbm_2d(
            q.x * 0.8 - q.y * 0.6 + 17.3,
            q.x * 0.6 + q.y * 0.8 - 9.1,
            self.seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            octaves,
            2.0,
            0.5,
        )
    }

    /// Symmetric noise in `-1..1`.
    pub(crate) fn noise(self, p: DVec2, wavelength: f64, salt: u64, octaves: u32) -> f64 {
        let sum = self.sample(p, wavelength, salt, octaves)
            + self.sample(self.partner(p), wavelength, salt, octaves);
        (sum * 0.5 * SPREAD * 1.25).clamp(-1.0, 1.0)
    }

    /// Symmetric sharp mountain ridges in `0..1`.
    pub(crate) fn ridges(self, p: DVec2, wavelength: f64, salt: u64, octaves: u32) -> f64 {
        let seed = self.seed ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let at = |p: DVec2| {
            let q = (p - self.center) / wavelength.max(1.0);
            ridged_alpine_2d(
                q.x * 0.8 - q.y * 0.6 + 3.7,
                q.x * 0.6 + q.y * 0.8 + 21.9,
                seed,
                octaves,
            )
        };
        (at(p) + at(self.partner(p))) * 0.5
    }

    /// Symmetric displacement that bends straight edges into natural ones.
    pub(crate) fn warp(self, p: DVec2, wavelength: f64, amplitude: f64, salt: u64) -> DVec2 {
        let at = |p: DVec2| {
            DVec2::new(
                self.sample(p, wavelength, salt, 2),
                self.sample(p, wavelength, salt ^ 0x5555, 2),
            )
        };
        (at(p) + self.carry(at(self.partner(p)))) * (0.5 * SPREAD * amplitude)
    }
}

#[inline]
pub(crate) fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Smooth transition from 0 at `edge0` to 1 at `edge1` (`edge0 > edge1` turns it around).
#[inline]
pub(crate) fn smooth(edge0: f64, edge1: f64, x: f64) -> f64 {
    let span = edge1 - edge0;
    if span.abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth minimum: merges two shapes with a rounded corner of size `k`.
#[inline]
pub(crate) fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if !a.is_finite() {
        return b;
    }
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-9);
    a.min(b) - h * h * k * 0.25
}

/// Straight piece of a route, prepared for many distance checks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece {
    pub start: DVec2,
    pub end: DVec2,
    pub start_z: f64,
    pub end_z: f64,
    along: DVec2,
    per_length_sq: f64,
}

impl Piece {
    pub(crate) fn new(start: DVec2, end: DVec2, start_z: f64, end_z: f64) -> Self {
        let along = end - start;
        let length_sq = along.length_squared();
        Self {
            start,
            end,
            start_z,
            end_z,
            along,
            per_length_sq: if length_sq > 1e-12 {
                1.0 / length_sq
            } else {
                0.0
            },
        }
    }

    /// Squared distance to the piece and the position `0..1` along it.
    #[inline]
    pub(crate) fn near(&self, p: DVec2) -> (f64, f64) {
        let (dx, dy) = (p.x - self.start.x, p.y - self.start.y);
        let t = ((dx * self.along.x + dy * self.along.y) * self.per_length_sq).clamp(0.0, 1.0);
        let (ox, oy) = (dx - self.along.x * t, dy - self.along.y * t);
        (ox * ox + oy * oy, t)
    }
}

/// Runs `row` for every grid row on several threads and joins the results in row order, so the
/// result never depends on the number of threads.
pub(crate) fn for_rows<T: Send>(rows: usize, row: impl Fn(usize) -> Vec<T> + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(rows.max(1));
    let row = &row;
    std::thread::scope(|scope| {
        let parts: Vec<_> = (0..threads)
            .map(|t| {
                let (from, to) = (rows * t / threads, rows * (t + 1) / threads);
                scope.spawn(move || (from..to).flat_map(row).collect::<Vec<T>>())
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|p| p.join().expect("terrain row worker"))
            .collect()
    })
}
