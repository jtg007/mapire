use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::noise::{fbm_2d, ridged_alpine_2d};

const RAD_TO_DEG: f64 = 180.0 / PI;

/// Configuration for deterministic procedural terrain generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainGenConfig {
    pub width: usize,
    pub height: usize,
    pub world_min: DVec2,
    pub world_max: DVec2,
    pub base_z: f64,
    pub amplitude_hu: f64,
    pub frequency: f64,
    pub octaves: u32,
    /// Blend between smooth rolling fBM (`0.0`) and sharp alpine ridges (`1.0`).
    pub ridge_weight: f64,
    pub seed: u64,
}

impl Default for TerrainGenConfig {
    fn default() -> Self {
        Self {
            width: 65,
            height: 65,
            world_min: DVec2::new(-2048.0, -2048.0),
            world_max: DVec2::new(2048.0, 2048.0),
            base_z: 0.0,
            amplitude_hu: 512.0,
            frequency: 0.00075,
            octaves: 5,
            ridge_weight: 0.55,
            seed: 42,
        }
    }
}

/// Deterministic `f64` terrain heightfield in Source Hammer Units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightField {
    pub width: usize,
    pub height: usize,
    pub world_min: DVec2,
    pub world_max: DVec2,
    pub base_z: f64,
    pub heights: Vec<f64>,
}

impl HeightField {
    /// Creates a flat heightfield initialized to `base_z`.
    pub fn flat(
        width: usize,
        height: usize,
        world_min: DVec2,
        world_max: DVec2,
        base_z: f64,
    ) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        Self {
            width: w,
            height: h,
            world_min,
            world_max,
            base_z,
            heights: vec![base_z; w * h],
        }
    }

    /// Generates a deterministic heightfield combining fBM hills and ridged alpine peaks.
    pub fn generate(cfg: &TerrainGenConfig) -> Self {
        let mut hf = Self::flat(
            cfg.width,
            cfg.height,
            cfg.world_min,
            cfg.world_max,
            cfg.base_z,
        );
        let rw = cfg.ridge_weight.clamp(0.0, 1.0);
        let freq = cfg.frequency.max(1e-7);

        for gy in 0..hf.height {
            for gx in 0..hf.width {
                let wp = hf.grid_to_world(gx, gy);
                let nx = wp.x * freq;
                let ny = wp.y * freq;
                let hills = fbm_2d(nx, ny, cfg.seed, cfg.octaves, 2.0, 0.5) * 0.5 + 0.5;
                let alpine =
                    ridged_alpine_2d(nx * 0.85, ny * 0.85, cfg.seed ^ 0xA5A5_5A5A, cfg.octaves);
                let combined = hills * (1.0 - rw) + alpine * rw;
                let z = cfg.base_z + combined * cfg.amplitude_hu;
                hf.set(gx, gy, z);
            }
        }
        hf
    }

    #[inline]
    pub fn get(&self, gx: usize, gy: usize) -> f64 {
        let x = gx.min(self.width - 1);
        let y = gy.min(self.height - 1);
        self.heights[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, gx: usize, gy: usize, z: f64) {
        if gx < self.width && gy < self.height && z.is_finite() {
            self.heights[gy * self.width + gx] = z;
        }
    }

    /// Returns grid spacing `(dx, dy)` in Hammer Units.
    #[inline]
    pub fn cell_size(&self) -> DVec2 {
        let span = self.world_max - self.world_min;
        DVec2::new(
            span.x / ((self.width - 1) as f64),
            span.y / ((self.height - 1) as f64),
        )
    }

    /// Converts integer grid index `(gx, gy)` to exact world Hammer Unit `(x, y)`.
    #[inline]
    pub fn grid_to_world(&self, gx: usize, gy: usize) -> DVec2 {
        let u = (gx as f64) / ((self.width - 1) as f64);
        let v = (gy as f64) / ((self.height - 1) as f64);
        DVec2::new(
            self.world_min.x + (self.world_max.x - self.world_min.x) * u,
            self.world_min.y + (self.world_max.y - self.world_min.y) * v,
        )
    }

    /// Converts world `(x, y)` to continuous clamped grid coordinates in `[0..width-1, 0..height-1]`.
    #[inline]
    pub fn world_to_grid(&self, x: f64, y: f64) -> DVec2 {
        let span = self.world_max - self.world_min;
        let u = if span.x.abs() > 1e-9 {
            ((x - self.world_min.x) / span.x).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v = if span.y.abs() > 1e-9 {
            ((y - self.world_min.y) / span.y).clamp(0.0, 1.0)
        } else {
            0.0
        };
        DVec2::new(
            u * ((self.width - 1) as f64),
            v * ((self.height - 1) as f64),
        )
    }

    /// Lowest and highest vertex of the cells that touch the rectangle between `a` and `b`.
    pub fn height_range(&self, a: DVec2, b: DVec2) -> (f64, f64) {
        let size = self.cell_size();
        let from = ((a - self.world_min) / size).floor().max(DVec2::ZERO);
        let to = ((b - self.world_min) / size).ceil();
        let (x1, y1) = (
            (to.x as usize).min(self.width - 1),
            (to.y as usize).min(self.height - 1),
        );
        (from.y as usize..=y1)
            .flat_map(|y| (from.x as usize..=x1).map(move |x| (x, y)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), (x, y)| {
                let z = self.get(x, y);
                (low.min(z), high.max(z))
            })
    }

    /// Samples terrain height at `(x, y)` via exact bilinear interpolation.
    pub fn sample_height(&self, x: f64, y: f64) -> f64 {
        let g = self.world_to_grid(x, y);
        let x0 = (g.x.floor() as usize).min(self.width - 1);
        let y0 = (g.y.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = g.x - (x0 as f64);
        let ty = g.y - (y0 as f64);

        let h00 = self.get(x0, y0);
        let h10 = self.get(x1, y0);
        let h01 = self.get(x0, y1);
        let h11 = self.get(x1, y1);

        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * ty
    }

    /// Computes unit upward surface normal at `(x, y)` via central finite differences.
    pub fn sample_normal(&self, x: f64, y: f64) -> DVec3 {
        let cell = self.cell_size();
        let ex = (cell.x * 0.5).max(1.0);
        let ey = (cell.y * 0.5).max(1.0);
        let hx_lo = self.sample_height(x - ex, y);
        let hx_hi = self.sample_height(x + ex, y);
        let hy_lo = self.sample_height(x, y - ey);
        let hy_hi = self.sample_height(x, y + ey);

        let dz_dx = (hx_hi - hx_lo) / (2.0 * ex);
        let dz_dy = (hy_hi - hy_lo) / (2.0 * ey);
        DVec3::new(-dz_dx, -dz_dy, 1.0).normalize()
    }

    /// Returns surface slope angle in degrees `[0, 90]` using `glam`/`libm` (`DVec2::to_angle`).
    pub fn sample_slope_deg(&self, x: f64, y: f64) -> f64 {
        let n = self.sample_normal(x, y);
        let horiz = (n.x * n.x + n.y * n.y).sqrt();
        DVec2::new(n.z.max(0.0), horiz).to_angle() * RAD_TO_DEG
    }

    /// Returns `(min_z, max_z)` across all height samples.
    pub fn min_max_height(&self) -> (f64, f64) {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for &h in &self.heights {
            mn = mn.min(h);
            mx = mx.max(h);
        }
        if mn.is_finite() && mx.is_finite() {
            (mn, mx)
        } else {
            (self.base_z, self.base_z)
        }
    }

    /// Computes a deterministic `blake3` digest over grid dimensions, bounds, and all `f64` heights.
    pub fn canonical_hash(&self) -> blake3::Hash {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(self.width as u64).to_le_bytes());
        hasher.update(&(self.height as u64).to_le_bytes());
        hasher.update(&self.world_min.x.to_bits().to_le_bytes());
        hasher.update(&self.world_min.y.to_bits().to_le_bytes());
        hasher.update(&self.world_max.x.to_bits().to_le_bytes());
        hasher.update(&self.world_max.y.to_bits().to_le_bytes());
        hasher.update(&self.base_z.to_bits().to_le_bytes());
        for &h in &self.heights {
            let norm = if h == 0.0 { 0.0f64 } else { h };
            hasher.update(&norm.to_bits().to_le_bytes());
        }
        hasher.finalize()
    }
}
