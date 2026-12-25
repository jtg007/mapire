//! Biome-aware 3-ring 3D-skybox elevation, border-dissolve, shoreline, and slope/altitude
//! blend-alpha evaluator (ported & specialized from old Mapire's `skybox_ring.py`).

use glam::{DVec2, DVec3};

use crate::blend_layers::BlendLayers;
use crate::model::{Block, Entity};
use crate::skybox_ring_border::{
    BorderPatch, OpenSeaEdges, PERIM_BINS, build_clustered_skybox_trees, circular_gaussian,
    derive_seed, detect_open_sea, extract_border_patches, fill_periodic_gaps,
    sample_patches_z_rock,
};
use crate::skybox_ring_noise::{
    SkyboxBiome, mesa_terrace, ridged_multifractal, smoothstep, value_noise,
};

const BORDER_DISSOLVE_HU: f64 = 512.0;

/// Cached playable border sampler + smooth periodic azimuthal macro perimeter profiles.
pub(crate) struct SkyboxField {
    patches: Vec<BorderPatch>,
    pub(crate) biome: SkyboxBiome,
    pub(crate) w_min: DVec2,
    pub(crate) w_max: DVec2,
    pub(crate) center_xy: DVec2,
    pub(crate) half_xy: DVec2,
    pub(crate) outer_half_xy: DVec2,
    pub(crate) overlap_hu: f64,
    pub(crate) ridge_height_hu: f64,
    pub(crate) anchor_border_z: f64,
    pub(crate) floor_ref_z: f64,
    pub(crate) fallback_z: f64,
    pub(crate) water_z: Option<f64>,
    pub(crate) open_sea: OpenSeaEdges,
    pub(crate) seed: u64,
    macro_perim: Vec<f64>,
    ultra_perim: Vec<f64>,
    sea_perim: Vec<f64>,
}

/// One world-space sample of the continuous 3D-skybox surface.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SurfaceSample {
    pub(crate) world_z: f64,
    pub(crate) border_rock: f32,
    pub(crate) dist_out: f64,
    pub(crate) sea_w: f64,
    pub(crate) crag: f64,
    pub(crate) snow_w: f64,
}

impl SkyboxField {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        biome: SkyboxBiome,
        disp_blocks: &[Block],
        w_min: DVec2,
        w_max: DVec2,
        outer_half_xy: DVec2,
        overlap_hu: f64,
        ridge_scale: f64,
        fallback_z: f64,
        water_z: Option<f64>,
    ) -> Self {
        let center_xy = (w_min + w_max) * 0.5;
        let half_xy = (w_max - w_min) * 0.5;
        let margin = (overlap_hu + 192.0).max(256.0);
        let (patches, mut all_zs) = extract_border_patches(disp_blocks, w_min, w_max, margin);

        let mut field = Self {
            patches,
            biome,
            w_min,
            w_max,
            center_xy,
            half_xy,
            outer_half_xy,
            overlap_hu,
            ridge_height_hu: biome.base_ridge_height_hu() * ridge_scale,
            anchor_border_z: fallback_z,
            floor_ref_z: fallback_z,
            fallback_z,
            water_z,
            open_sea: OpenSeaEdges::default(),
            seed: derive_seed(w_min, w_max, biome),
            macro_perim: vec![fallback_z; PERIM_BINS],
            ultra_perim: vec![fallback_z; PERIM_BINS],
            sea_perim: vec![0.0; PERIM_BINS],
        };
        field.precompute_perimeter(&mut all_zs);
        field
    }

    fn precompute_perimeter(&mut self, all_zs: &mut [f64]) {
        if !all_zs.is_empty() {
            all_zs.sort_by(f64::total_cmp);
            self.floor_ref_z = all_zs[all_zs.len() / 5];
        }
        if let Some(wz) = self.water_z {
            self.floor_ref_z = self.floor_ref_z.min(wz);
        }

        let mut raw_perim = vec![self.fallback_z; PERIM_BINS];
        for (i, slot) in raw_perim.iter_mut().enumerate() {
            let ang =
                -std::f64::consts::PI + (i as f64 / PERIM_BINS as f64) * std::f64::consts::TAU;
            let d = DVec2::from_angle(ang);
            let scale = 1.0 / d.x.abs().max(d.y.abs()).max(1e-6);
            let wx = self.center_xy.x + d.x * scale * self.half_xy.x;
            let wy = self.center_xy.y + d.y * scale * self.half_xy.y;
            *slot = self.sample_border_z_rock(wx, wy).0;
        }

        if let Some(wz) = self.water_z {
            let (sea, mask) = detect_open_sea(
                &raw_perim,
                &self.patches,
                self.w_min,
                self.w_max,
                self.fallback_z,
                wz,
            );
            self.open_sea = sea;
            self.sea_perim = mask;
        }

        let mut sorted = raw_perim.clone();
        sorted.sort_by(f64::total_cmp);
        if self.open_sea.any()
            && let Some(wz) = self.water_z
        {
            let dry: Vec<f64> = sorted.iter().copied().filter(|&z| z > wz + 48.0).collect();
            self.anchor_border_z = if dry.is_empty() {
                wz
            } else {
                dry[dry.len() / 2]
            };
            let mask: Vec<bool> = raw_perim.iter().map(|&z| z > wz + 48.0).collect();
            let filled = fill_periodic_gaps(&raw_perim, &mask);
            self.macro_perim = circular_gaussian(&filled, 6.0);
            self.ultra_perim = circular_gaussian(&filled, 16.0);
        } else {
            self.anchor_border_z = sorted[(sorted.len() * 65) / 100];
            self.macro_perim = circular_gaussian(&raw_perim, 6.0);
            self.ultra_perim = circular_gaussian(&raw_perim, 16.0);
        }
    }

    pub(crate) fn mean_perimeter_z(&self) -> f64 {
        self.macro_perim.iter().sum::<f64>() / self.macro_perim.len().max(1) as f64
    }

    pub(crate) fn sample_border_z_rock(&self, wx: f64, wy: f64) -> (f64, f32) {
        sample_patches_z_rock(
            &self.patches,
            self.w_min,
            self.w_max,
            self.fallback_z,
            wx,
            wy,
        )
    }

    pub(crate) fn build_clustered_trees(&self, sky_origin: DVec3) -> Vec<Entity> {
        build_clustered_skybox_trees(self, sky_origin)
    }

    fn sample_periodic(&self, ring: &[f64], wx: f64, wy: f64) -> f64 {
        let rel = DVec2::new(
            (wx - self.center_xy.x) / self.half_xy.x.max(1.0),
            (wy - self.center_xy.y) / self.half_xy.y.max(1.0),
        );
        let ang = rel.to_angle();
        let u = ((ang + std::f64::consts::PI) / std::f64::consts::TAU) * (ring.len() as f64);
        let i0 = (u.floor() as isize).rem_euclid(ring.len() as isize) as usize;
        let i1 = (i0 + 1) % ring.len();
        let frac = u - u.floor();
        ring[i0] * (1.0 - frac) + ring[i1] * frac
    }

    /// Returns `(sea_w, coastal_land_t)` using the smoothed 360° perimeter wet mask with organic
    /// domain-warped coastal headlands & bays (handles single-edge, SE diagonal `Coast`, and 360°
    /// `Islands` uniformly).
    fn coast_sea_and_land(
        &self,
        p: DVec2,
        edge_z_raw: f64,
        dist_out: f64,
        t_edge: f64,
        n_macro: f64,
        n_ridge: f64,
    ) -> (f64, f64) {
        let Some(wz) = self.water_z else {
            return (0.0, 1.0);
        };
        if !self.open_sea.any() {
            return (0.0, 1.0);
        }
        if self.open_sea.all_four() {
            return (1.0, 0.0);
        }
        // Warp sampling point organically outward so coastlines curve into coves & headlands.
        let warp_t = smoothstep(256.0, 4200.0, dist_out);
        let qx = p.x + ((n_macro - 0.5) * 3200.0 + (n_ridge - 0.5) * 1400.0) * warp_t;
        let qy = p.y + ((n_ridge - 0.5) * 3200.0 - (n_macro - 0.5) * 1400.0) * warp_t;
        let sea_ang = self.sample_periodic(&self.sea_perim, qx, qy);
        let sea_far = smoothstep(0.30, 0.68, sea_ang);
        let shore_border = 1.0 - smoothstep(wz - 12.0, wz + 42.0, edge_z_raw);
        let sea_w = shore_border * (1.0 - t_edge) + sea_far * t_edge;
        let land_t = smoothstep(0.56, 0.10, sea_ang);
        (sea_w, land_t)
    }

    /// Evaluates continuous world-scale height, border alpha, and geological factors at `(wx, wy)`.
    pub(crate) fn eval(&self, wx: f64, wy: f64, include_tuck: bool) -> SurfaceSample {
        let rx = (wx - self.center_xy.x).abs();
        let ry = (wy - self.center_xy.y).abs();
        let dx_out = (rx - self.half_xy.x).max(0.0);
        let dy_out = (ry - self.half_xy.y).max(0.0);
        let dist_out = (dx_out * dx_out + dy_out * dy_out).sqrt();
        let t_edge = smoothstep(0.0, BORDER_DISSOLVE_HU, dist_out);

        let outer_span = (self.outer_half_xy.x - self.half_xy.x)
            .max(self.outer_half_xy.y - self.half_xy.y)
            .max(1024.0);
        let radial_t = (dist_out / outer_span).clamp(0.0, 1.0);
        let radial_taper = 1.0 - 0.72 * smoothstep(0.66, 1.0, radial_t);

        let n_macro = value_noise(wx, wy, 14_500.0, self.seed ^ 301);
        let n_ridge = value_noise(wx, wy, 6_800.0, self.seed ^ 307);
        let n_detail = value_noise(wx, wy, 3_000.0, self.seed ^ 313);
        let ridged_mf = ridged_multifractal(wx, wy, 12_800.0, 3, 3_200.0, self.seed ^ 331);
        let ridged_crag = ridged_multifractal(wx, wy, 5_200.0, 2, 1_300.0, self.seed ^ 359);
        let raw_d = 2.0 * n_detail - 1.0;
        let ridged_detail =
            ((1.05 - (raw_d * raw_d + 0.08).sqrt()) / (1.05 - 0.08_f64.sqrt())).clamp(0.0, 1.0);

        let (edge_z_raw, border_rock) = if dist_out < BORDER_DISSOLVE_HU + 64.0 {
            self.sample_border_z_rock(wx, wy)
        } else {
            (self.anchor_border_z, 0.5)
        };
        let macro_near = self.sample_periodic(&self.macro_perim, wx, wy);
        let macro_far = self.sample_periodic(&self.ultra_perim, wx, wy);
        let far_macro_t = smoothstep(BORDER_DISSOLVE_HU, BORDER_DISSOLVE_HU + 5600.0, dist_out);
        let macro_ref = macro_near * (1.0 - far_macro_t) + macro_far * far_macro_t;
        let edge_z = edge_z_raw * (1.0 - t_edge) + macro_ref * t_edge;

        let (sea_w, coastal_land_t) = self.coast_sea_and_land(
            DVec2::new(wx, wy),
            edge_z_raw,
            dist_out,
            t_edge,
            n_macro,
            n_ridge,
        );
        let high_cliff_w = smoothstep(240.0, 580.0, edge_z - self.floor_ref_z) * (1.0 - sea_w);

        let seam_offset = if include_tuck && dist_out <= 1e-3 && self.overlap_hu > 1.0 {
            let inward = (self.half_xy.x - rx).min(self.half_xy.y - ry).max(0.0);
            -48.0 * smoothstep(0.0, self.overlap_hu, inward)
        } else {
            0.0
        };

        let fillet_r = 0.36 * self.half_xy.x.min(self.half_xy.y);
        let warp_ramp = smoothstep(0.0, 3000.0, dist_out);
        let qx = (wx - self.center_xy.x)
            + ((n_macro - 0.5) * 3600.0 + (n_ridge - 0.5) * 1600.0) * warp_ramp;
        let qy = (wy - self.center_xy.y)
            + ((n_ridge - 0.5) * 3600.0 - (n_macro - 0.5) * 1600.0) * warp_ramp;
        let rqx = (qx.abs() - (self.half_xy.x - fillet_r)).max(0.0);
        let rqy = (qy.abs() - (self.half_xy.y - fillet_r)).max(0.0);
        let rounded_out = ((rqx * rqx + rqy * rqy).sqrt() - fillet_r).max(0.0);
        let org_dist = dist_out * (1.0 - warp_ramp) + rounded_out.max(dist_out * 0.42) * warp_ramp;

        let n_group = value_noise(
            wx + (n_ridge - 0.5) * 3000.0,
            wy + (n_macro - 0.5) * 3000.0,
            12_600.0,
            self.seed ^ 367,
        );
        let chain_mask = smoothstep(0.22, 0.78, 0.56 * n_group + 0.44 * ridged_mf);
        let spur_adv = smoothstep(0.20, 0.66, 0.55 * ridged_crag + 0.45 * chain_mask);

        let far_crag_damp = 1.0 - 0.90 * smoothstep(3800.0, 9200.0, dist_out);
        let far_detail_damp = 1.0 - 0.95 * smoothstep(2800.0, 7000.0, dist_out);
        let peak_broad = 0.62 * smoothstep(0.0, 1.0, ridged_mf) + 0.38 * ridged_mf.powf(1.15);
        let peak_spine = (peak_broad / (1.0 + 0.22 * peak_broad * peak_broad)) * 1.18;
        let crag_spine = smoothstep(0.0, 1.0, ridged_crag) * 0.88 + 0.12 * ridged_crag;
        let far_massif = 0.58 * smoothstep(0.18, 0.90, n_macro) + 0.42 * peak_spine;
        let far_mix = smoothstep(5200.0, 12_800.0, dist_out);

        let raw_sil = 0.60 * peak_spine * (0.30 + 0.70 * chain_mask)
            + 0.28 * crag_spine * (0.32 + 0.68 * chain_mask) * far_crag_damp
            + 0.12 * ridged_detail * (0.35 + 0.65 * chain_mask) * far_detail_damp;
        let silhouette = raw_sil * (1.0 - 0.45 * far_mix)
            + far_massif * (0.36 + 0.64 * chain_mask) * (0.45 * far_mix);

        let rise_start = if high_cliff_w > 0.5 {
            420.0 + 900.0 * (1.0 - spur_adv) + 380.0 * (1.0 - n_group)
        } else {
            680.0 + 1400.0 * (0.55 * n_macro + 0.45 * (1.0 - spur_adv))
        };
        let rise_span = if self.biome == SkyboxBiome::Mesa {
            5800.0
        } else {
            7200.0
        };
        let rise = smoothstep(rise_start, rise_start + rise_span, org_dist);

        let mut z = match self.biome {
            SkyboxBiome::Mesa => {
                let butte_field =
                    0.58 * value_noise(
                        wx + (n_ridge - 0.5) * 2400.0,
                        wy - (n_macro - 0.5) * 2400.0,
                        9600.0,
                        self.seed ^ 521,
                    ) + 0.42 * ridged_mf;
                let mesa_mask = smoothstep(0.34, 0.72, butte_field);
                let terraced = mesa_terrace(mesa_mask * (0.58 + 0.42 * n_group), 3.0);
                // Continuous outer desert escarpment rim in Ring 3 prevents empty skybox horizon
                // voids between foreground buttes while keeping authentic flat-topped silhouettes.
                let far_butte = value_noise(wx, wy, 11_200.0, self.seed ^ 547);
                let far_rim = smoothstep(5600.0, 14_500.0, dist_out)
                    * (0.44 + 0.56 * mesa_terrace(0.45 + 0.55 * far_butte, 3.0))
                    * (1350.0 * (0.45 + 0.55 * radial_taper));
                let plains = (n_macro - 0.5) * 180.0 * smoothstep(256.0, 2600.0, dist_out);
                edge_z
                    + seam_offset
                    + plains
                    + self.ridge_height_hu * rise.powf(1.04) * radial_taper * terraced
                    + far_rim
            }
            SkyboxBiome::Coast
                if self.open_sea.any() && !self.open_sea.all_four() && self.water_z.is_some() =>
            {
                let wz = self.water_z.unwrap_or(0.0);
                let headland_w = smoothstep(0.32, 0.72, 0.52 * ridged_crag + 0.48 * n_macro);
                let bluff = (120.0 + 360.0 * headland_w + 140.0 * ridged_crag)
                    * smoothstep(0.0, 0.55, coastal_land_t)
                    * smoothstep(128.0, 1400.0, dist_out);
                let inland_anchor = macro_ref.max(wz + 64.0);
                let base_z = edge_z * (1.0 - t_edge) + inland_anchor * t_edge + seam_offset;
                let horizon_lift = smoothstep(4200.0, 13_500.0, dist_out)
                    * (420.0 + 360.0 * chain_mask)
                    * coastal_land_t;
                let coastal_mtn = self.ridge_height_hu
                    * rise.powf(1.10)
                    * radial_taper
                    * silhouette
                    * coastal_land_t;
                base_z + bluff + coastal_mtn + horizon_lift
            }
            _ => {
                let col_relief = -160.0
                    * smoothstep(3800.0, 8200.0, org_dist)
                    * (1.0 - chain_mask)
                    * (1.0 - spur_adv);
                let base_z = edge_z + col_relief * t_edge + seam_offset;
                let shoulder = high_cliff_w
                    * smoothstep(0.0, 3400.0, org_dist)
                    * radial_taper
                    * (200.0
                        + 780.0 * (0.35 + 0.65 * spur_adv) * (0.5 * crag_spine + 0.5 * peak_spine));
                // Gentle distant ridge floor in Ring 3 guarantees no vista saddle ever dips below
                // the 0° camera horizon to expose the flat lower 2D skybox band.
                let horizon_lift = smoothstep(4200.0, 13_000.0, dist_out)
                    * (480.0 + 380.0 * chain_mask)
                    * (1.0 - sea_w);
                let mtn = self.ridge_height_hu * rise.powf(1.12) * radial_taper * silhouette;
                base_z + shoulder + mtn + horizon_lift
            }
        };

        if self.biome != SkyboxBiome::Mesa {
            let strata_w = smoothstep(256.0, 1800.0, dist_out)
                * (1.0 - smoothstep(4800.0, 9600.0, dist_out))
                * smoothstep(220.0, 560.0, z - self.floor_ref_z)
                * (1.0 - sea_w);
            if strata_w > 1e-3 {
                let chute = (1.0 - ridged_detail).clamp(0.0, 1.0).powf(1.6);
                z += strata_w * ((ridged_crag - 0.44) * 260.0 - (chute - 0.30) * 110.0);
                let step = 340.0;
                let drift = (n_macro - 0.5) * 260.0 + (n_ridge - 0.5) * 140.0;
                let lvl = (z + drift) / step;
                let base_lvl = lvl.floor();
                let st = smoothstep(0.24, 0.76, lvl - base_lvl);
                let z_strata = (base_lvl + st) * step - drift;
                let str_amt = if self.biome == SkyboxBiome::Canyon {
                    0.56
                } else {
                    0.30
                };
                z = z * (1.0 - str_amt * strata_w) + z_strata * (str_amt * strata_w);
            }
        }

        let near_high = high_cliff_w
            * smoothstep(0.0, 192.0, dist_out)
            * (1.0 - smoothstep(2400.0, 4400.0, dist_out));
        if near_high > 1e-3 {
            let floor_z = edge_z - 32.0;
            z = z * (1.0 - near_high) + z.max(floor_z) * near_high;
        }

        if sea_w > 1e-4
            && let Some(wz) = self.water_z
        {
            let near_bed =
                (edge_z_raw + seam_offset).min(wz - 12.0 * smoothstep(0.0, 384.0, dist_out));
            let ocean_z = if self.open_sea.all_four() {
                let deep = wz - 220.0;
                let bed = near_bed * (1.0 - t_edge) + deep * t_edge;
                // Distant archipelago ridges & rocky volcanic sea stacks ringing the horizon.
                let far_band =
                    smoothstep(4200.0, 11_200.0, dist_out) * (0.40 + 0.60 * radial_taper);
                let isle_n = value_noise(wx, wy, 7400.0, self.seed ^ 337);
                let isle_w = value_noise(wx, wy, 4000.0, self.seed ^ 349);
                let isle_t = smoothstep(0.56, 0.84, 0.64 * isle_n + 0.36 * isle_w);
                let profile = isle_t.powf(1.25) * (0.45 + 0.55 * ridged_mf);
                bed + profile * far_band * (1550.0 + 0.38 * self.ridge_height_hu)
            } else {
                let shelf_t = smoothstep(0.0, 1800.0, dist_out) * sea_w;
                let shelf = wz - (28.0 + 210.0 * shelf_t);
                near_bed * (1.0 - t_edge) + shelf * t_edge
            };
            z = z * (1.0 - sea_w) + ocean_z * sea_w;
            if !self.open_sea.all_four() && sea_w >= 0.82 {
                z = z.min(wz - 18.0);
            }
        }

        let snow_line =
            self.anchor_border_z + 0.34 * self.ridge_height_hu + (n_macro - 0.5) * 420.0;
        let snow_w = if self.biome == SkyboxBiome::Alpine {
            smoothstep(snow_line - 320.0, snow_line + 480.0, z)
        } else {
            0.0
        };

        SurfaceSample {
            world_z: z,
            border_rock,
            dist_out,
            sea_w,
            crag: ridged_crag,
            snow_w,
        }
    }

    /// Computes slope- and altitude-driven rock alpha (`0..255`), matching playable border alpha
    /// 1:1 at `dist_out == 0` and dissolving smoothly into natural rock/ground or snow/rock blend.
    pub(crate) fn eval_alpha(
        &self,
        wx: f64,
        wy: f64,
        sample: &SurfaceSample,
        layers: BlendLayers,
        is_alpine_snow_tile: bool,
        force_rock_seam: bool,
    ) -> f32 {
        if force_rock_seam {
            return match layers {
                BlendLayers::GroundThenRock => 255.0,
                BlendLayers::RockThenGround | BlendLayers::SandThenGrass => 0.0,
            };
        }
        let step = 224.0_f64.max(sample.dist_out * 0.045);
        let zx1 = self.eval(wx + step, wy, false).world_z;
        let zx0 = self.eval(wx - step, wy, false).world_z;
        let zy1 = self.eval(wx, wy + step, false).world_z;
        let zy0 = self.eval(wx, wy - step, false).world_z;
        let gx = (zx1 - zx0) / (2.0 * step);
        let gy = (zy1 - zy0) / (2.0 * step);
        let grad = (gx * gx + gy * gy).sqrt();
        let sin_slope = grad / (1.0 + grad * grad).sqrt();
        let slope_rock = smoothstep(0.24, 0.48, sin_slope);
        let lap = (zx1 + zx0 + zy1 + zy0 - 4.0 * sample.world_z) / (step * step);
        let crest_rock = smoothstep(2.2e-5, 1.4e-4, -lap) * 0.42;
        let rel_h = ((sample.world_z - self.anchor_border_z)
            / (self.ridge_height_hu * 0.56).max(1.0))
        .clamp(0.0, 1.0);
        let alt_rock = smoothstep(0.32, 0.72, rel_h) * 0.44;
        let rock_vein =
            smoothstep(0.38, 0.76, sample.crag) * 0.22 * smoothstep(0.16, 0.36, sin_slope);

        let rock_0_1 = if is_alpine_snow_tile {
            // Pure granite below snowline (no frost smear at Ring-1/Ring-2 boundary), crisp snow
            // caps above snowline on gentle/moderate alpine ridges.
            let steep_rock = smoothstep(0.32, 0.56, sin_slope);
            let snow_cover = sample.snow_w * (1.0 - steep_rock * 0.86) * (1.0 - crest_rock * 0.35);
            (1.0 - snow_cover).clamp(0.0, 1.0)
        } else if self.biome == SkyboxBiome::Alpine {
            // Smoothly transition Ring-1 alpine grass foothills into granite bedrock before Ring 2
            // so the material boundary into `skybox_alpine_snow_v1` is 100% invisible.
            let base_rock =
                (0.12 + 0.92 * slope_rock + crest_rock + alt_rock * 0.45).clamp(0.0, 1.0);
            let t_out = smoothstep(0.0, 900.0, sample.dist_out);
            let blended = f64::from(sample.border_rock) * (1.0 - t_out) + base_rock * t_out;
            let ring_fade = smoothstep(260.0, 740.0, sample.dist_out);
            blended + (1.0 - blended) * ring_fade
        } else if self.biome == SkyboxBiome::Mesa {
            let mesa_cliff = smoothstep(0.16, 0.34, sin_slope);
            let t_out = smoothstep(0.0, 1200.0, sample.dist_out);
            f64::from(sample.border_rock) * (1.0 - t_out) + mesa_cliff * t_out
        } else if self.biome == SkyboxBiome::Canyon {
            let canyon_slope = smoothstep(0.17, 0.38, sin_slope);
            let far_rock = (0.10
                + 0.96 * canyon_slope
                + crest_rock * (0.45 + 0.55 * canyon_slope)
                + alt_rock * (0.42 + 0.58 * canyon_slope)
                + rock_vein)
                .clamp(0.06, 1.0);
            let t_out = smoothstep(0.0, 1200.0, sample.dist_out);
            f64::from(sample.border_rock) * (1.0 - t_out) + far_rock * t_out
        } else if self.open_sea.any() {
            let coast_slope = smoothstep(0.28, 0.52, sin_slope);
            let base = (0.92 * coast_slope
                + crest_rock * (0.20 + 0.80 * coast_slope)
                + alt_rock * (0.28 + 0.72 * coast_slope)
                + rock_vein)
                .clamp(0.0, 1.0);
            let shore_dry = self
                .water_z
                .map_or(1.0, |wz| smoothstep(wz + 48.0, wz + 140.0, sample.world_z));
            let far_rock = base * shore_dry * (1.0 - 0.85 * sample.sea_w * (1.0 - coast_slope));
            let t_out = smoothstep(0.0, 1200.0, sample.dist_out);
            f64::from(sample.border_rock) * (1.0 - t_out) + far_rock * t_out
        } else {
            let far_rock = (0.04
                + 0.94 * slope_rock
                + crest_rock * (0.32 + 0.68 * slope_rock)
                + alt_rock * (0.36 + 0.64 * slope_rock)
                + rock_vein)
                .clamp(0.02, 1.0);
            let t_out = smoothstep(0.0, 1400.0, sample.dist_out);
            f64::from(sample.border_rock) * (1.0 - t_out) + far_rock * t_out
        };

        let raw = (rock_0_1 * 255.0).round().clamp(0.0, 255.0) as f32;
        match layers {
            BlendLayers::GroundThenRock => raw,
            BlendLayers::RockThenGround | BlendLayers::SandThenGrass => 255.0 - raw,
        }
    }
}
