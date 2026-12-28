//! Stateless deterministic `.pcf` particle simulation.
//!
//! Uses only `f64`/`glam` (`libm`-backed trig) and [`crate::particle_sprites::det_exp`] so every
//! `time_sec` produces identical particle clouds across Linux, Windows, and Wine.

use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::model_mesh::source_angle_matrix;
use crate::particle_sprites::{det_exp, source_drag_rate};

/// Hard cap on total billboards emitted per [`evaluate_particle_effect`] call for locked FPS.
pub const MAX_BILLBOARDS_PER_EFFECT: usize = 320;
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

/// Pure `omni-view` definition for one `.pcf` particle layer (workspace-decoupled from `omni-source`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewParticleLayerDef {
    pub name: String,
    pub material: String,
    pub delay: f32,
    pub additive: bool,
    pub overbright: f32,
    pub base_color: [u8; 4],
    pub color1: [u8; 4],
    pub color2: [u8; 4],
    pub base_radius: f32,
    pub radius_min: f32,
    pub radius_max: f32,
    pub radius_start_scale: f32,
    pub radius_end_scale: f32,
    pub alpha_min: f32,
    pub alpha_max: f32,
    pub start_alpha: f32,
    pub end_alpha: f32,
    pub fade_in_end: f32,
    pub fade_out_start: f32,
    pub max_particles: u32,
    pub emit_rate: f32,
    pub emit_duration: f32,
    pub emit_start_time: f32,
    pub burst_count: u32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub spawn_radius_min: f32,
    pub spawn_radius_max: f32,
    pub spawn_bias: [f32; 3],
    pub speed_min: f32,
    pub speed_max: f32,
    pub local_vel_min: [f32; 3],
    pub local_vel_max: [f32; 3],
    pub gravity: [f32; 3],
    pub drag: f32,
    pub rotation_min_deg: f32,
    pub rotation_max_deg: f32,
    pub spin_deg_per_sec: f32,
    /// Optional VTF sprite-sheet frame UVs (`[u0, v0, u1, v1]`); empty uses full `[0, 0, 1, 1]`.
    pub sprite_frames: Vec<[f32; 4]>,
    pub anim_rate: f32,
    pub anim_fit_lifetime: bool,
    pub is_trail: bool,
    pub trail_length_scale: f32,
}

impl Default for ViewParticleLayerDef {
    fn default() -> Self {
        Self {
            name: String::new(),
            material: String::new(),
            delay: 0.0,
            additive: false,
            overbright: 1.0,
            base_color: [255, 255, 255, 255],
            color1: [255, 255, 255, 255],
            color2: [255, 255, 255, 255],
            base_radius: 12.0,
            radius_min: 0.0,
            radius_max: 0.0,
            radius_start_scale: 1.0,
            radius_end_scale: 1.0,
            alpha_min: 1.0,
            alpha_max: 1.0,
            start_alpha: 1.0,
            end_alpha: 0.0,
            fade_in_end: 0.12,
            fade_out_start: 0.65,
            max_particles: 64,
            emit_rate: 16.0,
            emit_duration: 0.0,
            emit_start_time: 0.0,
            burst_count: 0,
            lifetime_min: 0.6,
            lifetime_max: 1.0,
            spawn_radius_min: 0.0,
            spawn_radius_max: 4.0,
            spawn_bias: [1.0, 1.0, 1.0],
            speed_min: 0.0,
            speed_max: 0.0,
            local_vel_min: [0.0; 3],
            local_vel_max: [0.0; 3],
            gravity: [0.0; 3],
            drag: 0.0,
            rotation_min_deg: 0.0,
            rotation_max_deg: 360.0,
            spin_deg_per_sec: 0.0,
            sprite_frames: Vec::new(),
            anim_rate: 0.0,
            anim_fit_lifetime: false,
            is_trail: false,
            trail_length_scale: 0.08,
        }
    }
}

/// Complete multi-layer particle effect evaluated by the software preview and GPU billboard pass.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ViewParticleEffect {
    pub name: String,
    pub layers: Vec<ViewParticleLayerDef>,
}

/// One evaluated camera-facing particle billboard or velocity-aligned trail quad in world HU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParticleBillboard {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub radius: f32,
    pub rotation_rad: f32,
    pub color_rgba: [f32; 4],
    pub uv_rect: [f32; 4],
    pub material: String,
    pub additive: bool,
    pub is_trail: bool,
    pub trail_len: f32,
}

#[derive(Clone, Copy)]
struct LayerTiming {
    delay: f64,
    life_min: f64,
    life_max: f64,
    max_particles: usize,
    rate: f64,
    emit_duration: f64,
    burst_count: usize,
}

impl LayerTiming {
    fn from_def(d: &ViewParticleLayerDef) -> Self {
        let delay = nonneg(d.delay) + nonneg(d.emit_start_time);
        let life_min = finite_or(d.lifetime_min, 0.5).clamp(0.05, 30.0);
        let life_max = finite_or(d.lifetime_max, life_min).clamp(life_min, 30.0);
        let max_particles = (d.max_particles as usize).clamp(1, MAX_BILLBOARDS_PER_EFFECT);
        Self {
            delay,
            life_min,
            life_max,
            max_particles,
            rate: nonneg(d.emit_rate).min(512.0),
            emit_duration: nonneg(d.emit_duration).min(60.0),
            burst_count: (d.burst_count as usize).min(max_particles),
        }
    }

    fn desired_count(&self) -> usize {
        let cont = if self.rate > 0.0 {
            let span = if self.emit_duration > 0.0 {
                self.emit_duration.min(self.life_max)
            } else {
                self.life_max
            };
            ((span * self.rate).ceil() as usize + 1).min(self.max_particles)
        } else {
            0
        };
        self.burst_count
            .saturating_add(cont)
            .min(self.max_particles)
    }
}

/// Evaluates `effect` analytically at `time_sec` into `out`, capped at [`MAX_BILLBOARDS_PER_EFFECT`].
pub fn evaluate_particle_effect(
    effect: &ViewParticleEffect,
    origin: DVec3,
    angles_deg: [f64; 3],
    time_sec: f64,
    seed: u64,
    out: &mut Vec<ParticleBillboard>,
) {
    if effect.layers.is_empty() || !origin.is_finite() {
        return;
    }
    let safe_t = if time_sec.is_finite() {
        time_sec.max(0.0)
    } else {
        0.0
    };
    let rot = source_angle_matrix(
        finite_or(angles_deg[0] as f32, 0.0),
        finite_or(angles_deg[1] as f32, 0.0),
        finite_or(angles_deg[2] as f32, 0.0),
    );
    let timings: Vec<LayerTiming> = effect.layers.iter().map(LayerTiming::from_def).collect();
    let max_span = timings
        .iter()
        .map(|lt| {
            lt.delay
                + if lt.rate > 0.0 && lt.emit_duration > 0.0 {
                    lt.emit_duration
                } else {
                    0.0
                }
                + lt.life_max
        })
        .fold(0.0f64, f64::max);
    let cycle_period = (max_span + 0.8).max(1.5);
    let budgets = compute_layer_budgets(&timings);
    let start_len = out.len();

    for (layer_idx, (layer, (lt, budget))) in effect
        .layers
        .iter()
        .zip(timings.iter().zip(budgets))
        .enumerate()
    {
        let mut emitted = 0usize;
        let can_emit = |em: usize, len: usize| {
            em < budget && len.saturating_sub(start_len) < MAX_BILLBOARDS_PER_EFFECT
        };
        if lt.burst_count > 0 {
            let age = safe_t.rem_euclid(cycle_period) - lt.delay;
            if age >= 0.0 {
                for i in 0..lt.burst_count {
                    if !can_emit(emitted, out.len()) {
                        break;
                    }
                    if emit_one(layer, lt, layer_idx, i as u64, age, origin, rot, seed, out) {
                        emitted += 1;
                    }
                }
            }
        }
        if lt.rate > 0.0 && can_emit(emitted, out.len()) {
            let dt = 1.0 / lt.rate;
            if lt.emit_duration > 0.0 {
                let emit_t = safe_t.rem_euclid(cycle_period) - lt.delay;
                if emit_t >= 0.0 {
                    let max_k = (emit_t.min(lt.emit_duration) * lt.rate).floor() as u64;
                    let checked = (lt.max_particles as u64).min(max_k.saturating_add(1));
                    for step in 0..checked {
                        if !can_emit(emitted, out.len()) {
                            break;
                        }
                        let k = max_k - step;
                        if emit_one(
                            layer,
                            lt,
                            layer_idx,
                            0x10_0000 + k,
                            emit_t - k as f64 * dt,
                            origin,
                            rot,
                            seed,
                            out,
                        ) {
                            emitted += 1;
                        }
                    }
                }
            } else {
                let local_t = safe_t - lt.delay;
                if local_t >= 0.0 {
                    let head = (local_t * lt.rate).floor() as u64;
                    let window = ((lt.life_max * lt.rate).ceil() as u64 + 1)
                        .min(lt.max_particles as u64)
                        .min(head.saturating_add(1));
                    for step in 0..window {
                        if !can_emit(emitted, out.len()) {
                            break;
                        }
                        let k = head - step;
                        if emit_one(
                            layer,
                            lt,
                            layer_idx,
                            0x20_0000 + k,
                            local_t - k as f64 * dt,
                            origin,
                            rot,
                            seed,
                            out,
                        ) {
                            emitted += 1;
                        }
                    }
                }
            }
        }
    }
}

fn compute_layer_budgets(timings: &[LayerTiming]) -> Vec<usize> {
    let wants: Vec<usize> = timings.iter().map(LayerTiming::desired_count).collect();
    let total: usize = wants.iter().sum();
    if total <= MAX_BILLBOARDS_PER_EFFECT || total == 0 {
        return wants;
    }
    let scale = MAX_BILLBOARDS_PER_EFFECT as f64 / total as f64;
    let mut out: Vec<usize> = wants
        .iter()
        .map(|&w| {
            if w == 0 {
                0
            } else {
                ((w as f64 * scale).floor() as usize).clamp(1, w)
            }
        })
        .collect();
    let used: usize = out.iter().sum();
    if used > MAX_BILLBOARDS_PER_EFFECT {
        let mut excess = used - MAX_BILLBOARDS_PER_EFFECT;
        for slot in &mut out {
            let cut = (*slot).min(excess);
            *slot -= cut;
            excess -= cut;
        }
    } else {
        let mut rem = MAX_BILLBOARDS_PER_EFFECT - used;
        for (slot, &w) in out.iter_mut().zip(&wants) {
            let add = (w - *slot).min(rem);
            *slot += add;
            rem -= add;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_one(
    layer: &ViewParticleLayerDef,
    lt: &LayerTiming,
    layer_idx: usize,
    pid: u64,
    age: f64,
    origin: DVec3,
    rot: glam::DMat3,
    seed: u64,
    out: &mut Vec<ParticleBillboard>,
) -> bool {
    let life = lerp(lt.life_min, lt.life_max, rand01(seed, layer_idx, pid, 1));
    if age < 0.0 || age >= life || !life.is_finite() {
        return false;
    }
    let u = (age / life).clamp(0.0, 1.0);

    let dir = rand_unit_vec(seed, layer_idx, pid, 2);
    let rmin = nonneg(layer.spawn_radius_min);
    let rmax = nonneg(layer.spawn_radius_max).max(rmin);
    let raw_bias = DVec3::from_array(layer.spawn_bias.map(|v| finite_or(v, 0.0)));
    let bias = if raw_bias.length_squared() < 1e-6 {
        DVec3::ONE
    } else {
        raw_bias
    };
    let local_pos = dir * bias * lerp(rmin, rmax, rand01(seed, layer_idx, pid, 4));

    let vdir = rand_unit_vec(seed, layer_idx, pid, 5);
    let smin = finite_or(layer.speed_min, 0.0);
    let smax = finite_or(layer.speed_max, smin).max(smin);
    let speed = lerp(smin, smax, rand01(seed, layer_idx, pid, 7));
    let lv_min = DVec3::from_array(layer.local_vel_min.map(|v| finite_or(v, 0.0)));
    let lv_max = DVec3::from_array(layer.local_vel_max.map(|v| finite_or(v, 0.0)));
    let lv = DVec3::new(
        lerp(lv_min.x, lv_max.x, rand01(seed, layer_idx, pid, 8)),
        lerp(lv_min.y, lv_max.y, rand01(seed, layer_idx, pid, 9)),
        lerp(lv_min.z, lv_max.z, rand01(seed, layer_idx, pid, 10)),
    );

    let x0 = origin + rot * local_pos;
    let v0 = rot * (vdir * speed + lv);
    let grav = DVec3::from_array(layer.gravity.map(|v| finite_or(v, 0.0)));
    let drag = source_drag_rate(layer.drag);
    let (pos, vel) = if drag < 1e-4 {
        (x0 + v0 * age + grav * (0.5 * age * age), v0 + grav * age)
    } else {
        let e = det_exp(-drag * age);
        let vt = grav / drag;
        (
            x0 + (v0 - vt) * ((1.0 - e) / drag) + vt * age,
            (v0 - vt) * e + vt,
        )
    };
    if !pos.is_finite() || !vel.is_finite() {
        return false;
    }

    let rad_base = if layer.radius_max.is_finite() && layer.radius_max > 0.0 {
        let mn = nonneg(layer.radius_min);
        lerp(
            mn,
            f64::from(layer.radius_max).max(mn),
            rand01(seed, layer_idx, pid, 11),
        )
    } else {
        nonneg(layer.base_radius).max(1.0)
    };
    let rs0 = finite_or(layer.radius_start_scale, 1.0).max(0.0);
    let rs1 = finite_or(layer.radius_end_scale, 1.0).max(0.0);
    let radius = (rad_base * lerp(rs0, rs1, u)).clamp(0.1, 2048.0) as f32;

    let t_col = rand01(seed, layer_idx, pid, 12);
    let overbright = finite_or(layer.overbright, 1.0).clamp(0.1, 8.0);
    let rgb = [0, 1, 2].map(|c| {
        let base = f64::from(layer.base_color[c]) / 255.0;
        let grad = lerp(
            f64::from(layer.color1[c]),
            f64::from(layer.color2[c]),
            t_col,
        ) / 255.0;
        (base * grad * overbright).clamp(0.0, 4.0) as f32
    });
    let a_min = finite_or(layer.alpha_min, 1.0).clamp(0.0, 1.0);
    let a_max = finite_or(layer.alpha_max, a_min).clamp(a_min, 1.0);
    let a_rand = lerp(a_min, a_max, rand01(seed, layer_idx, pid, 13));
    let a_col = (f64::from(layer.base_color[3]) / 255.0)
        * (lerp(
            f64::from(layer.color1[3]),
            f64::from(layer.color2[3]),
            t_col,
        ) / 255.0);
    let env = fade_envelope(
        u,
        finite_or(layer.start_alpha, 1.0).clamp(0.0, 1.0),
        finite_or(layer.end_alpha, 0.0).clamp(0.0, 1.0),
        finite_or(layer.fade_in_end, 0.12).clamp(0.0, 1.0),
        finite_or(layer.fade_out_start, 0.65).clamp(0.0, 1.0),
    );
    let alpha = (a_rand * a_col * env).clamp(0.0, 1.0) as f32;
    if alpha <= 0.002 {
        return false;
    }

    let r0_deg = finite_or(layer.rotation_min_deg, 0.0);
    let r1_deg = finite_or(layer.rotation_max_deg, r0_deg);
    let rot_deg = lerp(r0_deg, r1_deg, rand01(seed, layer_idx, pid, 14))
        + finite_or(layer.spin_deg_per_sec, 0.0) * age;
    let trail_len = if layer.is_trail {
        let param = finite_or(layer.trail_length_scale, 0.06);
        let raw_speed = vel.length() as f32;
        let speed_hu = if raw_speed.is_finite() {
            raw_speed
        } else {
            0.0
        };
        let min_len = (radius * 2.0).max(0.2);
        let min_hu = f64::from(min_len);
        let cap_hu = min_hu.max(256.0);
        if param > 1.0 {
            // Source `render_sprite_trail` `max length` in Hammer Units
            let max_hu = (param.clamp(min_hu, cap_hu) as f32).max(min_len);
            (speed_hu * 0.06).clamp(min_len, max_hu)
        } else {
            let scale = param.clamp(0.01, 1.0) as f32;
            (speed_hu * scale).clamp(min_len, cap_hu as f32)
        }
    } else {
        0.0
    };
    out.push(ParticleBillboard {
        pos: pos.to_array(),
        vel: vel.to_array(),
        radius,
        rotation_rad: (rot_deg * DEG_TO_RAD) as f32,
        color_rgba: [rgb[0], rgb[1], rgb[2], alpha],
        uv_rect: select_sprite_frame(layer, age, u),
        material: layer.material.clone(),
        additive: layer.additive,
        is_trail: layer.is_trail,
        trail_len,
    });
    true
}

fn select_sprite_frame(layer: &ViewParticleLayerDef, age: f64, u: f64) -> [f32; 4] {
    let n = layer.sprite_frames.len();
    if n == 0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let idx = if layer.anim_fit_lifetime {
        ((u * n as f64).floor() as usize).min(n - 1)
    } else {
        ((age * nonneg(layer.anim_rate)).floor() as usize) % n
    };
    let uv = layer.sprite_frames[idx];
    if uv.iter().all(|v| v.is_finite()) {
        uv
    } else {
        [0.0, 0.0, 1.0, 1.0]
    }
}

fn fade_envelope(u: f64, start_a: f64, end_a: f64, fade_in_end: f64, fade_out_start: f64) -> f64 {
    let fi = fade_in_end.clamp(0.0, 1.0);
    let fo = fade_out_start.clamp(fi, 1.0);
    if fi > 1e-4 && u < fi {
        lerp(start_a, 1.0, u / fi)
    } else if fo < 1.0 - 1e-4 && u > fo {
        lerp(1.0, end_a, (u - fo) / (1.0 - fo))
    } else {
        1.0
    }
}

fn rand_unit_vec(seed: u64, layer_idx: usize, pid: u64, salt: u64) -> DVec3 {
    let z = rand01(seed, layer_idx, pid, salt) * 2.0 - 1.0;
    let sc = DVec2::from_angle(rand01(seed, layer_idx, pid, salt + 1) * TAU);
    let r_xy = (1.0 - z * z).max(0.0).sqrt();
    DVec3::new(r_xy * sc.x, r_xy * sc.y, z)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
#[inline]
fn finite_or(v: f32, fallback: f64) -> f64 {
    if v.is_finite() {
        f64::from(v)
    } else {
        fallback
    }
}
#[inline]
fn nonneg(v: f32) -> f64 {
    finite_or(v, 0.0).max(0.0)
}

#[inline]
fn rand01(seed: u64, layer_idx: usize, pid: u64, salt: u64) -> f64 {
    let mix = |mut x: u64| {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let h = mix(seed ^ (layer_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let v = mix(h ^ pid.wrapping_mul(0xA076_1D64_78BD_642F) ^ salt);
    ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}
