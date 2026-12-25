//! Real-time lighting extraction (`light_environment`, `light`, `light_spot`), texel-snapped
//! directional sun shadow frustum, and packed GPU uniform layouts for `omni-view`.

use std::collections::BTreeMap;

use glam::{DMat4, DVec2, DVec3, DVec4};
use omni_map::{Aabb, Map};
use serde::{Deserialize, Serialize};

use crate::model_mesh::{DEFAULT_STUDIO_SUN_DIR, extract_map_sun_dir, parse_source_angles};

/// Maximum number of dynamic `light` and `light_spot` entities uploaded per frame.
pub const MAX_GPU_LIGHTS: usize = 32;
/// Square resolution of the directional sun depth shadow map.
pub const SHADOW_MAP_SIZE: u32 = 2048;

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const MIN_SHADOW_RADIUS_HU: f64 = 2048.0;
const MAX_SHADOW_RADIUS_HU: f64 = 4096.0;
const DEFAULT_LIGHT_RGB_LIN: [f32; 3] = [1.0, 0.96, 0.88];
const STUDIO_SUN_LIN: [f32; 4] = [1.08, 1.00, 0.89, 1.0];
const STUDIO_AMBIENT_LIN: [f32; 4] = [0.210, 0.265, 0.355, 0.0];

/// Runtime toggles and animation clock for Paket 7.2 real-time 3D viewport optics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RealtimeOpticsConfig {
    pub enable_sun_shadows: bool,
    pub enable_live_lights: bool,
    pub enable_3d_skybox_preview: bool,
    pub water_time_sec: f32,
}

impl Default for RealtimeOpticsConfig {
    fn default() -> Self {
        Self {
            enable_sun_shadows: true,
            enable_live_lights: true,
            enable_3d_skybox_preview: true,
            water_time_sec: 0.0,
        }
    }
}

/// GPU layout for one point (`light`, `kind == 0.0`) or spot (`light_spot`, `kind == 1.0`) light
/// (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GpuLight {
    /// `xyz` = world position (HU), `w` = cutoff radius (HU).
    pub pos_radius: [f32; 4],
    /// `xyz` = linear RGB color, `w` = normalized intensity multiplier.
    pub color_intensity: [f32; 4],
    /// `xyz` = unit emit direction (from light toward target), `w` = `cos(inner_half_angle)`.
    pub dir_inner_cos: [f32; 4],
    /// `x` = `cos(outer_half_angle)`, `y` = kind (`0.0` point, `1.0` spot), `z` = 50% dist, `w` = 0.
    pub outer_cos_kind: [f32; 4],
}

impl GpuLight {
    pub const BYTE_SIZE: usize = 64;

    #[inline]
    pub fn write_le_bytes(&self, out: &mut [u8]) {
        let mut off = 0usize;
        for vec in [
            self.pos_radius,
            self.color_intensity,
            self.dir_inner_cos,
            self.outer_cos_kind,
        ] {
            for v in vec {
                out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
        }
    }
}

/// GPU uniform block bound at `@group(2) @binding(0)` in `shaders.wgsl` and `disp_blend.wgsl`
/// (2192 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightingUniform {
    pub sun_view_proj: [[f32; 4]; 4],
    /// `xyz` = unit vector pointing toward the sun, `w` = `1.0` when shadows are active.
    pub sun_dir_enabled: [f32; 4],
    /// `xyz` = linear sun RGB color, `w` = intensity multiplier.
    pub sun_color_intensity: [f32; 4],
    /// `xyz` = linear ambient sky RGB color, `w` = strength.
    pub ambient_color_strength: [f32; 4],
    /// `[shadow_enabled, texel_size, bias, water_time_sec]`.
    pub shadow_params: [f32; 4],
    /// `[active_light_count, enable_live_lights, has_custom_light_env, 0]`.
    pub light_count: [u32; 4],
    pub lights: [GpuLight; MAX_GPU_LIGHTS],
}

impl LightingUniform {
    pub const BYTE_SIZE: usize = 64 + 16 * 5 + MAX_GPU_LIGHTS * GpuLight::BYTE_SIZE;

    /// Serializes the uniform block into little-endian bytes for `queue.write_buffer`.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0u8; Self::BYTE_SIZE];
        let mut off = 0usize;
        for col in self.sun_view_proj {
            for v in col {
                out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
        }
        for vec in [
            self.sun_dir_enabled,
            self.sun_color_intensity,
            self.ambient_color_strength,
            self.shadow_params,
        ] {
            for v in vec {
                out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
        }
        for v in self.light_count {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        for light in &self.lights {
            light.write_le_bytes(&mut out[off..off + GpuLight::BYTE_SIZE]);
            off += GpuLight::BYTE_SIZE;
        }
        out
    }
}

impl Default for LightingUniform {
    fn default() -> Self {
        Self {
            sun_view_proj: DMat4::IDENTITY.as_mat4().to_cols_array_2d(),
            sun_dir_enabled: [
                DEFAULT_STUDIO_SUN_DIR[0],
                DEFAULT_STUDIO_SUN_DIR[1],
                DEFAULT_STUDIO_SUN_DIR[2],
                0.0,
            ],
            sun_color_intensity: STUDIO_SUN_LIN,
            ambient_color_strength: STUDIO_AMBIENT_LIN,
            shadow_params: [0.0, 1.0 / SHADOW_MAP_SIZE as f32, 0.001, 0.0],
            light_count: [0, 0, 0, 0],
            lights: [GpuLight::default(); MAX_GPU_LIGHTS],
        }
    }
}

/// CPU-extracted directional sun, ambient fill, live lights, and shadow camera metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedLighting {
    pub uniform: LightingUniform,
    pub sun_dir: [f32; 3],
    pub shadow_center: DVec3,
    pub shadow_radius_hu: f64,
}

/// Lightweight per-scene light cache stored by `ViewRenderer` to avoid cloning `Map`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CachedMapLights {
    pub sun_dir: DVec3,
    pub sun_color_intensity: [f32; 4],
    pub ambient_color_strength: [f32; 4],
    pub has_custom_env: bool,
    pub map_bounds: Option<Aabb>,
    pub raw_lights: Vec<(DVec3, GpuLight)>,
}

impl Default for CachedMapLights {
    fn default() -> Self {
        Self {
            sun_dir: DVec3::from_array(DEFAULT_STUDIO_SUN_DIR.map(f64::from)).normalize(),
            sun_color_intensity: STUDIO_SUN_LIN,
            ambient_color_strength: STUDIO_AMBIENT_LIN,
            has_custom_env: false,
            map_bounds: None,
            raw_lights: Vec::new(),
        }
    }
}

impl CachedMapLights {
    /// Extracts static map lighting data once on `sync_scene` (zero `Map` retention).
    pub(crate) fn from_map(map: &Map) -> Self {
        let dir = DVec3::from_array(extract_map_sun_dir(map).map(f64::from)).normalize_or_zero();
        let sun_dir = if dir.is_finite() && dir.length_squared() > 0.25 {
            dir
        } else {
            DVec3::from_array(DEFAULT_STUDIO_SUN_DIR.map(f64::from)).normalize()
        };
        let (sun_color_intensity, ambient_color_strength, has_custom_env) =
            extract_light_environment(map);
        Self {
            sun_dir,
            sun_color_intensity,
            ambient_color_strength,
            has_custom_env,
            map_bounds: estimate_map_bounds(map),
            raw_lights: collect_raw_lights(map),
        }
    }

    /// Evaluates the packed GPU `LightingUniform` and snapped shadow frustum for a camera frame.
    pub(crate) fn evaluate(
        &self,
        camera_pos: DVec3,
        focus_pos: DVec3,
        cfg: &RealtimeOpticsConfig,
    ) -> ExtractedLighting {
        let shadow_radius_hu = choose_shadow_radius(self.map_bounds);
        let safe_focus = if focus_pos.is_finite() {
            focus_pos
        } else {
            self.map_bounds.map_or(DVec3::ZERO, |bb| bb.center())
        };
        let (sun_view_proj, shadow_center, depth_range) = build_texel_snapped_sun_matrix(
            self.sun_dir,
            safe_focus,
            shadow_radius_hu,
            self.map_bounds,
        );
        let ref_pos = if camera_pos.is_finite() {
            camera_pos
        } else {
            safe_focus
        };
        let (lights, active_count) = if cfg.enable_live_lights {
            select_closest_lights(&self.raw_lights, ref_pos)
        } else {
            ([GpuLight::default(); MAX_GPU_LIGHTS], 0u32)
        };
        let shadow_enabled = if cfg.enable_sun_shadows { 1.0 } else { 0.0 };
        let texel_hu = (2.0 * shadow_radius_hu) / f64::from(SHADOW_MAP_SIZE);
        let bias = ((texel_hu * 0.65).max(2.0) / depth_range).clamp(0.0002, 0.0022) as f32;
        let water_time = if cfg.water_time_sec.is_finite() {
            cfg.water_time_sec
        } else {
            0.0
        };
        let uniform = LightingUniform {
            sun_view_proj: sun_view_proj.as_mat4().to_cols_array_2d(),
            sun_dir_enabled: [
                self.sun_dir.x as f32,
                self.sun_dir.y as f32,
                self.sun_dir.z as f32,
                shadow_enabled,
            ],
            sun_color_intensity: self.sun_color_intensity,
            ambient_color_strength: self.ambient_color_strength,
            shadow_params: [
                shadow_enabled,
                1.0 / (SHADOW_MAP_SIZE as f32),
                bias,
                water_time,
            ],
            light_count: [
                active_count,
                u32::from(cfg.enable_live_lights),
                u32::from(self.has_custom_env),
                0,
            ],
            lights,
        };
        ExtractedLighting {
            uniform,
            sun_dir: self.sun_dir.as_vec3().to_array(),
            shadow_center,
            shadow_radius_hu,
        }
    }
}

/// Extracts `light_environment`, up to `MAX_GPU_LIGHTS` nearest `light`/`light_spot` entities,
/// and a texel-snapped orthographic directional shadow frustum around `focus_pos`.
pub fn extract_map_lighting(
    map: &Map,
    camera_pos: DVec3,
    focus_pos: DVec3,
    cfg: &RealtimeOpticsConfig,
) -> ExtractedLighting {
    CachedMapLights::from_map(map).evaluate(camera_pos, focus_pos, cfg)
}

fn extract_light_environment(map: &Map) -> ([f32; 4], [f32; 4], bool) {
    let Some(env) = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("light_environment"))
    else {
        return (STUDIO_SUN_LIN, STUDIO_AMBIENT_LIN, false);
    };
    let (sun_rgb, sun_bright) = prop_value(&env.properties, "_light")
        .and_then(parse_source_light_color)
        .unwrap_or((DEFAULT_LIGHT_RGB_LIN, 200.0));
    let sun_intensity = ((sun_bright / 200.0).clamp(0.25, 3.0) * 1.15) as f32;
    let (amb_rgb, amb_bright) = prop_value(&env.properties, "_ambient")
        .and_then(parse_source_light_color)
        .unwrap_or(([0.30, 0.42, 0.62], 100.0));
    let amb_i = ((amb_bright / 200.0).clamp(0.05, 0.85) * 0.40).min(0.36) as f32;
    (
        [sun_rgb[0], sun_rgb[1], sun_rgb[2], sun_intensity],
        [
            amb_rgb[0] * amb_i,
            amb_rgb[1] * amb_i,
            amb_rgb[2] * amb_i,
            1.0,
        ],
        true,
    )
}

fn collect_raw_lights(map: &Map) -> Vec<(DVec3, GpuLight)> {
    let mut out = Vec::new();
    for ent in &map.entities {
        let is_point = ent.classname.eq_ignore_ascii_case("light");
        let is_spot = ent.classname.eq_ignore_ascii_case("light_spot");
        if !is_point && !is_spot {
            continue;
        }
        // Source Engine `spawnflags & 1`: "Initially dark" — skip until turned on.
        let spawnflags = prop_value(&ent.properties, "spawnflags")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if (spawnflags & 1) != 0 {
            continue;
        }
        let Some(origin) = ent.origin().filter(|p| p.is_finite()) else {
            continue;
        };
        let (rgb, brightness) = prop_value(&ent.properties, "_light")
            .and_then(parse_source_light_color)
            .unwrap_or((DEFAULT_LIGHT_RGB_LIN, 200.0));
        if brightness <= 0.1 {
            continue;
        }
        let zero_dist = parse_prop_f64(&ent.properties, "_zero_percent_distance")
            .filter(|&v| v > 8.0)
            .unwrap_or_else(|| (brightness * 3.0).clamp(256.0, 2048.0));
        let fifty_dist = parse_prop_f64(&ent.properties, "_fifty_percent_distance")
            .filter(|&v| v > 4.0)
            .unwrap_or(zero_dist * 0.30)
            .min(zero_dist * 0.90);
        let intensity = ((brightness / 200.0).clamp(0.05, 16.0) * 2.2) as f32;
        let (dir, inner_cos, outer_cos, kind) = if is_spot {
            let emit = extract_spot_emit_dir(&ent.properties);
            let inner = parse_prop_f64(&ent.properties, "_inner_cone")
                .unwrap_or(30.0)
                .clamp(0.5, 89.0);
            let outer = parse_prop_f64(&ent.properties, "_cone")
                .unwrap_or(45.0)
                .clamp(inner + 0.5, 89.5);
            (
                emit.as_vec3().to_array(),
                DVec2::from_angle(inner * DEG_TO_RAD).x as f32,
                DVec2::from_angle(outer * DEG_TO_RAD).x as f32,
                1.0f32,
            )
        } else {
            ([0.0, 0.0, -1.0], 1.0, -1.0, 0.0f32)
        };
        out.push((
            origin,
            GpuLight {
                pos_radius: [
                    origin.x as f32,
                    origin.y as f32,
                    origin.z as f32,
                    zero_dist as f32,
                ],
                color_intensity: [rgb[0], rgb[1], rgb[2], intensity],
                dir_inner_cos: [dir[0], dir[1], dir[2], inner_cos],
                outer_cos_kind: [outer_cos, kind, fifty_dist as f32, 0.0],
            },
        ));
    }
    out
}

fn select_closest_lights(
    raw: &[(DVec3, GpuLight)],
    ref_pos: DVec3,
) -> ([GpuLight; MAX_GPU_LIGHTS], u32) {
    let mut ranked: Vec<(f64, usize)> = raw
        .iter()
        .enumerate()
        .map(|(i, (o, _))| ((*o - ref_pos).length_squared(), i))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = [GpuLight::default(); MAX_GPU_LIGHTS];
    let count = ranked.len().min(MAX_GPU_LIGHTS);
    for (slot, (_, idx)) in ranked.into_iter().take(count).enumerate() {
        out[slot] = raw[idx].1;
    }
    (out, count as u32)
}

fn extract_spot_emit_dir(props: &BTreeMap<String, String>) -> DVec3 {
    let ang = parse_source_angles(props);
    let elev_deg = parse_prop_f64(props, "pitch")
        .filter(|v| v.abs() > 1e-4)
        .unwrap_or(-ang[0]);
    let p = DVec2::from_angle(elev_deg * DEG_TO_RAD);
    let y = DVec2::from_angle(ang[1] * DEG_TO_RAD);
    let dir = DVec3::new(p.x * y.x, p.x * y.y, p.y).normalize_or_zero();
    if dir.is_finite() && dir.length_squared() > 0.25 {
        dir
    } else {
        -DVec3::Z
    }
}

fn parse_source_light_color(raw: &str) -> Option<([f32; 3], f64)> {
    let mut vals = [0.0f64; 4];
    let mut count = 0usize;
    for tok in raw.split_whitespace().take(4) {
        if let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
        {
            vals[count] = v;
            count += 1;
        }
    }
    if count < 3 {
        return None;
    }
    let to_lin = |c: f64| -> f32 {
        let s = (c / 255.0).clamp(0.0, 1.0) as f32;
        s * s * (0.28 + 0.72 * s)
    };
    Some((
        [to_lin(vals[0]), to_lin(vals[1]), to_lin(vals[2])],
        if count >= 4 { vals[3].max(0.0) } else { 200.0 },
    ))
}

fn prop_value<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn parse_prop_f64(props: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    prop_value(props, key)
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn estimate_map_bounds(map: &Map) -> Option<Aabb> {
    let compute = |skip_skybox_ring: bool| {
        let (mut mn, mut mx, mut found) = (
            DVec3::splat(f64::INFINITY),
            DVec3::splat(f64::NEG_INFINITY),
            false,
        );
        let blocks = map.blocks.iter().chain(
            map.entities
                .iter()
                .filter(|e| e.is_brush_entity())
                .flat_map(|e| e.blocks.iter()),
        );
        for block in blocks {
            if skip_skybox_ring && omni_map::is_skybox_ring_block(block) {
                continue;
            }
            if let Ok(rec) = block.reconstruct() {
                mn = mn.min(rec.bounds.min);
                mx = mx.max(rec.bounds.max);
                found = true;
            }
        }
        found.then(|| Aabb::new(mn, mx).ok()).flatten()
    };
    compute(true).or_else(|| compute(false))
}

fn choose_shadow_radius(map_bounds: Option<Aabb>) -> f64 {
    let Some(bb) = map_bounds else {
        return MIN_SHADOW_RADIUS_HU;
    };
    let half_xy = bb.size().x.max(bb.size().y) * 0.55;
    if half_xy > 4096.0 {
        3072.0
    } else {
        half_xy.clamp(MIN_SHADOW_RADIUS_HU, MAX_SHADOW_RADIUS_HU)
    }
}

fn build_texel_snapped_sun_matrix(
    sun_dir: DVec3,
    focus_pos: DVec3,
    radius: f64,
    map_bounds: Option<Aabb>,
) -> (DMat4, DVec3, f64) {
    let fwd = -sun_dir;
    let right = fwd
        .cross(if sun_dir.z.abs() > 0.98 {
            DVec3::Y
        } else {
            DVec3::Z
        })
        .normalize();
    let up = right.cross(fwd).normalize();
    let texel = (2.0 * radius) / f64::from(SHADOW_MAP_SIZE);
    let snapped = right * ((focus_pos.dot(right) / texel).round() * texel)
        + up * ((focus_pos.dot(up) / texel).round() * texel)
        + fwd * ((focus_pos.dot(fwd) / texel).round() * texel);
    let z_span = map_bounds.map_or(radius * 2.0, |bb| bb.size().length() * 0.65);
    let depth_half = z_span.max(radius * 2.0).clamp(4096.0, 16_384.0);
    let eye = snapped + sun_dir * depth_half;
    let (near, far) = (16.0, depth_half * 2.0);
    let view = DMat4::from_cols(
        DVec4::new(right.x, up.x, -fwd.x, 0.0),
        DVec4::new(right.y, up.y, -fwd.y, 0.0),
        DVec4::new(right.z, up.z, -fwd.z, 0.0),
        DVec4::new(-right.dot(eye), -up.dot(eye), fwd.dot(eye), 1.0),
    );
    let (inv_r, inv_d) = (1.0 / radius, 1.0 / (far - near));
    let proj = DMat4::from_cols(
        DVec4::new(inv_r, 0.0, 0.0, 0.0),
        DVec4::new(0.0, inv_r, 0.0, 0.0),
        DVec4::new(0.0, 0.0, -inv_d, 0.0),
        DVec4::new(0.0, 0.0, -near * inv_d, 1.0),
    );
    (proj * view, snapped, far - near)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_map::Entity;

    #[test]
    fn skips_initially_dark_lights_with_spawnflags_bit_0() {
        let mut map = Map::new();
        map.entities.push(
            Entity::point("dark_pt", "light")
                .with_property("origin", "0 0 64")
                .with_property("spawnflags", "1")
                .with_property("_light", "255 200 100 400"),
        );
        map.entities.push(
            Entity::point("dark_spot", "light_spot")
                .with_property("origin", "32 0 64")
                .with_property("spawnflags", "3")
                .with_property("_light", "255 180 80 500"),
        );
        map.entities.push(
            Entity::point("lit_pt", "light")
                .with_property("origin", "64 0 64")
                .with_property("spawnflags", "2")
                .with_property("_light", "255 240 200 300"),
        );
        let ext = extract_map_lighting(
            &map,
            DVec3::ZERO,
            DVec3::ZERO,
            &RealtimeOpticsConfig::default(),
        );
        assert_eq!(
            ext.uniform.light_count[0], 1,
            "only spawnflags=2 light should remain"
        );
        assert!((ext.uniform.lights[0].pos_radius[0] - 64.0).abs() < 1e-4);
    }
}
