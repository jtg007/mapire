//! 3D Skybox, cubemap grid, and Empires atmosphere presets (Raum 7).
//!
//! Enforces Hard Source Engine Rules (`AGENTS.md`):
//! - `env_fog_controller` always carries `fogenable "1"`, `spawnflags "1"` (Master),
//!   and `farz >= compute_safe_farz_hu(map_3d_diag)` (minimum `49,152` HU, NEVER `-1`).
//! - `sky_camera` always carries the EXACT UNDIVIDED `fogstart`/`fogend` world distances
//!   from `env_fog_controller` (Source Engine divides by `scale` internally!).

use glam::DVec3;
use omni_map::{
    Block, Entity, Map, cloud_abyss_sea_material_name, shadow_angles, skybox_fade_material_name,
};
use serde::{Deserialize, Serialize};

use crate::empires_starter::MIN_SAFE_FOG_FARZ;
use crate::vmf::{VmfError, map_geometry_bounds};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtmospherePreset {
    AlpineNoon,
    OvercastTactical,
    DuskAssault,
    DesertSun,
}

#[derive(Debug, Clone, Copy)]
pub struct AtmosphereSpec {
    pub skyname: &'static str,
    pub sun_angles: &'static str,
    pub sun_pitch: &'static str,
    pub sun_light: &'static str,
    pub sun_ambient: &'static str,
    pub sun_spread_angle: &'static str,
    pub fog_color: &'static str,
    pub fog_start_hu: u32,
    pub fog_end_hu: u32,
    pub fog_max_density: &'static str,
    pub shadow_color: &'static str,
    pub shadow_distance: &'static str,
}

impl AtmospherePreset {
    pub fn spec(self) -> AtmosphereSpec {
        match self {
            Self::AlpineNoon => AtmosphereSpec {
                // Blue sky with white clouds and warm neutral lower horizon (`empsky_day3_`).
                skyname: "empsky_day3_",
                sun_angles: "0 131 0",
                sun_pitch: "-42",
                sun_light: "255 232 192 470",
                sun_ambient: "142 174 210 220",
                sun_spread_angle: "2.0",
                fog_color: "162 166 158",
                fog_start_hu: 4096,
                fog_end_hu: 24576,
                fog_max_density: "0.82",
                shadow_color: "110 124 148",
                shadow_distance: "96",
            },
            Self::OvercastTactical => AtmosphereSpec {
                // Light grey cloud cover.
                skyname: "empsky_overcast2",
                sun_angles: "0 311 0",
                sun_pitch: "-55",
                sun_light: "220 228 238 360",
                sun_ambient: "155 166 180 230",
                sun_spread_angle: "6.0",
                fog_color: "186 196 204",
                fog_start_hu: 2560,
                fog_end_hu: 18432,
                fog_max_density: "0.78",
                shadow_color: "120 126 136",
                shadow_distance: "72",
            },
            Self::DuskAssault => AtmosphereSpec {
                // Glowing horizon after sunset.
                skyname: "sky_day01_07",
                sun_angles: "0 117 0",
                sun_pitch: "-22",
                sun_light: "255 176 118 420",
                sun_ambient: "102 114 152 175",
                sun_spread_angle: "3.0",
                fog_color: "178 146 124",
                fog_start_hu: 3072,
                fog_end_hu: 20480,
                fog_max_density: "0.70",
                shadow_color: "86 84 108",
                shadow_distance: "112",
            },
            Self::DesertSun => AtmosphereSpec {
                // Bright blue sky with a glaring sun.
                skyname: "empsky_day2",
                sun_angles: "0 79 0",
                sun_pitch: "-44",
                sun_light: "255 232 196 500",
                sun_ambient: "190 170 142 200",
                sun_spread_angle: "1.5",
                fog_color: "214 202 184",
                fog_start_hu: 4608,
                fog_end_hu: 26624,
                fog_max_density: "0.55",
                shadow_color: "140 122 104",
                shadow_distance: "100",
            },
        }
    }
}

/// Compute safe `env_fog_controller.farz` strictly beyond the 3D playable diagonal + 8,192 HU
/// (minimum `49,152` HU; never `<= 0` / `-1`).
pub fn compute_safe_farz_hu(map_3d_diagonal_hu: f64) -> u32 {
    if !map_3d_diagonal_hu.is_finite() || map_3d_diagonal_hu <= 0.0 {
        return MIN_SAFE_FOG_FARZ;
    }
    let safe = (map_3d_diagonal_hu + 8192.0).ceil();
    (safe as u32).max(MIN_SAFE_FOG_FARZ)
}

/// Apply an [`AtmospherePreset`] to `map`: updates `skyname`, upserts `light_environment`,
/// master `env_fog_controller` (`farz >= safe`), `shadow_control`, and optional `sky_camera`
/// with exact undivided world-unit `fogstart`/`fogend`.
pub fn apply_atmosphere_preset(
    map: &mut Map,
    preset: AtmospherePreset,
    sky_camera_origin: Option<DVec3>,
) {
    let spec = preset.spec();
    let diag = map_geometry_bounds(map)
        .map(|b| b.size().length())
        .unwrap_or(0.0);
    let safe_farz = compute_safe_farz_hu(diag);

    map.world_properties
        .insert("skyname".to_owned(), spec.skyname.to_owned());

    let safe_default_origin = safe_interior_point(map, DVec3::new(0.0, 0.0, 768.0));
    let safe_fog_origin = safe_interior_point(map, DVec3::new(0.0, 0.0, 704.0));
    let safe_shadow_origin = safe_interior_point(map, DVec3::new(0.0, 64.0, 704.0));

    upsert_entity_preserving_origin(
        map,
        "light_environment",
        Entity::point("atmo_sun", "light_environment")
            .with_name("atmo_sun")
            .with_property("origin", fmt_int_vec3(safe_default_origin))
            .with_property("angles", spec.sun_angles)
            .with_property("pitch", spec.sun_pitch)
            .with_property("_light", spec.sun_light)
            .with_property("_ambient", spec.sun_ambient)
            .with_property("SunSpreadAngle", spec.sun_spread_angle),
        false,
    );

    upsert_entity_preserving_origin(
        map,
        "env_fog_controller",
        Entity::point("atmo_fog", "env_fog_controller")
            .with_name("atmo_fog")
            .with_property("origin", fmt_int_vec3(safe_fog_origin))
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", safe_farz.to_string())
            .with_property("fogstart", spec.fog_start_hu.to_string())
            .with_property("fogend", spec.fog_end_hu.to_string())
            .with_property("fogmaxdensity", spec.fog_max_density)
            .with_property("fogcolor", spec.fog_color),
        false,
    );

    upsert_entity_preserving_origin(
        map,
        "shadow_control",
        Entity::point("atmo_shadow", "shadow_control")
            .with_name("atmo_shadow")
            .with_property("origin", fmt_int_vec3(safe_shadow_origin))
            .with_property("angles", shadow_angles(spec.sun_angles, spec.sun_pitch))
            .with_property("color", spec.shadow_color)
            .with_property("distance", spec.shadow_distance),
        false,
    );

    if let Some(cam_origin) = sky_camera_origin {
        // Hard Source Engine Rule: sky_camera carries EXACT UNDIVIDED fogstart/fogend!
        upsert_entity_preserving_origin(
            map,
            "sky_camera",
            Entity::point("atmo_sky_camera", "sky_camera")
                .with_name("atmo_sky_camera")
                .with_property("origin", fmt_int_vec3(cam_origin))
                .with_property("scale", "16")
                .with_property("fogenable", "1")
                .with_property("fogstart", spec.fog_start_hu.to_string())
                .with_property("fogend", spec.fog_end_hu.to_string())
                .with_property("fogmaxdensity", spec.fog_max_density)
                .with_property("fogcolor", spec.fog_color),
            true,
        );
    } else if let Some(existing_sky) = map
        .entities
        .iter_mut()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
    {
        // Keep any existing `sky_camera` synchronized with undivided world-unit fog distances.
        existing_sky
            .properties
            .insert("fogenable".to_owned(), "1".to_owned());
        existing_sky
            .properties
            .insert("fogstart".to_owned(), spec.fog_start_hu.to_string());
        existing_sky
            .properties
            .insert("fogend".to_owned(), spec.fog_end_hu.to_string());
        existing_sky
            .properties
            .insert("fogmaxdensity".to_owned(), spec.fog_max_density.to_owned());
        existing_sky
            .properties
            .insert("fogcolor".to_owned(), spec.fog_color.to_owned());
    }

    // Keep any existing 3D-skybox horizon fade overlays and cloud-sea sheets matched to the
    // updated atmosphere fog color so switching skies never leaves a mismatched horizon tint.
    let fade_mat = skybox_fade_material_name(spec.fog_color);
    for ent in &mut map.entities {
        if ent.classname.eq_ignore_ascii_case("info_overlay")
            && ent
                .properties
                .get("material")
                .is_some_and(|m| m.to_ascii_lowercase().starts_with("omni_sky/skyboxfade_"))
        {
            ent.properties
                .insert("material".to_owned(), fade_mat.clone());
        } else if ent.classname.eq_ignore_ascii_case("func_detail")
            && ent.id.starts_with("sky3d_cloud_sea_")
            && let Some(idx) = ent
                .id
                .strip_prefix("sky3d_cloud_sea_")
                .and_then(|s| s.parse::<usize>().ok())
        {
            let cloud_mat = cloud_abyss_sea_material_name(spec.fog_color, idx);
            for blk in &mut ent.blocks {
                for f in &mut blk.faces {
                    if f.plane.normal.z > 0.9
                        && f.material
                            .to_ascii_lowercase()
                            .starts_with("omni_sky/cloud_abyss_sea_")
                    {
                        f.material = cloud_mat.clone();
                    }
                }
            }
        }
    }
}

/// Build a sealed 1/16-scale 3D-skybox compartment (`TOOLS/TOOLSSKYBOX`) around `center`.
pub fn build_3d_skybox_shell(
    center: DVec3,
    half_extent_hu: f64,
    wall_thickness_hu: f64,
) -> Result<Vec<Block>, VmfError> {
    let h = half_extent_hu.max(128.0);
    let t = wall_thickness_hu.max(16.0);
    let mat = "TOOLS/TOOLSSKYBOX";
    let slabs = [
        (
            "sky3d_floor",
            center + DVec3::new(-h - t, -h - t, -h - t),
            center + DVec3::new(h + t, h + t, -h),
        ),
        (
            "sky3d_ceil",
            center + DVec3::new(-h - t, -h - t, h),
            center + DVec3::new(h + t, h + t, h + t),
        ),
        (
            "sky3d_west",
            center + DVec3::new(-h - t, -h, -h),
            center + DVec3::new(-h, h, h),
        ),
        (
            "sky3d_east",
            center + DVec3::new(h, -h, -h),
            center + DVec3::new(h + t, h, h),
        ),
        (
            "sky3d_south",
            center + DVec3::new(-h - t, -h - t, -h),
            center + DVec3::new(h + t, -h, h),
        ),
        (
            "sky3d_north",
            center + DVec3::new(-h - t, h, -h),
            center + DVec3::new(h + t, h + t, h),
        ),
    ];
    let mut blocks = Vec::with_capacity(6);
    for (id, min, max) in slabs {
        let mut b = Block::from_aabb(id, min, max, mat)?;
        b.name = Some(id.to_owned());
        blocks.push(b);
    }
    Ok(blocks)
}

/// Generate a deterministic grid of `env_cubemap` entities spanning `map`'s playable footprint.
pub fn generate_cubemap_grid(map: &Map, spacing_hu: f64, height_offset_hu: f64) -> Vec<Entity> {
    let Some(bounds) = map_geometry_bounds(map) else {
        return Vec::new();
    };
    let step = spacing_hu.max(256.0);
    let floor_top_z = detect_floor_top_z(map, bounds.min.z, bounds.max.z);
    let z = (floor_top_z + height_offset_hu.max(32.0)).min((bounds.max.z - 16.0).max(floor_top_z));
    let margin = (step * 0.5)
        .min(bounds.size().x * 0.25)
        .min(bounds.size().y * 0.25);
    let x0 = bounds.min.x + margin;
    let x1 = bounds.max.x - margin;
    let y0 = bounds.min.y + margin;
    let y1 = bounds.max.y - margin;

    let mut out = Vec::new();
    let mut idx = 1usize;
    let mut y = y0;
    while y <= y1 + 1e-3 && out.len() < 64 {
        let mut x = x0;
        while x <= x1 + 1e-3 && out.len() < 64 {
            let id = format!("cubemap_{idx}");
            out.push(
                Entity::point(&id, "env_cubemap")
                    .with_name(&id)
                    .with_property("origin", format!("{x:.0} {y:.0} {z:.0}")),
            );
            idx += 1;
            x += step;
        }
        y += step;
    }
    out
}

fn upsert_entity_preserving_origin(
    map: &mut Map,
    classname: &str,
    replacement: Entity,
    overwrite_origin: bool,
) {
    if let Some(existing) = map
        .entities
        .iter_mut()
        .find(|e| e.classname.eq_ignore_ascii_case(classname))
    {
        for (k, v) in replacement.properties {
            if !overwrite_origin && k.eq_ignore_ascii_case("origin") && existing.origin().is_some()
            {
                continue;
            }
            existing.properties.insert(k, v);
        }
    } else {
        map.entities.push(replacement);
    }
}

fn safe_interior_point(map: &Map, preferred: DVec3) -> DVec3 {
    let Some(bounds) = map_geometry_bounds(map) else {
        return preferred;
    };
    let margin_xy = 32.0_f64
        .min(bounds.size().x * 0.25)
        .min(bounds.size().y * 0.25);
    let floor_top = detect_floor_top_z(map, bounds.min.z, bounds.max.z);
    let min_z = (floor_top + 16.0).min(bounds.center().z);
    let max_z = (bounds.max.z - 32.0).max(min_z);
    DVec3::new(
        preferred
            .x
            .clamp(bounds.min.x + margin_xy, bounds.max.x - margin_xy),
        preferred
            .y
            .clamp(bounds.min.y + margin_xy, bounds.max.y - margin_xy),
        preferred.z.clamp(min_z, max_z),
    )
}

fn detect_floor_top_z(map: &Map, world_min_z: f64, world_max_z: f64) -> f64 {
    let mut best = None;
    for blk in &map.blocks {
        if blk
            .faces
            .iter()
            .all(|f| f.material.to_ascii_lowercase().contains("toolsskybox"))
        {
            continue;
        }
        if let Ok(b) = blk.bounds()
            && (b.min.z - world_min_z).abs() <= 2.0
            && b.max.z < world_max_z - 16.0
        {
            best = Some(best.map_or(b.max.z, |cur: f64| cur.max(b.max.z)));
        }
    }
    best.unwrap_or(world_min_z)
}

fn fmt_int_vec3(v: DVec3) -> String {
    format!("{:.0} {:.0} {:.0}", v.x, v.y, v.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_camera_carries_exact_undivided_world_fog_distances() {
        let mut map = Map::sealed_test_room().expect("room");
        apply_atmosphere_preset(
            &mut map,
            AtmospherePreset::DuskAssault,
            Some(DVec3::new(0.0, 0.0, 4096.0)),
        );

        let fog = map
            .entities
            .iter()
            .find(|e| e.classname == "env_fog_controller")
            .expect("fog");
        let sky = map
            .entities
            .iter()
            .find(|e| e.classname == "sky_camera")
            .expect("sky_camera");

        assert_eq!(
            fog.properties.get("fogenable").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fog.properties.get("spawnflags").map(String::as_str),
            Some("1")
        );
        let farz: u32 = fog.properties.get("farz").unwrap().parse().unwrap();
        assert!(farz >= MIN_SAFE_FOG_FARZ);

        // Undivided 1:1 parity!
        assert_eq!(
            sky.properties.get("fogstart"),
            fog.properties.get("fogstart")
        );
        assert_eq!(sky.properties.get("fogend"), fog.properties.get("fogend"));
        assert_eq!(
            sky.properties.get("fogstart").map(String::as_str),
            Some("3072")
        );
        assert_eq!(
            sky.properties.get("fogend").map(String::as_str),
            Some("20480")
        );

        let shell =
            build_3d_skybox_shell(DVec3::new(0.0, 0.0, 4096.0), 512.0, 32.0).expect("shell");
        assert_eq!(shell.len(), 6);
        let cubemaps = generate_cubemap_grid(&map, 256.0, 64.0);
        assert!(!cubemaps.is_empty());
    }
}
