//! StudioMDL 3D model mesh DTOs, Valve SDK `AngleMatrix` transform (`libm`), and `light_environment`
//! sun extraction for `omni-view` (strictly workspace-decoupled: depends only on `omni-map`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use glam::{DMat3, DVec2, DVec3};
use omni_map::{Aabb, Block, Entity, Map, is_hidden_helper};

use crate::overlays::{append_selection_cage, push_line};
use crate::vertex::LineVertex;

const DEG_TO_RAD: f64 = PI / 180.0;
/// Default studio raking sun direction when a map has no valid `light_environment`.
pub const DEFAULT_STUDIO_SUN_DIR: [f32; 3] = [0.720_082, -0.220_025, 0.658_075];

/// Returns `true` for Source Engine tool materials that are invisible in-game (`TOOLS/TOOLSSKYBOX`,
/// `TOOLS/TOOLSNODRAW`, `TOOLS/TOOLSINVISIBLE`, `TOOLS/TOOLSBLOCKLIGHT`).
/// Shared across mesh building, ray picking, and camera framing ("Eine Karte").
pub fn is_non_solid_tool_material(material: &str) -> bool {
    let low = material.trim().replace('\\', "/").to_ascii_lowercase();
    low.contains("toolsskybox")
        || low.ends_with("/skybox")
        || low.contains("toolsnodraw")
        || low.contains("toolsinvisible")
        || low.contains("toolsblocklight")
}

/// Returns `true` for whole blocks nobody sees in the game and that would only be in the way while
/// editing: sky and nodraw shells and the tall clip walls around a map.
pub fn is_invisible_shell_block(block: &Block) -> bool {
    !block.faces.is_empty()
        && (block
            .faces
            .iter()
            .all(|f| is_non_solid_tool_material(&f.material))
            || is_hidden_helper(block))
}

/// Returns `true` specifically for `TOOLS/TOOLSSKYBOX` faces.
pub fn is_skybox_material(material: &str) -> bool {
    let low = material.trim().replace('\\', "/").to_ascii_lowercase();
    low.contains("toolsskybox") || low.ends_with("/skybox")
}

/// Returns `true` for non-rendering Source tool materials that must never cast sun shadows.
pub fn is_tool_material_no_shadow(material: &str) -> bool {
    let low = material.trim().replace('\\', "/").to_ascii_lowercase();
    if is_non_solid_tool_material(&low) {
        return true;
    }
    const NO_SHADOW_TOOLS: &[&str] = &[
        "toolstrigger",
        "toolsclip",
        "toolsplayerclip",
        "toolsnpcclip",
        "toolsblockbullets",
        "toolsblock_los",
        "toolsblocklos",
        "toolshint",
        "toolsskip",
        "toolsareaportal",
        "toolsoccluder",
        "toolsfog",
        "toolsskybox2d",
        "water_lod_control",
    ];
    NO_SHADOW_TOOLS.iter().any(|t| low.contains(t))
}

/// Returns `true` for non-displacement blocks whose faces are all non-rendering Source tool
/// materials (`TOOLSTRIGGER`, `TOOLSCLIP`, `TOOLSPLAYERCLIP`, `TOOLSNODRAW`, `TOOLSSKYBOX`,
/// `TOOLSHINT`, `TOOLSSKIP`, `TOOLSFOG`, `TOOLSAREAPORTAL`, etc.) that are invisible in-game.
pub fn is_ingame_invisible_tool_block(block: &Block) -> bool {
    !block.faces.is_empty()
        && block
            .faces
            .iter()
            .all(|f| f.displacement.is_none() && is_tool_material_no_shadow(&f.material))
}

/// One StudioMDL LOD0 vertex handed into `omni-view` in local Source Z-up HU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewModelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// One per-material StudioMDL submesh handed into `omni-view`.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewModelSubmesh {
    pub vertices: Vec<ViewModelVertex>,
    pub indices: Vec<u32>,
    pub material: String,
    pub alpha_test: bool,
    pub translucent: bool,
    pub no_cull: bool,
    pub unlit: bool,
    pub tint_rgb: [f32; 3],
}

/// Cached StudioMDL geometry uploaded to `ViewRenderer` / `RenderOptions`.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewModelAsset {
    pub key: String,
    pub submeshes: Vec<ViewModelSubmesh>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Returns the deterministic lookup key used to match an `omni_map::Entity` to an uploaded
/// [`ViewModelAsset`]:
/// - Entities with an explicit `.mdl` `model` property -> `"mdl:<normalized_path>#<skin>"`
/// - Entities relying on FGD `studio(...)` -> `"cls:<classname_lower>#<skin>"`
pub fn entity_model_lookup_key(entity: &Entity) -> String {
    let skin = entity_skin(entity);
    if let Some(raw) = entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("model"))
        .map(|(_, v)| v.trim().trim_matches('"'))
        && !raw.is_empty()
        && !raw.starts_with('*')
        && raw.to_ascii_lowercase().ends_with(".mdl")
    {
        let norm = raw
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        return format!("mdl:{norm}#{skin}");
    }
    format!(
        "cls:{}#{skin}",
        entity.classname.trim().to_ascii_lowercase()
    )
}

/// Parses an entity's integer `skin` property (clamped `>= 0`).
pub fn entity_skin(entity: &Entity) -> i32 {
    entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("skin"))
        .and_then(|(_, v)| v.trim().parse::<i32>().ok())
        .unwrap_or(0)
        .max(0)
}

/// Parses Source Engine `angles "pitch yaw roll"` (degrees) from entity properties.
pub fn parse_source_angles(properties: &BTreeMap<String, String>) -> [f64; 3] {
    let Some(raw) = properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("angles"))
        .map(|(_, v)| v.as_str())
    else {
        return [0.0, 0.0, 0.0];
    };
    let mut vals = [0.0f64; 3];
    for (dst, tok) in vals.iter_mut().zip(raw.split_whitespace()) {
        if let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
        {
            *dst = v;
        }
    }
    vals
}

/// Exact Valve Source SDK `AngleMatrix(pitch, yaw, roll)` 3×3 rotation matrix (`Rz * Ry * Rx`),
/// computed strictly via `glam::DVec2::from_angle` (`libm`) for deterministic Linux/Windows math.
pub fn source_angle_matrix(pitch_deg: f64, yaw_deg: f64, roll_deg: f64) -> DMat3 {
    let p = DVec2::from_angle(pitch_deg * DEG_TO_RAD);
    let y = DVec2::from_angle(yaw_deg * DEG_TO_RAD);
    let r = DVec2::from_angle(roll_deg * DEG_TO_RAD);
    let (cp, sp) = (p.x, p.y);
    let (cy, sy) = (y.x, y.y);
    let (cr, sr) = (r.x, r.y);
    DMat3::from_cols(
        DVec3::new(cp * cy, cp * sy, -sp),
        DVec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp),
        DVec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp),
    )
}

/// Transforms a local bounding box `(lmin, lmax)` by `origin` + `angles_deg` into a tight world AABB.
pub fn rotated_bounds_aabb(
    origin: DVec3,
    local_min: DVec3,
    local_max: DVec3,
    angles_deg: [f64; 3],
) -> Aabb {
    let rot = source_angle_matrix(angles_deg[0], angles_deg[1], angles_deg[2]);
    let xs = [local_min.x, local_max.x];
    let ys = [local_min.y, local_max.y];
    let zs = [local_min.z, local_max.z];
    let mut mn = DVec3::splat(f64::INFINITY);
    let mut mx = DVec3::splat(f64::NEG_INFINITY);
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let wp = origin + rot * DVec3::new(x, y, z);
                mn = mn.min(wp);
                mx = mx.max(wp);
            }
        }
    }
    Aabb { min: mn, max: mx }
}

/// Extracts the exact in-game direction **toward the sun** from the map's `light_environment`
/// entity (`angles` + `pitch` override), falling back to [`DEFAULT_STUDIO_SUN_DIR`].
pub fn extract_map_sun_dir(map: &Map) -> [f32; 3] {
    let Some(sun) = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("light_environment"))
    else {
        return DEFAULT_STUDIO_SUN_DIR;
    };
    let ang = parse_source_angles(&sun.properties);
    // In Source `light_environment`:
    // - explicit `pitch` keyvalue uses negative degrees for downward sun (`-45` shines down)
    // - `angles` QAngle uses positive degrees for downward pitch (`+45` shines down -> `-ang[0]`).
    let elev_deg = sun
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("pitch"))
        .and_then(|(_, v)| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && v.abs() > 1e-4)
        .unwrap_or(-ang[0]);
    let p = DVec2::from_angle(elev_deg * DEG_TO_RAD);
    let y = DVec2::from_angle(ang[1] * DEG_TO_RAD);
    let to_sun = DVec3::new(-(p.x * y.x), -(p.x * y.y), -p.y).normalize_or_zero();
    if !to_sun.is_finite() || to_sun.z <= 0.001 {
        return DEFAULT_STUDIO_SUN_DIR;
    }
    to_sun.as_vec3().to_array()
}

/// Emits optional wireframe + selection cage for a hardware-instanced StudioMDL entity while
/// skipping all CPU solid-vertex expansion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_instanced_entity_overlays(
    asset: &ViewModelAsset,
    origin: DVec3,
    angles_deg: [f64; 3],
    selected: bool,
    include_wireframe: bool,
    line_vertices: &mut Vec<LineVertex>,
    wireframe_vertices: &mut Vec<LineVertex>,
    bmin: &mut DVec3,
    bmax: &mut DVec3,
    has_bounds: &mut bool,
) {
    let world_aabb = rotated_bounds_aabb(
        origin,
        DVec3::from_array(asset.bounds_min.map(f64::from)),
        DVec3::from_array(asset.bounds_max.map(f64::from)),
        angles_deg,
    );
    *bmin = bmin.min(world_aabb.min);
    *bmax = bmax.max(world_aabb.max);
    *has_bounds = true;

    if include_wireframe {
        let rot = source_angle_matrix(angles_deg[0], angles_deg[1], angles_deg[2]);
        let wcol = if selected {
            [0.361, 0.612, 0.902, 0.92]
        } else {
            [0.72, 0.78, 0.86, 0.75]
        };
        for sub in &asset.submeshes {
            let v_count = sub.vertices.len();
            if v_count == 0 || sub.indices.len() < 3 {
                continue;
            }
            for tri in sub.indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= v_count || i1 >= v_count || i2 >= v_count {
                    continue;
                }
                let xform = |idx: usize| -> [f32; 3] {
                    let p = sub.vertices[idx].position;
                    let lp = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
                    (origin + rot * lp).as_vec3().to_array()
                };
                let (pa, pb, pc) = (xform(i0), xform(i1), xform(i2));
                push_line(wireframe_vertices, pa, pb, wcol);
                push_line(wireframe_vertices, pb, pc, wcol);
                push_line(wireframe_vertices, pc, pa, wcol);
            }
        }
    }

    if selected {
        append_selection_cage(world_aabb, true, line_vertices);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_angle_matrix_and_light_environment_sun_match_valve_sdk() {
        let rot_180 = source_angle_matrix(0.0, 180.0, 0.0);
        let fwd = rot_180 * DVec3::X;
        assert!((fwd - (-DVec3::X)).length() < 1e-9);

        let mut map = Map::new();
        map.entities.push(
            Entity::point("sun", "light_environment")
                .with_property("angles", "0 315 0")
                .with_property("pitch", "-45"),
        );
        let dir = extract_map_sun_dir(&map);
        assert!((dir[0] + 0.5).abs() < 1e-4, "sun x={}", dir[0]);
        assert!((dir[1] - 0.5).abs() < 1e-4, "sun y={}", dir[1]);
        assert!(
            (dir[2] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3,
            "sun z={}",
            dir[2]
        );
    }
}
