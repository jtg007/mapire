//! Non-destructive Source Cordon Box parser & slicer (`omni-source`, Paket 3.3).
//!
//! Slices a cloned [`Map`] to either an explicit cordon box, the map's active Hammer/Hammer++
//! `cordon`/`cordons` region, or a fast local region centered on the map, seals all 6 sides with
//! leak-proof `TOOLS/TOOLSSKYBOX`, and guarantees valid atmosphere & BE/NF test spawns inside.

use glam::DVec3;
use omni_map::{Aabb, Block, Entity, Map};

use crate::atmosphere::compute_safe_farz_hu;

const CORDON_SKY_THICKNESS: f64 = 32.0;
const MIN_CORDON_XY: f64 = 512.0;
const MIN_CORDON_Z: f64 = 384.0;
const MAX_DEFAULT_HALF_XY: f64 = 2048.0;
const WORLD_LIMIT: f64 = 16_000.0;

const ALWAYS_KEEP_CLASSES: &[&str] = &[
    "light_environment",
    "env_fog_controller",
    "env_tonemap_controller",
    "shadow_control",
    "emp_info_params",
];

/// Summary of a non-destructive cordon slice applied before staging a Cordon-Only compile.
#[derive(Debug, Clone, PartialEq)]
pub struct CordonSliceOutcome {
    pub map: Map,
    pub bounds: Aabb,
    pub kept_blocks: usize,
    pub kept_entities: usize,
    pub added_spawns: usize,
}

/// Parses an active Hammer `cordon` or Hammer++ `cordons` bounding box from `map.vmf_extra`.
pub fn parse_map_cordon_bounds(map: &Map) -> Option<Aabb> {
    if let Some(raw) = &map.vmf_extra.cordon_raw
        && let Some(bb) = parse_cordon_block(raw, true)
    {
        return Some(bb);
    }
    if let Some(raw) = &map.vmf_extra.cordons_raw
        && let Some(bb) = parse_cordon_block(raw, true)
    {
        return Some(bb);
    }
    // Fall back to inactive cordon bounds if explicitly defined in the VMF.
    if let Some(raw) = &map.vmf_extra.cordon_raw
        && let Some(bb) = parse_cordon_block(raw, false)
    {
        return Some(bb);
    }
    map.vmf_extra
        .cordons_raw
        .as_deref()
        .and_then(|raw| parse_cordon_block(raw, false))
}

fn parse_cordon_block(raw: &str, require_active: bool) -> Option<Aabb> {
    let mut depth: usize = 0;
    let mut root_active: Option<bool> = None;
    let mut root_mins: Option<DVec3> = None;
    let mut root_maxs: Option<DVec3> = None;
    let mut sub_cordons: Vec<(bool, Option<DVec3>, Option<DVec3>)> = Vec::new();
    let mut cur_sub: Option<(bool, Option<DVec3>, Option<DVec3>)> = None;

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed == "{" {
            depth += 1;
            if depth == 2 {
                cur_sub = Some((false, None, None));
            }
            continue;
        }
        if trimmed == "}" {
            if depth == 2
                && let Some(sub) = cur_sub.take()
            {
                sub_cordons.push(sub);
            }
            depth = depth.saturating_sub(1);
            continue;
        }
        let Some((k, v)) = parse_quoted_pair(trimmed) else {
            continue;
        };
        if depth <= 1 {
            if k.eq_ignore_ascii_case("active") {
                root_active = Some(v.trim() == "1");
            } else if k.eq_ignore_ascii_case("mins") {
                root_mins = parse_paren_vec3(&v);
            } else if k.eq_ignore_ascii_case("maxs") {
                root_maxs = parse_paren_vec3(&v);
            }
        } else if let Some(sub) = cur_sub.as_mut() {
            if depth == 2 && k.eq_ignore_ascii_case("active") {
                sub.0 = v.trim() == "1";
            } else if k.eq_ignore_ascii_case("mins") && sub.1.is_none() {
                sub.1 = parse_paren_vec3(&v);
            } else if k.eq_ignore_ascii_case("maxs") && sub.2.is_none() {
                sub.2 = parse_paren_vec3(&v);
            }
        }
    }

    if !sub_cordons.is_empty() {
        let master_on = root_active.unwrap_or(true);
        if require_active && !master_on {
            return None;
        }
        for (sub_active, mins, maxs) in sub_cordons {
            if require_active && !sub_active {
                continue;
            }
            if let Some(bb) = valid_cordon_aabb(mins, maxs) {
                return Some(bb);
            }
        }
        return None;
    }

    if require_active && !root_active.unwrap_or(false) {
        return None;
    }
    valid_cordon_aabb(root_mins, root_maxs)
}

fn valid_cordon_aabb(mins: Option<DVec3>, maxs: Option<DVec3>) -> Option<Aabb> {
    let (a, b) = (mins?, maxs?);
    let min = a.min(b);
    let max = a.max(b);
    ((max.x - min.x) >= 16.0 && (max.y - min.y) >= 16.0 && (max.z - min.z) >= 16.0)
        .then_some(Aabb { min, max })
}

fn parse_quoted_pair(line: &str) -> Option<(String, String)> {
    let mut parts = Vec::with_capacity(2);
    let mut rest = line.trim();
    for _ in 0..2 {
        let start = rest.find('"')?;
        let after = &rest[start + 1..];
        let end = after.find('"')?;
        parts.push(after[..end].to_owned());
        rest = &after[end + 1..];
    }
    Some((parts.remove(0), parts.remove(0)))
}

fn parse_paren_vec3(raw: &str) -> Option<DVec3> {
    let cleaned = raw.trim().trim_start_matches('(').trim_end_matches(')');
    let mut nums = cleaned.split_whitespace();
    let x: f64 = nums.next()?.parse().ok()?;
    let y: f64 = nums.next()?.parse().ok()?;
    let z: f64 = nums.next()?.parse().ok()?;
    let v = DVec3::new(x, y, z);
    v.is_finite().then_some(v)
}

/// Non-destructively slices `map` to `explicit_bounds` (or its active VMF cordon, or a centered
/// local region), encloses all 6 faces in `TOOLS/TOOLSSKYBOX`, and ensures Empires spawns + fog.
pub fn slice_map_to_cordon(
    map: &Map,
    explicit_bounds: Option<Aabb>,
) -> Result<CordonSliceOutcome, String> {
    let raw_bounds = explicit_bounds
        .or_else(|| parse_map_cordon_bounds(map))
        .unwrap_or_else(|| default_cordon_bounds(map));
    let bounds = snap_and_clamp_cordon(raw_bounds);

    let mut out = Map {
        world_properties: map.world_properties.clone(),
        blocks: Vec::new(),
        entities: Vec::new(),
        visgroups: map.visgroups.clone(),
        vmf_extra: map.vmf_extra.clone(),
    };
    out.world_properties
        .entry("skyname".to_owned())
        .or_insert_with(|| "sky_day01_01".to_owned());

    // Keep world blocks that intersect the cordon box (dropping giant outer skybox shells).
    for block in &map.blocks {
        let Ok(bb) = block.bounds() else {
            continue;
        };
        if !aabb_intersects(bb, bounds) {
            continue;
        }
        let is_pure_sky = !block.faces.is_empty()
            && block
                .faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSSKYBOX"));
        if is_pure_sky && !aabb_inside_with_margin(bb, bounds, 64.0) {
            continue;
        }
        out.blocks.push(block.clone());
    }

    let kept_blocks = out.blocks.len();

    // Seal all 6 sides around `bounds` with leak-proof `TOOLS/TOOLSSKYBOX`.
    let t = CORDON_SKY_THICKNESS;
    let mn = bounds.min;
    let mx = bounds.max;
    let seal_boxes = [
        (
            "cordon_sky_bottom",
            DVec3::new(mn.x - t, mn.y - t, mn.z - t),
            DVec3::new(mx.x + t, mx.y + t, mn.z),
        ),
        (
            "cordon_sky_top",
            DVec3::new(mn.x - t, mn.y - t, mx.z),
            DVec3::new(mx.x + t, mx.y + t, mx.z + t),
        ),
        (
            "cordon_sky_west",
            DVec3::new(mn.x - t, mn.y - t, mn.z),
            DVec3::new(mn.x, mx.y + t, mx.z),
        ),
        (
            "cordon_sky_east",
            DVec3::new(mx.x, mn.y - t, mn.z),
            DVec3::new(mx.x + t, mx.y + t, mx.z),
        ),
        (
            "cordon_sky_south",
            DVec3::new(mn.x, mn.y - t, mn.z),
            DVec3::new(mx.x, mn.y, mx.z),
        ),
        (
            "cordon_sky_north",
            DVec3::new(mn.x, mx.y, mn.z),
            DVec3::new(mx.x, mx.y + t, mx.z),
        ),
    ];
    for (id, bmin, bmax) in seal_boxes {
        let seal = Block::from_aabb(id, bmin, bmax, "TOOLS/TOOLSSKYBOX")
            .map_err(|e| format!("create cordon seal `{id}`: {e}"))?;
        out.blocks.push(seal);
    }

    // Filter entities: keep global atmosphere/params, keep intersecting entities, drop exterior sky_camera.
    for ent in &map.entities {
        let cls = ent.classname.to_ascii_lowercase();
        if ALWAYS_KEEP_CLASSES.contains(&cls.as_str()) {
            let mut cloned = ent.clone();
            if let Some(orig) = cloned.origin()
                && !point_inside(orig, bounds)
            {
                let safe = clamp_point_inside(orig, bounds, 32.0);
                cloned
                    .properties
                    .insert("origin".to_owned(), format_xyz(safe));
            }
            out.entities.push(cloned);
            continue;
        }
        if cls == "sky_camera" {
            if ent.origin().is_some_and(|p| point_inside(p, bounds)) {
                out.entities.push(ent.clone());
            }
            continue;
        }
        if ent.is_brush_entity() {
            let intersects = ent
                .blocks
                .iter()
                .filter_map(|b| b.bounds().ok())
                .any(|bb| aabb_intersects(bb, bounds));
            if intersects {
                let mut cloned = ent.clone();
                if let Some(orig) = cloned.origin()
                    && !point_inside(orig, bounds)
                {
                    let safe = clamp_point_inside(orig, bounds, 16.0);
                    cloned
                        .properties
                        .insert("origin".to_owned(), format_xyz(safe));
                }
                out.entities.push(cloned);
            }
        } else if ent.origin().is_some_and(|p| point_inside(p, bounds)) {
            out.entities.push(ent.clone());
        }
    }

    let kept_entities = out.entities.len();
    let mut added_spawns = 0usize;

    // Ensure valid Empires BE/NF test spawns & atmosphere inside the cordon interior.
    let center = bounds.center();
    let kept_world_bounds: Vec<Aabb> = out.blocks[..kept_blocks]
        .iter()
        .filter_map(|b| b.bounds().ok())
        .collect();
    let fallback_spawn_z = (bounds.min.z + 48.0)
        .min(bounds.max.z - 80.0)
        .max(bounds.min.z + 16.0);
    for (id, cls, dx) in [
        ("cordon_spawn_imp", "emp_info_player_imp", -64.0),
        ("cordon_spawn_nf", "emp_info_player_nf", 64.0),
    ] {
        let has_cls = out
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case(cls));
        if !has_cls {
            let sx = (center.x + dx).clamp(bounds.min.x + 32.0, bounds.max.x - 32.0);
            let sy = center.y.clamp(bounds.min.y + 32.0, bounds.max.y - 32.0);
            let sz = spawn_z_above_floor(sx, sy, bounds, &kept_world_bounds, fallback_spawn_z);
            let pos = clamp_point_inside(DVec3::new(sx, sy, sz), bounds, 16.0);
            out.entities.push(
                Entity::point(id, cls)
                    .with_property("origin", format_xyz(pos))
                    .with_property("angles", "0 0 0")
                    .with_property("spawnEnabled", "1")
                    .with_property("pointNumber", "0"),
            );
            added_spawns += 1;
        }
    }

    if !out
        .entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case("light_environment"))
    {
        let pos = clamp_point_inside(
            DVec3::new(center.x, center.y, bounds.max.z - 64.0),
            bounds,
            32.0,
        );
        out.entities.push(
            Entity::point("cordon_sun", "light_environment")
                .with_property("origin", format_xyz(pos))
                .with_property("angles", "0 135 0")
                .with_property("pitch", "-45")
                .with_property("_light", "255 244 220 420")
                .with_property("_ambient", "160 185 220 180"),
        );
    }

    let safe_farz = compute_safe_farz_hu(bounds.size().length());
    let mut had_fog = false;
    for ent in &mut out.entities {
        if ent.classname.eq_ignore_ascii_case("env_fog_controller") {
            had_fog = true;
            ent.properties
                .insert("fogenable".to_owned(), "1".to_owned());
            let prev_flags: i64 = ent
                .properties
                .get("spawnflags")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0);
            ent.properties
                .insert("spawnflags".to_owned(), (prev_flags | 1).to_string());
            let cur_farz: i64 = ent
                .properties
                .get("farz")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(-1);
            if cur_farz < safe_farz as i64 {
                ent.properties
                    .insert("farz".to_owned(), safe_farz.to_string());
            }
        }
    }
    if !had_fog {
        let pos = clamp_point_inside(
            DVec3::new(center.x, center.y, bounds.max.z - 96.0),
            bounds,
            32.0,
        );
        out.entities.push(
            Entity::point("cordon_fog", "env_fog_controller")
                .with_property("origin", format_xyz(pos))
                .with_property("fogenable", "1")
                .with_property("spawnflags", "1")
                .with_property("farz", safe_farz.to_string())
                .with_property("fogstart", "2048")
                .with_property("fogend", "24576")
                .with_property("fogcolor", "178 196 218"),
        );
    }

    Ok(CordonSliceOutcome {
        map: out,
        bounds,
        kept_blocks,
        kept_entities,
        added_spawns,
    })
}

fn default_cordon_bounds(map: &Map) -> Aabb {
    let mut acc: Option<Aabb> = None;
    for b in &map.blocks {
        let is_sky = !b.faces.is_empty()
            && b.faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSSKYBOX"));
        if is_sky {
            continue;
        }
        if let Ok(bb) = b.bounds() {
            acc = Some(match acc {
                Some(cur) => Aabb {
                    min: cur.min.min(bb.min),
                    max: cur.max.max(bb.max),
                },
                None => bb,
            });
        }
    }
    let Some(bb) = acc else {
        return Aabb {
            min: DVec3::new(-512.0, -512.0, -64.0),
            max: DVec3::new(512.0, 512.0, 512.0),
        };
    };
    let center = bb.center();
    let half = (bb.size() * 0.5 + DVec3::new(128.0, 128.0, 128.0)).min(DVec3::new(
        MAX_DEFAULT_HALF_XY,
        MAX_DEFAULT_HALF_XY,
        1024.0,
    ));
    Aabb {
        min: DVec3::new(center.x - half.x, center.y - half.y, bb.min.z - 64.0),
        max: DVec3::new(
            center.x + half.x,
            center.y + half.y,
            (bb.max.z + 256.0).min(center.z + 1024.0),
        ),
    }
}

fn spawn_z_above_floor(x: f64, y: f64, bounds: Aabb, world_bounds: &[Aabb], fallback: f64) -> f64 {
    let max_spawn_z = (bounds.max.z - 80.0).max(bounds.min.z + 16.0);
    let mut best_floor_top: Option<f64> = None;
    for bb in world_bounds {
        if bb.max.x >= x - 20.0
            && bb.min.x <= x + 20.0
            && bb.max.y >= y - 20.0
            && bb.min.y <= y + 20.0
            && bb.max.z <= max_spawn_z - 16.0
        {
            best_floor_top = Some(best_floor_top.map_or(bb.max.z, |cur| cur.max(bb.max.z)));
        }
    }
    best_floor_top
        .map(|top| (top + 16.0).clamp(bounds.min.z + 16.0, max_spawn_z))
        .unwrap_or(fallback)
}

fn snap_and_clamp_cordon(bb: Aabb) -> Aabb {
    let snap_down = |v: f64| (v / 16.0).floor() * 16.0;
    let snap_up = |v: f64| (v / 16.0).ceil() * 16.0;
    let x0 = snap_down(bb.min.x).clamp(-WORLD_LIMIT, WORLD_LIMIT - MIN_CORDON_XY);
    let y0 = snap_down(bb.min.y).clamp(-WORLD_LIMIT, WORLD_LIMIT - MIN_CORDON_XY);
    let z0 = snap_down(bb.min.z).clamp(-WORLD_LIMIT, WORLD_LIMIT - MIN_CORDON_Z);
    let x1 = snap_up(bb.max.x).clamp(x0 + MIN_CORDON_XY, WORLD_LIMIT);
    let y1 = snap_up(bb.max.y).clamp(y0 + MIN_CORDON_XY, WORLD_LIMIT);
    let z1 = snap_up(bb.max.z).clamp(z0 + MIN_CORDON_Z, WORLD_LIMIT);
    Aabb {
        min: DVec3::new(x0, y0, z0),
        max: DVec3::new(x1, y1, z1),
    }
}

fn aabb_intersects(a: Aabb, b: Aabb) -> bool {
    a.max.x >= b.min.x
        && a.min.x <= b.max.x
        && a.max.y >= b.min.y
        && a.min.y <= b.max.y
        && a.max.z >= b.min.z
        && a.min.z <= b.max.z
}

fn aabb_inside_with_margin(inner: Aabb, outer: Aabb, margin: f64) -> bool {
    inner.min.x >= outer.min.x - margin
        && inner.max.x <= outer.max.x + margin
        && inner.min.y >= outer.min.y - margin
        && inner.max.y <= outer.max.y + margin
        && inner.min.z >= outer.min.z - margin
        && inner.max.z <= outer.max.z + margin
}

fn point_inside(p: DVec3, bb: Aabb) -> bool {
    p.x >= bb.min.x
        && p.x <= bb.max.x
        && p.y >= bb.min.y
        && p.y <= bb.max.y
        && p.z >= bb.min.z
        && p.z <= bb.max.z
}

fn clamp_point_inside(p: DVec3, bb: Aabb, pad: f64) -> DVec3 {
    let mn = bb.min + DVec3::splat(pad);
    let mx = bb.max - DVec3::splat(pad);
    DVec3::new(
        p.x.clamp(mn.x.min(mx.x), mx.x.max(mn.x)),
        p.y.clamp(mn.y.min(mx.y), mx.y.max(mn.y)),
        p.z.clamp(mn.z.min(mx.z), mx.z.max(mn.z)),
    )
}

fn format_xyz(v: DVec3) -> String {
    format!(
        "{} {} {}",
        v.x.round() as i64,
        v.y.round() as i64,
        v.z.round() as i64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_map_to_vmf_cordon_and_seals_with_skybox_and_spawns() {
        let mut map = Map::new();
        map.vmf_extra.cordon_raw = Some(
            "cordon\n{\n\t\"mins\" \"(-256 -256 -64)\"\n\t\"maxs\" \"(256 256 320)\"\n\t\"active\" \"1\"\n}"
                .to_owned(),
        );
        map.blocks.push(
            Block::from_aabb(
                "inside_floor",
                DVec3::new(-128.0, -128.0, -16.0),
                DVec3::new(128.0, 128.0, 0.0),
                "CONCRETE/CONCRETEFLOOR001A",
            )
            .unwrap(),
        );
        map.blocks.push(
            Block::from_aabb(
                "far_block",
                DVec3::new(4000.0, 4000.0, 0.0),
                DVec3::new(4256.0, 4256.0, 64.0),
                "CONCRETE/CONCRETEWALL001A",
            )
            .unwrap(),
        );
        let sliced = slice_map_to_cordon(&map, None).expect("slice cordon");
        assert_eq!(sliced.kept_blocks, 1);
        assert_eq!(sliced.map.blocks.len(), 7, "1 kept block + 6 skybox seals");
        assert_eq!(sliced.added_spawns, 2);
        assert!(
            sliced
                .map
                .entities
                .iter()
                .any(|e| e.classname == "env_fog_controller")
        );
        assert!(
            sliced
                .map
                .entities
                .iter()
                .any(|e| e.classname == "emp_info_player_imp")
        );
        assert!(
            sliced
                .map
                .entities
                .iter()
                .any(|e| e.classname == "emp_info_player_nf")
        );
    }
}
