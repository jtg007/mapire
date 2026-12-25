use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Entity, IoConnection, Map};
use serde::{Deserialize, Serialize};

use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::targets::{find_single_entity_index, push_unique_id};

const DEFAULT_LIGHT_RGB: [i64; 3] = [255, 255, 255];
const DEFAULT_LIGHT_INTENSITY: i64 = 200;
const GLOW_SPRITE_ALPHA: &str = "200";
const LIGHT_DYNAMIC_REMOVED_KEYS: &[&str] = &["distance", "brightness", "spotlight_radius"];

/// Read-only summary of a `ConvertDynamicLights` operation for UI confirmation prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicLightConversionPreview {
    pub light_ids: Vec<String>,
    pub affected_io_count: usize,
    pub affected_io_entity_ids: Vec<String>,
}

/// Computes the exact lights and I/O connections affected by `ConvertDynamicLights` without mutating `map`.
pub fn preview_dynamic_light_conversion(
    map: &Map,
    targets: &[String],
    with_glow_sprite: bool,
) -> DynamicLightConversionPreview {
    let selected = select_dynamic_lights_lossy(map, targets);
    if selected.is_empty() {
        return DynamicLightConversionPreview {
            light_ids: Vec::new(),
            affected_io_count: 0,
            affected_io_entity_ids: Vec::new(),
        };
    }

    let light_ids = selected
        .iter()
        .map(|&idx| map.entities[idx].id.clone())
        .collect();
    let glow_map = plan_glow_targets(map, &selected, with_glow_sprite);
    let unconverted_tn = unconverted_dynamic_light_targetnames(map, &selected);

    let mut affected_io_count = 0usize;
    let mut affected_io_entity_ids = Vec::new();
    for entity in &map.entities {
        let (_, changed) = rewrite_connections(
            &entity.connections,
            &glow_map,
            &unconverted_tn,
            with_glow_sprite,
        );
        if changed > 0 {
            affected_io_count += changed;
            affected_io_entity_ids.push(entity.id.clone());
        }
    }

    DynamicLightConversionPreview {
        light_ids,
        affected_io_count,
        affected_io_entity_ids,
    }
}

pub(crate) fn exec_convert_dynamic_lights(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    targets: &[String],
    with_glow_sprite: bool,
) -> Result<(), CommandError> {
    let selected = resolve_dynamic_lights_strict(ctx.map, targets)?;
    let glow_map = plan_glow_targets(ctx.map, &selected, with_glow_sprite);
    let unconverted_tn = unconverted_dynamic_light_targetnames(ctx.map, &selected);
    let mut next_glow_cursor: BTreeMap<String, usize> = BTreeMap::new();
    let mut spawned_sprites = Vec::new();

    for (sub_idx, &eidx) in selected.iter().enumerate() {
        let spec = {
            let entity = &mut ctx.map.entities[eidx];
            let (rgb, intensity) = parse_light_color_and_intensity(&entity.properties);
            let distance = get_prop_ci(&entity.properties, "distance").map(str::to_string);
            let origin = get_prop_ci(&entity.properties, "origin").map(str::to_string);
            let parentname = get_prop_ci(&entity.properties, "parentname")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let visgroup_ids = entity.visgroup_ids.clone();
            let base_tn = get_prop_ci(&entity.properties, "targetname")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            entity.classname = "light_spot".to_string();
            for key in LIGHT_DYNAMIC_REMOVED_KEYS {
                remove_prop_ci(&mut entity.properties, key);
            }
            set_prop_ci(
                &mut entity.properties,
                "_light",
                format!("{} {} {} {intensity}", rgb[0], rgb[1], rgb[2]),
            );
            if let Some(dist) = distance.filter(|d| !d.trim().is_empty()) {
                set_prop_ci(&mut entity.properties, "_distance", dist.trim().to_string());
            }
            set_prop_ci(&mut entity.properties, "_exponent", "1".to_string());
            set_prop_ci(&mut entity.properties, "spawnflags", "0".to_string());
            push_unique_id(&mut ctx.outcome.modified_ids, entity.id.clone());

            let glow_name = base_tn.and_then(|base| {
                let key = base.to_ascii_lowercase();
                let cursor = next_glow_cursor.entry(key.clone()).or_insert(0);
                let name = glow_map
                    .get(&key)
                    .and_then(|v| v.get(*cursor))
                    .cloned()
                    .flatten();
                *cursor += 1;
                name
            });
            GlowSpriteSpec {
                rgb,
                origin,
                parentname,
                visgroup_ids,
                glow_name,
            }
        };

        if with_glow_sprite {
            let sprite_id = ctx.next_id('e', cmd_bytes, sub_idx as u32);
            let sprite = build_glow_sprite(sprite_id.clone(), spec);
            ctx.outcome.created_ids.push(sprite_id);
            spawned_sprites.push(sprite);
        }
    }

    for entity in &mut ctx.map.entities {
        let (rewritten, changed) = rewrite_connections(
            &entity.connections,
            &glow_map,
            &unconverted_tn,
            with_glow_sprite,
        );
        if changed > 0 {
            entity.connections = rewritten;
            push_unique_id(&mut ctx.outcome.modified_ids, entity.id.clone());
        }
    }

    ctx.map.entities.extend(spawned_sprites);
    Ok(())
}

struct GlowSpriteSpec {
    rgb: [i64; 3],
    origin: Option<String>,
    parentname: Option<String>,
    visgroup_ids: Vec<u32>,
    glow_name: Option<String>,
}

fn build_glow_sprite(id: String, spec: GlowSpriteSpec) -> Entity {
    let mut sprite = Entity::point(id, "env_sprite");
    let color = format!("{} {} {}", spec.rgb[0], spec.rgb[1], spec.rgb[2]);
    if let Some(orig) = spec.origin {
        sprite.properties.insert("origin".to_string(), orig);
    }
    if let Some(parent) = spec.parentname {
        sprite.properties.insert("parentname".to_string(), parent);
    }
    for (k, v) in [
        ("model", "sprites/glow01.spr"),
        ("rendermode", "9"),
        ("renderamt", GLOW_SPRITE_ALPHA),
        ("rendercolor", color.as_str()),
        ("scale", "0.5"),
        ("GlowProxySize", "4"),
        ("spawnflags", "1"),
    ] {
        sprite.properties.insert(k.to_string(), v.to_string());
    }
    if let Some(gname) = spec.glow_name {
        sprite
            .properties
            .insert("targetname".to_string(), gname.clone());
        sprite.name = Some(gname);
    }
    sprite.visgroup_ids = spec.visgroup_ids;
    sprite
}

fn all_dynamic_light_indices(map: &Map) -> Vec<usize> {
    map.entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            e.classname
                .eq_ignore_ascii_case("light_dynamic")
                .then_some(i)
        })
        .collect()
}

fn resolve_dynamic_lights_strict(
    map: &Map,
    targets: &[String],
) -> Result<Vec<usize>, CommandError> {
    const EXP: &str =
        r#"{"cmd": "convert_dynamic_lights", "targets": ["e-xxxxx"], "with_glow_sprite": true}"#;
    if targets.is_empty() {
        let all = all_dynamic_light_indices(map);
        if all.is_empty() {
            return Err(invalid_arg(
                "convert_dynamic_lights",
                "no `light_dynamic` entities exist in the map",
                EXP,
            ));
        }
        return Ok(all);
    }

    let mut seen = BTreeSet::new();
    let mut selected = Vec::with_capacity(targets.len());
    for target in targets {
        let idx = find_single_entity_index(map, target)?;
        let entity = &map.entities[idx];
        if !entity.classname.eq_ignore_ascii_case("light_dynamic") {
            return Err(invalid_arg(
                "convert_dynamic_lights",
                format!(
                    "entity `{}` has classname `{}`, expected `light_dynamic`",
                    entity.id, entity.classname
                ),
                EXP,
            ));
        }
        if seen.insert(idx) {
            selected.push(idx);
        }
    }
    Ok(selected)
}

fn select_dynamic_lights_lossy(map: &Map, targets: &[String]) -> Vec<usize> {
    if targets.is_empty() {
        return all_dynamic_light_indices(map);
    }
    let mut seen = BTreeSet::new();
    let mut selected = Vec::new();
    for target in targets {
        if let Ok(idx) = find_single_entity_index(map, target)
            && map.entities[idx]
                .classname
                .eq_ignore_ascii_case("light_dynamic")
            && seen.insert(idx)
        {
            selected.push(idx);
        }
    }
    selected
}

/// Maps lowercased converted `light_dynamic` targetnames to planned glow targetnames.
/// When `with_glow_sprite` is `false`, entries hold `None` so I/O rewriting still matches them.
fn plan_glow_targets(
    map: &Map,
    selected: &[usize],
    with_glow_sprite: bool,
) -> BTreeMap<String, Vec<Option<String>>> {
    let mut taken_tn: BTreeSet<String> = map
        .entities
        .iter()
        .filter_map(|e| get_prop_ci(&e.properties, "targetname"))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut taken_names: BTreeSet<String> = map
        .blocks
        .iter()
        .filter_map(|b| b.name.clone())
        .chain(map.entities.iter().filter_map(|e| e.name.clone()))
        .collect();

    let mut glow_map: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    for &idx in selected {
        let Some(base) = get_prop_ci(&map.entities[idx].properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let entry = glow_map.entry(base.to_ascii_lowercase()).or_default();
        let name =
            with_glow_sprite.then(|| alloc_unique_glow_name(base, &mut taken_tn, &mut taken_names));
        entry.push(name);
    }
    glow_map
}

fn alloc_unique_glow_name(
    base: &str,
    taken_tn: &mut BTreeSet<String>,
    taken_names: &mut BTreeSet<String>,
) -> String {
    let primary = format!("{base}_glow");
    for suffix in 1usize.. {
        let cand = if suffix == 1 {
            primary.clone()
        } else {
            format!("{primary}_{suffix}")
        };
        let lower = cand.to_ascii_lowercase();
        if !taken_tn.contains(&lower) && !taken_names.contains(&cand) {
            taken_tn.insert(lower);
            taken_names.insert(cand.clone());
            return cand;
        }
    }
    unreachable!("unbounded suffix iterator")
}

fn unconverted_dynamic_light_targetnames(map: &Map, selected: &[usize]) -> BTreeSet<String> {
    let selected_set: BTreeSet<usize> = selected.iter().copied().collect();
    map.entities
        .iter()
        .enumerate()
        .filter(|(i, e)| {
            !selected_set.contains(i) && e.classname.eq_ignore_ascii_case("light_dynamic")
        })
        .filter_map(|(_, e)| get_prop_ci(&e.properties, "targetname"))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn rewrite_connections(
    connections: &[IoConnection],
    glow_map: &BTreeMap<String, Vec<Option<String>>>,
    unconverted_tn: &BTreeSet<String>,
    with_glow_sprite: bool,
) -> (Vec<IoConnection>, usize) {
    let mut out = Vec::with_capacity(connections.len());
    let mut affected = 0usize;

    for conn in connections {
        let target_key = conn.target.trim().to_ascii_lowercase();
        let Some(glow_entries) = glow_map.get(&target_key) else {
            out.push(conn.clone());
            continue;
        };
        let has_unconverted = unconverted_tn.contains(&target_key);
        let glow_targets: Vec<&str> = if with_glow_sprite {
            glow_entries.iter().filter_map(Option::as_deref).collect()
        } else {
            Vec::new()
        };

        let input_lower = conn.input.trim().to_ascii_lowercase();
        match input_lower.as_str() {
            "turnon" | "turnoff" | "toggle" => {
                out.push(conn.clone());
                if !glow_targets.is_empty() {
                    let sprite_input = match input_lower.as_str() {
                        "turnon" => "ShowSprite",
                        "turnoff" => "HideSprite",
                        _ => "ToggleSprite",
                    };
                    for g in glow_targets {
                        out.push(companion_conn(conn, g, sprite_input, ""));
                    }
                    affected += 1;
                }
            }
            "color" => {
                if has_unconverted {
                    out.push(conn.clone());
                    if !glow_targets.is_empty() {
                        for g in glow_targets {
                            out.push(companion_conn(conn, g, "Color", &conn.parameter));
                        }
                        affected += 1;
                    }
                } else {
                    for g in glow_targets {
                        out.push(companion_conn(conn, g, "Color", &conn.parameter));
                    }
                    affected += 1;
                }
            }
            "brightness" => {
                let is_off = conn.parameter.trim().parse::<f64>().is_ok_and(|v| v <= 0.0);
                let (light_in, alpha) = if is_off {
                    ("TurnOff", "0")
                } else {
                    ("TurnOn", GLOW_SPRITE_ALPHA)
                };
                if has_unconverted {
                    out.push(conn.clone());
                    if !glow_targets.is_empty() {
                        for g in glow_targets {
                            out.push(companion_conn(conn, g, "Alpha", alpha));
                        }
                        affected += 1;
                    }
                } else {
                    out.push(companion_conn(conn, &conn.target, light_in, ""));
                    for g in glow_targets {
                        out.push(companion_conn(conn, g, "Alpha", alpha));
                    }
                    affected += 1;
                }
            }
            "style" => {
                if has_unconverted {
                    out.push(conn.clone());
                } else {
                    out.push(companion_conn(
                        conn,
                        &conn.target,
                        "SetPattern",
                        &conn.parameter,
                    ));
                    affected += 1;
                }
            }
            "distance" | "_inner_cone" | "_cone" | "spotlight_radius" => {
                if has_unconverted {
                    out.push(conn.clone());
                } else {
                    affected += 1;
                }
            }
            _ => out.push(conn.clone()),
        }
    }

    (out, affected)
}

fn companion_conn(base: &IoConnection, target: &str, input: &str, parameter: &str) -> IoConnection {
    IoConnection {
        output: base.output.clone(),
        target: target.to_string(),
        input: input.to_string(),
        parameter: parameter.to_string(),
        delay: base.delay,
        refire_count: base.refire_count,
    }
}

fn parse_light_color_and_intensity(props: &BTreeMap<String, String>) -> ([i64; 3], i64) {
    let mut rgb = DEFAULT_LIGHT_RGB;
    let mut light_intensity = None;
    if let Some(raw) = get_prop_ci(props, "_light") {
        let mut parts = raw.split_whitespace();
        for ch in &mut rgb {
            if let Some(tok) = parts.next()
                && let Ok(v) = tok.parse::<f64>()
                && v.is_finite()
            {
                *ch = v.round().clamp(0.0, 255.0) as i64;
            }
        }
        if let Some(tok) = parts.next()
            && let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
            && v > 0.0
        {
            light_intensity = Some((v.round() as i64).max(1));
        }
    }
    let intensity = light_intensity.unwrap_or_else(|| {
        get_prop_ci(props, "brightness")
            .and_then(|raw| raw.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|b| {
                if b <= 10.0 {
                    (b * 50.0).round().clamp(50.0, 500.0) as i64
                } else {
                    b.round().clamp(1.0, 2000.0) as i64
                }
            })
            .unwrap_or(DEFAULT_LIGHT_INTENSITY)
    });
    (rgb, intensity)
}

fn invalid_arg(
    command: &'static str,
    message: impl Into<String>,
    expected: &'static str,
) -> CommandError {
    CommandError::InvalidArgument {
        command,
        message: message.into(),
        expected,
    }
}

fn get_prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .get(key)
        .or_else(|| {
            props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
}

fn set_prop_ci(props: &mut BTreeMap<String, String>, key: &str, value: String) {
    remove_prop_ci(props, key);
    props.insert(key.to_string(), value);
}

fn remove_prop_ci(props: &mut BTreeMap<String, String>, key: &str) {
    props.retain(|k, _| !k.eq_ignore_ascii_case(key));
}
