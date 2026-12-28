//! Objects of Half-Life and Quake in the words of Source: classes, keys and what triggers what.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Entity, IoConnection};

type Keys = BTreeMap<String, String>;

/// Objects of the old games without any use in a map for Empires.
const LEFT_OUT: &[&str] = &[
    "ambient_drip",
    "ambient_drone",
    "cycler",
    "cycler_sprite",
    "cycler_weapon",
    "env_blood",
    "env_bubbles",
    "env_glow",
    "env_sound",
    "env_sprite",
    "env_state",
    "func_mortar_field",
    "func_wall_wad",
    "gibshooter",
    "infodecal",
    "path_corner",
    "scripted_sentence",
    "scripted_sequence",
    "speaker",
    "target_cdaudio",
    "trigger_camera",
    "trigger_cdaudio",
    "trigger_changelevel",
    "trigger_changetarget",
    "trigger_endsection",
    "trigger_monsterjump",
    "trigger_setskill",
    "trigger_secret",
    "world_items",
];

/// Keys that mean something else in Source, such as numbers instead of sound files.
const OLD_KEYS: &[&str] = &[
    "_minlight",
    "locked_sentence",
    "locked_sound",
    "movesnd",
    "sounds",
    "stopsnd",
    "unlocked_sentence",
    "unlocked_sound",
    "skin",
    "body",
    "sequence",
    "frame",
    "framerate",
    "zhlt_lightflags",
    "zhlt_detaillevel",
    "zhlt_chopdown",
    "zhlt_chopup",
    "zhlt_clipnodedetaillevel",
    "zhlt_coplanarpriority",
    "zhlt_invisible",
    "zhlt_noclip",
    "wad",
];

/// Starts of the two teams of Counter-Strike, which reuses the ones of Half-Life.
const COUNTER_STRIKE: &[&str] = &[
    "func_bomb_target",
    "func_buyzone",
    "func_hostage_rescue",
    "func_vip_safetyzone",
    "hostage_entity",
    "info_bomb_target",
    "info_hostage_rescue",
    "info_map_parameters",
    "info_vip_start",
];
const COUNTER_STRIKE_NAMES: &[&str] = &[
    "aim_", "as_", "awp_", "cs_", "de_", "es_", "fun_", "fy_", "he_", "ka_", "35hp",
];

pub(crate) fn is_counter_strike(map_name: &str, classes: &BTreeSet<String>) -> bool {
    let name = map_name.to_ascii_lowercase();
    COUNTER_STRIKE.iter().any(|class| classes.contains(*class))
        || COUNTER_STRIKE_NAMES.iter().any(|n| name.starts_with(n))
}

fn numbers(value: &str) -> Vec<f64> {
    let parts = value.split_whitespace().filter_map(|v| v.parse().ok());
    parts.filter(|v: &f64| v.is_finite()).collect()
}

/// The object in the words of Source, without its blocks. `None` if it has no use.
pub(crate) fn translate(
    number: usize,
    keys: &[(String, String)],
    counter_strike: bool,
    scale: f64,
) -> Option<Entity> {
    let mut keys: Keys = keys
        .iter()
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let old = keys.remove("classname")?.to_ascii_lowercase();
    let moves = old.starts_with("func_") || old.starts_with("trigger_");
    if LEFT_OUT.contains(&old.as_str()) || (old.starts_with("path_") && scale > 1.0) {
        return None;
    }
    keys.retain(|k, _| !OLD_KEYS.contains(&k.as_str()));
    if let Some(origin) = keys.get_mut("origin") {
        let [x, y, z] = numbers(origin)[..] else {
            return None;
        };
        *origin = format!("{} {} {}", x * scale, y * scale, z * scale);
    }
    if let Some(angle) = keys.remove("angle").and_then(|a| a.parse::<f64>().ok()) {
        let angles = match angle {
            -1.0 => "-90 0 0".to_owned(),
            -2.0 => "90 0 0".to_owned(),
            a => format!("0 {a} 0"),
        };
        keys.entry("angles".into()).or_insert(angles);
    }
    let class = new_class(&old, counter_strike);
    if class.starts_with("light") {
        light(&old, class, &mut keys, scale);
    }
    match class {
        "func_door" | "func_button" | "func_conveyor" | "func_water_analog" => {
            if let Some(angles) = keys.remove("angles") {
                keys.insert("movedir".into(), angles);
            }
        }
        "trigger_push" => {
            if let Some(angles) = keys.remove("angles") {
                keys.insert("pushdir".into(), angles);
            }
        }
        _ => {}
    }
    flags(class, &mut keys);
    let id = format!("old_{number}");
    let mut entity = Entity::point(id, class);
    if old == "multi_manager" {
        entity.connections = steps(&mut keys);
    }
    if let Some(speed) = keys
        .get("speed")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|_| moves)
    {
        keys.insert("speed".into(), (speed * scale).to_string());
    }
    entity.properties = keys;
    Some(entity)
}

fn new_class(old: &str, counter_strike: bool) -> &str {
    match old {
        "info_player_start" if counter_strike => "info_player_counterterrorist",
        "info_player_deathmatch" if counter_strike => "info_player_terrorist",
        "info_player_coop" | "info_player_team1" => "info_player_deathmatch",
        "func_wall" | "func_wall_toggle" | "func_pushable" | "func_healthcharger"
        | "func_recharge" | "func_guntarget" | "func_vehicle" | "func_episodegate"
        | "func_bossgate" | "func_plat" => "func_brush",
        "func_tank" | "func_tanklaser" | "func_tankmortar" | "func_tankrocket" => "func_brush",
        "func_water" => "func_water_analog",
        "momentary_door" => "func_door",
        "momentary_rot_button" => "func_rot_button",
        "multi_manager" | "trigger_relay" | "trigger_counter" => "logic_relay",
        "trigger_auto" => "logic_auto",
        light if light.starts_with("light_") => match light {
            "light_environment" | "light_spot" => light,
            _ => "light",
        },
        other => other,
    }
}

/// Brings the many ways to write a light into the one of Source.
fn light(old: &str, class: &str, keys: &mut Keys, scale: f64) {
    let quake = scale > 1.0;
    let value = keys.remove("_light").or_else(|| keys.remove("light"));
    keys.remove("light");
    let mut parts = numbers(value.as_deref().unwrap_or(""));
    let flame = old.contains("flame") || old.contains("torch");
    let tint = if flame {
        [255.0, 190.0, 110.0]
    } else {
        [255.0, 236.0, 205.0]
    };
    if parts.len() < 3 {
        let strength = parts.first().copied().unwrap_or(200.0);
        let color = keys
            .remove("_color")
            .map(|c| numbers(&c))
            .unwrap_or_default();
        let color = match color[..] {
            [r, g, b] if r.max(g).max(b) <= 1.0 => [r * 255.0, g * 255.0, b * 255.0],
            [r, g, b] => [r, g, b],
            _ if quake => tint,
            _ => [255.0; 3],
        };
        parts = [&color[..], &[strength]].concat();
    }
    let strength = parts.get(3).copied().unwrap_or(200.0);
    let line = |strength: f64| {
        // Source reads colors on a curve that makes them stronger; the root takes that back.
        let [r, g, b] = [0, 1, 2].map(|i| {
            let part = parts[i].clamp(0.0, 255.0) / 255.0;
            (part.sqrt() * 255.0).round()
        });
        format!("{r} {g} {b} {}", strength.clamp(1.0, 4000.0).round())
    };
    keys.insert("_light".into(), line(strength));
    keys.insert("_lighthdr".into(), "-1 -1 -1 1".into());
    if quake {
        // Lights of Quake fade in a straight line and end at a distance of their strength.
        let reach = strength * scale;
        keys.insert(
            "_fifty_percent_distance".into(),
            (reach * 0.4).round().to_string(),
        );
        keys.insert(
            "_zero_percent_distance".into(),
            (reach * 1.3).round().to_string(),
        );
    }
    if class == "light_environment" {
        keys.insert("_ambient".into(), line(strength * 0.35));
        keys.insert("_ambienthdr".into(), "-1 -1 -1 1".into());
    }
    if class == "light_spot" {
        let outer = keys.remove("_cone2").or_else(|| keys.get("_cone").cloned());
        if let Some(inner) = keys.remove("_cone") {
            keys.insert("_inner_cone".into(), inner);
        }
        keys.insert("_cone".into(), outer.unwrap_or_else(|| "45".into()));
    }
}

/// In Source, doors and buttons only react to touch or use if a flag says so.
fn flags(class: &str, keys: &mut Keys) {
    let old: u32 = keys
        .get("spawnflags")
        .and_then(|f| f.parse().ok())
        .unwrap_or(0);
    let named = keys.get("targetname").is_some_and(|n| !n.is_empty());
    let new = match class {
        "func_door" | "func_door_rotating" if old & 256 == 0 && !named => old | 1024,
        "func_button" | "func_rot_button" if old & 256 == 0 => old | 1024,
        "trigger_once" | "trigger_multiple" | "trigger_push" | "trigger_hurt"
        | "trigger_teleport" => old | 1,
        "func_brush" => 0,
        _ => old,
    };
    if new != old {
        keys.insert("spawnflags".into(), new.to_string());
    }
}

/// A `multi_manager` lists objects and the seconds until each of them is triggered.
fn steps(keys: &mut Keys) -> Vec<IoConnection> {
    let known = [
        "origin",
        "angles",
        "targetname",
        "spawnflags",
        "target",
        "wait",
    ];
    let is_step = |k: &String, v: &String| !known.contains(&k.as_str()) && v.parse::<f64>().is_ok();
    let found: Vec<(String, f64)> = keys
        .iter()
        .filter(|(k, v)| is_step(k, v))
        .map(|(k, v)| {
            let name = k.split('#').next().unwrap_or(k);
            (name.to_owned(), v.parse().unwrap_or(0.0))
        })
        .collect();
    keys.retain(|k, v| !is_step(k, v));
    let steps = found.into_iter();
    steps
        .map(|(target, delay)| wire("OnTrigger", target, delay))
        .collect()
}

fn wire(output: &str, target: String, delay: f64) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target,
        input: String::new(),
        parameter: String::new(),
        delay: delay.clamp(0.0, 600.0),
        refire_count: -1,
    }
}

/// Old games trigger whatever has the name in `target`. Source needs a connection that also says
/// what shall happen, and that depends on what the target is.
pub(crate) fn connect(entities: &mut [Entity]) {
    let mut input_of: BTreeMap<String, &'static str> = BTreeMap::new();
    for e in entities.iter() {
        let Some(name) = e.properties.get("targetname").filter(|n| !n.is_empty()) else {
            continue;
        };
        let input = match e.classname.as_str() {
            "logic_relay" => "Trigger",
            "func_breakable" | "func_physbox" => "Break",
            "func_button" | "func_rot_button" => "Press",
            "ambient_generic" => "ToggleSound",
            "env_explosion" => "Explode",
            "env_shake" => "StartShake",
            "env_spark" => "SparkOnce",
            "game_text" => "Display",
            "env_fade" => "Fade",
            "env_beam" | "env_laser" => "Toggle",
            class if class.starts_with("info_") || class.starts_with("path_") => continue,
            _ => "Toggle",
        };
        input_of.entry(name.to_ascii_lowercase()).or_insert(input);
    }
    for e in entities {
        let output = match e.classname.as_str() {
            "func_button" | "func_rot_button" => Some("OnPressed"),
            "trigger_once" | "trigger_multiple" => Some("OnStartTouch"),
            "trigger_hurt" => Some("OnHurtPlayer"),
            "func_door" | "func_door_rotating" => Some("OnFullyOpen"),
            "func_breakable" => Some("OnBreak"),
            "logic_relay" => Some("OnTrigger"),
            "logic_auto" => Some("OnMapSpawn"),
            _ => None,
        };
        if let Some(output) = output
            && let Some(target) = e.properties.remove("target")
        {
            let delay = e.properties.get("delay").and_then(|d| d.parse().ok());
            e.connections
                .push(wire(output, target, delay.unwrap_or(0.0)));
        }
        e.connections.retain_mut(|c| {
            let input = input_of.get(&c.target.to_ascii_lowercase());
            c.input = input.copied().unwrap_or_default().to_owned();
            input.is_some()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(keys: &[(&str, &str)], cs: bool, scale: f64) -> Entity {
        let keys: Vec<_> = keys
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        translate(1, &keys, cs, scale).expect("object")
    }

    #[test]
    fn a_button_opens_its_door() {
        let door = [
            ("classname", "func_door"),
            ("targetname", "Gate"),
            ("angle", "-1"),
        ];
        let button = [
            ("classname", "func_button"),
            ("target", "gate"),
            ("delay", "2"),
        ];
        let mut all = [object(&door, false, 1.0), object(&button, false, 1.0)];
        connect(&mut all);
        assert_eq!(all[0].properties["movedir"], "-90 0 0");
        assert!(
            !all[0].properties.contains_key("spawnflags"),
            "only the button opens it"
        );
        assert_eq!(all[1].properties["spawnflags"], "1024");
        let wire = &all[1].connections[0];
        assert_eq!(
            (wire.output.as_str(), wire.input.as_str()),
            ("OnPressed", "Toggle")
        );
        assert_eq!(wire.delay, 2.0);
    }

    #[test]
    fn lights_and_starts_are_translated() {
        let quake = object(
            &[
                ("classname", "light"),
                ("light", "300"),
                ("origin", "10 0 0"),
            ],
            false,
            1.3,
        );
        assert_eq!(quake.properties["_light"], "255 245 229 300");
        assert_eq!(quake.properties["origin"], "13 0 0");
        let start = object(&[("classname", "info_player_start")], true, 1.0);
        assert_eq!(start.classname, "info_player_counterterrorist");
        let broken = [
            ("classname", "light"),
            ("_light", "nan x"),
            ("origin", "1 2 3"),
        ];
        assert_eq!(
            object(&broken, false, 1.0).properties["_light"],
            "255 255 255 200"
        );
        let odd = [
            ("classname".to_owned(), "light".to_owned()),
            ("origin".to_owned(), "a b".to_owned()),
        ];
        assert!(translate(1, &odd, false, 1.0).is_none());
    }
}
