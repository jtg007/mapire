use std::collections::BTreeMap;

use omni_map::{Entity, IoConnection, Map};

use crate::{Command, CommandError, History, canonical_map_hash, preview_dynamic_light_conversion};

fn conn(output: &str, target: &str, input: &str, parameter: &str, delay: f64) -> IoConnection {
    IoConnection {
        output: output.to_string(),
        target: target.to_string(),
        input: input.to_string(),
        parameter: parameter.to_string(),
        delay,
        refire_count: -1,
    }
}

fn dyn_light(
    id: &str,
    name: Option<&str>,
    targetname: Option<&str>,
    origin: &str,
    props: &[(&str, &str)],
) -> Entity {
    let mut e = Entity::point(id, "light_dynamic").with_property("origin", origin);
    e.name = name.map(str::to_string);
    if let Some(tn) = targetname {
        e.properties
            .insert("targetname".to_string(), tn.to_string());
    }
    for (k, v) in props {
        e.properties.insert((*k).to_string(), (*v).to_string());
    }
    e
}

fn prop<'a>(e: &'a Entity, key: &str) -> Option<&'a str> {
    e.properties.get(key).map(String::as_str)
}

fn find_ent<'a>(map: &'a Map, id: &str) -> &'a Entity {
    map.entities.iter().find(|e| e.id == id).unwrap()
}

fn assert_props(e: &Entity, expected: &[(&str, &str)]) {
    for (k, v) in expected {
        assert_eq!(prop(e, k), Some(*v), "mismatch for key `{k}` on `{}`", e.id);
    }
}

#[test]
fn batch_set_updates_world_and_multiple_entities_in_one_undo_step() {
    let mut map = Map::new();
    map.world_properties
        .insert("obsolete".to_string(), "1".to_string());
    for (id, name, val) in [("e-l0001", "lamp_a", "a"), ("e-l0002", "lamp_b", "b")] {
        map.entities.push(
            Entity::point(id, "light")
                .with_name(name)
                .with_property("old_key", val),
        );
    }
    let initial_hash = canonical_map_hash(&map);
    let (h1, out) = History::new(map)
        .apply(&[Command::BatchSet {
            targets: vec![
                "world".into(),
                "lamp_a".into(),
                "e-l0001".into(),
                "e-l0002".into(),
                "worldspawn".into(),
            ],
            properties: BTreeMap::from([("style".into(), "10".into())]),
            remove: vec!["obsolete".into(), "old_key".into()],
        }])
        .expect("batch_set should succeed");

    assert_eq!(h1.undo_len(), 1);
    assert_eq!(out.modified_ids, vec!["world", "e-l0001", "e-l0002"]);
    assert_eq!(
        h1.map().world_properties.get("style").map(String::as_str),
        Some("10")
    );
    assert!(!h1.map().world_properties.contains_key("obsolete"));
    for id in ["e-l0001", "e-l0002"] {
        let e = find_ent(h1.map(), id);
        assert_eq!(prop(e, "style"), Some("10"));
        assert!(!e.properties.contains_key("old_key"));
    }
    let applied_hash = canonical_map_hash(h1.map());
    let undone = h1.undo().expect("single undo should revert all targets");
    assert_eq!(canonical_map_hash(undone.map()), initial_hash);
    assert_eq!(
        canonical_map_hash(undone.redo().unwrap().map()),
        applied_hash
    );
}

#[test]
fn batch_set_is_atomic_on_missing_target_and_validates_inputs() {
    let mut map = Map::new();
    map.entities
        .push(Entity::point("e-keep1", "light").with_name("keep"));
    let initial_hash = canonical_map_hash(&map);
    let h = History::new(map);
    let kv = || BTreeMap::from([("k".into(), "v".into())]);

    let err = h
        .apply(&[Command::BatchSet {
            targets: vec!["world".into(), "keep".into(), "missing".into()],
            properties: kv(),
            remove: Vec::new(),
        }])
        .unwrap_err();
    assert!(matches!(err, CommandError::TargetNotFound { .. }));
    assert_eq!(canonical_map_hash(h.map()), initial_hash);

    for bad in [
        Command::BatchSet {
            targets: Vec::new(),
            properties: kv(),
            remove: Vec::new(),
        },
        Command::BatchSet {
            targets: vec!["world".into()],
            properties: BTreeMap::new(),
            remove: Vec::new(),
        },
        Command::BatchSet {
            targets: vec!["world".into()],
            properties: BTreeMap::from([("  ".into(), "v".into())]),
            remove: Vec::new(),
        },
    ] {
        assert!(matches!(
            h.apply(&[bad]),
            Err(CommandError::InvalidArgument { .. })
        ));
    }
}

#[test]
fn convert_dynamic_lights_with_glow_rewrites_io_and_preserves_metadata() {
    let mut map = Map::new();
    let mut light = dyn_light(
        "e-dyn01",
        Some("hangar_lamp"),
        Some("LampA"),
        "128 64 96",
        &[
            ("_light", "255 180 90"),
            ("brightness", "6"),
            ("distance", "512"),
            ("spotlight_radius", "160"),
            ("angles", "90 0 0"),
            ("parentname", "rig_01"),
            ("target", "aim_01"),
            ("_inner_cone", "25"),
            ("_cone", "55"),
            ("pitch", "-90"),
            ("style", "2"),
            ("spawnflags", "15"),
        ],
    );
    light.visgroup_ids = vec![3, 7];

    let mut trigger = Entity::point("e-trg01", "trigger_multiple").with_name("switch_box");
    trigger.connections = vec![
        conn("OnStartTouch", "lampa", "TurnOn", "", 0.0),
        conn("OnEndTouch", "LAMPA", "TurnOff", "", 0.5),
        conn("OnTrigger", "LampA", "Toggle", "", 0.0),
        conn("OnUser1", "LampA", "Color", "10 20 30", 1.0),
        conn("OnUser2", "LampA", "Brightness", "0", 0.0),
        conn("OnUser3", "LampA", "Brightness", "8", 0.25),
        conn("OnUser4", "LampA", "style", "mmmaaa", 0.0),
        conn("OnUser4", "LampA", "distance", "256", 0.0),
        conn("OnUser4", "LampA", "_inner_cone", "10", 0.0),
        conn("OnUser4", "LampA", "_cone", "40", 0.0),
        conn("OnUser4", "LampA", "spotlight_radius", "90", 0.0),
        conn("OnKilled", "LampA", "Kill", "", 0.0),
        conn("OnTrigger", "other_target", "TurnOn", "", 0.0),
    ];
    map.entities.extend([light, trigger]);

    let preview = preview_dynamic_light_conversion(&map, &[], true);
    assert_eq!(preview.light_ids, vec!["e-dyn01"]);
    assert_eq!(preview.affected_io_count, 11);
    assert_eq!(preview.affected_io_entity_ids, vec!["e-trg01"]);
    let preview_no_glow = preview_dynamic_light_conversion(&map, &[], false);
    assert_eq!(preview_no_glow.light_ids, vec!["e-dyn01"]);
    assert_eq!(preview_no_glow.affected_io_count, 8);
    assert_eq!(preview_no_glow.affected_io_entity_ids, vec!["e-trg01"]);

    let initial_hash = canonical_map_hash(&map);
    let cmd = Command::ConvertDynamicLights {
        targets: Vec::new(),
        with_glow_sprite: true,
    };
    let (h1, out) = History::new(map.clone())
        .apply(std::slice::from_ref(&cmd))
        .unwrap();
    let (h1_alt, out_alt) = History::new(map).apply(&[cmd]).unwrap();
    assert_eq!(
        canonical_map_hash(h1.map()),
        canonical_map_hash(h1_alt.map())
    );
    assert_eq!(out, out_alt);
    assert_eq!(out.created_ids.len(), 1);
    assert_eq!(out.modified_ids, vec!["e-dyn01", "e-trg01"]);

    let converted = find_ent(h1.map(), "e-dyn01");
    assert_eq!(converted.classname, "light_spot");
    assert_eq!(converted.name.as_deref(), Some("hangar_lamp"));
    assert_eq!(converted.visgroup_ids, vec![3, 7]);
    for k in ["distance", "brightness", "spotlight_radius"] {
        assert!(!converted.properties.contains_key(k));
    }
    assert_props(
        converted,
        &[
            ("_light", "255 180 90 300"),
            ("_distance", "512"),
            ("_exponent", "1"),
            ("spawnflags", "0"),
            ("origin", "128 64 96"),
            ("angles", "90 0 0"),
            ("targetname", "LampA"),
            ("parentname", "rig_01"),
            ("target", "aim_01"),
            ("_inner_cone", "25"),
            ("_cone", "55"),
            ("pitch", "-90"),
            ("style", "2"),
        ],
    );

    let sprite = find_ent(h1.map(), &out.created_ids[0]);
    assert_eq!(sprite.classname, "env_sprite");
    assert_eq!(sprite.name.as_deref(), Some("LampA_glow"));
    assert_eq!(sprite.visgroup_ids, vec![3, 7]);
    assert_props(
        sprite,
        &[
            ("origin", "128 64 96"),
            ("parentname", "rig_01"),
            ("model", "sprites/glow01.spr"),
            ("rendermode", "9"),
            ("renderamt", "200"),
            ("rendercolor", "255 180 90"),
            ("scale", "0.5"),
            ("GlowProxySize", "4"),
            ("spawnflags", "1"),
            ("targetname", "LampA_glow"),
        ],
    );

    assert_eq!(
        find_ent(h1.map(), "e-trg01").connections,
        vec![
            conn("OnStartTouch", "lampa", "TurnOn", "", 0.0),
            conn("OnStartTouch", "LampA_glow", "ShowSprite", "", 0.0),
            conn("OnEndTouch", "LAMPA", "TurnOff", "", 0.5),
            conn("OnEndTouch", "LampA_glow", "HideSprite", "", 0.5),
            conn("OnTrigger", "LampA", "Toggle", "", 0.0),
            conn("OnTrigger", "LampA_glow", "ToggleSprite", "", 0.0),
            conn("OnUser1", "LampA_glow", "Color", "10 20 30", 1.0),
            conn("OnUser2", "LampA", "TurnOff", "", 0.0),
            conn("OnUser2", "LampA_glow", "Alpha", "0", 0.0),
            conn("OnUser3", "LampA", "TurnOn", "", 0.25),
            conn("OnUser3", "LampA_glow", "Alpha", "200", 0.25),
            conn("OnUser4", "LampA", "SetPattern", "mmmaaa", 0.0),
            conn("OnKilled", "LampA", "Kill", "", 0.0),
            conn("OnTrigger", "other_target", "TurnOn", "", 0.0),
        ]
    );
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), initial_hash);
}

#[test]
fn convert_dynamic_lights_without_glow_drops_color_and_keeps_explicit_intensity() {
    let mut map = Map::new();
    map.entities.push(dyn_light(
        "e-dyn02",
        None,
        Some("SpotB"),
        "0 0 64",
        &[("_light", "10 20 30 450"), ("brightness", "2")],
    ));
    let mut btn = Entity::point("e-btn01", "func_button");
    btn.connections = vec![
        conn("OnPressed", "SpotB", "TurnOn", "", 0.0),
        conn("OnPressed", "SpotB", "Color", "255 0 0", 0.0),
        conn("OnPressed", "SpotB", "Brightness", "0", 0.0),
        conn("OnPressed", "SpotB", "style", "aabb", 0.0),
        conn("OnPressed", "SpotB", "distance", "128", 0.0),
    ];
    map.entities.push(btn);

    let preview_no_glow = preview_dynamic_light_conversion(&map, &["e-dyn02".into()], false);
    assert_eq!(preview_no_glow.affected_io_count, 4);
    let preview_with_glow = preview_dynamic_light_conversion(&map, &["e-dyn02".into()], true);
    assert_eq!(preview_with_glow.affected_io_count, 5);

    let (h1, out) = History::new(map)
        .apply(&[Command::ConvertDynamicLights {
            targets: vec!["e-dyn02".into()],
            with_glow_sprite: false,
        }])
        .unwrap();
    assert!(out.created_ids.is_empty());
    let light = find_ent(h1.map(), "e-dyn02");
    assert_eq!(light.classname, "light_spot");
    assert_eq!(prop(light, "_light"), Some("10 20 30 450"));
    assert_eq!(
        find_ent(h1.map(), "e-btn01").connections,
        vec![
            conn("OnPressed", "SpotB", "TurnOn", "", 0.0),
            conn("OnPressed", "SpotB", "TurnOff", "", 0.0),
            conn("OnPressed", "SpotB", "SetPattern", "aabb", 0.0),
        ]
    );
}

#[test]
fn convert_dynamic_lights_avoids_glow_targetname_collisions_and_handles_unnamed() {
    let mut map = Map::new();
    map.entities.extend([
        Entity::point("e-spr00", "env_sprite")
            .with_name("dup_glow")
            .with_property("targetname", "dup_glow"),
        dyn_light(
            "e-dyn10",
            None,
            Some("dup"),
            "0 0 0",
            &[("brightness", "0")],
        ),
        dyn_light(
            "e-dyn11",
            None,
            Some("dup"),
            "64 0 0",
            &[("_light", "100 100 200 0"), ("brightness", "350")],
        ),
        dyn_light("e-dyn12", None, None, "128 0 0", &[]),
    ]);

    let (h1, out) = History::new(map)
        .apply(&[Command::ConvertDynamicLights {
            targets: Vec::new(),
            with_glow_sprite: true,
        }])
        .unwrap();
    assert_eq!(out.created_ids.len(), 3);
    let mut glow_names: Vec<Option<&str>> = out
        .created_ids
        .iter()
        .map(|id| find_ent(h1.map(), id).name.as_deref())
        .collect();
    glow_names.sort();
    assert_eq!(
        glow_names,
        vec![None, Some("dup_glow_2"), Some("dup_glow_3")]
    );
    assert_eq!(
        prop(find_ent(h1.map(), "e-dyn10"), "_light"),
        Some("255 255 255 200")
    );
    assert_eq!(
        prop(find_ent(h1.map(), "e-dyn11"), "_light"),
        Some("100 100 200 350")
    );
}

#[test]
fn convert_dynamic_lights_validates_empty_and_non_dynamic_targets() {
    let mut map = Map::new();
    map.entities.push(Entity::point("e-stat1", "light"));
    let h = History::new(map);
    for targets in [Vec::new(), vec!["e-stat1".into()]] {
        assert!(matches!(
            h.apply(&[Command::ConvertDynamicLights {
                targets,
                with_glow_sprite: true,
            }]),
            Err(CommandError::InvalidArgument { .. })
        ));
    }
    let preview = preview_dynamic_light_conversion(h.map(), &["e-stat1".into()], true);
    assert!(preview.light_ids.is_empty());
    assert_eq!(preview.affected_io_count, 0);
    assert!(preview.affected_io_entity_ids.is_empty());
}

#[test]
fn convert_dynamic_lights_partial_shared_targetname_preserves_unconverted_sibling_io() {
    let mut map = Map::new();
    map.entities.extend([
        dyn_light("e-dyn20", None, Some("SharedLamp"), "0 0 64", &[]),
        dyn_light("e-dyn21", None, Some("sharedlamp"), "64 0 64", &[]),
    ]);
    let mut sw = Entity::point("e-sw01", "func_button");
    sw.connections = vec![
        conn("OnPressed", "SharedLamp", "TurnOn", "", 0.0),
        conn("OnPressed", "SharedLamp", "Color", "0 255 0", 0.0),
        conn("OnPressed", "SharedLamp", "Brightness", "0", 0.0),
        conn("OnPressed", "SharedLamp", "style", "mmmaaa", 0.0),
        conn("OnPressed", "SharedLamp", "distance", "256", 0.0),
    ];
    map.entities.push(sw);

    let p_glow = preview_dynamic_light_conversion(&map, &["e-dyn20".into()], true);
    assert_eq!(p_glow.affected_io_count, 3);
    let p_no_glow = preview_dynamic_light_conversion(&map, &["e-dyn20".into()], false);
    assert_eq!(p_no_glow.affected_io_count, 0);

    let (h1, out) = History::new(map.clone())
        .apply(&[Command::ConvertDynamicLights {
            targets: vec!["e-dyn20".into()],
            with_glow_sprite: true,
        }])
        .unwrap();
    assert_eq!(out.created_ids.len(), 1);
    assert_eq!(
        find_ent(h1.map(), "e-sw01").connections,
        vec![
            conn("OnPressed", "SharedLamp", "TurnOn", "", 0.0),
            conn("OnPressed", "SharedLamp_glow", "ShowSprite", "", 0.0),
            conn("OnPressed", "SharedLamp", "Color", "0 255 0", 0.0),
            conn("OnPressed", "SharedLamp_glow", "Color", "0 255 0", 0.0),
            conn("OnPressed", "SharedLamp", "Brightness", "0", 0.0),
            conn("OnPressed", "SharedLamp_glow", "Alpha", "0", 0.0),
            conn("OnPressed", "SharedLamp", "style", "mmmaaa", 0.0),
            conn("OnPressed", "SharedLamp", "distance", "256", 0.0),
        ]
    );
    assert_eq!(find_ent(h1.map(), "e-dyn21").classname, "light_dynamic");

    let (h2, out2) = History::new(map)
        .apply(&[Command::ConvertDynamicLights {
            targets: vec!["e-dyn20".into()],
            with_glow_sprite: false,
        }])
        .unwrap();
    assert!(out2.created_ids.is_empty());
    assert_eq!(out2.modified_ids, vec!["e-dyn20"]);
    assert_eq!(find_ent(h2.map(), "e-sw01").connections.len(), 5);
}

#[test]
fn entity_ops_commands_roundtrip_serde_with_defaults() {
    let batch: Command = serde_json::from_str(
        r#"{"cmd":"batch_set","targets":["world","e-1"],"properties":{"a":"1"}}"#,
    )
    .unwrap();
    assert!(matches!(batch, Command::BatchSet { remove, .. } if remove.is_empty()));

    let convert: Command = serde_json::from_str(r#"{"cmd":"convert_dynamic_lights"}"#).unwrap();
    assert!(matches!(
        convert,
        Command::ConvertDynamicLights {
            ref targets,
            with_glow_sprite: true
        } if targets.is_empty()
    ));
    let encoded = serde_json::to_string(&convert).unwrap();
    assert!(encoded.contains("\"cmd\":\"convert_dynamic_lights\""));
    assert_eq!(serde_json::from_str::<Command>(&encoded).unwrap(), convert);
}

#[test]
fn set_knows_the_world_by_both_of_its_names() {
    for target in ["world", "worldspawn"] {
        let set = Command::Set {
            target: target.into(),
            properties: BTreeMap::from([("skyname".into(), "night".into())]),
            remove: Vec::new(),
        };
        let (history, _) = History::new(Map::new()).apply(&[set]).unwrap();
        let sky = history.map().world_properties.get("skyname");
        assert_eq!(sky.map(String::as_str), Some("night"));
    }
}
