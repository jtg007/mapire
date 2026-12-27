//! Deterministic atomic executor for `Command::SetupCommanderSwitch`.
//!
//! Proven in Empires 2.39 with a real mouse: selecting the building and clicking Recycle fires
//! `OnRecycleStart`; `RecycleCancel` in the same moment keeps the building alive and at full health.
//! A building that spawns with `modelscale` cannot be selected at all, so the camera grows one second
//! after the map has started. `SetTeam` hands the building to another team at any time, and only the
//! commander of that team can select it. `rendermode 10` hides it without making it unclickable.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use omni_map::{Entity, Map};

use crate::command::Command;

use crate::command_types_motion::{
    CommanderSwitchAction, CommanderSwitchSpec, DEFAULT_COMMANDER_SWITCH_COOLDOWN_S,
    DEFAULT_COMMANDER_SWITCH_SIZE, DEFAULT_COMMANDER_SWITCH_SIZE_NF,
};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_label::{LABEL_LETTER_HU, MAX_LABEL_LETTERS, label_blocks, label_text};
use crate::exec_motion::{fire, number, push_all};
use crate::exec_secret_weapons::{
    finite_dvec3, fmt_clean_f64, make_point_entity, next_sub, require_non_empty,
};
use crate::targets::{ensure_name_unique, find_single_entity_index, push_unique_id};

const CMD: &str = "setup_commander_switch";
const EXPECTED: &str =
    r#"{"cmd":"setup_commander_switch","name":"gate_switch","origin":[0,0,0],"team":"be"}"#;
const CAMERA: &str = "eng_camera";
const WALL: &str = "wall";
const BUILDINGS: [(&str, &str); 4] = [
    ("camera", CAMERA),
    ("armory", "armory"),
    ("repairstation", "repairstation"),
    ("wall", WALL),
];
/// The wall starts at its origin and reaches this far along its own Y axis.
const WALL_LENGTH_HU: f64 = 256.0;
/// Above the eyes of soldiers and vehicle crews next to the switch.
const LABEL_LIFT_HU: f64 = 176.0;

/// Who may press a switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owner {
    Be,
    Nf,
    Neutral,
}

impl Owner {
    const ALL: [Self; 3] = [Self::Be, Self::Nf, Self::Neutral];

    fn key(self) -> &'static str {
        match self {
            Self::Be => "be",
            Self::Nf => "nf",
            Self::Neutral => "neutral",
        }
    }

    /// Team number of `SetTeam` and of `emp_teamtext_pointentity`.
    fn number(self) -> &'static str {
        match self {
            Self::Be => "3",
            Self::Nf => "2",
            Self::Neutral => "0",
        }
    }

    /// Output of `emp_cap_point` that hands the point to this owner.
    fn captured(self) -> &'static str {
        match self {
            Self::Be => "OnImpCap",
            Self::Nf => "OnNFCap",
            Self::Neutral => "OnNeutral",
        }
    }
}

/// What a press does to a part of this class, when the mapper only says "connect it".
#[must_use]
pub fn default_press_input(classname: &str) -> Option<&'static str> {
    Some(match classname {
        "func_door" | "func_door_rotating" | "prop_door_rotating" | "func_brush"
        | "func_wall_toggle" | "func_rotating" | "func_tracktrain" | "light" | "light_spot"
        | "light_dynamic" | "env_beam" | "env_laser" | "env_steam" | "env_smokestack"
        | "logic_timer" | "trigger_push" | "trigger_hurt" | "trigger_multiple"
        | "trigger_teleport" | "trigger_portal" => "Toggle",
        "logic_relay" => "Trigger",
        "func_button" => "Press",
        "func_breakable" => "Break",
        "ambient_generic" => "PlaySound",
        "env_sprite" => "ToggleSprite",
        "env_explosion" | "env_physexplosion" => "Explode",
        "env_shake" => "StartShake",
        "env_spark" => "SparkOnce",
        "env_message" => "ShowMessage",
        "env_entity_maker" | "point_template" => "ForceSpawn",
        "game_text" => "Display",
        "emp_teamtext_pointentity" => "DisplayMessage",
        "info_particle_system" => "Start",
        _ => return None,
    })
}

/// How the selected parts of a map get connected to a new commander switch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CommanderSwitchLinks {
    /// Gives parts without a targetname one, so the switch can reach them.
    pub naming: Vec<Command>,
    pub actions: Vec<CommanderSwitchAction>,
    /// Id of the first selected prop: it becomes the switch.
    pub prop: Option<String>,
    /// Id of the first selected `emp_cap_point`: its owner may press the switch.
    pub flag: Option<String>,
    /// Selected entities a press cannot do anything useful with.
    pub skipped: usize,
}

/// Connects every selected entity (or the entity a selected brush belongs to) to a switch `base`.
#[must_use]
pub fn plan_commander_switch_links(
    map: &Map,
    selected: &[String],
    base: &str,
) -> CommanderSwitchLinks {
    let mut links = CommanderSwitchLinks::default();
    let chosen = |id: &String| selected.contains(id);
    let parts = map
        .entities
        .iter()
        .filter(|e| chosen(&e.id) || e.blocks.iter().any(|b| chosen(&b.id)));
    for part in parts {
        let class = part.classname.to_ascii_lowercase();
        if class == "emp_cap_point" && links.flag.is_none() {
            links.flag = Some(part.id.clone());
            continue;
        }
        if class.starts_with("prop_") && !class.contains("door") && links.prop.is_none() {
            links.prop = Some(part.id.clone());
            continue;
        }
        let Some(input) = default_press_input(&part.classname) else {
            links.skipped += 1;
            continue;
        };
        let own = part.properties.iter();
        let mut own = own.filter(|(k, _)| k.eq_ignore_ascii_case("targetname"));
        let name = own.next().map(|(_, v)| v.trim()).filter(|v| !v.is_empty());
        let name = name.or_else(|| part.name.as_deref().map(str::trim));
        let target = match name.filter(|v| !v.is_empty()) {
            Some(name) => name.to_owned(),
            None => {
                let fresh = format!("{base}_part{}", links.naming.len() + 1);
                links.naming.push(Command::Set {
                    target: part.id.clone(),
                    properties: BTreeMap::from([("targetname".to_owned(), fresh.clone())]),
                    remove: Vec::new(),
                });
                fresh
            }
        };
        let action = CommanderSwitchAction {
            target,
            input: input.to_owned(),
            parameter: String::new(),
            delay: 0.0,
        };
        if !links.actions.contains(&action) {
            links.actions.push(action);
        }
    }
    links
}

pub(crate) fn exec_setup_commander_switch(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &CommanderSwitchSpec,
) -> Result<(), CommandError> {
    let base = require_non_empty(&spec.name, "name", CMD, EXPECTED)?;
    let fail = |message: String| invalid(CMD, message, EXPECTED);
    let given = |text: &Option<String>| {
        let text = text.as_deref().map(str::trim);
        text.filter(|v| !v.is_empty()).map(str::to_owned)
    };
    let (model, prop, flag) = (given(&spec.model), given(&spec.prop), given(&spec.flag));
    if model.is_some() && prop.is_some() {
        return Err(fail("use either model or prop, not both".to_owned()));
    }
    let own_look = model.is_some() || prop.is_some();
    let prop = match &prop {
        Some(name) => Some(find_single_entity_index(ctx.map, name)?),
        None => None,
    };
    let prop = prop.map(|index| &ctx.map.entities[index]);
    let origin = match (spec.origin, prop.and_then(Entity::origin)) {
        (Some(origin), _) => finite_dvec3(origin, "origin", CMD, EXPECTED)?,
        (None, Some(origin)) => origin,
        (None, None) => return Err(fail("origin is missing".to_owned())),
    };
    let yaw = spec.yaw.or_else(|| prop.map(entity_yaw)).unwrap_or(0.0);
    let yaw = number(CMD, EXPECTED, "yaw", yaw, -360.0, 360.0)?;

    let flags = match &flag {
        Some(flag) => find_flags(ctx.map, flag),
        None => Vec::new(),
    };
    if let (Some(flag), true) = (&flag, flags.is_empty()) {
        return Err(fail(format!(
            "flag `{flag}` is neither the name nor the pointNumber of an emp_cap_point"
        )));
    }
    let team = spec.team.trim().to_ascii_lowercase();
    let owner = match flags.first() {
        Some(&index) if team.is_empty() => flag_owner(&ctx.map.entities[index]),
        _ => Owner::ALL
            .into_iter()
            .find(|owner| owner.key() == team)
            .ok_or_else(|| {
                fail(
                    "team must be \"be\" (Brenodi Empire), \"nf\" (Northern Faction) or \"neutral\""
                        .to_owned(),
                )
            })?,
    };
    let side = if owner == Owner::Nf { "nf" } else { "imp" };

    let kind = spec.building.as_deref().map_or("camera", str::trim);
    let Some((_, building)) = BUILDINGS.into_iter().find(|b| b.0 == kind) else {
        return Err(fail(
            "building must be \"camera\", \"armory\", \"repairstation\" or \"wall\"".to_owned(),
        ));
    };
    let can_grow = building == CAMERA && !own_look;
    if !can_grow && spec.size.is_some() {
        return Err(fail(
            "size only works with the visible camera; choose a bigger building or model instead"
                .to_owned(),
        ));
    }
    let usual = if side == "nf" {
        DEFAULT_COMMANDER_SWITCH_SIZE_NF
    } else {
        DEFAULT_COMMANDER_SWITCH_SIZE
    };
    let size = spec.size.unwrap_or(usual);
    let size = number(CMD, EXPECTED, "size", size, 1.0, 6.0)?;
    let grows = can_grow && size > 1.0;
    let pause = spec.cooldown.unwrap_or(DEFAULT_COMMANDER_SWITCH_COOLDOWN_S);
    let pause = number(CMD, EXPECTED, "cooldown", pause, 0.0, 3600.0)?;
    let message = given(&spec.message);
    let protected = !spec.destructible.unwrap_or(false);
    let label = match &spec.label {
        Some(text) => {
            let text = label_text(text).map_err(|letter| {
                fail(format!(
                    "label cannot show `{letter}`; use English letters, digits and .,:!?-+/&'#"
                ))
            })?;
            if text.chars().count() > MAX_LABEL_LETTERS {
                return Err(fail(format!(
                    "label may have at most {MAX_LABEL_LETTERS} letters"
                )));
            }
            text
        }
        None => label_text(base)
            .unwrap_or_default()
            .chars()
            .take(MAX_LABEL_LETTERS)
            .collect(),
    };
    let label_yaw = spec
        .label_yaw
        .unwrap_or_else(|| view_up_yaw(ctx.map, owner));
    let label_yaw = number(CMD, EXPECTED, "label_yaw", label_yaw, -360.0, 360.0)?;

    let part = |suffix: &str| format!("{base}_{suffix}");
    let (pressed, text, shield) = (part("pressed"), part("text"), part("shield"));
    let (start, look, plate) = (part("start"), part("look"), part("label"));
    let note = part("note");
    let own = |owner: Owner| format!("{base}_own_{}", owner.key());
    let starts = grows || owner == Owner::Neutral;
    let mut names = vec![base.to_owned(), pressed.clone()];
    names.extend(Owner::ALL.map(own));
    for (used, name) in [
        (message.is_some(), &text),
        (message.is_some(), &note),
        (protected, &shield),
        (starts, &start),
        (model.is_some(), &look),
        (!label.is_empty(), &plate),
    ] {
        if used {
            names.push(name.clone());
        }
    }
    for name in &names {
        ensure_name_unique(ctx.map, name, None)?;
    }

    let map_hash = ctx.map_hash();
    let mut sub = 0u32;
    let mut id = |kind: char| ctx.next_id_with_hash(kind, &map_hash, cmd_bytes, next_sub(&mut sub));
    let above = |z: f64| origin + DVec3::new(0.0, 0.0, z);
    let mut made: Vec<Entity> = Vec::new();

    let class = format!("emp_building_{side}_{building}");
    let turned = DQuat::from_axis_angle(DVec3::Z, yaw.to_radians());
    let spot = if building == WALL {
        origin - turned * DVec3::Y * (WALL_LENGTH_HU * 0.5)
    } else {
        origin
    };
    let mut switch = make_point_entity(id('e'), &class, base, spot);
    for (key, value) in [
        ("angles", format!("0 {} 0", fmt_clean_f64(yaw))),
        ("startBuilt", "1".to_owned()),
        ("recycleGivesRefund", "0".to_owned()),
    ] {
        switch.properties.insert(key.to_owned(), value);
    }
    if own_look {
        for (key, value) in [("rendermode", "10"), ("disableshadows", "1")] {
            switch.properties.insert(key.to_owned(), value.to_owned());
        }
    }
    switch.connections = vec![
        // Recycling takes seconds, so a short delay is safe and no input answers in the same tick.
        fire("OnRecycleStart", "!self", "RecycleCancel", "", 0.05),
        fire("OnRecycleStart", &pressed, "Trigger", "", 0.0),
    ];
    if let Some(model) = &model {
        let mut stand_in = make_point_entity(id('e'), "prop_dynamic", &look, origin);
        for (key, value) in [
            ("model", model.replace('\\', "/")),
            ("angles", format!("0 {} 0", fmt_clean_f64(yaw))),
            ("solid", "6".to_owned()),
        ] {
            stand_in.properties.insert(key.to_owned(), value);
        }
        made.push(stand_in);
    }
    if protected {
        let mut filter = make_point_entity(id('e'), "filter_activator_name", &shield, above(96.0));
        for (key, value) in [("filtername", "nobody_at_all"), ("Negated", "0")] {
            filter.properties.insert(key.to_owned(), value.to_owned());
        }
        switch
            .properties
            .insert("damagefilter".to_owned(), shield.clone());
        made.push(filter);
    }

    let mut relay = make_point_entity(id('e'), "logic_relay", &pressed, above(128.0));
    relay.properties.insert("spawnflags".into(), "2".into());
    if pause > 0.0 {
        relay.connections = vec![
            fire("OnTrigger", "!self", "Disable", "", 0.0),
            fire("OnTrigger", "!self", "Enable", "", pause),
        ];
    }
    for action in &spec.actions {
        let target = require_non_empty(&action.target, "actions.target", CMD, EXPECTED)?;
        let input = require_non_empty(&action.input, "actions.input", CMD, EXPECTED)?;
        let delay = number(CMD, EXPECTED, "actions.delay", action.delay, 0.0, 3600.0)?;
        relay
            .connections
            .push(fire("OnTrigger", target, input, &action.parameter, delay));
    }
    if let Some(words) = &message {
        relay
            .connections
            .push(fire("OnTrigger", &text, "DisplayMessage", "", 0.0));
        relay
            .connections
            .push(fire("OnTrigger", &note, "Display", "", 0.0));
        let mut chat = make_point_entity(id('e'), "emp_teamtext_pointentity", &text, above(160.0));
        chat.properties.insert("text".into(), words.clone());
        chat.properties.insert("team".into(), owner.number().into());
        // The commander does not see the team text from above. This one goes to whoever pressed.
        let mut screen = make_point_entity(id('e'), "game_text", &note, above(176.0));
        for (key, value) in [
            ("message", words.as_str()),
            ("spawnflags", "0"),
            ("x", "-1"),
            ("y", "0.62"),
            ("effect", "0"),
            ("color", "255 210 90"),
            ("fadein", "0.1"),
            ("fadeout", "0.4"),
            ("holdtime", "2.5"),
            ("channel", "3"),
        ] {
            screen.properties.insert(key.to_owned(), value.to_owned());
        }
        made.extend([chat, screen]);
    }
    for (step, next) in Owner::ALL.into_iter().enumerate() {
        let spot = above(224.0 + 32.0 * step as f64);
        let mut hand_over = make_point_entity(id('e'), "logic_relay", &own(next), spot);
        let relay_flags = "2".to_owned();
        hand_over
            .properties
            .insert("spawnflags".into(), relay_flags);
        hand_over.connections = vec![fire("OnTrigger", base, "SetTeam", next.number(), 0.0)];
        if message.is_some() {
            let reader = format!("team {}", next.number());
            let wire = fire("OnTrigger", &text, "AddOutput", &reader, 0.0);
            hand_over.connections.push(wire);
        }
        made.push(hand_over);
    }
    if starts {
        let mut auto = make_point_entity(id('e'), "logic_auto", &start, above(192.0));
        auto.properties.insert("spawnflags".into(), "0".into());
        if grows {
            let scale = format!("modelscale {}", fmt_clean_f64(size));
            let wire = fire("OnMapSpawn", base, "AddOutput", &scale, 1.0);
            auto.connections.push(wire);
        }
        if owner == Owner::Neutral {
            let nobody = own(Owner::Neutral);
            let wire = fire("OnMapSpawn", &nobody, "Trigger", "", 1.0);
            auto.connections.push(wire);
        }
        made.push(auto);
    }
    if !label.is_empty() {
        // A long name needs a wider frame, otherwise the plates cut through each other.
        let half_length = (label.chars().count() + 2) as f64 * LABEL_LETTER_HU * 0.5;
        let away = if building == CAMERA { 95.0 } else { 200.0 };
        let away = f64::max(away, half_length + LABEL_LETTER_HU);
        let mut blocks = Vec::new();
        for up_yaw in [0.0, 90.0, 180.0, 270.0].map(|side| label_yaw + side) {
            let up = DQuat::from_axis_angle(DVec3::Z, up_yaw.to_radians()) * DVec3::X;
            let center = above(LABEL_LIFT_HU) + up * away;
            blocks.extend(label_blocks(&label, center, up_yaw, || id('b'))?);
        }
        let mut sign = Entity::brush(id('e'), "func_brush", blocks)
            .with_name(&plate)
            .with_property("targetname", &plate);
        for (key, value) in [("Solidity", "1"), ("disableshadows", "1")] {
            sign.properties.insert(key.to_owned(), value.to_owned());
        }
        made.push(sign);
    }
    made.extend([switch, relay]);
    push_all(ctx, made);

    for index in flags {
        let point = &mut ctx.map.entities[index];
        for next in Owner::ALL {
            let wire = fire(next.captured(), &own(next), "Trigger", "", 0.0);
            point.connections.push(wire);
        }
        let changed = point.id.clone();
        push_unique_id(&mut ctx.outcome.modified_ids, changed);
    }
    Ok(())
}

fn property<'a>(entity: &'a Entity, key: &str) -> Option<&'a str> {
    let mut hits = entity.properties.iter();
    let hit = hits.find(|(k, _)| k.eq_ignore_ascii_case(key));
    hit.map(|(_, v)| v.trim())
}

fn entity_yaw(entity: &Entity) -> f64 {
    let angles = property(entity, "angles").unwrap_or_default();
    let yaw = angles.split_whitespace().nth(1);
    yaw.and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

/// Every `emp_cap_point` called `flag`, or else every one with that point number.
fn find_flags(map: &Map, flag: &str) -> Vec<usize> {
    let points = || {
        let all = map.entities.iter().enumerate();
        all.filter(|(_, e)| e.classname.eq_ignore_ascii_case("emp_cap_point"))
    };
    let called = |e: &Entity| {
        e.id == flag || e.name.as_deref() == Some(flag) || property(e, "targetname") == Some(flag)
    };
    let hits: Vec<_> = points().filter(|(_, e)| called(e)).map(|p| p.0).collect();
    if !hits.is_empty() {
        return hits;
    }
    let number = flag.trim_start_matches('#').parse::<i64>().ok();
    let has = |e: &Entity| {
        property(e, "pointNumber")
            .unwrap_or("0")
            .parse::<i64>()
            .ok()
    };
    points()
        .filter(|(_, e)| number.is_some() && has(e) == number)
        .map(|p| p.0)
        .collect()
}

fn flag_owner(point: &Entity) -> Owner {
    match property(point, "teamOwner") {
        Some("1") => Owner::Nf,
        Some("2") => Owner::Be,
        _ => Owner::Neutral,
    }
}

/// Direction that is up on the commander's screen when he looks ahead while taking his seat. The view
/// from above keeps whatever direction he looks in at that moment, so the name stands on all four
/// sides. Both command vehicles look 90 degrees to the right of their `angles`.
fn view_up_yaw(map: &Map, owner: Owner) -> f64 {
    let class = match owner {
        Owner::Nf => "emp_nf_commander",
        Owner::Be | Owner::Neutral => "emp_imp_commander",
    };
    let mut all = map.entities.iter();
    let vehicle = all.find(|e| e.classname.eq_ignore_ascii_case(class));
    vehicle.map_or(90.0, |e| (entity_yaw(e) - 90.0).rem_euclid(360.0))
}
