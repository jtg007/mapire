//! Entity `Command` builders for automatic prop companions (`light_spot`, `light`, `env_sprite`,
//! `ambient_generic`, `env_fire`, and playable `emp_cap_point` capture volumes).

use std::collections::BTreeMap;

use glam::DVec3;
use omni_session::{Command, PositionSpec};

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_spot_light(
    origin: DVec3,
    pitch: f64,
    yaw: f64,
    color: &str,
    inner_cone: u32,
    outer_cone: u32,
    dist50: u32,
    dist0: u32,
) -> Command {
    Command::Object {
        name: None,
        classname: "light_spot".to_owned(),
        origin: Some(PositionSpec::Absolute(origin.to_array())),
        properties: BTreeMap::from([
            ("angles".to_owned(), format!("{pitch:.0} {yaw:.1} 0")),
            ("pitch".to_owned(), format!("{pitch:.0}")),
            ("_light".to_owned(), color.to_owned()),
            ("_lightHDR".to_owned(), "-1 -1 -1 1".to_owned()),
            ("_lightscaleHDR".to_owned(), "1".to_owned()),
            ("_inner_cone".to_owned(), inner_cone.to_string()),
            ("_cone".to_owned(), outer_cone.to_string()),
            ("_exponent".to_owned(), "1".to_owned()),
            ("_fifty_percent_distance".to_owned(), dist50.to_string()),
            ("_zero_percent_distance".to_owned(), dist0.to_string()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

pub(crate) fn make_point_light(
    origin: DVec3,
    color: &str,
    dist50: u32,
    dist0: u32,
    style: Option<&str>,
) -> Command {
    let mut properties = BTreeMap::from([
        ("_light".to_owned(), color.to_owned()),
        ("_lightHDR".to_owned(), "-1 -1 -1 1".to_owned()),
        ("_lightscaleHDR".to_owned(), "1".to_owned()),
        ("_fifty_percent_distance".to_owned(), dist50.to_string()),
        ("_zero_percent_distance".to_owned(), dist0.to_string()),
    ]);
    if let Some(st) = style {
        properties.insert("style".to_owned(), st.to_owned());
    }
    Command::Object {
        name: None,
        classname: "light".to_owned(),
        origin: Some(PositionSpec::Absolute(origin.to_array())),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

pub(crate) fn make_glow_sprite(
    origin: DVec3,
    rgb: &str,
    scale: f64,
    renderamt: u32,
    proxy_size: u32,
) -> Command {
    Command::Object {
        name: None,
        classname: "env_sprite".to_owned(),
        origin: Some(PositionSpec::Absolute(origin.to_array())),
        properties: BTreeMap::from([
            ("model".to_owned(), "sprites/glow01.vmt".to_owned()),
            ("rendermode".to_owned(), "9".to_owned()),
            ("renderamt".to_owned(), renderamt.to_string()),
            ("rendercolor".to_owned(), rgb.to_owned()),
            ("scale".to_owned(), format!("{scale:.2}")),
            ("GlowProxySize".to_owned(), proxy_size.to_string()),
            ("HDRColorScale".to_owned(), "0.85".to_owned()),
            ("spawnflags".to_owned(), "1".to_owned()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

pub(crate) fn make_ambient_loop(origin: DVec3, sound: &str, health: u32, radius: u32) -> Command {
    Command::Object {
        name: None,
        classname: "ambient_generic".to_owned(),
        origin: Some(PositionSpec::Absolute(origin.to_array())),
        properties: BTreeMap::from([
            ("message".to_owned(), sound.to_owned()),
            ("health".to_owned(), health.to_string()),
            ("radius".to_owned(), radius.to_string()),
            ("pitch".to_owned(), "100".to_owned()),
            ("pitchstart".to_owned(), "100".to_owned()),
            ("spawnflags".to_owned(), "0".to_owned()),
        ]),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

pub(crate) fn make_fire_bundle(origin: DVec3) -> Vec<Command> {
    vec![
        Command::Object {
            name: None,
            classname: "env_fire".to_owned(),
            origin: Some(PositionSpec::Absolute(origin.to_array())),
            properties: BTreeMap::from([
                ("firesize".to_owned(), "48".to_owned()),
                ("fireattack".to_owned(), "2".to_owned()),
                ("firetype".to_owned(), "0".to_owned()),
                ("damagescale".to_owned(), "1".to_owned()),
                ("spawnflags".to_owned(), "257".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        make_point_light(
            origin + DVec3::new(0.0, 0.0, 22.0),
            "255 152 68 280",
            180,
            600,
            Some("6"),
        ),
        make_ambient_loop(
            origin + DVec3::new(0.0, 0.0, 12.0),
            "ambient/fire/fire_small_loop1.wav",
            6,
            600,
        ),
    ]
}

/// Builds a playable 256×256×192 HU `emp_cap_point` zone centered on `origin` with safe Empires
/// defaults (`playersRequiredNF=1`, `playersRequiredImp=1`, both teams allowed to capture).
pub(crate) fn make_capture_point_zone(origin: DVec3, point_number: u32) -> Command {
    let min = [origin.x - 128.0, origin.y - 128.0, origin.z];
    Command::Object {
        name: Some(format!("cap_point_{point_number}")),
        classname: "emp_cap_point".to_owned(),
        origin: Some(PositionSpec::Absolute([
            origin.x,
            origin.y,
            origin.z + 96.0,
        ])),
        properties: BTreeMap::from([
            ("targetname".to_owned(), format!("cap_point_{point_number}")),
            ("pointNumber".to_owned(), point_number.to_string()),
            ("locationName".to_owned(), format!("Flag {point_number}")),
            ("teamOwner".to_owned(), "0".to_owned()),
            ("timeToCap".to_owned(), "10".to_owned()),
            ("timeToNeutral".to_owned(), "10".to_owned()),
            ("playersRequiredNF".to_owned(), "1".to_owned()),
            ("playersRequiredImp".to_owned(), "1".to_owned()),
            ("canNFCap".to_owned(), "1".to_owned()),
            ("canImpCap".to_owned(), "1".to_owned()),
            ("linearMap".to_owned(), "0".to_owned()),
            ("resToGiveNF".to_owned(), "0".to_owned()),
            ("resToGiveImp".to_owned(), "0".to_owned()),
            ("reinfToTakeNF".to_owned(), "0".to_owned()),
            ("reinfToTakeImp".to_owned(), "0".to_owned()),
        ]),
        blocks: vec![omni_session::BlockSpec::Box {
            origin: PositionSpec::Absolute(min),
            size: [256.0, 256.0, 192.0],
            material: Some("TOOLS/TOOLSNODRAW".to_owned()),
        }],
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}
