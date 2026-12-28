//! Automatic companion presets ("Auto-Zubehör") for placing or outfitting `.mdl` props:
//! street lampposts (`light_spot` + `env_sprite`), floodlights, ceiling/wall fixtures, resource
//! nodes (`emp_resource_point`), generators/consoles/vents (`ambient_generic`), and fireplaces.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_session::{Command, PositionSpec};
use omni_view::source_angle_matrix;

use crate::gui::i18n::Lang;
pub(crate) use crate::gui::prop_companion_builders::make_capture_point_zone;
use crate::gui::prop_companion_builders::{
    make_ambient_loop, make_fire_bundle, make_glow_sprite, make_point_light, make_spot_light,
};

/// Quick-preset mode for automatic companion entities placed alongside `.mdl` props.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PropCompanionPreset {
    /// Detects the prop category from its `.mdl` path and adds nothing for ordinary props.
    #[default]
    Auto,
    /// Warm tungsten spotlight + subtle glow sprite.
    WarmLight,
    /// Cool white-blue spotlight + glow sprite.
    ColdLight,
    /// Amber/red warning beacon light + glow sprite.
    BeaconLight,
    /// Crackling fire (`env_fire` + flickering warm `light` + looping fire audio).
    FireGlow,
    /// Subtle looping machine/terminal hum (`ambient_generic`).
    MachineHum,
}

impl PropCompanionPreset {
    pub const ALL: &[Self] = &[
        Self::Auto,
        Self::WarmLight,
        Self::ColdLight,
        Self::BeaconLight,
        Self::FireGlow,
        Self::MachineHum,
    ];

    pub const fn short_label(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::Auto, _) => "Auto",
            (Self::WarmLight, _) => "Warm",
            (Self::ColdLight, Lang::De) => "Kalt",
            (Self::ColdLight, Lang::En) => "Cool",
            (Self::BeaconLight, Lang::De) => "Warn",
            (Self::BeaconLight, Lang::En) => "Beacon",
            (Self::FireGlow, Lang::De) => "Feuer",
            (Self::FireGlow, Lang::En) => "Fire",
            (Self::MachineHum, Lang::De) => "Ton",
            (Self::MachineHum, Lang::En) => "Hum",
        }
    }
}

/// Detected semantic archetype of a `.mdl` prop for `PropCompanionPreset::Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DetectedPropKind {
    StreetLamp,
    FloodLight,
    CeilingFixtureCool,
    FixtureWarm,
    SignalBeacon,
    ResourceNode,
    Flagpole,
    Generator,
    Console,
    VentFan,
    Fireplace,
}

/// Detects whether `model_path` has a meaningful automatic companion recipe.
/// Ordinary props (trees, rocks, crates, barriers, walls) return `None`.
pub(crate) fn detect_prop_kind(model_path: &str) -> Option<DetectedPropKind> {
    let low = model_path.trim().replace('\\', "/").to_ascii_lowercase();
    const EXCLUDE: &[&str] = &[
        "tree",
        "foliage",
        "tank",
        "vol_light",
        "vollight",
        "gibs",
        "wreck",
        "stairs",
        "clamp",
    ];
    if low.is_empty() || EXCLUDE.iter().any(|k| low.contains(k)) {
        return None;
    }
    let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));
    if low.contains("resnode") {
        Some(DetectedPropKind::ResourceNode)
    } else if low.contains("flagpole") {
        Some(DetectedPropKind::Flagpole)
    } else if has(&["lamppost", "urban_light", "lighttower", "column_light"]) {
        Some(DetectedPropKind::StreetLamp)
    } else if has(&["floodlight", "spotlight", "lighthouse_fresnel"]) {
        Some(DetectedPropKind::FloodLight)
    } else if has(&["light_signal", "traffic_light", "beacon", "siren"]) {
        Some(DetectedPropKind::SignalBeacon)
    } else if has(&[
        "florescent",
        "flourescent",
        "ceilingmounted",
        "industrialbell",
        "industrialcluster",
        "combine_light",
        "breenlight",
        "prison_cagedlight",
        "prison_lamp",
    ]) {
        Some(DetectedPropKind::CeilingFixtureCool)
    } else if has(&[
        "cagelight",
        "domelight",
        "decklight",
        "porchlight",
        "smalllight",
        "walllight",
        "wallmounted",
        "lightsconce",
        "lightbulb",
        "desklamp",
        "furniture_lamp",
        "lamp_bell",
        "lampfixture",
        "lamp001",
        "lampshade",
        "lamp_standard",
        "magnifyinglamp",
        "oil_lamp",
        "chandelier",
        "tracklight",
        "bridge_railing_lamps",
    ]) {
        Some(DetectedPropKind::FixtureWarm)
    } else if has(&["fireplace", "campfire", "brazier"]) {
        Some(DetectedPropKind::Fireplace)
    } else if low.contains("generator") {
        Some(DetectedPropKind::Generator)
    } else if has(&["consolebox", "imp_console", "computer", "radarthing"]) {
        Some(DetectedPropKind::Console)
    } else if has(&["wallfan", "props_vents/"]) {
        Some(DetectedPropKind::VentFan)
    } else {
        None
    }
}

/// Short localized summary of what `preset` will spawn alongside `model_path`.
pub(crate) fn preview_companion_summary(
    model_path: &str,
    preset: PropCompanionPreset,
    enabled: bool,
    lang: Lang,
) -> &'static str {
    let de = lang == Lang::De;
    if !enabled {
        return if de {
            "Nur Prop (Zubehör aus)"
        } else {
            "Prop only (companions off)"
        };
    }
    match preset {
        PropCompanionPreset::Auto => match (detect_prop_kind(model_path), de) {
            (Some(DetectedPropKind::StreetLamp), true) => "Auto: warmes Spotlicht + Schein",
            (Some(DetectedPropKind::StreetLamp), false) => "Auto: warm spotlight + glow",
            (Some(DetectedPropKind::FloodLight), true) => "Auto: kaltes Flutlicht + Schein",
            (Some(DetectedPropKind::FloodLight), false) => "Auto: cool floodlight + glow",
            (Some(DetectedPropKind::CeilingFixtureCool), true) => {
                "Auto: kaltes Deckenlicht + Schein"
            }
            (Some(DetectedPropKind::CeilingFixtureCool), false) => {
                "Auto: cool fixture light + glow"
            }
            (Some(DetectedPropKind::FixtureWarm), true) => "Auto: warmes Licht + Schein",
            (Some(DetectedPropKind::FixtureWarm), false) => "Auto: warm light + glow",
            (Some(DetectedPropKind::SignalBeacon), true) => "Auto: Warnlicht + Schein",
            (Some(DetectedPropKind::SignalBeacon), false) => "Auto: beacon light + glow",
            (Some(DetectedPropKind::ResourceNode), true) => "Auto: Ressourcenpunkt (Logik)",
            (Some(DetectedPropKind::ResourceNode), false) => "Auto: emp_resource_point",
            (Some(DetectedPropKind::Flagpole), true) => "Auto: Einnahme-Flagge + Zone",
            (Some(DetectedPropKind::Flagpole), false) => "Auto: capture flag + zone",
            (Some(DetectedPropKind::Generator), true) => "Auto: Generator-Brummen",
            (Some(DetectedPropKind::Generator), false) => "Auto: generator hum",
            (Some(DetectedPropKind::Console), true) => "Auto: Terminal-Ton + Statuslicht",
            (Some(DetectedPropKind::Console), false) => "Auto: terminal hum + status glow",
            (Some(DetectedPropKind::VentFan), true) => "Auto: Lüfter-Geräusch",
            (Some(DetectedPropKind::VentFan), false) => "Auto: vent fan hum",
            (Some(DetectedPropKind::Fireplace), true) => "Auto: Feuer + Flackerlicht + Ton",
            (Some(DetectedPropKind::Fireplace), false) => "Auto: fire + flicker light + audio",
            (None, true) => "Auto: kein Zubehör für dieses Prop",
            (None, false) => "Auto: no companion for this prop",
        },
        PropCompanionPreset::WarmLight if de => "Warmes Spotlicht + Schein",
        PropCompanionPreset::WarmLight => "Warm spotlight + glow",
        PropCompanionPreset::ColdLight if de => "Kaltes Spotlicht + Schein",
        PropCompanionPreset::ColdLight => "Cool spotlight + glow",
        PropCompanionPreset::BeaconLight if de => "Warnlicht + roter Schein",
        PropCompanionPreset::BeaconLight => "Warning light + red glow",
        PropCompanionPreset::FireGlow if de => "Feuer + Flackerlicht + Ton",
        PropCompanionPreset::FireGlow => "Fire + flicker light + audio",
        PropCompanionPreset::MachineHum if de => "Maschinen-Ton (Endlosschleife)",
        PropCompanionPreset::MachineHum => "Machine hum loop",
    }
}

/// Builds companion `Command::Object` entries to create alongside a prop at `(origin, angles)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_prop_companion_commands(
    model_path: &str,
    origin: DVec3,
    angles_deg: [f64; 3],
    surf_normal: DVec3,
    local_bounds: Option<([f32; 3], [f32; 3])>,
    preset: PropCompanionPreset,
    next_cap_point_number: u32,
) -> Vec<Command> {
    let (bmin, bmax) = local_bounds
        .map(|(a, b)| {
            (
                DVec3::from_array(a.map(f64::from)),
                DVec3::from_array(b.map(f64::from)),
            )
        })
        .unwrap_or((DVec3::new(-16.0, -16.0, 0.0), DVec3::new(16.0, 16.0, 64.0)));
    let rot = source_angle_matrix(angles_deg[0], angles_deg[1], angles_deg[2]);
    let yaw = angles_deg[1].rem_euclid(360.0);
    let to_world = |local: DVec3| origin + rot * local;

    let head = lamp_head_local_anchor(bmin, bmax);
    let center = (bmin + bmax) * 0.5;
    let push_n = if surf_normal.length_squared() > 0.25 && surf_normal.z.abs() < 0.7 {
        surf_normal.normalize() * 10.0
    } else if surf_normal.z < -0.7 {
        DVec3::new(0.0, 0.0, -10.0)
    } else {
        DVec3::ZERO
    };

    let mut cmds = Vec::new();
    match preset {
        PropCompanionPreset::Auto => match detect_prop_kind(model_path) {
            Some(DetectedPropKind::StreetLamp) => {
                let light_pos = to_world(head - DVec3::new(0.0, 0.0, 4.0));
                let glow_pos = to_world(head);
                cmds.push(make_spot_light(
                    light_pos,
                    -84.0,
                    yaw,
                    "255 196 118 520",
                    48,
                    74,
                    420,
                    1350,
                ));
                cmds.push(make_glow_sprite(glow_pos, "255 214 150", 0.6, 175, 8));
            }
            Some(DetectedPropKind::FloodLight) => {
                let top = DVec3::new(center.x, center.y, (bmax.z - 8.0).max(center.z));
                let fwd = rot * DVec3::X;
                cmds.push(make_spot_light(
                    to_world(top) + fwd * 14.0,
                    -35.0,
                    yaw,
                    "215 235 255 720",
                    56,
                    82,
                    560,
                    1800,
                ));
                cmds.push(make_glow_sprite(
                    to_world(top) + fwd * 8.0,
                    "220 238 255",
                    0.8,
                    190,
                    10,
                ));
            }
            Some(DetectedPropKind::CeilingFixtureCool) => {
                let base = DVec3::new(center.x, center.y, bmin.z.min(center.z) - 6.0);
                let pos = to_world(base) + push_n;
                cmds.push(make_spot_light(
                    pos - DVec3::new(0.0, 0.0, 4.0),
                    -90.0,
                    yaw,
                    "212 232 255 380",
                    55,
                    80,
                    280,
                    900,
                ));
                cmds.push(make_glow_sprite(pos, "220 238 255", 0.35, 165, 6));
            }
            Some(DetectedPropKind::FixtureWarm) => {
                let pos = to_world(center) + push_n + DVec3::new(0.0, 0.0, 4.0);
                cmds.push(make_point_light(pos, "255 204 136 320", 220, 720, None));
                cmds.push(make_glow_sprite(pos, "255 214 156", 0.35, 165, 6));
            }
            Some(DetectedPropKind::SignalBeacon) => {
                let pos = to_world(DVec3::new(center.x, center.y, bmax.z - 6.0)) + push_n;
                cmds.push(make_point_light(pos, "255 88 52 260", 160, 520, None));
                cmds.push(make_glow_sprite(pos, "255 96 64", 0.45, 195, 8));
            }
            Some(DetectedPropKind::ResourceNode) => {
                cmds.push(Command::Object {
                    name: None,
                    classname: "emp_resource_point".to_owned(),
                    origin: Some(PositionSpec::Absolute(
                        (origin + DVec3::new(0.0, 0.0, 10.0)).to_array(),
                    )),
                    properties: BTreeMap::from([
                        ("Enabled".to_owned(), "1".to_owned()),
                        ("ResourcesSecond".to_owned(), "2".to_owned()),
                    ]),
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                });
            }
            Some(DetectedPropKind::Flagpole) => {
                cmds.push(make_capture_point_zone(
                    origin,
                    next_cap_point_number.max(1),
                ));
            }
            Some(DetectedPropKind::Generator) => {
                cmds.push(make_ambient_loop(
                    to_world(center),
                    "ambient/levels/canals/generator_ambience_loop1.wav",
                    6,
                    700,
                ));
            }
            Some(DetectedPropKind::Console) => {
                cmds.push(make_ambient_loop(
                    to_world(center),
                    "ambient/machines/combine_terminal_loop1.wav",
                    4,
                    450,
                ));
                cmds.push(make_glow_sprite(
                    to_world(DVec3::new(center.x, center.y, bmax.z - 8.0)) + push_n,
                    "120 215 255",
                    0.25,
                    155,
                    4,
                ));
            }
            Some(DetectedPropKind::VentFan) => {
                cmds.push(make_ambient_loop(
                    to_world(center) + push_n,
                    "ambient/machines/city_ventpump_loop1.wav",
                    4,
                    450,
                ));
            }
            Some(DetectedPropKind::Fireplace) => {
                cmds.extend(make_fire_bundle(to_world(DVec3::new(
                    center.x,
                    center.y,
                    bmin.z + 12.0,
                ))));
            }
            None => {}
        },
        PropCompanionPreset::WarmLight => {
            cmds.push(make_spot_light(
                to_world(head - DVec3::new(0.0, 0.0, 4.0)) + push_n,
                -84.0,
                yaw,
                "255 196 118 520",
                48,
                74,
                420,
                1350,
            ));
            cmds.push(make_glow_sprite(
                to_world(head) + push_n,
                "255 214 150",
                0.55,
                175,
                8,
            ));
        }
        PropCompanionPreset::ColdLight => {
            cmds.push(make_spot_light(
                to_world(head - DVec3::new(0.0, 0.0, 4.0)) + push_n,
                -84.0,
                yaw,
                "212 232 255 520",
                50,
                78,
                440,
                1400,
            ));
            cmds.push(make_glow_sprite(
                to_world(head) + push_n,
                "220 238 255",
                0.55,
                175,
                8,
            ));
        }
        PropCompanionPreset::BeaconLight => {
            let pos = to_world(DVec3::new(center.x, center.y, bmax.z - 6.0)) + push_n;
            cmds.push(make_point_light(pos, "255 82 48 300", 180, 580, None));
            cmds.push(make_glow_sprite(pos, "255 96 64", 0.5, 200, 8));
        }
        PropCompanionPreset::FireGlow => {
            cmds.extend(make_fire_bundle(to_world(DVec3::new(
                center.x,
                center.y,
                (bmin.z + 16.0).min(bmax.z),
            ))));
        }
        PropCompanionPreset::MachineHum => {
            cmds.push(make_ambient_loop(
                to_world(center),
                "ambient/levels/canals/generator_ambience_loop1.wav",
                6,
                650,
            ));
        }
    }
    cmds
}

fn lamp_head_local_anchor(bmin: DVec3, bmax: DVec3) -> DVec3 {
    let center = (bmin + bmax) * 0.5;
    let arm_x = if bmax.x.abs() >= bmin.x.abs() {
        bmax.x
    } else {
        bmin.x
    };
    let arm_y = if bmax.y.abs() >= bmin.y.abs() {
        bmax.y
    } else {
        bmin.y
    };
    let top_z = if bmax.z - bmin.z > 96.0 {
        bmax.z - 22.0
    } else {
        (bmax.z - 6.0).max(center.z)
    };
    if arm_y.abs() > arm_x.abs() + 12.0 && arm_y.abs() > 28.0 {
        DVec3::new(0.0, arm_y * 0.87, top_z)
    } else if arm_x.abs() > arm_y.abs() + 12.0 && arm_x.abs() > 28.0 {
        DVec3::new(arm_x * 0.87, 0.0, top_z)
    } else {
        DVec3::new(center.x, center.y, top_z)
    }
}
