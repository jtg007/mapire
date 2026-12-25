use std::collections::BTreeMap;

use omni_session::{BlockSpec, Command, IoConnection, Map, PositionSpec};

use crate::gui::i18n::Lang;

/// Smart 1-click Empires presets inserted via standard `omni-commands` (100% Undoable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartPreset {
    SealedHut,
    HeavyTankGate,
    ResourcePointPair,
}

impl SmartPreset {
    pub const ALL: &'static [Self] = &[
        Self::SealedHut,
        Self::HeavyTankGate,
        Self::ResourcePointPair,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::SealedHut, Lang::En) => "Sealed Hut (384x256 HU)",
            (Self::SealedHut, Lang::De) => "Dichte Hütte (384x256 HU)",
            (Self::HeavyTankGate, Lang::En) => "Heavy Tank Gate (384x256 HU)",
            (Self::HeavyTankGate, Lang::De) => "Panzer-Tor (384x256 HU)",
            (Self::ResourcePointPair, Lang::En) => "Resource Point + Prop Pair",
            (Self::ResourcePointPair, Lang::De) => "Ressourcenpunkt + Prop-Paar",
        }
    }

    pub fn search_keywords(self) -> &'static str {
        match self {
            Self::SealedHut => "preset hut huette hütte house door roof satteldach 384 256",
            Self::HeavyTankGate => "preset tank gate heavy 384 256 panzer tor",
            Self::ResourcePointPair => "preset resource point prop pair emp_resource ressourcen",
        }
    }

    /// Builds an atomic batch of standard `omni-commands` to place this preset into `map`.
    pub fn commands(self, map: &Map, material: &str) -> Vec<Command> {
        let mat = if material.trim().is_empty() {
            "DEV/DEV_MEASUREWALL01A".to_owned()
        } else {
            material.to_owned()
        };
        match self {
            Self::SealedHut => build_sealed_hut(map, &mat),
            Self::HeavyTankGate => build_heavy_tank_gate(map, &mat),
            Self::ResourcePointPair => build_resource_point_pair(map),
        }
    }
}

fn next_suffix(map: &Map, prefix: &str) -> usize {
    let mut n = 1usize;
    loop {
        let probe = format!("{prefix}_{n}");
        let used_block = map
            .blocks
            .iter()
            .any(|b| b.name.as_deref() == Some(probe.as_str()) || b.id == probe);
        let used_ent = map
            .entities
            .iter()
            .any(|e| e.name.as_deref() == Some(probe.as_str()) || e.id == probe);
        if !used_block && !used_ent {
            return n;
        }
        n += 1;
    }
}

/// Complete sealed 384x256x160 Hut (*Hütte*) with 16 HU walls, 64x112 opening `func_door`,
/// 64x48 window, clipped gabled roof (*Satteldach*), and warm interior `light`.
fn build_sealed_hut(map: &Map, wall_mat: &str) -> Vec<Command> {
    let idx = next_suffix(map, "hut_preset_floor");
    let bx = |name: &str, mn: [f64; 3], mx: [f64; 3], mat: &str| Command::Block {
        name: Some(format!("{name}_{idx}")),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(mn[0], mn[1], mn[2]),
            max: PositionSpec::absolute(mx[0], mx[1], mx[2]),
            material: Some(mat.to_owned()),
        },
    };
    let clip = |target: &str, pts: [[f64; 3]; 3], flip: bool, mat: &str| Command::ClipBlock {
        target: format!("{target}_{idx}"),
        plane_points: [
            [pts[0][0], pts[0][1], pts[0][2]],
            [pts[1][0], pts[1][1], pts[1][2]],
            [pts[2][0], pts[2][1], pts[2][2]],
        ],
        flip: Some(flip),
        cap_material: Some(mat.to_owned()),
        keep_both: false,
    };

    vec![
        bx(
            "hut_preset_floor",
            [-208.0, -144.0, 0.0],
            [208.0, 144.0, 16.0],
            "CONCRETE/CONCRETEFLOOR001A",
        ),
        bx(
            "hut_preset_ww",
            [-208.0, -128.0, 16.0],
            [-192.0, 128.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wn",
            [-208.0, 128.0, 16.0],
            [208.0, 144.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wsl",
            [-208.0, -144.0, 16.0],
            [-32.0, -128.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wsr",
            [32.0, -144.0, 16.0],
            [208.0, -128.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wst",
            [-32.0, -144.0, 128.0],
            [32.0, -128.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wes",
            [192.0, -128.0, 16.0],
            [208.0, -32.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wen",
            [192.0, 32.0, 16.0],
            [208.0, 128.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_web",
            [192.0, -32.0, 16.0],
            [208.0, 32.0, 64.0],
            wall_mat,
        ),
        bx(
            "hut_preset_wet",
            [192.0, -32.0, 112.0],
            [208.0, 32.0, 176.0],
            wall_mat,
        ),
        bx(
            "hut_preset_gw",
            [-208.0, -144.0, 176.0],
            [-192.0, 144.0, 256.0],
            wall_mat,
        ),
        clip(
            "hut_preset_gw",
            [[0.0, -144.0, 176.0], [0.0, 0.0, 256.0], [64.0, 0.0, 256.0]],
            false,
            wall_mat,
        ),
        clip(
            "hut_preset_gw",
            [[0.0, 0.0, 256.0], [0.0, 144.0, 176.0], [64.0, 144.0, 176.0]],
            false,
            wall_mat,
        ),
        Command::Duplicate {
            target: format!("hut_preset_gw_{idx}"),
            offset: [400.0, 0.0, 0.0],
            new_name: Some(format!("hut_preset_ge_{idx}")),
        },
        bx(
            "hut_preset_rs",
            [-224.0, -160.0, 160.0],
            [224.0, 0.0, 272.0],
            wall_mat,
        ),
        clip(
            "hut_preset_rs",
            [[0.0, -160.0, 184.0], [0.0, 0.0, 272.0], [64.0, 0.0, 272.0]],
            false,
            wall_mat,
        ),
        clip(
            "hut_preset_rs",
            [[0.0, -160.0, 168.0], [0.0, 0.0, 256.0], [64.0, 0.0, 256.0]],
            true,
            wall_mat,
        ),
        bx(
            "hut_preset_rn",
            [-224.0, 0.0, 160.0],
            [224.0, 160.0, 272.0],
            wall_mat,
        ),
        clip(
            "hut_preset_rn",
            [[0.0, 0.0, 272.0], [0.0, 160.0, 184.0], [64.0, 160.0, 184.0]],
            false,
            wall_mat,
        ),
        clip(
            "hut_preset_rn",
            [[0.0, 0.0, 256.0], [0.0, 160.0, 168.0], [64.0, 160.0, 168.0]],
            true,
            wall_mat,
        ),
        Command::Object {
            name: Some(format!("hut_preset_light_{idx}")),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 144.0)),
            properties: BTreeMap::from([("_light".to_owned(), "255 245 215 320".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some(format!("hut_preset_door_{idx}")),
            classname: "func_door".to_owned(),
            origin: None,
            properties: BTreeMap::from([
                ("movedir".to_owned(), "0 90 0".to_owned()),
                ("speed".to_owned(), "100".to_owned()),
                ("wait".to_owned(), "4".to_owned()),
                ("lip".to_owned(), "8".to_owned()),
                ("spawnflags".to_owned(), "256".to_owned()),
            ]),
            blocks: vec![BlockSpec::Bounds {
                min: PositionSpec::absolute(-32.0, -140.0, 16.0),
                max: PositionSpec::absolute(32.0, -132.0, 128.0),
                material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
            }],
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ]
}

/// 384 HU clear width x 256 HU clear height heavy-tank archway (2 pillars + overhead lintel).
fn build_heavy_tank_gate(map: &Map, material: &str) -> Vec<Command> {
    let idx = next_suffix(map, "tank_gate_w");
    vec![
        Command::Block {
            name: Some(format!("tank_gate_w_{idx}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(-256.0, -32.0, 0.0),
                size: [64.0, 64.0, 320.0],
                material: Some(material.to_owned()),
            },
        },
        Command::Block {
            name: Some(format!("tank_gate_e_{idx}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(192.0, -32.0, 0.0),
                size: [64.0, 64.0, 320.0],
                material: Some(material.to_owned()),
            },
        },
        Command::Block {
            name: Some(format!("tank_gate_lintel_{idx}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(-256.0, -32.0, 256.0),
                size: [512.0, 64.0, 64.0],
                material: Some(material.to_owned()),
            },
        },
    ]
}

/// Paired `emp_resource_point` + `emp_resource_point_prop` at identical origin (0 HU offset)
/// with Empires I/O (`OnDisable`/`OnEnable` -> `InputDisable`/`InputEnable`).
fn build_resource_point_pair(map: &Map) -> Vec<Command> {
    let idx = next_suffix(map, "emp_res_node");
    let node_name = format!("emp_res_node_{idx}");
    let prop_name = format!("emp_res_node_prop_{idx}");
    vec![
        Command::Object {
            name: Some(node_name.clone()),
            classname: "emp_resource_point".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 10.0)),
            properties: BTreeMap::from([
                ("targetname".to_owned(), node_name),
                ("angles".to_owned(), "0 0 0".to_owned()),
                ("Enabled".to_owned(), "1".to_owned()),
                ("ResourcesSecond".to_owned(), "1".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![
                IoConnection {
                    output: "OnDisable".to_owned(),
                    target: prop_name.clone(),
                    input: "InputDisable".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                },
                IoConnection {
                    output: "OnEnable".to_owned(),
                    target: prop_name.clone(),
                    input: "InputEnable".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                },
            ],
        },
        Command::Object {
            name: Some(prop_name.clone()),
            classname: "emp_resource_point_prop".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 10.0)),
            properties: BTreeMap::from([
                ("targetname".to_owned(), prop_name),
                ("angles".to_owned(), "0 0 0".to_owned()),
                ("Enabled".to_owned(), "1".to_owned()),
                ("fademindist".to_owned(), "-1".to_owned()),
                ("disableshadows".to_owned(), "1".to_owned()),
                ("skin".to_owned(), "0".to_owned()),
                (
                    "model".to_owned(),
                    "models/props_wasteland/rockgranite02b.mdl".to_owned(),
                ),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ]
}

/// Builds a VBSP-sealed 512×384×192 HU beginner Practice Room (*Fertiger Übungsraum*) with
/// concrete floor/walls, wooden cover crate, warm interior `light`, symmetric BE/NF spawns, and a
/// valid master `env_fog_controller` (`farz = 65536`, 0 Guardian errors).
pub fn build_practice_room_commands() -> Vec<Command> {
    vec![
        Command::Room {
            name: Some("practice_room".to_owned()),
            origin: PositionSpec::absolute(-256.0, -192.0, 0.0),
            size: [512.0, 384.0, 192.0],
            wall_thickness: 16.0,
            wall_material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            floor_material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            ceiling_material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
        Command::Block {
            name: Some("practice_crate".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(32.0, -48.0, 0.0),
                max: PositionSpec::absolute(128.0, 48.0, 64.0),
                material: Some("WOOD/WOODFLOOR001A".to_owned()),
            },
        },
        Command::Object {
            name: Some("practice_light".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 152.0)),
            properties: BTreeMap::from([("_light".to_owned(), "255 244 218 360".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some("practice_spawn_be".to_owned()),
            classname: "emp_info_player_imp".to_owned(),
            origin: Some(PositionSpec::absolute(-144.0, -64.0, 8.0)),
            properties: BTreeMap::from([
                ("angles".to_owned(), "0 0 0".to_owned()),
                ("spawnEnabled".to_owned(), "1".to_owned()),
                ("pointNumber".to_owned(), "0".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some("practice_spawn_nf".to_owned()),
            classname: "emp_info_player_nf".to_owned(),
            origin: Some(PositionSpec::absolute(-144.0, 64.0, 8.0)),
            properties: BTreeMap::from([
                ("angles".to_owned(), "0 0 0".to_owned()),
                ("spawnEnabled".to_owned(), "1".to_owned()),
                ("pointNumber".to_owned(), "0".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Object {
            name: Some("practice_fog".to_owned()),
            classname: "env_fog_controller".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 128.0, 144.0)),
            properties: BTreeMap::from([
                ("fogenable".to_owned(), "1".to_owned()),
                ("spawnflags".to_owned(), "1".to_owned()),
                ("farz".to_owned(), "65536".to_owned()),
                ("fogstart".to_owned(), "2048".to_owned()),
                ("fogend".to_owned(), "12288".to_owned()),
                ("fogcolor".to_owned(), "170 185 202".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_session::Session;

    #[test]
    fn resource_point_pair_wires_empires_on_disable_enable_prop_io() {
        let mut sess = Session::new_in_memory();
        let cmds = SmartPreset::ResourcePointPair.commands(sess.map(), "");
        sess.apply(&cmds).expect("apply resource point pair");
        let node = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_resource_point")
            .expect("emp_resource_point");
        let prop = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "emp_resource_point_prop")
            .expect("emp_resource_point_prop");
        assert_eq!(node.connections.len(), 2);
        let prop_tn = prop.properties.get("targetname").expect("prop targetname");
        assert!(node.connections.iter().any(|c| {
            c.output == "OnDisable" && c.target == *prop_tn && c.input == "InputDisable"
        }));
        assert!(node.connections.iter().any(|c| {
            c.output == "OnEnable" && c.target == *prop_tn && c.input == "InputEnable"
        }));
        assert!(sess.audit_io_logic().broken_targets.is_empty());
    }
}
