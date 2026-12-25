use std::collections::BTreeMap;

use omni_commands::{
    BlockSpec, Command, FaceSelector, History, PositionSpec, canonical_map_hash, canonical_map_json,
};
use omni_map::Map;
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Op {
    AddRoom {
        ox: i16,
        oy: i16,
        oz: i16,
        w: u16,
        d: u16,
        h: u16,
    },
    AddBlock {
        ox: i16,
        oy: i16,
        oz: i16,
        sx: u16,
        sy: u16,
        sz: u16,
    },
    AddLight {
        ox: i16,
        oy: i16,
        oz: i16,
        brightness: u16,
    },
    SetWorldProp {
        key_idx: u8,
        val: u16,
    },
    TextureBlock {
        target_idx: usize,
        mat_idx: u8,
    },
    MoveBlock {
        target_idx: usize,
        dx: i16,
        dy: i16,
        dz: i16,
    },
    RenameBlock {
        target_idx: usize,
        tag: u16,
    },
    DeleteBlock {
        target_idx: usize,
    },
    RotateBlock {
        target_idx: usize,
        quarter_turns: i8,
    },
    DuplicateBlock {
        target_idx: usize,
        dx: i16,
        dy: i16,
    },
    ExtrudeBlockTop {
        target_idx: usize,
        delta: i8,
    },
    ClipBlockCorner {
        target_idx: usize,
    },
    FitBlockTexture {
        target_idx: usize,
    },
    InvalidBatch,
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        2 => (
            -512i16..512,
            -512i16..512,
            -256i16..256,
            64u16..384,
            64u16..384,
            64u16..256,
        ).prop_map(|(ox, oy, oz, w, d, h)| Op::AddRoom { ox, oy, oz, w, d, h }),
        4 => (
            -1024i16..1024,
            -1024i16..1024,
            -512i16..512,
            16u16..256,
            16u16..256,
            16u16..256,
        ).prop_map(|(ox, oy, oz, sx, sy, sz)| Op::AddBlock { ox, oy, oz, sx, sy, sz }),
        3 => (
            -1024i16..1024,
            -1024i16..1024,
            -512i16..512,
            100u16..500,
        ).prop_map(|(ox, oy, oz, brightness)| Op::AddLight { ox, oy, oz, brightness }),
        2 => (0u8..4, 0u16..1000).prop_map(|(key_idx, val)| Op::SetWorldProp { key_idx, val }),
        3 => (0usize..32, 0u8..3).prop_map(|(target_idx, mat_idx)| Op::TextureBlock { target_idx, mat_idx }),
        3 => (0usize..32, -128i16..128, -128i16..128, -128i16..128)
            .prop_map(|(target_idx, dx, dy, dz)| Op::MoveBlock { target_idx, dx, dy, dz }),
        2 => (0usize..32, 0u16..5000).prop_map(|(target_idx, tag)| Op::RenameBlock { target_idx, tag }),
        2 => (0usize..32).prop_map(|target_idx| Op::DeleteBlock { target_idx }),
        2 => (0usize..32, -3i8..=3).prop_map(|(target_idx, quarter_turns)| Op::RotateBlock {
            target_idx,
            quarter_turns,
        }),
        2 => (0usize..32, -128i16..128, -128i16..128)
            .prop_map(|(target_idx, dx, dy)| Op::DuplicateBlock { target_idx, dx, dy }),
        2 => (0usize..32, 4i8..32)
            .prop_map(|(target_idx, delta)| Op::ExtrudeBlockTop { target_idx, delta }),
        2 => (0usize..32).prop_map(|target_idx| Op::ClipBlockCorner { target_idx }),
        2 => (0usize..32).prop_map(|target_idx| Op::FitBlockTexture { target_idx }),
        2 => Just(Op::InvalidBatch),
    ]
}

fn materialize(history: &History, op: &Op, step: usize) -> Vec<Command> {
    let blocks = &history.map().blocks;
    match *op {
        Op::AddRoom {
            ox,
            oy,
            oz,
            w,
            d,
            h,
        } => vec![Command::Room {
            name: Some(format!("r_{step}")),
            origin: PositionSpec::absolute(f64::from(ox), f64::from(oy), f64::from(oz)),
            size: [f64::from(w), f64::from(d), f64::from(h)],
            wall_thickness: 16.0,
            wall_material: None,
            floor_material: None,
            ceiling_material: None,
        }],
        Op::AddBlock {
            ox,
            oy,
            oz,
            sx,
            sy,
            sz,
        } => vec![Command::Block {
            name: Some(format!("blk_{step}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(f64::from(ox), f64::from(oy), f64::from(oz)),
                size: [f64::from(sx), f64::from(sy), f64::from(sz)],
                material: None,
            },
        }],
        Op::AddLight {
            ox,
            oy,
            oz,
            brightness,
        } => vec![Command::Object {
            name: Some(format!("light_{step}")),
            classname: "light".to_string(),
            origin: Some(PositionSpec::absolute(
                f64::from(ox),
                f64::from(oy),
                f64::from(oz),
            )),
            properties: BTreeMap::from([(
                "_light".to_string(),
                format!("255 240 200 {brightness}"),
            )]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }],
        Op::SetWorldProp { key_idx, val } => {
            let key = ["skyname", "comment", "detailvbsp", "maxpropscreenwidth"]
                [usize::from(key_idx) % 4];
            vec![Command::Set {
                target: "world".to_string(),
                properties: BTreeMap::from([(key.to_string(), format!("v_{val}"))]),
                remove: Vec::new(),
            }]
        }
        Op::TextureBlock {
            target_idx,
            mat_idx,
        } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([(
                        "skyname".to_string(),
                        "sky_day01_01".to_string(),
                    )]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            let mat = [
                "DEV/DEV_MEASUREWALL01A",
                "DEV/DEV_MEASUREGENERIC01B",
                "CONCRETE/CONCRETEFLOOR001A",
            ][usize::from(mat_idx) % 3];
            vec![Command::Texture {
                target,
                material: mat.to_string(),
                face: Some(FaceSelector::Cardinal("top".to_string())),
                u_offset: None,
                v_offset: None,
                u_scale: None,
                v_scale: None,
                rotation: None,
            }]
        }
        Op::MoveBlock {
            target_idx,
            dx,
            dy,
            dz,
        } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("moved".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::Move {
                target,
                delta: Some([f64::from(dx), f64::from(dy), f64::from(dz)]),
                to: None,
                texture_lock: false,
            }]
        }
        Op::RenameBlock { target_idx, tag } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("renamed".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::Rename {
                target,
                new_name: format!("renamed_{step}_{tag}"),
            }]
        }
        Op::DeleteBlock { target_idx } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("deleted".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::Delete { target }]
        }
        Op::RotateBlock {
            target_idx,
            quarter_turns,
        } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("rot".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::Rotate {
                target,
                pivot: None,
                axis: None,
                angle_deg: f64::from(quarter_turns) * 90.0,
            }]
        }
        Op::DuplicateBlock { target_idx, dx, dy } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("dup".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::Duplicate {
                target,
                offset: [f64::from(dx), f64::from(dy), 0.0],
                new_name: Some(format!("dup_{step}")),
            }]
        }
        Op::ExtrudeBlockTop { target_idx, delta } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("ext".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::ExtrudeFace {
                target,
                face: FaceSelector::Cardinal("top".to_string()),
                delta: f64::from(delta),
                texture_lock: false,
                scale_lock: false,
            }]
        }
        Op::ClipBlockCorner { target_idx } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("clip".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let blk = &blocks[target_idx % blocks.len()];
            let Ok(b) = blk.bounds() else {
                return vec![Command::Delete {
                    target: blk.id.clone(),
                }];
            };
            let mid_x = (b.min.x + b.max.x) * 0.5;
            let mid_y = (b.min.y + b.max.y) * 0.5;
            vec![Command::ClipBlock {
                target: blk.id.clone(),
                plane_points: [
                    [mid_x, b.min.y, b.min.z],
                    [mid_x, b.max.y, b.min.z],
                    [b.max.x, mid_y, b.max.z],
                ],
                flip: None,
                cap_material: None,
                keep_both: false,
            }]
        }
        Op::FitBlockTexture { target_idx } => {
            if blocks.is_empty() {
                return vec![Command::Set {
                    target: "world".to_string(),
                    properties: BTreeMap::from([("fit".to_string(), "0".to_string())]),
                    remove: Vec::new(),
                }];
            }
            let target = blocks[target_idx % blocks.len()].id.clone();
            vec![Command::FitTexture {
                target,
                face: None,
                tex_size: Some([256, 256]),
            }]
        }
        Op::InvalidBatch => vec![
            Command::Block {
                name: Some(format!("rolled_back_{step}")),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [32.0, 32.0, 32.0],
                    material: None,
                },
            },
            Command::Delete {
                target: "nonexistent_target_id_xyz".to_string(),
            },
        ],
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(160))]

    #[test]
    fn random_command_sequences_undo_to_exact_initial_state_and_redo_to_exact_final_state(
        ops in prop::collection::vec(arb_op(), 1..20)
    ) {
        let initial = History::new(Map::new());
        let initial_map = initial.map().clone();
        let initial_hash = canonical_map_hash(&initial_map);

        let mut h = initial;
        let mut successful_steps = 0usize;

        for (step, op) in ops.iter().enumerate() {
            let cmds = materialize(&h, op, step);
            let before_map = h.map().clone();
            let before_undo_len = h.undo_len();
            match h.apply(&cmds) {
                Ok((next, _)) => {
                    h = next;
                    successful_steps += 1;
                    prop_assert_eq!(h.undo_len(), before_undo_len + 1);
                }
                Err(_) => {
                    // Failed batch must leave history completely untouched.
                    prop_assert_eq!(h.map(), &before_map);
                    prop_assert_eq!(h.undo_len(), before_undo_len);
                }
            }
        }

        let final_map = h.map().clone();
        let final_hash = canonical_map_hash(&final_map);
        let final_json = canonical_map_json(&final_map).unwrap();

        // Undo exact number of successful steps -> must match initial state bit-for-bit.
        for _ in 0..successful_steps {
            h = h.undo().expect("undo step should succeed");
        }
        prop_assert!(!h.can_undo());
        prop_assert_eq!(h.map(), &initial_map);
        prop_assert_eq!(canonical_map_hash(h.map()), initial_hash);

        // Redo exact number of steps -> must match final state bit-for-bit.
        for _ in 0..successful_steps {
            h = h.redo().expect("redo step should succeed");
        }
        prop_assert!(!h.can_redo());
        prop_assert_eq!(h.map(), &final_map);
        prop_assert_eq!(canonical_map_hash(h.map()), final_hash);
        prop_assert_eq!(canonical_map_json(h.map()).unwrap(), final_json);
    }
}
