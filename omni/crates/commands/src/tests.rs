use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Block, Map};

use crate::history::run_guarded;
use crate::{
    BlockSpec, Command, CommandError, FaceSelector, History, PositionSpec, canonical_map_hash,
    canonical_map_json,
};

fn approx_vec3(a: DVec3, b: DVec3) -> bool {
    (a - b).length() < 1e-6
}

fn canonical_scenario() -> Vec<Command> {
    vec![
        Command::Room {
            name: Some("room1".to_string()),
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [384.0, 256.0, 160.0],
            wall_thickness: 16.0,
            wall_material: Some("DEV/DEV_MEASUREWALL01A".to_string()),
            floor_material: Some("DEV/DEV_MEASUREGENERIC01B".to_string()),
            ceiling_material: Some("DEV/DEV_MEASUREGENERIC01B".to_string()),
        },
        Command::Set {
            target: "world".to_string(),
            properties: BTreeMap::from([("skyname".to_string(), "sky_day01_01".to_string())]),
            remove: Vec::new(),
        },
        Command::Object {
            name: Some("lamp".to_string()),
            classname: "light".to_string(),
            origin: Some(PositionSpec::anchor_offset(
                "room1.center",
                [0.0, 0.0, 48.0],
            )),
            properties: BTreeMap::from([("_light".to_string(), "255 245 220 300".to_string())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Block {
            name: Some("annex".to_string()),
            shape: BlockSpec::Box {
                origin: PositionSpec::anchor("room1.east"),
                size: [64.0, 64.0, 64.0],
                material: Some("DEV/DEV_MEASUREGENERIC01B".to_string()),
            },
        },
        Command::Texture {
            target: "annex".to_string(),
            material: "CONCRETE/CONCRETEFLOOR001A".to_string(),
            face: Some(FaceSelector::Cardinal("top".to_string())),
            u_offset: Some(8.0),
            v_offset: None,
            u_scale: Some(0.5),
            v_scale: None,
            rotation: Some(0.0),
        },
        Command::Move {
            target: "annex".to_string(),
            delta: Some([0.0, -32.0, -80.0]),
            to: None,
            texture_lock: false,
        },
        Command::Rename {
            target: "annex".to_string(),
            new_name: "east_pillar".to_string(),
        },
        Command::Block {
            name: Some("temp_block".to_string()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(16.0, 16.0, 0.0),
                max: PositionSpec::absolute(48.0, 48.0, 32.0),
                material: None,
            },
        },
        Command::Delete {
            target: "temp_block".to_string(),
        },
    ]
}

#[test]
fn room_anchors_and_all_commands_work_and_collapse_to_one_undo_step() {
    let h0 = History::new(Map::new());
    let cmds = canonical_scenario();
    let (h1, outcome) = h0.apply(&cmds).unwrap();

    assert_eq!(h1.undo_len(), 1);
    assert_eq!(h1.redo_len(), 0);
    assert_eq!(h1.map().blocks.len(), 7); // 6 room walls + east_pillar (temp_block deleted)
    assert_eq!(h1.map().entities.len(), 1);
    assert_eq!(outcome.deleted_ids.len(), 1);

    let pillar = h1
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("east_pillar"))
        .unwrap();
    let bounds = pillar.bounds().unwrap();
    // room1 outer bounds: [-16, 400] x [-16, 272] x [-16, 176]
    // room1.east = (400, 128, 80); shifted by (0, -32, -80) -> min = (400, 96, 0).
    assert!(approx_vec3(bounds.min, DVec3::new(400.0, 96.0, 0.0)));
    assert!(approx_vec3(bounds.max, DVec3::new(464.0, 160.0, 64.0)));

    // Chained anchor: room1.east.floor resolves to bottom center of the east wall block.
    let (h2, _) = h1
        .apply(&[Command::Object {
            name: Some("marker".to_string()),
            classname: "info_target".to_string(),
            origin: Some(PositionSpec::anchor("#room1.east.floor + [8, 0, 16]")),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap();
    let marker = h2
        .map()
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("marker"))
        .unwrap();
    // wall_east is [384..400] x [0..256] x [0..160], floor anchor is (392, 128, 0) + (8, 0, 16).
    assert_eq!(marker.origin(), Some(DVec3::new(400.0, 128.0, 16.0)));

    // Single undo reverts entire batch.
    let (h_back, undo_out) = h1.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(undo_out.undone, 1);
    assert_eq!(h_back.map(), h0.map());

    // Redo restores exact batch result.
    let (h_redone, redo_out) = h_back.apply(&[Command::Redo { steps: 1 }]).unwrap();
    assert_eq!(redo_out.redone, 1);
    assert_eq!(h_redone.map(), h1.map());
}

#[test]
fn failed_batch_is_all_or_nothing_and_shows_actionable_error() {
    let h0 = History::new(Map::new());
    let err = h0
        .apply(&[
            Command::Block {
                name: Some("good_block".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: None,
                },
            },
            Command::Block {
                name: Some("bad_anchor_block".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::anchor("good_block.invalid_side"),
                    size: [32.0, 32.0, 32.0],
                    material: None,
                },
            },
        ])
        .unwrap_err();

    let msg = err.to_string();
    assert!(msg.contains("valid anchors:"));
    assert!(msg.contains("east"));
    // Original history is completely unmodified.
    assert!(h0.map().blocks.is_empty());
    assert_eq!(h0.undo_len(), 0);
}

#[test]
fn undo_never_reuses_old_id_for_new_object() {
    let h0 = History::new(Map::new());
    let make_box = Command::Block {
        name: Some("crate".to_string()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [64.0, 64.0, 64.0],
            material: None,
        },
    };

    let (h1, out1) = h0.apply(std::slice::from_ref(&make_box)).unwrap();
    let id1 = out1.created_ids[0].clone();
    assert!(id1.starts_with("b-"));
    assert!(id1.len() >= 7);

    let h_undone = h1.undo().unwrap();
    assert!(h_undone.map().blocks.is_empty());

    // Execute the exact same command after undo: must receive a distinct ID!
    let (h2, out2) = h_undone.apply(&[make_box]).unwrap();
    let id2 = out2.created_ids[0].clone();
    assert_ne!(id1, id2, "undone ID must never hit a newly created object");

    // Old undone ID must fail cleanly if targeted.
    let err = h2.apply(&[Command::Delete { target: id1 }]).unwrap_err();
    assert!(matches!(err, CommandError::TargetNotFound { .. }));
}

#[test]
fn panic_unwind_boundary_catches_internal_panic_without_crashing() {
    let err: CommandError = run_guarded::<_, ()>(|| panic!("simulated command bug")).unwrap_err();
    assert_eq!(
        err,
        CommandError::InternalPanic("simulated command bug".to_string())
    );
}

#[test]
fn object_command_supports_brush_entities_and_moving_existing_blocks() {
    let h0 = History::new(Map::new());
    let (h1, out1) = h0
        .apply(&[Command::Block {
            name: Some("door_slab".to_string()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [64.0, 16.0, 112.0],
                material: None,
            },
        }])
        .unwrap();
    let slab_id = out1.created_ids[0].clone();

    let (h2, _) = h1
        .apply(&[Command::Object {
            name: Some("main_door".to_string()),
            classname: "func_door".to_string(),
            origin: None,
            properties: BTreeMap::from([("speed".to_string(), "100".to_string())]),
            blocks: Vec::new(),
            block_ids: vec![slab_id.clone()],
            connections: Vec::new(),
        }])
        .unwrap();

    assert!(h2.map().blocks.is_empty());
    assert_eq!(h2.map().entities.len(), 1);
    assert_eq!(h2.map().entities[0].blocks.len(), 1);
    assert_eq!(h2.map().entities[0].blocks[0].id, slab_id);

    // Move brush entity to an absolute target center.
    let (h3, _) = h2
        .apply(&[Command::Move {
            target: "main_door".to_string(),
            delta: None,
            to: Some(PositionSpec::absolute(100.0, 200.0, 56.0)),
            texture_lock: false,
        }])
        .unwrap();
    let moved_bounds = h3.map().entities[0].blocks[0].bounds().unwrap();
    assert!(approx_vec3(
        moved_bounds.center(),
        DVec3::new(100.0, 200.0, 56.0)
    ));
}

#[test]
fn sample_room_script_json_executes_cleanly() {
    let raw = include_str!("../examples/sample_room.commands.json");
    let cmds: Vec<Command> = serde_json::from_str(raw).expect("valid sample script JSON");
    let (h1, _) = History::new(Map::new()).apply(&cmds).unwrap();
    assert_eq!(h1.map().blocks.len(), 7);
    assert_eq!(h1.map().entities.len(), 2);
    for b in &h1.map().blocks {
        b.validate().unwrap();
    }
    for e in &h1.map().entities {
        for b in &e.blocks {
            b.validate().unwrap();
        }
    }
}

#[test]
fn canonical_scenario_is_bit_identical_across_runs_and_platforms() {
    let cmds = canonical_scenario();
    let (h_a, _) = History::new(Map::new()).apply(&cmds).unwrap();
    let (h_b, _) = History::new(Map::new()).apply(&cmds).unwrap();

    let json_a = canonical_map_json(h_a.map()).unwrap();
    let json_b = canonical_map_json(h_b.map()).unwrap();
    assert_eq!(json_a, json_b);

    let hash_a = canonical_map_hash(h_a.map());
    let hash_b = canonical_map_hash(h_b.map());
    assert_eq!(hash_a, hash_b);

    let json_digest = blake3::hash(json_a.as_bytes()).to_hex().to_string();
    // Pinned golden hashes verified identically on Linux and Windows (Wine).
    assert_eq!(
        json_digest,
        "c05a1a256d0c7702bf586bd260c2947d941f946240842bdff2eaffc891775a73"
    );
    assert_eq!(
        hash_a.to_hex().as_str(),
        "a875a08a9311a42e343212532263e02ed519f16fe5ddde85df3401e87f8b5989"
    );
    // Verify custom Faces variant also works through Block::from_aabb -> faces.
    let raw_block = Block::from_aabb("tmp", DVec3::ZERO, DVec3::splat(32.0), "M").unwrap();
    let (h_custom, _) = h_a
        .apply(&[Command::Block {
            name: Some("custom_faces".to_string()),
            shape: BlockSpec::Faces {
                faces: raw_block.faces,
            },
        }])
        .unwrap();
    assert_eq!(h_custom.map().blocks.len(), 8);

    // Verify History serde round-trip preserves undo/redo stacks, next_seq, and ever_issued_ids.
    let h_undone = h_custom.undo().unwrap();
    let encoded = serde_json::to_string(&h_undone).unwrap();
    let decoded: History = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded.map(), h_undone.map());
    assert_eq!(decoded.undo_len(), h_undone.undo_len());
    assert_eq!(decoded.redo_len(), h_undone.redo_len());
    assert_eq!(decoded.next_seq(), h_undone.next_seq());
    assert_eq!(decoded.redo().unwrap().map(), h_custom.map());
}

#[test]
fn gabled_roof_satteldach_via_block_extrude_and_clip_commands() {
    let h0 = History::new(Map::new());
    let (h1, _) = h0
        .apply(&[
            Command::Block {
                name: Some("roof".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 160.0),
                    size: [384.0, 256.0, 32.0],
                    material: Some("ROOF/SHINGLES".to_string()),
                },
            },
            Command::ExtrudeFace {
                target: "roof".to_string(),
                face: FaceSelector::Cardinal("top".to_string()),
                delta: 32.0,
                texture_lock: false,
                scale_lock: false,
            },
            Command::ClipBlock {
                target: "roof".to_string(),
                plane_points: [
                    [0.0, 0.0, 160.0],
                    [0.0, 128.0, 224.0],
                    [384.0, 128.0, 224.0],
                ],
                flip: None,
                cap_material: Some("ROOF/SLOPE".to_string()),
                keep_both: false,
            },
            Command::ClipBlock {
                target: "roof".to_string(),
                plane_points: [
                    [0.0, 128.0, 224.0],
                    [0.0, 256.0, 160.0],
                    [384.0, 256.0, 160.0],
                ],
                flip: None,
                cap_material: Some("ROOF/SLOPE".to_string()),
                keep_both: false,
            },
            Command::FitTexture {
                target: "roof".to_string(),
                face: None,
                tex_size: Some([256, 256]),
            },
        ])
        .unwrap();

    assert_eq!(h1.map().blocks.len(), 1);
    let m = h1.map().blocks[0].validate().unwrap();
    assert_eq!(m.face_count, 5);
    assert_eq!(m.vertex_count, 6);
    assert!((m.volume - 0.5 * 256.0 * 64.0 * 384.0).abs() < 1e-2);

    // Undo collapses the whole batch back to empty map.
    assert_eq!(h1.undo().unwrap().map(), h0.map());
}

#[test]
fn rotate_and_duplicate_work_on_blocks_entities_and_room_groups() {
    let h0 = History::new(Map::new());
    let (h1, _) = h0
        .apply(&[
            Command::Room {
                name: Some("room1".to_string()),
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [128.0, 64.0, 96.0],
                wall_thickness: 16.0,
                wall_material: None,
                floor_material: None,
                ceiling_material: None,
            },
            Command::Duplicate {
                target: "room1".to_string(),
                offset: [256.0, 0.0, 0.0],
                new_name: Some("room2".to_string()),
            },
            Command::Rotate {
                target: "room2".to_string(),
                pivot: None,
                axis: None,
                angle_deg: 90.0,
            },
        ])
        .unwrap();

    // 6 blocks for room1 + 6 duplicated & rotated blocks for room2.
    assert_eq!(h1.map().blocks.len(), 12);
    let room2_blocks: Vec<&Block> = h1
        .map()
        .blocks
        .iter()
        .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with("room2.")))
        .collect();
    assert_eq!(room2_blocks.len(), 6);
    for b in room2_blocks {
        b.validate().unwrap();
    }
    assert_eq!(h1.undo().unwrap().map(), h0.map());
}
