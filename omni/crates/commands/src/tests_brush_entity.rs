use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, EditorMeta, Map};

use crate::{BlockSpec, Command, FaceSelector, History, PositionSpec, canonical_map_hash};

fn box_cmd(name: Option<&str>, origin: [f64; 3], size: [f64; 3]) -> Command {
    Command::Block {
        name: name.map(str::to_string),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some("DEV/DEV_MEASUREWALL01A".to_string()),
        },
    }
}

#[test]
fn tie_to_entity_and_move_to_world_preserve_exact_canonical_hash_and_all_fields() {
    let mut map = Map::new();
    let mut block = Block::from_aabb(
        "b-orig1",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(128.0, 64.0, 96.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    block.name = Some("kept_wall".to_string());
    block.vmf_solid_id = Some(42);
    block.visgroup_ids = vec![3, 7];
    block.faces[0].vmf_side_id = Some(101);
    block.editor_meta = Some(EditorMeta {
        color: Some("255 128 0".to_string()),
        group_id: Some(9),
        comments: Some("preserved".to_string()),
        ..EditorMeta::default()
    });
    let snapshot_block = block.clone();
    map.blocks.push(block);

    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    let (h1, out1) = h0
        .apply(&[Command::TieToEntity {
            targets: vec!["b-orig1".to_string()],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    assert!(h1.map().blocks.is_empty());
    assert_eq!(h1.map().entities.len(), 1);
    let eid = out1.created_ids[0].clone();
    assert_eq!(h1.map().entities[0].blocks[0], snapshot_block);

    let (h2, out2) = h1
        .apply(&[Command::MoveToWorld {
            targets: vec![eid.clone()],
        }])
        .unwrap();
    assert!(h2.map().entities.is_empty());
    assert_eq!(h2.map().blocks.len(), 1);
    assert_eq!(h2.map().blocks[0], snapshot_block);
    assert_eq!(out2.deleted_ids, vec![eid]);
    assert_eq!(out2.modified_ids, vec!["b-orig1".to_string()]);
    assert_eq!(canonical_map_hash(h2.map()), hash0);

    assert_eq!(h2.undo().unwrap().map(), h1.map());
    assert_eq!(h2.undo().unwrap().redo().unwrap().map(), h2.map());
}

#[test]
fn tie_to_entity_presets_origin_retying_merging_and_displacement_rejection() {
    let mut map = Map::new();
    let mut disp = Block::from_aabb(
        "b-disp1",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(64.0, 64.0, 16.0),
        "NATURE/GRASS",
    )
    .unwrap();
    disp.faces[5].displacement = Some(Arc::new(
        DisplacementGrid::flat(2, [0.0, 0.0, 0.0]).unwrap(),
    ));
    map.blocks.push(disp);

    let h0 = History::new(map);
    let err = h0
        .apply(&[Command::TieToEntity {
            targets: vec!["b-disp1".to_string()],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap_err();
    assert!(err.to_string().contains("displacement"));

    let (h1, out1) = History::new(Map::new())
        .apply(&[
            box_cmd(Some("cap_a"), [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            box_cmd(Some("cap_b"), [64.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            box_cmd(Some("extra"), [256.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let (b_a, b_b, b_extra) = (
        out1.created_ids[0].clone(),
        out1.created_ids[1].clone(),
        out1.created_ids[2].clone(),
    );

    let (h2, out2) = h1
        .apply(&[Command::TieToEntity {
            targets: vec![b_a.clone(), b_b.clone()],
            classname: "emp_cap_point".to_string(),
            name: Some("cp1".to_string()),
            properties: BTreeMap::from([("pointnumber".to_string(), "3".to_string())]),
            target_entity: None,
        }])
        .unwrap();
    let cp_id = out2.created_ids[0].clone();
    let cp = &h2.map().entities[0];
    assert_eq!(
        cp.properties.get("pointnumber").map(String::as_str),
        Some("3")
    );
    assert!(!cp.properties.contains_key("pointNumber"));
    assert_eq!(
        cp.properties.get("teamOwner").map(String::as_str),
        Some("0")
    );
    assert_eq!(
        cp.properties.get("origin").map(String::as_str),
        Some("64 32 32")
    );

    // Merge extra world block into existing brush entity, overwriting case-variant `origin`.
    let (h3, out3) = h2
        .apply(&[Command::TieToEntity {
            targets: vec![b_extra],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::from([("Origin".to_string(), "10 20 30".to_string())]),
            target_entity: Some(cp_id.clone()),
        }])
        .unwrap();
    assert_eq!(h3.map().entities[0].blocks.len(), 3);
    assert!(out3.modified_ids.contains(&cp_id));
    assert_eq!(
        h3.map().entities[0]
            .properties
            .get("origin")
            .map(String::as_str),
        Some("10 20 30")
    );
    assert!(!h3.map().entities[0].properties.contains_key("Origin"));

    // Re-tie existing brush entity to func_door, keeping its own name.
    let (h4, out4) = h3
        .apply(&[Command::TieToEntity {
            targets: vec![cp_id.clone()],
            classname: "func_door".to_string(),
            name: Some("cp1".to_string()),
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    assert!(out4.deleted_ids.contains(&cp_id));
    let door = &h4.map().entities[0];
    assert_eq!(door.classname, "func_door");
    assert_eq!(
        door.properties.get("speed").map(String::as_str),
        Some("100")
    );
    assert_eq!(door.blocks.len(), 3);

    // MoveToWorld clears name only on collision.
    let (h5, _) = h4
        .apply(&[box_cmd(
            Some("cap_a"),
            [512.0, 0.0, 0.0],
            [64.0, 64.0, 64.0],
        )])
        .unwrap();
    let (h6, out6) = h5
        .apply(&[Command::MoveToWorld {
            targets: vec![b_a.clone(), b_b.clone()],
        }])
        .unwrap();
    assert!(out6.modified_ids.contains(&door.id));
    let rel_a = h6.map().blocks.iter().find(|b| b.id == b_a).unwrap();
    let rel_b = h6.map().blocks.iter().find(|b| b.id == b_b).unwrap();
    assert_eq!(rel_a.name, None, "colliding name must be cleared");
    assert_eq!(
        rel_b.name.as_deref(),
        Some("cap_b"),
        "unique name preserved"
    );

    // Reject point entities in TieToEntity and MoveToWorld.
    let (hp, outp) = h6
        .apply(&[Command::Object {
            name: Some("pt".to_string()),
            classname: "info_target".to_string(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap();
    let pid = outp.created_ids[0].clone();
    assert!(
        hp.apply(&[Command::MoveToWorld {
            targets: vec![pid.clone()],
        }])
        .is_err()
    );
    assert!(
        hp.apply(&[Command::TieToEntity {
            targets: vec![pid],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .is_err()
    );
}

#[test]
fn sub_block_targeting_inside_multi_block_brush_entity() {
    let h0 = History::new(Map::new());
    let (h1, out1) = h0
        .apply(&[
            box_cmd(Some("part0"), [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            box_cmd(Some("part1"), [256.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let (b0, b1) = (out1.created_ids[0].clone(), out1.created_ids[1].clone());
    let (h2, out2) = h1
        .apply(&[Command::TieToEntity {
            targets: vec![b0.clone(), b1.clone()],
            classname: "func_brush".to_string(),
            name: Some("twin".to_string()),
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    let eid = out2.created_ids[0].clone();
    let orig_b1 = h2.map().entities[0]
        .blocks
        .iter()
        .find(|b| b.id == b1)
        .unwrap()
        .clone();

    let (h3, out3) = h2
        .apply(&[
            Command::Object {
                name: Some("mark".to_string()),
                classname: "info_target".to_string(),
                origin: Some(PositionSpec::anchor(format!("{b0}.top"))),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Texture {
                target: b0.clone(),
                material: "CONCRETE/FLOOR".to_string(),
                face: Some(FaceSelector::Cardinal("top".to_string())),
                u_offset: None,
                v_offset: None,
                u_scale: None,
                v_scale: None,
                rotation: None,
            },
            Command::Move {
                target: b0.clone(),
                delta: Some([0.0, 32.0, 0.0]),
                to: None,
                texture_lock: false,
            },
            Command::Rotate {
                target: b0.clone(),
                pivot: None,
                axis: None,
                angle_deg: 90.0,
            },
            Command::ExtrudeFace {
                target: b0.clone(),
                face: FaceSelector::Cardinal("top".to_string()),
                delta: 16.0,
                texture_lock: false,
                scale_lock: false,
            },
            Command::FitTexture {
                target: b0.clone(),
                face: None,
                tex_size: Some([128, 128]),
            },
            Command::Flip {
                target: b0.clone(),
                axis: [1.0, 0.0, 0.0],
                pivot: None,
            },
            Command::ClipBlock {
                target: b0.clone(),
                plane_points: [[0.0, 32.0, 64.0], [0.0, 96.0, 64.0], [64.0, 96.0, 64.0]],
                flip: None,
                cap_material: Some("TOOLS/NODRAW".to_string()),
                keep_both: false,
            },
        ])
        .unwrap();
    let mark = h3
        .map()
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("mark"))
        .unwrap();
    assert_eq!(mark.origin(), Some(DVec3::new(32.0, 32.0, 64.0)));
    assert!(out3.modified_ids.contains(&eid));

    let twin = h3.map().entities.iter().find(|e| e.id == eid).unwrap();
    assert_eq!(
        twin.blocks.iter().find(|b| b.id == b1).unwrap(),
        &orig_b1,
        "sibling block must remain untouched"
    );

    // Multi-block entity DeformBlock applies only to matching child block(s).
    let (h4, _) = h2
        .apply(&[Command::DeformBlock {
            target: eid.clone(),
            moves: vec![([0.0, 0.0, 64.0], [0.0, 0.0, 32.0])],
        }])
        .unwrap();
    let ent4 = h4.map().entities.iter().find(|e| e.id == eid).unwrap();
    assert_eq!(ent4.blocks.iter().find(|b| b.id == b1).unwrap(), &orig_b1);
    assert!(
        h2.apply(&[Command::DeformBlock {
            target: eid.clone(),
            moves: vec![([9999.0, 0.0, 0.0], [9999.0, 0.0, 16.0])],
        }])
        .is_err()
    );

    // Deleting b0 keeps entity; deleting b1 removes entity too.
    let (h5, out5) = h2.apply(&[Command::Delete { target: b0.clone() }]).unwrap();
    assert_eq!(h5.map().entities.len(), 1);
    assert_eq!(h5.map().entities[0].blocks.len(), 1);
    assert_eq!(out5.deleted_ids, vec![b0]);
    assert_eq!(out5.modified_ids, vec![eid.clone()]);

    let (h6, out6) = h5.apply(&[Command::Delete { target: b1.clone() }]).unwrap();
    assert!(h6.map().entities.is_empty());
    assert!(out6.deleted_ids.contains(&b1));
    assert!(out6.deleted_ids.contains(&eid));
}
