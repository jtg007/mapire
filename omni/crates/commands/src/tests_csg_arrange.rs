use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Map, is_block_on_structural_grid};

use crate::{AlignAxis, AlignMode, BlockSpec, Command, CommandError, History, PositionSpec};

fn approx_vec3(a: DVec3, b: DVec3) -> bool {
    (a - b).length() < 1e-5
}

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
fn hollow_stamp_opening_and_convex_merge_enforce_safe_csg() {
    let (h1, out1) = History::new(Map::new())
        .apply(&[
            box_cmd(Some("room_box"), [0.0, 0.0, 0.0], [256.0, 256.0, 128.0]),
            box_cmd(Some("wall"), [512.0, 0.0, 0.0], [384.0, 16.0, 160.0]),
            box_cmd(Some("other_wall"), [1024.0, 0.0, 0.0], [128.0, 16.0, 160.0]),
            box_cmd(Some("cutter"), [672.0, -8.0, 0.0], [64.0, 32.0, 112.0]),
        ])
        .unwrap();
    let (room_id, wall_id, other_id, cut_id) = (
        out1.created_ids[0].clone(),
        out1.created_ids[1].clone(),
        out1.created_ids[2].clone(),
        out1.created_ids[3].clone(),
    );

    // Hollow rejects < 1 HU walls.
    assert!(
        h1.apply(&[Command::Hollow {
            target: room_id.clone(),
            wall_thickness: 0.5,
        }])
        .is_err()
    );
    let (h2, out2) = h1
        .apply(&[Command::Hollow {
            target: room_id.clone(),
            wall_thickness: 16.0,
        }])
        .unwrap();
    assert_eq!(out2.deleted_ids, vec![room_id]);
    assert_eq!(out2.created_ids.len(), 6);

    // StampOpening skips non-overlapping other_wall and deletes cutter.
    let (h3, out3) = h2
        .apply(&[Command::StampOpening {
            targets: vec![wall_id.clone(), other_id.clone()],
            cutter_id: Some(cut_id.clone()),
            cutter_box: None,
            delete_cutter: true,
            cap_material: Some("DOOR/FRAME".to_string()),
        }])
        .unwrap();
    assert!(h3.map().blocks.iter().any(|b| b.id == other_id));
    assert!(!h3.map().blocks.iter().any(|b| b.id == cut_id));
    assert!(out3.deleted_ids.contains(&wall_id));
    assert!(out3.deleted_ids.contains(&cut_id));
    assert_eq!(out3.created_ids.len(), 3);

    // StampOpening with single-block brush entity cutter (delete_cutter: true).
    let (he_cut, oute_cut) = h1
        .apply(&[Command::TieToEntity {
            targets: vec![cut_id.clone()],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    let ent_cut_id = oute_cut.created_ids[0].clone();
    let (he_cut2, oute_cut2) = he_cut
        .apply(&[Command::StampOpening {
            targets: vec![wall_id.clone()],
            cutter_id: Some(ent_cut_id.clone()),
            cutter_box: None,
            delete_cutter: true,
            cap_material: None,
        }])
        .unwrap();
    assert!(he_cut2.map().entities.is_empty());
    assert!(oute_cut2.deleted_ids.contains(&ent_cut_id));
    assert_eq!(oute_cut2.created_ids.len(), 3);

    // Reject micro-sliver cut, zero-overlap cut, and full-wall erasure.
    assert!(
        h1.apply(&[Command::StampOpening {
            targets: vec![wall_id.clone()],
            cutter_id: None,
            cutter_box: Some([[672.0, -8.0, 0.25], [736.0, 24.0, 112.0]]),
            delete_cutter: false,
            cap_material: None,
        }])
        .is_err()
    );
    assert!(
        h1.apply(&[Command::StampOpening {
            targets: vec![other_id.clone()],
            cutter_id: None,
            cutter_box: Some([[0.0, 0.0, 500.0], [32.0, 32.0, 532.0]]),
            delete_cutter: false,
            cap_material: None,
        }])
        .is_err()
    );
    assert!(
        h1.apply(&[Command::StampOpening {
            targets: vec![other_id],
            cutter_id: None,
            cutter_box: Some([[1000.0, -16.0, -16.0], [1200.0, 32.0, 200.0]]),
            delete_cutter: false,
            cap_material: None,
        }])
        .is_err()
    );

    // ConvexMerge: world blocks, same brush entity, and rejections.
    let (hm, outm) = History::new(Map::new())
        .apply(&[
            box_cmd(Some("m1"), [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            box_cmd(Some("m2"), [64.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            box_cmd(Some("gap"), [256.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let (m1, m2, mg) = (
        outm.created_ids[0].clone(),
        outm.created_ids[1].clone(),
        outm.created_ids[2].clone(),
    );
    let (hm2, outm2) = hm
        .apply(&[Command::ConvexMerge {
            targets: vec![m1.clone(), m2.clone()],
            new_name: Some("merged_box".to_string()),
        }])
        .unwrap();
    let merged = hm2
        .map()
        .blocks
        .iter()
        .find(|b| b.id == outm2.created_ids[0])
        .unwrap();
    let bb = merged.bounds().unwrap();
    assert!(approx_vec3(bb.min, DVec3::ZERO));
    assert!(approx_vec3(bb.max, DVec3::new(128.0, 64.0, 64.0)));
    assert!(
        hm.apply(&[Command::ConvexMerge {
            targets: vec![m1.clone(), mg.clone()],
            new_name: None,
        }])
        .is_err()
    );
    assert!(
        hm.apply(&[Command::ConvexMerge {
            targets: vec![m1.clone()],
            new_name: None,
        }])
        .is_err()
    );

    // Same brush entity merge + reject mixed world/entity ownership.
    let (he, _) = hm
        .apply(&[Command::TieToEntity {
            targets: vec![m1.clone(), m2.clone()],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    assert!(
        he.apply(&[Command::ConvexMerge {
            targets: vec![m1.clone(), mg.clone()],
            new_name: None,
        }])
        .is_err()
    );
    let (he_m, _) = he
        .apply(&[Command::ConvexMerge {
            targets: vec![m1, m2],
            new_name: None,
        }])
        .unwrap();
    assert_eq!(he_m.map().entities[0].blocks.len(), 1);

    // Hollow in-place inside multi-block brush entity.
    let (hh, _) = hm2
        .apply(&[Command::TieToEntity {
            targets: vec![merged.id.clone(), mg],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    let (hh2, _) = hh
        .apply(&[Command::Hollow {
            target: merged.id.clone(),
            wall_thickness: 16.0,
        }])
        .unwrap();
    assert_eq!(hh2.map().entities[0].blocks.len(), 7);
    assert_eq!(hh2.undo().unwrap().map(), hh.map());
}

#[test]
fn snap_vertices_align_distribute_and_center_origins() {
    let (h1, out1) = History::new(Map::new())
        .apply(&[box_cmd(Some("off"), [1.3, 2.7, 0.0], [63.9, 63.4, 63.6])])
        .unwrap();
    let id = out1.created_ids[0].clone();
    let (h2, _) = h1
        .apply(&[Command::SnapVertices {
            target: id.clone(),
            grid_hu: Some(16.0),
            weld_tolerance: None,
            weld_to: None,
            vertices: Vec::new(),
        }])
        .unwrap();
    assert!(is_block_on_structural_grid(&h2.map().blocks[0], 16));

    // Selective snap + weld onto explicit weld_to point.
    let (h_sel, _) = h1
        .apply(&[Command::SnapVertices {
            target: id.clone(),
            grid_hu: Some(16.0),
            weld_tolerance: None,
            weld_to: None,
            vertices: vec![[1.3, 2.7, 0.0]],
        }])
        .unwrap();
    assert!((h_sel.map().blocks[0].bounds().unwrap().min.x - 0.0).abs() < 1e-5);
    assert!(h_sel.map().blocks[0].bounds().unwrap().max.x > 64.5);

    let (h3, _) = h2
        .apply(&[Command::SnapVertices {
            target: id.clone(),
            grid_hu: None,
            weld_tolerance: None,
            weld_to: Some(PositionSpec::absolute(64.0, 32.0, 64.0)),
            vertices: vec![[64.0, 0.0, 64.0], [64.0, 64.0, 64.0]],
        }])
        .unwrap();
    assert_eq!(h3.map().blocks[0].validate().unwrap().vertex_count, 7);
    assert_eq!(h3.undo().unwrap().map(), h2.map());

    // Weld tolerance on clean block is a valid no-op.
    let (h_wt, out_wt) = h2
        .apply(&[Command::SnapVertices {
            target: id,
            grid_hu: None,
            weld_tolerance: Some(2.0),
            weld_to: None,
            vertices: Vec::new(),
        }])
        .unwrap();
    assert!(out_wt.modified_ids.is_empty());
    assert_eq!(h_wt.map(), h2.map());

    // Align (selection and explicit reference) + Distribute (center and equal_gaps).
    let (ha, outa) = History::new(Map::new())
        .apply(&[
            box_cmd(Some("a"), [0.0, 0.0, 0.0], [32.0, 32.0, 32.0]),
            box_cmd(Some("b"), [40.0, 48.0, 16.0], [64.0, 32.0, 32.0]),
            box_cmd(Some("c"), [200.0, 96.0, 32.0], [32.0, 32.0, 32.0]),
        ])
        .unwrap();
    let (a, b, c) = (
        outa.created_ids[0].clone(),
        outa.created_ids[1].clone(),
        outa.created_ids[2].clone(),
    );
    let (ha_ref, _) = ha
        .apply(&[Command::Align {
            targets: vec![b.clone()],
            axis: AlignAxis::Z,
            mode: AlignMode::Max,
            reference: Some(c.clone()),
        }])
        .unwrap();
    let bb_b_ref = ha_ref
        .map()
        .blocks
        .iter()
        .find(|x| x.id == b)
        .unwrap()
        .bounds()
        .unwrap();
    assert!((bb_b_ref.max.z - 64.0).abs() < 1e-6);

    let (ha2, _) = ha
        .apply(&[Command::Align {
            targets: vec![a.clone(), b.clone(), c.clone()],
            axis: AlignAxis::Y,
            mode: AlignMode::Min,
            reference: None,
        }])
        .unwrap();
    for blk in &ha2.map().blocks {
        assert!((blk.bounds().unwrap().min.y - 0.0).abs() < 1e-6);
    }

    // Center-spacing: a center=16, c center=216 -> b center=116.
    let (hd1, _) = ha2
        .apply(&[Command::Distribute {
            targets: vec![a.clone(), b.clone(), c.clone()],
            axis: AlignAxis::X,
            equal_gaps: false,
        }])
        .unwrap();
    let bb_b1 = hd1
        .map()
        .blocks
        .iter()
        .find(|x| x.id == b)
        .unwrap()
        .bounds()
        .unwrap();
    assert!((bb_b1.center().x - 116.0).abs() < 1e-6);

    // Equal-gaps: free space = (200 - 32) - 64 = 104 -> gap = 52 -> b.min.x = 84.
    let (hd2, _) = ha2
        .apply(&[Command::Distribute {
            targets: vec![a.clone(), b.clone(), c.clone()],
            axis: AlignAxis::X,
            equal_gaps: true,
        }])
        .unwrap();
    let bb_b2 = hd2
        .map()
        .blocks
        .iter()
        .find(|x| x.id == b)
        .unwrap()
        .bounds()
        .unwrap();
    assert!((bb_b2.min.x - 84.0).abs() < 1e-6);

    // CenterOrigins updates case-insensitive Origin property and rejects non-brush targets.
    assert!(
        ha2.apply(&[Command::CenterOrigins {
            targets: vec![a.clone()],
        }])
        .is_err()
    );
    let (hc, outc) = ha2
        .apply(&[Command::TieToEntity {
            targets: vec![a, c],
            classname: "func_door".to_string(),
            name: None,
            properties: BTreeMap::from([("Origin".to_string(), "999 999 999".to_string())]),
            target_entity: None,
        }])
        .unwrap();
    let eid = outc.created_ids[0].clone();
    let (hc2, _) = hc
        .apply(&[Command::CenterOrigins { targets: vec![eid] }])
        .unwrap();
    let ent = &hc2.map().entities[0];
    assert_eq!(
        ent.properties.get("Origin").map(String::as_str),
        Some("116 16 32")
    );
    assert!(!ent.properties.contains_key("origin"));
}

#[test]
fn new_commands_roundtrip_serde_json_and_overlap_is_rejected() {
    let cmds = vec![
        Command::TieToEntity {
            targets: vec!["b-1".to_string()],
            classname: "func_detail".to_string(),
            name: Some("det".to_string()),
            properties: BTreeMap::new(),
            target_entity: None,
        },
        Command::MoveToWorld {
            targets: vec!["e-1".to_string()],
        },
        Command::Hollow {
            target: "b-1".to_string(),
            wall_thickness: 16.0,
        },
        Command::StampOpening {
            targets: vec!["b-1".to_string()],
            cutter_id: None,
            cutter_box: Some([[0.0, 0.0, 0.0], [32.0, 32.0, 64.0]]),
            delete_cutter: false,
            cap_material: None,
        },
        Command::ConvexMerge {
            targets: vec!["b-1".to_string(), "b-2".to_string()],
            new_name: None,
        },
        Command::SnapVertices {
            target: "b-1".to_string(),
            grid_hu: Some(8.0),
            weld_tolerance: None,
            weld_to: None,
            vertices: Vec::new(),
        },
        Command::Align {
            targets: vec!["b-1".to_string(), "b-2".to_string()],
            axis: AlignAxis::Z,
            mode: AlignMode::Max,
            reference: None,
        },
        Command::Distribute {
            targets: vec!["b-1".to_string(), "b-2".to_string(), "b-3".to_string()],
            axis: AlignAxis::X,
            equal_gaps: true,
        },
        Command::CenterOrigins {
            targets: vec!["e-1".to_string()],
        },
    ];
    let json = serde_json::to_string(&cmds).unwrap();
    let back: Vec<Command> = serde_json::from_str(&json).unwrap();
    assert_eq!(back, cmds);

    let (h, out) = History::new(Map::new())
        .apply(&[box_cmd(Some("only"), [0.0, 0.0, 0.0], [32.0, 32.0, 32.0])])
        .unwrap();
    let id = out.created_ids[0].clone();
    assert!(matches!(
        h.apply(&[Command::Align {
            targets: vec![id.clone(), id],
            axis: AlignAxis::X,
            mode: AlignMode::Min,
            reference: None,
        }]),
        Err(CommandError::InvalidArgument { .. })
    ));
}
