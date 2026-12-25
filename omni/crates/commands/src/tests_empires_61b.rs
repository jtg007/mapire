use glam::DVec3;
use omni_map::{Block, Entity, Map};

use crate::{
    ApplyOutcome, BiomeDressingKind, CheckContext, Command, CommandError, EMPIRES_ENTITY_TEMPLATES,
    EmpiresCamoSkin, History, PositionSpec, camo_skin_for_biome, canonical_map_hash,
    find_unrestricted_buildable_roofs,
};

fn check_roundtrip_undo_redo(h0: &History, cmd: &Command) -> (History, ApplyOutcome) {
    let hash0 = canonical_map_hash(h0.map());
    let encoded = serde_json::to_string(cmd).unwrap();
    let decoded: Command = serde_json::from_str(&encoded).unwrap();
    assert_eq!(&decoded, cmd);
    let (h1, out) = h0.apply(&[decoded]).unwrap();
    let hash1 = canonical_map_hash(h1.map());
    let undone = h1.undo().unwrap();
    assert_eq!(canonical_map_hash(undone.map()), hash0);
    assert_eq!(canonical_map_hash(undone.redo().unwrap().map()), hash1);
    (h1, out)
}

fn is_mult_16(v: f64) -> bool {
    let r = (v / 16.0).round() * 16.0;
    (v - r).abs() < 1e-6
}

fn map_with_elevated_roof() -> (Map, String) {
    let mut map = Map::new();
    let floor = Block::from_aabb(
        "b_floor",
        DVec3::new(-1024.0, -1024.0, -64.0),
        DVec3::new(1024.0, 1024.0, 0.0),
        "CONCRETE/CONCRETEFLOOR001A",
    )
    .unwrap();
    let roof = Block::from_aabb(
        "b_roof",
        DVec3::new(-250.0, -250.0, 0.0),
        DVec3::new(250.0, 250.0, 192.0),
        "CONCRETE/CONCRETEFLOOR001A",
    )
    .unwrap();
    let roof_id = roof.id.clone();
    map.blocks.push(floor);
    map.blocks.push(roof);
    (map, roof_id)
}

#[test]
fn place_all_57_empires_templates_and_undo_redo() {
    assert_eq!(EMPIRES_ENTITY_TEMPLATES.len(), 57);
    let mut h = History::new(Map::new());
    for (idx, tmpl) in EMPIRES_ENTITY_TEMPLATES.iter().enumerate() {
        let cmd = Command::PlaceEmpiresTemplate {
            classname: tmpl.classname.to_string(),
            origin: PositionSpec::absolute(idx as f64 * 1024.0, 0.0, 64.0),
            yaw_deg: 0.0,
            with_mine_restrict: false,
        };
        let (next_h, out) = check_roundtrip_undo_redo(&h, &cmd);
        assert_eq!(out.created_ids.len(), 1, "{}", tmpl.classname);
        let ent = next_h
            .map()
            .entities
            .iter()
            .find(|e| e.id == out.created_ids[0])
            .unwrap();
        assert_eq!(ent.classname, tmpl.classname);
        for &(k, v) in tmpl.default_props {
            assert_eq!(
                ent.properties.get(k).map(String::as_str),
                Some(v),
                "missing default `{k}` on `{}`",
                tmpl.classname
            );
        }
        if tmpl.is_solid {
            assert_eq!(ent.blocks.len(), 1, "{}", tmpl.classname);
            let b = ent.blocks[0].bounds().unwrap();
            assert!(is_mult_16(b.min.x) && is_mult_16(b.max.x));
            assert!(is_mult_16(b.min.y) && is_mult_16(b.max.y));
            assert!((b.min.z - 64.0).abs() < 1e-6);
            assert!((b.max.z - (64.0 + tmpl.default_size_hu[2])).abs() < 1e-6);
        } else {
            assert!(ent.blocks.is_empty(), "{}", tmpl.classname);
            let o = ent.origin().unwrap();
            assert!((o.z - (64.0 + tmpl.ground_offset_hu)).abs() < 1e-6);
            assert_eq!(
                ent.properties.get("angles").map(String::as_str),
                Some("0 0.0 0")
            );
        }
        h = next_h;
    }

    let bad = Command::PlaceEmpiresTemplate {
        classname: "emp_nonexistent_foo".to_string(),
        origin: PositionSpec::absolute(0.0, 0.0, 0.0),
        yaw_deg: 0.0,
        with_mine_restrict: true,
    };
    assert!(matches!(
        h.apply(&[bad]),
        Err(CommandError::InvalidArgument {
            command: "place_empires_template",
            ..
        })
    ));
    let nan_yaw = Command::PlaceEmpiresTemplate {
        classname: "emp_info_params".to_string(),
        origin: PositionSpec::absolute(0.0, 0.0, 0.0),
        yaw_deg: f64::NAN,
        with_mine_restrict: true,
    };
    assert!(matches!(
        h.apply(&[nan_yaw]),
        Err(CommandError::InvalidArgument {
            command: "place_empires_template",
            ..
        })
    ));
}

#[test]
fn place_vehicle_factory_spawns_snapped_mine_restrict_atomically() {
    let h0 = History::new(Map::new());
    let cmd = Command::PlaceEmpiresTemplate {
        classname: "emp_building_nf_vehiclefactory".to_string(),
        origin: PositionSpec::absolute(1024.0, 2048.0, 128.0),
        yaw_deg: 90.0,
        with_mine_restrict: true,
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &cmd);
    assert_eq!(out.created_ids.len(), 2);
    let vf = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == out.created_ids[0])
        .unwrap();
    let mr = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == out.created_ids[1])
        .unwrap();
    assert_eq!(vf.classname, "emp_building_nf_vehiclefactory");
    assert_eq!(
        vf.properties.get("angles").map(String::as_str),
        Some("0 90.0 0")
    );
    assert_eq!(mr.classname, "emp_mine_restrict");
    assert_eq!(mr.blocks.len(), 1);
    assert!(
        mr.blocks[0]
            .faces
            .iter()
            .all(|f| f.material == "TOOLS/TOOLSNODRAW")
    );
    let b = mr.blocks[0].bounds().unwrap();
    let center = (b.min + b.max) * 0.5;
    assert!(is_mult_16(b.min.x) && is_mult_16(b.max.x));
    assert!(is_mult_16(b.min.y) && is_mult_16(b.max.y));
    assert!((center.x - 1024.0).abs() < 1e-6);
    assert!((center.y - (2048.0 + 416.0)).abs() < 1e-6);
    assert!((b.max.x - b.min.x - 384.0).abs() < 1e-6);
    assert!((b.max.y - b.min.y - 384.0).abs() < 1e-6);
    assert!((b.min.z - 128.0).abs() < 1e-6);
    assert!((b.max.z - 320.0).abs() < 1e-6);
}

#[test]
fn restrict_buildable_roofs_auto_and_explicit_clears_exploit() {
    let (map, roof_id) = map_with_elevated_roof();
    let ctx = CheckContext::default();
    assert!(!find_unrestricted_buildable_roofs(&map, &ctx).is_empty());

    let h0 = History::new(map);
    let auto_cmd = Command::RestrictBuildableRoofs {
        block_ids: Vec::new(),
        height_hu: 192.0,
    };
    let (h1, out) = check_roundtrip_undo_redo(&h0, &auto_cmd);
    assert_eq!(out.created_ids.len(), 1);
    let ent = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == out.created_ids[0])
        .unwrap();
    assert_eq!(ent.classname, "emp_comm_restrict");
    assert!(
        ent.blocks[0]
            .faces
            .iter()
            .all(|f| f.material == "TOOLS/TOOLSNODRAW")
    );
    let b = ent.blocks[0].bounds().unwrap();
    assert!(is_mult_16(b.min.x) && is_mult_16(b.max.x));
    assert!(is_mult_16(b.min.y) && is_mult_16(b.max.y));
    assert!(b.min.x <= -250.0 && b.max.x >= 250.0);
    assert!(b.min.y <= -250.0 && b.max.y >= 250.0);
    assert!((b.min.z - 192.0).abs() < 1e-6);
    assert!((b.max.z - 384.0).abs() < 1e-6);
    assert!(find_unrestricted_buildable_roofs(h1.map(), &ctx).is_empty());

    // Calling again skips the already-covered roof cleanly.
    let (_h2, out2) = check_roundtrip_undo_redo(&h1, &auto_cmd);
    assert!(out2.created_ids.is_empty());

    // A partial emp_comm_restrict covering only a corner must NOT suppress restricting the roof.
    let (mut partial_map, _) = map_with_elevated_roof();
    let corner_blk = Block::from_aabb(
        "b_corner_restrict",
        DVec3::new(-256.0, -256.0, 192.0),
        DVec3::new(-128.0, -128.0, 384.0),
        "TOOLS/TOOLSTRIGGER",
    )
    .unwrap();
    partial_map.entities.push(Entity::brush(
        "e_corner_restrict",
        "emp_comm_restrict",
        vec![corner_blk],
    ));
    assert!(!find_unrestricted_buildable_roofs(&partial_map, &ctx).is_empty());
    let (h_partial, out_partial) = check_roundtrip_undo_redo(&History::new(partial_map), &auto_cmd);
    assert_eq!(out_partial.created_ids.len(), 1);
    assert!(find_unrestricted_buildable_roofs(h_partial.map(), &ctx).is_empty());

    // Explicit target on fresh map wraps the requested block; unknown ID errors.
    let explicit = Command::RestrictBuildableRoofs {
        block_ids: vec![roof_id],
        height_hu: 40.0,
    };
    let (h_exp, out_exp) = check_roundtrip_undo_redo(&h0, &explicit);
    assert_eq!(out_exp.created_ids.len(), 1);
    let eb = h_exp
        .map()
        .entities
        .iter()
        .find(|e| e.id == out_exp.created_ids[0])
        .unwrap()
        .blocks[0]
        .bounds()
        .unwrap();
    assert!((eb.max.z - eb.min.z - 64.0).abs() < 1e-6);
    assert!(find_unrestricted_buildable_roofs(h_exp.map(), &ctx).is_empty());

    let missing = Command::RestrictBuildableRoofs {
        block_ids: vec!["no_such_block".to_string()],
        height_hu: 192.0,
    };
    assert!(matches!(
        h0.apply(&[missing]),
        Err(CommandError::TargetNotFound { .. })
    ));
    let low_h = Command::RestrictBuildableRoofs {
        block_ids: Vec::new(),
        height_hu: 16.0,
    };
    assert!(matches!(
        h0.apply(&[low_h]),
        Err(CommandError::InvalidArgument {
            command: "restrict_buildable_roofs",
            ..
        })
    ));
}

#[test]
fn sync_biome_camo_skin_creates_updates_and_validates() {
    let h0 = History::new(Map::new());
    let snow = camo_skin_for_biome(BiomeDressingKind::Alpine);
    assert_eq!(snow, EmpiresCamoSkin::Snow);
    let create_cmd = Command::SyncBiomeCamoSkin { skin: snow.as_u8() };
    let (h1, out1) = check_roundtrip_undo_redo(&h0, &create_cmd);
    assert_eq!(out1.created_ids.len(), 1);
    assert!(out1.modified_ids.is_empty());
    let p1 = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == out1.created_ids[0])
        .unwrap();
    assert_eq!(p1.classname, "emp_info_params");
    assert_eq!(
        p1.properties.get("origin").map(String::as_str),
        Some("0 0 128")
    );
    assert_eq!(p1.properties.get("Skin").map(String::as_str), Some("2"));

    let update_cmd = Command::SyncBiomeCamoSkin {
        skin: camo_skin_for_biome(BiomeDressingKind::Mesa).as_u8(),
    };
    let (h2, out2) = check_roundtrip_undo_redo(&h1, &update_cmd);
    assert!(out2.created_ids.is_empty());
    assert_eq!(out2.modified_ids, vec![out1.created_ids[0].clone()]);
    let p2 = h2
        .map()
        .entities
        .iter()
        .find(|e| e.id == out1.created_ids[0])
        .unwrap();
    assert_eq!(p2.properties.get("Skin").map(String::as_str), Some("3"));

    assert!(matches!(
        h2.apply(&[Command::SyncBiomeCamoSkin { skin: 7 }]),
        Err(CommandError::InvalidArgument {
            command: "sync_biome_camo_skin",
            ..
        })
    ));
}
