//! Unit/integration tests for Phase 7 Paket 7.1b `omni-commands`:
//! `BakeBrushesToProp`, `UnbakePropToBrushes`, and `ApplyScaledPropBake` (+ Undo/Redo + JSON).

use std::collections::BTreeMap;

use omni_commands::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, BlockSpec, Command, History,
    PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_SHA256_KEY, PositionSpec,
    PropperCollisionMode, SCALE_CACHE_KEY_PROP, SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY,
    UnbakePropToBrushesCmd, build_propper_backup, derive_propper_asset_id, propper_model_path,
};

fn box_spec(min: [f64; 3], max: [f64; 3], mat: &str) -> BlockSpec {
    BlockSpec::Box {
        origin: PositionSpec::absolute(min[0], min[1], min[2]),
        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        material: Some(mat.to_owned()),
    }
}

fn map_bounds(h: &History) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for blk in &h.map().blocks {
        let aabb = blk.reconstruct().unwrap().bounds;
        for a in 0..3 {
            bmin[a] = bmin[a].min(aabb.min[a]);
            bmax[a] = bmax[a].max(aabb.max[a]);
        }
    }
    (bmin, bmax)
}

#[test]
fn bake_move_rotate_unbake_and_undo_redo_roundtrip() {
    let h = History::new(omni_map::Map::new());
    let (h, out) = h
        .apply(&[
            Command::Block {
                name: Some("arch_left".to_owned()),
                shape: box_spec([-192.0, -64.0, 0.0], [-128.0, 64.0, 192.0], "concrete/wall"),
            },
            Command::Object {
                name: Some("detail_top".to_owned()),
                classname: "func_detail".to_owned(),
                origin: None,
                properties: BTreeMap::new(),
                blocks: vec![box_spec(
                    [-192.0, -64.0, 192.0],
                    [192.0, 64.0, 256.0],
                    "concrete/wall",
                )],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Block {
                name: Some("arch_right".to_owned()),
                shape: box_spec([128.0, -64.0, 0.0], [192.0, 64.0, 192.0], "concrete/wall"),
            },
        ])
        .unwrap();
    let left_id = out.created_ids[0].clone();
    let detail_ent_id = out.created_ids[1].clone();
    let top_blk_id = h
        .map()
        .entities
        .iter()
        .find(|e| e.id == detail_ent_id)
        .unwrap()
        .blocks[0]
        .id
        .clone();
    let right_id = out.created_ids[2].clone();

    let src_blocks: Vec<&omni_map::Block> = h
        .map()
        .blocks
        .iter()
        .chain(h.map().entities.iter().flat_map(|e| e.blocks.iter()))
        .collect();
    assert_eq!(src_blocks.len(), 3);

    let sha = "abcdef0123456789abcdef0123456789";
    let prop_id = derive_propper_asset_id("bridge_arch", sha);
    let model_path = propper_model_path(&prop_id).unwrap();
    let backup = build_propper_backup(
        &prop_id,
        &model_path,
        "concrete",
        PropperCollisionMode::PerBrushConvexHulls,
        &src_blocks,
    )
    .unwrap();

    let bake_cmd = Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
        block_ids: vec![left_id, top_blk_id, right_id],
        prop_id: prop_id.clone(),
        model_path: model_path.clone(),
        anchor_hu: backup.anchor_hu,
        solid: true,
        source_sha256: sha.to_owned(),
    }));
    // Verify serde JSON roundtrip for the new command variant.
    let decoded: Command =
        serde_json::from_str(&serde_json::to_string(&bake_cmd).unwrap()).unwrap();
    assert_eq!(decoded, bake_cmd);

    let (h, bake_out) = h.apply(&[bake_cmd]).unwrap();
    assert_eq!(bake_out.created_ids, vec!["propper_001".to_owned()]);
    assert!(h.map().blocks.is_empty(), "all worldspawn blocks removed");
    assert_eq!(
        h.map().entities.len(),
        1,
        "emptied func_detail brush entity must be dropped"
    );
    let ent = &h.map().entities[0];
    assert_eq!(ent.classname, "prop_static");
    assert_eq!(ent.properties.get("model").unwrap(), &model_path);
    assert_eq!(ent.properties.get("solid").unwrap(), "6");
    assert_eq!(ent.properties.get(PROPPER_ID_KEY).unwrap(), &prop_id);
    assert_eq!(ent.properties.get(PROPPER_BRUSH_COUNT_KEY).unwrap(), "3");
    assert_eq!(ent.properties.get(PROPPER_SHA256_KEY).unwrap(), sha);

    // Move +256 along X and rotate yaw=90 degrees around Z.
    let (h, _) = h
        .apply(&[Command::Set {
            target: "propper_001".to_owned(),
            properties: BTreeMap::from([
                ("origin".to_owned(), "256 0 0".to_owned()),
                ("angles".to_owned(), "0 90 0".to_owned()),
            ]),
            remove: Vec::new(),
        }])
        .unwrap();

    let unbake_cmd = Command::UnbakePropToBrushes(Box::new(UnbakePropToBrushesCmd {
        entity_id: "propper_001".to_owned(),
        backup,
    }));
    let decoded_u: Command =
        serde_json::from_str(&serde_json::to_string(&unbake_cmd).unwrap()).unwrap();
    assert_eq!(decoded_u, unbake_cmd);

    let (h, unbake_out) = h.apply(&[unbake_cmd]).unwrap();
    assert_eq!(unbake_out.created_ids.len(), 3);
    assert!(h.map().entities.is_empty(), "prop_static removed on unbake");
    assert_eq!(h.map().blocks.len(), 3);

    // Original local bounds [-192..192, -64..64, 0..256] rotated +90 deg Z and shifted +256 X
    // become [256-64..256+64, -192..192, 0..256] = [192..320, -192..192, 0..256].
    let (bmin, bmax) = map_bounds(&h);
    let exp_min = [192.0, -192.0, 0.0];
    let exp_max = [320.0, 192.0, 256.0];
    for a in 0..3 {
        assert!(
            (bmin[a] - exp_min[a]).abs() < 1e-4,
            "bmin[{a}]={} != {}",
            bmin[a],
            exp_min[a]
        );
        assert!(
            (bmax[a] - exp_max[a]).abs() < 1e-4,
            "bmax[{a}]={} != {}",
            bmax[a],
            exp_max[a]
        );
    }

    // Full Undo/Redo roundtrip: Undo unbake -> Undo move -> Undo bake -> Redo all 3.
    let (h, _) = h.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert!(h.map().blocks.is_empty());
    assert_eq!(h.map().entities.len(), 1);
    assert_eq!(h.map().entities[0].id, "propper_001");

    let (h, _) = h.apply(&[Command::Undo { steps: 2 }]).unwrap();
    assert_eq!(h.map().blocks.len(), 2);
    assert_eq!(h.map().entities.len(), 1);
    assert_eq!(h.map().entities[0].classname, "func_detail");

    let (h, _) = h.apply(&[Command::Redo { steps: 3 }]).unwrap();
    assert!(h.map().entities.is_empty());
    assert_eq!(h.map().blocks.len(), 3);
}

#[test]
fn apply_scaled_prop_bake_rescale_foliage_nonsolid_and_reset_to_one() {
    let h = History::new(omni_map::Map::new());
    let (h, out) = h
        .apply(&[
            Command::Object {
                name: Some("tree_a".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
                properties: BTreeMap::from([
                    (
                        "model".to_owned(),
                        "models/props_foliage/oak.mdl".to_owned(),
                    ),
                    ("ModelScale".to_owned(), "1.25".to_owned()),
                    ("UniformScale".to_owned(), "1.25".to_owned()),
                    ("solid".to_owned(), "6".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("tree_b".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(128.0, 0.0, 0.0)),
                properties: BTreeMap::from([
                    (
                        "model".to_owned(),
                        "models/props_foliage/oak.mdl".to_owned(),
                    ),
                    ("modelscale".to_owned(), "1.25".to_owned()),
                    ("solid".to_owned(), "6".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let id_a = out.created_ids[0].clone();
    let id_b = out.created_ids[1].clone();

    let canonical = "models/props_foliage/oak.mdl";
    let baked_125 = "models/mapire_scaled/sp_oak_s125_0123456789.mdl";
    let baked_175 = "models/mapire_scaled/sp_oak_s175_fedcba9876.mdl";

    let cmd_125 = Command::ApplyScaledPropBake(Box::new(ApplyScaledPropBakeCmd {
        entity_ids: vec![id_a.clone(), id_b.clone()],
        source_model: canonical.to_owned(),
        baked_model: baked_125.to_owned(),
        scale: 1.25,
        cache_key: "0123456789ABCDEF".to_owned(),
        is_foliage: true,
        has_phy: false,
    }));
    let decoded: Command = serde_json::from_str(&serde_json::to_string(&cmd_125).unwrap()).unwrap();
    assert_eq!(decoded, cmd_125);

    let (h, mod_out) = h.apply(&[cmd_125]).unwrap();
    assert_eq!(mod_out.modified_ids.len(), 2);
    for ent in &h.map().entities {
        assert_eq!(ent.properties.get("model").unwrap(), baked_125);
        assert!(
            !ent.properties
                .keys()
                .any(|k| k.eq_ignore_ascii_case("modelscale")
                    || k.eq_ignore_ascii_case("uniformscale")),
            "modelscale/uniformscale must be stripped"
        );
        assert_eq!(
            ent.properties.get(SCALE_SOURCE_MODEL_KEY).unwrap(),
            canonical
        );
        assert_eq!(ent.properties.get(SCALE_FACTOR_KEY).unwrap(), "1.25");
        assert_eq!(
            ent.properties.get(SCALE_CACHE_KEY_PROP).unwrap(),
            "0123456789abcdef"
        );
        assert_eq!(ent.properties.get("solid").unwrap(), "0");
        assert_eq!(ent.properties.get("disableselfshadowing").unwrap(), "1");
        assert_eq!(ent.properties.get("ignorenormals").unwrap(), "1");
    }

    // Re-scale 1.25 -> 1.75 passing baked_125 as source_model: MUST keep lossless canonical original!
    let (h, _) = h
        .apply(&[Command::ApplyScaledPropBake(Box::new(
            ApplyScaledPropBakeCmd {
                entity_ids: vec![id_a.clone()],
                source_model: baked_125.to_owned(),
                baked_model: baked_175.to_owned(),
                scale: 1.75,
                cache_key: "fedcba9876543210".to_owned(),
                is_foliage: true,
                has_phy: true,
            },
        ))])
        .unwrap();
    let ent_a = h.map().entities.iter().find(|e| e.id == id_a).unwrap();
    assert_eq!(ent_a.properties.get("model").unwrap(), baked_175);
    assert_eq!(
        ent_a.properties.get(SCALE_SOURCE_MODEL_KEY).unwrap(),
        canonical,
        "must preserve original 1:1 source model across repeated re-scales"
    );
    assert_eq!(ent_a.properties.get(SCALE_FACTOR_KEY).unwrap(), "1.75");
    assert_eq!(ent_a.properties.get("solid").unwrap(), "6");

    // Reset back to 1.00: restores canonical model and removes _omni_scale_* metadata.
    let (h, _) = h
        .apply(&[Command::ApplyScaledPropBake(Box::new(
            ApplyScaledPropBakeCmd {
                entity_ids: vec![id_a.clone()],
                source_model: canonical.to_owned(),
                baked_model: String::new(),
                scale: 1.0,
                cache_key: String::new(),
                is_foliage: false,
                has_phy: true,
            },
        ))])
        .unwrap();
    let ent_a = h.map().entities.iter().find(|e| e.id == id_a).unwrap();
    assert_eq!(ent_a.properties.get("model").unwrap(), canonical);
    assert!(!ent_a.properties.contains_key(SCALE_SOURCE_MODEL_KEY));
    assert!(!ent_a.properties.contains_key(SCALE_FACTOR_KEY));
    assert!(!ent_a.properties.contains_key(SCALE_CACHE_KEY_PROP));
    assert_eq!(ent_a.properties.get("solid").unwrap(), "6");

    // Undo reset -> 1.75, Undo 1.75 -> 1.25, Redo 1.75 -> back to 1.75.
    let model_of = |hist: &History| {
        hist.map()
            .entities
            .iter()
            .find(|e| e.id == id_a)
            .unwrap()
            .properties
            .get("model")
            .unwrap()
            .clone()
    };
    let (h, _) = h.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(model_of(&h), baked_175);
    let (h, _) = h.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(model_of(&h), baked_125);
    let (h, _) = h.apply(&[Command::Redo { steps: 1 }]).unwrap();
    assert_eq!(model_of(&h), baked_175);
}

#[test]
fn validation_rejects_invalid_bake_and_scale_payloads() {
    let h = History::new(omni_map::Map::new());
    let err = h
        .apply(&[Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
            block_ids: Vec::new(),
            prop_id: "arch_a1b2c3".to_owned(),
            model_path: "models/omni_propper/arch_a1b2c3/arch_a1b2c3.mdl".to_owned(),
            anchor_hu: [0.0; 3],
            solid: true,
            source_sha256: String::new(),
        }))])
        .unwrap_err();
    assert!(err.to_string().contains("block_ids"));

    let err2 = h
        .apply(&[Command::ApplyScaledPropBake(Box::new(
            ApplyScaledPropBakeCmd {
                entity_ids: vec!["missing".to_owned()],
                source_model: "models/props/foo.mdl".to_owned(),
                baked_model: "models/mapire_scaled/sp_foo_s125_0123456789.mdl".to_owned(),
                scale: 99.0,
                cache_key: String::new(),
                is_foliage: false,
                has_phy: true,
            },
        ))])
        .unwrap_err();
    assert!(err2.to_string().contains("range"));
}

#[test]
fn bake_rejects_displacements_and_unbake_checks_id_and_dedups_names() {
    // 1) Displacement block must be rejected before mutating the map.
    let h = History::new(omni_map::Map::new());
    let (h, out) = h
        .apply(&[Command::Block {
            name: Some("disp_ground".to_owned()),
            shape: box_spec([0.0, 0.0, -64.0], [256.0, 256.0, 0.0], "nature/grass"),
        }])
        .unwrap();
    let disp_id = out.created_ids[0].clone();
    let (h, _) = h
        .apply(&[Command::CreateDisplacement {
            targets: vec![disp_id.clone()],
            face_indices: Vec::new(),
            power: 2,
        }])
        .unwrap();
    let sha = "1234567890abcdef1234567890abcdef";
    let prop_id = derive_propper_asset_id("disp_prop", sha);
    let model_path = propper_model_path(&prop_id).unwrap();
    let disp_err = h
        .apply(&[Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
            block_ids: vec![disp_id.clone()],
            prop_id: prop_id.clone(),
            model_path: model_path.clone(),
            anchor_hu: [128.0, 128.0, -64.0],
            solid: true,
            source_sha256: sha.to_owned(),
        }))])
        .unwrap_err();
    assert!(
        disp_err.to_string().contains("displacement"),
        "expected displacement error, got: {disp_err}"
    );
    assert_eq!(h.map().blocks.len(), 1);
    assert!(h.map().entities.is_empty());

    // 2) Duplicate-name clearing on unbake + `_omni_propper_id` mismatch rejection.
    let h = History::new(omni_map::Map::new());
    let (h, out) = h
        .apply(&[Command::Block {
            name: Some("dup_pier".to_owned()),
            shape: box_spec([0.0, 0.0, 0.0], [64.0, 64.0, 128.0], "concrete/wall"),
        }])
        .unwrap();
    let pier_id = out.created_ids[0].clone();
    let pier_blk = h.map().blocks[0].clone();
    let backup = build_propper_backup(
        &prop_id,
        &model_path,
        "concrete",
        PropperCollisionMode::PerBrushConvexHulls,
        &[&pier_blk],
    )
    .unwrap();
    let (h, _) = h
        .apply(&[Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
            block_ids: vec![pier_id],
            prop_id: prop_id.clone(),
            model_path: model_path.clone(),
            anchor_hu: backup.anchor_hu,
            solid: true,
            source_sha256: sha.to_owned(),
        }))])
        .unwrap();

    // Place an unrelated plain prop_static and a second propper prop_static with a different ID.
    let (h, out) = h
        .apply(&[
            Command::Object {
                name: Some("plain_prop".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
                properties: BTreeMap::from([(
                    "model".to_owned(),
                    "models/props_c17/oildrum001.mdl".to_owned(),
                )]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("other_propper".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(64.0, 0.0, 0.0)),
                properties: BTreeMap::from([
                    (
                        "model".to_owned(),
                        "models/omni_propper/other_a1b2c3/other_a1b2c3.mdl".to_owned(),
                    ),
                    (PROPPER_ID_KEY.to_owned(), "other_a1b2c3".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    for wrong_id in &out.created_ids {
        let err = h
            .apply(&[Command::UnbakePropToBrushes(Box::new(
                UnbakePropToBrushesCmd {
                    entity_id: wrong_id.clone(),
                    backup: backup.clone(),
                },
            ))])
            .unwrap_err();
        assert!(
            err.to_string().contains(PROPPER_ID_KEY),
            "expected {PROPPER_ID_KEY} mismatch error, got: {err}"
        );
    }
    assert_eq!(h.map().entities.len(), 3);

    // Create a worldspawn block reusing "dup_pier", then unbake propper_001.
    let (h, out) = h
        .apply(&[Command::Block {
            name: Some("dup_pier".to_owned()),
            shape: box_spec([256.0, 0.0, 0.0], [320.0, 64.0, 128.0], "concrete/wall"),
        }])
        .unwrap();
    let existing_id = out.created_ids[0].clone();
    let (h, unbake_out) = h
        .apply(&[Command::UnbakePropToBrushes(Box::new(
            UnbakePropToBrushesCmd {
                entity_id: "propper_001".to_owned(),
                backup,
            },
        ))])
        .unwrap();
    assert_eq!(unbake_out.created_ids.len(), 1);
    let restored_id = &unbake_out.created_ids[0];
    let existing_blk = h.map().blocks.iter().find(|b| b.id == existing_id).unwrap();
    let restored_blk = h
        .map()
        .blocks
        .iter()
        .find(|b| &b.id == restored_id)
        .unwrap();
    assert_eq!(existing_blk.name.as_deref(), Some("dup_pier"));
    assert_eq!(
        restored_blk.name, None,
        "colliding restored block name must be cleared on unbake"
    );
}
