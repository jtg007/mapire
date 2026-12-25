//! Integration tests for Phase 7 Paket 7.1a `omni-commands`:
//! `PlaceMprefab`, `ReplaceBlockoutWithMprefab`, and `HotReloadMprefab` (+ Undo/Redo + JSON).

use omni_commands::{
    BlockSpec, BlockoutSealerMode, Command, History, HotReloadMprefabCmd, MPREFAB_ID_KEY,
    MPREFAB_INST_KEY, MPREFAB_PATH_KEY, MPREFAB_ROLE_KEY, MPREFAB_ROLE_PLAYERCLIP_CORE,
    MPREFAB_ROLE_PROP, MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_VIS_SEALER, MPREFAB_ROLE_ZONE,
    MPREFAB_SCHEMA_VERSION, MPREFAB_SHA256_KEY, MprefabBoundsHu, MprefabCollisionMeta,
    MprefabManifest, MprefabVisBlocker, MprefabZone, PlaceMprefabCmd, PositionSpec,
    ReplaceBlockoutCmd, canonical_map_hash,
};
use omni_map::{Map, is_block_on_structural_grid};

fn sample_manifest(asset_id: &str, solid_count: u32, model_path: &str) -> MprefabManifest {
    MprefabManifest {
        schema_version: MPREFAB_SCHEMA_VERSION,
        asset_id: asset_id.to_owned(),
        kind: "prefab".to_owned(),
        scale: Default::default(),
        bounds_hu: MprefabBoundsHu {
            min: [-192.0, -64.0, 0.0],
            max: [192.0, 64.0, 256.0],
            size: [384.0, 128.0, 256.0],
        },
        ground_origin_hu: [0.0, 0.0, 0.0],
        model_path: model_path.to_owned(),
        surfaceprop: "concrete".to_owned(),
        geometry: Default::default(),
        collision: MprefabCollisionMeta {
            mode: if solid_count > 0 {
                "convex".to_owned()
            } else {
                "nonsolid".to_owned()
            },
            solid_count,
            auto_generated: false,
            phy_concave_flag: false,
            surfaceprop: "concrete".to_owned(),
        },
        materials: Vec::new(),
        pak_files: Vec::new(),
        vis_blockers: vec![MprefabVisBlocker {
            name: "core_vis".to_owned(),
            material: "tools/toolsnodraw".to_owned(),
            min_hu: [-128.0, -32.0, 0.0],
            max_hu: [128.0, 32.0, 192.0],
        }],
        zones: vec![MprefabZone {
            name: "no_build_roof".to_owned(),
            zone_type: "comm_restrict".to_owned(),
            min_hu: [-192.0, -64.0, 224.0],
            max_hu: [192.0, 64.0, 288.0],
            vertices_hu: Vec::new(),
        }],
        preview: None,
        source_sha256: None,
    }
}

fn block_cmd(name: &str, origin: [f64; 3], size: [f64; 3]) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(origin[0], origin[1], origin[2]),
            size,
            material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
        },
    }
}

#[test]
fn place_mprefab_assigns_deterministic_inst_ids_json_roundtrips_and_undoes() {
    let manifest = sample_manifest(
        "bunker_gate",
        3,
        "models/mapire_custom/bunker_gate/bunker_gate.mdl",
    );
    let cmd1 = Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
        manifest: manifest.clone(),
        source_sha256: "sha_v1".to_owned(),
        origin: [512.0, 256.0, 0.0],
        yaw_deg: 90.0,
        scale: 1.0,
        emit_vis_blockers: true,
        emit_zones: true,
        bundle_path_hint: "mprefabs/bunker_gate.mprefab".to_owned(),
    }));
    let json_text = serde_json::to_string(&cmd1).unwrap();
    let decoded: Command = serde_json::from_str(&json_text).unwrap();
    assert_eq!(decoded, cmd1);

    let h0 = History::new(Map::new());
    let base_hash = canonical_map_hash(h0.map());

    let (h1, out1) = h0.apply(&[cmd1]).unwrap();
    assert_eq!(out1.created_ids[0], "mp_001");
    let prop = h1.map().entities.iter().find(|e| e.id == "mp_001").unwrap();
    assert_eq!(prop.classname, "prop_static");
    assert_eq!(
        prop.properties.get(MPREFAB_ID_KEY).map(String::as_str),
        Some("bunker_gate")
    );
    assert_eq!(
        prop.properties.get(MPREFAB_INST_KEY).map(String::as_str),
        Some("mp_001")
    );
    assert_eq!(
        prop.properties.get(MPREFAB_ROLE_KEY).map(String::as_str),
        Some(MPREFAB_ROLE_PROP)
    );
    assert_eq!(
        prop.properties.get(MPREFAB_SHA256_KEY).map(String::as_str),
        Some("sha_v1")
    );
    assert_eq!(prop.properties.get("solid").map(String::as_str), Some("6"));
    assert_eq!(h1.map().blocks.len(), 1);
    assert_eq!(
        h1.map().blocks[0]
            .editor_meta
            .as_ref()
            .unwrap()
            .extra_properties
            .get(MPREFAB_ROLE_KEY)
            .map(String::as_str),
        Some(MPREFAB_ROLE_VIS_BLOCKER)
    );
    assert!(is_block_on_structural_grid(&h1.map().blocks[0], 16));
    assert_eq!(
        h1.map()
            .entities
            .iter()
            .filter(|e| e.properties.get(MPREFAB_ROLE_KEY).map(String::as_str)
                == Some(MPREFAB_ROLE_ZONE))
            .count(),
        1
    );

    let (h2, out2) = h1
        .apply(&[Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
            manifest,
            source_sha256: "sha_v1".to_owned(),
            origin: [1024.0, 256.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
            emit_vis_blockers: false,
            emit_zones: false,
            bundle_path_hint: String::new(),
        }))])
        .unwrap();
    assert_eq!(out2.created_ids[0], "mp_002");

    let (h_undo, _) = h2.apply(&[Command::Undo { steps: 2 }]).unwrap();
    assert_eq!(canonical_map_hash(h_undo.map()), base_hash);
    let (h_redo, _) = h_undo.apply(&[Command::Redo { steps: 2 }]).unwrap();
    assert_eq!(
        canonical_map_hash(h_redo.map()),
        canonical_map_hash(h2.map())
    );
}

#[test]
fn replace_blockout_doorway_preserves_opening_in_vis_and_playerclip_modes_and_undoes() {
    let manifest = sample_manifest(
        "door_portal",
        3,
        "models/mapire_custom/door_portal/door_portal.mdl",
    );
    let h0 = History::new(Map::new());
    // 3-brush doorway: left pillar, right pillar, lintel (opening X in [64, 192], Z in [0, 128]).
    let (h1, created) = h0
        .apply(&[
            block_cmd("left", [0.0, 0.0, 0.0], [64.0, 64.0, 192.0]),
            block_cmd("right", [192.0, 0.0, 0.0], [64.0, 64.0, 192.0]),
            block_cmd("lintel", [64.0, 0.0, 128.0], [128.0, 64.0, 64.0]),
        ])
        .unwrap();
    let orig_ids = created.created_ids;
    let orig_hash = canonical_map_hash(h1.map());

    // WorldspawnVisNodraw mode: 3 separate inset 16-HU sealers, doorway opening clear, no dup vis_blocker!
    let (h_vis, out_vis) = h1
        .apply(&[Command::ReplaceBlockoutWithMprefab(Box::new(
            ReplaceBlockoutCmd {
                block_ids: orig_ids.clone(),
                manifest: manifest.clone(),
                source_sha256: "sha_d1".to_owned(),
                mode: BlockoutSealerMode::WorldspawnVisNodraw,
                inset_hu: 16.0,
                yaw_deg: 0.0,
                scale: 1.0,
                emit_zones: true,
                bundle_path_hint: "mprefabs/door_portal.mprefab".to_owned(),
                anchor_override: None,
            },
        ))])
        .unwrap();
    assert_eq!(out_vis.deleted_ids.len(), 3);
    assert_eq!(h_vis.map().blocks.len(), 3);
    for blk in &h_vis.map().blocks {
        assert!(is_block_on_structural_grid(blk, 16));
        assert!(
            blk.faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW"))
        );
        assert_eq!(
            blk.editor_meta
                .as_ref()
                .unwrap()
                .extra_properties
                .get(MPREFAB_ROLE_KEY)
                .map(String::as_str),
            Some(MPREFAB_ROLE_VIS_SEALER)
        );
        // Doorway center (128, 32, 64) must remain strictly outside every sealer solid.
        let bb = blk.bounds().unwrap();
        let inside_opening = bb.min.x < 128.0
            && 128.0 < bb.max.x
            && bb.min.y < 32.0
            && 32.0 < bb.max.y
            && bb.min.z < 64.0
            && 64.0 < bb.max.z;
        assert!(!inside_opening, "sealer blocked doorway center: {bb:?}");
    }
    let prop = h_vis
        .map()
        .entities
        .iter()
        .find(|e| e.id == "mp_001")
        .unwrap();
    assert_eq!(
        prop.properties.get("origin").map(String::as_str),
        Some("128 32 0")
    );

    // Undo restores the original 3 blockout brushes bit-identically.
    let (h_back, _) = h_vis.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(canonical_map_hash(h_back.map()), orig_hash);

    // PlayerclipCore mode wraps sealers into a `func_detail` `TOOLS/TOOLSPLAYERCLIP` entity.
    let (h_clip, _) = h1
        .apply(&[Command::ReplaceBlockoutWithMprefab(Box::new(
            ReplaceBlockoutCmd {
                block_ids: orig_ids.clone(),
                manifest: manifest.clone(),
                source_sha256: "sha_d1".to_owned(),
                mode: BlockoutSealerMode::PlayerclipCore,
                inset_hu: 16.0,
                yaw_deg: 0.0,
                scale: 1.0,
                emit_zones: false,
                bundle_path_hint: String::new(),
                anchor_override: Some([200.0, 40.0, 8.0]),
            },
        ))])
        .unwrap();
    let clip_ent = h_clip
        .map()
        .entities
        .iter()
        .find(|e| {
            e.classname == "func_detail"
                && e.properties.get(MPREFAB_ROLE_KEY).map(String::as_str)
                    == Some(MPREFAB_ROLE_PLAYERCLIP_CORE)
        })
        .expect("func_detail playerclip core");
    assert_eq!(clip_ent.blocks.len(), 3);
    assert!(clip_ent.blocks.iter().all(|b| {
        b.faces
            .iter()
            .all(|f| f.material == "TOOLS/TOOLSPLAYERCLIP")
    }));
    let prop_clip = h_clip
        .map()
        .entities
        .iter()
        .find(|e| e.id == "mp_001")
        .unwrap();
    assert_eq!(
        prop_clip.properties.get("origin").map(String::as_str),
        Some("200 40 8")
    );
    assert_eq!(
        h_clip
            .map()
            .entities
            .iter()
            .filter(|e| e.properties.get(MPREFAB_ROLE_KEY).map(String::as_str)
                == Some(MPREFAB_ROLE_ZONE))
            .count(),
        0
    );

    // RemoveBlockout mode cleans up empty brush entities too.
    let (h_tied, _) = h1
        .apply(&[Command::TieToEntity {
            targets: orig_ids.clone(),
            classname: "func_detail".to_owned(),
            name: Some("blockout_detail".to_owned()),
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap();
    let tied_hash = canonical_map_hash(h_tied.map());
    let (h_rm, _) = h_tied
        .apply(&[Command::ReplaceBlockoutWithMprefab(Box::new(
            ReplaceBlockoutCmd {
                block_ids: orig_ids,
                manifest,
                source_sha256: "sha_d1".to_owned(),
                mode: BlockoutSealerMode::RemoveBlockout,
                inset_hu: 16.0,
                yaw_deg: 0.0,
                scale: 1.0,
                emit_zones: false,
                bundle_path_hint: String::new(),
                anchor_override: None,
            },
        ))])
        .unwrap();
    assert!(
        !h_rm
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "func_detail")
    );
    let (h_rm_undo, _) = h_rm.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(canonical_map_hash(h_rm_undo.map()), tied_hash);
}

#[test]
fn hot_reload_updates_all_instances_preserves_blockout_sealers_and_undoes() {
    let v1 = sample_manifest(
        "watch_tower",
        2,
        "models/mapire_custom/watch_tower/watch_tower.mdl",
    );
    let mut v2 = sample_manifest(
        "watch_tower",
        0,
        "models/mapire_custom/watch_tower/watch_tower_v2.mdl",
    );
    v2.vis_blockers = vec![MprefabVisBlocker {
        name: "tall_vis".to_owned(),
        material: "tools/toolsnodraw".to_owned(),
        min_hu: [-64.0, -64.0, 0.0],
        max_hu: [64.0, 64.0, 256.0],
    }];

    let h0 = History::new(Map::new());
    let (h1, blk_out) = h0
        .apply(&[block_cmd(
            "tower_block",
            [1024.0, 0.0, 0.0],
            [128.0, 128.0, 256.0],
        )])
        .unwrap();
    let (h2, _) = h1
        .apply(&[
            Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
                manifest: v1.clone(),
                source_sha256: "sha_old".to_owned(),
                origin: [0.0, 0.0, 0.0],
                yaw_deg: 0.0,
                scale: 1.0,
                emit_vis_blockers: true,
                emit_zones: true,
                bundle_path_hint: "old.mprefab".to_owned(),
            })),
            Command::ReplaceBlockoutWithMprefab(Box::new(ReplaceBlockoutCmd {
                block_ids: blk_out.created_ids,
                manifest: v1,
                source_sha256: "sha_old".to_owned(),
                mode: BlockoutSealerMode::WorldspawnVisNodraw,
                inset_hu: 16.0,
                yaw_deg: 0.0,
                scale: 1.0,
                emit_zones: true,
                bundle_path_hint: "old.mprefab".to_owned(),
                anchor_override: None,
            })),
        ])
        .unwrap();
    let pre_reload_hash = canonical_map_hash(h2.map());

    let (h3, _) = h2
        .apply(&[Command::HotReloadMprefab(Box::new(HotReloadMprefabCmd {
            manifest: v2,
            new_source_sha256: "sha_new".to_owned(),
            bundle_path_hint: "new.mprefab".to_owned(),
            sync_vis_and_zones: true,
        }))])
        .unwrap();

    let props: Vec<_> = h3
        .map()
        .entities
        .iter()
        .filter(|e| {
            e.properties.get(MPREFAB_ROLE_KEY).map(String::as_str) == Some(MPREFAB_ROLE_PROP)
        })
        .collect();
    assert_eq!(props.len(), 2);
    for p in props {
        assert_eq!(
            p.properties.get("model").map(String::as_str),
            Some("models/mapire_custom/watch_tower/watch_tower_v2.mdl")
        );
        assert_eq!(p.properties.get("solid").map(String::as_str), Some("0"));
        assert_eq!(
            p.properties.get(MPREFAB_SHA256_KEY).map(String::as_str),
            Some("sha_new")
        );
        assert_eq!(
            p.properties.get(MPREFAB_PATH_KEY).map(String::as_str),
            Some("new.mprefab")
        );
    }

    // Opening-preserving blockout VIS sealer must survive untouched, and no duplicate vis_blocker
    // should be emitted on `mp_002`, while `mp_001`'s manifest vis_blocker IS refreshed.
    let sealers: Vec<_> = h3
        .map()
        .blocks
        .iter()
        .filter(|b| {
            b.editor_meta
                .as_ref()
                .and_then(|m| m.extra_properties.get(MPREFAB_ROLE_KEY))
                .map(String::as_str)
                == Some(MPREFAB_ROLE_VIS_SEALER)
        })
        .collect();
    assert_eq!(sealers.len(), 1);
    let vis_blockers: Vec<_> = h3
        .map()
        .blocks
        .iter()
        .filter(|b| {
            b.editor_meta
                .as_ref()
                .and_then(|m| m.extra_properties.get(MPREFAB_ROLE_KEY))
                .map(String::as_str)
                == Some(MPREFAB_ROLE_VIS_BLOCKER)
        })
        .collect();
    assert_eq!(vis_blockers.len(), 1);
    assert_eq!(vis_blockers[0].name.as_deref(), Some("tall_vis"));

    let (h_undo, _) = h3.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(canonical_map_hash(h_undo.map()), pre_reload_hash);
}

#[test]
fn hot_reload_respects_emit_vis_and_zones_opt_out_and_legacy_presence() {
    let v1 = sample_manifest(
        "optout_gate",
        2,
        "models/mapire_custom/optout_gate/optout_gate.mdl",
    );
    let mut v2 = v1.clone();
    v2.model_path = "models/mapire_custom/optout_gate/optout_gate_v2.mdl".to_owned();

    let h0 = History::new(Map::new());
    let (h1, _) = h0
        .apply(&[
            Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
                manifest: v1.clone(),
                source_sha256: "s1".to_owned(),
                origin: [0.0, 0.0, 0.0],
                yaw_deg: 0.0,
                scale: 1.0,
                emit_vis_blockers: false,
                emit_zones: false,
                bundle_path_hint: "a.mprefab".to_owned(),
            })),
            Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
                manifest: v1,
                source_sha256: "s1".to_owned(),
                origin: [512.0, 0.0, 0.0],
                yaw_deg: 0.0,
                scale: 1.0,
                emit_vis_blockers: false,
                emit_zones: true,
                bundle_path_hint: "a.mprefab".to_owned(),
            })),
        ])
        .unwrap();

    // Simulate a legacy entity without `_omni_mprefab_emit_*` keys on mp_002.
    let mut legacy_map = h1.map().clone();
    let mp2 = legacy_map
        .entities
        .iter_mut()
        .find(|e| e.id == "mp_002")
        .unwrap();
    mp2.properties.remove("_omni_mprefab_emit_vis");
    mp2.properties.remove("_omni_mprefab_emit_zones");
    let h_leg = History::new(legacy_map);

    let (h_reloaded, _) = h_leg
        .apply(&[Command::HotReloadMprefab(Box::new(HotReloadMprefabCmd {
            manifest: v2,
            new_source_sha256: "s2".to_owned(),
            bundle_path_hint: "b.mprefab".to_owned(),
            sync_vis_and_zones: true,
        }))])
        .unwrap();

    assert!(h_reloaded.map().blocks.is_empty());
    let zones: Vec<_> = h_reloaded
        .map()
        .entities
        .iter()
        .filter(|e| {
            e.properties.get(MPREFAB_ROLE_KEY).map(String::as_str) == Some(MPREFAB_ROLE_ZONE)
        })
        .collect();
    assert_eq!(zones.len(), 1);
    assert_eq!(
        zones[0]
            .properties
            .get(MPREFAB_INST_KEY)
            .map(String::as_str),
        Some("mp_002")
    );
}
