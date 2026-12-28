//! Comprehensive session & engine integration tests for all 15 `Command::OptimizeMap` ops,
//! Live VIS X-Ray, puncture detection, guardian checks, 1-step Undo exact hash restore, and VMF roundtrip.

use std::collections::BTreeMap;

use omni_session::{
    BlockSpec, Command, LightmapQualityPreset, OptimizeMapCmd, OptimizeMapOp, PositionSpec,
    Session, StarterOptions, VisBuildMode, VisPassConfig, audit_map_optimization,
    block_has_displacement, canonical_map_hash, compute_live_vis_xray, detect_poking_vis_cores,
    is_choke_hint_block, is_vis_core_block, sample_displacement_height_at,
};

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).expect("spec")).expect("starter")
}

fn opt_cmd(op: OptimizeMapOp) -> Command {
    Command::OptimizeMap(Box::new(OptimizeMapCmd { op }))
}

#[test]
fn vis_modes_manual_polygon_choke_curtain_snap_and_live_xray_work() {
    let mut sess = starter("canyon:small");
    sess.apply(&[opt_cmd(OptimizeMapOp::ClearVisHelpers {
        include_manual: true,
    })])
    .expect("clear vis");

    let cfg = VisPassConfig {
        mode: VisBuildMode::Auto,
        include_auto_choke_hints: true,
        include_sector_visclusters: true,
        ..VisPassConfig::default()
    };
    sess.apply(&[opt_cmd(OptimizeMapOp::ApplyVisPass { config: cfg })])
        .expect("apply auto vis");

    let map = sess.map();
    let hint = map
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("vis_hint_plane"))
        .expect("vis_hint_plane");
    let bottom_face = hint
        .faces
        .iter()
        .find(|f| f.plane.normal.z < -0.9)
        .expect("-Z bottom face");
    assert_eq!(bottom_face.material, "TOOLS/TOOLSHINT");
    assert!(
        hint.faces
            .iter()
            .filter(|f| f.plane.normal.z >= -0.9)
            .all(|f| f.material == "TOOLS/TOOLSSKIP"),
        "non-bottom faces of horizontal vis_hint_plane must be TOOLSSKIP"
    );
    assert!(
        map.entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("func_viscluster")),
        "expected sectorized func_viscluster"
    );
    assert!(
        detect_poking_vis_cores(map, 16.0).is_empty(),
        "auto hill cores must never poke through terrain"
    );

    // Draw a manual hill polygon on a high-terrain region and verify ManualOnly preserves it.
    let mut best_xy = [0.0, 0.0];
    let mut best_z = f64::NEG_INFINITY;
    for ix in -18..=18 {
        for iy in -18..=18 {
            let x = f64::from(ix) * 256.0;
            let y = f64::from(iy) * 256.0;
            if let Some(z) = sample_displacement_height_at(&map.blocks, x, y, None)
                && z > best_z
            {
                best_z = z;
                best_xy = [x, y];
            }
        }
    }
    let poly = vec![
        [best_xy[0] - 192.0, best_xy[1] - 192.0],
        [best_xy[0] + 192.0, best_xy[1] - 192.0],
        [best_xy[0] + 192.0, best_xy[1] + 192.0],
        [best_xy[0] - 192.0, best_xy[1] + 192.0],
    ];
    let out = sess
        .apply(&[opt_cmd(OptimizeMapOp::ManualHillCorePolygon {
            points_xy: poly,
            cover_hu: 32.0,
            target_top_z: None,
        })])
        .expect("manual hill core");
    assert!(!out.created_ids.is_empty());
    let manual_id = out.created_ids[0].clone();

    // Raise manual core above terrain -> puncture detector flags it -> SnapHillCores fixes it!
    sess.apply(&[Command::Move {
        target: manual_id.clone(),
        delta: Some([0.0, 0.0, 1024.0]),
        to: None,
        texture_lock: false,
    }])
    .expect("lift core to force puncture");
    assert!(
        detect_poking_vis_cores(sess.map(), 16.0)
            .iter()
            .any(|(id, _)| id == &manual_id),
        "poking manual core must be detected"
    );
    sess.apply(&[opt_cmd(OptimizeMapOp::SnapHillCoresBelowTerrain {
        targets: vec![manual_id.clone()],
        cover_hu: 32.0,
        unify_and_cap_hint: true,
    })])
    .expect("snap below terrain");
    assert!(
        detect_poking_vis_cores(sess.map(), 16.0).is_empty(),
        "snapping cores must eliminate all punctures"
    );

    // Place a 2-click vertical valley hint curtain and verify Live VIS X-Ray responds.
    let xray_before = compute_live_vis_xray(sess.map(), [0.0, -768.0, 128.0], None);
    let choke_out = sess
        .apply(&[opt_cmd(OptimizeMapOp::PlaceVerticalHintCurtain {
            start_xy: [-1024.0, 0.0],
            end_xy: [1024.0, 0.0],
            plane_z_override: None,
        })])
        .expect("place vertical choke curtain");
    assert_eq!(choke_out.created_ids.len(), 1);
    let choke_blk = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.id == choke_out.created_ids[0])
        .expect("choke block");
    assert!(is_choke_hint_block(choke_blk));
    assert_eq!(
        choke_blk
            .faces
            .iter()
            .filter(|f| f.material == "TOOLS/TOOLSHINT")
            .count(),
        1,
        "vertical choke curtain must have exactly 1 TOOLSHINT broad face and 5 TOOLSSKIP"
    );
    let xray_after = compute_live_vis_xray(sess.map(), [0.0, -768.0, 128.0], None);
    assert!(
        xray_after.hidden_pct >= xray_before.hidden_pct,
        "vertical choke curtain must not decrease X-Ray occlusion ({:.1}% vs {:.1}%)",
        xray_after.hidden_pct,
        xray_before.hidden_pct
    );

    // Hybrid pass preserves manual cores and manual curtains.
    sess.apply(&[opt_cmd(OptimizeMapOp::ApplyVisPass {
        config: VisPassConfig {
            mode: VisBuildMode::Hybrid,
            ..VisPassConfig::default()
        },
    })])
    .expect("hybrid pass");
    assert!(
        sess.map().blocks.iter().any(is_choke_hint_block),
        "hybrid pass must retain manual choke curtain"
    );
    assert!(
        sess.map().blocks.iter().any(is_vis_core_block),
        "hybrid pass must retain hill cores"
    );
}

#[test]
fn culling_occluders_areaportalwindow_fades_unseen_and_materials_work() {
    let mut sess = Session::new_in_memory();
    let wall_out = sess
        .apply(&[
            Command::Block {
                name: Some("major_wall".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-512.0, -16.0, 0.0),
                    max: PositionSpec::absolute(512.0, 16.0, 256.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::Block {
                name: Some("flush_block".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-512.0, 16.0, 0.0),
                    max: PositionSpec::absolute(512.0, 64.0, 256.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::Block {
                name: Some("rare_box".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(256.0, 256.0, 0.0),
                    max: PositionSpec::absolute(320.0, 320.0, 64.0),
                    material: Some("CONCRETE/RARE_ONE_OFF".to_owned()),
                },
            },
            Command::Block {
                name: Some("door_opening".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-64.0, 512.0, 0.0),
                    max: PositionSpec::absolute(64.0, 528.0, 128.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::Object {
                name: Some("bad_occ".to_owned()),
                classname: "func_occluder".to_owned(),
                origin: None,
                properties: BTreeMap::from([("StartActive".to_owned(), "1".to_owned())]),
                blocks: vec![BlockSpec::Bounds {
                    min: PositionSpec::absolute(-128.0, -400.0, 0.0),
                    max: PositionSpec::absolute(128.0, -384.0, 192.0),
                    material: Some("TOOLS/TOOLSOCCLUDER".to_owned()),
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("build fixture");
    let wall_id = wall_out.created_ids[0].clone();
    let door_id = wall_out.created_ids[3].clone();

    // Guardian catches all-6-face occluder before fix; FixOccluderEdges resolves it cleanly.
    let before_chk = sess.run_checks();
    assert!(
        before_chk
            .findings
            .iter()
            .any(|f| f.code == "occluder_non_nodraw_edges")
    );
    sess.apply(&[opt_cmd(OptimizeMapOp::FixOccluderEdges)])
        .expect("fix occluder edges");
    let after_chk = sess.run_checks();
    assert!(
        !after_chk
            .findings
            .iter()
            .any(|f| f.code == "occluder_non_nodraw_edges")
    );

    // Embed occluder into selected wall.
    sess.apply(&[opt_cmd(OptimizeMapOp::EmbedOccluder {
        targets: vec![wall_id],
        auto_major_walls: false,
        max_auto: 1,
    })])
    .expect("embed occluder");
    assert_eq!(
        sess.map()
            .entities
            .iter()
            .filter(|e| e.classname == "func_occluder")
            .count(),
        2
    );

    // Convert door_opening into func_areaportalwindow + linked func_brush.
    sess.apply(&[opt_cmd(OptimizeMapOp::ConvertToAreaportalWindow {
        targets: vec![door_id],
        fade_start_hu: 1_200,
        fade_end_hu: 2_000,
    })])
    .expect("convert areaportalwindow");
    let apw = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_areaportalwindow")
        .expect("func_areaportalwindow");
    assert_eq!(
        apw.properties
            .iter()
            .find(|(k, _)| *k == "TranslucencyLimit")
            .map(|(_, v)| v.as_str()),
        Some("0")
    );
    assert_eq!(
        apw.properties
            .iter()
            .find(|(k, _)| *k == "portalversion")
            .map(|(_, v)| v.as_str()),
        Some("1")
    );

    // Strip unseen coplanar seam between major_wall and flush_block.
    let pre_nodraw = sess
        .map()
        .blocks
        .iter()
        .flat_map(|b| &b.faces)
        .filter(|f| f.material == "TOOLS/TOOLSNODRAW")
        .count();
    sess.apply(&[opt_cmd(OptimizeMapOp::StripUnseenFacesNodraw)])
        .expect("strip unseen");
    let post_nodraw = sess
        .map()
        .blocks
        .iter()
        .flat_map(|b| &b.faces)
        .filter(|f| f.material == "TOOLS/TOOLSNODRAW")
        .count();
    assert!(post_nodraw > pre_nodraw, "coplanar seam must become NODRAW");

    // Consolidate rare material into dominant same-folder CONCRETE material.
    sess.apply(&[opt_cmd(OptimizeMapOp::ConsolidateRareMaterials {
        max_uses: 6,
    })])
    .expect("consolidate rare materials");
    assert!(
        !sess
            .map()
            .blocks
            .iter()
            .flat_map(|b| &b.faces)
            .any(|f| f.material == "CONCRETE/RARE_ONE_OFF")
    );
}

#[test]
fn full_recommended_water_disp_lod_physics_diet_one_undo_and_vmf_roundtrip() {
    let mut sess = starter("canyon:small");
    // Add an oversized water brush buried under hills + a distant bush prop for physics diet.
    let b = sess
        .map()
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
        .reduce(|a, c| omni_session::Aabb {
            min: a.min.min(c.min),
            max: a.max.max(c.max),
        })
        .expect("disp bounds");
    let mut low_z = f64::INFINITY;
    for ix in -6_i32..=6 {
        for iy in -6_i32..=6 {
            if let Some(z) = sample_displacement_height_at(
                &sess.map().blocks,
                f64::from(ix) * 256.0,
                f64::from(iy) * 256.0,
                None,
            ) {
                low_z = low_z.min(z);
            }
        }
    }
    let water_z = low_z + 40.0;
    sess.apply(&[
        Command::Block {
            name: Some("giant_water".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(b.min.x, b.min.y, b.min.z - 64.0),
                max: PositionSpec::absolute(b.max.x, b.max.y, water_z),
                material: Some("NATURE/WATER_CANALS_WATER2".to_owned()),
            },
        },
        Command::Object {
            name: Some("outer_bush".to_owned()),
            classname: "prop_static".to_owned(),
            origin: Some(PositionSpec::absolute(
                b.max.x - 16.0,
                b.max.y - 16.0,
                water_z + 64.0,
            )),
            properties: BTreeMap::from([
                (
                    "model".to_owned(),
                    "models/props_foliage/bush_small01.mdl".to_owned(),
                ),
                ("solid".to_owned(), "6".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("add water and bush");

    let hash_before = canonical_map_hash(sess.map());
    let audit_before = audit_map_optimization(sess.map());
    assert!(audit_before.solid_diet_props >= 1);

    // 1-click FullRecommended executes atomically as 1 undo step.
    sess.apply(&[opt_cmd(OptimizeMapOp::FullRecommended {
        vis: VisPassConfig::default(),
        shore_margin_hu: 256.0,
        disp_flatness_tol_hu: 8.0,
        strip_outer_hull_coll: true,
        lightmap_preset: LightmapQualityPreset::Performance64p,
    })])
    .expect("full recommended");

    let bush = sess
        .map()
        .entities
        .iter()
        .find(|e| e.name.as_deref() == Some("outer_bush"))
        .expect("outer_bush");
    assert_eq!(
        bush.properties
            .iter()
            .find(|(k, _)| *k == "solid")
            .map(|(_, v)| v.as_str()),
        Some("0"),
        "bush must get solid=0 from PropPhysicsDiet"
    );
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control")),
        "TrimBuriedWater must ensure water_lod_control"
    );

    // VMF export -> import roundtrip preserves optimized map cleanly.
    let tmp = std::env::temp_dir().join("omni_opt_roundtrip_test.vmf");
    sess.export_vmf(&tmp).expect("export vmf");
    let imported = Session::import_vmf(&tmp).expect("import vmf");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        imported
            .map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"))
    );

    // Exact 1-step Undo restores canonical_map_hash byte-for-byte!
    sess.undo().expect("undo full recommended");
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
}

#[test]
fn audit_hardening_untrimmed_water_low_sky_blend_tunnel_and_rotated_occluder() {
    // 1. Small untrimmed water brush without water_lod_control must never panic during audit or trim.
    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::Block {
        name: Some("small_pond".to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(-128.0, -128.0, -32.0),
            max: PositionSpec::absolute(128.0, 128.0, 0.0),
            material: Some("NATURE/WATER_CANALS_WATER2".to_owned()),
        },
    }])
    .expect("small pond");
    let audit = audit_map_optimization(sess.map());
    assert!(audit.trimmable_water_ids.is_empty());
    sess.apply(&[opt_cmd(OptimizeMapOp::TrimBuriedWater {
        shore_margin_hu: 256.0,
    })])
    .expect("trim small pond ensures water_lod_control without panicking");
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"))
    );

    // 2. Blend material on a brush is never replaced onto non-displacements during consolidation.
    let mut mat_sess = Session::new_in_memory();
    for i in 0..3 {
        let x = f64::from(i) * 128.0;
        mat_sess
            .apply(&[Command::Block {
                name: Some(format!("blend_{i}")),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(x, 0.0, 0.0),
                    max: PositionSpec::absolute(x + 64.0, 64.0, 64.0),
                    material: Some("NATURE/BLENDGRASSROCK001A".to_owned()),
                },
            }])
            .expect("blend");
    }
    mat_sess
        .apply(&[Command::Block {
            name: Some("rare_nature".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(512.0, 0.0, 0.0),
                max: PositionSpec::absolute(576.0, 64.0, 64.0),
                material: Some("NATURE/DIRTFLOOR001A".to_owned()),
            },
        }])
        .expect("rare nature");
    mat_sess
        .apply(&[opt_cmd(OptimizeMapOp::ConsolidateRareMaterials {
            max_uses: 6,
        })])
        .expect("consolidate skips blend");
    assert!(
        mat_sess
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some("rare_nature"))
            .unwrap()
            .faces
            .iter()
            .all(|f| f.material == "NATURE/DIRTFLOOR001A"),
        "blend materials must never be chosen as dominant consolidation targets for regular brushes"
    );

    // 3. Horizontal slab occluder retains its 2 largest opposing faces after FixOccluderEdges.
    let mut occ_sess = Session::new_in_memory();
    occ_sess
        .apply(&[Command::Object {
            name: Some("flat_occ".to_owned()),
            classname: "func_occluder".to_owned(),
            origin: None,
            properties: BTreeMap::from([("StartActive".to_owned(), "1".to_owned())]),
            blocks: vec![BlockSpec::Bounds {
                min: PositionSpec::absolute(-256.0, -256.0, 0.0),
                max: PositionSpec::absolute(256.0, 256.0, 16.0),
                material: Some("TOOLS/TOOLSOCCLUDER".to_owned()),
            }],
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("flat occ");
    occ_sess
        .apply(&[opt_cmd(OptimizeMapOp::FixOccluderEdges)])
        .expect("fix horizontal occluder");
    let occ_ent = occ_sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_occluder")
        .unwrap();
    let kept = occ_ent.blocks[0]
        .faces
        .iter()
        .filter(|f| f.material.to_ascii_lowercase().contains("toolsoccluder"))
        .count();
    assert_eq!(kept, 2, "horizontal occluder must retain its 2 broad faces");
}
