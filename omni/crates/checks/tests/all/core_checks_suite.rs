//! Core `omni-checks` integration tests (migrated from inline `src/lib.rs` tests).

use std::sync::Arc;

use glam::DVec3;
use omni_checks::{
    CheckCategory, CheckConfig, DEFAULT_STRUCTURAL_GRID_HU, Severity, SuggestedFix,
    normalize_structural_grid_hu, run_all_checks, run_all_checks_with_config,
};
use omni_map::{Block, DisplacementGrid, Entity, Face, IoConnection, Map, Plane};

fn make_clean_empires_starter() -> Map {
    let mut map = Map::new();
    let (h, t) = (3072.0, 64.0);
    let hull = [
        (
            "floor",
            DVec3::new(-h - t, -h - t, -t),
            DVec3::new(h + t, h + t, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        ),
        (
            "sky_top",
            DVec3::new(-h - t, -h - t, h),
            DVec3::new(h + t, h + t, h + t),
            "TOOLS/TOOLSSKYBOX",
        ),
        (
            "sky_w",
            DVec3::new(-h - t, -h, 0.0),
            DVec3::new(-h, h, h),
            "TOOLS/TOOLSSKYBOX",
        ),
        (
            "sky_e",
            DVec3::new(h, -h, 0.0),
            DVec3::new(h + t, h, h),
            "TOOLS/TOOLSSKYBOX",
        ),
        (
            "sky_s",
            DVec3::new(-h - t, -h - t, 0.0),
            DVec3::new(h + t, -h, h),
            "TOOLS/TOOLSSKYBOX",
        ),
        (
            "sky_n",
            DVec3::new(-h - t, h, 0.0),
            DVec3::new(h + t, h + t, h),
            "TOOLS/TOOLSSKYBOX",
        ),
    ];
    for (id, min, max, mat) in hull {
        let mut blk = Block::from_aabb(id, min, max, mat).unwrap();
        if id == "floor" {
            for face in &mut blk.faces {
                face.lightmap_scale = 64;
            }
        }
        map.blocks.push(blk);
    }
    map.entities
        .push(Entity::point("sun", "light_environment").with_property("origin", "0 0 768"));
    map.entities.push(
        Entity::point("fog", "env_fog_controller")
            .with_property("origin", "0 0 704")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", "65536")
            .with_property("fogstart", "4096")
            .with_property("fogend", "24576"),
    );
    map.entities.push(
        Entity::point("params", "emp_info_params")
            .with_property("origin", "0 0 640")
            .with_property("ImpReinf", "250")
            .with_property("NFReinf", "250")
            .with_property("ImpRes", "500")
            .with_property("NFRes", "500"),
    );
    map.entities.push(
        Entity::point("ov", "emp_info_map_overview")
            .with_property("origin", "0 0 800")
            .with_property("angles", "90 0 0"),
    );
    map.entities
        .push(Entity::point("be_cv", "emp_imp_commander").with_property("origin", "-512 0 64"));
    map.entities
        .push(Entity::point("nf_cv", "emp_nf_commander").with_property("origin", "512 0 64"));
    map.entities.push(
        Entity::point("be_rax", "emp_building_imp_barracks")
            .with_property("origin", "-640 256 16")
            .with_property("startBuilt", "1"),
    );
    map.entities.push(
        Entity::point("nf_rax", "emp_building_nf_barracks")
            .with_property("origin", "640 -256 16")
            .with_property("startBuilt", "1"),
    );
    map.entities.push(
        Entity::point("be_ref", "emp_building_imp_refinery")
            .with_property("origin", "-640 -256 16")
            .with_property("target", "r1")
            .with_property("startBuilt", "1"),
    );
    map.entities.push(
        Entity::point("nf_ref", "emp_building_nf_refinery")
            .with_property("origin", "640 256 16")
            .with_property("target", "r2")
            .with_property("startBuilt", "1"),
    );
    for (rid, pid, pos) in [("r1", "rp1", "-640 -256 10"), ("r2", "rp2", "640 256 10")] {
        let mut rp = Entity::point(rid, "emp_resource_point")
            .with_property("targetname", rid)
            .with_property("origin", pos);
        rp.connections.push(IoConnection {
            output: "OnDisable".to_owned(),
            target: pid.to_owned(),
            input: "InputDisable".to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        });
        rp.connections.push(IoConnection {
            output: "OnEnable".to_owned(),
            target: pid.to_owned(),
            input: "InputEnable".to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        });
        map.entities.push(rp);
        map.entities.push(
            Entity::point(pid, "emp_resource_point_prop")
                .with_property("targetname", pid)
                .with_property("origin", pos),
        );
    }
    for i in 0..4 {
        map.entities.push(
            Entity::point(format!("be_s{i}"), "emp_info_player_imp")
                .with_property("origin", format!("-512 {} 24", 160 + i * 64))
                .with_property("spawnEnabled", "1"),
        );
        map.entities.push(
            Entity::point(format!("nf_s{i}"), "emp_info_player_nf")
                .with_property("origin", format!("512 {} 24", -160 - i * 64))
                .with_property("spawnEnabled", "1"),
        );
    }
    map
}

#[test]
fn clean_starter_passes_with_zero_errors_and_high_vehicle_headroom() {
    let map = make_clean_empires_starter();
    let report = run_all_checks(&map);
    assert_eq!(report.error_count(), 0, "findings: {:#?}", report.findings);
    assert_eq!(
        report.warning_count(),
        0,
        "findings: {:#?}",
        report.findings
    );
    assert!(report.headroom.estimated_buildable_vehicles >= 185);
    assert!(report.summary_en().contains("64p"));
    assert!(report.summary_de().contains("64 Sp."));
}

#[test]
fn target_players_scaling_adjusts_edict_thresholds_and_clamps_to_64() {
    let map = make_clean_empires_starter();
    let r16 = run_all_checks_with_config(&map, &CheckConfig::with_target_players(16));
    let r32 = run_all_checks_with_config(&map, &CheckConfig::with_target_players(32));
    let r64 = run_all_checks_with_config(&map, &CheckConfig::with_target_players(64));
    let r_over = run_all_checks_with_config(&map, &CheckConfig::with_target_players(96));

    assert_eq!(r64.headroom.warn_static_edicts, 350);
    assert_eq!(r64.headroom.max_static_edicts, 600);
    assert_eq!(r_over.target_players, 64);
    assert_eq!(r_over.headroom, r64.headroom);
    assert!(r16.headroom.warn_static_edicts > r32.headroom.warn_static_edicts);
    assert!(r32.headroom.warn_static_edicts > r64.headroom.warn_static_edicts);
    assert!(r16.headroom.estimated_buildable_vehicles > r32.headroom.estimated_buildable_vehicles);
    assert!(r32.headroom.estimated_buildable_vehicles > r64.headroom.estimated_buildable_vehicles);
}

#[test]
fn detects_farz_trap_edict_overflow_and_banned_props() {
    let mut map = make_clean_empires_starter();
    for ent in &mut map.entities {
        if ent.classname == "env_fog_controller" {
            ent.properties.insert("farz".to_owned(), "-1".to_owned());
        }
    }
    map.entities.push(
        Entity::point("bad_tree", "prop_static")
            .with_property("origin", "0 0 16")
            .with_property("model", "models/props_foliage/lighttree04a.mdl"),
    );
    map.entities.push(
        Entity::point("bad_cliff", "prop_static")
            .with_property("origin", "64 0 16")
            .with_property("model", "models/props_wasteland/rockcliff_cluster01a.mdl")
            .with_property("skin", "0"),
    );
    for i in 0..610 {
        map.entities.push(
            Entity::point(format!("dyn_{i}"), "info_target").with_property("origin", "0 0 32"),
        );
    }

    let report = run_all_checks(&map);
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains(&"farz_non_positive_trap"));
    assert!(codes.contains(&"edicts_starve_vehicles"));
    assert!(codes.contains(&"banned_prop_models"));
    assert!(codes.contains(&"rockcliff_cluster_skin0"));
    assert_eq!(report.overall, Severity::Error);
}

#[test]
fn detects_vis_splitter_blocked_commander_unpaired_resource_and_asymmetry() {
    let mut map = make_clean_empires_starter();
    let mut wedge = Block::from_aabb(
        "angled_pillar",
        DVec3::new(-460.0, -32.0, 0.0),
        DVec3::new(-420.0, 32.0, 128.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    let cut = Plane::from_normal_distance(DVec3::new(1.0, 1.0, 0.0).normalize(), -320.0).unwrap();
    wedge.faces.push(Face::new(cut, "DEV/DEV_MEASUREWALL01A"));
    map.blocks.push(wedge);
    map.entities.push(
        Entity::point("r3_unpaired", "emp_resource_point").with_property("origin", "-500 -200 16"),
    );

    let report = run_all_checks(&map);
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains(&"vis_splitter_brushes"), "codes={codes:?}");
    assert!(
        codes.contains(&"commander_clearance_blocked"),
        "codes={codes:?}"
    );
    assert!(
        codes.contains(&"unpaired_resource_point"),
        "codes={codes:?}"
    );
    assert!(
        codes.contains(&"asymmetric_resource_distance"),
        "codes={codes:?}"
    );
}

#[test]
fn detects_invalid_empires_fgd_keys_and_unlinked_refinery() {
    let mut map = make_clean_empires_starter();
    for ent in &mut map.entities {
        match ent.classname.as_str() {
            "emp_info_params" => {
                ent.properties
                    .insert("num_tickets_imp".to_owned(), "250".to_owned());
            }
            "emp_info_player_imp" => {
                ent.properties.insert("enabled".to_owned(), "1".to_owned());
            }
            "emp_building_imp_refinery" => {
                ent.properties.remove("target");
            }
            "emp_building_nf_refinery" => {
                ent.properties
                    .insert("target".to_owned(), "nonexistent_node".to_owned());
            }
            _ => {}
        }
    }
    let report = run_all_checks(&map);
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains(&"invalid_empires_params_keys"), "{codes:?}");
    assert!(codes.contains(&"invalid_empires_spawn_keys"), "{codes:?}");
    assert!(
        codes.contains(&"refinery_missing_resource_target"),
        "{codes:?}"
    );
    assert!(
        codes.contains(&"refinery_unlinked_resource_node"),
        "{codes:?}"
    );
    assert_eq!(report.overall, Severity::Error);
}

#[test]
fn structural_grid_guard_passes_clean_starter_and_sealed_room() {
    let starter = make_clean_empires_starter();
    let report =
        run_all_checks_with_config(&starter, &CheckConfig::default().with_structural_grid(16));
    assert_eq!(report.structural_grid_hu, 16);
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid"),
        "starter findings: {:#?}",
        report.findings
    );

    let room = Map::sealed_test_room().unwrap();
    let room_report =
        run_all_checks_with_config(&room, &CheckConfig::default().with_structural_grid(16));
    assert!(
        !room_report
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid"),
        "sealed room findings: {:#?}",
        room_report.findings
    );
}

#[test]
fn structural_grid_guard_flags_off_grid_worldspawn_and_skips_detail_and_disabled() {
    let block = Block::from_aabb(
        "off12",
        DVec3::new(12.0, 0.0, 0.0),
        DVec3::new(76.0, 64.0, 64.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();

    let mut map = make_clean_empires_starter();
    map.blocks.push(block.clone());

    let r16 = run_all_checks_with_config(&map, &CheckConfig::with_players_and_grid(64, 16));
    let finding = r16
        .findings
        .iter()
        .find(|f| f.code == "structural_off_grid")
        .expect("expected structural_off_grid at 16 HU");
    assert_eq!(finding.category, CheckCategory::VisAndPortals);
    assert_eq!(finding.severity, Severity::Warning);
    assert_eq!(finding.target_ids, vec!["off12".to_owned()]);
    assert_eq!(
        finding.fix,
        Some(SuggestedFix::SnapBlocksToGrid {
            block_ids: vec!["off12".to_owned()],
            grid_hu: 16,
        })
    );
    assert!(finding.message_en.contains("16 HU"));
    assert!(finding.message_de.contains("16-HU"));

    let r0 = run_all_checks_with_config(&map, &CheckConfig::default().with_structural_grid(0));
    assert_eq!(r0.structural_grid_hu, 0);
    assert!(!r0.findings.iter().any(|f| f.code == "structural_off_grid"));

    let mut detail_map = make_clean_empires_starter();
    detail_map
        .entities
        .push(Entity::brush("d1", "func_detail", vec![block]));
    let rd = run_all_checks_with_config(
        &detail_map,
        &CheckConfig::default().with_structural_grid(16),
    );
    assert!(!rd.findings.iter().any(|f| f.code == "structural_off_grid"));
}

#[test]
fn structural_grid_guard_distinguishes_16_32_and_64_hu_steps() {
    let mut map = make_clean_empires_starter();
    map.blocks.push(
        Block::from_aabb(
            "grid16",
            DVec3::new(16.0, 0.0, 0.0),
            DVec3::new(80.0, 64.0, 64.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );

    let r16 = run_all_checks_with_config(&map, &CheckConfig::default().with_structural_grid(16));
    assert!(!r16.findings.iter().any(|f| f.code == "structural_off_grid"));

    for step in [32, 64] {
        let r =
            run_all_checks_with_config(&map, &CheckConfig::default().with_structural_grid(step));
        assert_eq!(r.structural_grid_hu, step);
        let f = r
            .findings
            .iter()
            .find(|f| f.code == "structural_off_grid")
            .unwrap_or_else(|| panic!("expected structural_off_grid at {step} HU"));
        assert_eq!(
            f.fix,
            Some(SuggestedFix::SnapBlocksToGrid {
                block_ids: vec!["grid16".to_owned()],
                grid_hu: step,
            })
        );
    }

    assert_eq!(normalize_structural_grid_hu(0), 0);
    assert_eq!(normalize_structural_grid_hu(8), 16);
    assert_eq!(normalize_structural_grid_hu(16), 16);
    assert_eq!(normalize_structural_grid_hu(24), 32);
    assert_eq!(normalize_structural_grid_hu(32), 32);
    assert_eq!(normalize_structural_grid_hu(48), 64);
    let parsed: CheckConfig = serde_json::from_str(r#"{"target_players":32}"#).unwrap();
    assert_eq!(parsed.target_players, 32);
    assert_eq!(parsed.structural_grid_hu, DEFAULT_STRUCTURAL_GRID_HU);
}

#[test]
fn structural_grid_guard_skips_displacements_and_hint_skip_brushes() {
    let mut map = make_clean_empires_starter();
    let mut disp = Block::from_aabb(
        "disp_off",
        DVec3::new(12.0, 0.0, 0.0),
        DVec3::new(76.0, 64.0, 64.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .unwrap();
    disp.faces[0].displacement = Some(Arc::new(
        DisplacementGrid::flat(2, [0.0, 0.0, 0.0]).unwrap(),
    ));
    map.blocks.push(disp);

    let mut hint = Block::from_aabb(
        "hint_off",
        DVec3::new(12.0, 128.0, 0.0),
        DVec3::new(76.0, 192.0, 64.0),
        "TOOLS/TOOLSSKIP",
    )
    .unwrap();
    hint.faces[0].material = "TOOLS/TOOLSHINT".to_owned();
    map.blocks.push(hint);

    let report = run_all_checks_with_config(&map, &CheckConfig::default().with_structural_grid(16));
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "structural_off_grid"),
        "unexpected findings: {:#?}",
        report.findings
    );

    let mut mixed = Block::from_aabb(
        "mixed_off",
        DVec3::new(12.0, 256.0, 0.0),
        DVec3::new(76.0, 320.0, 64.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .unwrap();
    mixed.faces[0].material = "TOOLS/TOOLSSKIP".to_owned();
    map.blocks.push(mixed);

    let mixed_report =
        run_all_checks_with_config(&map, &CheckConfig::default().with_structural_grid(16));
    let f = mixed_report
        .findings
        .iter()
        .find(|f| f.code == "structural_off_grid")
        .expect("expected mixed_off to be flagged");
    assert_eq!(f.target_ids, vec!["mixed_off".to_owned()]);
}

#[test]
fn disp_power4_risk_warns_on_power4_and_stays_silent_on_power2_and_3() {
    let make_disp_block = |id: &str, x: f64, power: u8| {
        let mut blk = Block::from_aabb(
            id,
            DVec3::new(x, 0.0, 0.0),
            DVec3::new(x + 64.0, 64.0, 64.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap();
        blk.faces[0].displacement = Some(Arc::new(
            DisplacementGrid::flat(power, [x, 0.0, 0.0]).unwrap(),
        ));
        blk
    };

    for power in [2u8, 3] {
        let mut map = make_clean_empires_starter();
        map.blocks
            .push(make_disp_block(&format!("disp_p{power}"), 0.0, power));
        let report = run_all_checks(&map);
        assert!(
            !report.findings.iter().any(|f| f.code == "disp_power4_risk"),
            "unexpected disp_power4_risk for power {power}: {:#?}",
            report.findings
        );
    }

    let mut map = make_clean_empires_starter();
    map.blocks.push(make_disp_block("disp_world_p4", 0.0, 4));
    map.entities.push(Entity::brush(
        "ent_p4",
        "func_detail",
        vec![make_disp_block("disp_ent_p4", 128.0, 4)],
    ));
    let report = run_all_checks(&map);
    let finding = report
        .findings
        .iter()
        .find(|f| f.code == "disp_power4_risk")
        .expect("expected disp_power4_risk on power 4");
    assert_eq!(finding.severity, Severity::Warning);
    assert_eq!(finding.category, CheckCategory::SourceBudgets);
    assert_eq!(
        finding.target_ids,
        vec!["disp_world_p4".to_owned(), "disp_ent_p4".to_owned()]
    );
    assert!(finding.message_en.contains("qhull"));
    assert!(finding.message_en.contains("Power 3"));
    assert!(finding.message_de.contains("qhull"));
    assert!(finding.message_de.contains("Power 3"));
}

#[test]
fn only_teams_without_barracks_need_spawn_points() {
    let missing = |map: &Map| {
        let report = run_all_checks(map);
        let codes = report.findings.iter().map(|f| f.code.clone());
        codes
            .filter(|c| c.starts_with("missing_required_emp_info_player"))
            .collect::<Vec<_>>()
    };
    let mut map = make_clean_empires_starter();
    map.entities
        .retain(|e| !e.classname.starts_with("emp_info_player"));
    assert!(missing(&map).is_empty(), "players spawn at the barracks");
    for entity in &mut map.entities {
        if entity.classname == "emp_building_imp_barracks" {
            let unbuilt = ("startBuilt".to_owned(), "0".to_owned());
            entity.properties.extend([unbuilt]);
        }
    }
    assert_eq!(missing(&map), ["missing_required_emp_info_player_imp"]);
    map.entities
        .retain(|e| e.classname != "emp_building_nf_barracks");
    assert_eq!(missing(&map).len(), 2);
}

#[test]
fn narrow_gap_counts_only_where_a_tank_can_drive() {
    let base = make_clean_empires_starter();
    let gaps_at = |z: f64| {
        let mut map = base.clone();
        for (id, x) in [("gap_a", -164.0), ("gap_b", 100.0)] {
            let min = glam::DVec3::new(x, -256.0, z);
            let max = glam::DVec3::new(x + 64.0, 256.0, z + 256.0);
            map.blocks
                .push(omni_map::Block::from_aabb(id, min, max, "dev/wall").unwrap());
        }
        let report = run_all_checks(&map);
        let named = |f: &&_| -> bool {
            let f: &omni_checks::CheckFinding = f;
            f.code == "narrow_vehicle_passage" && f.target_ids.iter().any(|t| t == "gap_a")
        };
        report.findings.iter().filter(named).count()
    };
    let floor = base
        .blocks
        .iter()
        .filter_map(|b| b.bounds().ok())
        .filter(|b| b.min.x < -164.0 && b.max.x > 164.0 && b.min.y < 0.0 && b.max.y > 0.0)
        .map(|b| b.max.z)
        .fold(f64::INFINITY, f64::min);
    assert_eq!(gaps_at(floor), 1, "walls on the floor at {floor}");
    assert_eq!(gaps_at(floor + 300.0), 0, "parts high up on a machine");
}

#[test]
fn waypoints_are_fine_once_npcs_walk_on_them() {
    let mut map = make_clean_empires_starter();
    map.entities.push(Entity::point("node", "info_node"));
    let warned = |map: &Map| {
        run_all_checks(map)
            .findings
            .iter()
            .any(|f| f.code == "singleplayer_only_entities")
    };
    assert!(warned(&map), "without NPCs the waypoints do nothing");
    map.entities.push(Entity::point("npc", "generic_actor"));
    assert!(!warned(&map));
}
