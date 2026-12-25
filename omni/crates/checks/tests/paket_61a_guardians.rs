//! Paket 6.1a tests: 3D voxel leak radar, areaportal seals, 126-luxel VBSP check,
//! and 3D-BVH spawn-stuck detector.

use glam::DVec3;
use omni_checks::{
    CheckCategory, CheckConfig, CheckFinding, CheckReport, Severity, SuggestedFix, run_all_checks,
    run_all_checks_with_context,
};
use omni_map::{
    Block, CheckContext, Entity, Map, PhyConvexHull, PhyModelHulls, optimize_lightmaps_64p,
};

fn find<'a>(report: &'a CheckReport, code: &str) -> &'a CheckFinding {
    report
        .findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("missing {code} in {:#?}", report.findings))
}

fn has_code(report: &CheckReport, code: &str) -> bool {
    report.findings.iter().any(|f| f.code == code)
}

fn make_box(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

#[test]
fn voxel_leak_radar_flags_missing_wall_and_skips_outside_world_duplicates() {
    let leaking = Map::leaking_test_room().unwrap();
    let leak_rep = run_all_checks(&leaking);
    let f = find(&leak_rep, "voxel_void_leak");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::LeakRadar)
    );
    assert!(f.message_en.contains("light_center") && f.message_de.contains("light_center"));
    assert!(f.message_en.contains("light") && f.message_de.contains("light"));
    assert!(f.message_en.contains("HU") && f.message_de.contains("HU"));

    let mut outside = Map::sealed_test_room().unwrap();
    outside
        .entities
        .push(Entity::point("out_ent", "info_player_start").with_property("origin", "900 128 32"));
    let rep_out = run_all_checks(&outside);
    assert!(has_code(&rep_out, "entity_outside_world"));
    assert!(!has_code(&rep_out, "voxel_void_leak"));
}

#[test]
fn areaportal_guardian_checks_material_and_seal_bypass() {
    let mut map = Map::sealed_test_room().unwrap();
    for (id, lo, hi) in [
        ("div_s", [192.0, 0.0, 0.0], [208.0, 96.0, 160.0]),
        ("div_n", [192.0, 160.0, 0.0], [208.0, 256.0, 160.0]),
        ("div_top", [192.0, 96.0, 96.0], [208.0, 160.0, 160.0]),
    ] {
        map.blocks
            .push(make_box(id, lo, hi, "DEV/DEV_MEASUREWALL01A"));
    }
    map.entities.push(Entity::brush(
        "portal_bad",
        "func_areaportal",
        vec![make_box(
            "pblk",
            [192.0, 96.0, 0.0],
            [208.0, 144.0, 96.0],
            "DEV/DEV_MEASUREWALL01A",
        )],
    ));
    let bad = run_all_checks(&map);
    assert_eq!(
        find(&bad, "areaportal_wrong_material").severity,
        Severity::Warning
    );
    let leak_f = find(&bad, "areaportal_leak");
    assert_eq!(
        (leak_f.severity, leak_f.category),
        (Severity::Error, CheckCategory::VisAndPortals)
    );
    assert!(leak_f.message_en.contains("portal_bad") && leak_f.message_de.contains("portal_bad"));

    map.entities
        .iter_mut()
        .find(|e| e.id == "portal_bad")
        .unwrap()
        .blocks = vec![make_box(
        "pblk",
        [192.0, 96.0, 0.0],
        [208.0, 160.0, 96.0],
        "TOOLS\\TOOLSAREAPORTAL",
    )];
    let fixed = run_all_checks(&map);
    assert!(!has_code(&fixed, "areaportal_wrong_material"));
    assert!(!has_code(&fixed, "areaportal_leak"));
}

#[test]
fn luxel_126_guardian_flags_oversized_face_and_clears_after_optimize() {
    let mut map = Map::sealed_test_room().unwrap();
    map.blocks.push(make_box(
        "huge_slab",
        [0.0, 0.0, 0.0],
        [2200.0, 64.0, 32.0],
        "CONCRETE/CONCRETEWALL001A",
    ));
    map.blocks.push(make_box(
        "huge_skip",
        [0.0, 128.0, 0.0],
        [2400.0, 192.0, 32.0],
        "TOOLS/TOOLSTRIGGER",
    ));
    map.blocks.push(make_box(
        "huge_black",
        [0.0, 256.0, 0.0],
        [2400.0, 320.0, 32.0],
        "TOOLS/TOOLSBLACK",
    ));
    map.blocks.push(make_box(
        "huge_water",
        [0.0, 384.0, 0.0],
        [2400.0, 448.0, 32.0],
        "NATURE/WATER_CANALS03",
    ));
    let before = run_all_checks(&map);
    let f = find(&before, "face_exceeds_126_luxels");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::SourceBudgets)
    );
    assert_eq!(f.target_ids, ["huge_slab"]);
    assert_eq!(f.fix, Some(SuggestedFix::OptimizeLightmaps64p));

    optimize_lightmaps_64p(&mut map);
    assert!(!has_code(&run_all_checks(&map), "face_exceeds_126_luxels"));
}

#[test]
fn spawn_stuck_3d_bvh_detects_prop_phy_blocker_and_clears_when_moved() {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities
        .push(Entity::point("spawn_a", "emp_info_player_nf").with_property("origin", "128 128 2"));
    map.entities.push(
        Entity::point("crate_phy", "prop_static")
            .with_property("origin", "128 128 0")
            .with_property("model", "models/test/blocker.mdl"),
    );
    let mut ctx = CheckContext::default();
    ctx.model_phy_hulls.insert(
        "models/test/blocker.mdl".to_owned(),
        PhyModelHulls {
            surfaceprop: "wood".to_owned(),
            concave: false,
            hulls: vec![PhyConvexHull {
                vertices: vec![
                    [-24.0, -24.0, 0.0],
                    [24.0, -24.0, 0.0],
                    [24.0, 24.0, 0.0],
                    [-24.0, 24.0, 0.0],
                    [-24.0, -24.0, 48.0],
                    [24.0, -24.0, 48.0],
                    [24.0, 24.0, 48.0],
                    [-24.0, 24.0, 48.0],
                ],
                triangles: vec![
                    [0, 1, 2],
                    [0, 2, 3],
                    [4, 6, 5],
                    [4, 7, 6],
                    [0, 4, 5],
                    [0, 5, 1],
                    [1, 5, 6],
                    [1, 6, 2],
                    [2, 6, 7],
                    [2, 7, 3],
                    [3, 7, 4],
                    [3, 4, 0],
                ],
            }],
        },
    );
    let rep = run_all_checks_with_context(&map, &CheckConfig::default(), &ctx);
    let f = find(&rep, "spawn_stuck_in_geometry");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["spawn_a"]);
    assert!(f.message_en.contains("crate_phy") && f.message_en.contains("prop_phy"));
    assert!(f.message_de.contains("crate_phy") && f.message_de.contains("prop_phy"));

    map.entities
        .iter_mut()
        .find(|e| e.id == "spawn_a")
        .unwrap()
        .properties
        .insert("origin".to_owned(), "256 128 2".to_owned());
    assert!(!has_code(
        &run_all_checks_with_context(&map, &CheckConfig::default(), &ctx),
        "spawn_stuck_in_geometry"
    ));
}
