//! Paket 6.3b Guardian tests covering all 5 checks in `check_atmo_vis_63b`.

use std::sync::Arc;

use glam::DVec3;
use omni_checks::{CheckCategory, CheckFinding, Severity, check_atmo_vis_63b, run_all_checks};
use omni_map::{Block, Entity, Map, create_displacement_on_block};

fn find<'a>(findings: &'a [CheckFinding], code: &str) -> &'a CheckFinding {
    findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("missing {code} in {findings:#?}"))
}

fn has_code(findings: &[CheckFinding], code: &str) -> bool {
    findings.iter().any(|f| f.code == code)
}

fn assert_clean_glyphs(findings: &[CheckFinding]) {
    for f in findings {
        for forbidden in ['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'] {
            assert!(!f.message_en.contains(forbidden));
            assert!(!f.message_de.contains(forbidden));
        }
    }
}

fn clean_map_63b() -> Map {
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-512.0, -512.0, -16.0),
            DVec3::new(512.0, 512.0, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap(),
    );
    map.entities.push(
        Entity::point("fog", "env_fog_controller")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("fogstart", "4096")
            .with_property("fogend", "24576")
            .with_property("farz", "65536"),
    );
    map.entities.push(
        Entity::point("sky_cam", "sky_camera")
            .with_property("scale", "16")
            .with_property("fogstart", "4096")
            .with_property("fogend", "24576"),
    );
    map.entities
        .push(Entity::point("unnamed_accent", "light").with_property("_light", "255 214 162 180"));
    map.entities.push(
        Entity::point("rope_0", "move_rope")
            .with_property("targetname", "rope_0")
            .with_property("NextKey", "rope_1"),
    );
    map.entities
        .push(Entity::point("rope_1", "keyframe_rope").with_property("targetname", "rope_1"));
    map.entities.push(
        Entity::point("train_0", "func_tracktrain")
            .with_property("targetname", "train_0")
            .with_property("target", "track_0"),
    );
    map.entities.push(
        Entity::point("track_0", "path_track")
            .with_property("targetname", "track_0")
            .with_property("target", "track_1"),
    );
    map.entities
        .push(Entity::point("track_1", "path_track").with_property("targetname", "track_1"));
    map
}

#[test]
fn clean_map_passes_all_63b_checks() {
    let map = clean_map_63b();
    assert!(check_atmo_vis_63b(&map).is_empty());
}

#[test]
fn skybox_3d_fog_mismatch_flags_divided_as_error_and_wired_into_run_all_checks() {
    let mut map = clean_map_63b();
    let cam = map
        .entities
        .iter_mut()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    cam.properties
        .insert("fogstart".to_owned(), "256".to_owned());
    cam.properties
        .insert("fogend".to_owned(), "1536".to_owned());

    let findings = check_atmo_vis_63b(&map);
    let f = find(&findings, "skybox_3d_fog_mismatch");
    assert_eq!(f.category, CheckCategory::AtmosphereFog);
    assert_eq!(f.severity, Severity::Error);
    assert_clean_glyphs(&findings);

    let report = run_all_checks(&map);
    assert!(has_code(&report.findings, "skybox_3d_fog_mismatch"));
}

#[test]
fn detail_sprite_budget_risk_warns_and_errors_at_vbsp_limits() {
    let build_terrain = |half_hu: f64, alpha: f32| {
        let mut map = Map::new();
        let mut blk = Block::from_aabb(
            "huge_disp",
            DVec3::new(-half_hu, -half_hu, -32.0),
            DVec3::new(half_hu, half_hu, 0.0),
            "NATURE/BLENDGRASSDIRT01",
        )
        .unwrap();
        let top = blk
            .faces
            .iter()
            .position(|f| f.plane.normal.z > 0.9)
            .unwrap();
        create_displacement_on_block(&mut blk, &[top], 2).unwrap();
        let grid = Arc::make_mut(blk.faces[top].displacement.as_mut().unwrap());
        grid.alphas.fill(alpha);
        map.blocks.push(blk);
        map
    };

    // 16384x16384 * 220 * 1e-6 = ~59,056 -> Warning
    let warn_findings = check_atmo_vis_63b(&build_terrain(8192.0, 0.0));
    let wf = find(&warn_findings, "detail_sprite_budget_risk");
    assert_eq!(wf.category, CheckCategory::SourceBudgets);
    assert_eq!(wf.severity, Severity::Warning);
    assert_clean_glyphs(&warn_findings);

    // 20480x20480 * 220 * 1e-6 = ~92,275 -> Error
    let err_findings = check_atmo_vis_63b(&build_terrain(10_240.0, 0.0));
    let ef = find(&err_findings, "detail_sprite_budget_risk");
    assert_eq!(ef.severity, Severity::Error);

    // High rock alpha suppresses detail sprite count below warn limit.
    let rock_findings = check_atmo_vis_63b(&build_terrain(8192.0, 255.0));
    assert!(!has_code(&rock_findings, "detail_sprite_budget_risk"));
}

#[test]
fn broken_tracktrain_rope_and_named_static_light_checks_fire_accurately() {
    let mut map = clean_map_63b();
    map.entities.push(
        Entity::point("bad_rope", "move_rope")
            .with_property("targetname", "bad_rope")
            .with_property("NextKey", "ghost_node"),
    );
    map.entities.push(
        Entity::point("bad_train", "func_tracktrain")
            .with_property("targetname", "bad_train")
            .with_property("target", "missing_track"),
    );
    map.entities.push(
        Entity::point("bad_light", "light_spot")
            .with_property("targetname", "toggle_spot")
            .with_property("_light", "255 255 255 200"),
    );

    let findings = check_atmo_vis_63b(&map);
    assert_eq!(
        find(&findings, "rope_broken_nextkey").severity,
        Severity::Error
    );
    assert_eq!(
        find(&findings, "tracktrain_broken_target").severity,
        Severity::Error
    );
    let lf = find(&findings, "named_static_light_edict_waste");
    assert_eq!(lf.category, CheckCategory::EdictsAndVehicles);
    assert_eq!(lf.severity, Severity::Info);
    assert_eq!(lf.target_ids, vec!["bad_light"]);
    assert_clean_glyphs(&findings);
}

#[test]
fn non_solid_tool_brushes_never_block_commander_clearance() {
    let mut map = clean_map_63b();
    map.entities
        .push(Entity::point("be_cmd", "emp_imp_commander").with_property("origin", "0 0 16"));
    for (id, mat) in [
        ("hint_blk", "TOOLS/TOOLSHINT"),
        ("trigger_blk", "TOOLS/TOOLSTRIGGER"),
        ("sky_blk", "TOOLS/TOOLSSKYBOX"),
    ] {
        let mut b = Block::from_aabb(
            id,
            DVec3::new(-128.0, -128.0, 0.0),
            DVec3::new(128.0, 128.0, 128.0),
            mat,
        )
        .unwrap();
        if id == "hint_blk" {
            for f in &mut b.faces {
                if f.plane.normal.z >= -0.5 {
                    f.material = "TOOLS/TOOLSSKIP".to_owned();
                }
            }
        }
        map.blocks.push(b);
    }
    let report = run_all_checks(&map);
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "commander_clearance_blocked"),
        "unexpected blocker in {:#?}",
        report.findings
    );
}

#[test]
fn water_inside_an_open_air_zone_is_an_error() {
    let box_of = |id: &str, z0: f64, z1: f64, material: &str| {
        Block::from_aabb(
            id,
            DVec3::new(-512.0, -512.0, z0),
            DVec3::new(512.0, 512.0, z1),
            material,
        )
        .unwrap()
    };
    let codes = |zone_bottom: f64| {
        let mut map = clean_map_63b();
        map.blocks
            .push(box_of("lake", 0.0, 256.0, "nature/water_canals03"));
        let zone = box_of("zone", zone_bottom, 2048.0, "TOOLS/TOOLSTRIGGER");
        map.entities
            .push(Entity::brush("sky", "func_viscluster", vec![zone]));
        let mut codes: Vec<_> = check_atmo_vis_63b(&map)
            .into_iter()
            .map(|f| f.code)
            .collect();
        codes.retain(|c| c == "water_in_vis_zone");
        codes
    };
    assert_eq!(codes(128.0).len(), 1);
    assert!(codes(256.0).is_empty(), "touching is fine");
}
