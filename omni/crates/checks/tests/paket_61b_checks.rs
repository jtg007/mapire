//! Paket 6.1b tests: roof-exploit guardian, VF exit `emp_mine_restrict` guardian,
//! biome-camo-skin sync guardian, and exact `AllowedTeams` (`0 | 2 | 3`) validation.

use glam::DVec3;
use omni_checks::{CheckFinding, CheckReport, Severity, SuggestedFix, run_all_checks};
use omni_map::{Block, Entity, Map, create_displacement_on_block};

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

fn open_arena() -> Map {
    let mut map = Map::new();
    map.blocks.push(make_box(
        "floor",
        [-2048.0, -2048.0, -64.0],
        [2048.0, 2048.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    map.entities.push(
        Entity::point("params", "emp_info_params")
            .with_property("origin", "0 0 64")
            .with_property("AllowedTeams", "0")
            .with_property("Skin", "0"),
    );
    map
}

#[test]
fn unrestricted_buildable_roof_warns_and_clears_with_comm_restrict() {
    let mut map = open_arena();
    map.blocks.push(make_box(
        "bunker_roof",
        [-256.0, -256.0, 0.0],
        [256.0, 256.0, 128.0],
        "CONCRETE/CONCRETEFLOOR001A",
    ));

    let rep = run_all_checks(&map);
    let f = find(&rep, "unrestricted_buildable_roof");
    assert_eq!(f.severity, Severity::Warning);
    assert_eq!(f.target_ids, ["bunker_roof"]);
    assert_eq!(
        f.fix,
        Some(SuggestedFix::RestrictBuildableRoofs {
            block_ids: vec!["bunker_roof".to_owned()],
        })
    );
    assert!(f.message_en.contains("emp_comm_restrict"));
    assert!(f.message_de.contains("emp_comm_restrict"));

    map.entities.push(Entity::brush(
        "comm_res_roof",
        "emp_comm_restrict",
        vec![make_box(
            "cr_b",
            [-256.0, -256.0, 120.0],
            [256.0, 256.0, 256.0],
            "TOOLS/TOOLSTRIGGER",
        )],
    ));
    let fixed = run_all_checks(&map);
    assert!(!has_code(&fixed, "unrestricted_buildable_roof"));
}

#[test]
fn vf_missing_mine_restrict_checks_yawed_exit_lane_and_clears() {
    let mut map = open_arena();
    map.entities.push(
        Entity::point("vf_be", "emp_building_imp_vehiclefactory")
            .with_property("origin", "0 0 0")
            .with_property("angles", "0 90 0"),
    );

    let rep = run_all_checks(&map);
    let f = find(&rep, "vf_missing_mine_restrict");
    assert_eq!(f.severity, Severity::Warning);
    assert_eq!(f.target_ids, ["vf_be"]);

    // Wrong exit direction (+X instead of +Y for yaw=90) must stay flagged.
    map.entities.push(Entity::brush(
        "mr_wrong",
        "emp_mine_restrict",
        vec![make_box(
            "mr_wb",
            [200.0, -128.0, 0.0],
            [512.0, 128.0, 128.0],
            "TOOLS/TOOLSTRIGGER",
        )],
    ));
    assert!(has_code(&run_all_checks(&map), "vf_missing_mine_restrict"));

    // Cover the +Y exit lane around d=384 HU within Z padding.
    map.entities.push(Entity::brush(
        "mr_ok",
        "emp_mine_restrict",
        vec![make_box(
            "mr_ob",
            [-128.0, 320.0, 0.0],
            [128.0, 448.0, 128.0],
            "TOOLS/TOOLSTRIGGER",
        )],
    ));
    assert!(!has_code(&run_all_checks(&map), "vf_missing_mine_restrict"));
}

#[test]
fn camo_skin_biome_mismatch_detects_biomes_and_skips_custom_or_greybox() {
    // Greybox arena without biome displacements emits zero mismatch noise.
    assert!(!has_code(
        &run_all_checks(&open_arena()),
        "camo_skin_biome_mismatch"
    ));

    let make_biome_map = |mat: &str, skin: &str| {
        let mut map = open_arena();
        let mut patch = make_box("terrain", [-512.0, -512.0, -64.0], [512.0, 512.0, 0.0], mat);
        let top_idx = patch
            .faces
            .iter()
            .position(|f| f.plane.normal.z > 0.9)
            .expect("top face");
        create_displacement_on_block(&mut patch, &[top_idx], 2).expect("create disp");
        map.blocks.push(patch);
        map.entities
            .iter_mut()
            .find(|e| e.id == "params")
            .unwrap()
            .properties
            .insert("Skin".to_owned(), skin.to_owned());
        map
    };

    let snow_rep = run_all_checks(&make_biome_map("NATURE/SNOWFLOOR001A", "0"));
    let sf = find(&snow_rep, "camo_skin_biome_mismatch");
    assert_eq!(sf.severity, Severity::Info);
    assert_eq!(sf.target_ids, ["params"]);
    assert_eq!(sf.fix, Some(SuggestedFix::SyncBiomeCamoSkin { skin: 2 }));

    // Custom (5) and Custom 2 (6) are never overridden; matching Skin=2 clears finding.
    for skin in ["2", "5", "6"] {
        assert!(
            !has_code(
                &run_all_checks(&make_biome_map("NATURE/SNOWFLOOR001A", skin)),
                "camo_skin_biome_mismatch"
            ),
            "unexpected mismatch for Skin={skin}"
        );
    }

    let desert_rep = run_all_checks(&make_biome_map("NATURE/DESERT_SAND01", "1"));
    let desert_f = find(&desert_rep, "camo_skin_biome_mismatch");
    assert_eq!(
        desert_f.fix,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: 3 })
    );

    let wood_rep = run_all_checks(&make_biome_map("NATURE/BLENDGRASSMUD01", "0"));
    let wood_f = find(&wood_rep, "camo_skin_biome_mismatch");
    assert_eq!(
        wood_f.fix,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: 1 })
    );

    // Regression: "office"/"service"/"device"/"slice" must not false-match "ice";
    // "ice01" infers Snow (2), "arid" infers Desert (3), and "canyon" aligns with Woodland (1).
    for non_biome in [
        "concrete/office_floor01",
        "metal/service_panel02",
        "props/device_slice",
    ] {
        assert!(
            !has_code(
                &run_all_checks(&make_biome_map(non_biome, "0")),
                "camo_skin_biome_mismatch"
            ),
            "unexpected biome inference for {non_biome}"
        );
    }
    let ice_rep = run_all_checks(&make_biome_map("nature/ice01_blend", "0"));
    assert_eq!(
        find(&ice_rep, "camo_skin_biome_mismatch").fix,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: 2 })
    );
    let arid_rep = run_all_checks(&make_biome_map("nature/arid_cliff01", "0"));
    assert_eq!(
        find(&arid_rep, "camo_skin_biome_mismatch").fix,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: 3 })
    );
    let canyon_rep = run_all_checks(&make_biome_map("nature/canyon_rock01", "0"));
    assert_eq!(
        find(&canyon_rep, "camo_skin_biome_mismatch").fix,
        Some(SuggestedFix::SyncBiomeCamoSkin { skin: 1 })
    );
}

#[test]
fn allowed_teams_accepts_0_2_3_and_rejects_1_negative_and_gt_3() {
    for valid in ["0", "2", "3"] {
        let mut map = open_arena();
        map.entities
            .iter_mut()
            .find(|e| e.id == "params")
            .unwrap()
            .properties
            .insert("AllowedTeams".to_owned(), valid.to_owned());
        assert!(
            !has_code(&run_all_checks(&map), "empires_team_id_trap"),
            "AllowedTeams={valid} must be accepted"
        );
    }
    for invalid in ["-1", "1", "4"] {
        let mut map = open_arena();
        map.entities
            .iter_mut()
            .find(|e| e.id == "params")
            .unwrap()
            .properties
            .insert("AllowedTeams".to_owned(), invalid.to_owned());
        let rep = run_all_checks(&map);
        let f = find(&rep, "empires_team_id_trap");
        assert_eq!(f.severity, Severity::Warning);
        assert_eq!(
            f.target_ids,
            ["params"],
            "AllowedTeams={invalid} must trigger"
        );
    }
}

#[test]
fn emp_imp_ammo_crate_default_model_allowed_while_static_prop_stays_banned() {
    let mut map = open_arena();
    map.entities.push(
        Entity::point("crate_ok", "emp_imp_ammo_crate")
            .with_property("origin", "0 0 16")
            .with_property("model", "models/Imperial/Props/imp_crateammo.mdl"),
    );
    assert!(
        !has_code(&run_all_checks(&map), "banned_prop_models"),
        "dynamic emp_imp_ammo_crate uses its authentic FGD model without error"
    );

    map.entities.push(
        Entity::point("crate_bad_static", "prop_static")
            .with_property("origin", "128 0 16")
            .with_property("model", "models/Imperial/Props/imp_crateammo.mdl"),
    );
    let rep = run_all_checks(&map);
    assert_eq!(
        find(&rep, "banned_prop_models").target_ids,
        ["crate_bad_static"]
    );
}
