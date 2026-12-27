//! Regression tests for all 9 Secret-Weapon FGD & 64p Trap Guardians.

use glam::DVec3;
use omni_checks::{
    CheckCategory, CheckFinding, CheckReport, Severity, SuggestedFix, run_all_checks,
};
use omni_map::{Block, Entity, IoConnection, Map};

fn room() -> Map {
    Map::sealed_test_room().unwrap()
}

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

fn conn(output: &str, target: &str, input: &str, parameter: &str) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: parameter.to_owned(),
        delay: 0.0,
        refire_count: -1,
    }
}

fn water_block(id: &str, top_mat: &str, side_mat: &str) -> Block {
    let mut blk = Block::from_aabb(
        id,
        DVec3::new(32.0, 32.0, 16.0),
        DVec3::new(160.0, 160.0, 64.0),
        side_mat,
    )
    .unwrap();
    let top = blk
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap();
    top.material = top_mat.to_owned();
    blk
}

#[test]
fn trap_1_vphysics_set_linear_force_angles_positive_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::point("vphys_ring", "trigger_vphysics_motion")
            .with_property("targetname", "ring_motion_01"),
    );
    let mut relay = Entity::point("relay_flip", "logic_relay");
    relay.connections.push(conn(
        "OnTrigger",
        "ring_motion_*",
        "SetLinearForceAngles",
        "0 180 0",
    ));
    map.entities.push(relay);

    let bad = run_all_checks(&map);
    let f = find(&bad, "vphysics_set_linear_force_angles_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["relay_flip"]);
    assert!(f.message_en.contains("SetLinearForce") && f.message_de.contains("SetLinearForce"));

    // Clean case: uses signed SetLinearForce instead of SetLinearForceAngles.
    map.entities
        .iter_mut()
        .find(|e| e.id == "relay_flip")
        .unwrap()
        .connections[0]
        .input = "SetLinearForce".to_owned();
    assert!(!has_code(
        &run_all_checks(&map),
        "vphysics_set_linear_force_angles_trap"
    ));
}

#[test]
fn trap_2_eng_map_brush_destroy_input_positive_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::brush(
            "gate_brush",
            "emp_eng_map_brush",
            vec![
                Block::from_aabb(
                    "gate_blk",
                    DVec3::new(64.0, 64.0, 0.0),
                    DVec3::new(128.0, 128.0, 96.0),
                    "CONCRETE/CONCRETEWALL001A",
                )
                .unwrap(),
            ],
        )
        .with_property("targetname", "railgate_be")
        .with_property("STFU", "1"),
    );
    let mut trigger = Entity::point("train_ram", "path_track");
    trigger
        .connections
        .push(conn("OnPass", "railgate_be", "Destroy", ""));
    map.entities.push(trigger);

    let bad = run_all_checks(&map);
    let f = find(&bad, "eng_map_brush_destroy_input_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["train_ram"]);
    assert!(f.message_en.contains("InputDisable") && f.message_de.contains("InputDisable"));

    // Clean case: uses InputDisable.
    map.entities
        .iter_mut()
        .find(|e| e.id == "train_ram")
        .unwrap()
        .connections[0]
        .input = "InputDisable".to_owned();
    assert!(!has_code(
        &run_all_checks(&map),
        "eng_map_brush_destroy_input_trap"
    ));
}

#[test]
fn trap_3_chassis_filter_invalid_name_and_nf_arty_autofix() {
    let mut map = room();
    map.entities.push(
        Entity::point("flt_arty", "emp_filter_activator_chassisname")
            .with_property("ChassisName", "NF Arty Tank"),
    );
    let bad = run_all_checks(&map);
    let f = find(&bad, "chassis_filter_invalid_name_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["flt_arty"]);
    assert_eq!(
        f.fix,
        Some(SuggestedFix::SetEntityProperty {
            entity_ids: vec!["flt_arty".to_owned()],
            key: "ChassisName".to_owned(),
            value: "NF Aty Tank".to_owned(),
        })
    );

    // Real FGD key (`filterchassisname`) also detects NF Arty Tank and offers matching key fix.
    let mut map_fgd = room();
    map_fgd.entities.push(
        Entity::point("flt_fgd", "emp_filter_activator_chassisname")
            .with_property("filterchassisname", "NF Arty Tank"),
    );
    let rep_fgd = run_all_checks(&map_fgd);
    let f_fgd = find(&rep_fgd, "chassis_filter_invalid_name_trap");
    assert_eq!(
        f_fgd.fix,
        Some(SuggestedFix::SetEntityProperty {
            entity_ids: vec!["flt_fgd".to_owned()],
            key: "filterchassisname".to_owned(),
            value: "NF Aty Tank".to_owned(),
        })
    );

    // Unknown chassis name has no autofix.
    let mut map_unknown = room();
    map_unknown.entities.push(
        Entity::point("flt_bad", "emp_filter_activator_chassisname")
            .with_property("ChassisName", "Hover Mech"),
    );
    let rep_unk = run_all_checks(&map_unknown);
    let f_unk = find(&rep_unk, "chassis_filter_invalid_name_trap");
    assert_eq!(f_unk.severity, Severity::Error);
    assert_eq!(f_unk.fix, None);

    // Clean case: every verified chassis name passes.
    let mut map_ok = room();
    for (i, chassis) in [
        "!Any",
        "NF Jeep",
        "Imperial Jeep",
        "NF APC",
        "Imperial APC",
        "NF Light Tank",
        "Imperial AFV",
        "NF Med Tank",
        "Imperial Med Tank",
        "NF Medium Tank",
        "Imperial Medium Tank",
        "NF Heavy Tank",
        "Imperial Heavy Tank",
        "NF Aty Tank",
        "Imperial Arty Tank",
        "NF Commander",
        "Imperial Commander",
    ]
    .iter()
    .enumerate()
    {
        map_ok.entities.push(
            Entity::point(format!("ok_{i}"), "emp_filter_activator_chassisname")
                .with_property("filterchassisname", *chassis),
        );
    }
    assert!(!has_code(
        &run_all_checks(&map_ok),
        "chassis_filter_invalid_name_trap"
    ));
}

#[test]
fn trap_4_momentary_rot_button_filtername_positive_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::point("valve_wheel", "momentary_rot_button")
            .with_property("filtername", "filter_nf"),
    );

    let bad = run_all_checks(&map);
    let f = find(&bad, "momentary_rot_button_filtername_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["valve_wheel"]);
    assert!(f.message_en.contains("emp_infantry_restrict"));
    assert!(f.message_de.contains("emp_infantry_restrict"));

    // Clean case: empty / removed filtername.
    map.entities
        .iter_mut()
        .find(|e| e.id == "valve_wheel")
        .unwrap()
        .properties
        .insert("filtername".to_owned(), "   ".to_owned());
    assert!(!has_code(
        &run_all_checks(&map),
        "momentary_rot_button_filtername_trap"
    ));
}

#[test]
fn trap_5_resource_drain_addoutput_positive_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::point("drain_be", "emp_logic_resource_drain")
            .with_property("targetname", "siphon_drain_be"),
    );
    let mut cmp = Entity::point("whale_cmp", "logic_compare");
    cmp.connections.push(conn(
        "OnGreaterThan",
        "siphon_drain_be",
        "AddOutput",
        "DrainAmount 12",
    ));
    map.entities.push(cmp);

    let bad = run_all_checks(&map);
    let f = find(&bad, "resource_drain_addoutput_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["whale_cmp"]);

    // ResourceLimit AddOutput also triggers.
    map.entities
        .iter_mut()
        .find(|e| e.id == "whale_cmp")
        .unwrap()
        .connections[0]
        .parameter = "ResourceLimit 600".to_owned();
    assert!(has_code(
        &run_all_checks(&map),
        "resource_drain_addoutput_trap"
    ));

    // Clean case: toggling Enable/Disable (or unrelated AddOutput).
    map.entities
        .iter_mut()
        .find(|e| e.id == "whale_cmp")
        .unwrap()
        .connections[0] = conn("OnGreaterThan", "siphon_drain_be", "Enable", "");
    assert!(!has_code(
        &run_all_checks(&map),
        "resource_drain_addoutput_trap"
    ));
}

#[test]
fn trap_6_moving_vehicle_spawn_brush_positive_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::point("train_1", "func_tracktrain").with_property("targetname", "iron_train"),
    );
    map.entities.push(
        Entity::point("spawn_bad", "emp_vehicle_spawn_brush")
            .with_property("parentname", "iron_train"),
    );
    let bad = run_all_checks(&map);
    let f = find(&bad, "moving_vehicle_spawn_brush_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["spawn_bad"]);

    // Transitive parenting through func_brush -> func_movelinear also caught.
    let mut map_chain = room();
    map_chain.entities.push(
        Entity::point("lift_1", "func_movelinear").with_property("targetname", "platform_lift"),
    );
    map_chain.entities.push(
        Entity::point("deck_1", "func_brush")
            .with_property("targetname", "deck_mid")
            .with_property("parentname", "platform_lift"),
    );
    map_chain.entities.push(
        Entity::point("spawn_indirect", "emp_vehicle_spawn_brush")
            .with_property("parentname", "deck_mid"),
    );
    assert!(has_code(
        &run_all_checks(&map_chain),
        "moving_vehicle_spawn_brush_trap"
    ));

    // Clean case: world-anchored emp_vehicle_spawn_brush (no parentname).
    map.entities
        .iter_mut()
        .find(|e| e.id == "spawn_bad")
        .unwrap()
        .properties
        .remove("parentname");
    assert!(!has_code(
        &run_all_checks(&map),
        "moving_vehicle_spawn_brush_trap"
    ));
}

#[test]
fn trap_7_color_correction_volume_portal_and_commander_positive_and_clean() {
    // Positive with trigger_portal.
    let mut map = room();
    map.entities
        .push(Entity::point("cc_vol", "color_correction_volume"));
    map.entities.push(Entity::point("rift_a", "trigger_portal"));
    let bad_portal = run_all_checks(&map);
    let f = find(&bad_portal, "color_correction_volume_portal_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["cc_vol"]);

    // Positive with commander entity only.
    let mut map_comm = room();
    map_comm
        .entities
        .push(Entity::point("cc_vol2", "color_correction_volume"));
    map_comm
        .entities
        .push(Entity::point("cv_nf", "emp_nf_commander"));
    assert!(has_code(
        &run_all_checks(&map_comm),
        "color_correction_volume_portal_trap"
    ));

    // Clean case 1: point `color_correction` with trigger_portal + commanders.
    let mut map_pt = room();
    map_pt
        .entities
        .push(Entity::point("cc_pt", "color_correction"));
    map_pt
        .entities
        .push(Entity::point("rift_b", "trigger_portal"));
    map_pt
        .entities
        .push(Entity::point("cv_imp", "emp_imp_commander"));
    assert!(!has_code(
        &run_all_checks(&map_pt),
        "color_correction_volume_portal_trap"
    ));

    // Clean case 2: `color_correction_volume` with neither portal nor commanders.
    let mut map_alone = room();
    map_alone
        .entities
        .push(Entity::point("cc_only", "color_correction_volume"));
    assert!(!has_code(
        &run_all_checks(&map_alone),
        "color_correction_volume_portal_trap"
    ));
}

#[test]
fn trap_8_water_analog_nodraw_and_water_lod_cheap_checks() {
    // Subcase A: func_water_analog with non-nodraw side face.
    let mut map_a = room();
    map_a.entities.push(Entity::brush(
        "flood_ent",
        "func_water_analog",
        vec![water_block(
            "flood_blk",
            "NATURE/WATER_CHEAP_01",
            "CONCRETE/CONCRETEWALL001A",
        )],
    ));
    let rep_a = run_all_checks(&map_a);
    let f_a = find(&rep_a, "water_analog_cheap_and_nodraw_trap");
    assert_eq!(f_a.severity, Severity::Warning);
    assert_eq!(f_a.target_ids, ["flood_ent"]);

    // Clean Subcase A: all non-top faces TOOLS/TOOLSNODRAW.
    map_a
        .entities
        .iter_mut()
        .find(|e| e.id == "flood_ent")
        .unwrap()
        .blocks[0] = water_block("flood_blk", "NATURE/WATER_CHEAP_01", "TOOLS/TOOLSNODRAW");
    assert!(!has_code(
        &run_all_checks(&map_a),
        "water_analog_cheap_and_nodraw_trap"
    ));

    // Subcase B: water_lod_control driven by SetCheapWaterStartDistance + expensive world water.
    let mut map_b = room();
    map_b.blocks.push(water_block(
        "lake_exp",
        "NATURE/WATER_CANALS03",
        "TOOLS/TOOLSNODRAW",
    ));
    map_b.entities.push(
        Entity::point("wlod", "water_lod_control").with_property("targetname", "minimap_lod"),
    );
    let mut drv = Entity::point("drv_relay", "logic_relay");
    drv.connections.push(conn(
        "OnTrigger",
        "minimap_lod",
        "SetCheapWaterStartDistance",
        "512",
    ));
    map_b.entities.push(drv);

    let rep_b = run_all_checks(&map_b);
    let f_b = find(&rep_b, "water_analog_cheap_and_nodraw_trap");
    assert_eq!(f_b.severity, Severity::Warning);
    assert_eq!(f_b.target_ids, ["lake_exp"]);

    // Clean Subcase B: cheap / flood / custom water materials avoid false positives.
    for safe_mat in [
        "NATURE/WATER_CANALS_CHEAP",
        "EMPIRES/FLOOD_SURGE_WATER",
        "CUSTOM/HYDRO_BASIN_WATER",
    ] {
        map_b.blocks.pop();
        map_b
            .blocks
            .push(water_block("lake_safe", safe_mat, "TOOLS/TOOLSNODRAW"));
        assert!(
            !has_code(
                &run_all_checks(&map_b),
                "water_analog_cheap_and_nodraw_trap"
            ),
            "expected no false positive for {safe_mat}"
        );
    }
}

#[test]
fn trap_9_research_listener_brittle_name_info_and_clean() {
    let mut map = room();
    map.entities.push(
        Entity::point("res_brittle", "emp_logic_research_listener")
            .with_property("ResearchName", "Heavy Tank Chassis"),
    );
    let rep = run_all_checks(&map);
    let f = find(&rep, "research_listener_brittle_name_trap");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Info, CheckCategory::EmpiresRules)
    );
    assert_eq!(f.target_ids, ["res_brittle"]);

    // Clean cases: "All" (case-insensitive) or omitted ResearchName.
    for val in ["All", "all", "ALL", ""] {
        map.entities
            .iter_mut()
            .find(|e| e.id == "res_brittle")
            .unwrap()
            .properties
            .insert("ResearchName".to_owned(), val.to_owned());
        assert!(
            !has_code(&run_all_checks(&map), "research_listener_brittle_name_trap"),
            "expected no info finding for ResearchName={val:?}"
        );
    }
}
