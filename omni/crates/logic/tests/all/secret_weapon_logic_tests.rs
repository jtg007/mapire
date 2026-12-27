//! Regression tests for all 9 Secret-Weapon I/O Simulator handlers in `omni-logic`.

use omni_logic::IoSimulator;
use omni_map::{Entity, IoConnection, Map};
use serde_json::json;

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

fn ent(
    id: &str,
    classname: &str,
    targetname: &str,
    props: &[(&str, &str)],
    connections: Vec<IoConnection>,
) -> Entity {
    let mut e = Entity::point(id, classname).with_property("targetname", targetname);
    for (k, v) in props {
        e = e.with_property(*k, *v);
    }
    e.connections = connections;
    e
}

#[test]
fn water_lod_control_tracks_start_and_end_distances() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_lod",
        "water_lod_control",
        "minimap_lod",
        &[
            ("cheapwaterstartdistance", "500"),
            ("cheapwaterenddistance", "1500"),
        ],
        Vec::new(),
    ));
    let mut sim = IoSimulator::new(&map);
    let r1 = sim.simulate_input("minimap_lod", "SetCheapWaterStartDistance", "128", 1.0);
    assert_eq!(r1.final_states["e_lod"].state["start_dist"], json!(128.0));
    assert_eq!(r1.final_states["e_lod"].state["end_dist"], json!(1500.0));

    let r2 = sim.simulate_input("minimap_lod", "SetCheapWaterEndDistance", "4096.5", 1.0);
    assert_eq!(r2.final_states["e_lod"].state["start_dist"], json!(128.0));
    assert_eq!(r2.final_states["e_lod"].state["end_dist"], json!(4096.5));
}

#[test]
fn trigger_portal_enable_disable_toggle_and_set_remote_portal() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_portal",
        "trigger_portal",
        "rift_sol_north",
        &[("StartDisabled", "1"), ("RemotePortal", "rift_umbra_north")],
        Vec::new(),
    ));
    let mut sim = IoSimulator::new(&map);
    let r1 = sim.simulate_input("rift_sol_north", "Enable", "", 1.0);
    assert!(!r1.final_states["e_portal"].disabled);
    assert_eq!(
        r1.final_states["e_portal"].state["remote_portal"],
        json!("rift_umbra_north")
    );

    let r2 = sim.simulate_input(
        "rift_sol_north",
        "SetRemotePortal",
        "rift_skydrop_alpha",
        1.0,
    );
    assert_eq!(
        r2.final_states["e_portal"].state["remote_portal"],
        json!("rift_skydrop_alpha")
    );

    let r3 = sim.simulate_input("rift_sol_north", "Toggle", "", 1.0);
    assert!(r3.final_states["e_portal"].disabled);

    let r4 = sim.simulate_input("rift_sol_north", "Disable", "", 1.0);
    assert!(r4.final_states["e_portal"].disabled);
}

#[test]
fn trigger_vphysics_motion_tracks_physics_knobs_and_warns_on_linear_force_angles() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_vphys",
        "trigger_vphysics_motion",
        "collider_ring",
        &[("StartDisabled", "1"), ("SetGravityScale", "1.0")],
        Vec::new(),
    ));
    let mut sim = IoSimulator::new(&map);
    sim.simulate_input("collider_ring", "Enable", "", 1.0);
    sim.simulate_input("collider_ring", "SetGravityScale", "0.18", 1.0);
    sim.simulate_input("collider_ring", "SetAdditionalAirDensity", "3.0", 1.0);
    sim.simulate_input("collider_ring", "SetVelocityLimit", "1100", 1.0);
    sim.simulate_input("collider_ring", "SetVelocityLimitDelta", "450", 1.0);
    let r_ok = sim.simulate_input("collider_ring", "SetLinearForce", "-1650", 1.0);
    assert!(!r_ok.final_states["e_vphys"].disabled);
    assert!(r_ok.warnings.is_empty());
    let st = &r_ok.final_states["e_vphys"].state;
    assert_eq!(st["gravity_scale"], json!(0.18));
    assert_eq!(st["additional_air_density"], json!(3.0));
    assert_eq!(st["velocity_limit"], json!(1100.0));
    assert_eq!(st["velocity_limit_delta"], json!(450.0));
    assert_eq!(st["linear_force"], json!(-1650.0));

    let r_warn = sim.simulate_input("collider_ring", "SetLinearForceAngles", "0 180 0", 1.0);
    assert_eq!(r_warn.warnings.len(), 1);
    assert!(r_warn.warnings[0].contains("SetLinearForceAngles"));

    let r_tog = sim.simulate_input("collider_ring", "Toggle", "", 1.0);
    assert!(r_tog.final_states["e_vphys"].disabled);
}

#[test]
fn func_water_analog_open_close_and_clamped_set_position() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_water",
        "func_water_analog",
        "dam_basin",
        &[],
        Vec::new(),
    ));
    let mut sim = IoSimulator::new(&map);
    let r_open = sim.simulate_input("dam_basin", "Open", "", 1.0);
    assert_eq!(r_open.final_states["e_water"].state["position"], json!(1.0));

    let r_mid = sim.simulate_input("dam_basin", "SetPosition", "0.45", 1.0);
    assert_eq!(r_mid.final_states["e_water"].state["position"], json!(0.45));

    let r_hi = sim.simulate_input("dam_basin", "SetPosition", "2.5", 1.0);
    assert_eq!(r_hi.final_states["e_water"].state["position"], json!(1.0));

    let r_lo = sim.simulate_input("dam_basin", "SetPosition", "-0.75", 1.0);
    assert_eq!(r_lo.final_states["e_water"].state["position"], json!(0.0));

    sim.simulate_input("dam_basin", "Open", "", 1.0);
    let r_close = sim.simulate_input("dam_basin", "Close", "", 1.0);
    assert_eq!(
        r_close.final_states["e_water"].state["position"],
        json!(0.0)
    );
}

#[test]
fn momentary_rot_button_lock_unlock_and_position_output() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_valve",
        "momentary_rot_button",
        "spillway_valve",
        &[("spawnflags", "2048")],
        vec![conn("Position", "valve_ctr", "SetValue", "")],
    ));
    map.entities.push(ent(
        "e_ctr",
        "math_counter",
        "valve_ctr",
        &[("startvalue", "0")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    // Locked at spawn: SetPosition must not move or fire Position output.
    let r_locked = sim.simulate_input("spillway_valve", "SetPosition", "0.75", 1.0);
    assert_eq!(
        r_locked.final_states["e_valve"].state["locked"],
        json!(true)
    );
    assert_eq!(
        r_locked.final_states["e_valve"].state["position"],
        json!(0.0)
    );
    assert_eq!(r_locked.final_states["e_ctr"].state["value"], json!(0.0));

    // Unlock and drive position -> clamps to [0, 1] and forwards formatted Position to counter.
    sim.simulate_input("spillway_valve", "Unlock", "", 1.0);
    let r_pos = sim.simulate_input("spillway_valve", "SetPosition", "0.75", 1.0);
    assert_eq!(r_pos.final_states["e_valve"].state["locked"], json!(false));
    assert_eq!(r_pos.final_states["e_valve"].state["position"], json!(0.75));
    assert_eq!(r_pos.final_states["e_ctr"].state["value"], json!(0.75));

    let r_imm = sim.simulate_input("spillway_valve", "SetPositionImmediately", "1.5", 1.0);
    assert_eq!(r_imm.final_states["e_valve"].state["position"], json!(1.0));
    assert_eq!(r_imm.final_states["e_ctr"].state["value"], json!(1.0));

    sim.simulate_input("spillway_valve", "Lock", "", 1.0);
    let r_relock = sim.simulate_input("spillway_valve", "SetPosition", "0.2", 1.0);
    assert_eq!(
        r_relock.final_states["e_valve"].state["position"],
        json!(1.0)
    );
    assert_eq!(r_relock.final_states["e_ctr"].state["value"], json!(1.0));
}

#[test]
fn color_correction_material_modify_and_measure_movement_handlers() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_cc",
        "color_correction",
        "lut_umbra",
        &[("StartDisabled", "1")],
        Vec::new(),
    ));
    map.entities.push(ent(
        "e_mat",
        "material_modify_control",
        "coil_shader",
        &[],
        Vec::new(),
    ));
    map.entities.push(ent(
        "e_meas",
        "logic_measure_movement",
        "skybox_scale",
        &[("StartDisabled", "1"), ("TargetScale", "0.0625")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    let r_cc_on = sim.simulate_input("lut_umbra", "Enable", "", 1.0);
    assert!(!r_cc_on.final_states["e_cc"].disabled);
    assert_eq!(r_cc_on.final_states["e_cc"].state["enabled"], json!(true));
    let r_cc_off = sim.simulate_input("lut_umbra", "Disable", "", 1.0);
    assert!(r_cc_off.final_states["e_cc"].disabled);
    assert_eq!(r_cc_off.final_states["e_cc"].state["enabled"], json!(false));

    let r_m1 = sim.simulate_input("coil_shader", "SetMaterialVar", "0.85", 1.0);
    assert_eq!(
        r_m1.final_states["e_mat"].state["last_value"],
        json!("0.85")
    );
    let r_m2 = sim.simulate_input("coil_shader", "SetMaterialVarToCurrentTime", "", 1.0);
    assert_eq!(
        r_m2.final_states["e_mat"].state["last_value"],
        json!("current_time")
    );
    let r_m3 = sim.simulate_input("coil_shader", "StartFloatLerp", "0 1 2.5 0", 1.0);
    assert_eq!(
        r_m3.final_states["e_mat"].state["last_value"],
        json!("0 1 2.5 0")
    );
    let r_m4 = sim.simulate_input("coil_shader", "StartAnimSequence", "0 8 12 1", 1.0);
    assert_eq!(
        r_m4.final_states["e_mat"].state["last_value"],
        json!("0 8 12 1")
    );

    sim.simulate_input("skybox_scale", "Enable", "", 1.0);
    let r_meas = sim.simulate_input("skybox_scale", "SetTargetScale", "0.125", 1.0);
    assert!(!r_meas.final_states["e_meas"].disabled);
    assert_eq!(
        r_meas.final_states["e_meas"].state["target_scale"],
        json!(0.125)
    );
    let r_meas_off = sim.simulate_input("skybox_scale", "Disable", "", 1.0);
    assert!(r_meas_off.final_states["e_meas"].disabled);
}

#[test]
fn emp_eng_map_brush_and_model_owner_inputs_and_destroy_warning() {
    let mut map = Map::new();
    map.entities.push(ent(
        "e_brush",
        "emp_eng_map_brush",
        "cofferdam_1",
        &[("initialOwner", "0")],
        Vec::new(),
    ));
    map.entities.push(ent(
        "e_model",
        "emp_eng_map_model",
        "relay_tower",
        &[("initialOwner", "1")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    let r_nf = sim.simulate_input("cofferdam_1", "InputNFEnable", "", 1.0);
    assert!(!r_nf.final_states["e_brush"].disabled);
    assert_eq!(r_nf.final_states["e_brush"].state["owner_team"], json!(2));

    let r_imp = sim.simulate_input("cofferdam_1", "InputImpEnable", "", 1.0);
    assert!(!r_imp.final_states["e_brush"].disabled);
    assert_eq!(r_imp.final_states["e_brush"].state["owner_team"], json!(3));

    let r_dis = sim.simulate_input("cofferdam_1", "InputDisable", "", 1.0);
    assert!(r_dis.final_states["e_brush"].disabled);
    assert_eq!(r_dis.final_states["e_brush"].state["owner_team"], json!(0));

    let r_warn = sim.simulate_input("cofferdam_1", "Destroy", "", 1.0);
    assert_eq!(r_warn.warnings.len(), 1);
    assert!(r_warn.warnings[0].contains("Destroy"));

    let r_mdl = sim.simulate_input("relay_tower", "InputImpEnable", "", 1.0);
    assert!(!r_mdl.final_states["e_model"].disabled);
    assert_eq!(r_mdl.final_states["e_model"].state["owner_team"], json!(3));
    let r_mdl_off = sim.simulate_input("relay_tower", "InputDisable", "", 1.0);
    assert!(r_mdl_off.final_states["e_model"].disabled);
    assert_eq!(
        r_mdl_off.final_states["e_model"].state["owner_team"],
        json!(0)
    );
}
