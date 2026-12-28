use omni_logic::{IoGraph, IoSimulator, audit_io_logic, simulate_io_trigger};
use omni_map::{Entity, IoConnection, Map};
use serde_json::json;

fn conn(
    output: &str,
    target: &str,
    input: &str,
    parameter: &str,
    delay: f64,
    refire_count: i32,
) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: parameter.to_owned(),
        delay,
        refire_count,
    }
}

fn entity_with_io(
    id: &str,
    classname: &str,
    targetname: &str,
    props: &[(&str, &str)],
    connections: Vec<IoConnection>,
) -> Entity {
    let mut ent = Entity::point(id, classname).with_property("targetname", targetname);
    for (k, v) in props {
        ent = ent.with_property(*k, *v);
    }
    ent.connections = connections;
    ent
}

#[test]
fn button_relay_door_chain_and_wildcards_open_cleanly() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_btn",
        "func_button",
        "gate_button",
        &[("wait", "2")],
        vec![conn("OnPressed", "gate_relay", "Trigger", "", 0.25, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_relay",
        "logic_relay",
        "gate_relay",
        &[],
        vec![conn("OnTrigger", "door_*", "Open", "", 0.5, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_door_l",
        "func_door",
        "door_left",
        &[("wait", "-1")],
        vec![conn("OnFullyOpen", "status_light", "TurnOn", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_door_r",
        "func_door",
        "door_right",
        &[("wait", "-1")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_light",
        "light",
        "status_light",
        &[("spawnflags", "1")], // starts off
        Vec::new(),
    ));

    let graph = IoGraph::from_map(&map);
    assert_eq!(graph.edges.len(), 3);
    assert_eq!(
        graph.edges[1].resolved_targets,
        vec!["e_door_l", "e_door_r"]
    );
    let audit = graph.audit(&map);
    assert!(audit.broken_targets.is_empty());
    assert!(audit.zero_delay_cycles.is_empty());
    assert!(audit.orphan_triggers.is_empty());

    let res = simulate_io_trigger(&map, "gate_button", "Press", 5.0);
    assert!(!res.halted_by_limit);
    assert_eq!(res.final_states["e_door_l"].state["state"], json!("open"));
    assert_eq!(res.final_states["e_door_r"].state["state"], json!("open"));
    assert_eq!(res.final_states["e_light"].state["on"], json!(true));
    assert_eq!(res.final_states["e_btn"].state["pressed_count"], json!(1));
    assert!(res.trace.iter().any(|t| t.target_id == "e_light"
        && t.input == "TurnOn"
        && (t.time_s - 0.75).abs() < 1e-6));
}

#[test]
fn math_counter_hit_max_opens_door_and_branch_routes_logic() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_trig",
        "trigger_multiple",
        "pad_trig",
        &[],
        vec![conn("OnTrigger", "score_ctr", "Add", "1", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_ctr",
        "math_counter",
        "score_ctr",
        &[("startvalue", "0"), ("min", "0"), ("max", "3")],
        vec![conn(
            "OnHitMax",
            "vault_branch",
            "SetValueTest",
            "1",
            0.0,
            -1,
        )],
    ));
    map.entities.push(entity_with_io(
        "e_branch",
        "logic_branch",
        "vault_branch",
        &[("initialvalue", "0")],
        vec![conn("OnTrue", "vault_door", "Open", "", 0.1, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_door",
        "func_door",
        "vault_door",
        &[("wait", "-1")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    let r1 = sim.simulate_trigger("pad_trig", "StartTouch", 2.0);
    assert_eq!(r1.final_states["e_ctr"].state["value"], json!(1.0));
    assert_eq!(r1.final_states["e_door"].state["state"], json!("closed"));

    let r2 = sim.simulate_trigger("pad_trig", "StartTouch", 2.0);
    assert_eq!(r2.final_states["e_ctr"].state["value"], json!(2.0));
    assert_eq!(r2.final_states["e_door"].state["state"], json!("closed"));

    let r3 = sim.simulate_trigger("pad_trig", "StartTouch", 2.0);
    assert_eq!(r3.final_states["e_ctr"].state["value"], json!(3.0));
    assert_eq!(r3.final_states["e_ctr"].state["hit_max"], json!(true));
    assert_eq!(r3.final_states["e_branch"].state["value"], json!(true));
    assert_eq!(r3.final_states["e_door"].state["state"], json!("open"));
}

#[test]
fn logic_timer_ticks_periodically_and_refire_once_fires_strictly_once() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_timer",
        "logic_timer",
        "pulse_timer",
        &[("refiretime", "1.0"), ("startdisabled", "0")],
        vec![
            conn("OnTimer", "tick_counter", "Add", "1", 0.0, -1),
            conn("OnTimer", "once_counter", "Add", "1", 0.0, 1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_ticks",
        "math_counter",
        "tick_counter",
        &[("startvalue", "0")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_once",
        "math_counter",
        "once_counter",
        &[("startvalue", "0")],
        Vec::new(),
    ));

    let res = simulate_io_trigger(&map, "pulse_timer", "Enable", 3.5);
    assert_eq!(res.final_states["e_timer"].state["tick_count"], json!(3));
    assert_eq!(res.final_states["e_ticks"].state["value"], json!(3.0));
    // refire_count = 1 fires on tick 1 only!
    assert_eq!(res.final_states["e_once"].state["value"], json!(1.0));
}

#[test]
fn cap_point_empires_outputs_and_kill_remove_entity_mid_simulation() {
    let mut map = Map::new();
    // Per `empires.fgd`: emp_cap_point uses teamOwner (0=Neutral, 1=NF, 2=BE) and
    // outputs OnNFCap / OnImpCap / OnNeutral plus InputNF/ImpEnable/Disable.
    map.entities.push(entity_with_io(
        "e_cap",
        "emp_cap_point",
        "flag_mid",
        &[("teamOwner", "0"), ("canNFCap", "1"), ("canImpCap", "1")],
        vec![
            conn("OnImpCap", "imp_door", "Open", "", 0.0, -1),
            conn("OnImpCap", "be_forward_spawn", "InputEnable", "", 0.0, -1),
            conn("OnImpCap", "temp_relay", "Kill", "", 0.1, -1),
            conn("OnImpCap", "temp_relay", "Trigger", "", 0.2, -1),
            conn("OnNFCap", "be_forward_spawn", "InputDisable", "", 0.0, -1),
            conn("OnNeutral", "imp_door", "Close", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_spawn",
        "emp_info_player_imp",
        "be_forward_spawn",
        &[("spawnEnabled", "0")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_door",
        "func_door",
        "imp_door",
        &[("wait", "-1")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_relay",
        "logic_relay",
        "temp_relay",
        &[],
        vec![conn("OnTrigger", "imp_door", "Close", "", 0.0, -1)],
    ));

    let mut sim = IoSimulator::new(&map);
    // BE (team 2) captures -> fires OnImpCap, enables forward spawn, opens door, kills temp_relay.
    let res = sim.simulate_input("flag_mid", "Capture", "2", 2.0);
    assert_eq!(res.final_states["e_cap"].state["owner_team"], json!(2));
    assert!(!res.final_states["e_spawn"].disabled);
    assert!(res.final_states["e_relay"].killed);
    assert_eq!(res.final_states["e_door"].state["state"], json!("open"));

    // Neutralizing fires OnNeutral -> closes door; disabling NF blocks NF capture.
    let res_n = sim.simulate_input("flag_mid", "Neutralize", "", 1.0);
    assert_eq!(res_n.final_states["e_cap"].state["owner_team"], json!(0));
    assert_eq!(res_n.final_states["e_door"].state["state"], json!("closed"));

    let _ = sim.simulate_input("flag_mid", "InputNFDisable", "", 0.5);
    let res_blocked = sim.simulate_input("flag_mid", "CapNF", "", 0.5);
    assert_eq!(
        res_blocked.final_states["e_cap"].state["owner_team"],
        json!(0)
    );
    let _ = sim.simulate_input("flag_mid", "InputNFEnable", "", 0.5);
    let res_nf = sim.simulate_input("flag_mid", "CapNF", "", 0.5);
    assert_eq!(res_nf.final_states["e_cap"].state["owner_team"], json!(1));
    assert!(res_nf.final_states["e_spawn"].disabled);

    // FGD default: emp_cap_point without canNFCap/canImpCap starts non-cappable until enabled.
    let mut default_map = Map::new();
    default_map.entities.push(entity_with_io(
        "e_cap_def",
        "emp_cap_point",
        "flag_default",
        &[],
        Vec::new(),
    ));
    let mut sim_def = IoSimulator::new(&default_map);
    let r_ignored = sim_def.simulate_input("flag_default", "CapNF", "", 0.5);
    assert_eq!(
        r_ignored.final_states["e_cap_def"].state["owner_team"],
        json!(0)
    );
    let _ = sim_def.simulate_input("flag_default", "InputNFEnable", "", 0.5);
    let r_now_ok = sim_def.simulate_input("flag_default", "CapNF", "", 0.5);
    assert_eq!(
        r_now_ok.final_states["e_cap_def"].state["owner_team"],
        json!(1)
    );
}

#[test]
fn empires_resource_point_hides_and_restores_prop_via_input_enable_disable() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_node",
        "emp_resource_point",
        "res_mid",
        &[("Enabled", "1"), ("ResourcesSecond", "1")],
        vec![
            conn("OnDisable", "res_mid_prop", "InputDisable", "", 0.0, -1),
            conn("OnEnable", "res_mid_prop", "InputEnable", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_prop",
        "emp_resource_point_prop",
        "res_mid_prop",
        &[("Enabled", "1")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    let r_built = sim.simulate_input("res_mid", "BuiltImp", "", 1.0);
    assert!(r_built.final_states["e_node"].disabled);
    assert!(r_built.final_states["e_prop"].disabled);
    let r_reopen = sim.simulate_input("res_mid", "InputEnable", "", 1.0);
    assert!(!r_reopen.final_states["e_node"].disabled);
    assert!(!r_reopen.final_states["e_prop"].disabled);
}

#[test]
fn audit_detects_broken_targets_orphan_triggers_and_zero_delay_cycles_with_cap() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_a",
        "logic_relay",
        "relay_a",
        &[],
        vec![
            conn("OnTrigger", "relay_b", "Trigger", "", 0.0, -1),
            conn("OnTrigger", "missing_door", "Open", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_b",
        "logic_relay",
        "relay_b",
        &[],
        vec![conn("OnTrigger", "relay_a", "Trigger", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_orphan",
        "trigger_once",
        "dead_trigger",
        &[],
        Vec::new(),
    ));

    let report = audit_io_logic(&map);
    assert_eq!(report.edge_count, 3);
    assert_eq!(report.broken_targets.len(), 1);
    assert_eq!(report.broken_targets[0].target, "missing_door");
    assert_eq!(report.orphan_triggers, vec!["e_orphan"]);
    assert_eq!(report.zero_delay_cycles.len(), 1);
    assert_eq!(report.zero_delay_cycles[0].entity_ids, vec!["e_a", "e_b"]);

    // Infinite 0-delay cycle must terminate cleanly at the hard event cap without hanging!
    let mut sim = IoSimulator::new(&map).with_max_events(250);
    let res = sim.simulate_trigger("relay_a", "Trigger", 10.0);
    assert!(res.halted_by_limit);
    assert_eq!(res.events_fired, 250);

    // Determinism check: identical repeated runs yield identical serialized trace & states.
    let mut sim2 = IoSimulator::new(&map).with_max_events(250);
    let res2 = sim2.simulate_trigger("relay_a", "Trigger", 10.0);
    assert_eq!(
        serde_json::to_string(&res).unwrap(),
        serde_json::to_string(&res2).unwrap()
    );
}

#[test]
fn audit_accepts_names_given_at_runtime_and_loops_that_cannot_run() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_seat",
        "game_ui",
        "seat",
        &[],
        vec![
            conn(
                "PlayerOn",
                "!activator",
                "AddOutput",
                "targetname pilot",
                0.0,
                -1,
            ),
            conn("PlayerOn", "pilot", "SetHealth", "80", 0.0, -1),
            conn("PlayerOn", "pil*", "SetHealth", "80", 0.0, -1),
            conn("PlayerOff", "nobody", "SetHealth", "80", 0.0, -1),
        ],
    ));
    // Switches itself and its partner off: nothing ever fires again, so this is no loop.
    map.entities.push(entity_with_io(
        "e_one",
        "logic_relay",
        "one",
        &[],
        vec![
            conn("OnTrigger", "one", "Disable", "", 0.0, -1),
            conn("OnTrigger", "two", "CancelPending", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_two",
        "logic_relay",
        "two",
        &[],
        vec![conn("OnTrigger", "one", "Trigger", "", 0.0, -1)],
    ));

    let report = audit_io_logic(&map);
    assert_eq!(report.broken_targets.len(), 1);
    assert_eq!(report.broken_targets[0].target, "nobody");
    assert!(report.zero_delay_cycles.is_empty());

    let res = IoSimulator::new(&map).simulate_input("seat", "PlayerOn", "", 1.0);
    assert!(res.warnings.iter().all(|w| !w.contains("`pilot`")));
}

/// Asking for the money and then taking some of it is no loop: only `Get...` fires `OnGet...`.
#[test]
fn asking_for_a_value_is_no_loop_unless_the_answer_asks_again() {
    let build = |answer_target: &str, answer_input: &str| {
        let mut map = Map::new();
        map.entities.push(entity_with_io(
            "e_match",
            "emp_info_params",
            "match",
            &[],
            vec![conn(
                "OnGetNFResources",
                "can_pay",
                "SetValueCompare",
                "",
                0.0,
                -1,
            )],
        ));
        map.entities.push(entity_with_io(
            "e_pay",
            "logic_compare",
            "can_pay",
            &[],
            vec![conn(
                "OnGreaterThan",
                answer_target,
                answer_input,
                "",
                0.0,
                -1,
            )],
        ));
        map.entities.push(entity_with_io(
            "e_start",
            "logic_relay",
            "start",
            &[],
            vec![conn("OnTrigger", "match", "GetNFResources", "", 0.0, -1)],
        ));
        audit_io_logic(&map).zero_delay_cycles.len()
    };
    assert_eq!(build("match", "ModifyNFResources"), 0);
    assert_eq!(build("match", "GetNFResources"), 1);
    assert_eq!(build("start", "Trigger"), 1);
}

/// A gate that closes itself after it let somebody through is no loop: `SetValue` only stores.
#[test]
fn a_branch_that_sets_itself_is_no_loop_but_one_that_tests_itself_is() {
    let build = |class: &str, output: &str, input: &str| {
        let mut map = Map::new();
        let io = vec![conn(output, "gate", input, "0", 0.0, -1)];
        map.entities
            .push(entity_with_io("e_gate", class, "gate", &[], io));
        audit_io_logic(&map).zero_delay_cycles.len()
    };
    assert_eq!(build("logic_branch", "OnTrue", "SetValue"), 0);
    assert_eq!(build("logic_branch", "OnTrue", "Test"), 1);
    assert_eq!(build("logic_branch", "OnTrue", "SetValueTest"), 1);
    assert_eq!(build("math_counter", "OutValue", "SetValue"), 1);
}
