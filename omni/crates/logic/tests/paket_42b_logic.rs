use omni_logic::{
    EmpiresSimScenario, IoSimulator, PopulationPreset, ResearchSimEvent, simulate_io_with_scenario,
};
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
fn logic_case_invalue_default_pickrandom_and_shuffle_determinism() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_case",
        "logic_case",
        "route_case",
        &[("Case01", "Alpha"), ("Case02", "Beta")],
        vec![
            conn("OnCase01", "ctr_1", "Add", "1", 0.0, -1),
            conn("OnCase02", "ctr_2", "Add", "1", 0.0, -1),
            // Case03 has no Case03 KV, only an OnCase03 output: still valid for random picks!
            conn("OnCase03", "ctr_3", "Add", "1", 0.0, -1),
            conn("OnDefault", "ctr_def", "Add", "1", 0.0, -1),
        ],
    ));
    for (id, name) in [
        ("e_c1", "ctr_1"),
        ("e_c2", "ctr_2"),
        ("e_c3", "ctr_3"),
        ("e_cd", "ctr_def"),
    ] {
        map.entities
            .push(entity_with_io(id, "math_counter", name, &[], Vec::new()));
    }

    let mut sim = IoSimulator::new(&map);
    let r1 = sim.simulate_input("route_case", "InValue", "alpha", 1.0);
    assert_eq!(r1.final_states["e_c1"].state["value"], json!(1.0));
    assert_eq!(
        r1.final_states["e_case"].state["last_case"],
        json!("OnCase01")
    );

    let r_def = sim.simulate_input("route_case", "InValue", "gamma", 1.0);
    assert_eq!(r_def.final_states["e_cd"].state["value"], json!(1.0));
    assert_eq!(
        r_def.final_states["e_case"].state["last_case"],
        json!("OnDefault")
    );

    // PickRandomShuffle cycles through all 3 valid cases without repeating.
    let mut shuf_a = IoSimulator::new(&map);
    let mut shuf_b = IoSimulator::new(&map);
    let mut seen_a = Vec::new();
    let mut seen_b = Vec::new();
    for _ in 0..3 {
        let ra = shuf_a.simulate_input("route_case", "PickRandomShuffle", "", 1.0);
        let rb = shuf_b.simulate_input("route_case", "PickRandomShuffle", "", 1.0);
        let ca = ra.final_states["e_case"].state["last_case"].clone();
        let cb = rb.final_states["e_case"].state["last_case"].clone();
        assert_eq!(ca, cb, "PickRandomShuffle must be deterministic");
        seen_a.push(ca.as_str().unwrap().to_owned());
        seen_b.push(cb.as_str().unwrap().to_owned());
    }
    seen_a.sort();
    assert_eq!(seen_a, vec!["OnCase01", "OnCase02", "OnCase03"]);

    // PickRandom is also deterministic across identical runs.
    let pr1 = IoSimulator::new(&map).simulate_input("route_case", "PickRandom", "", 1.0);
    let pr2 = IoSimulator::new(&map).simulate_input("route_case", "PickRandom", "", 1.0);
    assert_eq!(
        pr1.final_states["e_case"].state["last_case"],
        pr2.final_states["e_case"].state["last_case"]
    );
}

#[test]
fn logic_compare_outputs_and_add_output_dynamic_connections() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_cmp",
        "logic_compare",
        "pop_cmp",
        &[("InitialValue", "0"), ("CompareValue", "20")],
        vec![
            conn("OnLessThan", "c_lt", "Add", "1", 0.0, -1),
            conn("OnEqualTo", "c_eq", "Add", "1", 0.0, -1),
            conn("OnGreaterThan", "c_gt", "Add", "1", 0.0, -1),
            conn("OnNotEqualTo", "c_ne", "Add", "1", 0.0, -1),
        ],
    ));
    for (id, name) in [
        ("e_lt", "c_lt"),
        ("e_eq", "c_eq"),
        ("e_gt", "c_gt"),
        ("e_ne", "c_ne"),
    ] {
        map.entities
            .push(entity_with_io(id, "math_counter", name, &[], Vec::new()));
    }
    map.entities.push(entity_with_io(
        "e_relay",
        "logic_relay",
        "dyn_relay",
        &[],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_door",
        "func_door",
        "dyn_door",
        &[("wait", "-1")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_door2",
        "func_door",
        "dyn_door_comma",
        &[("wait", "-1")],
        Vec::new(),
    ));

    let mut sim = IoSimulator::new(&map);
    let r_lt = sim.simulate_input("pop_cmp", "SetValueCompare", "10", 1.0);
    assert_eq!(r_lt.final_states["e_lt"].state["value"], json!(1.0));
    assert_eq!(r_lt.final_states["e_ne"].state["value"], json!(1.0));
    assert_eq!(r_lt.final_states["e_eq"].state["value"], json!(0.0));

    let r_eq = sim.simulate_input("pop_cmp", "SetValueCompare", "20", 1.0);
    assert_eq!(r_eq.final_states["e_eq"].state["value"], json!(1.0));
    assert_eq!(r_eq.final_states["e_ne"].state["value"], json!(1.0));

    // Mutate CompareValue and targetname via AddOutput <key> <value>, plus non-IO comma KV.
    let _ = sim.simulate_input("pop_cmp", "AddOutput", "CompareValue 15", 1.0);
    let r_gt = sim.simulate_input("pop_cmp", "Compare", "", 1.0);
    assert_eq!(r_gt.final_states["e_gt"].state["value"], json!(1.0));
    assert_eq!(r_gt.final_states["e_ne"].state["value"], json!(2.0));

    let r_kv = sim.simulate_input("dyn_relay", "AddOutput", "rendercolor 255,128,0", 1.0);
    assert_eq!(
        r_kv.final_states["e_relay"].state["overrides"]["rendercolor"],
        json!("255,128,0")
    );
    let _ = sim.simulate_input("dyn_relay", "AddOutput", "targetname renamed_relay", 1.0);
    // Append colon and comma dynamic runtime connections, then trigger by the new targetname.
    let _ = sim.simulate_input(
        "renamed_relay",
        "AddOutput",
        "OnTrigger dyn_door:Open::0.2:1",
        1.0,
    );
    let _ = sim.simulate_input(
        "renamed_relay",
        "AddOutput",
        "OnTrigger dyn_door_comma,Open,,0.1,1",
        1.0,
    );
    // Non-`On*` output with colon delimiter (e.g. `OutValue tgt:SetValue`) also appends I/O.
    let _ = sim.simulate_input("pop_cmp", "AddOutput", "OutValue c_eq:Add:1", 1.0);
    let r_dyn = sim.simulate_input("renamed_relay", "Trigger", "", 1.0);
    assert_eq!(r_dyn.final_states["e_door"].state["state"], json!("open"));
    assert_eq!(r_dyn.final_states["e_door2"].state["state"], json!("open"));
    assert!(
        r_dyn
            .trace
            .iter()
            .any(|t| t.target_id == "e_door" && (t.time_s - 0.2).abs() < 1e-6)
    );
    let r_non_on = sim.simulate_trigger("pop_cmp", "OutValue", 1.0);
    assert_eq!(r_non_on.final_states["e_eq"].state["value"], json!(2.0));
}

#[test]
fn multihop_caller_vs_activator_semantics() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_actor",
        "logic_relay",
        "hero_actor",
        &[],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_btn",
        "func_button",
        "chain_btn",
        &[("wait", "-1")],
        vec![conn("OnPressed", "chain_relay", "Trigger", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_relay",
        "logic_relay",
        "chain_relay",
        &[],
        vec![conn("OnTrigger", "chain_target", "Trigger", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_target",
        "logic_relay",
        "chain_target",
        &[],
        vec![
            conn("OnTrigger", "!caller", "Disable", "", 0.0, -1),
            conn("OnTrigger", "!activator", "Lock", "", 0.0, -1),
            conn(
                "OnTrigger",
                "!activator",
                "AddOutput",
                "activated 1",
                0.0,
                -1,
            ),
        ],
    ));

    // Default initiator is chain_btn: !caller == chain_relay, !activator == chain_btn.
    let res = IoSimulator::new(&map).simulate_trigger("chain_btn", "Press", 2.0);
    assert!(res.final_states["e_relay"].disabled);
    assert!(!res.final_states["e_btn"].disabled);
    assert_eq!(res.final_states["e_btn"].state["locked"], json!(true));
    assert!(!res.final_states["e_target"].disabled);

    // Explicit initiator hero_actor: !caller == chain_relay, !activator == hero_actor.
    let res_act = IoSimulator::new(&map).simulate_trigger_with_activator(
        "chain_btn",
        "Press",
        Some("hero_actor"),
        2.0,
    );
    assert!(res_act.final_states["e_relay"].disabled);
    assert_eq!(res_act.final_states["e_btn"].state["locked"], json!(false));
    assert_eq!(
        res_act.final_states["e_actor"].state["overrides"]["activated"],
        json!("1")
    );
}

#[test]
fn empires_playercount_listener_scales_14p_32p_64p() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_pl",
        "emp_logic_playercount_listener",
        "pop_listener",
        &[("TeamNum", "0"), ("AliveOnly", "0")],
        vec![
            conn("OutValue", "pop_ctr", "SetValue", "", 0.0, -1),
            conn("OnGetValue", "poll_ctr", "SetValue", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_pl_nf_alive",
        "emp_logic_playercount_listener",
        "pop_nf_alive",
        &[("TeamNum", "2"), ("AliveOnly", "1")],
        vec![conn("OutValue", "nf_alive_ctr", "SetValue", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_ctr",
        "math_counter",
        "pop_ctr",
        &[],
        vec![conn("OutValue", "pop_cmp", "SetValueCompare", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_cmp",
        "logic_compare",
        "pop_cmp",
        &[("CompareValue", "24")],
        vec![
            conn("OnGreaterThan", "flank_door", "Open", "", 0.0, -1),
            conn("OnLessThan", "flank_door", "Close", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_door",
        "func_door",
        "flank_door",
        &[("wait", "-1")],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_poll",
        "math_counter",
        "poll_ctr",
        &[],
        Vec::new(),
    ));
    map.entities.push(entity_with_io(
        "e_nf_alive",
        "math_counter",
        "nf_alive_ctr",
        &[],
        Vec::new(),
    ));

    for (preset, expected_total, expected_door, expected_nf_alive) in [
        (PopulationPreset::Seeder14, 14.0, "closed", 4.0),
        (PopulationPreset::Mid32, 32.0, "open", 8.0),
        (PopulationPreset::Full64, 64.0, "open", 16.0),
    ] {
        let mut sc = EmpiresSimScenario::from_preset(preset);
        sc.alive_ratio = 0.5;
        let res = simulate_io_with_scenario(&map, None, None, sc, 2.0);
        assert_eq!(
            res.final_states["e_ctr"].state["value"],
            json!(expected_total)
        );
        assert_eq!(
            res.final_states["e_door"].state["state"],
            json!(expected_door)
        );
        assert_eq!(
            res.final_states["e_nf_alive"].state["value"],
            json!(expected_nf_alive)
        );
    }

    // Stimulus GetValue + SetPlayers on disabled listener vs enabled listener.
    let mut sim = IoSimulator::new(&map).with_scenario(EmpiresSimScenario::for_population(14));
    let r_poll = sim.simulate_input("pop_listener", "GetValue", "", 1.0);
    assert_eq!(r_poll.final_states["e_poll"].state["value"], json!(14.0));
    let r_set = sim.simulate_input("pop_listener", "SetPlayers", "40", 1.0);
    assert_eq!(r_set.final_states["e_ctr"].state["value"], json!(40.0));
    assert_eq!(r_set.final_states["e_door"].state["state"], json!("open"));
}

#[test]
fn empires_resource_ticket_and_research_listeners_filter_cleanly() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_res_l",
        "emp_logic_resource_listener",
        "res_nf",
        &[("TeamNum", "2")],
        vec![
            conn("OutValue", "res_ctr", "SetValue", "", 0.0, -1),
            conn("OnGetValue", "res_poll", "SetValue", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_tkt_l",
        "emp_logic_ticket_listener",
        "tkt_be",
        &[("TeamNum", "3")],
        vec![
            conn("OutValue", "tkt_ctr", "SetValue", "", 0.0, -1),
            conn("OnGetValue", "tkt_poll", "SetValue", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_r_tank",
        "emp_logic_research_listener",
        "res_nf_tank",
        &[("TeamNum", "2"), ("ResearchName", "Medium Tank")],
        vec![conn("OnResearchEvent", "tank_ctr", "Add", "1", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_r_be",
        "emp_logic_research_listener",
        "res_be_starve",
        &[
            ("TeamNum", "3"),
            ("ResearchName", "All"),
            ("ListenForCompleted", "0"),
            ("ListenForBegun", "1"),
            ("ListenForStarved", "1"),
        ],
        vec![conn("OnResearchEvent", "be_ctr", "Add", "1", 0.0, -1)],
    ));
    for (id, name) in [
        ("e_rc", "res_ctr"),
        ("e_rp", "res_poll"),
        ("e_tc", "tkt_ctr"),
        ("e_tp", "tkt_poll"),
        ("e_tk", "tank_ctr"),
        ("e_bc", "be_ctr"),
    ] {
        map.entities
            .push(entity_with_io(id, "math_counter", name, &[], Vec::new()));
    }

    let mut sc = EmpiresSimScenario::for_population(32);
    sc.nf_resources = 750.0;
    sc.be_tickets = 180;
    sc.research_events = vec![
        ResearchSimEvent::new(0.5, 2, "completed", "medium tank"), // matches NF tank
        ResearchSimEvent::new(0.6, 3, "completed", "Medium Tank"), // wrong team
        ResearchSimEvent::new(0.7, 2, "completed", "Light Tank"),  // wrong name
        ResearchSimEvent::new(0.8, 2, "begun", "Medium Tank"),     // wrong kind
        ResearchSimEvent::new(1.0, 3, "begun", "Heavy Tank"),      // matches BE begun
        ResearchSimEvent::new(1.2, 3, "starved", "Heavy Tank"),    // matches BE starved
        ResearchSimEvent::new(1.4, 2, "bogus_kind", "Armor"),      // emits warning
    ];

    let mut sim = IoSimulator::new(&map).with_scenario(sc);
    let r = sim.simulate_empires_scenario(3.0);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("bogus_kind") && w.contains("Armor")),
        "unrecognized research event_kind must emit a warning"
    );
    assert_eq!(r.final_states["e_rc"].state["value"], json!(750.0));
    assert_eq!(r.final_states["e_tc"].state["value"], json!(180.0));
    assert_eq!(r.final_states["e_tk"].state["value"], json!(1.0));
    assert_eq!(r.final_states["e_bc"].state["value"], json!(2.0));

    // Stimulus inputs: SetResources, SetTickets, FireResearch, GetValue.
    let _ = sim.simulate_input("res_nf", "SetResources", "420", 1.0);
    let r_rp = sim.simulate_input("res_nf", "GetValue", "", 1.0);
    assert_eq!(r_rp.final_states["e_rc"].state["value"], json!(420.0));
    assert_eq!(r_rp.final_states["e_rp"].state["value"], json!(420.0));

    let _ = sim.simulate_input("tkt_be", "SetTickets", "95", 1.0);
    let r_tp = sim.simulate_input("tkt_be", "GetValue", "", 1.0);
    assert_eq!(r_tp.final_states["e_tc"].state["value"], json!(95.0));
    assert_eq!(r_tp.final_states["e_tp"].state["value"], json!(95.0));

    let r_fr = sim.simulate_input(
        "res_nf_tank",
        "FireResearch",
        "2:completed:Medium Tank",
        1.0,
    );
    assert_eq!(r_fr.final_states["e_tk"].state["value"], json!(2.0));
}

#[test]
fn empires_resource_drain_priority_starvation_recovery_and_reach_limit() {
    let mut map = Map::new();
    map.entities.push(entity_with_io(
        "e_res_l",
        "emp_logic_resource_listener",
        "nf_res_listener",
        &[("TeamNum", "2")],
        vec![conn("OutValue", "nf_res_ctr", "SetValue", "", 0.0, -1)],
    ));
    map.entities.push(entity_with_io(
        "e_drain_hi",
        "emp_logic_resource_drain",
        "drain_hi",
        &[
            ("TeamNum", "2"),
            ("DrainAmount", "40"),
            ("DrainPriority", "5"),
            ("ResourceLimit", "80"),
        ],
        vec![
            conn("OnReachLimit", "limit_ctr", "Add", "1", 0.0, -1),
            conn("OnGetValueTotal", "hi_tot_ctr", "SetValue", "", 0.0, -1),
        ],
    ));
    map.entities.push(entity_with_io(
        "e_drain_lo",
        "emp_logic_resource_drain",
        "drain_lo",
        &[
            ("TeamNum", "2"),
            ("DrainAmount", "40"),
            ("DrainPriority", "1"),
            ("ResourceLimit", "-1"),
        ],
        vec![
            conn("OnStartStarve", "start_starve_ctr", "Add", "1", 0.0, -1),
            conn("OnEndStarve", "end_starve_ctr", "Add", "1", 0.0, -1),
            conn("OnGetValueStarved", "is_starved_ctr", "Add", "1", 0.0, -1),
            conn("OnGetValueHealthy", "is_healthy_ctr", "Add", "1", 0.0, -1),
        ],
    ));
    for (id, name) in [
        ("e_res_c", "nf_res_ctr"),
        ("e_lim", "limit_ctr"),
        ("e_htot", "hi_tot_ctr"),
        ("e_ss", "start_starve_ctr"),
        ("e_es", "end_starve_ctr"),
        ("e_is", "is_starved_ctr"),
        ("e_ih", "is_healthy_ctr"),
    ] {
        map.entities
            .push(entity_with_io(id, "math_counter", name, &[], Vec::new()));
    }

    let mut sc = EmpiresSimScenario::for_population(32);
    sc.nf_resources = 130.0; // t=1: hi=40 (90), lo=40 (50). t=2: hi=40 (10, limit!), lo starves!
    let mut sim = IoSimulator::new(&map).with_scenario(sc.clone());
    let r = sim.simulate_empires_scenario(3.5);
    assert!(r.final_states["e_drain_hi"].disabled);
    assert_eq!(
        r.final_states["e_drain_hi"].state["limit_reached"],
        json!(true)
    );
    assert_eq!(
        r.final_states["e_drain_hi"].state["total_collected"],
        json!(80.0)
    );
    assert_eq!(r.final_states["e_lim"].state["value"], json!(1.0));
    assert_eq!(r.final_states["e_drain_lo"].state["starved"], json!(true));
    assert_eq!(r.final_states["e_ss"].state["value"], json!(1.0));
    assert_eq!(r.final_states["e_res_c"].state["value"], json!(10.0));

    // Poll starved & total, then replenish NF resources so drain_lo recovers with OnEndStarve.
    let _ = sim.simulate_input("drain_lo", "GetIsStarved", "", 0.0);
    let _ = sim.simulate_input("drain_hi", "GetTotalCollected", "", 0.0);
    let _ = sim.simulate_input("drain_hi", "ResetTotalCollected", "", 0.0);
    let r_rec = sim.simulate_input("nf_res_listener", "SetResources", "200", 1.2);
    assert_eq!(r_rec.final_states["e_is"].state["value"], json!(1.0));
    assert_eq!(r_rec.final_states["e_htot"].state["value"], json!(80.0));
    assert_eq!(
        r_rec.final_states["e_drain_hi"].state["total_collected"],
        json!(0.0)
    );
    assert_eq!(r_rec.final_states["e_es"].state["value"], json!(1.0));
    assert_eq!(
        r_rec.final_states["e_drain_lo"].state["starved"],
        json!(false)
    );
    let r_h = sim.simulate_input("drain_lo", "GetIsStarved", "", 0.0);
    assert_eq!(r_h.final_states["e_ih"].state["value"], json!(1.0));

    // Determinism across fresh identical runs.
    let d1 = simulate_io_with_scenario(&map, None, None, sc.clone(), 3.5);
    let d2 = simulate_io_with_scenario(&map, None, None, sc, 3.5);
    assert_eq!(
        serde_json::to_string(&d1).unwrap(),
        serde_json::to_string(&d2).unwrap()
    );
}
