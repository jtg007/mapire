//! Paket 6.1a tests: Empires FGD trap guardians and `2^N` spawn-chain deadlock prover.

use glam::DVec3;
use omni_checks::{CheckFinding, CheckReport, Severity, SuggestedFix, run_all_checks};
use omni_map::{Block, Entity, IoConnection, Map};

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

fn io_conn(output: &str, target: &str, input: &str) -> IoConnection {
    IoConnection {
        output: output.to_owned(),
        target: target.to_owned(),
        input: input.to_owned(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    }
}

fn make_box(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn clean_starter() -> Map {
    let mut map = Map::new();
    let (h, t) = (3072.0, 64.0);
    let mut floor = make_box(
        "floor",
        [-h - t, -h - t, -t],
        [h + t, h + t, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    );
    for f in &mut floor.faces {
        f.lightmap_scale = 64;
    }
    map.blocks.push(floor);
    for (id, lo, hi) in [
        ("sky_top", [-h - t, -h - t, h], [h + t, h + t, h + t]),
        ("sky_w", [-h - t, -h, 0.0], [-h, h, h]),
        ("sky_e", [h, -h, 0.0], [h + t, h, h]),
        ("sky_s", [-h - t, -h - t, 0.0], [h + t, -h, h]),
        ("sky_n", [-h - t, h, 0.0], [h + t, h + t, h]),
    ] {
        map.blocks.push(make_box(id, lo, hi, "TOOLS/TOOLSSKYBOX"));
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
            .with_property("NFRes", "500")
            .with_property("AllowedTeams", "0"),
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
    for (id, cls, pos) in [
        ("be_rax", "emp_building_imp_barracks", "-640 256 16"),
        ("nf_rax", "emp_building_nf_barracks", "640 -256 16"),
    ] {
        map.entities.push(
            Entity::point(id, cls)
                .with_property("origin", pos)
                .with_property("startBuilt", "1"),
        );
    }
    for (rf, cls, rp, pp, pos) in [
        (
            "be_ref",
            "emp_building_imp_refinery",
            "r1",
            "rp1",
            "-640 -256 16",
        ),
        (
            "nf_ref",
            "emp_building_nf_refinery",
            "r2",
            "rp2",
            "640 256 16",
        ),
    ] {
        map.entities.push(
            Entity::point(rf, cls)
                .with_property("origin", pos)
                .with_property("target", rp)
                .with_property("startBuilt", "1"),
        );
        let mut node = Entity::point(rp, "emp_resource_point")
            .with_property("targetname", rp)
            .with_property("origin", pos);
        node.connections
            .push(io_conn("OnDisable", pp, "InputDisable"));
        node.connections
            .push(io_conn("OnEnable", pp, "InputEnable"));
        map.entities.push(node);
        map.entities.push(
            Entity::point(pp, "emp_resource_point_prop")
                .with_property("targetname", pp)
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
fn clean_starter_emits_zero_fgd_or_61a_findings() {
    let rep = run_all_checks(&clean_starter());
    assert_eq!(
        (rep.error_count(), rep.warning_count()),
        (0, 0),
        "{:#?}",
        rep.findings
    );
}

#[test]
fn empires_fgd_traps_flag_and_clear_on_fixed_entities() {
    let mut map = clean_starter();
    map.entities
        .iter_mut()
        .find(|e| e.id == "params")
        .unwrap()
        .properties
        .insert("AllowedTeams".to_owned(), "1".to_owned());
    map.entities.push(
        Entity::brush(
            "nav1",
            "func_nav_blocker",
            vec![make_box(
                "nb",
                [0.0, 0.0, 0.0],
                [32.0, 32.0, 32.0],
                "TOOLS/TOOLSTRIGGER",
            )],
        )
        .with_property("teamToBlock", "1"),
    );
    map.entities.push(
        Entity::brush(
            "eng1",
            "emp_eng_map_brush",
            vec![make_box(
                "eb",
                [64.0, 0.0, 0.0],
                [96.0, 32.0, 32.0],
                "DEV/DEV_MEASUREWALL01A",
            )],
        )
        .with_property("initialOwner", "4")
        .with_property("solidOnSpawn", "1")
        .with_property("Health", "150")
        .with_property("MaximumHealth", "100"),
    );
    map.entities.push(
        Entity::brush(
            "rep1",
            "emp_vehicle_repair_brush",
            vec![make_box(
                "rb",
                [128.0, 0.0, 0.0],
                [160.0, 32.0, 32.0],
                "TOOLS/TOOLSTRIGGER",
            )],
        )
        .with_property("Enabled", "1")
        .with_property("BEEnabled", "0")
        .with_property("NFEnabled", "0"),
    );
    map.entities.push(
        Entity::brush(
            "rep_zero",
            "emp_vehicle_repair_brush",
            vec![make_box(
                "rb2",
                [192.0, 0.0, 0.0],
                [224.0, 32.0, 32.0],
                "TOOLS/TOOLSTRIGGER",
            )],
        )
        .with_property("AmountToRepair", "0")
        .with_property("AmmoToGive", "0"),
    );
    map.entities
        .push(Entity::point("spn_empty", "emp_vehicle_spawn_brush").with_property("Enabled", "1"));
    map.entities
        .iter_mut()
        .find(|e| e.id == "r1")
        .unwrap()
        .connections
        .clear();

    let rep = run_all_checks(&map);
    let team_f = find(&rep, "empires_team_id_trap");
    assert_eq!(team_f.severity, Severity::Warning);
    assert_eq!(team_f.target_ids, ["params", "nav1", "eng1"]);
    let stfu = find(&rep, "eng_brush_solidonspawn_trap");
    assert_eq!(stfu.severity, Severity::Error);
    assert_eq!(
        stfu.fix,
        Some(SuggestedFix::RenameEntityKey {
            entity_ids: vec!["eng1".to_owned()],
            old_key: "solidOnSpawn".to_owned(),
            new_key: "STFU".to_owned(),
        })
    );
    assert_eq!(
        find(&rep, "eng_brush_health_exceeds_max").severity,
        Severity::Warning
    );
    assert_eq!(
        find(&rep, "vehicle_brush_inert_trap").target_ids,
        ["rep1", "rep_zero", "spn_empty"]
    );
    assert_eq!(find(&rep, "refinery_prop_io_missing").target_ids, ["r1"]);

    for ent in &mut map.entities {
        match ent.id.as_str() {
            "params" => {
                ent.properties
                    .insert("AllowedTeams".to_owned(), "0".to_owned());
            }
            "nav1" => {
                ent.properties
                    .insert("teamToBlock".to_owned(), "2".to_owned());
            }
            "eng1" => {
                ent.properties
                    .insert("initialOwner".to_owned(), "2".to_owned());
                ent.properties.remove("solidOnSpawn");
                ent.properties.insert("STFU".to_owned(), "1".to_owned());
                ent.properties.insert("Health".to_owned(), "100".to_owned());
            }
            "rep1" => {
                ent.properties
                    .insert("NFEnabled".to_owned(), "1".to_owned());
            }
            "rep_zero" => {
                ent.properties
                    .insert("AmountToRepair".to_owned(), "1".to_owned());
            }
            "r1" => {
                ent.connections
                    .push(io_conn("OnDisable", "rp1", "InputDisable"));
            }
            _ => {}
        }
    }
    map.entities.retain(|e| e.id != "spn_empty");
    let fixed = run_all_checks(&map);
    for code in [
        "empires_team_id_trap",
        "eng_brush_solidonspawn_trap",
        "eng_brush_health_exceeds_max",
        "vehicle_brush_inert_trap",
        "refinery_prop_io_missing",
    ] {
        assert!(
            !has_code(&fixed, code),
            "unexpected {code}: {:#?}",
            fixed.findings
        );
    }
}

#[test]
fn flag_push_integrity_and_2n_spawn_chain_deadlock_prover() {
    let mut map = Map::sealed_test_room().unwrap();
    for (id, pn, owner, cnf, cbe) in [
        ("cp1", "1", "2", "1", "1"),
        ("cp2", "2", "2", "1", "1"),
        ("cp_dup", "1", "3", "0", "0"),
    ] {
        map.entities.push(
            Entity::point(id, "emp_cap_point")
                .with_property("pointNumber", pn)
                .with_property("initialOwner", owner)
                .with_property("canNFCap", cnf)
                .with_property("canImpCap", cbe),
        );
    }
    map.entities.push(
        Entity::point("nf_p2", "emp_info_player_nf")
            .with_property("origin", "128 128 8")
            .with_property("pointNumber", "2")
            .with_property("spawnEnabled", "1"),
    );
    map.entities.push(
        Entity::point("nf_bad_pn", "emp_info_player_nf")
            .with_property("origin", "192 128 8")
            .with_property("pointNumber", "9")
            .with_property("spawnEnabled", "1"),
    );

    let rep = run_all_checks(&map);
    assert_eq!(
        find(&rep, "cap_point_duplicate_number").severity,
        Severity::Error
    );
    assert_eq!(
        find(&rep, "spawn_unknown_point_number").target_ids,
        ["nf_bad_pn"]
    );
    assert_eq!(find(&rep, "cap_point_uncapturable").target_ids, ["cp_dup"]);
    // Nobody can capture `cp_dup`, so only the others need a number of players.
    let empty = find(&rep, "cap_point_without_players");
    assert!(!empty.target_ids.is_empty() && !empty.target_ids.contains(&"cp_dup".to_owned()));
    let mut staffed = map.clone();
    for cap in &mut staffed.entities {
        for key in ["playersRequiredNF", "playersRequiredImp"] {
            cap.properties.insert(key.to_owned(), "1".to_owned());
        }
    }
    let rep = run_all_checks(&staffed);
    assert!(
        rep.findings
            .iter()
            .all(|f| f.code != "cap_point_without_players")
    );
    let dl = find(&rep, "spawn_chain_deadlock");
    assert_eq!(dl.severity, Severity::Error);
    assert!(dl.message_en.contains("BE") && dl.message_en.contains("initial"));

    // Remove cp_dup and add BE base spawn; NF still deadlocks in [P1=NF, P2=BE].
    map.entities.retain(|e| e.id != "cp_dup");
    map.entities.push(
        Entity::point("be_base", "emp_info_player_imp")
            .with_property("origin", "64 128 8")
            .with_property("pointNumber", "0")
            .with_property("spawnEnabled", "1"),
    );
    let nf_rep = run_all_checks(&map);
    let nf_dl = find(&nf_rep, "spawn_chain_deadlock");
    assert!(nf_dl.message_en.contains("NF") && nf_dl.message_de.contains("NF"));
    assert!(nf_dl.message_en.contains("P1=NF, P2=BE"));

    map.entities
        .iter_mut()
        .find(|e| e.id == "nf_bad_pn")
        .unwrap()
        .properties
        .insert("pointNumber".to_owned(), "1".to_owned());
    let ok = run_all_checks(&map);
    for code in [
        "cap_point_duplicate_number",
        "spawn_unknown_point_number",
        "cap_point_uncapturable",
        "spawn_chain_deadlock",
    ] {
        assert!(
            !has_code(&ok, code),
            "unexpected {code}: {:#?}",
            ok.findings
        );
    }

    // I/O-induced deadlock: cp1 OnImpCap disables NF's only base spawn while NF still holds cp2.
    let mut io_map = Map::sealed_test_room().unwrap();
    let mut cp1 = Entity::point("cp1", "emp_cap_point")
        .with_property("pointNumber", "1")
        .with_property("initialOwner", "2")
        .with_property("canNFCap", "1")
        .with_property("canImpCap", "1");
    cp1.connections
        .push(io_conn("OnImpCap", "nf_base", "InputDisable"));
    io_map.entities.push(cp1);
    io_map.entities.push(
        Entity::point("cp2", "emp_cap_point")
            .with_property("pointNumber", "2")
            .with_property("initialOwner", "2")
            .with_property("canNFCap", "1")
            .with_property("canImpCap", "1"),
    );
    io_map.entities.push(
        Entity::point("nf_base", "emp_info_player_nf")
            .with_property("targetname", "nf_base")
            .with_property("origin", "64 128 8")
            .with_property("pointNumber", "0")
            .with_property("spawnEnabled", "1"),
    );
    let io_rep = run_all_checks(&io_map);
    let io_dl = find(&io_rep, "spawn_chain_deadlock");
    assert!(
        io_dl.message_en.contains("P1=BE, P2=NF"),
        "msg={}",
        io_dl.message_en
    );
}

#[test]
fn refinery_io_strict_and_barracks_exempt_from_deadlock_plus_wildcard_and_teamowner() {
    // (a) Unrelated target OR wrong input (Kill) must still trigger refinery_prop_io_missing.
    for (target, input) in [("other_prop", "InputDisable"), ("rp1", "Kill")] {
        let mut map = clean_starter();
        let r1 = map.entities.iter_mut().find(|e| e.id == "r1").unwrap();
        r1.connections = vec![io_conn("OnDisable", target, input)];
        let rep = run_all_checks(&map);
        assert_eq!(
            find(&rep, "refinery_prop_io_missing").target_ids,
            ["r1"],
            "expected missing warning for ({target}, {input})"
        );
    }

    // (b) Invalid emp_cap_point.teamOwner triggers empires_team_id_trap.
    let mut bad_owner = Map::sealed_test_room().unwrap();
    bad_owner.entities.push(
        Entity::point("cp_to", "emp_cap_point")
            .with_property("pointNumber", "1")
            .with_property("teamOwner", "3"),
    );
    assert_eq!(
        find(&run_all_checks(&bad_owner), "empires_team_id_trap").target_ids,
        ["cp_to"]
    );

    // (c) Conquest/Hybrid map with built NF barracks + 3 flags (Flag 2 has no spawns): no deadlock
    //     while barracks stands, deadlock once barracks is removed.
    let mut hybrid = Map::sealed_test_room().unwrap();
    for (id, pn, owner) in [("cp1", "1", "2"), ("cp2", "2", "2"), ("cp3", "3", "3")] {
        hybrid.entities.push(
            Entity::point(id, "emp_cap_point")
                .with_property("pointNumber", pn)
                .with_property("initialOwner", owner)
                .with_property("canNFCap", "1")
                .with_property("canImpCap", "1"),
        );
    }
    hybrid.entities.push(
        Entity::point("nf_p1", "emp_info_player_nf")
            .with_property("origin", "64 128 8")
            .with_property("pointNumber", "1")
            .with_property("spawnEnabled", "1"),
    );
    hybrid.entities.push(
        Entity::point("be_base", "emp_info_player_imp")
            .with_property("origin", "128 128 8")
            .with_property("pointNumber", "0")
            .with_property("spawnEnabled", "1"),
    );
    hybrid
        .entities
        .push(Entity::point("nf_rax", "emp_building_nf_barracks").with_property("startBuilt", "1"));
    hybrid.entities.push(
        Entity::point("be_rax", "emp_building_imp_barracks").with_property("startBuilt", "1"),
    );
    assert!(
        !has_code(&run_all_checks(&hybrid), "spawn_chain_deadlock"),
        "built barracks must prevent spawn_chain_deadlock false positives"
    );
    hybrid.entities.retain(|e| e.id != "nf_rax");
    let no_rax = run_all_checks(&hybrid);
    let no_rax_dl = find(&no_rax, "spawn_chain_deadlock");
    assert!(
        no_rax_dl.message_en.contains("NF") && no_rax_dl.message_en.contains("P2=NF"),
        "msg={}",
        no_rax_dl.message_en
    );

    // (d) Trailing '*' wildcard on cap-point I/O disables matching spawn targetname.
    let mut wc = Map::sealed_test_room().unwrap();
    let mut cp1 = Entity::point("cp1", "emp_cap_point")
        .with_property("pointNumber", "1")
        .with_property("initialOwner", "2")
        .with_property("canNFCap", "1")
        .with_property("canImpCap", "1");
    cp1.connections
        .push(io_conn("OnImpCap", "nf_base*", "InputDisable"));
    wc.entities.push(cp1);
    wc.entities.push(
        Entity::point("cp2", "emp_cap_point")
            .with_property("pointNumber", "2")
            .with_property("initialOwner", "2")
            .with_property("canNFCap", "1")
            .with_property("canImpCap", "1"),
    );
    wc.entities.push(
        Entity::point("nf_base_01", "emp_info_player_nf")
            .with_property("targetname", "nf_base_01")
            .with_property("origin", "64 128 8")
            .with_property("pointNumber", "0")
            .with_property("spawnEnabled", "1"),
    );
    let wc_rep = run_all_checks(&wc);
    assert!(
        find(&wc_rep, "spawn_chain_deadlock")
            .message_en
            .contains("P1=BE, P2=NF")
    );
}

#[test]
fn eng_brush_enable_resolidifies_trap_flags_stfu_1_with_input_enable() {
    let mut map = Map::sealed_test_room().unwrap();
    let mut br = Entity::point("b_eng", "emp_eng_map_brush")
        .with_property("targetname", "be_bridge")
        .with_property("initialOwner", "1")
        .with_property("STFU", "1")
        .with_property("Health", "750")
        .with_property("MaximumHealth", "750");
    br.blocks.push(make_box(
        "b1",
        [0.0, 0.0, 0.0],
        [64.0, 64.0, 16.0],
        "CONCRETE/CONCRETEWALL001A",
    ));
    map.entities.push(br);

    let mut relay = Entity::point("rl_hit", "logic_relay").with_property("targetname", "rl_hit");
    relay
        .connections
        .push(io_conn("OnTrigger", "be_bridge", "InputDisable"));
    relay
        .connections
        .push(io_conn("OnTrigger", "be_bridge", "InputNeutralEnable"));
    map.entities.push(relay);

    let rep = run_all_checks(&map);
    assert_eq!(
        find(&rep, "eng_brush_enable_resolidifies_trap").target_ids,
        ["b_eng"]
    );

    let br_mut = map.entities.iter_mut().find(|e| e.id == "b_eng").unwrap();
    br_mut.properties.insert("STFU".to_owned(), "0".to_owned());
    br_mut
        .properties
        .insert("initialOwner".to_owned(), "0".to_owned());
    br_mut
        .properties
        .insert("Health".to_owned(), "25".to_owned());
    let clean = run_all_checks(&map);
    assert!(!has_code(&clean, "eng_brush_enable_resolidifies_trap"));
}
