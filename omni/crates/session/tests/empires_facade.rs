use omni_session::{DescribeKind, Session};

#[test]
fn empires_starter_visibility_and_assets_facade() {
    let mut session = Session::new_empires_starter().expect("create empires starter");
    assert!(!session.map().blocks.is_empty());
    assert!(session.map().entities.len() >= 10);
    assert!(session.metadata().fog.farz >= 49_152.0);

    // Visibility: H / Shift+H / Alt+H
    let first_id = session.map().blocks[0].id.clone();
    let second_id = session.map().blocks[1].id.clone();
    session.set_selection([first_id.clone()]);
    session.hide_selection();
    assert!(session.hidden_ids().contains(&first_id));
    assert!(session.selection().is_empty());

    session.unhide_all();
    assert!(session.hidden_ids().is_empty());

    session.set_selection([second_id.clone()]);
    session.isolate_selection();
    assert!(!session.hidden_ids().contains(&second_id));
    assert!(session.hidden_ids().contains(&first_id));

    session.unhide_all();
    assert!(session.hidden_ids().is_empty());

    // Assets & FGD facade (real Empires VPK/FGD on Linux, graceful fallback on Wine)
    let mats = session.search_materials("dev", 10);
    assert!(!mats.is_empty());
    let classes = session.search_entity_classes("door", 10);
    assert!(classes.iter().any(|c| c.classname == "func_door"));
    let door = session.fgd_class("func_door").expect("func_door in FGD");
    assert!((1..=5).contains(&door.essential_fields.len()));

    // Describe covers all 5 new Stufe 2 commands
    for cmd in [
        "rotate",
        "duplicate",
        "extrude_face",
        "clip_block",
        "fit_texture",
    ] {
        let doc = Session::describe(DescribeKind::Command, cmd).expect("describe new command");
        assert!(doc.example.is_some());
    }
}

#[test]
fn guardian_target_players_autofix_and_io_logic() {
    use omni_session::{Command, PositionSpec, Severity};
    use std::collections::BTreeMap;

    let mut session = Session::new_empires_starter().expect("create empires starter");
    assert_eq!(session.target_players(), 64);

    // Target players clamps cleanly to 2..=64 and scales edict/vehicle headroom.
    session.set_target_players(128);
    assert_eq!(session.target_players(), 64);
    session.set_target_players(1);
    assert_eq!(session.target_players(), 2);
    session.set_target_players(16);
    assert_eq!(session.target_players(), 16);

    let r16 = session.run_checks();
    let r64 = session.run_checks_for_players(64);
    assert_eq!(r16.target_players, 16);
    assert_eq!(r64.target_players, 64);
    assert!(r16.headroom.max_static_edicts > r64.headroom.max_static_edicts);
    assert!(r16.headroom.estimated_buildable_vehicles > r64.headroom.estimated_buildable_vehicles);

    // Introduce fixable issues: farz = -1 on fog controller + foliage prop missing VRAD flags.
    let fog_id = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("fog controller")
        .id
        .clone();
    session
        .apply(&[
            Command::Set {
                target: fog_id.clone(),
                properties: BTreeMap::from([("farz".to_owned(), "-1".to_owned())]),
                remove: Vec::new(),
            },
            Command::Object {
                name: Some("pine1".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 16.0)),
                properties: BTreeMap::from([(
                    "model".to_owned(),
                    "models/props_foliage/tree_pine01.mdl".to_owned(),
                )]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("introduce issues");

    let before = session.run_checks();
    assert_eq!(before.overall, Severity::Error);
    assert!(
        before
            .findings
            .iter()
            .any(|f| f.code == "farz_non_positive_trap")
    );

    let undo_before = session.history().undo_len();
    let fix = session
        .apply_suggested_fixes(None)
        .expect("apply suggested fixes");
    assert!(fix.commands_run >= 1);
    assert!(
        fix.applied_codes
            .iter()
            .any(|c| c == "farz_non_positive_trap")
    );
    assert_eq!(fix.undo_depth, undo_before + 1);

    let after = session.run_checks();
    assert!(
        !after
            .findings
            .iter()
            .any(|f| f.code == "farz_non_positive_trap")
    );

    // 1-click Auto-Fix is 100% Undoable in a single step.
    session.undo().expect("undo auto-fix");
    let undone = session.run_checks();
    assert!(
        undone
            .findings
            .iter()
            .any(|f| f.code == "farz_non_positive_trap")
    );

    // I/O audit & simulator facade work cleanly on Session.
    let io_audit = session.audit_io_logic();
    assert_eq!(io_audit.broken_targets.len(), 0);
    let sim = session.simulate_io_trigger("nonexistent", "OnPressed", 5.0);
    assert_eq!(sim.events_fired, 0);
}

#[cfg(not(windows))]
#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn session_play_compiles_sealed_starter_and_captures_leak_on_open_room() {
    use omni_session::{Command, PlayRequest, PositionSpec};

    // Sealed Empires starter map compiles cleanly with zero leaks.
    let mut starter = Session::new_empires_starter().expect("create empires starter");
    let ok_res = starter
        .play(&PlayRequest {
            vbsp_only: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect("compile starter map");
    assert!(
        ok_res.success && !ok_res.leaked,
        "starter leaked: {ok_res:?}"
    );
    assert!(starter.last_leak().is_none());

    // Open room (delete north wall) triggers real VBSP leak + .lin polyline + DE/EN explanation.
    let mut leaky = Session::new_in_memory();
    leaky
        .apply(&[
            Command::Room {
                name: Some("r1".to_owned()),
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [256.0, 256.0, 128.0],
                wall_thickness: 16.0,
                wall_material: None,
                floor_material: None,
                ceiling_material: None,
            },
            Command::Object {
                name: Some("lamp1".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::anchor("r1.center")),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Delete {
                target: "r1.north".to_owned(),
            },
        ])
        .expect("build leaky room");

    let leak_res = leaky
        .play(&PlayRequest {
            vbsp_only: true,
            launch: false,
            ..PlayRequest::default()
        })
        .expect("compile leaky room");
    assert!(!leak_res.success && leak_res.leaked);
    assert!(leak_res.leak_points.len() >= 2);
    assert!(leak_res.leak_de.is_some() && leak_res.leak_en.is_some());
    assert!(leaky.last_leak().is_some());
}
