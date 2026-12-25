//! Integration tests for Phase 7, Paket 7.2 `omni-session` non-destructive Playtest runtime.

use std::collections::BTreeMap;

use omni_session::{
    BlockSpec, BuildBlockReason, Command, DEFAULT_VEHICLE_ID, IoConnection, PhyConvexHull,
    PhyModelHulls, PlaytestInput, PlaytestMode, PlaytestSession, PositionSpec, Session,
    TractionState, canonical_map_hash, collect_map_phy_hulls_for_playtest,
};

fn box_spec(min: [f64; 3], max: [f64; 3], mat: &str) -> BlockSpec {
    let origin = PositionSpec::absolute(min[0], min[1], min[2]);
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    BlockSpec::Box {
        origin,
        size,
        material: Some(mat.to_owned()),
    }
}

fn wbox(name: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: box_spec(min, max, mat),
    }
}

fn obj(
    name: &str,
    cls: &str,
    origin: Option<[f64; 3]>,
    props: &[(&str, &str)],
    blocks: Vec<BlockSpec>,
    connections: Vec<IoConnection>,
) -> Command {
    let properties = props
        .iter()
        .map(|(k, v)| ((*k).into(), (*v).into()))
        .collect();
    Command::Object {
        name: Some(name.into()),
        classname: cls.into(),
        origin: origin.map(|p| PositionSpec::absolute(p[0], p[1], p[2])),
        properties,
        blocks,
        block_ids: Vec::new(),
        connections,
    }
}

fn phy_with_fallback(session: &Session, prop_model: &str) -> BTreeMap<String, PhyModelHulls> {
    let mut phy = collect_map_phy_hulls_for_playtest(session.map());
    phy.entry(prop_model.to_owned()).or_insert_with(|| {
        let (hx, hy, z0, z1) = (64.0f32, 24.0f32, 0.0f32, 48.0f32);
        let vertices = vec![
            [-hx, -hy, z0],
            [hx, -hy, z0],
            [hx, hy, z0],
            [-hx, hy, z0],
            [-hx, -hy, z1],
            [hx, -hy, z1],
            [hx, hy, z1],
            [-hx, hy, z1],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let hulls = vec![PhyConvexHull {
            vertices,
            triangles,
        }];
        PhyModelHulls {
            hulls,
            surfaceprop: "concrete".into(),
            concave: false,
        }
    });
    phy
}

fn move_fwd(pt: &mut PlaytestSession, steps: usize, dt: f64) {
    let inp = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    for _ in 0..steps {
        pt.step(&inp, dt);
    }
}

#[test]
fn infantry_button_opens_door_via_logic_and_preserves_session_map() {
    let mut session = Session::new_in_memory();
    let open_conn = IoConnection {
        output: "OnPressed".into(),
        target: "bunker_door".into(),
        input: "Open".into(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    };
    let cmds = [
        wbox(
            "floor",
            [-256.0, -256.0, -32.0],
            [512.0, 256.0, 0.0],
            "DEV/CONCRETE",
        ),
        wbox(
            "wall_l",
            [-256.0, 128.0, 0.0],
            [512.0, 160.0, 160.0],
            "DEV/WALL",
        ),
        wbox(
            "wall_r",
            [-256.0, -160.0, 0.0],
            [512.0, -128.0, 160.0],
            "DEV/WALL",
        ),
        wbox(
            "jamb_l",
            [128.0, 64.0, 0.0],
            [160.0, 128.0, 160.0],
            "DEV/WALL",
        ),
        wbox(
            "jamb_r",
            [128.0, -128.0, 0.0],
            [160.0, -64.0, 160.0],
            "DEV/WALL",
        ),
        obj(
            "bunker_door",
            "func_door",
            None,
            &[("targetname", "bunker_door"), ("wait", "-1")],
            vec![box_spec(
                [128.0, -64.0, 0.0],
                [160.0, 64.0, 128.0],
                "DEV/DOOR",
            )],
            vec![],
        ),
        obj(
            "bunker_btn",
            "func_button",
            None,
            &[("targetname", "bunker_btn")],
            vec![box_spec(
                [96.0, -16.0, 48.0],
                [112.0, 16.0, 80.0],
                "DEV/BUTTON",
            )],
            vec![open_conn],
        ),
        obj(
            "spawn",
            "info_player_start",
            Some([0.0, 0.0, 0.0]),
            &[("angles", "0 0 0")],
            vec![],
            vec![],
        ),
    ];
    session.apply(&cmds).expect("build corridor map");

    let map_hash_before = canonical_map_hash(session.map());
    let history_before = (
        session.revision(),
        session.history().undo_len(),
        session.history().redo_len(),
    );
    let door_id = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_door")
        .unwrap()
        .id
        .clone();

    let mut pt = PlaytestSession::enter(
        session.map(),
        BTreeMap::new(),
        PlaytestMode::Infantry,
        DEFAULT_VEHICLE_ID,
        [0.0, 0.0, 64.0],
        90.0,
    );
    assert_eq!(pt.state().mode, PlaytestMode::Infantry);
    assert!((pt.state().yaw_deg - 90.0).abs() < 1e-6);
    assert!(pt.open_door_ids().is_empty());

    let front = pt.last_interactable().expect("front button detected");
    assert_eq!(
        (front.classname.as_str(), front.targetname.as_str()),
        ("func_button", "bunker_btn")
    );

    // Closed door blocks Infantry west of X = 128.
    move_fwd(&mut pt, 40, 1.0 / 30.0);
    assert!(
        pt.state().x < 120.0,
        "closed door blocked? x={}",
        pt.state().x
    );

    // Press E -> button fires OnPressed -> omni-logic opens bunker_door -> world rebuilds.
    let ev = pt
        .interact_front()
        .expect("interact_front triggers func_button");
    assert_eq!(
        (ev.classname.as_str(), ev.output.as_str()),
        ("func_button", "OnPressed")
    );
    assert_eq!(pt.io_log().len(), 1);
    assert!(pt.open_door_ids().contains(&door_id));
    assert!(ev.summary.contains("bunker_door"));

    let ov = pt.overlay_snapshot();
    assert!(ov.active && ov.mode == PlaytestMode::Infantry);
    assert!(
        ov.vehicle_hull_center.is_none()
            && ov.wheel_rays.is_empty()
            && ov.commander_cursor.is_none()
    );
    assert!(ov.open_door_ids.contains(&door_id));
    assert_eq!(
        (ov.open_door_bounds.len(), ov.io_pulse_points.len()),
        (1, 1)
    );

    // Infantry walks cleanly through the opened doorway past X = 220.
    move_fwd(&mut pt, 60, 1.0 / 30.0);
    assert!(
        pt.state().x > 220.0,
        "open door passes Infantry, got x={}",
        pt.state().x
    );

    // Commander helpers cycle/rotate/toggle without mutating Session::map().
    pt.switch_mode(PlaytestMode::Commander);
    let b0 = pt.state().comm_building_kind;
    pt.cycle_commander_building(1);
    assert_ne!(pt.state().comm_building_kind, b0);
    pt.rotate_commander_building(45.0);
    let f0 = pt.state().comm_faction;
    pt.toggle_commander_faction();
    assert_ne!(pt.state().comm_faction, f0);
    assert_eq!(canonical_map_hash(session.map()), map_hash_before);
    assert_eq!(
        (
            session.revision(),
            session.history().undo_len(),
            session.history().redo_len(),
        ),
        history_before
    );
}

#[test]
fn heavy_tank_phy_obstacle_bottleneck_and_commander_cursor() {
    let mut session = Session::new_in_memory();
    let prop_model = "models/props_c17/concrete_barrier001a.mdl";
    let cmds = [
        wbox(
            "ground",
            [-1200.0, -1200.0, -32.0],
            [2000.0, 2000.0, 0.0],
            "DEV/CONCRETE",
        ),
        // Wide gate (320 HU gap) and narrow alley (160 HU gap) along Y = 0.
        wbox(
            "gate_l",
            [320.0, 160.0, 0.0],
            [384.0, 360.0, 192.0],
            "DEV/WALL",
        ),
        wbox(
            "gate_r",
            [320.0, -360.0, 0.0],
            [384.0, -160.0, 192.0],
            "DEV/WALL",
        ),
        wbox(
            "alley_l",
            [920.0, 80.0, 0.0],
            [984.0, 360.0, 192.0],
            "DEV/WALL",
        ),
        wbox(
            "alley_r",
            [920.0, -360.0, 0.0],
            [984.0, -80.0, 192.0],
            "DEV/WALL",
        ),
        obj(
            "phy_barrier",
            "prop_static",
            Some([0.0, -700.0, 0.0]),
            &[("model", prop_model), ("solid", "6"), ("angles", "0 90 0")],
            vec![],
            vec![],
        ),
        obj(
            "no_build",
            "emp_comm_restrict",
            None,
            &[("targetname", "no_build")],
            vec![box_spec(
                [-700.0, 300.0, 0.0],
                [-300.0, 700.0, 256.0],
                "TOOLS/TOOLSTRIGGER",
            )],
            vec![],
        ),
    ];
    session.apply(&cmds).expect("build tank arena");

    let map_hash_before = canonical_map_hash(session.map());
    let phy = phy_with_fallback(&session, prop_model);
    let mut pt = PlaytestSession::enter(
        session.map(),
        phy.clone(),
        PlaytestMode::Vehicle,
        "be_heavy",
        [0.0, 0.0, 64.0],
        90.0,
    );
    assert_eq!(pt.state().vehicle_id, "be_heavy");
    let ov0 = pt.overlay_snapshot();
    assert!(ov0.vehicle_hull_center.is_some() && ov0.wheel_rays.len() == 6);
    assert!(ov0.wheel_rays.iter().all(|&(_, _, s)| s == 0));

    // Passes 320 HU gate and blocks at 160 HU narrow alley.
    move_fwd(&mut pt, 120, 1.0 / 30.0);
    assert!(
        pt.state().x > 520.0 && pt.state().x < 920.0,
        "x={} {:?}",
        pt.state().x,
        pt.state().traction
    );
    assert_eq!(pt.state().traction, TractionState::Blocked);
    assert!(pt.overlay_snapshot().vehicle_blocked);
    pt.cycle_vehicle(1);
    assert_ne!(pt.state().vehicle_id, "be_heavy");

    // Solid .phy prop blocks Heavy Tank driving south.
    let mut pt_prop = PlaytestSession::enter(
        session.map(),
        phy,
        PlaytestMode::Vehicle,
        "be_heavy",
        [0.0, -450.0, 64.0],
        180.0,
    );
    move_fwd(&mut pt_prop, 80, 1.0 / 30.0);
    assert!(
        pt_prop.state().y > -690.0,
        ".phy prop blocked? y={}",
        pt_prop.state().y
    );

    // Commander RTS cursor: valid on clear ground, blocked inside emp_comm_restrict.
    pt.switch_mode(PlaytestMode::Commander);
    let clear = pt
        .evaluate_commander_ray([1100.0, 1100.0, 1000.0], [0.0, 0.0, -1.0])
        .unwrap()
        .clone();
    assert!(
        clear.valid && clear.reason == BuildBlockReason::None,
        "clear={clear:?}"
    );
    let blocked = pt
        .evaluate_commander_ray([-500.0, 500.0, 1000.0], [0.0, 0.0, -1.0])
        .unwrap()
        .clone();
    assert!(
        !blocked.valid && blocked.reason == BuildBlockReason::CommRestricted,
        "blocked={blocked:?}"
    );
    let ov_comm = pt.overlay_snapshot();
    assert_eq!(ov_comm.mode, PlaytestMode::Commander);
    assert_eq!(ov_comm.commander_cursor, Some(blocked));
    assert!(ov_comm.vehicle_hull_center.is_none());
    pt.adjust_zoom(-2.0);
    assert!(pt.state().comm_zoom_hu > 1600.0);
    assert_eq!(canonical_map_hash(session.map()), map_hash_before);
}

#[test]
fn delayed_button_output_and_fast_wait_door_follow_sim_time() {
    let mut session = Session::new_in_memory();
    let delayed_conn = IoConnection {
        output: "OnPressed".into(),
        target: "delay_door".into(),
        input: "Open".into(),
        parameter: String::new(),
        delay: 2.0,
        refire_count: -1,
    };
    let fast_conn = IoConnection {
        output: "OnPressed".into(),
        target: "fast_door".into(),
        input: "Open".into(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    };
    let cmds = [
        wbox(
            "floor",
            [-256.0, -256.0, -32.0],
            [512.0, 256.0, 0.0],
            "DEV/CONCRETE",
        ),
        obj(
            "fast_door",
            "func_door",
            None,
            &[("targetname", "fast_door"), ("wait", "0.5")],
            vec![box_spec(
                [128.0, -64.0, 0.0],
                [160.0, 64.0, 128.0],
                "DEV/DOOR",
            )],
            vec![],
        ),
        obj(
            "fast_btn",
            "func_button",
            None,
            &[("targetname", "fast_btn")],
            vec![box_spec(
                [96.0, -16.0, 48.0],
                [112.0, 16.0, 80.0],
                "DEV/BUTTON",
            )],
            vec![fast_conn],
        ),
        obj(
            "delay_door",
            "func_door",
            None,
            &[("targetname", "delay_door"), ("wait", "-1")],
            vec![box_spec(
                [128.0, 128.0, 0.0],
                [160.0, 224.0, 128.0],
                "DEV/DOOR",
            )],
            vec![],
        ),
        obj(
            "delay_btn",
            "func_button",
            None,
            &[("targetname", "delay_btn")],
            vec![box_spec(
                [96.0, 160.0, 48.0],
                [112.0, 192.0, 80.0],
                "DEV/BUTTON",
            )],
            vec![delayed_conn],
        ),
    ];
    session.apply(&cmds).expect("build timed doors map");
    let fast_id = session
        .map()
        .entities
        .iter()
        .find(|e| e.properties.get("targetname").map(String::as_str) == Some("fast_door"))
        .unwrap()
        .id
        .clone();
    let delay_id = session
        .map()
        .entities
        .iter()
        .find(|e| e.properties.get("targetname").map(String::as_str) == Some("delay_door"))
        .unwrap()
        .id
        .clone();

    let mut pt = PlaytestSession::enter(
        session.map(),
        BTreeMap::new(),
        PlaytestMode::Infantry,
        DEFAULT_VEHICLE_ID,
        [0.0, 0.0, 64.0],
        90.0,
    );
    // Trigger fast wait=0.5 door -> OPEN immediately, still open at t=0.2s, auto-closed at t=0.55s.
    let ev_fast = pt.interact_front().expect("press fast_btn");
    assert_eq!(ev_fast.targetname, "fast_btn");
    assert!(pt.open_door_ids().contains(&fast_id));
    move_fwd(&mut pt, 4, 0.05); // t = 0.20s
    assert!(
        pt.open_door_ids().contains(&fast_id),
        "fast door should remain open at t=0.2s"
    );
    // Also trigger 2.0s delayed button (at t = 0.20s -> opens at t = 2.20s).
    pt.interact_at_ray([0.0, 176.0, 64.0], [1.0, 0.0, 0.0], 192.0)
        .expect("press delay_btn");
    assert!(!pt.open_door_ids().contains(&delay_id));
    let idle = PlaytestInput::default();
    for _ in 0..7 {
        pt.step(&idle, 0.05); // t = 0.55s
    }
    assert!(
        !pt.open_door_ids().contains(&fast_id),
        "fast door should auto-close after wait=0.5s"
    );
    assert!(
        !pt.open_door_ids().contains(&delay_id),
        "delayed door should stay closed before t=2.2s"
    );
    for _ in 0..34 {
        pt.step(&idle, 0.05); // t = 2.25s
    }
    assert!(
        pt.open_door_ids().contains(&delay_id),
        "delayed door should open after delay=2.0s"
    );
}
