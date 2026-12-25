//! Integration tests for Phase 7, Paket 7.2 (`omni-map` playtest vehicles, BVH, physics & RTS).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use glam::DVec3;
use omni_map::{
    Block, BuildBlockReason, CollisionMask, DEFAULT_VEHICLE_ID, EMPIRES_VEHICLES, EmpBuildingKind,
    EmpFaction, Entity, Face, Map, PhyConvexHull, PhyModelHulls, Plane, PlaytestInput,
    PlaytestMode, PlaytestState, PlaytestWorld, TractionState, adjust_playtest_zoom,
    camera_pose_for_state, cycle_commander_building, evaluate_commander_cursor,
    find_interactable_entity, get_empires_vehicle, next_empires_vehicle_id,
    rotate_commander_building, spawn_playtest_state, step_commander, step_infantry, step_playtest,
    step_vehicle_analytical, toggle_commander_faction,
};

fn aabb(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn floor_map(h: f64) -> Map {
    let mut m = Map::new();
    m.blocks
        .push(aabb("floor", [-h, -h, -32.0], [h, h, 0.0], "DEV/CONCRETE"));
    m
}

fn world(map: &Map, open: &[&str]) -> PlaytestWorld {
    let set = open.iter().map(|s| (*s).to_owned()).collect();
    PlaytestWorld::build(map, &BTreeMap::new(), &set)
}

fn spawn(
    m: &Map,
    w: &PlaytestWorld,
    mode: PlaytestMode,
    vid: &str,
    eye: [f64; 3],
) -> PlaytestState {
    spawn_playtest_state(m, w, mode, vid, eye, 0.0)
}

fn drive(mut st: PlaytestState, w: &PlaytestWorld, n: usize, dt: f64) -> PlaytestState {
    let inp = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    for _ in 0..n {
        st = step_playtest(&st, w, &inp, dt);
    }
    st
}

fn ramp(id: &str, hx: f64, y0: f64, y1: f64, z: f64) -> Block {
    let n = DVec3::new(0.0, -z, y1 - y0).normalize();
    let d = n.dot(DVec3::new(0.0, y0, 0.0));
    let f = |v, dist| {
        Face::new(
            Plane::from_normal_distance(v, dist).unwrap(),
            "DEV/CONCRETE",
        )
    };
    Block {
        id: id.to_owned(),
        name: None,
        faces: vec![
            f(-DVec3::X, hx),
            f(DVec3::X, hx),
            f(DVec3::Y, y1),
            f(-DVec3::Z, 0.0),
            f(n, d),
        ],
        visgroup_ids: vec![],
        vmf_solid_id: None,
        editor_meta: None,
    }
}

fn box_phy(hx: f32, hy: f32, z0: f32, z1: f32) -> PhyModelHulls {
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
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    PhyModelHulls {
        hulls: vec![PhyConvexHull {
            vertices,
            triangles,
        }],
        surfaceprop: "solidmetal".to_owned(),
        concave: false,
    }
}

#[test]
fn empires_vehicle_catalog_has_14_unique_specs() {
    assert_eq!(EMPIRES_VEHICLES.len(), 14);
    let be = EMPIRES_VEHICLES.iter().filter(|v| v.faction == "BE");
    let nf = EMPIRES_VEHICLES.iter().filter(|v| v.faction == "NF");
    assert_eq!((be.count(), nf.count()), (7, 7));
    let ids: BTreeSet<&str> = EMPIRES_VEHICLES.iter().map(|v| v.vehicle_id).collect();
    assert_eq!(ids.len(), 14);
    for id in [
        "be_jeep",
        "be_apc",
        "be_afv",
        "be_medium",
        "be_heavy",
        "be_arty",
        "be_comm",
        "nf_jeep",
        "nf_apc",
        "nf_lt",
        "nf_medium",
        "nf_heavy",
        "nf_arty",
        "nf_comm",
    ] {
        let s = get_empires_vehicle(id);
        assert_eq!(s.vehicle_id, id);
        assert!(s.mass_kg > 0.0 && s.horsepower > 0.0 && s.max_ford_depth_hu > 0.0);
    }
    assert_eq!(DEFAULT_VEHICLE_ID, "be_heavy");
    assert_eq!(get_empires_vehicle("be_artillery").vehicle_id, "be_arty");
    assert_eq!(get_empires_vehicle("nf_light").vehicle_id, "nf_lt");
    assert_eq!(get_empires_vehicle("unknown").vehicle_id, "be_heavy");
    assert_eq!(next_empires_vehicle_id("nf_comm", 1), "be_jeep");
    assert_eq!(next_empires_vehicle_id("be_jeep", -1), "nf_comm");
}

#[test]
fn infantry_climbs_16hu_step_and_stops_on_55deg_wall() {
    let mut map = floor_map(1024.0);
    let step = aabb("s", [-128.0, 48.0, 0.0], [128.0, 256.0, 16.0], "DEV/C");
    map.blocks.push(step);
    let w = world(&map, &[]);
    let st = drive(
        spawn(&map, &w, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]),
        &w,
        40,
        0.02,
    );
    assert!(st.y > 70.0 && (st.z - 16.0).abs() < 1.0, "{st:?}");

    let mut wm = floor_map(1024.0);
    wm.blocks.push(ramp("wall55", 160.0, 60.0, 160.0, 142.815));
    let ww = world(&wm, &[]);
    let ws = drive(
        spawn(&wm, &ww, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]),
        &ww,
        45,
        0.02,
    );
    assert!(ws.y < 85.0 && ws.z < 24.0, "y={}, z={}", ws.y, ws.z);
}

#[test]
fn door_toggle_playerclip_and_rotated_phy_hull() {
    let mut map = floor_map(1024.0);
    let db = aabb("d", [-96.0, 80.0, 0.0], [96.0, 96.0, 128.0], "DEV/DOOR");
    map.entities
        .push(Entity::brush("door_main", "func_door", vec![db]));
    map.blocks.push(aabb(
        "pc",
        [200.0, 80.0, 0.0],
        [400.0, 96.0, 128.0],
        "TOOLS/TOOLSPLAYERCLIP",
    ));
    map.blocks.push(aabb(
        "ca",
        [500.0, 80.0, 0.0],
        [700.0, 96.0, 128.0],
        "TOOLS/TOOLSCLIP",
    ));

    let wc = world(&map, &[]);
    let sc = drive(
        spawn(&map, &wc, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]),
        &wc,
        40,
        0.02,
    );
    assert!(sc.y < 70.0 && sc.blocker_id.as_deref() == Some("door_main"));

    let wo = world(&map, &["door_main"]);
    let so = drive(
        spawn(&map, &wo, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]),
        &wo,
        50,
        0.02,
    );
    assert!(so.y > 140.0, "open door y={}", so.y);
    let r = |x, m| wo.raycast([x, 0.0, 64.0], [0.0, 1.0, 0.0], 200.0, m);
    assert!(r(300.0, CollisionMask::Infantry).is_some());
    assert!(r(300.0, CollisionMask::Vehicle).is_none());
    assert!(r(600.0, CollisionMask::Vehicle).is_some());

    let mut pm = floor_map(1024.0);
    pm.entities.push(
        Entity::point("crate_rot", "prop_static")
            .with_property("origin", "0 120 0")
            .with_property("angles", "0 45 0")
            .with_property("modelscale", "1.5")
            .with_property("model", "models/props/test_crate.mdl"),
    );
    let phys = BTreeMap::from([(
        "models/props/test_crate.mdl".to_owned(),
        box_phy(24., 64., 0., 96.),
    )]);
    let pw = PlaytestWorld::build(&pm, &phys, &BTreeSet::new());
    let mut ps = spawn(&pm, &pw, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]);
    let fwd = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    let mut hit_crate = false;
    for _ in 0..20 {
        ps = step_infantry(&ps, &pw, &fwd, 0.02);
        hit_crate |= ps.blocker_id.as_deref() == Some("crate_rot");
    }
    assert!(
        hit_crate && ps.y < 100.0,
        "crate_rot hit={hit_crate} y={}",
        ps.y
    );
    let rot_hit = pw
        .raycast(
            [60.0, 0.0, 48.0],
            [0.0, 1.0, 0.0],
            200.0,
            CollisionMask::Infantry,
        )
        .unwrap();
    assert!(rot_hit.source_id == "crate_rot" && rot_hit.is_door_or_prop);
}

#[test]
fn infantry_swims_in_64hu_water() {
    let mut m = floor_map(1024.0);
    let pool = aabb(
        "pool",
        [-512.0, -512.0, 0.0],
        [512.0, 512.0, 64.0],
        "NATURE/WATER_CANALS03",
    );
    m.blocks.push(pool);
    let w = world(&m, &[]);
    let st = spawn(&m, &w, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]);
    assert!(st.submerged && st.traction == TractionState::Swimming);
    let inp = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    let s2 = step_infantry(&st, &w, &inp, 0.02);
    assert!(s2.submerged && s2.traction == TractionState::Swimming && s2.y > 0.0);
}

#[test]
fn heavy_tank_and_jeep_ramps_ridge_alley_gate_and_water() {
    let mut rm = floor_map(2048.0);
    rm.blocks.push(ramp(
        "r16",
        300.0,
        120.0,
        920.0,
        800.0 * 16.0_f64.to_radians().tan(),
    ));
    let rw = world(&rm, &[]);
    for vid in ["be_heavy", "be_jeep"] {
        let s = drive(
            spawn(&rm, &rw, PlaytestMode::Vehicle, vid, [0.0, -80.0, 8.0]),
            &rw,
            140,
            0.02,
        );
        assert!(
            s.y > 260.0 && s.z > 20.0,
            "{vid}: y={} z={} {:?}",
            s.y,
            s.z,
            s.traction
        );
    }

    let mut rg = floor_map(2048.0);
    rg.blocks.push(ramp(
        "r40",
        300.0,
        200.0,
        600.0,
        400.0 * 40.0_f64.to_radians().tan(),
    ));
    let rgw = world(&rg, &[]);
    let mut ts = spawn(
        &rg,
        &rgw,
        PlaytestMode::Vehicle,
        "be_heavy",
        [0.0, 0.0, 8.0],
    );
    let fwd = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    for _ in 0..160 {
        ts = step_vehicle_analytical(&ts, &rgw, &fwd, 0.016);
    }
    assert!(matches!(
        ts.traction,
        TractionState::Stall
            | TractionState::HighCentered
            | TractionState::NoseDig
            | TractionState::Blocked
    ));

    let mut al = floor_map(2048.0);
    al.blocks
        .push(aabb("l", [-160., 240., 0.], [-80., 560., 160.], "DEV/C"));
    al.blocks
        .push(aabb("r", [80., 240., 0.], [160., 560., 160.], "DEV/C"));
    let aw = world(&al, &[]);
    let mut ast = spawn(&al, &aw, PlaytestMode::Vehicle, "be_heavy", [0.0, 0.0, 8.0]);
    let mut hit = false;
    for _ in 0..120 {
        ast = step_vehicle_analytical(&ast, &aw, &fwd, 0.016);
        hit |= ast.traction == TractionState::Blocked;
    }
    assert!(hit && ast.y < 140.0, "alley hit={hit} y={}", ast.y);

    let mut gt = floor_map(2048.0);
    gt.blocks
        .push(aabb("l", [-220., 240., 0.], [-140., 560., 160.], "DEV/C"));
    gt.blocks
        .push(aabb("r", [140., 240., 0.], [220., 560., 160.], "DEV/C"));
    let gw = world(&gt, &[]);
    let gs = drive(
        spawn(&gt, &gw, PlaytestMode::Vehicle, "be_heavy", [0.0, 0.0, 8.0]),
        &gw,
        150,
        0.016,
    );
    assert!(gs.y > 500.0 && gs.traction != TractionState::Blocked);

    for (z, exp) in [(40.0, TractionState::Ok), (80.0, TractionState::Flooded)] {
        let mut wm = floor_map(1024.0);
        wm.blocks.push(aabb(
            "w",
            [-512., -512., 0.],
            [512., 512., z],
            "NATURE/WATER_CANALS03",
        ));
        let ww = world(&wm, &[]);
        let ws = spawn(&wm, &ww, PlaytestMode::Vehicle, "be_heavy", [0.0, 0.0, 8.0]);
        assert_eq!(ws.traction, exp, "depth={z}");
    }
}

#[test]
fn commander_cursor_restrict_slope_cycling_and_interactables() {
    let mut m = floor_map(4096.0);
    let nb = aabb(
        "nb",
        [800., -256., 0.],
        [1400., 256., 256.],
        "TOOLS/TOOLSTRIGGER",
    );
    m.entities
        .push(Entity::brush("no_build", "emp_comm_restrict", vec![nb]));
    m.blocks.push(ramp("steep", 400.0, 1200.0, 1800.0, 450.0));
    let btn = aabb("bb", [-32., 160., 32.], [32., 176., 96.], "DEV/BTN");
    m.entities.push(
        Entity::brush("btn_gate", "func_button", vec![btn]).with_property("targetname", "sw"),
    );

    let w = world(&m, &[]);
    let mut st = spawn(&m, &w, PlaytestMode::Commander, "", [0.0, 0.0, 0.0]);
    (st.comm_faction, st.comm_building_kind) = (EmpFaction::Be, EmpBuildingKind::MgTurret);
    let mut seen = HashSet::new();
    for _ in 0..16 {
        seen.insert((st.comm_faction, st.comm_building_kind));
        cycle_commander_building(&mut st, 1);
    }
    assert_eq!(seen.len(), 16);
    rotate_commander_building(&mut st, 90.0);
    assert!((st.comm_building_yaw_deg - 90.0).abs() < 1e-6);
    toggle_commander_faction(&mut st);
    assert_eq!(st.comm_faction, EmpFaction::Nf);
    toggle_commander_faction(&mut st);
    assert!((camera_pose_for_state(&st).pitch_deg - 58.0).abs() < 1e-6);
    let inp = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    st = step_commander(&st, &w, &inp, 0.1);
    assert!(st.y > 10.0);

    let eval = |x, y| {
        evaluate_commander_cursor(&m, &w, &BTreeMap::new(), [x, y, 1000.0], [0., 0., -1.], &st)
            .unwrap()
    };
    let ok = eval(-800.0, 0.0);
    assert!(ok.valid && ok.ring_points.len() == 8 && ok.building_label.starts_with("BE "));
    assert_eq!(eval(1100.0, 0.0).reason, BuildBlockReason::CommRestricted);
    assert_eq!(eval(0.0, 1500.0).reason, BuildBlockReason::SlopeTooSteep);

    let hit = find_interactable_entity(&m, &w, [0.0, 0.0, 64.0], [0.0, 1.0, 0.0], 512.0).unwrap();
    assert_eq!(
        (
            hit.entity_id.as_str(),
            hit.classname.as_str(),
            hit.targetname.as_str()
        ),
        ("btn_gate", "func_button", "sw")
    );
    // Solid wall between ray origin and button must occlude interaction.
    let mut m_occ = m.clone();
    m_occ
        .blocks
        .push(aabb("wall", [-64., 80., 0.], [64., 96., 128.], "DEV/C"));
    let w_occ = world(&m_occ, &[]);
    assert!(
        find_interactable_entity(&m_occ, &w_occ, [0.0, 0.0, 64.0], [0.0, 1.0, 0.0], 512.0)
            .is_none()
    );

    // Zoom clamps cleanly for Commander (700..=3600) and Vehicle (240..=920).
    adjust_playtest_zoom(&mut st, 100.0);
    assert!((st.comm_zoom_hu - 700.0).abs() < 1e-6);
    adjust_playtest_zoom(&mut st, -100.0);
    assert!((st.comm_zoom_hu - 3600.0).abs() < 1e-6);
    assert!((camera_pose_for_state(&st).distance_hu - 3600.0).abs() < 1e-6);
    let mut vst = spawn(&m, &w, PlaytestMode::Vehicle, "be_heavy", [0.0, 0.0, 8.0]);
    adjust_playtest_zoom(&mut vst, 100.0);
    assert!((vst.follow_dist_hu - 240.0).abs() < 1e-6);
    assert!((camera_pose_for_state(&vst).distance_hu - 240.0).abs() < 1e-6);
    adjust_playtest_zoom(&mut vst, -100.0);
    assert!((vst.follow_dist_hu - 920.0).abs() < 1e-6);
    assert!((camera_pose_for_state(&vst).distance_hu - 920.0).abs() < 1e-6);
}

#[test]
fn func_water_analog_supports_swimming_and_flooding() {
    let mut m = floor_map(1024.0);
    let pool = aabb(
        "wa",
        [-512., -512., 0.],
        [512., 512., 80.],
        "NATURE/WATER_CANALS03",
    );
    m.entities.push(Entity::brush(
        "analog_pool",
        "func_water_analog",
        vec![pool],
    ));
    let w = world(&m, &[]);
    let inf = spawn(&m, &w, PlaytestMode::Infantry, "", [0.0, 0.0, 8.0]);
    assert!(inf.submerged && inf.traction == TractionState::Swimming);
    let tank = spawn(&m, &w, PlaytestMode::Vehicle, "be_heavy", [0.0, 0.0, 8.0]);
    assert!(tank.submerged && tank.traction == TractionState::Flooded);
}
