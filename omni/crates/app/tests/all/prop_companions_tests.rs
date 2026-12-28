//! Integration tests for Smart Prop Companions ("Auto-Zubehör" presets & spatial companion
//! linking across Move, Rotate 90°, Snap-to-Ground, Duplicate, Delete, and optional toggles).

use std::collections::BTreeMap;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    EditorUiState, Lang, PlacementKind, PropCompanionPreset, ShortcutAction, StudioHost,
    ToolController, ToolKind, UiAction,
};
use omni_mcp::{GestureGate, LocalSessionBackend};
use omni_session::{BlockSpec, Command, PositionSpec, Session};
use omni_view::{Camera, ViewKind, project_world_to_norm};

fn make_box(name: &str, origin: [f64; 3], size: [f64; 3]) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
        },
    }
}

fn entity_origin(sess: &Session, id: &str) -> DVec3 {
    sess.map()
        .entities
        .iter()
        .find(|e| e.id == id)
        .expect("entity exists")
        .origin()
        .expect("entity origin")
}

#[test]
fn existing_map_lamppost_moves_grounds_rotates_and_deletes_linked_light_optionally() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            make_box("floor", [-512.0, -512.0, -32.0], [1536.0, 1536.0, 32.0]),
            // Rotated lamppost (yaw 90° -> local +Y arm points along -X: head at (-92, 0, z+424)).
            Command::Object {
                name: Some("lamp".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 96.0])),
                properties: BTreeMap::from([
                    (
                        "model".to_owned(),
                        "models/props_c17/lamppost03a_on.mdl".to_owned(),
                    ),
                    ("angles".to_owned(), "0 90 0".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("lamp_spot".to_owned()),
                classname: "light_spot".to_owned(),
                origin: Some(PositionSpec::Absolute([-92.0, 0.0, 520.0])),
                properties: BTreeMap::from([("angles".to_owned(), "-84 90 0".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("lamp_glow".to_owned()),
                classname: "env_sprite".to_owned(),
                origin: Some(PositionSpec::Absolute([-92.0, 0.0, 524.0])),
                properties: BTreeMap::from([("model".to_owned(), "sprites/glow01.vmt".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            // Unrelated standalone light far away.
            Command::Object {
                name: Some("far_light".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::Absolute([512.0, 512.0, 128.0])),
                properties: BTreeMap::new(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let lamp_id = sum.created_ids[1].clone();
    let spot_id = sum.created_ids[2].clone();
    let glow_id = sum.created_ids[3].clone();
    let far_id = sum.created_ids[4].clone();
    sess.set_selection(vec![lamp_id.clone()]);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(backend, Lang::De);
    assert!(host.ui_state.link_prop_companions);

    // 1. Snap-to-Ground (G): lamppost drops from Z=96 to Z=0; light & sprite follow by exact -96 HU
    //    (staying at lamp head height Z=424/428 instead of dropping to Z=0!).
    host.execute_ui_action(UiAction::SnapToGround);
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        let lamp_o = entity_origin(&s, &lamp_id);
        let spot_o = entity_origin(&s, &spot_id);
        let glow_o = entity_origin(&s, &glow_id);
        assert!(
            lamp_o.z.abs() < 1.0,
            "lamp should ground to Z=0, got {lamp_o:?}"
        );
        assert!(
            (spot_o.z - (lamp_o.z + 424.0)).abs() < 1.0,
            "spot must keep exact head offset above grounded lamp: lamp={lamp_o:?}, spot={spot_o:?}"
        );
        assert!(
            (glow_o.z - (lamp_o.z + 428.0)).abs() < 1.0,
            "glow must keep exact head offset above grounded lamp: lamp={lamp_o:?}, glow={glow_o:?}"
        );
        assert_eq!(entity_origin(&s, &far_id), DVec3::new(512.0, 512.0, 128.0));
    }

    // 2. Arrow-key nudge (+X by grid_size=16) moves lamp + spot + glow together in 1 undo step.
    host.ui_state.grid_size = 64;
    host.cameras.perspective = Camera::new_perspective(DVec3::new(0.0, -400.0, 200.0), 90.0, -20.0);
    assert!(host.nudge(ShortcutAction::NudgeRight, false));
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        assert!((entity_origin(&s, &lamp_id).x - 64.0).abs() < 1e-3);
        assert!((entity_origin(&s, &spot_id).x - (-28.0)).abs() < 1e-3);
        assert!((entity_origin(&s, &glow_id).x - (-28.0)).abs() < 1e-3);
        assert_eq!(entity_origin(&s, &far_id).x, 512.0);
    }

    // 3. Rotate 90° (R): orbits light_spot & env_sprite around the lamppost's pole base (64, 0).
    host.execute_ui_action(UiAction::RotateSelection90);
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        let lamp_o = entity_origin(&s, &lamp_id);
        let spot_o = entity_origin(&s, &spot_id);
        // (-92, 0) rotated +90° around Z becomes (0, -92) relative to lamp_o (64, 0) -> (64, -92)!
        assert!(
            (spot_o.x - lamp_o.x).abs() < 1.0 && (spot_o.y - (lamp_o.y - 92.0)).abs() < 1.0,
            "spot should orbit around lamp pole on Rotate90: lamp={lamp_o:?}, spot={spot_o:?}"
        );
    }

    // 4. Optional toggle OFF: moving the lamppost now leaves its light & sprite behind!
    host.ui_state.link_prop_companions = false;
    let spot_before_unlinked = {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        entity_origin(&s, &spot_id)
    };
    assert!(host.nudge(ShortcutAction::NudgeRight, false));
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        assert!((entity_origin(&s, &lamp_id).x - 128.0).abs() < 1e-3);
        assert_eq!(
            entity_origin(&s, &spot_id),
            spot_before_unlinked,
            "with link_prop_companions=false, light must stay put"
        );
    }

    // Undo the unlinked move, re-enable linking, and verify Delete removes lamp + light + glow cleanly.
    host.execute_ui_action(UiAction::Undo);
    host.ui_state.link_prop_companions = true;
    {
        let arc = host.backend().session();
        arc.lock().unwrap().set_selection(vec![lamp_id.clone()]);
    }
    host.execute_ui_action(UiAction::DeleteSelection);
    {
        let arc = host.backend().session();
        let s = arc.lock().unwrap();
        assert!(!s.map().entities.iter().any(|e| e.id == lamp_id));
        assert!(!s.map().entities.iter().any(|e| e.id == spot_id));
        assert!(!s.map().entities.iter().any(|e| e.id == glow_id));
        assert!(
            s.map().entities.iter().any(|e| e.id == far_id),
            "unrelated far light must remain intact"
        );
    }
}

#[test]
fn prop_placement_auto_companions_presets_and_optional_disable() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[make_box(
        "floor",
        [-512.0, -512.0, -16.0],
        [1024.0, 1024.0, 16.0],
    )])
    .unwrap();

    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(DVec3::new(0.0, -320.0, 260.0), DVec3::new(0.0, 0.0, 0.0));
    let mut tools = ToolController::new(Arc::new(GestureGate::new()));
    let mut ui = EditorUiState {
        tool: ToolKind::Entity,
        placement_kind: PlacementKind::Props,
        prop_auto_companions: true,
        prop_companion_preset: PropCompanionPreset::Auto,
        ..EditorUiState::default()
    };

    // 1. Auto preset on lamppost spawns prop_static + light_spot + env_sprite in 1 undo step.
    ui.active_prop_model = "models/props_c17/lamppost03a_on.mdl".to_owned();
    let n1 = project_world_to_norm(&cam, DVec3::new(-128.0, 0.0, 0.0), 1.5).unwrap();
    let placed_lamp = tools
        .mouse_click(&mut sess, &mut ui, &cam, n1, 1.5)
        .unwrap()
        .expect("placed lamp id");
    assert_eq!(sess.selection(), vec![placed_lamp]);
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "light_spot")
    );
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "env_sprite")
    );
    let count_after_lamp = sess.map().entities.len();
    assert_eq!(count_after_lamp, 3);
    // One undo removes the whole lamp+light+glow bundle atomically.
    sess.undo().unwrap();
    assert_eq!(sess.map().entities.len(), 0);

    // 2. Auto preset on resnode spawns prop_static + emp_resource_point.
    ui.active_prop_model = "models/common/props_general/resnode.mdl".to_owned();
    let n2 = project_world_to_norm(&cam, DVec3::new(0.0, 0.0, 0.0), 1.5).unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n2, 1.5)
        .unwrap();
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "emp_resource_point"),
        "resnode.mdl in Auto mode must pair with emp_resource_point"
    );

    // 3. Auto preset on ordinary concrete barrier adds NO unwanted light/sound.
    let before_barrier = sess.map().entities.len();
    ui.active_prop_model = "models/common/props_general/concretebarrier.mdl".to_owned();
    let n3 = project_world_to_norm(&cam, DVec3::new(128.0, 0.0, 0.0), 1.5).unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n3, 1.5)
        .unwrap();
    assert_eq!(sess.map().entities.len(), before_barrier + 1);

    // 4. Explicit FireGlow preset on a barrel spawns prop + env_fire + flickering light + sound.
    let before_fire = sess.map().entities.len();
    ui.active_prop_model = "models/nf/props/nf_barrel01.mdl".to_owned();
    ui.prop_companion_preset = PropCompanionPreset::FireGlow;
    let n4 = project_world_to_norm(&cam, DVec3::new(128.0, 128.0, 0.0), 1.5).unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n4, 1.5)
        .unwrap();
    assert_eq!(sess.map().entities.len(), before_fire + 4);
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "env_fire")
    );
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "ambient_generic")
    );

    // 5. Disabling prop_auto_companions places ONLY the bare lamppost.
    let before_bare = sess.map().entities.len();
    ui.active_prop_model = "models/props_c17/lamppost03a_on.mdl".to_owned();
    ui.prop_companion_preset = PropCompanionPreset::Auto;
    ui.prop_auto_companions = false;
    let n5 = project_world_to_norm(&cam, DVec3::new(-128.0, 128.0, 0.0), 1.5).unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n5, 1.5)
        .unwrap();
    assert_eq!(
        sess.map().entities.len(),
        before_bare + 1,
        "with prop_auto_companions=false, only the bare prop must be placed"
    );

    // 6. Auto preset on two flagpoles creates P1 & P2 emp_cap_point zones with valid playersRequired=1.
    ui.prop_auto_companions = true;
    ui.active_prop_model = "models/common/props_system/flagpole01_neutral.mdl".to_owned();
    let n6 = project_world_to_norm(&cam, DVec3::new(-200.0, 0.0, 0.0), 1.5).unwrap();
    let n7 = project_world_to_norm(&cam, DVec3::new(200.0, 0.0, 0.0), 1.5).unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n6, 1.5)
        .unwrap();
    tools
        .mouse_click(&mut sess, &mut ui, &cam, n7, 1.5)
        .unwrap();
    let mut caps: Vec<_> = sess
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "emp_cap_point")
        .collect();
    assert_eq!(caps.len(), 2, "two flagpoles must spawn two capture zones");
    // The order of the objects follows their ids, not the clicks.
    caps.sort_by_key(|e| e.properties.get("pointNumber").cloned());
    assert_eq!(
        caps[0].properties.get("pointNumber").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        caps[1].properties.get("pointNumber").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        caps[0]
            .properties
            .get("playersRequiredNF")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        caps[0]
            .properties
            .get("playersRequiredImp")
            .map(String::as_str),
        Some("1")
    );
}

#[test]
fn inspector_quick_actions_render_for_flags_and_props_and_wire_capture_io() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            make_box("floor", [-512.0, -512.0, -16.0], [1024.0, 1024.0, 16.0]),
            Command::Object {
                name: Some("gate_relay".to_owned()),
                classname: "logic_relay".to_owned(),
                origin: Some(PositionSpec::Absolute([256.0, 0.0, 32.0])),
                properties: BTreeMap::from([("targetname".to_owned(), "gate_relay".to_owned())]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("flag_model".to_owned()),
                classname: "emp_cap_model".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 0.0])),
                properties: BTreeMap::from([
                    ("pointNumber".to_owned(), "1".to_owned()),
                    (
                        "model".to_owned(),
                        "models/common/props_system/flagpole01_neutral.mdl".to_owned(),
                    ),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("flag_zone".to_owned()),
                classname: "emp_cap_point".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 96.0])),
                properties: BTreeMap::from([
                    ("targetname".to_owned(), "flag_zone".to_owned()),
                    ("pointNumber".to_owned(), "1".to_owned()),
                    ("teamOwner".to_owned(), "0".to_owned()),
                    ("timeToCap".to_owned(), "10".to_owned()),
                    ("playersRequiredNF".to_owned(), "1".to_owned()),
                    ("playersRequiredImp".to_owned(), "1".to_owned()),
                ]),
                blocks: vec![omni_session::BlockSpec::Box {
                    origin: PositionSpec::Absolute([-128.0, -128.0, 0.0]),
                    size: [256.0, 256.0, 192.0],
                    material: Some("TOOLS/TOOLSNODRAW".to_owned()),
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let flag_model_id = sum.created_ids[2].clone();
    let flag_zone_id = sum.created_ids[3].clone();
    sess.set_selection(vec![flag_model_id]);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let host = StudioHost::new(Arc::clone(&backend), Lang::De);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 960.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                h.draw_ui(ui, None);
            },
            host,
        );
    harness.run_steps(2);

    // 1. Clicking "4" (res/s = 4), "0.5" (ticket bleed/s = 0.5), and "+ Verknüpfen" right on the
    //    visible flagpole (`emp_cap_model`) must update the linked `emp_cap_point`!
    assert_eq!(harness.state().ui_state.flag_action_target, "gate_relay");
    harness.get_by_label("4").click();
    harness.run_steps(2);
    harness.get_by_label("0.5").click();
    harness.run_steps(2);
    harness.get_by_label("+ Verknüpfen").click();
    harness.run_steps(2);

    {
        let arc = backend.session();
        let s = arc.lock().unwrap();
        let cap = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == flag_zone_id)
            .expect("linked capture zone");
        assert_eq!(
            cap.properties.get("resToGiveNF").map(String::as_str),
            Some("4")
        );
        assert_eq!(
            cap.properties.get("resToGiveImp").map(String::as_str),
            Some("4")
        );
        assert_eq!(
            cap.properties.get("reinfToTakeNF").map(String::as_str),
            Some("0.5")
        );
        assert_eq!(
            cap.properties.get("reinfToTakeImp").map(String::as_str),
            Some("0.5")
        );
        assert!(
            cap.connections
                .iter()
                .any(|c| c.output == "OnNFCap" && c.target == "gate_relay" && c.input == "Trigger"),
            "OnNFCap -> gate_relay Trigger must be wired, got {:?}",
            cap.connections
        );
        assert!(
            cap.connections.iter().any(|c| c.output == "OnImpCap"
                && c.target == "gate_relay"
                && c.input == "Trigger"),
            "OnImpCap -> gate_relay Trigger must be wired, got {:?}",
            cap.connections
        );
    }

    // 2. Selecting a regular prop_static shows the prop quick-settings card ("Durch", "Weit")
    //    and applies `solid=0` + `fademaxdist=15500` in 1 click!
    let prop_id = {
        let arc = backend.session();
        let mut s = arc.lock().unwrap();
        let sum = s
            .apply(&[Command::Object {
                name: Some("test_crate".to_owned()),
                classname: "prop_static".to_owned(),
                origin: Some(PositionSpec::Absolute([128.0, 0.0, 0.0])),
                properties: BTreeMap::from([
                    (
                        "model".to_owned(),
                        "models/common/props_general/concretebarrier.mdl".to_owned(),
                    ),
                    ("solid".to_owned(), "6".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            }])
            .unwrap();
        let pid = sum.created_ids[0].clone();
        s.set_selection(vec![pid.clone()]);
        pid
    };
    harness.run_steps(2);
    harness.get_by_label("Durch").click();
    harness.run_steps(2);
    harness.get_by_label("Weit").click();
    harness.run_steps(2);

    let arc = backend.session();
    let s = arc.lock().unwrap();
    let prop = s
        .map()
        .entities
        .iter()
        .find(|e| e.id == prop_id)
        .expect("prop exists");
    assert_eq!(prop.properties.get("solid").map(String::as_str), Some("0"));
    assert_eq!(
        prop.properties.get("fademaxdist").map(String::as_str),
        Some("15500")
    );
}
