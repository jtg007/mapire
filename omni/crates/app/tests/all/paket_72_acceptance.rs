//! Paket 7.2 Acceptance Suite (`omni-app`):
//! 1. DE/EN invariants (`fixed_rest_controls == 25 <= 25`, zero banned glyphs, 100% AccessKit
//!    labels, fits `1280x720`) across resting editor, `Welt` dock card, `F5` Infantry HUD,
//!    `Shift+F5` Vehicle HUD, and `F6` Commander HUD, plus `Ctrl+K`, optics toggles synced to
//!    `ViewLookProvider`, and `F5`/`Shift+F5`/`F6`/`Esc` shortcuts.
//! 2. End-to-end non-destructive flow: Infantry blocked by closed `func_door` -> `E` presses
//!    `func_button` -> door opens via `omni-logic` -> Infantry walks through; Vehicle cycles all
//!    14 Empires vehicles, `be_heavy` blocks in `160 HU` alley and passes `300 HU` gate; Commander
//!    cycles/rotates buildings, evaluates clear ground vs `emp_comm_restrict`; `Esc` restores
//!    editor camera with `Session::map()` hash & Undo history 100% untouched.

use std::collections::BTreeSet;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    DockTab, Lang, ShortcutAction, StudioHost, UiAction, UiAction72, UiFrameMetrics,
    ViewLookProvider,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, BuildBlockReason, Command, DEFAULT_VEHICLE_ID, EMPIRES_VEHICLES, IoConnection,
    PlaytestInput, PlaytestMode, PositionSpec, Session, TractionState, canonical_map_hash,
};

const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
const EXPECTED_REST_CONTROLS: usize = 25;
type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(
    session: Session,
    lang: Lang,
) -> (Harness<'static, HostState>, Arc<ViewLookProvider>) {
    let look = Arc::new(ViewLookProvider::new());
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    host.set_look_provider(Arc::clone(&look));
    let h = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_72",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        );
    (h, look)
}

fn assert_invariants(h: &Harness<'_, HostState>, ctx: &str) {
    assert_eq!(
        h.state().2.fixed_rest_controls,
        EXPECTED_REST_CONTROLS,
        "{ctx}: fixed_rest_controls drift"
    );
    assert!(h.state().2.fixed_rest_controls <= 25);
    for role in [
        egui::accesskit::Role::Button,
        egui::accesskit::Role::Label,
        egui::accesskit::Role::CheckBox,
        egui::accesskit::Role::Slider,
    ] {
        for node in h.query_all_by_role(role) {
            let lbl = node.accesskit_node().label().unwrap_or_default();
            if role != egui::accesskit::Role::Label {
                assert!(!lbl.is_empty(), "{ctx}: unlabeled {role:?}");
            }
            for &ch in BANNED_GLYPHS {
                assert!(!lbl.contains(ch), "{ctx}: banned '{ch}' in `{lbl}`");
            }
            if role == egui::accesskit::Role::Button {
                let r = node.rect();
                assert!(
                    r.min.x >= -1.0 && r.min.y >= -1.0 && r.max.x <= 1281.0 && r.max.y <= 721.0,
                    "{ctx}: button `{lbl}` clips outside 1280x720: {r:?}"
                );
            }
        }
    }
}

fn act72(h: &mut Harness<'_, HostState>, a: UiAction72) {
    h.state_mut().0.execute_ui_action(UiAction::Action72(a));
}

fn sum<'a>(h: &'a Harness<'_, HostState>) -> &'a omni_app::gui::PlaytestUiSummary {
    &h.state().0.ui_state.studio_42b.playtest_72.summary
}

fn veh_cam_dist(h: &Harness<'_, HostState>) -> f64 {
    let hull = h
        .state()
        .0
        .playtest_overlay_view_72()
        .unwrap()
        .vehicle_hull_center;
    (h.state().0.cameras.perspective.position - DVec3::from_array(hull)).length()
}

fn assert_search_hit(h: &mut Harness<'_, HostState>, query: &str, label: &str) {
    h.state_mut().0.ui_state.show_search = true;
    h.state_mut().0.ui_state.search_query = query.to_owned();
    h.run_steps(2);
    assert!(
        h.query_all_by_role(egui::accesskit::Role::Button).any(|n| n
            .accesskit_node()
            .label()
            .is_some_and(|l| l.contains(label))),
        "Ctrl+K missing `{label}` for `{query}`"
    );
}

fn wbox(name: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.into()),
        shape: box_spec(min, max, mat),
    }
}

fn obj_cmd(
    name: &str,
    cls: &str,
    origin: Option<[f64; 3]>,
    props: &[(&str, &str)],
    blocks: Vec<BlockSpec>,
    connections: Vec<IoConnection>,
) -> Command {
    Command::Object {
        name: Some(name.into()),
        classname: cls.into(),
        origin: origin.map(|p| PositionSpec::absolute(p[0], p[1], p[2])),
        properties: props
            .iter()
            .map(|(k, v)| ((*k).into(), (*v).into()))
            .collect(),
        blocks,
        block_ids: Vec::new(),
        connections,
    }
}

fn box_spec(min: [f64; 3], max: [f64; 3], mat: &str) -> BlockSpec {
    BlockSpec::Box {
        origin: PositionSpec::absolute(min[0], min[1], min[2]),
        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        material: Some(mat.into()),
    }
}

fn build_tank_gate_map(gap_hu: f64) -> Session {
    let mut sess = Session::new_in_memory();
    let hg = gap_hu * 0.5;
    let cmds = [
        wbox(
            "gate_floor",
            [-512.0, -512.0, -32.0],
            [1200.0, 512.0, 0.0],
            "DEV/CONCRETE",
        ),
        wbox(
            "gate_l",
            [240.0, hg, 0.0],
            [560.0, hg + 64.0, 160.0],
            "DEV/WALL",
        ),
        wbox(
            "gate_r",
            [240.0, -hg - 64.0, 0.0],
            [560.0, -hg, 160.0],
            "DEV/WALL",
        ),
        obj_cmd(
            "spawn_imp",
            "emp_info_player_imp",
            Some([0.0, 0.0, 0.0]),
            &[("angles", "0 0 0")],
            vec![],
            vec![],
        ),
    ];
    sess.apply(&cmds).expect("build tank gate map");
    sess
}

fn build_playtest_test_map() -> (Session, String) {
    let mut sess = Session::new_in_memory();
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
            "arena_floor",
            [-512.0, -1024.0, -32.0],
            [1600.0, 1200.0, 0.0],
            "DEV/CONCRETE",
        ),
        wbox(
            "door_jamb_l",
            [128.0, 64.0, 0.0],
            [160.0, 160.0, 160.0],
            "DEV/WALL",
        ),
        wbox(
            "door_jamb_r",
            [128.0, -160.0, 0.0],
            [160.0, -64.0, 160.0],
            "DEV/WALL",
        ),
        obj_cmd(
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
        obj_cmd(
            "bunker_btn",
            "func_button",
            None,
            &[("targetname", "bunker_btn")],
            vec![box_spec(
                [76.0, -24.0, 36.0],
                [108.0, 24.0, 84.0],
                "DEV/BUTTON",
            )],
            vec![open_conn],
        ),
        obj_cmd(
            "spawn_imp",
            "emp_info_player_imp",
            Some([0.0, 0.0, 0.0]),
            &[("angles", "0 0 0")],
            vec![],
            vec![],
        ),
        obj_cmd(
            "no_build_zone",
            "emp_comm_restrict",
            None,
            &[("targetname", "no_build_zone")],
            vec![box_spec(
                [700.0, -800.0, 0.0],
                [1300.0, -200.0, 256.0],
                "TOOLS/TOOLSTRIGGER",
            )],
            vec![],
        ),
    ];
    let res = sess.apply(&cmds).expect("build playtest map");
    let door_id = res
        .created_ids
        .iter()
        .find(|id| {
            sess.map()
                .entities
                .iter()
                .any(|e| &e.id == *id && e.classname == "func_door")
        })
        .cloned()
        .expect("door entity id");
    (sess, door_id)
}

#[test]
fn playtest_invariants_de_en_shortcuts_optics_and_ctrl_k() {
    for (lang, sun_lbl, light_lbl, s_inf, s_veh, s_sun, s_lit, s_sky) in [
        (
            Lang::De,
            "Sonnenschatten",
            "Live-Lichter",
            "Playtest: Infanterie (F5)",
            "Playtest: Fahrzeug (Shift+F5)",
            "Sonnenschatten umschalten",
            "Live-Lichter umschalten",
            "3D-Skybox-Vorschau umschalten",
        ),
        (
            Lang::En,
            "Sun Shadows",
            "Live Lights",
            "Playtest: Infantry (F5)",
            "Playtest: Vehicle (Shift+F5)",
            "Toggle Sun Shadows",
            "Toggle Live Lights",
            "Toggle 3D Skybox Preview",
        ),
    ] {
        let (sess, _) = build_playtest_test_map();
        let (mut h, look) = make_harness(sess, lang);
        let saved_cam_pos = h.state().0.cameras.perspective.position;
        h.run_steps(2);
        assert_invariants(&h, "rest");

        // The display menu above the 3D view holds the optics, in sync with ViewLookProvider.
        h.get_by_label(if lang == Lang::De {
            "Textur"
        } else {
            "Textured"
        })
        .click();
        h.run_steps(3);
        assert!(h.query_by_label(sun_lbl).is_some(), "missing `{sun_lbl}`");
        assert!(
            h.query_by_label(light_lbl).is_some(),
            "missing `{light_lbl}`"
        );
        assert!(
            h.query_by_label("3D-Skybox").is_some(),
            "missing 3D-Skybox toggle"
        );
        assert!(h.state().0.realtime_optics_config_72().enable_sun_shadows);
        assert!(look.realtime_optics().enable_sun_shadows);
        act72(&mut h, UiAction72::ToggleSunShadows);
        act72(&mut h, UiAction72::ToggleLiveLights);
        act72(&mut h, UiAction72::ToggleSkybox3dPreview);
        let opt = h.state().0.realtime_optics_config_72();
        assert!(
            !opt.enable_sun_shadows && !opt.enable_live_lights && !opt.enable_3d_skybox_preview
        );
        assert_eq!(look.realtime_optics(), opt);
        h.run_steps(2);

        // Verify Ctrl+K hits for Playtest modes & optics toggles.
        assert_search_hit(&mut h, "playtest", s_inf);
        assert_search_hit(&mut h, "playtest", s_veh);
        assert_search_hit(&mut h, "playtest", "Playtest: Commander (F6)");
        assert_search_hit(&mut h, "optik", s_sun);
        assert_search_hit(&mut h, "live", s_lit);
        assert_search_hit(&mut h, "skybox", s_sky);
        h.state_mut().0.ui_state.show_search = false;
        h.state_mut().0.ui_state.dock_tab = DockTab::Build;

        // Verify F5, Shift+F5, F6 HUD invariants in DE & EN, plus quad_view & camera restore.
        h.state_mut().0.ui_state.quad_view = true;
        h.state_mut()
            .0
            .handle_shortcut(ShortcutAction::PlaytestInfantry);
        assert!(h.state().0.is_playtest_active() && !h.state().0.ui_state.quad_view);
        h.run_steps(2);
        assert_invariants(&h, "hud_infantry");
        h.state_mut()
            .0
            .handle_shortcut(ShortcutAction::PlaytestVehicle);
        h.run_steps(2);
        assert_invariants(&h, "hud_vehicle");
        h.state_mut()
            .0
            .handle_shortcut(ShortcutAction::PlaytestCommander);
        h.run_steps(2);
        assert_invariants(&h, "hud_commander");
        h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
        assert!(!h.state().0.is_playtest_active() && h.state().0.ui_state.quad_view);
        let restored = h.state().0.cameras.perspective.position;
        assert!(
            (restored - saved_cam_pos).length() < 1e-4,
            "Esc must restore camera"
        );
        h.run_steps(2);
        assert_invariants(&h, "restored_after_esc");
    }
}

#[test]
fn end_to_end_infantry_door_io_heavy_tank_14_vehicles_and_commander_cursor() {
    let (sess, door_id) = build_playtest_test_map();
    let (mut h, _) = make_harness(sess, Lang::De);
    let (before_hash, before_rev, before_undo, before_redo) = {
        let arc = h.state().0.backend().session();
        let mut s = arc.lock().unwrap();
        let block_id = s.map().blocks[0].id.clone();
        s.set_selection(vec![block_id]);
        (
            canonical_map_hash(s.map()),
            s.revision(),
            s.history().undo_len(),
            s.history().redo_len(),
        )
    };
    h.state_mut()
        .0
        .cameras
        .perspective
        .look_at(DVec3::new(-64.0, 0.0, 64.0), DVec3::new(128.0, 0.0, 64.0));

    // 1. Infantry blocked by closed func_door, blocks mutating keys/shortcuts, opens via E.
    h.state_mut().0.enter_playtest_72(PlaytestMode::Infantry);
    let mods = winit::keyboard::ModifiersState::empty();
    let ctrl = winit::keyboard::ModifiersState::CONTROL;
    for (k, m) in [
        (winit::keyboard::KeyCode::KeyR, mods),
        (winit::keyboard::KeyCode::Delete, mods),
        (winit::keyboard::KeyCode::KeyD, ctrl),
        (winit::keyboard::KeyCode::KeyG, mods),
    ] {
        assert!(h.state_mut().0.handle_playtest_key_72(k, true, false, m));
    }
    assert!(!h.state_mut().0.handle_playtest_key_72(
        winit::keyboard::KeyCode::KeyK,
        true,
        false,
        ctrl
    ));
    for act in [
        ShortcutAction::Rotate90,
        ShortcutAction::Delete,
        ShortcutAction::Duplicate,
        ShortcutAction::SnapToGround,
    ] {
        h.state_mut().0.handle_shortcut(act);
    }
    let fwd = PlaytestInput {
        forward: 1.0,
        ..Default::default()
    };
    for _ in 0..80 {
        h.state_mut().0.step_playtest_72(fwd, 0.02);
    }
    let blocked_x = h.state().0.playtest_overlay_view_72().unwrap();
    assert!(h.state().0.open_door_ids_72().is_empty() && blocked_x.active);
    assert!(h.state().0.cameras.perspective.position.x < 128.0);
    assert!(h.state_mut().0.interact_playtest_front_72().is_some());
    assert!(h.state().0.open_door_ids_72().contains(&door_id));
    assert!(!h.state().0.playtest_io_log_72().is_empty());
    for _ in 0..100 {
        h.state_mut().0.step_playtest_72(fwd, 0.02);
    }
    assert!(h.state().0.cameras.perspective.position.x > 165.0);

    // 2. Vehicle: cycle all 14, verify zoom persists across step, test narrow vs wide gate.
    act72(&mut h, UiAction72::EnterPlaytest(PlaytestMode::Vehicle));
    let mut seen_vehicles = BTreeSet::new();
    for _ in 0..EMPIRES_VEHICLES.len() {
        seen_vehicles.insert(sum(&h).vehicle_id.clone());
        act72(&mut h, UiAction72::CycleVehicle(1));
    }
    assert_eq!(seen_vehicles.len(), 14, "must cycle all 14 vehicles");
    act72(&mut h, UiAction72::SelectVehicle(DEFAULT_VEHICLE_ID.into()));
    let veh_dist_0 = veh_cam_dist(&h);
    assert!(h.state_mut().0.adjust_playtest_zoom_72(4.0));
    h.state_mut()
        .0
        .step_playtest_72(PlaytestInput::default(), 0.02);
    let veh_dist_in = veh_cam_dist(&h);
    assert!(
        veh_dist_in < veh_dist_0 - 20.0,
        "vehicle scroll zoom must persist"
    );

    // Drive be_heavy into narrow 160 HU alley (Blocked) vs wide 300 HU gate (passes).
    let (mut h_narrow, _) = make_harness(build_tank_gate_map(160.0), Lang::De);
    h_narrow
        .state_mut()
        .0
        .enter_playtest_72(PlaytestMode::Vehicle);
    let mut saw_blocked = false;
    for _ in 0..100 {
        h_narrow.state_mut().0.step_playtest_72(fwd, 0.02);
        saw_blocked |= sum(&h_narrow).traction == TractionState::Blocked;
    }
    assert!(saw_blocked, "be_heavy must report Blocked in 160 HU alley");

    let (mut h_wide, _) = make_harness(build_tank_gate_map(300.0), Lang::De);
    h_wide
        .state_mut()
        .0
        .enter_playtest_72(PlaytestMode::Vehicle);
    for _ in 0..160 {
        h_wide.state_mut().0.step_playtest_72(fwd, 0.02);
    }
    let ov_wide = h_wide.state().0.playtest_overlay_view_72().unwrap();
    assert!(ov_wide.vehicle_hull_center[0] > 420.0 && !ov_wide.vehicle_blocked);

    // 3. Commander: cycle, rotate +45 deg, toggle faction, zoom persists, clear vs restricted.
    h.state_mut().0.enter_playtest_72(PlaytestMode::Commander);
    let comm_z0 = h.state().0.cameras.perspective.position.z;
    assert!(h.state_mut().0.adjust_playtest_zoom_72(5.0));
    h.state_mut()
        .0
        .step_playtest_72(PlaytestInput::default(), 0.02);
    assert!(h.state().0.cameras.perspective.position.z < comm_z0 - 100.0);
    act72(&mut h, UiAction72::CycleCommanderBuilding(6));
    act72(&mut h, UiAction72::RotateCommanderBuilding(45.0));
    assert!((sum(&h).commander_build_yaw - 45.0).abs() < 1e-4);
    let fac_before = sum(&h).commander_faction_be;
    act72(&mut h, UiAction72::ToggleCommanderFaction);
    assert_ne!(sum(&h).commander_faction_be, fac_before);
    let clear = h
        .state_mut()
        .0
        .evaluate_commander_ray_72([1000.0, 400.0, 1000.0], [0.0, 0.0, -1.0])
        .unwrap();
    assert!(clear.valid, "expected clear site OK, got {clear:?}");
    let restricted = h
        .state_mut()
        .0
        .evaluate_commander_ray_72([1000.0, -500.0, 1000.0], [0.0, 0.0, -1.0])
        .unwrap();
    assert!(!restricted.valid && restricted.reason == BuildBlockReason::CommRestricted);
    assert!(
        h.state()
            .0
            .playtest_overlay_view_72()
            .unwrap()
            .commander_cursor
            .is_some()
    );

    // 4. Exit via Esc -> original Session::map() hash & Undo history 100% untouched!
    h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    assert!(!h.state().0.is_playtest_active());
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), before_hash);
    assert_eq!(sess.revision(), before_rev);
    assert_eq!(sess.history().undo_len(), before_undo);
    assert_eq!(sess.history().redo_len(), before_redo);
}
