use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    DockTab, EditorUiState, Lang, SmartPreset, UiAction, UiFrameMetrics, concise_fgd_label,
    render_studio_frame, validate_shortcut_table,
};
use omni_session::{AtmospherePreset, BlockSpec, Command, PositionSpec, Session};

const EXPECTED_REST_CONTROLS: usize = 25;

struct HarnessState {
    ui_state: EditorUiState,
    session: Session,
    last_actions: Rc<RefCell<Vec<UiAction>>>,
    last_metrics: Rc<RefCell<UiFrameMetrics>>,
}

fn run_single_frame(state: HarnessState) -> (Harness<'static, HarnessState>, UiFrameMetrics) {
    let metrics_ref = Rc::clone(&state.last_metrics);
    let mut harness = Harness::new_ui_state(
        |ui, st: &mut HarnessState| {
            let (actions, metrics) = render_studio_frame(ui, &mut st.ui_state, &st.session);
            *st.last_actions.borrow_mut() = actions;
            *st.last_metrics.borrow_mut() = metrics;
        },
        state,
    );
    harness.run_steps(2);
    let metrics = *metrics_ref.borrow();
    (harness, metrics)
}

#[test]
fn menu_free_studio_chrome_hits_23_fixed_controls_and_exposes_visual_dock_tabs() {
    validate_shortcut_table().expect("shortcut table has zero duplicates");

    // Populate 1 block (unselected) so the empty-map Welcome Card is absent and we audit the pure
    // resting studio chrome (`23` permanent controls + `8` scrollable Build catalog buttons).
    let mut populated = Session::new_in_memory();
    populated
        .apply(&[Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [128.0, 128.0, 16.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        }])
        .unwrap();

    let state = HarnessState {
        ui_state: EditorUiState::default(),
        session: populated,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, metrics) = run_single_frame(state);
    assert_eq!(metrics.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(metrics.fixed_rest_controls <= 25);
    assert_eq!(metrics.inspector_essential_controls, 0);

    // Honest AccessKit `Role::Button` frame-chrome audit (`BAUPLAN.md` §11 & Paket 3.2d):
    // Count EVERY real `Role::Button` node exposed by AccessKit across the resting studio frame,
    // separating scrollable Build-tab catalog entries (8) from permanent frame chrome (24 <= 25,
    // leaving 1 full slot for upcoming primary tool `Z`).
    let catalog_labels = [
        "Sealed Hut",
        "Heavy Tank Gate",
        "Resource Node",
        "Shapes & Recipes",
        "Alpine Terrain + Road",
        "Insert Landscape",
        "Texture",
        "Prop (.mdl)",
        "Entity",
    ];
    let mut frame_button_labels = Vec::new();
    let mut catalog_button_count = 0usize;
    for node in harness.query_all_by_role(egui::accesskit::Role::Button) {
        let lbl = node.accesskit_node().label().unwrap_or_default();
        // Note: `"Entity"` appears once as the fixed Tool Tile (`E`) and once in Active Palette well.
        if catalog_labels.contains(&lbl.as_str())
            && !(lbl == "Entity" && !frame_button_labels.iter().any(|x| x == "Entity"))
        {
            catalog_button_count += 1;
        } else {
            frame_button_labels.push(lbl);
        }
    }
    assert_eq!(
        catalog_button_count, 9,
        "scrollable Build catalog buttons mismatch"
    );
    assert_eq!(
        frame_button_labels.len(),
        metrics.fixed_rest_controls,
        "AccessKit Role::Button fixed chrome count must match UiFrameMetrics 1:1: {frame_button_labels:?}"
    );
    assert!(frame_button_labels.len() <= 25);

    // Verify menu-free 2026 Studio controls: Project capsule, Command bar, Play CTA, Left Dock
    // sculpted tool tiles, Build/World/Scene tabs, Floating Viewport Pill, and Footer links.
    assert!(harness.query_by_label("Project").is_some());
    assert!(harness.query_by_label("Play  F9").is_some());
    assert!(harness.query_by_label("Select").is_some());
    assert!(harness.query_by_label("Measure").is_some());
    assert!(harness.query_by_label("Build").is_some());
    assert!(harness.query_by_label("World").is_some());
    assert!(harness.query_by_label("3D View").is_some());
    assert!(harness.query_by_label("Tools").is_some());
    assert!(harness.query_by_label("EN").is_some());
    assert!(harness.query_by_label("? Shortcuts").is_some());

    // Floating `Tools` pill toggles 3D Tool-Brush (Skybox/Nodraw) edit mode cleanly.
    assert!(!harness.state().ui_state.show_tool_brushes);
    harness.get_by_label("Tools").click();
    harness.run_steps(1);
    assert!(harness.state().ui_state.show_tool_brushes);
    harness.get_by_label("Tools").click();
    harness.run_steps(1);
    assert!(!harness.state().ui_state.show_tool_brushes);

    // Direct visual card on `Build` tab works in 1 click without opening any menu!
    harness.get_by_label("Sealed Hut").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::InsertPreset(SmartPreset::SealedHut))
    );

    // Switching to `World` tab exposes painted Sky/Sun Atmosphere Orbs, Skybox picker & Tactical QA!
    harness.get_by_label("World").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.dock_tab, DockTab::World);
    harness.get_by_label("Alpine Noon").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::ApplyAtmosphere(AtmospherePreset::AlpineNoon))
    );
    // The sky pictures come from the game's own files, which Wine and GitHub Actions do not have.
    let no_game = cfg!(windows) && omni_session::discover_empires_game_dir().is_none();
    if cfg!(ci) || no_game {
        return;
    }
    harness.state_mut().ui_state.skybox_query = "day01_01".to_owned();
    harness.run_steps(2);
    harness.get_by_label("sky_day01_01").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::SetSkybox("sky_day01_01".to_owned()))
    );
}

#[test]
fn progressive_transform_drawer_and_zero_truncation_essential_card_work() {
    assert_eq!(
        concise_fgd_label("movedir", "Move Direction (Pitch Yaw Roll)", Lang::En),
        "Move Direction"
    );
    assert_eq!(
        concise_fgd_label("wait", "Delay Before Reset (-1 stay)", Lang::En),
        "Reset Delay"
    );

    let mut session = Session::new_in_memory();
    let summary = session
        .apply(&[
            Command::Block {
                name: Some("wall_1".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 16.0, 112.0],
                    material: Some("DEV/DEV_MEASUREWALL01A".to_string()),
                },
            },
            Command::Object {
                name: Some("door_1".to_string()),
                classname: "func_door".to_string(),
                origin: None,
                properties: BTreeMap::from([
                    ("movedir".to_string(), "0 90 0".to_string()),
                    ("speed".to_string(), "100".to_string()),
                    ("wait".to_string(), "4".to_string()),
                    ("lip".to_string(), "8".to_string()),
                ]),
                blocks: vec![BlockSpec::Box {
                    origin: PositionSpec::absolute(64.0, 0.0, 0.0),
                    size: [64.0, 16.0, 112.0],
                    material: None,
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();

    session.set_selection(vec![summary.created_ids[0].clone()]);
    let block_state = HarnessState {
        ui_state: EditorUiState::default(),
        session,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, block_metrics) = run_single_frame(block_state);
    assert_eq!(block_metrics.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert_eq!(block_metrics.inspector_essential_controls, 4);

    harness.get_by_label("Fit to Face").click();
    harness.run_steps(1);
    let actions = harness.state().last_actions.borrow().clone();
    assert!(actions.iter().any(|a| matches!(
        a,
        UiAction::ApplyCommands(cmds) if matches!(cmds.first(), Some(Command::FitTexture { .. }))
    )));

    assert!(!harness.state().ui_state.inspector_open_transform);
    harness.get_by_label("Transform").click();
    harness.run_steps(2);
    assert!(harness.state().ui_state.inspector_open_transform);
    harness.get_by_label("90°").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::RotateSelection90)
    );

    let door_id = summary.created_ids[1].clone();
    harness.state_mut().session.set_selection(vec![door_id]);
    harness.state_mut().ui_state.inspector_open_transform = false;
    harness.run_steps(2);
    let entity_metrics = *harness.state().last_metrics.borrow();
    assert!((1..=5).contains(&entity_metrics.inspector_essential_controls));
}

#[test]
fn language_toggle_german_dock_and_raycast_command_palette_work() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[Command::Room {
            name: Some("hut".to_string()),
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [384.0, 256.0, 160.0],
            wall_thickness: 16.0,
            wall_material: None,
            floor_material: None,
            ceiling_material: None,
        }])
        .unwrap();

    let ui_state = EditorUiState {
        lang: Lang::De,
        show_search: true,
        show_cheatsheet: true,
        show_agent_popover: true,
        search_query: "hut".to_string(),
        ..EditorUiState::default()
    };
    let hits = ui_state.filter_quick_search(&session, 10);
    assert!(!hits.is_empty());

    let state = HarnessState {
        ui_state,
        session,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, metrics) = run_single_frame(state);
    assert_eq!(metrics.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(harness.query_by_label("Bauen").is_some());
    assert!(harness.query_by_label("Welt").is_some());
    assert!(harness.query_by_label("Tastenbelegung").is_some());
    assert!(harness.query_by_label("Agent anhalten").is_some());

    harness.get_by_label("DE").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.lang, Lang::En);
    assert!(harness.query_by_label("Build").is_some());
}

#[test]
fn guardian_popover_player_presets_autofix_and_smart_presets_work() {
    let mut session = Session::new_empires_starter().expect("empires starter");
    let fog_id = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("starter fog")
        .id
        .clone();

    session
        .apply(&[Command::Set {
            target: fog_id,
            properties: BTreeMap::from([("farz".to_owned(), "-1".to_owned())]),
            remove: Vec::new(),
        }])
        .unwrap();

    let ui_state = EditorUiState {
        show_guardian_popover: true,
        ..EditorUiState::default()
    };
    let state = HarnessState {
        ui_state,
        session,
        last_actions: Rc::new(RefCell::new(Vec::new())),
        last_metrics: Rc::new(RefCell::new(UiFrameMetrics::default())),
    };
    let (mut harness, metrics) = run_single_frame(state);
    assert_eq!(metrics.fixed_rest_controls, EXPECTED_REST_CONTROLS);
    assert!(
        harness
            .query_by_label("Empires Optimization Guardian")
            .is_some()
    );

    for preset in [16u32, 32, 48, 64] {
        harness.get_by_label(&format!("{preset}p")).click();
        harness.run_steps(1);
        let actions = harness.state().last_actions.borrow().clone();
        assert!(actions.contains(&UiAction::SetTargetPlayers(preset)));
        harness.state_mut().session.set_target_players(preset);
        harness.run_steps(2);
    }

    // Lifting the whole map is a hint with its own button and not one of the safe repairs.
    harness.get_by_label("Lift Whole Map").scroll_to_me();
    harness.run_steps(3);
    harness.get_by_label("Lift Whole Map").click();
    harness.run_steps(1);
    let lift = UiAction::GuardianFix("ground_at_origin".to_owned());
    assert!(harness.state().last_actions.borrow().contains(&lift));

    harness.get_by_label("Auto-Fix Safe Issues (1)").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .last_actions
            .borrow()
            .contains(&UiAction::GuardianAutoFix)
    );
    let fix_summary = harness
        .state_mut()
        .session
        .apply_suggested_fixes(None)
        .expect("auto-fix succeeds");
    assert!(!fix_summary.applied_codes.is_empty());
    assert_eq!(harness.state().session.run_checks().error_count(), 0);
    harness.state_mut().session.undo().expect("undo auto-fix");
    assert!(harness.state().session.run_checks().error_count() >= 1);

    for preset in SmartPreset::ALL {
        let cmds = preset.commands(harness.state().session.map(), "DEV/DEV_MEASUREWALL01A");
        assert!(!cmds.is_empty());
        harness
            .state_mut()
            .session
            .apply(&cmds)
            .expect("apply smart preset");
    }
}
