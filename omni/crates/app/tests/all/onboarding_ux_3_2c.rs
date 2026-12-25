//! Paket 3.2c Acceptance Suite: Beginner Onboarding, Self-Explanatory Block Presets,
//! Always-Reachable Prefabs & Terrain, Building-First Material Catalog, Full DE/EN Localization,
//! and Cross-Platform OS Locale Detection.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    BlockShapePreset, EditorUiState, Lang, StudioHost, ToolController, ToolKind,
    build_practice_room_commands, material_tooltip,
};
use omni_app::{CliAction, parse_args};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    BlockSpec, Command, MaterialCategory, PlayRequest, PositionSpec, Session,
    is_source_tool_material,
};
use omni_view::{Camera, ViewKind, project_world_to_norm};

#[test]
fn empty_map_welcome_card_calm_guardian_and_practice_room_work() {
    // 1. German empty map shows Welcome Card & calm "Leere Karte" Guardian pill (never red "1 Err")!
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    let host = StudioHost::new(Arc::clone(&backend), Lang::De);
    let mut harness = Harness::new_ui_state(
        |ui, h: &mut StudioHost| {
            let metrics = h.draw_ui(ui, None);
            assert_eq!(metrics.fixed_rest_controls, 25);
            assert!(metrics.fixed_rest_controls <= 25);
        },
        host,
    );
    harness.run_steps(2);

    assert!(harness.query_by_label("Leere Karte").is_some());
    assert!(harness.query_by_label("1 Err").is_none());
    assert!(harness.query_by_label("1 Fehler").is_none());
    assert!(harness.query_by_label("Neue Empires-Startkarte").is_some());
    assert!(harness.query_by_label("VMF / .mapire öffnen").is_some());
    assert!(harness.query_by_label("Fertiger Übungsraum").is_some());
    assert!(
        harness
            .query_by_label("Auf leerer Fläche starten")
            .is_some()
    );

    // Opening Guardian popover on an empty map MUST NOT show an enabled Auto-Fix button
    // (which would spawn a stray fog controller and turn "Leere Karte" into red "1 Fehler").
    harness.get_by_label("Leere Karte").click();
    harness.run_steps(2);
    assert!(
        harness
            .query_by_label("Sichere Probleme beheben (1)")
            .is_none()
    );
    assert!(harness.query_by_label("Sichere Probleme beheben").is_none());
    harness.get_by_label("Schließen").click();
    harness.run_steps(2);

    // Clicking "Auf leerer Fläche starten" dismisses the Welcome Card cleanly.
    harness.get_by_label("Auf leerer Fläche starten").click();
    harness.run_steps(2);
    assert!(harness.state().ui_state.welcome_dismissed);
    assert!(harness.query_by_label("Fertiger Übungsraum").is_none());

    // Re-enable Welcome Card & click 1-click "Fertiger Übungsraum"!
    harness.state_mut().ui_state.welcome_dismissed = false;
    harness.run_steps(2);
    harness.get_by_label("Fertiger Übungsraum").click();
    harness.run_steps(2);

    assert!(
        !harness.state().has_unsaved_user_edits(),
        "brand-new practice room must start as a clean baseline without false discard prompts"
    );
    {
        let sess_arc = backend.session();
        let sess = sess_arc.lock().unwrap();
        assert_eq!(sess.history().undo_len(), 0);
        assert_eq!(
            sess.map().blocks.len(),
            7,
            "practice room = 6 room brushes + 1 cover crate"
        );
        assert_eq!(
            sess.run_checks().error_count(),
            0,
            "practice room must have 0 Guardian errors: {:?}",
            sess.run_checks().findings
        );
        let fog = sess
            .map()
            .entities
            .iter()
            .find(|e| e.classname == "env_fog_controller")
            .expect("practice room env_fog_controller");
        let farz: i32 = fog.properties.get("farz").unwrap().parse().unwrap();
        assert!(farz >= 49152, "practice room farz must be >= 49152");
    }
    // 3D perspective camera must sit *inside* the sealed practice room (not outside a solid wall!).
    let cam_pos = harness.state().cameras.perspective.position;
    assert!(
        cam_pos.x > -256.0
            && cam_pos.x < 256.0
            && cam_pos.y > -192.0
            && cam_pos.y < 192.0
            && cam_pos.z > 0.0
            && cam_pos.z < 192.0,
        "practice room perspective camera must start inside room, got {cam_pos:?}"
    );
    // Welcome card disappears once geometry exists.
    assert!(harness.query_by_label("Fertiger Übungsraum").is_none());

    // Real VBSP seal verification for the practice room whenever Source/Empires compilers are installed.
    let mut vbsp_sess = Session::new_in_memory();
    vbsp_sess
        .apply(&build_practice_room_commands())
        .expect("apply practice room");
    let req = PlayRequest {
        vbsp_only: true,
        launch: false,
        ..PlayRequest::default()
    };
    if let Ok(job) = vbsp_sess.prepare_play_job(&req)
        && let Ok((summary, leak)) = job.run_blocking()
    {
        assert!(
            summary.success && !summary.leaked && leak.is_none(),
            "practice room must be VBSP-sealed with zero leaks: {summary:?}"
        );
    }

    // 2. English empty map -> "New Empires Starter Map" + "Create map" builds sealed starter (0 errors).
    let backend_en = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    let host_en = StudioHost::new(Arc::clone(&backend_en), Lang::En);
    let mut harness_en = Harness::new_ui_state(
        |ui, h: &mut StudioHost| {
            h.draw_ui(ui, None);
        },
        host_en,
    );
    harness_en.run_steps(2);
    assert!(harness_en.query_by_label("Empty Map").is_some());
    harness_en.get_by_label("New Empires Starter").click();
    harness_en.run_steps(4);
    harness_en.get_by_label("Create map").click();
    harness_en.run_steps(2);
    {
        let sess_arc = backend_en.session();
        let sess = sess_arc.lock().unwrap();
        assert!(!sess.map().blocks.is_empty());
        assert_eq!(sess.run_checks().error_count(), 0);
    }
    assert!(harness_en.query_by_label("New Empires Starter").is_none());
}

#[test]
fn block_tool_presets_hint_and_always_reachable_prefabs_terrain_work() {
    // 1. UI: Block (B) exposes 1-line hint, 4 shape presets, AND 1-click "Vorlagen & Gelände" toggle
    // while remaining inside Block (B) or Entity (E) tool.
    let mut populated = Session::new_in_memory();
    populated
        .apply(&[Command::Block {
            name: Some("base".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(-512.0, -512.0, -16.0),
                size: [1024.0, 1024.0, 16.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        }])
        .unwrap();
    let backend = Arc::new(LocalSessionBackend::new(populated));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::De);
    host.ui_state.activate_tool(ToolKind::Block);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                h.draw_ui(ui, None);
            },
            host,
        );
    harness.run_steps(2);

    assert!(harness.query_by_label("Wand").is_some());
    assert!(harness.query_by_label("Boden").is_some());
    assert!(harness.query_by_label("Raum").is_some());
    assert!(harness.query_by_label("Vorlagen & Gelände").is_some());

    harness.get_by_label("Wand").click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.block_preset,
        BlockShapePreset::Wall
    );
    assert_eq!(harness.state().ui_state.block_height_hu, 128);
    assert_eq!(harness.state().ui_state.block_thickness_hu, 16);

    harness.get_by_label("Raum").click();
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui_state.block_preset,
        BlockShapePreset::Room
    );
    assert_eq!(harness.state().ui_state.block_height_hu, 160);

    // Switch Build sub-tab to "Vorlagen & Gelände" WITHOUT leaving Block (B) tool!
    harness.get_by_label("Vorlagen & Gelände").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.tool, ToolKind::Block);
    assert!(harness.state().ui_state.show_build_prefabs);
    assert!(harness.query_by_label("Dichte Hütte").is_some());
    assert!(harness.query_by_label("Alpengelände + Straße").is_some());

    // Switch to Entity (E) -> also exposes "Vorlagen & Gelände" directly!
    harness.state_mut().ui_state.activate_tool(ToolKind::Entity);
    harness.run_steps(2);
    assert!(!harness.state().ui_state.show_build_prefabs);
    harness.get_by_label("Vorlagen & Gelände").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.tool, ToolKind::Entity);
    assert!(harness.query_by_label("Alpengelände + Straße").is_some());

    // 2. Real 3D mouse drags for Wall, Floor, Room & Block presets produce exact expected geometry!
    let mut sess = Session::new_in_memory();
    let gate = LocalSessionBackend::new(Session::new_in_memory()).gesture_gate();
    let mut tools = ToolController::new(gate);
    let mut ui_state = EditorUiState {
        tool: ToolKind::Block,
        grid_size: 16,
        ..EditorUiState::default()
    };
    let cam = Camera::new_ortho(ViewKind::TopXY, DVec3::ZERO, 512.0);
    let aspect = 16.0 / 9.0;
    let drag_single_size = |tools: &mut ToolController,
                            sess: &mut Session,
                            ui: &mut EditorUiState,
                            p0: DVec3,
                            p1: DVec3|
     -> DVec3 {
        let n0 = project_world_to_norm(&cam, p0, aspect).unwrap();
        let n1 = project_world_to_norm(&cam, p1, aspect).unwrap();
        tools
            .mouse_drag_begin_viewport(sess, ui, &cam, n0, aspect, false, false, false)
            .unwrap();
        tools.mouse_drag_move(ui, &cam, n1, aspect, false);
        assert!(
            tools
                .mouse_drag_end(sess, ui, &cam, n1, aspect, false, false)
                .unwrap()
        );
        let id = sess.selection()[0].clone();
        sess.map()
            .blocks
            .iter()
            .find(|b| b.id == id)
            .unwrap()
            .bounds()
            .unwrap()
            .size()
    };

    // Wall drag along X: 256 HU long x 16 HU thick x 128 HU tall!
    ui_state.select_block_preset(BlockShapePreset::Wall);
    let wall_sz = drag_single_size(
        &mut tools,
        &mut sess,
        &mut ui_state,
        DVec3::ZERO,
        DVec3::new(256.0, 32.0, 0.0),
    );
    assert!(
        (wall_sz - DVec3::new(256.0, 16.0, 128.0)).length() < 1e-3,
        "wall_sz={wall_sz:?}"
    );

    // Floor drag: 256 x 192 x 16 HU slab!
    ui_state.select_block_preset(BlockShapePreset::Floor);
    let floor_sz = drag_single_size(
        &mut tools,
        &mut sess,
        &mut ui_state,
        DVec3::new(-256.0, 0.0, 0.0),
        DVec3::new(0.0, 192.0, 0.0),
    );
    assert!(
        (floor_sz - DVec3::new(256.0, 192.0, 16.0)).length() < 1e-3,
        "floor_sz={floor_sz:?}"
    );

    // Block preset obeys explicit `block_height_hu = 64` even when `grid_size = 128`!
    ui_state.select_block_preset(BlockShapePreset::Block);
    ui_state.grid_size = 128;
    let blk_sz = drag_single_size(
        &mut tools,
        &mut sess,
        &mut ui_state,
        DVec3::new(0.0, -256.0, 0.0),
        DVec3::new(128.0, -128.0, 0.0),
    );
    assert!((blk_sz.z - 64.0).abs() < 1e-3, "blk_sz={blk_sz:?}");

    // Room drag: 320 x 256 footprint -> 6 sealed brushes on z=0..192, undoable in 1 Ctrl+Z!
    ui_state.grid_size = 16;
    let before = sess.map().blocks.len();
    ui_state.select_block_preset(BlockShapePreset::Room);
    let r0 = project_world_to_norm(&cam, DVec3::new(-320.0, -256.0, 0.0), aspect).unwrap();
    let r1 = project_world_to_norm(&cam, DVec3::ZERO, aspect).unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &cam, r0, aspect, false, false, false)
        .unwrap();
    assert!(tools.mouse_drag_move(&ui_state, &cam, r1, aspect, false));
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &cam, r1, aspect, false, false)
            .unwrap()
    );
    assert_eq!(sess.map().blocks.len(), before + 6);
    assert_eq!(sess.selection().len(), 6);
    let room_ids = sess.selection_set().clone();
    let (min_z, max_z) = sess
        .map()
        .blocks
        .iter()
        .filter(|b| room_ids.contains(&b.id))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), b| {
            let bb = b.bounds().unwrap();
            (mn.min(bb.min.z), mx.max(bb.max.z))
        });
    assert!(min_z.abs() < 1e-3 && (max_z - 192.0).abs() < 1e-3);
    sess.undo().expect("undo 6-brush room atomically");
    assert_eq!(sess.map().blocks.len(), before);

    // Room preset: 1D drag yields NO box preview, and tiny negative drag stays anchored at `start`.
    let nr0 = project_world_to_norm(&cam, DVec3::ZERO, aspect).unwrap();
    let nr_1d = project_world_to_norm(&cam, DVec3::new(-64.0, 0.0, 0.0), aspect).unwrap();
    let nr_tiny = project_world_to_norm(&cam, DVec3::new(-16.0, -16.0, 0.0), aspect).unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &cam, nr0, aspect, false, false, false)
        .unwrap();
    tools.mouse_drag_move(&ui_state, &cam, nr_1d, aspect, false);
    assert!(
        tools
            .overlay_state(&sess, &ui_state, &cam)
            .box_preview
            .is_none()
    );
    tools.mouse_drag_move(&ui_state, &cam, nr_tiny, aspect, false);
    let tiny_prev = tools
        .overlay_state(&sess, &ui_state, &cam)
        .box_preview
        .expect("2D tiny negative room drag shows preview");
    assert!(
        tiny_prev.max.x <= 1e-3 && tiny_prev.max.y <= 1e-3,
        "negative tiny room drag must stay anchored at start=(0,0), got {tiny_prev:?}"
    );
    tools.cancel();
}

#[test]
fn building_first_materials_and_special_tools_tooltips_work() {
    let sess = Session::new_in_memory();
    let catalog = sess.assets();

    // 1. Default `All` with empty query shows normal building materials first — ZERO `tools/*`,
    // `dev/*`, `*/models/*`, `decal`, `common/fabric/*`, or `common/glass/*` in top rows!
    let all_mats = catalog.search_brush_materials("", MaterialCategory::All, 64);
    assert!(!all_mats.is_empty());
    assert!(
        all_mats.iter().all(|m| !is_source_tool_material(m)),
        "default All material view must hide Source tool textures: {all_mats:?}"
    );
    assert!(
        all_mats.iter().all(|m| {
            let low = m.to_ascii_lowercase();
            !low.starts_with("dev/") && !low.contains("/models/")
        }),
        "default All material view must hide dev/* and */models/* textures: {all_mats:?}"
    );
    for top_m in all_mats.iter().take(20) {
        let low = top_m.to_ascii_lowercase();
        assert!(
            !low.contains("decal") && !low.contains("/fabric/") && !low.contains("/glass/"),
            "top-20 All must showcase architectural building materials, found `{top_m}`"
        );
    }
    let nature_mats = catalog.search_brush_materials("", MaterialCategory::Nature, 32);
    assert!(
        nature_mats
            .iter()
            .all(|m| !m.to_ascii_lowercase().contains("paving")),
        "concrete pavingground* must not misclassify as Nature: {nature_mats:?}"
    );

    // 2. `Special / Tools` surfaces NODRAW, CLIP, PLAYER CLIP, SKYBOX, TRIGGER at top with DE/EN tooltips!
    let tool_mats = catalog.search_brush_materials("", MaterialCategory::DevTools, 32);
    let top8: Vec<String> = tool_mats
        .iter()
        .take(8)
        .map(|m| m.to_ascii_lowercase())
        .collect();
    for core_tool in [
        "tools/toolsnodraw",
        "tools/toolsclip",
        "tools/toolsplayerclip",
        "tools/toolsskybox",
        "tools/toolstrigger",
    ] {
        assert!(
            top8.iter().any(|m| m == core_tool),
            "Special / Tools top 8 must include {core_tool}, got: {top8:?}"
        );
        let tip_de = material_tooltip(core_tool, Lang::De);
        let tip_en = material_tooltip(core_tool, Lang::En);
        assert!(
            tip_de.len() > core_tool.len() + 20,
            "DE tooltip missing: {tip_de}"
        );
        assert!(
            tip_en.len() > core_tool.len() + 20,
            "EN tooltip missing: {tip_en}"
        );
        assert_ne!(tip_de, tip_en, "DE and EN tooltips must be distinct");
    }

    // 3. Explicit searches (`"skybox"`, `"player clip"` with space) find the exact tool texture first!
    let sky = catalog.search_brush_materials("skybox", MaterialCategory::All, 12);
    assert!(
        sky.first()
            .is_some_and(|m| m.eq_ignore_ascii_case("tools/toolsskybox")),
        "explicit query `skybox` must find tools/toolsskybox first: {sky:?}"
    );
    let pclip = catalog.search_brush_materials("player clip", MaterialCategory::All, 12);
    assert!(
        pclip
            .first()
            .is_some_and(|m| m.eq_ignore_ascii_case("tools/toolsplayerclip")),
        "spaced query `player clip` must find tools/toolsplayerclip first: {pclip:?}"
    );
}

#[test]
fn german_ui_has_zero_english_leftovers_and_locale_detection_works() {
    // 1. Cross-platform OS system language detection (`DE` / `EN`, GNU `LANGUAGE` chain) + `--lang`.
    for (env, expected) in [
        ((Some("de_DE.UTF-8"), None, None, None), Some(Lang::De)),
        ((None, None, None, Some("de_AT@euro")), Some(Lang::De)),
        (
            (None, None, Some("de_CH:de:en_US"), Some("en_US.UTF-8")),
            Some(Lang::De),
        ),
        (
            (None, None, Some("fr_FR:de_DE:en_US"), Some("en_US.UTF-8")),
            Some(Lang::De),
        ),
        (
            (None, Some("en_US.UTF-8"), Some("de_DE:de"), None),
            Some(Lang::De),
        ),
        (
            (None, None, Some("C:de_DE"), Some("de_DE.UTF-8")),
            Some(Lang::En),
        ),
        (
            (Some("C"), None, Some("de_DE"), Some("de_DE.UTF-8")),
            Some(Lang::En),
        ),
        ((None, None, None, Some("en_US.UTF-8")), Some(Lang::En)),
        ((None, None, None, Some("fr_FR.UTF-8")), Some(Lang::En)),
    ] {
        assert_eq!(
            Lang::detect_from_env(env.0, env.1, env.2, env.3),
            expected,
            "env={env:?}"
        );
    }
    for (id, expected) in [
        (0x0407, Lang::De),
        (0x0807, Lang::De),
        (0x0C07, Lang::De),
        (0x0409, Lang::En),
    ] {
        assert_eq!(Lang::from_windows_lang_id(id), expected);
    }

    assert!(matches!(parse_args(["edit"]), CliAction::Edit(o) if o.lang.is_none()));
    assert!(matches!(
        parse_args(["edit", "--lang", "de"]),
        CliAction::Edit(o) if o.lang == Some(Lang::De) && o.resolved_lang() == Lang::De
    ));
    assert!(matches!(
        parse_args(["edit", "--lang", "en"]),
        CliAction::Edit(o) if o.lang == Some(Lang::En) && o.resolved_lang() == Lang::En
    ));

    // 2. Full German studio frame audit: zero English leftover chrome/inspector/guardian labels!
    let mut sess = Session::new_in_memory();
    let res = sess
        .apply(&build_practice_room_commands())
        .expect("practice room");
    sess.set_selection(vec![res.created_ids[0].clone()]);

    // Capitalized German umlauts match case-insensitively in Quick Search (`Ctrl+K`)!
    let mut search_state = EditorUiState {
        lang: Lang::De,
        search_query: "Übungsraum".to_owned(),
        ..EditorUiState::default()
    };
    let hits_ueb = search_state.filter_quick_search(&sess, 8);
    assert!(
        hits_ueb.iter().any(|h| h.label.contains("Übungsraum")),
        "capitalized umlaut `Übungsraum` must match in Ctrl+K: {hits_ueb:?}"
    );
    search_state.search_query = "Öffnen".to_owned();
    assert!(!search_state.filter_quick_search(&sess, 8).is_empty());

    let backend = Arc::new(LocalSessionBackend::new(sess));
    backend.set_paused(true);
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::De);
    host.ui_state.activate_tool(ToolKind::Block);
    host.ui_state.show_guardian_popover = true;
    host.ui_state.inspector_open_transform = true;

    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                h.draw_ui(ui, None);
            },
            host,
        );
    harness.run_steps(2);

    let button_labels: Vec<String> = harness
        .query_all_by_role(egui::accesskit::Role::Button)
        .filter_map(|n| n.accesskit_node().label())
        .collect();
    for forbidden in [
        "Project",
        "Tools",
        "Dev/Tools",
        "Special / Tools",
        "Transform",
        "Apply to 1 selected",
        "Flip X",
        "Prefabs & Terrain",
        "Agent · Paused",
    ] {
        assert!(
            !button_labels.iter().any(|l| l == forbidden),
            "English leftover `{forbidden}` found in German UI buttons: {button_labels:?}"
        );
    }
    for required in [
        "Projekt",
        "Hilfsblöcke",
        "Spezial / Tools",
        "Vorlagen & Gelände",
        "Bauen",
        "Welt",
        "Position & Größe",
        "Auf 1 Auswahl anwenden",
        "Agent · Pausiert",
    ] {
        assert!(
            button_labels.iter().any(|l| l == required),
            "Expected German label `{required}` missing from UI buttons: {button_labels:?}"
        );
    }
}
