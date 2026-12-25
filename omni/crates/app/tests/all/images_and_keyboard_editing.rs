//! Overlays and decals from the Entity tool, plus the keyboard editing Hammer users expect.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    KeymapProfile, Lang, LogicalKey, PaneKind, PlacementKind, ShortcutAction, StudioHost,
    ToolController, ToolKind, lookup_logical_for_profile,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session, SurfaceImageKind};
use omni_view::{Camera, OverlayFrame, ViewKind};

fn room() -> (Session, String) {
    let mut session = Session::new_in_memory();
    let made = session
        .apply(&[Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-512.0, -512.0, -32.0),
                max: PositionSpec::absolute(512.0, 512.0, 0.0),
                material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
            },
        }])
        .expect("floor");
    (session, made.created_ids[0].clone())
}

fn host_with_selected_floor() -> (StudioHost, Arc<LocalSessionBackend>, String) {
    let (mut session, floor) = room();
    session.set_selection(vec![floor.clone()]);
    let backend = Arc::new(LocalSessionBackend::new(session));
    (
        StudioHost::new(Arc::clone(&backend), Lang::De),
        backend,
        floor,
    )
}

fn floor_min(backend: &LocalSessionBackend, id: &str) -> [f64; 3] {
    let guard = backend.session();
    let session = guard.lock().expect("session");
    let block = session
        .map()
        .blocks
        .iter()
        .find(|b| b.id == id)
        .expect("block");
    let bounds = block.bounds().expect("bounds");
    bounds.min.to_array()
}

#[test]
fn clicking_a_surface_places_and_edits_images() {
    let (mut session, floor) = room();
    let mut tools = ToolController::new(Arc::new(omni_mcp::GestureGate::new()));
    let (mut host, ..) = host_with_selected_floor();
    let ui = &mut host.ui_state;
    let mut camera = Camera::default_for(ViewKind::Perspective3D);
    camera.look_at(DVec3::new(0.0, -300.0, 300.0), DVec3::new(100.0, 50.0, 0.0));
    let click = |tools: &mut ToolController, session: &mut Session, ui: &mut _, at| {
        tools.mouse_click_with_input(session, ui, &camera, at, 1.0, false, false)
    };

    // Without a chosen image the click explains what to do instead of doing nothing.
    ui.tool = ToolKind::Entity;
    ui.placement_kind = PlacementKind::Images;
    let err = click(&mut tools, &mut session, ui, [0.5, 0.5]).expect_err("needs an image");
    assert!(err.contains("Bild auswählen"), "{err}");
    ui.surface_images.material = "decals/blood1".to_owned();
    let err = click(&mut tools, &mut session, ui, [0.5, 0.01]).expect_err("sky");
    assert!(err.contains("keine Fläche"), "{err}");

    ui.surface_images.size = [96.0, 48.0];
    ui.surface_images.rotation_deg = 90.0;
    let id = click(&mut tools, &mut session, ui, [0.5, 0.5])
        .expect("place")
        .expect("id");
    let overlay = session
        .map()
        .entities
        .iter()
        .find(|e| e.id == id)
        .expect("overlay")
        .clone();
    assert_eq!(overlay.classname, "info_overlay");
    let frame = OverlayFrame::from_entity(&overlay).expect("frame");
    assert!((frame.size()[0] - 96.0).abs() < 1e-6 && (frame.size()[1] - 48.0).abs() < 1e-6);
    assert!((frame.rotation_deg() - 90.0).abs() < 1e-6);
    assert!(frame.origin.z.abs() < 1e-6, "sticks to the floor");
    assert_eq!(session.selection(), vec![id.clone()]);

    ui.surface_images.kind = SurfaceImageKind::Decal;
    let decal = click(&mut tools, &mut session, ui, [0.7, 0.6])
        .expect("place decal")
        .expect("id");
    assert!(
        session
            .map()
            .entities
            .iter()
            .any(|e| e.id == decal && e.classname == "infodecal")
    );

    // The image can be clicked in the 3D view, and one Undo removes exactly one image.
    ui.tool = ToolKind::Select;
    session.set_selection(vec![floor]);
    click(&mut tools, &mut session, ui, [0.5, 0.5]).expect("select");
    assert_eq!(session.selection(), vec![id.clone()]);
    session.undo().expect("undo");
    assert!(session.map().entities.iter().all(|e| e.id != decal));
    assert!(session.map().entities.iter().any(|e| e.id == id));
}

#[test]
fn arrow_keys_move_by_the_grid_and_holding_is_one_undo_step() {
    let (mut host, backend, floor) = host_with_selected_floor();
    host.ui_state.grid_size = 32;
    host.ui_state.active_pane = PaneKind::TopXY;
    host.handle_shortcut(ShortcutAction::NudgeRight);
    assert_eq!(floor_min(&backend, &floor), [-480.0, -512.0, -32.0]);

    assert!(host.nudge(ShortcutAction::NudgeForward, false));
    for _ in 0..4 {
        assert!(host.nudge(ShortcutAction::NudgeForward, true));
    }
    assert_eq!(floor_min(&backend, &floor), [-480.0, -352.0, -32.0]);
    host.handle_shortcut(ShortcutAction::Undo);
    assert_eq!(floor_min(&backend, &floor), [-480.0, -512.0, -32.0]);
    host.handle_shortcut(ShortcutAction::Undo);
    assert_eq!(floor_min(&backend, &floor), [-512.0, -512.0, -32.0]);

    host.handle_shortcut(ShortcutAction::NudgeUp);
    assert_eq!(floor_min(&backend, &floor), [-512.0, -512.0, 0.0]);
    backend
        .session()
        .lock()
        .expect("session")
        .set_selection(Vec::new());
    assert!(
        !host.nudge(ShortcutAction::NudgeUp, false),
        "nothing selected"
    );
}

#[test]
fn hammer_keys_reach_the_expected_tools() {
    let (mut host, ..) = host_with_selected_floor();
    let press = |host: &mut StudioHost, key, ctrl, shift, alt| {
        let action = lookup_logical_for_profile(KeymapProfile::Hammer, key, ctrl, shift, alt)
            .expect("bound key");
        host.handle_shortcut(action);
    };
    press(&mut host, LogicalKey::Char('d'), false, true, false);
    assert_eq!(host.ui_state.tool, ToolKind::Entity);
    assert_eq!(host.ui_state.placement_kind, PlacementKind::Images);
    assert_eq!(host.ui_state.surface_images.kind, SurfaceImageKind::Decal);
    press(&mut host, LogicalKey::Char('o'), false, true, false);
    assert_eq!(host.ui_state.surface_images.kind, SurfaceImageKind::Overlay);
    press(&mut host, LogicalKey::Char('z'), false, true, false);
    assert_eq!(host.ui_state.tool, ToolKind::Zones);

    press(&mut host, LogicalKey::Char('z'), false, false, false);
    assert!(host.is_mouselook_active());
    host.handle_shortcut(ShortcutAction::Cancel);
    assert!(!host.is_mouselook_active());

    press(&mut host, LogicalKey::Char('p'), false, false, true);
    assert!(host.ui_state.show_guardian_popover);
}

#[test]
fn decals_tab_is_reachable_and_explains_itself() {
    let (host, _backend, _) = host_with_selected_floor();
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                let _ = h.draw_ui(ui, Some(egui::TextureId::Managed(0)));
            },
            host,
        );
    harness
        .state_mut()
        .handle_shortcut(ShortcutAction::ToolEntity);
    harness.run_steps(2);
    harness.get_by_label("Decals").click();
    harness.run_steps(3);
    assert_eq!(
        harness.state().ui_state.placement_kind,
        PlacementKind::Images
    );
    assert!(harness.query_by_label("Overlay").is_some());
    assert!(harness.query_by_label_contains("gut für Straßen").is_some());
    harness.get_by_label("Decal").click();
    harness.run_steps(2);
    assert!(harness.query_by_label_contains("Feste Größe").is_some());
}

/// `OMNI_WRITE_DOCK_QA=<dir>` writes pictures of the panel and the inspector card.
#[test]
fn optional_image_panel_snapshots() {
    let Ok(dir) = std::env::var("OMNI_WRITE_DOCK_QA").map(std::path::PathBuf::from) else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("QA dir");
    for (name, lang, query) in [
        ("images_de.png", Lang::De, "sign"),
        ("images_en.png", Lang::En, "road"),
    ] {
        let mut session = Session::new_empires_starter().expect("starter");
        let first = session
            .assets()
            .decal_materials()
            .into_iter()
            .find(|m| m.contains(query))
            .unwrap_or_else(|| "decals/blood1".to_owned());
        let made = session
            .apply(&[Command::PlaceOverlay(Box::new(
                omni_session::PlaceOverlayCmd {
                    kind: SurfaceImageKind::Overlay,
                    material: first.clone(),
                    position: PositionSpec::absolute(0.0, 0.0, 0.0),
                    normal: [0.0, 0.0, 1.0],
                    size: [256.0, 128.0],
                    rotation_deg: 0.0,
                },
            ))])
            .expect("overlay");
        session.set_selection(made.created_ids);
        let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
        host.handle_shortcut(ShortcutAction::ToolOverlay);
        host.ui_state.surface_images.query = query.to_owned();
        host.ui_state.surface_images.material = first;
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1280.0, 720.0))
            .wgpu()
            .build_ui_state(
                |ui, h: &mut StudioHost| {
                    let _ = h.draw_ui(ui, None);
                },
                host,
            );
        harness.run_steps(12);
        let img = harness.render().expect("wgpu render");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw())
            .expect("encode png");
        std::fs::write(dir.join(name), png).expect("write png");
    }
}
