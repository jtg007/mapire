//! Paket 3.1 Acceptance Suite: Live mouse editing in `StudioHost` (Single & Quad viewports),
//! 3D Move/Face-Pull gizmo axis & plane constraints, `Shift+Click` & Marquee multi-select,
//! `Ctrl+A` Select All, `Ctrl+C`/`Ctrl+V` clipboard, and `Enter` Clip confirmation.

use std::sync::Arc;

use egui_kittest::Harness;
use glam::DVec3;
use omni_app::gui::{
    EditMode, EditorUiState, Lang, LogicalKey, PaneKind, ShortcutAction, StudioHost,
    ToolController, ToolKind, lookup_logical,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session};
use omni_view::{
    Camera, GizmoHandle, SceneMeshBuilder, ViewKind, move_gizmo_radius, project_world_to_norm,
};

fn build_two_block_session() -> (Session, String, String) {
    let mut sess = Session::new_in_memory();
    let res = sess
        .apply(&[
            Command::Block {
                name: Some("box_a".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(-128.0, -32.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
            Command::Block {
                name: Some("box_b".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(64.0, -32.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
                },
            },
        ])
        .expect("create two blocks");
    (sess, res.created_ids[0].clone(), res.created_ids[1].clone())
}

#[test]
fn gizmo_axis_plane_drag_and_face_pull_in_3d_perspective() {
    let (mut sess, id_a, _) = build_two_block_session();
    let backend = LocalSessionBackend::new(Session::new_in_memory());
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Select,
        grid_size: 16,
        ..EditorUiState::default()
    };

    let at_a = |s: &Session| s.map().blocks.iter().position(|b| b.id == id_a).unwrap();
    sess.set_selection(vec![id_a.clone()]);
    let bounds0 = sess.map().blocks[at_a(&sess)].bounds().unwrap();
    let origin = bounds0.center();
    let r = move_gizmo_radius(&bounds0);

    // 1. Perspective3D camera looking obliquely at box_a
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(origin + DVec3::new(-220.0, -240.0, 180.0), origin);
    let aspect = 16.0 / 9.0;

    // Hover +X arrow tip -> highlights AxisX
    let x_start_pt = origin + DVec3::X * (r * 0.65);
    let x_end_pt = x_start_pt + DVec3::X * 64.0;
    let n0 = project_world_to_norm(&cam, x_start_pt, aspect).unwrap();
    let n1 = project_world_to_norm(&cam, x_end_pt, aspect).unwrap();
    assert!(tools.update_hover(&sess, &ui_state, &cam, n0, aspect));
    assert_eq!(tools.hovered_gizmo(), Some(GizmoHandle::AxisX));
    // Re-hovering same spot reports false (zero idle redraws!)
    assert!(!tools.update_hover(&sess, &ui_state, &cam, n0, aspect));

    // Drag along X axis: ONLY X moves by +64 HU; Y and Z stay exact!
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &cam, n0, aspect, false, false, false)
        .unwrap();
    assert!(tools.mouse_drag_move(&ui_state, &cam, n1, aspect, false));
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &cam, n1, aspect, false, false)
            .unwrap()
    );
    let bounds1 = sess.map().blocks[at_a(&sess)].bounds().unwrap();
    assert!((bounds1.min.x - (bounds0.min.x + 64.0)).abs() < 1e-4);
    assert!((bounds1.min.y - bounds0.min.y).abs() < 1e-4);
    assert!((bounds1.min.z - bounds0.min.z).abs() < 1e-4);

    // 2. Shift+Drag along +Z axis clones cleanly and leaves original intact!
    let origin1 = bounds1.center();
    let z_start_pt = origin1 + DVec3::Z * (r * 0.65);
    let z_end_pt = z_start_pt + DVec3::Z * 96.0;
    let zn0 = project_world_to_norm(&cam, z_start_pt, aspect).unwrap();
    let zn1 = project_world_to_norm(&cam, z_end_pt, aspect).unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &cam, zn0, aspect, true, false, false)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &cam, zn1, aspect, true, false)
            .unwrap()
    );
    assert_eq!(sess.map().blocks.len(), 3);
    let cloned_id = sess.selection()[0].clone();
    assert_ne!(cloned_id, id_a);
    let cloned_bb = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.id == cloned_id)
        .unwrap()
        .bounds()
        .unwrap();
    assert!((cloned_bb.min.z - (bounds1.min.z + 96.0)).abs() < 1e-4);
    assert!((cloned_bb.min.x - bounds1.min.x).abs() < 1e-4);

    // Undo reverts clone in 1 step
    sess.undo().unwrap();
    assert_eq!(sess.map().blocks.len(), 2);

    // 3. Face-Mode (3) Pull Arrow along +Z works directly from Perspective3D!
    sess.set_selection(vec![id_a.clone()]);
    ui_state.edit_mode = EditMode::Face;
    let top_idx = sess.map().blocks[at_a(&sess)]
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .expect("+Z top face");
    ui_state.selected_face = Some(top_idx);
    let top_center = DVec3::new(origin1.x, origin1.y, bounds1.max.z);
    let fp0 = project_world_to_norm(&cam, top_center + DVec3::Z * 24.0, aspect).unwrap();
    let fp1 = project_world_to_norm(&cam, top_center + DVec3::Z * 56.0, aspect).unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &cam, fp0, aspect, false, false, false)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &cam, fp1, aspect, false, false)
            .unwrap()
    );
    let extruded_bb = sess.map().blocks[at_a(&sess)].bounds().unwrap();
    assert!((extruded_bb.max.z - (bounds1.max.z + 32.0)).abs() < 1e-4);
}

#[test]
fn multi_select_marquee_select_all_and_clipboard_work_end_to_end() {
    let (sess, id_a, id_b) = build_two_block_session();
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
    host.ui_state.grid_size = 16;

    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 0.0), 256.0);
    let aspect = 1.0;

    // 1. Shift+Click multi-select toggles both blocks
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let pa = project_world_to_norm(&top, DVec3::new(-96.0, 0.0, 32.0), aspect).unwrap();
        let pb = project_world_to_norm(&top, DVec3::new(96.0, 0.0, 32.0), aspect).unwrap();
        host.tools
            .mouse_click_with_mods(&mut s, &mut host.ui_state, &top, pa, aspect, false)
            .unwrap();
        assert_eq!(s.selection(), vec![id_a.clone()]);

        host.tools
            .mouse_click_with_mods(&mut s, &mut host.ui_state, &top, pb, aspect, true)
            .unwrap();
        assert_eq!(s.selection().len(), 2);

        // Shift+Click box_a again deselects it
        host.tools
            .mouse_click_with_mods(&mut s, &mut host.ui_state, &top, pa, aspect, true)
            .unwrap();
        assert_eq!(s.selection(), vec![id_b.clone()]);

        // Clear and Marquee Box-Select both blocks
        s.set_selection(Vec::<String>::new());
        host.tools
            .mouse_drag_begin_viewport(
                &s,
                &host.ui_state,
                &top,
                [0.05, 0.2],
                aspect,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(host.tools.marquee_rect().is_some());
        host.tools
            .mouse_drag_move(&host.ui_state, &top, [0.95, 0.8], aspect, false);
        assert!(
            host.tools
                .mouse_drag_end(
                    &mut s,
                    &mut host.ui_state,
                    &top,
                    [0.95, 0.8],
                    aspect,
                    false,
                    false
                )
                .unwrap()
        );
        assert!(host.tools.marquee_rect().is_none());
        assert_eq!(s.selection().len(), 2);
    }

    // 2. Ctrl+C / Ctrl+V copies & pastes both selected blocks atomically via StudioHost shortcuts
    host.handle_shortcut(ShortcutAction::Copy);
    assert_eq!(host.clipboard.item_count(), 2);
    host.handle_shortcut(ShortcutAction::Paste);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.map().blocks.len(), 4);
        assert_eq!(s.selection().len(), 2);
    }

    // 3. Ctrl+A selects all 4 visible blocks; Ctrl+Z reverts the paste in 1 step
    host.handle_shortcut(ShortcutAction::SelectAll);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.selection().len(), 4);
    }
    host.handle_shortcut(ShortcutAction::Undo);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.map().blocks.len(), 2);
    }
}

fn sim_click_at(harness: &mut Harness<'_, StudioHost>, pos: egui::Pos2) {
    harness.hover_at(pos);
    harness.run_steps(1);
    harness.drag_at(pos);
    harness.run_steps(1);
    harness.drop_at(pos);
    harness.run_steps(2);
}

fn sim_drag(harness: &mut Harness<'_, StudioHost>, from: egui::Pos2, to: egui::Pos2) {
    harness.hover_at(from);
    harness.run_steps(1);
    harness.drag_at(from);
    harness.run_steps(1);
    harness.hover_at(to);
    harness.run_steps(1);
    harness.drop_at(to);
    harness.run_steps(2);
}

#[test]
fn live_egui_viewport_click_block_draw_entity_and_clip_confirm_work() {
    let (sess, id_a, _) = build_two_block_session();
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
    host.ui_state.active_pane = PaneKind::TopXY;
    host.ui_state.quad_view = false;
    host.ui_state.grid_size = 16;
    *host.cameras.get_mut(ViewKind::TopXY) =
        Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 0.0), 256.0);

    let fake_tex = egui::TextureId::Managed(0);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            move |ui, h: &mut StudioHost| {
                let _ = h.draw_ui(ui, Some(fake_tex));
            },
            host,
        );
    harness.run_steps(2);

    // Viewport rect sits between left dock (260px) and right edge (no inspector yet), below top bar (44px)
    // and above status bar (24px): x in [260..1280], y in [44..696].
    let vp_left = 260.0_f32;
    let vp_top = 44.0_f32;
    let vp_w = 1280.0 - 260.0;
    let vp_h = 720.0 - 44.0 - 24.0;
    let aspect = f64::from(vp_w / vp_h);
    let top_cam = *harness.state().cameras.get(ViewKind::TopXY);

    let world_to_screen = |w: DVec3| {
        let n = project_world_to_norm(&top_cam, w, aspect).unwrap();
        egui::pos2(
            vp_left + (n[0] as f32) * vp_w,
            vp_top + (n[1] as f32) * vp_h,
        )
    };

    // 1. Live LMB click on box_a inside the rendered egui viewport selects box_a!
    let v_before = harness.state().render_versions();
    sim_click_at(&mut harness, world_to_screen(DVec3::new(-96.0, 0.0, 32.0)));
    assert!(harness.state().render_versions() != v_before);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.selection(), vec![id_a.clone()]);
    }

    // 2. Switch to Entity (E) and click directly on the viewport -> places an entity via omni-commands!
    harness.state_mut().ui_state.tool = ToolKind::Entity;
    harness.state_mut().ui_state.active_entity_class = "light".to_owned();
    harness.run_steps(1);
    // Note: Inspector (316px wide) is open on the right while box_a is selected!
    let vp_w_insp = 1280.0 - 260.0 - 316.0;
    let aspect_insp = f64::from(vp_w_insp / vp_h);
    let n_ent = project_world_to_norm(&top_cam, DVec3::new(0.0, 128.0, 0.0), aspect_insp).unwrap();
    let ent_pos = egui::pos2(
        vp_left + (n_ent[0] as f32) * vp_w_insp,
        vp_top + (n_ent[1] as f32) * vp_h,
    );
    sim_click_at(&mut harness, ent_pos);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.map().entities.len(), 1);
        assert_eq!(s.map().entities[0].classname, "light");
    }

    // 3. Switch to Block (B) and drag directly on the viewport -> creates a 3rd block via omni-commands!
    harness.state_mut().ui_state.tool = ToolKind::Block;
    harness.run_steps(1);
    let n_b0 =
        project_world_to_norm(&top_cam, DVec3::new(-64.0, -160.0, 0.0), aspect_insp).unwrap();
    let n_b1 = project_world_to_norm(&top_cam, DVec3::new(64.0, -96.0, 0.0), aspect_insp).unwrap();
    sim_drag(
        &mut harness,
        egui::pos2(
            vp_left + (n_b0[0] as f32) * vp_w_insp,
            vp_top + (n_b0[1] as f32) * vp_h,
        ),
        egui::pos2(
            vp_left + (n_b1[0] as f32) * vp_w_insp,
            vp_top + (n_b1[1] as f32) * vp_h,
        ),
    );
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.map().blocks.len(), 3);
    }

    // 4. Switch to Clip (X), select box_a, click 2 points on viewport, press Enter (ConfirmClip)!
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        s.set_selection(vec![id_a.clone()]);
    }
    harness.state_mut().ui_state.tool = ToolKind::Clip;
    harness.run_steps(1);
    let n_c0 = project_world_to_norm(&top_cam, DVec3::new(-96.0, -64.0, 0.0), aspect_insp).unwrap();
    let n_c1 = project_world_to_norm(&top_cam, DVec3::new(-96.0, 64.0, 0.0), aspect_insp).unwrap();
    sim_click_at(
        &mut harness,
        egui::pos2(
            vp_left + (n_c0[0] as f32) * vp_w_insp,
            vp_top + (n_c0[1] as f32) * vp_h,
        ),
    );
    sim_click_at(
        &mut harness,
        egui::pos2(
            vp_left + (n_c1[0] as f32) * vp_w_insp,
            vp_top + (n_c1[1] as f32) * vp_h,
        ),
    );
    assert_eq!(harness.state().tools.clip_point_count(), 2);

    harness.state_mut().handle_shortcut(ShortcutAction::Confirm);
    harness.run_steps(1);
    assert_eq!(harness.state().tools.clip_point_count(), 0);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        let clipped_bb = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == id_a)
            .unwrap()
            .bounds()
            .unwrap();
        // Original x was [-128..-64]; clipped along x=-96 halves width to 32 HU!
        assert!((clipped_bb.size().x - 32.0).abs() < 1e-3);
    }
}

#[test]
fn live_egui_quad_view_activates_clicked_pane_and_face_mode_picks_face() {
    let (sess, id_a, _) = build_two_block_session();
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
    host.ui_state.quad_view = true;
    host.ui_state.active_pane = PaneKind::Perspective3D;
    host.ui_state.grid_size = 16;
    *host.cameras.get_mut(ViewKind::TopXY) =
        Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 0.0), 256.0);

    let fake_tex = egui::TextureId::Managed(0);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            move |ui, h: &mut StudioHost| {
                let _ = h.draw_ui(ui, Some(fake_tex));
            },
            host,
        );
    harness.run_steps(2);

    // Top-right quad tile is TopXY (left dock 260px; right half starts around x=770, top half y=44..370).
    let top_xy_click = egui::pos2(980.0, 200.0);
    harness.state_mut().ui_state.tool = ToolKind::Entity;
    harness.state_mut().ui_state.active_entity_class = "light".to_owned();
    harness.run_steps(1);
    sim_click_at(&mut harness, top_xy_click);
    assert_eq!(harness.state().ui_state.active_pane, PaneKind::TopXY);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        assert_eq!(s.map().entities.len(), 1);
    }

    // Face Mode (3) with an already-selected block and no selected face must NOT be eaten by Move Gizmo!
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        s.set_selection(vec![id_a.clone()]);
    }
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Select,
        edit_mode: EditMode::Face,
        selected_face: None,
        ..EditorUiState::default()
    };
    let mut pick_cam = Camera::default_for(ViewKind::Perspective3D);
    pick_cam.look_at(DVec3::new(-96.0, 0.0, 220.0), DVec3::new(-96.0, 0.0, 64.0));
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        assert!(
            !tools
                .overlay_state(&s, &ui_state, &pick_cam)
                .show_move_gizmo
        );
        let picked = tools
            .mouse_click(&mut s, &mut ui_state, &pick_cam, [0.5, 0.5], 1.0)
            .expect("face click");
        assert_eq!(picked.as_deref(), Some(id_a.as_str()));
        assert!(ui_state.selected_face.is_some());
    }
}

#[test]
fn face_mode_renders_glow_and_pull_gizmo_clip_respects_clip_view_and_chrome_invalidates() {
    let (mut sess, id_a, _) = build_two_block_session();
    let light = sess
        .apply(&[Command::Object {
            name: Some("clip_light".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::absolute(-96.0, 0.0, 96.0)),
            properties: std::collections::BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.set_selection(vec![id_a.clone()]);

    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);

    // 1. Face Mode (3) promotes the selected face into SelectionState::selected_faces so
    //    SceneMeshBuilder renders BOTH translucent blue face glow and 3D Face-Pull arrow!
    host.ui_state.edit_mode = EditMode::Face;
    host.ui_state.selected_face = Some(0);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        let sel = host.live_selection_state(&s);
        assert!(sel.selected_blocks.is_empty());
        assert!(sel.selected_faces.contains(&(id_a.clone(), 0)));
        let cam = *host.cameras.get(ViewKind::Perspective3D);
        let ov = host.tools.overlay_state(&s, &host.ui_state, &cam);
        let mesh =
            SceneMeshBuilder::build(s.map(), &sel, &ov, &std::collections::BTreeMap::new(), true);
        assert!(!mesh.overlay_solid_vertices.is_empty());
        assert!(!mesh.gizmo_solid_vertices.is_empty());
    }

    // 2. 2-point Clip placed in TopXY still cuts cleanly along Z even after switching active_pane
    //    to Perspective3D AND with a point entity mixed into the selection!
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        s.set_selection(vec![id_a.clone(), light]);
        host.ui_state.edit_mode = EditMode::Object;
        host.ui_state.selected_face = None;
        host.ui_state.tool = ToolKind::Clip;
        host.ui_state.grid_size = 16;
        let top_cam = Camera::new_ortho(ViewKind::TopXY, DVec3::new(-96.0, 0.0, 0.0), 256.0);
        let n0 = project_world_to_norm(&top_cam, DVec3::new(-96.0, -64.0, 0.0), 1.0).unwrap();
        let n1 = project_world_to_norm(&top_cam, DVec3::new(-96.0, 64.0, 0.0), 1.0).unwrap();
        host.tools
            .mouse_click(&mut s, &mut host.ui_state, &top_cam, n0, 1.0)
            .unwrap();
        host.tools
            .mouse_click(&mut s, &mut host.ui_state, &top_cam, n1, 1.0)
            .unwrap();
    }
    host.ui_state.active_pane = PaneKind::Perspective3D;
    host.handle_shortcut(ShortcutAction::Confirm);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        let bb = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == id_a)
            .unwrap()
            .bounds()
            .unwrap();
        assert!((bb.size().x - 32.0).abs() < 1e-3);
    }

    // 3. `?` Cheat-Sheet shortcut works with Shift held (US `Shift+/` & DE `Shift+ß`).
    assert_eq!(
        lookup_logical(LogicalKey::Char('?'), false, true, false),
        Some(ShortcutAction::ToggleCheatSheet)
    );

    // 4. Clicking Left Dock `Face 3` / `4 Views` invalidates scene/camera versions immediately.
    let fake_tex = egui::TextureId::Managed(0);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            move |ui, h: &mut StudioHost| {
                let _ = h.draw_ui(ui, Some(fake_tex));
            },
            host,
        );
    harness.run_steps(2);
    let (sv0, cv0) = harness.state().render_versions();
    // Click the "3D View" button on the floating viewport pill -> toggles to Quad ("4 Views")
    // and immediately bumps both camera_version and scene_version!
    use egui_kittest::kittest::Queryable;
    harness.get_by_label("3D View").click();
    harness.run_steps(2);
    let (sv1, cv1) = harness.state().render_versions();
    assert!(harness.state().ui_state.quad_view);
    assert!(cv1 > cv0 && sv1 > sv0);

    // Click "Snap: 16" -> changes grid_size and immediately bumps scene_version!
    harness.get_by_label("Snap: 16").click();
    harness.run_steps(2);
    let (sv2, _) = harness.state().render_versions();
    assert_ne!(harness.state().ui_state.grid_size, 16);
    assert!(sv2 > sv1);
}
