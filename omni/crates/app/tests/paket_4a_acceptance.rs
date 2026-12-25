//! Acceptance tests for Paket 4.1a (`omni/BAUPLAN.md`) — Part 1:
//! - `Tie to Entity` (`Ctrl+T`) <-> `Move to World` (`Ctrl+Shift+W`) lossless roundtrip + Undo/Redo.
//! - Block-Cage FaceResize, Face (`3`) Pull, Vertex (`1`), and Edge (`2`) editing on single-block
//!   and multi-block brush entities (plus `FitTextureSelection`).
//! - 3D vertical Z-drag in `Perspective3D` (both `SubAxisZ` mini-triad AND `Shift+Drag`).
//! - Ortho Column-Handle ("Spalten-Griff") drag in `TopXY` vs `Alt` single-vertex isolation.

use std::sync::Arc;

use glam::DVec3;
use omni_app::gui::{
    EditMode, EditorUiState, Lang, LogicalKey, ShortcutAction, StudioHost, ToolController,
    UiAction, lookup_logical, validate_shortcut_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session, canonical_map_hash};
use omni_view::{
    Camera, GizmoHandle, GizmoMode, ViewKind, project_world_to_norm, screen_space_gizmo_radius,
};

fn make_box_cmd(name: &str, origin: [f64; 3], size: [f64; 3]) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    }
}

fn new_host(session: Session) -> StudioHost {
    let backend = Arc::new(LocalSessionBackend::new(session));
    StudioHost::new(backend, Lang::En)
}

fn sync_scale(tools: &mut ToolController, cam: &Camera, anchor: DVec3) {
    let pane_h = 720.0;
    tools.set_pane_h_px(pane_h);
    tools.set_gizmo_scale_hu(screen_space_gizmo_radius(cam, anchor, pane_h, 88.0));
}

#[test]
fn tie_to_entity_and_move_to_world_roundtrip_and_undo() {
    validate_shortcut_table().expect("valid shortcut table");
    assert_eq!(
        lookup_logical(LogicalKey::Char('t'), true, false, false),
        Some(ShortcutAction::TieToEntity)
    );
    assert_eq!(
        lookup_logical(LogicalKey::Char('w'), true, true, false),
        Some(ShortcutAction::MoveToWorld)
    );
    assert_eq!(
        lookup_logical(LogicalKey::Char('m'), true, false, false),
        Some(ShortcutAction::ConvexMerge)
    );

    let mut session = Session::new_in_memory();
    let created = session
        .apply(&[make_box_cmd(
            "brush_a",
            [0.0, 0.0, 0.0],
            [128.0, 128.0, 64.0],
        )])
        .unwrap();
    let block_id = created.created_ids[0].clone();
    session.set_selection(vec![block_id.clone()]);
    let baseline_hash = canonical_map_hash(session.map());

    let mut host = new_host(session);
    for cls in [
        "func_detail",
        "func_door",
        "emp_cap_point",
        "emp_comm_restrict",
    ] {
        host.handle_shortcut(ShortcutAction::TieToEntity);
        assert!(host.ui_state.show_tie_entity_popover);
        host.execute_ui_action(UiAction::TieToEntity(cls.to_owned()));
        assert!(!host.ui_state.show_tie_entity_popover);

        let ent_id = {
            let sess_arc = host.backend().session();
            let sess = sess_arc.lock().unwrap();
            let sel = sess.selection();
            assert_eq!(sel.len(), 1);
            let ent = sess
                .map()
                .entities
                .iter()
                .find(|e| e.id == sel[0])
                .expect("tied brush entity selected");
            assert_eq!(ent.classname, cls);
            if cls == "emp_cap_point" {
                assert!(ent.properties.contains_key("origin"));
            }
            ent.id.clone()
        };

        host.handle_shortcut(ShortcutAction::MoveToWorld);
        {
            let sess_arc = host.backend().session();
            let sess = sess_arc.lock().unwrap();
            assert_eq!(canonical_map_hash(sess.map()), baseline_hash);
            assert!(sess.map().entities.iter().all(|e| e.id != ent_id));
            assert_eq!(sess.selection(), vec![block_id.clone()]);
        }

        host.execute_ui_action(UiAction::Undo);
        {
            let sess_arc = host.backend().session();
            let sess = sess_arc.lock().unwrap();
            assert_eq!(sess.map().entities.len(), 1);
            assert_eq!(sess.map().entities[0].classname, cls);
        }
        host.execute_ui_action(UiAction::Undo);
        {
            let sess_arc = host.backend().session();
            let sess = sess_arc.lock().unwrap();
            assert_eq!(canonical_map_hash(sess.map()), baseline_hash);
            assert_eq!(sess.map().blocks.len(), 1);
        }
        host.execute_ui_action(UiAction::Redo);
        host.execute_ui_action(UiAction::Undo);
        host.backend()
            .session()
            .lock()
            .unwrap()
            .set_selection(vec![block_id.clone()]);
    }
}

#[test]
fn brush_entity_single_and_multi_block_cage_face_vertex_edge_editing() {
    let mut session = Session::new_in_memory();
    let sum = session
        .apply(&[
            make_box_cmd("single_b", [0.0, 0.0, 0.0], [128.0, 128.0, 64.0]),
            make_box_cmd("multi_a", [256.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            make_box_cmd("multi_b", [384.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let (single_bid, multi_a, multi_b) = (
        sum.created_ids[0].clone(),
        sum.created_ids[1].clone(),
        sum.created_ids[2].clone(),
    );
    let single_eid = session
        .apply(&[Command::TieToEntity {
            targets: vec![single_bid],
            classname: "func_detail".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    let multi_eid = session
        .apply(&[Command::TieToEntity {
            targets: vec![multi_a, multi_b.clone()],
            classname: "func_brush".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap()
        .created_ids[0]
        .clone();

    let mut host = new_host(session);
    // 1. Multi-block brush entity: clicking child B in Face Mode picks exact child & face.
    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(
        DVec3::new(416.0, -220.0, 180.0),
        DVec3::new(416.0, 32.0, 32.0),
    );
    host.ui_state.edit_mode = EditMode::Face;
    let click_b = project_world_to_norm(&persp, DVec3::new(416.0, 32.0, 64.0), 1.0).unwrap();
    let pull_end = project_world_to_norm(&persp, DVec3::new(416.0, 32.0, 128.0), 1.0).unwrap();
    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        let picked = host
            .tools
            .mouse_click_with_input(
                &mut sess,
                &mut host.ui_state,
                &persp,
                click_b,
                1.0,
                false,
                false,
            )
            .unwrap();
        assert_eq!(picked.as_deref(), Some(multi_eid.as_str()));
        assert_eq!(
            host.ui_state.selected_sub_block_id.as_deref(),
            Some(multi_b.as_str())
        );
        assert!(host.ui_state.selected_face.is_some());

        // 2. Face (`3`) Pull on child B raises its top Z.
        sync_scale(&mut host.tools, &persp, DVec3::new(416.0, 32.0, 64.0));
        host.tools
            .mouse_drag_begin_viewport(
                &sess,
                &host.ui_state,
                &persp,
                click_b,
                1.0,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(
            host.tools
                .mouse_drag_end(
                    &mut sess,
                    &mut host.ui_state,
                    &persp,
                    pull_end,
                    1.0,
                    false,
                    false,
                )
                .unwrap()
        );
        let child_b = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == multi_eid)
            .unwrap()
            .blocks
            .iter()
            .find(|b| b.id == multi_b)
            .unwrap();
        assert!(child_b.bounds().unwrap().max.z > 64.0);
    }

    // 3. Universal FaceResize on single-block brush entity + FitTextureSelection.
    host.ui_state.edit_mode = EditMode::Object;
    host.ui_state.gizmo_mode = GizmoMode::Universal;
    host.ui_state.selected_sub_block_id = None;
    host.ui_state.selected_face = None;
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(64.0, 64.0, 32.0), 220.0);
    let east_puck = project_world_to_norm(&top, DVec3::new(128.0, 64.0, 32.0), 1.0).unwrap();
    let east_pull = project_world_to_norm(&top, DVec3::new(160.0, 64.0, 32.0), 1.0).unwrap();
    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        sess.set_selection(vec![single_eid.clone()]);
        sync_scale(&mut host.tools, &top, DVec3::new(64.0, 64.0, 32.0));
        host.tools
            .mouse_drag_begin_viewport(
                &sess,
                &host.ui_state,
                &top,
                east_puck,
                1.0,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(
            host.tools
                .mouse_drag_end(
                    &mut sess,
                    &mut host.ui_state,
                    &top,
                    east_pull,
                    1.0,
                    false,
                    false,
                )
                .unwrap()
        );
        let max_x = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == single_eid)
            .unwrap()
            .blocks[0]
            .bounds()
            .unwrap()
            .max
            .x;
        assert!((max_x - 160.0).abs() < 1e-3);
    }
    host.execute_ui_action(UiAction::FitTextureSelection);

    // 4. Edge Mode (`2`) on single-block brush entity turns it into a 5-face wedge.
    host.ui_state.gizmo_mode = GizmoMode::Edge;
    let front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(80.0, 64.0, 32.0), 220.0);
    let e0 = project_world_to_norm(&front, DVec3::new(160.0, 64.0, 64.0), 1.0).unwrap();
    let e1 = project_world_to_norm(&front, DVec3::new(160.0, 64.0, 0.0), 1.0).unwrap();
    let sess_arc = host.backend().session();
    let mut sess = sess_arc.lock().unwrap();
    sync_scale(&mut host.tools, &front, DVec3::new(80.0, 64.0, 32.0));
    host.tools
        .mouse_drag_begin_viewport(&sess, &host.ui_state, &front, e0, 1.0, false, false, false)
        .unwrap();
    assert!(
        host.tools
            .mouse_drag_end(&mut sess, &mut host.ui_state, &front, e1, 1.0, false, false)
            .unwrap()
    );
    let ent = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == single_eid)
        .unwrap();
    assert_eq!(ent.blocks[0].faces.len(), 5);
}

#[test]
fn perspective_3d_vertical_z_drag_both_paths_produces_ramp() {
    let mut session = Session::new_in_memory();
    let bid = session
        .apply(&[make_box_cmd(
            "ramp_src",
            [0.0, 0.0, 0.0],
            [128.0, 128.0, 64.0],
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    session.set_selection(vec![bid.clone()]);

    let backend = Arc::new(LocalSessionBackend::new(session));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        gizmo_mode: GizmoMode::Vertex,
        grid_size: 16,
        ..EditorUiState::default()
    };
    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(
        DVec3::new(260.0, -240.0, 160.0),
        DVec3::new(64.0, 64.0, 32.0),
    );
    let corner = DVec3::new(128.0, 0.0, 64.0);
    let p_corner = project_world_to_norm(&persp, corner, 1.0).unwrap();

    // Path A: Click vertex -> mini-triad appears -> drag SubAxisZ up by +48 HU.
    {
        let sess_arc = backend.session();
        let mut sess = sess_arc.lock().unwrap();
        sync_scale(&mut tools, &persp, corner);
        tools
            .mouse_click_with_input(
                &mut sess,
                &mut ui_state,
                &persp,
                p_corner,
                1.0,
                false,
                false,
            )
            .unwrap();
        assert!(ui_state.selected_sub_vertex.is_some());

        let r = tools.gizmo_scale_hu();
        let z_tip = project_world_to_norm(&persp, corner + DVec3::Z * (r * 0.45), 1.0).unwrap();
        let z_up =
            project_world_to_norm(&persp, corner + DVec3::Z * (r * 0.45 + 48.0), 1.0).unwrap();
        assert!(tools.update_hover(&sess, &ui_state, &persp, z_tip, 1.0));
        assert_eq!(tools.hovered_gizmo(), Some(GizmoHandle::SubAxisZ));
        tools
            .mouse_drag_begin_viewport(&sess, &ui_state, &persp, z_tip, 1.0, false, false, false)
            .unwrap();
        assert!(tools.mouse_drag_move(&ui_state, &persp, z_up, 1.0, false));
        assert!(tools.deform_axis_guide().is_some());
        assert!(
            tools
                .mouse_drag_end(&mut sess, &mut ui_state, &persp, z_up, 1.0, false, false)
                .unwrap()
        );
        assert!(ui_state.selected_sub_vertex.is_none());
        assert!(sess.map().blocks[0].bounds().unwrap().max.z > 64.0);
        sess.undo().unwrap();
    }

    // Path B: Shift+Drag directly on Edge handle in Perspective3D locks to pure Z axis.
    ui_state.gizmo_mode = GizmoMode::Edge;
    let edge_mid = DVec3::new(128.0, 64.0, 64.0);
    let e_start = project_world_to_norm(&persp, edge_mid, 1.0).unwrap();
    let e_end = project_world_to_norm(&persp, edge_mid - DVec3::Z * 64.0, 1.0).unwrap();
    let sess_arc = backend.session();
    let mut sess = sess_arc.lock().unwrap();
    sync_scale(&mut tools, &persp, edge_mid);
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &persp, e_start, 1.0, true, false, false)
        .unwrap();
    assert!(tools.mouse_drag_move(&ui_state, &persp, e_end, 1.0, false));
    assert_eq!(tools.deform_axis_guide().map(|(_, a, _)| a), Some(DVec3::Z));
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &persp, e_end, 1.0, true, false)
            .unwrap()
    );
    let blk = sess.map().blocks.iter().find(|b| b.id == bid).unwrap();
    assert_eq!(blk.faces.len(), 5, "Shift+Drag Z-lock edge builds ramp");
}

#[test]
fn ortho_column_handle_drag_vs_alt_single_vertex_in_topxy() {
    let mut session = Session::new_in_memory();
    let bid = session
        .apply(&[make_box_cmd(
            "col_box",
            [0.0, 0.0, 0.0],
            [128.0, 128.0, 64.0],
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    session.set_selection(vec![bid]);

    let backend = Arc::new(LocalSessionBackend::new(session));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        gizmo_mode: GizmoMode::Vertex,
        grid_size: 16,
        ..EditorUiState::default()
    };
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(64.0, 64.0, 32.0), 220.0);
    let c0 = project_world_to_norm(&top, DVec3::new(128.0, 128.0, 64.0), 1.0).unwrap();
    let c1 = project_world_to_norm(&top, DVec3::new(160.0, 128.0, 64.0), 1.0).unwrap();
    sync_scale(&mut tools, &top, DVec3::new(64.0, 64.0, 32.0));

    let sess_arc = backend.session();
    let mut sess = sess_arc.lock().unwrap();
    // Normal column drag: BOTH top (z=64) and bottom (z=0) corners move to x=160.
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &top, c0, 1.0, false, false, false)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &top, c1, 1.0, false, false)
            .unwrap()
    );
    let (verts, _) = sess.map().blocks[0].unique_vertices_and_edges().unwrap();
    assert!(
        verts
            .iter()
            .any(|v| v.distance(DVec3::new(160.0, 128.0, 64.0)) < 1e-3)
    );
    assert!(
        verts
            .iter()
            .any(|v| v.distance(DVec3::new(160.0, 128.0, 0.0)) < 1e-3)
    );
    sess.undo().unwrap();

    // Alt column drag: isolates ONLY the front-most (z=64) vertex; bottom stays at x=128.
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &top, c0, 1.0, false, false, true)
        .unwrap();
    assert!(tools.marquee_rect().is_none(), "Alt must NOT force marquee");
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &top, c1, 1.0, false, false)
            .unwrap()
    );
    let (verts, _) = sess.map().blocks[0].unique_vertices_and_edges().unwrap();
    assert!(
        verts
            .iter()
            .any(|v| v.distance(DVec3::new(160.0, 128.0, 64.0)) < 1e-3)
    );
    assert!(
        verts
            .iter()
            .any(|v| v.distance(DVec3::new(128.0, 128.0, 0.0)) < 1e-3)
    );
}
