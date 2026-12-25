//! Paket 3.1b Acceptance Suite: Hybrid Screen-Space Studio Gizmo, Smart Block-Cage (6 direct
//! face-resize handles, 3D Rotate Rings, Vertex `1` & Edge `2` convex deformation), verified
//! Empires auto-grounding (`Entity (E)` & `G` Snap-to-Ground), Smart-Surface Block Draw, and
//! `Ctrl` manual override.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    EditMode, EditorUiState, Lang, ShortcutAction, StudioHost, ToolController, ToolKind,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, PositionSpec, Session};
use omni_view::{
    Camera, GizmoHandle, GizmoMode, ViewKind, face_resize_handle_pos, project_world_to_norm,
    screen_space_gizmo_radius,
};

fn build_floor_and_block_session() -> (Session, String, String) {
    let mut sess = Session::new_in_memory();
    let res = sess
        .apply(&[
            Command::Block {
                name: Some("arena_floor".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-1024.0, -1024.0, -32.0),
                    max: PositionSpec::absolute(1024.0, 1024.0, 0.0),
                    material: Some("DEV/DEV_MEASUREGENERIC01B".to_owned()),
                },
            },
            Command::Block {
                name: Some("test_box".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(-64.0, -64.0, 0.0),
                    max: PositionSpec::absolute(64.0, 64.0, 64.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
        ])
        .unwrap();
    (sess, res.created_ids[0].clone(), res.created_ids[1].clone())
}

fn block_bounds(s: &Session, id: &str) -> omni_session::Aabb {
    s.map()
        .blocks
        .iter()
        .find(|b| b.id == id)
        .unwrap()
        .bounds()
        .unwrap()
}

fn entity_z(s: &Session, id: &str) -> f64 {
    s.map()
        .entities
        .iter()
        .find(|e| e.id == id)
        .unwrap()
        .origin()
        .unwrap()
        .z
}

#[test]
fn empires_smart_grounding_ctrl_override_and_snap_to_ground_work() {
    let (sess, _, box_id) = build_floor_and_block_session();
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Entity,
        grid_size: 16,
        ..EditorUiState::default()
    };

    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(
        DVec3::new(256.0, -300.0, 320.0),
        DVec3::new(256.0, 0.0, 0.0),
    );
    let n_floor = project_world_to_norm(&persp, DVec3::new(256.0, 0.0, 0.0), 1.0).unwrap();

    // Place every verified Empires entity class on the z=0 floor without Ctrl -> exact Empires height!
    let expected = [
        ("emp_imp_commander", 16.0),
        ("emp_nf_commander", 90.0),
        ("emp_building_imp_barracks", 0.0),
        ("emp_resource_point", 10.0),
        ("emp_info_player_imp", 8.0),
        ("light", 128.0),
    ];
    for (cls, want_z) in expected {
        ui_state.active_entity_class = cls.to_owned();
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let ent_id = tools
            .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, false)
            .unwrap()
            .expect("placed entity");
        let z = entity_z(&s, &ent_id);
        assert!(
            (z - want_z).abs() < 1e-3,
            "{cls}: expected z={want_z}, got z={z}"
        );
    }

    // Placing light on top of the 64 HU block lands cleanly at 64 + 128 = 192 HU!
    let n_box_top = project_world_to_norm(&persp, DVec3::new(0.0, 0.0, 64.0), 1.0).unwrap();
    ui_state.active_entity_class = "light".to_owned();
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let ent_id = tools
            .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_box_top, 1.0, false, false)
            .unwrap()
            .expect("light on block");
        let z = entity_z(&s, &ent_id);
        assert!((z - 192.0).abs() < 1e-3, "light on box top z={z}");
    }

    // Holding Ctrl bypasses auto-height & grid snap -> places emp_nf_commander raw on z=0!
    ui_state.active_entity_class = "emp_nf_commander".to_owned();
    let manual_nf_id = {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let ent_id = tools
            .mouse_click_with_input(&mut s, &mut ui_state, &persp, n_floor, 1.0, false, true)
            .unwrap()
            .expect("manual NF CV");
        let z = entity_z(&s, &ent_id);
        assert!(z.abs() < 1e-2, "Ctrl override should keep z~0, got {z}");
        ent_id
    };

    // Lift test_box to z=128..192 and manual NF CV to z=350, then press `G` (SnapToGround)!
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        s.apply(&[
            Command::Move {
                target: box_id.clone(),
                delta: Some([0.0, 0.0, 128.0]),
                to: None,
                texture_lock: false,
            },
            Command::Move {
                target: manual_nf_id.clone(),
                delta: Some([0.0, 0.0, 350.0]),
                to: None,
                texture_lock: false,
            },
        ])
        .unwrap();
        s.set_selection(vec![box_id.clone(), manual_nf_id.clone()]);
    }
    host.handle_shortcut(ShortcutAction::SnapToGround);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        let bb = block_bounds(&s, &box_id);
        assert!(bb.min.z.abs() < 1e-3, "snapped block min.z={}", bb.min.z);
        let nf_z = entity_z(&s, &manual_nf_id);
        assert!((nf_z - 90.0).abs() < 1e-3, "snapped NF CV z={nf_z}");
    }

    // Smart Surface-Start Block Draw: drawing on top of z=0..64 block creates flush block at z=64..128!
    ui_state.tool = ToolKind::Block;
    let n_b0 = project_world_to_norm(&persp, DVec3::new(-32.0, -32.0, 64.0), 1.0).unwrap();
    let n_b1 = project_world_to_norm(&persp, DVec3::new(32.0, 32.0, 64.0), 1.0).unwrap();
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        tools
            .mouse_drag_begin(&s, &ui_state, &persp, n_b0, 1.0, false, false)
            .unwrap();
        assert!(
            tools
                .mouse_drag_end(&mut s, &mut ui_state, &persp, n_b1, 1.0, false, false)
                .unwrap()
        );
        let new_id = s.selection()[0].clone();
        let new_bb = block_bounds(&s, &new_id);
        assert!((new_bb.min.z - 64.0).abs() < 1e-3);
        assert!((new_bb.max.z - 128.0).abs() < 1e-3);
    }
}

#[test]
fn hybrid_cage_face_resize_rotate_rings_and_edge_ramp_deform_work() {
    let (mut sess, _, box_id) = build_floor_and_block_session();
    sess.set_selection(vec![box_id.clone()]);
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Select,
        edit_mode: EditMode::Object,
        gizmo_mode: GizmoMode::Universal,
        grid_size: 16,
        ..EditorUiState::default()
    };

    // Verify screen-space gizmo scaling doubles when perspective camera distance doubles.
    let mut cam_near = Camera::default_for(ViewKind::Perspective3D);
    cam_near.look_at(DVec3::new(-250.0, 0.0, 100.0), DVec3::ZERO);
    let mut cam_far = Camera::default_for(ViewKind::Perspective3D);
    cam_far.look_at(DVec3::new(-500.0, 0.0, 200.0), DVec3::ZERO);
    let r_near = screen_space_gizmo_radius(&cam_near, DVec3::ZERO, 720.0, 92.0);
    let r_far = screen_space_gizmo_radius(&cam_far, DVec3::ZERO, 720.0, 92.0);
    assert!((r_far / r_near - 2.0).abs() < 0.05);

    // 1. Smart Block-Cage: grab +X face handle dot directly in Universal mode (zero mode switch!)
    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(DVec3::new(260.0, -240.0, 180.0), DVec3::new(0.0, 0.0, 32.0));
    tools.set_gizmo_scale_hu(72.0);
    let east_handle = face_resize_handle_pos(
        DVec3::new(0.0, 0.0, 32.0),
        DVec3::new(64.0, 0.0, 32.0),
        DVec3::X,
        72.0,
    );
    let n_east_dot = project_world_to_norm(&persp, east_handle, 1.0).unwrap();
    let n_east_pulled =
        project_world_to_norm(&persp, east_handle + DVec3::new(64.0, 0.0, 0.0), 1.0).unwrap();
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        assert!(tools.update_hover(&s, &ui_state, &persp, n_east_dot, 1.0));
        assert!(matches!(
            tools.hovered_gizmo(),
            Some(GizmoHandle::FaceResize(_))
        ));
        tools
            .mouse_drag_begin_viewport(&s, &ui_state, &persp, n_east_dot, 1.0, false, false, false)
            .unwrap();
        assert!(tools.mouse_drag_move(&ui_state, &persp, n_east_pulled, 1.0, false));
        assert!(tools.face_resize_preview().is_some());
        assert!(
            tools
                .mouse_drag_end(
                    &mut s,
                    &mut ui_state,
                    &persp,
                    n_east_pulled,
                    1.0,
                    false,
                    false
                )
                .unwrap()
        );
        let bb = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == box_id)
            .unwrap()
            .bounds()
            .unwrap();
        assert!(bb.max.x >= 112.0, "expected +X stretched, got {}", bb.max.x);
        s.undo().unwrap();

        // 1b. Through-box picking: grab occluded REAR `-X` face handle straight through the box!
        let rear_west = face_resize_handle_pos(
            DVec3::new(0.0, 0.0, 32.0),
            DVec3::new(-64.0, 0.0, 32.0),
            -DVec3::X,
            72.0,
        );
        let n_rear_dot = project_world_to_norm(&persp, rear_west, 1.0).unwrap();
        let n_rear_pulled =
            project_world_to_norm(&persp, rear_west + DVec3::new(-64.0, 0.0, 0.0), 1.0).unwrap();
        tools.clear_hover();
        assert!(tools.update_hover(&s, &ui_state, &persp, n_rear_dot, 1.0));
        assert!(matches!(
            tools.hovered_gizmo(),
            Some(GizmoHandle::FaceResize(_))
        ));
        tools
            .mouse_drag_begin_viewport(&s, &ui_state, &persp, n_rear_dot, 1.0, false, false, false)
            .unwrap();
        assert!(tools.mouse_drag_move_in_session(&s, &ui_state, &persp, n_rear_pulled, 1.0, false));
        assert!(
            tools
                .mouse_drag_end(
                    &mut s,
                    &mut ui_state,
                    &persp,
                    n_rear_pulled,
                    1.0,
                    false,
                    false
                )
                .unwrap()
        );
        let bb_rear = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == box_id)
            .unwrap()
            .bounds()
            .unwrap();
        assert!(
            bb_rear.min.x <= -112.0,
            "expected rear -X stretched through box, got {}",
            bb_rear.min.x
        );
        s.undo().unwrap();
    }

    // 2. Rotate Rings (GizmoMode::Rotate): drag RotateZ 90 degrees in TopXY!
    ui_state.gizmo_mode = GizmoMode::Rotate;
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 32.0), 220.0);
    let r_ring = 72.0;
    tools.set_gizmo_scale_hu(r_ring);
    let n_r0 = project_world_to_norm(&top, DVec3::new(r_ring, 0.0, 32.0), 1.0).unwrap();
    let n_r1 = project_world_to_norm(&top, DVec3::new(0.0, r_ring, 32.0), 1.0).unwrap();
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        tools.clear_hover();
        assert!(tools.update_hover(&s, &ui_state, &top, n_r0, 1.0));
        assert_eq!(tools.hovered_gizmo(), Some(GizmoHandle::RotateZ));
        tools
            .mouse_drag_begin_viewport(&s, &ui_state, &top, n_r0, 1.0, false, false, false)
            .unwrap();
        assert!(tools.mouse_drag_move(&ui_state, &top, n_r1, 1.0, false));
        assert!(tools.rotate_preview().is_some());
        assert!(
            tools
                .mouse_drag_end(&mut s, &mut ui_state, &top, n_r1, 1.0, false, false)
                .unwrap()
        );
        s.undo().unwrap();
    }

    // 3. Edge Mode (`2`): drag top +X edge straight down in FrontXZ -> valid 5-face wedge ramp!
    ui_state.gizmo_mode = GizmoMode::Edge;
    let front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(0.0, 0.0, 32.0), 200.0);
    let n_e0 = project_world_to_norm(&front, DVec3::new(64.0, 0.0, 64.0), 1.0).unwrap();
    let n_e1 = project_world_to_norm(&front, DVec3::new(64.0, 0.0, 0.0), 1.0).unwrap();
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        tools.clear_hover();
        assert!(tools.update_hover(&s, &ui_state, &front, n_e0, 1.0));
        assert!(matches!(tools.hovered_gizmo(), Some(GizmoHandle::Edge(_))));
        tools
            .mouse_drag_begin_viewport(&s, &ui_state, &front, n_e0, 1.0, false, false, false)
            .unwrap();
        assert!(tools.mouse_drag_move(&ui_state, &front, n_e1, 1.0, false));
        assert!(
            tools
                .mouse_drag_end(&mut s, &mut ui_state, &front, n_e1, 1.0, false, false)
                .unwrap()
        );
        let ramp = s.map().blocks.iter().find(|b| b.id == box_id).unwrap();
        assert_eq!(ramp.faces.len(), 5, "box should become a 5-face wedge ramp");
        s.undo().unwrap();
        assert_eq!(
            s.map()
                .blocks
                .iter()
                .find(|b| b.id == box_id)
                .unwrap()
                .faces
                .len(),
            6
        );
    }

    // 4. Contextual Floating Hybrid Mode Pill appears when selected and switches modes cleanly.
    let host = StudioHost::new(Arc::clone(&backend), Lang::En);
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
    harness.get_by_label("Rotate").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.gizmo_mode, GizmoMode::Rotate);
    harness.get_by_label("Edges 2").click();
    harness.run_steps(2);
    assert_eq!(harness.state().ui_state.gizmo_mode, GizmoMode::Edge);
}

#[test]
fn audit_regressions_skybox_ortho_interior_ground_wall_draw_entity_rotate_flip_and_far_deform() {
    // 1. Sealed Empires starter map: TopXY ortho Entity click pierces skybox ceiling & hits z=0 floor!
    let starter = Session::new_empires_starter().expect("starter");
    let starter_backend = Arc::new(LocalSessionBackend::new(starter));
    let mut tools = ToolController::new(starter_backend.gesture_gate());
    let mut ui_state = EditorUiState {
        tool: ToolKind::Entity,
        active_entity_class: "emp_nf_commander".to_owned(),
        grid_size: 16,
        ..EditorUiState::default()
    };
    let top_cam = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 0.0), 512.0);
    {
        let sess_arc = starter_backend.session();
        let mut s = sess_arc.lock().unwrap();
        let id = tools
            .mouse_click_with_input(
                &mut s,
                &mut ui_state,
                &top_cam,
                [0.5, 0.5],
                1.0,
                false,
                false,
            )
            .unwrap()
            .expect("placed through skybox");
        let z = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == id)
            .unwrap()
            .origin()
            .unwrap()
            .z;
        assert!(
            (z - 90.0).abs() < 1e-3,
            "expected z=90 through skybox, got {z}"
        );
    }

    // 2. Interior `G` Snap-to-Ground under a 160 HU roof must NOT teleport entity onto the roof!
    let (mut sess, _, _) = build_floor_and_block_session();
    let res = sess
        .apply(&[
            Command::Block {
                name: Some("roof_slab".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(128.0, -128.0, 160.0),
                    max: PositionSpec::absolute(384.0, 128.0, 176.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
            Command::Object {
                name: Some("indoor_spawn".to_owned()),
                classname: "emp_info_player_imp".to_owned(),
                origin: Some(PositionSpec::absolute(256.0, 0.0, 64.0)),
                properties: std::collections::BTreeMap::from([(
                    "angles".to_owned(),
                    "0 0 0".to_owned(),
                )]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let spawn_id = res.created_ids[1].clone();
    sess.set_selection(vec![spawn_id.clone()]);
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut host = StudioHost::new(Arc::clone(&backend), Lang::En);
    host.handle_shortcut(ShortcutAction::SnapToGround);
    {
        let sess_arc = backend.session();
        let s = sess_arc.lock().unwrap();
        let z = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == spawn_id)
            .unwrap()
            .origin()
            .unwrap()
            .z;
        assert!(
            (z - 8.0).abs() < 1e-3,
            "indoor spawn must land at z=8, got {z}"
        );
    }

    // 3. Entity Rotate around Y axis and Flip across X axis update angles (no silent no-op!).
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        s.apply(&[Command::Flip {
            target: spawn_id.clone(),
            axis: [1.0, 0.0, 0.0],
            pivot: None,
        }])
        .unwrap();
        let ang_flip = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == spawn_id)
            .unwrap()
            .properties
            .get("angles")
            .cloned()
            .unwrap_or_default();
        assert!(
            ang_flip.contains("180"),
            "Flip X should mirror yaw 0->180, got `{ang_flip}`"
        );

        s.apply(&[Command::Rotate {
            target: spawn_id.clone(),
            pivot: None,
            axis: Some([0.0, 1.0, 0.0]),
            angle_deg: 45.0,
        }])
        .unwrap();
        let ang_rot = s
            .map()
            .entities
            .iter()
            .find(|e| e.id == spawn_id)
            .unwrap()
            .properties
            .get("angles")
            .cloned()
            .unwrap_or_default();
        assert_ne!(ang_rot, ang_flip, "Rotate around Y must update angles");
    }

    // 4. Smart Block Draw on vertical +X wall face extrudes cleanly outward (+X), not 0-height!
    let mut persp_wall = Camera::default_for(ViewKind::Perspective3D);
    persp_wall.look_at(DVec3::new(260.0, 0.0, 32.0), DVec3::new(64.0, 0.0, 32.0));
    let n_w0 = project_world_to_norm(&persp_wall, DVec3::new(64.0, -32.0, 16.0), 1.0).unwrap();
    let n_w1 = project_world_to_norm(&persp_wall, DVec3::new(64.0, 32.0, 48.0), 1.0).unwrap();
    let mut wall_tools = ToolController::new(backend.gesture_gate());
    let mut wall_ui = EditorUiState {
        tool: ToolKind::Block,
        grid_size: 16,
        ..EditorUiState::default()
    };
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        wall_tools
            .mouse_drag_begin(&s, &wall_ui, &persp_wall, n_w0, 1.0, false, false)
            .unwrap();
        assert!(
            wall_tools
                .mouse_drag_end(&mut s, &mut wall_ui, &persp_wall, n_w1, 1.0, false, false)
                .unwrap()
        );
        let wall_blk_id = s.selection()[0].clone();
        let wbb = s
            .map()
            .blocks
            .iter()
            .find(|b| b.id == wall_blk_id)
            .unwrap()
            .bounds()
            .unwrap();
        assert!((wbb.min.x - 64.0).abs() < 1e-3 && (wbb.max.x - 128.0).abs() < 1e-3);
    }

    // 5. Large-coordinate convex deform at (14000, -12000) builds clean 5-face ramp!
    {
        let sess_arc = backend.session();
        let mut s = sess_arc.lock().unwrap();
        let far = s
            .apply(&[Command::Block {
                name: Some("far_box".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(14_000.0, -12_000.0, 0.0),
                    max: PositionSpec::absolute(14_128.0, -11_872.0, 64.0),
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            }])
            .unwrap()
            .created_ids[0]
            .clone();
        s.apply(&[Command::DeformBlock {
            target: far.clone(),
            moves: vec![
                ([14_128.0, -12_000.0, 64.0], [14_128.0, -12_000.0, 0.0]),
                ([14_128.0, -11_872.0, 64.0], [14_128.0, -11_872.0, 0.0]),
            ],
        }])
        .unwrap();
        assert_eq!(
            s.map()
                .blocks
                .iter()
                .find(|b| b.id == far)
                .unwrap()
                .faces
                .len(),
            5
        );
    }
}
