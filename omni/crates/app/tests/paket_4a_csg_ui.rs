//! Acceptance tests for Paket 4.1a (`omni/BAUPLAN.md`) — Part 2:
//! - Safe-CSG (`Hollow`, `Opening Stamp`, `Convex Merge`), `SnapVertices`/`Weld`, `Align`,
//!   `Distribute`, `CenterOrigins`, `Structural-Grid-Guard`, magnetic `<= 8 HU` vertex snap.
//! - Real VBSP seal check (`#[cfg(not(windows))]`) on a hollowed + stamped + merged room.
//! - Kittest UI verification for `Tie to Entity` popover, Guardian Structural Grid selector, and
//!   AccessKit rest-chrome budget (`EXPECTED_REST_CONTROLS == 24 <= 25`).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    DockTab, EditMode, EditorUiState, Lang, StudioHost, ToolController, UiAction, UiFrameMetrics,
    render_studio_frame,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{AlignAxis, AlignMode, BlockSpec, Command, PositionSpec, Session};
use omni_view::{Camera, GizmoMode, ViewKind, project_world_to_norm, screen_space_gizmo_radius};

const EXPECTED_REST_CONTROLS: usize = 25;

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
    StudioHost::new(Arc::new(LocalSessionBackend::new(session)), Lang::En)
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn safe_csg_snap_align_distribute_center_origins_and_vbsp() {
    let mut session = Session::new_in_memory();
    let room_id = session
        .apply(&[make_box_cmd(
            "solid_room",
            [0.0, 0.0, 0.0],
            [256.0, 256.0, 192.0],
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    session.set_selection(vec![room_id]);
    let mut host = new_host(session);

    // 1. Hollow into 6 watertight walls.
    host.execute_ui_action(UiAction::HollowSelection(16.0));
    assert_eq!(
        host.backend().session().lock().unwrap().map().blocks.len(),
        6
    );

    // 2. Stamp Opening on South wall with a smaller cutter block (delete cutter = true).
    let south_wall = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        sess.map()
            .blocks
            .iter()
            .find(|b| {
                let bb = b.bounds().unwrap();
                bb.max.y <= 17.0 && bb.size().x > 100.0
            })
            .unwrap()
            .id
            .clone()
    };
    let cutter_id = {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        let cid = sess
            .apply(&[make_box_cmd(
                "door_cut",
                [96.0, -8.0, 16.0],
                [64.0, 32.0, 96.0],
            )])
            .unwrap()
            .created_ids[0]
            .clone();
        sess.set_selection(vec![south_wall, cid.clone()]);
        cid
    };
    host.execute_ui_action(UiAction::StampOpeningSelection {
        delete_cutter: true,
    });
    assert!(
        host.backend()
            .session()
            .lock()
            .unwrap()
            .map()
            .blocks
            .iter()
            .all(|b| b.id != cutter_id)
    );

    // 3. ConvexMerge + SnapVertices + Weld + Align + Distribute + CenterOrigins + Structural Grid.
    let (m1, m2, p3, off_grid) = {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        let s = sess
            .apply(&[
                make_box_cmd("merge_a", [512.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
                make_box_cmd("merge_b", [576.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
                make_box_cmd("dist_c", [832.0, 32.0, 0.0], [64.0, 64.0, 64.0]),
                make_box_cmd("off_grid", [1003.0, 5.0, 0.0], [64.0, 64.0, 64.0]),
            ])
            .unwrap();
        (
            s.created_ids[0].clone(),
            s.created_ids[1].clone(),
            s.created_ids[2].clone(),
            s.created_ids[3].clone(),
        )
    };
    host.backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![m1, m2]);
    host.execute_ui_action(UiAction::ConvexMergeSelection);
    let merged_id = host.backend().session().lock().unwrap().selection()[0].clone();

    host.backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![off_grid.clone()]);
    host.execute_ui_action(UiAction::SnapSelectionVertices(16.0));
    let snapped_min = host
        .backend()
        .session()
        .lock()
        .unwrap()
        .map()
        .blocks
        .iter()
        .find(|b| b.id == off_grid)
        .unwrap()
        .bounds()
        .unwrap()
        .min;
    assert!((snapped_min.x - 1008.0).abs() < 1e-3);

    host.execute_ui_action(UiAction::WeldSelectionVertices(4.0));
    host.backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![merged_id.clone(), p3, off_grid]);
    host.execute_ui_action(UiAction::AlignSelection(AlignAxis::Y, AlignMode::Min));
    host.execute_ui_action(UiAction::DistributeSelection(AlignAxis::X, true));

    host.backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![merged_id]);
    host.execute_ui_action(UiAction::TieToEntity("func_brush".to_owned()));
    host.execute_ui_action(UiAction::CenterSelectionOrigins);
    assert!(
        host.backend().session().lock().unwrap().map().entities[0]
            .properties
            .contains_key("origin")
    );

    host.execute_ui_action(UiAction::SetStructuralGrid(64));
    assert_eq!(
        host.backend()
            .session()
            .lock()
            .unwrap()
            .structural_grid_hu(),
        64
    );

    // 4. Real VBSP seal check on hollowed + stamped + merged geometry (`#[cfg(not(windows))]`).
    #[cfg(not(windows))]
    {
        let mut sealed = Session::new_empires_starter().expect("empires starter");
        let rid = sealed
            .apply(&[make_box_cmd(
                "seal_room",
                [0.0, 0.0, 128.0],
                [256.0, 256.0, 192.0],
            )])
            .unwrap()
            .created_ids[0]
            .clone();
        sealed
            .apply(&[Command::Hollow {
                target: rid,
                wall_thickness: 16.0,
            }])
            .unwrap();
        let sw = sealed
            .map()
            .blocks
            .iter()
            .find(|b| {
                let bb = b.bounds().unwrap();
                bb.max.y <= 17.0 && bb.size().x > 100.0 && bb.min.z >= 127.0
            })
            .unwrap()
            .id
            .clone();
        sealed
            .apply(&[Command::StampOpening {
                targets: vec![sw],
                cutter_id: None,
                cutter_box: Some([[96.0, -8.0, 144.0], [160.0, 24.0, 240.0]]),
                delete_cutter: false,
                cap_material: None,
            }])
            .unwrap();
        let parts = sealed
            .apply(&[
                make_box_cmd("m_l", [384.0, 0.0, 128.0], [64.0, 64.0, 64.0]),
                make_box_cmd("m_r", [448.0, 0.0, 128.0], [64.0, 64.0, 64.0]),
            ])
            .unwrap();
        sealed
            .apply(&[Command::ConvexMerge {
                targets: parts.created_ids,
                new_name: None,
            }])
            .unwrap();
        let vmf_path = std::env::temp_dir().join("omni_paket_4a_csg_seal.vmf");
        sealed.export_vmf(&vmf_path).expect("export vmf");
        let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("vbsp seal check");
        let _ = std::fs::remove_file(&vmf_path);
        assert!(vbsp.success && !vbsp.leaked, "CSG room leaked: {vbsp:?}");
    }
}

#[test]
fn magnetic_vertex_snap_welds_within_8_hu() {
    let mut session = Session::new_in_memory();
    let s = session
        .apply(&[
            make_box_cmd("blk_drag", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            make_box_cmd("blk_near", [122.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let drag_id = s.created_ids[0].clone();
    session.set_selection(vec![drag_id.clone()]);

    let backend = Arc::new(LocalSessionBackend::new(session));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui_state = EditorUiState {
        gizmo_mode: GizmoMode::Vertex,
        grid_size: 64,
        ..EditorUiState::default()
    };
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(64.0, 32.0, 32.0), 180.0);
    tools.set_pane_h_px(720.0);
    tools.set_gizmo_scale_hu(screen_space_gizmo_radius(
        &top,
        DVec3::new(32.0, 32.0, 32.0),
        720.0,
        88.0,
    ));

    // Drag top-right corner of blk_drag (64, 64, 64) to x=118 (4 HU from blk_near at 122) with Alt.
    let c0 = project_world_to_norm(&top, DVec3::new(64.0, 64.0, 64.0), 1.0).unwrap();
    let c1 = project_world_to_norm(&top, DVec3::new(118.0, 64.0, 64.0), 1.0).unwrap();
    let sess_arc = backend.session();
    let mut sess = sess_arc.lock().unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui_state, &top, c0, 1.0, false, false, true)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut sess, &mut ui_state, &top, c1, 1.0, false, false)
            .unwrap()
    );
    let blk = sess.map().blocks.iter().find(|b| b.id == drag_id).unwrap();
    let (verts, _) = blk.unique_vertices_and_edges().unwrap();
    assert!(
        verts
            .iter()
            .any(|v| v.distance(DVec3::new(122.0, 64.0, 64.0)) < 1e-3),
        "single vertex should magnetically snap onto adjacent block corner at x=122, got: {verts:?}"
    );
}

#[test]
fn tie_popover_guardian_structural_grid_and_rest_chrome_kittest() {
    let mut session = Session::new_empires_starter().expect("empires starter");
    let bid = session
        .apply(&[make_box_cmd(
            "kittest_box",
            [0.0, 0.0, 0.0],
            [128.0, 128.0, 64.0],
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    session.set_selection(vec![bid]);

    struct State {
        ui: EditorUiState,
        sess: Session,
        actions: Rc<RefCell<Vec<UiAction>>>,
        metrics: Rc<RefCell<UiFrameMetrics>>,
    }
    let st = State {
        ui: EditorUiState {
            show_guardian_popover: true,
            ..EditorUiState::default()
        },
        sess: session,
        actions: Default::default(),
        metrics: Default::default(),
    };
    let mref = Rc::clone(&st.metrics);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, s: &mut State| {
                let (acts, mets) = render_studio_frame(ui, &mut s.ui, &s.sess);
                *s.actions.borrow_mut() = acts;
                *s.metrics.borrow_mut() = mets;
            },
            st,
        );
    harness.run_steps(2);
    assert_eq!(mref.borrow().fixed_rest_controls, EXPECTED_REST_CONTROLS);
    harness.get_by_label("32 HU").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .actions
            .borrow()
            .contains(&UiAction::SetStructuralGrid(32))
    );

    // Open Tie to Entity popover and click curated Empires 1-click button.
    harness.state_mut().ui.show_guardian_popover = false;
    harness.state_mut().ui.show_tie_entity_popover = true;
    harness.run_steps(2);
    assert!(harness.query_by_label("emp_cap_point").is_some());
    assert!(harness.query_by_label("emp_comm_restrict").is_some());
    assert!(harness.query_by_label("func_detail").is_some());
    harness.get_by_label("emp_cap_point").click();
    harness.run_steps(1);
    assert!(
        harness
            .state()
            .actions
            .borrow()
            .contains(&UiAction::TieToEntity("emp_cap_point".to_owned()))
    );

    // Render Brush Ops popover to confirm zero missing font glyphs (no tofu/panic).
    harness.state_mut().ui.show_brush_ops_popover = true;
    harness.run_steps(2);
    assert!(harness.query_by_label("Hollow").is_some());
    assert!(harness.query_by_label("Stamp Opening").is_some());

    // Pure resting chrome audit with unselected map block (`EXPECTED_REST_CONTROLS == 24 <= 25`).
    harness.state_mut().sess.set_selection(Vec::<String>::new());
    harness.state_mut().ui.close_overlays();
    harness.run_steps(2);
    let btns: Vec<_> = harness
        .query_all_by_role(egui::accesskit::Role::Button)
        .collect();
    assert_eq!(mref.borrow().fixed_rest_controls, EXPECTED_REST_CONTROLS);
    // 8 pre-existing Build-tab catalog/palette buttons + 1 Paket 5.2 "Insert Landscape" card.
    assert_eq!(btns.len(), EXPECTED_REST_CONTROLS + 9);
}

#[test]
fn audit_stamp_entity_no_double_move_and_brush_entity_face_picker_inspector() {
    // 1. Important #1: StampOpening on a brush entity must select ONLY the entity ID (never
    //    mix child block IDs + entity ID), so a subsequent Move shifts by exact 1x delta.
    let mut session = Session::new_in_memory();
    let s = session
        .apply(&[
            make_box_cmd("ent_wall", [0.0, 0.0, 0.0], [256.0, 16.0, 128.0]),
            make_box_cmd("ent_cut", [96.0, -8.0, 16.0], [64.0, 32.0, 96.0]),
        ])
        .unwrap();
    let wall_id = s.created_ids[0].clone();
    let cut_id = s.created_ids[1].clone();
    let eid = session
        .apply(&[Command::TieToEntity {
            targets: vec![wall_id],
            classname: "func_detail".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    session.set_selection(vec![eid.clone(), cut_id]);

    let mut host = new_host(session);
    host.execute_ui_action(UiAction::StampOpeningSelection {
        delete_cutter: true,
    });
    let before_min_x = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        assert_eq!(sess.selection(), vec![eid.clone()]);
        let ent = sess.map().entities.iter().find(|e| e.id == eid).unwrap();
        assert!(ent.blocks.len() >= 2);
        ent.blocks
            .iter()
            .map(|b| b.bounds().unwrap().min.x)
            .fold(f64::INFINITY, f64::min)
    };
    let move_cmds: Vec<Command> = host
        .backend()
        .session()
        .lock()
        .unwrap()
        .selection()
        .into_iter()
        .map(|target| Command::Move {
            target,
            delta: Some([32.0, 0.0, 0.0]),
            to: None,
            texture_lock: false,
        })
        .collect();
    host.execute_ui_action(UiAction::ApplyCommands(move_cmds));
    let after_min_x = {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let ent = sess.map().entities.iter().find(|e| e.id == eid).unwrap();
        ent.blocks
            .iter()
            .map(|b| b.bounds().unwrap().min.x)
            .fold(f64::INFINITY, f64::min)
    };
    assert!(
        (after_min_x - (before_min_x + 32.0)).abs() < 1e-3,
        "expected exact 1x +32 HU move, got {before_min_x} -> {after_min_x}"
    );

    // 2. Important #2 & #3: Multi-block brush entity in Face Mode (`3`) — both Material Picker
    //    and Inspector target ONLY `child_b` (sibling `child_a` untouched, Essential == 4 <= 5).
    let mut sess2 = Session::new_in_memory();
    let bsum = sess2
        .apply(&[
            make_box_cmd("m_a", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
            make_box_cmd("m_b", [128.0, 0.0, 0.0], [64.0, 64.0, 64.0]),
        ])
        .unwrap();
    let (child_a, child_b) = (bsum.created_ids[0].clone(), bsum.created_ids[1].clone());
    let meid = sess2
        .apply(&[Command::TieToEntity {
            targets: vec![child_a.clone(), child_b.clone()],
            classname: "func_brush".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    sess2.set_selection(vec![meid.clone()]);

    struct FaceState {
        ui: EditorUiState,
        sess: Session,
        actions: Rc<RefCell<Vec<UiAction>>>,
        metrics: Rc<RefCell<UiFrameMetrics>>,
    }
    let fst = FaceState {
        ui: EditorUiState {
            dock_tab: DockTab::Build,
            show_shelf: true,
            edit_mode: EditMode::Face,
            selected_sub_block_id: Some(child_b.clone()),
            selected_face: Some(0),
            active_material: "BRICK/BRICKWALL001A".to_owned(),
            ..EditorUiState::default()
        },
        sess: sess2,
        actions: Default::default(),
        metrics: Default::default(),
    };
    let fmref = Rc::clone(&fst.metrics);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, s: &mut FaceState| {
                let (acts, mets) = render_studio_frame(ui, &mut s.ui, &s.sess);
                *s.actions.borrow_mut() = acts;
                *s.metrics.borrow_mut() = mets;
            },
            fst,
        );
    harness.run_steps(2);
    assert_eq!(fmref.borrow().inspector_essential_controls, 4);

    // Click Inspector `Fit to Face` -> emits FitTexture targeting `child_b`.
    harness.get_by_label("Fit to Face").click();
    harness.run_steps(1);
    let fit_acts = harness.state().actions.borrow().clone();
    assert!(fit_acts.iter().any(|a| matches!(
        a,
        UiAction::ApplyCommands(cmds)
            if matches!(cmds.first(), Some(Command::FitTexture { target, .. }) if target == &child_b)
    )));

    // Click Material Picker `Apply to 1 selected` -> updates ONLY `child_b` face 0.
    harness.get_by_label("Apply to 1 selected").click();
    harness.run_steps(1);
    let tex_cmds: Vec<Command> = harness
        .state()
        .actions
        .borrow()
        .iter()
        .filter_map(|a| match a {
            UiAction::ApplyCommands(c) => Some(c.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(tex_cmds.iter().any(|c| matches!(
        c,
        Command::Texture { target, material, .. }
            if target == &child_b && material == "BRICK/BRICKWALL001A"
    )));
    harness.state_mut().sess.apply(&tex_cmds).unwrap();
    let ent = harness
        .state()
        .sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == meid)
        .unwrap();
    let mat_a = &ent.blocks.iter().find(|b| b.id == child_a).unwrap().faces[0].material;
    let mat_b = &ent.blocks.iter().find(|b| b.id == child_b).unwrap().faces[0].material;
    assert_eq!(mat_a, "CONCRETE/CONCRETEFLOOR001A");
    assert_eq!(mat_b, "BRICK/BRICKWALL001A");

    // Switching to sibling `child_a` on the SAME face index (0) must refresh Inspector draft!
    harness.state_mut().ui.selected_sub_block_id = Some(child_a);
    harness.run_steps(2);
    assert_eq!(
        harness.state().ui.inspector_draft_material,
        "CONCRETE/CONCRETEFLOOR001A"
    );
}
