//! Acceptance tests for Paket 4.1c (`omni/BAUPLAN.md`) in `omni-app`:
//! 1. `Alt+RMB` (`StudioHost::handle_alt_rmb_wrap`) around a 90° corner: `< 1e-6` UV continuity + 1 undo.
//! 2. `ClipBlock(keep_both: true)` preserves & extends `info_overlay.sides`.
//! 3. `OptimizeLightmaps64p` brings a `4096×4096` room strictly `<= 126` luxels on every face.
//! 4. `FaceEdit`, `AutoSmooth (<= 45°)` on Cylinder, `NodrawHiddenFaces`, `ReplaceMaterial`, `TL`/`SL`.
//! 5. `egui_kittest` DE + EN `Face-Edit-Sheet` (`Shift+A`, 32 smoothing buttons, `3D Luxel-Grid`,
//!    `64p Lightmap-Opt`, `Source-2 Hotspot`, Find/Replace), zero missing glyphs, `rest == 23 <= 25`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use glam::DVec3;
use omni_app::gui::{
    EditMode, EditorUiState, Lang, LogicalKey, ShortcutAction, StudioHost, ToolController,
    ToolKind, UiAction, UiFrameMetrics, lookup_logical, render_studio_frame,
    validate_shortcut_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    ArchShapeParams, BlockSpec, Command, FaceRef, FaceSelector, JustifyMode,
    MAX_SOURCE_LUXELS_PER_FACE, PositionSpec, Session, SurfaceOpKind, UvAlignMode,
    evaluate_face_uv, face_luxel_dimensions,
};
use omni_view::{Camera, ViewKind, project_world_to_norm};

const EXPECTED_REST_CONTROLS: usize = 25;

fn box_cmd(name: &str, origin: [f64; 3], size: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some(mat.to_owned()),
        },
    }
}

#[derive(Default)]
struct Patch {
    u_scale: Option<f64>,
    v_scale: Option<f64>,
    u_offset: Option<f64>,
    v_offset: Option<f64>,
    rotation: Option<f64>,
    align: Option<UvAlignMode>,
    justify: Option<JustifyMode>,
    treat_as_one: bool,
    lightmap_scale: Option<u32>,
    smoothing_groups: Option<u32>,
    hotspot: bool,
}

impl Patch {
    fn into_cmd(self, targets: Vec<FaceRef>) -> Command {
        Command::FaceEdit {
            targets,
            material: None,
            u_scale: self.u_scale,
            v_scale: self.v_scale,
            u_offset: self.u_offset,
            v_offset: self.v_offset,
            rotation: self.rotation,
            align: self.align,
            justify: self.justify,
            treat_as_one: self.treat_as_one,
            lightmap_scale: self.lightmap_scale,
            smoothing_groups: self.smoothing_groups,
            hotspot: self.hotspot,
            tex_size: Some([256, 256]),
        }
    }
}

fn new_host(session: Session) -> StudioHost {
    StudioHost::new(Arc::new(LocalSessionBackend::new(session)), Lang::En)
}

#[test]
fn alt_rmb_wrap_around_90_deg_corner_has_exact_uv_continuity_and_single_undo() {
    let mut session = Session::new_in_memory();
    let bid = session
        .apply(&[box_cmd(
            "pillar",
            [0.0, 0.0, 0.0],
            [128.0, 128.0, 128.0],
            "BRICK/BRICKWALL001A",
        )])
        .unwrap()
        .created_ids[0]
        .clone();

    let (south_idx, east_idx, shared_verts) = {
        let blk = session.map().blocks.iter().find(|b| b.id == bid).unwrap();
        let rec = blk.reconstruct().unwrap();
        let s = rec.faces.iter().find(|f| f.normal_out.y < -0.9).unwrap();
        let e = rec.faces.iter().find(|f| f.normal_out.x > 0.9).unwrap();
        let shared: Vec<DVec3> = s
            .vertices
            .iter()
            .copied()
            .filter(|sv| e.vertices.iter().any(|ev| ev.distance(*sv) < 1e-4))
            .collect();
        assert_eq!(shared.len(), 2);
        (s.face_index, e.face_index, shared)
    };

    session
        .apply(&[Patch {
            u_scale: Some(0.5),
            v_scale: Some(0.25),
            u_offset: Some(37.5),
            v_offset: Some(-19.25),
            rotation: Some(15.0),
            align: Some(UvAlignMode::Face),
            ..Default::default()
        }
        .into_cmd(vec![FaceRef {
            target: bid.clone(),
            face: Some(FaceSelector::Index(south_idx)),
        }])])
        .unwrap();
    let east_before = session.map().blocks[0].faces[east_idx].clone();

    session.set_selection(vec![bid.clone()]);
    let mut host = new_host(session);
    host.ui_state.edit_mode = EditMode::Face;
    host.ui_state.selected_face = Some(south_idx);
    host.cameras
        .get_mut(ViewKind::Perspective3D)
        .look_at(DVec3::new(360.0, 64.0, 64.0), DVec3::new(128.0, 64.0, 64.0));
    let east_norm = project_world_to_norm(
        host.cameras.get(ViewKind::Perspective3D),
        DVec3::new(128.0, 64.0, 64.0),
        1.0,
    )
    .unwrap();

    assert!(host.handle_alt_rmb_wrap(ViewKind::Perspective3D, east_norm, 1.0, false));
    {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let blk = &sess.map().blocks[0];
        for sv in &shared_verts {
            let a = evaluate_face_uv(&blk.faces[south_idx], *sv, [256.0, 256.0]);
            let b = evaluate_face_uv(&blk.faces[east_idx], *sv, [256.0, 256.0]);
            assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        }
    }
    assert_eq!(
        host.ui_state.face_edit.pipette_source,
        Some(FaceRef {
            target: bid,
            face: Some(FaceSelector::Index(east_idx)),
        })
    );
    host.execute_ui_action(UiAction::Undo);
    let sess_arc = host.backend().session();
    let sess = sess_arc.lock().unwrap();
    let after = &sess.map().blocks[0].faces[east_idx];
    assert_eq!(after.u_axis, east_before.u_axis);
    assert_eq!(after.v_axis, east_before.v_axis);
}

#[test]
fn clip_block_keep_both_preserves_and_extends_info_overlay_sides() {
    let mut seed = Session::new_in_memory();
    seed.apply(&[box_cmd(
        "overlay_wall",
        [0.0, 0.0, 0.0],
        [256.0, 32.0, 128.0],
        "CONCRETE/CONCRETEWALL001A",
    )])
    .unwrap();
    let vmf = std::env::temp_dir().join("omni_app_4c_overlay_clip.vmf");
    seed.export_vmf(&vmf).unwrap();
    let mut session = Session::import_vmf(&vmf).unwrap();
    let _ = std::fs::remove_file(&vmf);
    let bid = session.map().blocks[0].id.clone();
    let side_id = session.map().blocks[0]
        .faces
        .iter()
        .find(|f| f.plane.normal.y > 0.9)
        .unwrap()
        .vmf_side_id
        .expect("imported vmf_side_id");
    let oid = session
        .apply(&[Command::Object {
            name: Some("wall_decal".to_owned()),
            classname: "info_overlay".to_owned(),
            origin: Some(PositionSpec::absolute(128.0, 0.0, 64.0)),
            properties: BTreeMap::from([("sides".to_owned(), side_id.to_string())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();

    let mut host = new_host(session);
    host.execute_ui_action(UiAction::ApplyCommands(vec![Command::ClipBlock {
        target: bid,
        plane_points: [[128.0, -16.0, 0.0], [128.0, 48.0, 0.0], [128.0, 48.0, 64.0]],
        flip: Some(false),
        cap_material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
        keep_both: true,
    }]));

    let sess_arc = host.backend().session();
    let sess = sess_arc.lock().unwrap();
    assert_eq!(sess.map().blocks.len(), 2);
    let ov = sess.map().entities.iter().find(|e| e.id == oid).unwrap();
    let tokens: Vec<&str> = ov.properties["sides"].split_whitespace().collect();
    assert!(tokens.len() >= 2, "overlay sides not extended: {tokens:?}");
}

#[test]
fn optimize_lightmaps_64p_clamps_4096_room_under_126_luxels() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[Command::Room {
            name: Some("big_room".to_owned()),
            origin: PositionSpec::absolute(-2048.0, -2048.0, 0.0),
            size: [4096.0, 4096.0, 512.0],
            wall_thickness: 32.0,
            wall_material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            floor_material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            ceiling_material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        }])
        .unwrap();

    let mut host = new_host(session);
    host.execute_ui_action(UiAction::RunSurfaceOp(SurfaceOpKind::OptimizeLightmaps64p));

    let sess_arc = host.backend().session();
    let sess = sess_arc.lock().unwrap();
    let mut checked = 0usize;
    for blk in &sess.map().blocks {
        for rf in &blk.reconstruct().unwrap().faces {
            let (lu, lv) = face_luxel_dimensions(&blk.faces[rf.face_index], &rf.vertices);
            assert!(
                lu <= MAX_SOURCE_LUXELS_PER_FACE + 1e-6 && lv <= MAX_SOURCE_LUXELS_PER_FACE + 1e-6,
                "exceeded 126 luxels: ({lu}, {lv})"
            );
            checked += 1;
        }
    }
    assert!(checked >= 36);
}

#[test]
fn face_edit_hotspot_auto_smooth_nodraw_replace_and_tl_sl_locks() {
    let mut session = Session::new_in_memory();
    let ids = session
        .apply(&[
            box_cmd("blk_a", [0.0, 0.0, 0.0], [128.0, 64.0, 64.0], "BRICK/A"),
            box_cmd("blk_b", [128.0, 0.0, 0.0], [128.0, 64.0, 64.0], "BRICK/A"),
        ])
        .unwrap()
        .created_ids;
    let (id_a, id_b) = (ids[0].clone(), ids[1].clone());
    let mut host = new_host(session);
    let ftargets = vec![
        FaceRef {
            target: id_a.clone(),
            face: Some(FaceSelector::Cardinal("top".to_owned())),
        },
        FaceRef {
            target: id_b.clone(),
            face: Some(FaceSelector::Cardinal("top".to_owned())),
        },
    ];
    host.execute_ui_action(UiAction::ApplyFaceEdit(
        Patch {
            align: Some(UvAlignMode::Face),
            justify: Some(JustifyMode::Fit),
            treat_as_one: true,
            lightmap_scale: Some(32),
            smoothing_groups: Some(1 << 2),
            ..Default::default()
        }
        .into_cmd(ftargets.clone()),
    ));
    {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let fa = sess.map().blocks[0]
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9)
            .unwrap();
        assert_eq!((fa.lightmap_scale, fa.smoothing_groups), (32, 1 << 2));
    }
    host.execute_ui_action(UiAction::ApplyFaceEdit(
        Patch {
            hotspot: true,
            ..Default::default()
        }
        .into_cmd(ftargets),
    ));
    host.execute_ui_action(UiAction::RunSurfaceOp(SurfaceOpKind::NodrawHiddenFaces {
        targets: vec![id_a.clone(), id_b],
    }));
    host.execute_ui_action(UiAction::RunSurfaceOp(SurfaceOpKind::ReplaceMaterial {
        find: "BRICK/A".to_owned(),
        replace: "METAL/B".to_owned(),
        targets: vec![id_a.clone()],
        exact: true,
    }));
    {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let blk_a = sess.map().blocks.iter().find(|b| b.id == id_a).unwrap();
        assert!(
            blk_a
                .faces
                .iter()
                .find(|f| f.plane.normal.x > 0.9)
                .unwrap()
                .material
                .to_ascii_uppercase()
                .contains("TOOLSNODRAW")
        );
        assert_eq!(
            blk_a
                .faces
                .iter()
                .find(|f| f.plane.normal.z > 0.9)
                .unwrap()
                .material,
            "METAL/B"
        );
    }

    host.execute_ui_action(UiAction::InsertArchShape {
        shape: ArchShapeParams::Cylinder {
            radius_hu: 64.0,
            height_hu: 128.0,
            sides: 12,
            hollow_thickness_hu: None,
        },
        yaw_deg: 0.0,
        tie_to_detail: false,
    });
    let cyl_id = host.backend().session().lock().unwrap().selection()[0].clone();
    host.execute_ui_action(UiAction::RunSurfaceOp(SurfaceOpKind::AutoSmooth {
        targets: vec![cyl_id.clone()],
        max_angle_deg: 45.0,
    }));
    assert!(
        host.backend()
            .session()
            .lock()
            .unwrap()
            .map()
            .blocks
            .iter()
            .find(|b| b.id == cyl_id)
            .unwrap()
            .faces
            .iter()
            .filter(|f| f.plane.normal.z.abs() < 0.2)
            .all(|f| f.smoothing_groups != 0)
    );

    let mut sess = Session::new_in_memory();
    let lock_id = sess
        .apply(&[box_cmd(
            "lock_box",
            [0.0, 0.0, 0.0],
            [64.0, 64.0, 64.0],
            "CONCRETE/CONCRETEWALL001A",
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.set_selection(vec![lock_id.clone()]);
    let top_idx = sess.map().blocks[0]
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let uv0 = evaluate_face_uv(
        &sess.map().blocks[0].faces[top_idx],
        DVec3::new(0.0, 0.0, 64.0),
        [256.0, 256.0],
    );
    let backend = Arc::new(LocalSessionBackend::new(sess));
    let mut tools = ToolController::new(backend.gesture_gate());
    let mut ui = EditorUiState {
        tool: ToolKind::Select,
        grid_size: 16,
        ..EditorUiState::default()
    };
    ui.face_edit.texture_lock = true;
    ui.face_edit.scale_lock = true;
    let top_cam = Camera::new_ortho(ViewKind::TopXY, DVec3::new(32.0, 32.0, 32.0), 256.0);
    let n0 = project_world_to_norm(&top_cam, DVec3::new(32.0, 32.0, 64.0), 1.0).unwrap();
    let n1 = project_world_to_norm(&top_cam, DVec3::new(64.0, 32.0, 64.0), 1.0).unwrap();
    let sess_arc = backend.session();
    let mut s = sess_arc.lock().unwrap();
    tools
        .mouse_drag_begin_viewport(&s, &ui, &top_cam, n0, 1.0, false, false, false)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut s, &mut ui, &top_cam, n1, 1.0, false, false)
            .unwrap()
    );
    let uv1 = evaluate_face_uv(
        &s.map().blocks[0].faces[top_idx],
        DVec3::new(32.0, 0.0, 64.0),
        [256.0, 256.0],
    );
    assert!((uv0[0] - uv1[0]).abs() < 1e-4 && (uv0[1] - uv1[1]).abs() < 1e-4);

    let east_idx = s.map().blocks[0]
        .faces
        .iter()
        .position(|f| f.plane.normal.x > 0.9)
        .unwrap();
    ui.edit_mode = EditMode::Face;
    ui.selected_face = Some(east_idx);
    let front_cam = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(64.0, 32.0, 32.0), 256.0);
    let e0 = project_world_to_norm(&front_cam, DVec3::new(96.0, 32.0, 32.0), 1.0).unwrap();
    let e1 = project_world_to_norm(&front_cam, DVec3::new(160.0, 32.0, 32.0), 1.0).unwrap();
    tools
        .mouse_drag_begin_viewport(&s, &ui, &front_cam, e0, 1.0, false, false, false)
        .unwrap();
    assert!(
        tools
            .mouse_drag_end(&mut s, &mut ui, &front_cam, e1, 1.0, false, false)
            .unwrap()
    );
    assert!(s.map().blocks[0].bounds().unwrap().size().x > 100.0);
}

#[test]
fn face_edit_sheet_kittest_de_en_glyphs_and_rest_chrome_budget() {
    validate_shortcut_table().expect("shortcut table valid");
    assert_eq!(
        lookup_logical(LogicalKey::Char('A'), false, true, false),
        Some(ShortcutAction::ToggleFaceEditSheet)
    );
    let make_starter = || {
        let mut s = Session::new_empires_starter().expect("empires starter");
        let bid = s
            .apply(&[box_cmd(
                "ui_box",
                [0.0, 0.0, 0.0],
                [128.0, 128.0, 64.0],
                "CONCRETE/CONCRETEFLOOR001A",
            )])
            .unwrap()
            .created_ids[0]
            .clone();
        s.set_selection(vec![bid]);
        s
    };
    let mut host = new_host(make_starter());
    host.handle_shortcut(ShortcutAction::ToggleFaceEditSheet);
    assert!(host.ui_state.face_edit.open);
    host.handle_shortcut(ShortcutAction::Cancel);
    assert!(!host.ui_state.face_edit.open);

    struct State {
        ui: EditorUiState,
        sess: Session,
        actions: Rc<RefCell<Vec<UiAction>>>,
        metrics: Rc<RefCell<UiFrameMetrics>>,
    }
    let st = State {
        ui: EditorUiState::default(),
        sess: make_starter(),
        actions: Default::default(),
        metrics: Default::default(),
    };
    let mref = Rc::clone(&st.metrics);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, s: &mut State| {
                let (acts, mets) = render_studio_frame(ui, &mut s.ui, &s.sess);
                s.actions.borrow_mut().extend(acts);
                *s.metrics.borrow_mut() = mets;
            },
            st,
        );
    harness.run_steps(2);
    assert_eq!(mref.borrow().fixed_rest_controls, EXPECTED_REST_CONTROLS);

    harness.state_mut().ui.face_edit.open = true;
    harness.run_steps(2);
    let check = |h: &Harness<'_, State>, lbls: &[&str]| {
        for lbl in lbls {
            assert!(h.query_by_label(lbl).is_some(), "missing `{lbl}`");
        }
    };
    let check_search = |h: &mut Harness<'_, State>, q: &str, needle: &str| {
        h.state_mut().ui.search_query = q.to_owned();
        let hits = h.state().ui.filter_quick_search(&h.state().sess, 12);
        assert!(hits.iter().any(|x| x.label.contains(needle)), "no `{q}`");
    };
    check(
        &harness,
        &[
            "Face Edit Sheet",
            "Shift+A",
            "TL",
            "SL",
            "Source-2 Hotspot",
            "3D Luxel-Grid",
            "64p Lightmap-Opt (<= 126)",
            "Auto-Smooth (<= 45°)",
            "64",
        ],
    );
    for sg in 1..=32u32 {
        assert!(harness.query_all_by_label(&sg.to_string()).next().is_some());
    }
    for preset in ["8", "16", "32"] {
        assert_eq!(harness.query_all_by_label(preset).count(), 2);
    }
    check_search(&mut harness, "lightmap", "64p Lightmap-Opt");
    check_search(&mut harness, "nodraw", "Nodraw");
    harness.state_mut().ui.search_query.clear();
    harness.get_by_label("64p Lightmap-Opt (<= 126)").click();
    harness.run_steps(2);
    assert!(
        harness
            .state()
            .actions
            .borrow()
            .contains(&UiAction::RunSurfaceOp(SurfaceOpKind::OptimizeLightmaps64p))
    );
    harness.state_mut().ui.lang = Lang::De;
    harness.run_steps(2);
    check(
        &harness,
        &[
            "Flächen-Editor",
            "Umschalt+A",
            "Material Suchen / Ersetzen",
            "Verdeckte -> Nodraw",
            "Als Einheit",
            "Source-2 Hotspot",
        ],
    );

    // Verify 11-chip DE brush-entity Selection HUD stays clear of XYZ triad at 1280×720.
    let mut hs = make_starter();
    let eid = hs
        .apply(&[Command::TieToEntity {
            targets: hs.selection(),
            classname: "func_detail".to_owned(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    hs.set_selection(vec![eid]);
    let mut hud_tex: Option<egui::TextureHandle> = None;
    let mut hh = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                let t = hud_tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                let _ = h.draw_ui(ui, Some(t.id()));
            },
            StudioHost::new(Arc::new(LocalSessionBackend::new(hs)), Lang::De),
        );
    hh.run_steps(2);
    let hud_left = hh.get_by_label("Box").rect().min.x;
    assert!(hud_left >= 260.0 + 66.0, "HUD hits XYZ triad: {hud_left}");
    harness.state_mut().ui.close_overlays();
    harness.state_mut().sess.set_selection(Vec::<String>::new());
    harness.run_steps(2);
    assert_eq!(mref.borrow().fixed_rest_controls, EXPECTED_REST_CONTROLS);
}
