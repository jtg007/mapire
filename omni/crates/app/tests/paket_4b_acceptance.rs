//! Acceptance tests for Paket 4.1b (`omni/BAUPLAN.md`):
//! - Angled concave polygon drawn by mouse clicks (`Block` -> `Polygon` + `Confirm` / close-click)
//!   -> minimal convex decomposition (`>= 2` valid solids, 0 micro-slivers, 1 Undo step) + bowtie reject.
//! - `Stairs` via `UiAction::InsertArchShape` (`auto_player_clip: true`) -> treads + PlayerClip ramp.
//! - `Measure (C)` (`ShortcutAction::ToolMeasure`) with `HeavyTank` (192 Blocked, 224 Tight, 288 Pass),
//!   `Infantry` 72 HU vertical check, Empires building footprint gauge, drag + 2-click + `Esc`.
//! - `MountainTunnelBlastGate` via `UiAction::InsertBuildRecipe` -> VIS collar, locked split
//!   `func_door`, 0 broken I/O targets, and real VBSP seal check (`#[cfg(not(windows))]`).
//! - `egui_kittest` DE + EN rendering of `Measure (C)` dock, `arch_shapes_popover` (both tabs),
//!   `Block -> Polygon` chip, and AccessKit `fixed_rest_controls == 24 <= 25`.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    BlockShapePreset, EditorUiState, Lang, LogicalKey, ShortcutAction, StudioHost, ToolKind,
    UiAction, UiFrameMetrics, lookup_logical, render_studio_frame, validate_shortcut_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    ArchShapeParams, BlockSpec, BuildRecipeKind, Command, GaugeClearanceStatus,
    MIN_CSG_SOLID_THICKNESS_HU, PositionSpec, ScaleGaugeKind, Session, block_min_thickness_hu,
};
use omni_view::{Camera, ViewKind, compute_measure_readout, project_world_to_norm};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn new_host(session: Session, lang: Lang) -> StudioHost {
    StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang)
}

fn top_camera_centered(target: DVec3) -> Camera {
    Camera::new_ortho(ViewKind::TopXY, target, 512.0)
}

fn project(cam: &Camera, world: DVec3, aspect: f64) -> [f64; 2] {
    project_world_to_norm(cam, world, aspect).expect("point projects into TopXY view")
}

#[test]
fn polygon_mouse_draw_concave_decomp_undo_and_bowtie_reject() {
    let mut host = new_host(Session::new_in_memory(), Lang::En);
    host.ui_state.activate_tool(ToolKind::Block);
    host.ui_state.select_block_preset(BlockShapePreset::Polygon);
    host.ui_state.grid_size = 16;
    host.ui_state.block_height_hu = 96;

    let cam = top_camera_centered(DVec3::new(160.0, 128.0, 0.0));
    let aspect = 1.0;

    // Angled concave L-shape (6 corners, diagonal cut at inner corner).
    let pts = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(256.0, 0.0, 0.0),
        DVec3::new(256.0, 96.0, 0.0),
        DVec3::new(128.0, 128.0, 0.0),
        DVec3::new(96.0, 256.0, 0.0),
        DVec3::new(0.0, 256.0, 0.0),
    ];

    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        for &pt in &pts {
            let n = project(&cam, pt, aspect);
            host.tools
                .mouse_click_with_input(
                    &mut sess,
                    &mut host.ui_state,
                    &cam,
                    n,
                    aspect,
                    false,
                    false,
                )
                .expect("add polygon vertex");
        }
        // Test Backspace vertex pop + re-add.
        assert_eq!(
            host.tools.polygon_preview(&host.ui_state).unwrap().0.len(),
            6
        );
        assert!(host.tools.pop_polygon_vertex());
        assert_eq!(
            host.tools.polygon_preview(&host.ui_state).unwrap().0.len(),
            5
        );
        let last_n = project(&cam, pts[5], aspect);
        host.tools
            .mouse_click_with_input(
                &mut sess,
                &mut host.ui_state,
                &cam,
                last_n,
                aspect,
                false,
                false,
            )
            .expect("re-add vertex");
        assert!(host.tools.polygon_preview(&host.ui_state).is_some());

        // Confirm via Enter -> 1 single undoable command with >= 2 valid convex blocks.
        let committed = host
            .tools
            .confirm_active_tool(&mut sess, &host.ui_state, &cam, false)
            .expect("commit concave polygon");
        assert!(committed);
        assert!(host.tools.polygon_preview(&host.ui_state).is_none());
        let blocks = &sess.map().blocks;
        assert!(
            blocks.len() >= 2,
            "concave polygon must decompose into >= 2 convex blocks, got {}",
            blocks.len()
        );
        for blk in blocks {
            blk.reconstruct()
                .expect("decomposed polygon block must reconstruct cleanly");
            assert!(
                block_min_thickness_hu(blk).expect("block thickness") >= MIN_CSG_SOLID_THICKNESS_HU,
                "decomposed polygon block must not be a micro-sliver"
            );
        }
        // 1 single Undo removes all decomposed blocks atomically.
        sess.undo().expect("single undo step");
        assert!(sess.map().blocks.is_empty());
    }

    // Clicking start point closes & commits automatically.
    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        for &pt in &pts[..4] {
            let n = project(&cam, pt, aspect);
            host.tools
                .mouse_click_with_input(
                    &mut sess,
                    &mut host.ui_state,
                    &cam,
                    n,
                    aspect,
                    false,
                    false,
                )
                .unwrap();
        }
        let close_n = project(&cam, pts[0], aspect);
        host.tools
            .mouse_click_with_input(
                &mut sess,
                &mut host.ui_state,
                &cam,
                close_n,
                aspect,
                false,
                false,
            )
            .expect("close polygon by clicking vertex #0");
        assert!(!sess.map().blocks.is_empty());
    }

    // Self-intersecting bowtie is rejected gracefully with an error logged (no panic).
    host.execute_ui_action(UiAction::ConfirmClip(false)); // no-op when empty
    let bowtie = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(128.0, 128.0, 0.0),
        DVec3::new(128.0, 0.0, 0.0),
        DVec3::new(0.0, 128.0, 0.0),
    ];
    let log_before = host.ui_state.compile_log.len();
    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        for &pt in &bowtie {
            let n = project(&cam, pt, aspect);
            host.tools
                .mouse_click_with_input(
                    &mut sess,
                    &mut host.ui_state,
                    &cam,
                    n,
                    aspect,
                    false,
                    false,
                )
                .unwrap();
        }
    }
    host.execute_ui_action(UiAction::ConfirmClip(false));
    assert!(
        host.ui_state.compile_log.len() > log_before,
        "self-intersecting polygon must record error in compile_log"
    );
    host.tools.cancel();
    assert!(host.tools.polygon_preview(&host.ui_state).is_none());
}

#[test]
fn stairs_insert_arch_shape_generates_treads_and_playerclip_ramp() {
    let mut host = new_host(Session::new_in_memory(), Lang::En);
    host.ui_state.show_arch_shapes_popover = true;
    host.execute_ui_action(UiAction::InsertArchShape {
        shape: ArchShapeParams::Stairs {
            width_hu: 128.0,
            length_hu: 256.0,
            height_hu: 128.0,
            step_count: 8,
            auto_player_clip: true,
        },
        yaw_deg: 0.0,
        tie_to_detail: true,
    });
    assert!(!host.ui_state.show_arch_shapes_popover);

    let sess_arc = host.backend().session();
    let sess = sess_arc.lock().unwrap();
    // Auto-playerclip stays in worldspawn even when tie_to_detail == true.
    let clip_blocks: Vec<_> = sess
        .map()
        .blocks
        .iter()
        .filter(|b| {
            b.faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSPLAYERCLIP"))
        })
        .collect();
    assert_eq!(
        clip_blocks.len(),
        1,
        "expected 1 TOOLS/TOOLSPLAYERCLIP ramp"
    );
    let detail_ent = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_detail")
        .expect("stair treads tied to func_detail");
    assert_eq!(detail_ent.blocks.len(), 8);
}

#[test]
fn measure_tool_clearance_gauges_drag_two_click_and_escape() {
    validate_shortcut_table().expect("shortcut table valid with C bound");
    assert_eq!(
        lookup_logical(LogicalKey::Char('c'), false, false, false),
        Some(ShortcutAction::ToolMeasure)
    );

    let mut host = new_host(Session::new_in_memory(), Lang::En);
    host.handle_shortcut(ShortcutAction::ToolMeasure);
    assert_eq!(host.ui_state.tool, ToolKind::Measure);
    assert_eq!(host.ui_state.measure_gauge, ScaleGaugeKind::HeavyTank);

    let cam = top_camera_centered(DVec3::new(144.0, 0.0, 0.0));
    let aspect = 1.0;

    // 1. 2-click HeavyTank measurements: 192 -> Blocked, 224 -> Tight, 288 -> Pass.
    for (gap_hu, expected) in [
        (192.0, GaugeClearanceStatus::Blocked),
        (224.0, GaugeClearanceStatus::Tight),
        (288.0, GaugeClearanceStatus::Pass),
    ] {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        let p0 = project(&cam, DVec3::new(0.0, 0.0, 0.0), aspect);
        let p1 = project(&cam, DVec3::new(gap_hu, 0.0, 0.0), aspect);
        host.tools
            .mouse_click_with_input(
                &mut sess,
                &mut host.ui_state,
                &cam,
                p0,
                aspect,
                false,
                false,
            )
            .unwrap();
        assert!(
            host.tools
                .update_hover_with_ctrl(&sess, &host.ui_state, &cam, p1, aspect, false)
        );
        let hover_r = host.tools.measure_readout(&host.ui_state).unwrap();
        assert_eq!(hover_r.status, expected);
        host.tools
            .mouse_click_with_input(
                &mut sess,
                &mut host.ui_state,
                &cam,
                p1,
                aspect,
                false,
                false,
            )
            .unwrap();
        let locked_r = host.tools.measure_readout(&host.ui_state).unwrap();
        assert!((locked_r.dist_3d_hu - gap_hu).abs() < 1.0);
        assert_eq!(locked_r.status, expected);
    }

    // 2. Real surface-hit gap between two walls spaced 192 HU apart.
    {
        let sess_arc = host.backend().session();
        let mut sess = sess_arc.lock().unwrap();
        sess.apply(&[
            Command::Block {
                name: Some("wall_l".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(-32.0, -64.0, 0.0),
                    size: [32.0, 128.0, 128.0],
                    material: None,
                },
            },
            Command::Block {
                name: Some("wall_r".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(192.0, -64.0, 0.0),
                    size: [32.0, 128.0, 128.0],
                    material: None,
                },
            },
        ])
        .unwrap();
        let cam_in = Camera::new_perspective(DVec3::new(96.0, -320.0, 64.0), 90.0, 0.0);
        let a = project(&cam_in, DVec3::new(0.0, 0.0, 64.0), aspect);
        let b = project(&cam_in, DVec3::new(192.0, 0.0, 64.0), aspect);
        host.tools
            .mouse_drag_begin_viewport(
                &sess,
                &host.ui_state,
                &cam_in,
                a,
                aspect,
                false,
                false,
                false,
            )
            .unwrap();
        host.tools
            .mouse_drag_move_in_session(&sess, &host.ui_state, &cam_in, b, aspect, false);
        host.tools
            .mouse_drag_end(
                &mut sess,
                &mut host.ui_state,
                &cam_in,
                b,
                aspect,
                false,
                false,
            )
            .unwrap();
        let r = host.tools.measure_readout(&host.ui_state).unwrap();
        assert!(
            (r.dist_3d_hu - 192.0).abs() < 1.0,
            "expected exact 192 HU wall-to-wall gap, got {:.2} (start={:?}, end={:?})",
            r.dist_3d_hu,
            r.start,
            r.end
        );
        assert_eq!(r.status, GaugeClearanceStatus::Blocked);
    }

    // 3. Infantry 72 HU vertical check + Empires building footprint gauge.
    let inf_pass = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 72.0),
        ScaleGaugeKind::Infantry,
    );
    assert_eq!(inf_pass.status, GaugeClearanceStatus::Pass);
    let inf_block = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 64.0),
        ScaleGaugeKind::Infantry,
    );
    assert_eq!(inf_block.status, GaugeClearanceStatus::Blocked);
    let vf_check = compute_measure_readout(
        DVec3::ZERO,
        DVec3::new(1000.0, 0.0, 0.0),
        ScaleGaugeKind::BeVehicleFactory,
    );
    assert_eq!(vf_check.status, GaugeClearanceStatus::Blocked);

    // 4. Esc clears active measurement.
    host.handle_shortcut(ShortcutAction::Cancel);
    assert!(host.tools.measure_readout(&host.ui_state).is_none());
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn blast_gate_recipe_has_vis_collar_locked_doors_clean_io_and_seals_vbsp() {
    let starter = Session::new_empires_starter().expect("empires starter");
    let mut host = new_host(starter, Lang::En);
    host.execute_ui_action(UiAction::InsertBuildRecipe {
        recipe: BuildRecipeKind::MountainTunnelBlastGate,
        yaw_deg: 0.0,
        width_hu: 256.0,
        length_hu: 128.0,
        height_hu: 192.0,
    });

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let vmf_path = std::env::temp_dir().join(format!(
        "omni_p4b_app_gate_{}_{seq}.vmf",
        std::process::id()
    ));

    {
        let sess_arc = host.backend().session();
        let sess = sess_arc.lock().unwrap();
        let nodraw_collar = sess
            .map()
            .blocks
            .iter()
            .filter(|b| {
                !b.faces.is_empty()
                    && b.faces
                        .iter()
                        .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW"))
            })
            .count();
        assert_eq!(nodraw_collar, 4, "expected 4 NODRAW VIS collar slabs");

        let doors: Vec<_> = sess
            .map()
            .entities
            .iter()
            .filter(|e| e.classname == "func_door")
            .collect();
        assert_eq!(doors.len(), 2, "expected split 2-leaf func_door");
        for door in doors {
            assert_eq!(
                door.properties.get("spawnflags").map(String::as_str),
                Some("2048")
            );
        }
        let audit = sess.audit_io_logic();
        assert!(
            audit.broken_targets.is_empty(),
            "blast gate I/O must have 0 broken targets: {audit:?}"
        );
        sess.export_vmf(&vmf_path).expect("export blast gate vmf");
    }

    #[cfg(not(windows))]
    {
        let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("run real VBSP");
        assert!(
            vbsp.success && !vbsp.leaked,
            "blast gate failed real VBSP seal check: {vbsp:?}"
        );
    }
    let _ = std::fs::remove_file(&vmf_path);
}

#[test]
fn kittest_renders_measure_dock_arch_popover_polygon_chip_de_and_en() {
    struct State {
        ui: EditorUiState,
        sess: Session,
        metrics: Rc<RefCell<UiFrameMetrics>>,
        actions: Rc<RefCell<Vec<UiAction>>>,
    }
    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::Block {
        name: Some("floor".to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [128.0, 128.0, 16.0],
            material: None,
        },
    }])
    .unwrap();
    let metrics_ref = Rc::new(RefCell::new(UiFrameMetrics::default()));
    let actions_ref = Rc::new(RefCell::new(Vec::new()));
    let mut harness = Harness::new_ui_state(
        |ui, st: &mut State| {
            let (acts, m) = render_studio_frame(ui, &mut st.ui, &st.sess);
            *st.metrics.borrow_mut() = m;
            *st.actions.borrow_mut() = acts;
        },
        State {
            ui: EditorUiState::default(),
            sess,
            metrics: Rc::clone(&metrics_ref),
            actions: Rc::clone(&actions_ref),
        },
    );

    for lang in [Lang::En, Lang::De] {
        harness.state_mut().ui.lang = lang;
        harness.state_mut().ui.tool = ToolKind::Select;
        harness.state_mut().ui.close_overlays();
        harness.run_steps(2);
        assert_eq!(metrics_ref.borrow().fixed_rest_controls, 25);
        assert!(metrics_ref.borrow().fixed_rest_controls <= 25);

        // Render Measure (C) left dock with live Blocked readout (192 HU < 216 HU).
        harness.state_mut().ui.activate_tool(ToolKind::Measure);
        harness.state_mut().ui.last_measure_readout = Some(compute_measure_readout(
            DVec3::ZERO,
            DVec3::new(192.0, 0.0, 0.0),
            ScaleGaugeKind::HeavyTank,
        ));
        harness.run_steps(2);
        assert!(
            harness.query_by_label("BE Vehicle Factory").is_some()
                || harness.query_by_label("BE Fahrzeugfabrik").is_some()
        );

        // Render Block -> Polygon preset chip.
        harness.state_mut().ui.activate_tool(ToolKind::Block);
        harness
            .state_mut()
            .ui
            .select_block_preset(BlockShapePreset::Polygon);
        harness.run_steps(2);
        assert!(harness.query_by_label("Polygon").is_some());

        // Render Shapes & Recipes inline popover (both tabs).
        harness.state_mut().ui.show_arch_shapes_popover = true;
        harness.state_mut().ui.arch_popover_tab = 0;
        harness.run_steps(2);
        assert!(
            harness
                .query_all_by_role(egui::accesskit::Role::Button)
                .any(|n| n.accesskit_node().label().as_deref() == Some("Tunnel"))
        );
        harness.state_mut().ui.arch_popover_tab = 1;
        harness.run_steps(2);
        let btn_lbl = if lang == Lang::De {
            "Bau-Rezept einfügen"
        } else {
            "Insert Recipe"
        };
        assert!(harness.query_by_label(btn_lbl).is_some());
    }

    // Verify per-kind defaults (`Cylinder` solid + `MountainTunnelBlastGate` 320x320x256).
    let ui = &mut harness.state_mut().ui;
    ui.apply_arch_shape_defaults(2);
    assert_eq!((ui.arch_width_hu, ui.arch_thickness_hu), (64.0, 0.0));
    ui.apply_recipe_defaults(BuildRecipeKind::MountainTunnelBlastGate);
    assert_eq!(
        (ui.arch_width_hu, ui.arch_length_hu, ui.arch_height_hu),
        (320.0, 320.0, 256.0)
    );
}
