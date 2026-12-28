//! Hardening regression tests for Paket 4.3a audit findings (#119, #122):
//! 1. Context Menu shortcut hints update dynamically under `Omni | Hammer | Blender`.
//! 2. Instance Breadcrumb bar sits below Viewport top-left pill and `Z-Cut`/`Fly` chips at `1280x720`.
//! 3. `ToolController` Entity placement & Block draw start respect `z_cutaway_max` (skip roof to floor).

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    EditorUiState, KeymapProfile, Lang, StudioHost, ToolController, ToolKind, UiAction,
    UiAction43a, UiFrameMetrics,
};
use omni_mcp::{GestureGate, LocalSessionBackend};
use omni_session::{BlockSpec, Command, InstanceFixupStyle, PositionSpec, Session};
use omni_view::Camera;

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness_720p(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_43a_hard",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn temp_project_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "omni_43a_hard_{tag}_{}_{nanos}",
        std::process::id()
    ))
}

fn box_cmd(name: &str, origin: [f64; 3], size: [f64; 3]) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    }
}

#[test]
fn context_menu_hints_follow_active_keymap_profile() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[box_cmd("b1", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0])])
        .unwrap();
    sess.set_selection(sum.created_ids);

    let mut h = make_harness_720p(sess, Lang::En);
    let btn_desc = |harness: &Harness<'_, HostState>, label: &str| {
        harness.get_by_label(label).accesskit_node().description()
    };

    // Omni default hints
    h.state_mut().0.open_context_menu(egui::pos2(400.0, 260.0));
    h.run_steps(2);
    assert_eq!(
        btn_desc(&h, "Paste Special...").as_deref(),
        Some("Ctrl+Shift+V")
    );
    assert_eq!(btn_desc(&h, "Duplicate").as_deref(), Some("Ctrl+D"));
    assert_eq!(btn_desc(&h, "Delete").as_deref(), Some("Del"));

    // Hammer profile hints
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::SetKeymapProfile(
            KeymapProfile::Hammer,
        )));
    h.run_steps(2);
    assert_eq!(btn_desc(&h, "Paste Special...").as_deref(), Some("Ctrl+M"));

    // Blender profile hints
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::SetKeymapProfile(
            KeymapProfile::Blender,
        )));
    h.run_steps(2);
    assert_eq!(btn_desc(&h, "Duplicate").as_deref(), Some("Shift+D"));
    assert_eq!(btn_desc(&h, "Delete").as_deref(), Some("X"));
}

#[test]
fn instance_breadcrumb_does_not_overlap_top_pill_or_hud_chips_at_1280x720() {
    let dir = temp_project_dir("crumb_layout");
    let mut sess = Session::new_in(&dir).unwrap();
    let sum = sess
        .apply(&[box_cmd("gate", [0.0, 0.0, 0.0], [128.0, 32.0, 128.0])])
        .unwrap();
    sess.set_selection(sum.created_ids);
    let (inst_id, _) = sess
        .create_func_instance_from_selection("gate_a", InstanceFixupStyle::Prefix)
        .unwrap();
    sess.enter_instance_edit(&inst_id).unwrap();

    let mut h = make_harness_720p(sess, Lang::De);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::SetZCutaway(Some(64.0))));
    h.state_mut().0.adjust_fly_speed(1.0);
    assert!(
        h.state()
            .0
            .ui_state
            .studio_43a
            .fly_speed_hud_until
            .is_some()
    );
    h.run_steps(2);

    let crumb_rect = h.get_by_label("Instanz: gate_a").rect();
    let pill_rect = h.get_by_label("Hilfsblöcke").rect();
    let cut_rect = h.get_by_label("Z-Schnitt <= 64 HU").rect();
    let fly_lbl = format!("Flug: {:.0} HU/s", h.state().0.fly_speed_hu_s());
    let fly_rect = h.get_by_label(&fly_lbl).rect();

    assert!(
        !crumb_rect.intersects(pill_rect),
        "breadcrumb {crumb_rect:?} overlaps top-left pill {pill_rect:?}"
    );
    assert!(
        !crumb_rect.intersects(cut_rect),
        "breadcrumb {crumb_rect:?} overlaps Z-Cut chip {cut_rect:?}"
    );
    assert!(
        !crumb_rect.intersects(fly_rect),
        "breadcrumb {crumb_rect:?} overlaps Fly chip {fly_rect:?}"
    );
    assert!(
        crumb_rect.min.y >= pill_rect.max.y,
        "breadcrumb top ({}) should sit below pill bottom ({})",
        crumb_rect.min.y,
        pill_rect.max.y
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn block_draw_start_and_entity_placement_respect_z_cutaway_max() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        box_cmd("floor_slab", [0.0, 0.0, 0.0], [256.0, 256.0, 16.0]),
        box_cmd("roof_slab", [0.0, 0.0, 128.0], [256.0, 256.0, 16.0]),
    ])
    .unwrap();

    let mut cam = Camera::new_perspective(DVec3::new(0.0, 0.0, 400.0), 0.0, -89.0);
    cam.look_at(DVec3::new(0.0, 0.0, 400.0), DVec3::new(0.0, 0.0, 0.0));
    let mut tools = ToolController::new(Arc::new(GestureGate::new()));
    let mut ui = EditorUiState {
        tool: ToolKind::Entity,
        active_entity_class: "light".to_owned(),
        ..EditorUiState::default()
    };

    // Uncut Entity click lands on roof (top z = 144, light offset +128 -> z >= 144).
    let ent_uncut = tools
        .mouse_click_with_input(&mut sess, &mut ui, &cam, [0.5, 0.5], 1.5, false, true)
        .unwrap()
        .unwrap();
    let z_uncut = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_uncut)
        .unwrap()
        .origin()
        .unwrap()
        .z;
    assert!(
        z_uncut > 120.0,
        "uncut entity placement should hit roof: z={z_uncut}"
    );

    // Cutaway Entity click skips roof and lands on floor (top z = 16).
    ui.studio_43a.z_cutaway_max = Some(64.0);
    let ent_cut = tools
        .mouse_click_with_input(&mut sess, &mut ui, &cam, [0.5, 0.5], 1.5, false, true)
        .unwrap()
        .unwrap();
    let z_cut = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_cut)
        .unwrap()
        .origin()
        .unwrap()
        .z;
    assert!(
        z_cut < 32.0,
        "cutaway entity placement should skip roof to floor: z={z_cut}"
    );

    // Cutaway Block draw start also hits floor instead of invisible roof.
    ui.tool = ToolKind::Block;
    tools
        .mouse_drag_begin_viewport(&sess, &ui, &cam, [0.5, 0.5], 1.5, false, false, false)
        .unwrap();
    tools.mouse_drag_move_in_session(&sess, &ui, &cam, [0.58, 0.58], 1.5, false);
    let preview = tools
        .box_preview()
        .expect("block draw drag should yield box preview");
    assert!(
        preview.min.z < 32.0,
        "cutaway block draw must start on floor, got min.z={}",
        preview.min.z
    );
    tools.cancel();
}

#[test]
fn quad_view_pill_returns_to_3d_and_labels_2d_single_view_honestly() {
    use omni_app::gui::{PaneKind, ShortcutAction};
    use omni_view::ViewKind;

    let mut sess = Session::new_in_memory();
    sess.apply(&[box_cmd("floor", [0.0, 0.0, 0.0], [256.0, 256.0, 16.0])])
        .unwrap();
    let mut h = make_harness_720p(sess, Lang::De);
    h.run_steps(2);

    assert!(!h.state().0.ui_state.quad_view);
    assert_eq!(h.state().0.ui_state.active_pane, PaneKind::Perspective3D);
    assert!(h.query_by_label("3D-Ansicht").is_some());

    // Enter Quad View ("4 Ansichten") via the pill.
    h.get_by_label("3D-Ansicht").click();
    h.run_steps(2);
    assert!(h.state().0.ui_state.quad_view);
    assert!(h.query_by_label("4 Ansichten").is_some());

    // Simulate clicking/hovering inside the 2D Top pane while in Quad View.
    h.state_mut().0.ui_state.active_pane = PaneKind::TopXY;
    h.state_mut().0.hovered_pane = Some(ViewKind::TopXY);
    h.run_steps(1);

    // Clicking "4 Ansichten" MUST return to 3D (never leave active_pane stuck on TopXY!).
    h.get_by_label("4 Ansichten").click();
    h.run_steps(2);
    assert!(!h.state().0.ui_state.quad_view);
    assert_eq!(h.state().0.ui_state.active_pane, PaneKind::Perspective3D);
    assert_eq!(
        h.state_mut().0.active_camera_mut().kind,
        ViewKind::Perspective3D
    );
    assert!(h.query_by_label("3D-Ansicht").is_some());
    assert_eq!(h.state().2.fixed_rest_controls, 25);

    // Maximizing a 2D pane via Space must label the pill honestly ("Oben (2D)"), NOT "3D-Ansicht".
    h.get_by_label("3D-Ansicht").click();
    h.run_steps(2);
    h.state_mut().0.hovered_pane = Some(ViewKind::TopXY);
    h.state_mut()
        .0
        .handle_shortcut(ShortcutAction::ViewMaximize);
    h.run_steps(2);
    assert!(!h.state().0.ui_state.quad_view);
    assert_eq!(h.state().0.ui_state.active_pane, PaneKind::TopXY);
    assert!(h.query_by_label("Oben (2D)").is_some());
    assert!(h.query_by_label("3D-Ansicht").is_none());

    // One click on "Oben (2D)" rescues straight back to 3D View.
    h.get_by_label("Oben (2D)").click();
    h.run_steps(2);
    assert!(!h.state().0.ui_state.quad_view);
    assert_eq!(h.state().0.ui_state.active_pane, PaneKind::Perspective3D);
    assert!(h.query_by_label("3D-Ansicht").is_some());
    assert_eq!(h.state().2.fixed_rest_controls, 25);
}

#[test]
fn large_map_opens_near_center_with_scaled_fly_and_proportional_zoom() {
    // 1. Compact room keeps classic 640 HU/s default fly speed.
    let mut small_sess = Session::new_in_memory();
    small_sess
        .apply(&[box_cmd("room", [0.0, 0.0, 0.0], [256.0, 256.0, 128.0])])
        .unwrap();
    let small_host = StudioHost::new(Arc::new(LocalSessionBackend::new(small_sess)), Lang::De);
    assert_eq!(small_host.fly_speed_hu_s(), 640.0);

    // 2. Large 22,000 x 15,000 HU Empires-scale map starts close to center with scaled speed.
    let mut big_sess = Session::new_in_memory();
    big_sess
        .apply(&[box_cmd(
            "valley",
            [-11_000.0, -7_500.0, 0.0],
            [22_000.0, 15_000.0, 64.0],
        )])
        .unwrap();
    let mut big_host = StudioHost::new(Arc::new(LocalSessionBackend::new(big_sess)), Lang::De);
    let eye = big_host.cameras.perspective.position;
    let dist_from_center = eye.distance(DVec3::new(0.0, 0.0, 128.0));
    assert!(
        dist_from_center < 4_200.0,
        "large map should start close to playable center, got dist={dist_from_center:.0} HU (eye={eye:?})"
    );
    assert!(
        big_host.cameras.perspective.far >= 131_072.0,
        "far plane must still cover the full valley"
    );
    let speed = big_host.fly_speed_hu_s();
    assert!(
        (2_400.0..=3_072.0).contains(&speed),
        "expected scaled fly speed for 22k HU map, got {speed}"
    );

    // 3. Shift turbo moves 3x farther than normal flight.
    let p0 = big_host.cameras.perspective.position;
    big_host.fly_camera_scaled(1.0, 0.0, 0.0, 0.5, 1.0);
    let normal_step = big_host.cameras.perspective.position.distance(p0);
    let p1 = big_host.cameras.perspective.position;
    big_host.fly_camera_scaled(1.0, 0.0, 0.0, 0.5, 3.0);
    let turbo_step = big_host.cameras.perspective.position.distance(p1);
    assert!(
        (turbo_step / normal_step - 3.0).abs() < 1e-4,
        "Shift turbo should be 3x faster (normal={normal_step}, turbo={turbo_step})"
    );

    // 4. 3D scroll zoom scales proportionally instead of crawling at 64 HU/tick.
    let z0 = big_host.cameras.perspective.position;
    big_host.zoom_camera_scaled(1.0, false);
    let zoom_step = big_host.cameras.perspective.position.distance(z0);
    assert!(
        zoom_step >= 500.0,
        "expected proportional 3D zoom step >= 500 HU on 22k map, got {zoom_step:.1}"
    );
    let z1 = big_host.cameras.perspective.position;
    big_host.zoom_camera_scaled(1.0, true);
    let shift_zoom_step = big_host.cameras.perspective.position.distance(z1);
    assert!(
        shift_zoom_step > zoom_step * 2.5,
        "Shift+Wheel zoom should boost sharply (normal={zoom_step:.1}, shift={shift_zoom_step:.1})"
    );
}

#[test]
fn jittery_click_selects_func_detail_rock_and_prop_drag_follows_ground_height() {
    use omni_view::project_world_to_norm;

    let mut sess = Session::new_in_memory();
    // Low ground on left (Z = 0..16), elevated terrace on right (Z = 0..80), and a func_detail rock.
    let s1 = sess
        .apply(&[
            box_cmd("low_floor", [-256.0, -256.0, 0.0], [256.0, 512.0, 16.0]),
            box_cmd("high_floor", [0.0, -256.0, 0.0], [256.0, 512.0, 80.0]),
            box_cmd("rock_box", [-128.0, -32.0, 16.0], [64.0, 64.0, 48.0]),
        ])
        .unwrap();
    let rock_block_id = s1.created_ids[2].clone();
    let tie = sess
        .apply(&[Command::TieToEntity {
            targets: vec![rock_block_id],
            classname: "func_detail".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap();
    let rock_ent_id = tie.created_ids[0].clone();

    let mut cam = Camera::new_perspective(DVec3::new(-96.0, -320.0, 220.0), 90.0, -30.0);
    cam.look_at(
        DVec3::new(-96.0, -320.0, 220.0),
        DVec3::new(-96.0, 0.0, 40.0),
    );
    let mut tools = ToolController::new(Arc::new(GestureGate::new()));
    let mut ui = EditorUiState::default();

    // 1. Simulate a 3-pixel jittery click on the func_detail rock (drag starts as Marquee,
    //    releases with delta < 0.004) -> MUST select `rock_ent_id`, never drop the click!
    let n_rock = project_world_to_norm(&cam, DVec3::new(-96.0, 0.0, 40.0), 1.5).unwrap();
    tools
        .mouse_drag_begin_viewport(&sess, &ui, &cam, n_rock, 1.5, false, false, false)
        .unwrap();
    let jitter_end = [n_rock[0] + 0.0015, n_rock[1] + 0.001];
    tools
        .mouse_drag_end(&mut sess, &mut ui, &cam, jitter_end, 1.5, false, false)
        .unwrap();
    assert_eq!(
        sess.selection(),
        vec![rock_ent_id],
        "small hand jitter during click must select the func_detail rock instead of dropping"
    );

    // 2. Place a prop_static on the low floor (Z = 16, clear of rock_box) and drag onto Z = 80.
    let prop_sum = sess
        .apply(&[Command::Object {
            classname: "prop_static".to_owned(),
            name: Some("test_tree".to_owned()),
            origin: Some(PositionSpec::Absolute([-192.0, 0.0, 16.0])),
            properties: Default::default(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap();
    let prop_id = prop_sum.created_ids[0].clone();
    sess.set_selection(vec![prop_id.clone()]);

    cam.look_at(DVec3::new(0.0, -360.0, 280.0), DVec3::new(0.0, 0.0, 40.0));
    let n_start = project_world_to_norm(&cam, DVec3::new(-192.0, 0.0, 24.0), 1.5).unwrap();
    let n_dest = project_world_to_norm(&cam, DVec3::new(128.0, 0.0, 24.0), 1.5).unwrap();
    tools
        .mouse_drag_begin(&sess, &ui, &cam, n_start, 1.5, false, false)
        .unwrap();
    tools.mouse_drag_move_in_session(&sess, &ui, &cam, n_dest, 1.5, false);
    let preview_delta = tools
        .move_preview_delta()
        .expect("prop drag must produce live move preview delta");
    assert!(
        (preview_delta.z - 64.0).abs() < 1.0,
        "free 3D prop drag onto +64 HU higher floor should follow ground height (got dz={})",
        preview_delta.z
    );
    tools
        .mouse_drag_end(&mut sess, &mut ui, &cam, n_dest, 1.5, false, false)
        .unwrap();
    let moved_origin = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == prop_id)
        .unwrap()
        .origin()
        .unwrap();
    assert!(
        moved_origin.x > 64.0 && (moved_origin.z - 80.0).abs() < 1.0,
        "committed prop_static should sit cleanly on the Z=80 terrace, got {moved_origin:?}"
    );
}

#[test]
fn thin_prop_halo_picks_near_miss_without_stealing_foreground_rock() {
    use omni_view::project_world_to_norm;

    let mut sess = Session::new_in_memory();
    // Large background wall (y = 200..300) and a foreground rock block closer to the camera (y = -400..-340).
    let s1 = sess
        .apply(&[
            box_cmd("bg_wall", [-1000.0, 200.0, -200.0], [2000.0, 100.0, 800.0]),
            box_cmd("fg_rock", [180.0, -400.0, -40.0], [80.0, 60.0, 80.0]),
        ])
        .unwrap();
    let fg_rock_blk = s1.created_ids[1].clone();
    let tie = sess
        .apply(&[Command::TieToEntity {
            targets: vec![fg_rock_blk],
            classname: "func_detail".to_owned(),
            name: None,
            properties: Default::default(),
            target_entity: None,
        }])
        .unwrap();
    let fg_rock_id = tie.created_ids[0].clone();

    // Thin point entity (default 16x16x16 box -> ~4.5 px wide from 2000 HU away) at origin,
    // plus another point entity behind the foreground rock at (220, 0, 0).
    let p_sum = sess
        .apply(&[
            Command::Object {
                classname: "prop_static".to_owned(),
                name: Some("thin_lamp".to_owned()),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 0.0])),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                classname: "prop_static".to_owned(),
                name: Some("bg_lamp".to_owned()),
                origin: Some(PositionSpec::Absolute([220.0, 0.0, 0.0])),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let thin_lamp_id = p_sum.created_ids[0].clone();

    let mut cam = Camera::new_perspective(DVec3::new(0.0, -1900.0, 600.0), 90.0, -18.0);
    cam.look_at(DVec3::new(0.0, -1900.0, 600.0), DVec3::new(0.0, 0.0, 0.0));
    let mut tools = ToolController::new(Arc::new(GestureGate::new()));
    let pane_h_px = 720.0;
    let aspect = 1.5;
    let pane_w_px = pane_h_px * aspect;
    tools.set_pane_h_px(pane_h_px);
    let mut ui = EditorUiState::default();

    // 1. Click 5 px left of `thin_lamp` (misses the ~4.5 px OBB onto `bg_wall`, caught by 4/8 px halo!).
    let n_lamp = project_world_to_norm(&cam, DVec3::ZERO, aspect).unwrap();
    let n_near_miss = [n_lamp[0] - 5.0 / pane_w_px, n_lamp[1]];
    let picked = tools
        .mouse_click(&mut sess, &mut ui, &cam, n_near_miss, aspect)
        .unwrap();
    assert_eq!(
        picked.as_deref(),
        Some(thin_lamp_id.as_str()),
        "clicking 5 px off a thin prop against background geometry must select it via halo"
    );

    // 2. Select both `thin_lamp` and `bg_lamp` so the selection gizmo sits far away at x=110,
    //    then grab 5 px left of `thin_lamp` in live viewport-marquee mode: ONLY `hit_selected_point`'s
    //    thin-prop halo can start MoveSelection here instead of Marquee!
    let bg_lamp_id = p_sum.created_ids[1].clone();
    sess.set_selection(vec![thin_lamp_id, bg_lamp_id]);
    tools
        .mouse_drag_begin_viewport(&sess, &ui, &cam, n_near_miss, aspect, false, false, false)
        .unwrap();
    let n_drag_to = [n_near_miss[0] - 0.05, n_near_miss[1]];
    tools.mouse_drag_move_in_session(&sess, &ui, &cam, n_drag_to, aspect, false);
    assert!(
        tools.move_preview_delta().is_some(),
        "grabbing 5 px beside a selected thin prop must enter MoveSelection via halo"
    );
    tools.cancel();

    // 3. Clicking directly on the foreground `func_detail` rock must keep selecting the rock,
    //    NOT the background `bg_lamp` sitting farther away behind it.
    let n_fg_rock = project_world_to_norm(&cam, DVec3::new(220.0, -370.0, 10.0), aspect).unwrap();
    let picked_rock = tools
        .mouse_click(&mut sess, &mut ui, &cam, n_fg_rock, aspect)
        .unwrap();
    assert_eq!(
        picked_rock.as_deref(),
        Some(fg_rock_id.as_str()),
        "thin-prop halo must never steal clicks from a closer foreground brush/rock"
    );
}
