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
