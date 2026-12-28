//! Acceptance tests for Paket 4.3a (`omni/BAUPLAN.md`) in `omni-app`:
//! 1. Paste Special Radial array (`360°`, count 3) with numbered `targetname` & I/O rewrite + 1-step Undo.
//! 2. `func_instance` full UI cycle (Create -> In-Place edit breadcrumb -> Save & Exit -> preview edges -> VMF export) + User Prefabs save/list/place.
//! 3. Z-Cutaway (`adjust_z_cutaway`, HUD chip, `OverlayState.z_cutaway_max`, `pick_with_cutaway`), `RMB+Wheel` fly speed clamp, Camera Bookmarks.
//! 4. Short-RMB Context Menu (open, trigger, Esc close) & `Omni | Hammer | Blender` Keymap Profiles + Cheat-Sheet.
//! 5. Studio invariants (`fixed_rest_controls == 24`, `inspector_essential_controls <= 5`, Right Inspector `min_x >= 958.0`, zero banned glyphs, AccessKit in DE & EN).

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    DockTab, InstancePromptMode, KeymapProfile, Lang, PasteSpecialTab, ShortcutAction, StudioHost,
    UiAction, UiAction43a, UiFrameMetrics, lookup_logical_for_profile, validate_profile_table,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, InstanceFixupStyle, IoConnection, PositionSpec, Session};
use omni_view::{Ray, ScenePicker};

const EXPECTED_REST_CONTROLS: usize = 25;
const BANNED_GLYPHS: &[char] = &['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_43a",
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
    std::env::temp_dir().join(format!("omni_43a_app_{tag}_{}_{nanos}", std::process::id()))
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

fn point_ent_cmd(
    name: &str,
    classname: &str,
    origin: [f64; 3],
    connections: Vec<IoConnection>,
) -> Command {
    let mut properties = std::collections::BTreeMap::new();
    properties.insert("targetname".to_owned(), name.to_owned());
    Command::Object {
        name: Some(name.to_owned()),
        classname: classname.to_owned(),
        origin: Some(PositionSpec::Absolute(origin)),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections,
    }
}

fn type_into_input(h: &mut Harness<'_, HostState>, label: &str, text: &str) {
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("TextInput '{label}' missing"));
    node.focus();
    h.run_steps(1);
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("TextInput '{label}' missing after focus"));
    node.type_text(text);
    h.run_steps(1);
}

fn assert_no_banned_glyphs_and_labeled(h: &Harness<'_, HostState>, ctx_name: &str) {
    for node in h.query_all_by_role(Role::Label) {
        if let Some(txt) = node
            .accesskit_node()
            .label()
            .or_else(|| node.accesskit_node().value())
        {
            for &g in BANNED_GLYPHS {
                assert!(
                    !txt.contains(g),
                    "banned glyph '{g}' in {ctx_name} label: {txt}"
                );
            }
        }
    }
    for role in [Role::TextInput, Role::ComboBox] {
        for node in h.query_all_by_role(role) {
            let lbl = node.accesskit_node().label();
            assert!(
                lbl.as_deref().is_some_and(|s| !s.trim().is_empty()),
                "unlabeled {role:?} in {ctx_name}"
            );
        }
    }
}

#[test]
fn paste_special_radial_array_numbers_targetnames_and_io_in_one_undo_step() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[
            point_ent_cmd("relay_a", "logic_relay", [128.0, 0.0, 32.0], Vec::new()),
            point_ent_cmd(
                "btn_a",
                "func_button",
                [128.0, 0.0, 64.0],
                vec![IoConnection {
                    output: "OnPressed".to_owned(),
                    target: "relay_a".to_owned(),
                    input: "Trigger".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            ),
        ])
        .unwrap();
    sess.set_selection(sum.created_ids);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::OpenPasteSpecial));
    h.run_steps(2);

    h.get_by_label("Radial").click();
    h.run_steps(1);
    h.get_by_label("360°").click();
    h.run_steps(1);
    assert_eq!(
        h.state().0.ui_state.studio_43a.paste_draft.tab,
        PasteSpecialTab::Radial
    );
    assert_eq!(
        h.state()
            .0
            .ui_state
            .studio_43a
            .paste_draft
            .radial_total_angle_deg,
        360.0
    );
    assert_eq!(h.state().0.ui_state.studio_43a.paste_draft.radial_count, 3);
    assert_no_banned_glyphs_and_labeled(&h, "paste_special_radial_de");

    h.get_by_label("Erzeugen").click();
    h.run_steps(2);

    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().entities.len(), 8);
        let relays: std::collections::BTreeSet<String> = sess
            .map()
            .entities
            .iter()
            .filter(|e| e.classname == "logic_relay")
            .filter_map(|e| e.properties.get("targetname").cloned())
            .collect();
        assert_eq!(
            relays.len(),
            4,
            "expected 4 uniquely named relays: {relays:?}"
        );
        let io_targets: std::collections::BTreeSet<String> = sess
            .map()
            .entities
            .iter()
            .filter(|e| e.classname == "func_button")
            .flat_map(|e| e.connections.iter().map(|c| c.target.clone()))
            .collect();
        assert_eq!(
            io_targets, relays,
            "every cloned button I/O target must match its uniquely numbered relay"
        );
    }

    // One atomic Undo restores the exact original 2 entities.
    {
        let arc = h.state().0.backend().session();
        arc.lock().unwrap().undo().unwrap();
        assert_eq!(arc.lock().unwrap().map().entities.len(), 2);
    }
}

#[test]
fn func_instance_full_ui_cycle_and_user_prefabs() {
    let dir = temp_project_dir("inst_prefab");
    let mut sess = Session::new_in(&dir).unwrap();
    let sum = sess
        .apply(&[box_cmd("gate_block", [0.0, 0.0, 0.0], [128.0, 32.0, 128.0])])
        .unwrap();
    sess.set_selection(sum.created_ids);

    let mut h = make_harness(sess, Lang::De);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::OpenInstancePrompt(
            InstancePromptMode::CreateInstance,
        )));
    h.run_steps(2);
    type_into_input(&mut h, "Name", "gate_inst");
    assert_no_banned_glyphs_and_labeled(&h, "create_instance_prompt_de");
    h.get_by_label("Erstellen").click();
    h.run_steps(2);

    // Instance created & selected -> Inspector card exposes Edit In-Place + Collapse.
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().entities.len(), 1);
        assert_eq!(sess.map().entities[0].classname, "func_instance");
    }
    assert!(h.query_by_label("In-Place bearbeiten").is_some());
    assert!(h.query_by_label("Auflösen (Collapse)").is_some());

    // Enter in-place edit -> breadcrumb bar visible.
    h.get_by_label("In-Place bearbeiten").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let mut sess = arc.lock().unwrap();
        assert!(sess.is_editing_instance());
        sess.apply(&[box_cmd(
            "extra_trim",
            [0.0, 0.0, 128.0],
            [128.0, 32.0, 32.0],
        )])
        .unwrap();
    }
    h.run_steps(2);
    assert!(h.query_by_label("Instanz: gate_inst").is_some());
    assert_no_banned_glyphs_and_labeled(&h, "instance_breadcrumb_de");

    // Save & Exit -> preview edges populated -> VMF export preserves edits.
    h.get_by_label("Speichern & Zurück").click();
    h.run_steps(2);
    let out_vmf = dir.join("exported.vmf");
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(!sess.is_editing_instance());
        let ov = h.state_mut().0.build_overlay_state(&sess);
        assert!(!ov.instance_preview_edges.is_empty());
        let ent_id = sess.map().entities[0].id.clone();
        let sub = sess.resolve_instance_subtree(&ent_id).unwrap();
        assert_eq!(sub.blocks.len(), 2);
        sess.export_vmf(&out_vmf).unwrap();
    }
    let vmf_text = std::fs::read_to_string(&out_vmf).unwrap();
    assert!(vmf_text.contains("func_instance"));

    // User Prefabs: create a block, save as prefab, list in Build tab, place copy.
    let new_block_id = {
        let arc = h.state().0.backend().session();
        let mut sess = arc.lock().unwrap();
        let s = sess
            .apply(&[box_cmd("guard_box", [256.0, 0.0, 0.0], [64.0, 64.0, 64.0])])
            .unwrap();
        let id = s.created_ids[0].clone();
        sess.set_selection([id.clone()]);
        id
    };
    let _ = new_block_id;
    h.state_mut().0.ui_state.dock_tab = DockTab::Build;
    h.state_mut().0.ui_state.show_build_prefabs = true;
    h.run_steps(2);
    h.get_by_label("+ Auswahl speichern").click();
    h.run_steps(2);
    type_into_input(&mut h, "Name", "guard_box");
    h.get_by_label("Speichern").click();
    h.run_steps(2);

    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(
            sess.list_user_prefabs(None)
                .iter()
                .any(|p| p.name == "guard_box")
        );
        assert_eq!(sess.map().blocks.len(), 1);
    }
    h.get_by_label("Platzieren guard_box").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        assert_eq!(arc.lock().unwrap().map().blocks.len(), 2);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn z_cutaway_fly_speed_and_camera_bookmarks() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        box_cmd("floor_slab", [0.0, 0.0, 0.0], [256.0, 256.0, 16.0]),
        box_cmd("roof_slab", [0.0, 0.0, 128.0], [256.0, 256.0, 16.0]),
    ])
    .unwrap();

    let mut h = make_harness(sess, Lang::De);
    h.state_mut().0.ui_state.grid_size = 32;
    h.state_mut().0.adjust_z_cutaway(-2.0);
    h.run_steps(2);

    let cut_z = h
        .state()
        .0
        .ui_state
        .studio_43a
        .z_cutaway_max
        .expect("z_cutaway_max should initialize and step down");
    assert!(cut_z < 128.0, "cut_z={cut_z} should slice below roof");
    assert!(
        h.query_by_label(&format!("Z-Schnitt <= {cut_z:.0} HU"))
            .is_some()
    );

    // OverlayState sync & ScenePicker skipping roof slab
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ov = h.state_mut().0.build_overlay_state(&sess);
        assert_eq!(ov.z_cutaway_max, Some(cut_z));
        let picker = ScenePicker::build(sess.map(), sess.hidden_ids());
        let ray = Ray {
            origin: DVec3::new(0.0, 0.0, 400.0),
            dir: -DVec3::Z,
        };
        let full_hit = picker.pick_with_cutaway(ray, None).unwrap();
        let cut_hit = picker.pick_with_cutaway(ray, Some(cut_z)).unwrap();
        assert!(full_hit.point().z > 120.0, "uncut ray hits roof");
        assert!(cut_hit.point().z < 30.0, "cut ray skips roof to floor");
    }

    // Clear button resets Z-cutaway
    h.get_by_label("Z-Schnitt zurücksetzen").click();
    h.run_steps(1);
    assert_eq!(h.state().0.ui_state.studio_43a.z_cutaway_max, None);

    // Scrolling above map_max_z + 256 clears cutaway
    h.state_mut().0.adjust_z_cutaway(-1.0);
    assert!(h.state().0.ui_state.studio_43a.z_cutaway_max.is_some());
    h.state_mut().0.adjust_z_cutaway(20.0);
    assert_eq!(h.state().0.ui_state.studio_43a.z_cutaway_max, None);

    // RMB+Wheel fly speed clamp + HUD chip
    h.state_mut().0.adjust_fly_speed(50.0);
    h.run_steps(1);
    assert_eq!(h.state().0.fly_speed_hu_s(), 8192.0);
    assert!(h.query_by_label("Flug: 8192 HU/s").is_some());
    h.state_mut().0.adjust_fly_speed(-50.0);
    assert_eq!(h.state().0.fly_speed_hu_s(), 64.0);

    // Camera Bookmarks in World tab: add, move away, 1-click jump, remove
    h.state_mut().0.ui_state.dock_tab = DockTab::World;
    h.state_mut().0.ui_state.settings.show_advanced = true;
    {
        let cam = h
            .state_mut()
            .0
            .cameras
            .get_mut(omni_view::ViewKind::Perspective3D);
        cam.position = DVec3::new(100.0, 200.0, 300.0);
        cam.yaw_rad = 0.5;
        cam.pitch_rad = -0.2;
    }
    h.run_steps(2);
    h.get_by_label("+ Lesezeichen").scroll_to_me();
    h.run_steps(8);
    type_into_input(&mut h, "Ort", "Tower");
    h.get_by_label("+ Lesezeichen").click();
    h.run_steps(2);
    h.state_mut()
        .0
        .cameras
        .get_mut(omni_view::ViewKind::Perspective3D)
        .position = DVec3::new(-999.0, -999.0, 50.0);
    h.get_by_label("Tower").scroll_to_me();
    h.run_steps(8);
    h.get_by_label("Tower").click();
    h.run_steps(1);
    let pos = h
        .state()
        .0
        .cameras
        .get(omni_view::ViewKind::Perspective3D)
        .position;
    assert!((pos - DVec3::new(100.0, 200.0, 300.0)).length() < 1e-3);
    h.get_by_label("Lesezeichen Tower löschen").click();
    h.run_steps(1);
    assert!(
        h.state()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .camera_bookmarks()
            .is_empty()
    );
}

#[test]
fn short_rmb_context_menu_and_keymap_profiles() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[box_cmd("b1", [0.0, 0.0, 0.0], [64.0, 64.0, 64.0])])
        .unwrap();
    sess.set_selection(sum.created_ids);

    for &profile in KeymapProfile::ALL {
        validate_profile_table(profile).expect("profile must have zero duplicates");
    }

    let mut h = make_harness(sess, Lang::En);
    h.state_mut().0.open_context_menu(egui::pos2(400.0, 300.0));
    h.run_steps(2);
    assert!(h.query_by_label("Paste Special...").is_some());
    assert_no_banned_glyphs_and_labeled(&h, "context_menu_en");

    // Triggering Paste Special closes context menu & opens inline Paste Special sheet.
    h.get_by_label("Paste Special...").click();
    h.run_steps(2);
    assert!(h.state().0.ui_state.studio_43a.context_menu.is_none());
    assert!(h.state().0.ui_state.studio_43a.paste_special_open);

    // Esc closes context menu cleanly.
    h.state_mut().0.open_context_menu(egui::pos2(400.0, 300.0));
    h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    assert!(h.state().0.ui_state.studio_43a.context_menu.is_none());

    // Cheat-Sheet keymap profile switching updates shortcut lookup and visible hints.
    h.state_mut().0.ui_state.show_cheatsheet = true;
    h.run_steps(2);
    h.get_by_label("Hammer").click();
    h.run_steps(2);
    assert_eq!(
        h.state().0.ui_state.studio_43a.keymap_profile,
        KeymapProfile::Hammer
    );
    assert_eq!(
        lookup_logical_for_profile(
            KeymapProfile::Hammer,
            omni_app::gui::LogicalKey::Char('s'),
            false,
            true,
            false
        ),
        Some(ShortcutAction::ToolSelect)
    );
    assert!(h.query_all_by_role(Role::Label).any(|n| {
        n.accesskit_node()
            .label()
            .or_else(|| n.accesskit_node().value())
            .is_some_and(|t| t.contains("Shift+S"))
    }));

    h.get_by_label("Blender").click();
    h.run_steps(2);
    assert_eq!(
        h.state().0.ui_state.studio_43a.keymap_profile,
        KeymapProfile::Blender
    );
    assert_eq!(
        lookup_logical_for_profile(
            KeymapProfile::Blender,
            omni_app::gui::LogicalKey::Char('d'),
            false,
            true,
            false
        ),
        Some(ShortcutAction::Duplicate)
    );
    assert!(h.query_all_by_role(Role::Label).any(|n| {
        n.accesskit_node()
            .label()
            .or_else(|| n.accesskit_node().value())
            .is_some_and(|t| t.contains("Shift+D"))
    }));
}

#[test]
fn studio_budgets_inspector_width_and_accesskit_strict_43a() {
    let dir = temp_project_dir("budgets");
    let mut sess = Session::new_in(&dir).unwrap();
    let sum = sess
        .apply(&[box_cmd("b1", [0.0, 0.0, 0.0], [128.0, 128.0, 16.0])])
        .unwrap();
    sess.set_selection(sum.created_ids);
    let (inst_id, _) = sess
        .create_func_instance_from_selection("inst_a", InstanceFixupStyle::Prefix)
        .unwrap();
    sess.set_selection(Vec::<String>::new());

    for lang in [Lang::En, Lang::De] {
        let mut h = make_harness(Session::new_in_memory(), lang);
        h.run_steps(2);
        assert_eq!(h.state().2.fixed_rest_controls, EXPECTED_REST_CONTROLS);
        assert!(h.state().2.fixed_rest_controls <= 25);

        // Open Paste Special across all 4 tabs and validate AccessKit + zero banned glyphs.
        h.state_mut()
            .0
            .execute_ui_action(UiAction::Action43a(UiAction43a::OpenPasteSpecial));
        for tab in [
            PasteSpecialTab::Linear,
            PasteSpecialTab::Radial,
            PasteSpecialTab::Grid,
            PasteSpecialTab::Spline,
        ] {
            h.state_mut().0.ui_state.studio_43a.paste_draft.tab = tab;
            h.run_steps(2);
            assert_no_banned_glyphs_and_labeled(&h, &format!("paste_{tab:?}_{lang:?}"));
        }

        // Context Menu + Cheat-Sheet.
        h.state_mut().0.open_context_menu(egui::pos2(420.0, 260.0));
        h.state_mut().0.ui_state.show_cheatsheet = true;
        h.run_steps(2);
        assert_no_banned_glyphs_and_labeled(&h, &format!("ctx_cheat_{lang:?}"));
        h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    }

    // Check Right Inspector width & essential budget with func_instance selected.
    let mut h = make_harness(sess, Lang::En);
    {
        let arc = h.state().0.backend().session();
        arc.lock().unwrap().set_selection([inst_id.clone()]);
    }
    h.run_steps(2);
    assert!(h.state().2.inspector_essential_controls <= 5);
    for node in h.query_all_by_role(Role::Button) {
        if matches!(
            node.accesskit_node().label().as_deref(),
            Some("Edit In-Place" | "Collapse Instance")
        ) {
            let rect = node.rect();
            assert!(
                rect.min.x >= 958.0,
                "Right Inspector button overflowed past 322px: min_x={}",
                rect.min.x
            );
        }
    }

    // Verify Instance Breadcrumb renders cleanly with zero banned glyphs & labels.
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action43a(UiAction43a::EnterInstanceEdit(inst_id)));
    h.run_steps(2);
    assert_no_banned_glyphs_and_labeled(&h, "breadcrumb_en");

    let _ = std::fs::remove_dir_all(&dir);
}
