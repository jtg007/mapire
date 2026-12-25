//! Regression tests for `auditor-42b` fixes in `omni-app`:
//! - Free-text `Output`/`Input` alongside FGD `ComboBox` (`OnUser1`, `!caller -> Disable`).
//! - `+ Add` refuses to silently discard invalid existing draft edits.
//! - Visgroups `Remove` button (`RemoveSelectionFromVisgroup`) works end-to-end.

use std::sync::Arc;

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{
    DockTab, Lang, SceneSubTab, StudioHost, UiAction, UiAction42b, UiFrameMetrics,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{Command, IoConnection, PositionSpec, Session};

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_42b_hard",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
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

#[test]
fn io_editor_supports_free_text_ports_and_guards_invalid_existing_drafts_on_add() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[Command::Object {
            name: Some("relay".to_owned()),
            classname: "logic_relay".to_owned(),
            origin: Some(PositionSpec::Absolute([0.0, 0.0, 32.0])),
            properties: Default::default(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![IoConnection {
                output: "OnTrigger".to_owned(),
                target: "door".to_owned(),
                input: "Open".to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            }],
        }])
        .unwrap();
    let ent_id = sum.created_ids[0].clone();
    sess.set_selection(vec![ent_id.clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::OpenIoEditor));
    h.run_steps(2);

    // Free-text Output/Target/Input work even for custom ports and `!caller`
    type_into_input(&mut h, "Output new", "OnUser1");
    type_into_input(&mut h, "Target new", "!caller");
    type_into_input(&mut h, "Input new", "Disable");
    h.run_steps(1);

    // Corrupt existing draft row #1 delay -> clicking `+ Add new` must NOT discard edits or commit
    h.state_mut().0.ui_state.studio_42b.io_drafts[0].delay_text = "abc".to_owned();
    h.run_steps(1);
    h.get_by_label("+ Add new").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ent = sess.map().entities.iter().find(|e| e.id == ent_id).unwrap();
        assert_eq!(ent.connections.len(), 1, "invalid draft must block + Add");
    }
    assert_eq!(
        h.state().0.ui_state.studio_42b.new_io_row.output,
        "OnUser1",
        "new row should stay populated when blocked"
    );

    // Fix draft row #1 -> clicking `+ Add new` commits both cleanly
    h.state_mut().0.ui_state.studio_42b.io_drafts[0].delay_text = "0.25".to_owned();
    h.run_steps(1);
    h.get_by_label("+ Add new").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let ent = sess.map().entities.iter().find(|e| e.id == ent_id).unwrap();
        assert_eq!(ent.connections.len(), 2);
        assert_eq!(ent.connections[0].delay, 0.25);
        assert_eq!(ent.connections[1].output, "OnUser1");
        assert_eq!(ent.connections[1].target, "!caller");
        assert_eq!(ent.connections[1].input, "Disable");
    }
}

#[test]
fn visgroups_remove_button_detaches_selection_from_user_visgroup() {
    let mut sess = Session::new_in_memory();
    let sum = sess
        .apply(&[Command::Object {
            name: Some("lamp".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
            properties: Default::default(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap();
    let ent_id = sum.created_ids[0].clone();
    sess.set_selection(vec![ent_id.clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.state_mut().0.ui_state.dock_tab = DockTab::Scene;
    h.state_mut().0.ui_state.studio_42b.scene_sub_tab = SceneSubTab::Visgroups;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::Action42b(UiAction42b::CreateVisgroup {
            name: "Trim".to_owned(),
        }));
    h.run_steps(2);

    h.get_by_label("Assign selection to Trim").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert_eq!(sess.map().entities[0].visgroup_ids.len(), 1);
    }

    h.get_by_label("Remove selection from Trim").click();
    h.run_steps(2);
    {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        assert!(sess.map().entities[0].visgroup_ids.is_empty());
    }
}
