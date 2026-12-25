//! Targeted regression tests for `auditor-42a` findings in `omni-app`:
//! - Hex color input retains typed characters and commits `#FF8800` on `lost_focus()`.
//! - Focusing & blurring an unset single-entity Essential field emits 0 Undo steps.
//! - Toggling `"With env_sprite glow"` updates the dynamic-light preview I/O count live.
//! - Mixed block + entity selection notes `"+ 1 block"` in Batch Inspector.
//! - `OpenEntityReport` keeps Entity Report open even when clicked again (Guardian).
//! - Case-insensitive FGD deduplication avoids duplicate rows in `All Properties (FGD)`.

use std::sync::Arc;

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use omni_app::gui::{Lang, StudioHost, UiAction, UiFrameMetrics};
use omni_mcp::LocalSessionBackend;
use omni_session::{BlockSpec, Command, IoConnection, PositionSpec, Session};

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(session: Session, lang: Lang) -> Harness<'static, HostState> {
    let host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_42a_se",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

fn find_label_or_value(h: &Harness<'_, HostState>, text: &str) -> bool {
    h.query_by_label(text).is_some()
        || h.query_all_by_role(Role::Label).any(|n| {
            let ak = n.accesskit_node();
            ak.label().as_deref() == Some(text) || ak.value().as_deref() == Some(text)
        })
}

fn entity_prop(h: &Harness<'_, HostState>, id: &str, key: &str) -> Option<String> {
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    sess.map()
        .entities
        .iter()
        .find(|e| e.id == id)
        .and_then(|e| e.properties.get(key).cloned())
}

fn undo_count(h: &Harness<'_, HostState>) -> usize {
    h.state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .history()
        .undo_len()
}

#[test]
fn hex_color_typing_commits_on_lost_focus() {
    let mut sess = Session::new_in_memory();
    let light_id = sess
        .apply(&[Command::Object {
            name: Some("lamp".to_owned()),
            classname: "light".to_owned(),
            origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
            properties: [("_light".to_owned(), "255 255 255 300".to_owned())]
                .into_iter()
                .collect(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.set_selection(vec![light_id.clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    let initial_undo = undo_count(&h);

    h.query_all_by_label("_light color")
        .next()
        .expect("_light color swatch")
        .click();
    h.run_steps(2);

    let hex_input = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some("Hex"))
        .expect("Hex input");
    hex_input.focus();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.key_press(egui::Key::Backspace);
    h.run_steps(1);
    h.query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some("Hex"))
        .unwrap()
        .type_text("#FF8800");
    h.run_steps(1);
    h.key_press(egui::Key::Enter);
    h.run_steps(2);

    assert_eq!(
        entity_prop(&h, &light_id, "_light").as_deref(),
        Some("255 136 0 300")
    );
    assert_eq!(undo_count(&h), initial_undo + 1);
}

#[test]
fn focusing_and_blurring_unset_essential_field_emits_zero_undo_steps() {
    let mut sess = Session::new_in_memory();
    let cap_id = sess
        .apply(&[Command::Object {
            name: Some("cap_a".to_owned()),
            classname: "emp_cap_point".to_owned(),
            origin: Some(PositionSpec::Absolute([0.0, 0.0, 0.0])),
            properties: Default::default(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.set_selection(vec![cap_id.clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    let initial_undo = undo_count(&h);

    let first_input = h
        .query_all_by_role(Role::TextInput)
        .find(|n| {
            let lbl = n.accesskit_node().label().unwrap_or_default();
            lbl != "Search" && !lbl.contains("Search")
        })
        .expect("unset essential TextInput");
    first_input.focus();
    h.run_steps(1);
    h.key_press(egui::Key::Tab);
    h.run_steps(2);

    assert_eq!(undo_count(&h), initial_undo);
    assert!(
        h.state()
            .0
            .backend()
            .session()
            .lock()
            .unwrap()
            .map()
            .entities
            .iter()
            .find(|e| e.id == cap_id)
            .unwrap()
            .properties
            .keys()
            .all(|k| k == "origin")
    );
}

#[test]
fn dynamic_light_preview_tracks_glow_checkbox_live() {
    let mut sess = Session::new_in_memory();
    let dyn_id = sess
        .apply(&[Command::Object {
            name: Some("dyn_lamp".to_owned()),
            classname: "light_dynamic".to_owned(),
            origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
            properties: [("targetname".to_owned(), "dyn_lamp".to_owned())]
                .into_iter()
                .collect(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.apply(&[Command::Object {
        name: Some("trig".to_owned()),
        classname: "trigger_multiple".to_owned(),
        origin: Some(PositionSpec::Absolute([0.0, 0.0, 0.0])),
        properties: Default::default(),
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: vec![IoConnection {
            output: "OnStartTouch".to_owned(),
            target: "dyn_lamp".to_owned(),
            input: "TurnOff".to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        }],
    }])
    .unwrap();

    let mut h = make_harness(sess, Lang::En);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::PromptDynamicLightConvert(vec![dyn_id]));
    h.run_steps(4);
    assert!(find_label_or_value(
        &h,
        "1 light(s) and 1 I/O connection(s) will be rewritten in 1 undo step."
    ));

    h.get_by_label("With env_sprite glow").click();
    h.run_steps(3);
    assert!(find_label_or_value(
        &h,
        "1 light(s) and 0 I/O connection(s) will be rewritten in 1 undo step."
    ));
}

#[test]
fn mixed_block_entity_subtitle_open_report_and_case_insensitive_props() {
    let mut sess = Session::new_in_memory();
    let blk_id = sess
        .apply(&[Command::Block {
            name: Some("b1".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::Absolute([0.0, 0.0, 0.0]),
                size: [64.0, 64.0, 64.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        }])
        .unwrap()
        .created_ids[0]
        .clone();
    let e_ids = sess
        .apply(&[
            Command::Object {
                name: Some("r1".to_owned()),
                classname: "emp_eng_restrict".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 0.0])),
                properties: [("restrictnf".to_owned(), "2".to_owned())]
                    .into_iter()
                    .collect(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("r2".to_owned()),
                classname: "emp_eng_restrict".to_owned(),
                origin: Some(PositionSpec::Absolute([64.0, 0.0, 0.0])),
                properties: [("restrictNF".to_owned(), "2".to_owned())]
                    .into_iter()
                    .collect(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap()
        .created_ids;
    sess.set_selection(vec![blk_id, e_ids[0].clone(), e_ids[1].clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    assert!(find_label_or_value(&h, "2 x emp_eng_restrict + 1 block"));

    // OpenEntityReport must never close an already-open Entity Report.
    h.state_mut()
        .0
        .execute_ui_action(UiAction::OpenEntityReport);
    assert!(h.state().0.ui_state.inspector_42a.entity_report_open);
    h.state_mut()
        .0
        .execute_ui_action(UiAction::OpenEntityReport);
    assert!(h.state().0.ui_state.inspector_42a.entity_report_open);

    // Case-insensitive deduplication: `restrictnf` & `restrictNF` merge into 1 row.
    h.state_mut()
        .0
        .execute_ui_action(UiAction::ToggleEntityReport);
    h.state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![e_ids[0].clone()]);
    h.state_mut().0.ui_state.inspector_open_props = true;
    h.run_steps(3);
    let nf_rows = h
        .query_all_by_role(Role::Label)
        .filter(|n| {
            n.accesskit_node()
                .value()
                .is_some_and(|v| v.eq_ignore_ascii_case("restrictnf"))
        })
        .count();
    assert_eq!(nf_rows, 1, "expected 1 deduplicated restrictNF row");
}

#[test]
fn right_inspector_never_overflows_316px_and_guardian_closes_for_prompt_and_choices_show_default_label()
 {
    let mut sess = Session::new_in_memory();
    let dyn_ids = sess
        .apply(&[
            Command::Object {
                name: Some("dyn_a".to_owned()),
                classname: "light_dynamic".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
                properties: [
                    (
                        "targetname".to_owned(),
                        "dyn_a_very_long_targetname".to_owned(),
                    ),
                    ("_light".to_owned(), "255 200 100 300".to_owned()),
                ]
                .into_iter()
                .collect(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("dyn_b".to_owned()),
                classname: "light_dynamic".to_owned(),
                origin: Some(PositionSpec::Absolute([64.0, 0.0, 64.0])),
                properties: [
                    ("targetname".to_owned(), "dyn_b".to_owned()),
                    ("_light".to_owned(), "255 150 50 400".to_owned()),
                ]
                .into_iter()
                .collect(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
            Command::Object {
                name: Some("cap_default".to_owned()),
                classname: "emp_cap_point".to_owned(),
                origin: Some(PositionSpec::Absolute([128.0, 0.0, 0.0])),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap()
        .created_ids;

    // 1. Single `light_dynamic` with color swatch + All Properties open at 1280x720.
    sess.set_selection(vec![dyn_ids[0].clone()]);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, (host, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_42a_ovf",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = host.draw_ui(ui, Some(handle.id()));
            },
            (
                StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::De),
                None,
                UiFrameMetrics::default(),
            ),
        );
    h.state_mut().0.ui_state.inspector_open_props = true;
    h.run_steps(3);
    let clicked_swatch = if let Some(swatch) = h.query_all_by_label("_light color").next() {
        swatch.click();
        true
    } else {
        false
    };
    if clicked_swatch {
        h.run_steps(2);
    }
    let min_x_single = h
        .query_all_by_role(Role::Button)
        .filter(|n| n.rect().max.x > 1200.0 && n.rect().min.y > 40.0 && n.rect().max.y < 690.0)
        .map(|n| n.rect().min.x)
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_x_single >= 958.0,
        "single light_dynamic inspector overflowed left: min_x={min_x_single}"
    );

    // 2. Batch Inspector with 2x `light_dynamic` + All Properties open at 1280x720.
    h.state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![dyn_ids[0].clone(), dyn_ids[1].clone()]);
    h.run_steps(3);
    let min_x_batch = h
        .query_all_by_role(Role::Button)
        .filter(|n| n.rect().max.x > 1200.0 && n.rect().min.y > 40.0 && n.rect().max.y < 690.0)
        .map(|n| n.rect().min.x)
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_x_batch >= 958.0,
        "batch inspector overflowed left: min_x={min_x_batch}"
    );

    // 3. Guardian popover closes when PromptDynamicLightConvert or OpenEntityReport runs.
    h.state_mut().0.ui_state.show_guardian_popover = true;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::PromptDynamicLightConvert(vec![
            dyn_ids[0].clone(),
        ]));
    assert!(!h.state().0.ui_state.show_guardian_popover);
    h.state_mut().0.ui_state.show_guardian_popover = true;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::OpenEntityReport);
    assert!(!h.state().0.ui_state.show_guardian_popover);

    // 4. Unset `choices` ComboBox displays formatted label (`"0: No"`), not bare `"0"`.
    h.state_mut().0.ui_state.lang = Lang::En;
    h.state_mut()
        .0
        .execute_ui_action(UiAction::ToggleEntityReport);
    h.state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![dyn_ids[2].clone()]);
    h.run_steps(3);
    assert!(
        h.query_all_by_role(Role::ComboBox)
            .any(|n| { n.accesskit_node().value().is_some_and(|v| v.contains(": ")) }),
        "expected formatted choice label (`value: label`) instead of bare default"
    );
}
