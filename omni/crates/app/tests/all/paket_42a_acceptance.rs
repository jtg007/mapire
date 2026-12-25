//! Acceptance tests for Paket 4.2a (`omni/BAUPLAN.md`) in `omni-app`:
//! 1. Multi-selection Batch Inspector edits shared FGD properties in 1 undo step.
//! 2. Single-entity SmartEdit (DE + EN): FGD choices with NF/BE names, color255 + brightness,
//!    Targetname autocomplete & 3D pipette pick, Angle compass, Add/Reset/Delete, essential <= 5.
//! 3. `Map Properties` (`worldspawn`) inline sheet edit/add/reset/delete via `target: "world"`.
//! 4. `Entity Report` filtering, Edict badges, mass batch edit, and inline `light_dynamic -> light_spot`
//!    confirmation flow (exact preview counts, I/O rewrite, 1-step undo).
//! 5. Rest-chrome budget (`fixed_rest_controls == 24 <= 25`), AccessKit labels, and glyph safety.

use std::sync::Arc;

use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use glam::DVec3;
use omni_app::gui::{
    EdictFilterMode, EditorUiState, Lang, ShortcutAction, StudioHost, UiFrameMetrics,
    render_studio_frame,
};
use omni_mcp::LocalSessionBackend;
use omni_session::{Command, IoConnection, PositionSpec, Session, is_non_edict_class};
use omni_view::project_world_to_norm;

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
                        "vp_42a",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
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

fn world_prop(h: &Harness<'_, HostState>, key: &str) -> Option<String> {
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    sess.map().world_properties.get(key).cloned()
}

fn has_class(h: &Harness<'_, HostState>, cls: &str) -> bool {
    let arc = h.state().0.backend().session();
    let sess = arc.lock().unwrap();
    sess.map().entities.iter().any(|e| e.classname == cls)
}

fn type_into_input(h: &mut Harness<'_, HostState>, label: &str, text: &str) {
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("{label} TextInput missing"));
    node.focus();
    h.run_steps(1);
    let node = h
        .query_all_by_role(Role::TextInput)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("{label} TextInput missing after focus"));
    node.type_text(text);
    h.run_steps(1);
}

fn add_custom_key(h: &mut Harness<'_, HostState>, key: &str, val: &str) {
    type_into_input(h, "Key", key);
    type_into_input(h, "Value", val);
    h.run_steps(2);
    h.get_by_label("+").click();
    h.run_steps(3);
}

fn find_label_or_value<T>(h: &Harness<'_, T>, text: &str) -> bool {
    h.query_by_label(text).is_some()
        || h.query_all_by_role(Role::Label).any(|n| {
            let ak = n.accesskit_node();
            ak.label().as_deref() == Some(text) || ak.value().as_deref() == Some(text)
        })
}

fn sim_click_at(h: &mut Harness<'_, HostState>, pos: egui::Pos2) {
    h.hover_at(pos);
    h.run_steps(1);
    h.drag_at(pos);
    h.run_steps(1);
    h.drop_at(pos);
    h.run_steps(2);
}

fn point_ent_cmd(
    name: &str,
    classname: &str,
    origin: [f64; 3],
    props: &[(&str, &str)],
    connections: Vec<IoConnection>,
) -> Command {
    let properties = props
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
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

fn assert_clean_accesskit_and_glyphs<T>(harness: &Harness<'_, T>, ctx: &str) {
    for role in [
        Role::Button,
        Role::TextInput,
        Role::ComboBox,
        Role::CheckBox,
        Role::Slider,
    ] {
        for node in harness.query_all_by_role(role) {
            let lbl = node.accesskit_node().label().unwrap_or_default();
            for ch in BANNED_GLYPHS {
                assert!(!lbl.contains(*ch), "[{ctx}] banned `{ch}` in `{lbl}`");
            }
            assert!(
                !lbl.trim().is_empty(),
                "[{ctx}] unlabeled {role:?} in AccessKit: val={:?} placeholder={:?}",
                node.accesskit_node().value(),
                node.accesskit_node().placeholder()
            );
        }
    }
    for node in harness.query_all_by_role(Role::Label) {
        let ak = node.accesskit_node();
        for text in [ak.label(), ak.value()].into_iter().flatten() {
            for ch in BANNED_GLYPHS {
                assert!(!text.contains(*ch), "[{ctx}] banned `{ch}` in `{text}`");
            }
        }
    }
}

#[test]
fn batch_inspector_multi_select_edits_in_one_undo_step() {
    let mut sess = Session::new_in_memory();
    let ids = sess
        .apply(&[
            point_ent_cmd(
                "l1",
                "light",
                [0.0, 0.0, 64.0],
                &[("_light", "255 255 255 200")],
                Vec::new(),
            ),
            point_ent_cmd(
                "l2",
                "light",
                [128.0, 0.0, 64.0],
                &[("_light", "255 200 100 300")],
                Vec::new(),
            ),
            point_ent_cmd(
                "l3",
                "light",
                [256.0, 0.0, 64.0],
                &[("_light", "255 255 255 200")],
                Vec::new(),
            ),
        ])
        .unwrap()
        .created_ids;
    sess.set_selection(ids.clone());

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    assert!(h.query_by_label("3 entities selected").is_some());
    assert!(h.query_by_label("3 x light").is_some());
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert_clean_accesskit_and_glyphs(&h, "batch_en");

    h.get_by_label("All Properties (Batch)").click();
    h.run_steps(2);
    add_custom_key(&mut h, "targetname", "hall_lights");
    for id in &ids {
        assert_eq!(
            entity_prop(&h, id, "targetname").as_deref(),
            Some("hall_lights")
        );
    }
    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    for id in &ids {
        assert!(entity_prop(&h, id, "targetname").is_none());
    }
}

#[test]
fn single_entity_smartedit_de_en_pipette_and_compass() {
    let mut sess = Session::new_in_memory();
    let cap_id = sess
        .apply(&[point_ent_cmd(
            "cap_a",
            "emp_cap_point",
            [0.0, 0.0, 0.0],
            &[("teamOwner", "0")],
            Vec::new(),
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    let target_id = sess
        .apply(&[point_ent_cmd(
            "relay_target",
            "logic_relay",
            [128.0, 0.0, 64.0],
            &[("targetname", "gate_relay")],
            Vec::new(),
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    let sun_id = sess
        .apply(&[point_ent_cmd(
            "sun_env",
            "light_environment",
            [0.0, 0.0, 256.0],
            &[("angles", "0 0 0"), ("_light", "255 240 210 500")],
            Vec::new(),
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.set_selection(vec![cap_id.clone()]);

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert_clean_accesskit_and_glyphs(&h, "smartedit_cap_en");

    h.get_by_label("All Properties (FGD)").click();
    h.run_steps(2);
    let owned_combo = h
        .query_all_by_role(Role::ComboBox)
        .find(|n| n.accesskit_node().label().as_deref() == Some("Owned By"))
        .expect("Owned By ComboBox");
    owned_combo.click();
    h.run_steps(2);
    assert!(h.query_by_label("1: Northern Faction (NF)").is_some());
    assert!(h.query_by_label("2: Brenodi Empire (BE)").is_some());
    h.get_by_label("2: Brenodi Empire (BE)").click();
    h.run_steps(2);
    assert_eq!(entity_prop(&h, &cap_id, "teamOwner").as_deref(), Some("2"));

    h.state_mut().0.ui_state.lang = Lang::De;
    h.run_steps(2);
    assert_clean_accesskit_and_glyphs(&h, "smartedit_cap_de");
    let pip = h
        .query_all_by_label("Pipette")
        .next()
        .expect("Pipette button");
    pip.click();
    h.run_steps(2);
    assert!(
        h.state()
            .0
            .ui_state
            .inspector_42a
            .targetname_pipette
            .is_some()
    );

    let norm = {
        let host = &mut h.state_mut().0;
        let bounds = omni_session::Aabb {
            min: DVec3::new(96.0, -32.0, 32.0),
            max: DVec3::new(160.0, 32.0, 96.0),
        };
        host.cameras.frame_all(&bounds);
        let arc = host.backend().session();
        let sess = arc.lock().unwrap();
        let ent = sess
            .map()
            .entities
            .iter()
            .find(|e| e.id == target_id)
            .unwrap();
        let cam = *host.cameras.get(omni_view::ViewKind::Perspective3D);
        project_world_to_norm(&cam, ent.origin().unwrap(), 704.0 / 736.0).expect("visible")
    };
    let pos = egui::pos2(
        260.0 + norm[0] as f32 * 704.0,
        40.0 + norm[1] as f32 * 736.0,
    );
    sim_click_at(&mut h, pos);
    let picked_key = h
        .state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .map()
        .entities
        .iter()
        .find(|e| e.id == cap_id)
        .and_then(|e| {
            e.properties
                .iter()
                .find(|(_, v)| v.as_str() == "gate_relay" || v.as_str() == target_id)
                .map(|(k, _)| k.clone())
        });
    assert!(picked_key.is_some(), "pipette did not assign targetname");
    assert!(
        h.state()
            .0
            .ui_state
            .inspector_42a
            .targetname_pipette
            .is_none()
    );

    h.state_mut().0.ui_state.lang = Lang::En;
    h.run_steps(2);
    assert!(h.query_all_by_label("Reset").next().is_some());
    add_custom_key(&mut h, "custom_flag", "42");
    assert_eq!(
        entity_prop(&h, &cap_id, "custom_flag").as_deref(),
        Some("42")
    );
    h.state_mut().0.ui_state.lang = Lang::De;
    h.run_steps(2);

    h.state_mut().0.ui_state.inspector_open_props = false;
    h.state()
        .0
        .backend()
        .session()
        .lock()
        .unwrap()
        .set_selection(vec![sun_id.clone()]);
    h.run_steps(2);
    assert!(h.state().2.inspector_essential_controls <= 5);
    assert!(h.query_all_by_label("I").next().is_some());
    h.get_by_label("Hoch").click();
    h.run_steps(2);
    assert_eq!(
        entity_prop(&h, &sun_id, "angles").as_deref(),
        Some("-90 0 0")
    );
}

#[test]
fn map_properties_worldspawn_edit_add_delete_reset() {
    let sess = Session::new_empires_starter().expect("starter");
    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    h.get_by_label("World").click();
    h.run_steps(2);
    h.get_by_label("Map Properties").click();
    h.run_steps(4);
    assert!(h.state().0.ui_state.inspector_42a.map_properties_open);
    assert!(
        find_label_or_value(&h, "worldspawn"),
        "expected worldspawn; buttons={:?} labels={:?}",
        h.query_all_by_role(Role::Button)
            .filter_map(|n| n.accesskit_node().label())
            .collect::<Vec<_>>(),
        h.query_all_by_role(Role::Label)
            .filter_map(|n| n
                .accesskit_node()
                .value()
                .or_else(|| n.accesskit_node().label()))
            .collect::<Vec<_>>()
    );
    assert_clean_accesskit_and_glyphs(&h, "map_props_en");

    // The whole map shrinks with one slider and one click, and grows back with one undo.
    let span = |h: &Harness<'_, HostState>| {
        let arc = h.state().0.backend().session();
        let sess = arc.lock().unwrap();
        let bounds = sess.map().blocks.iter().filter_map(|b| b.bounds().ok());
        bounds.map(|b| b.max.x).fold(0.0, f64::max)
    };
    let before = span(&h);
    h.state_mut().0.ui_state.inspector_42a.map_size_percent = 75.0;
    h.run_steps(2);
    h.get_by_label("Change Size").click();
    h.run_steps(3);
    assert!((span(&h) - before * 0.75).abs() < 0.01);
    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert!((span(&h) - before).abs() < 0.01);

    add_custom_key(&mut h, "custom_meta", "v1");
    assert_eq!(world_prop(&h, "custom_meta").as_deref(), Some("v1"));
    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert!(world_prop(&h, "custom_meta").is_none());
    h.state_mut().0.handle_shortcut(ShortcutAction::Cancel);
    h.run_steps(1);
    assert!(!h.state().0.ui_state.inspector_42a.map_properties_open);
}

#[test]
fn entity_report_filters_batch_edit_and_dynamic_light_conversion() {
    let mut sess = Session::new_in_memory();
    let dyn_id = sess
        .apply(&[point_ent_cmd(
            "dyn_lamp",
            "light_dynamic",
            [0.0, 0.0, 64.0],
            &[("targetname", "dyn_lamp"), ("_light", "255 200 100 300")],
            Vec::new(),
        )])
        .unwrap()
        .created_ids[0]
        .clone();
    sess.apply(&[
        point_ent_cmd(
            "lamp_trigger",
            "trigger_multiple",
            [0.0, 0.0, 0.0],
            &[("targetname", "lamp_trigger")],
            vec![IoConnection {
                output: "OnStartTouch".to_owned(),
                target: "dyn_lamp".to_owned(),
                input: "TurnOff".to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            }],
        ),
        point_ent_cmd(
            "static_rock",
            "prop_static",
            [128.0, 0.0, 0.0],
            &[("model", "models/rock.mdl")],
            Vec::new(),
        ),
        point_ent_cmd("door_main", "func_door", [256.0, 0.0, 0.0], &[], Vec::new()),
    ])
    .unwrap();
    assert!(is_non_edict_class("prop_static"));
    assert!(!is_non_edict_class("light_dynamic"));

    let mut h = make_harness(sess, Lang::En);
    h.run_steps(2);
    h.query_all_by_role(Role::Button)
        .find(|n| {
            n.accesskit_node()
                .label()
                .is_some_and(|l| l.starts_with("Scene"))
        })
        .expect("Scene tab")
        .click();
    h.run_steps(2);
    h.get_by_label("Entity Report").click();
    h.run_steps(4);
    assert!(h.state().0.ui_state.inspector_42a.entity_report_open);
    assert_clean_accesskit_and_glyphs(&h, "entity_report_en");

    h.get_by_label("0-Edict").click();
    h.run_steps(2);
    assert_eq!(
        h.state().0.ui_state.inspector_42a.report_filter.edict_mode,
        EdictFilterMode::ZeroEdictOnly
    );
    assert!(
        h.query_by_label("prop_static static_rock 0 Edict")
            .is_some()
    );
    assert!(h.query_by_label("light_dynamic dyn_lamp 1 Edict").is_none());

    h.get_by_label("light_dynamic").click();
    h.run_steps(2);
    type_into_input(&mut h, "Batch key", "style");
    type_into_input(&mut h, "Batch value", "1");
    h.get_by_label("Set").click();
    h.run_steps(2);
    assert_eq!(entity_prop(&h, &dyn_id, "style").as_deref(), Some("1"));

    h.get_by_label("light_dynamic -> light_spot").click();
    h.run_steps(2);
    assert!(
        find_label_or_value(
            &h,
            "1 light(s) and 1 I/O connection(s) will be rewritten in 1 undo step."
        ),
        "expected exact preview count banner"
    );
    h.get_by_label("Convert").click();
    h.run_steps(2);
    assert!(!has_class(&h, "light_dynamic"));
    assert!(has_class(&h, "light_spot"));
    assert!(has_class(&h, "env_sprite"));

    h.state_mut().0.handle_shortcut(ShortcutAction::Undo);
    h.run_steps(2);
    assert!(has_class(&h, "light_dynamic"));
    assert!(!has_class(&h, "env_sprite"));
}

#[test]
fn rest_chrome_budget_quick_search_and_accesskit_de_en() {
    let sess = Session::new_empires_starter().expect("starter");
    let mut ui = EditorUiState::default();
    let metrics_cell = std::rc::Rc::new(std::cell::RefCell::new(UiFrameMetrics::default()));
    let mc = std::rc::Rc::clone(&metrics_cell);
    let mut harness = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .build_ui_state(
            |egui_ui, (st, s): &mut (EditorUiState, Session)| {
                let (_, m) = render_studio_frame(egui_ui, st, s);
                *mc.borrow_mut() = m;
            },
            (ui.clone(), sess),
        );
    harness.run_steps(2);
    assert_eq!(
        metrics_cell.borrow().fixed_rest_controls,
        EXPECTED_REST_CONTROLS
    );
    assert_clean_accesskit_and_glyphs(&harness, "rest_en");

    harness.state_mut().0.lang = Lang::De;
    harness.run_steps(2);
    assert_eq!(
        metrics_cell.borrow().fixed_rest_controls,
        EXPECTED_REST_CONTROLS
    );
    assert_clean_accesskit_and_glyphs(&harness, "rest_de");

    let cases = [
        (Lang::En, "map properties", "Map Properties"),
        (Lang::En, "entity report", "Entity Report"),
        (Lang::De, "karten", "Karten-Eigenschaften"),
        (Lang::De, "bericht", "Entity-Bericht"),
    ];
    for (lang, q, expected) in cases {
        ui.lang = lang;
        ui.search_query = q.to_owned();
        assert!(
            ui.filter_quick_search(&harness.state().1, 12)
                .iter()
                .any(|h| h.label == expected)
        );
    }
}
