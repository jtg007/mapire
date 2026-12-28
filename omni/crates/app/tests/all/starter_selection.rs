//! Start map selection: pick a ground, size and sky with preview pictures, then create the map.

use std::path::Path;
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::state::PendingDiscardAction;
use omni_app::gui::workspace_host::StudioHost;
use omni_app::gui::{Lang, UiAction};
use omni_app::{CliAction, parse_args};
use omni_mcp::{FileOp, LocalSessionBackend, McpBackend, ToolRequest};
use omni_session::{BlockSpec, Command, Session, StarterGround, StarterSize};

fn harness(session: Session, lang: Lang, size: egui::Vec2) -> Harness<'static, StudioHost> {
    let backend = Arc::new(LocalSessionBackend::new(session));
    Harness::builder().with_size(size).build_ui_state(
        |ui, h: &mut StudioHost| {
            let metrics = h.draw_ui(ui, None);
            assert!(metrics.fixed_rest_controls <= 25);
        },
        StudioHost::new(backend, lang),
    )
}

const WINDOW: egui::Vec2 = egui::vec2(1280.0, 720.0);

/// One picture per frame, seven grounds.
const ALL_PICTURES: usize = 12;

#[test]
fn choosing_a_landscape_creates_that_map() {
    let mut h = harness(Session::new_in_memory(), Lang::De, WINDOW);
    h.run_steps(2);
    h.get_by_label("Neue Empires-Startkarte").click();
    h.run_steps(ALL_PICTURES);
    assert!(h.state().ui_state.starter.open);
    for ground in [
        "Flache Arena",
        "Hochland",
        "Schlucht",
        "Küste",
        "Inseln",
        "Tafelberg",
        "Bergfestung",
        "Leere Karte",
    ] {
        // The status pill also says "Leere Karte".
        let found = h.query_all_by_label(ground).count();
        assert!(found > 0, "missing tile {ground}");
    }
    h.get_by_label("Inseln").click();
    h.run_steps(ALL_PICTURES);
    assert_eq!(h.state().ui_state.starter.size, StarterSize::Large);
    h.get_by_label_contains("Klein").click();
    h.run_steps(2);
    h.get_by_label("Dämmerung").click();
    h.run_steps(2);
    h.get_by_label("Karte erstellen").click();
    h.run_steps(3);

    let host = h.state();
    assert!(!host.ui_state.starter.open);
    let session = host.backend().session();
    let session = session.lock().unwrap();
    let map = session.map();
    assert!(
        map.blocks
            .iter()
            .any(|b| b.faces.iter().any(|f| f.displacement.is_some())),
        "islands have terrain"
    );
    assert_eq!(session.run_checks().error_count(), 0);
}

#[test]
fn unsaved_edits_are_kept_until_the_user_confirms() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[Command::Block {
            name: Some("mine".to_owned()),
            shape: BlockSpec::Box {
                origin: serde_json::from_value(serde_json::json!([0, 0, 32])).unwrap(),
                size: [64.0; 3],
                material: None,
            },
        }])
        .unwrap();
    let mut h = harness(session, Lang::En, WINDOW);
    h.state_mut().execute_ui_action(UiAction::NewEmpiresStarter);
    h.run_steps(ALL_PICTURES);
    h.get_by_label("Create map").click();
    h.run_steps(2);
    assert!(matches!(
        h.state().ui_state.pending_discard,
        Some(PendingDiscardAction::CreateStarter(_))
    ));
    let blocks = |h: &Harness<'static, StudioHost>| {
        let s = h.state().backend().session();
        s.lock().unwrap().map().blocks.len()
    };
    assert_eq!(blocks(&h), 1, "the user's work must still be there");
    h.state_mut().execute_ui_action(UiAction::ConfirmDiscard);
    h.run_steps(2);
    assert!(blocks(&h) > 1);
}

#[test]
fn escape_closes_the_selection_and_small_windows_keep_the_button_reachable() {
    let mut h = harness(
        Session::new_in_memory(),
        Lang::En,
        egui::vec2(1024.0, 600.0),
    );
    h.state_mut().execute_ui_action(UiAction::NewEmpiresStarter);
    h.run_steps(ALL_PICTURES);
    let rect = h.get_by_label("Create map").rect();
    assert!(rect.bottom() <= 600.0 && rect.right() <= 1024.0, "{rect:?}");
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!h.state().ui_state.starter.open);
}

#[test]
fn command_line_and_agents_can_choose_too() {
    let args = ["edit", "--new-empires=mesa:large:noon:7"];
    let CliAction::Edit(opts) = parse_args(args) else {
        panic!("must start the editor");
    };
    let starter = opts.starter.expect("starter options");
    assert_eq!(starter.ground.slug(), "mesa");
    assert_eq!((starter.size, starter.seed), (StarterSize::Large, 7));
    let bad = ["edit", "--new-empires=moon"];
    assert!(matches!(parse_args(bad), CliAction::UnknownArgument(_)));

    let backend = LocalSessionBackend::new(Session::new_in_memory());
    let file = |starter: &str| ToolRequest::File {
        op: FileOp::NewEmpires,
        path: None,
        starter: Some(starter.to_owned()),
        terrain: None,
    };
    let flat = backend.execute(file("flat")).expect("flat");
    let hills = backend.execute(file("highlands:small")).expect("highlands");
    assert!(hills["blocks"].as_u64() > flat["blocks"].as_u64());
    assert!(backend.execute(file("moon")).is_err());
}

/// `OMNI_WRITE_DOCK_QA=<dir>` writes pictures of the selection in both languages.
#[test]
fn write_pictures_on_request() {
    let Ok(dir) = std::env::var("OMNI_WRITE_DOCK_QA") else {
        return;
    };
    for (lang, name) in [(Lang::De, "starter_de.png"), (Lang::En, "starter_en.png")] {
        let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
        let mut h = Harness::builder().with_size(WINDOW).wgpu().build_ui_state(
            |ui, h: &mut StudioHost| {
                h.draw_ui(ui, None);
            },
            StudioHost::new(backend, lang),
        );
        h.state_mut().execute_ui_action(UiAction::NewEmpiresStarter);
        h.state_mut()
            .ui_state
            .starter
            .select(Some(StarterGround::ALL[1]));
        h.run_steps(ALL_PICTURES);
        let img = h.render().expect("render");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw()).unwrap();
        std::fs::write(Path::new(&dir).join(name), png).unwrap();
    }
}
