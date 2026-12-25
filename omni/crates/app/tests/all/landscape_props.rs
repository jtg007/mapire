//! Amounts and models of everything that the landscape generator places.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::{Lang, StudioHost};
use omni_mcp::LocalSessionBackend;
use omni_session::{
    Entity, PropAmount, Session, StarterGround, StarterOptions, global_asset_catalog,
};

type Window = Harness<'static, StudioHost>;

fn window(lang: Lang) -> Window {
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .wgpu()
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                let metrics = h.draw_ui(ui, None);
                assert!(metrics.fixed_rest_controls <= 25);
            },
            StudioHost::new(backend, lang),
        )
}

fn click(h: &mut Window, label: &str) {
    h.get_by_label(label).click();
    h.run_steps(2);
}

/// Waits for the worker that draws the pictures and saves what the user sees.
fn picture(h: &mut Window, name: &str) {
    let Some(dir) = std::env::var_os("OMNI_WRITE_DOCK_QA") else {
        return;
    };
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
        h.run_steps(1);
    }
    let image = h.render().expect("picture");
    let png = omni_view::encode_rgba_png(image.width(), image.height(), image.as_raw());
    std::fs::write(Path::new(&dir).join(name), png.expect("png")).expect("write");
}

fn uses(entity: &Entity, part: &str) -> bool {
    let mut models = entity.properties.iter().filter(|(k, _)| *k == "model");
    models.any(|(_, m)| m.contains(part))
}

fn props(h: &Window, part: &str) -> usize {
    let session = h.state().backend().session();
    let session = session.lock().unwrap();
    let entities = session.map().entities.iter();
    entities.filter(|e| uses(e, part)).count()
}

#[test]
fn landscape_places_only_what_was_chosen() {
    let _ = global_asset_catalog();
    let mut h = window(Lang::De);
    h.state_mut().ui_state.terrain_sculpt.landscape.open = true;
    h.run_steps(2);
    // The sea has one more row; the button below must still be in the window.
    click(&mut h, "Küste");
    picture(&mut h, "landscape_de.png");
    h.get_by_label("Strand: Normal");
    for button in h.get_all_by_label("Landschaft einfügen") {
        assert!(button.rect().bottom() < 700.0, "{:?}", button.rect());
    }
    click(&mut h, "Hochland");

    click(&mut h, "Büsche: Keine");
    click(&mut h, "Felsen: Wenige");
    click(&mut h, "Bäume: Modelle auswählen");
    picture(&mut h, "models_trees_de.png");
    // Away with everything usual, then palms: they do not belong to the highlands.
    let usual = [
        "Tanne",
        "Tanne, schmal",
        "Tanne, groß",
        "Kiefer",
        "Kiefer, groß",
        "Pappel",
        "Laubbaum",
    ];
    for name in usual {
        click(&mut h, name);
    }
    let trees = &h.state().ui_state.terrain_sculpt.landscape.props.trees;
    assert_eq!(trees.amount, PropAmount::None, "nothing chosen means none");
    click(&mut h, "Palme");
    let trees = &h.state().ui_state.terrain_sculpt.landscape.props.trees;
    assert_eq!(trees.amount, PropAmount::Normal);
    assert_eq!(trees.models.len(), 1);
    click(&mut h, "Fertig");
    picture(&mut h, "landscape_own_de.png");

    let insert = h.get_all_by_label("Landschaft einfügen");
    let lowest = insert.max_by(|a, b| a.rect().top().total_cmp(&b.rect().top()));
    lowest.expect("button").click();
    h.run_steps(3);
    assert!(props(&h, "palm01a") > 10, "{}", props(&h, "palm01a"));
    assert_eq!(props(&h, "rappe_"), 0);
    assert_eq!(props(&h, "bush"), 0);
}

#[test]
fn escape_leads_from_the_models_back_to_the_settings() {
    let mut h = window(Lang::En);
    let sheet = &mut h.state_mut().ui_state.starter;
    sheet.open = true;
    sheet.select(Some(StarterGround::ALL[5]));
    h.run_steps(12);
    picture(&mut h, "starter_en.png");
    click(&mut h, "Rocks: Choose models");
    picture(&mut h, "models_rocks_en.png");
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(h.state().ui_state.starter.open);
    assert!(h.state().ui_state.starter.choosing.is_none());
    h.get_by_label("Create map");
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!h.state().ui_state.starter.open);
}

#[test]
fn starting_maps_follow_the_amounts() {
    let count = |spec: &str, part: &str| {
        let options = StarterOptions::parse(spec).expect("spec");
        let session = Session::new_from_starter(&options).expect("map");
        let entities = session.map().entities.iter();
        entities.filter(|e| uses(e, part)).count()
    };
    let normal = count("highlands:small", "/trees/");
    let few = count("highlands:small:trees=few", "/trees/");
    let many = count("highlands:small:trees=many", "/trees/");
    assert!(few * 2 < normal && normal < many, "{few} {normal} {many}");
    assert!(few > 0);
    assert_eq!(count("highlands:small:props=none", "props_foliage"), 0);
    assert!(count("highlands:small:trees=none", "bush") > 0);
    assert!(StarterOptions::parse("highlands:trees=lots").is_err());
}
