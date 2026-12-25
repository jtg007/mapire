//! First start, settings sheet, folder choice, and settings that survive a restart.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::settings_state::SettingsFolder;
use omni_app::gui::workspace_host::StudioHost;
use omni_app::gui::{DockTab, KeymapProfile, Lang, UiAction};
use omni_mcp::LocalSessionBackend;
use omni_session::{Session, ToolStatus, UserSettings};

fn new_host() -> StudioHost {
    let backend = Arc::new(LocalSessionBackend::new(Session::new_in_memory()));
    StudioHost::new(backend, Lang::En)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("omni_first_start_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn harness(host: StudioHost) -> Harness<'static, StudioHost> {
    Harness::builder()
        .with_size(egui::vec2(1280.0, 720.0))
        .build_ui_state(
            |ui, h: &mut StudioHost| {
                let metrics = h.draw_ui(ui, None);
                assert!(metrics.fixed_rest_controls <= 25);
            },
            host,
        )
}

fn wait_for_search(host: &mut StudioHost) {
    let start = Instant::now();
    while host.has_pending_background_work() && start.elapsed() < Duration::from_secs(60) {
        host.poll_external_updates();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!host.ui_state.settings.searching, "tool search must finish");
}

fn stored(path: &Path) -> UserSettings {
    UserSettings::load(path).0
}

fn fake_empires(root: &Path) -> PathBuf {
    let game = root.join("steamapps/common/Empires/empires");
    std::fs::create_dir_all(&game).unwrap();
    std::fs::write(
        game.join("gameinfo.txt"),
        "\"GameInfo\"\n{\n\tgame\t\"Empires\"\n}\n",
    )
    .unwrap();
    game
}

#[test]
fn first_start_asks_once_and_everything_survives_a_restart() {
    let dir = temp_dir("restart");
    let path = dir.join("settings.json");
    let mut host = new_host();
    host.attach_user_settings(Some(path.clone()), &UserSettings::default(), Some(Lang::De));
    wait_for_search(&mut host);
    host.ui_state.settings.tools = Some(ToolStatus::default());
    assert!(!path.exists(), "a plain start must not write settings");

    let mut h = harness(host);
    h.run_steps(2);
    assert!(h.query_by_label("Empires-Ordner wählen").is_some());
    assert!(h.query_by_label("Kommst du von Hammer?").is_some());
    h.get_by_label("Ja, Hammer-Tasten nehmen").click();
    h.run_steps(2);
    assert!(h.query_by_label("Kommst du von Hammer?").is_none());
    assert_eq!(stored(&path).keymap.as_deref(), Some("hammer"));
    assert_eq!(stored(&path).lang, None, "--lang must not be stored");

    // Play without Empires explains the problem and opens the settings instead of failing.
    h.state_mut().execute_ui_action(UiAction::Play);
    h.run_steps(2);
    assert!(h.state().ui_state.settings.open);
    assert!(!h.state().ui_state.compile_running);
    assert!(h.query_by_label("Einstellungen").is_some());

    // Language and expert mode changed in the sheet are stored.
    h.get_by_label("English").click();
    h.run_steps(2);
    h.get_by_label("Show expert tools in the World tab").click();
    h.run_steps(2);
    h.state_mut().poll_external_updates();
    let saved = stored(&path);
    assert_eq!(saved.lang.as_deref(), Some("en"));
    assert!(saved.show_advanced);

    // A new window starts with all of it and does not ask again.
    let mut next = new_host();
    next.attach_user_settings(Some(path), &saved, None);
    assert_eq!(next.ui_state.lang, Lang::En);
    assert_eq!(
        next.ui_state.studio_43a.keymap_profile,
        KeymapProfile::Hammer
    );
    assert!(next.ui_state.settings.keymap_chosen);
    assert!(next.ui_state.settings.show_advanced);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn picked_folders_are_checked_corrected_and_stored() {
    let dir = temp_dir("folders");
    let path = dir.join("settings.json");
    let game = fake_empires(&dir);
    let tools = dir.join("tools++");
    std::fs::create_dir_all(tools.join("bin")).unwrap();
    std::fs::write(tools.join("bin/vbsp++.exe"), b"MZ").unwrap();

    let mut host = new_host();
    host.attach_user_settings(Some(path.clone()), &UserSettings::default(), None);
    wait_for_search(&mut host);

    host.apply_picked_folder(SettingsFolder::Game, &tools);
    assert!(host.ui_state.settings.notice.is_some());
    assert_eq!(stored(&path).game_dir, None, "wrong folder is never stored");

    // The Steam library folder is good enough: Omni finds the game inside it.
    host.apply_picked_folder(SettingsFolder::Game, &dir);
    assert_eq!(stored(&path).game_dir.as_deref(), Some(game.as_path()));
    assert!(host.ui_state.settings.notice.is_none());
    wait_for_search(&mut host);
    let status = host.ui_state.settings.tools.clone().unwrap();
    assert_eq!(status.game_dir.as_deref(), Some(game.as_path()));

    host.apply_picked_folder(SettingsFolder::Compiler, &game);
    assert!(host.ui_state.settings.notice.is_some());
    host.apply_picked_folder(SettingsFolder::Compiler, &tools);
    assert_eq!(
        stored(&path).compiler_dir.as_deref(),
        Some(tools.join("bin").as_path())
    );
    wait_for_search(&mut host);
    UserSettings::default().apply_paths();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opened_and_saved_maps_appear_in_the_project_menu() {
    let dir = temp_dir("recent");
    let project = dir.join("emp_recent.mapire");
    let mut host = new_host();
    host.save_project_to_path(project.clone());
    assert_eq!(host.ui_state.settings.recent_files, vec![project]);
    let mut h = harness(host);
    h.run_steps(2);
    h.get_by_label("Project").click();
    h.run_steps(2);
    assert!(h.query_by_label("emp_recent.mapire").is_some());
    h.get_by_label("Settings").click();
    h.run_steps(4);
    assert!(h.query_by_label("Choose compiler folder").is_some());
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn optional_first_start_snapshots() {
    let Ok(out_dir) = std::env::var("OMNI_WRITE_DOCK_QA") else {
        return;
    };
    let dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&dir).expect("create QA dir");
    for name in [
        "first_start",
        "settings",
        "project_menu",
        "world_tab",
        "world_tab_advanced",
        "keys",
        "map_properties",
    ] {
        let mut host = new_host();
        host.ui_state.lang = Lang::De;
        host.ui_state.settings.tools = Some(ToolStatus::default());
        host.ui_state.settings.recent_files = vec![
            PathBuf::from("maps/emp_canyon.vmf"),
            PathBuf::from("maps/emp_insel.mapire"),
        ];
        match name {
            "first_start" => host.ui_state.settings.keymap_chosen = false,
            "settings" => host.ui_state.settings.open = true,
            "project_menu" => host.ui_state.show_project_popover = true,
            "keys" => host.ui_state.show_cheatsheet = true,
            "map_properties" => {
                let session = host.backend().session();
                *session.lock().unwrap() = Session::new_empires_starter().expect("starter");
                host.execute_ui_action(UiAction::ToggleMapProperties);
            }
            _ => {
                host.ui_state.dock_tab = DockTab::World;
                host.ui_state.settings.show_advanced = name == "world_tab_advanced";
            }
        }
        let mut h = Harness::builder()
            .with_size(egui::vec2(
                1280.0,
                if name == "world_tab_advanced" {
                    1400.0
                } else {
                    720.0
                },
            ))
            .wgpu()
            .build_ui_state(
                |ui, h: &mut StudioHost| {
                    h.draw_ui(ui, None);
                },
                host,
            );
        h.run_steps(4);
        let img = h.render().expect("render first start snapshot");
        let png = omni_view::encode_rgba_png(img.width(), img.height(), img.as_raw())
            .expect("encode png");
        std::fs::write(dir.join(format!("start_{name}.png")), png).expect("write snapshot");
    }
}
