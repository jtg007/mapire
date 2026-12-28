//! Loads, applies, and stores user settings on [`StudioHost`]; searches Empires and the map
//! compilers on a worker thread.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use omni_session::{
    ToolStatus, UserSettings, is_compiler_dir, normalize_empires_game_dir, probe_tool_status,
    reload_global_asset_catalog,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::keymap_profiles::KeymapProfile;
use crate::gui::settings_state::{COMPILER_DOWNLOAD_PAGE, SettingsAction, SettingsFolder};
use crate::gui::workspace_host::StudioHost;

/// Settings file, last stored values, and running background jobs of one editor window.
#[derive(Default)]
pub(crate) struct HostSettings {
    /// `None` (tests, headless tools) keeps everything in memory only.
    path: Option<PathBuf>,
    stored: Option<StoredChoices>,
    search: Option<mpsc::Receiver<SearchResult>>,
    picker: Option<mpsc::Receiver<(SettingsFolder, Option<PathBuf>)>>,
}

type StoredChoices = (Lang, KeymapProfile, bool, bool);

struct SearchResult {
    status: ToolStatus,
    assets_reloaded: bool,
}

impl HostSettings {
    pub(crate) fn is_busy(&self) -> bool {
        self.search.is_some() || self.picker.is_some()
    }
}

impl StudioHost {
    /// Applies stored settings to this window and starts the search for Empires.
    /// `forced_lang` is a `--lang` override for this start; it is never written back.
    pub fn attach_user_settings(
        &mut self,
        path: Option<PathBuf>,
        settings: &UserSettings,
        forced_lang: Option<Lang>,
    ) {
        if let Some(lang) = forced_lang.or_else(|| settings.lang.as_deref().and_then(Lang::parse)) {
            self.ui_state.lang = lang;
        }
        let keymap = settings.keymap.as_deref().and_then(KeymapProfile::parse);
        self.ui_state.studio_43a.keymap_profile = keymap.unwrap_or_default();
        let st = &mut self.ui_state.settings;
        st.keymap_chosen = keymap.is_some();
        st.show_advanced = settings.show_advanced;
        st.keep_own_camera = settings.keep_own_camera;
        st.renderer = settings.renderer;
        st.game_dir.clone_from(&settings.game_dir);
        st.compiler_dir.clone_from(&settings.compiler_dir);
        st.recent_files.clone_from(&settings.recent_files);
        st.storage_dir = path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        self.settings.path = path;
        self.settings.stored = Some(self.current_choices());
        settings.apply_paths();
        self.spawn_tool_search(false);
    }

    fn current_choices(&self) -> StoredChoices {
        (
            self.ui_state.lang,
            self.ui_state.studio_43a.keymap_profile,
            self.ui_state.settings.show_advanced,
            self.ui_state.settings.keep_own_camera,
        )
    }

    /// Stores language, keys, and expert mode whenever any part of the UI changed them.
    pub(crate) fn store_changed_choices(&mut self) {
        let now = self.current_choices();
        let Some(before) = self.settings.stored.filter(|before| *before != now) else {
            return;
        };
        self.settings.stored = Some(now);
        let (lang, keymap, show_advanced, keep_own_camera) = now;
        if keymap != before.1 {
            self.ui_state.settings.keymap_chosen = true;
        }
        self.write_settings(|s| {
            if lang != before.0 {
                s.lang = Some(lang.code().to_ascii_lowercase());
            }
            if keymap != before.1 {
                s.keymap = Some(keymap.id().to_owned());
            }
            s.show_advanced = show_advanced;
            s.keep_own_camera = keep_own_camera;
        });
    }

    fn write_settings(&mut self, change: impl FnOnce(&mut UserSettings)) {
        let Some(path) = self.settings.path.clone() else {
            return;
        };
        if let Err(err) = UserSettings::update(&path, change) {
            let prefix = match self.ui_state.lang {
                Lang::De => "Einstellungen nicht gespeichert",
                Lang::En => "Settings not saved",
            };
            self.ui_state.compile_log.push(format!("{prefix}: {err}"));
        }
    }

    /// Puts an opened or saved map on top of the "recent maps" list.
    pub(crate) fn remember_recent_file(&mut self, path: &Path) {
        let full = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let mut list = UserSettings {
            recent_files: std::mem::take(&mut self.ui_state.settings.recent_files),
            ..UserSettings::default()
        };
        list.push_recent(full.clone());
        self.ui_state.settings.recent_files = list.recent_files;
        self.write_settings(|s| s.push_recent(full));
    }

    fn spawn_tool_search(&mut self, reload_assets: bool) {
        let (tx, rx) = mpsc::channel();
        let spawned = thread::Builder::new()
            .name("omni-tool-search".to_owned())
            .spawn(move || {
                let status = probe_tool_status();
                if reload_assets {
                    reload_global_asset_catalog();
                }
                let _ = tx.send(SearchResult {
                    status,
                    assets_reloaded: reload_assets,
                });
            });
        if spawned.is_ok() {
            self.settings.search = Some(rx);
            self.ui_state.settings.searching = true;
        }
    }

    /// Collects finished searches and folder dialogs without blocking the frame loop.
    pub(crate) fn poll_settings(&mut self) -> bool {
        let mut changed = false;
        let picked = self.settings.picker.as_ref().map(mpsc::Receiver::try_recv);
        match picked {
            Some(Ok((folder, selected))) => {
                self.settings.picker = None;
                if let Some(dir) = selected {
                    self.apply_picked_folder(folder, &dir);
                }
                changed = true;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => self.settings.picker = None,
            _ => {}
        }
        let found = self.settings.search.as_ref().map(mpsc::Receiver::try_recv);
        match found {
            Some(Ok(result)) => {
                self.settings.search = None;
                self.ui_state.settings.searching = false;
                self.ui_state.settings.tools = Some(result.status);
                if result.assets_reloaded {
                    self.refresh_after_asset_reload();
                }
                changed = true;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.settings.search = None;
                self.ui_state.settings.searching = false;
                changed = true;
            }
            _ => {}
        }
        self.store_changed_choices();
        changed
    }

    /// Checks and stores a folder picked by the user, then searches again with it.
    pub fn apply_picked_folder(&mut self, folder: SettingsFolder, dir: &Path) {
        let de = self.ui_state.lang == Lang::De;
        let accepted = match folder {
            SettingsFolder::Game => normalize_empires_game_dir(dir),
            SettingsFolder::Compiler => [dir.to_path_buf(), dir.join("bin")]
                .into_iter()
                .find(|d| is_compiler_dir(d)),
        };
        let Some(accepted) = accepted else {
            let why = match (folder, de) {
                (SettingsFolder::Game, true) => {
                    "Das ist kein Empires-Ordner. Er heißt meist „Empires“ und liegt in Steam unter steamapps/common."
                }
                (SettingsFolder::Game, false) => {
                    "This is not an Empires folder. It is usually called \"Empires\" and sits in Steam under steamapps/common."
                }
                (SettingsFolder::Compiler, true) => {
                    "In diesem Ordner liegt kein vbsp oder vbsp++. Bitte den Ordner mit vbsp++.exe wählen."
                }
                (SettingsFolder::Compiler, false) => {
                    "There is no vbsp or vbsp++ in this folder. Please pick the folder with vbsp++.exe."
                }
            };
            self.ui_state.settings.notice = Some(why.to_owned());
            self.ui_state.settings.open = true;
            return;
        };
        self.set_tool_folder(folder, Some(accepted));
    }

    fn set_tool_folder(&mut self, folder: SettingsFolder, dir: Option<PathBuf>) {
        let st = &mut self.ui_state.settings;
        st.notice = None;
        match folder {
            SettingsFolder::Game => st.game_dir.clone_from(&dir),
            SettingsFolder::Compiler => st.compiler_dir.clone_from(&dir),
        }
        UserSettings {
            game_dir: st.game_dir.clone(),
            compiler_dir: st.compiler_dir.clone(),
            ..UserSettings::default()
        }
        .apply_paths();
        self.write_settings(|s| match folder {
            SettingsFolder::Game => s.game_dir = dir,
            SettingsFolder::Compiler => s.compiler_dir = dir,
        });
        self.spawn_tool_search(folder == SettingsFolder::Game);
    }

    fn refresh_after_asset_reload(&mut self) {
        let (materials, entities) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let entities: Vec<String> = sess
                .search_entity_classes("", 64)
                .into_iter()
                .map(|c| c.classname)
                .collect();
            (sess.search_materials("", 64), entities)
        };
        if !materials.is_empty() {
            self.ui_state.available_materials = materials;
        }
        if !entities.is_empty() {
            self.ui_state.available_entities = entities;
        }
        self.invalidate_cached_checks();
        self.schedule_asset_cache_reset();
        self.queue_project_synth_materials();
        self.bump_scene();
    }

    /// Opens the settings instead of starting a compile that cannot work. Returns `true` when the
    /// compile was stopped.
    pub(crate) fn stop_compile_without_tools(&mut self) -> bool {
        let de = self.ui_state.lang == Lang::De;
        let st = &mut self.ui_state.settings;
        let why = if st.empires_missing() {
            if de {
                "Zum Testen braucht Mapire deinen Empires-Ordner. Bitte einmal auswählen."
            } else {
                "Mapire needs your Empires folder to test the map. Please pick it once."
            }
        } else if st.compiler_missing() {
            if de {
                "Zum Testen braucht Mapire die Map-Compiler (vbsp, vvis, vrad). Lade sie von der Tools++-Seite und wähle dann den Ordner."
            } else {
                "Mapire needs the map compilers (vbsp, vvis, vrad) to test the map. Get them from the Tools++ page, then pick the folder."
            }
        } else {
            return false;
        };
        st.notice = Some(why.to_owned());
        st.open = true;
        self.ui_state.show_compile_popover = false;
        true
    }

    pub(crate) fn try_execute_settings_action(&mut self, action: &UiAction) -> bool {
        let UiAction::Settings(sub) = action else {
            return false;
        };
        match sub {
            SettingsAction::ToggleSheet => {
                let open = !self.ui_state.settings.open;
                self.ui_state.close_overlays();
                self.ui_state.settings.open = open;
                self.ui_state.settings.notice = None;
            }
            SettingsAction::SetLang(lang) => {
                self.ui_state.lang = *lang;
                if self.playtest_session.is_some() {
                    self.sync_playtest_camera_and_summary();
                }
            }
            SettingsAction::SetKeymap(profile) => {
                self.ui_state.studio_43a.keymap_profile = *profile;
                self.ui_state.settings.keymap_chosen = true;
                let id = profile.id().to_owned();
                // An explicit choice is stored even when it equals the default profile.
                self.write_settings(|s| s.keymap = Some(id));
            }
            SettingsAction::SetRenderer(renderer) => {
                self.ui_state.settings.renderer = *renderer;
                let chosen = *renderer;
                self.write_settings(|s| s.renderer = chosen);
                let msg = if self.ui_state.lang == Lang::De {
                    format!(
                        "Grafik-Renderer auf {} gesetzt — wird beim nächsten Start von Mapire aktiv.",
                        chosen.label()
                    )
                } else {
                    format!(
                        "Graphics renderer set to {} — takes effect the next time you start Mapire.",
                        chosen.label()
                    )
                };
                self.ui_state.settings.notice = Some(msg);
            }
            SettingsAction::PickFolder(folder) => self.spawn_folder_picker(*folder),
            SettingsAction::ResetFolder(folder) => self.set_tool_folder(*folder, None),
            SettingsAction::OpenCompilerDownloadPage => {
                if let Err(err) = crate::startup::open_with_system(COMPILER_DOWNLOAD_PAGE.as_ref())
                {
                    self.ui_state.settings.notice =
                        Some(format!("{COMPILER_DOWNLOAD_PAGE} ({err})"));
                }
            }
        }
        self.store_changed_choices();
        true
    }

    fn spawn_folder_picker(&mut self, folder: SettingsFolder) {
        if self.settings.picker.is_some() {
            return;
        }
        let title = match (folder, self.ui_state.lang) {
            (SettingsFolder::Game, Lang::De) => "Empires-Ordner wählen",
            (SettingsFolder::Game, Lang::En) => "Choose the Empires folder",
            (SettingsFolder::Compiler, Lang::De) => "Ordner mit vbsp++ wählen",
            (SettingsFolder::Compiler, Lang::En) => "Choose the folder with vbsp++",
        };
        let tools = self.ui_state.settings.tools.clone().unwrap_or_default();
        let start = match folder {
            SettingsFolder::Game => tools.game_dir,
            SettingsFolder::Compiler => tools.compiler_dir.or(tools.game_dir),
        };
        let (tx, rx) = mpsc::channel();
        let spawned = thread::Builder::new()
            .name("omni-settings-picker".to_owned())
            .spawn(move || {
                let mut dlg = rfd::FileDialog::new().set_title(title);
                if let Some(dir) = start {
                    dlg = dlg.set_directory(dir);
                }
                let _ = tx.send((folder, dlg.pick_folder()));
            });
        if spawned.is_ok() {
            self.settings.picker = Some(rx);
        }
    }
}
