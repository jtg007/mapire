//! UI state and actions of the settings sheet (language, keys, Empires and compiler folders).

use std::path::PathBuf;

use omni_session::{GraphicsBackend, ToolStatus};

use crate::gui::i18n::Lang;
use crate::gui::keymap_profiles::KeymapProfile;

/// Which install folder a settings row, dialog, or reset button refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsFolder {
    Game,
    Compiler,
}

/// Actions emitted by the settings sheet and the start card.
#[derive(Debug, Clone, PartialEq)]
pub enum SettingsAction {
    ToggleSheet,
    SetLang(Lang),
    SetKeymap(KeymapProfile),
    SetRenderer(GraphicsBackend),
    PickFolder(SettingsFolder),
    /// Forget the picked folder and search automatically again.
    ResetFolder(SettingsFolder),
    OpenCompilerDownloadPage,
}

/// Official page of the `vbsp++` / `vvis++` / `vrad++` compilers (never downloaded by Omni).
pub const COMPILER_DOWNLOAD_PAGE: &str =
    "https://ficool2.github.io/HammerPlusPlus-Website/tools.html";

/// Everything the settings sheet and the start card need to draw.
#[derive(Debug, Clone)]
pub struct SettingsState {
    pub open: bool,
    /// `false` only on the very first start, until the user picked a key layout.
    pub keymap_chosen: bool,
    /// Shows the expert cards of the World tab.
    pub show_advanced: bool,
    /// The camera stays where it is while an agent builds.
    pub keep_own_camera: bool,
    pub renderer: GraphicsBackend,
    /// Active GPU adapter and backend reported after window initialization (e.g. `"Vulkan · ..."`).
    pub active_gpu_info: Option<String>,
    pub game_dir: Option<PathBuf>,
    pub compiler_dir: Option<PathBuf>,
    /// Result of the last background search; `None` while it has not finished yet.
    pub tools: Option<ToolStatus>,
    pub searching: bool,
    pub recent_files: Vec<PathBuf>,
    /// Plain explanation shown on top of the sheet, for example after picking a wrong folder.
    pub notice: Option<String>,
    /// Folder that holds `settings.json`, shown at the bottom of the sheet.
    pub storage_dir: Option<PathBuf>,
}

impl Default for SettingsState {
    fn default() -> Self {
        Self {
            open: false,
            keymap_chosen: true,
            show_advanced: false,
            keep_own_camera: false,
            renderer: GraphicsBackend::Auto,
            active_gpu_info: None,
            game_dir: None,
            compiler_dir: None,
            tools: None,
            searching: false,
            recent_files: Vec::new(),
            notice: None,
            storage_dir: None,
        }
    }
}

impl SettingsState {
    /// `true` once a finished search found no Empires install.
    pub fn empires_missing(&self) -> bool {
        !self.searching && self.tools.as_ref().is_some_and(|t| t.game_dir.is_none())
    }

    /// `true` once a finished search found Empires but no usable map compiler.
    pub fn compiler_missing(&self) -> bool {
        !self.searching
            && self
                .tools
                .as_ref()
                .is_some_and(|t| t.game_dir.is_some() && t.compiler_dir.is_none())
    }
}
