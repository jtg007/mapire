//! Per-user editor settings (`%APPDATA%\omni\settings.json` / `$XDG_CONFIG_HOME/omni/settings.json`).
//!
//! Settings are plain preferences: they never enter a map, a VMF or an MCP answer.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Longest list of recently opened maps kept on disk.
pub const MAX_RECENT_FILES: usize = 8;

/// Preferred 3D viewport graphics backend (saved per user; takes effect on startup).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsBackend {
    #[default]
    Auto,
    Vulkan,
    Dx12,
    Gl,
}

impl GraphicsBackend {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Vulkan, Self::Dx12, Self::Gl];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Vulkan => "Vulkan",
            Self::Dx12 => "DX12",
            Self::Gl => "OpenGL",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "vulkan" | "vk" => Some(Self::Vulkan),
            "dx12" | "d3d12" | "directx12" | "directx" => Some(Self::Dx12),
            "gl" | "opengl" | "gles" => Some(Self::Gl),
            _ => None,
        }
    }
}

/// Everything Omni remembers between two starts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserSettings {
    /// `"de"` / `"en"`; `None` follows the operating system.
    pub lang: Option<String>,
    /// `"omni"` / `"hammer"` / `"blender"`; `None` until the user picks one on first start.
    pub keymap: Option<String>,
    /// Preferred 3D viewport graphics API (`auto`, `vulkan`, `dx12`, `gl`).
    pub renderer: GraphicsBackend,
    /// Empires game folder picked by the user; `None` searches Steam automatically.
    pub game_dir: Option<PathBuf>,
    /// Folder with `vbsp`/`vbsp++`; `None` searches automatically.
    pub compiler_dir: Option<PathBuf>,
    /// Whether the World tab shows its expert cards.
    pub show_advanced: bool,
    /// The camera stays where it is while an agent builds.
    pub keep_own_camera: bool,
    /// Most recently opened maps, newest first.
    pub recent_files: Vec<PathBuf>,
}

impl UserSettings {
    /// Loads settings from `path`. A missing file yields defaults; a damaged one is kept as
    /// `settings.json.broken` and reported, so a typo never costs the user their settings.
    pub fn load(path: &Path) -> (Self, Option<String>) {
        Self::read(path).unwrap_or_else(|problem| (Self::default(), Some(problem)))
    }

    /// Like [`Self::load`], but fails while `path` holds something that is neither usable nor
    /// kept elsewhere. Whoever wants to write must stop then.
    fn read(path: &Path) -> Result<(Self, Option<String>), String> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok((Self::default(), None));
            }
            Err(err) => return Err(format!("settings `{}` not readable: {err}", path.display())),
        };
        let damage = match serde_json::from_slice::<Self>(&bytes) {
            Ok(settings) => return Ok((settings, None)),
            Err(err) => err,
        };
        let backup = path.with_extension("json.broken");
        fs::rename(path, &backup).map_err(|err| {
            format!(
                "settings `{}` are damaged ({damage}) and could not be kept as a copy: {err}",
                path.display()
            )
        })?;
        let warning = format!(
            "settings were damaged ({damage}); kept as `{}`",
            backup.display()
        );
        Ok((Self::default(), Some(warning)))
    }

    /// Changes the stored settings without losing what another open window wrote meanwhile.
    /// Leaves the file alone if it cannot be read right now.
    pub fn update(path: &Path, change: impl FnOnce(&mut Self)) -> Result<Self, String> {
        let (mut settings, _) = Self::read(path)?;
        change(&mut settings);
        settings.save(path)?;
        Ok(settings)
    }

    /// Writes settings atomically (temporary sibling file, `sync_all`, and cross-platform
    /// Windows lock-retry rename).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        json.push('\n');
        crate::atomic::atomic_write_bytes(path, json.as_bytes())
            .map_err(|err| format!("save settings `{}`: {err}", path.display()))
    }

    /// Moves `path` to the front of the recent list without duplicates.
    pub fn push_recent(&mut self, path: PathBuf) {
        self.recent_files.retain(|p| p != &path);
        self.recent_files.insert(0, path);
        self.recent_files.truncate(MAX_RECENT_FILES);
    }

    /// Publishes the stored folders to every game/compiler lookup in this process.
    pub fn apply_paths(&self) {
        omni_source::set_user_game_dir(self.game_dir.clone());
        omni_source::set_user_compiler_dir(self.compiler_dir.clone());
    }
}

/// What Omni found on this computer: the Empires install and usable map compilers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolStatus {
    pub game_dir: Option<PathBuf>,
    pub compiler_dir: Option<PathBuf>,
    pub compiler_label: Option<String>,
    /// `true` when the found compilers are the faster `vbsp++`/`vvis++`/`vrad++`.
    pub compiler_is_plusplus: bool,
}

/// Looks for Empires and the map compilers with the folders published by
/// [`UserSettings::apply_paths`]. Touches the disk, so call it off the UI thread.
pub fn probe_tool_status() -> ToolStatus {
    let Some(game_dir) = omni_source::discover_empires_game_dir() else {
        return ToolStatus::default();
    };
    let toolchain = omni_source::discover_compiler_toolchain(&game_dir);
    ToolStatus {
        compiler_dir: toolchain
            .as_ref()
            .and_then(|t| t.vbsp.parent().map(Path::to_path_buf)),
        compiler_label: toolchain.as_ref().map(|t| t.display_label()),
        compiler_is_plusplus: toolchain.as_ref().is_some_and(|t| t.is_plusplus),
        game_dir: Some(game_dir),
    }
}

/// Folder for settings and crash reports (`None` when the OS exposes no user folder).
pub fn user_config_dir() -> Option<PathBuf> {
    let non_empty = |key: &str| {
        env::var_os(key)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = non_empty("OMNI_CONFIG_DIR") {
        return Some(dir);
    }
    let base = if cfg!(windows) {
        non_empty("APPDATA")?
    } else {
        non_empty("XDG_CONFIG_HOME").or_else(|| Some(non_empty("HOME")?.join(".config")))?
    };
    Some(base.join("omni"))
}

/// Default settings file location.
pub fn default_settings_path() -> Option<PathBuf> {
    Some(user_config_dir()?.join("settings.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("omni_settings_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn settings_roundtrip_in_a_new_folder_with_umlauts() {
        let dir = temp_dir("rt").join("Jürgen Möller");
        let path = dir.join("settings.json");
        assert_eq!(UserSettings::load(&path), (UserSettings::default(), None));
        let mut settings = UserSettings {
            lang: Some("de".into()),
            keymap: Some("hammer".into()),
            renderer: GraphicsBackend::Vulkan,
            game_dir: Some(dir.join("Empires").join("empires")),
            compiler_dir: None,
            show_advanced: true,
            keep_own_camera: true,
            recent_files: Vec::new(),
        };
        for i in 0..12 {
            settings.push_recent(PathBuf::from(format!("map_{i}.vmf")));
        }
        settings.push_recent(PathBuf::from("map_9.vmf"));
        assert_eq!(settings.recent_files.len(), MAX_RECENT_FILES);
        assert_eq!(settings.recent_files[0], PathBuf::from("map_9.vmf"));
        settings.save(&path).expect("first save");
        settings.save(&path).expect("overwrite existing file");
        assert_eq!(UserSettings::load(&path), (settings, None));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "no temp file left");
        let _ = fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn damaged_settings_are_kept_and_reported_and_unknown_fields_are_accepted() {
        let dir = temp_dir("bad");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        fs::write(&path, "{ not json").unwrap();
        let (settings, warning) = UserSettings::load(&path);
        assert_eq!(settings, UserSettings::default());
        assert!(warning.unwrap().contains("damaged"));
        assert!(dir.join("settings.json.broken").is_file());

        fs::write(&path, r#"{"lang":"en","from_the_future":42}"#).unwrap();
        let (settings, warning) = UserSettings::load(&path);
        assert_eq!((settings.lang.as_deref(), warning), (Some("en"), None));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn changing_a_setting_never_erases_a_file_that_cannot_be_read() {
        let dir = temp_dir("unreadable");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        // `ü` as another editor stores it in Latin-1.
        let latin1 = b"{\"lang\":\"de\",\"game_dir\":\"/Spiele/M\xfcller/empires\"}";
        fs::write(&path, latin1).unwrap();
        let stored = UserSettings::update(&path, |s| s.show_advanced = true).expect("update");
        assert!(stored.show_advanced);
        assert_eq!(fs::read(dir.join("settings.json.broken")).unwrap(), latin1);

        // A folder in its place fails to be read on every system, like a locked file.
        let locked = dir.join("locked").join("settings.json");
        fs::create_dir_all(&locked).unwrap();
        assert!(UserSettings::update(&locked, |s| s.show_advanced = true).is_err());
        assert!(UserSettings::load(&locked).1.is_some());
        assert!(locked.is_dir(), "left alone");
        let _ = fs::remove_dir_all(&dir);
    }
}
