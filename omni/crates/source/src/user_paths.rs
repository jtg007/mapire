//! User-chosen game/compiler folders plus Steam library discovery (Windows & Linux).
//!
//! The editor stores both folders in its settings file and publishes them here once at startup,
//! so textures, FGD, `Play`, prop baking and the release tools all agree on the same install.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

#[derive(Debug, Default)]
struct UserPaths {
    game_dir: Option<PathBuf>,
    compiler_dir: Option<PathBuf>,
}

static USER_PATHS: RwLock<UserPaths> = RwLock::new(UserPaths {
    game_dir: None,
    compiler_dir: None,
});

/// Publishes the Empires folder picked by the user (`None` returns to automatic discovery).
pub fn set_user_game_dir(dir: Option<PathBuf>) {
    USER_PATHS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .game_dir = dir;
}

/// Publishes the compiler folder picked by the user (`None` returns to automatic discovery).
pub fn set_user_compiler_dir(dir: Option<PathBuf>) {
    USER_PATHS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .compiler_dir = dir;
}

/// Returns the user-picked compiler folder when it still exists.
pub fn user_compiler_dir() -> Option<PathBuf> {
    USER_PATHS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .compiler_dir
        .clone()
        .filter(|p| p.is_dir())
}

/// Return `true` when `dir` looks like a valid Empires game directory (`gameinfo.txt`).
pub fn is_empires_game_dir(dir: &Path) -> bool {
    dir.join("gameinfo.txt").is_file()
}

/// Resolves any folder a user may plausibly pick (`empires`, `Empires`, a Steam library or the
/// Steam root) to the real game directory, rejecting other Source games such as `hl2`.
pub fn normalize_empires_game_dir(picked: &Path) -> Option<PathBuf> {
    let common = picked
        .join("steamapps")
        .join("common")
        .join("Empires")
        .join("empires");
    [
        picked.join("empires"),
        picked.join("Empires").join("empires"),
        common,
        picked.to_path_buf(),
    ]
    .into_iter()
    .find(|dir| is_empires_game_dir(dir) && gameinfo_names_empires(dir))
}

fn gameinfo_names_empires(dir: &Path) -> bool {
    let Ok(raw) = fs::read(dir.join("gameinfo.txt")) else {
        return false;
    };
    String::from_utf8_lossy(&raw).lines().any(|line| {
        let mut tokens = line.split(['"', ' ', '\t']).filter(|t| !t.is_empty());
        tokens
            .next()
            .is_some_and(|key| key.eq_ignore_ascii_case("game"))
            && tokens
                .next()
                .is_some_and(|name| name.eq_ignore_ascii_case("empires"))
    })
}

/// Returns `true` when `dir` holds at least one Source `vbsp` / `vbsp++` executable.
pub fn is_compiler_dir(dir: &Path) -> bool {
    ["vbsp", "vbsp.exe", "vbsp++", "vbsp++.exe"]
        .iter()
        .any(|name| dir.join(name).is_file())
}

/// Locate the local Empires game directory (`.../Empires/empires`).
///
/// Order: folder picked in the editor, environment variables, repository config, Steam libraries.
pub fn discover_empires_game_dir() -> Option<PathBuf> {
    let picked = USER_PATHS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .game_dir
        .clone();
    if let Some(dir) = picked.filter(|p| is_empires_game_dir(p)) {
        return Some(dir);
    }
    for key in [
        "OMNI_EMPIRES_DIR",
        "TG_EMPIRES_GAME_DIR",
        "EMPIRES_GAME_DIR",
        "EMPIRES_DIR",
    ] {
        if let Some(raw) = env::var_os(key).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(raw);
            if let Some(dir) =
                normalize_empires_game_dir(&p).or_else(|| is_empires_game_dir(&p).then_some(p))
            {
                return Some(dir);
            }
        }
    }

    if let Some(root) = crate::vbsp::discover_repo_root()
        && let Some(from_cfg) = read_game_dir_from_config(&root.join("config").join("config.json"))
        && is_empires_game_dir(&from_cfg)
    {
        return Some(from_cfg);
    }

    steam_library_paths()
        .into_iter()
        .map(|lib| {
            lib.join("steamapps")
                .join("common")
                .join("Empires")
                .join("empires")
        })
        .find(|candidate| is_empires_game_dir(candidate))
}

fn read_game_dir_from_config(cfg_path: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(cfg_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    for key in ["empires_game_dir", "game_dir", "empires_path"] {
        if let Some(s) = val.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

pub(crate) fn steam_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        roots.push(home.join(".local").join("share").join("Steam"));
        roots.push(home.join(".steam").join("steam"));
        roots.push(home.join(".steam").join("root"));
        roots.push(
            home.join(".var")
                .join("app")
                .join("com.valvesoftware.Steam")
                .join("data")
                .join("Steam"),
        );
    }
    if cfg!(windows) {
        if let Some(dir) = steam_path_from_registry() {
            push_unique(&mut roots, dir);
        }
        for var in ["PROGRAMFILES(X86)", "PROGRAMFILES"] {
            if let Some(base) = env::var_os(var).map(PathBuf::from) {
                push_unique(&mut roots, base.join("Steam"));
            }
        }
        for drive in 'C'..='Z' {
            for sub in [
                r"Program Files (x86)\Steam",
                r"Program Files\Steam",
                "Steam",
                "SteamLibrary",
                r"Games\Steam",
                r"Games\SteamLibrary",
            ] {
                push_unique(&mut roots, PathBuf::from(format!(r"{drive}:\{sub}")));
            }
        }
    }
    roots
}

/// Reads the Steam install folder from the Windows registry once per process (no extra crate).
fn steam_path_from_registry() -> Option<PathBuf> {
    static CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            [
                (r"HKCU\Software\Valve\Steam", "SteamPath"),
                (r"HKLM\SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            ]
            .into_iter()
            .find_map(|(key, value)| {
                let mut cmd = std::process::Command::new("reg.exe");
                cmd.args(["query", key, "/v", value]);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }
                let out = cmd.output().ok()?;
                parse_reg_query_value(&String::from_utf8_lossy(&out.stdout), value)
            })
        })
        .clone()
}

/// Extracts the `REG_SZ` payload of `value` from `reg query` output.
fn parse_reg_query_value(stdout: &str, value: &str) -> Option<PathBuf> {
    stdout.lines().find_map(|line| {
        let rest = line.trim().strip_prefix(value)?.trim_start();
        let path = rest.strip_prefix("REG_SZ")?.trim();
        (!path.is_empty()).then(|| PathBuf::from(path.replace('/', r"\")))
    })
}

pub(crate) fn steam_library_paths() -> Vec<PathBuf> {
    let mut libs = Vec::new();
    for root in steam_roots() {
        let vdf = root.join("steamapps").join("libraryfolders.vdf");
        push_unique(&mut libs, root);
        if let Ok(text) = fs::read_to_string(&vdf) {
            for path in parse_libraryfolders_paths(&text) {
                push_unique(&mut libs, path);
            }
        }
    }
    libs
}

fn push_unique(list: &mut Vec<PathBuf>, item: PathBuf) {
    if !list.iter().any(|existing| existing == &item) {
        list.push(item);
    }
}

fn parse_libraryfolders_paths(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("\"path\"") else {
            continue;
        };
        let rest = rest.trim_start();
        if let Some(inner) = rest.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            let unescaped = inner.replace("\\\\", "/");
            if !unescaped.is_empty() {
                out.push(PathBuf::from(unescaped));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_steam_libraryfolders_vdf() {
        let vdf = r#"
"libraryfolders"
{
    "0"
    {
        "path"		"/home/user/.local/share/Steam"
    }
    "1"
    {
        "path"		"D:\\SteamLibrary"
    }
}
"#;
        let paths = parse_libraryfolders_paths(vdf);
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], PathBuf::from("/home/user/.local/share/Steam"));
        assert_eq!(paths[1], PathBuf::from("D:/SteamLibrary"));
    }

    #[test]
    fn parses_reg_query_output_with_forward_and_back_slashes() {
        let out = "\r\nHKEY_CURRENT_USER\\Software\\Valve\\Steam\r\n    SteamPath    REG_SZ    d:/games/steam\r\n\r\n";
        assert_eq!(
            parse_reg_query_value(out, "SteamPath"),
            Some(PathBuf::from(r"d:\games\steam"))
        );
        assert_eq!(parse_reg_query_value("ERROR: not found", "SteamPath"), None);
    }

    #[test]
    fn normalizes_every_plausible_picked_folder_and_rejects_other_games() {
        let root = env::temp_dir().join(format!("omni_user_paths_{}", std::process::id()));
        let common = root.join("steamapps").join("common").join("Empires");
        let game = common.join("empires");
        let hl2 = common.join("hl2");
        fs::create_dir_all(&game).unwrap();
        fs::create_dir_all(&hl2).unwrap();
        fs::write(
            game.join("gameinfo.txt"),
            "\"GameInfo\"\n{\n\tgame\t\t\"Empires\"\n}\n",
        )
        .unwrap();
        fs::write(
            hl2.join("gameinfo.txt"),
            "\"GameInfo\"\n{\n\tgame\t\t\"HALF-LIFE 2\"\n}\n",
        )
        .unwrap();
        for picked in [
            &root,
            &common,
            &game,
            &root.join("steamapps").join("common"),
        ] {
            assert_eq!(
                normalize_empires_game_dir(picked).as_deref(),
                Some(game.as_path()),
                "picked {}",
                picked.display()
            );
        }
        assert_eq!(normalize_empires_game_dir(&hl2), None);

        assert!(!is_compiler_dir(&root));
        fs::write(root.join("vbsp++.exe"), b"MZ").unwrap();
        assert!(is_compiler_dir(&root));
        let _ = fs::remove_dir_all(&root);
    }
}
