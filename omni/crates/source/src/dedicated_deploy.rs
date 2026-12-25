//! Dedicated-server discovery & atomic isolated staging overlay (Paket 7.3).

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::compiler_gameinfo::canonical_tool_path;
use crate::release::sanitize_map_name;
use crate::vpk::AssetError;

/// Official stock Empires maps protected against accidental overwrite during isolated staging.
const STOCK_EMPIRES_MAPS: &[&str] = &[
    "as_escort",
    "con_district402",
    "con_eastborough",
    "con_glycencity",
    "con_urbanchaos",
    "emp_arid",
    "emp_bush",
    "emp_canyon",
    "emp_chain",
    "emp_coast",
    "emp_commander_tutorial",
    "emp_crossroads",
    "emp_cyclopean",
    "emp_duststorm",
    "emp_escort",
    "emp_frost",
    "emp_glycencity",
    "emp_isle",
    "emp_midbridge",
    "emp_money",
    "emp_mvalley",
    "emp_palisade",
    "emp_palmbay",
    "emp_slaughtered",
    "emp_streetsoffire",
    "emp_swamp",
    "emp_tropic",
    "emp_tutorial_2015_fix",
    "emp_vehicletraining",
    "mm_crossroads",
];

/// Discovered local Empires Dedicated Server installation (`srcds_run` / `srcds_linux` / `srcds.exe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedicatedServerInstall {
    pub root_dir: PathBuf,
    pub game_dir: PathBuf,
    pub binary_path: PathBuf,
    pub is_windows_binary: bool,
}

/// Request for atomic staging into an isolated dedicated-server overlay root.
#[derive(Debug, Clone)]
pub struct IsolatedDeployRequest {
    pub target_root: PathBuf,
    pub map_name: String,
    pub bsp_path: PathBuf,
    pub nav_path: Option<PathBuf>,
    pub cfg_path: Option<PathBuf>,
    pub overview_txt_path: Option<PathBuf>,
    pub allow_overwrite_stock: bool,
}

/// Result returned by [`stage_isolated_server_deploy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsolatedDeployResult {
    pub map_name: String,
    pub target_game_dir: PathBuf,
    pub staged_files: Vec<PathBuf>,
    pub total_bytes: u64,
}

/// Discover an installed Empires Dedicated Server without modifying any files.
pub fn discover_dedicated_server(explicit_dir: Option<&Path>) -> Option<DedicatedServerInstall> {
    let mut candidates = Vec::new();
    if let Some(dir) = explicit_dir {
        push_root_candidates(&mut candidates, dir);
    }
    if let Some(raw) = env::var_os("OMNI_SRCDS_DIR") {
        push_root_candidates(&mut candidates, Path::new(&raw));
    }
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let h = PathBuf::from(home);
        candidates.push(h.join("empires-dedicated-server"));
        for steam_root in [
            h.join(".steam").join("steam"),
            h.join(".local").join("share").join("Steam"),
            h.join("SteamLibrary"),
        ] {
            candidates.push(
                steam_root
                    .join("steamapps")
                    .join("common")
                    .join("Empires Dedicated Server"),
            );
            candidates.extend(read_steam_library_srcds(&steam_root));
        }
    }
    for win_root in [
        PathBuf::from(r"C:\Program Files (x86)\Steam"),
        PathBuf::from(r"C:\SteamLibrary"),
    ] {
        candidates.push(
            win_root
                .join("steamapps")
                .join("common")
                .join("Empires Dedicated Server"),
        );
        candidates.extend(read_steam_library_srcds(&win_root));
    }
    candidates.into_iter().find_map(|r| inspect_server_root(&r))
}

/// Refuse deploying into the live dedicated-server root, `empires` dir, or any subdirectory.
pub(crate) fn ensure_isolated_target_root(
    target_root: &Path,
    server: &DedicatedServerInstall,
) -> Result<(), AssetError> {
    let target_c = normalize_for_guard(target_root);
    let server_c = normalize_for_guard(&server.root_dir);
    let game_c = normalize_for_guard(&server.game_dir);
    if is_same_or_inside(&target_c, &server_c) || is_same_or_inside(&target_c, &game_c) {
        return Err(AssetError::InvalidFormat(format!(
            "refusing to deploy directly into live server root `{}`",
            server.root_dir.display()
        )));
    }
    Ok(())
}

/// Resolves the deepest existing ancestor via [`canonical_tool_path`] (stripping Windows `\\?\`
/// prefixes) and folds `.`/`..` components so nonexistent subdirectories under `server.root_dir`
/// still compare cleanly against the canonical live server path on both Windows and Linux.
fn normalize_for_guard(path: &Path) -> PathBuf {
    let mut lexical = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !lexical.pop() {
                    lexical.push(comp.as_os_str());
                }
            }
            _ => lexical.push(comp.as_os_str()),
        }
    }
    if lexical.exists() {
        return canonical_tool_path(&lexical);
    }
    let mut tail = Vec::new();
    let mut cursor = lexical.as_path();
    while let Some(name) = cursor.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            break;
        };
        cursor = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if cursor.exists() {
            let mut base = canonical_tool_path(cursor);
            for part in tail.into_iter().rev() {
                base.push(part);
            }
            return base;
        }
    }
    canonical_tool_path(&lexical)
}

fn is_same_or_inside(candidate: &Path, ancestor: &Path) -> bool {
    if cfg!(windows) {
        let cand = candidate
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        let base = ancestor
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        cand == base
            || cand
                .strip_prefix(&base)
                .is_some_and(|rest| rest.starts_with('/'))
    } else {
        candidate == ancestor || candidate.starts_with(ancestor)
    }
}

/// Build an isolated overlay mod directory whose `gameinfo.txt` mounts `<deploy_root>/empires`
/// ahead of `server.game_dir`, expands all `|gameinfo_path|` tokens to `<server.game_dir>/`
/// (except `mod_write`/`default_write_path`/`game_write` -> `<deploy_root>/empires`), so `srcds`
/// loads `server.so`/`server.dll`, VPKs, and the staged `.bsp`/`.nav` without mutating the live
/// installation.
pub(crate) fn write_isolated_overlay_gameinfo(
    deploy_root: &Path,
    server: &DedicatedServerInstall,
) -> Result<PathBuf, AssetError> {
    let overlay_dir = deploy_root.join("omni_smoke_overlay");
    fs::create_dir_all(&overlay_dir)?;
    let staged_game = canonical_tool_path(&deploy_root.join("empires"));
    let live_game = canonical_tool_path(&server.game_dir);
    let base_text = fs::read_to_string(server.game_dir.join("gameinfo.txt")).unwrap_or_else(|_| {
        "\"GameInfo\"\n{\n\tgame \"Empires\"\n\tFileSystem\n\t{\n\t\tSteamAppId 460040\n\t\tSearchPaths\n\t\t{\n\t\t\tgame\t\"|gameinfo_path|.\"\n\t\t}\n\t}\n}\n".to_owned()
    });
    let out = rewrite_gameinfo_for_overlay(&base_text, &staged_game, &live_game);
    atomic_write_bytes(&overlay_dir.join("gameinfo.txt"), out.as_bytes())?;
    Ok(overlay_dir)
}

fn rewrite_gameinfo_for_overlay(base_text: &str, staged_game: &Path, live_game: &Path) -> String {
    let staged_fwd = staged_game
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned();
    let live_fwd = live_game
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned();
    let staged_pfx = format!("{staged_fwd}/");
    let live_pfx = format!("{live_fwd}/");
    let injected = format!("\t\t\tGame+Mod\t\"{staged_fwd}\"\n\t\t\tGame\t\t\"{live_fwd}\"\n");

    let mut out = String::with_capacity(base_text.len() + injected.len() + 128);
    let mut did_inject = false;
    let mut awaiting_brace = false;
    for raw_line in base_text.lines() {
        let code = strip_line_comment(raw_line);
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        let low = trimmed.to_ascii_lowercase();
        let rewritten = if low.starts_with("game+game_write") {
            format!("\t\t\tgame_write\t\"{staged_fwd}\"")
        } else if low.contains("mod_write") || low.contains("default_write_path") {
            replace_gameinfo_token_quoted(code, &staged_pfx, &staged_fwd)
        } else {
            replace_gameinfo_token_quoted(code, &live_pfx, &live_fwd)
        };
        out.push_str(&rewritten);
        out.push('\n');
        if !did_inject && low.starts_with("searchpaths") {
            if code.contains('{') {
                out.push_str(&injected);
                did_inject = true;
            } else {
                awaiting_brace = true;
            }
        } else if awaiting_brace && code.contains('{') {
            out.push_str(&injected);
            did_inject = true;
            awaiting_brace = false;
        }
    }
    if !did_inject {
        out = format!(
            "\"GameInfo\"\n{{\n\tgame \"Empires\"\n\tFileSystem\n\t{{\n\t\tSteamAppId 460040\n\t\tSearchPaths\n\t\t{{\n{injected}\t\t}}\n\t}}\n}}\n"
        );
    }
    out
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'/' if !in_quotes && bytes.get(i + 1) == Some(&b'/') => {
                return line.get(..i).unwrap_or("");
            }
            _ => {}
        }
        i += 1;
    }
    line
}

fn replace_gameinfo_token_quoted(line: &str, pfx_with_slash: &str, dir_no_slash: &str) -> String {
    const TOKEN: &str = "|gameinfo_path|";
    let mut replaced = String::with_capacity(line.len() + pfx_with_slash.len());
    let mut rest = line;
    let mut changed = false;
    while let Some(pos) = rest.to_ascii_lowercase().find(TOKEN) {
        let Some(head) = rest.get(..pos) else {
            break;
        };
        replaced.push_str(head);
        let after = rest.get(pos + TOKEN.len()..).unwrap_or("");
        if let Some(stripped) = after.strip_prefix('.')
            && (stripped.is_empty() || stripped.starts_with(['"', ' ', '\t']))
        {
            replaced.push_str(dir_no_slash);
            rest = stripped;
        } else {
            replaced.push_str(pfx_with_slash);
            rest = after;
        }
        changed = true;
    }
    replaced.push_str(rest);
    if !changed {
        return replaced;
    }
    // Quote unquoted second column when expanded path contains spaces (e.g. `Program Files`).
    let lead_ws_len = replaced.len() - replaced.trim_start().len();
    let indent = &replaced[..lead_ws_len];
    let body = replaced[lead_ws_len..].trim_end();
    if let Some((k, v)) = body.split_once(|c: char| c.is_ascii_whitespace()) {
        let vt = v.trim();
        if !vt.starts_with('"') && vt.contains(' ') {
            return format!("{indent}{k}\t\"{vt}\"");
        }
    }
    replaced
}

/// Atomically stage `.bsp` (plus optional `.nav`, `cfg/maps/<map>.cfg`, `resource/maps/<map>.txt`)
/// into `<target_root>/empires/`. Reads all source inputs before writing any target file and
/// refuses overwriting stock Empires maps unless explicitly allowed.
pub fn stage_isolated_server_deploy(
    req: &IsolatedDeployRequest,
) -> Result<IsolatedDeployResult, AssetError> {
    let map_name = sanitize_map_name(&req.map_name);
    if map_name.is_empty() || (map_name == "emp_untitled" && req.map_name.trim().is_empty()) {
        return Err(AssetError::InvalidFormat(
            "empty or invalid map name".to_owned(),
        ));
    }
    if !req.allow_overwrite_stock && STOCK_EMPIRES_MAPS.contains(&map_name.as_str()) {
        return Err(AssetError::InvalidFormat(format!(
            "refusing to overwrite official stock Empires map `{map_name}`"
        )));
    }
    let game_dir = req.target_root.join("empires");
    let maps_dir = game_dir.join("maps");
    let cfg_dir = game_dir.join("cfg").join("maps");
    let res_dir = game_dir.join("resource").join("maps");

    let mut copies = vec![(
        req.bsp_path.clone(),
        maps_dir.join(format!("{map_name}.bsp")),
    )];
    if let Some(nav) = &req.nav_path {
        copies.push((nav.clone(), maps_dir.join(format!("{map_name}.nav"))));
    }
    if let Some(cfg) = &req.cfg_path {
        copies.push((cfg.clone(), cfg_dir.join(format!("{map_name}.cfg"))));
    }
    if let Some(txt) = &req.overview_txt_path {
        copies.push((txt.clone(), res_dir.join(format!("{map_name}.txt"))));
    }

    // Read and buffer all source inputs first so a missing/unreadable secondary input leaves zero
    // partially staged files behind.
    let mut payloads = Vec::with_capacity(copies.len());
    for (src, dst) in copies {
        let bytes = fs::read(&src)?;
        payloads.push((dst, bytes));
    }

    let mut staged_files = Vec::with_capacity(payloads.len());
    let mut total_bytes = 0u64;
    for (dst, bytes) in payloads {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_bytes(&dst, &bytes)?;
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        staged_files.push(dst);
    }

    Ok(IsolatedDeployResult {
        map_name,
        target_game_dir: game_dir,
        staged_files,
        total_bytes,
    })
}

fn inspect_server_root(root: &Path) -> Option<DedicatedServerInstall> {
    let game_dir = root.join("empires");
    if !game_dir.join("gameinfo.txt").is_file() {
        return None;
    }
    for (name, is_win) in [
        ("srcds_run", false),
        ("srcds_linux", false),
        ("srcds.exe", true),
    ] {
        let p = root.join(name);
        if p.is_file() {
            return Some(DedicatedServerInstall {
                root_dir: root.to_path_buf(),
                game_dir,
                binary_path: p,
                is_windows_binary: is_win,
            });
        }
    }
    None
}

fn push_root_candidates(out: &mut Vec<PathBuf>, path: &Path) {
    out.push(path.to_path_buf());
    if path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("empires"))
        && let Some(parent) = path.parent()
    {
        out.push(parent.to_path_buf());
    }
}

fn read_steam_library_srcds(steam_root: &Path) -> Vec<PathBuf> {
    let Ok(text) = fs::read_to_string(steam_root.join("steamapps").join("libraryfolders.vdf"))
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let low = line.to_ascii_lowercase();
        if let Some(pos) = low.find("\"path\"")
            && let Some(tail) = line.get(pos + 6..)
            && let Some(val) = tail.trim_start().strip_prefix('"')
            && let Some(end) = val.find('"')
            && let Some(raw) = val.get(..end)
        {
            out.push(
                PathBuf::from(raw.replace("\\\\", "\\"))
                    .join("steamapps")
                    .join("common")
                    .join("Empires Dedicated Server"),
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_gameinfo_mounts_staged_dir_ahead_of_live_game_dir() {
        let root = env::temp_dir().join(format!("omni_ov_test_{}", std::process::id()));
        let live = root.join("live");
        let deploy = root.join("deploy");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(live.join("empires")).unwrap();
        fs::create_dir_all(&deploy).unwrap();
        fs::write(
            live.join("empires/gameinfo.txt"),
            "\"GameInfo\"\n{\n\tFileSystem\n\t{\n\t\t// SearchPaths {\n\t\t// |gameinfo_path| points here\n\t\tSearchPaths\n\t\t{\n\t\t\tgame+mod\t|gameinfo_path|materials_dir.vpk\n\t\t\tmod+mod_write+default_write_path\t|gameinfo_path|.\n\t\t\tgame+game_write\tempires\n\t\t\tgamebin\t|GAMEINFO_PATH|bin\n\t\t}\n\t}\n}\n",
        )
        .unwrap();
        let srv = DedicatedServerInstall {
            root_dir: live.clone(),
            game_dir: live.join("empires"),
            binary_path: live.join("srcds_linux"),
            is_windows_binary: false,
        };
        let ov_dir = write_isolated_overlay_gameinfo(&deploy, &srv).expect("overlay");
        let text = fs::read_to_string(ov_dir.join("gameinfo.txt")).unwrap();
        assert!(
            !text.to_ascii_lowercase().contains("|gameinfo_path|"),
            "unexpanded token remained:\n{text}"
        );
        let staged_pos = text.find("Game+Mod").expect("staged mount");
        let live_pos = text
            .find("live/empires/materials_dir.vpk")
            .expect("live vpk mount");
        assert!(
            staged_pos < live_pos,
            "staged dir must precede live:\n{text}"
        );
        assert!(
            text.contains("live/empires/bin"),
            "gamebin mismatch:\n{text}"
        );
        assert!(
            text.contains("deploy/empires"),
            "mod_write/default_write_path must point to staged dir:\n{text}"
        );
        assert!(
            text.lines().any(|l| {
                l.to_ascii_lowercase().contains("default_write_path")
                    && l.contains("deploy/empires")
            }),
            "default_write_path mismatch:\n{text}"
        );

        if let Some(real_srv) = discover_dedicated_server(None)
            .filter(|s| !s.is_windows_binary && s.game_dir.join("gameinfo.txt").is_file())
        {
            let ov2 = write_isolated_overlay_gameinfo(&deploy, &real_srv).expect("real overlay");
            let t2 = fs::read_to_string(ov2.join("gameinfo.txt")).unwrap();
            assert!(!t2.to_ascii_lowercase().contains("|gameinfo_path|"));
            assert!(t2.contains("\"https://www.empiresmod.com\""));
            assert!(t2.contains(&*real_srv.game_dir.join("bin").to_string_lossy()));
            assert!(t2.contains("deploy/empires"));
            assert!(t2.find("Game+Mod").unwrap() < t2.find("materials_dir.vpk").unwrap());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn isolated_target_guard_rejects_nonexistent_subdirs_and_parent_traversal() {
        let root = env::temp_dir().join(format!("omni_guard_test_{}", std::process::id()));
        let live = root.join("live");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(live.join("empires")).unwrap();
        let srv = DedicatedServerInstall {
            root_dir: live.clone(),
            game_dir: live.join("empires"),
            binary_path: live.join("srcds_linux"),
            is_windows_binary: false,
        };
        assert!(ensure_isolated_target_root(&live, &srv).is_err());
        assert!(ensure_isolated_target_root(&live.join("not_yet_created/nested"), &srv).is_err());
        assert!(ensure_isolated_target_root(&root.join("outside/../live/sub"), &srv).is_err());
        assert!(ensure_isolated_target_root(&root.join("isolated_staging"), &srv).is_ok());
        let _ = fs::remove_dir_all(&root);
    }
}
