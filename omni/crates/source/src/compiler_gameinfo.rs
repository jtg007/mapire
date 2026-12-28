//! Wine/Proton `Z:\` path translation and non-destructive `gameinfo.txt` staging for the map
//! compilers (`omni-source`, Paket 3.3).

use std::fs;
use std::path::{Path, PathBuf};

/// Translates a POSIX absolute path (e.g. `/run/media/user/Empires/empires`) into a Wine/Proton
/// Windows path (`Z:\run\media\user\Empires\empires`). Already-Windows drive paths normalize `/`.
pub fn to_wine_windows_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return raw.replace('/', "\\");
    }
    if raw.starts_with('/') {
        return format!("Z:{}", raw.replace('/', "\\"));
    }
    raw.replace('/', "\\")
}

/// [`fs::canonicalize`] without the `\\?\` prefix that Windows puts in front, because neither the
/// Source tools nor a `gameinfo.txt` understand it. Falls back to `path` if it does not exist.
pub(crate) fn canonical_tool_path(path: &Path) -> PathBuf {
    let full = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !cfg!(windows) {
        return full;
    }
    full.to_str()
        .map(|raw| PathBuf::from(strip_verbatim_prefix(raw)))
        .unwrap_or(full)
}

fn strip_verbatim_prefix(raw: &str) -> String {
    if let Some(share) = raw.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{share}");
    }
    raw.strip_prefix(r"\\?\").unwrap_or(raw).to_owned()
}

fn starts_with_drive(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'/'
}

/// Forward slashes everywhere. Wine's `Z:` drive is the Linux root, on Windows it is a real drive.
fn to_forward_slashes(segment: &str, native_windows: bool) -> String {
    let fwd = segment.replace('\\', "/");
    if native_windows {
        return fwd;
    }
    let bytes = fwd.as_bytes();
    if bytes.len() >= 3
        && bytes[0].eq_ignore_ascii_case(&b'z')
        && bytes[1] == b':'
        && bytes[2] == b'/'
    {
        return fwd[2..].to_owned();
    }
    fwd
}

/// Rewrites a `gameinfo.txt` into pure POSIX paths suitable for native Linux `vbsp++`/`vvis++`/`vrad++`,
/// converting `Z:\...` and `\` paths and expanding `|gameinfo_path|` and `|all_source_engine_paths|`
/// without ever mutating the original `gameinfo.txt` inside the game install.
pub fn generate_posix_gameinfo(raw_gameinfo: &str, game_dir: &Path) -> String {
    rewrite_gameinfo(raw_gameinfo, game_dir, false)
}

fn rewrite_gameinfo(raw_gameinfo: &str, game_dir: &Path, native_windows: bool) -> String {
    let game_posix = to_forward_slashes(&game_dir.to_string_lossy(), native_windows);
    let game_trimmed = game_posix.trim_end_matches('/');
    let root_posix = game_dir
        .parent()
        .map(|p| to_forward_slashes(&p.to_string_lossy(), native_windows))
        .unwrap_or_else(|| game_trimmed.to_owned());
    let root_trimmed = root_posix.trim_end_matches('/');
    let mod_leaf = game_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("empires");

    let mut out = String::with_capacity(raw_gameinfo.len() + 256);
    let mut in_search_paths = false;
    let mut search_brace_depth = 0usize;

    for raw_line in raw_gameinfo.lines() {
        let (code, comment) = match raw_line.find("//") {
            Some(idx) => (&raw_line[..idx], Some(&raw_line[idx..])),
            None => (raw_line, None),
        };
        let trimmed = code.trim();
        let trimmed_unquoted = trimmed.trim_end_matches('{').trim().trim_matches('"');
        if trimmed_unquoted.eq_ignore_ascii_case("SearchPaths") {
            in_search_paths = true;
            search_brace_depth = 0;
        }
        if in_search_paths {
            if trimmed.contains('{') {
                search_brace_depth += 1;
            }
            if trimmed.contains('}') {
                search_brace_depth = search_brace_depth.saturating_sub(1);
                if search_brace_depth == 0 {
                    in_search_paths = false;
                }
            }
        }

        let rewritten = if in_search_paths && search_brace_depth > 0 {
            rewrite_search_path_line(code, game_trimmed, root_trimmed, mod_leaf, native_windows)
        } else {
            rewrite_general_gameinfo_line(code, game_trimmed, root_trimmed, native_windows)
        };
        out.push_str(&rewritten);
        if let Some(c) = comment {
            out.push_str(c);
        }
        out.push('\n');
    }
    out
}

fn rewrite_general_gameinfo_line(
    code: &str,
    game_dir: &str,
    root_dir: &str,
    native_windows: bool,
) -> String {
    let mut line = code.replace("|gameinfo_path|", &format!("{game_dir}/"));
    line = line.replace("|all_source_engine_paths|", &format!("{root_dir}/"));
    if !native_windows {
        line = rewrite_z_drive_occurrences(&line);
    }
    if line.contains('\\') {
        line = line.replace('\\', "/");
    }
    line
}

fn rewrite_search_path_line(
    code: &str,
    game_dir: &str,
    root_dir: &str,
    mod_leaf: &str,
    native_windows: bool,
) -> String {
    let indent_len = code.len() - code.trim_start().len();
    let indent = &code[..indent_len];
    let body = code[indent_len..].trim();
    if body.is_empty()
        || body == "{"
        || body == "}"
        || body
            .trim_end_matches('{')
            .trim()
            .trim_matches('"')
            .eq_ignore_ascii_case("SearchPaths")
    {
        return code.to_owned();
    }
    let Some(split_idx) = body.find(char::is_whitespace) else {
        return code.to_owned();
    };
    let key = &body[..split_idx];
    let raw_val = body[split_idx..].trim();
    let unquoted = raw_val.trim_matches('"');
    let mut val = unquoted
        .replace("|gameinfo_path|", &format!("{game_dir}/"))
        .replace("|all_source_engine_paths|", &format!("{root_dir}/"));
    val = to_forward_slashes(&val, native_windows);
    if val.eq_ignore_ascii_case(mod_leaf) {
        val = game_dir.to_owned();
    } else if !val.starts_with('/') && !starts_with_drive(&val) && !val.is_empty() {
        // Resolve bare relative engine/mod paths (e.g. `hl2`, `platform`, `empires/custom/*`)
        // against `root_dir` so they never resolve relative to the staged compile CWD.
        val = format!("{root_dir}/{}", val.trim_start_matches("./"));
    }
    // `//server/share` is a Windows network folder and keeps its two slashes.
    let share = native_windows && val.starts_with("//");
    while val.contains("//") {
        val = val.replace("//", "/");
    }
    if share {
        val.insert(0, '/');
    }
    if val.ends_with("/.") {
        val = val.trim_end_matches("/.").to_owned();
    }
    format!("{indent}{key}\t\t\"{val}\"")
}

fn rewrite_z_drive_occurrences(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len()
            && chars[i].eq_ignore_ascii_case(&'z')
            && chars[i + 1] == ':'
            && (chars[i + 2] == '\\' || chars[i + 2] == '/')
        {
            out.push('/');
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Stages a temporary POSIX `gameinfo.txt` directory under `working_dir/.omni_posix_gameinfo`
/// for native Linux `vbsp++`/`vvis++`/`vrad++`, preserving the real `game_dir` untouched.
pub fn prepare_posix_gameinfo_dir(game_dir: &Path, working_dir: &Path) -> Option<PathBuf> {
    prepare_compile_gameinfo_dir(game_dir, working_dir, &[], false)
}

/// Stages a temporary `gameinfo.txt` directory under `working_dir/.omni_posix_gameinfo` with any
/// custom project/asset `search_roots` prepended to `SearchPaths` so `vbsp`/`vvis`/`vrad` resolve
/// project materials (`omni_sky/*`, PBR, custom skyboxes) and `detail_omni.vbsp` without ever
/// mutating `<game_dir>/gameinfo.txt` or emitting `SurfFlags.NOLIGHT`.
pub fn prepare_compile_gameinfo_dir(
    game_dir: &Path,
    working_dir: &Path,
    search_roots: &[PathBuf],
    use_windows_paths: bool,
) -> Option<PathBuf> {
    let src_gameinfo = game_dir.join("gameinfo.txt");
    let raw_bytes = fs::read(&src_gameinfo).ok()?;
    let raw_text = String::from_utf8_lossy(&raw_bytes);
    let canonical_game = canonical_tool_path(game_dir);
    let staged_dir = working_dir.join(".omni_posix_gameinfo");
    fs::create_dir_all(&staged_dir).ok()?;

    let base_text = rewrite_gameinfo(&raw_text, &canonical_game, cfg!(windows));
    let converted = if use_windows_paths {
        rewrite_gameinfo_paths_for_windows(&base_text)
    } else {
        base_text
    };
    let final_text = inject_search_roots_into_gameinfo(&converted, search_roots, use_windows_paths);
    fs::write(staged_dir.join("gameinfo.txt"), final_text.as_bytes()).ok()?;

    for fname in ["lights.rad", "detail.vbsp", "mapire_foliage.rad"] {
        let src = canonical_game.join(fname);
        let dst = staged_dir.join(fname);
        if src.is_file() {
            let _ = fs::copy(&src, &dst);
        }
    }
    // Lists of grass; the first folder that has one of a name wins.
    for root in search_roots.iter().rev() {
        for entry in fs::read_dir(root).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.starts_with("detail_") && name.ends_with(".vbsp") {
                let _ = fs::copy(entry.path(), staged_dir.join(&name));
            }
        }
    }
    Some(staged_dir)
}

fn rewrite_gameinfo_paths_for_windows(posix_gameinfo: &str) -> String {
    let mut out = String::with_capacity(posix_gameinfo.len() + 128);
    for raw_line in posix_gameinfo.lines() {
        let mut line = String::with_capacity(raw_line.len() + 16);
        let mut rest = raw_line;
        while let Some(q0) = rest.find('"') {
            line.push_str(&rest[..=q0]);
            let after = &rest[q0 + 1..];
            if let Some(q1) = after.find('"') {
                let inner = &after[..q1];
                if inner.starts_with('/') {
                    line.push_str(&to_wine_windows_path(Path::new(inner)));
                } else {
                    line.push_str(inner);
                }
                line.push('"');
                rest = &after[q1 + 1..];
            } else {
                line.push_str(after);
                rest = "";
            }
        }
        line.push_str(rest);
        out.push_str(&line);
        out.push('\n');
    }
    out
}

fn inject_search_roots_into_gameinfo(
    gameinfo: &str,
    search_roots: &[PathBuf],
    use_windows_paths: bool,
) -> String {
    let mut formatted_roots = Vec::new();
    for root in search_roots {
        if !root.is_dir() {
            continue;
        }
        let canon = canonical_tool_path(root);
        let entry = if use_windows_paths {
            to_wine_windows_path(&canon)
        } else {
            to_forward_slashes(&canon.to_string_lossy(), cfg!(windows))
        };
        if !entry.is_empty() && !formatted_roots.contains(&entry) {
            formatted_roots.push(entry);
        }
    }
    if formatted_roots.is_empty() {
        return gameinfo.to_owned();
    }
    let mut out = String::with_capacity(gameinfo.len() + formatted_roots.len() * 96);
    let mut saw_search_paths = false;
    let mut injected = false;
    for line in gameinfo.lines() {
        out.push_str(line);
        out.push('\n');
        let code = line.split("//").next().unwrap_or("").trim();
        if !injected {
            let unquoted = code.trim_end_matches('{').trim().trim_matches('"');
            if unquoted.eq_ignore_ascii_case("SearchPaths") {
                saw_search_paths = true;
            }
            if saw_search_paths && code.contains('{') {
                for r in &formatted_roots {
                    out.push_str(&format!("\t\t\tgame+mod\t\t\"{r}\"\n"));
                }
                injected = true;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_windows_and_z_drive_gameinfo_to_clean_posix() {
        let sample = r#""GameInfo"
{
    GameData "Z:\mnt\Empires\bin\empires.fgd"
    FileSystem
    {
        SearchPaths
        {
            game+mod    |gameinfo_path|custom/*
            game+mod    |gameinfo_path|materials_dir.vpk
            game+game_write empires
            game        |all_source_engine_paths|hl2\hl2_textures.vpk
            game        Z:\mnt\Empires\empires\download
        }
    }
}
"#;
        let posix = generate_posix_gameinfo(sample, Path::new("/mnt/Empires/empires"));
        assert!(!posix.contains("Z:\\"), "Z:\\ leaked:\n{posix}");
        assert!(!posix.contains('\\'), "backslash leaked:\n{posix}");
        assert!(posix.contains("\"/mnt/Empires/empires/custom/*\""));
        assert!(posix.contains("\"/mnt/Empires/empires/materials_dir.vpk\""));
        assert!(posix.contains("\"/mnt/Empires/hl2/hl2_textures.vpk\""));
        assert!(posix.contains("\"/mnt/Empires/empires/download\""));
        assert!(posix.contains("game+game_write\t\t\"/mnt/Empires/empires\""));
    }

    /// What `fs::canonicalize` returns on Windows must reach the compilers as a normal path.
    #[test]
    fn windows_search_paths_keep_their_drive_and_lose_the_long_path_prefix() {
        let sample = "GameInfo\n{\nSearchPaths\n{\ngame |gameinfo_path|materials_dir.vpk\n\
            game |all_source_engine_paths|hl2/hl2_misc.vpk\ngame |gameinfo_path|.\ngame empires\n\
            game Z:\\Extra\\pack\n}\n}\n";
        let rewrite = |raw: &str| {
            let dir = strip_verbatim_prefix(raw).replace('\\', "/");
            rewrite_gameinfo(sample, Path::new(&dir), true)
        };
        let local = rewrite(r"\\?\C:\Spiele\Empires\empires");
        for path in [
            "C:/Spiele/Empires/empires/materials_dir.vpk",
            "C:/Spiele/Empires/hl2/hl2_misc.vpk",
            "C:/Spiele/Empires/empires",
            "Z:/Extra/pack",
        ] {
            assert!(local.contains(&format!("\"{path}\"")), "{path}:\n{local}");
        }
        assert!(!local.contains('?'), "{local}");
        let share = rewrite(r"\\?\UNC\nas\Spiele\Empires\empires");
        assert!(
            share.contains("\"//nas/Spiele/Empires/hl2/hl2_misc.vpk\""),
            "{share}"
        );
    }

    /// Runs on the real file system, so on Windows it covers the real `fs::canonicalize`.
    #[test]
    fn every_staged_search_path_exists() {
        let base = std::env::temp_dir().join(format!("omni_gameinfo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let game = base.join("Empires").join("empires");
        let project = base.join("Meine Karte.mapire");
        for dir in [&game, &project, &base.join("Empires").join("hl2")] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(game.join("materials_dir.vpk"), "x").unwrap();
        fs::write(
            game.join("gameinfo.txt"),
            "GameInfo\n{\nSearchPaths\n{\ngame |gameinfo_path|materials_dir.vpk\n\
             game |all_source_engine_paths|hl2\ngame |gameinfo_path|.\n}\n}\n",
        )
        .unwrap();
        let roots = std::slice::from_ref(&project);
        let staged = prepare_compile_gameinfo_dir(&game, &project, roots, false).expect("staged");
        let text = fs::read_to_string(staged.join("gameinfo.txt")).unwrap();
        let paths: Vec<&str> = text
            .lines()
            .filter_map(|l| l.split('"').nth(1))
            .filter(|p| p.contains('/'))
            .collect();
        assert_eq!(paths.len(), 4, "{text}");
        for path in paths {
            assert!(Path::new(path).exists(), "`{path}` does not exist:\n{text}");
        }
        let _ = fs::remove_dir_all(&base);
    }
}
