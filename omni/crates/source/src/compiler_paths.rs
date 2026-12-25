//! Cross-platform Source compiler discovery and runtime selection (`omni-source`, Paket 3.3).

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::compiler::{CompilerRuntime, CompilerToolchain};
pub use crate::compiler_gameinfo::{
    generate_posix_gameinfo, prepare_compile_gameinfo_dir, prepare_posix_gameinfo_dir,
    to_wine_windows_path,
};
use crate::user_paths::{steam_library_paths, user_compiler_dir};

/// Auto-discover `vbsp++`/`vvis++`/`vrad++` (preferred if installed in `OMNI_COMPILER_DIR`,
/// beside Empires, or in `PATH`), falling back to Empires' `vbsp`/`vvis`/`vrad`.
pub fn discover_compiler_toolchain(game_dir: &Path) -> Option<CompilerToolchain> {
    discover_compiler_toolchain_with_override(game_dir, None)
}

/// Like [`discover_compiler_toolchain`], checking `explicit_dir` (e.g. from UI/CLI/test) first.
pub fn discover_compiler_toolchain_with_override(
    game_dir: &Path,
    explicit_dir: Option<&Path>,
) -> Option<CompilerToolchain> {
    let empires_root = game_dir.parent().unwrap_or(game_dir);
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = explicit_dir {
        search_dirs.push(dir.to_path_buf());
    }
    if let Some(dir) = user_compiler_dir()
        && !search_dirs.contains(&dir)
    {
        search_dirs.push(dir);
    }
    for env_key in ["OMNI_COMPILER_DIR", "MAPIRE_COMPILER_DIR"] {
        if let Some(raw) = env::var_os(env_key) {
            let p = PathBuf::from(raw);
            if p.is_dir() && !search_dirs.contains(&p) {
                search_dirs.push(p);
            }
        }
    }
    for d in [empires_root.join("bin"), game_dir.join("bin")] {
        if !search_dirs.contains(&d) {
            search_dirs.push(d);
        }
    }
    for d in tools_plusplus_auto_dirs() {
        if !search_dirs.contains(&d) {
            search_dirs.push(d);
        }
    }
    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            if !search_dirs.contains(&dir) {
                search_dirs.push(dir);
            }
        }
    }

    for plusplus in [true, false] {
        for vbsp in find_all_executables(&search_dirs, if plusplus { "vbsp++" } else { "vbsp" }) {
            let Some((runtime, launcher, env_overrides)) =
                resolve_runtime_and_launcher(&vbsp, game_dir)
            else {
                continue;
            };
            let want_win = is_windows_binary(&vbsp);
            let suffix = if plusplus { "++" } else { "" };
            let vvis = find_matching_tool(&vbsp, &search_dirs, &format!("vvis{suffix}"), want_win);
            let vrad = find_matching_tool(&vbsp, &search_dirs, &format!("vrad{suffix}"), want_win);
            return Some(CompilerToolchain {
                vbsp,
                vvis,
                vrad,
                is_plusplus: plusplus,
                runtime,
                launcher,
                env_overrides,
            });
        }
    }
    None
}

/// Standard Omni `Tools++` auto-scan directories (`BAUPLAN.md` §8.2, Windows & Linux).
pub(crate) fn tools_plusplus_auto_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if cfg!(windows) {
        if let Some(local_app) = env::var_os("LOCALAPPDATA") {
            let base = PathBuf::from(local_app).join("omni").join("tools++");
            dirs.push(base.join("tools++_win64"));
            dirs.push(base);
        }
    } else {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME") {
            let base = PathBuf::from(xdg).join("omni").join("tools++");
            dirs.push(base.join("tools++_linux"));
            dirs.push(base.join("tools++_win64"));
            dirs.push(base);
        }
        if let Some(home) = env::var_os("HOME") {
            let base = PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("omni")
                .join("tools++");
            for cand in [base.join("tools++_linux"), base.join("tools++_win64"), base] {
                if !dirs.contains(&cand) {
                    dirs.push(cand);
                }
            }
        }
    }
    dirs
}

pub(crate) fn find_all_executables(dirs: &[PathBuf], stem: &str) -> Vec<PathBuf> {
    let names = if cfg!(windows) {
        [format!("{stem}.exe"), stem.to_owned()]
    } else {
        [stem.to_owned(), format!("{stem}.exe")]
    };
    let mut out = Vec::new();
    for dir in dirs {
        for name in &names {
            let p = dir.join(name);
            if p.is_file() && !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

fn find_matching_tool(
    vbsp: &Path,
    dirs: &[PathBuf],
    stem: &str,
    want_windows_abi: bool,
) -> Option<PathBuf> {
    let mut ordered_dirs = Vec::with_capacity(dirs.len() + 1);
    if let Some(parent) = vbsp.parent() {
        ordered_dirs.push(parent.to_path_buf());
    }
    for d in dirs {
        if !ordered_dirs.contains(d) {
            ordered_dirs.push(d.clone());
        }
    }
    find_all_executables(&ordered_dirs, stem)
        .into_iter()
        .find(|cand| is_windows_binary(cand) == want_windows_abi)
}

/// Inspects file header magic (`MZ` vs `\x7fELF`) with `.exe` fallback to classify Windows binaries.
pub fn is_windows_binary(exe: &Path) -> bool {
    if let Ok(mut f) = fs::File::open(exe) {
        let mut sig = [0u8; 4];
        if let Ok(n) = f.read(&mut sig) {
            if n >= 2 && &sig[..2] == b"MZ" {
                return true;
            }
            if n >= 4 && &sig[..4] == b"\x7fELF" {
                return false;
            }
        }
    }
    exe.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
}

pub(crate) type ResolvedRuntime = (CompilerRuntime, Vec<String>, Vec<(String, String)>);

pub(crate) fn resolve_runtime_and_launcher(exe: &Path, game_dir: &Path) -> Option<ResolvedRuntime> {
    if cfg!(windows) || !is_windows_binary(exe) {
        return Some((CompilerRuntime::Native, Vec::new(), Vec::new()));
    }

    let prefer_proton = env::var("OMNI_COMPILER_RUNTIME")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("proton"));

    if prefer_proton && let Some(p) = discover_proton_runtime(game_dir) {
        return Some(p);
    }
    if let Some(wine) = find_in_path(&["wine", "wine64"]) {
        let mut env_ov = Vec::new();
        if env::var_os("WINEDEBUG").is_none() {
            env_ov.push(("WINEDEBUG".to_owned(), "-all".to_owned()));
        }
        return Some((
            CompilerRuntime::Wine,
            vec![wine.to_string_lossy().into_owned()],
            env_ov,
        ));
    }
    discover_proton_runtime(game_dir)
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_os = env::var_os("PATH")?;
    for name in names {
        for dir in env::split_paths(&path_os) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn discover_proton_runtime(game_dir: &Path) -> Option<ResolvedRuntime> {
    let libs = steam_library_paths();
    let mut candidates: Vec<(u8, String, PathBuf)> = Vec::new();
    let mut compat_data: Option<PathBuf> = None;
    let mut steam_root: Option<PathBuf> = None;

    for lib in &libs {
        let cd = lib.join("steamapps").join("compatdata").join("17740");
        if cd.is_dir() && compat_data.is_none() {
            compat_data = Some(cd);
        }
        if steam_root.is_none()
            && (lib.join("steam.sh").is_file() || lib.join("steamapps").is_dir())
        {
            steam_root = Some(lib.clone());
        }
        let common = lib.join("steamapps").join("common");
        let Ok(entries) = fs::read_dir(&common) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.to_ascii_lowercase().starts_with("proton") {
                let runner = entry.path().join("proton");
                if runner.is_file() {
                    let prio = if name.to_ascii_lowercase().contains("experimental") {
                        0
                    } else {
                        1
                    };
                    candidates.push((prio, name, runner));
                }
            }
        }
    }
    if compat_data.is_none()
        && let Some(parent) = game_dir.ancestors().find(|p| p.join("steamapps").is_dir())
    {
        let cd = parent.join("steamapps").join("compatdata").join("17740");
        if cd.is_dir() {
            compat_data = Some(cd);
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let runner = candidates.into_iter().next()?.2;

    let mut env_ov = Vec::new();
    if let Some(cd) = &compat_data {
        env_ov.push((
            "STEAM_COMPAT_DATA_PATH".to_owned(),
            cd.to_string_lossy().into_owned(),
        ));
    }
    if let Some(root) = &steam_root {
        env_ov.push((
            "STEAM_COMPAT_CLIENT_INSTALL_PATH".to_owned(),
            root.to_string_lossy().into_owned(),
        ));
    }
    if env::var_os("WINEDEBUG").is_none() {
        env_ov.push(("WINEDEBUG".to_owned(), "-all".to_owned()));
    }
    Some((
        CompilerRuntime::Proton {
            compat_data,
            steam_client_root: steam_root,
        },
        vec![runner.to_string_lossy().into_owned(), "run".to_owned()],
        env_ov,
    ))
}
