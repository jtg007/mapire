//! Cross-platform `studiomdl++` / `studiomdl` discovery and isolated subprocess runner
//! (Native Linux/Windows, Wine, and Proton; zero writes to Empires, Paket 7.1a).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::compiler::CompilerRuntime;
use crate::compiler_gameinfo::canonical_tool_path;
use crate::compiler_paths::{
    find_all_executables, is_windows_binary, resolve_runtime_and_launcher, to_wine_windows_path,
    tools_plusplus_auto_dirs,
};
use crate::vpk::AssetError;

/// Discovered `studiomdl++` or `studiomdl` toolchain and execution runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudioMdlToolchain {
    pub executable: PathBuf,
    pub is_plusplus: bool,
    pub runtime: CompilerRuntime,
    pub launcher: Vec<String>,
    pub env_overrides: Vec<(String, String)>,
}

impl StudioMdlToolchain {
    pub fn display_label(&self) -> String {
        let name = if self.is_plusplus {
            "studiomdl++"
        } else {
            "studiomdl"
        };
        format!("{name} ({})", self.runtime.label())
    }
}

/// Captured output from a `studiomdl` subprocess invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudioMdlRunOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
}

impl StudioMdlRunOutput {
    pub fn combined_log(&self) -> String {
        if self.stderr.is_empty() {
            self.stdout.clone()
        } else if self.stdout.is_empty() {
            self.stderr.clone()
        } else {
            format!("{}\n{}", self.stdout, self.stderr)
        }
    }
}

/// Auto-discover `studiomdl++` (preferred) or `studiomdl` / `studiomdl.exe` across explicit dirs,
/// env vars, game `bin/`, `~/.local/share/omni/tools++` (`%LOCALAPPDATA%\omni\tools++`), and `PATH`.
pub fn discover_studiomdl(
    game_dir: Option<&Path>,
    explicit_dir: Option<&Path>,
) -> Option<StudioMdlToolchain> {
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !search_dirs.contains(&p) {
            search_dirs.push(p);
        }
    };

    if let Some(dir) = explicit_dir {
        if dir.is_file() {
            if let Some(parent) = dir.parent() {
                let ref_game = game_dir.unwrap_or(parent);
                if let Some((runtime, launcher, env_overrides)) =
                    resolve_runtime_and_launcher(dir, ref_game)
                {
                    let is_pp = dir
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.to_ascii_lowercase().contains("++"));
                    return Some(StudioMdlToolchain {
                        executable: dir.to_path_buf(),
                        is_plusplus: is_pp,
                        runtime,
                        launcher,
                        env_overrides,
                    });
                }
            }
        } else {
            push_unique(dir.to_path_buf());
        }
    }

    if let Some(dir) = crate::user_paths::user_compiler_dir() {
        push_unique(dir);
    }

    for env_key in [
        "OMNI_STUDIOMDL_EXE",
        "MAPIRE_STUDIOMDL_EXE",
        "OMNI_COMPILER_DIR",
        "MAPIRE_COMPILER_DIR",
    ] {
        if let Some(raw) = env::var_os(env_key) {
            let p = PathBuf::from(raw);
            if p.is_file()
                && let Some((runtime, launcher, env_overrides)) =
                    resolve_runtime_and_launcher(&p, game_dir.unwrap_or(p.parent().unwrap_or(&p)))
            {
                let is_pp = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.to_ascii_lowercase().contains("++"));
                return Some(StudioMdlToolchain {
                    executable: p,
                    is_plusplus: is_pp,
                    runtime,
                    launcher,
                    env_overrides,
                });
            }
            if p.is_dir() {
                push_unique(p);
            }
        }
    }

    if let Some(gd) = game_dir {
        let root = gd.parent().unwrap_or(gd);
        push_unique(root.join("bin"));
        push_unique(gd.join("bin"));
    }
    for d in tools_plusplus_auto_dirs() {
        push_unique(d);
    }
    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            push_unique(dir);
        }
    }

    let dummy_game = game_dir.unwrap_or_else(|| Path::new("."));
    for plusplus in [true, false] {
        let stem = if plusplus { "studiomdl++" } else { "studiomdl" };
        for exe in find_all_executables(&search_dirs, stem) {
            let Some((runtime, launcher, env_overrides)) =
                resolve_runtime_and_launcher(&exe, dummy_game)
            else {
                continue;
            };
            // On Linux, ignore stray Windows .exe if neither Wine nor Proton matched.
            if !cfg!(windows) && is_windows_binary(&exe) && !runtime.uses_windows_paths() {
                continue;
            }
            return Some(StudioMdlToolchain {
                executable: exe,
                is_plusplus: plusplus,
                runtime,
                launcher,
                env_overrides,
            });
        }
    }
    None
}

/// Run `studiomdl++` / `studiomdl` against an isolated `staging_game_dir` and `qc_path`.
pub fn run_studiomdl(
    tc: &StudioMdlToolchain,
    staging_game_dir: &Path,
    qc_path: &Path,
) -> Result<StudioMdlRunOutput, AssetError> {
    run_studiomdl_with_flags(tc, staging_game_dir, qc_path, false)
}

/// Like [`run_studiomdl`], optionally adding `-fullcollide` when a model has `> 20` convex hulls.
pub fn run_studiomdl_with_flags(
    tc: &StudioMdlToolchain,
    staging_game_dir: &Path,
    qc_path: &Path,
    full_collide: bool,
) -> Result<StudioMdlRunOutput, AssetError> {
    let abs_game = canonical_tool_path(staging_game_dir);
    let abs_qc = canonical_tool_path(qc_path);
    let uses_win = tc.runtime.uses_windows_paths();
    let game_arg = if uses_win {
        to_wine_windows_path(&abs_game)
    } else {
        abs_game.to_string_lossy().into_owned()
    };
    let qc_arg = if uses_win {
        to_wine_windows_path(&abs_qc)
    } else {
        abs_qc.to_string_lossy().into_owned()
    };

    let mut cmd = if let Some((first, rest)) = tc.launcher.split_first() {
        let mut c = Command::new(first);
        c.args(rest);
        c.arg(&tc.executable);
        c
    } else {
        Command::new(&tc.executable)
    };
    cmd.arg("-nop4");
    if full_collide {
        cmd.arg("-fullcollide");
    }
    cmd.args(["-game", &game_arg, &qc_arg]);
    if let Some(parent) = tc.executable.parent()
        && parent.is_dir()
    {
        cmd.current_dir(parent);
    }
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    for (k, v) in &tc.env_overrides {
        cmd.env(k, v);
    }

    let t0 = Instant::now();
    let output = cmd.output().map_err(|err| {
        AssetError::InvalidFormat(format!(
            "failed to launch `{}`: {err}",
            tc.executable.display()
        ))
    })?;
    let duration_ms = t0.elapsed().as_millis() as u64;
    let exit_code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let res = StudioMdlRunOutput {
        exit_code,
        stdout,
        stderr,
        duration_ms,
    };
    if exit_code != 0 {
        let log = res.combined_log();
        let tail: Vec<&str> = log.lines().rev().take(16).collect();
        let tail_joined = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
        return Err(AssetError::InvalidFormat(format!(
            "{} exited with code {exit_code}:\n{tail_joined}",
            tc.display_label()
        )));
    }
    Ok(res)
}

static ISOLATED_SEQ: AtomicU64 = AtomicU64::new(0);
const ISOLATED_COMPANION_SUFFIXES: &[&str] =
    &[".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".phy"];
const ISOLATED_GAMEINFO: &str = "\"GameInfo\"\n{\n\tgame\t\"Omni StudioMDL Staging\"\n\ttype\tmultiplayer_only\n\tFileSystem\n\t{\n\t\tSteamAppId\t17740\n\t\tSearchPaths\n\t\t{\n\t\t\tmod+mod_write+default_write_path\t|gameinfo_path|.\n\t\t\tgame+game_write\t|gameinfo_path|.\n\t\t}\n\t}\n}\n";

struct TempStageGuard(PathBuf);
impl Drop for TempStageGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Parameters for [`compile_isolated_qc`].
pub(crate) struct IsolatedQcCompile<'a> {
    pub tag: &'a str,
    pub out_rel_stem: &'a str,
    pub file_stem: &'a str,
    pub qc_text: &'a str,
    pub visual_smd: &'a str,
    pub collision_smd: Option<&'a str>,
    pub full_collide: bool,
}

/// Compile `req.qc_text` + `req.visual_smd` (+ optional `req.collision_smd`) inside an isolated
/// throwaway `-game` temp directory (0 writes to Empires!), returning all emitted model companion
/// binaries keyed by `models/<out_rel_stem><suffix>`.
pub(crate) fn compile_isolated_qc(
    tc: &StudioMdlToolchain,
    req: &IsolatedQcCompile<'_>,
) -> Result<(std::collections::BTreeMap<String, Vec<u8>>, String), AssetError> {
    let seq = ISOLATED_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_root =
        env::temp_dir().join(format!("omni_mdl_{}_{}_{seq}", req.tag, std::process::id()));
    let _guard = TempStageGuard(tmp_root.clone());
    let stage_game = tmp_root.join("game");
    let stage_src = tmp_root.join("src");
    let rel_parent = Path::new(req.out_rel_stem)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let out_dir = stage_game.join("models").join(rel_parent);
    fs::create_dir_all(&stage_src)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(stage_game.join("gameinfo.txt"), ISOLATED_GAMEINFO)?;
    fs::write(stage_src.join("visual.smd"), req.visual_smd)?;
    if let Some(col) = req.collision_smd {
        fs::write(stage_src.join("collision.smd"), col)?;
    }
    let qc_path = stage_src.join(format!("{}.qc", req.file_stem));
    fs::write(&qc_path, req.qc_text)?;

    let run = run_studiomdl_with_flags(tc, &stage_game, &qc_path, req.full_collide)?;
    let mut out = std::collections::BTreeMap::new();
    for suf in ISOLATED_COMPANION_SUFFIXES {
        let f = out_dir.join(format!("{}{suf}", req.file_stem));
        if f.is_file() {
            out.insert(format!("models/{}{suf}", req.out_rel_stem), fs::read(f)?);
        }
    }
    Ok((out, run.combined_log()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_plusplus_auto_dirs_are_non_empty() {
        let dirs = tools_plusplus_auto_dirs();
        if cfg!(windows) || env::var_os("HOME").is_some() || env::var_os("XDG_DATA_HOME").is_some()
        {
            assert!(!dirs.is_empty());
        }
    }
}
