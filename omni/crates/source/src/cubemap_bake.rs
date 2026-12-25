//! Automated two-pass HDR+LDR Source Engine `buildcubemaps` planner, runner & BSP inspector.
//!
//! Source Engine has no headless CLI for `buildcubemaps`; this module stages temporary
//! `cfg/_omni_buildcubemaps_{hdr,ldr}.cfg` scripts, launches the client safely (shell-free)
//! across Windows, Proton, Wine, Native Linux, or Steam CLI, cleans up temporary scripts
//! unconditionally, and re-inspects Lump 40 cubemap VTF counts.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::bsp_pak::list_bsp_pakfile_names;
use crate::game_launch::EMPIRES_STEAM_APP_ID;
use crate::user_paths::steam_roots;
use crate::vpk::AssetError;

const TEMP_SCRIPT_PREFIX: &str = "_omni_buildcubemaps_";
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Client execution mechanism chosen for automated `buildcubemaps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CubemapBakeMode {
    WindowsDirect,
    Proton,
    Wine,
    NativeLinux,
    SteamCli,
    Unavailable,
}

/// One shell-free `buildcubemaps` pass (HDR `mat_hdr_level 2` or LDR `mat_hdr_level 0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CubemapBakePass {
    pub label: String,
    pub hdr_level: u8,
    pub script_name: String,
    pub script_text: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub working_dir: PathBuf,
    pub env_overrides: Vec<(String, String)>,
}

/// Complete two-pass (HDR + LDR) cubemap bake plan produced by [`plan_cubemap_bake`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CubemapBakePlan {
    pub mode: CubemapBakeMode,
    pub map_name: String,
    pub game_dir: PathBuf,
    pub bsp_path: PathBuf,
    pub passes: Vec<CubemapBakePass>,
    pub display_text: String,
    pub diagnostic: Option<String>,
}

/// Before/after BSP cubemap inspection and pass results from [`run_cubemap_bake`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CubemapBakeReport {
    pub map_name: String,
    pub mode: CubemapBakeMode,
    pub passes_run: Vec<String>,
    pub ldr_cubemaps_before: usize,
    pub hdr_cubemaps_before: usize,
    pub ldr_cubemaps_after: usize,
    pub hdr_cubemaps_after: usize,
    pub success: bool,
    pub error: Option<String>,
}

/// Count packed `(ldr_count, hdr_count)` cubemap VTFs inside BSP Lump 40 for `bsp_path`.
pub fn inspect_bsp_packed_cubemaps(bsp_path: &Path) -> Result<(usize, usize), AssetError> {
    let bytes = fs::read(bsp_path)?;
    let names = list_bsp_pakfile_names(&bytes)?;
    let stem = bsp_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let prefix = format!("materials/maps/{stem}/");

    let (mut ldr, mut hdr) = (0usize, 0usize);
    for entry in names {
        let low = entry.to_ascii_lowercase();
        let Some(file) = low.strip_prefix(&prefix) else {
            continue;
        };
        if file.contains('/') {
            continue;
        }
        if let Some(base) = file.strip_suffix(".hdr.vtf") {
            if is_cubemap_coord_stem(base) {
                hdr += 1;
            }
        } else if let Some(base) = file.strip_suffix(".vtf")
            && is_cubemap_coord_stem(base)
        {
            ldr += 1;
        }
    }
    Ok((ldr, hdr))
}

/// Build cross-platform HDR (`mat_hdr_level 2`) + LDR (`mat_hdr_level 0`) `buildcubemaps` plans.
pub fn plan_cubemap_bake(
    map_name: &str,
    game_dir: &Path,
    bsp_path: &Path,
    hdr: bool,
    ldr: bool,
) -> CubemapBakePlan {
    let clean_name = sanitize_map_name_local(map_name);
    let empires_root = game_dir.parent().unwrap_or(game_dir).to_path_buf();
    if clean_name.is_empty() {
        return unavailable(
            clean_name,
            game_dir,
            bsp_path,
            "map name must be non-empty [a-z0-9_]+".to_owned(),
        );
    }
    if !hdr && !ldr {
        return unavailable(
            clean_name,
            game_dir,
            bsp_path,
            "at least one cubemap pass (hdr or ldr) must be enabled".to_owned(),
        );
    }

    let Some(ClientLauncher {
        mode,
        program,
        prefix_args,
        env_overrides,
    }) = discover_client_launcher(game_dir, &empires_root)
    else {
        return unavailable(
            clean_name,
            game_dir,
            bsp_path,
            "no Empires client (hl2.exe/hl2.sh), Proton, Wine, or Steam CLI found for buildcubemaps".to_owned(),
        );
    };

    let game_arg = if game_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("empires"))
    {
        "./empires".to_owned()
    } else {
        game_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("empires")
            .to_owned()
    };

    let mut pass_specs: Vec<(&str, u8)> = Vec::new();
    if hdr {
        pass_specs.push(("hdr", 2));
    }
    if ldr {
        pass_specs.push(("ldr", 0));
    }

    let mut passes = Vec::with_capacity(pass_specs.len());
    for (label, hdr_level) in pass_specs {
        let script_name = format!("{TEMP_SCRIPT_PREFIX}{label}.cfg");
        let script_text = format!(
            "sv_lan 1\nsv_cheats 1\nmat_specular 0\nmat_hdr_level {hdr_level}\nmap {clean_name}\nbuildcubemaps\nquit\n"
        );
        let mut args = prefix_args.clone();
        if mode == CubemapBakeMode::SteamCli {
            args.extend([
                "-applaunch".to_owned(),
                EMPIRES_STEAM_APP_ID.to_owned(),
                "-novid".to_owned(),
                "-windowed".to_owned(),
                "-w".to_owned(),
                "800".to_owned(),
                "-h".to_owned(),
                "600".to_owned(),
                "+exec".to_owned(),
                script_name.clone(),
            ]);
        } else {
            args.extend([
                "-game".to_owned(),
                game_arg.clone(),
                "-steam".to_owned(),
                "-nobreakpad".to_owned(),
                "-novid".to_owned(),
                "-windowed".to_owned(),
                "-w".to_owned(),
                "800".to_owned(),
                "-h".to_owned(),
                "600".to_owned(),
                "+exec".to_owned(),
                script_name.clone(),
            ]);
        }
        passes.push(CubemapBakePass {
            label: label.to_owned(),
            hdr_level,
            script_name,
            script_text,
            program: program.clone(),
            args,
            working_dir: empires_root.clone(),
            env_overrides: env_overrides.clone(),
        });
    }

    let pass_labels: Vec<&str> = passes.iter().map(|p| p.label.as_str()).collect();
    let display_text = format!(
        "{mode:?} — {} buildcubemaps ({clean_name})",
        pass_labels.join("+")
    );
    let inspect_bsp = resolve_cubemap_inspect_bsp(game_dir, &clean_name, bsp_path);
    CubemapBakePlan {
        mode,
        map_name: clean_name,
        game_dir: game_dir.to_path_buf(),
        bsp_path: inspect_bsp,
        passes,
        display_text,
        diagnostic: None,
    }
}

/// Execute `plan`, writing temporary `cfg/` scripts, cleaning them up unconditionally, and
/// re-inspecting BSP Lump 40 cubemap VTF counts afterwards.
pub fn run_cubemap_bake(
    plan: &CubemapBakePlan,
    timeout_secs: u64,
) -> Result<CubemapBakeReport, AssetError> {
    if plan.mode == CubemapBakeMode::Unavailable || plan.passes.is_empty() {
        return Err(AssetError::InvalidFormat(
            plan.diagnostic
                .clone()
                .unwrap_or_else(|| "cubemap bake plan is unavailable".to_owned()),
        ));
    }
    let inspect_bsp = resolve_cubemap_inspect_bsp(&plan.game_dir, &plan.map_name, &plan.bsp_path);
    let (ldr_before, hdr_before) = inspect_bsp_packed_cubemaps(&inspect_bsp).unwrap_or((0, 0));
    let cfg_dir = plan.game_dir.join("cfg");
    fs::create_dir_all(&cfg_dir)?;

    let mut guard = TempScriptGuard { paths: Vec::new() };
    let mut passes_run = Vec::with_capacity(plan.passes.len());
    let mut failure: Option<String> = None;
    let timeout = Duration::from_secs(timeout_secs.max(1));

    for pass in &plan.passes {
        let script_path = cfg_dir.join(&pass.script_name);
        atomic_write_bytes(&script_path, pass.script_text.as_bytes())?;
        guard.paths.push(script_path);

        let mut cmd = Command::new(&pass.program);
        cmd.current_dir(&pass.working_dir)
            .args(&pass.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in &pass.env_overrides {
            cmd.env(k, v);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                failure = Some(format!(
                    "failed to spawn `{}` for {} pass: {err}",
                    pass.program.display(),
                    pass.label
                ));
                break;
            }
        };

        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Ok(Some(st)),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Ok(None);
                }
                Ok(None) => thread::sleep(POLL_INTERVAL),
                Err(err) => break Err(err),
            }
        };
        passes_run.push(pass.label.clone());

        match status {
            Ok(Some(st)) if st.success() => {}
            Ok(Some(st)) => {
                failure = Some(format!(
                    "{} buildcubemaps pass exited with status {st}",
                    pass.label
                ));
                break;
            }
            Ok(None) => {
                failure = Some(format!(
                    "{} buildcubemaps pass timed out after {timeout_secs}s",
                    pass.label
                ));
                break;
            }
            Err(err) => {
                failure = Some(format!(
                    "error waiting on {} buildcubemaps pass: {err}",
                    pass.label
                ));
                break;
            }
        }
    }

    drop(guard);
    let (ldr_after, hdr_after) = inspect_bsp_packed_cubemaps(&inspect_bsp).unwrap_or((0, 0));
    Ok(CubemapBakeReport {
        map_name: plan.map_name.clone(),
        mode: plan.mode,
        passes_run,
        ldr_cubemaps_before: ldr_before,
        hdr_cubemaps_before: hdr_before,
        ldr_cubemaps_after: ldr_after,
        hdr_cubemaps_after: hdr_after,
        success: failure.is_none(),
        error: failure,
    })
}

fn resolve_cubemap_inspect_bsp(game_dir: &Path, map_name: &str, fallback_bsp: &Path) -> PathBuf {
    let deployed = game_dir.join("maps").join(format!("{map_name}.bsp"));
    if deployed.is_file() {
        deployed
    } else {
        fallback_bsp.to_path_buf()
    }
}

struct TempScriptGuard {
    paths: Vec<PathBuf>,
}

impl Drop for TempScriptGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = fs::remove_file(p);
        }
    }
}

fn unavailable(map_name: String, game_dir: &Path, bsp_path: &Path, msg: String) -> CubemapBakePlan {
    CubemapBakePlan {
        mode: CubemapBakeMode::Unavailable,
        map_name,
        game_dir: game_dir.to_path_buf(),
        bsp_path: bsp_path.to_path_buf(),
        passes: Vec::new(),
        display_text: format!("Unavailable — {msg}"),
        diagnostic: Some(msg),
    }
}

struct ClientLauncher {
    mode: CubemapBakeMode,
    program: PathBuf,
    prefix_args: Vec<String>,
    env_overrides: Vec<(String, String)>,
}

fn discover_client_launcher(game_dir: &Path, empires_root: &Path) -> Option<ClientLauncher> {
    let steam_env = vec![
        ("SteamAppId".to_owned(), EMPIRES_STEAM_APP_ID.to_owned()),
        ("SteamGameId".to_owned(), EMPIRES_STEAM_APP_ID.to_owned()),
    ];
    let hl2_exe = empires_root.join("hl2.exe");

    if cfg!(windows) {
        if hl2_exe.is_file() {
            return Some(ClientLauncher {
                mode: CubemapBakeMode::WindowsDirect,
                program: hl2_exe,
                prefix_args: Vec::new(),
                env_overrides: steam_env,
            });
        }
        return find_path_exec(&["steam.exe"]).map(|program| ClientLauncher {
            mode: CubemapBakeMode::SteamCli,
            program,
            prefix_args: Vec::new(),
            env_overrides: Vec::new(),
        });
    }

    for native in ["hl2.sh", "hl2_linux"] {
        let cand = empires_root.join(native);
        if cand.is_file() {
            return Some(ClientLauncher {
                mode: CubemapBakeMode::NativeLinux,
                program: cand,
                prefix_args: Vec::new(),
                env_overrides: steam_env,
            });
        }
    }

    if hl2_exe.is_file() {
        if let Some((proton, compat, client_root)) = find_proton_for_game(game_dir) {
            let mut env_ov = steam_env;
            if let Some(c) = compat {
                env_ov.push((
                    "STEAM_COMPAT_DATA_PATH".to_owned(),
                    c.to_string_lossy().into_owned(),
                ));
            }
            if let Some(r) = client_root {
                env_ov.push((
                    "STEAM_COMPAT_CLIENT_INSTALL_PATH".to_owned(),
                    r.to_string_lossy().into_owned(),
                ));
            }
            return Some(ClientLauncher {
                mode: CubemapBakeMode::Proton,
                program: proton,
                prefix_args: vec!["run".to_owned(), hl2_exe.to_string_lossy().into_owned()],
                env_overrides: env_ov,
            });
        }
        if let Some(wine) = find_path_exec(&["wine", "wine64"]) {
            return Some(ClientLauncher {
                mode: CubemapBakeMode::Wine,
                program: wine,
                prefix_args: vec![hl2_exe.to_string_lossy().into_owned()],
                env_overrides: steam_env,
            });
        }
    }

    find_path_exec(&["steam"]).map(|program| ClientLauncher {
        mode: CubemapBakeMode::SteamCli,
        program,
        prefix_args: Vec::new(),
        env_overrides: Vec::new(),
    })
}

fn find_proton_for_game(game_dir: &Path) -> Option<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
    let steamapps = game_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|s| s.to_str()) == Some("steamapps"));
    let compat = steamapps
        .map(|sa| sa.join("compatdata").join(EMPIRES_STEAM_APP_ID))
        .filter(|p| p.is_dir());
    let mut search_roots = steam_roots();
    if let Some(sa) = steamapps.and_then(Path::parent) {
        search_roots.insert(0, sa.to_path_buf());
    }
    for root in &search_roots {
        let common = root.join("steamapps").join("common");
        let Ok(entries) = fs::read_dir(&common) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path().join("proton");
            if p.is_file() {
                return Some((p, compat.clone(), Some(root.clone())));
            }
        }
    }
    None
}

fn find_path_exec(names: &[&str]) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for name in names {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn is_cubemap_coord_stem(stem: &str) -> bool {
    let Some(coords) = stem.strip_prefix('c') else {
        return false;
    };
    let mut parts = coords.split('_');
    let ok = parts.by_ref().take(3).all(|p| p.parse::<i32>().is_ok()) && parts.next().is_none();
    ok && coords.matches('_').count() == 2
}

fn sanitize_map_name_local(raw: &str) -> String {
    let clean = raw
        .trim()
        .strip_suffix(".bsp")
        .unwrap_or(raw.trim())
        .to_ascii_lowercase();
    if clean
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        clean
    } else {
        String::new()
    }
}
