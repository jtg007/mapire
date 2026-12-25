//! Cross-platform, shell-free Empires game launch options & process launcher (Paket 3.3).

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::compiler::parse_safe_cli_args;
use crate::user_paths::steam_roots;
use crate::vbsp::VbspError;

pub const EMPIRES_STEAM_APP_ID: &str = "17740";
const EMPIRES_STEAM_GAME_ARG: &str = "./empires";
const EMPIRES_DEFAULT_FLAGS: &[&str] = &[
    "-steam",
    "-nobreakpad",
    "-forceallmips",
    "+r_hunkalloclightmaps",
    "0",
];
pub const MIN_LAUNCH_RESOLUTION: u32 = 320;
pub const MAX_LAUNCH_RESOLUTION: u32 = 16_384;

/// Window / display mode passed to Empires on launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayModeOption {
    #[default]
    SteamDefault,
    Windowed,
    Borderless,
    Fullscreen,
}

impl DisplayModeOption {
    pub const ALL: [Self; 4] = [
        Self::SteamDefault,
        Self::Windowed,
        Self::Borderless,
        Self::Fullscreen,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SteamDefault => "steam_default",
            Self::Windowed => "windowed",
            Self::Borderless => "borderless",
            Self::Fullscreen => "fullscreen",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "steam_default" | "default" | "steam" => Some(Self::SteamDefault),
            "windowed" | "window" => Some(Self::Windowed),
            "borderless" | "noborder" => Some(Self::Borderless),
            "fullscreen" | "full" => Some(Self::Fullscreen),
            _ => None,
        }
    }
}

/// Serializable Empires game launch options (`BAUPLAN.md` Paket 3.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameLaunchOptions {
    #[serde(default)]
    pub display_mode: DisplayModeOption,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub extra_args: String,
    #[serde(default = "default_true")]
    pub prefer_steam: bool,
}

fn default_true() -> bool {
    true
}

impl Default for GameLaunchOptions {
    fn default() -> Self {
        Self {
            display_mode: DisplayModeOption::SteamDefault,
            width: None,
            height: None,
            extra_args: String::new(),
            prefer_steam: true,
        }
    }
}

impl GameLaunchOptions {
    pub fn validate(&self) -> Result<(), String> {
        if self.width.is_some() != self.height.is_some() {
            return Err("both width and height must be set together".to_owned());
        }
        for (name, dim) in [("width", self.width), ("height", self.height)] {
            if let Some(v) = dim
                && !(MIN_LAUNCH_RESOLUTION..=MAX_LAUNCH_RESOLUTION).contains(&v)
            {
                return Err(format!(
                    "{name} must be between {MIN_LAUNCH_RESOLUTION} and {MAX_LAUNCH_RESOLUTION}, got {v}"
                ));
            }
        }
        parse_safe_cli_args(&self.extra_args)?;
        Ok(())
    }

    pub fn to_cli_args(&self) -> Result<Vec<String>, String> {
        self.validate()?;
        let mut args = Vec::new();
        match self.display_mode {
            DisplayModeOption::SteamDefault => {}
            DisplayModeOption::Windowed => args.push("-windowed".to_owned()),
            DisplayModeOption::Borderless => {
                args.push("-windowed".to_owned());
                args.push("-noborder".to_owned());
            }
            DisplayModeOption::Fullscreen => args.push("-fullscreen".to_owned()),
        }
        if let (Some(w), Some(h)) = (self.width, self.height) {
            args.push("-w".to_owned());
            args.push(w.to_string());
            args.push("-h".to_owned());
            args.push(h.to_string());
        }
        args.extend(parse_safe_cli_args(&self.extra_args)?);
        Ok(args)
    }
}

/// Mechanism selected to launch Empires cleanly without a shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchMode {
    SteamCli,
    SteamUri,
    WindowsDirect,
    NativeLinux,
    Wine,
}

/// Shell-free launch specification for Empires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    pub mode: LaunchMode,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub working_dir: PathBuf,
    pub env_overrides: Vec<(String, String)>,
    pub display_text: String,
}

/// Build a safe, shell-free Empires launch plan using default [`GameLaunchOptions`].
pub fn build_launch_plan(game_dir: &Path, map_name: &str) -> Result<LaunchPlan, VbspError> {
    build_launch_plan_with_options(game_dir, map_name, &GameLaunchOptions::default())
}

/// Build a cross-platform, shell-free Empires launch plan honoring resolution, display mode,
/// extra launch flags, and Steam vs direct preference.
pub fn build_launch_plan_with_options(
    game_dir: &Path,
    map_name: &str,
    options: &GameLaunchOptions,
) -> Result<LaunchPlan, VbspError> {
    validate_map_name(map_name)?;
    let opt_args = options
        .to_cli_args()
        .map_err(|msg| VbspError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg)))?;
    let empires_root = game_dir.parent().unwrap_or(game_dir).to_path_buf();
    let game_arg = direct_game_arg(game_dir);
    let map_args = build_map_args(map_name, &opt_args);
    let direct_args = build_direct_empires_args(&game_arg, map_name, &opt_args);
    let steam_env = vec![
        ("SteamAppId".to_owned(), EMPIRES_STEAM_APP_ID.to_owned()),
        ("SteamGameId".to_owned(), EMPIRES_STEAM_APP_ID.to_owned()),
    ];

    let try_steam_cli = || -> Option<LaunchPlan> {
        let (prog, mut args) = find_steam_command(game_dir)?;
        args.push("-applaunch".to_owned());
        args.push(EMPIRES_STEAM_APP_ID.to_owned());
        args.extend(map_args.clone());
        Some(LaunchPlan {
            mode: LaunchMode::SteamCli,
            program: prog,
            args,
            working_dir: empires_root.clone(),
            env_overrides: Vec::new(),
            display_text: format!("Steam — App {EMPIRES_STEAM_APP_ID} +map {map_name}"),
        })
    };

    let try_direct = || -> Option<LaunchPlan> {
        if cfg!(windows) {
            let hl2_exe = empires_root.join("hl2.exe");
            if !hl2_exe.is_file() {
                return None;
            }
            return Some(LaunchPlan {
                mode: LaunchMode::WindowsDirect,
                program: hl2_exe,
                args: direct_args.clone(),
                working_dir: empires_root.clone(),
                env_overrides: steam_env.clone(),
                display_text: format!("Windows direct — hl2.exe +map {map_name}"),
            });
        }
        for name in ["hl2.sh", "hl2_linux"] {
            let cand = empires_root.join(name);
            if cand.is_file() {
                return Some(LaunchPlan {
                    mode: LaunchMode::NativeLinux,
                    program: cand,
                    args: direct_args.clone(),
                    working_dir: empires_root.clone(),
                    env_overrides: steam_env.clone(),
                    display_text: format!("Native Linux — {name} +map {map_name}"),
                });
            }
        }
        let hl2_exe = empires_root.join("hl2.exe");
        if hl2_exe.is_file()
            && let Some(wine) = find_path_executable(&["wine", "wine64"])
        {
            let mut w_args = vec![hl2_exe.to_string_lossy().into_owned()];
            w_args.extend(direct_args.clone());
            return Some(LaunchPlan {
                mode: LaunchMode::Wine,
                program: wine,
                args: w_args,
                working_dir: empires_root.clone(),
                env_overrides: steam_env.clone(),
                display_text: format!("Wine — hl2.exe +map {map_name}"),
            });
        }
        None
    };

    let try_steam_uri = || -> Option<LaunchPlan> {
        if cfg!(windows) {
            return None;
        }
        let xdg = find_path_executable(&["xdg-open"])?;
        let uri = build_steam_uri(&map_args);
        Some(LaunchPlan {
            mode: LaunchMode::SteamUri,
            program: xdg,
            args: vec![uri],
            working_dir: empires_root.clone(),
            env_overrides: Vec::new(),
            display_text: format!("Steam URI — +map {map_name}"),
        })
    };

    let plan = if options.prefer_steam {
        try_steam_cli().or_else(try_steam_uri).or_else(try_direct)
    } else {
        try_direct().or_else(try_steam_cli).or_else(try_steam_uri)
    };

    Ok(plan.unwrap_or_else(|| LaunchPlan {
        mode: LaunchMode::WindowsDirect,
        program: empires_root.join("hl2.exe"),
        args: direct_args,
        working_dir: empires_root,
        env_overrides: steam_env,
        display_text: format!("Direct — hl2.exe +map {map_name}"),
    }))
}

fn direct_game_arg(game_dir: &Path) -> String {
    let leaf = game_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("empires");
    if leaf.eq_ignore_ascii_case("empires") {
        EMPIRES_STEAM_GAME_ARG.to_owned()
    } else {
        leaf.to_owned()
    }
}

fn build_map_args(map_name: &str, opt_args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for flag in ["-console", "-novid"] {
        if !opt_args.iter().any(|a| a.eq_ignore_ascii_case(flag)) {
            out.push(flag.to_owned());
        }
    }
    out.extend(opt_args.iter().cloned());
    out.push("+map".to_owned());
    out.push(map_name.to_owned());
    out
}

fn build_direct_empires_args(game_arg: &str, map_name: &str, opt_args: &[String]) -> Vec<String> {
    let mut out = vec!["-game".to_owned(), game_arg.to_owned()];
    let mut i = 0;
    while i < EMPIRES_DEFAULT_FLAGS.len() {
        let tok = EMPIRES_DEFAULT_FLAGS[i];
        if tok.starts_with('+') && i + 1 < EMPIRES_DEFAULT_FLAGS.len() {
            if !opt_args.iter().any(|a| a.eq_ignore_ascii_case(tok)) {
                out.push(tok.to_owned());
                out.push(EMPIRES_DEFAULT_FLAGS[i + 1].to_owned());
            }
            i += 2;
        } else {
            if !opt_args.iter().any(|a| a.eq_ignore_ascii_case(tok)) {
                out.push(tok.to_owned());
            }
            i += 1;
        }
    }
    out.push("-hijack".to_owned());
    out.extend(build_map_args(map_name, opt_args));
    out
}

fn build_steam_uri(args: &[String]) -> String {
    let encoded: Vec<String> = args.iter().map(|a| percent_encode_steam_arg(a)).collect();
    format!(
        "steam://rungameid/{EMPIRES_STEAM_APP_ID}//{}",
        encoded.join("%20")
    )
}

fn percent_encode_steam_arg(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let safe =
            b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.' | b'_' | b':' | b'/');
        if safe {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Construct a shell-free [`Command`] from [`build_launch_plan`].
pub fn build_launch_command(game_dir: &Path, map_name: &str) -> Result<Command, VbspError> {
    let plan = build_launch_plan(game_dir, map_name)?;
    Ok(command_from_plan(&plan))
}

fn command_from_plan(plan: &LaunchPlan) -> Command {
    let mut cmd = Command::new(&plan.program);
    cmd.current_dir(&plan.working_dir)
        .args(&plan.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in &plan.env_overrides {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    cmd
}

/// Spawn Empires directly into `map_name` using default launch options.
pub fn launch_empires(game_dir: &Path, map_name: &str) -> Result<Child, VbspError> {
    launch_empires_with_options(game_dir, map_name, &GameLaunchOptions::default())
}

/// Spawn Empires detached into `map_name` with custom [`GameLaunchOptions`].
pub fn launch_empires_with_options(
    game_dir: &Path,
    map_name: &str,
    options: &GameLaunchOptions,
) -> Result<Child, VbspError> {
    let plan = build_launch_plan_with_options(game_dir, map_name, options)?;
    let mut cmd = command_from_plan(&plan);
    cmd.spawn().map_err(|source| VbspError::SpawnFailed {
        program: plan.program,
        source,
    })
}

fn validate_map_name(name: &str) -> Result<(), VbspError> {
    let valid = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if valid {
        Ok(())
    } else {
        Err(VbspError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid Empires map name `{name}` (expected [a-z0-9_]+)"),
        )))
    }
}

fn find_steam_command(game_dir: &Path) -> Option<(PathBuf, Vec<String>)> {
    if cfg!(windows) {
        for anc in game_dir.ancestors() {
            if anc.join("steamapps").is_dir() {
                let exe = anc.join("steam.exe");
                if exe.is_file() {
                    return Some((exe, Vec::new()));
                }
            }
        }
        if let Some(exe) = find_path_executable(&["steam.exe"]) {
            return Some((exe, Vec::new()));
        }
        for root in steam_roots() {
            let exe = root.join("steam.exe");
            if exe.is_file() {
                return Some((exe, Vec::new()));
            }
        }
        return None;
    }
    if let Some(exe) = find_path_executable(&["steam"]) {
        return Some((exe, Vec::new()));
    }
    for cand in ["/usr/games/steam", "/usr/bin/steam", "/usr/local/bin/steam"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some((p, Vec::new()));
        }
    }
    if let Some(flatpak) = find_path_executable(&["flatpak"]) {
        let home = env::var_os("HOME").map(PathBuf::from);
        let has_steam = Path::new("/var/lib/flatpak/app/com.valvesoftware.Steam").is_dir()
            || home.is_some_and(|h| {
                h.join(".local/share/flatpak/app/com.valvesoftware.Steam")
                    .is_dir()
            });
        if has_steam {
            return Some((
                flatpak,
                vec!["run".to_owned(), "com.valvesoftware.Steam".to_owned()],
            ));
        }
    }
    None
}

fn find_path_executable(names: &[&str]) -> Option<PathBuf> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_launch_plan_with_display_mode_resolution_and_extra_args() {
        let opts = GameLaunchOptions {
            display_mode: DisplayModeOption::Borderless,
            width: Some(1920),
            height: Some(1080),
            extra_args: "-dev +sv_cheats 1".to_owned(),
            prefer_steam: true,
        };
        let plan = build_launch_plan_with_options(
            Path::new("/games/Empires/empires"),
            "emp_hutte_a1",
            &opts,
        )
        .expect("launch plan");
        assert!(
            plan.args
                .iter()
                .any(|a| a == "-windowed" || a.contains("-windowed"))
        );
        assert!(
            plan.args
                .iter()
                .any(|a| a == "-noborder" || a.contains("-noborder"))
        );
        assert!(plan.args.iter().any(|a| a == "1920" || a.contains("1920")));
        assert!(plan.args.iter().any(|a| a == "+map" || a.contains("+map")));
        assert!(
            plan.args
                .iter()
                .any(|a| a == "emp_hutte_a1" || a.contains("emp_hutte_a1"))
        );

        let bad_opts = GameLaunchOptions {
            extra_args: "-dev; rm -rf /".to_owned(),
            ..GameLaunchOptions::default()
        };
        assert!(
            build_launch_plan_with_options(
                Path::new("/games/Empires/empires"),
                "emp_hutte_a1",
                &bad_opts
            )
            .is_err()
        );
    }
}
