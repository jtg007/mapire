//! Native cross-platform Source compiler profiles, validated flags & step builder
//! (`vbsp`/`vvis`/`vrad` + `++` variants on Windows & Linux, Paket 3.3).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::vbsp::VbspError;

pub use crate::compiler_exec::{
    CompileCancelToken, CompileProgressEvent, NativeCompileOutcome, run_native_compile,
    run_native_compile_streaming,
};
use crate::compiler_gameinfo::canonical_tool_path;
pub use crate::compiler_lighting::{
    CompileLightingOptions, LightingQualityPreset, PropIndirectMode, ResolvedLightingOptions,
};
pub use crate::compiler_paths::{
    discover_compiler_toolchain, discover_compiler_toolchain_with_override,
    generate_posix_gameinfo, is_windows_binary, prepare_compile_gameinfo_dir,
    prepare_posix_gameinfo_dir, to_wine_windows_path,
};

const FORBIDDEN_CLI_CHARS: &[char] = &[
    '\0', '\r', '\n', ';', '|', '&', '`', '$', '>', '<', '(', ')', '{', '}',
];

/// Supported native compile profiles (`BAUPLAN.md` Paket 3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeCompileProfile {
    VbspOnly,
    #[default]
    Fast,
    FinalLdrHdr,
    CordonOnly,
}

impl NativeCompileProfile {
    pub const ALL: [Self; 4] = [
        Self::VbspOnly,
        Self::Fast,
        Self::FinalLdrHdr,
        Self::CordonOnly,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VbspOnly => "vbsp_only",
            Self::Fast => "fast",
            Self::FinalLdrHdr => "final_ldr_hdr",
            Self::CordonOnly => "cordon_only",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vbsp_only" | "vbsp" => Some(Self::VbspOnly),
            "fast" | "fast_draft" | "quick" => Some(Self::Fast),
            "final_ldr_hdr" | "final" | "final_hdr" | "release" => Some(Self::FinalLdrHdr),
            "cordon_only" | "cordon" | "fast_region_cordon" => Some(Self::CordonOnly),
            _ => None,
        }
    }

    pub const fn uses_fast_vvis(self) -> bool {
        matches!(self, Self::Fast | Self::CordonOnly)
    }

    pub const fn runs_vvis(self) -> bool {
        !matches!(self, Self::VbspOnly)
    }
}

/// Optional user-specified extra CLI flags per Source compiler stage (shell-free validated).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomCompileFlags {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vbsp: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vvis: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vrad: String,
}

impl CustomCompileFlags {
    pub fn is_empty(&self) -> bool {
        self.vbsp.trim().is_empty() && self.vvis.trim().is_empty() && self.vrad.trim().is_empty()
    }

    pub fn validate(&self) -> Result<(), String> {
        parse_safe_cli_args(&self.vbsp)?;
        parse_safe_cli_args(&self.vvis)?;
        parse_safe_cli_args(&self.vrad)?;
        Ok(())
    }
}

/// Execution runtime used to invoke a discovered Source compiler binary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CompilerRuntime {
    #[default]
    Native,
    Wine,
    Proton {
        compat_data: Option<PathBuf>,
        steam_client_root: Option<PathBuf>,
    },
}

impl CompilerRuntime {
    pub const fn uses_windows_paths(&self) -> bool {
        matches!(self, Self::Wine | Self::Proton { .. })
    }

    pub const fn label(&self) -> &'static str {
        match self {
            Self::Native => "Native",
            Self::Wine => "Wine",
            Self::Proton { .. } => "Proton",
        }
    }
}

/// Discovered Source compiler binaries (`vbsp`/`vvis`/`vrad` or `++`) and runtime wrapper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilerToolchain {
    pub vbsp: PathBuf,
    pub vvis: Option<PathBuf>,
    pub vrad: Option<PathBuf>,
    pub is_plusplus: bool,
    pub runtime: CompilerRuntime,
    pub launcher: Vec<String>,
    pub env_overrides: Vec<(String, String)>,
}

impl CompilerToolchain {
    pub fn display_label(&self) -> String {
        let name = if self.is_plusplus {
            "vbsp++/vvis++/vrad++"
        } else {
            "Empires vbsp/vvis/vrad"
        };
        format!("{name} ({})", self.runtime.label())
    }
}

/// One shell-free subprocess invocation stage in a native Source compile pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileStep {
    pub stage: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub working_dir: PathBuf,
    pub env_overrides: Vec<(String, String)>,
}

/// Options controlling native compilation (`run_native_compile_streaming`).
#[derive(Debug, Clone, PartialEq)]
pub struct NativeCompileOptions {
    pub profile: NativeCompileProfile,
    pub lighting: CompileLightingOptions,
    pub custom_flags: CustomCompileFlags,
    pub lights_rad: Option<PathBuf>,
    pub search_roots: Vec<PathBuf>,
    pub reject_leaks: bool,
    pub timeout_seconds: Option<u64>,
}

impl Default for NativeCompileOptions {
    fn default() -> Self {
        Self {
            profile: NativeCompileProfile::Fast,
            lighting: CompileLightingOptions::default(),
            custom_flags: CustomCompileFlags::default(),
            lights_rad: None,
            search_roots: Vec::new(),
            reject_leaks: true,
            timeout_seconds: Some(1800),
        }
    }
}

/// Safely tokenizes extra CLI flags (matching POSIX quote rules) while rejecting shell
/// metacharacters, control characters, and unmatched quotes.
pub fn parse_safe_cli_args(raw: &str) -> Result<Vec<String>, String> {
    for ch in raw.chars() {
        if FORBIDDEN_CLI_CHARS.contains(&ch) {
            return Err(format!("disallowed character `{ch:?}` in CLI flags"));
        }
    }
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut has_token = false;

    for ch in raw.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => current.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                has_token = true;
            }
            None if ch.is_whitespace() => {
                if has_token {
                    tokens.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            None => {
                current.push(ch);
                has_token = true;
            }
        }
    }
    if let Some(q) = quote {
        return Err(format!("unclosed quote `{q}` in CLI flags"));
    }
    if has_token {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Build the ordered shell-free compile steps for `vmf_path` with default flags.
pub fn build_compile_steps(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
) -> Result<Vec<CompileStep>, VbspError> {
    build_compile_steps_with_flags(
        toolchain,
        vmf_path,
        game_dir,
        profile,
        &CustomCompileFlags::default(),
    )
}

/// Build ordered shell-free compile steps with Wine/Proton `Z:\` path translation, staged POSIX
/// `gameinfo.txt` (for native Linux compilers), separate `-ldr`/`-hdr`, and validated custom flags.
pub fn build_compile_steps_with_flags(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
    custom_flags: &CustomCompileFlags,
) -> Result<Vec<CompileStep>, VbspError> {
    build_compile_steps_with_lights(toolchain, vmf_path, game_dir, profile, custom_flags, None)
}

/// Like [`build_compile_steps_with_flags`], optionally passing `-lights <path>` to VRAD passes.
pub fn build_compile_steps_with_lights(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
    custom_flags: &CustomCompileFlags,
    lights_rad: Option<&Path>,
) -> Result<Vec<CompileStep>, VbspError> {
    build_compile_steps_with_options(
        toolchain,
        vmf_path,
        game_dir,
        profile,
        custom_flags,
        lights_rad,
        &[],
    )
}

/// Like [`build_compile_steps_with_lights`], mounting custom project/asset `search_roots` in a
/// staged non-destructive `gameinfo.txt` so `vbsp`/`vrad` find project VMTs and `detail_omni.vbsp`.
pub fn build_compile_steps_with_options(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
    custom_flags: &CustomCompileFlags,
    lights_rad: Option<&Path>,
    search_roots: &[PathBuf],
) -> Result<Vec<CompileStep>, VbspError> {
    build_compile_steps_with_lighting(
        toolchain,
        vmf_path,
        game_dir,
        profile,
        custom_flags,
        lights_rad,
        search_roots,
        &CompileLightingOptions::default(),
    )
}

/// Full compile-step builder supporting selectable baked lighting presets (`vrad++` / stock `vrad`).
#[allow(clippy::too_many_arguments)]
pub fn build_compile_steps_with_lighting(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
    custom_flags: &CustomCompileFlags,
    lights_rad: Option<&Path>,
    search_roots: &[PathBuf],
    lighting: &CompileLightingOptions,
) -> Result<Vec<CompileStep>, VbspError> {
    let extra_vbsp = parse_safe_cli_args(&custom_flags.vbsp)
        .map_err(|msg| VbspError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg)))?;
    let extra_vvis = parse_safe_cli_args(&custom_flags.vvis)
        .map_err(|msg| VbspError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg)))?;
    let extra_vrad = parse_safe_cli_args(&custom_flags.vrad)
        .map_err(|msg| VbspError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg)))?;

    let raw_working_dir = vmf_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let working_dir = absolutize_path(raw_working_dir);
    let abs_game_dir = absolutize_path(game_dir);
    let vmf_name = vmf_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| VbspError::VmfNotFound(vmf_path.to_path_buf()))?
        .to_owned();
    let bsp_name = vmf_path
        .with_extension("bsp")
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("map.bsp")
        .to_owned();

    let has_valid_roots = search_roots.iter().any(|r| r.is_dir());
    let use_win_paths = toolchain.runtime.uses_windows_paths();
    let effective_game_dir =
        if (!cfg!(windows) && toolchain.runtime == CompilerRuntime::Native) || has_valid_roots {
            prepare_compile_gameinfo_dir(&abs_game_dir, &working_dir, search_roots, use_win_paths)
                .unwrap_or_else(|| abs_game_dir.clone())
        } else {
            abs_game_dir.clone()
        };
    let game_str = if toolchain.runtime.uses_windows_paths() {
        to_wine_windows_path(&effective_game_dir)
    } else {
        effective_game_dir.to_string_lossy().into_owned()
    };

    let mut steps = Vec::new();
    let mut vbsp_args = extra_vbsp;
    vbsp_args.extend(["-game".to_owned(), game_str.clone(), vmf_name]);
    steps.push(make_step(
        "vbsp",
        toolchain,
        &absolutize_path(&toolchain.vbsp),
        vbsp_args,
        &working_dir,
    ));

    if !profile.runs_vvis() {
        return Ok(steps);
    }

    let vvis = toolchain.vvis.as_ref().ok_or_else(|| {
        VbspError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "profile `{}` requires vvis compiler, but none was discovered beside `{}`",
                profile.as_str(),
                toolchain.vbsp.display()
            ),
        ))
    })?;
    let mut vvis_args = Vec::new();
    if profile.uses_fast_vvis() {
        vvis_args.push("-fast".to_owned());
    }
    vvis_args.extend(extra_vvis);
    vvis_args.extend(["-game".to_owned(), game_str.clone(), bsp_name.clone()]);
    steps.push(make_step(
        "vvis",
        toolchain,
        &absolutize_path(vvis),
        vvis_args,
        &working_dir,
    ));

    let vrad = toolchain.vrad.as_ref().ok_or_else(|| {
        VbspError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "profile `{}` requires vrad compiler, but none was discovered beside `{}`",
                profile.as_str(),
                toolchain.vbsp.display()
            ),
        ))
    })?;
    let abs_vrad = absolutize_path(vrad);
    let passes: &[(&str, &str)] = match profile {
        NativeCompileProfile::Fast | NativeCompileProfile::CordonOnly => &[("vrad_ldr", "-ldr")],
        NativeCompileProfile::FinalLdrHdr => &[("vrad_ldr", "-ldr"), ("vrad_hdr", "-hdr")],
        NativeCompileProfile::VbspOnly => &[],
    };
    let resolved_lighting = lighting.resolve(profile);
    for &(stage, mode_flag) in passes {
        let mut args = vec![mode_flag.to_owned()];
        resolved_lighting.append_vrad_args(&mut args, profile, toolchain.is_plusplus, &extra_vrad);
        if let Some(rad_path) = lights_rad {
            let abs_rad = absolutize_path(rad_path);
            let rad_str = if toolchain.runtime.uses_windows_paths() {
                to_wine_windows_path(&abs_rad)
            } else {
                abs_rad.to_string_lossy().into_owned()
            };
            args.push("-lights".to_owned());
            args.push(rad_str);
        }
        args.extend(extra_vrad.clone());
        args.extend(["-game".to_owned(), game_str.clone(), bsp_name.clone()]);
        steps.push(make_step(stage, toolchain, &abs_vrad, args, &working_dir));
    }

    Ok(steps)
}

fn absolutize_path(path: &Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return canonical_tool_path(path);
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

fn make_step(
    stage: &str,
    toolchain: &CompilerToolchain,
    tool: &Path,
    tool_args: Vec<String>,
    working_dir: &Path,
) -> CompileStep {
    if let Some((first, rest)) = toolchain.launcher.split_first() {
        let mut args: Vec<String> = rest.to_vec();
        args.push(tool.to_string_lossy().into_owned());
        args.extend(tool_args);
        CompileStep {
            stage: stage.to_owned(),
            program: PathBuf::from(first),
            args,
            working_dir: working_dir.to_path_buf(),
            env_overrides: toolchain.env_overrides.clone(),
        }
    } else {
        CompileStep {
            stage: stage.to_owned(),
            program: tool.to_path_buf(),
            args: tool_args,
            working_dir: working_dir.to_path_buf(),
            env_overrides: toolchain.env_overrides.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_separate_ldr_and_hdr_vrad_passes_with_plusplus_and_wine_z_paths() {
        let tc = CompilerToolchain {
            vbsp: PathBuf::from("/sdk/bin/vbsp++.exe"),
            vvis: Some(PathBuf::from("/sdk/bin/vvis++.exe")),
            vrad: Some(PathBuf::from("/sdk/bin/vrad++.exe")),
            is_plusplus: true,
            runtime: CompilerRuntime::Wine,
            launcher: vec!["wine".to_owned()],
            env_overrides: vec![("WINEDEBUG".to_owned(), "-all".to_owned())],
        };
        let flags = CustomCompileFlags {
            vbsp: "-threads 4".to_owned(),
            vvis: "-radius_override 1200".to_owned(),
            vrad: "-bounce 2".to_owned(),
        };
        let steps = build_compile_steps_with_flags(
            &tc,
            Path::new("/tmp/maps/emp_hut_a1.vmf"),
            Path::new("/games/Empires/empires"),
            NativeCompileProfile::FinalLdrHdr,
            &flags,
        )
        .expect("steps");

        assert_eq!(steps.len(), 4);
        assert_eq!(
            to_wine_windows_path(Path::new("/games/Empires/empires")),
            r"Z:\games\Empires\empires"
        );
        // On POSIX hosts `/games/Empires/empires` is absolute and maps to `Z:\games\Empires\empires`;
        // on Windows hosts a drive-less root path is resolved against the current drive letter.
        assert!(steps[0].args.iter().any(|a| {
            if cfg!(windows) {
                a.ends_with(r":\games\Empires\empires")
            } else {
                a == r"Z:\games\Empires\empires"
            }
        }));
        assert!(steps[0].args.iter().any(|a| a == "-threads"));
        assert_eq!(
            steps[0].args.last().map(String::as_str),
            Some("emp_hut_a1.vmf")
        );
        assert!(steps[1].args.iter().any(|a| a == "-radius_override"));
        assert!(steps[2].args.iter().any(|a| a == "-ldr"));
        assert!(!steps[2].args.iter().any(|a| a == "-hdr"));
        assert!(steps[2].args.iter().any(|a| a == "-StaticPropPolys"));
        assert!(steps[2].args.iter().any(|a| a == "-StaticPropIndirectMode"));
        assert!(steps[2].args.iter().any(|a| a == "-bounce"));
        assert!(steps[3].args.iter().any(|a| a == "-hdr"));
        assert!(!steps[3].args.iter().any(|a| a == "-ldr"));
    }

    #[test]
    fn rejects_shell_metacharacters_in_custom_flags() {
        assert_eq!(
            parse_safe_cli_args("-threads 8 -lights \"my lights.rad\"").unwrap(),
            vec!["-threads", "8", "-lights", "my lights.rad"]
        );
        assert!(parse_safe_cli_args("-fast; rm -rf /").is_err());
        assert!(parse_safe_cli_args("-fast | cat").is_err());
        assert!(parse_safe_cli_args("-fast \"unclosed").is_err());
    }

    #[test]
    fn stages_gameinfo_with_custom_search_roots_for_posix_and_windows() {
        let base = std::env::temp_dir().join(format!("omni_gi_roots_{}", std::process::id()));
        let game_dir = base.join("empires");
        let work_dir = base.join("work");
        let proj_dir = base.join("proj.mapire");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&game_dir).unwrap();
        std::fs::create_dir_all(&work_dir).unwrap();
        std::fs::create_dir_all(&proj_dir).unwrap();
        std::fs::write(
            game_dir.join("gameinfo.txt"),
            "\"GameInfo\"\n{\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n\t\t\tgame+mod |gameinfo_path|.\n\t\t}\n\t}\n}\n",
        )
        .unwrap();
        std::fs::write(proj_dir.join("detail_omni.vbsp"), "detail {}\n").unwrap();

        let staged_posix = prepare_compile_gameinfo_dir(
            &game_dir,
            &work_dir,
            std::slice::from_ref(&proj_dir),
            false,
        )
        .expect("posix staged dir");
        let gi_posix = std::fs::read_to_string(staged_posix.join("gameinfo.txt")).unwrap();
        assert!(
            gi_posix.contains("proj.mapire"),
            "missing search root:\n{gi_posix}"
        );
        assert!(staged_posix.join("detail_omni.vbsp").is_file());

        let staged_win = prepare_compile_gameinfo_dir(
            &game_dir,
            &work_dir,
            std::slice::from_ref(&proj_dir),
            true,
        )
        .expect("win staged dir");
        let gi_win = std::fs::read_to_string(staged_win.join("gameinfo.txt")).unwrap();
        assert!(
            gi_win.contains("proj.mapire"),
            "missing win root:\n{gi_win}"
        );
        assert!(gi_win.contains('\\'), "expected Windows paths:\n{gi_win}");

        let _ = std::fs::remove_dir_all(&base);
    }
}
