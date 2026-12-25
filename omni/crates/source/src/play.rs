//! Native Rust Empires game discovery & compile-to-play orchestrator (zero Python, Paket 3.3).

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak::{AutoPakReport, AutoPakRequest, auto_pack_bsp};
use crate::bsp_autopak_scan::{rename_replace_atomic, unique_temp_path};
use crate::bsp_pak::BSP_MAGIC;
use crate::bsp_telemetry::{CompileTelemetryReport, build_compile_telemetry};
use crate::compiler::{
    CompileCancelToken, CompileLightingOptions, CompileProgressEvent, CustomCompileFlags,
    NativeCompileOptions, NativeCompileProfile, discover_compiler_toolchain_with_override,
    run_native_compile_streaming,
};
use crate::lin::LeakExplanation;
use crate::release::sanitize_map_name;
pub use crate::user_paths::{discover_empires_game_dir, is_empires_game_dir};
use crate::vbsp::{VbspDiagnostic, VbspError};

pub use crate::game_launch::{
    DisplayModeOption, EMPIRES_STEAM_APP_ID, GameLaunchOptions, LaunchMode, LaunchPlan,
    MAX_LAUNCH_RESOLUTION, MIN_LAUNCH_RESOLUTION, build_launch_command, build_launch_plan,
    build_launch_plan_with_options, launch_empires, launch_empires_with_options,
};

/// Options controlling native Rust [`compile_for_play`] / [`compile_for_play_streaming`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlayCompileOptions {
    pub game_dir: Option<PathBuf>,
    pub compiler_dir: Option<PathBuf>,
    pub profile: NativeCompileProfile,
    pub lighting: CompileLightingOptions,
    pub vbsp_only: bool,
    pub custom_flags: CustomCompileFlags,
    pub lights_rad: Option<PathBuf>,
    pub auto_pak: bool,
    pub search_roots: Vec<PathBuf>,
    pub copy_to_game: bool,
    pub map_name: Option<String>,
    pub reject_leaks: bool,
    pub timeout_seconds: Option<u64>,
}

impl Default for PlayCompileOptions {
    fn default() -> Self {
        Self {
            game_dir: None,
            compiler_dir: None,
            profile: NativeCompileProfile::Fast,
            lighting: CompileLightingOptions::default(),
            vbsp_only: false,
            custom_flags: CustomCompileFlags::default(),
            lights_rad: None,
            auto_pak: true,
            search_roots: Vec::new(),
            copy_to_game: true,
            map_name: None,
            reject_leaks: true,
            timeout_seconds: Some(1800),
        }
    }
}

impl PlayCompileOptions {
    pub fn effective_profile(&self) -> NativeCompileProfile {
        if self.vbsp_only {
            NativeCompileProfile::VbspOnly
        } else {
            self.profile
        }
    }
}

/// Structured native compile result including leaks, Auto-Pakfile, and BSP/VVIS/Edict telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayCompileResult {
    pub success: bool,
    pub cancelled: bool,
    pub stage: String,
    pub return_code: i32,
    pub error_code: Option<String>,
    pub leaked: bool,
    pub leak: Option<LeakExplanation>,
    pub bsp_path: Option<PathBuf>,
    pub deployed_bsp_path: Option<PathBuf>,
    pub toolchain_label: Option<String>,
    pub is_plusplus: bool,
    pub steps_run: Vec<String>,
    pub auto_pak: Option<AutoPakReport>,
    pub telemetry: Option<CompileTelemetryReport>,
    pub diagnostics: Vec<VbspDiagnostic>,
    pub log: String,
}

/// Compile a VMF natively in pure Rust (zero Python), auto-pack custom assets, analyze BSP/VVIS/
/// Edict telemetry, and optionally deploy the resulting `.bsp` into `<game_dir>/maps/`.
pub fn compile_for_play(
    vmf_path: &Path,
    options: &PlayCompileOptions,
) -> Result<PlayCompileResult, VbspError> {
    compile_for_play_streaming(vmf_path, options, &CompileCancelToken::new(), &|_| {})
}

/// Like [`compile_for_play`] with live log streaming and cooperative process-tree cancellation.
pub fn compile_for_play_streaming(
    vmf_path: &Path,
    options: &PlayCompileOptions,
    cancel: &CompileCancelToken,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) -> Result<PlayCompileResult, VbspError> {
    if !vmf_path.is_file() {
        return Err(VbspError::VmfNotFound(vmf_path.to_path_buf()));
    }
    let abs_vmf = if vmf_path.is_absolute() {
        vmf_path.to_path_buf()
    } else {
        env::current_dir()?.join(vmf_path)
    };
    let game_dir = match &options.game_dir {
        Some(p) => p.clone(),
        None => discover_empires_game_dir().ok_or(VbspError::GameDirNotFound)?,
    };
    let toolchain =
        discover_compiler_toolchain_with_override(&game_dir, options.compiler_dir.as_deref())
            .ok_or_else(|| VbspError::CompilerNotFound(game_dir.clone()))?;

    let profile = options.effective_profile();
    let native_opts = NativeCompileOptions {
        profile,
        lighting: options.lighting.clone(),
        custom_flags: options.custom_flags.clone(),
        lights_rad: options.lights_rad.clone(),
        search_roots: options.search_roots.clone(),
        reject_leaks: options.reject_leaks,
        timeout_seconds: options.timeout_seconds,
    };

    let compiled = run_native_compile_streaming(
        &toolchain,
        &abs_vmf,
        &game_dir,
        &native_opts,
        cancel,
        on_event,
    )?;

    let mut diagnostics = Vec::new();
    let mut bsp_path = abs_vmf.with_extension("bsp");
    if !bsp_path.is_file() {
        let extless = abs_vmf.with_extension("");
        if extless.is_file() && is_valid_bsp_file(&extless) {
            let _ = fs::rename(&extless, &bsp_path);
        }
    }
    let has_bsp = bsp_path.is_file() && is_valid_bsp_file(&bsp_path);
    if !has_bsp {
        bsp_path = PathBuf::new();
    }

    if compiled.cancelled {
        diagnostics.push(VbspDiagnostic {
            code: "compile_cancelled".to_owned(),
            message: "Compile cancelled by user".to_owned(),
            severity: "warning".to_owned(),
        });
        return Ok(PlayCompileResult {
            success: false,
            cancelled: true,
            stage: compiled
                .failed_stage
                .unwrap_or_else(|| "cancelled".to_owned()),
            return_code: -1,
            error_code: Some("compile_cancelled".to_owned()),
            leaked: false,
            leak: None,
            bsp_path: None,
            deployed_bsp_path: None,
            toolchain_label: Some(toolchain.display_label()),
            is_plusplus: toolchain.is_plusplus,
            steps_run: compiled.steps_run,
            auto_pak: None,
            telemetry: None,
            diagnostics,
            log: compiled.log,
        });
    }

    if !compiled.success || !has_bsp {
        let error_code = if compiled.leaked {
            Some("vbsp_leak_detected".to_owned())
        } else if !compiled.success {
            Some("compile_failed".to_owned())
        } else {
            Some("bsp_missing".to_owned())
        };
        if compiled.leaked {
            diagnostics.push(VbspDiagnostic {
                code: "vbsp_leak_detected".to_owned(),
                message: "VBSP reported a leak; see red leak line in 3D viewport.".to_owned(),
                severity: "error".to_owned(),
            });
        } else if !has_bsp {
            diagnostics.push(VbspDiagnostic {
                code: "bsp_missing".to_owned(),
                message: "Compiler exited without writing a valid VBSP output file.".to_owned(),
                severity: "error".to_owned(),
            });
        }
        return Ok(PlayCompileResult {
            success: false,
            cancelled: false,
            stage: compiled.failed_stage.unwrap_or_else(|| "vbsp".to_owned()),
            return_code: 1,
            error_code,
            leaked: compiled.leaked,
            leak: compiled.leak,
            bsp_path: has_bsp.then_some(bsp_path),
            deployed_bsp_path: None,
            toolchain_label: Some(toolchain.display_label()),
            is_plusplus: toolchain.is_plusplus,
            steps_run: compiled.steps_run,
            auto_pak: None,
            telemetry: None,
            diagnostics,
            log: compiled.log,
        });
    }

    if cancel.is_cancelled() {
        return Ok(cancelled_play_result(
            "pakfile",
            &toolchain,
            compiled.steps_run,
            diagnostics,
            compiled.log,
        ));
    }

    let auto_pak = if options.auto_pak {
        run_auto_pak_stage(&bsp_path, &game_dir, options, &mut diagnostics, on_event)
    } else {
        None
    };

    if cancel.is_cancelled() {
        return Ok(cancelled_play_result(
            "pakfile",
            &toolchain,
            compiled.steps_run,
            diagnostics,
            compiled.log,
        ));
    }

    let telemetry = build_compile_telemetry(&compiled.log, Some(&bsp_path), profile);
    on_event(CompileProgressEvent::LogLine {
        stage: "telemetry".to_owned(),
        is_stderr: false,
        line: telemetry.headline.clone(),
    });
    for w in &telemetry.warnings {
        diagnostics.push(VbspDiagnostic {
            code: "telemetry_warning".to_owned(),
            message: w.clone(),
            severity: "warning".to_owned(),
        });
    }

    if cancel.is_cancelled() {
        return Ok(cancelled_play_result(
            "deploy",
            &toolchain,
            compiled.steps_run,
            diagnostics,
            compiled.log,
        ));
    }

    let deployed_bsp_path = if options.copy_to_game {
        Some(deploy_bsp_atomically(
            &bsp_path,
            &abs_vmf,
            &game_dir,
            options.map_name.as_deref(),
            on_event,
        )?)
    } else {
        None
    };

    if cancel.is_cancelled() {
        return Ok(cancelled_play_result(
            "deploy",
            &toolchain,
            compiled.steps_run,
            diagnostics,
            compiled.log,
        ));
    }

    Ok(PlayCompileResult {
        success: true,
        cancelled: false,
        stage: "done".to_owned(),
        return_code: 0,
        error_code: None,
        leaked: compiled.leaked,
        leak: compiled.leak,
        bsp_path: Some(bsp_path),
        deployed_bsp_path,
        toolchain_label: Some(toolchain.display_label()),
        is_plusplus: toolchain.is_plusplus,
        steps_run: compiled.steps_run,
        auto_pak,
        telemetry: Some(telemetry),
        diagnostics,
        log: compiled.log,
    })
}

fn cancelled_play_result(
    stage: &str,
    toolchain: &crate::compiler::CompilerToolchain,
    steps_run: Vec<String>,
    diagnostics: Vec<VbspDiagnostic>,
    log: String,
) -> PlayCompileResult {
    PlayCompileResult {
        success: false,
        cancelled: true,
        stage: stage.to_owned(),
        return_code: 1,
        error_code: Some("cancelled".to_owned()),
        leaked: false,
        leak: None,
        bsp_path: None,
        deployed_bsp_path: None,
        toolchain_label: Some(toolchain.display_label()),
        is_plusplus: toolchain.is_plusplus,
        steps_run,
        auto_pak: None,
        telemetry: None,
        diagnostics,
        log,
    }
}

fn run_auto_pak_stage(
    bsp_path: &Path,
    game_dir: &Path,
    options: &PlayCompileOptions,
    diagnostics: &mut Vec<VbspDiagnostic>,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) -> Option<AutoPakReport> {
    on_event(CompileProgressEvent::LogLine {
        stage: "pakfile".to_owned(),
        is_stderr: false,
        line: "Scanning custom assets & skybox for Lump 40 Auto-Pakfile...".to_owned(),
    });
    let req = AutoPakRequest {
        bsp_path: bsp_path.to_path_buf(),
        game_dir: game_dir.to_path_buf(),
        search_roots: options.search_roots.clone(),
        map_name: options.map_name.clone(),
    };
    match auto_pack_bsp(&req) {
        Ok(rep) => {
            let msg = format!(
                "Auto-Pakfile: {} packed, {} in BSP, {} stock VPK, {} missing ({} bytes)",
                rep.packed.len(),
                rep.already_in_bsp.len(),
                rep.official_count,
                rep.missing.len(),
                rep.pakfile_bytes
            );
            on_event(CompileProgressEvent::LogLine {
                stage: "pakfile".to_owned(),
                is_stderr: false,
                line: msg,
            });
            for d in &rep.diagnostics {
                diagnostics.push(VbspDiagnostic {
                    code: "pakfile_warning".to_owned(),
                    message: d.clone(),
                    severity: "warning".to_owned(),
                });
            }
            Some(rep)
        }
        Err(err) => {
            diagnostics.push(VbspDiagnostic {
                code: "pakfile_error".to_owned(),
                message: format!("Auto-Pakfile skipped: {err}"),
                severity: "warning".to_owned(),
            });
            None
        }
    }
}

fn deploy_bsp_atomically(
    bsp_path: &Path,
    abs_vmf: &Path,
    game_dir: &Path,
    map_name: Option<&str>,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) -> Result<PathBuf, VbspError> {
    let raw_stem = map_name
        .filter(|s| !s.is_empty())
        .or_else(|| abs_vmf.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("omni_map");
    let target_stem = sanitize_map_name(raw_stem);
    let maps_dir = game_dir.join("maps");
    fs::create_dir_all(&maps_dir)?;
    let dst = maps_dir.join(format!("{target_stem}.bsp"));
    let tmp = unique_temp_path(&maps_dir, &target_stem, "deploy.tmp");
    fs::copy(bsp_path, &tmp)?;
    if let Err(err) = rename_replace_atomic(&tmp, &dst) {
        let _ = fs::remove_file(&tmp);
        return Err(VbspError::Io(err));
    }
    on_event(CompileProgressEvent::LogLine {
        stage: "deploy".to_owned(),
        is_stderr: false,
        line: format!("Deployed BSP -> {}", dst.display()),
    });
    Ok(dst)
}

/// Validates that `path` starts with Source's `VBSP` magic header.
pub fn is_valid_bsp_file(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == BSP_MAGIC
}
