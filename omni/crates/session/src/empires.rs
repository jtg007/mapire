use glam::DVec3;
use omni_map::Aabb;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_map::Map;
use omni_source::{
    CompileCancelToken, CompileProgressEvent, CompileTelemetryReport, CustomCompileFlags,
    GameLaunchOptions, NativeCompileProfile, PlayCompileOptions, build_launch_plan_with_options,
    compile_for_play_streaming, discover_empires_game_dir, launch_empires_with_options,
    slice_map_to_cordon, write_vmf,
};
use serde::{Deserialize, Serialize};

pub use crate::chalk_81::{LookCapture, LookProvider, LookRequest};
use crate::compile_delta::{CompileDeltaKind, detect_prt_path, hotpatch_bsp_files};
use crate::error::SessionError;
use crate::session::Session;
use crate::storage::LOCAL_DIR;

static PLAY_COUNTER: AtomicU64 = AtomicU64::new(0);

fn default_true() -> bool {
    true
}

/// Request parameters for native Rust `Session::play` (`BAUPLAN.md` Paket 3.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayRequest {
    #[serde(default)]
    pub profile: Option<NativeCompileProfile>,
    #[serde(default)]
    pub vbsp_only: bool,
    #[serde(default)]
    pub hotpatch_entities: bool,
    #[serde(default)]
    pub cordon_only: bool,
    #[serde(default)]
    pub cordon_bounds: Option<[[f64; 3]; 2]>,
    #[serde(default)]
    pub custom_flags: CustomCompileFlags,
    #[serde(default = "default_true")]
    pub auto_pak: bool,
    #[serde(default)]
    pub launch: bool,
    #[serde(default)]
    pub launch_options: GameLaunchOptions,
    #[serde(default)]
    pub game_dir: Option<PathBuf>,
    #[serde(default)]
    pub compiler_dir: Option<PathBuf>,
}

impl Default for PlayRequest {
    fn default() -> Self {
        Self {
            profile: None,
            vbsp_only: false,
            hotpatch_entities: false,
            cordon_only: false,
            cordon_bounds: None,
            custom_flags: CustomCompileFlags::default(),
            auto_pak: true,
            launch: false,
            launch_options: GameLaunchOptions::default(),
            game_dir: None,
            compiler_dir: None,
        }
    }
}

impl PlayRequest {
    pub fn effective_profile(&self) -> NativeCompileProfile {
        if self.vbsp_only {
            NativeCompileProfile::VbspOnly
        } else if self.cordon_only {
            NativeCompileProfile::CordonOnly
        } else {
            self.profile.unwrap_or(NativeCompileProfile::Fast)
        }
    }
}

/// Stored leak polyline and plain-language DE/EN explanations for the viewport & UI banner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeakSummary {
    pub points: Vec<[f64; 3]>,
    pub message_de: String,
    pub message_en: String,
}

/// Structured outcome returned by native Rust `Session::play`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaySummary {
    pub success: bool,
    #[serde(default)]
    pub cancelled: bool,
    pub leaked: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leak_points: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_de: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_en: Option<String>,
    pub launched: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toolchain: Option<String>,
    pub vmf_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bsp_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployed_bsp_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub packed_assets: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_assets: Vec<String>,
    #[serde(default)]
    pub pakfile_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<CompileTelemetryReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch_plan: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<String>,
    #[serde(default)]
    pub hotpatched: bool,
    #[serde(default)]
    pub hotpatch_ms: u64,
    #[serde(default)]
    pub entities_patched: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prt_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct HotpatchJobSpec {
    map: Map,
    bsp_path: PathBuf,
    deployed_bsp_path: Option<PathBuf>,
    prt_path: Option<PathBuf>,
}

/// Detached compile/launch job exported in `< 5 ms` under the `Session` lock and executed on a
/// worker thread **without** holding the `Session` mutex (`Paket 3.2d` / `3.3`).
#[derive(Debug, Clone)]
pub struct PreparedPlayJob {
    vmf_path: PathBuf,
    compile_dir: PathBuf,
    search_roots: Vec<PathBuf>,
    cleanup_temp_dir: bool,
    map_name: String,
    req: PlayRequest,
    hotpatch: Option<HotpatchJobSpec>,
    pending_stage_63b: Option<(PathBuf, Map)>,
}

impl PreparedPlayJob {
    /// Returns the staged VMF path prepared for compilation.
    pub fn vmf_path(&self) -> &Path {
        &self.vmf_path
    }

    /// Runs off-lock Paket 6.3b asset staging (if referenced by the map) without holding the
    /// `Session` mutex. Called automatically by [`Self::run_streaming`] on the worker thread.
    pub fn stage_pending_63b_assets(
        &mut self,
        game_dir: Option<&Path>,
    ) -> Result<bool, SessionError> {
        let Some((stage_root, map_snap)) = self.pending_stage_63b.take() else {
            return Ok(false);
        };
        crate::world_63b_ops::stage_paket_63b_assets_for_map(&map_snap, &stage_root, game_dir)?;
        if !self.search_roots.iter().any(|r| r == &stage_root) {
            self.search_roots.insert(0, stage_root);
        }
        Ok(true)
    }

    /// Runs native Rust VBSP/VVIS/VRAD + Auto-Pakfile + telemetry + optional Empires launch,
    /// or `< 1 s` BSP Lump-0 entity hotpatch when `req.hotpatch_entities` is enabled.
    pub fn run_blocking(self) -> Result<(PlaySummary, Option<LeakSummary>), SessionError> {
        self.run_streaming(&CompileCancelToken::new(), &|_| {})
    }

    /// Runs native compile (or entity hotpatch) with live progress streaming and cancellation.
    pub fn run_streaming(
        mut self,
        cancel: &CompileCancelToken,
        on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
    ) -> Result<(PlaySummary, Option<LeakSummary>), SessionError> {
        let resolved_game_dir = self.req.game_dir.clone().or_else(discover_empires_game_dir);

        if let Some(hp) = self.hotpatch {
            let outcome =
                hotpatch_bsp_files(&hp.map, &hp.bsp_path, hp.deployed_bsp_path.as_deref())?;
            let mut diagnostics = Vec::new();
            let (launched, launch_plan) =
                if self.req.launch && !cancel.is_cancelled() && outcome.deployed_bsp_path.is_some()
                {
                    maybe_launch_empires(
                        resolved_game_dir,
                        &self.map_name,
                        &self.req.launch_options,
                        &mut diagnostics,
                    )?
                } else {
                    (false, None)
                };
            return Ok((
                PlaySummary {
                    success: true,
                    cancelled: false,
                    leaked: false,
                    leak_points: Vec::new(),
                    leak_de: None,
                    leak_en: None,
                    launched,
                    profile: "hotpatch_entities".to_owned(),
                    toolchain: Some("omni-bsp-hotpatch".to_owned()),
                    vmf_path: self.vmf_path,
                    bsp_path: Some(outcome.bsp_path),
                    deployed_bsp_path: outcome.deployed_bsp_path,
                    packed_assets: Vec::new(),
                    missing_assets: Vec::new(),
                    pakfile_bytes: 0,
                    telemetry: None,
                    launch_plan,
                    diagnostics,
                    hotpatched: true,
                    hotpatch_ms: outcome.hotpatch_ms,
                    entities_patched: outcome.entities_patched,
                    prt_path: hp.prt_path,
                },
                None,
            ));
        }

        let mut pre_diagnostics = Vec::new();
        if let Err(err) = self.stage_pending_63b_assets(resolved_game_dir.as_deref()) {
            pre_diagnostics.push(format!("[warning] stage_63b_assets: {err}"));
        }

        let profile = self.req.effective_profile();
        let lights_rad = self
            .search_roots
            .iter()
            .chain(std::iter::once(&self.compile_dir))
            .map(|r| r.join(omni_source::FOLIAGE_RAD_FILENAME))
            .find(|p| p.is_file());
        let options = PlayCompileOptions {
            game_dir: resolved_game_dir.clone(),
            compiler_dir: self.req.compiler_dir.clone(),
            profile,
            vbsp_only: profile == NativeCompileProfile::VbspOnly,
            custom_flags: self.req.custom_flags.clone(),
            lights_rad,
            auto_pak: self.req.auto_pak,
            search_roots: self.search_roots.clone(),
            copy_to_game: profile != NativeCompileProfile::VbspOnly || self.req.launch,
            map_name: Some(self.map_name.clone()),
            ..PlayCompileOptions::default()
        };

        let compiled = compile_for_play_streaming(&self.vmf_path, &options, cancel, on_event)
            .map_err(|e| SessionError::Compile(format!("play compile failed: {e}")))?;

        let (leak_points, leak_de, leak_en, leak_summary) = match compiled.leak {
            Some(exp) => {
                let summary = LeakSummary {
                    points: exp.points.clone(),
                    message_de: exp.message_de.clone(),
                    message_en: exp.message_en.clone(),
                };
                (
                    exp.points,
                    Some(exp.message_de),
                    Some(exp.message_en),
                    Some(summary),
                )
            }
            None => (Vec::new(), None, None, None),
        };

        let mut diagnostics = pre_diagnostics;
        diagnostics.extend(
            compiled
                .diagnostics
                .into_iter()
                .map(|d| format!("[{}] {}: {}", d.severity, d.code, d.message)),
        );

        let (launched, launch_plan) = if self.req.launch
            && !cancel.is_cancelled()
            && compiled.success
            && !compiled.leaked
            && !compiled.cancelled
            && compiled.deployed_bsp_path.is_some()
        {
            maybe_launch_empires(
                resolved_game_dir,
                &self.map_name,
                &self.req.launch_options,
                &mut diagnostics,
            )?
        } else {
            (false, None)
        };

        let (packed_assets, missing_assets, pakfile_bytes) = match compiled.auto_pak {
            Some(rep) => (rep.packed, rep.missing, rep.pakfile_bytes),
            None => (Vec::new(), Vec::new(), 0),
        };

        let prt_path = if compiled.success && !compiled.leaked && !compiled.cancelled {
            detect_prt_path(&self.vmf_path, compiled.bsp_path.as_deref())
        } else {
            None
        };

        let keep_temp = self.cleanup_temp_dir
            && compiled.success
            && !compiled.leaked
            && !compiled.cancelled
            && compiled.bsp_path.is_some();
        if self.cleanup_temp_dir && !keep_temp {
            let _ = fs::remove_dir_all(&self.compile_dir);
        }

        Ok((
            PlaySummary {
                success: compiled.success,
                cancelled: compiled.cancelled,
                leaked: compiled.leaked,
                leak_points,
                leak_de,
                leak_en,
                launched,
                profile: profile.as_str().to_owned(),
                toolchain: compiled.toolchain_label,
                vmf_path: self.vmf_path,
                bsp_path: compiled.bsp_path,
                deployed_bsp_path: compiled.deployed_bsp_path,
                packed_assets,
                missing_assets,
                pakfile_bytes,
                telemetry: compiled.telemetry,
                launch_plan,
                diagnostics,
                hotpatched: false,
                hotpatch_ms: 0,
                entities_patched: 0,
                prt_path,
            },
            leak_summary,
        ))
    }
}

fn maybe_launch_empires(
    resolved_game_dir: Option<PathBuf>,
    map_name: &str,
    launch_options: &GameLaunchOptions,
    diagnostics: &mut Vec<String>,
) -> Result<(bool, Option<String>), SessionError> {
    let game_dir = resolved_game_dir.ok_or_else(|| {
        SessionError::InvalidConfig(
            "cannot launch Empires: game directory not found (choose it under Mapire menu > Settings)".to_owned(),
        )
    })?;
    let launch_plan = build_launch_plan_with_options(&game_dir, map_name, launch_options)
        .ok()
        .map(|plan| plan.display_text);
    match launch_empires_with_options(&game_dir, map_name, launch_options) {
        Ok(mut child) => {
            // Reap the detached game/Steam launcher on exit so Unix never leaves zombies.
            let _ = std::thread::Builder::new()
                .name("omni-game-reaper".to_owned())
                .spawn(move || {
                    let _ = child.wait();
                });
            Ok((true, launch_plan))
        }
        Err(err) => {
            diagnostics.push(format!("launch failed: {err}"));
            Ok((false, launch_plan))
        }
    }
}

pub fn prepare_play_job(
    session: &Session,
    req: &PlayRequest,
) -> Result<PreparedPlayJob, SessionError> {
    if session.is_editing_instance() {
        return Err(SessionError::InvalidConfig(
            "cannot compile or hotpatch while editing a func_instance; exit instance edit first"
                .to_owned(),
        ));
    }
    req.custom_flags
        .validate()
        .map_err(SessionError::InvalidConfig)?;
    req.launch_options
        .validate()
        .map_err(SessionError::InvalidConfig)?;

    if req.hotpatch_entities {
        let status = session.compile_delta_status();
        if status.kind != CompileDeltaKind::EntitiesOnlyHotpatchReady {
            return Err(SessionError::Compile(
                "geometry changed or no compiled BSP found — run a full compile first".to_owned(),
            ));
        }
        let rec = session
            .compile_delta_record()
            .expect("compile delta record verified ready");
        let compile_dir = rec
            .bsp_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(env::temp_dir);
        let map_name = rec
            .bsp_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("omni_map")
            .to_owned();
        return Ok(PreparedPlayJob {
            vmf_path: rec.bsp_path.with_extension("vmf"),
            compile_dir,
            search_roots: Vec::new(),
            cleanup_temp_dir: false,
            map_name,
            req: req.clone(),
            hotpatch: Some(HotpatchJobSpec {
                map: session.map().clone(),
                bsp_path: rec.bsp_path.clone(),
                deployed_bsp_path: rec.deployed_bsp_path.clone(),
                prt_path: rec.prt_path.clone(),
            }),
            pending_stage_63b: None,
        });
    }

    let cleanup_temp_dir = session.project_dir().is_none();
    let (compile_dir, map_name) = resolve_play_staging(session.project_dir())?;
    let vmf_path = compile_dir.join(format!("{map_name}.vmf"));

    if req.effective_profile() == NativeCompileProfile::CordonOnly {
        let explicit = req.cordon_bounds.map(|[mn, mx]| Aabb {
            min: DVec3::from_array(mn),
            max: DVec3::from_array(mx),
        });
        let sliced = slice_map_to_cordon(session.map(), explicit).map_err(SessionError::Compile)?;
        write_vmf(&sliced.map, &vmf_path)?;
    } else {
        session.export_vmf(&vmf_path)?;
    }

    let search_roots = crate::assets_71a_ops::collect_play_search_roots(session);
    // Defer VTF encoding & disk writes to `PreparedPlayJob::run_streaming` on the worker thread
    // so `prepare_play_job` never blocks the GUI thread under the `Session` mutex.
    let pending_stage_63b = map_references_paket_63b_assets(session.map()).then(|| {
        let stage_root = session
            .project_dir()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| compile_dir.clone());
        (stage_root, session.map().clone())
    });

    Ok(PreparedPlayJob {
        vmf_path,
        compile_dir,
        search_roots,
        cleanup_temp_dir,
        map_name,
        req: req.clone(),
        hotpatch: None,
        pending_stage_63b,
    })
}

pub fn apply_play_outcome(session: &mut Session, summary: &PlaySummary, leak: Option<LeakSummary>) {
    if let Some(leak_summary) = leak {
        session.set_last_leak(Some(leak_summary));
    } else if summary.success && !summary.leaked {
        session.clear_leak();
    }
    if summary.success
        && !summary.leaked
        && !summary.cancelled
        && !summary.hotpatched
        && let Some(bsp_path) = &summary.bsp_path
    {
        session.record_compiled_bsp(
            bsp_path.clone(),
            summary.deployed_bsp_path.clone(),
            summary.prt_path.clone(),
        );
    }
}

pub fn execute_play(session: &mut Session, req: &PlayRequest) -> Result<PlaySummary, SessionError> {
    let job = prepare_play_job(session, req)?;
    let (summary, leak) = job.run_blocking()?;
    apply_play_outcome(session, &summary, leak);
    Ok(summary)
}

fn map_references_paket_63b_assets(map: &Map) -> bool {
    if map.world_properties.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("detailvbsp") && v.to_ascii_lowercase().contains("detail_omni")
    }) {
        return true;
    }
    let is_63b_mat = |raw: &str| {
        let low = raw
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        low.starts_with("omni_sky/") || low.starts_with("omni_detail/")
    };
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .flat_map(|b| b.faces.iter())
        .any(|f| is_63b_mat(&f.material))
        || map.entities.iter().any(|e| {
            e.properties
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("material") && is_63b_mat(v))
        })
}

fn resolve_play_staging(project_dir: Option<&Path>) -> Result<(PathBuf, String), SessionError> {
    if let Some(dir) = project_dir {
        let play_dir = dir.join(LOCAL_DIR).join("play");
        fs::create_dir_all(&play_dir).map_err(|e| {
            SessionError::io(
                format!("create play staging dir `{}`", play_dir.display()),
                e,
            )
        })?;
        let raw_name = dir
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("omni_map");
        Ok((play_dir, sanitize_map_name(raw_name)))
    } else {
        let seq = PLAY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let play_dir = env::temp_dir().join(format!("omni_play_{pid}_{seq}"));
        fs::create_dir_all(&play_dir).map_err(|e| {
            SessionError::io(format!("create temp play dir `{}`", play_dir.display()), e)
        })?;
        Ok((play_dir, format!("omni_preview_{seq}")))
    }
}

fn sanitize_map_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() || lower == '_' {
            out.push(lower);
        } else if matches!(lower, '-' | ' ' | '.') && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "omni_map".to_owned()
    } else {
        trimmed.to_owned()
    }
}
