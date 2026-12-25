//! Isolated Empires dedicated-server bot-smoke arg builder, log analyzer & runner (Paket 7.3).
//!
//! Strictly shell-free (arg-list `Command`), zero `unsafe`, cross-platform Windows & Linux,
//! guaranteed `kill()` + `wait()` cleanup on timeout/exit/drop.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::dedicated_deploy::{ensure_isolated_target_root, write_isolated_overlay_gameinfo};
use crate::release::sanitize_map_name;
use crate::vpk::AssetError;

pub use crate::dedicated_deploy::{
    DedicatedServerInstall, IsolatedDeployRequest, IsolatedDeployResult, discover_dedicated_server,
    stage_isolated_server_deploy,
};

static SMOKE_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Fatal error signatures ported from `source/deployment/runtime_smoke_models.py`.
const FATAL_PATTERNS: &[(&str, &[&str])] = &[
    (
        "map_not_found",
        &[
            "couldn't find map",
            "failed to find map",
            "not found.bsp",
            "not found .bsp",
        ],
    ),
    (
        "bsp_rejected",
        &[
            "invalid bsp",
            "bad bsp",
            "couldn't crc server map",
            "bsp rejected",
        ],
    ),
    (
        "missing_mandatory_entity",
        &["missing mandatory", "no emp_info_params"],
    ),
    (
        "invalid_keyvalue",
        &["invalid keyvalue", "bad keyvalue", "unknown keyvalue"],
    ),
    (
        "entity_creation_failure",
        &[
            "failed to create entity",
            "cannot spawn entity",
            "failed spawn entity",
        ],
    ),
    (
        "round_initialization_failure",
        &["round initialization failed", "failed to initialize round"],
    ),
    (
        "server_crash",
        &[
            "segmentation fault",
            "signal 11",
            "sigsegv",
            "crashed",
            "fatal error",
            "host_error",
        ],
    ),
];

/// Highest runtime milestone observed during a dedicated-server bot smoke run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BotSmokeLevel {
    #[default]
    NotTested,
    ProcessStarted,
    MapLoaded,
    EntitiesInitialized,
    RoundInitialized,
    BotsActive,
}

/// Structured diagnostic parsed from a `srcds` smoke transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotSmokeDiagnostic {
    pub code: String,
    pub message: String,
    pub severity: String,
}

/// Configuration for [`plan_bot_smoke_args`] and [`run_isolated_bot_smoke`].
#[derive(Debug, Clone)]
pub struct BotSmokeRequest {
    pub server: DedicatedServerInstall,
    pub map_name: String,
    pub bsp_path: PathBuf,
    pub nav_path: Option<PathBuf>,
    pub deploy_root: Option<PathBuf>,
    pub port: u16,
    pub bot_quota: u32,
    pub timeout_seconds: u64,
    pub allow_overwrite_stock: bool,
}

/// Outcome returned by [`analyze_srcds_smoke_log`] and [`run_isolated_bot_smoke`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotSmokeReport {
    pub map_name: String,
    pub success: bool,
    pub level: BotSmokeLevel,
    pub fatal_errors: Vec<BotSmokeDiagnostic>,
    pub warnings: Vec<String>,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub log_excerpt: String,
}

/// Build safe, shell-free `srcds` launch arguments for an isolated bot smoke check.
pub fn plan_bot_smoke_args(req: &BotSmokeRequest) -> Vec<String> {
    let map_name = sanitize_map_name(&req.map_name);
    let port = if req.port == 0 { 27095 } else { req.port };
    vec![
        "-game".to_owned(),
        "empires".to_owned(),
        "+map".to_owned(),
        map_name,
        "-port".to_owned(),
        port.to_string(),
        "-norestart".to_owned(),
        "-console".to_owned(),
        "-insecure".to_owned(),
        "-nomaster".to_owned(),
        "-ip".to_owned(),
        "127.0.0.1".to_owned(),
        "+sv_lan".to_owned(),
        "1".to_owned(),
        "+sv_cheats".to_owned(),
        "0".to_owned(),
        "+tv_enable".to_owned(),
        "0".to_owned(),
        "+log".to_owned(),
        "on".to_owned(),
        "+bot_quota".to_owned(),
        req.bot_quota.to_string(),
    ]
}

/// Classify a captured `srcds` stdout/stderr transcript using exact fatal error patterns.
pub fn analyze_srcds_smoke_log(log_text: &str, map_name: &str) -> BotSmokeReport {
    let mut state = SmokeLogState::new(map_name);
    for line in log_text.lines() {
        state.feed_line(line);
    }
    state.into_report(log_text, false, None)
}

struct SmokeLogState {
    clean_map: String,
    level: BotSmokeLevel,
    fatal_errors: Vec<BotSmokeDiagnostic>,
    warnings: Vec<String>,
    seen_fatal: BTreeSet<&'static str>,
}

impl SmokeLogState {
    fn new(map_name: &str) -> Self {
        Self {
            clean_map: sanitize_map_name(map_name),
            level: BotSmokeLevel::NotTested,
            fatal_errors: Vec::new(),
            warnings: Vec::new(),
            seen_fatal: BTreeSet::new(),
        }
    }

    fn feed_line(&mut self, line: &str) {
        if line.trim().is_empty() {
            return;
        }
        self.level = self.level.max(BotSmokeLevel::ProcessStarted);
        let low = line.to_ascii_lowercase();
        if let Some(code) = detect_fatal_code(&low)
            && self.seen_fatal.insert(code)
        {
            self.fatal_errors.push(BotSmokeDiagnostic {
                code: code.to_owned(),
                message: line.trim().to_owned(),
                severity: "error".to_owned(),
            });
        }
        if (low.contains("warning") || low.contains("warn:")) && self.warnings.len() < 20 {
            self.warnings.push(line.trim().to_owned());
        }
        if (low.contains("loading map") || low.contains("started map"))
            && (self.clean_map.is_empty() || low.contains(&self.clean_map))
        {
            self.level = self.level.max(BotSmokeLevel::MapLoaded);
        }
        if low.contains("dispatchspawn")
            || low.contains("mapentity_parseallentities")
            || low.contains("entity initialized")
            || low.contains("all required entities initialized")
        {
            self.level = self.level.max(BotSmokeLevel::EntitiesInitialized);
        }
        if low.contains("round initialized")
            || low.contains("round started")
            || low.contains("teamplay_round_start")
            || low.contains("empires game rules initialized")
        {
            self.level = self.level.max(BotSmokeLevel::RoundInitialized);
        }
        if (contains_word(&low, "bot")
            && (low.contains("connected") || low.contains("added") || low.contains("spawned")))
            || low.contains("bots active")
        {
            self.level = self.level.max(BotSmokeLevel::BotsActive);
        }
    }

    fn into_report(
        self,
        log_text: &str,
        timed_out: bool,
        exit_code: Option<i32>,
    ) -> BotSmokeReport {
        let success =
            !timed_out && self.fatal_errors.is_empty() && self.level >= BotSmokeLevel::MapLoaded;
        BotSmokeReport {
            map_name: self.clean_map,
            success,
            level: self.level,
            fatal_errors: self.fatal_errors,
            warnings: self.warnings,
            timed_out,
            exit_code,
            log_excerpt: tail_lines(log_text, 40),
        }
    }
}

/// Stage `req.bsp_path` into an isolated overlay mount, run `srcds` with strict timeout and
/// guaranteed `kill()` + `wait()` cleanup, and return the parsed [`BotSmokeReport`].
pub fn run_isolated_bot_smoke(req: &BotSmokeRequest) -> Result<BotSmokeReport, AssetError> {
    let cancel = AtomicBool::new(false);
    run_isolated_bot_smoke_cancellable(req, &cancel).map_err(AssetError::InvalidFormat)
}

/// Like [`run_isolated_bot_smoke`], polling `cancel` so UI/session document switches abort `srcds`
/// immediately without waiting for timeout expiration.
pub fn run_isolated_bot_smoke_cancellable(
    req: &BotSmokeRequest,
    cancel: &AtomicBool,
) -> Result<BotSmokeReport, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(cancelled_smoke_report(&req.map_name));
    }
    let temp_root = if req.deploy_root.is_none() {
        let seq = SMOKE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_srcds_smoke_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Some(TempDirGuard(dir))
    } else {
        None
    };
    let deploy_root = req
        .deploy_root
        .as_deref()
        .or_else(|| temp_root.as_ref().map(|g| g.0.as_path()))
        .expect("deploy root present");

    if !req.allow_overwrite_stock {
        ensure_isolated_target_root(deploy_root, &req.server).map_err(|e| e.to_string())?;
    }
    let _staged = stage_isolated_server_deploy(&IsolatedDeployRequest {
        target_root: deploy_root.to_path_buf(),
        map_name: req.map_name.clone(),
        bsp_path: req.bsp_path.clone(),
        nav_path: req.nav_path.clone(),
        cfg_path: None,
        overview_txt_path: None,
        allow_overwrite_stock: req.allow_overwrite_stock,
    })
    .map_err(|e| e.to_string())?;

    let overlay_dir =
        write_isolated_overlay_gameinfo(deploy_root, &req.server).map_err(|e| e.to_string())?;
    let mut args = plan_bot_smoke_args(req);
    if args.len() >= 2 && args[0] == "-game" {
        args[1] = overlay_dir.to_string_lossy().into_owned();
    }

    let (program, ld_path) = resolve_smoke_binary(&req.server);
    let mut cmd = Command::new(&program);
    cmd.current_dir(&req.server.root_dir)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(ld) = ld_path {
        cmd.env("LD_LIBRARY_PATH", ld);
    }

    let mut guard = ChildGuard(Some(cmd.spawn().map_err(|e| e.to_string())?));
    let (tx, rx) = mpsc::channel::<String>();
    if let Some(child_ref) = guard.0.as_mut() {
        if let Some(out) = child_ref.stdout.take() {
            spawn_reader(out, tx.clone());
        }
        if let Some(err) = child_ref.stderr.take() {
            spawn_reader(err, tx.clone());
        }
    }
    drop(tx);

    let deadline = Instant::now() + Duration::from_secs(req.timeout_seconds.max(1));
    let mut log = String::new();
    let mut state = SmokeLogState::new(&req.map_name);
    let (mut timed_out, mut cancelled, mut exit_code) = (false, false, None);
    let target_level = if req.bot_quota > 0 {
        BotSmokeLevel::BotsActive
    } else {
        BotSmokeLevel::MapLoaded
    };

    loop {
        while let Ok(line) = rx.try_recv() {
            state.feed_line(&line);
            log.push_str(&line);
            log.push('\n');
        }
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        if !state.fatal_errors.is_empty() || state.level >= target_level {
            break;
        }
        if let Some(status) = guard.0.as_mut().and_then(|c| c.try_wait().ok().flatten()) {
            exit_code = status.code();
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }

    guard.terminate();
    let drain_end = Instant::now() + Duration::from_millis(300);
    while Instant::now() < drain_end {
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(line) => {
                state.feed_line(&line);
                log.push_str(&line);
                log.push('\n');
            }
            Err(_) => break,
        }
    }

    if cancelled {
        state.warnings.push("smoke run cancelled".to_owned());
        let mut rep = state.into_report(&log, false, exit_code);
        rep.success = false;
        return Ok(rep);
    }
    Ok(state.into_report(&log, timed_out, exit_code))
}

fn cancelled_smoke_report(map_name: &str) -> BotSmokeReport {
    BotSmokeReport {
        map_name: sanitize_map_name(map_name),
        success: false,
        level: BotSmokeLevel::NotTested,
        fatal_errors: Vec::new(),
        warnings: vec!["smoke run cancelled".to_owned()],
        timed_out: false,
        exit_code: None,
        log_excerpt: String::new(),
    }
}

fn resolve_smoke_binary(server: &DedicatedServerInstall) -> (PathBuf, Option<String>) {
    #[cfg(unix)]
    {
        let direct = server.root_dir.join("srcds_linux");
        if direct.is_file() {
            let mut parts = vec![
                server.root_dir.to_string_lossy().into_owned(),
                server.root_dir.join("bin").to_string_lossy().into_owned(),
            ];
            if let Some(existing) = env::var_os("LD_LIBRARY_PATH") {
                let s = existing.to_string_lossy();
                if !s.is_empty() {
                    parts.push(s.into_owned());
                }
            }
            return (direct, Some(parts.join(":")));
        }
    }
    (server.binary_path.clone(), None)
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0usize;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let pos = start + rel;
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_idx = pos + nlen;
        let right_ok = right_idx >= bytes.len() || !bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn detect_fatal_code(low: &str) -> Option<&'static str> {
    if (low.contains("failed to load") || low.contains("unable to load"))
        && (low.contains(".so") || low.contains("library") || low.contains("server binary"))
        && !low.contains("libtinfo")
        && !low.contains("libncurses")
        && !low.contains("readline")
    {
        return Some("runtime_library_failure");
    }
    if low.contains("map ") && (low.contains(" not found") || low.contains("couldn't be found")) {
        return Some("map_not_found");
    }
    FATAL_PATTERNS
        .iter()
        .find(|(_, needles)| needles.iter().any(|n| low.contains(n)))
        .map(|&(code, _)| code)
}

fn spawn_reader<R: Read + Send + 'static>(mut pipe: R, tx: mpsc::Sender<String>) {
    thread::spawn(move || {
        let mut buf = [0u8; 512];
        let mut line = Vec::with_capacity(256);
        while let Ok(n) = pipe.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                if b == b'\n' || b == b'\r' {
                    if !line.is_empty() {
                        let s = String::from_utf8_lossy(&line).into_owned();
                        line.clear();
                        if tx.send(s).is_err() {
                            return;
                        }
                    }
                } else {
                    line.push(b);
                }
            }
        }
        if !line.is_empty() {
            let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
        }
    });
}

fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(max_lines)..].join("\n")
}

struct ChildGuard(Option<Child>);
impl ChildGuard {
    fn terminate(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
