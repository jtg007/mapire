//! Cancellable, live-streaming native Source compiler executor (`omni-source`, Paket 3.3).
//!
//! Streams stdout/stderr line-by-line (including `\r` progress ticks) while polling a shared
//! [`CompileCancelToken`] and cleanly terminating the entire process group / process tree on
//! cancel or timeout on both Linux (POSIX `process_group(0)` + `kill(-pgid)`) and Windows
//! (`CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` + `taskkill /PID <pid> /T /F`).

#[cfg(windows)]
use std::env;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::builtin_materials::install_builtin_materials;
use crate::compiler::{
    CompileStep, CompilerToolchain, NativeCompileOptions, NativeCompileProfile,
    build_compile_steps_with_lighting,
};
use crate::lin::{LeakExplanation, explain_leak, read_lin_for_vmf};
use crate::vbsp::VbspError;

const POLL_INTERVAL: Duration = Duration::from_millis(40);
const POST_EXIT_PIPE_GRACE: Duration = Duration::from_millis(500);

/// Thread-safe cooperative cancellation handle shared between the GUI / caller and the runner.
#[derive(Debug, Clone, Default)]
pub struct CompileCancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CompileCancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Real-time compile progress event streamed to UI log panes and status indicators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileProgressEvent {
    StageStarted {
        stage: String,
        index: usize,
        total: usize,
    },
    LogLine {
        stage: String,
        is_stderr: bool,
        line: String,
    },
    StageFinished {
        stage: String,
        success: bool,
        elapsed_ms: u64,
    },
}

/// Structured outcome returned by [`run_native_compile`] / [`run_native_compile_streaming`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeCompileOutcome {
    pub success: bool,
    pub cancelled: bool,
    pub failed_stage: Option<String>,
    pub leaked: bool,
    pub leak: Option<LeakExplanation>,
    pub steps_run: Vec<String>,
    pub log: String,
}

/// Execute all generated native compile steps sequentially, checking for VBSP `.lin` leaks.
pub fn run_native_compile(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    profile: NativeCompileProfile,
    reject_leaks: bool,
) -> Result<NativeCompileOutcome, VbspError> {
    let opts = NativeCompileOptions {
        profile,
        reject_leaks,
        ..NativeCompileOptions::default()
    };
    run_native_compile_streaming(
        toolchain,
        vmf_path,
        game_dir,
        &opts,
        &CompileCancelToken::new(),
        &|_| {},
    )
}

/// Execute all native compile steps with live stdout/stderr streaming and real process cancellation.
pub fn run_native_compile_streaming(
    toolchain: &CompilerToolchain,
    vmf_path: &Path,
    game_dir: &Path,
    options: &NativeCompileOptions,
    cancel: &CompileCancelToken,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) -> Result<NativeCompileOutcome, VbspError> {
    if !vmf_path.is_file() {
        return Err(VbspError::VmfNotFound(vmf_path.to_path_buf()));
    }
    if cancel.is_cancelled() {
        return Ok(cancelled_outcome(None, Vec::new(), String::new()));
    }

    // Clear stale compile outputs before VBSP so a failed compile cannot reuse old `.bsp`/`.prt`.
    let _ = std::fs::remove_file(vmf_path.with_extension("lin"));
    let _ = std::fs::remove_file(vmf_path.with_extension("bsp"));
    let _ = std::fs::remove_file(vmf_path.with_extension("prt"));
    if let Err(message) = install_builtin_materials(vmf_path, game_dir) {
        on_event(CompileProgressEvent::LogLine {
            stage: "vbsp".to_owned(),
            is_stderr: true,
            line: format!("Warning: ground materials are missing in the game folder: {message}"),
        });
    }
    let skipped_pp = options
        .lighting
        .resolve(options.profile)
        .skipped_plusplus_features(toolchain.is_plusplus);
    if !skipped_pp.is_empty() && options.profile.runs_vvis() {
        on_event(CompileProgressEvent::LogLine {
            stage: "vrad".to_owned(),
            is_stderr: false,
            line: format!(
                "Note: stock VRAD active — skipped VRAD++-only flags ({}); install Tools++ for baked AO & soft sun.",
                skipped_pp.join(", ")
            ),
        });
    }
    let steps = build_compile_steps_with_lighting(
        toolchain,
        vmf_path,
        game_dir,
        options.profile,
        &options.custom_flags,
        options.lights_rad.as_deref(),
        &options.search_roots,
        &options.lighting,
    )?;
    let total_steps = steps.len();
    let mut steps_run = Vec::new();
    let mut combined_log = String::new();
    let mut any_leaked = false;
    let mut detected_leak: Option<LeakExplanation> = None;
    let timeout = options.timeout_seconds.map(Duration::from_secs);

    for (idx, step) in steps.into_iter().enumerate() {
        if cancel.is_cancelled() {
            return Ok(cancelled_outcome(Some(step.stage), steps_run, combined_log));
        }

        on_event(CompileProgressEvent::StageStarted {
            stage: step.stage.clone(),
            index: idx,
            total: total_steps,
        });
        let started = Instant::now();
        let res = run_cancellable_step(&step, toolchain, timeout, cancel, on_event)?;
        let elapsed_ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        steps_run.push(step.stage.clone());
        combined_log.push_str(&format!(
            "=== {} ===\n{}{}\n",
            step.stage, res.stdout, res.stderr
        ));

        if res.cancelled {
            on_event(CompileProgressEvent::StageFinished {
                stage: step.stage.clone(),
                success: false,
                elapsed_ms,
            });
            return Ok(cancelled_outcome(Some(step.stage), steps_run, combined_log));
        }

        if res.timed_out {
            combined_log.push_str(&format!("ERROR: stage `{}` timed out.\n", step.stage));
            on_event(CompileProgressEvent::StageFinished {
                stage: step.stage.clone(),
                success: false,
                elapsed_ms,
            });
            return Ok(NativeCompileOutcome {
                success: false,
                cancelled: false,
                failed_stage: Some(step.stage),
                leaked: false,
                leak: None,
                steps_run,
                log: combined_log,
            });
        }

        let text_leak =
            has_verified_leak_marker(&res.stdout) || has_verified_leak_marker(&res.stderr);
        let lin_points = if step.stage == "vbsp" {
            read_lin_for_vmf(vmf_path)
        } else {
            None
        };
        let leaked = text_leak || lin_points.is_some();
        if leaked {
            any_leaked = true;
            if detected_leak.is_none() {
                detected_leak = Some(explain_leak(lin_points.as_deref().unwrap_or(&[]), None));
            }
        }
        let fatal_err =
            has_fatal_compiler_error(&res.stdout) || has_fatal_compiler_error(&res.stderr);
        let stage_ok = res.status.is_some_and(|s| s.success())
            && !fatal_err
            && !(options.reject_leaks && leaked);

        on_event(CompileProgressEvent::StageFinished {
            stage: step.stage.clone(),
            success: stage_ok,
            elapsed_ms,
        });

        if !stage_ok {
            return Ok(NativeCompileOutcome {
                success: false,
                cancelled: false,
                failed_stage: Some(step.stage),
                leaked: any_leaked,
                leak: detected_leak,
                steps_run,
                log: combined_log,
            });
        }
    }

    Ok(NativeCompileOutcome {
        success: true,
        cancelled: false,
        failed_stage: None,
        leaked: any_leaked,
        leak: detected_leak,
        steps_run,
        log: combined_log,
    })
}

fn cancelled_outcome(
    stage: Option<String>,
    steps_run: Vec<String>,
    mut log: String,
) -> NativeCompileOutcome {
    log.push_str("=== cancelled by user ===\n");
    NativeCompileOutcome {
        success: false,
        cancelled: true,
        failed_stage: stage,
        leaked: false,
        leak: None,
        steps_run,
        log,
    }
}

struct StepOutput {
    status: Option<ExitStatus>,
    stdout: String,
    stderr: String,
    cancelled: bool,
    timed_out: bool,
}

fn run_cancellable_step(
    step: &CompileStep,
    toolchain: &CompilerToolchain,
    timeout: Option<Duration>,
    cancel: &CompileCancelToken,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) -> Result<StepOutput, VbspError> {
    let mut cmd = Command::new(&step.program);
    cmd.current_dir(&step.working_dir)
        .args(&step.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for (k, v) in &step.env_overrides {
        cmd.env(k, v);
    }
    configure_platform_process(&mut cmd, step, toolchain);

    let mut child = cmd.spawn().map_err(|source| VbspError::SpawnFailed {
        program: step.program.clone(),
        source,
    })?;

    let (line_tx, line_rx) = mpsc::channel::<(bool, String)>();
    if let Some(stdout) = child.stdout.take() {
        spawn_pipe_reader(stdout, false, line_tx.clone());
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_pipe_reader(stderr, true, line_tx.clone());
    }
    drop(line_tx);

    let deadline = timeout.map(|d| Instant::now() + d);
    let mut stdout_buf = String::new();
    let mut stderr_buf = String::new();
    let mut cancelled = false;
    let mut timed_out = false;
    let mut exit_status: Option<ExitStatus> = None;

    loop {
        drain_lines(
            &line_rx,
            &step.stage,
            &mut stdout_buf,
            &mut stderr_buf,
            on_event,
        );

        if cancel.is_cancelled() {
            terminate_process_tree(&mut child);
            cancelled = true;
            break;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            terminate_process_tree(&mut child);
            timed_out = true;
            break;
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_status = Some(status);
                break;
            }
            Ok(None) => thread::sleep(POLL_INTERVAL),
            Err(_) => break,
        }
    }

    // Drain any buffered output without hanging indefinitely if a background daemon (e.g.
    // `wineserver`) inherited the pipe handle.
    let grace_end = Instant::now() + POST_EXIT_PIPE_GRACE;
    loop {
        let now = Instant::now();
        if now >= grace_end {
            break;
        }
        match line_rx.recv_timeout((grace_end - now).min(Duration::from_millis(25))) {
            Ok((is_stderr, line)) => {
                record_line(
                    &step.stage,
                    is_stderr,
                    line,
                    &mut stdout_buf,
                    &mut stderr_buf,
                    on_event,
                );
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    Ok(StepOutput {
        status: exit_status,
        stdout: stdout_buf,
        stderr: stderr_buf,
        cancelled,
        timed_out,
    })
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    mut pipe: R,
    is_stderr: bool,
    tx: mpsc::Sender<(bool, String)>,
) {
    thread::spawn(move || {
        let mut chunk = [0u8; 512];
        let mut line_buf = Vec::with_capacity(256);
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) | Err(_) => {
                    if !line_buf.is_empty() {
                        let text = String::from_utf8_lossy(&line_buf).into_owned();
                        let _ = tx.send((is_stderr, text));
                    }
                    break;
                }
                Ok(n) => {
                    for &b in &chunk[..n] {
                        if b == b'\n' || b == b'\r' {
                            if !line_buf.is_empty() {
                                let text = String::from_utf8_lossy(&line_buf).into_owned();
                                line_buf.clear();
                                if tx.send((is_stderr, text)).is_err() {
                                    return;
                                }
                            }
                        } else {
                            line_buf.push(b);
                        }
                    }
                }
            }
        }
    });
}

fn drain_lines(
    rx: &mpsc::Receiver<(bool, String)>,
    stage: &str,
    stdout_buf: &mut String,
    stderr_buf: &mut String,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) {
    while let Ok((is_stderr, line)) = rx.try_recv() {
        record_line(stage, is_stderr, line, stdout_buf, stderr_buf, on_event);
    }
}

fn record_line(
    stage: &str,
    is_stderr: bool,
    line: String,
    stdout_buf: &mut String,
    stderr_buf: &mut String,
    on_event: &(dyn Fn(CompileProgressEvent) + Send + Sync),
) {
    if is_stderr {
        stderr_buf.push_str(&line);
        stderr_buf.push('\n');
    } else {
        stdout_buf.push_str(&line);
        stdout_buf.push('\n');
    }
    on_event(CompileProgressEvent::LogLine {
        stage: stage.to_owned(),
        is_stderr,
        line,
    });
}

fn has_verified_leak_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("*** leaked ***")
        || low.contains("**** leaked ****")
        || low.contains("leak detected")
        || low.contains("map was leaked")
}

fn has_fatal_compiler_error(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("fatal error") || low.contains("error opening ")
}

#[cfg(unix)]
fn configure_platform_process(
    cmd: &mut Command,
    _step: &CompileStep,
    _toolchain: &CompilerToolchain,
) {
    use std::os::unix::process::CommandExt;
    // Isolate compiler + Wine/Proton children in their own process group so cancel kills the tree.
    cmd.process_group(0);
}

#[cfg(windows)]
fn configure_platform_process(
    cmd: &mut Command,
    step: &CompileStep,
    toolchain: &CompilerToolchain,
) {
    use std::os::windows::process::CommandExt;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

    // Prepend tool & compiler `bin/` directories to `PATH` so `tier0.dll`/`vstdlib.dll` resolve.
    let mut paths = Vec::new();
    for dir in [step.program.parent(), toolchain.vbsp.parent()]
        .into_iter()
        .flatten()
    {
        let p = dir.to_path_buf();
        if !paths.contains(&p) {
            paths.push(p);
        }
    }
    if !paths.is_empty() {
        let existing = env::var_os("PATH").unwrap_or_default();
        paths.extend(env::split_paths(&existing));
        if let Ok(joined) = env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
    }
}

#[cfg(unix)]
fn terminate_process_tree(child: &mut Child) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;
    const SIGKILL: i32 = 9;

    let pgid = child.id() as i32;
    if pgid > 0 {
        // SAFETY: `child` was spawned with `process_group(0)`, so `-pgid` targets only its group.
        unsafe {
            kill(-pgid, SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(600);
        let mut direct_exited = false;
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                direct_exited = true;
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        if direct_exited {
            // Brief grace then sweep `-pgid` with `SIGKILL` so grandchildren outliving a wrapper
            // (e.g. Wine/Proton/shell) are guaranteed terminated.
            thread::sleep(Duration::from_millis(30));
        }
        unsafe {
            kill(-pgid, SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(windows)]
fn terminate_process_tree(child: &mut Child) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let pid = child.id().to_string();
    let _ = Command::new("taskkill")
        .args(["/PID", &pid, "/T", "/F"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status();
    let _ = child.kill();
    let _ = child.wait();
}
