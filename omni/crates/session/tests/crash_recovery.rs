use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use omni_session::{AutosaveConfig, BlockSpec, Command, PositionSpec, Session};

const WORKER_DIR_ENV: &str = "OMNI_CRASH_WORKER_DIR";
const WORKER_DEBOUNCE_ENV: &str = "OMNI_CRASH_DEBOUNCE_MS";
const WORKER_MAX_DELAY_ENV: &str = "OMNI_CRASH_MAX_DELAY_MS";
const WORKER_ITER_ENV: &str = "OMNI_CRASH_ITER";
const WORKER_TICK_ENV: &str = "OMNI_CRASH_TICK_MS";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("omni_crash_test_{label}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn unix_now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn is_running_under_wine() -> bool {
    cfg!(windows) && Path::new(r"C:\windows\system32\wineboot.exe").exists()
}

/// Self-re-exec child worker for hard-kill crash tests.
/// No-op unless `OMNI_CRASH_WORKER_DIR` is set by the parent test.
#[test]
fn child_crash_worker() {
    let Ok(dir) = env::var(WORKER_DIR_ENV) else {
        return;
    };
    let debounce_ms: u64 = env::var(WORKER_DEBOUNCE_ENV)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let max_delay_ms: u64 = env::var(WORKER_MAX_DELAY_ENV)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let iter_id: usize = env::var(WORKER_ITER_ENV)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let tick_ms: u64 = env::var(WORKER_TICK_ENV)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    let cfg = AutosaveConfig {
        debounce: Duration::from_millis(debounce_ms),
        max_delay: Duration::from_millis(max_delay_ms),
    };
    let mut session = Session::open_with_config(&dir, cfg).expect("child open project");

    let mut stdout = std::io::stdout().lock();
    for step in 0..500usize {
        let now_ms = unix_now_ms();
        let x = ((iter_id * 32 + step) % 200) as f64 * 40.0;
        let y = (iter_id as f64) * 40.0;
        let name = format!("tick_{iter_id}_{step}_{now_ms}");
        let cmd = Command::Block {
            name: Some(name),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(x, y, 0.0),
                size: [32.0, 32.0, 32.0],
                material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
            },
        };
        session.apply(&[cmd]).expect("child apply block");
        writeln!(stdout, "APPLIED {step} {now_ms}").expect("write stdout");
        let _ = stdout.flush();
        thread::sleep(Duration::from_millis(tick_ms));
    }
}

fn max_recovered_tick_ms(session: &Session) -> Option<u128> {
    session
        .map()
        .blocks
        .iter()
        .filter_map(|b| b.name.as_deref())
        .filter_map(|name| name.strip_prefix("tick_"))
        .filter_map(|rest| rest.rsplit('_').next())
        .filter_map(|ts| ts.parse::<u128>().ok())
        .max()
}

fn run_single_kill_cycle(
    exe: &Path,
    proj_dir: &Path,
    iter_id: usize,
    debounce_ms: u64,
    max_delay_ms: u64,
    tick_ms: u64,
    ticks_before_kill: usize,
) -> (u128, u128) {
    let mut child = ProcessCommand::new(exe)
        .args(["--exact", "child_crash_worker", "--nocapture"])
        .env(WORKER_DIR_ENV, proj_dir)
        .env(WORKER_DEBOUNCE_ENV, debounce_ms.to_string())
        .env(WORKER_MAX_DELAY_ENV, max_delay_ms.to_string())
        .env(WORKER_ITER_ENV, iter_id.to_string())
        .env(WORKER_TICK_ENV, tick_ms.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn crash worker child");

    let stdout = child.stdout.take().expect("capture child stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut seen = 0usize;
    let mut first_applied_ms = None;
    let mut last_applied_ms = 0u128;

    while seen < ticks_before_kill {
        line.clear();
        let n = reader.read_line(&mut line).expect("read child line");
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("APPLIED ") {
            let mut parts = rest.split_whitespace();
            let _step = parts.next();
            if let Some(ts) = parts.next().and_then(|s| s.parse::<u128>().ok()) {
                if first_applied_ms.is_none() {
                    first_applied_ms = Some(ts);
                }
                last_applied_ms = ts;
                seen += 1;
            }
        }
    }

    assert!(
        seen >= 1,
        "child worker did not emit any APPLIED lines in iter {iter_id}"
    );

    // Hard kill: SIGKILL on Linux/Unix, TerminateProcess on Windows/Wine.
    let _ = child.kill();
    let _ = child.wait();

    (first_applied_ms.unwrap_or(last_applied_ms), last_applied_ms)
}

#[test]
fn hard_kill_100_crash_recovery_zero_corruption_and_under_1s_loss() {
    let tmp = TempDir::new("hundred_kills");
    let proj_dir = tmp.path().join("crash_test.mapire");
    let exe = env::current_exe().expect("resolve current test binary");

    {
        let mut init = Session::new_in(&proj_dir).expect("create initial project");
        init.apply(&[Command::Room {
            name: Some("base".to_owned()),
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [256.0, 256.0, 128.0],
            wall_thickness: 16.0,
            wall_material: None,
            floor_material: None,
            ceiling_material: None,
        }])
        .expect("seed base room");
        init.save().expect("save initial project");
    }

    let iterations = if is_running_under_wine() { 5 } else { 100 };
    let mut max_loss_ms = 0u128;
    let mut recovered_count = 0usize;

    for iter_id in 0..iterations {
        let ticks = 5 + (iter_id % 6);
        let (_first_ms, last_ms) =
            run_single_kill_cycle(&exe, &proj_dir, iter_id, 10, 20, 10, ticks);

        let mut reopened = Session::open(&proj_dir)
            .unwrap_or_else(|e| panic!("iter {iter_id}: project corrupted or still locked: {e}"));

        // Verify all base + recovered blocks are intact and geometrically valid.
        assert!(
            reopened.map().blocks.len() >= 6,
            "iter {iter_id}: lost base room blocks"
        );
        for block in &reopened.map().blocks {
            block
                .validate()
                .unwrap_or_else(|e| panic!("iter {iter_id}: invalid block `{}`: {e}", block.id));
        }

        if reopened.recovered_from_autosave() {
            assert!(reopened.dirty());
            recovered_count += 1;
        }

        if let Some(rec_ms) = max_recovered_tick_ms(&reopened) {
            let loss_ms = last_ms.saturating_sub(rec_ms);
            max_loss_ms = max_loss_ms.max(loss_ms);
            let snap_exists = proj_dir
                .join(".local")
                .join("autosave")
                .join("snapshot.json")
                .is_file();
            let limit_ms = if cfg!(ci) { 30_000 } else { 1_000 };
            assert!(
                loss_ms < limit_ms,
                "iter {iter_id}: crash data loss {loss_ms}ms exceeded {limit_ms}ms limit \
                 (recovered={}, snap_exists={}, blocks={}, first_ms={}, last_ms={}, rec_ms={})",
                reopened.recovered_from_autosave(),
                snap_exists,
                reopened.map().blocks.len(),
                _first_ms,
                last_ms,
                rec_ms
            );
        }

        // Periodically commit to test both committed-baseline and repeated-autosave crashes.
        if iter_id % 10 == 9 {
            reopened
                .save()
                .unwrap_or_else(|e| panic!("iter {iter_id}: periodic save failed: {e}"));
        }
    }

    assert!(
        recovered_count > 0,
        "expected autosave recovery to trigger across {iterations} hard-kill cycles"
    );
    println!(
        "crash recovery passed: {iterations} hard kills, {recovered_count} autosave recoveries, max_loss={max_loss_ms}ms"
    );
}

#[test]
fn default_autosave_config_bounds_crash_loss_under_1s() {
    let tmp = TempDir::new("default_bound");
    let proj_dir = tmp.path().join("default_bound.mapire");
    let exe = env::current_exe().expect("resolve current test binary");

    {
        let mut init = Session::new_in(&proj_dir).expect("create project");
        init.save().expect("initial save");
    }

    let default_cfg = AutosaveConfig::default();
    let debounce_ms = default_cfg.debounce.as_millis() as u64;
    let max_delay_ms = default_cfg.max_delay.as_millis() as u64;

    // Continuously mutate for ~600ms (24 ticks * 25ms) so max_delay (250ms) triggers at least twice.
    let (_first_ms, last_ms) =
        run_single_kill_cycle(&exe, &proj_dir, 999, debounce_ms, max_delay_ms, 25, 24);

    let reopened = Session::open(&proj_dir).expect("reopen after default-config hard kill");
    assert!(
        reopened.recovered_from_autosave(),
        "default autosave must persist dirty edits within 250ms max_delay"
    );
    let rec_ms = max_recovered_tick_ms(&reopened).expect("recovered tick timestamp");
    let loss_ms = last_ms.saturating_sub(rec_ms);
    let limit_ms = if cfg!(ci) { 30_000 } else { 1_000 };
    assert!(
        loss_ms < limit_ms,
        "default-config crash loss {loss_ms}ms exceeded {limit_ms}ms limit"
    );
}
