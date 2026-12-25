use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;

const OWNER_LOCK_FILE: &str = "owner.lock";
const OWNER_INFO_SIDECAR: &str = "owner.json";

/// Metadata persisted inside `<project>.mapire/.local/owner.lock` and unlocked `owner.json`
/// (so native Windows clients can read owner PID/IPC endpoint without `ERROR_LOCK_VIOLATION`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnerInfo {
    pub pid: u32,
    pub version: String,
    pub started_unix_ms: u128,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipc_endpoint: Option<String>,
    #[serde(default)]
    pub is_headless_agent: bool,
}

/// Exclusive OS-level single-owner lock for an open `.mapire` project directory.
#[derive(Debug)]
pub struct OwnerLock {
    file: File,
    lock_path: PathBuf,
    sidecar_path: PathBuf,
    info: OwnerInfo,
}

impl OwnerLock {
    /// Acquires an exclusive non-blocking lock on `<project_dir>/.local/owner.lock`.
    ///
    /// Never truncates the file before acquiring the lock so existing owner metadata
    /// remains intact when reporting `SessionError::AlreadyOwned`.
    pub fn acquire(project_dir: &Path) -> Result<Self, SessionError> {
        let local_dir = project_dir.join(".local");
        fs::create_dir_all(&local_dir).map_err(|e| {
            SessionError::io(format!("create local dir `{}`", local_dir.display()), e)
        })?;

        let lock_path = local_dir.join(OWNER_LOCK_FILE);
        let sidecar_path = local_dir.join(OWNER_INFO_SIDECAR);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| SessionError::io(format!("open lock `{}`", lock_path.display()), e))?;

        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                let existing = read_owner_info_best_effort(&sidecar_path, &lock_path);
                return Err(SessionError::AlreadyOwned {
                    path: project_dir.to_path_buf(),
                    pid: existing.as_ref().map(|i| i.pid),
                    version: existing.as_ref().map(|i| i.version.clone()),
                    ipc_endpoint: existing.as_ref().and_then(|i| i.ipc_endpoint.clone()),
                    is_headless_agent: existing.as_ref().is_some_and(|i| i.is_headless_agent),
                });
            }
            Err(TryLockError::Error(err)) => {
                return Err(SessionError::io(
                    format!("lock `{}`", lock_path.display()),
                    err,
                ));
            }
        }

        let info = OwnerInfo {
            pid: std::process::id(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            started_unix_ms: unix_now_ms(),
            ipc_endpoint: None,
            is_headless_agent: false,
        };
        let mut guard = Self {
            file,
            lock_path,
            sidecar_path,
            info,
        };
        guard.persist_info()?;
        Ok(guard)
    }

    pub fn info(&self) -> &OwnerInfo {
        &self.info
    }

    /// Publishes the active local IPC endpoint (and whether this owner is a headless MCP agent)
    /// into `owner.lock` and `owner.json` so subsequent CLI/GUI processes can attach or take over.
    pub fn set_ipc_endpoint(
        &mut self,
        ipc_endpoint: Option<String>,
        is_headless_agent: bool,
    ) -> Result<(), SessionError> {
        self.info.ipc_endpoint = ipc_endpoint;
        self.info.is_headless_agent = is_headless_agent;
        self.persist_info()
    }

    fn persist_info(&mut self) -> Result<(), SessionError> {
        let mut payload =
            serde_json::to_string_pretty(&self.info).map_err(|e| SessionError::InvalidFormat {
                path: self.lock_path.clone(),
                detail: format!("serialize owner info: {e}"),
            })?;
        payload.push('\n');

        self.file.set_len(0).map_err(|e| {
            SessionError::io(format!("truncate lock `{}`", self.lock_path.display()), e)
        })?;
        self.file.seek(SeekFrom::Start(0)).map_err(|e| {
            SessionError::io(format!("seek lock `{}`", self.lock_path.display()), e)
        })?;
        self.file.write_all(payload.as_bytes()).map_err(|e| {
            SessionError::io(format!("write lock `{}`", self.lock_path.display()), e)
        })?;
        self.file.sync_all().map_err(|e| {
            SessionError::io(format!("sync lock `{}`", self.lock_path.display()), e)
        })?;

        let _ = atomic_write_bytes(&self.sidecar_path, payload.as_bytes());
        Ok(())
    }
}

impl Drop for OwnerLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.sidecar_path);
        let _ = self.file.unlock();
    }
}

/// Best-effort read of the active owner's metadata for `project_dir` (prefers unlocked `owner.json`).
pub fn read_active_owner_info(project_dir: &Path) -> Option<OwnerInfo> {
    let local = project_dir.join(".local");
    read_owner_info_best_effort(
        &local.join(OWNER_INFO_SIDECAR),
        &local.join(OWNER_LOCK_FILE),
    )
}

fn read_owner_info_best_effort(sidecar_path: &Path, lock_path: &Path) -> Option<OwnerInfo> {
    for candidate in [sidecar_path, lock_path] {
        if let Ok(mut f) = File::open(candidate) {
            let mut buf = String::new();
            if f.read_to_string(&mut buf).is_ok()
                && let Ok(parsed) = serde_json::from_str::<OwnerInfo>(&buf)
            {
                return Some(parsed);
            }
        }
    }
    None
}

pub fn unix_now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}
