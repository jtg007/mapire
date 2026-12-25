use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::SessionError;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomically writes `bytes` to `target` using a same-directory temporary file,
/// `sync_all`, handle close, and cross-platform atomic rename.
pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> Result<(), SessionError> {
    let parent = target.parent().ok_or_else(|| SessionError::InvalidFormat {
        path: target.to_path_buf(),
        detail: "target path has no parent directory".to_owned(),
    })?;

    fs::create_dir_all(parent)
        .map_err(|e| SessionError::io(format!("create directory `{}`", parent.display()), e))?;

    let tmp_path = unique_temp_path(parent, target);

    let write_res = (|| -> Result<(), SessionError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| {
                SessionError::io(format!("create temp file `{}`", tmp_path.display()), e)
            })?;
        file.write_all(bytes).map_err(|e| {
            SessionError::io(format!("write temp file `{}`", tmp_path.display()), e)
        })?;
        file.sync_all()
            .map_err(|e| SessionError::io(format!("sync temp file `{}`", tmp_path.display()), e))?;
        drop(file);
        rename_replace(&tmp_path, target)?;
        sync_parent_dir(parent);
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Canonicalizes a path for equality checks even if the final file does not yet exist.
pub fn canonicalize_for_compare(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = fs::canonicalize(base) {
            return canon_parent.join(name);
        }
    }
    path.to_path_buf()
}

fn unique_temp_path(parent: &Path, target: &Path) -> PathBuf {
    let base_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{base_name}.tmp.{pid}.{seq}"))
}

#[cfg(not(windows))]
fn rename_replace(tmp_path: &Path, target: &Path) -> Result<(), SessionError> {
    fs::rename(tmp_path, target).map_err(|e| {
        SessionError::io(
            format!("rename `{}` -> `{}`", tmp_path.display(), target.display()),
            e,
        )
    })
}

#[cfg(windows)]
fn rename_replace(tmp_path: &Path, target: &Path) -> Result<(), SessionError> {
    use std::io::ErrorKind;
    use std::thread;
    use std::time::Duration;

    const MAX_ATTEMPTS: usize = 12;
    for attempt in 1..=MAX_ATTEMPTS {
        match fs::rename(tmp_path, target) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let transient = err.kind() == ErrorKind::PermissionDenied
                    || matches!(err.raw_os_error(), Some(5 | 32 | 33));
                if transient && attempt < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_millis((attempt as u64) * 5));
                    continue;
                }
                return Err(SessionError::io(
                    format!("rename `{}` -> `{}`", tmp_path.display(), target.display()),
                    err,
                ));
            }
        }
    }
    unreachable!("loop always returns on final attempt")
}

#[cfg(unix)]
fn sync_parent_dir(parent: &Path) {
    if let Ok(dir) = fs::File::open(parent) {
        let _ = dir.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent_dir(_parent: &Path) {}
