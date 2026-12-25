//! Pure-Rust native VBSP seal / leak verification (Paket 3.3 — zero Python runtime).

use std::env;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::compiler::{NativeCompileProfile, discover_compiler_toolchain, run_native_compile};
use crate::user_paths::discover_empires_game_dir;

/// Options for invoking the VBSP seal checker.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VbspCheckOptions {
    pub python_bin: Option<PathBuf>,
    pub repo_root: Option<PathBuf>,
    pub game_dir: Option<PathBuf>,
}

/// One structured diagnostic emitted during compilation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbspDiagnostic {
    pub code: String,
    pub message: String,
    pub severity: String,
}

/// Outcome of running a native VBSP seal / leak check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbspCheckResult {
    pub success: bool,
    pub stage: String,
    pub return_code: i32,
    pub error_code: Option<String>,
    pub leaked: bool,
    pub diagnostics: Vec<VbspDiagnostic>,
    pub raw_json: String,
}

/// Error returned if the Source compiler toolchain could not be discovered or launched.
#[derive(Debug)]
pub enum VbspError {
    VmfNotFound(PathBuf),
    GameDirNotFound,
    CompilerNotFound(PathBuf),
    RepoRootNotFound,
    PythonNotFound(PathBuf),
    SpawnFailed {
        program: PathBuf,
        source: std::io::Error,
    },
    InvalidJson {
        message: String,
        stdout: String,
        stderr: String,
    },
    Io(std::io::Error),
}

impl fmt::Display for VbspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VmfNotFound(p) => write!(f, "VMF file not found: {}", p.display()),
            Self::GameDirNotFound => write!(
                f,
                "Empires game directory not found (choose it under Mapire menu > Settings, or set OMNI_EMPIRES_DIR)"
            ),
            Self::CompilerNotFound(game_dir) => write!(
                f,
                "no vbsp/vbsp++ compiler found for `{}` (choose the compiler folder under Mapire menu > Settings, or set OMNI_COMPILER_DIR)",
                game_dir.display()
            ),
            Self::RepoRootNotFound => {
                write!(
                    f,
                    "unable to locate repository root containing `source/compiler/__main__.py`"
                )
            }
            Self::PythonNotFound(root) => {
                write!(
                    f,
                    "unable to locate Python interpreter under `{}`",
                    root.display()
                )
            }
            Self::SpawnFailed { program, source } => {
                write!(f, "failed to launch `{}`: {source}", program.display())
            }
            Self::InvalidJson {
                message,
                stdout,
                stderr,
            } => write!(
                f,
                "failed to parse compiler output ({message}); stdout=`{stdout}`, stderr=`{stderr}`"
            ),
            Self::Io(err) => write!(f, "compiler I/O error: {err}"),
        }
    }
}

impl std::error::Error for VbspError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SpawnFailed { source, .. } => Some(source),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for VbspError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Locate the repository root containing `source/compiler/__main__.py` (used for legacy config lookup).
pub fn discover_repo_root() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd);
    }
    // Developer builds only: release binaries must not embed the build machine's folder.
    #[cfg(debug_assertions)]
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    for start in candidates {
        for ancestor in start.ancestors() {
            if ancestor
                .join("source")
                .join("compiler")
                .join("__main__.py")
                .is_file()
            {
                return Some(ancestor.to_path_buf());
            }
        }
    }
    None
}

/// Legacy helper kept for compatibility with external Wine test guards.
pub fn discover_python_bin(repo_root: &Path) -> Option<PathBuf> {
    #[cfg(windows)]
    let candidate = repo_root.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let candidate = repo_root.join(".venv").join("bin").join("python");

    candidate.is_file().then_some(candidate)
}

/// Run a native Rust VBSP-only seal / leak check (zero Python!) and return structured results.
pub fn check_vmf_seal(
    vmf_path: &Path,
    options: &VbspCheckOptions,
) -> Result<VbspCheckResult, VbspError> {
    if !vmf_path.is_file() {
        return Err(VbspError::VmfNotFound(vmf_path.to_path_buf()));
    }
    let abs_vmf = if vmf_path.is_absolute() {
        vmf_path.to_path_buf()
    } else {
        env::current_dir()?.join(vmf_path)
    };
    let game_dir = match &options.game_dir {
        Some(path) => path.clone(),
        None => discover_empires_game_dir().ok_or(VbspError::GameDirNotFound)?,
    };
    let toolchain = discover_compiler_toolchain(&game_dir)
        .ok_or_else(|| VbspError::CompilerNotFound(game_dir.clone()))?;

    let outcome = run_native_compile(
        &toolchain,
        &abs_vmf,
        &game_dir,
        NativeCompileProfile::VbspOnly,
        true,
    )?;

    let mut diagnostics = Vec::new();
    let error_code = if outcome.leaked {
        diagnostics.push(VbspDiagnostic {
            code: "vbsp_leak_detected".to_owned(),
            message: "VBSP reported a verified leak signal".to_owned(),
            severity: "error".to_owned(),
        });
        Some("vbsp_leak_detected".to_owned())
    } else if !outcome.success {
        diagnostics.push(VbspDiagnostic {
            code: "vbsp_failed".to_owned(),
            message: "VBSP returned a failure status".to_owned(),
            severity: "error".to_owned(),
        });
        Some("vbsp_failed".to_owned())
    } else {
        None
    };

    Ok(VbspCheckResult {
        success: outcome.success,
        stage: outcome.failed_stage.unwrap_or_else(|| "vbsp".to_owned()),
        return_code: if outcome.success { 0 } else { 1 },
        error_code,
        leaked: outcome.leaked,
        diagnostics,
        raw_json: outcome.log,
    })
}
