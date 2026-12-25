use std::fmt;
use std::io;
use std::path::PathBuf;

use omni_commands::CommandError;
use omni_source::VmfError;

/// Error returned by `omni-session` persistence, locking, autosave, and facade operations.
#[derive(Debug)]
pub enum SessionError {
    Io {
        context: String,
        source: io::Error,
    },
    AlreadyOwned {
        path: PathBuf,
        pid: Option<u32>,
        version: Option<String>,
        ipc_endpoint: Option<String>,
        is_headless_agent: bool,
    },
    InvalidFormat {
        path: PathBuf,
        detail: String,
    },
    UnsupportedVersion {
        path: PathBuf,
        found: u32,
        supported: u32,
    },
    InvalidConfig(String),
    Command(CommandError),
    CommandJson {
        index: Option<usize>,
        cmd: Option<String>,
        message: String,
        expected: Option<&'static str>,
    },
    Vmf(VmfError),
    NoProjectPath,
    NonDestructiveVmfGuard {
        path: PathBuf,
    },
    UnknownTopic {
        kind: String,
        name: String,
    },
    Autosave(String),
    Compile(String),
}

impl SessionError {
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl From<CommandError> for SessionError {
    fn from(err: CommandError) -> Self {
        Self::Command(err)
    }
}

impl From<VmfError> for SessionError {
    fn from(err: VmfError) -> Self {
        Self::Vmf(err)
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::AlreadyOwned {
                path,
                pid,
                version,
                ipc_endpoint,
                ..
            } => {
                write!(
                    f,
                    "project `{}` is already open by another process",
                    path.display()
                )?;
                if let Some(pid) = pid {
                    write!(f, " (pid {pid}")?;
                    if let Some(ver) = version {
                        write!(f, ", version {ver}")?;
                    }
                    if let Some(ep) = ipc_endpoint {
                        write!(f, ", ipc {ep}")?;
                    }
                    write!(f, ")")?;
                }
                Ok(())
            }
            Self::InvalidFormat { path, detail } => {
                write!(f, "invalid project file `{}`: {detail}", path.display())
            }
            Self::UnsupportedVersion {
                path,
                found,
                supported,
            } => write!(
                f,
                "unsupported format version {found} in `{}` (supported: {supported})",
                path.display()
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid project configuration: {msg}"),
            Self::Command(err) => write!(f, "{err}"),
            Self::CommandJson {
                index,
                cmd,
                message,
                expected,
            } => {
                match (index, cmd.as_deref()) {
                    (Some(i), Some(c)) => write!(f, "invalid command #{i} (`{c}`): {message}")?,
                    (Some(i), None) => write!(f, "invalid command #{i}: {message}")?,
                    (None, Some(c)) => write!(f, "invalid `{c}` command: {message}")?,
                    (None, None) => write!(f, "invalid commands JSON: {message}")?,
                }
                if let Some(exp) = expected {
                    write!(f, ". Expected shape: {exp}")?;
                }
                Ok(())
            }
            Self::Vmf(err) => write!(f, "VMF error: {err}"),
            Self::NoProjectPath => {
                write!(
                    f,
                    "session has no project directory yet; call `save_as` first"
                )
            }
            Self::NonDestructiveVmfGuard { path } => write!(
                f,
                "refusing to overwrite imported source VMF `{}` (non-destructive VMF rule); export to a different path",
                path.display()
            ),
            Self::UnknownTopic { kind, name } => write!(
                f,
                "unknown {kind} topic `{name}` (use name `\"all\"` to list available topics)"
            ),
            Self::Autosave(msg) => write!(f, "autosave error: {msg}"),
            Self::Compile(msg) => write!(f, "compile error: {msg}"),
        }
    }
}

impl std::error::Error for SessionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Command(err) => Some(err),
            Self::Vmf(err) => Some(err),
            _ => None,
        }
    }
}
