use std::fmt;

use omni_map::GeometryError;

/// Actionable error returned when a command or batch cannot be applied.
#[derive(Debug, Clone, PartialEq)]
pub enum CommandError {
    InvalidArgument {
        command: &'static str,
        message: String,
        expected: &'static str,
    },
    TargetNotFound {
        target: String,
    },
    AmbiguousTarget {
        target: String,
        matches: Vec<String>,
    },
    DuplicateName {
        name: String,
    },
    InvalidAnchor {
        expr: String,
        reason: String,
    },
    NothingToUndo,
    NothingToRedo,
    Geometry(GeometryError),
    Serialization(String),
    InternalPanic(String),
}

impl From<GeometryError> for CommandError {
    fn from(err: GeometryError) -> Self {
        Self::Geometry(err)
    }
}

impl fmt::Display for CommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument {
                command,
                message,
                expected,
            } => write!(
                f,
                "invalid `{command}` command: {message}. Expected form: {expected}"
            ),
            Self::TargetNotFound { target } => write!(
                f,
                "target `{target}` not found (pass an existing block/entity ID, name, or room prefix)"
            ),
            Self::AmbiguousTarget { target, matches } => write!(
                f,
                "target `{target}` is ambiguous; matches: {}. Use an explicit ID instead",
                matches.join(", ")
            ),
            Self::DuplicateName { name } => write!(
                f,
                "name `{name}` is already in use; choose a unique non-empty name"
            ),
            Self::InvalidAnchor { expr, reason } => write!(
                f,
                "invalid anchor `{expr}`: {reason}. Expected `<target>.<anchor>` (valid anchors: east, west, north, south, top, roof, bottom, floor, center, min, max)"
            ),
            Self::NothingToUndo => write!(f, "nothing to undo (already at initial map state)"),
            Self::NothingToRedo => write!(f, "nothing to redo (already at latest map state)"),
            Self::Geometry(err) => write!(f, "geometry error: {err}"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
            Self::InternalPanic(msg) => {
                write!(
                    f,
                    "command aborted after internal panic (map unchanged): {msg}"
                )
            }
        }
    }
}

impl std::error::Error for CommandError {}
