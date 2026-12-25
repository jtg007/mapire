//! Valve Map Format (`.vmf`) lexer, parser, exporter, and importer.

pub mod export;
mod extra;
pub mod import;
pub mod lexer;
pub mod parser;
pub mod rebase;

use std::fmt;

use omni_map::GeometryError;

pub use export::{export_vmf, write_vmf};
pub use import::{import_vmf, read_vmf};
pub use lexer::ParseErrorDiag;
pub use rebase::{
    EntityFingerprint, RebaseMatch, map_geometry_bounds, normalize_map_bounds,
    propose_entity_rematches, rebase_map_origin,
};

/// Error returned while reading, parsing, validating, or exporting a VMF file.
#[derive(Debug)]
pub enum VmfError {
    Io(std::io::Error),
    Parse(ParseErrorDiag),
    InvalidFormat(String),
    Geometry(GeometryError),
}

impl fmt::Display for VmfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "VMF I/O error: {err}"),
            Self::Parse(diag) => write!(f, "{diag}"),
            Self::InvalidFormat(msg) => write!(f, "invalid VMF format: {msg}"),
            Self::Geometry(err) => write!(f, "VMF geometry error: {err}"),
        }
    }
}

impl std::error::Error for VmfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Parse(diag) => Some(diag),
            Self::InvalidFormat(_) => None,
            Self::Geometry(err) => Some(err),
        }
    }
}

impl From<std::io::Error> for VmfError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ParseErrorDiag> for VmfError {
    fn from(diag: ParseErrorDiag) -> Self {
        Self::Parse(diag)
    }
}

impl From<GeometryError> for VmfError {
    fn from(err: GeometryError) -> Self {
        Self::Geometry(err)
    }
}
