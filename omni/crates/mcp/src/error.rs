use std::fmt;
use std::io;

use omni_session::SessionError;

/// Error returned by the Omni MCP server, backend dispatcher, or local IPC bridge.
#[derive(Debug)]
pub enum McpBridgeError {
    Session(SessionError),
    Ipc(String),
    VersionMismatch {
        client_version: String,
        server_version: String,
        client_protocol: u32,
        server_protocol: u32,
    },
    Protocol(String),
    Io(io::Error),
}

impl From<SessionError> for McpBridgeError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

impl From<io::Error> for McpBridgeError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl fmt::Display for McpBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(err) => write!(f, "{err}"),
            Self::Ipc(msg) => write!(f, "IPC error: {msg}"),
            Self::VersionMismatch {
                client_version,
                server_version,
                client_protocol,
                server_protocol,
            } => write!(
                f,
                "version mismatch between MCP client (app v{client_version}, protocol {client_protocol}) \
                 and target window (app v{server_version}, protocol {server_protocol}): \
                 the target window is outdated or incompatible — restart the window to reconnect"
            ),
            Self::Protocol(msg) => write!(f, "MCP protocol error: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for McpBridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Session(err) => Some(err),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}
