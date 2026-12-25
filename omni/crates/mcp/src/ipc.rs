use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[cfg(windows)]
use interprocess::local_socket::GenericNamespaced;
use interprocess::local_socket::prelude::*;
use interprocess::local_socket::{
    GenericFilePath, ListenerNonblockingMode, ListenerOptions, Name, Stream,
};
use serde_json::Value;

use crate::backend::McpBackend;
use crate::error::McpBridgeError;
use crate::ipc_security::{
    configure_listener_security, default_runtime_dir, enforce_socket_permissions,
};
use crate::protocol::{
    IPC_PROTOCOL_VERSION, IpcHandshake, IpcHandshakeAck, IpcResponse, ToolRequest, verify_handshake,
};

/// Generates a user-private local IPC endpoint name for a window instance.
pub fn default_window_endpoint(window_id: &str) -> Result<String, McpBridgeError> {
    let sanitized: String = window_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let pid = std::process::id();

    #[cfg(unix)]
    {
        let dir = default_runtime_dir()?;
        Ok(dir
            .join(format!("win-{pid}-{sanitized}.sock"))
            .to_string_lossy()
            .into_owned())
    }

    #[cfg(windows)]
    {
        let _ = default_runtime_dir()?;
        Ok(format!("omni-win-{pid}-{sanitized}"))
    }
}

fn endpoint_to_name(endpoint: &str) -> Result<Name<'_>, McpBridgeError> {
    #[cfg(unix)]
    {
        endpoint
            .to_fs_name::<GenericFilePath>()
            .map_err(|e| McpBridgeError::Ipc(format!("invalid Unix socket path `{endpoint}`: {e}")))
    }

    #[cfg(windows)]
    {
        if endpoint.starts_with(r"\\") {
            endpoint
                .to_fs_name::<GenericFilePath>()
                .map_err(|e| McpBridgeError::Ipc(format!("invalid pipe path `{endpoint}`: {e}")))
        } else {
            endpoint
                .to_ns_name::<GenericNamespaced>()
                .map_err(|e| McpBridgeError::Ipc(format!("invalid pipe name `{endpoint}`: {e}")))
        }
    }
}

/// Local IPC server hosted by a live `omni` window (one endpoint per window, user-private ACLs).
pub struct IpcServer {
    endpoint: String,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl IpcServer {
    pub fn bind(
        endpoint: impl Into<String>,
        backend: Arc<dyn McpBackend>,
    ) -> Result<Self, McpBridgeError> {
        Self::bind_with_version(endpoint, env!("CARGO_PKG_VERSION"), backend)
    }

    pub fn bind_with_version(
        endpoint: impl Into<String>,
        app_version: impl Into<String>,
        backend: Arc<dyn McpBackend>,
    ) -> Result<Self, McpBridgeError> {
        let endpoint = endpoint.into();
        let app_version = app_version.into();

        #[cfg(unix)]
        {
            let path = std::path::Path::new(&endpoint);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if path.exists() {
                let _ = std::fs::remove_file(path);
            }
        }

        let name = endpoint_to_name(&endpoint)?;
        let options = ListenerOptions::new()
            .name(name)
            .nonblocking(ListenerNonblockingMode::Accept);
        let options = configure_listener_security(options)?;
        let listener = options.create_sync().map_err(|e| {
            McpBridgeError::Ipc(format!("bind local IPC endpoint `{endpoint}`: {e}"))
        })?;
        enforce_socket_permissions(&endpoint)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name("omni-mcp-ipc".to_owned())
            .spawn(move || accept_loop(listener, worker_shutdown, &app_version, backend))
            .map_err(|e| McpBridgeError::Ipc(format!("spawn IPC listener thread: {e}")))?;

        Ok(Self {
            endpoint,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        {
            let _ = std::fs::remove_file(&self.endpoint);
        }
    }
}

fn accept_loop(
    listener: interprocess::local_socket::Listener,
    shutdown: Arc<AtomicBool>,
    server_version: &str,
    backend: Arc<dyn McpBackend>,
) {
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok(stream) => {
                let ver = server_version.to_owned();
                let backend_conn = Arc::clone(&backend);
                let _ = thread::Builder::new()
                    .name("omni-mcp-conn".to_owned())
                    .spawn(move || handle_connection(stream, &ver, &*backend_conn));
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
        }
    }
}

fn handle_connection(stream: Stream, server_version: &str, backend: &dyn McpBackend) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();

    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }

    let handshake: IpcHandshake = match serde_json::from_str(line.trim()) {
        Ok(hs) => hs,
        Err(err) => {
            let ack = IpcHandshakeAck {
                ok: false,
                protocol: IPC_PROTOCOL_VERSION,
                app_version: server_version.to_owned(),
                error: Some(format!("invalid handshake frame: {err}")),
            };
            let _ = write_json_line(reader.get_mut(), &ack);
            return;
        }
    };

    if let Err(err) = verify_handshake(IPC_PROTOCOL_VERSION, server_version, &handshake) {
        let ack = IpcHandshakeAck {
            ok: false,
            protocol: IPC_PROTOCOL_VERSION,
            app_version: server_version.to_owned(),
            error: Some(err.to_string()),
        };
        let _ = write_json_line(reader.get_mut(), &ack);
        return;
    }

    let ok_ack = IpcHandshakeAck {
        ok: true,
        protocol: IPC_PROTOCOL_VERSION,
        app_version: server_version.to_owned(),
        error: None,
    };
    if write_json_line(reader.get_mut(), &ok_ack).is_err() {
        return;
    }

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<ToolRequest>(trimmed) {
            Ok(req) => match backend.execute(req) {
                Ok(data) => IpcResponse {
                    ok: true,
                    data: Some(data),
                    error: None,
                },
                Err(err) => IpcResponse {
                    ok: false,
                    data: None,
                    error: Some(err.to_string()),
                },
            },
            Err(err) => IpcResponse {
                ok: false,
                data: None,
                error: Some(format!("invalid IPC request: {err}")),
            },
        };
        if write_json_line(reader.get_mut(), &response).is_err() {
            break;
        }
    }
}

/// Connects to a local IPC window server, verifies version handshake, and runs one tool call.
pub fn ipc_call(
    endpoint: &str,
    client_version: &str,
    request: &ToolRequest,
) -> Result<Value, McpBridgeError> {
    let mut attempt = 0u8;
    let stream = loop {
        let name = endpoint_to_name(endpoint)?;
        match Stream::connect(name) {
            Ok(s) => break s,
            Err(e)
                if attempt < 8
                    && matches!(e.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused) =>
            {
                attempt += 1;
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                return Err(McpBridgeError::Ipc(format!(
                    "connect to local IPC endpoint `{endpoint}`: {e}"
                )));
            }
        }
    };
    let mut reader = BufReader::new(stream);

    let handshake = IpcHandshake {
        protocol: IPC_PROTOCOL_VERSION,
        app_version: client_version.to_owned(),
    };
    write_json_line(reader.get_mut(), &handshake)?;

    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Err(McpBridgeError::Ipc(
            "IPC server closed connection before handshake acknowledgement".to_owned(),
        ));
    }

    let ack: IpcHandshakeAck = serde_json::from_str(line.trim())
        .map_err(|e| McpBridgeError::Ipc(format!("parse handshake ack: {e}")))?;
    if !ack.ok {
        if ack.protocol != IPC_PROTOCOL_VERSION || ack.app_version != client_version {
            return Err(McpBridgeError::VersionMismatch {
                client_version: client_version.to_owned(),
                server_version: ack.app_version,
                client_protocol: IPC_PROTOCOL_VERSION,
                server_protocol: ack.protocol,
            });
        }
        return Err(McpBridgeError::Ipc(
            ack.error
                .unwrap_or_else(|| "IPC handshake rejected".to_owned()),
        ));
    }

    write_json_line(reader.get_mut(), request)?;

    line.clear();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Err(McpBridgeError::Ipc(
            "IPC server closed connection before sending tool response".to_owned(),
        ));
    }
    let response: IpcResponse = serde_json::from_str(line.trim())
        .map_err(|e| McpBridgeError::Ipc(format!("parse IPC response: {e}")))?;

    if response.ok {
        Ok(response.data.unwrap_or(Value::Null))
    } else {
        Err(McpBridgeError::Protocol(
            response
                .error
                .unwrap_or_else(|| "remote tool call failed".to_owned()),
        ))
    }
}

fn write_json_line<W: Write, T: serde::Serialize>(
    writer: &mut W,
    value: &T,
) -> std::io::Result<()> {
    let encoded =
        serde_json::to_vec(value).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
    writer.write_all(&encoded)?;
    writer.write_all(b"\n")?;
    writer.flush()
}
