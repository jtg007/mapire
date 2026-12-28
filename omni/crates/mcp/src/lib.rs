//! Lean 8-tool MCP server and user-private local IPC bridge for Omni.
//!
//! Per `omni/BAUPLAN.md` section 3, `omni-mcp` depends ONLY on `omni-session` in the workspace.

mod agent_steps;
mod backend;
mod backend_file;
mod backend_format;
mod backend_format_81;
mod error;
mod ghost_preview;
mod ipc;
mod ipc_security;
mod new_findings;
mod plan_notes;
mod protocol;
mod server;
mod slim;
mod tools;

pub use agent_steps::{AgentStep, Spot};
pub use backend::{AgentActivity, GestureGate, LocalSessionBackend, McpBackend};
pub use backend_file::{IpcClientBackend, request_gui_handover};
pub use error::McpBridgeError;
pub use ghost_preview::{AgentGhostPreview, GhostPreviewSummary};
pub use ipc::{IpcServer, default_window_endpoint, ipc_call};
pub use protocol::{
    FileOp, IPC_PROTOCOL_VERSION, IpcHandshake, IpcHandshakeAck, IpcResponse, SERVER_INSTRUCTIONS,
    ToolRequest, verify_handshake,
};
pub use server::{OmniMcpServer, run_stdio_blocking, serve_stdio, serve_transport};
pub use tools::{parse_tool_call, tool_definitions};
