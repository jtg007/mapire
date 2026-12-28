use std::sync::Arc;

use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ServerCapabilities, ServerConfig,
    Tool,
};
use rmcp::service::{RequestContext, RoleServer, serve_server};
use rmcp::transport::IntoTransport;

use crate::backend::McpBackend;
use crate::error::McpBridgeError;
use crate::protocol::SERVER_INSTRUCTIONS;
use crate::slim::slim_answer;
use crate::tools::{parse_tool_call, tool_definitions};

/// `rmcp` 3.15 MCP server exposing Omni's 8 lean tools.
#[derive(Clone)]
pub struct OmniMcpServer {
    backend: Arc<dyn McpBackend>,
}

impl OmniMcpServer {
    pub fn new(backend: Arc<dyn McpBackend>) -> Self {
        Self { backend }
    }
}

impl ServerHandler for OmniMcpServer {
    fn get_info(&self) -> ServerConfig {
        let mut config = ServerConfig::new(ServerCapabilities::builder().enable_tools().build());
        config.server_info = Implementation::new("omni-mcp", env!("CARGO_PKG_VERSION"));
        config.protocol_version = ProtocolVersion::LATEST;
        config.instructions = Some(SERVER_INSTRUCTIONS.to_owned());
        config
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(tool_definitions()))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        tool_definitions()
            .into_iter()
            .find(|tool| tool.name.as_ref() == name)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let tool_req = match parse_tool_call(request.name.as_ref(), request.arguments) {
            Ok(req) => req,
            Err(msg) => {
                return Ok(CallToolResult::error(vec![ContentBlock::text(msg)]).into());
            }
        };

        let backend = Arc::clone(&self.backend);
        let outcome = tokio::task::spawn_blocking(move || backend.execute(tool_req))
            .await
            .map_err(|e| McpError::internal_error(format!("tool worker failed: {e}"), None))?;

        match outcome {
            Ok(mut value) => {
                let inline_png = value
                    .as_object_mut()
                    .and_then(|obj| obj.remove("png_base64"))
                    .and_then(|v| v.as_str().map(str::to_owned));
                slim_answer(&mut value);
                let text = serde_json::to_string(&value).map_err(|e| {
                    McpError::internal_error(format!("serialize tool response: {e}"), None)
                })?;
                let mut blocks = vec![ContentBlock::text(text)];
                if let Some(b64) = inline_png {
                    blocks.push(ContentBlock::image(b64, "image/png"));
                }
                Ok(CallToolResult::success(blocks).into())
            }
            Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(err.to_string())]).into()),
        }
    }
}

/// Serves the Omni MCP server over an arbitrary `rmcp` transport (used by stdio & duplex tests).
pub async fn serve_transport<T, E, A>(
    backend: Arc<dyn McpBackend>,
    transport: T,
) -> Result<(), McpBridgeError>
where
    T: IntoTransport<RoleServer, E, A>,
    E: std::error::Error + Send + Sync + 'static,
{
    let server = OmniMcpServer::new(backend);
    let running = serve_server(server, transport)
        .await
        .map_err(|e| McpBridgeError::Protocol(format!("start MCP server: {e}")))?;
    running
        .waiting()
        .await
        .map_err(|e| McpBridgeError::Protocol(format!("MCP server task failed: {e}")))?;
    Ok(())
}

/// Serves the Omni MCP server over process stdin/stdout.
pub async fn serve_stdio(backend: Arc<dyn McpBackend>) -> Result<(), McpBridgeError> {
    serve_transport(backend, rmcp::transport::io::stdio()).await
}

/// Blocking entrypoint creating a Tokio runtime and serving MCP over stdin/stdout.
///
/// Allows `omni-app` to host `omni mcp` without adding a direct `tokio` dependency.
pub fn run_stdio_blocking(backend: Arc<dyn McpBackend>) -> Result<(), McpBridgeError> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| McpBridgeError::Protocol(format!("build tokio runtime: {e}")))?;
    rt.block_on(serve_stdio(backend))
}
