// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin JSON-RPC 2.0 stdio MCP server exposing [`gp_tools::ToolRegistry`].
//!
//! Zero tool logic is duplicated here; every `tools/list` and `tools/call`
//! request delegates directly to `gp-tools`.

use gp_tools::{ToolError, ToolRegistry};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Error)]
pub enum McpError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcErrorObj {
    code: i64,
    message: String,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcErrorObj>,
}

impl JsonRpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcErrorObj {
                code,
                message: message.into(),
            }),
        }
    }
}

/// Thin MCP server wrapping a [`ToolRegistry`].
pub struct McpServer {
    registry: ToolRegistry,
    server_name: String,
    server_version: String,
}

impl McpServer {
    pub fn new(registry: ToolRegistry) -> Self {
        Self {
            registry,
            server_name: "gp-mcp".to_owned(),
            server_version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    /// Processes a single newline-delimited JSON-RPC 2.0 frame.
    ///
    /// Returns `None` for notifications (messages without an `id`), or `Some`
    /// containing the JSON-encoded response line.
    pub async fn handle_message(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let resp = JsonRpcResponse::err(Value::Null, -32700, format!("parse error: {err}"));
                return serde_json::to_string(&resp).ok();
            }
        };

        // JSON-RPC notifications carry no `id` and expect no reply.
        let id = req.id?;

        if req.jsonrpc != "2.0" {
            let resp = JsonRpcResponse::err(id, -32600, "invalid jsonrpc version; expected 2.0");
            return serde_json::to_string(&resp).ok();
        }

        let resp = match req.method.as_str() {
            "initialize" => JsonRpcResponse::ok(
                id,
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version
                    }
                }),
            ),
            "ping" => JsonRpcResponse::ok(id, json!({})),
            "tools/list" => {
                let tools: Vec<Value> = self
                    .registry
                    .descriptors()
                    .into_iter()
                    .map(|d| {
                        json!({
                            "name": d.name,
                            "description": d.description,
                            "inputSchema": d.input_schema
                        })
                    })
                    .collect();
                JsonRpcResponse::ok(id, json!({ "tools": tools }))
            }
            "tools/call" => self.handle_tool_call(id, req.params).await,
            other => JsonRpcResponse::err(id, -32601, format!("method not found: {other}")),
        };

        serde_json::to_string(&resp).ok()
    }

    async fn handle_tool_call(&self, id: Value, params: Value) -> JsonRpcResponse {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return JsonRpcResponse::err(id, -32602, "tools/call requires string `params.name`");
        };
        let arguments = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        match self.registry.call(name, arguments).await {
            Ok(output) => {
                let text = serde_json::to_string(&output).unwrap_or_else(|_| "{}".to_owned());
                JsonRpcResponse::ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": text }],
                        "structuredContent": output,
                        "isError": false
                    }),
                )
            }
            Err(ToolError::UnknownTool(missing)) => {
                JsonRpcResponse::err(id, -32602, format!("unknown tool: {missing}"))
            }
            Err(err) => JsonRpcResponse::ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": err.to_string() }],
                    "isError": true
                }),
            ),
        }
    }

    /// Runs the newline-delimited JSON-RPC loop over arbitrary async streams
    /// (used both by `serve_stdio` and in-memory `tokio::io::duplex` tests).
    pub async fn serve_io<R, W>(&self, reader: R, mut writer: W) -> Result<(), McpError>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut lines = reader.lines();
        while let Some(line) = lines.next_line().await? {
            if let Some(response) = self.handle_message(&line).await {
                writer.write_all(response.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        Ok(())
    }

    /// Runs the MCP server over process stdin/stdout.
    pub async fn serve_stdio(&self) -> Result<(), McpError> {
        let stdin = BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        self.serve_io(stdin, stdout).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gp_schema::{FleetInventory, GpuSku, SkuCapacity, SlaSpec, TierSlaTarget};
    use gp_sim::SimulationConfig;
    use gp_tools::{PlannerSessionContext, TrajectoryLogger, default_planner_registry};
    use gp_traffic::{
        LiveTrafficSource, LiveWindowConfig, SqlQueryGuard, SyntheticTraceGenerator,
        SyntheticWorkloadConfig,
    };
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    use super::*;

    async fn build_test_server() -> McpServer {
        let inventory = FleetInventory {
            skus: vec![SkuCapacity {
                sku: GpuSku::new("GB300").unwrap(),
                count: 8,
                region: None,
                gpus_per_node: Some(4),
            }],
        };
        let sla = SlaSpec {
            tiers: vec![
                TierSlaTarget {
                    tier: "realtime".to_owned(),
                    max_ttft_ms: 400.0,
                    max_tpot_ms: 30.0,
                    target_goodrate: 0.90,
                    priority_weight: 3.0,
                },
                TierSlaTarget {
                    tier: "interactive".to_owned(),
                    max_ttft_ms: 900.0,
                    max_tpot_ms: 45.0,
                    target_goodrate: 0.90,
                    priority_weight: 2.0,
                },
                TierSlaTarget {
                    tier: "batch".to_owned(),
                    max_ttft_ms: 6_000.0,
                    max_tpot_ms: 120.0,
                    target_goodrate: 0.85,
                    priority_weight: 1.0,
                },
            ],
            default_tier: "interactive".to_owned(),
        };

        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 42,
            num_requests: 60,
            duration_secs: 20,
            ..Default::default()
        })
        .unwrap();
        let live = Arc::new(
            LiveTrafficSource::new(
                "mcp-test",
                LiveWindowConfig {
                    max_records: 200,
                    window_duration_ms: None,
                },
            )
            .unwrap(),
        );
        live.ingest_batch(records);

        let ctx = Arc::new(
            PlannerSessionContext::new(
                inventory,
                sla,
                live,
                None,
                SqlQueryGuard::default(),
                SimulationConfig::default(),
            )
            .await
            .unwrap(),
        );
        let logger = Arc::new(TrajectoryLogger::in_memory("mcp-run-1", "mcp_duplex_test"));
        McpServer::new(default_planner_registry(ctx, Some(logger)))
    }

    #[tokio::test]
    async fn mcp_protocol_round_trip_over_tokio_duplex() {
        let server = build_test_server().await;

        let (mut client_write, server_read) = tokio::io::duplex(64 * 1024);
        let (server_write, client_read) = tokio::io::duplex(64 * 1024);

        let srv_handle = tokio::spawn(async move {
            server
                .serve_io(BufReader::new(server_read), server_write)
                .await
                .unwrap();
        });

        let mut reader = BufReader::new(client_read);

        async fn rpc(
            w: &mut tokio::io::DuplexStream,
            r: &mut BufReader<tokio::io::DuplexStream>,
            payload: &Value,
        ) -> Value {
            let line = format!("{}\n", serde_json::to_string(payload).unwrap());
            w.write_all(line.as_bytes()).await.unwrap();
            w.flush().await.unwrap();
            let mut resp = String::new();
            r.read_line(&mut resp).await.unwrap();
            serde_json::from_str(&resp).unwrap()
        }

        // 1. initialize
        let init = rpc(
            &mut client_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        )
        .await;
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["result"]["serverInfo"]["name"], "gp-mcp");

        // 2. notifications/initialized (no response expected)
        client_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .await
            .unwrap();
        client_write.flush().await.unwrap();

        // 3. ping
        let ping = rpc(
            &mut client_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        )
        .await;
        assert_eq!(ping["id"], 2);
        assert!(ping["result"].is_object());

        // 4. tools/list -> all 9 deterministic tools
        let list = rpc(
            &mut client_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        )
        .await;
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 9);
        assert!(tools.iter().any(|t| t["name"] == "query_traffic_sql"));

        // 5. tools/call -> query_traffic_sql (success)
        let call_ok = rpc(
            &mut client_write,
            &mut reader,
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "query_traffic_sql",
                    "arguments": { "sql": "SELECT COUNT(*) AS n FROM traffic" }
                }
            }),
        )
        .await;
        assert_eq!(call_ok["result"]["isError"], false);
        assert_eq!(call_ok["result"]["structuredContent"]["rows"][0][0], 60);

        // 6. tools/call -> SQL guard rejection returns isError: true
        let call_blocked = rpc(
            &mut client_write,
            &mut reader,
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "query_traffic_sql",
                    "arguments": { "sql": "DROP TABLE traffic" }
                }
            }),
        )
        .await;
        assert_eq!(call_blocked["result"]["isError"], true);

        // 7. Unknown tool -> JSON-RPC -32602
        let unknown_tool = rpc(
            &mut client_write,
            &mut reader,
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "nonexistent_tool", "arguments": {} }
            }),
        )
        .await;
        assert_eq!(unknown_tool["error"]["code"], -32602);

        // 8. Unknown method -> JSON-RPC -32601
        let unknown_method = rpc(
            &mut client_write,
            &mut reader,
            &json!({"jsonrpc": "2.0", "id": 7, "method": "resources/list"}),
        )
        .await;
        assert_eq!(unknown_method["error"]["code"], -32601);

        // 9. Malformed JSON -> JSON-RPC -32700
        client_write.write_all(b"{not valid json\n").await.unwrap();
        client_write.flush().await.unwrap();
        let mut bad_resp = String::new();
        reader.read_line(&mut bad_resp).await.unwrap();
        let bad_val: Value = serde_json::from_str(&bad_resp).unwrap();
        assert_eq!(bad_val["error"]["code"], -32700);

        drop(client_write);
        srv_handle.await.unwrap();
    }
}
