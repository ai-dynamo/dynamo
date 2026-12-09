// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin newline-delimited JSON-RPC 2.0 stdio MCP server exposing
//! [`OnlineFleetSession`] for closed-loop online multi-point adaptation.

use std::io::{BufRead, Write};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PoolConfig;
use crate::session::OnlineFleetSession;

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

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

/// Stdio MCP server wrapping a live [`OnlineFleetSession`].
pub struct FleetSimMcpServer {
    session: OnlineFleetSession,
    server_name: String,
    server_version: String,
}

impl FleetSimMcpServer {
    pub fn new(session: OnlineFleetSession) -> Self {
        Self {
            session,
            server_name: "fleet-sim-mcp".to_owned(),
            server_version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    pub fn session(&self) -> &OnlineFleetSession {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut OnlineFleetSession {
        &mut self.session
    }

    /// Processes a single newline-delimited JSON-RPC 2.0 frame.
    ///
    /// Returns `None` for notifications (no `id`), or `Some(line)` containing
    /// the serialized JSON-RPC 2.0 response.
    pub fn handle_message(&mut self, raw: &str) -> Option<String> {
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
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    }
                }),
            ),
            "ping" => JsonRpcResponse::ok(id, json!({})),
            "tools/list" => JsonRpcResponse::ok(id, json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tool_call(id, req.params),
            other => JsonRpcResponse::err(id, -32601, format!("method not found: {other}")),
        };

        serde_json::to_string(&resp).ok()
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over `reader` and
    /// `writer` until EOF.
    pub fn serve_io<R: BufRead, W: Write>(&mut self, mut reader: R, mut writer: W) -> Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).context("read MCP request")?;
            if n == 0 {
                break;
            }
            if let Some(reply) = self.handle_message(&line) {
                writer.write_all(reply.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    fn handle_tool_call(&mut self, id: Value, params: Value) -> JsonRpcResponse {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return JsonRpcResponse::err(id, -32602, "missing string `params.name`");
        };
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let outcome: Result<Value> = match name {
            "describe_state" => Ok(self.session.describe_state()),
            "advance_to" => (|| {
                let until_ms = args
                    .get("until_ms")
                    .and_then(Value::as_f64)
                    .context("missing numeric argument `until_ms`")?;
                self.session.advance_to(until_ms)
            })(),
            "query_telemetry" => Ok(self.session.query_telemetry()),
            "validate_asl" => (|| {
                let policy = args
                    .get("policy")
                    .context("missing object argument `policy`")?;
                let candidate_vps: Option<Vec<String>> = args
                    .get("virtual_pools")
                    .map(|v| serde_json::from_value(v.clone()))
                    .transpose()
                    .context("invalid `virtual_pools` string array")?;
                Ok(self
                    .session
                    .validate_asl(policy, candidate_vps.as_deref()))
            })(),
            "apply_routing_update" => (|| {
                let policy = args
                    .get("policy")
                    .cloned()
                    .context("missing object argument `policy`")?;
                let summary = args
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let reason = args
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                self.session.apply_routing_update(policy, summary, reason)
            })(),
            "apply_plan_change" => (|| {
                let pools_val = args
                    .get("pools")
                    .cloned()
                    .context("missing array argument `pools`")?;
                let pools: Vec<PoolConfig> =
                    serde_json::from_value(pools_val).context("parse `pools` array")?;
                let routing_policy = args.get("routing_policy").cloned();
                let plan_id = args
                    .get("plan_id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let summary = args
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let reason = args
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let reasoning = args
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let graceful = args.get("graceful").and_then(Value::as_bool);
                self.session.apply_plan_change(
                    pools,
                    routing_policy,
                    plan_id,
                    summary,
                    reason,
                    reasoning,
                    graceful,
                )
            })(),
            "scale_pool" => (|| {
                let pool_id = args
                    .get("pool_id")
                    .and_then(Value::as_str)
                    .context("missing string argument `pool_id`")?
                    .to_owned();
                let replicas = args
                    .get("replicas")
                    .and_then(Value::as_u64)
                    .context("missing integer argument `replicas`")?
                    as usize;
                let graceful = args.get("graceful").and_then(Value::as_bool);
                let reason = args
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                self.session.scale_pool(pool_id, replicas, graceful, reason)
            })(),
            "finish" => self.session.finish(),
            unknown => {
                return JsonRpcResponse::err(id, -32602, format!("unknown tool: {unknown}"));
            }
        };

        match outcome {
            Ok(payload) => {
                let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into());
                JsonRpcResponse::ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": text }],
                        "structuredContent": payload,
                        "isError": false,
                    }),
                )
            }
            Err(err) => {
                let msg = format!("{err:#}");
                JsonRpcResponse::ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true,
                    }),
                )
            }
        }
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "describe_state",
            "description": "Inspect current virtual time, horizon, GPU budget & usage by SKU, active pools, SLA tiers, active routing policy, and cumulative causal metrics.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "advance_to",
            "description": "Advance the live fleet simulator strictly up to `until_ms` (strict causality: no arrivals/samples past `until_ms` are observed) and return step window + cumulative per-tier/per-pool telemetry.",
            "inputSchema": {
                "type": "object",
                "required": ["until_ms"],
                "properties": {
                    "until_ms": {
                        "type": "number",
                        "description": "Target virtual timestamp in milliseconds (must be >= current now_ms)."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "query_telemetry",
            "description": "Read-only causal inspection of the last window metrics, cumulative metrics, latest pool occupancy/KV samples, executed events, and agent action history up to now_ms.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "validate_asl",
            "description": "Dry-run compile and statically verify an ASL SelectorPolicy (or legacy RoutingPolicy) without mutating the live simulation. Reports compiler errors, static SelectorInputs (reads_affinity, referenced_virtual_pools), and nominal audit coverage.",
            "inputSchema": {
                "type": "object",
                "required": ["policy"],
                "properties": {
                    "policy": {
                        "type": "object",
                        "description": "Candidate ASL SelectorPolicy (`{\"expr\": ..., \"selection\": ...}`) or legacy RoutingPolicy JSON."
                    },
                    "virtual_pools": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of planned virtual_pool_id names to validate against instead of the currently active pools."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "apply_routing_update",
            "description": "Hot-swap the Global Router routing policy (ASL SelectorPolicy or legacy RoutingPolicy) immediately at now_ms with zero pool disruption.",
            "inputSchema": {
                "type": "object",
                "required": ["policy"],
                "properties": {
                    "policy": {
                        "type": "object",
                        "description": "Verified ASL SelectorPolicy or legacy RoutingPolicy JSON."
                    },
                    "summary": { "type": "string" },
                    "reason": { "type": "string" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "apply_plan_change",
            "description": "Apply a fleet plan_change at now_ms (repartitioning pools / engine configs and optionally swapping routing_policy) with graceful drain of retired pools and optional per-SKU GPU budget enforcement.",
            "inputSchema": {
                "type": "object",
                "required": ["pools"],
                "properties": {
                    "pools": {
                        "type": "array",
                        "items": { "type": "object" },
                        "description": "Target list of PoolConfig objects."
                    },
                    "routing_policy": {
                        "type": "object",
                        "description": "Optional new ASL SelectorPolicy or legacy RoutingPolicy JSON validated against the new pools."
                    },
                    "plan_id": { "type": "string" },
                    "summary": { "type": "string" },
                    "reason": { "type": "string" },
                    "reasoning": { "type": "string" },
                    "graceful": {
                        "type": "boolean",
                        "description": "Drain retired pools gracefully (default true)."
                    }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "scale_pool",
            "description": "Scale an active pool's replica count at now_ms (subject to per-SKU GPU budget if configured).",
            "inputSchema": {
                "type": "object",
                "required": ["pool_id", "replicas"],
                "properties": {
                    "pool_id": { "type": "string" },
                    "replicas": { "type": "integer", "minimum": 1 },
                    "graceful": { "type": "boolean" },
                    "reason": { "type": "string" }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "finish",
            "description": "Advance through any remaining arrivals, drain in-flight requests, finalize Parquet/summary/agent_actions.jsonl artifacts, and return the complete run scorecard.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }
    ])
}
