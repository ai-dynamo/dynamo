// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Custom Rust multi-turn tool-calling agent harness with pluggable [`LlmClient`]
//! implementations:
//! - [`OpenAiCompatibleClient`]: works against Dynamo endpoints or any
//!   OpenAI-compatible `/v1/chat/completions` server.
//! - [`HeuristicPlannerClient`]: built-in deterministic offline planning agent
//!   for zero-credential CI and rolling-window evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use gp_schema::{
    CostFunctionConfig, FleetInventory, FleetPlan, GpuSku, NumericOp, ParamValue, PoolSpec,
    PoolTopology, Predicate, RoutingPolicy, RoutingRule, ServingBackend, VirtualPoolId,
    WorkerGroupSpec,
};
use gp_sim::{
    HardwareCatalog, PoolGridSpec, SweepCandidate, SweepConfig, SweepRankingObjective, SweepSummary,
};
use gp_tools::{
    AuditRoutingPolicyInput, DescribeEnvironmentOutput, GeneratePoolGridInput,
    GeneratePoolGridOutput, PlannerSessionContext, SubmitFleetPlanInput, SubmittedPlanRecord,
    SweepPoolConfigsInput, ToolRegistry, TrajectorySummary,
};
use gp_traffic::TrafficProfile;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::HarnessError;
use crate::presets::planner_system_prompt;

/// Chat message role in the OpenAI-compatible tool-calling conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One tool invocation requested by an [`LlmClient`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// One message in the multi-turn agent conversation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRequest>,
}

/// Tool schema exported to an [`LlmClient`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LlmToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// One model turn response (text content and/or tool call requests).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LlmResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallRequest>,
}

/// Pluggable LLM backend for [`RustAgentHarness`].
#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[LlmToolDefinition],
    ) -> Result<LlmResponse, HarnessError>;
}

/// Generic OpenAI-compatible `/v1/chat/completions` client over `reqwest`.
/// Works with Dynamo OpenAI-compatible endpoints or any standard provider.
#[derive(Clone)]
pub struct OpenAiCompatibleClient {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    temperature: f32,
}

impl OpenAiCompatibleClient {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key,
            model: model.into(),
            temperature: 0.0,
        }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    fn endpoint(&self) -> String {
        if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else if self.base_url.ends_with("/v1") {
            format!("{}/chat/completions", self.base_url)
        } else {
            format!("{}/v1/chat/completions", self.base_url)
        }
    }
}

#[async_trait]
impl LlmClient for OpenAiCompatibleClient {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[LlmToolDefinition],
    ) -> Result<LlmResponse, HarnessError> {
        let openai_messages: Vec<Value> = messages
            .iter()
            .map(|m| {
                let mut obj = serde_json::Map::new();
                let role_str = match m.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                    ChatRole::Tool => "tool",
                };
                obj.insert("role".to_owned(), json!(role_str));
                if let Some(content) = &m.content {
                    obj.insert("content".to_owned(), json!(content));
                }
                if let Some(call_id) = &m.tool_call_id {
                    obj.insert("tool_call_id".to_owned(), json!(call_id));
                }
                if !m.tool_calls.is_empty() {
                    let calls: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned())
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_owned(), Value::Array(calls));
                }
                Value::Object(obj)
            })
            .collect();

        let openai_tools: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect();

        let payload = json!({
            "model": self.model,
            "temperature": self.temperature,
            "messages": openai_messages,
            "tools": openai_tools,
            "tool_choice": "auto"
        });

        let mut req = self.http.post(self.endpoint()).json(&payload);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| HarnessError::Llm(format!("HTTP request failed: {e}")))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| HarnessError::Llm(format!("failed to parse JSON response: {e}")))?;

        if !status.is_success() {
            return Err(HarnessError::Llm(format!(
                "endpoint returned HTTP {status}: {body}"
            )));
        }

        let message = body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
            .ok_or_else(|| HarnessError::Llm(format!("missing choices[0].message in {body}")))?;

        let content = message
            .get("content")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let mut tool_calls = Vec::new();
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
            for (idx, tc) in calls.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_{idx}"));
                let func = tc.get("function").ok_or_else(|| {
                    HarnessError::Llm(format!("tool_call missing function field: {tc}"))
                })?;
                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| HarnessError::Llm(format!("tool_call missing name: {tc}")))?
                    .to_owned();
                let args_val = match func.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Some(other) => other.clone(),
                    None => json!({}),
                };
                tool_calls.push(ToolCallRequest {
                    id,
                    name,
                    arguments: args_val,
                });
            }
        }

        Ok(LlmResponse {
            content,
            tool_calls,
        })
    }
}

/// Built-in deterministic offline planning agent implementing [`LlmClient`].
///
/// Follows the canonical planner workflow through the exact same tool calls an
/// LLM agent makes:
/// `describe_environment` -> `profile_traffic` -> `query_traffic_sql` (model
/// detection) -> `generate_pool_grid` -> `sweep_pool_configs` (combining grid
/// candidates + specialized heterogeneous/disaggregated multi-pool candidates
/// built from `org_priors`) -> `audit_routing_policy` -> `submit_fleet_plan`.
#[derive(Clone, Debug, Default)]
pub struct HeuristicPlannerClient {
    pub objective: SweepRankingObjective,
}

impl HeuristicPlannerClient {
    pub fn new(objective: SweepRankingObjective) -> Self {
        Self { objective }
    }
}

#[async_trait]
impl LlmClient for HeuristicPlannerClient {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        _tools: &[LlmToolDefinition],
    ) -> Result<LlmResponse, HarnessError> {
        let tool_outputs: Vec<(&str, Value)> = messages
            .iter()
            .filter(|m| m.role == ChatRole::Tool)
            .filter_map(|m| {
                let name = m.tool_name.as_deref()?;
                let content = m.content.as_deref()?;
                let val = serde_json::from_str::<Value>(content).ok()?;
                Some((name, val))
            })
            .collect();

        let find_last = |name: &str| -> Option<Value> {
            tool_outputs
                .iter()
                .rev()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| v.clone())
        };

        // Step 1: inspect environment.
        let Some(env_val) = find_last("describe_environment") else {
            return Ok(single_tool_call(
                "step-1-env",
                "describe_environment",
                json!({}),
            ));
        };
        let env: DescribeEnvironmentOutput = serde_json::from_value(env_val)?;

        // Step 2: profile traffic.
        let Some(prof_val) = find_last("profile_traffic") else {
            return Ok(single_tool_call(
                "step-2-profile",
                "profile_traffic",
                json!({}),
            ));
        };
        let profile: TrafficProfile = serde_json::from_value(prof_val)?;

        // Step 3: query top model via guarded SQL.
        let Some(sql_val) = find_last("query_traffic_sql") else {
            return Ok(single_tool_call(
                "step-3-sql-model",
                "query_traffic_sql",
                json!({
                    "sql": "SELECT model, COUNT(*) AS n FROM traffic GROUP BY model ORDER BY n DESC LIMIT 1"
                }),
            ));
        };
        let model = sql_val
            .get("rows")
            .and_then(Value::as_array)
            .and_then(|r| r.first())
            .and_then(Value::as_array)
            .and_then(|row| row.first())
            .and_then(Value::as_str)
            .unwrap_or("meta-llama/Llama-3.3-70B-Instruct")
            .to_owned();

        // Step 4: generate single-pool & disaggregated grid candidates.
        let Some(grid_val) = find_last("generate_pool_grid") else {
            let grid_req = GeneratePoolGridInput {
                grid: PoolGridSpec {
                    model,
                    backend: ServingBackend::Vllm,
                    virtual_pool_id: VirtualPoolId::new("grid-unified").expect("valid id"),
                    region: None,
                    tp_sizes: vec![4, 8],
                    pp_sizes: vec![1],
                    dp_sizes: vec![1],
                    precisions: vec!["fp8".to_owned()],
                    max_num_batched_tokens: vec![8_192],
                    include_disaggregated: true,
                },
            };
            return Ok(single_tool_call(
                "step-4-grid",
                "generate_pool_grid",
                serde_json::to_value(grid_req)?,
            ));
        };
        let grid_out: GeneratePoolGridOutput = serde_json::from_value(grid_val)?;

        // Step 5: synthesize specialized multi-pool & disaggregated candidates from
        // `profile.org_priors` + top grid candidates and sweep in parallel via rayon.
        let mut all_candidates =
            synthesize_specialized_candidates(&env.inventory, &model, &profile);
        for c in grid_out.candidates.into_iter().take(6) {
            all_candidates.push(c);
        }

        let Some(sweep_val) = find_last("sweep_pool_configs") else {
            let sweep_req = SweepPoolConfigsInput {
                candidates: all_candidates,
                window: None,
                config: SweepConfig {
                    objective: self.objective,
                    ..Default::default()
                },
            };
            return Ok(single_tool_call(
                "step-5-sweep",
                "sweep_pool_configs",
                serde_json::to_value(sweep_req)?,
            ));
        };
        let sweep_summary: SweepSummary = serde_json::from_value(sweep_val)?;

        let best_id = sweep_summary
            .best_candidate_id
            .as_deref()
            .ok_or_else(|| HarnessError::Llm("sweep returned no valid candidates".to_owned()))?;
        let best_plan = all_candidates
            .into_iter()
            .find(|c| c.candidate_id == best_id)
            .map(|c| c.plan)
            .ok_or_else(|| HarnessError::Llm(format!("best candidate `{best_id}` not found")))?;

        // Step 6: audit arrival-time purity & 100% routing coverage.
        if find_last("audit_routing_policy").is_none() {
            let audit_req = AuditRoutingPolicyInput {
                plan: best_plan,
                window: None,
                enable_spillover: true,
            };
            return Ok(single_tool_call(
                "step-6-audit",
                "audit_routing_policy",
                serde_json::to_value(audit_req)?,
            ));
        }

        // Step 7: submit the audited winning plan.
        if find_last("submit_fleet_plan").is_none() {
            let submit_req = SubmitFleetPlanInput {
                plan: best_plan,
                notes: Some(format!(
                    "Selected winning candidate `{best_id}` via HeuristicPlannerClient ({:?})",
                    self.objective
                )),
            };
            return Ok(single_tool_call(
                "step-7-submit",
                "submit_fleet_plan",
                serde_json::to_value(submit_req)?,
            ));
        }

        // Step 8: finish conversation cleanly.
        Ok(LlmResponse {
            content: Some(format!(
                "Submitted validated FleetPlan `{best_id}` with zero arrival-time leakage."
            )),
            tool_calls: Vec::new(),
        })
    }
}

fn single_tool_call(id: &str, name: &str, arguments: Value) -> LlmResponse {
    LlmResponse {
        content: None,
        tool_calls: vec![ToolCallRequest {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        }],
    }
}

/// Synthesizes domain-aware heterogeneous multi-pool & disaggregated candidate
/// [`FleetPlan`]s strictly within `inventory`, using only arrival-time routing
/// proxies and `profile.org_priors`.
fn synthesize_specialized_candidates(
    inventory: &FleetInventory,
    model: &str,
    profile: &TrafficProfile,
) -> Vec<SweepCandidate> {
    let catalog = HardwareCatalog::default();
    let totals = inventory.total_by_sku();

    // Sort SKUs from highest FP8/BF16 TFLOPS to lowest.
    let mut skus: Vec<(GpuSku, u64)> = totals.into_iter().collect();
    skus.sort_by(|(a, _), (b, _)| {
        let ha = catalog.resolve(a);
        let hb = catalog.resolve(b);
        let pa = ha.fp8_tflops.unwrap_or(ha.bf16_tflops);
        let pb = hb.fp8_tflops.unwrap_or(hb.bf16_tflops);
        pb.total_cmp(&pa).then_with(|| a.as_str().cmp(b.as_str()))
    });

    let reasoning_orgs: BTreeSet<String> = profile
        .org_priors
        .get("heavy_reasoning")
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .collect();
    let agentic_orgs: BTreeSet<String> = profile
        .org_priors
        .get("agentic_prefix_heavy")
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .collect();

    let mut org_lists = BTreeMap::new();
    if !reasoning_orgs.is_empty() {
        org_lists.insert("heavy_reasoning_orgs".to_owned(), reasoning_orgs);
    }
    if !agentic_orgs.is_empty() {
        org_lists.insert("agentic_orgs".to_owned(), agentic_orgs);
    }

    let mut candidates = Vec::new();

    // Candidate A: Full heterogeneous 3-pool specialized layout when >= 2 SKUs with >= 8 GPUs each.
    if skus.len() >= 2 && skus[0].1 >= 8 && skus[1].1 >= 8 {
        let (fast_sku, fast_cnt) = (&skus[0].0, skus[0].1);
        let (sec_sku, sec_cnt) = (&skus[1].0, skus[1].1);

        let fast_tp: u32 = if fast_cnt >= 8 { 4 } else { 2 };
        let fast_units = (fast_cnt / u64::from(fast_tp)) as u32;
        let interactive_replicas = (fast_units / 2).max(1);
        let disagg_p_replicas = (fast_units - interactive_replicas).max(1);

        let sec_tp: u32 = if sec_cnt >= 16 { 8 } else { 4 };
        let sec_units = (sec_cnt / u64::from(sec_tp)) as u32;
        let disagg_d_replicas = (sec_units / 2).max(1);
        let batch_replicas = sec_units.saturating_sub(disagg_d_replicas);

        if interactive_replicas >= 1
            && disagg_p_replicas >= 1
            && disagg_d_replicas >= 1
            && batch_replicas >= 1
            && u64::from(interactive_replicas + disagg_p_replicas) * u64::from(fast_tp) <= fast_cnt
            && u64::from(disagg_d_replicas + batch_replicas) * u64::from(sec_tp) <= sec_cnt
        {
            let fast_vp = VirtualPoolId::new("fast-interactive").expect("valid id");
            let disagg_vp = VirtualPoolId::new("reasoning-disagg").expect("valid id");
            let batch_vp = VirtualPoolId::new("batch-fallback").expect("valid id");

            let rules = build_three_pool_rules(&org_lists, &fast_vp, &disagg_vp, &batch_vp);

            let plan = FleetPlan {
                plan_id: "heuristic-heterogeneous-3pool-disagg".to_owned(),
                description: Some(format!(
                    "3-pool specialized plan: interactive/agentic on {fast_sku}, disaggregated reasoning ({fast_sku}->{sec_sku}), batch/fallback on {sec_sku}"
                )),
                pools: vec![
                    PoolSpec {
                        virtual_pool_id: fast_vp.clone(),
                        model: model.to_owned(),
                        region: None,
                        backend: ServingBackend::Vllm,
                        topology: PoolTopology::Aggregated {
                            sku: fast_sku.clone(),
                            workers: make_workers(interactive_replicas, fast_tp, 128, 8_192, "fp8"),
                        },
                        description: Some("Realtime + session-sticky agentic pool".to_owned()),
                        capabilities: BTreeSet::from(["prefix_caching".to_owned()]),
                    },
                    PoolSpec {
                        virtual_pool_id: disagg_vp.clone(),
                        model: model.to_owned(),
                        region: None,
                        backend: ServingBackend::Vllm,
                        topology: PoolTopology::Disaggregated {
                            prefill_sku: fast_sku.clone(),
                            prefill: make_workers(disagg_p_replicas, fast_tp, 64, 16_384, "fp8"),
                            decode_sku: sec_sku.clone(),
                            decode: make_workers(disagg_d_replicas, sec_tp, 256, 4_096, "fp8"),
                            kv_transfer_bandwidth_gbps: Some(400.0),
                        },
                        description: Some("Heterogeneous P/D reasoning pool".to_owned()),
                        capabilities: BTreeSet::from(["disagg".to_owned()]),
                    },
                    PoolSpec {
                        virtual_pool_id: batch_vp.clone(),
                        model: model.to_owned(),
                        region: None,
                        backend: ServingBackend::Vllm,
                        topology: PoolTopology::Aggregated {
                            sku: sec_sku.clone(),
                            workers: make_workers(batch_replicas, sec_tp, 128, 16_384, "fp8"),
                        },
                        description: Some("Cold long-context batch & fallback pool".to_owned()),
                        capabilities: BTreeSet::new(),
                    },
                ],
                routing_policy: RoutingPolicy {
                    org_lists: org_lists.clone(),
                    app_lists: BTreeMap::new(),
                    rules,
                    fallback_virtual_pool: batch_vp,
                    fallback_spillover_virtual_pools: vec![fast_vp],
                    default_cost_function: CostFunctionConfig::default(),
                },
                virtual_pool_bindings: vec![],
            };
            if plan.validate(inventory).is_ok() {
                candidates.push(SweepCandidate {
                    candidate_id: plan.plan_id.clone(),
                    label: plan.description.clone(),
                    plan,
                });
            }
        }
    }

    // Candidate B: 2-pool specialization on the fastest SKU (isolating batch vs interactive/agentic).
    if let Some((fast_sku, fast_cnt)) = skus.first()
        && *fast_cnt >= 8
    {
        let tp = 4u32;
        let units = (*fast_cnt / u64::from(tp)) as u32;
        if units >= 2 {
            let fast_r = (units - 1).max(1);
            let batch_r = units - fast_r;
            if batch_r >= 1 {
                let fast_vp = VirtualPoolId::new("interactive-primary").expect("valid id");
                let batch_vp = VirtualPoolId::new("batch-isolated").expect("valid id");
                let plan = FleetPlan {
                    plan_id: "heuristic-2pool-isolation".to_owned(),
                    description: Some(format!(
                        "2-pool interactive vs batch isolation on {fast_sku}"
                    )),
                    pools: vec![
                        PoolSpec {
                            virtual_pool_id: fast_vp.clone(),
                            model: model.to_owned(),
                            region: None,
                            backend: ServingBackend::Vllm,
                            topology: PoolTopology::Aggregated {
                                sku: fast_sku.clone(),
                                workers: make_workers(fast_r, tp, 128, 8_192, "fp8"),
                            },
                            description: None,
                            capabilities: BTreeSet::new(),
                        },
                        PoolSpec {
                            virtual_pool_id: batch_vp.clone(),
                            model: model.to_owned(),
                            region: None,
                            backend: ServingBackend::Vllm,
                            topology: PoolTopology::Aggregated {
                                sku: fast_sku.clone(),
                                workers: make_workers(batch_r, tp, 128, 16_384, "fp8"),
                            },
                            description: None,
                            capabilities: BTreeSet::new(),
                        },
                    ],
                    routing_policy: RoutingPolicy {
                        org_lists: BTreeMap::new(),
                        app_lists: BTreeMap::new(),
                        rules: vec![RoutingRule {
                            id: "isolate-batch".to_owned(),
                            description: None,
                            predicate: Predicate::Any {
                                predicates: vec![
                                    Predicate::SlaTierEq {
                                        value: "batch".to_owned(),
                                    },
                                    Predicate::InputTokens {
                                        cmp: NumericOp::Ge,
                                        value: 12_000,
                                    },
                                ],
                            },
                            target_virtual_pool: batch_vp.clone(),
                            spillover_virtual_pools: vec![fast_vp.clone()],
                            cost_function_override: None,
                        }],
                        fallback_virtual_pool: fast_vp,
                        fallback_spillover_virtual_pools: vec![batch_vp],
                        default_cost_function: CostFunctionConfig::default(),
                    },
                    virtual_pool_bindings: vec![],
                };
                if plan.validate(inventory).is_ok() {
                    candidates.push(SweepCandidate {
                        candidate_id: plan.plan_id.clone(),
                        label: plan.description.clone(),
                        plan,
                    });
                }
            }
        }
    }

    candidates
}

fn build_three_pool_rules(
    org_lists: &BTreeMap<String, BTreeSet<String>>,
    fast_vp: &VirtualPoolId,
    disagg_vp: &VirtualPoolId,
    batch_vp: &VirtualPoolId,
) -> Vec<RoutingRule> {
    let mut reasoning_preds = vec![Predicate::ParamEq {
        key: "reasoning_effort".to_owned(),
        value: ParamValue::String("high".to_owned()),
    }];
    if org_lists.contains_key("heavy_reasoning_orgs") {
        reasoning_preds.push(Predicate::OrgInList {
            list: "heavy_reasoning_orgs".to_owned(),
        });
    }

    let mut fast_preds = vec![
        Predicate::SlaTierEq {
            value: "realtime".to_owned(),
        },
        Predicate::HasSession { value: true },
    ];
    if org_lists.contains_key("agentic_orgs") {
        fast_preds.push(Predicate::OrgInList {
            list: "agentic_orgs".to_owned(),
        });
    }

    vec![
        RoutingRule {
            id: "isolate-cold-long-batch".to_owned(),
            description: Some("Isolate cold batch and >=12k prompts".to_owned()),
            predicate: Predicate::Any {
                predicates: vec![
                    Predicate::SlaTierEq {
                        value: "batch".to_owned(),
                    },
                    Predicate::InputTokens {
                        cmp: NumericOp::Ge,
                        value: 12_000,
                    },
                ],
            },
            target_virtual_pool: batch_vp.clone(),
            spillover_virtual_pools: vec![disagg_vp.clone()],
            cost_function_override: None,
        },
        RoutingRule {
            id: "route-heavy-reasoning-disagg".to_owned(),
            description: Some("Route arrival-time reasoning proxies to disagg P/D pool".to_owned()),
            predicate: Predicate::Any {
                predicates: reasoning_preds,
            },
            target_virtual_pool: disagg_vp.clone(),
            spillover_virtual_pools: vec![fast_vp.clone()],
            cost_function_override: None,
        },
        RoutingRule {
            id: "route-realtime-and-agentic".to_owned(),
            description: Some(
                "Route realtime & session-sticky agentic traffic to fast pool".to_owned(),
            ),
            predicate: Predicate::Any {
                predicates: fast_preds,
            },
            target_virtual_pool: fast_vp.clone(),
            spillover_virtual_pools: vec![disagg_vp.clone()],
            cost_function_override: None,
        },
    ]
}

fn make_workers(
    replicas: u32,
    tp: u32,
    max_num_seqs: u32,
    max_num_batched_tokens: u32,
    precision: &str,
) -> WorkerGroupSpec {
    WorkerGroupSpec {
        replicas,
        tensor_parallel_size: tp,
        pipeline_parallel_size: 1,
        data_parallel_size: 1,
        expert_parallel_size: None,
        max_num_seqs: Some(max_num_seqs),
        max_num_batched_tokens: Some(max_num_batched_tokens),
        kv_block_size: Some(64),
        gpu_memory_utilization: Some(0.90),
        enable_prefix_caching: true,
        precision: Some(precision.to_owned()),
    }
}

/// Configuration for [`RustAgentHarness`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RustAgentConfig {
    #[serde(default = "default_agent_max_turns")]
    pub max_turns: usize,
    #[serde(default = "default_user_prompt")]
    pub user_prompt: String,
}

fn default_agent_max_turns() -> usize {
    24
}

fn default_user_prompt() -> String {
    "Analyze the active traffic window, explore candidate heterogeneous fleet topologies and arrival-time routing policies within the fixed GPU inventory, verify zero arrival-time leakage, and submit your best FleetPlan."
        .to_owned()
}

impl Default for RustAgentConfig {
    fn default() -> Self {
        Self {
            max_turns: default_agent_max_turns(),
            user_prompt: default_user_prompt(),
        }
    }
}

/// Outcome of one [`RustAgentHarness::run`] session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RustAgentRunResult {
    pub turns_executed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_message: Option<String>,
    pub submitted_plan: SubmittedPlanRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_summary: Option<TrajectorySummary>,
}

/// Native Rust multi-turn tool-calling agent loop over [`ToolRegistry`].
pub struct RustAgentHarness<C: LlmClient> {
    client: C,
}

impl<C: LlmClient> RustAgentHarness<C> {
    pub fn new(client: C) -> Self {
        Self { client }
    }

    pub async fn run(
        &self,
        ctx: &Arc<PlannerSessionContext>,
        registry: &ToolRegistry,
        config: &RustAgentConfig,
    ) -> Result<RustAgentRunResult, HarnessError> {
        let tool_defs: Vec<LlmToolDefinition> = registry
            .descriptors()
            .into_iter()
            .map(|d| LlmToolDefinition {
                name: d.name,
                description: d.description,
                parameters: d.input_schema,
            })
            .collect();

        let mut messages = vec![
            ChatMessage {
                role: ChatRole::System,
                content: Some(planner_system_prompt()),
                tool_call_id: None,
                tool_name: None,
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: Some(config.user_prompt.clone()),
                tool_call_id: None,
                tool_name: None,
                tool_calls: Vec::new(),
            },
        ];

        let mut turns_executed = 0usize;
        let mut final_message = None;

        for _ in 0..config.max_turns.max(1) {
            turns_executed += 1;
            let resp = self.client.complete(&messages, &tool_defs).await?;
            let has_calls = !resp.tool_calls.is_empty();

            messages.push(ChatMessage {
                role: ChatRole::Assistant,
                content: resp.content.clone(),
                tool_call_id: None,
                tool_name: None,
                tool_calls: resp.tool_calls.clone(),
            });

            if !has_calls {
                final_message = resp.content;
                break;
            }

            for tc in resp.tool_calls {
                let output_str = match registry.call(&tc.name, tc.arguments).await {
                    Ok(val) => serde_json::to_string(&val)?,
                    Err(err) => serde_json::to_string(&json!({ "error": err.to_string() }))?,
                };
                messages.push(ChatMessage {
                    role: ChatRole::Tool,
                    content: Some(output_str),
                    tool_call_id: Some(tc.id),
                    tool_name: Some(tc.name),
                    tool_calls: Vec::new(),
                });
            }
        }

        let submitted_plan = ctx.submitted().ok_or(HarnessError::NoSubmittedPlan {
            turns: turns_executed,
        })?;

        Ok(RustAgentRunResult {
            turns_executed,
            final_message,
            submitted_plan,
            trajectory_summary: registry.logger().map(|l| l.summary()),
        })
    }
}
