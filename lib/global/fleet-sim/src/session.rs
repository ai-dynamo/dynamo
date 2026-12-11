// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop online stepping session over [`FleetReplayer`].
//!
//! Wraps a live [`FleetReplayer`] with bounded-memory causal telemetry
//! aggregation (per-window and cumulative per-tier, per-pool, and
//! per-`(tier, pool)` goodrate, KV reuse, TTFT/TPOT quantiles, and
//! arrival-time prompt-length histograms), static ASL validation, optional
//! per-SKU GPU budget enforcement, and structured agent action logging.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use dynamo_global_common::{RoutingPolicy, RoutingPolicyDocument, SelectorPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::adapter::{DynamoGlobalRouter, DynamoRoutingPolicyAdapter, SharedSelectorHandle};
use crate::{
    FleetReplayer, FleetSimConfig, PoolConfig, RequestRecord, ScheduledEvent, SlaTierConfig,
    collect_regions, local_pool_runner,
};

/// Maximum latency samples retained per bucket via deterministic reservoir
/// sampling (bounds memory strictly even on 24-hour multi-million-request runs).
const MAX_RESERVOIR_SAMPLES: usize = 8_192;

/// Maximum distinct sessions tracked per window for split-session diagnostics.
const MAX_TRACKED_SESSIONS: usize = 65_536;

/// Deterministic splitmix64 step for reproducible reservoir sampling.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Debug, Default, Clone)]
struct Reservoir {
    samples: Vec<f64>,
    seen: u64,
}

impl Reservoir {
    fn push(&mut self, value: f64, rng: &mut u64) {
        if !value.is_finite() {
            return;
        }
        self.seen += 1;
        if self.samples.len() < MAX_RESERVOIR_SAMPLES {
            self.samples.push(value);
        } else {
            let idx = (splitmix64(rng) % self.seen) as usize;
            if idx < MAX_RESERVOIR_SAMPLES {
                self.samples[idx] = value;
            }
        }
    }

    fn quantiles(&self) -> Option<LatencyQuantiles> {
        if self.samples.is_empty() {
            return None;
        }
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };
        let mean = sorted.iter().sum::<f64>() / (sorted.len() as f64);
        Some(LatencyQuantiles {
            mean_ms: round2(mean),
            p50_ms: round2(pct(50.0)),
            p90_ms: round2(pct(90.0)),
            p95_ms: round2(pct(95.0)),
            p99_ms: round2(pct(99.0)),
        })
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[derive(Debug, Clone, Serialize)]
pub struct LatencyQuantiles {
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

#[derive(Debug, Default, Clone)]
struct MetricBucket {
    completed: u64,
    ok: u64,
    failed: u64,
    sla_evaluated: u64,
    sla_met: u64,
    input_tokens: u64,
    output_tokens: u64,
    reused_input_tokens: u64,
    ttft: Reservoir,
    tpot: Reservoir,
}

impl MetricBucket {
    fn observe(&mut self, rec: &RequestRecord, rng: &mut u64) {
        self.completed += 1;
        if rec.ok {
            self.ok += 1;
        } else {
            self.failed += 1;
        }
        if let Some(met) = rec.meets_sla {
            self.sla_evaluated += 1;
            if met {
                self.sla_met += 1;
            }
        }
        self.input_tokens += rec.input_tokens as u64;
        self.output_tokens += rec.output_tokens as u64;
        if let Some(reused) = rec.reused_input_tokens {
            self.reused_input_tokens += reused as u64;
        }
        if let Some(ttft) = rec.ttft_ms {
            self.ttft.push(ttft, rng);
        }
        if let Some(tpot) = rec.tpot_ms {
            self.tpot.push(tpot, rng);
        }
    }

    fn summary(&self) -> MetricBucketSummary {
        let goodrate = if self.sla_evaluated > 0 {
            Some(round4(
                (self.sla_met as f64) / (self.sla_evaluated as f64),
            ))
        } else {
            None
        };
        let kv_reuse_ratio = if self.input_tokens > 0 {
            round4((self.reused_input_tokens as f64) / (self.input_tokens as f64))
        } else {
            0.0
        };
        MetricBucketSummary {
            completed: self.completed,
            ok: self.ok,
            failed: self.failed,
            sla_evaluated: self.sla_evaluated,
            sla_met: self.sla_met,
            goodrate,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reused_input_tokens: self.reused_input_tokens,
            kv_reuse_ratio,
            ttft: self.ttft.quantiles(),
            tpot: self.tpot.quantiles(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricBucketSummary {
    pub completed: u64,
    pub ok: u64,
    pub failed: u64,
    pub sla_evaluated: u64,
    pub sla_met: u64,
    pub goodrate: Option<f64>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reused_input_tokens: u64,
    pub kv_reuse_ratio: f64,
    pub ttft: Option<LatencyQuantiles>,
    pub tpot: Option<LatencyQuantiles>,
}

#[derive(Debug, Default, Clone)]
struct WindowAccumulator {
    start_ms: f64,
    end_ms: f64,
    overall: MetricBucket,
    by_tier: BTreeMap<String, MetricBucket>,
    by_pool: BTreeMap<String, MetricBucket>,
    by_tier_pool: BTreeMap<String, BTreeMap<String, MetricBucket>>,
    /// Arrival-time input_tokens histogram per tier: `[<2k, 2k..6k, 6k..16k, 16k..40k, >=40k]`.
    input_token_buckets: BTreeMap<String, [u64; 5]>,
    /// Tracks distinct pools seen per session_id within this window.
    session_pools: BTreeMap<String, BTreeSet<String>>,
    session_requests: u64,
}

impl WindowAccumulator {
    fn reset(&mut self, start_ms: f64) {
        *self = Self {
            start_ms,
            end_ms: start_ms,
            ..Self::default()
        };
    }

    fn observe(&mut self, rec: &RequestRecord, rng: &mut u64) {
        self.end_ms = self.end_ms.max(rec.completed_at_ms.unwrap_or(rec.sent_at_ms));
        self.overall.observe(rec, rng);

        let tier = rec.sla_tier.as_deref().unwrap_or("default");
        self.by_tier
            .entry(tier.to_owned())
            .or_default()
            .observe(rec, rng);

        let bucket_idx = match rec.input_tokens {
            0..=1_999 => 0,
            2_000..=5_999 => 1,
            6_000..=15_999 => 2,
            16_000..=39_999 => 3,
            _ => 4,
        };
        self.input_token_buckets
            .entry(tier.to_owned())
            .or_insert([0; 5])[bucket_idx] += 1;

        if let Some(pool_id) = rec.pool_id.as_deref() {
            self.by_pool
                .entry(pool_id.to_owned())
                .or_default()
                .observe(rec, rng);
            self.by_tier_pool
                .entry(tier.to_owned())
                .or_default()
                .entry(pool_id.to_owned())
                .or_default()
                .observe(rec, rng);

            if let Some(sess) = rec.session_id.as_deref() {
                self.session_requests += 1;
                if self.session_pools.contains_key(sess)
                    || self.session_pools.len() < MAX_TRACKED_SESSIONS
                {
                    self.session_pools
                        .entry(sess.to_owned())
                        .or_default()
                        .insert(pool_id.to_owned());
                }
            }
        }
    }

    fn summary(&self, elapsed_ms: f64) -> Value {
        let dur_s = (elapsed_ms / 1000.0).max(1e-9);
        let rps = round2((self.overall.completed as f64) / dur_s);
        let output_tok_s = round2((self.overall.output_tokens as f64) / dur_s);
        let by_tier: BTreeMap<String, MetricBucketSummary> = self
            .by_tier
            .iter()
            .map(|(k, v)| (k.clone(), v.summary()))
            .collect();
        let by_pool: BTreeMap<String, MetricBucketSummary> = self
            .by_pool
            .iter()
            .map(|(k, v)| (k.clone(), v.summary()))
            .collect();
        let by_tier_pool: BTreeMap<String, BTreeMap<String, MetricBucketSummary>> = self
            .by_tier_pool
            .iter()
            .map(|(t, pools)| {
                (
                    t.clone(),
                    pools.iter().map(|(p, v)| (p.clone(), v.summary())).collect(),
                )
            })
            .collect();
        let input_hist: BTreeMap<String, Value> = self
            .input_token_buckets
            .iter()
            .map(|(tier, b)| {
                (
                    tier.clone(),
                    json!({
                        "lt_2k": b[0],
                        "2k_to_6k": b[1],
                        "6k_to_16k": b[2],
                        "16k_to_40k": b[3],
                        "ge_40k": b[4],
                    }),
                )
            })
            .collect();
        let tracked_sessions = self.session_pools.len();
        let split_sessions = self
            .session_pools
            .values()
            .filter(|pools| pools.len() > 1)
            .count();

        json!({
            "window_start_ms": self.start_ms,
            "window_end_ms": self.end_ms,
            "rps": rps,
            "output_tokens_per_sec": output_tok_s,
            "overall": self.overall.summary(),
            "by_tier": by_tier,
            "by_pool": by_pool,
            "by_tier_pool": by_tier_pool,
            "input_token_histogram": input_hist,
            "sessions": {
                "tracked_sessions": tracked_sessions,
                "multi_pool_split_sessions": split_sessions,
                "session_requests": self.session_requests,
            }
        })
    }
}

#[derive(Debug)]
struct TelemetryState {
    rng: u64,
    window: WindowAccumulator,
    cumulative: WindowAccumulator,
}

impl Default for TelemetryState {
    fn default() -> Self {
        Self {
            rng: 0x517c_c1b7_2722_0a95,
            window: WindowAccumulator::default(),
            cumulative: WindowAccumulator::default(),
        }
    }
}

/// Audit log entry for each online intervention performed through
/// [`OnlineFleetSession`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentActionRecord {
    pub step_index: usize,
    pub at_ms: f64,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub status: String,
    pub detail: String,
}

/// Options for creating an [`OnlineFleetSession`].
#[derive(Debug, Clone, Default)]
pub struct OnlineSessionOptions {
    /// When set, runs `FleetReplayer` in bounded-memory Parquet streaming mode
    /// writing `records.parquet`, `telemetry_samples.parquet`, `summary.json`,
    /// and `agent_actions.jsonl` into this directory.
    pub output_dir: Option<PathBuf>,
    /// Optional hard GPU budget per hardware SKU (case-insensitive uppercase
    /// key, e.g. `{"GB300": 16, "B200": 16, "H200": 32}`). Any `apply_plan_change`
    /// or `scale_pool` exceeding a SKU's budget is rejected before mutating the sim.
    pub gpu_budget: Option<BTreeMap<String, usize>>,
    /// Actor tag recorded on dynamically injected events.
    pub actor: String,
    /// Emit progress updates to stderr during `advance_to`.
    pub progress_stderr: bool,
    /// Strip pre-baked events from `config.events` so only online agent actions fire.
    pub ignore_config_events: bool,
    /// Optional default `startup_delay_ms` applied to dynamically added/replaced
    /// pools in `apply_plan_change` when a pool does not specify one (> 0.0).
    pub default_startup_delay_ms: f64,
    /// Optional default `perf_model` (e.g. `"hybrid"`) applied to dynamic
    /// `apply_plan_change` pools whose `engine.perf_model` is omitted.
    pub default_perf_model: Option<String>,
}

/// Stateful closed-loop stepping session driving [`FleetReplayer`] with
/// Dynamo's Global Router, KV-aware Local Router, and Unified ASL support.
pub struct OnlineFleetSession {
    replayer: Option<FleetReplayer<DynamoGlobalRouter, DynamoRoutingPolicyAdapter>>,
    telemetry: Arc<Mutex<TelemetryState>>,
    sla_tiers: Vec<SlaTierConfig>,
    default_sla_tier: Option<String>,
    gpu_budget: Option<BTreeMap<String, usize>>,
    output_dir: Option<PathBuf>,
    actor: String,
    default_startup_delay_ms: f64,
    default_perf_model: Option<String>,
    actions: Vec<AgentActionRecord>,
    final_summary: Option<Value>,
}

impl OnlineFleetSession {
    /// Initializes a live stepping session from `config` and `opts`.
    pub fn new(mut config: FleetSimConfig, opts: OnlineSessionOptions) -> Result<Self> {
        if opts.ignore_config_events {
            config.events.clear();
        }
        let sla_tiers = config.sla_tiers.clone();
        let default_sla_tier = config.default_sla_tier.clone();
        let pool_runner = local_pool_runner(&config)?;
        let regions = collect_regions(&config);
        let bridge = SharedSelectorHandle::default();
        let router = DynamoGlobalRouter::new_with_bridge(
            &regions,
            config.ingress_replicas_per_region,
            &config.routing,
            Arc::clone(&bridge),
        );
        let policy = DynamoRoutingPolicyAdapter::new_with_bridge(bridge);

        let mut replayer = match &opts.output_dir {
            Some(dir) => FleetReplayer::new_with_parquet_sink_and_pool_runner(
                config,
                router,
                policy,
                dir,
                opts.progress_stderr,
                pool_runner,
            )?,
            None => FleetReplayer::new_with_pool_runner(config, router, policy, pool_runner)?,
        };

        let telemetry = Arc::new(Mutex::new(TelemetryState::default()));
        let obs_ref = Arc::clone(&telemetry);
        replayer.set_record_observer(Some(Box::new(move |rec: &RequestRecord| {
            let mut st = obs_ref.lock().expect("telemetry mutex poisoned");
            let mut rng = st.rng;
            st.window.observe(rec, &mut rng);
            st.cumulative.observe(rec, &mut rng);
            st.rng = rng;
        })));
        replayer.ensure_initialized()?;

        let gpu_budget = opts.gpu_budget.map(|map| {
            map.into_iter()
                .map(|(k, v)| (normalize_sku(&k), v))
                .collect()
        });
        let actor = if opts.actor.trim().is_empty() {
            "online-agent".to_owned()
        } else {
            opts.actor
        };

        Ok(Self {
            replayer: Some(replayer),
            telemetry,
            sla_tiers,
            default_sla_tier,
            gpu_budget,
            output_dir: opts.output_dir,
            actor,
            default_startup_delay_ms: opts.default_startup_delay_ms.max(0.0),
            default_perf_model: opts.default_perf_model,
            actions: Vec::new(),
            final_summary: None,
        })
    }

    fn replayer(&self) -> Result<&FleetReplayer<DynamoGlobalRouter, DynamoRoutingPolicyAdapter>> {
        self.replayer
            .as_ref()
            .context("simulation has already been finalized via finish()")
    }

    fn replayer_mut(
        &mut self,
    ) -> Result<&mut FleetReplayer<DynamoGlobalRouter, DynamoRoutingPolicyAdapter>> {
        self.replayer
            .as_mut()
            .context("simulation has already been finalized via finish()")
    }

    /// Returns current causal fleet state, active pools, GPU usage vs. budget,
    /// SLA tiers, active routing policy, and cumulative causal metrics.
    pub fn describe_state(&self) -> Value {
        let Some(replayer) = self.replayer.as_ref() else {
            return json!({
                "finished": true,
                "finalized": true,
                "actions_taken": self.actions.len(),
                "final_summary": self.final_summary,
            });
        };

        let snapshots = replayer.pool_snapshots();
        let gpu_usage = gpu_usage_from_snapshots(&snapshots);
        let st = self.telemetry.lock().expect("telemetry mutex poisoned");
        let now_ms = replayer.now_ms();
        let horizon = replayer.horizon_ms();

        json!({
            "now_ms": now_ms,
            "horizon_ms": if horizon.is_finite() { json!(horizon) } else { Value::Null },
            "finished": replayer.is_finished(),
            "finalized": false,
            "gpu_budget": self.gpu_budget,
            "gpu_usage_by_sku": gpu_usage,
            "sla_tiers": self.sla_tiers,
            "default_sla_tier": self.default_sla_tier,
            "draining_pool_count": replayer.draining_pool_count(),
            "pools": snapshots,
            "latest_pool_samples": replayer.latest_pool_samples(),
            "active_routing_policy": replayer.active_routing_policy_json(),
            "router_stats_by_region": replayer.router_stats_by_region(),
            "causal_stats": replayer.causal_stats(),
            "cumulative_metrics": st.cumulative.summary(now_ms.max(1.0)),
            "actions_taken": self.actions.len(),
        })
    }

    /// Advances the virtual clock strictly up to `until_ms` (never admitting or
    /// revealing any request or sample with timestamp `> until_ms`).
    pub fn advance_to(&mut self, until_ms: f64) -> Result<Value> {
        let prev_ms = self.replayer()?.now_ms();
        {
            let mut st = self.telemetry.lock().expect("telemetry mutex poisoned");
            st.window.reset(prev_ms);
        }

        let outcome = self.replayer_mut()?.advance_to(until_ms)?;
        self.replayer_mut()?.flush_sink()?;

        let replayer = self.replayer()?;
        let elapsed_window_ms = (outcome.now_ms - prev_ms).max(1.0);
        let st = self.telemetry.lock().expect("telemetry mutex poisoned");
        let snapshots = replayer.pool_snapshots();

        Ok(json!({
            "step": outcome,
            "window_metrics": st.window.summary(elapsed_window_ms),
            "cumulative_metrics": st.cumulative.summary(outcome.now_ms.max(1.0)),
            "gpu_usage_by_sku": gpu_usage_from_snapshots(&snapshots),
            "draining_pool_count": replayer.draining_pool_count(),
            "pools": snapshots,
            "latest_pool_samples": replayer.latest_pool_samples(),
            "router_stats_by_region": replayer.router_stats_by_region(),
            "prefix_hasher_telemetry": prefix_hasher_telemetry_json(replayer.router()),
        }))
    }

    /// Read-only causal telemetry inspection at the current `now_ms`.
    pub fn query_telemetry(&self) -> Value {
        let Some(replayer) = self.replayer.as_ref() else {
            return json!({
                "finalized": true,
                "actions": self.actions,
                "final_summary": self.final_summary,
            });
        };
        let st = self.telemetry.lock().expect("telemetry mutex poisoned");
        let now_ms = replayer.now_ms();
        let window_elapsed = (now_ms - st.window.start_ms).max(1.0);
        json!({
            "now_ms": now_ms,
            "finished": replayer.is_finished(),
            "causal_stats": replayer.causal_stats(),
            "last_window_metrics": st.window.summary(window_elapsed),
            "cumulative_metrics": st.cumulative.summary(now_ms.max(1.0)),
            "pools": replayer.pool_snapshots(),
            "latest_pool_samples": replayer.latest_pool_samples(),
            "router_stats_by_region": replayer.router_stats_by_region(),
            "prefix_hasher_telemetry": prefix_hasher_telemetry_json(replayer.router()),
            "executed_events": replayer.executed_events(),
            "agent_actions": self.actions,
        })
    }

    /// Dry-run compiles and verifies an ASL `SelectorPolicy` (or
    /// `RoutingPolicyDocument` / legacy `RoutingPolicy`) against the active
    /// virtual pools (or an optional candidate `virtual_pools` list) without
    /// mutating the live simulation.
    pub fn validate_asl(
        &self,
        policy_json: &Value,
        candidate_virtual_pools: Option<&[String]>,
    ) -> Value {
        let known_vps: BTreeSet<String> = match candidate_virtual_pools {
            Some(vps) => vps.iter().cloned().collect(),
            None => self
                .replayer
                .as_ref()
                .map(|r| {
                    r.pool_snapshots()
                        .into_iter()
                        .map(|p| p.virtual_pool_id)
                        .collect()
                })
                .unwrap_or_default(),
        };

        match extract_selector_policy(policy_json) {
            Ok(Some(selector_policy)) => match selector_policy.compile() {
                Ok(compiled) => {
                    let inputs = compiled.inputs();
                    let unknown_vps: Vec<String> = inputs
                        .referenced_virtual_pools
                        .iter()
                        .filter(|vp| !known_vps.contains(*vp))
                        .cloned()
                        .collect();
                    let vp_refs: Vec<&str> = known_vps.iter().map(String::as_str).collect();
                    let audit = if vp_refs.is_empty() {
                        Value::Null
                    } else {
                        serde_json::to_value(compiled.audit_nominal(&vp_refs)).unwrap_or(Value::Null)
                    };
                    json!({
                        "valid": unknown_vps.is_empty(),
                        "kind": "asl_selector_policy",
                        "inputs": {
                            "reads_affinity": inputs.reads_affinity,
                            "reads_kv": inputs.reads_kv,
                            "reads_prefill_queue": inputs.reads_prefill_queue,
                            "reads_rtt": inputs.reads_rtt,
                            "reads_hrw": inputs.reads_hrw,
                            "reads_active_prefill_tokens": inputs.reads_active_prefill_tokens,
                            "referenced_virtual_pools": inputs.referenced_virtual_pools,
                        },
                        "prefix_hashing": compiled.prefix_hashing(),
                        "known_virtual_pools": known_vps,
                        "unknown_virtual_pools": unknown_vps,
                        "audit_nominal": audit,
                    })
                }
                Err(err) => json!({
                    "valid": false,
                    "kind": "asl_selector_policy",
                    "error": err.to_string(),
                }),
            },
            Ok(None) => match serde_json::from_value::<RoutingPolicy>(policy_json.clone()) {
                Ok(legacy) => match legacy.validate() {
                    Ok(()) => {
                        let unknown_vps: Vec<String> = legacy
                            .referenced_virtual_pools()
                            .into_iter()
                            .map(|vp| vp.to_string())
                            .filter(|vp| !known_vps.contains(vp))
                            .collect();
                        json!({
                            "valid": unknown_vps.is_empty(),
                            "kind": "legacy_routing_policy",
                            "known_virtual_pools": known_vps,
                            "unknown_virtual_pools": unknown_vps,
                        })
                    }
                    Err(err) => json!({
                        "valid": false,
                        "kind": "legacy_routing_policy",
                        "error": err.to_string(),
                    }),
                },
                Err(err) => json!({
                    "valid": false,
                    "error": format!("could not parse as SelectorPolicy or RoutingPolicy: {err}"),
                }),
            },
            Err(err) => json!({
                "valid": false,
                "error": err.to_string(),
            }),
        }
    }

    /// Hot-swaps the active routing policy (ASL `SelectorPolicy` or legacy
    /// `RoutingPolicy`) immediately at `now_ms` with zero pool disruption.
    pub fn apply_routing_update(
        &mut self,
        policy_json: Value,
        summary: Option<String>,
        reason: Option<String>,
    ) -> Result<Value> {
        let now_ms = self.replayer()?.now_ms();
        let known_vps: BTreeSet<String> = self
            .replayer()?
            .pool_snapshots()
            .into_iter()
            .map(|p| p.virtual_pool_id)
            .collect();
        validate_policy_against_vps(&policy_json, &known_vps)?;

        let event = ScheduledEvent {
            at_ms: now_ms,
            event_type: "routing_update".to_owned(),
            routing_policy: Some(policy_json),
            actor: Some(self.actor.clone()),
            summary: summary.clone(),
            reason: reason.clone(),
            ..ScheduledEvent::default()
        };
        let exec = self.replayer_mut()?.apply_event_now(event)?;
        let action = AgentActionRecord {
            step_index: self.actions.len(),
            at_ms: now_ms,
            action: "routing_update".to_owned(),
            plan_id: None,
            summary,
            reason,
            status: exec.status.clone(),
            detail: exec.reason.clone().unwrap_or_default(),
        };
        self.actions.push(action.clone());

        Ok(json!({
            "now_ms": now_ms,
            "execution": exec,
            "action": action,
            "active_routing_policy": self.replayer()?.active_routing_policy_json(),
        }))
    }

    /// Applies a full fleet `plan_change` (replacing/adding/updating pools and
    /// optionally swapping `routing_policy`) immediately at `now_ms`, after
    /// verifying optional per-SKU GPU budget and policy validity against the
    /// new virtual pools.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_plan_change(
        &mut self,
        mut pools: Vec<PoolConfig>,
        routing_policy: Option<Value>,
        plan_id: Option<String>,
        summary: Option<String>,
        reason: Option<String>,
        reasoning: Option<String>,
        graceful: Option<bool>,
    ) -> Result<Value> {
        if pools.is_empty() {
            bail!("plan_change requires at least one pool");
        }
        for p in &mut pools {
            if self.default_startup_delay_ms > 0.0 && p.engine.startup_delay_ms <= 0.0 {
                p.engine.startup_delay_ms = self.default_startup_delay_ms;
            }
            if p.engine.perf_model.is_none()
                && let Some(ref mode) = self.default_perf_model
            {
                p.engine.perf_model = Some(mode.clone());
            }
        }
        self.check_gpu_budget_for_pools(&pools)?;

        let new_vps: BTreeSet<String> = pools
            .iter()
            .map(|p| p.effective_virtual_pool_id().to_owned())
            .collect();
        if let Some(ref rp) = routing_policy {
            validate_policy_against_vps(rp, &new_vps)?;
        }

        let now_ms = self.replayer()?.now_ms();
        let event = ScheduledEvent {
            at_ms: now_ms,
            event_type: "plan_change".to_owned(),
            pools: Some(pools),
            routing_policy,
            graceful: Some(graceful.unwrap_or(true)),
            actor: Some(self.actor.clone()),
            plan_id: plan_id.clone(),
            summary: summary.clone(),
            reason: reason.clone(),
            reasoning,
            ..ScheduledEvent::default()
        };
        let exec = self.replayer_mut()?.apply_event_now(event)?;
        let snapshots = self.replayer()?.pool_snapshots();
        let action = AgentActionRecord {
            step_index: self.actions.len(),
            at_ms: now_ms,
            action: "plan_change".to_owned(),
            plan_id,
            summary,
            reason,
            status: exec.status.clone(),
            detail: exec.reason.clone().unwrap_or_default(),
        };
        self.actions.push(action.clone());

        Ok(json!({
            "now_ms": now_ms,
            "execution": exec,
            "action": action,
            "gpu_usage_by_sku": gpu_usage_from_snapshots(&snapshots),
            "pools": snapshots,
            "draining_pool_count": self.replayer()?.draining_pool_count(),
        }))
    }

    /// Scales an existing pool's replica count immediately at `now_ms`,
    /// enforcing per-SKU GPU budget when configured.
    pub fn scale_pool(
        &mut self,
        pool_id: String,
        replicas: usize,
        graceful: Option<bool>,
        reason: Option<String>,
    ) -> Result<Value> {
        if replicas == 0 {
            bail!("scale_pool requires replicas >= 1");
        }
        let snapshots = self.replayer()?.pool_snapshots();
        let target = snapshots
            .iter()
            .find(|p| p.pool_id == pool_id)
            .with_context(|| format!("unknown active pool `{pool_id}`"))?;

        if let Some(budget) = &self.gpu_budget {
            let per_replica_gpus = if target.replicas > 0 {
                target.total_gpus / target.replicas
            } else {
                1
            };
            let new_pool_gpus = replicas * per_replica_gpus.max(1);
            let sku = normalize_sku(&target.hardware);
            let mut projected = gpu_usage_from_snapshots(&snapshots);
            let entry = projected.entry(sku.clone()).or_insert(0);
            *entry = entry.saturating_sub(target.total_gpus) + new_pool_gpus;
            check_budget_map(&projected, budget)?;
        }

        let now_ms = self.replayer()?.now_ms();
        let event = ScheduledEvent {
            at_ms: now_ms,
            event_type: "pool_scale".to_owned(),
            pool_id: Some(pool_id.clone()),
            replicas: Some(replicas),
            graceful: Some(graceful.unwrap_or(true)),
            actor: Some(self.actor.clone()),
            reason: reason.clone(),
            ..ScheduledEvent::default()
        };
        let exec = self.replayer_mut()?.apply_event_now(event)?;
        let updated = self.replayer()?.pool_snapshots();
        let action = AgentActionRecord {
            step_index: self.actions.len(),
            at_ms: now_ms,
            action: "pool_scale".to_owned(),
            plan_id: None,
            summary: Some(format!("scale {pool_id} to {replicas} replicas")),
            reason,
            status: exec.status.clone(),
            detail: exec.reason.clone().unwrap_or_default(),
        };
        self.actions.push(action.clone());

        Ok(json!({
            "now_ms": now_ms,
            "execution": exec,
            "action": action,
            "gpu_usage_by_sku": gpu_usage_from_snapshots(&updated),
            "pools": updated,
        }))
    }

    /// Finalizes the simulation (advancing through any remaining arrivals &
    /// draining in-flight requests), writes Parquet/summary artifacts when
    /// configured, and persists `agent_actions.jsonl`.
    pub fn finish(&mut self) -> Result<Value> {
        if let Some(cached) = &self.final_summary {
            return Ok(cached.clone());
        }
        let replayer = self
            .replayer
            .take()
            .context("simulation already finalized")?;
        let final_now = replayer.now_ms();

        let result_json = if let Some(dir) = &self.output_dir {
            let summary = replayer.finish_to_parquet()?;
            write_actions_jsonl(dir, &self.actions)?;
            let st = self.telemetry.lock().expect("telemetry mutex poisoned");
            let total_ms = summary.simulated_wall_ms.max(final_now).max(1.0);
            json!({
                "mode": "parquet",
                "output_dir": dir.to_string_lossy(),
                "actions_file": dir.join("agent_actions.jsonl").to_string_lossy(),
                "actions_taken": self.actions.len(),
                "cumulative_metrics": st.cumulative.summary(st.cumulative.end_ms.max(total_ms)),
                "parquet_summary": summary,
            })
        } else {
            let output = replayer.finish()?;
            let st = self.telemetry.lock().expect("telemetry mutex poisoned");
            json!({
                "mode": "in_memory",
                "actions_taken": self.actions.len(),
                "records_count": output.records.len(),
                "simulated_wall_ms": output.simulated_wall_ms,
                "pool_peaks": output.pool_peaks,
                "router_stats_by_region": output.router_stats_by_region,
                "executed_events": output.events,
                "cumulative_metrics": st.cumulative.summary(st.cumulative.end_ms.max(1.0)),
            })
        };

        self.final_summary = Some(result_json.clone());
        Ok(result_json)
    }

    fn check_gpu_budget_for_pools(&self, pools: &[PoolConfig]) -> Result<()> {
        let Some(budget) = &self.gpu_budget else {
            return Ok(());
        };
        let mut usage: BTreeMap<String, usize> = BTreeMap::new();
        for p in pools {
            let sku = normalize_sku(&p.engine.hardware);
            *usage.entry(sku).or_insert(0) += p.engine.total_gpus();
        }
        check_budget_map(&usage, budget)
    }
}

fn normalize_sku(sku: &str) -> String {
    sku.trim().to_ascii_uppercase()
}

fn gpu_usage_from_snapshots(
    snapshots: &[crate::FleetPoolSnapshot],
) -> BTreeMap<String, usize> {
    let mut usage = BTreeMap::new();
    for p in snapshots {
        if p.status == crate::FleetPoolStatus::Retired {
            continue;
        }
        let sku = normalize_sku(&p.hardware);
        *usage.entry(sku).or_insert(0) += p.total_gpus;
    }
    usage
}

fn check_budget_map(
    usage: &BTreeMap<String, usize>,
    budget: &BTreeMap<String, usize>,
) -> Result<()> {
    for (sku, &needed) in usage {
        let allowed = budget.get(sku).copied().unwrap_or(0);
        if needed > allowed {
            bail!(
                "GPU budget exceeded for SKU `{sku}`: requested {needed} GPUs, budget allows {allowed}"
            );
        }
    }
    Ok(())
}

fn extract_selector_policy(value: &Value) -> Result<Option<SelectorPolicy>> {
    let Some(obj) = value.as_object() else {
        return Ok(None);
    };
    if obj.contains_key("expr") {
        let parsed: SelectorPolicy = serde_json::from_value(value.clone())
            .context("deserialize dynamo_global_common::SelectorPolicy")?;
        return Ok(Some(parsed));
    }
    if let Some(sel_val) = obj.get("selector_policy")
        && !sel_val.is_null()
    {
        if obj.contains_key("policy") {
            let doc: RoutingPolicyDocument = serde_json::from_value(value.clone())
                .context("deserialize dynamo_global_common::RoutingPolicyDocument")?;
            return Ok(doc.selector_policy);
        }
        let parsed: SelectorPolicy = serde_json::from_value(sel_val.clone())
            .context("deserialize selector_policy field as SelectorPolicy")?;
        return Ok(Some(parsed));
    }
    Ok(None)
}

fn validate_policy_against_vps(policy_json: &Value, known_vps: &BTreeSet<String>) -> Result<()> {
    if let Some(selector) = extract_selector_policy(policy_json)? {
        let compiled = selector
            .compile()
            .context("compile ASL SelectorPolicy")?;
        let unknown: Vec<&String> = compiled
            .inputs()
            .referenced_virtual_pools
            .iter()
            .filter(|vp| !known_vps.contains(*vp))
            .collect();
        if !unknown.is_empty() {
            bail!(
                "ASL SelectorPolicy references unknown virtual pools {:?} (active virtual pools: {:?})",
                unknown,
                known_vps
            );
        }
        return Ok(());
    }

    let legacy: RoutingPolicy = if policy_json
        .as_object()
        .is_some_and(|obj| obj.contains_key("policy"))
    {
        let doc: RoutingPolicyDocument = serde_json::from_value(policy_json.clone())
            .context("deserialize RoutingPolicyDocument")?;
        doc.policy
    } else {
        serde_json::from_value(policy_json.clone()).context("deserialize legacy RoutingPolicy")?
    };
    legacy.validate().context("validate legacy RoutingPolicy")?;
    for vp in legacy.referenced_virtual_pools() {
        if !known_vps.contains(vp.as_str()) {
            bail!(
                "RoutingPolicy references unknown virtual pool `{}` (active virtual pools: {:?})",
                vp,
                known_vps
            );
        }
    }
    Ok(())
}

fn prefix_hasher_telemetry_json(router: &DynamoGlobalRouter) -> Value {
    let by_region = router.prefix_hasher_telemetry_by_region();
    let mut map = serde_json::Map::new();
    for (region, t) in by_region {
        let hist: serde_json::Map<String, Value> = t
            .split_depth_histogram
            .into_iter()
            .map(|(depth, count)| (depth.to_string(), json!(count)))
            .collect();
        map.insert(
            region,
            json!({
                "splits_committed": t.splits_committed,
                "splits_rejected": t.splits_rejected,
                "splits_pruned": t.splits_pruned,
                "active_scopes": t.active_scopes,
                "active_splits": t.active_splits,
                "max_active_split_depth": t.max_active_split_depth,
                "split_depth_histogram": hist,
            }),
        );
    }
    Value::Object(map)
}

fn write_actions_jsonl(dir: &Path, actions: &[AgentActionRecord]) -> Result<()> {
    let path = dir.join("agent_actions.jsonl");
    let file = File::create(&path).with_context(|| format!("create {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for a in actions {
        serde_json::to_writer(&mut writer, a)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}
