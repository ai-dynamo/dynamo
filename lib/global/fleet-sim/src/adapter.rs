// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo Global Router & arrival-time `RoutingPolicy` adapters for
//! [`aisim_core::fleet`].
//!
//! Mirrors `lib/mocker/src/replay/offline/extensions/kv_router/`: `aisim-core`
//! owns the deterministic multi-pool virtual-clock runtime, real trace
//! playback, and `aisimulate.replay.telemetry.v1` telemetry capture, while
//! this module adapts Dynamo's production Global Router (`VirtualRouterGroup`,
//! `VirtualAffinityBackend`) and `dynamo_global_common::RoutingPolicy` onto
//! [`FleetRouter`] and [`FleetRoutingPolicy`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use aisim_core::fleet::{
    FleetArrivalContext, FleetPolicyMatch, FleetPoolCandidate, FleetPoolDescriptor, FleetPoolLoad,
    FleetPoolRunner, FleetRouter, FleetRoutingDecision, FleetRoutingPolicy, FleetRoutingRequest,
    PoolReplayRequest, RegionStats, RoutingConfig,
};
use anyhow::{Context, Result};
use dynamo_global_common::{ArrivalContext, ParamValue, PoolId, PoolKey, RoutingPolicy};
use dynamo_global_router::affinity::{AffinityConfig, BreakerConfig, tenant_id};
use dynamo_global_router::virtual_clock::{
    VirtualAffinityBackend, VirtualAffinityPolicy, VirtualAffinityStoreConfig, VirtualPolicy,
    VirtualRouterGroup,
};
use dynamo_global_router::{LoadReport, Pool, RelaySource, RoutingRequest};
use serde_json::Value;
use url::Url;

/// Adapter plugging Dynamo's production Global Router control plane
/// (`VirtualRouterGroup` + `VirtualAffinityBackend`) into [`aisim_core::fleet::FleetReplayer`].
pub struct DynamoGlobalRouter {
    backend: Arc<VirtualAffinityBackend>,
    policy: VirtualPolicy,
    ingress_replicas_per_region: usize,
    routers: BTreeMap<String, VirtualRouterGroup>,
    pools_by_name: HashMap<String, Pool>,
    name_by_pool_id: HashMap<PoolId, String>,
}

impl DynamoGlobalRouter {
    pub fn new(
        regions: &[String],
        ingress_replicas_per_region: usize,
        routing: &RoutingConfig,
    ) -> Self {
        let store = &routing.affinity_store;
        let backend = VirtualAffinityBackend::new(
            VirtualAffinityStoreConfig {
                read_latency_ms: store.read_latency_ms,
                write_latency_ms: store.write_latency_ms,
                mrec_replication_lag_ms: store.mrec_replication_lag_ms,
                strongly_consistent: store.kind != "dynamodb_mrec",
            },
            regions.to_vec(),
        );
        let ingress_replicas = ingress_replicas_per_region.max(1);
        let policy = build_virtual_policy(routing);
        let routers = regions
            .iter()
            .map(|region| {
                let group = VirtualRouterGroup::new(
                    region.clone(),
                    ingress_replicas,
                    policy.clone(),
                    Some(Arc::clone(&backend)),
                );
                (region.clone(), group)
            })
            .collect();
        Self {
            backend,
            policy,
            ingress_replicas_per_region: ingress_replicas,
            routers,
            pools_by_name: HashMap::new(),
            name_by_pool_id: HashMap::new(),
        }
    }
}

fn build_virtual_policy(cfg: &RoutingConfig) -> VirtualPolicy {
    match cfg.policy.as_str() {
        "round_robin" => VirtualPolicy::RoundRobin,
        "least_in_flight" => VirtualPolicy::LeastInFlight,
        _ => VirtualPolicy::Affinity(VirtualAffinityPolicy {
            headroom_factor: cfg.headroom_factor,
            idle_ttl: Duration::from_secs(cfg.idle_ttl_sec.max(1)),
            cache_ttl: cfg.cache_ttl_sec.map(|s| Duration::from_secs(s.max(1))),
            cache_capacity: cfg.cache_capacity.max(1),
            config: AffinityConfig {
                scope: "fleet-sim".into(),
                policy: "headroom-v1".into(),
                timeout: Duration::from_millis(cfg.timeout_ms.max(1)),
                breaker: BreakerConfig {
                    failures: cfg.breaker_failures.max(1),
                    cooldown: Duration::from_millis(cfg.breaker_cooldown_ms.max(1)),
                },
            },
        }),
    }
}

impl FleetRouter for DynamoGlobalRouter {
    fn register_pool(&mut self, desc: &FleetPoolDescriptor) -> Result<()> {
        let endpoint = Url::parse(&format!("http://{}:8000", desc.pool_id.replace('/', "-")))
            .with_context(|| format!("build synthetic endpoint url for pool {}", desc.pool_id))?;
        let key = PoolKey::new(&desc.region, "dynamo", &desc.pool_id)
            .with_context(|| format!("build pool key for pool {}", desc.pool_id))?;
        let pool = Pool::new(&key, &desc.model, &desc.region, vec![endpoint]);
        let pool_id = pool.id.clone();
        self.name_by_pool_id.insert(pool_id, desc.pool_id.clone());
        self.pools_by_name.insert(desc.pool_id.clone(), pool);
        Ok(())
    }

    fn ensure_region(&mut self, region: &str) {
        self.routers.entry(region.to_owned()).or_insert_with(|| {
            VirtualRouterGroup::new(
                region.to_owned(),
                self.ingress_replicas_per_region,
                self.policy.clone(),
                Some(Arc::clone(&self.backend)),
            )
        });
    }

    fn set_region_rtts(&mut self, src_region: &str, rtts_ms: &BTreeMap<String, f64>) {
        if let Some(group) = self.routers.get(src_region) {
            let rtts = rtts_ms
                .iter()
                .map(|(dst, &rtt)| (dst.clone(), Duration::from_secs_f64(rtt.max(0.0) / 1000.0)))
                .collect();
            group.set_region_round_trips(rtts);
        }
    }

    fn on_load_report(
        &mut self,
        target_region: &str,
        pool_id: &str,
        load: FleetPoolLoad,
        now_ms: f64,
    ) {
        let (Some(group), Some(pool)) = (
            self.routers.get(target_region),
            self.pools_by_name.get(pool_id),
        ) else {
            return;
        };
        let source = RelaySource {
            runtime_id: load.runtime_id,
            incarnation: load.incarnation,
        };
        let window = Duration::from_millis(load.window_ms.max(1));
        let report = LoadReport {
            in_flight: load.in_flight,
            generating: load.generating,
            max_concurrency: Some(load.max_concurrency),
            window,
        };
        group.broadcast_load_report(&pool.id, source, report, now_ms);
        group.broadcast_kv_report(
            &pool.id,
            source,
            load.kv_active_blocks,
            load.kv_total_blocks,
            window,
            now_ms,
        );
    }

    fn on_pool_retired(&mut self, pool_id: &str) {
        if let Some(pool) = self.pools_by_name.get(pool_id) {
            for group in self.routers.values() {
                group.forget_pool(&pool.id);
            }
        }
    }

    fn on_affinity_store_outage(&mut self, region: Option<&str>, down: bool) {
        self.backend.set_outage(region, down);
    }

    fn select_pool(
        &mut self,
        now_ms: f64,
        request: &FleetRoutingRequest<'_>,
        candidates: &[FleetPoolCandidate<'_>],
    ) -> Option<FleetRoutingDecision> {
        let group = self.routers.get(request.client_region)?;
        let pool_refs: Vec<&Pool> = candidates
            .iter()
            .filter_map(|c| self.pools_by_name.get(c.pool_id))
            .collect();
        if pool_refs.is_empty() {
            return None;
        }
        let tenant_hash = tenant_id(request.credential_id);
        let routing_req = RoutingRequest::new(request.model)
            .with_session(request.session_id)
            .with_tenant(&tenant_hash);
        let decision = group.select_at(now_ms, &routing_req, &pool_refs)?;
        let pool_name = self.name_by_pool_id.get(&decision.pool_id)?.clone();
        Some(FleetRoutingDecision {
            pool_id: pool_name,
            affinity_overhead_ms: decision.affinity_overhead_ms,
            in_flight_guard: Some(Box::new(decision.in_flight_guard)),
        })
    }

    fn stats_by_region(&self) -> BTreeMap<String, RegionStats> {
        self.routers
            .iter()
            .map(|(region, group)| {
                let st = group.stats();
                (
                    region.clone(),
                    RegionStats {
                        affinity_hits: st.affinity_hits,
                        affinity_misses: st.affinity_misses,
                        affinity_creates: st.affinity_creates,
                        affinity_moves: st.affinity_moves,
                        affinity_refreshes: st.affinity_refreshes,
                        affinity_conflicts: st.affinity_conflicts,
                        affinity_failures: st.affinity_failures,
                        affinity_timeouts: st.affinity_timeouts,
                        affinity_skipped: st.affinity_skipped,
                        cache_hits: st.cache_hits,
                        cache_misses: st.cache_misses,
                        per_replica_requests: st.per_replica_requests,
                    },
                )
            })
            .collect()
    }
}

/// Adapter plugging Dynamo's arrival-time [`RoutingPolicy`] AST into
/// [`aisim_core::fleet::FleetReplayer`].
#[derive(Debug, Default)]
pub struct DynamoRoutingPolicyAdapter {
    policy: Option<RoutingPolicy>,
    raw: Option<Value>,
}

impl FleetRoutingPolicy for DynamoRoutingPolicyAdapter {
    fn update_policy(&mut self, policy: &Value) -> Result<()> {
        let parsed: RoutingPolicy = serde_json::from_value(policy.clone())
            .context("deserialize dynamo_global_common::RoutingPolicy")?;
        self.policy = Some(parsed);
        self.raw = Some(policy.clone());
        Ok(())
    }

    fn has_policy(&self) -> bool {
        self.policy.is_some()
    }

    fn active_policy_json(&self) -> Option<Value> {
        self.raw.clone()
    }

    fn evaluate(&self, ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch> {
        let policy = self.policy.as_ref()?;
        let arrival = ArrivalContext {
            model: Some(ctx.model.to_owned()),
            org_id: ctx.org_id.map(ToOwned::to_owned),
            app_id: ctx.app_id.map(ToOwned::to_owned),
            region: ctx.region.map(ToOwned::to_owned),
            sla_tier: ctx.sla_tier.map(ToOwned::to_owned),
            input_tokens: Some(ctx.input_tokens),
            max_tokens: ctx.max_tokens,
            stream: Some(ctx.stream),
            has_session: ctx.has_session,
            prefix_reuse: ctx.prefix_reuse,
            request_params: ctx
                .request_params
                .iter()
                .filter_map(|(k, v)| param_value(v).map(|p| (k.clone(), p)))
                .collect(),
        };
        let matched = policy.evaluate(&arrival);
        Some(FleetPolicyMatch {
            matched_rule_id: matched.matched_rule_id.map(str::to_owned),
            target_virtual_pool: matched.target_virtual_pool.to_string(),
            spillover_virtual_pools: matched
                .spillover_virtual_pools
                .iter()
                .map(ToString::to_string)
                .collect(),
        })
    }
}

/// Adapter plugging Dynamo's KV-aware local router (`KvReplayComposition` /
/// `KvRouterPlacement` from `dynamo-mocker`) into every pool generation of
/// [`aisim_core::fleet::FleetReplayer`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DynamoKvPoolRunner;

impl FleetPoolRunner for DynamoKvPoolRunner {
    fn run_pool(&self, req: PoolReplayRequest) -> Result<aisim_core::ReplayReport> {
        dynamo_mocker::replay::run_fleet_kv_pool_replay(req)
    }
}

/// Non-scalar JSON values (null, arrays, objects) are not observable by
/// `RoutingPolicy` predicates and are dropped.
fn param_value(value: &Value) -> Option<ParamValue> {
    match value {
        Value::Bool(b) => Some(ParamValue::Bool(*b)),
        Value::Number(n) => n
            .as_i64()
            .map(ParamValue::Int)
            .or_else(|| n.as_f64().map(ParamValue::Float)),
        Value::String(s) => Some(ParamValue::String(s.clone())),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}
