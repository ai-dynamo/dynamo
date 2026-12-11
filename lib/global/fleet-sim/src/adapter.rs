// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo Global Router & arrival-time `RoutingPolicy` / ASL `SelectorPolicy`
//! adapters for [`aisim_core::fleet`].
//!
//! Mirrors `lib/mocker/src/replay/offline/extensions/kv_router/`: `aisim-core`
//! owns the deterministic multi-pool virtual-clock runtime, real trace
//! playback, and `aisimulate.replay.telemetry.v1` telemetry capture, while
//! this module adapts Dynamo's production Global Router (`VirtualRouterGroup`,
//! `VirtualAffinityBackend`), arrival-time `RoutingPolicy`, and unified ASL
//! `SelectorPolicy` onto [`FleetRouter`] and [`FleetRoutingPolicy`].

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisim_core::fleet::{
    FleetArrivalContext, FleetPolicyMatch, FleetPoolCandidate, FleetPoolDescriptor, FleetPoolLoad,
    FleetPoolRunner, FleetRouter, FleetRoutingDecision, FleetRoutingPolicy, FleetRoutingRequest,
    PoolReplayRequest, RegionStats, RoutingConfig,
};
use anyhow::{Context, Result};
use dynamo_global_common::{
    ArrivalContext, CompiledSelector, ParamValue, PoolId, PoolKey, RolloutPhase, RoutingPolicy,
    RoutingPolicyDocument, SelectorPolicy,
};
use dynamo_global_router::affinity::{AffinityConfig, BreakerConfig, tenant_id};
use dynamo_global_router::virtual_clock::{
    VirtualAffinityBackend, VirtualAffinityPolicy, VirtualAffinityStoreConfig, VirtualPolicy,
    VirtualRouterGroup, VirtualSelectorPool,
};
use dynamo_global_router::{
    AdaptivePrefixTelemetry, LoadReport, Pool, RelaySource, RoutingRequest,
};
use serde_json::Value;
use url::Url;

/// Shared state connecting [`DynamoRoutingPolicyAdapter`] and
/// [`DynamoGlobalRouter`] so ASL [`SelectorPolicy`] expressions receive the
/// full arrival-time [`ArrivalContext`] and can hot-swap dynamically on
/// `routing_update` / `plan_change` events.
#[derive(Debug, Default)]
pub struct SharedSelectorBridge {
    active_selector: Option<Arc<CompiledSelector>>,
    pending_arrival: Option<ArrivalContext>,
}

/// Thread-safe handle to a [`SharedSelectorBridge`].
pub type SharedSelectorHandle = Arc<Mutex<SharedSelectorBridge>>;

/// Adapter plugging Dynamo's production Global Router control plane
/// (`VirtualRouterGroup` + `VirtualAffinityBackend`) into [`aisim_core::fleet::FleetReplayer`].
pub struct DynamoGlobalRouter {
    backend: Arc<VirtualAffinityBackend>,
    policy: VirtualPolicy,
    affinity_policy: VirtualAffinityPolicy,
    ingress_replicas_per_region: usize,
    routers: BTreeMap<String, VirtualRouterGroup>,
    pools_by_name: HashMap<String, Pool>,
    name_by_pool_id: HashMap<PoolId, String>,
    direct_selector: Option<Arc<CompiledSelector>>,
    bridge: Option<SharedSelectorHandle>,
}

impl DynamoGlobalRouter {
    pub fn new(
        regions: &[String],
        ingress_replicas_per_region: usize,
        routing: &RoutingConfig,
    ) -> Self {
        Self::new_internal(regions, ingress_replicas_per_region, routing, None)
    }

    /// Creates a router coupled to a [`DynamoRoutingPolicyAdapter`] via
    /// `bridge` so ASL `SelectorPolicy` JSON passed in `routing_policy` (or
    /// `routing_update` / `plan_change` events) executes end-to-end.
    pub fn new_with_bridge(
        regions: &[String],
        ingress_replicas_per_region: usize,
        routing: &RoutingConfig,
        bridge: SharedSelectorHandle,
    ) -> Self {
        Self::new_internal(regions, ingress_replicas_per_region, routing, Some(bridge))
    }

    fn new_internal(
        regions: &[String],
        ingress_replicas_per_region: usize,
        routing: &RoutingConfig,
        bridge: Option<SharedSelectorHandle>,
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
        let affinity_policy = build_affinity_policy(routing);
        let policy = build_virtual_policy(routing, &affinity_policy);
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
            affinity_policy,
            ingress_replicas_per_region: ingress_replicas,
            routers,
            pools_by_name: HashMap::new(),
            name_by_pool_id: HashMap::new(),
            direct_selector: None,
            bridge,
        }
    }

    /// Attaches a compiled ASL [`SelectorPolicy`] directly to this router.
    pub fn with_selector_policy(mut self, selector_policy: &SelectorPolicy) -> Result<Self> {
        let compiled = selector_policy
            .compile()
            .context("compile dynamo_global_common::SelectorPolicy")?;
        self.direct_selector = Some(Arc::new(compiled));
        Ok(self)
    }

    /// Parses and attaches a [`SelectorPolicy`] JSON (or a
    /// [`RoutingPolicyDocument`] JSON containing `selector_policy`) directly
    /// to this router.
    pub fn with_selector_policy_json(self, policy_json: &Value) -> Result<Self> {
        let selector = parse_selector_policy_from_json(policy_json)?.context(
            "JSON does not contain an ASL selector expression (`expr` or `selector_policy`)",
        )?;
        self.with_selector_policy(&selector)
    }

    /// Exposes the underlying virtual affinity backend (useful for inspecting
    /// read/write counts in tests and benchmarks).
    pub fn affinity_backend(&self) -> &Arc<VirtualAffinityBackend> {
        &self.backend
    }

    /// Returns per-region point-in-time [`AdaptivePrefixTelemetry`] snapshots
    /// for all regions where an HRW-reading ASL selector has run.
    pub fn prefix_hasher_telemetry_by_region(&self) -> BTreeMap<String, AdaptivePrefixTelemetry> {
        self.routers
            .iter()
            .filter_map(|(region, group)| {
                group
                    .prefix_hasher_telemetry()
                    .map(|telem| (region.clone(), telem))
            })
            .collect()
    }

    fn active_selector_and_arrival(
        &self,
        request: &FleetRoutingRequest<'_>,
    ) -> Option<(Arc<CompiledSelector>, ArrivalContext)> {
        if let Some(bridge) = &self.bridge {
            let mut guard = bridge.lock().expect("selector bridge poisoned");
            if let Some(sel) = guard.active_selector.as_ref().map(Arc::clone) {
                let arrival = guard
                    .pending_arrival
                    .take()
                    .unwrap_or_else(|| fallback_arrival_from_request(request));
                return Some((sel, arrival));
            }
            guard.pending_arrival = None;
        }
        self.direct_selector
            .as_ref()
            .map(|sel| (Arc::clone(sel), fallback_arrival_from_request(request)))
    }
}

fn fallback_arrival_from_request(request: &FleetRoutingRequest<'_>) -> ArrivalContext {
    ArrivalContext {
        model: Some(request.model.to_owned()),
        org_id: (!request.tenant_id.is_empty()).then(|| request.tenant_id.to_owned()),
        region: Some(request.client_region.to_owned()),
        input_tokens: Some(request.input_tokens as u64),
        estimated_prompt_tokens: Some(request.input_tokens as u64),
        has_session: request.session_id.is_some(),
        ..ArrivalContext::default()
    }
}

fn build_affinity_policy(cfg: &RoutingConfig) -> VirtualAffinityPolicy {
    VirtualAffinityPolicy {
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
    }
}

fn build_virtual_policy(cfg: &RoutingConfig, affinity: &VirtualAffinityPolicy) -> VirtualPolicy {
    match cfg.policy.as_str() {
        "round_robin" => VirtualPolicy::RoundRobin,
        "least_in_flight" => VirtualPolicy::LeastInFlight,
        _ => VirtualPolicy::Affinity(affinity.clone()),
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
            active_prefill_tokens: load.active_prefill_tokens,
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

        if let Some((compiled, arrival)) = self.active_selector_and_arrival(request) {
            let selector_candidates: Vec<VirtualSelectorPool<'_>> = candidates
                .iter()
                .filter_map(|c| {
                    let pool = self.pools_by_name.get(c.pool_id)?;
                    Some(VirtualSelectorPool {
                        pool,
                        virtual_pool: c.virtual_pool_id,
                        pool_name: c.pool_id,
                        phase: RolloutPhase::Active,
                        weight: 1.0,
                        max_concurrency: Some(c.max_concurrency),
                        fallback_in_flight: Some(c.in_flight),
                    })
                })
                .collect();
            if selector_candidates.is_empty() {
                return None;
            }
            let tenant_hash = tenant_id(request.credential_id);
            let routing_req = RoutingRequest::new(request.model)
                .with_session(request.session_id)
                .with_tenant(&tenant_hash)
                .with_prefix_hashes((!request.prefix_hashes.is_empty()).then_some(request.prefix_hashes))
                .with_estimated_prompt_tokens(Some(request.input_tokens as u64))
                .with_arrival(Some(&arrival));
            let decision = group.select_with_selector_at(
                now_ms,
                &compiled,
                Some(&self.affinity_policy),
                &routing_req,
                &selector_candidates,
            )?;
            let pool_name = self.name_by_pool_id.get(&decision.pool_id)?.clone();
            return Some(FleetRoutingDecision {
                pool_id: pool_name,
                affinity_overhead_ms: decision.affinity_overhead_ms,
                in_flight_guard: Some(Box::new(decision.in_flight_guard)),
            });
        }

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

/// Extracts an ASL [`SelectorPolicy`] from either a direct `SelectorPolicy`
/// JSON (containing `"expr"`) or a [`RoutingPolicyDocument`] JSON containing a
/// non-null `"selector_policy"`. Returns `Ok(None)` for legacy `RoutingPolicy`
/// JSON.
fn parse_selector_policy_from_json(value: &Value) -> Result<Option<SelectorPolicy>> {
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

/// Adapter plugging Dynamo's arrival-time [`RoutingPolicy`] AST and unified ASL
/// [`SelectorPolicy`] into [`aisim_core::fleet::FleetReplayer`].
#[derive(Debug, Default)]
pub struct DynamoRoutingPolicyAdapter {
    policy: Option<RoutingPolicy>,
    selector: Option<Arc<CompiledSelector>>,
    raw: Option<Value>,
    bridge: Option<SharedSelectorHandle>,
}

impl DynamoRoutingPolicyAdapter {
    /// Creates a policy adapter wired to a [`DynamoGlobalRouter`] via `bridge`
    /// so ASL `SelectorPolicy` expressions receive full arrival context and
    /// score every candidate pool directly inside the router.
    pub fn new_with_bridge(bridge: SharedSelectorHandle) -> Self {
        Self {
            policy: None,
            selector: None,
            raw: None,
            bridge: Some(bridge),
        }
    }

    /// Returns the currently active compiled ASL selector, if one is loaded.
    pub fn compiled_selector(&self) -> Option<&Arc<CompiledSelector>> {
        self.selector.as_ref()
    }
}

impl FleetRoutingPolicy for DynamoRoutingPolicyAdapter {
    fn update_policy(&mut self, policy: &Value) -> Result<()> {
        if let Some(selector_policy) = parse_selector_policy_from_json(policy)? {
            let compiled = Arc::new(
                selector_policy
                    .compile()
                    .context("compile dynamo_global_common::SelectorPolicy")?,
            );
            self.selector = Some(Arc::clone(&compiled));
            self.policy = None;
            self.raw = Some(policy.clone());
            if let Some(bridge) = &self.bridge {
                let mut guard = bridge.lock().expect("selector bridge poisoned");
                guard.active_selector = Some(compiled);
                guard.pending_arrival = None;
            }
            return Ok(());
        }

        // Support either a raw RoutingPolicy or a RoutingPolicyDocument without selector_policy.
        let parsed: RoutingPolicy = if policy
            .as_object()
            .is_some_and(|obj| obj.contains_key("policy"))
        {
            let doc: RoutingPolicyDocument = serde_json::from_value(policy.clone())
                .context("deserialize dynamo_global_common::RoutingPolicyDocument")?;
            doc.policy
        } else {
            serde_json::from_value(policy.clone())
                .context("deserialize dynamo_global_common::RoutingPolicy")?
        };
        self.policy = Some(parsed);
        self.selector = None;
        self.raw = Some(policy.clone());
        if let Some(bridge) = &self.bridge {
            let mut guard = bridge.lock().expect("selector bridge poisoned");
            guard.active_selector = None;
            guard.pending_arrival = None;
        }
        Ok(())
    }

    fn has_policy(&self) -> bool {
        self.policy.is_some() || self.selector.is_some()
    }

    fn active_policy_json(&self) -> Option<Value> {
        self.raw.clone()
    }

    fn evaluate(&self, ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch> {
        let arrival = to_arrival_context(ctx);
        if self.selector.is_some() {
            if let Some(bridge) = &self.bridge {
                let mut guard = bridge.lock().expect("selector bridge poisoned");
                guard.pending_arrival = Some(arrival);
            }
            // Return `None` so FleetReplayer forwards all healthy candidate pools
            // for this model directly to `DynamoGlobalRouter::select_pool`, where
            // the compiled ASL selector scores all candidates jointly.
            return None;
        }

        let policy = self.policy.as_ref()?;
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

fn to_arrival_context(ctx: &FleetArrivalContext<'_>) -> ArrivalContext {
    ArrivalContext {
        model: Some(ctx.model.to_owned()),
        org_id: ctx.org_id.map(ToOwned::to_owned),
        app_id: ctx.app_id.map(ToOwned::to_owned),
        region: ctx.region.map(ToOwned::to_owned),
        sla_tier: ctx.sla_tier.map(ToOwned::to_owned),
        input_tokens: Some(ctx.input_tokens),
        estimated_prompt_tokens: Some(ctx.input_tokens),
        prompt_cache_key: None,
        max_tokens: ctx.max_tokens,
        stream: Some(ctx.stream),
        has_session: ctx.has_session,
        prefix_reuse: ctx.prefix_reuse,
        request_params: ctx
            .request_params
            .iter()
            .filter_map(|(k, v)| param_value(v).map(|p| (k.clone(), p)))
            .collect(),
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
