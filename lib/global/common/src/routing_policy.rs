// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrival-time-only routing policy, predicate AST, and Global Router cost
//! function configuration.
//!
//! Two hard invariants are enforced by construction and validation:
//! 1. **Arrival-time purity:** [`ArrivalContext`] and [`Predicate`] only model
//!    features observable when a request arrives (`org_id`, `app_id`, `region`,
//!    `sla_tier`, `input_tokens`, `max_tokens`, `stream`, `has_session`,
//!    `prefix_reuse`, request parameters, and static org/app lists). Post-generation
//!    observables such as `output_tokens`, `reasoning_tokens`, or realized latency
//!    are unrepresentable at compile time, and reserved post-generation parameter
//!    names are additionally rejected at validation time.
//! 2. **100% traffic coverage:** Every [`RoutingPolicy`] requires a mandatory
//!    `fallback_virtual_pool`, so [`RoutingPolicy::evaluate`] is total and
//!    always resolves every request to a valid [`VirtualPoolId`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::virtual_pool::VirtualPoolId;

/// Maximum allowed nesting depth of boolean combinators in a [`Predicate`].
pub const MAX_PREDICATE_DEPTH: usize = 32;

/// Reserved post-generation field names rejected in [`Predicate::ParamExists`],
/// [`Predicate::ParamEq`], [`Predicate::ParamIn`], and [`Predicate::ParamNumeric`]
/// (and in [`crate::SelectorPolicy`] expressions) as defense-in-depth against
/// accidental trace leakage.
pub const FORBIDDEN_POST_GENERATION_KEYS: &[&str] = &[
    "output_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "actual_output_tokens",
    "total_tokens",
    "ttft_ms",
    "tpot_ms",
    "itl_ms",
    "realized_ttft_ms",
    "realized_tpot_ms",
    "realized_latency_ms",
    "e2e_latency_ms",
    "queue_time_ms",
];

/// Scalar value for an arrival-time request parameter (such as `temperature`,
/// `reasoning_effort`, `tool_choice`, `response_format`, or `service_tier`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
}

impl ParamValue {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            Self::Bool(_) | Self::String(_) => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn equals(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Int(a), Self::Float(b)) => (*a as f64) == *b,
            (Self::Float(a), Self::Int(b)) => *a == (*b as f64),
            (Self::String(a), Self::String(b)) => a == b,
            _ => false,
        }
    }
}

/// Arrival-time-only observables inspected by [`RoutingPolicy`] predicates.
///
/// Post-generation quantities (`output_tokens`, `reasoning_tokens`, realized
/// TTFT/TPOT) are intentionally excluded so that routing rules cannot depend
/// on future information.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct ArrivalContext {
    /// Target model identifier from the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Tenant / organization identifier observable at request arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    /// Application / client identifier observable at request arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    /// Ingress region where the request entered the Global Router.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Requested SLA tier (e.g., `"realtime"`, `"interactive"`, `"batch"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sla_tier: Option<String>,
    /// Prompt / input token count known at arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    /// Requested `max_tokens` / `max_completion_tokens` ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Whether the client requested streaming responses (`stream: true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Whether the request carries a sticky session header (`X-Dynamo-Session-ID`).
    #[serde(default)]
    pub has_session: bool,
    /// Arrival-time prefix reuse estimate (`0.0..=1.0`, e.g. from prefix hash
    /// overlap or prior session turns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_reuse: Option<f64>,
    /// Fast arrival-time prompt token estimate (e.g., `prompt_bytes / 4`) when
    /// exact tokenization is skipped on the frontend hot path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_prompt_tokens: Option<u64>,
    /// Explicit cache-affinity key from the request body (e.g., OpenAI's
    /// `prompt_cache_key`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Arrival-time request parameters (e.g., `temperature`, `reasoning_effort`,
    /// `tool_choice`, `response_format`, `service_tier`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub request_params: BTreeMap<String, ParamValue>,
}

/// Numeric comparison operator used in arrival-time predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NumericOp {
    Lt,
    Le,
    Eq,
    Ge,
    Gt,
}

impl NumericOp {
    fn eval_u64(self, lhs: u64, rhs: u64) -> bool {
        match self {
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Eq => lhs == rhs,
            Self::Ge => lhs >= rhs,
            Self::Gt => lhs > rhs,
        }
    }

    fn eval_f64(self, lhs: f64, rhs: f64) -> bool {
        if !lhs.is_finite() || !rhs.is_finite() {
            return false;
        }
        match self {
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Eq => (lhs - rhs).abs() <= f64::EPSILON,
            Self::Ge => lhs >= rhs,
            Self::Gt => lhs > rhs,
        }
    }
}

/// Arrival-time-only predicate AST.
///
/// Every variant inspects strictly arrival-time fields of [`ArrivalContext`] or
/// static allow-lists stored in [`RoutingPolicy::org_lists`] /
/// [`RoutingPolicy::app_lists`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Predicate {
    /// Matches every request.
    Always,
    /// Matches when all child predicates match (must be non-empty).
    All { predicates: Vec<Predicate> },
    /// Matches when any child predicate matches (must be non-empty).
    Any { predicates: Vec<Predicate> },
    /// Matches when the child predicate does not match.
    Not { predicate: Box<Predicate> },
    /// Exact match on `ArrivalContext::model`.
    ModelEq { value: String },
    /// Exact match on `ArrivalContext::org_id`.
    OrgEq { value: String },
    /// Match `ArrivalContext::org_id` against an inline static set.
    OrgIn { values: BTreeSet<String> },
    /// Match `ArrivalContext::org_id` against a named list in [`RoutingPolicy::org_lists`].
    OrgInList { list: String },
    /// Exact match on `ArrivalContext::app_id`.
    AppEq { value: String },
    /// Match `ArrivalContext::app_id` against an inline static set.
    AppIn { values: BTreeSet<String> },
    /// Match `ArrivalContext::app_id` against a named list in [`RoutingPolicy::app_lists`].
    AppInList { list: String },
    /// Exact match on `ArrivalContext::region`.
    RegionEq { value: String },
    /// Match `ArrivalContext::region` against a static set.
    RegionIn { values: BTreeSet<String> },
    /// Exact match on `ArrivalContext::sla_tier`.
    SlaTierEq { value: String },
    /// Match `ArrivalContext::sla_tier` against a static set.
    SlaTierIn { values: BTreeSet<String> },
    /// Compare `ArrivalContext::input_tokens` against a threshold.
    InputTokens { cmp: NumericOp, value: u64 },
    /// Compare `ArrivalContext::max_tokens` against a threshold.
    MaxTokens { cmp: NumericOp, value: u64 },
    /// Match `ArrivalContext::stream`.
    StreamEq { value: bool },
    /// Match `ArrivalContext::has_session`.
    HasSession { value: bool },
    /// Compare `ArrivalContext::prefix_reuse` (`0.0..=1.0`) against a threshold.
    PrefixReuse { cmp: NumericOp, value: f64 },
    /// Check whether an arrival-time request parameter is present.
    ParamExists { key: String },
    /// Exact match on an arrival-time request parameter value.
    ParamEq { key: String, value: ParamValue },
    /// Match a string arrival-time request parameter against a static set.
    ParamIn {
        key: String,
        values: BTreeSet<String>,
    },
    /// Numeric comparison on an arrival-time numeric request parameter.
    ParamNumeric {
        key: String,
        cmp: NumericOp,
        value: f64,
    },
}

impl Predicate {
    /// Evaluates this predicate against `ctx` using the policy's static org/app lists.
    pub fn evaluate(
        &self,
        ctx: &ArrivalContext,
        org_lists: &BTreeMap<String, BTreeSet<String>>,
        app_lists: &BTreeMap<String, BTreeSet<String>>,
    ) -> bool {
        match self {
            Self::Always => true,
            Self::All { predicates } => predicates
                .iter()
                .all(|p| p.evaluate(ctx, org_lists, app_lists)),
            Self::Any { predicates } => predicates
                .iter()
                .any(|p| p.evaluate(ctx, org_lists, app_lists)),
            Self::Not { predicate } => !predicate.evaluate(ctx, org_lists, app_lists),
            Self::ModelEq { value } => ctx.model.as_deref() == Some(value.as_str()),
            Self::OrgEq { value } => ctx.org_id.as_deref() == Some(value.as_str()),
            Self::OrgIn { values } => ctx
                .org_id
                .as_deref()
                .is_some_and(|org| values.contains(org)),
            Self::OrgInList { list } => ctx.org_id.as_deref().is_some_and(|org| {
                org_lists
                    .get(list)
                    .is_some_and(|members| members.contains(org))
            }),
            Self::AppEq { value } => ctx.app_id.as_deref() == Some(value.as_str()),
            Self::AppIn { values } => ctx
                .app_id
                .as_deref()
                .is_some_and(|app| values.contains(app)),
            Self::AppInList { list } => ctx.app_id.as_deref().is_some_and(|app| {
                app_lists
                    .get(list)
                    .is_some_and(|members| members.contains(app))
            }),
            Self::RegionEq { value } => ctx.region.as_deref() == Some(value.as_str()),
            Self::RegionIn { values } => ctx
                .region
                .as_deref()
                .is_some_and(|region| values.contains(region)),
            Self::SlaTierEq { value } => ctx.sla_tier.as_deref() == Some(value.as_str()),
            Self::SlaTierIn { values } => ctx
                .sla_tier
                .as_deref()
                .is_some_and(|tier| values.contains(tier)),
            Self::InputTokens { cmp, value } => ctx
                .input_tokens
                .is_some_and(|tokens| cmp.eval_u64(tokens, *value)),
            Self::MaxTokens { cmp, value } => ctx
                .max_tokens
                .is_some_and(|tokens| cmp.eval_u64(tokens, *value)),
            Self::StreamEq { value } => ctx.stream == Some(*value),
            Self::HasSession { value } => ctx.has_session == *value,
            Self::PrefixReuse { cmp, value } => ctx
                .prefix_reuse
                .is_some_and(|ratio| cmp.eval_f64(ratio, *value)),
            Self::ParamExists { key } => ctx.request_params.contains_key(key),
            Self::ParamEq { key, value } => ctx
                .request_params
                .get(key)
                .is_some_and(|actual| actual.equals(value)),
            Self::ParamIn { key, values } => ctx
                .request_params
                .get(key)
                .and_then(ParamValue::as_str)
                .is_some_and(|actual| values.contains(actual)),
            Self::ParamNumeric { key, cmp, value } => ctx
                .request_params
                .get(key)
                .and_then(ParamValue::as_f64)
                .is_some_and(|actual| cmp.eval_f64(actual, *value)),
        }
    }

    /// Validates this predicate AST against depth, list references, numeric
    /// bounds, and arrival-time purity checks.
    pub fn validate(
        &self,
        rule_id: &str,
        org_lists: &BTreeMap<String, BTreeSet<String>>,
        app_lists: &BTreeMap<String, BTreeSet<String>>,
    ) -> Result<(), RoutingPolicyError> {
        self.validate_depth(rule_id, org_lists, app_lists, 0)
    }

    fn validate_depth(
        &self,
        rule_id: &str,
        org_lists: &BTreeMap<String, BTreeSet<String>>,
        app_lists: &BTreeMap<String, BTreeSet<String>>,
        depth: usize,
    ) -> Result<(), RoutingPolicyError> {
        if depth > MAX_PREDICATE_DEPTH {
            return Err(RoutingPolicyError::PredicateTooDeep {
                rule_id: rule_id.to_owned(),
                max_depth: MAX_PREDICATE_DEPTH,
            });
        }
        match self {
            Self::Always
            | Self::InputTokens { .. }
            | Self::MaxTokens { .. }
            | Self::StreamEq { .. }
            | Self::HasSession { .. } => Ok(()),
            Self::All { predicates } | Self::Any { predicates } => {
                if predicates.is_empty() {
                    return Err(RoutingPolicyError::EmptyCombinator {
                        rule_id: rule_id.to_owned(),
                    });
                }
                for child in predicates {
                    child.validate_depth(rule_id, org_lists, app_lists, depth + 1)?;
                }
                Ok(())
            }
            Self::Not { predicate } => {
                predicate.validate_depth(rule_id, org_lists, app_lists, depth + 1)
            }
            Self::ModelEq { value }
            | Self::OrgEq { value }
            | Self::AppEq { value }
            | Self::RegionEq { value }
            | Self::SlaTierEq { value } => validate_non_empty_label(value, rule_id, "value"),
            Self::OrgIn { values }
            | Self::AppIn { values }
            | Self::RegionIn { values }
            | Self::SlaTierIn { values } => {
                if values.is_empty() {
                    return Err(RoutingPolicyError::EmptyPredicateSet {
                        rule_id: rule_id.to_owned(),
                    });
                }
                for v in values {
                    validate_non_empty_label(v, rule_id, "values")?;
                }
                Ok(())
            }
            Self::OrgInList { list } => {
                if !org_lists.contains_key(list) {
                    return Err(RoutingPolicyError::UnknownOrgList {
                        rule_id: rule_id.to_owned(),
                        list: list.clone(),
                    });
                }
                Ok(())
            }
            Self::AppInList { list } => {
                if !app_lists.contains_key(list) {
                    return Err(RoutingPolicyError::UnknownAppList {
                        rule_id: rule_id.to_owned(),
                        list: list.clone(),
                    });
                }
                Ok(())
            }
            Self::PrefixReuse { value, .. } => {
                if !value.is_finite() || !(0.0..=1.0).contains(value) {
                    return Err(RoutingPolicyError::InvalidPrefixReuseThreshold {
                        rule_id: rule_id.to_owned(),
                        value: *value,
                    });
                }
                Ok(())
            }
            Self::ParamExists { key } => validate_param_key(key, rule_id),
            Self::ParamEq { key, value } => {
                validate_param_key(key, rule_id)?;
                if let ParamValue::Float(v) = value
                    && !v.is_finite()
                {
                    return Err(RoutingPolicyError::InvalidNumericThreshold {
                        rule_id: rule_id.to_owned(),
                        value: *v,
                    });
                }
                Ok(())
            }
            Self::ParamIn { key, values } => {
                validate_param_key(key, rule_id)?;
                if values.is_empty() {
                    return Err(RoutingPolicyError::EmptyPredicateSet {
                        rule_id: rule_id.to_owned(),
                    });
                }
                Ok(())
            }
            Self::ParamNumeric { key, value, .. } => {
                validate_param_key(key, rule_id)?;
                if !value.is_finite() {
                    return Err(RoutingPolicyError::InvalidNumericThreshold {
                        rule_id: rule_id.to_owned(),
                        value: *value,
                    });
                }
                Ok(())
            }
        }
    }

    fn collect_sla_tiers<'a>(&'a self, out: &mut BTreeSet<&'a str>) {
        match self {
            Self::SlaTierEq { value } => {
                out.insert(value.as_str());
            }
            Self::SlaTierIn { values } => {
                for v in values {
                    out.insert(v.as_str());
                }
            }
            Self::All { predicates } | Self::Any { predicates } => {
                for child in predicates {
                    child.collect_sla_tiers(out);
                }
            }
            Self::Not { predicate } => predicate.collect_sla_tiers(out),
            _ => {}
        }
    }
}

/// Parameterized Global Router cost function weights and thresholds.
///
/// Controls how the Global Router scores candidate physical pools and decides
/// when to preserve sticky sessions or spill over under load.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct CostFunctionConfig {
    /// Weight on active request-slot utilization (`in_flight / max_concurrency`).
    #[serde(default = "default_load_weight")]
    pub load_weight: f64,
    /// Weight on KV cache block utilization (`used_kv_blocks / total_kv_blocks`).
    #[serde(default = "default_kv_utilization_weight")]
    pub kv_utilization_weight: f64,
    /// Weight on active/queued prefill token pressure.
    #[serde(default = "default_prefill_queue_weight")]
    pub prefill_queue_weight: f64,
    /// Weight on cross-region network RTT penalty (cost per millisecond).
    #[serde(default = "default_region_rtt_weight")]
    pub region_rtt_weight: f64,
    /// Cost reduction granted to a pool holding the request's sticky session or
    /// prefix locality.
    #[serde(default = "default_session_affinity_bonus")]
    pub session_affinity_bonus: f64,
    /// Spare-capacity multiplier required before migrating a sticky session to
    /// another pool (matches `AffinitySelector`'s `headroom_factor`; must be `>= 1.0`).
    #[serde(default = "default_headroom_factor")]
    pub headroom_factor: f64,
    /// Utilization threshold (`0.0..=1.0`) above which traffic may spill over
    /// to configured `spillover_virtual_pools`.
    #[serde(default = "default_spillover_threshold")]
    pub spillover_threshold: f64,
}

fn default_load_weight() -> f64 {
    1.0
}

fn default_kv_utilization_weight() -> f64 {
    1.0
}

fn default_prefill_queue_weight() -> f64 {
    0.5
}

fn default_region_rtt_weight() -> f64 {
    0.01
}

fn default_session_affinity_bonus() -> f64 {
    0.25
}

fn default_headroom_factor() -> f64 {
    2.0
}

fn default_spillover_threshold() -> f64 {
    0.85
}

impl Default for CostFunctionConfig {
    fn default() -> Self {
        Self {
            load_weight: default_load_weight(),
            kv_utilization_weight: default_kv_utilization_weight(),
            prefill_queue_weight: default_prefill_queue_weight(),
            region_rtt_weight: default_region_rtt_weight(),
            session_affinity_bonus: default_session_affinity_bonus(),
            headroom_factor: default_headroom_factor(),
            spillover_threshold: default_spillover_threshold(),
        }
    }
}

impl CostFunctionConfig {
    pub fn validate(&self) -> Result<(), RoutingPolicyError> {
        for (field, value) in [
            ("load_weight", self.load_weight),
            ("kv_utilization_weight", self.kv_utilization_weight),
            ("prefill_queue_weight", self.prefill_queue_weight),
            ("region_rtt_weight", self.region_rtt_weight),
            ("session_affinity_bonus", self.session_affinity_bonus),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(RoutingPolicyError::InvalidCostFunction {
                    field,
                    reason: "must be finite and >= 0.0",
                });
            }
        }
        if !self.headroom_factor.is_finite() || self.headroom_factor < 1.0 {
            return Err(RoutingPolicyError::InvalidCostFunction {
                field: "headroom_factor",
                reason: "must be finite and >= 1.0",
            });
        }
        if !self.spillover_threshold.is_finite() || !(0.0..=1.0).contains(&self.spillover_threshold)
        {
            return Err(RoutingPolicyError::InvalidCostFunction {
                field: "spillover_threshold",
                reason: "must be finite and within [0.0, 1.0]",
            });
        }
        Ok(())
    }
}

/// One prioritized arrival-time routing rule inside a [`RoutingPolicy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RoutingRule {
    /// Unique identifier for this rule (used in audit reports and trajectories).
    pub id: String,
    /// Optional human-readable rationale for the rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Arrival-time-only predicate determining whether this rule matches.
    pub predicate: Predicate,
    /// Primary logical virtual pool for matching requests.
    pub target_virtual_pool: VirtualPoolId,
    /// Optional ordered spillover virtual pools when `target_virtual_pool` is
    /// saturated or unavailable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spillover_virtual_pools: Vec<VirtualPoolId>,
    /// Optional cost function override for requests matched by this rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_function_override: Option<CostFunctionConfig>,
}

/// Arrival-time-only routing policy covering 100% of traffic via ordered rules
/// plus a mandatory fallback virtual pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RoutingPolicy {
    /// Named static organization lists referenced by [`Predicate::OrgInList`].
    ///
    /// Historical per-org behavioral priors (e.g., heavy reasoning or agentic
    /// tenants) are baked into these static lists at planning time so runtime
    /// evaluation inspects only arrival-time `org_id`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub org_lists: BTreeMap<String, BTreeSet<String>>,
    /// Named static application lists referenced by [`Predicate::AppInList`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub app_lists: BTreeMap<String, BTreeSet<String>>,
    /// Ordered routing rules; the first matching rule wins.
    #[serde(default)]
    pub rules: Vec<RoutingRule>,
    /// Mandatory fallback virtual pool guaranteeing 100% traffic coverage for
    /// requests that match no explicit rule.
    pub fallback_virtual_pool: VirtualPoolId,
    /// Optional ordered spillover virtual pools for the fallback target.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_spillover_virtual_pools: Vec<VirtualPoolId>,
    /// Default Global Router cost function configuration when a matched rule
    /// does not specify `cost_function_override`.
    #[serde(default)]
    pub default_cost_function: CostFunctionConfig,
}

/// Zero-allocation borrowed routing result returned by [`RoutingPolicy::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutingMatch<'a> {
    /// ID of the first matching rule, or `None` when routed via fallback.
    pub matched_rule_id: Option<&'a str>,
    /// `true` when no explicit rule matched and `fallback_virtual_pool` was selected.
    pub used_fallback: bool,
    /// Selected primary logical virtual pool.
    pub target_virtual_pool: &'a VirtualPoolId,
    /// Ordered spillover virtual pools for this decision.
    pub spillover_virtual_pools: &'a [VirtualPoolId],
    /// Effective Global Router cost function configuration for this decision.
    pub cost_function: &'a CostFunctionConfig,
}

impl RoutingMatch<'_> {
    /// Converts this borrowed match into an owned [`RoutingDecision`].
    pub fn to_owned_decision(&self) -> RoutingDecision {
        RoutingDecision {
            matched_rule_id: self.matched_rule_id.map(str::to_owned),
            used_fallback: self.used_fallback,
            target_virtual_pool: self.target_virtual_pool.clone(),
            spillover_virtual_pools: self.spillover_virtual_pools.to_vec(),
            cost_function: self.cost_function.clone(),
        }
    }
}

/// Owned routing decision for serialization, logging, or simulation records.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RoutingDecision {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_rule_id: Option<String>,
    pub used_fallback: bool,
    pub target_virtual_pool: VirtualPoolId,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spillover_virtual_pools: Vec<VirtualPoolId>,
    pub cost_function: CostFunctionConfig,
}

impl RoutingPolicy {
    /// Evaluates this policy against an arrival-time [`ArrivalContext`].
    ///
    /// Always returns a valid [`RoutingMatch`] because `fallback_virtual_pool`
    /// is mandatory (100% traffic coverage).
    pub fn evaluate<'a>(&'a self, ctx: &ArrivalContext) -> RoutingMatch<'a> {
        for rule in &self.rules {
            if rule
                .predicate
                .evaluate(ctx, &self.org_lists, &self.app_lists)
            {
                return RoutingMatch {
                    matched_rule_id: Some(rule.id.as_str()),
                    used_fallback: false,
                    target_virtual_pool: &rule.target_virtual_pool,
                    spillover_virtual_pools: rule.spillover_virtual_pools.as_slice(),
                    cost_function: rule
                        .cost_function_override
                        .as_ref()
                        .unwrap_or(&self.default_cost_function),
                };
            }
        }
        RoutingMatch {
            matched_rule_id: None,
            used_fallback: true,
            target_virtual_pool: &self.fallback_virtual_pool,
            spillover_virtual_pools: self.fallback_spillover_virtual_pools.as_slice(),
            cost_function: &self.default_cost_function,
        }
    }

    /// Returns every [`VirtualPoolId`] referenced as a primary target, fallback,
    /// or spillover pool in this policy.
    pub fn referenced_virtual_pools(&self) -> BTreeSet<&VirtualPoolId> {
        let mut pools = BTreeSet::new();
        pools.insert(&self.fallback_virtual_pool);
        for pool in &self.fallback_spillover_virtual_pools {
            pools.insert(pool);
        }
        for rule in &self.rules {
            pools.insert(&rule.target_virtual_pool);
            for pool in &rule.spillover_virtual_pools {
                pools.insert(pool);
            }
        }
        pools
    }

    /// Returns every SLA tier name explicitly referenced by `SlaTierEq` or
    /// `SlaTierIn` predicates in this policy.
    pub fn referenced_sla_tiers(&self) -> BTreeSet<&str> {
        let mut tiers = BTreeSet::new();
        for rule in &self.rules {
            rule.predicate.collect_sla_tiers(&mut tiers);
        }
        tiers
    }

    /// Validates internal invariants of this routing policy.
    pub fn validate(&self) -> Result<(), RoutingPolicyError> {
        self.default_cost_function.validate()?;
        validate_named_lists(&self.org_lists, "org_lists")?;
        validate_named_lists(&self.app_lists, "app_lists")?;
        validate_spillover_chain(
            "<fallback>",
            &self.fallback_virtual_pool,
            &self.fallback_spillover_virtual_pools,
        )?;

        let mut seen_rule_ids = BTreeSet::new();
        for rule in &self.rules {
            if rule.id.is_empty()
                || rule.id.trim() != rule.id
                || rule.id.chars().any(char::is_control)
            {
                return Err(RoutingPolicyError::InvalidRuleId {
                    rule_id: rule.id.clone(),
                });
            }
            if !seen_rule_ids.insert(rule.id.as_str()) {
                return Err(RoutingPolicyError::DuplicateRuleId {
                    rule_id: rule.id.clone(),
                });
            }
            rule.predicate
                .validate(&rule.id, &self.org_lists, &self.app_lists)?;
            validate_spillover_chain(
                &rule.id,
                &rule.target_virtual_pool,
                &rule.spillover_virtual_pools,
            )?;
            if let Some(cost_fn) = &rule.cost_function_override {
                cost_fn.validate()?;
            }
        }
        Ok(())
    }

    /// Validates this policy and verifies that every referenced virtual pool
    /// (primary targets, fallback, and spillovers) exists in `known_pools`.
    pub fn validate_against_virtual_pools(
        &self,
        known_pools: &BTreeSet<VirtualPoolId>,
    ) -> Result<(), RoutingPolicyError> {
        self.validate()?;
        for pool in self.referenced_virtual_pools() {
            if !known_pools.contains(pool) {
                return Err(RoutingPolicyError::UnknownVirtualPool {
                    virtual_pool_id: pool.clone(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum RoutingPolicyError {
    #[error(
        "invalid rule id `{rule_id}`: must be non-empty without surrounding whitespace or control characters"
    )]
    InvalidRuleId { rule_id: String },

    #[error("duplicate routing rule id `{rule_id}`")]
    DuplicateRuleId { rule_id: String },

    #[error("rule `{rule_id}` predicate exceeds maximum nesting depth of {max_depth}")]
    PredicateTooDeep { rule_id: String, max_depth: usize },

    #[error("rule `{rule_id}` contains an empty `all`/`any` predicate combinator")]
    EmptyCombinator { rule_id: String },

    #[error("rule `{rule_id}` contains an empty set predicate")]
    EmptyPredicateSet { rule_id: String },

    #[error(
        "rule `{rule_id}` has invalid `{field}` label: must be non-empty without surrounding whitespace or control characters"
    )]
    InvalidPredicateLabel {
        rule_id: String,
        field: &'static str,
    },

    #[error("rule `{rule_id}` references unknown org list `{list}`")]
    UnknownOrgList { rule_id: String, list: String },

    #[error("rule `{rule_id}` references unknown app list `{list}`")]
    UnknownAppList { rule_id: String, list: String },

    #[error("rule `{rule_id}` prefix_reuse threshold {value} must be finite and within [0.0, 1.0]")]
    InvalidPrefixReuseThreshold { rule_id: String, value: f64 },

    #[error("rule `{rule_id}` numeric threshold {value} must be finite")]
    InvalidNumericThreshold { rule_id: String, value: f64 },

    #[error(
        "rule `{rule_id}` references forbidden post-generation parameter `{key}`; \
         routing predicates may only inspect arrival-time observables"
    )]
    ForbiddenPostGenerationParam { rule_id: String, key: String },

    #[error("named list `{list}` in `{collection}` is invalid: {reason}")]
    InvalidNamedList {
        collection: &'static str,
        list: String,
        reason: &'static str,
    },

    #[error("invalid cost function field `{field}`: {reason}")]
    InvalidCostFunction {
        field: &'static str,
        reason: &'static str,
    },

    #[error(
        "invalid spillover chain for rule `{rule_id}`: spillover pool `{pool}` duplicates primary or earlier spillover target"
    )]
    DuplicateSpilloverPool {
        rule_id: String,
        pool: VirtualPoolId,
    },

    #[error("routing policy references unknown virtual pool `{virtual_pool_id}`")]
    UnknownVirtualPool { virtual_pool_id: VirtualPoolId },
}

fn validate_non_empty_label(
    value: &str,
    rule_id: &str,
    field: &'static str,
) -> Result<(), RoutingPolicyError> {
    if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        return Err(RoutingPolicyError::InvalidPredicateLabel {
            rule_id: rule_id.to_owned(),
            field,
        });
    }
    Ok(())
}

fn validate_param_key(key: &str, rule_id: &str) -> Result<(), RoutingPolicyError> {
    validate_non_empty_label(key, rule_id, "key")?;
    let lowered = key.to_ascii_lowercase();
    if FORBIDDEN_POST_GENERATION_KEYS.contains(&lowered.as_str()) {
        return Err(RoutingPolicyError::ForbiddenPostGenerationParam {
            rule_id: rule_id.to_owned(),
            key: key.to_owned(),
        });
    }
    Ok(())
}

fn validate_named_lists(
    lists: &BTreeMap<String, BTreeSet<String>>,
    collection: &'static str,
) -> Result<(), RoutingPolicyError> {
    for (name, members) in lists {
        if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
            return Err(RoutingPolicyError::InvalidNamedList {
                collection,
                list: name.clone(),
                reason: "list name must be non-empty without surrounding whitespace or control characters",
            });
        }
        if members.is_empty() {
            return Err(RoutingPolicyError::InvalidNamedList {
                collection,
                list: name.clone(),
                reason: "list must contain at least one member",
            });
        }
        for member in members {
            if member.is_empty() || member.trim() != member || member.chars().any(char::is_control)
            {
                return Err(RoutingPolicyError::InvalidNamedList {
                    collection,
                    list: name.clone(),
                    reason: "list members must be non-empty without surrounding whitespace or control characters",
                });
            }
        }
    }
    Ok(())
}

fn validate_spillover_chain(
    rule_id: &str,
    primary: &VirtualPoolId,
    spillovers: &[VirtualPoolId],
) -> Result<(), RoutingPolicyError> {
    let mut seen = BTreeSet::new();
    seen.insert(primary);
    for pool in spillovers {
        if !seen.insert(pool) {
            return Err(RoutingPolicyError::DuplicateSpilloverPool {
                rule_id: rule_id.to_owned(),
                pool: pool.clone(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(id: &str) -> VirtualPoolId {
        VirtualPoolId::new(id).unwrap()
    }

    fn sample_policy() -> RoutingPolicy {
        RoutingPolicy {
            org_lists: BTreeMap::from([(
                "heavy_reasoning_orgs".to_owned(),
                BTreeSet::from(["org-research".to_owned(), "org-synth".to_owned()]),
            )]),
            app_lists: BTreeMap::from([(
                "agentic_apps".to_owned(),
                BTreeSet::from(["code-agent".to_owned()]),
            )]),
            rules: vec![
                RoutingRule {
                    id: "agentic-sticky".to_owned(),
                    description: Some("Isolate multi-turn agentic KV-heavy traffic".to_owned()),
                    predicate: Predicate::Any {
                        predicates: vec![
                            Predicate::AppInList {
                                list: "agentic_apps".to_owned(),
                            },
                            Predicate::All {
                                predicates: vec![
                                    Predicate::HasSession { value: true },
                                    Predicate::PrefixReuse {
                                        cmp: NumericOp::Ge,
                                        value: 0.4,
                                    },
                                ],
                            },
                        ],
                    },
                    target_virtual_pool: vp("agentic-kv"),
                    spillover_virtual_pools: vec![vp("general-fallback")],
                    cost_function_override: Some(CostFunctionConfig {
                        session_affinity_bonus: 0.6,
                        headroom_factor: 2.5,
                        ..CostFunctionConfig::default()
                    }),
                },
                RoutingRule {
                    id: "reasoning-orgs".to_owned(),
                    description: Some(
                        "Route heavy reasoning org priors and high reasoning_effort".to_owned(),
                    ),
                    predicate: Predicate::Any {
                        predicates: vec![
                            Predicate::OrgInList {
                                list: "heavy_reasoning_orgs".to_owned(),
                            },
                            Predicate::ParamEq {
                                key: "reasoning_effort".to_owned(),
                                value: ParamValue::String("high".to_owned()),
                            },
                        ],
                    },
                    target_virtual_pool: vp("reasoning-disagg"),
                    spillover_virtual_pools: vec![],
                    cost_function_override: None,
                },
                RoutingRule {
                    id: "realtime-short-prompt".to_owned(),
                    description: None,
                    predicate: Predicate::All {
                        predicates: vec![
                            Predicate::SlaTierEq {
                                value: "realtime".to_owned(),
                            },
                            Predicate::InputTokens {
                                cmp: NumericOp::Le,
                                value: 4096,
                            },
                            Predicate::StreamEq { value: true },
                        ],
                    },
                    target_virtual_pool: vp("fast-interactive"),
                    spillover_virtual_pools: vec![vp("general-fallback")],
                    cost_function_override: None,
                },
            ],
            fallback_virtual_pool: vp("general-fallback"),
            fallback_spillover_virtual_pools: vec![],
            default_cost_function: CostFunctionConfig::default(),
        }
    }

    #[test]
    fn evaluates_arrival_predicates_and_guarantees_fallback_coverage() {
        let policy = sample_policy();
        policy.validate().unwrap();

        // Matches agentic rule via app list.
        let agentic_ctx = ArrivalContext {
            app_id: Some("code-agent".to_owned()),
            input_tokens: Some(12000),
            ..Default::default()
        };
        let decision = policy.evaluate(&agentic_ctx);
        assert_eq!(decision.matched_rule_id, Some("agentic-sticky"));
        assert!(!decision.used_fallback);
        assert_eq!(decision.target_virtual_pool.as_str(), "agentic-kv");
        assert_eq!(decision.cost_function.session_affinity_bonus, 0.6);

        // Matches agentic rule via session + prefix_reuse.
        let session_ctx = ArrivalContext {
            has_session: true,
            prefix_reuse: Some(0.75),
            ..Default::default()
        };
        assert_eq!(
            policy.evaluate(&session_ctx).target_virtual_pool.as_str(),
            "agentic-kv"
        );

        // Matches reasoning rule via static org prior list.
        let reasoning_org_ctx = ArrivalContext {
            org_id: Some("org-research".to_owned()),
            ..Default::default()
        };
        assert_eq!(
            policy
                .evaluate(&reasoning_org_ctx)
                .target_virtual_pool
                .as_str(),
            "reasoning-disagg"
        );

        // Matches reasoning rule via arrival-time request parameter.
        let reasoning_param_ctx = ArrivalContext {
            request_params: BTreeMap::from([(
                "reasoning_effort".to_owned(),
                ParamValue::String("high".to_owned()),
            )]),
            ..Default::default()
        };
        assert_eq!(
            policy
                .evaluate(&reasoning_param_ctx)
                .target_virtual_pool
                .as_str(),
            "reasoning-disagg"
        );

        // Matches realtime rule.
        let realtime_ctx = ArrivalContext {
            sla_tier: Some("realtime".to_owned()),
            input_tokens: Some(1024),
            stream: Some(true),
            ..Default::default()
        };
        assert_eq!(
            policy.evaluate(&realtime_ctx).target_virtual_pool.as_str(),
            "fast-interactive"
        );

        // Unmatched request always falls back (100% coverage).
        let unmatched = ArrivalContext::default();
        let fallback = policy.evaluate(&unmatched);
        assert!(fallback.used_fallback);
        assert_eq!(fallback.matched_rule_id, None);
        assert_eq!(fallback.target_virtual_pool.as_str(), "general-fallback");
    }

    #[test]
    fn rejects_forbidden_post_generation_param_keys() {
        for forbidden in [
            "output_tokens",
            "reasoning_tokens",
            "realized_ttft_ms",
            "TPOT_MS",
        ] {
            let mut policy = sample_policy();
            policy.rules.push(RoutingRule {
                id: "leaky-rule".to_owned(),
                description: None,
                predicate: Predicate::ParamNumeric {
                    key: forbidden.to_owned(),
                    cmp: NumericOp::Gt,
                    value: 500.0,
                },
                target_virtual_pool: vp("reasoning-disagg"),
                spillover_virtual_pools: vec![],
                cost_function_override: None,
            });
            assert!(
                matches!(
                    policy.validate(),
                    Err(RoutingPolicyError::ForbiddenPostGenerationParam { .. })
                ),
                "expected rejection for key {forbidden}"
            );
        }
    }

    #[test]
    fn validates_known_virtual_pools_and_rejects_bad_policy() {
        let policy = sample_policy();
        let known = BTreeSet::from([
            vp("agentic-kv"),
            vp("reasoning-disagg"),
            vp("fast-interactive"),
            vp("general-fallback"),
        ]);
        policy.validate_against_virtual_pools(&known).unwrap();

        // Missing fallback pool in known set.
        let missing = BTreeSet::from([
            vp("agentic-kv"),
            vp("reasoning-disagg"),
            vp("fast-interactive"),
        ]);
        assert!(matches!(
            policy.validate_against_virtual_pools(&missing),
            Err(RoutingPolicyError::UnknownVirtualPool { .. })
        ));

        // Duplicate spillover target.
        let mut dup_spill = sample_policy();
        dup_spill.rules[0].spillover_virtual_pools = vec![vp("agentic-kv")];
        assert!(matches!(
            dup_spill.validate(),
            Err(RoutingPolicyError::DuplicateSpilloverPool { .. })
        ));

        // Unknown org list reference.
        let mut unknown_list = sample_policy();
        unknown_list.rules[1].predicate = Predicate::OrgInList {
            list: "nonexistent".to_owned(),
        };
        assert!(matches!(
            unknown_list.validate(),
            Err(RoutingPolicyError::UnknownOrgList { .. })
        ));

        // Invalid cost function headroom factor < 1.0.
        let mut bad_cost = sample_policy();
        bad_cost.default_cost_function.headroom_factor = 0.5;
        assert!(matches!(
            bad_cost.validate(),
            Err(RoutingPolicyError::InvalidCostFunction {
                field: "headroom_factor",
                ..
            })
        ));
    }

    #[test]
    fn serde_round_trip_preserves_policy() {
        let policy = sample_policy();
        let json = serde_json::to_string(&policy).unwrap();
        let decoded: RoutingPolicy = serde_json::from_str(&json).unwrap();
        assert_eq!(policy, decoded);
    }

    #[test]
    fn evaluates_all_predicate_variants_and_numeric_ops() {
        let org_lists =
            BTreeMap::from([("vip".to_owned(), BTreeSet::from(["org-vip".to_owned()]))]);
        let app_lists =
            BTreeMap::from([("agents".to_owned(), BTreeSet::from(["agent-1".to_owned()]))]);
        let ctx = ArrivalContext {
            model: Some("meta-llama/Llama-3.3-70B-Instruct".to_owned()),
            org_id: Some("org-vip".to_owned()),
            app_id: Some("agent-1".to_owned()),
            region: Some("us-east-2".to_owned()),
            sla_tier: Some("realtime".to_owned()),
            input_tokens: Some(2048),
            max_tokens: Some(512),
            stream: Some(true),
            has_session: true,
            prefix_reuse: Some(0.5),
            estimated_prompt_tokens: None,
            prompt_cache_key: None,
            request_params: BTreeMap::from([
                ("temperature".to_owned(), ParamValue::Float(0.2)),
                ("n".to_owned(), ParamValue::Int(2)),
                ("parallel_tool_calls".to_owned(), ParamValue::Bool(true)),
                (
                    "reasoning_effort".to_owned(),
                    ParamValue::String("medium".to_owned()),
                ),
            ]),
        };

        let cases = [
            (Predicate::Always, true),
            (
                Predicate::Not {
                    predicate: Box::new(Predicate::Always),
                },
                false,
            ),
            (
                Predicate::ModelEq {
                    value: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                },
                true,
            ),
            (
                Predicate::OrgEq {
                    value: "org-vip".to_owned(),
                },
                true,
            ),
            (
                Predicate::OrgIn {
                    values: BTreeSet::from(["org-vip".to_owned()]),
                },
                true,
            ),
            (
                Predicate::OrgInList {
                    list: "vip".to_owned(),
                },
                true,
            ),
            (
                Predicate::AppEq {
                    value: "agent-1".to_owned(),
                },
                true,
            ),
            (
                Predicate::AppIn {
                    values: BTreeSet::from(["agent-1".to_owned()]),
                },
                true,
            ),
            (
                Predicate::AppInList {
                    list: "agents".to_owned(),
                },
                true,
            ),
            (
                Predicate::RegionEq {
                    value: "us-east-2".to_owned(),
                },
                true,
            ),
            (
                Predicate::RegionIn {
                    values: BTreeSet::from(["us-east-2".to_owned(), "us-west-2".to_owned()]),
                },
                true,
            ),
            (
                Predicate::SlaTierIn {
                    values: BTreeSet::from(["realtime".to_owned()]),
                },
                true,
            ),
            (
                Predicate::InputTokens {
                    cmp: NumericOp::Eq,
                    value: 2048,
                },
                true,
            ),
            (
                Predicate::InputTokens {
                    cmp: NumericOp::Lt,
                    value: 2048,
                },
                false,
            ),
            (
                Predicate::MaxTokens {
                    cmp: NumericOp::Ge,
                    value: 512,
                },
                true,
            ),
            (
                Predicate::MaxTokens {
                    cmp: NumericOp::Gt,
                    value: 512,
                },
                false,
            ),
            (Predicate::StreamEq { value: true }, true),
            (Predicate::HasSession { value: true }, true),
            (
                Predicate::PrefixReuse {
                    cmp: NumericOp::Eq,
                    value: 0.5,
                },
                true,
            ),
            (
                Predicate::ParamExists {
                    key: "temperature".to_owned(),
                },
                true,
            ),
            (
                Predicate::ParamEq {
                    key: "parallel_tool_calls".to_owned(),
                    value: ParamValue::Bool(true),
                },
                true,
            ),
            (
                Predicate::ParamEq {
                    key: "n".to_owned(),
                    value: ParamValue::Float(2.0),
                },
                true,
            ),
            (
                Predicate::ParamIn {
                    key: "reasoning_effort".to_owned(),
                    values: BTreeSet::from(["medium".to_owned(), "high".to_owned()]),
                },
                true,
            ),
            (
                Predicate::ParamNumeric {
                    key: "temperature".to_owned(),
                    cmp: NumericOp::Le,
                    value: 0.5,
                },
                true,
            ),
        ];

        for (predicate, expected) in cases {
            predicate.validate("test", &org_lists, &app_lists).unwrap();
            assert_eq!(
                predicate.evaluate(&ctx, &org_lists, &app_lists),
                expected,
                "predicate mismatch: {predicate:?}"
            );
        }
    }

    #[test]
    fn rejects_deep_predicates_empty_combinators_and_duplicate_rule_ids() {
        // Exceeding MAX_PREDICATE_DEPTH fails validation.
        let mut pred = Predicate::Always;
        for _ in 0..=MAX_PREDICATE_DEPTH {
            pred = Predicate::Not {
                predicate: Box::new(pred),
            };
        }
        let mut deep_policy = sample_policy();
        deep_policy.rules[0].predicate = pred;
        assert!(matches!(
            deep_policy.validate(),
            Err(RoutingPolicyError::PredicateTooDeep { .. })
        ));

        // Empty All combinator fails validation.
        let mut empty_all = sample_policy();
        empty_all.rules[0].predicate = Predicate::All { predicates: vec![] };
        assert!(matches!(
            empty_all.validate(),
            Err(RoutingPolicyError::EmptyCombinator { .. })
        ));

        // Duplicate rule IDs fail validation.
        let mut dup_id = sample_policy();
        dup_id.rules[1].id = dup_id.rules[0].id.clone();
        assert!(matches!(
            dup_id.validate(),
            Err(RoutingPolicyError::DuplicateRuleId { .. })
        ));

        // Invalid prefix_reuse threshold (> 1.0) fails validation.
        let mut bad_prefix = sample_policy();
        bad_prefix.rules[0].predicate = Predicate::PrefixReuse {
            cmp: NumericOp::Ge,
            value: 1.5,
        };
        assert!(matches!(
            bad_prefix.validate(),
            Err(RoutingPolicyError::InvalidPrefixReuseThreshold { .. })
        ));
    }
}
