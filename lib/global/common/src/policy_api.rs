// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned routing policy documents, optimistic CAS API contracts, and
//! per-replica convergence status for Global Discovery Service (GDS) and
//! Global Router replicas.
//!
//! GDS serves the active runtime policy via:
//! - `GET /routing-policy` -> [`RoutingPolicyResponse`]
//! - `PUT /routing-policy` ([`PutRoutingPolicyRequest`]) -> [`RoutingPolicyResponse`]
//!   (or HTTP 409 with [`PolicyCasConflict`] on version mismatch)

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::replicas::RouterReplicaId;
use crate::routing_policy::{
    CostFunctionConfig, NumericOp, ParamValue, Predicate, RoutingPolicy, RoutingPolicyError,
};
use crate::selector_expr::{SelectionMode, SelectorError, SelectorPolicy};
use crate::virtual_pool::{
    RolloutPhase, VirtualPoolBinding, VirtualPoolBindingError, VirtualPoolId,
    validate_virtual_pool_bindings,
};

/// Monotonically increasing optimistic-concurrency version of the active
/// routing policy stored in GDS.
///
/// Version `0` ([`PolicyVersion::INITIAL`]) represents the absence of any
/// committed policy.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct PolicyVersion(pub u64);

impl PolicyVersion {
    /// Sentinel version prior to the first committed policy.
    pub const INITIAL: Self = Self(0);

    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns the next monotonic version, or `None` on `u64::MAX` overflow.
    pub const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

impl fmt::Display for PolicyVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Complete active runtime routing policy artifact stored in GDS and watched by
/// every Global Router replica.
///
/// Bundling `policy` and `virtual_pool_bindings` into a single document ensures
/// that routing rule changes and canary/drain weight transitions swap atomically
/// under one CAS [`PolicyVersion`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RoutingPolicyDocument {
    /// Arrival-time-only routing rules, fallback pool, and cost functions.
    pub policy: RoutingPolicy,
    /// Logical `virtual_pool_id` -> physical DGD bindings covering every
    /// virtual pool referenced by `policy`.
    #[serde(default)]
    pub virtual_pool_bindings: Vec<VirtualPoolBinding>,
    /// Optional unified Selector Expression Language ("ASL") policy.
    ///
    /// When present, Global Routers compile and evaluate this selector across
    /// candidate physical pools instead of the legacy rule-list path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector_policy: Option<SelectorPolicy>,
}

impl RoutingPolicyDocument {
    /// Validates the policy, all virtual pool bindings, any optional ASL
    /// [`SelectorPolicy`], and verifies that every virtual pool referenced by
    /// `policy` (including fallback and spillovers) and `selector_policy` has
    /// valid physical DGD bindings.
    pub fn validate(&self) -> Result<(), RoutingPolicyDocumentError> {
        self.policy.validate()?;
        validate_virtual_pool_bindings(&self.virtual_pool_bindings)?;

        let bound_pools: BTreeSet<&VirtualPoolId> = self
            .virtual_pool_bindings
            .iter()
            .map(|b| &b.virtual_pool_id)
            .collect();

        for referenced in self.policy.referenced_virtual_pools() {
            if !bound_pools.contains(referenced) {
                return Err(RoutingPolicyDocumentError::UnboundVirtualPool {
                    virtual_pool_id: referenced.clone(),
                });
            }
        }

        if let Some(selector) = &self.selector_policy {
            let compiled = selector.compile()?;
            compiled.validate_against_virtual_pools(
                self.virtual_pool_bindings
                    .iter()
                    .map(|b| b.virtual_pool_id.as_str()),
            )?;
        }
        Ok(())
    }

    /// Returns all bindings for a given `virtual_pool_id`.
    pub fn bindings_for<'a>(
        &'a self,
        virtual_pool_id: &VirtualPoolId,
    ) -> impl Iterator<Item = &'a VirtualPoolBinding> {
        self.virtual_pool_bindings
            .iter()
            .filter(move |b| &b.virtual_pool_id == virtual_pool_id)
    }

    /// Computes a deterministic BLAKE3 hex digest of this document for
    /// convergence verification and change detection.
    pub fn digest(&self) -> String {
        let mut hasher = blake3::Hasher::new_derive_key("dynamo.global_router.routing_policy.v1");
        hash_policy(&mut hasher, &self.policy);
        hash_u64(&mut hasher, self.virtual_pool_bindings.len() as u64);
        for binding in &self.virtual_pool_bindings {
            hash_str(&mut hasher, binding.virtual_pool_id.as_str());
            hash_str(&mut hasher, binding.physical_pool.cluster_id());
            hash_str(&mut hasher, binding.physical_pool.namespace());
            hash_str(&mut hasher, binding.physical_pool.dgd_name());
            hash_opt_str(&mut hasher, binding.rollout_id.as_ref().map(|r| r.as_str()));
            hash_u8(&mut hasher, phase_tag(binding.phase));
            hash_f64(&mut hasher, binding.weight);
            hash_u8(&mut hasher, u8::from(binding.preserve_sticky_sessions));
        }
        if let Some(selector) = &self.selector_policy {
            hash_u8(&mut hasher, 1);
            hash_selector_policy(&mut hasher, selector);
        }
        format!("policy-v1-{}", hasher.finalize().to_hex())
    }
}

/// `PUT /routing-policy` request body with optimistic CAS version locking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PutRoutingPolicyRequest {
    /// Expected current version in GDS (`PolicyVersion(0)` for initial creation).
    /// GDS rejects the write with HTTP 409 Conflict if the stored version differs.
    pub expected_version: PolicyVersion,
    /// Complete routing policy document to activate.
    pub document: RoutingPolicyDocument,
    /// Optional audit actor label (e.g., planner run ID or operator identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_by: Option<String>,
}

impl PutRoutingPolicyRequest {
    /// Validates the document and optional `updated_by` metadata before write.
    pub fn validate(&self) -> Result<(), RoutingPolicyDocumentError> {
        self.document.validate()?;
        if let Some(actor) = &self.updated_by
            && (actor.is_empty() || actor.trim() != actor || actor.chars().any(char::is_control))
        {
            return Err(RoutingPolicyDocumentError::InvalidUpdatedBy);
        }
        Ok(())
    }
}

/// `GET /routing-policy` and `PUT /routing-policy` response body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RoutingPolicyResponse {
    /// Committed policy version (`PolicyVersion(0)` when no policy is stored).
    pub version: PolicyVersion,
    /// Active policy document, or `None` when no policy has been published yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<RoutingPolicyDocument>,
    /// Deterministic BLAKE3 digest of `document`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Unix timestamp in milliseconds when this version was committed in GDS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at_ms: Option<u64>,
    /// Optional audit actor label from the commit that produced this version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_by: Option<String>,
}

impl RoutingPolicyResponse {
    /// Constructs an empty response representing a fresh GDS with no committed policy.
    pub fn empty() -> Self {
        Self {
            version: PolicyVersion::INITIAL,
            document: None,
            digest: None,
            updated_at_ms: None,
            updated_by: None,
        }
    }
}

/// Conflict payload returned on HTTP 409 when `PUT /routing-policy` fails its
/// optimistic CAS precondition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Error)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[error(
    "routing policy version conflict: expected {expected_version}, current is {current_version}"
)]
pub struct PolicyCasConflict {
    pub expected_version: PolicyVersion,
    pub current_version: PolicyVersion,
}

/// Policy convergence status reported by one Global Router replica.
///
/// Exposed by a replica's admin status/refresh endpoint and used by the rollout
/// orchestrator alongside GDS `GET /routers` to verify 100% replica convergence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct ReplicaPolicyStatus {
    pub replica: RouterReplicaId,
    /// Policy version currently active in this replica's router state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<PolicyVersion>,
    /// Digest of the active policy document, when loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<String>,
    /// Unix timestamp in milliseconds when `policy_version` was applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applied_at_ms: Option<u64>,
    /// Last policy load/validation error on this replica, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

impl ReplicaPolicyStatus {
    /// Returns `true` when this replica has applied `expected` with no active error.
    pub fn is_converged(&self, expected: PolicyVersion) -> bool {
        self.policy_version == Some(expected) && self.last_error.is_none()
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum RoutingPolicyDocumentError {
    #[error(transparent)]
    Policy(#[from] RoutingPolicyError),

    #[error(transparent)]
    Bindings(#[from] VirtualPoolBindingError),

    #[error(transparent)]
    Selector(#[from] SelectorError),

    #[error("routing policy references virtual pool `{virtual_pool_id}` with no physical bindings")]
    UnboundVirtualPool { virtual_pool_id: VirtualPoolId },

    #[error("updated_by must be non-empty without surrounding whitespace or control characters")]
    InvalidUpdatedBy,
}

fn hash_u8(hasher: &mut blake3::Hasher, value: u8) {
    hasher.update(&[value]);
}

fn hash_u64(hasher: &mut blake3::Hasher, value: u64) {
    hasher.update(&value.to_be_bytes());
}

fn hash_i64(hasher: &mut blake3::Hasher, value: i64) {
    hasher.update(&value.to_be_bytes());
}

fn hash_f64(hasher: &mut blake3::Hasher, value: f64) {
    // Canonicalize -0.0 to +0.0 so equivalent JSON numbers hash identically.
    let canonical = if value == 0.0 { 0.0_f64 } else { value };
    hasher.update(&canonical.to_bits().to_be_bytes());
}

fn hash_str(hasher: &mut blake3::Hasher, value: &str) {
    let bytes = value.as_bytes();
    hash_u64(hasher, bytes.len() as u64);
    hasher.update(bytes);
}

fn hash_opt_str(hasher: &mut blake3::Hasher, value: Option<&str>) {
    match value {
        Some(v) => {
            hash_u8(hasher, 1);
            hash_str(hasher, v);
        }
        None => hash_u8(hasher, 0),
    }
}

fn phase_tag(phase: RolloutPhase) -> u8 {
    match phase {
        RolloutPhase::Active => 1,
        RolloutPhase::Canary => 2,
        RolloutPhase::Draining => 3,
        RolloutPhase::Inactive => 4,
    }
}

fn numeric_op_tag(op: NumericOp) -> u8 {
    match op {
        NumericOp::Lt => 1,
        NumericOp::Le => 2,
        NumericOp::Eq => 3,
        NumericOp::Ge => 4,
        NumericOp::Gt => 5,
    }
}

fn hash_cost_function(hasher: &mut blake3::Hasher, cfg: &CostFunctionConfig) {
    hash_f64(hasher, cfg.load_weight);
    hash_f64(hasher, cfg.kv_utilization_weight);
    hash_f64(hasher, cfg.prefill_queue_weight);
    hash_f64(hasher, cfg.region_rtt_weight);
    hash_f64(hasher, cfg.session_affinity_bonus);
    hash_f64(hasher, cfg.headroom_factor);
    hash_f64(hasher, cfg.spillover_threshold);
}

fn hash_param_value(hasher: &mut blake3::Hasher, val: &ParamValue) {
    match val {
        ParamValue::Bool(b) => {
            hash_u8(hasher, 1);
            hash_u8(hasher, u8::from(*b));
        }
        ParamValue::Int(i) => {
            hash_u8(hasher, 2);
            hash_i64(hasher, *i);
        }
        ParamValue::Float(f) => {
            hash_u8(hasher, 3);
            hash_f64(hasher, *f);
        }
        ParamValue::String(s) => {
            hash_u8(hasher, 4);
            hash_str(hasher, s);
        }
    }
}

fn hash_predicate(hasher: &mut blake3::Hasher, pred: &Predicate) {
    match pred {
        Predicate::Always => hash_u8(hasher, 0),
        Predicate::All { predicates } => {
            hash_u8(hasher, 1);
            hash_u64(hasher, predicates.len() as u64);
            for p in predicates {
                hash_predicate(hasher, p);
            }
        }
        Predicate::Any { predicates } => {
            hash_u8(hasher, 2);
            hash_u64(hasher, predicates.len() as u64);
            for p in predicates {
                hash_predicate(hasher, p);
            }
        }
        Predicate::Not { predicate } => {
            hash_u8(hasher, 3);
            hash_predicate(hasher, predicate);
        }
        Predicate::ModelEq { value } => {
            hash_u8(hasher, 4);
            hash_str(hasher, value);
        }
        Predicate::OrgEq { value } => {
            hash_u8(hasher, 5);
            hash_str(hasher, value);
        }
        Predicate::OrgIn { values } => {
            hash_u8(hasher, 6);
            hash_u64(hasher, values.len() as u64);
            for v in values {
                hash_str(hasher, v);
            }
        }
        Predicate::OrgInList { list } => {
            hash_u8(hasher, 7);
            hash_str(hasher, list);
        }
        Predicate::AppEq { value } => {
            hash_u8(hasher, 8);
            hash_str(hasher, value);
        }
        Predicate::AppIn { values } => {
            hash_u8(hasher, 9);
            hash_u64(hasher, values.len() as u64);
            for v in values {
                hash_str(hasher, v);
            }
        }
        Predicate::AppInList { list } => {
            hash_u8(hasher, 10);
            hash_str(hasher, list);
        }
        Predicate::RegionEq { value } => {
            hash_u8(hasher, 11);
            hash_str(hasher, value);
        }
        Predicate::RegionIn { values } => {
            hash_u8(hasher, 12);
            hash_u64(hasher, values.len() as u64);
            for v in values {
                hash_str(hasher, v);
            }
        }
        Predicate::SlaTierEq { value } => {
            hash_u8(hasher, 13);
            hash_str(hasher, value);
        }
        Predicate::SlaTierIn { values } => {
            hash_u8(hasher, 14);
            hash_u64(hasher, values.len() as u64);
            for v in values {
                hash_str(hasher, v);
            }
        }
        Predicate::InputTokens { cmp, value } => {
            hash_u8(hasher, 15);
            hash_u8(hasher, numeric_op_tag(*cmp));
            hash_u64(hasher, *value);
        }
        Predicate::MaxTokens { cmp, value } => {
            hash_u8(hasher, 16);
            hash_u8(hasher, numeric_op_tag(*cmp));
            hash_u64(hasher, *value);
        }
        Predicate::StreamEq { value } => {
            hash_u8(hasher, 17);
            hash_u8(hasher, u8::from(*value));
        }
        Predicate::HasSession { value } => {
            hash_u8(hasher, 18);
            hash_u8(hasher, u8::from(*value));
        }
        Predicate::PrefixReuse { cmp, value } => {
            hash_u8(hasher, 19);
            hash_u8(hasher, numeric_op_tag(*cmp));
            hash_f64(hasher, *value);
        }
        Predicate::ParamExists { key } => {
            hash_u8(hasher, 20);
            hash_str(hasher, key);
        }
        Predicate::ParamEq { key, value } => {
            hash_u8(hasher, 21);
            hash_str(hasher, key);
            hash_param_value(hasher, value);
        }
        Predicate::ParamIn { key, values } => {
            hash_u8(hasher, 22);
            hash_str(hasher, key);
            hash_u64(hasher, values.len() as u64);
            for v in values {
                hash_str(hasher, v);
            }
        }
        Predicate::ParamNumeric { key, cmp, value } => {
            hash_u8(hasher, 23);
            hash_str(hasher, key);
            hash_u8(hasher, numeric_op_tag(*cmp));
            hash_f64(hasher, *value);
        }
    }
}

fn hash_policy(hasher: &mut blake3::Hasher, policy: &RoutingPolicy) {
    hash_u64(hasher, policy.org_lists.len() as u64);
    for (name, members) in &policy.org_lists {
        hash_str(hasher, name);
        hash_u64(hasher, members.len() as u64);
        for member in members {
            hash_str(hasher, member);
        }
    }
    hash_u64(hasher, policy.app_lists.len() as u64);
    for (name, members) in &policy.app_lists {
        hash_str(hasher, name);
        hash_u64(hasher, members.len() as u64);
        for member in members {
            hash_str(hasher, member);
        }
    }
    hash_u64(hasher, policy.rules.len() as u64);
    for rule in &policy.rules {
        hash_str(hasher, &rule.id);
        hash_opt_str(hasher, rule.description.as_deref());
        hash_predicate(hasher, &rule.predicate);
        hash_str(hasher, rule.target_virtual_pool.as_str());
        hash_u64(hasher, rule.spillover_virtual_pools.len() as u64);
        for pool in &rule.spillover_virtual_pools {
            hash_str(hasher, pool.as_str());
        }
        match &rule.cost_function_override {
            Some(cfg) => {
                hash_u8(hasher, 1);
                hash_cost_function(hasher, cfg);
            }
            None => hash_u8(hasher, 0),
        }
    }
    hash_str(hasher, policy.fallback_virtual_pool.as_str());
    hash_u64(hasher, policy.fallback_spillover_virtual_pools.len() as u64);
    for pool in &policy.fallback_spillover_virtual_pools {
        hash_str(hasher, pool.as_str());
    }
    hash_cost_function(hasher, &policy.default_cost_function);
}

fn hash_selector_policy(hasher: &mut blake3::Hasher, selector: &SelectorPolicy) {
    hash_u64(hasher, selector.org_lists.len() as u64);
    for (name, members) in &selector.org_lists {
        hash_str(hasher, name);
        hash_u64(hasher, members.len() as u64);
        for member in members {
            hash_str(hasher, member);
        }
    }
    hash_u64(hasher, selector.app_lists.len() as u64);
    for (name, members) in &selector.app_lists {
        hash_str(hasher, name);
        hash_u64(hasher, members.len() as u64);
        for member in members {
            hash_str(hasher, member);
        }
    }
    hash_str(hasher, &selector.expr);
    match selector.selection {
        SelectionMode::ArgMin => hash_u8(hasher, 1),
        SelectionMode::Softmax { temperature } => {
            hash_u8(hasher, 2);
            hash_f64(hasher, temperature);
        }
        SelectionMode::TopKRandom { k, epsilon } => {
            hash_u8(hasher, 3);
            hash_u64(hasher, k as u64);
            hash_f64(hasher, epsilon);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::pool::PoolKey;
    use crate::routing_policy::RoutingRule;

    use super::*;

    fn sample_document() -> RoutingPolicyDocument {
        let fast = VirtualPoolId::new("fast").unwrap();
        let fallback = VirtualPoolId::new("fallback").unwrap();
        RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: vec![RoutingRule {
                    id: "rt".to_owned(),
                    description: None,
                    predicate: Predicate::SlaTierEq {
                        value: "realtime".to_owned(),
                    },
                    target_virtual_pool: fast.clone(),
                    spillover_virtual_pools: vec![fallback.clone()],
                    cost_function_override: None,
                }],
                fallback_virtual_pool: fallback.clone(),
                fallback_spillover_virtual_pools: vec![],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: fast,
                    physical_pool: PoolKey::new("us-east", "dynamo", "fast-v1").unwrap(),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: fallback,
                    physical_pool: PoolKey::new("us-east", "dynamo", "fallback-v1").unwrap(),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
            ],
            selector_policy: None,
        }
    }

    #[test]
    fn document_validation_and_deterministic_digest() {
        let doc = sample_document();
        doc.validate().unwrap();
        let d1 = doc.digest();
        let d2 = doc.digest();
        assert_eq!(d1, d2);
        assert!(d1.starts_with("policy-v1-"));

        // Removing a referenced pool binding fails validation.
        let mut unbound = doc.clone();
        unbound.virtual_pool_bindings.pop();
        assert!(matches!(
            unbound.validate(),
            Err(RoutingPolicyDocumentError::UnboundVirtualPool { .. })
        ));
    }

    #[test]
    fn cas_request_response_and_replica_status_round_trip() {
        let doc = sample_document();
        let req = PutRoutingPolicyRequest {
            expected_version: PolicyVersion::INITIAL,
            document: doc.clone(),
            updated_by: Some("gp-rollout".to_owned()),
        };
        req.validate().unwrap();
        let json = serde_json::to_string(&req).unwrap();
        let decoded: PutRoutingPolicyRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(req, decoded);

        let resp = RoutingPolicyResponse {
            version: PolicyVersion::INITIAL.next().unwrap(),
            digest: Some(doc.digest()),
            document: Some(doc),
            updated_at_ms: Some(1_765_000_000_000),
            updated_by: Some("gp-rollout".to_owned()),
        };
        let resp_json = serde_json::to_string(&resp).unwrap();
        assert_eq!(
            serde_json::from_str::<RoutingPolicyResponse>(&resp_json).unwrap(),
            resp
        );

        let status = ReplicaPolicyStatus {
            replica: RouterReplicaId("us-east/global-router-0".to_owned()),
            policy_version: Some(PolicyVersion(1)),
            policy_digest: resp.digest.clone(),
            applied_at_ms: Some(1_765_000_000_500),
            last_error: None,
        };
        assert!(status.is_converged(PolicyVersion(1)));
        assert!(!status.is_converged(PolicyVersion(2)));

        let errored = ReplicaPolicyStatus {
            last_error: Some("parse error".to_owned()),
            ..status
        };
        assert!(!errored.is_converged(PolicyVersion(1)));

        // Empty response and PolicyCasConflict round-trip cleanly.
        let empty = RoutingPolicyResponse::empty();
        assert_eq!(empty.version, PolicyVersion::INITIAL);
        assert_eq!(
            serde_json::from_str::<RoutingPolicyResponse>(&serde_json::to_string(&empty).unwrap())
                .unwrap(),
            empty
        );

        let conflict = PolicyCasConflict {
            expected_version: PolicyVersion(1),
            current_version: PolicyVersion(2),
        };
        assert_eq!(
            serde_json::from_str::<PolicyCasConflict>(&serde_json::to_string(&conflict).unwrap())
                .unwrap(),
            conflict
        );
        assert_eq!(PolicyVersion(u64::MAX).next(), None);
    }

    #[test]
    fn digest_changes_when_policy_or_bindings_change() {
        let doc = sample_document();
        let original = doc.digest();

        let mut modified_policy = doc.clone();
        modified_policy.policy.default_cost_function.load_weight = 2.0;
        assert_ne!(original, modified_policy.digest());

        let mut modified_binding = doc.clone();
        modified_binding.virtual_pool_bindings[0].preserve_sticky_sessions = false;
        assert_ne!(original, modified_binding.digest());

        let bad_req = PutRoutingPolicyRequest {
            expected_version: PolicyVersion::INITIAL,
            document: doc,
            updated_by: Some("  bad actor  ".to_owned()),
        };
        assert_eq!(
            bad_req.validate(),
            Err(RoutingPolicyDocumentError::InvalidUpdatedBy)
        );
    }

    #[test]
    fn selector_policy_validates_against_bindings_and_updates_digest() {
        let mut doc = sample_document();
        let baseline_digest = doc.digest();

        doc.selector_policy = Some(SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "if(pool.vp == 'fast', pool.load, pool.load + 1.0)".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        });
        doc.validate().unwrap();
        let with_selector_digest = doc.digest();
        assert_ne!(baseline_digest, with_selector_digest);

        let mut bad_vp = doc.clone();
        bad_vp.selector_policy = Some(SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "if(pool.vp == 'nonexistent', pool.load, reject)".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        });
        assert!(matches!(
            bad_vp.validate(),
            Err(RoutingPolicyDocumentError::Selector(
                SelectorError::UnknownVirtualPool { .. }
            ))
        ));
    }
}
