// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Logical-to-physical virtual pool bindings for zero-downtime rolling DGD replacement.
//!
//! Routing rules in [`crate::RoutingPolicy`] target logical [`VirtualPoolId`]s
//! rather than physical [`PoolKey`]s (`<cluster>/<namespace>/<dgd>`). During a
//! rolling DGD replacement, both the outgoing DGD (`Active`/`Draining`, weight
//! `1 - w`) and the incoming DGD (`Canary`, weight `w`) are bound under the
//! same [`VirtualPoolId`] and [`RolloutId`], allowing the Global Router to keep
//! sticky sessions pinned on the outgoing DGD while shifting new sessions to
//! the replacement and supporting instant rollback (`w = 0.0`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::pool::{PoolId, PoolIdDeriver, PoolKey, V1PoolIdDeriver};

/// Maximum length in bytes of a [`VirtualPoolId`] or [`RolloutId`].
pub const MAX_IDENTIFIER_LEN: usize = 128;

/// Tolerance for checking that binding weights for a virtual pool sum to `1.0`.
pub const WEIGHT_SUM_EPSILON: f64 = 1e-6;

/// Logical pool identifier targeted by [`crate::RoutingPolicy`] rules.
///
/// Decoupled from physical DGD coordinates ([`PoolKey`]) so a virtual pool can
/// be backed by one or more physical DGDs across regions or during a rolling
/// DGD replacement.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schemars",
    derive(schemars::JsonSchema),
    schemars(with = "String")
)]
#[serde(try_from = "String", into = "String")]
pub struct VirtualPoolId(String);

impl VirtualPoolId {
    pub fn new(value: impl Into<String>) -> Result<Self, VirtualPoolBindingError> {
        let value = value.into();
        validate_identifier(&value, "virtual_pool_id")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for VirtualPoolId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VirtualPoolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for VirtualPoolId {
    type Error = VirtualPoolBindingError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<VirtualPoolId> for String {
    fn from(id: VirtualPoolId) -> Self {
        id.0
    }
}

/// Identifier correlating outgoing and incoming DGD bindings during a rolling
/// DGD replacement.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schemars",
    derive(schemars::JsonSchema),
    schemars(with = "String")
)]
#[serde(try_from = "String", into = "String")]
pub struct RolloutId(String);

impl RolloutId {
    pub fn new(value: impl Into<String>) -> Result<Self, VirtualPoolBindingError> {
        let value = value.into();
        validate_identifier(&value, "rollout_id")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for RolloutId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RolloutId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for RolloutId {
    type Error = VirtualPoolBindingError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<RolloutId> for String {
    fn from(id: RolloutId) -> Self {
        id.0
    }
}

/// Lifecycle phase of a physical DGD bound to a [`VirtualPoolId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RolloutPhase {
    /// Serving steady-state traffic (new and sticky sessions).
    Active,
    /// Receiving ramped canary traffic for new sessions according to `weight`.
    Canary,
    /// Preserving existing sticky sessions while draining down prior to teardown.
    Draining,
    /// Fully drained; receives neither new nor sticky sessions and is safe to
    /// decommission.
    Inactive,
}

impl fmt::Display for RolloutPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Active => "active",
            Self::Canary => "canary",
            Self::Draining => "draining",
            Self::Inactive => "inactive",
        };
        f.write_str(label)
    }
}

/// Maps a logical [`VirtualPoolId`] to a physical DGD identity (`<cluster>/<namespace>/<dgd>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct VirtualPoolBinding {
    /// Logical pool targeted by routing rules.
    pub virtual_pool_id: VirtualPoolId,
    /// Physical DGD coordinates (`<cluster_id>/<namespace>/<dgd_name>`).
    pub physical_pool: PoolKey,
    /// Rollout correlation ID. Required when `phase` is [`RolloutPhase::Canary`]
    /// or [`RolloutPhase::Draining`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_id: Option<RolloutId>,
    /// Current lifecycle phase of this physical DGD within the virtual pool.
    pub phase: RolloutPhase,
    /// Share of new sessions routed to this physical DGD (`0.0..=1.0`).
    ///
    /// Across all bindings sharing a [`VirtualPoolId`], weights must sum to `1.0`
    /// (within [`WEIGHT_SUM_EPSILON`]). Instant rollback is represented by setting
    /// the canary weight to `0.0` and the outgoing pool's weight to `1.0`.
    pub weight: f64,
    /// Whether existing sticky sessions pinned to this physical DGD remain on
    /// it during canary or drain phases.
    #[serde(default = "default_preserve_sticky_sessions")]
    pub preserve_sticky_sessions: bool,
}

fn default_preserve_sticky_sessions() -> bool {
    true
}

impl VirtualPoolBinding {
    /// Derives the runtime [`PoolId`] for `physical_pool` using [`V1PoolIdDeriver`].
    pub fn physical_pool_id(&self) -> PoolId {
        V1PoolIdDeriver.derive(&self.physical_pool)
    }

    /// Whether this binding can accept newly routed sessions.
    pub fn accepts_new_sessions(&self) -> bool {
        self.phase != RolloutPhase::Inactive && self.weight > 0.0
    }

    /// Whether existing sticky sessions pinned to this physical DGD should
    /// continue routing to it.
    pub fn accepts_sticky_sessions(&self) -> bool {
        self.preserve_sticky_sessions && self.phase != RolloutPhase::Inactive
    }

    /// Validates invariants on a single binding.
    pub fn validate(&self) -> Result<(), VirtualPoolBindingError> {
        if !self.weight.is_finite() || !(0.0..=1.0).contains(&self.weight) {
            return Err(VirtualPoolBindingError::InvalidWeight {
                virtual_pool_id: self.virtual_pool_id.clone(),
                physical_pool: self.physical_pool.to_string(),
                weight: self.weight,
            });
        }
        if self.phase == RolloutPhase::Inactive && self.weight != 0.0 {
            return Err(VirtualPoolBindingError::InactiveNonZeroWeight {
                virtual_pool_id: self.virtual_pool_id.clone(),
                physical_pool: self.physical_pool.to_string(),
                weight: self.weight,
            });
        }
        if matches!(self.phase, RolloutPhase::Canary | RolloutPhase::Draining)
            && self.rollout_id.is_none()
        {
            return Err(VirtualPoolBindingError::MissingRolloutId {
                virtual_pool_id: self.virtual_pool_id.clone(),
                physical_pool: self.physical_pool.to_string(),
                phase: self.phase,
            });
        }
        Ok(())
    }
}

/// Validates a collection of [`VirtualPoolBinding`] entries.
///
/// Checks:
/// - Each individual binding passes [`VirtualPoolBinding::validate`].
/// - No duplicate `(virtual_pool_id, physical_pool)` pairs exist.
/// - For each `virtual_pool_id`, binding weights sum to `1.0` within
///   [`WEIGHT_SUM_EPSILON`].
/// - Within any `virtual_pool_id`, at most one distinct `rollout_id` is active.
pub fn validate_virtual_pool_bindings(
    bindings: &[VirtualPoolBinding],
) -> Result<(), VirtualPoolBindingError> {
    let mut seen_pairs: BTreeSet<(&VirtualPoolId, &PoolKey)> = BTreeSet::new();
    let mut weight_sums: BTreeMap<&VirtualPoolId, f64> = BTreeMap::new();
    let mut rollout_ids: BTreeMap<&VirtualPoolId, &RolloutId> = BTreeMap::new();

    for binding in bindings {
        binding.validate()?;

        if !seen_pairs.insert((&binding.virtual_pool_id, &binding.physical_pool)) {
            return Err(VirtualPoolBindingError::DuplicatePhysicalPool {
                virtual_pool_id: binding.virtual_pool_id.clone(),
                physical_pool: binding.physical_pool.to_string(),
            });
        }

        *weight_sums.entry(&binding.virtual_pool_id).or_insert(0.0) += binding.weight;

        if let Some(rollout_id) = &binding.rollout_id
            && let Some(existing) = rollout_ids.insert(&binding.virtual_pool_id, rollout_id)
            && existing != rollout_id
        {
            return Err(VirtualPoolBindingError::ConflictingRolloutIds {
                virtual_pool_id: binding.virtual_pool_id.clone(),
                first: existing.clone(),
                second: rollout_id.clone(),
            });
        }
    }

    for (virtual_pool_id, sum) in weight_sums {
        if !sum.is_finite() || (sum - 1.0).abs() > WEIGHT_SUM_EPSILON {
            return Err(VirtualPoolBindingError::InvalidWeightSum {
                virtual_pool_id: virtual_pool_id.clone(),
                sum,
            });
        }
    }

    Ok(())
}

#[derive(Debug, Error, PartialEq)]
pub enum VirtualPoolBindingError {
    #[error(
        "{field} must be 1-{MAX_IDENTIFIER_LEN} bytes without whitespace or control characters"
    )]
    InvalidIdentifier { field: &'static str },

    #[error(
        "binding weight {weight} for virtual pool `{virtual_pool_id}` -> `{physical_pool}` \
         must be finite and within [0.0, 1.0]"
    )]
    InvalidWeight {
        virtual_pool_id: VirtualPoolId,
        physical_pool: String,
        weight: f64,
    },

    #[error(
        "inactive binding `{virtual_pool_id}` -> `{physical_pool}` must have weight 0.0, got {weight}"
    )]
    InactiveNonZeroWeight {
        virtual_pool_id: VirtualPoolId,
        physical_pool: String,
        weight: f64,
    },

    #[error(
        "binding `{virtual_pool_id}` -> `{physical_pool}` in phase `{phase}` requires a rollout_id"
    )]
    MissingRolloutId {
        virtual_pool_id: VirtualPoolId,
        physical_pool: String,
        phase: RolloutPhase,
    },

    #[error("duplicate binding for virtual pool `{virtual_pool_id}` -> `{physical_pool}`")]
    DuplicatePhysicalPool {
        virtual_pool_id: VirtualPoolId,
        physical_pool: String,
    },

    #[error(
        "virtual pool `{virtual_pool_id}` references conflicting rollout_ids `{first}` and `{second}`"
    )]
    ConflictingRolloutIds {
        virtual_pool_id: VirtualPoolId,
        first: RolloutId,
        second: RolloutId,
    },

    #[error("binding weights for virtual pool `{virtual_pool_id}` must sum to 1.0, got {sum}")]
    InvalidWeightSum {
        virtual_pool_id: VirtualPoolId,
        sum: f64,
    },
}

fn validate_identifier(value: &str, field: &'static str) -> Result<(), VirtualPoolBindingError> {
    if value.is_empty()
        || value.len() > MAX_IDENTIFIER_LEN
        || value.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(VirtualPoolBindingError::InvalidIdentifier { field });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(id: &str) -> VirtualPoolId {
        VirtualPoolId::new(id).unwrap()
    }

    fn pk(cluster: &str, ns: &str, dgd: &str) -> PoolKey {
        PoolKey::new(cluster, ns, dgd).unwrap()
    }

    fn rid(id: &str) -> RolloutId {
        RolloutId::new(id).unwrap()
    }

    #[test]
    fn identifier_validation_rejects_bad_inputs() {
        assert!(VirtualPoolId::new("fast-interactive").is_ok());
        assert!(VirtualPoolId::new("").is_err());
        assert!(VirtualPoolId::new("has space").is_err());
        assert!(VirtualPoolId::new("ctrl\nchar").is_err());
        assert!(VirtualPoolId::new("a".repeat(MAX_IDENTIFIER_LEN + 1)).is_err());

        assert!(RolloutId::new("rollout-2026-12-05-01").is_ok());
        assert!(RolloutId::new("").is_err());
        assert!(RolloutId::new("bad\tid").is_err());
    }

    #[test]
    fn steady_state_and_canary_ramp_validate() {
        let steady = vec![VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("us-east", "dynamo", "fast-v1"),
            rollout_id: None,
            phase: RolloutPhase::Active,
            weight: 1.0,
            preserve_sticky_sessions: true,
        }];
        validate_virtual_pool_bindings(&steady).unwrap();
        assert!(steady[0].accepts_new_sessions());
        assert!(steady[0].accepts_sticky_sessions());

        let canary_ramp = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v1"),
                rollout_id: Some(rid("rollout-1")),
                phase: RolloutPhase::Draining,
                weight: 0.75,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v2"),
                rollout_id: Some(rid("rollout-1")),
                phase: RolloutPhase::Canary,
                weight: 0.25,
                preserve_sticky_sessions: true,
            },
        ];
        validate_virtual_pool_bindings(&canary_ramp).unwrap();

        // Instant rollback: canary weight = 0.0, active weight = 1.0.
        let rollback = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v1"),
                rollout_id: Some(rid("rollout-1")),
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v2"),
                rollout_id: Some(rid("rollout-1")),
                phase: RolloutPhase::Canary,
                weight: 0.0,
                preserve_sticky_sessions: true,
            },
        ];
        validate_virtual_pool_bindings(&rollback).unwrap();
        assert!(!rollback[1].accepts_new_sessions());
    }

    #[test]
    fn rejects_invalid_weights_phases_and_duplicates() {
        // Weight sum != 1.0
        let bad_sum = vec![VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("us-east", "dynamo", "fast-v1"),
            rollout_id: None,
            phase: RolloutPhase::Active,
            weight: 0.5,
            preserve_sticky_sessions: true,
        }];
        assert!(matches!(
            validate_virtual_pool_bindings(&bad_sum),
            Err(VirtualPoolBindingError::InvalidWeightSum { .. })
        ));

        // Canary missing rollout_id
        let missing_rollout = vec![VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("us-east", "dynamo", "fast-v2"),
            rollout_id: None,
            phase: RolloutPhase::Canary,
            weight: 1.0,
            preserve_sticky_sessions: true,
        }];
        assert!(matches!(
            validate_virtual_pool_bindings(&missing_rollout),
            Err(VirtualPoolBindingError::MissingRolloutId { .. })
        ));

        // Inactive with non-zero weight
        let inactive_nonzero = vec![VirtualPoolBinding {
            virtual_pool_id: vp("fast"),
            physical_pool: pk("us-east", "dynamo", "fast-v1"),
            rollout_id: None,
            phase: RolloutPhase::Inactive,
            weight: 1.0,
            preserve_sticky_sessions: false,
        }];
        assert!(matches!(
            validate_virtual_pool_bindings(&inactive_nonzero),
            Err(VirtualPoolBindingError::InactiveNonZeroWeight { .. })
        ));

        // Duplicate physical pool in same virtual pool
        let dup = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
        ];
        assert!(matches!(
            validate_virtual_pool_bindings(&dup),
            Err(VirtualPoolBindingError::DuplicatePhysicalPool { .. })
        ));

        // Conflicting rollout IDs on same virtual pool
        let conflicting = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v1"),
                rollout_id: Some(rid("rollout-1")),
                phase: RolloutPhase::Draining,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east", "dynamo", "fast-v2"),
                rollout_id: Some(rid("rollout-2")),
                phase: RolloutPhase::Canary,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
        ];
        assert!(matches!(
            validate_virtual_pool_bindings(&conflicting),
            Err(VirtualPoolBindingError::ConflictingRolloutIds { .. })
        ));
    }

    #[test]
    fn serde_round_trip_and_default_sticky_flag() {
        let json = serde_json::json!({
            "virtual_pool_id": "agentic-pool",
            "physical_pool": {
                "cluster_id": "us-west",
                "namespace": "dynamo",
                "dgd_name": "agentic-v1"
            },
            "phase": "active",
            "weight": 1.0
        });
        let parsed: VirtualPoolBinding = serde_json::from_value(json).unwrap();
        assert!(parsed.preserve_sticky_sessions);
        assert!(parsed.rollout_id.is_none());
        let back = serde_json::to_value(&parsed).unwrap();
        let reparsed: VirtualPoolBinding = serde_json::from_value(back).unwrap();
        assert_eq!(parsed, reparsed);
    }
}
