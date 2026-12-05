// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete fleet allocation, routing policy, and virtual-pool binding plan.

use std::collections::BTreeSet;

use dynamo_global_common::{
    RoutingPolicy, RoutingPolicyDocument, VirtualPoolBinding, VirtualPoolId,
    validate_virtual_pool_bindings,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SchemaValidationError;
use crate::inventory::{FleetInventory, InventoryUsage};
use crate::pool_spec::PoolSpec;
use crate::sla::SlaSpec;

/// Complete candidate fleet plan synthesized by the Agentic Global Planner.
///
/// Allocates existing GPUs from a fixed [`FleetInventory`] across logical
/// serving pools, pairs them with a 100%-coverage arrival-time-only
/// [`RoutingPolicy`], and optionally specifies physical [`VirtualPoolBinding`]s
/// for live GDS rollout and rolling DGD replacement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FleetPlan {
    /// Unique identifier for this candidate plan.
    pub plan_id: String,
    /// Optional human-readable rationale describing the optimization hypothesis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Logical serving pools carved from the fixed [`FleetInventory`].
    pub pools: Vec<PoolSpec>,
    /// Arrival-time-only routing policy covering 100% of traffic.
    pub routing_policy: RoutingPolicy,
    /// Physical DGD bindings mapping each logical `virtual_pool_id` to
    /// `<cluster>/<namespace>/<dgd>` coordinates. May be omitted during pure
    /// offline simulation; required when compiling a [`RoutingPolicyDocument`]
    /// for live GDS activation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub virtual_pool_bindings: Vec<VirtualPoolBinding>,
}

impl FleetPlan {
    /// Validates this plan against a fixed [`FleetInventory`] and returns the
    /// resulting [`InventoryUsage`] summary.
    ///
    /// Enforces:
    /// - Non-empty `plan_id` and non-empty unique `pools`.
    /// - Valid per-pool worker topologies.
    /// - Fixed GPU inventory conservation (SKU existence and no over-allocation).
    /// - Valid arrival-time-only `routing_policy` with mandatory fallback pool
    ///   and 100% valid virtual pool references.
    /// - When `virtual_pool_bindings` is non-empty: valid weights/phases/rollout
    ///   IDs and complete coverage of every defined pool (and no dangling
    ///   bindings to undefined pools).
    pub fn validate(
        &self,
        inventory: &FleetInventory,
    ) -> Result<InventoryUsage, SchemaValidationError> {
        if self.plan_id.is_empty()
            || self.plan_id.trim() != self.plan_id
            || self.plan_id.chars().any(char::is_control)
        {
            return Err(SchemaValidationError::InvalidField {
                field: "plan_id",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }

        if self.pools.is_empty() {
            return Err(SchemaValidationError::EmptyPools);
        }

        let mut pool_ids: BTreeSet<VirtualPoolId> = BTreeSet::new();
        for pool in &self.pools {
            pool.validate()?;
            if !pool_ids.insert(pool.virtual_pool_id.clone()) {
                return Err(SchemaValidationError::DuplicateVirtualPool {
                    virtual_pool_id: pool.virtual_pool_id.clone(),
                });
            }
        }

        let usage = inventory.validate_allocations(&self.pools)?;

        self.routing_policy
            .validate_against_virtual_pools(&pool_ids)?;

        if !self.virtual_pool_bindings.is_empty() {
            validate_virtual_pool_bindings(&self.virtual_pool_bindings)?;
            let mut bound_ids = BTreeSet::new();
            for binding in &self.virtual_pool_bindings {
                if !pool_ids.contains(&binding.virtual_pool_id) {
                    return Err(SchemaValidationError::BindingUnknownPool {
                        virtual_pool_id: binding.virtual_pool_id.clone(),
                    });
                }
                bound_ids.insert(&binding.virtual_pool_id);
            }
            for pool_id in &pool_ids {
                if !bound_ids.contains(pool_id) {
                    return Err(SchemaValidationError::MissingPoolBinding {
                        virtual_pool_id: pool_id.clone(),
                    });
                }
            }
        }

        Ok(usage)
    }

    /// Validates this plan against both a fixed [`FleetInventory`] and an
    /// [`SlaSpec`], additionally verifying that any `SlaTierEq`/`SlaTierIn`
    /// predicates in `routing_policy` reference tiers defined in `sla`.
    pub fn validate_with_sla(
        &self,
        inventory: &FleetInventory,
        sla: &SlaSpec,
    ) -> Result<InventoryUsage, SchemaValidationError> {
        sla.validate()?;
        let usage = self.validate(inventory)?;
        let known_tiers = sla.tier_names();
        for referenced_tier in self.routing_policy.referenced_sla_tiers() {
            if !known_tiers.contains(referenced_tier) {
                return Err(SchemaValidationError::UnknownSlaTierInPolicy {
                    tier: referenced_tier.to_owned(),
                });
            }
        }
        Ok(usage)
    }

    /// Compiles this plan's routing policy and physical bindings into a
    /// validated [`RoutingPolicyDocument`] suitable for GDS `PUT /routing-policy`.
    pub fn to_routing_policy_document(
        &self,
    ) -> Result<RoutingPolicyDocument, SchemaValidationError> {
        if self.virtual_pool_bindings.is_empty() {
            return Err(SchemaValidationError::NoVirtualPoolBindings);
        }
        let doc = RoutingPolicyDocument {
            policy: self.routing_policy.clone(),
            virtual_pool_bindings: self.virtual_pool_bindings.clone(),
        };
        doc.validate()?;
        Ok(doc)
    }
}
