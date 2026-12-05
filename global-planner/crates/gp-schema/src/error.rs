// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validation error types for `gp-schema`.

use dynamo_global_common::{
    RoutingPolicyDocumentError, RoutingPolicyError, VirtualPoolBindingError, VirtualPoolId,
};
use thiserror::Error;

use crate::inventory::GpuSku;

#[derive(Debug, Error, PartialEq)]
pub enum SchemaValidationError {
    #[error("invalid {field}: {reason}")]
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },

    #[error("fleet inventory must declare at least one GPU SKU with count > 0")]
    EmptyInventory,

    #[error("duplicate GPU SKU entry `{sku}` (region: {region:?}) in fleet inventory")]
    DuplicateInventoryEntry { sku: GpuSku, region: Option<String> },

    #[error("pool `{virtual_pool_id}` requests unknown GPU SKU `{sku}` (region: {region:?})")]
    UnknownGpuSku {
        virtual_pool_id: VirtualPoolId,
        sku: GpuSku,
        region: Option<String>,
    },

    #[error(
        "GPU inventory exceeded for SKU `{sku}` (region: {region:?}): requested {requested} > available {available}"
    )]
    GpuOverAllocated {
        sku: GpuSku,
        region: Option<String>,
        requested: u64,
        available: u64,
    },

    #[error("GPU count arithmetic overflow while validating pool `{virtual_pool_id}`")]
    GpuCountOverflow { virtual_pool_id: VirtualPoolId },

    #[error("SLA spec must define at least one tier")]
    EmptySlaTiers,

    #[error("duplicate SLA tier `{tier}`")]
    DuplicateSlaTier { tier: String },

    #[error("SLA default_tier `{default_tier}` is not defined in tiers")]
    UnknownDefaultSlaTier { default_tier: String },

    #[error("invalid SLA tier `{tier}` field `{field}`: {reason}")]
    InvalidSlaTarget {
        tier: String,
        field: &'static str,
        reason: &'static str,
    },

    #[error("routing policy references SLA tier `{tier}` not defined in SlaSpec")]
    UnknownSlaTierInPolicy { tier: String },

    #[error("fleet plan must define at least one serving pool")]
    EmptyPools,

    #[error("duplicate virtual_pool_id `{virtual_pool_id}` in fleet plan")]
    DuplicateVirtualPool { virtual_pool_id: VirtualPoolId },

    #[error("pool `{virtual_pool_id}` has invalid `{field}`: {reason}")]
    InvalidPoolConfig {
        virtual_pool_id: VirtualPoolId,
        field: &'static str,
        reason: &'static str,
    },

    #[error(
        "virtual pool binding references `{virtual_pool_id}` which is not defined in fleet plan pools"
    )]
    BindingUnknownPool { virtual_pool_id: VirtualPoolId },

    #[error(
        "fleet plan provides virtual_pool_bindings but pool `{virtual_pool_id}` has no bindings"
    )]
    MissingPoolBinding { virtual_pool_id: VirtualPoolId },

    #[error(
        "fleet plan has no virtual_pool_bindings; bindings are required to build a RoutingPolicyDocument"
    )]
    NoVirtualPoolBindings,

    #[error("invalid scorecard field `{field}`: {reason}")]
    InvalidScorecard {
        field: &'static str,
        reason: &'static str,
    },

    #[error("scorecard per_tier map key `{key}` does not match TierScorecard.tier `{tier}`")]
    TierKeyMismatch { key: String, tier: String },

    #[error(transparent)]
    RoutingPolicy(#[from] RoutingPolicyError),

    #[error(transparent)]
    VirtualPoolBinding(#[from] VirtualPoolBindingError),

    #[error(transparent)]
    RoutingPolicyDocument(#[from] RoutingPolicyDocumentError),
}
