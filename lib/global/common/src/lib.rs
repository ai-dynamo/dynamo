// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Types shared by the Global Router components.
//!
//! - A pool's identity and location: [`PoolKey`], [`PoolId`] and its deriver
//!   [`V1PoolIdDeriver`], and [`PoolLocation`].
//! - The JSON of the Global Discovery Service's HTTP API, which the service
//!   and its clients exchange:
//!
//!   | Call | Body | Reply |
//!   |---|---|---|
//!   | `POST /pools` | [`PoolRegistration`] | [`Lease`] |
//!   | `GET /pools` | | [`PoolsResponse`] |
//!   | `GET /routers` | | [`RoutersResponse`] |
//!   | `POST /routers` | [`RouterRegistration`] | [`Lease`] |
//!   | `GET /routing-policy` | | [`RoutingPolicyResponse`] |
//!   | `PUT /routing-policy` | [`PutRoutingPolicyRequest`] | [`RoutingPolicyResponse`] |
//!
//!   A router matches a connecting PoolRelay against a listing's
//!   `relay_identities` with [`address_identity`].
//! - Global Router replicas ([`RouterReplica`]), per-replica policy status
//!   ([`ReplicaPolicyStatus`]), and list-and-watch events and snapshots
//!   ([`WatchEvent`], [`Snapshot`]), which the service's watch contract and
//!   its clients share.
//! - Arrival-time-only routing policies ([`RoutingPolicy`], [`Predicate`],
//!   [`ArrivalContext`], [`CostFunctionConfig`]) and logical-to-physical
//!   virtual pool bindings ([`VirtualPoolBinding`], [`RolloutPhase`]).

mod discovery;
/// Relay-to-router receiving transport. Identity fields name routing state;
/// deployment policy decides whether the network needs authentication.
#[cfg(feature = "grpc")]
pub mod grpc {
    tonic::include_proto!("dynamo.globalview.v1");

    /// Four subscription payloads of up to 4 MiB each, plus protobuf framing.
    pub const MAX_POOL_VIEW_FRAME_BYTES: usize = 4 * 4 * 1024 * 1024 + 64;
}
mod policy_api;
mod pool;
mod replicas;
mod routing_policy;
pub mod selector_expr;
mod virtual_pool;
mod watch;

pub use discovery::{
    Capacity, Lease, LeaseError, PoolListing, PoolRegistration, PoolsResponse, RouterRegistration,
    RouterRegistrationError, RoutersResponse, address_identity,
};
pub use policy_api::{
    PolicyCasConflict, PolicyVersion, PutRoutingPolicyRequest, ReplicaPolicyStatus,
    RoutingPolicyDocument, RoutingPolicyDocumentError, RoutingPolicyResponse,
};
pub use pool::{PoolId, PoolIdDeriver, PoolKey, PoolKeyError, PoolLocation, V1PoolIdDeriver};
pub use replicas::{RouterReplica, RouterReplicaEvent, RouterReplicaId};
pub use routing_policy::{
    ArrivalContext, CostFunctionConfig, FORBIDDEN_POST_GENERATION_KEYS, MAX_PREDICATE_DEPTH,
    NumericOp, ParamValue, Predicate, RoutingDecision, RoutingMatch, RoutingPolicy,
    RoutingPolicyError, RoutingRule,
};
pub use selector_expr::{
    CompiledSelector, ExprType, MAX_AST_DEPTH, MAX_AST_NODES, MAX_EXPR_BYTES, PoolEvalContext,
    PrefixHashMode, PrefixHashingConfig, SelectionMode, SelectorAuditReport, SelectorError,
    SelectorInputs, SelectorPolicy, TierAuditSummary, hrw_key_hash_str, hrw_score_unit, hrw_weight,
};
pub use virtual_pool::{
    MAX_IDENTIFIER_LEN, RolloutId, RolloutPhase, VirtualPoolBinding, VirtualPoolBindingError,
    VirtualPoolId, WEIGHT_SUM_EPSILON, validate_virtual_pool_bindings,
};
pub use watch::{Completeness, Snapshot, WatchEvent};

#[cfg(all(test, feature = "schemars"))]
mod schema_tests {
    use super::*;

    #[test]
    fn shared_control_plane_types_generate_json_schemas() {
        for schema in [
            schemars::schema_for!(PoolId),
            schemars::schema_for!(PoolKey),
            schemars::schema_for!(PoolLocation),
            schemars::schema_for!(Capacity),
            schemars::schema_for!(RouterReplicaId),
            schemars::schema_for!(ArrivalContext),
            schemars::schema_for!(Predicate),
            schemars::schema_for!(CostFunctionConfig),
            schemars::schema_for!(RoutingPolicy),
            schemars::schema_for!(SelectionMode),
            schemars::schema_for!(SelectorPolicy),
            schemars::schema_for!(SelectorInputs),
            schemars::schema_for!(SelectorAuditReport),
            schemars::schema_for!(VirtualPoolBinding),
            schemars::schema_for!(RoutingPolicyDocument),
            schemars::schema_for!(PutRoutingPolicyRequest),
            schemars::schema_for!(RoutingPolicyResponse),
            schemars::schema_for!(PolicyCasConflict),
            schemars::schema_for!(ReplicaPolicyStatus),
        ] {
            let value = serde_json::to_value(&schema).unwrap();
            assert!(value.is_object());
        }
    }
}
