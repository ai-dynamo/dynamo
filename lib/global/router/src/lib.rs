// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pool selection for the Global Router.
//!
//! The Global Frontend asks a [`PoolSelector`] which pool, and which of its
//! frontends, serves each request. Selectors that weigh load read it from
//! [`PoolSignals`], which background tasks fill from each pool's Relay and
//! from round trips this process measures, and count this process's own
//! requests in an [`InFlightTracker`].
//!
//! [`SelectionCoreSelector`] selects through the embedded router core instead.

pub mod affinity;
mod consistent_hash;
mod load;
pub mod policy;
mod pool;
mod selection_core;
mod selector;
mod signals;
pub mod virtual_clock;

pub use affinity::AffinitySelector;
pub use consistent_hash::{
    AdaptivePrefixConfig, AdaptivePrefixHasher, AdaptivePrefixStats, AdaptivePrefixTelemetry,
    ConsistentHashConfig, ConsistentHashSelector, PromptFields, PromptPrefix,
    extract_prompt_fields,
};
pub use load::{InFlightGuard, InFlightTracker};
pub use policy::PolicySelector;
pub use pool::Pool;
pub use selection_core::{SelectionCorePolicy, SelectionCoreSelector};
pub use selector::{
    LeastInFlightSelector, PoolSelector, PoolTarget, RoundRobinSelector, RoutingRequest,
};
pub use signals::{LoadReport, PoolOccupancy, PoolSignals, RelaySource, ReportReceipt};
