// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental router plugin APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a plugin's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchGate};
//! ```
//!
//! An experimental API's names move into the module for its kind of plugin,
//! [`super::worker_selection`] or [`super::request_classifier`], when it is ready.

/// How a request classifier holds a queued request back from dispatch.
pub mod dispatch_gate {
    pub use dynamo_admission::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, LaneKey,
    };
}

/// Per-rank resident block counts and cache-owner capacity, read by a worker-selection policy.
pub use dynamo_worker_selection::experimental::resident_blocks;

/// Live frontend-local decode progress, read by a worker-selection picker.
pub use dynamo_worker_selection::experimental::decode_progress;

/// The DRAM Guard proof of concept: the `dram_guard` hint policy's process-wide view of the Guard,
/// per routing partition, which a routing host feeds from the Guard registrar's events.
pub mod dram_guard {
    pub use crate::plugins::hint_policy::dram_guard::{
        ENDPOINT_KEY_PREFIX, GuardInventory, POLICY_TYPE, guard_inventory,
    };
}
