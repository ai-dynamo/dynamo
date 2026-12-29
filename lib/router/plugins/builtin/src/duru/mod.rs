// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duru fairness-aware admission control plugin.
//!
//! Layers in-process Duru normalized-slowdown (`U = E / W`) accounting, highest-`U` admission
//! ordering, capacity backfill, and optional `alpha` admission exceptions on top of the
//! builtin ThunderAgent capacity/placement ledger and worker selector.

mod accounting;
mod calibration;
mod config;
mod history;
mod request_classifier;

use std::sync::Arc;

use dynamo_kv_router::plugins::*;

use crate::thunderagent::worker_selection::worker_selection_provider;

const DURU_CLASSIFIER_TYPE: &str = "duru";
const DURU_SELECTION_TYPE: &str = "duru";

/// Register the `"duru"` request classifier and worker selection policy.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    registry.register_request_classifier(
        DURU_CLASSIFIER_TYPE,
        Arc::new(request_classifier::request_classifier_provider),
    )?;
    registry.register_worker_selection(DURU_SELECTION_TYPE, Arc::new(worker_selection_provider))?;
    Ok(())
}
