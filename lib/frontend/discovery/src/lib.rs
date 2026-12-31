// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # Dynamo Discovery
//!
//! The frontend's model catalog: [`ModelWatcher`] admits workers into WorkerSets and builds
//! each one's routed pipeline, [`ModelManager`] holds the resulting models and their engines.
//! It builds the routers of `dynamo-router-host` and never depends on `dynamo-llm`.

mod engine_requirements;
pub mod image_edits;
pub use engine_requirements::{EngineKind, EngineRequirements};
pub mod lora;
mod model;
pub use model::Model;
pub use model::{
    ChatEngineSelection, DecisionEngine, GenerateEngineSelection, ModelReadiness,
    SystemOneExecutionSelection, SystemOneSelectionError, WorkerSetReadiness,
};

mod model_manager;
pub mod router_policy;
pub use model_manager::{CommittedCatalog, ModelManager, ModelManagerError, UNKNOWN_METRIC_MODEL};

mod controller;
pub mod worker_inventory;

mod allocator;

mod worker_set;
pub use worker_set::WorkerSet;

mod endpoint_card;
pub use endpoint_card::wait_for_endpoint_model_card;

mod pipeline;
pub use pipeline::{
    ChatEngineFactoryCallback, PrefillRoutedEngine, PreprocessedRouting, build_preprocessed_routing,
};

mod watcher;
pub use watcher::{ModelUpdate, ModelWatcher};

pub mod chat_input;
pub mod engines;
pub mod experimental;
pub mod shared_cache;
pub mod types;

#[cfg(test)]
#[path = "../../../transports/src/test_utils.rs"]
mod test_utils;
