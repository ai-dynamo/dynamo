// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine an input serves: discovered workers, or one in this process.
//!
//! The frontend host reads it, and so does the worker endpoint input in
//! `entrypoint/input/endpoint.rs`. The `is_prefill`, `is_decode`, and
//! `admission_gate` fields of `InProcessTokens` are for that worker input; the
//! host ignores them.

use std::sync::Arc;

use dynamo_backend_common::admission_gate::WorkerAdmissionGate;
use dynamo_discovery::{ChatEngineFactoryCallback, engines::StreamingEngine};
use dynamo_model_card::local_model::LocalModel;
use dynamo_preprocessor::backend::ExecutionContext;
use dynamo_scheduler::host::PrefillLoadEstimator;

#[derive(Clone)]
pub enum EngineConfig {
    /// Remote networked engines that we discover via etcd
    Dynamic {
        model: Box<LocalModel>,
        chat_engine_factory: Option<ChatEngineFactoryCallback>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    },

    /// A Text engine receives text, does it's own tokenization and prompt formatting.
    InProcessText {
        engine: Arc<dyn StreamingEngine>,
        model: Box<LocalModel>,
    },

    /// A token engine receives preprocessed requests and emits raw engine output.
    /// Distributed endpoints forward that output; standalone HTTP, gRPC, and
    /// interactive inputs apply local pre/post-processing.
    InProcessTokens {
        engine: ExecutionContext,
        model: Box<LocalModel>,
        is_prefill: bool,
        is_decode: bool,
        /// The admission gate of the worker this config is: every endpoint
        /// serving it, through this config or a clone, admits through it.
        admission_gate: WorkerAdmissionGate,
    },
}

impl EngineConfig {
    pub fn local_model(&self) -> &LocalModel {
        use EngineConfig::*;
        match self {
            Dynamic { model, .. } => model,
            InProcessText { model, .. } => model,
            InProcessTokens { model, .. } => model,
        }
    }

    pub fn chat_engine_factory(&self) -> Option<&ChatEngineFactoryCallback> {
        match self {
            EngineConfig::Dynamic {
                chat_engine_factory,
                ..
            } => chat_engine_factory.as_ref(),
            _ => None,
        }
    }
}
