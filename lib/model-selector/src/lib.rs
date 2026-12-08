// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable pre-routing model selection for Dynamo frontends.
//!
//! Frontends (Global Frontend today, Dynamo Frontend in follow-up work) depend
//! only on [`ModelSelector`] and [`ModelCatalogView`]. Behind that trait,
//! operators can deploy:
//!
//! - **In-process / embedded selectors** registered in [`ModelSelectorRegistry`]
//!   (such as [`StaticModelSelector`], an embedded Switchyard library, or a
//!   custom Rust implementation)
//! - **External HTTP/JSON webhooks** via [`HttpModelSelector`]
//! - **Envoy `ext_proc` v3 gRPC services** via [`ExtProcModelSelector`] (such
//!   as unmodified `switchyard-preproc`)
//! - **Upstream gateway headers** via [`HeaderModelSelector`] (when Envoy or
//!   agentgateway already ran `ext_proc` and stamped `X-Gateway-Model-Name`)
//!
//! Every selector can be wrapped with [`ResilientModelSelector`] for uniform
//! timeouts, circuit breaking, body-size limits, fallback routing, and atomic
//! counters.

pub mod adapters;
pub mod headers;
#[cfg(feature = "ext-proc")]
pub mod proto;
pub mod registry;
pub mod resilience;
pub mod rewrite;
pub mod types;

pub use adapters::{
    DEFAULT_MODEL_HEADER, HeaderModelSelector, HeaderSelectorConfig, StaticModelSelector,
    StaticSelectorConfig,
};
#[cfg(feature = "ext-proc")]
pub use adapters::{ExtProcModelSelector, ExtProcSelectorConfig};
#[cfg(feature = "http")]
pub use adapters::{HttpModelSelector, HttpSelectorConfig};
pub use headers::HeaderFilter;
pub use registry::{
    ModelSelectorConfig, ModelSelectorFactory, ModelSelectorRegistry, RegistryError,
};
pub use resilience::{
    BreakerConfig, DEFAULT_MAX_BODY_BYTES, DEFAULT_TIMEOUT, FailurePolicy, ResilienceConfig,
    ResilientModelSelector, SelectorStats,
};
pub use rewrite::{RewriteError, extract_request_model, rewrite_request_model};
pub use types::{
    ModelCandidate, ModelCatalogView, ModelEndpoint, ModelSelectionDecision, ModelSelectionError,
    ModelSelectionOutcome, ModelSelectionRequest, ModelSelector, SelectorInputs, SessionInfo,
    StaticCatalogView, VirtualModel,
};
