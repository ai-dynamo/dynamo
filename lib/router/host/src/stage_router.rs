// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The interface shared by single-stage routers: encoder, prefill and decode.

use anyhow::Result;
use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_runtime::pipeline::{SingleIn, async_trait};

use crate::RouteRequest;

/// One routing stage of a disaggregated request.
///
/// A stage router answers three questions, each as a separate call:
///
/// - [`schedule`](Self::schedule): where does this stage run? The plan holds
///   the chosen worker and any booking made for it, or a decision that the
///   stage does not run.
/// - [`preview`](Self::preview): what does the next stage look like for this
///   request? Conditional disaggregation uses it to decide whether this stage
///   is needed at all.
/// - [`dispatch`](Self::dispatch): send the request as the plan says.
///
/// The frontend operator does not call the trait: `PrefillRouter::generate`
/// runs the same steps through inherent methods, so it can hold the Prefill
/// phase barrier, link the client's cancellation, and avoid a boxed future. A
/// host that does not send requests itself, such as the inference-gateway
/// EPP, calls `schedule`, keeps the plan's booking, and hands the chosen
/// worker to the frontend, which sends.
///
/// `schedule` reads the request through [`RouteRequest`], so such a host need
/// not build a [`PreprocessedRequest`]. `preview` and `dispatch` take one.
#[async_trait]
pub trait StageRouter: Send + Sync {
    /// Where the stage runs for one request.
    type Plan: Send;
    /// What the next stage looks like for one request.
    type Preview: Send;
    /// What dispatch produced: the stage's response stream and whatever the
    /// caller needs to continue to the next stage.
    type Dispatched: Send;

    /// Choose and book where this stage runs. A caller that does not dispatch
    /// the plan keeps or gives back its booking through the plan type.
    async fn schedule(&self, request: &dyn RouteRequest) -> Result<Self::Plan>;

    /// Look at the next stage for this request without dispatching anything.
    /// It takes the frontend's request: the prefill stage's preview reads the
    /// request's encoder export, which a [`RouteRequest`] does not carry.
    // No caller yet: `PrefillRouter::generate` calls the inherent
    // `preview_decode`, whose future is not boxed.
    #[allow(dead_code)]
    async fn preview(&self, request: &SingleIn<PreprocessedRequest>) -> Result<Self::Preview>;

    /// Send `request` as `plan` says.
    ///
    /// The method takes no client context, so an implementation cannot tie
    /// the stage's request to the cancellation of the client request it
    /// serves. `PrefillRouter`'s implementation sends a prefill that the
    /// client cannot cancel; code inside `prefill_router` that needs that
    /// link calls `dispatch_prefill` with the client's context.
    // No caller yet: `PrefillRouter::generate` calls `dispatch_prefill`
    // directly, to link the prefill to the client's cancellation.
    #[allow(dead_code)]
    async fn dispatch(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: Self::Plan,
    ) -> Result<Self::Dispatched>;
}
