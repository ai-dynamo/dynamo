// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The interface shared by single-stage routers: encoder, prefill and decode.

use std::{future::Future, sync::Arc};

use anyhow::Result;
use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_runtime::{engine::AsyncEngineContext, pipeline::SingleIn};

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
/// - [`dispatch`](Self::dispatch): send the stage's request as the plan says.
///
/// `schedule` and `dispatch` take the stage's own request, which the caller
/// builds. For the prefill stage that is the prefill leg. `preview` takes the
/// request the stage serves, because it looks at the stage after this one.
///
/// `PrefillRouter::generate` runs the prefill stage through these methods. A
/// host that does not send requests itself, such as the inference-gateway
/// EPP, calls `schedule`, keeps the plan's booking, and hands the chosen
/// worker to the frontend, which sends.
///
/// `schedule` reads the request through [`RouteRequest`], so such a host need
/// not build a [`PreprocessedRequest`]. `preview` and `dispatch` take one.
///
/// The methods return `impl Future + Send` and are implemented with `async
/// fn`, so no call boxes its future. That makes the trait unusable as
/// `dyn StageRouter`; callers name the router type.
pub trait StageRouter: Send + Sync {
    /// Where the stage runs for one request.
    type Plan: Send;
    /// What the next stage looks like for one request.
    type Preview: Send;
    /// What dispatch produced: the stage's response stream and whatever the
    /// caller needs to continue to the next stage.
    type Dispatched: Send;

    /// Choose and book where this stage runs for `request`, the stage's own
    /// request. A caller that does not dispatch the plan keeps or gives back
    /// its booking through the plan type.
    fn schedule(
        &self,
        request: &dyn RouteRequest,
    ) -> impl Future<Output = Result<Self::Plan>> + Send;

    /// Look at the next stage for the request this stage serves, without
    /// dispatching anything. It takes the frontend's request: the prefill
    /// stage's preview reads the request's encoder export, which a
    /// [`RouteRequest`] does not carry.
    fn preview(
        &self,
        request: &SingleIn<PreprocessedRequest>,
    ) -> impl Future<Output = Result<Self::Preview>> + Send;

    /// Send `request`, the stage's own request, as `plan` says.
    ///
    /// `client` is the context of the client request the stage serves. With
    /// it, an implementation can tie the stage's request to that client's
    /// cancellation. Without it, the stage's request runs independently of
    /// any client.
    fn dispatch(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: Self::Plan,
        client: Option<Arc<dyn AsyncEngineContext>>,
    ) -> impl Future<Output = Result<Self::Dispatched>> + Send;
}
