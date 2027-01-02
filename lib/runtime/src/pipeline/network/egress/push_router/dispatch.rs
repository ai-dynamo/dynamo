// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, time::Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tracing::Instrument;

use super::{
    PinnedRoute, PushRouter, RouterMode, fault_detection::track_probe,
    occupancy::track_occupancy_stream, transport::TransportFallback,
};
use crate::{
    component::{Instance, InstanceProbe},
    dynamo_nvtx_request_range,
    engine::{AsyncEngine, AsyncEngineContextProvider, Data},
    metrics::frontend_perf::{STAGE_DURATION_SECONDS, STAGE_ROUTE},
    pipeline::{
        AddressedRequest, Error, ManyIn, ManyOut, SingleIn,
        network::egress::route_span::{
            get_route_trace_context, instrument_bidirectional_setup, record_route_error,
            record_route_span_start,
        },
    },
    protocols::maybe_error::MaybeError,
    routing_policy::OccupancyReservation,
};

#[derive(Clone, Copy)]
enum OverloadCheck {
    Required,
    AlreadyAdmitted,
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Issue a request to the next instance in round-robin order.
    pub async fn round_robin(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::RoundRobin, request).await
    }

    /// Issue a request to a random instance.
    pub async fn random(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::Random, request).await
    }

    /// Issue a request with device-aware weighted routing, splitting work between CPU and
    /// accelerator instances by load.
    pub async fn device_aware_weighted(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::DeviceAwareWeighted, request)
            .await
    }

    async fn dispatch_by(
        &self,
        mode: RouterMode,
        request: SingleIn<T>,
    ) -> anyhow::Result<ManyOut<U>> {
        self.select_and_dispatch_by(mode, request, |_, _| Ok(()))
            .await
            .map(|(_, stream)| stream)
    }

    /// Pick an instance by `mode`, prepare the request for the instance that survives
    /// transport resolution, then dispatch with normal fallback behavior.
    async fn select_and_dispatch_by<M, F>(
        &self,
        mode: RouterMode,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let (selected, probe) = self.select_claiming(mode, Some(request.content()))?;
        tracing::info!(
            router_mode = mode.telemetry_label(),
            worker_id = selected.instance_id,
            candidate_count = selected.candidate_count,
            load = selected.load,
            "Selected worker"
        );
        self.dispatch_selected(
            selected.instance_id,
            request,
            selected.reservation,
            probe,
            prepare,
        )
        .await
    }

    /// Issue a request to exactly one endpoint without transport fallback.
    pub async fn direct(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        tracing::info!(
            router_mode = "direct",
            worker_id = instance_id,
            "Selected worker"
        );
        self.dispatch_unprepared(
            instance_id,
            request,
            TransportFallback::Deny,
            OverloadCheck::Required,
        )
        .await
    }

    /// Dispatch to a selected endpoint with transport fallback, preparing the request after
    /// transport resolution and returning the preparation metadata alongside the response stream.
    ///
    /// Unlike [`Self::direct`], if the selected instance disappears between selection and
    /// dispatch, this method may reselect another worker. When `allowed_fallback` is `Some`,
    /// reselection is constrained to that set; callers that pre-narrowed the candidates (e.g.
    /// LoRA replica-set filtering) use it to prevent fallback to an arbitrary worker.
    pub async fn direct_within_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
        allowed_fallback: Option<&HashSet<u64>>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        let fallback = allowed_fallback.map_or(TransportFallback::Allow, TransportFallback::Within);
        // Fallback resolution owns the unavailable-target decision. Allowing it
        // to see a worker already absent from discovery preserves Direct's
        // historical standalone fallback; `Deny` remains exact-target behavior.
        if !self.client.is_instance_live(instance_id) {
            let fallback_is_available = self
                .client
                .routing_instances()
                .free_ids()
                .iter()
                .copied()
                .any(|candidate| {
                    candidate != instance_id
                        && match fallback {
                            TransportFallback::Allow => true,
                            TransportFallback::Deny => false,
                            TransportFallback::Within(allowed) => allowed.contains(&candidate),
                        }
                });
            if !fallback_is_available {
                self.ensure_discovered_for_dispatch(instance_id)?;
            }
        }
        let ((metadata, resolved_instance_id), response_stream) = self
            .dispatch_with_fault_detection(
                instance_id,
                request,
                fallback,
                OverloadCheck::Required,
                |request, instance| {
                    let resolved_instance_id = instance.id();
                    prepare(request, resolved_instance_id)
                        .map(|metadata| (metadata, resolved_instance_id))
                },
            )
            .await?;
        tracing::info!(
            router_mode = self.router_mode.telemetry_label(),
            worker_id = resolved_instance_id,
            "Selected worker"
        );
        Ok((metadata, response_stream))
    }

    /// Dispatch a worker already selected by a routing host.
    ///
    /// `PushRouter` may still resolve transport fallback if the selected worker
    /// disappears before dispatch. The callback receives that final worker so
    /// the caller can retarget its own reservation and telemetry.
    pub async fn dispatch_preselected_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        // Fallback-enabled dispatch still honors a selected worker while it remains in
        // discovery. Local inhibition only filters worker selection owned by this router;
        // fallback is considered only if the selected worker disappears after this check.
        self.ensure_discovered_for_dispatch(instance_id)?;

        self.dispatch_with_fault_detection(
            instance_id,
            request,
            TransportFallback::Allow,
            OverloadCheck::Required,
            |request, instance| prepare(request, instance.id()),
        )
        .await
    }

    /// Dispatch to exactly one worker without transport fallback.
    ///
    /// The worker is revalidated against the latest discovery and overload
    /// state immediately before dispatch.
    pub async fn dispatch_exact(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_unprepared(
            instance_id,
            request,
            TransportFallback::Deny,
            OverloadCheck::Required,
        )
        .await
    }

    /// Dispatch exactly to a worker whose KV selection step already performed
    /// overload admission.
    ///
    /// Discovery and fault detection are still enforced. The shared client
    /// overload state is not rechecked because admission may synchronously
    /// publish this request's own load before dispatch begins.
    pub async fn dispatch_kv_admitted(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        if !self.router_mode.is_kv_routing() {
            anyhow::bail!("admitted dispatch is only valid in KV routing mode");
        }
        self.dispatch_unprepared(
            instance_id,
            request,
            TransportFallback::Deny,
            OverloadCheck::AlreadyAdmitted,
        )
        .await
    }

    /// Select a worker using the configured routing mode, prepare the request with the worker
    /// that survives transport resolution, then dispatch with normal fallback behavior.
    pub async fn select_and_dispatch<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        self.select_and_dispatch_instance(request, |request, instance| {
            prepare(request, instance.id())
        })
        .await
    }

    /// Retain the resolved instance transport independently of discovery updates.
    pub async fn select_and_dispatch_with_pinned_route(
        &self,
        request: SingleIn<T>,
    ) -> anyhow::Result<(PinnedRoute<T, U>, ManyOut<U>)> {
        self.select_and_dispatch_instance(request, |_, instance| {
            Ok(PinnedRoute::new(
                self.addressed.clone(),
                instance,
                self.establish_timeout
                    .filter(|_| self.fault_detection_enabled),
            ))
        })
        .await
    }

    async fn select_and_dispatch_instance<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        match self.router_mode {
            RouterMode::KV => anyhow::bail!("KV routing should not call select_and_dispatch"),
            RouterMode::Direct => anyhow::bail!(
                "Direct routing should use direct_within_prepared instead of select_and_dispatch"
            ),
            mode => self.select_and_dispatch_by(mode, request, prepare).await,
        }
    }

    pub(super) async fn dispatch_selected<M, F>(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        mut reservation: Option<OccupancyReservation>,
        mut probe: Option<InstanceProbe>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let (metadata, stream) = self
            .dispatch_with_fault_detection(
                instance_id,
                request,
                TransportFallback::Allow,
                OverloadCheck::Required,
                |request, instance| {
                    if let Some(reservation) = reservation.as_mut() {
                        reservation.retarget(instance.id());
                    }
                    // A transport fallback to another worker does not probe this one.
                    probe = probe.take().filter(|_| instance.id() == instance_id);
                    prepare(request, instance)
                },
            )
            .await?;
        let stream = match reservation {
            Some(reservation) => track_occupancy_stream(reservation, stream),
            None => stream,
        };
        Ok((metadata, track_probe(stream, probe)))
    }

    async fn dispatch_unprepared(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        overload_check: OverloadCheck,
    ) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_with_fault_detection(
            instance_id,
            request,
            fallback,
            overload_check,
            |_, _| Ok(()),
        )
        .await
        .map(|((), stream)| stream)
    }

    async fn dispatch_with_fault_detection<M, F>(
        &self,
        instance_id: u64,
        mut request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        overload_check: OverloadCheck,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let route_start = Instant::now();
        let request_id = request.id().to_string();
        let route_trace_context = get_route_trace_context(&request);
        let route_span = if matches!(self.router_mode, RouterMode::KV) {
            tracing::Span::none()
        } else {
            tracing::info_span!(
                target: "request_span",
                "router.route_request",
                otel.kind = "client",
                request_id = %request_id,
                worker_id = tracing::field::Empty,
                router_mode = ?self.router_mode,
                "request.attempt" = tracing::field::Empty,
                "request.outcome" = tracing::field::Empty,
                "migration.is_retry" = tracing::field::Empty,
                "migration.reason" = tracing::field::Empty,
                "migration.from_worker_id" = tracing::field::Empty,
                "migration.tokens_completed" = tracing::field::Empty,
                "cancellation.signal" = tracing::field::Empty,
                "error.type" = tracing::field::Empty,
                otel.status_code = tracing::field::Empty,
                otel.status_description = tracing::field::Empty,
            )
        };
        let (instance_id, address, transport_kind, instance) = match self
            .resolve_transport(instance_id, fallback)
        {
            Ok(resolved) => resolved,
            Err(error) => {
                record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
        if matches!(overload_check, OverloadCheck::Required)
            && let Err(error) = self.check_workers_available(instance_id, &request_id)
        {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }

        let metadata = match prepare(&mut request, &instance) {
            Ok(metadata) => metadata,
            Err(error) => {
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        let establish_timeout = self
            .establish_timeout
            .filter(|_| self.fault_detection_enabled);
        let request = request.map(|req| {
            AddressedRequest::with_instance(req, address, instance)
                .with_establish_timeout(establish_timeout)
        });

        STAGE_DURATION_SECONDS
            .with_label_values(&[STAGE_ROUTE])
            .observe(route_start.elapsed().as_secs_f64());

        let _nvtx_transport = dynamo_nvtx_request_range!(transport_kind, &request_id);
        let probe = self.client.begin_probe(instance_id).into_probe();
        let stream = self
            .addressed
            .generate(request)
            .instrument(route_span.clone())
            .await;
        let stream = self.wrap_with_fault_detection(stream, instance_id, route_span)?;
        Ok((metadata, track_probe(stream, probe)))
    }

    /// Bidirectional sibling of [`Self::dispatch_with_fault_detection`].
    pub(super) async fn bidirectional_dispatch(
        &self,
        instance_id: u64,
        input: ManyIn<T>,
        mut reservation: Option<OccupancyReservation>,
        probe: Option<InstanceProbe>,
    ) -> anyhow::Result<ManyOut<U>> {
        let selected_id = instance_id;
        let route_start = Instant::now();
        let request_id = input.context().id().to_string();
        let route_trace_context = get_route_trace_context(&input);
        let route_span = tracing::info_span!(
            target: "request_span",
            "router.route_request_bidirectional",
            otel.kind = "client",
            request_id = %request_id,
            worker_id = tracing::field::Empty,
            router_mode = ?self.router_mode,
            "request.attempt" = tracing::field::Empty,
            "request.outcome" = tracing::field::Empty,
            "migration.is_retry" = tracing::field::Empty,
            "migration.reason" = tracing::field::Empty,
            "migration.from_worker_id" = tracing::field::Empty,
            "migration.tokens_completed" = tracing::field::Empty,
            "cancellation.signal" = tracing::field::Empty,
            "error.type" = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            otel.status_description = tracing::field::Empty,
        );

        let (instance_id, address, transport_kind, instance) = match self
            .resolve_transport(instance_id, TransportFallback::Allow)
        {
            Ok(resolved) => resolved,
            Err(error) => {
                record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        if let Some(reservation) = reservation.as_mut() {
            reservation.retarget(instance_id);
        }
        record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
        if let Err(error) = self.check_workers_available(instance_id, &request_id) {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }

        STAGE_DURATION_SECONDS
            .with_label_values(&[STAGE_ROUTE])
            .observe(route_start.elapsed().as_secs_f64());

        let _nvtx_transport = dynamo_nvtx_request_range!(transport_kind, &request_id);
        // A transport fallback to another worker does not probe the selected one.
        let probe = probe
            .filter(|_| instance_id == selected_id)
            .or_else(|| self.client.begin_probe(instance_id).into_probe());
        let setup = self
            .addressed
            .generate_bidirectional(instance, address, input);
        let stream = instrument_bidirectional_setup(&route_span, setup).await;
        let stream = track_probe(
            self.wrap_with_fault_detection(stream, instance_id, route_span)?,
            probe,
        );
        Ok(match reservation {
            Some(reservation) => track_occupancy_stream(reservation, stream),
            None => stream,
        })
    }
}

#[async_trait]
impl<T, U> AsyncEngine<SingleIn<T>, ManyOut<U>, Error> for PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<T>) -> Result<ManyOut<U>, Error> {
        match self.router_mode {
            RouterMode::KV => {
                anyhow::bail!("KV routing should not call generate on PushRouter");
            }
            RouterMode::Direct => {
                anyhow::bail!(
                    "Direct routing should not call generate on PushRouter directly; use RoutingHost"
                );
            }
            mode => self.dispatch_by(mode, request).await,
        }
    }
}

/// Bidirectional `AsyncEngine` impl for streaming-input workloads (e.g. the
/// OpenAI Realtime API). Reserves a sticky worker up front — before any
/// inbound frame is observed — and binds the whole input stream to that
/// worker. KV and Direct modes inherit the same `bail!` invariants as the
/// unary impl.
///
/// Every session type goes through this impl, realtime and action-policy sessions alike.
/// Under `LeastLoaded` a session counts as one in-flight request on its worker from the pick
/// until its response stream ends, yields an error, or is dropped.
///
/// **Reserve-before-observe rationale.** The router-mode strategies
/// ([`RouterMode::supports_bidirectional`]) don't depend on frame contents, so selection
/// runs immediately and connection setup proceeds in parallel with the
/// client producing its first frame. A client that connects but never
/// sends one still releases the slot via the response-stream-drop path;
/// the dispatch-side `cancel_both` cleanup covers the early-bail case.
#[async_trait]
impl<T, U> AsyncEngine<ManyIn<T>, ManyOut<U>, Error> for PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, input: ManyIn<T>) -> Result<ManyOut<U>, Error> {
        let mode = match self.router_mode {
            RouterMode::KV => {
                anyhow::bail!("KV routing should not call generate on PushRouter");
            }
            RouterMode::Direct => {
                anyhow::bail!(
                    "Direct routing should not call generate on PushRouter directly; use RoutingHost"
                );
            }
            mode if mode.supports_bidirectional() => mode,
            mode => {
                anyhow::bail!("{mode:?} routing is not yet supported for bidirectional dispatch");
            }
        };

        let (selected, probe) = self.select_claiming(mode, None)?;
        // The route span that `bidirectional_dispatch` opens records the worker and the mode.
        tracing::debug!(
            router_mode = mode.telemetry_label(),
            worker_id = selected.instance_id,
            candidate_count = selected.candidate_count,
            load = selected.load,
            "Selected worker"
        );
        self.bidirectional_dispatch(selected.instance_id, input, selected.reservation, probe)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    use tokio_stream::StreamExt;

    use super::*;
    use crate::{
        DistributedRuntime, Runtime,
        component::{Client, ProbeClaim},
        distributed::DistributedConfig,
        error::{ErrorType, match_error_chain},
        pipeline::{
            RequestStream, StreamingDispatch,
            context::Context,
            network::egress::push_router::{
                PushRouterOptions,
                test_support::{RecordingDispatch, TestResponse, poll_until, test_selectors},
            },
        },
    };

    #[tokio::test]
    async fn bidirectional_generate_bails_with_no_instances() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_no_instances".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail when no instances are registered"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_bails_for_kv_router_mode() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_kv_mode".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::KV)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail for RouterMode::KV"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("KV") || err_msg.contains("kv"),
            "error should mention KV: got {err_msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_bails_for_direct_router_mode() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_direct_mode".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::Direct)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail for RouterMode::Direct"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("Direct") || err_msg.contains("direct"),
            "error should mention Direct: got {err_msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_rejects_device_aware_weighted() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_load_aware".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        let router =
            PushRouter::<u64, TestResponse>::for_test(client, RouterMode::DeviceAwareWeighted)
                .await
                .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must reject DeviceAwareWeighted (not yet supported)"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("not yet supported for bidirectional dispatch"),
            "error should explain the mode is unsupported, not 'no instances': got {err_msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_least_loaded_tracks_session_occupancy_until_closed() {
        struct EchoBidiDispatch {
            picked: std::sync::Mutex<Vec<u64>>,
            fail_next: std::sync::atomic::AtomicBool,
        }

        #[async_trait]
        impl StreamingDispatch<u64, TestResponse> for EchoBidiDispatch {
            async fn generate(
                &self,
                _request: SingleIn<AddressedRequest<u64>>,
            ) -> Result<ManyOut<TestResponse>, Error> {
                unreachable!("bidirectional test only")
            }

            async fn generate_bidirectional(
                &self,
                instance: Instance,
                _address: String,
                input: ManyIn<u64>,
            ) -> Result<ManyOut<TestResponse>, Error> {
                self.picked.lock().unwrap().push(instance.id());
                if self.fail_next.swap(false, Ordering::SeqCst) {
                    return Err(crate::error::DynamoError::builder()
                        .error_type(ErrorType::Cancelled)
                        .message("session cancelled")
                        .build()
                        .into());
                }
                let ctx = input.context();
                let (stream, _) = input.into_parts();
                let stream = stream.take().unwrap();
                let out = stream.map(|_| TestResponse { error: None });
                Ok(crate::engine::ResponseStream::new(Box::pin(out), ctx))
            }
        }

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_bidi_least_loaded".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let id = endpoint.id();
        for (instance_id, url) in [(101u64, "http://a:1"), (202u64, "http://b:1")] {
            drt.discovery()
                .register_instance(crate::discovery::DiscoveryInstance::Endpoint(Instance {
                    namespace: id.namespace.clone(),
                    component: id.component.clone(),
                    endpoint: id.name.clone(),
                    instance_id,
                    transport: crate::component::TransportType::Direct(url.to_string()),
                    device_type: None,
                    request_plane_codec: None,
                }))
                .await
                .unwrap();
        }
        let client = endpoint.client().await.unwrap();
        assert!(poll_until(|| client.instance_ids().len() == 2).await);

        let dispatch = Arc::new(EchoBidiDispatch {
            picked: std::sync::Mutex::new(Vec::new()),
            fail_next: std::sync::atomic::AtomicBool::new(false),
        });
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::LeastLoaded,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let (tx1, rx1) = tokio::sync::mpsc::channel(4);
        let in1: ManyIn<u64> = Context::new(RequestStream::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx1),
        )));
        let mut s1 = router.generate(in1).await.unwrap();
        let first = *dispatch.picked.lock().unwrap().last().unwrap();
        let other = if first == 101 { 202 } else { 101 };
        assert_eq!(router.occupancy_for_test(first), 1);
        assert_eq!(router.occupancy_for_test(other), 0);

        // Sending normal frames keeps occupancy pinned at 1 for the entire session.
        tx1.send(1).await.unwrap();
        assert!(s1.next().await.unwrap().err().is_none());
        assert_eq!(router.occupancy_for_test(first), 1);

        // A second concurrent session goes to the idle worker.
        let (tx2, rx2) = tokio::sync::mpsc::channel(4);
        let in2: ManyIn<u64> = Context::new(RequestStream::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx2),
        )));
        let s2 = router.generate(in2).await.unwrap();
        assert_eq!(*dispatch.picked.lock().unwrap().last().unwrap(), other);
        assert_eq!(router.occupancy_for_test(first), 1);
        assert_eq!(router.occupancy_for_test(other), 1);

        // Dropping session 2 releases its occupancy immediately.
        drop(tx2);
        drop(s2);
        assert_eq!(router.occupancy_for_test(other), 0);
        assert_eq!(router.occupancy_for_test(first), 1);

        // A failed setup releases its occupancy immediately.
        dispatch.fail_next.store(true, Ordering::SeqCst);
        let in_fail: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        assert!(router.generate(in_fail).await.is_err());
        assert_eq!(router.occupancy_for_test(other), 0);

        // Closing session 1 to EOF releases its occupancy.
        drop(tx1);
        assert!(s1.next().await.is_none());
        assert_eq!(router.occupancy_for_test(first), 0);

        rt.shutdown();
    }

    /// A session whose picked worker has left discovery opens on another one. It must then
    /// count against the worker that serves it, not the one that is gone, or least-loaded
    /// reads the serving worker as idle for the whole session.
    #[tokio::test]
    async fn bidirectional_fallback_books_the_session_on_the_worker_that_serves_it() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_bidi_fallback_booking".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let real_id = client.wait_for_instances().await.unwrap()[0].id();
        let stale_id = real_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, real_id]);

        let dispatch = Arc::new(RecordingDispatch::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client,
            RouterMode::LeastLoaded,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let state = router.occupancy_state.clone().unwrap();

        // What `select_by` hands over when it picked `stale_id` just before it left.
        let reservation = state.reserve(stale_id);
        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let session = router
            .bidirectional_dispatch(stale_id, input, Some(reservation), None)
            .await
            .unwrap();

        assert_eq!(dispatch.bidi.lock().unwrap().last().unwrap().1, real_id);
        assert_eq!(state.load(stale_id), 0, "the vanished worker holds nothing");
        assert_eq!(
            state.load(real_id),
            1,
            "the serving worker holds the session"
        );

        drop(session);
        assert_eq!(state.load(real_id), 0);
        rt.shutdown();
    }

    #[tokio::test]
    async fn selected_overloaded_worker_is_rejected_before_dispatch() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_selected_overloaded_worker_rejected".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        for _ in 0..10 {
            if client.instance_ids_avail().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }
        assert!(
            client.instance_ids_avail().contains(&worker_id),
            "worker should be routable before marking it overloaded"
        );

        client.set_overloaded_instances(&[worker_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let result = router.generate(SingleIn::new(42u64)).await;
        assert!(result.is_err());
        let msg = format!("{}", result.unwrap_err());
        // With pre-selection filtering on free_ids, the single-overloaded-worker
        // case is now caught before selection rather than after — the chosen
        // worker is never overloaded because the candidate pool excludes it.
        // The post-selection check in route() remains as a race-condition
        // backstop.
        assert!(
            msg.contains("All workers are busy"),
            "expected empty-free-pool rejection, got: {msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn direct_within_rejects_overloaded_constrained_target() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_direct_within_overload_rejection".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();
        client.set_overloaded_instances(&[worker_id]);

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();
        let allowed = HashSet::from([worker_id]);
        let error = router
            .direct_within_prepared(SingleIn::new(42), worker_id, Some(&allowed), |_, _| Ok(()))
            .await
            .unwrap_err();

        // A *selected* worker being overloaded is single-worker overload, distinct
        // from pool-wide exhaustion: migration may retry elsewhere. Previously
        // both collapsed to ResourceExhausted, which blocked that retry.
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::WorkerOverloaded],
            &[]
        ));
        assert!(
            error.to_string().contains("Selected worker is overloaded"),
            "expected overload rejection, got: {error}"
        );

        rt.shutdown();
    }

    /// Direct dispatch honors an upstream-selected worker even after local inhibition.
    #[tokio::test]
    async fn direct_dispatch_ignores_local_inhibition() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_direct_bypasses_inhibition".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        // KV routing selects upstream and dispatches through PushRouter::direct.
        let router = PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::KV)
            .await
            .unwrap();

        client.report_instance_down(instance_id);
        assert!(
            !client.instance_ids_avail().contains(&instance_id),
            "precondition: worker should be locally inhibited"
        );

        let result = router
            .direct_within_prepared(
                SingleIn::new(42),
                instance_id,
                None,
                |_, selected_instance_id| {
                    assert_eq!(selected_instance_id, instance_id);
                    Err::<(), _>(anyhow::anyhow!("direct prepare sentinel"))
                },
            )
            .await;
        let Err(error) = result else {
            panic!("direct dispatch should reach request preparation");
        };
        assert_eq!(error.to_string(), "direct prepare sentinel");

        let missing_instance_id = instance_id.wrapping_add(1);
        let result = router
            .direct_within_prepared(SingleIn::new(42), missing_instance_id, None, |_, _| {
                Ok::<(), anyhow::Error>(())
            })
            .await;
        let Err(error) = result else {
            panic!("direct dispatch should reject a worker absent from discovery");
        };
        assert!(
            error
                .to_string()
                .contains(&format!("instance_id={missing_instance_id} not found")),
            "unexpected missing-worker error: {error}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn prepared_dispatch_observes_worker_after_transport_fallback() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_prepared_transport_fallback".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let real_id = client.wait_for_instances().await.unwrap()[0].id();
        let stale_id = real_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, real_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::LeastLoaded)
            .await
            .unwrap();
        let state = router.occupancy_state.clone().unwrap();
        state.increment(real_id);
        let state_for_prepare = state.clone();
        let observed = Arc::new(AtomicU64::new(0));
        let observed_for_prepare = observed.clone();

        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            router.select_and_dispatch(SingleIn::new(42), move |_, worker_id| {
                assert_eq!(state_for_prepare.load(stale_id), 0);
                assert_eq!(state_for_prepare.load(worker_id), 2);
                observed_for_prepare.store(worker_id, Ordering::Relaxed);
                Ok(())
            }),
        )
        .await;

        assert_eq!(observed.load(Ordering::Relaxed), real_id);
        assert_eq!(state.load(real_id), 1);
        state.decrement(real_id);
        rt.shutdown();
    }

    #[tokio::test]
    async fn admitted_dispatch_does_not_reject_the_load_it_just_booked() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_admitted_dispatch".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        for _ in 0..50 {
            if client.instance_ids_avail().contains(&instance_id) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(client.instance_ids_avail().contains(&instance_id));
        let dispatch = Arc::new(RecordingDispatch::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::KV,
            PushRouterOptions {
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        client.set_overloaded_instances(&[instance_id]);
        let error = router
            .dispatch_exact(SingleIn::new(41), instance_id)
            .await
            .unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::WorkerOverloaded],
            &[]
        ));
        assert!(dispatch.unary.lock().unwrap().is_empty());

        let mut stream = router
            .dispatch_kv_admitted(SingleIn::new(42), instance_id)
            .await
            .unwrap();
        while stream.next().await.is_some() {}
        let unary = dispatch.unary.lock().unwrap();
        assert_eq!(unary.len(), 1);
        assert_eq!(unary[0].0, 42);
        assert!(!unary[0].1.is_empty());
        assert_eq!(unary[0].2, Some(instance_id));
        drop(unary);

        rt.shutdown();
    }

    /// Records the establish timeout each unary dispatch carries.
    #[derive(Default)]
    struct DeadlineRecordingDispatch {
        seen: std::sync::Mutex<Vec<Option<std::time::Duration>>>,
    }

    #[async_trait::async_trait]
    impl StreamingDispatch<u64, TestResponse> for DeadlineRecordingDispatch {
        async fn generate(
            &self,
            request: SingleIn<AddressedRequest<u64>>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            self.seen
                .lock()
                .unwrap()
                .push(request.content().establish_timeout());
            Ok(RecordingDispatch::canned_stream())
        }

        async fn generate_bidirectional(
            &self,
            _instance: Instance,
            _address: String,
            _input: ManyIn<u64>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            Ok(RecordingDispatch::canned_stream())
        }
    }

    async fn establish_timeout_seen_by_dispatch(
        namespace: &str,
        fault_detection_enabled: bool,
    ) -> Option<std::time::Duration> {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        assert!(
            poll_until(|| client.instance_ids_avail().contains(&instance_id)).await,
            "precondition: worker should be available"
        );

        let dispatch = Arc::new(DeadlineRecordingDispatch::default());
        let mut router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        router.establish_timeout = Some(std::time::Duration::from_millis(200));
        router.fault_detection_enabled = fault_detection_enabled;

        let mut stream = router.generate(SingleIn::new(42u64)).await.unwrap();
        while stream.next().await.is_some() {}

        let seen = dispatch.seen.lock().unwrap().clone();
        rt.shutdown();
        assert_eq!(seen.len(), 1, "expected exactly one unary dispatch");
        seen[0]
    }

    /// The deadline rides on the addressed request so the transport can start
    /// it at the worker's ACK rather than around local admission and send.
    #[tokio::test]
    async fn establish_timeout_is_passed_to_dispatch() {
        assert_eq!(
            establish_timeout_seen_by_dispatch("test_establish_timeout", true).await,
            Some(std::time::Duration::from_millis(200))
        );
    }

    #[tokio::test]
    async fn establish_timeout_skipped_without_fault_detection() {
        assert_eq!(
            establish_timeout_seen_by_dispatch("test_establish_timeout_no_fd", false).await,
            None,
            "routers without fault detection must not bound dispatch"
        );
    }

    /// Fails, or holds open, every request to one worker; answers the others at once.
    struct FlakyWorkerDispatch {
        broken: u64,
        fail: std::sync::atomic::AtomicBool,
        hits: std::sync::Mutex<std::collections::HashMap<u64, usize>>,
        held: std::sync::Mutex<Vec<tokio::sync::mpsc::UnboundedSender<TestResponse>>>,
    }

    impl FlakyWorkerDispatch {
        fn hits(&self, instance_id: u64) -> usize {
            self.hits
                .lock()
                .unwrap()
                .get(&instance_id)
                .copied()
                .unwrap_or(0)
        }

        /// Answer every held request to the broken worker with one successful item.
        fn answer_held(&self) {
            for tx in self.held.lock().unwrap().drain(..) {
                let _ = tx.send(TestResponse { error: None });
            }
        }
    }

    #[async_trait::async_trait]
    impl StreamingDispatch<u64, TestResponse> for FlakyWorkerDispatch {
        async fn generate(
            &self,
            request: SingleIn<AddressedRequest<u64>>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            let (addressed, _ctx) = request.transfer(());
            let instance_id = addressed.into_parts().2.unwrap().id();
            *self.hits.lock().unwrap().entry(instance_id).or_default() += 1;
            if instance_id != self.broken {
                return Ok(RecordingDispatch::canned_stream());
            }
            if self.fail.load(Ordering::Relaxed) {
                return Err(crate::error::DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message("worker still broken")
                    .build()
                    .into());
            }
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            self.held.lock().unwrap().push(tx);
            let ctx: Arc<dyn crate::engine::AsyncEngineContext> =
                Arc::new(crate::pipeline::context::Controller::default());
            Ok(crate::pipeline::ResponseStream::new(
                Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)),
                ctx,
            ))
        }

        async fn generate_bidirectional(
            &self,
            _instance: Instance,
            _address: String,
            _input: ManyIn<u64>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            Ok(RecordingDispatch::canned_stream())
        }
    }

    const INHIBIT: std::time::Duration = std::time::Duration::from_millis(500);
    const HEALTHY: u64 = 1;
    const BROKEN: u64 = 2;

    struct FlakyPair {
        rt: Runtime,
        client: Client,
        router: Arc<PushRouter<u64, TestResponse>>,
        dispatch: Arc<FlakyWorkerDispatch>,
        _source: tokio::sync::watch::Sender<Vec<Instance>>,
    }

    /// A round-robin router over a healthy and a broken worker, inhibiting for `INHIBIT`.
    async fn flaky_pair(namespace: &str) -> FlakyPair {
        flaky_workers(namespace, &[HEALTHY, BROKEN]).await
    }

    async fn flaky_workers(namespace: &str, instance_ids: &[u64]) -> FlakyPair {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.to_string())
            .unwrap()
            .component("backend".to_string())
            .unwrap()
            .endpoint("generate".to_string());
        let instance = |instance_id| Instance {
            namespace: namespace.to_string(),
            component: "backend".into(),
            endpoint: "generate".into(),
            instance_id,
            transport: crate::component::TransportType::Nats("test.subject".into()),
            device_type: None,
            request_plane_codec: None,
        };
        let (client, source) = Client::for_test_instances(
            endpoint,
            instance_ids.iter().map(|id| instance(*id)).collect(),
            INHIBIT,
        );
        let dispatch = Arc::new(FlakyWorkerDispatch {
            broken: BROKEN,
            fail: Default::default(),
            hits: Default::default(),
            held: Default::default(),
        });
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        FlakyPair {
            rt,
            client,
            router: Arc::new(router),
            dispatch,
            _source: source,
        }
    }

    impl FlakyPair {
        async fn inhibit_and_wait_for_return(&self) -> std::time::Duration {
            let down_at = tokio::time::Instant::now();
            self.client.report_instance_down(BROKEN);
            assert!(!self.client.instance_ids_free().contains(&BROKEN));
            self.wait_until_free().await;
            down_at.elapsed()
        }

        /// Wait, at most 5 s, until the broken worker is free for selection.
        async fn wait_until_free(&self) {
            let wait = async {
                while !self.client.instance_ids_free().contains(&BROKEN) {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
            };
            tokio::time::timeout(std::time::Duration::from_secs(5), wait)
                .await
                .expect("the broken worker never returned to routing");
        }

        /// Route `n` requests before any of them returns, keeping their streams open.
        async fn burst(&self, n: usize) -> Vec<anyhow::Result<ManyOut<TestResponse>>> {
            let mut streams = Vec::with_capacity(n);
            for _ in 0..n {
                streams.push(self.router.generate(SingleIn::new(0u64)).await);
            }
            streams
        }
    }

    /// The inhibit lasts its configured duration even when the failure lands late in the
    /// shared reconcile tick.
    #[tokio::test]
    async fn inhibit_lasts_the_configured_duration_whatever_the_tick_phase() {
        let pair = flaky_pair("inhibit_tick_phase").await;
        // The monitor's first pass ran at construction; fail 390 ms into its 500 ms sleep.
        tokio::time::sleep(INHIBIT - std::time::Duration::from_millis(110)).await;
        for cycle in 0..3 {
            let inhibited = pair.inhibit_and_wait_for_return().await;
            assert!(
                inhibited >= INHIBIT,
                "cycle {cycle}: inhibited for {inhibited:?}, configured {INHIBIT:?}"
            );
        }
        pair.rt.shutdown();
    }

    /// Right after the inhibit expires, a burst sends one probe to the worker, not its full
    /// share. A dropped probe lets one more through; a successful one restores the share.
    #[tokio::test]
    async fn half_open_worker_takes_one_request_until_the_probe_succeeds() {
        let pair = flaky_pair("half_open_one_probe").await;
        pair.inhibit_and_wait_for_return().await;
        let probe = pair.burst(100).await;
        assert_eq!(pair.dispatch.hits(BROKEN), 1, "one probe in flight");
        assert_eq!(pair.dispatch.hits(HEALTHY), 99);

        drop(probe);
        let streams = pair.burst(10).await;
        assert_eq!(pair.dispatch.hits(BROKEN), 2, "a dropped probe reopens it");

        pair.dispatch.answer_held();
        for stream in streams {
            let item = stream.unwrap().next().await.expect("one item");
            assert!(item.error.is_none());
        }
        let _streams = pair.burst(100).await;
        assert_eq!(
            pair.dispatch.hits(BROKEN),
            2 + 50,
            "full share after success"
        );
        pair.rt.shutdown();
    }

    #[tokio::test(start_paused = true)]
    async fn failed_probe_inhibits_again_for_the_full_duration() {
        let pair = flaky_pair("probe_failure").await;
        pair.inhibit_and_wait_for_return().await;
        // Fail the probe late in the shared reconcile tick.
        tokio::time::sleep(INHIBIT * 3 / 5).await;
        pair.dispatch.fail.store(true, Ordering::Relaxed);
        let failed_at = tokio::time::Instant::now();
        let results = pair.burst(2).await;
        assert_eq!(pair.dispatch.hits(BROKEN), 1);
        assert_eq!(results.iter().filter(|result| result.is_err()).count(), 1);
        assert!(
            !pair.client.instance_ids_free().contains(&BROKEN),
            "inhibited again"
        );

        pair.wait_until_free().await;
        let inhibited = failed_at.elapsed();
        assert_eq!(pair.dispatch.hits(BROKEN), 1, "no traffic while inhibited");
        assert!(
            inhibited >= INHIBIT,
            "inhibited again for {inhibited:?}, configured {INHIBIT:?}"
        );
        pair.rt.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn concurrent_burst_sends_at_most_one_probe() {
        let pair = flaky_pair("half_open_concurrent_burst").await;
        pair.inhibit_and_wait_for_return().await;
        let start = Arc::new(tokio::sync::Barrier::new(100));
        let tasks: Vec<_> = (0..100)
            .map(|_| {
                let (router, start) = (pair.router.clone(), start.clone());
                tokio::spawn(async move {
                    start.wait().await;
                    router.generate(SingleIn::new(0u64)).await
                })
            })
            .collect();
        let streams = futures::future::try_join_all(tasks).await.unwrap();
        assert!(streams.iter().all(|stream| stream.is_ok()));
        assert_eq!(
            pair.dispatch.hits(BROKEN),
            1,
            "one probe in a concurrent burst"
        );
        pair.rt.shutdown();
    }

    #[tokio::test]
    async fn lone_probing_worker_still_takes_requests() {
        let pair = flaky_workers("half_open_lone_worker", &[BROKEN]).await;
        pair.inhibit_and_wait_for_return().await;
        let streams = pair.burst(3).await;
        assert!(streams.iter().all(|stream| stream.is_ok()));
        assert_eq!(pair.dispatch.hits(BROKEN), 3);
        pair.rt.shutdown();
    }

    /// A probe from before a re-inhibit must not release the claim of the newer probe.
    #[tokio::test(start_paused = true)]
    async fn stale_probe_does_not_release_a_newer_claim() {
        let pair = flaky_pair("stale_probe_claim").await;
        pair.inhibit_and_wait_for_return().await;
        let ProbeClaim::Claimed(first) = pair.client.begin_probe(BROKEN) else {
            panic!("the half-open worker should be claimable");
        };
        assert!(
            pair.router.ensure_routable(BROKEN).is_ok(),
            "pinned requests still reach it"
        );

        pair.inhibit_and_wait_for_return().await;
        let ProbeClaim::Claimed(second) = pair.client.begin_probe(BROKEN) else {
            panic!("the half-open worker should be claimable again");
        };
        drop(first);
        assert!(matches!(pair.client.begin_probe(BROKEN), ProbeClaim::Busy));
        assert!(!pair.client.instance_ids_free().contains(&BROKEN));
        drop(second);
        assert!(pair.client.instance_ids_free().contains(&BROKEN));
        pair.rt.shutdown();
    }

    /// A probe stream that never yields stops holding the worker back after the inhibit
    /// duration; the next request probes it, and the old stream's drop changes nothing.
    #[tokio::test(start_paused = true)]
    async fn silent_probe_expires_after_the_inhibit_duration() {
        let pair = flaky_pair("silent_probe_expiry").await;
        pair.inhibit_and_wait_for_return().await;
        let silent = pair.burst(2).await;
        assert_eq!(pair.dispatch.hits(BROKEN), 1);
        assert!(!pair.client.instance_ids_free().contains(&BROKEN));

        tokio::time::sleep(INHIBIT).await;
        let _next = pair.burst(2).await;
        assert_eq!(
            pair.dispatch.hits(BROKEN),
            2,
            "a fresh probe after the deadline"
        );
        drop(silent);
        assert!(matches!(pair.client.begin_probe(BROKEN), ProbeClaim::Busy));
        assert!(!pair.client.instance_ids_free().contains(&BROKEN));
        pair.rt.shutdown();
    }
}
