// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt;

use super::PushRouter;
use crate::{
    engine::{AsyncEngineContextProvider, Data, ResponseStream},
    error::{BackendError, DynamoError, ErrorType, match_error_chain},
    pipeline::{
        ManyOut,
        error::PipelineError,
        network::egress::route_span::{error_type_from_chain, record_route_error, wrap_route_span},
    },
    protocols::maybe_error::MaybeError,
};

/// The stable reason of a worker's overload refusal.
///
/// Across the request plane a refusal keeps its semantic class and reason but
/// decodes with the legacy type `ResourceExhausted`, which it shares with
/// pool-wide exhaustion (`capacity.pool_exhausted`), so the reason, not the
/// legacy type, identifies a worker-scoped overload.
const WORKER_OVERLOADED_REASON: &str = "capacity.worker_overloaded";

/// A worker's overload refusal, wherever it appears in an error chain.
///
/// A worker refusing a request it has no capacity for is backpressure from a
/// healthy worker. The refusal reaches the router as the cause of a pre-stream
/// `CannotConnect`, so only a walk of the whole chain finds it.
fn worker_overload<'a>(err: &'a (dyn std::error::Error + 'static)) -> Option<&'a DynamoError> {
    let mut current = Some(err);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && error.class() == ErrorType::CapacityExhausted
            && error.reason().as_str() == WORKER_OVERLOADED_REASON
        {
            return Some(error);
        }
        current = error.source();
    }
    None
}

/// Whether a worker's overload appears anywhere in an error chain: see
/// [`worker_overload`].
fn is_worker_overloaded(err: &(dyn std::error::Error + 'static)) -> bool {
    worker_overload(err).is_some()
}

/// The stable reason of a request-level deadline. On the wire its class,
/// `DeadlineExceeded`, folds into the legacy type `ResponseTimeout`, which it
/// shares with a stalled backend (`backend.response_timeout`).
const REQUEST_DEADLINE_EXCEEDED_REASON: &str = "request.deadline_exceeded";

/// Whether a request-level deadline appears anywhere in an error chain: the
/// request ran out of time, not the worker that reported it.
fn is_request_deadline(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(err);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && error.class() == ErrorType::DeadlineExceeded
            && error.reason().as_str() == REQUEST_DEADLINE_EXCEEDED_REASON
        {
            return true;
        }
        current = error.source();
    }
    false
}

/// Check if an error chain indicates the worker should be reported as down.
///
/// Never for a chain that carries a worker's overload, whatever wraps it: see
/// [`is_worker_overloaded`]. Nor for a request-level deadline: see
/// [`is_request_deadline`].
pub(super) fn is_inhibited(err: &(dyn std::error::Error + 'static)) -> bool {
    const INHIBITED: &[ErrorType] = &[
        ErrorType::CannotConnect,
        ErrorType::Disconnected,
        ErrorType::ConnectionTimeout,
        ErrorType::ResponseTimeout,
        ErrorType::Backend(BackendError::EngineShutdown),
        // A stream that ends mid-generation means this worker dropped the
        // request. Quarantine it, or a migration retry can reselect the same
        // worker before discovery removal catches up.
        ErrorType::Backend(BackendError::StreamIncomplete),
        // The addressed server has no handler for this instance: discovery is
        // stale or the worker is shutting down. Same reasoning as above.
        ErrorType::WorkerUnavailable,
    ];
    // Pre-stream request rejections can carry an outer CannotConnect wrapper.
    // A `Conflict` is a worker refusing a request id it is still serving.
    // `PayloadTooLarge` is a size limit the worker enforced on this request.
    !is_worker_overloaded(err)
        && !is_request_deadline(err)
        && match_error_chain(
            err,
            INHIBITED,
            &[
                ErrorType::InvalidRequest,
                ErrorType::InvalidArgument,
                ErrorType::PayloadTooLarge,
                ErrorType::Backend(BackendError::InvalidArgument),
                ErrorType::Conflict,
            ],
        )
}

fn parse_timeout_env(var: &str) -> Option<std::time::Duration> {
    std::env::var(var)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(std::time::Duration::from_secs)
}

/// Read the backend response inactivity timeout from the environment.
/// Reuses `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS` — the same env var
/// as the HTTP-layer safety net in `disconnect.rs`.
pub(super) fn response_inactivity_timeout() -> Option<std::time::Duration> {
    parse_timeout_env(crate::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS)
}

/// Read the response-stream establish timeout from the environment.
pub(super) fn response_stream_establish_timeout() -> Option<std::time::Duration> {
    parse_timeout_env(
        crate::config::environment_names::response_plane::DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS,
    )
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Reject early if the selected worker is overloaded and fault detection
    /// is enabled. The request_id is only used for the debug-level "checked
    /// worker overload state" trace; pass an empty string from callers that
    /// don't have one handy.
    pub(super) fn check_workers_available(
        &self,
        instance_id: u64,
        request_id: &str,
    ) -> anyhow::Result<()> {
        if !self.fault_detection_enabled {
            return Ok(());
        }
        let routing_instances = self.client.routing_instances();
        let selected_worker_overloaded = routing_instances.is_overloaded(instance_id);
        let counts = routing_instances.counts();
        if tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                request_id,
                instance_id,
                router_mode = ?self.router_mode,
                free_workers = counts.free,
                overloaded_workers = counts.overloaded,
                total_workers = counts.discovered,
                selected_worker_overloaded,
                "checked worker overload state"
            );
        }
        if !selected_worker_overloaded {
            return Ok(());
        }
        tracing::warn!(
            instance_id,
            overloaded_workers = counts.overloaded,
            total_workers = counts.discovered,
            "Rejecting request: selected worker is overloaded"
        );
        let cause = PipelineError::ServiceOverloaded(
            "Selected worker is overloaded, please retry later".into(),
        );
        Err(DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("Selected worker is overloaded, please retry later")
            .cause(cause)
            .build()
            .into())
    }

    fn handle_pre_stream_error(
        &self,
        err: &(dyn std::error::Error + 'static),
        instance_id: u64,
        route_span: &tracing::Span,
    ) {
        record_route_error(route_span, err);
        if !self.fault_detection_enabled {
            return;
        }
        // Overload first: a worker's refusal arrives as the cause of a
        // pre-stream `CannotConnect`, which on its own would report a healthy
        // worker down.
        if let Some(refusal) = worker_overload(err) {
            match refusal.error_type() {
                // Backpressure from one DP rank. The worker's other ranks may
                // still have room, which a lease on the whole worker would
                // withhold.
                ErrorType::WorkerRankOverloaded(dp_rank) => tracing::debug!(
                    instance_id,
                    dp_rank,
                    class = %refusal.class(),
                    reason = %refusal.reason(),
                    "Leaving instance routable: overload is limited to one DP rank"
                ),
                _ if self.router_mode.is_direct_routing() => tracing::debug!(
                    instance_id,
                    class = %refusal.class(),
                    reason = %refusal.reason(),
                    "Leaving instance routable in direct mode; returning refusal to caller"
                ),
                // Backpressure: the worker said "my queue is full, retry later".
                // A bounded lease prevents an immediate retry loop. Fresh monitor
                // data clears the lease early. Lease expiry permits a recovery
                // probe when load events remain unchanged. This is not a fault
                // quarantine.
                _ => {
                    tracing::debug!(
                        instance_id,
                        class = %refusal.class(),
                        reason = %refusal.reason(),
                        "Marking instance overloaded due to backpressure"
                    );
                    self.client.mark_overloaded_immediate(instance_id);
                }
            }
        } else if is_inhibited(err) {
            tracing::debug!(
                instance_id,
                error_type = ?error_type_from_chain(err),
                "Reporting instance down due to error"
            );
            self.client.report_instance_down(instance_id);
        }
    }

    /// Wrap a dispatched stream with fault detection + inactivity timeout.
    /// `is_inhibited` errors trigger `report_instance_down`; the timeout
    /// (driven by `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS`) yields a synthetic
    /// `ResponseTimeout` and quarantines the worker.
    pub(super) fn wrap_with_fault_detection(
        &self,
        stream: anyhow::Result<ManyOut<U>>,
        instance_id: u64,
        route_span: tracing::Span,
    ) -> anyhow::Result<ManyOut<U>> {
        let stream = match stream {
            Ok(stream) => stream,
            Err(err) => {
                self.handle_pre_stream_error(err.as_ref(), instance_id, &route_span);
                return Err(err);
            }
        };

        if !self.fault_detection_enabled {
            return Ok(wrap_route_span(stream, route_span));
        }

        let engine_ctx = stream.context();
        let client = self.client.clone();
        let client_for_timeout = self.client.clone();
        let stream = stream.map(move |res| {
            if let Some(err) = res.err()
                && is_inhibited(&err)
            {
                tracing::debug!(
                    instance_id,
                    class = %err.class(),
                    reason = %err.reason(),
                    "Reporting instance down due to migratable error"
                );
                client.report_instance_down(instance_id);
            }
            res
        });

        let stream: Pin<Box<dyn Stream<Item = U> + Send>> =
            if let Some(timeout) = self.response_timeout {
                Box::pin(async_stream::stream! {
                    let mut inner = Box::pin(stream);
                    loop {
                        tokio::select! {
                            biased;
                            item = inner.next() => {
                                match item {
                                    Some(item) => yield item,
                                    None => break,
                                }
                            }
                            () = tokio::time::sleep(timeout) => {
                                tracing::warn!(
                                    instance_id,
                                    timeout_secs = timeout.as_secs(),
                                    "backend response inactivity timeout — quarantining worker"
                                );
                                client_for_timeout.report_instance_down(instance_id);
                                yield U::from_err(
                                    DynamoError::builder()
                                        .error_type(ErrorType::ResponseTimeout)
                                        .message("backend response inactivity timeout")
                                        .build()
                                );
                                break;
                            }
                        }
                    }
                })
            } else {
                Box::pin(stream)
            };

        Ok(wrap_route_span(
            ResponseStream::new(stream, engine_ctx),
            route_span,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DistributedRuntime, Runtime,
        component::Client,
        distributed::DistributedConfig,
        pipeline::{
            ResponseStream,
            context::Context,
            network::egress::push_router::{
                PushRouterOptions, RouterMode,
                test_support::{
                    RecordingDispatch, TestResponse, options_test_client, poll_until,
                    test_selectors,
                },
            },
        },
    };

    /// A mid-generation stream end means the worker dropped the request, so it
    /// must quarantine — otherwise a migration retry can reselect the same
    /// worker before discovery removal catches up.
    ///
    /// This pins `is_inhibited` against the migration layer's migratable set:
    /// a worker fault that is migratable must also inhibit, or migration
    /// bounces off the same dead worker.
    #[test]
    fn stream_incomplete_quarantines_the_worker() {
        let err = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::StreamIncomplete))
            .message("stream ended before generation completed")
            .build();
        assert!(
            is_inhibited(&err),
            "StreamIncomplete must inhibit; it is migratable, so leaving it out \
             lets a retry reselect the failed worker"
        );

        let cancelled = DynamoError::builder()
            .error_type(ErrorType::Cancelled)
            .message("client went away")
            .build();
        assert!(
            !is_inhibited(&cancelled),
            "client cancellation is not a worker fault"
        );
    }

    #[test]
    fn worker_unavailable_quarantines_the_worker() {
        let err = DynamoError::builder()
            .error_type(ErrorType::WorkerUnavailable)
            .message("Server unavailable: unknown endpoint a/generate")
            .build();
        assert!(is_inhibited(&err));
    }

    /// A size rejection is the request's fault, not the worker's, whether it
    /// arrives on its own or as the cause of a pre-stream `CannotConnect`.
    #[test]
    fn size_rejection_never_quarantines_the_worker() {
        use crate::pipeline::network::egress::tcp_client::max_message_size_error;

        let rejection = || max_message_size_error(std::io::Error::other("7315 bytes"));
        assert!(!is_inhibited(&rejection()));
        let wrapped = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("Worker generate() failed before response stream")
            .cause(rejection())
            .build();
        assert!(!is_inhibited(&wrapped));
    }

    #[test]
    fn transport_failure_with_raw_cause_quarantines_the_worker() {
        let error = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("NATS request failed")
            .cause(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "connection refused",
            ))
            .build();

        assert!(is_inhibited(&error), "{error:#}");
    }

    /// A worker's admission refusal as the gate raises it, in process: for
    /// the whole worker, or for DP rank `dp_rank` alone.
    fn refusal(dp_rank: Option<u32>) -> DynamoError {
        DynamoError::builder()
            .error_type(
                dp_rank.map_or(ErrorType::WorkerOverloaded, ErrorType::WorkerRankOverloaded),
            )
            .message("Server overloaded: worker at capacity")
            .build()
    }

    /// The same refusal as the request plane delivers it: carried as JSON in
    /// the response prologue, then made the cause of a pre-stream
    /// `CannotConnect`.
    fn admission_refusal(dp_rank: Option<u32>) -> DynamoError {
        use crate::pipeline::network::{ResponseStreamPrologue, StreamPrologueError};

        let prologue = ResponseStreamPrologue {
            error: Some("Server overloaded: worker at capacity".to_string()),
            typed_error: Some(refusal(dp_rank)),
        };
        let delivered: ResponseStreamPrologue =
            serde_json::from_slice(&serde_json::to_vec(&prologue).unwrap()).unwrap();
        crate::pipeline::network::egress::addressed_router::pre_stream_failure_error(
            StreamPrologueError::new(
                "Server overloaded: worker at capacity",
                delivered
                    .typed_error
                    .expect("the prologue keeps the typed refusal"),
            ),
        )
    }

    /// The overload is found through the `CannotConnect` that wraps it — by
    /// its reason, since the wire decodes its legacy type as the pool-wide
    /// `ResourceExhausted` — and it never inhibits the worker, whether it
    /// applies to the whole worker or names one DP rank, which it keeps.
    /// Pool-wide exhaustion is not a worker's refusal, and a `CannotConnect`
    /// without one is still a connection fault.
    #[test]
    fn a_wrapped_overload_is_backpressure_not_a_fault() {
        let delivered = admission_refusal(None);
        assert_eq!(
            delivered.error_type(),
            ErrorType::CannotConnect,
            "the outer type is unchanged"
        );
        let cause = std::error::Error::source(&delivered)
            .and_then(|source| source.downcast_ref::<DynamoError>())
            .expect("the worker's refusal is the cause");
        assert_eq!(cause.error_type(), ErrorType::ResourceExhausted);
        assert_eq!(cause.reason().as_str(), WORKER_OVERLOADED_REASON);
        assert!(is_worker_overloaded(&delivered));
        assert!(!is_inhibited(&delivered));

        let rank = admission_refusal(Some(4));
        assert_eq!(rank.error_type(), ErrorType::CannotConnect);
        assert!(!is_inhibited(&rank));
        assert_eq!(
            worker_overload(&rank).unwrap().error_type(),
            ErrorType::WorkerRankOverloaded(4)
        );

        let local = refusal(None);
        assert_eq!(local.reason().as_str(), WORKER_OVERLOADED_REASON);
        assert!(is_worker_overloaded(&local));
        assert!(!is_inhibited(&local));

        let pool_exhausted = DynamoError::builder()
            .error_type(ErrorType::ResourceExhausted)
            .message("All workers are busy, please retry later")
            .build();
        assert!(!is_worker_overloaded(&pool_exhausted));

        let connection_failure = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("connection refused")
            .build();
        assert!(!is_worker_overloaded(&connection_failure));
        assert!(is_inhibited(&connection_failure));
    }

    /// Through the router's own fault detection, on one client: a refusal
    /// that names one DP rank leaves the worker selectable for its other work,
    /// while a whole-worker refusal — as an older worker's, which names none,
    /// also is — marks it overloaded, except in direct mode. Time is held still
    /// throughout, so no lease can lapse between a refusal and the check after
    /// it. Neither reports the worker down; a real connection failure still does.
    #[tokio::test]
    async fn fault_detection_marks_only_a_whole_worker_refusal_overloaded_and_never_down() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_admission_refusal_fault_detection".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        assert!(poll_until(|| client.instance_ids_avail().contains(&instance_id)).await);
        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let direct =
            PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::Direct)
                .await
                .unwrap();

        let refuse = |router: &PushRouter<u64, TestResponse>, dp_rank: Option<u32>| {
            let error = router
                .wrap_with_fault_detection(
                    Err(admission_refusal(dp_rank).into()),
                    instance_id,
                    tracing::Span::none(),
                )
                .expect_err("the refusal propagates");
            assert!(
                is_worker_overloaded(error.as_ref()),
                "the overload survives for the frontend to map"
            );
        };
        let overloaded = || {
            client
                .overloaded_instance_ids()
                .is_some_and(|overloaded| overloaded.contains(&instance_id))
        };

        tokio::time::pause();
        refuse(&direct, None);
        assert!(!overloaded(), "a refusal in direct mode marks nothing");
        refuse(&router, Some(4));
        assert!(!overloaded(), "a refusal for one rank marks nothing");
        assert!(
            router
                .check_workers_available(instance_id, "sibling")
                .is_ok(),
            "so the same router still dispatches the worker's other work"
        );
        refuse(&router, None);
        assert!(overloaded(), "a whole-worker refusal marks it overloaded");
        assert!(
            router.check_workers_available(instance_id, "next").is_err(),
            "so the same router holds new work for it back"
        );
        tokio::time::resume();
        assert!(
            client.instance_ids_avail().contains(&instance_id),
            "a refusing worker is never reported down"
        );

        let connection_failure = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("connection refused")
            .build();
        let _ = router.wrap_with_fault_detection(
            Err(connection_failure.into()),
            instance_id,
            tracing::Span::none(),
        );
        assert!(
            !client.instance_ids_avail().contains(&instance_id),
            "a real connection failure still reports the worker down"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn fault_detection_logs_do_not_expose_worker_diagnostics() {
        use std::io::{Read, Seek, SeekFrom};
        use tracing::instrument::WithSubscriber;

        let _interest_guard = crate::test_utils::tracing_interest_guard();
        const SECRET: &str = "opaque:///private-reference?token=private-token";
        let (client, rt) = options_test_client("test_fault_log_privacy").await;
        let instance_id = client.instance_ids()[0];
        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let direct = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::Direct)
            .await
            .unwrap();
        let mut output = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .without_time()
            .with_ansi(false)
            .with_writer(output.try_clone().unwrap())
            .finish();

        async {
            for (router, dp_rank) in [(&direct, None), (&router, Some(4)), (&router, None)] {
                let error = DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(SECRET)
                    .cause(
                        DynamoError::builder()
                            .error_type(dp_rank.map_or(
                                ErrorType::WorkerOverloaded,
                                ErrorType::WorkerRankOverloaded,
                            ))
                            .message(SECRET)
                            .build(),
                    )
                    .build();
                let returned = router
                    .wrap_with_fault_detection(
                        Err(error.into()),
                        instance_id,
                        tracing::Span::none(),
                    )
                    .unwrap_err();
                assert!(returned.to_string().contains(SECRET));
                assert!(is_worker_overloaded(returned.as_ref()));
            }
            let fault = DynamoError::builder()
                .error_type(ErrorType::CannotConnect)
                .message(SECRET)
                .build();
            let returned = router
                .wrap_with_fault_detection(
                    Err(fault.clone().into()),
                    instance_id,
                    tracing::Span::none(),
                )
                .unwrap_err();
            assert!(returned.to_string().contains(SECRET));
            let response = TestResponse::from_err(fault);
            let input = ResponseStream::new(
                Box::pin(tokio_stream::iter([response])),
                Context::new(()).context(),
            );
            let mut stream = router
                .wrap_with_fault_detection(Ok(input), instance_id, tracing::Span::none())
                .unwrap();
            let returned = stream.next().await.unwrap().err().unwrap();
            assert_eq!(returned.message(), SECRET);
        }
        .with_subscriber(subscriber)
        .await;

        output.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        output.read_to_string(&mut logs).unwrap();
        assert!(logs.contains("Leaving instance"), "{logs}");
        assert!(logs.contains("Marking instance"), "{logs}");
        assert!(logs.contains("Reporting instance"), "{logs}");
        for secret in [SECRET, "private-reference", "private-token"] {
            assert!(!logs.contains(secret), "worker diagnostic leaked: {logs}");
        }
        assert!(logs.contains("capacity.worker_overloaded"), "{logs}");
        assert!(
            logs.contains(&format!("instance_id={instance_id}")),
            "{logs}"
        );
        rt.shutdown();
    }

    #[test]
    fn pre_stream_failure_preserves_worker_health_classification() {
        use crate::pipeline::network::{
            StreamPrologueError, egress::addressed_router::pre_stream_failure_error,
        };

        for (error_type, expected_type, is_worker_fault) in [
            (ErrorType::InvalidRequest, ErrorType::InvalidRequest, false),
            (
                ErrorType::InvalidArgument,
                ErrorType::InvalidArgument,
                false,
            ),
            (
                ErrorType::Backend(BackendError::InvalidArgument),
                ErrorType::Backend(BackendError::InvalidArgument),
                false,
            ),
            (ErrorType::Conflict, ErrorType::CannotConnect, false),
            (ErrorType::NotImplemented, ErrorType::NotImplemented, false),
            (
                ErrorType::PayloadTooLarge,
                ErrorType::PayloadTooLarge,
                false,
            ),
            (ErrorType::Internal, ErrorType::CannotConnect, true),
            (
                ErrorType::Backend(BackendError::Unknown),
                ErrorType::CannotConnect,
                true,
            ),
            (ErrorType::CannotConnect, ErrorType::CannotConnect, true),
            (ErrorType::Unavailable, ErrorType::CannotConnect, true),
        ] {
            let rejection = DynamoError::builder()
                .error_type(error_type)
                .message("native request failed")
                .build();
            let error =
                pre_stream_failure_error(StreamPrologueError::new("Generate Error", rejection));
            assert_eq!(is_inhibited(&error), is_worker_fault, "{error_type:?}");
            assert_eq!(
                crate::pipeline::network::egress::route_span::error_type_from_chain(&error),
                expected_type,
                "unexpected route classification for {error_type:?}: {error}"
            );
        }
    }

    /// On the wire a request-level deadline shares the legacy type
    /// `ResponseTimeout` with a stalled backend. Only the stalled backend is a
    /// worker fault, including from a worker that sends no class or reason.
    #[test]
    fn a_request_deadline_is_not_a_stalled_backend() {
        let wire_roundtrip = |err: DynamoError| -> DynamoError {
            serde_json::from_slice(&serde_json::to_vec(&err).unwrap()).unwrap()
        };

        let deadline = wire_roundtrip(
            DynamoError::builder()
                .class(ErrorType::DeadlineExceeded)
                .message("Timeout loading image")
                .build(),
        );
        assert_eq!(deadline.error_type(), ErrorType::ResponseTimeout);
        assert!(!is_inhibited(&deadline));

        let legacy: DynamoError = serde_json::from_str(
            r#"{"error_type":"ResponseTimeout","message":"legacy worker stall"}"#,
        )
        .unwrap();
        assert!(is_inhibited(&legacy));
    }

    #[tokio::test]
    async fn stream_request_deadline_leaves_the_worker_routable() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_stream_request_deadline".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint
            .client_with_inhibited_duration(std::time::Duration::from_secs(3600))
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_routable_instances().await.unwrap()[0].id();
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(std::sync::Arc::new(RecordingDispatch::default())),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let deliver = |err: DynamoError| {
            let decoded: DynamoError =
                serde_json::from_slice(&serde_json::to_vec(&err).unwrap()).unwrap();
            let input = ResponseStream::new(
                Box::pin(tokio_stream::iter([TestResponse::from_err(decoded)])),
                Context::new(()).context(),
            );
            router
                .wrap_with_fault_detection(Ok(input), instance_id, tracing::Span::none())
                .unwrap()
        };

        let deadline = DynamoError::builder()
            .class(ErrorType::DeadlineExceeded)
            .message("Timeout loading image")
            .build();
        let returned = deliver(deadline).next().await.unwrap().err().unwrap();
        assert_eq!(returned.reason().as_str(), REQUEST_DEADLINE_EXCEEDED_REASON);
        assert!(client.instance_ids_avail().contains(&instance_id));

        let response_timeout = DynamoError::builder()
            .error_type(ErrorType::ResponseTimeout)
            .message("backend response inactivity timeout")
            .build();
        deliver(response_timeout).next().await.unwrap();
        assert!(!client.instance_ids_avail().contains(&instance_id));

        rt.shutdown();
    }
}
