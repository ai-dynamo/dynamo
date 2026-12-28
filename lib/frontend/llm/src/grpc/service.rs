// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod kserve;
pub mod openai;
pub mod tensor;

use std::{borrow::BorrowMut, sync::Arc};

use dynamo_runtime::engine::AsyncEngineContext;
use futures::{Stream, StreamExt};
use tonic::Status;

use dynamo_error::{http::SanitizedError, request_was_unavailable};
use dynamo_frontend_protocols::types::Annotated;
use dynamo_http_server::disconnect::ConnectionHandle;
use dynamo_metrics::request::{InflightGuard, RequestFailure, metric_error_type_for_class};

/// Map a dispatch error that is not a client-visible rejection onto its gRPC status.
///
/// Worker-scoped and pool-scoped unavailability both mean the request found no
/// servable worker, so both answer `UNAVAILABLE` (14) and let the client retry.
/// Anything else is a server fault and keeps `INTERNAL` (13). The unavailable
/// message is sanitized to match the HTTP frontends; only the internal arm keeps
/// the caller's context string.
pub(crate) fn dispatch_error_status(
    error: &(dyn std::error::Error + 'static),
    internal_context: &str,
) -> Status {
    if request_was_unavailable(error) {
        return Status::unavailable(SanitizedError::Unavailable.to_string());
    }
    Status::internal(format!("{internal_context}: {error}"))
}

pub(super) fn log_fold_error(error: &(dyn std::error::Error + 'static)) {
    let failure = dynamo_error::DynamoError::from(error);
    tracing::debug!(class = %failure.class(), reason = %failure.reason(), error = ?error, "Failed to fold completions stream");
}

/// This method will consume an AsyncEngineStream and monitor for disconnects or context cancellation.
/// This is gRPC variant of `monitor_for_disconnects` as that implementation has SSE specific handling.
/// Should decouple and reuse `monitor_for_disconnects`
///
/// Uses `tokio::select!` to choose between receiving responses from the source stream or detecting when
/// the context is stopped. If the context is stopped, we break the stream. If the source stream ends
/// naturally, we mark the request as successful and disarm the stream handle. No terminal event is
/// sent in either case.
pub fn grpc_monitor_for_disconnects<T>(
    stream: impl Stream<Item = Annotated<T>>,
    context: Arc<dyn AsyncEngineContext>,
    mut inflight_guard: impl BorrowMut<InflightGuard> + Send,
    mut stream_handle: ConnectionHandle,
) -> impl Stream<Item = Annotated<T>> {
    stream_handle.arm();
    inflight_guard
        .borrow_mut()
        .mark_error(dynamo_metrics::request::ErrorType::Cancelled);
    async_stream::stream! {
        let mut failed = false;
        tokio::pin!(stream);
        loop {
            tokio::select! {
                event = stream.next() => {
                    match event {
                        Some(response) => {
                            if let Some(error) = &response.error {
                                inflight_guard.borrow_mut().mark_failure(
                                    metric_error_type_for_class(error.class()),
                                    RequestFailure::from_error(error),
                                );
                                failed = true;
                            } else if response.is_error() {
                                let error = dynamo_error::DynamoError::msg("unknown error");
                                inflight_guard.borrow_mut().mark_failure(
                                    metric_error_type_for_class(error.class()),
                                    RequestFailure::from_error(&error),
                                );
                                failed = true;
                            }
                            yield response;
                        }
                        None => {
                            // Stream ended normally
                            if !failed {
                                inflight_guard.borrow_mut().mark_ok();
                            }
                            stream_handle.disarm();
                            break;
                        }
                    }
                }
                _ = context.stopped() => {
                    tracing::trace!("Context stopped; breaking stream");
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::error::{DynamoError, ErrorType};

    fn error(error_type: ErrorType) -> anyhow::Error {
        DynamoError::builder()
            .error_type(error_type)
            .message("boom")
            .build()
            .into()
    }

    #[test]
    fn unavailable_dispatch_errors_map_to_grpc_unavailable() {
        for error_type in [ErrorType::WorkerUnavailable, ErrorType::Unavailable] {
            let status = dispatch_error_status(error(error_type).as_ref(), "ctx");
            assert_eq!(status.code(), tonic::Code::Unavailable, "{error_type}");
            assert_eq!(status.message(), "Service temporarily unavailable");
        }
    }

    #[test]
    fn other_dispatch_errors_stay_internal_with_context() {
        let status = dispatch_error_status(error(ErrorType::Unknown).as_ref(), "ctx");
        assert_eq!(status.code(), tonic::Code::Internal);
        assert!(status.message().starts_with("ctx: "));
    }
}

// Kept apart from `mod tests` so the monitor cases stay independent of the
// `dispatch_error_status` cases.
#[cfg(test)]
mod monitor_tests {
    use super::*;
    use dynamo_frontend_protocols::openai::completions::NvCreateCompletionResponse;
    use dynamo_http_server::disconnect::create_connection_monitor;
    use dynamo_metrics::request::{
        CancellationLabels, Endpoint, ErrorType, Metrics, RequestType, Status as RequestStatus,
    };
    use dynamo_runtime::pipeline::context::Controller;
    use std::time::Duration;

    const MODEL: &str = "grpc-monitor-model";

    struct Fixture {
        metrics: Arc<Metrics>,
        context: Arc<Controller>,
        endpoint: Endpoint,
    }

    impl Fixture {
        fn labels(&self) -> CancellationLabels {
            CancellationLabels {
                model: MODEL.to_string(),
                endpoint: self.endpoint.to_string(),
                request_type: "stream".to_string(),
            }
        }

        fn request_count(&self, status: RequestStatus, error_type: ErrorType) -> u64 {
            self.metrics.get_request_counter(
                MODEL,
                &self.endpoint,
                &RequestType::Stream,
                &status,
                &error_type,
            )
        }

        // The connection monitor task reacts to handle drops asynchronously.
        async fn assert_killed(&self) {
            tokio::time::timeout(Duration::from_secs(1), self.context.killed())
                .await
                .expect("dropping an armed stream handle must kill the context");
            assert_eq!(self.metrics.get_client_disconnect_count(), 1);
            assert_eq!(self.metrics.get_cancellation_count(&self.labels()), 1);
        }

        async fn assert_not_killed(&self) {
            assert!(
                tokio::time::timeout(Duration::from_millis(100), self.context.killed())
                    .await
                    .is_err(),
                "a disarmed stream handle must not kill the context"
            );
            assert_eq!(self.metrics.get_client_disconnect_count(), 0);
            assert_eq!(self.metrics.get_cancellation_count(&self.labels()), 0);
        }

        fn assert_counted(&self, success: bool) {
            assert_eq!(self.metrics.get_inflight_count(MODEL), 0);
            let (ok, err) = if success { (1, 0) } else { (0, 1) };
            assert_eq!(
                self.request_count(RequestStatus::Success, ErrorType::None),
                ok
            );
            assert_eq!(
                self.request_count(RequestStatus::Error, ErrorType::Cancelled),
                err
            );
        }
    }

    // Mirrors the handler setup: real metrics, guard, context and connection
    // monitor; the connection handle is disarmed once the stream is built.
    async fn setup(endpoint: Endpoint) -> (Fixture, InflightGuard, ConnectionHandle) {
        let fixture = Fixture {
            metrics: Arc::new(Metrics::new()),
            context: Arc::new(Controller::default()),
            endpoint,
        };
        let (mut connection_handle, stream_handle) = create_connection_monitor(
            fixture.context.clone(),
            Some(fixture.metrics.clone()),
            fixture.labels(),
        )
        .await;
        let guard =
            fixture
                .metrics
                .clone()
                .create_inflight_guard(MODEL, fixture.endpoint, true, "req");
        connection_handle.disarm();
        drop(connection_handle);
        assert_eq!(fixture.metrics.get_inflight_count(MODEL), 1);
        (fixture, guard, stream_handle)
    }

    // The monitor never reads the payload, so data-less items exercise it for
    // any response type.
    fn items<T>(count: usize) -> impl Stream<Item = Annotated<T>> {
        futures::stream::iter((0..count).map(|i| Annotated {
            data: None,
            id: Some(i.to_string()),
            event: None,
            comment: None,
            error: None,
        }))
    }

    async fn normal_eof<T>(endpoint: Endpoint) {
        let (f, guard, handle) = setup(endpoint).await;
        let ids: Vec<_> =
            grpc_monitor_for_disconnects(items::<T>(3), f.context.clone(), guard, handle)
                .map(|item| item.id)
                .collect()
                .await;
        assert_eq!(ids, ["0", "1", "2"].map(|id| Some(id.to_string())));
        f.assert_counted(true);
        f.assert_not_killed().await;
    }

    async fn context_stop<T>(endpoint: Endpoint) {
        let (f, guard, handle) = setup(endpoint).await;
        let mut monitored = Box::pin(grpc_monitor_for_disconnects(
            futures::stream::pending::<Annotated<T>>(),
            f.context.clone(),
            guard,
            handle,
        ));
        assert!(futures::poll!(monitored.next()).is_pending());
        f.context.stop_generating();
        let next = tokio::time::timeout(Duration::from_secs(1), monitored.next())
            .await
            .expect("a stopped context must end the stream");
        assert!(next.is_none());
        drop(monitored);
        f.assert_counted(false);
        f.assert_killed().await;
    }

    async fn drop_unconsumed<T>(endpoint: Endpoint) {
        let (f, guard, handle) = setup(endpoint).await;
        let monitored =
            grpc_monitor_for_disconnects(items::<T>(3), f.context.clone(), guard, handle);
        drop(monitored);
        f.assert_counted(false);
        f.assert_killed().await;
    }

    async fn drop_partly_consumed<T>(endpoint: Endpoint) {
        let (f, guard, handle) = setup(endpoint).await;
        let mut monitored = Box::pin(grpc_monitor_for_disconnects(
            items::<T>(3),
            f.context.clone(),
            guard,
            handle,
        ));
        let first = monitored.next().await.expect("first item");
        assert_eq!(first.id.as_deref(), Some("0"));
        drop(monitored);
        f.assert_counted(false);
        f.assert_killed().await;
    }

    async fn run_all_monitor_cases<T>(endpoint: Endpoint) {
        normal_eof::<T>(endpoint).await;
        context_stop::<T>(endpoint).await;
        drop_unconsumed::<T>(endpoint).await;
        drop_partly_consumed::<T>(endpoint).await;
    }

    #[tokio::test]
    async fn annotated_failure_survives_eof_and_keeps_its_completion_cause() {
        use std::io::{Read, Seek, SeekFrom};

        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let mut output = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_max_level(tracing::Level::DEBUG)
            .without_time()
            .with_writer(output.try_clone().unwrap())
            .finish();
        let _subscriber = tracing::subscriber::set_default(subscriber);
        for (error, error_type, level, class, reason) in [
            (
                Some(
                    dynamo_error::DynamoError::builder()
                        .class(dynamo_error::ErrorClass::WorkerUnavailable)
                        .build(),
                ),
                ErrorType::Unavailable,
                "WARN",
                "Unavailable",
                "backend.worker_unavailable",
            ),
            (
                None,
                ErrorType::Internal,
                "ERROR",
                "Internal",
                "runtime.unclassified",
            ),
        ] {
            output.set_len(0).unwrap();
            output.seek(SeekFrom::Start(0)).unwrap();
            let (fixture, mut guard, handle) = setup(Endpoint::Tensor).await;
            let stream = futures::stream::iter([Annotated::<()> {
                data: None,
                id: None,
                event: Some("error".into()),
                comment: Some(vec!["legacy backend failure".into()]),
                error,
            }]);
            let items: Vec<_> =
                grpc_monitor_for_disconnects(stream, fixture.context.clone(), &mut guard, handle)
                    .collect()
                    .await;
            assert_eq!(items.len(), 1);
            assert_eq!(guard.error_type(), &error_type);
            drop(guard);
            assert_eq!(fixture.request_count(RequestStatus::Error, error_type), 1);
            assert_eq!(
                fixture.request_count(RequestStatus::Success, ErrorType::None),
                0
            );
            output.seek(SeekFrom::Start(0)).unwrap();
            let mut logs = String::new();
            output.read_to_string(&mut logs).unwrap();
            let completed = logs
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .find(|event| event["fields"]["message"] == "request completed")
                .unwrap();
            assert_eq!(completed["level"], level);
            assert_eq!(completed["fields"]["class"], class);
            assert_eq!(completed["fields"]["reason"], reason);
            assert_eq!(completed["fields"]["request_id"], "req");
        }
    }

    #[tokio::test]
    async fn grpc_monitor_lifecycle() {
        run_all_monitor_cases::<NvCreateCompletionResponse>(Endpoint::Completions).await;
    }
}
