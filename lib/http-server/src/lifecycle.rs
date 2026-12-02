// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::body::{Body, Bytes, HttpBody};
use axum::http::Response;
use http_body::{Frame, SizeHint};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;
use tokio::sync::Notify;

/// Middleware that echoes `x-request-id` from request to response headers.
pub async fn echo_request_id_header(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let x_request_id = request.headers().get("x-request-id").cloned();
    let mut response = next.run(request).await;
    if let Some(value) = x_request_id {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

/// Lifecycle stage for the HTTP frontend.
///
/// The stage gates readiness and request admission separately from the runtime
/// cancellation token so the frontend can stop accepting new requests before
/// tearing down discovery and transport state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServiceStage {
    /// The frontend is ready to admit new inference requests.
    Ready = 0,
    /// The frontend is rejecting new requests while admitted responses drain.
    Draining = 1,
    /// The frontend is cancelling runtime state and shutting down.
    Stopping = 2,
    /// The frontend is starting up and not yet ready to admit requests.
    Starting = 3,
}

impl ServiceStage {
    fn as_u8(self) -> u8 {
        self as u8
    }

    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Ready,
            1 => Self::Draining,
            3 => Self::Starting,
            _ => Self::Stopping,
        }
    }
}

impl std::fmt::Display for ServiceStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready => f.write_str("ready"),
            Self::Draining => f.write_str("draining"),
            Self::Stopping => f.write_str("stopping"),
            Self::Starting => f.write_str("starting"),
        }
    }
}

/// Shared HTTP frontend lifecycle and inflight request tracker.
///
/// `ServiceObserver` is shared by HTTP handlers, health endpoints, and the
/// shutdown path. It lets shutdown first mark the frontend as draining, then
/// wait for admitted inference response bodies to complete before cancelling
/// runtime state.
#[derive(Debug)]
pub struct ServiceObserver {
    stage: AtomicU8,
    inflight_inference: AtomicU64,
    inflight_zero: Notify,
}

impl Default for ServiceObserver {
    fn default() -> Self {
        Self::new(ServiceStage::Ready)
    }
}

impl ServiceObserver {
    fn new(initial: ServiceStage) -> Self {
        Self {
            stage: AtomicU8::new(initial.as_u8()),
            inflight_inference: AtomicU64::new(0),
            inflight_zero: Notify::new(),
        }
    }

    /// Create an observer that starts in [`ServiceStage::Starting`] until the
    /// caller marks it ready via [`Self::mark_ready`].
    pub fn starting() -> Self {
        Self::new(ServiceStage::Starting)
    }

    /// Return the current frontend lifecycle stage.
    pub fn stage(&self) -> ServiceStage {
        ServiceStage::from_u8(self.stage.load(Ordering::Acquire))
    }

    /// Return true when the frontend should admit new inference requests.
    pub fn is_ready(&self) -> bool {
        self.stage() == ServiceStage::Ready
    }

    /// Return true once draining or stopping has begun.
    pub fn is_draining_or_stopping(&self) -> bool {
        matches!(
            self.stage(),
            ServiceStage::Draining | ServiceStage::Stopping
        )
    }

    /// Transition from [`ServiceStage::Starting`] to [`ServiceStage::Ready`].
    ///
    /// Returns `true` if the stage is now `Ready`, or `false` if draining or
    /// stopping has already begun (which is irreversible).
    pub fn mark_ready(&self) -> bool {
        let mut current = self.stage.load(Ordering::Acquire);
        loop {
            match ServiceStage::from_u8(current) {
                ServiceStage::Ready => return true,
                ServiceStage::Starting => {
                    match self.stage.compare_exchange_weak(
                        current,
                        ServiceStage::Ready.as_u8(),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => current = actual,
                    }
                }
                ServiceStage::Draining | ServiceStage::Stopping => return false,
            }
        }
    }

    /// Transition from [`ServiceStage::Ready`] back to [`ServiceStage::Starting`].
    ///
    /// Returns `true` if the stage is now `Starting`, or `false` if draining or
    /// stopping has already begun (which is irreversible).
    pub fn mark_not_ready(&self) -> bool {
        let mut current = self.stage.load(Ordering::Acquire);
        loop {
            match ServiceStage::from_u8(current) {
                ServiceStage::Starting => return true,
                ServiceStage::Ready => {
                    match self.stage.compare_exchange_weak(
                        current,
                        ServiceStage::Starting.as_u8(),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => current = actual,
                    }
                }
                ServiceStage::Draining | ServiceStage::Stopping => return false,
            }
        }
    }

    /// Mark the frontend as draining.
    ///
    /// Draining makes readiness fail and causes request admission checks to
    /// reject new inference requests while existing response bodies continue.
    /// Once entered, the stage cannot move back to `Starting` or `Ready`.
    pub fn start_draining(&self) {
        let mut current = self.stage.load(Ordering::Acquire);
        loop {
            let prev = ServiceStage::from_u8(current);
            if matches!(prev, ServiceStage::Draining | ServiceStage::Stopping) {
                return;
            }
            match self.stage.compare_exchange_weak(
                current,
                ServiceStage::Draining.as_u8(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    tracing::info!(
                        previous_stage = ?prev,
                        inflight_requests = self.inflight_count(),
                        "frontend service entering draining stage"
                    );
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Mark the frontend as stopping.
    ///
    /// Stopping is entered after inflight requests drain or the graceful
    /// shutdown timeout expires.
    pub fn start_stopping(&self) {
        let mut current = self.stage.load(Ordering::Acquire);
        loop {
            let prev = ServiceStage::from_u8(current);
            if prev == ServiceStage::Stopping {
                return;
            }
            match self.stage.compare_exchange_weak(
                current,
                ServiceStage::Stopping.as_u8(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    tracing::info!(
                        previous_stage = ?prev,
                        inflight_requests = self.inflight_count(),
                        "frontend service entering stopping stage"
                    );
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Track one admitted inference response body.
    ///
    /// The returned permit must live for the full HTTP response body lifetime,
    /// including streaming responses. Dropping the permit decrements the
    /// inflight count and wakes shutdown waiters when the count reaches zero.
    pub fn acquire_inflight(self: &Arc<Self>) -> InflightPermit {
        self.inflight_inference.fetch_add(1, Ordering::Relaxed);
        InflightPermit {
            observer: self.clone(),
        }
    }

    /// Return the number of admitted inference requests still in flight.
    pub fn inflight_count(&self) -> u64 {
        self.inflight_inference.load(Ordering::Acquire)
    }

    /// Wait until all admitted inference requests drain or `timeout` expires.
    ///
    /// Returns `true` when inflight work drained before the timeout and `false`
    /// when shutdown should proceed because the timeout expired.
    pub async fn wait_inflight_zero_or_timeout(&self, timeout: Duration) -> bool {
        tokio::time::timeout(timeout, async {
            loop {
                let notified = self.inflight_zero.notified();
                tokio::pin!(notified);
                // Register before reading the count so a final permit drop
                // cannot notify between the count check and the await.
                notified.as_mut().enable();
                if self.inflight_count() == 0 {
                    break;
                }
                notified.as_mut().await;
            }
        })
        .await
        .is_ok()
    }
}

/// RAII guard for one admitted inference response.
///
/// This permit is held by a response-body wrapper so it is released only when
/// the client response body finishes or is dropped.
pub struct InflightPermit {
    observer: Arc<ServiceObserver>,
}

impl Drop for InflightPermit {
    fn drop(&mut self) {
        if self
            .observer
            .inflight_inference
            .fetch_sub(1, Ordering::AcqRel)
            == 1
            && self.observer.is_draining_or_stopping()
        {
            self.observer.inflight_zero.notify_waiters();
        }
    }
}

/// Hold an inflight permit until the complete HTTP body is sent or dropped.
pub fn track_inflight_response(response: Response<Body>, permit: InflightPermit) -> Response<Body> {
    let (parts, body) = response.into_parts();
    // Keep the permit alive until the full response body, including streams,
    // finishes or is dropped.
    Response::from_parts(
        parts,
        Body::new(InflightResponseBody {
            body,
            _permit: permit,
        }),
    )
}

/// Preserve framing metadata and trailers while holding the response's admission.
struct InflightResponseBody {
    body: Body,
    _permit: InflightPermit,
}

impl HttpBody for InflightResponseBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.get_mut().body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header;

    #[tokio::test]
    async fn inflight_body_preserves_trailers_and_holds_admission() {
        use http_body_util::{BodyExt, StreamBody};

        let observer = Arc::new(ServiceObserver::default());
        let trailers = axum::http::HeaderMap::from_iter([(
            header::HeaderName::from_static("x-checksum"),
            header::HeaderValue::from_static("done"),
        )]);
        let frames = futures::stream::iter([
            Ok::<_, std::convert::Infallible>(Frame::data(Bytes::from_static(b"data"))),
            Ok(Frame::trailers(trailers.clone())),
        ]);
        let mut body = track_inflight_response(
            Response::new(Body::new(StreamBody::new(frames))),
            observer.acquire_inflight(),
        )
        .into_body();

        assert_eq!(body.size_hint().exact(), None);
        assert!(!body.is_end_stream());
        assert_eq!(observer.inflight_count(), 1);
        let frame = body.frame().await.unwrap().unwrap();
        assert_eq!(frame.into_data().unwrap(), "data");
        assert_eq!(observer.inflight_count(), 1);
        let frame = body.frame().await.unwrap().unwrap();
        assert_eq!(frame.into_trailers().unwrap(), trailers);
        assert!(body.frame().await.is_none());
        assert_eq!(observer.inflight_count(), 1);
        drop(body);
        assert_eq!(observer.inflight_count(), 0);
    }

    #[test]
    fn service_stage_transitions_are_monotonic_once_draining() {
        let observer = ServiceObserver::starting();
        assert_eq!(observer.stage(), ServiceStage::Starting);
        assert!(!observer.is_ready());
        assert!(!observer.is_draining_or_stopping());

        assert!(observer.mark_ready());
        assert_eq!(observer.stage(), ServiceStage::Ready);
        assert!(observer.is_ready());

        assert!(observer.mark_not_ready());
        assert_eq!(observer.stage(), ServiceStage::Starting);
        assert!(observer.mark_ready());

        observer.start_draining();
        assert_eq!(observer.stage(), ServiceStage::Draining);
        assert!(observer.is_draining_or_stopping());
        assert!(!observer.mark_ready());
        assert!(!observer.mark_not_ready());
        assert_eq!(observer.stage(), ServiceStage::Draining);

        observer.start_stopping();
        assert_eq!(observer.stage(), ServiceStage::Stopping);
        observer.start_draining();
        assert!(!observer.mark_ready());
        assert_eq!(observer.stage(), ServiceStage::Stopping);
    }
}
