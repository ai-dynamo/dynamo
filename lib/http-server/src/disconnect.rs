// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Connection monitoring for HTTP and gRPC services.
//!
//! A handler and its response body share one disconnect action. Dropping
//! either armed handle publishes the disconnect and kills the context inline.
//! A detached worker can then check the context even if it never yields.
//! The handler disarms on return. A streaming body arms its own handle
//! until it reaches a terminal event.

use dynamo_metrics::request::{CancellationLabels, Metrics};
use dynamo_runtime::engine::AsyncEngineContext;
use std::sync::{Arc, Once};
use tokio::sync::oneshot;

#[derive(Clone, Copy)]
pub enum ConnectionStatus {
    Disabled,
    ClosedUnexpectedly,
    ClosedGracefully,
}

struct Disconnect {
    context: Arc<dyn AsyncEngineContext>,
    metrics: Option<Arc<Metrics>>,
    labels: CancellationLabels,
    once: Once,
}

impl Disconnect {
    fn new(
        context: Arc<dyn AsyncEngineContext>,
        metrics: Option<Arc<Metrics>>,
        labels: CancellationLabels,
    ) -> Self {
        Self {
            context,
            metrics,
            labels,
            once: Once::new(),
        }
    }

    fn cancel(&self) {
        // Both handles can be armed if the handler drops during the body handoff.
        self.once.call_once(|| {
            // A kill wakes linked children before the parent becomes killed.
            // Publish the disconnect first so those workers can observe it.
            self.context.mark_client_disconnected();
            if let Some(metrics) = &self.metrics {
                metrics.inc_client_disconnect();
                metrics.inc_cancellation(&self.labels);
            }
            self.context.kill();
            tracing::warn!(request_id = %self.context.id(), "Connection closed unexpectedly");
        });
    }
}

enum Target {
    Request(Arc<Disconnect>),
    Channel(oneshot::Sender<ConnectionStatus>),
}

pub struct ConnectionHandle {
    target: Option<Target>,
    on_drop: ConnectionStatus,
}

impl ConnectionHandle {
    /// Handle which by default will issue a [`ConnectionStatus::ClosedGracefully`] signal when dropped.
    pub fn create_disarmed(sender: oneshot::Sender<ConnectionStatus>) -> Self {
        Self {
            target: Some(Target::Channel(sender)),
            on_drop: ConnectionStatus::ClosedGracefully,
        }
    }

    /// Handle which will issue a [`ConnectionStatus::ClosedUnexpectedly`] signal when dropped.
    pub fn create_armed(sender: oneshot::Sender<ConnectionStatus>) -> Self {
        Self {
            target: Some(Target::Channel(sender)),
            on_drop: ConnectionStatus::ClosedUnexpectedly,
        }
    }

    /// Report `ConnectionStatus::Disabled` on drop unless armed first.
    pub fn create_disabled(sender: oneshot::Sender<ConnectionStatus>) -> Self {
        Self {
            target: Some(Target::Channel(sender)),
            on_drop: ConnectionStatus::Disabled,
        }
    }

    /// Finish this phase without cancelling the request on drop.
    pub fn disarm(&mut self) {
        self.on_drop = ConnectionStatus::ClosedGracefully;
    }

    /// Treat dropping this handle as a disconnect until disarmed.
    pub fn arm(&mut self) {
        self.on_drop = ConnectionStatus::ClosedUnexpectedly;
    }
}

impl Drop for ConnectionHandle {
    fn drop(&mut self) {
        match self.target.take() {
            Some(Target::Request(request))
                if matches!(self.on_drop, ConnectionStatus::ClosedUnexpectedly) =>
            {
                request.cancel()
            }
            Some(Target::Channel(sender)) => {
                let _ = sender.send(self.on_drop);
            }
            _ => {}
        }
    }
}

/// Return an armed handler handle and a disabled handle for a streaming body.
pub async fn create_connection_monitor(
    engine_context: Arc<dyn AsyncEngineContext>,
    metrics: Option<Arc<Metrics>>,
    cancellation_labels: CancellationLabels,
) -> (ConnectionHandle, ConnectionHandle) {
    let disconnect = Arc::new(Disconnect::new(
        engine_context,
        metrics,
        cancellation_labels,
    ));
    let handle = |request, on_drop| ConnectionHandle {
        target: Some(Target::Request(request)),
        on_drop,
    };
    (
        handle(disconnect.clone(), ConnectionStatus::ClosedUnexpectedly),
        handle(disconnect, ConnectionStatus::Disabled),
    )
}

/// Monitor callers that supply their own connection status channels.
#[tracing::instrument(level = "trace", skip_all, fields(request_id = %engine_context.id()))]
pub async fn connection_monitor(
    engine_context: Arc<dyn AsyncEngineContext>,
    connection_rx: oneshot::Receiver<ConnectionStatus>,
    stream_rx: oneshot::Receiver<ConnectionStatus>,
    metrics: Option<Arc<Metrics>>,
    cancellation_labels: CancellationLabels,
) {
    let disconnect = Disconnect::new(engine_context, metrics, cancellation_labels);
    for receiver in [connection_rx, stream_rx] {
        if matches!(
            receiver.await,
            Err(_) | Ok(ConnectionStatus::ClosedUnexpectedly)
        ) {
            disconnect.cancel();
        }
    }
}
