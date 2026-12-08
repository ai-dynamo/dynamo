// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::SystemHealth;
use crate::config::HealthStatus;
use crate::logging::make_handle_payload_span;
use crate::protocols::LeaseId;
use anyhow::Result;
use async_nats::service::endpoint::Endpoint;
use derive_builder::Builder;
use parking_lot::Mutex;
use std::collections::HashMap;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

#[derive(Builder)]
pub struct PushEndpoint {
    pub service_handler: Arc<dyn PushWorkHandler>,
    pub cancellation_token: CancellationToken,
    #[builder(default = "true")]
    pub graceful_shutdown: bool,
    /// Bound for the in-flight drain below, published by the server when it
    /// unregisters this endpoint. Shared rather than a plain `Duration` because
    /// the value is only known at shutdown, long after this is constructed —
    /// and it must be the same one the caller waiting on this task is using, or
    /// the transports are torn down while this drain is still running.
    #[builder(default)]
    pub drain_timeout: Arc<std::sync::OnceLock<std::time::Duration>>,
}

/// version of crate
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

impl PushEndpoint {
    pub fn builder() -> PushEndpointBuilder {
        PushEndpointBuilder::default()
    }

    pub async fn start(
        self,
        endpoint: Endpoint,
        namespace: String,
        component_name: String,
        endpoint_name: String,
        instance_id: u64,
        system_health: Arc<Mutex<SystemHealth>>,
    ) -> Result<()> {
        self.start_subscriptions(
            std::iter::once(endpoint).collect(),
            crate::protocols::EndpointId {
                namespace,
                component: component_name,
                name: endpoint_name,
            },
            instance_id,
            system_health,
        )
        .await
    }

    pub(super) async fn start_subscriptions(
        self,
        mut endpoints: futures::stream::SelectAll<Endpoint>,
        id: crate::protocols::EndpointId,
        instance_id: u64,
        system_health: Arc<Mutex<SystemHealth>>,
    ) -> Result<()> {
        let crate::protocols::EndpointId {
            namespace,
            component: component_name,
            name: endpoint_name,
        } = id;

        let inflight = Arc::new(AtomicU64::new(0));
        let notify = Arc::new(Notify::new());
        let component_name_local: Arc<String> = Arc::from(component_name);
        let endpoint_name_local: Arc<String> = Arc::from(endpoint_name);
        let namespace_local: Arc<String> = Arc::from(namespace);

        system_health
            .lock()
            .set_endpoint_registered(endpoint_name_local.as_str());

        loop {
            let req = tokio::select! {
                biased;

                _ = self.cancellation_token.cancelled() => break,
                req = endpoints.next() => req,
            };

            if let Some(req) = req {
                if req.message.payload.as_ref() == crate::pipeline::network::WORKER_LIVENESS_PROBE {
                    let _ = req.respond(Ok(req.message.payload.clone())).await;
                    continue;
                }
                let response = "".to_string();
                if let Err(e) = req.respond(Ok(response.into())).await {
                    tracing::warn!(
                        "Failed to respond to request; this may indicate the request has shutdown: {:?}",
                        e
                    );
                }

                let ingress = self.service_handler.clone();
                let endpoint_name: Arc<String> = Arc::clone(&endpoint_name_local);
                let component_name: Arc<String> = Arc::clone(&component_name_local);
                let namespace: Arc<String> = Arc::clone(&namespace_local);

                // increment the inflight counter
                inflight.fetch_add(1, Ordering::SeqCst);
                let inflight_clone = inflight.clone();
                let notify_clone = notify.clone();

                // Handle headers here for tracing
                let span = if let Some(headers) = req.message.headers.as_ref() {
                    make_handle_payload_span(
                        headers,
                        component_name.as_ref(),
                        endpoint_name.as_ref(),
                        namespace.as_ref(),
                        instance_id,
                    )
                } else {
                    tracing::info_span!(
                        target: "request_span",
                        "handle_payload",
                        otel.kind = "server"
                    )
                };

                // Extract request_id from headers before passing payload
                let request_id = req
                    .message
                    .headers
                    .as_ref()
                    .and_then(|h| h.get("request-id").map(|v| v.to_string()))
                    .or_else(|| {
                        req.message
                            .headers
                            .as_ref()
                            .and_then(|h| h.get("x-dynamo-request-id").map(|v| v.to_string()))
                    });

                tokio::spawn(async move {
                    tracing::trace!(instance_id, "handling new request");
                    let result = ingress
                        .handle_payload(req.message.payload, request_id)
                        .instrument(span)
                        .await;
                    match result {
                        Ok(_) => {
                            tracing::trace!(instance_id, "request handled successfully");
                        }
                        Err(e) => {
                            tracing::warn!("Failed to handle request: {}", e.to_string());
                        }
                    }

                    // decrease the inflight counter
                    inflight_clone.fetch_sub(1, Ordering::SeqCst);
                    notify_clone.notify_one();
                });
            } else {
                break;
            }
        }

        system_health
            .lock()
            .set_endpoint_health_status(endpoint_name_local.as_str(), HealthStatus::NotReady);

        // Read here, after the serve loop has exited on cancellation, so it is
        // the bound the unregister published rather than the default.
        let drain_timeout = self
            .drain_timeout
            .get()
            .copied()
            .unwrap_or_else(crate::runtime::graceful_shutdown_timeout);
        if self.graceful_shutdown {
            let drain = super::drain_inflight(
                inflight,
                notify,
                endpoint_name_local.as_str(),
                drain_timeout,
            );
            tokio::pin!(drain);
            // Keep proving ownership of admitted requests while closing admission.
            // Poll the drain concurrently so a stalled NATS reply cannot extend it.
            let answer_probes = async {
                while let Some(req) = endpoints.next().await {
                    let response = if req.message.payload.as_ref()
                        == crate::pipeline::network::WORKER_LIVENESS_PROBE
                    {
                        req.message.payload.clone()
                    } else {
                        bytes::Bytes::from_static(
                            crate::pipeline::network::ACK_UNAVAILABLE_PREFIX.as_bytes(),
                        )
                    };
                    let _ = req.respond(Ok(response)).await;
                }
            };
            tokio::select! {
                biased;
                _ = &mut drain => {}
                _ = answer_probes => { drain.await; },
            }
        } else {
            tracing::info!(
                endpoint_name = endpoint_name_local.as_str(),
                "Skipping graceful shutdown, not waiting for inflight requests"
            );
        }

        for endpoint in endpoints.iter_mut() {
            if let Err(error) = endpoint.stop().await {
                tracing::warn!(%error, "Failed to stop NATS endpoint");
            }
        }
        Ok(())
    }
}
