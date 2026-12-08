// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NATS Multiplexed Server
//!
//! Provides a multiplexed NATS server that handles multiple endpoints on a single
//! NATS service group. This replaces the per-endpoint PushEndpoint pattern with
//! a unified multiplexed approach consistent with TCP server.

use super::*;
use crate::config::HealthStatus;
use crate::pipeline::network::ingress::push_endpoint::PushEndpoint;
use crate::{SystemHealth, protocols::EndpointId};
use anyhow::Result;
use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Multiplexed NATS server that handles multiple endpoints
///
/// Unlike the previous per-endpoint approach, this server manages multiple
/// endpoints, getting the service group dynamically from the component registry
/// for each endpoint registration.
pub struct NatsMultiplexedServer {
    nats_client: async_nats::Client,
    component_registry: crate::component::Registry,
    handlers: Arc<DashMap<(EndpointId, u64), EndpointTask>>,
    cancellation_token: CancellationToken,
}

struct EndpointTask {
    cancel_token: CancellationToken,
    join_handle: tokio::task::JoinHandle<()>,
    /// Shared with the running `PushEndpoint`. `unregister_endpoint` sets it
    /// before cancelling, so the endpoint's in-flight drain and the caller
    /// waiting on this task spend the same bound.
    drain_timeout: Arc<std::sync::OnceLock<Duration>>,
}

use crate::transports::nats::endpoint_subject_suffix as instance_subject;

impl NatsMultiplexedServer {
    /// Create a new multiplexed NATS server
    ///
    /// # Arguments
    ///
    /// * `nats_client` - NATS client for connection management
    /// * `component_registry` - Component registry to get service groups from
    /// * `cancellation_token` - Token for graceful shutdown
    pub fn new(
        nats_client: async_nats::Client,
        component_registry: crate::component::Registry,
        cancellation_token: CancellationToken,
    ) -> Arc<Self> {
        Arc::new(Self {
            nats_client,
            component_registry,
            handlers: Arc::new(DashMap::new()),
            cancellation_token,
        })
    }
}

#[async_trait]
impl super::unified_server::RequestPlaneServer for NatsMultiplexedServer {
    async fn register_endpoint(
        &self,
        endpoint_name: String,
        service_handler: Arc<dyn PushWorkHandler>,
        instance_id: u64,
        namespace: String,
        component_name: String,
        system_health: Arc<Mutex<SystemHealth>>,
    ) -> Result<()> {
        tracing::info!(
            endpoint_name = %endpoint_name,
            namespace = %namespace,
            component = %component_name,
            instance_id = instance_id,
            "NatsMultiplexedServer::register_endpoint called"
        );

        // Get the service group from the component registry
        // Service name format matches Component::service_name(): "{namespace}_{component}" slugified
        use crate::transports::nats::Slug;
        let service_name_raw = format!("{}_{}", namespace, component_name);
        let service_name = Slug::slugify(&service_name_raw).to_string();

        tracing::debug!(
            service_name_raw = %service_name_raw,
            service_name = %service_name,
            "Looking up service group in registry"
        );

        let registry = self.component_registry.inner.lock().await;
        let service_group = registry
            .services
            .get(&service_name)
            .map(|service| service.group(&service_name))
            .ok_or_else(|| anyhow::anyhow!("Service '{}' not found in registry", service_name))?;
        drop(registry);

        tracing::info!("Successfully retrieved service group");

        let endpoint_with_id = instance_subject(&endpoint_name, instance_id);
        let endpoint_id = EndpointId {
            namespace: namespace.clone(),
            component: component_name.clone(),
            name: endpoint_name.clone(),
        };

        // Create NATS service endpoint with the full subject
        let service_endpoint = service_group
            .endpoint(&endpoint_with_id)
            .await
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to create NATS endpoint '{}': {}",
                    endpoint_with_id,
                    e
                )
            })?;

        let qualified_subject = format!(
            "{endpoint_with_id}{}",
            crate::pipeline::network::process_address_suffix()
        );
        let process_endpoint = service_group
            .endpoint(qualified_subject)
            .await
            .map_err(anyhow::Error::from_boxed)?;
        tracing::info!(
            endpoint_name = %endpoint_name,
            endpoint_with_id = %endpoint_with_id,
            namespace = %namespace,
            component = %component_name,
            instance_id = instance_id,
            "Registering NATS endpoint"
        );

        // Create cancellation token for this specific endpoint
        let endpoint_cancel = CancellationToken::new();
        let endpoint_cancel_clone = endpoint_cancel.clone();

        // Build the push endpoint
        let drain_timeout_cell: Arc<std::sync::OnceLock<Duration>> =
            Arc::new(std::sync::OnceLock::new());
        let push_endpoint = PushEndpoint::builder()
            .service_handler(service_handler)
            .cancellation_token(endpoint_cancel_clone)
            .graceful_shutdown(true)
            .drain_timeout(drain_timeout_cell.clone())
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to build NATS push endpoint: {}", e))?;

        tracing::info!(
            endpoint_name = %endpoint_name,
            endpoint_with_id = %endpoint_with_id,
            "Starting NATS push endpoint listener (blocking)"
        );

        // Spawn task to handle this endpoint using PushEndpoint
        // Note: PushEndpoint::start() is a blocking loop that runs until cancelled
        let endpoint_name_clone = endpoint_name.clone();
        let serving_endpoint = endpoint_id.clone();
        let join_handle = tokio::spawn(async move {
            if let Err(e) = push_endpoint
                .start_subscriptions(
                    [service_endpoint, process_endpoint].into_iter().collect(),
                    serving_endpoint,
                    instance_id,
                    system_health,
                )
                .await
            {
                tracing::error!(
                    endpoint_name = %endpoint_name_clone,
                    error = %e,
                    "NATS endpoint task failed"
                );
            } else {
                tracing::info!(
                    endpoint_name = %endpoint_name_clone,
                    "NATS push endpoint listener completed"
                );
            }
        });

        // Give the endpoint a moment to start listening
        // This prevents a race condition where discovery registers the endpoint
        // before NATS is actually ready to receive requests
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // Store task info for later cleanup
        self.handlers.insert(
            (endpoint_id, instance_id),
            EndpointTask {
                cancel_token: endpoint_cancel,
                join_handle,
                drain_timeout: drain_timeout_cell,
            },
        );

        Ok(())
    }

    async fn unregister_endpoint(
        &self,
        endpoint_name: &str,
        instance_id: u64,
        drain_timeout: Duration,
    ) -> Result<()> {
        let endpoint_id = {
            let mut matches = self.handlers.iter().filter(|entry| {
                entry.key().0.name == endpoint_name && entry.key().1 == instance_id
            });
            let endpoint_id = matches.next().map(|entry| entry.key().0.clone());
            anyhow::ensure!(
                matches.next().is_none(),
                "Ambiguous endpoint {endpoint_name}/{instance_id:x}; use unregister_endpoint_instance"
            );
            endpoint_id
        };
        if let Some(endpoint_id) = endpoint_id {
            self.unregister_endpoint_instance(&endpoint_id, instance_id, drain_timeout)
                .await?;
        }
        Ok(())
    }

    async fn unregister_endpoint_instance(
        &self,
        endpoint_id: &EndpointId,
        instance_id: u64,
        drain_timeout: Duration,
    ) -> Result<()> {
        let endpoint_name = &endpoint_id.name;
        let endpoint_with_id = instance_subject(endpoint_name, instance_id);
        if let Some((_, task)) = self.handlers.remove(&(endpoint_id.clone(), instance_id)) {
            tracing::info!(
                endpoint_name = %endpoint_name,
                endpoint_with_id = %endpoint_with_id,
                "Unregistering NATS endpoint"
            );
            // Published before the cancel that starts the drain, so the
            // endpoint reads it rather than falling back to the default.
            let _ = task.drain_timeout.set(drain_timeout);

            // Cancel the token to trigger graceful shutdown
            task.cancel_token.cancel();

            // Wait for the endpoint task to complete (which includes waiting for inflight requests)
            tracing::debug!(
                endpoint_name = %endpoint_name,
                "Waiting for NATS endpoint task to complete"
            );
            if let Err(e) = task.join_handle.await {
                tracing::warn!(
                    endpoint_name = %endpoint_name,
                    error = %e,
                    "NATS endpoint task panicked during shutdown"
                );
            }
            tracing::info!(
                endpoint_name = %endpoint_name,
                "NATS endpoint unregistration complete"
            );
        }
        Ok(())
    }

    fn address(&self) -> String {
        // Return NATS server URL from connection info
        // NATS client doesn't expose server info directly, return generic address
        "nats://connected".to_string()
    }

    fn transport_name(&self) -> &'static str {
        "nats"
    }

    fn is_healthy(&self) -> bool {
        // Check if NATS client is connected
        // NATS client doesn't expose connection state directly, assume healthy
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_subject_is_the_client_subject_and_unique_per_instance() {
        assert_eq!(instance_subject("generate", 0xa), "generate-a");
        assert_ne!(
            instance_subject("generate", 0xa),
            instance_subject("generate", 0xb),
            "two instances of one endpoint name must not share a subject suffix"
        );
    }
}
