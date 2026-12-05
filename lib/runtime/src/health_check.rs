// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::DistributedRuntime;
use crate::config::HealthStatus;
use crate::engine::{AsyncEngine, AsyncEngineContextProvider};
use crate::pipeline::SingleIn;
use crate::protocols::maybe_error::MaybeError;
use futures::StreamExt;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

/// Longest a canary waits for its response, however many forward passes the
/// engine completes meanwhile. It bounds a stall after the forward pass, where
/// passes continue but nothing is answered. Longer than any expected prefill.
const CANARY_MAX_WAIT: Duration = Duration::from_secs(600);

/// Configuration for health check behavior
pub struct HealthCheckConfig {
    /// Wait time before sending canary health checks (when no activity)
    pub canary_wait_time: Duration,
    /// Timeout for health check requests
    pub request_timeout: Duration,
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            canary_wait_time: Duration::from_secs(crate::config::DEFAULT_CANARY_WAIT_TIME_SECS),
            request_timeout: Duration::from_secs(
                crate::config::DEFAULT_HEALTH_CHECK_REQUEST_TIMEOUT_SECS,
            ),
        }
    }
}

/// Health check manager that monitors endpoint health
pub struct HealthCheckManager {
    drt: DistributedRuntime,
    config: HealthCheckConfig,
    /// Track per-endpoint health check tasks
    /// Maps: endpoint_subject -> task_handle
    endpoint_tasks: Arc<Mutex<HashMap<String, JoinHandle<()>>>>,
    /// Breaks the manager/runtime ownership cycle when shutdown begins.
    cancellation_token: CancellationToken,
}

impl HealthCheckManager {
    /// Creates a manager whose tasks stop when runtime endpoint shutdown begins.
    pub fn new(drt: DistributedRuntime, config: HealthCheckConfig) -> Self {
        // Stop health checks at the endpoint-shutdown phase.
        let cancellation_token = drt.child_token();
        Self {
            drt,
            config,
            endpoint_tasks: Arc::new(Mutex::new(HashMap::new())),
            cancellation_token,
        }
    }

    /// Start the health check manager by spawning per-endpoint monitoring tasks
    pub async fn start(self: Arc<Self>) -> anyhow::Result<()> {
        // Get all registered endpoints at startup
        let targets = self.drt.system_health().lock().get_health_check_targets();

        info!(
            "Starting health check tasks for {} endpoints with canary_wait_time: {:?}",
            targets.len(),
            self.config.canary_wait_time
        );

        // Spawn a health check task for each registered endpoint
        for (endpoint_subject, _target) in targets {
            self.spawn_endpoint_health_check_task(endpoint_subject);
        }

        // CRITICAL: Spawn a task to monitor for NEW endpoints registered after startup
        // This uses a channel-based approach to guarantee no lost notifications
        // Will return an error if the receiver has already been taken
        self.spawn_new_endpoint_monitor().await?;

        info!("HealthCheckManager started successfully with channel-based endpoint discovery");
        Ok(())
    }

    /// Spawn a dedicated health check task for a specific endpoint
    fn spawn_endpoint_health_check_task(self: &Arc<Self>, endpoint_subject: String) {
        let manager = self.clone();
        let canary_wait = self.config.canary_wait_time;
        let endpoint_subject_clone = endpoint_subject.clone();
        let token = self.cancellation_token.clone();

        // Get the endpoint-specific notifier
        let notifier = self
            .drt
            .system_health()
            .lock()
            .get_endpoint_health_check_notifier(&endpoint_subject)
            .expect("Notifier should exist for registered endpoint");
        let progress = self
            .drt
            .system_health()
            .lock()
            .get_endpoint_progress_notifier(&endpoint_subject)
            .expect("Notifier should exist for registered endpoint");

        let task = tokio::spawn(async move {
            let endpoint_subject = endpoint_subject_clone;
            info!("Health check task started for: {}", endpoint_subject);

            // The last canary sent. It can outlive the canary wait: behind a long
            // request it keeps waiting while the engine makes progress.
            let mut canary: Option<JoinHandle<()>> = None;

            loop {
                tokio::select! {
                    biased;

                    _ = token.cancelled() => {
                        debug!("Runtime shutdown started, stopping health check task for {}", endpoint_subject);
                        break;
                    }

                    _ = notifier.notified() => {
                        // Activity detected - reset timer for this endpoint only.
                        // A notification marks a non-error response chunk or clean
                        // stream completion of a live request, even for an empty
                        // stream. Neither path requires a successful publish.
                        debug!("Activity detected for {}, resetting health check timer", endpoint_subject);
                        manager.drt.system_health().lock().set_endpoint_health_status(
                            &endpoint_subject,
                            crate::config::HealthStatus::Ready,
                        );
                    }

                    _ = tokio::time::sleep(canary_wait) => {
                        if canary.as_ref().is_some_and(|canary| !canary.is_finished()) {
                            // Don't queue another canary behind the one still waiting.
                            continue;
                        }

                        debug!("Canary timer expired for {}, sending health check", endpoint_subject);

                        let target = manager.drt.system_health().lock().get_health_check_target(&endpoint_subject);

                        if let Some(target) = target {
                            match manager.send_health_check_request(&endpoint_subject, &target.payload, progress.clone()) {
                                Ok(sent) => canary = Some(sent),
                                Err(e) => error!("Failed to send health check for {}: {}", endpoint_subject, e),
                            }
                        } else {
                            error!(
                                "CRITICAL: Health check target for {} disappeared unexpectedly! This indicates a bug. Stopping health check task.",
                                endpoint_subject
                            );
                            break;
                        }
                    }
                }
            }

            info!("Health check task for {} exiting", endpoint_subject);
        });

        self.endpoint_tasks
            .lock()
            .insert(endpoint_subject.clone(), task);

        info!(
            "Spawned health check task for endpoint: {}",
            endpoint_subject
        );
    }

    /// Spawn a task to monitor for newly registered endpoints
    /// Returns an error if duplicate endpoints are detected, indicating a bug in the system
    async fn spawn_new_endpoint_monitor(self: &Arc<Self>) -> anyhow::Result<()> {
        let manager = self.clone();
        let token = self.cancellation_token.clone();

        // Get the receiver (can only be taken once)
        let mut rx = manager
            .drt
            .system_health()
            .lock()
            .take_new_endpoint_receiver()
            .ok_or_else(|| {
                anyhow::anyhow!("Endpoint receiver already taken - this should only be called once")
            })?;

        tokio::spawn(async move {
            info!("Starting dynamic endpoint discovery monitor with channel-based notifications");

            loop {
                let endpoint_subject = tokio::select! {
                    biased;

                    _ = token.cancelled() => {
                        debug!("Runtime shutdown started, stopping endpoint discovery monitor");
                        break;
                    }

                    received = rx.recv() => match received {
                        Some(endpoint_subject) => endpoint_subject,
                        None => break,
                    },
                };

                debug!(
                    "Received endpoint registration via channel: {}",
                    endpoint_subject
                );

                let already_exists = {
                    let tasks = manager.endpoint_tasks.lock();
                    tasks.contains_key(&endpoint_subject)
                };

                if already_exists {
                    error!(
                        "CRITICAL: Received registration for endpoint '{}' that already has a health check task!",
                        endpoint_subject
                    );
                    break;
                }

                info!(
                    "Spawning health check task for new endpoint: {}",
                    endpoint_subject
                );
                manager.spawn_endpoint_health_check_task(endpoint_subject);
            }

            info!("Endpoint discovery monitor exiting - no new endpoints will be monitored!");
        });

        info!("Dynamic endpoint discovery monitor started");
        Ok(())
    }

    /// Send a health check request via the local endpoint registry (in-process).
    /// Returns the task that waits for the response and records the result.
    fn send_health_check_request(
        &self,
        endpoint_subject: &str,
        payload: &serde_json::Value,
        progress: Arc<tokio::sync::Notify>,
    ) -> anyhow::Result<JoinHandle<()>> {
        debug!(
            "Sending health check to {} via local registry",
            endpoint_subject
        );

        let engine = self
            .drt
            .local_endpoint_registry()
            .get(endpoint_subject)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Endpoint '{}' not found in local registry, engine may still be initializing",
                    endpoint_subject
                )
            })?;

        // Clone what we need for the spawned task
        let system_health = self.drt.system_health().clone();
        let endpoint_subject_owned = endpoint_subject.to_string();
        let payload = payload.clone();
        let timeout = self.config.request_timeout;
        let max_wait = CANARY_MAX_WAIT.max(timeout);
        let token = self.cancellation_token.clone();

        // Spawn task to send health check and wait for response
        let canary = tokio::spawn(async move {
            let request = SingleIn::new(payload);
            let context = request.context();
            let request_future = timeout_unless_progress(timeout, max_wait, &progress, async {
                match engine.generate(request).await {
                    Ok(mut response_stream) => {
                        // Get the first response to verify endpoint is alive.
                        // Check for errors
                        let is_healthy = if let Some(response) = response_stream.next().await {
                            if let Some(error) = response.err() {
                                warn!(
                                    "Health check error response from {}: {:?}",
                                    endpoint_subject_owned, error
                                );
                                false
                            } else {
                                debug!("Health check successful for {}", endpoint_subject_owned);
                                true
                            }
                        } else {
                            warn!(
                                "Health check got no response from {}",
                                endpoint_subject_owned
                            );
                            false
                        };

                        // Update health status based on response
                        system_health.lock().set_endpoint_health_status(
                            &endpoint_subject_owned,
                            if is_healthy {
                                HealthStatus::Ready
                            } else {
                                HealthStatus::NotReady
                            },
                        );

                        // Keep cleanup inside the deadline and the tracked canary task.
                        response_stream.for_each(|_| async {}).await;
                    }
                    Err(e) => {
                        error!(
                            "Health check request failed for {}: {}",
                            endpoint_subject_owned, e
                        );
                        system_health.lock().set_endpoint_health_status(
                            &endpoint_subject_owned,
                            HealthStatus::NotReady,
                        );
                    }
                }
            });

            // Dropping this future cancels an in-flight `generate()`.
            let result = tokio::select! {
                biased;

                _ = token.cancelled() => {
                    context.stop_generating();
                    debug!(
                        "Runtime shutdown started, abandoning in-flight health check for {}",
                        endpoint_subject_owned
                    );
                    return;
                }

                result = request_future => result,
            };

            // Handle timeout
            if result.is_none() {
                context.stop_generating();
                warn!("Health check timeout for {}", endpoint_subject_owned);
                system_health
                    .lock()
                    .set_endpoint_health_status(&endpoint_subject_owned, HealthStatus::NotReady);
            }

            debug!("Health check completed for {}", endpoint_subject_owned);
        });

        Ok(canary)
    }
}

/// Wait for `check`, giving up once `timeout` passes with neither a result nor
/// engine progress, or after `max_wait` in total.
///
/// A canary sent during a long prefill is not answered until the prefill ends,
/// so it keeps waiting while the engine completes forward passes. It still
/// fails `timeout` after the passes stop.
async fn timeout_unless_progress<T>(
    timeout: Duration,
    max_wait: Duration,
    progress: &tokio::sync::Notify,
    check: impl std::future::Future<Output = T>,
) -> Option<T> {
    tokio::pin!(check);
    let deadline = tokio::time::sleep(max_wait);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            biased;
            output = &mut check => return Some(output),
            _ = &mut deadline => return None,
            _ = progress.notified() => {}
            _ = tokio::time::sleep(timeout) => return None,
        }
    }
}

/// Start health check manager for the distributed runtime
pub async fn start_health_check_manager(
    drt: DistributedRuntime,
    config: Option<HealthCheckConfig>,
) -> anyhow::Result<()> {
    let config = config.unwrap_or_default();
    let manager = Arc::new(HealthCheckManager::new(drt, config));

    // Start the health check manager (this spawns per-endpoint tasks internally)
    manager.start().await?;

    Ok(())
}

/// Get health check status for all endpoints
pub async fn get_health_check_status(
    drt: &DistributedRuntime,
) -> anyhow::Result<serde_json::Value> {
    // Get endpoints list from SystemHealth
    let endpoint_subjects: Vec<String> = drt.system_health().lock().get_health_check_endpoints();

    let mut endpoint_statuses = HashMap::new();

    // Check each endpoint's health status
    {
        let system_health = drt.system_health();
        let system_health_lock = system_health.lock();
        for endpoint_subject in &endpoint_subjects {
            let health_status = system_health_lock
                .get_endpoint_health_status(endpoint_subject)
                .unwrap_or(HealthStatus::NotReady);

            let is_healthy = matches!(health_status, HealthStatus::Ready);

            endpoint_statuses.insert(
                endpoint_subject.clone(),
                serde_json::json!({
                    "healthy": is_healthy,
                    "status": format!("{:?}", health_status),
                }),
            );
        }
    }

    let overall_healthy = endpoint_statuses
        .values()
        .all(|v| v["healthy"].as_bool().unwrap_or(false));

    Ok(serde_json::json!({
        "status": if overall_healthy { "ready" } else { "notready" },
        "endpoints_checked": endpoint_subjects.len(),
        "endpoint_statuses": endpoint_statuses,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;
    use tokio::time::Instant;

    const TIMEOUT: Duration = Duration::from_secs(3);
    const MAX_WAIT: Duration = Duration::from_secs(60);

    /// The engine completes a forward pass every 2 s, `passes` times, then stops.
    fn engine_progress(passes: u32) -> Arc<Notify> {
        let progress = Arc::new(Notify::new());
        let engine = progress.clone();
        tokio::spawn(async move {
            for _ in 0..passes {
                tokio::time::sleep(Duration::from_secs(2)).await;
                engine.notify_one();
            }
        });
        progress
    }

    async fn unanswered(progress: &Notify) -> Duration {
        let start = Instant::now();
        let check = std::future::pending::<()>();
        assert_eq!(
            timeout_unless_progress(TIMEOUT, MAX_WAIT, progress, check).await,
            None
        );
        start.elapsed()
    }

    #[tokio::test(start_paused = true)]
    async fn check_without_progress_times_out() {
        assert_eq!(unanswered(&Notify::new()).await, TIMEOUT);
    }

    /// A canary queued behind a long prefill is answered when the prefill ends,
    /// long after the timeout.
    #[tokio::test(start_paused = true)]
    async fn check_outlasts_the_timeout_while_the_engine_makes_progress() {
        let progress = engine_progress(10);
        let check = async {
            tokio::time::sleep(Duration::from_secs(15)).await;
            "answered"
        };

        let result = timeout_unless_progress(TIMEOUT, MAX_WAIT, &progress, check).await;

        assert_eq!(result, Some("answered"));
    }

    /// A stalled engine is detected `timeout` after its last forward pass.
    #[tokio::test(start_paused = true)]
    async fn check_times_out_once_progress_stops() {
        let progress = engine_progress(10);

        assert_eq!(
            unanswered(&progress).await,
            Duration::from_secs(20) + TIMEOUT
        );
    }

    /// Passes that never stop do not keep an unanswered canary waiting forever.
    #[tokio::test(start_paused = true)]
    async fn check_times_out_at_the_cap_despite_progress() {
        let progress = engine_progress(u32::MAX);

        assert_eq!(unanswered(&progress).await, MAX_WAIT);
    }
}

// ============================================================
// Full pipeline tests: push_handler → notify → HealthCheckManager
// These tests use the real HealthCheckManager (spawn_endpoint_health_check_task)
// and the real push_handler pipeline (TwoPartCodec + TCP + engine.generate()).
// ============================================================
#[cfg(all(test, feature = "integration"))]
mod push_handler_notify_tests {
    use super::*;
    use crate::component::{Instance, TransportType};
    use crate::config::HealthStatus;
    use crate::distributed::distributed_test_utils::create_test_drt_async;
    use crate::engine::{AsyncEngine, AsyncEngineContextProvider};
    use crate::local_endpoint_registry::LocalAsyncEngine;
    use crate::pipeline::network::codec::{TwoPartCodec, TwoPartMessage};
    use crate::pipeline::network::{
        ConnectionInfo, Ingress, PushWorkHandler, quic_response::QuicResponseServer,
    };
    use crate::pipeline::{ManyOut, ResponseStream, SingleIn};
    use crate::protocols::annotated::Annotated;
    use async_trait::async_trait;
    use bytes::Bytes;
    use futures::stream;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    type TestRequest = serde_json::Value;
    type TestResponse = Annotated<serde_json::Value>;

    /// A mock engine that streams a configurable sequence of success/error chunks.
    /// Used both as the push_handler pipeline engine and registered in
    /// the local endpoint registry for health check requests.
    struct MockStreamingEngine {
        num_chunks: usize,
        /// If set, chunks at these indices will be error responses.
        error_indices: Vec<usize>,
        call_count: Arc<AtomicUsize>,
    }

    impl MockStreamingEngine {
        /// Creates an engine that returns only successful response chunks.
        fn success(num_chunks: usize) -> Arc<Self> {
            Arc::new(Self {
                num_chunks,
                error_indices: vec![],
                call_count: Arc::new(AtomicUsize::new(0)),
            })
        }

        /// Creates an engine that returns an error for every response chunk.
        fn all_errors(num_chunks: usize) -> Arc<Self> {
            Arc::new(Self {
                num_chunks,
                error_indices: (0..num_chunks).collect(),
                call_count: Arc::new(AtomicUsize::new(0)),
            })
        }

        /// Creates an engine that returns errors at the specified chunk indices.
        fn with_error_at(num_chunks: usize, error_indices: Vec<usize>) -> Arc<Self> {
            Arc::new(Self {
                num_chunks,
                error_indices,
                call_count: Arc::new(AtomicUsize::new(0)),
            })
        }

        /// Shares the request counter so a test can observe canary activity.
        fn call_count(&self) -> Arc<AtomicUsize> {
            self.call_count.clone()
        }
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error>
        for MockStreamingEngine
    {
        /// Counts the request and streams the configured success and error chunks.
        async fn generate(
            &self,
            input: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            let (_data, ctx) = input.into_parts();
            let chunks: Vec<TestResponse> = (0..self.num_chunks)
                .map(|i| {
                    if self.error_indices.contains(&i) {
                        Annotated::from_error(format!("mock error at chunk {i}"))
                    } else {
                        Annotated::from_data(serde_json::json!({"token": i}))
                    }
                })
                .collect();
            Ok(ResponseStream::new(
                Box::pin(stream::iter(chunks)),
                ctx.context(),
            ))
        }
    }

    /// Encodes a request as a TwoPartCodec payload with the given connection info.
    fn encode_request(
        request_id: &str,
        connection_info: ConnectionInfo,
        request_body: &serde_json::Value,
    ) -> Bytes {
        let control = serde_json::json!({
            "id": request_id,
            "request_type": "single_in",
            "response_type": "many_out",
            "connection_info": connection_info,
        });
        let header = serde_json::to_vec(&control).unwrap();
        let data = serde_json::to_vec(request_body).unwrap();
        let msg = TwoPartMessage::new(Bytes::from(header), Bytes::from(data));
        TwoPartCodec::default().encode_message(msg).unwrap()
    }

    /// Sets up a QUIC server and registers a response stream for push_handler
    /// to connect back to.
    async fn setup_quic_receiver(
        request_id: &str,
    ) -> (
        Arc<QuicResponseServer>,
        ConnectionInfo,
        crate::pipeline::network::StreamProvider<crate::pipeline::network::StreamReceiver>,
    ) {
        let shutdown = crate::CancellationToken::new();
        let address = "127.0.0.1:0".parse().unwrap();
        let server = QuicResponseServer::new(address, address, shutdown).unwrap();
        let context = crate::pipeline::Context::with_id_and_metadata(
            (),
            request_id.to_string(),
            Default::default(),
        );
        let registered = server.register_response(context.context());
        let (connection_info, provider) = registered.into_parts();

        (server, connection_info, provider)
    }

    /// Registers an endpoint in the DRT with the given engine in local registry.
    /// Returns the notifier that the real HealthCheckManager will listen on.
    fn register_endpoint(
        drt: &crate::DistributedRuntime,
        endpoint_name: &str,
        local_engine: LocalAsyncEngine,
    ) -> Arc<tokio::sync::Notify> {
        let payload = serde_json::json!({
            "prompt": "health",
            "_health_check": true
        });
        drt.system_health().lock().register_health_check_target(
            endpoint_name,
            Instance {
                component: "test_component".to_string(),
                endpoint: endpoint_name.to_string(),
                namespace: "test_namespace".to_string(),
                instance_id: 0,
                transport: TransportType::Nats(endpoint_name.to_string()),
                device_type: None,
                request_plane_codec: None,
            },
            payload,
        );

        drt.local_endpoint_registry()
            .register(endpoint_name.to_string(), local_engine);

        drt.system_health()
            .lock()
            .get_endpoint_health_check_notifier(endpoint_name)
            .expect("Notifier should exist for registered endpoint")
    }

    /// Helper: send a request through the ingress pipeline.
    async fn send_request(ingress: &Ingress<SingleIn<TestRequest>, ManyOut<TestResponse>>) {
        let request_id = uuid::Uuid::new_v4().to_string();
        let (_server, connection_info, _provider) = setup_quic_receiver(&request_id).await;
        let payload = encode_request(
            &request_id,
            connection_info,
            &serde_json::json!({"prompt": "test"}),
        );
        ingress
            .handle_payload(payload, Some(request_id))
            .await
            .expect("handle_payload should succeed");
    }

    /// Helper: assert endpoint health status.
    fn assert_status(
        drt: &crate::DistributedRuntime,
        endpoint_name: &str,
        expected: HealthStatus,
        msg: &str,
    ) {
        let status = drt
            .system_health()
            .lock()
            .get_endpoint_health_status(endpoint_name);
        assert_eq!(status, Some(expected), "{msg}");
    }

    // A controllable engine stream exercises the real canary task without a GPU.
    struct ControlledCanary {
        response: Mutex<Option<tokio::sync::mpsc::Receiver<TestResponse>>>,
        context: Mutex<Option<Arc<dyn crate::engine::AsyncEngineContext>>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error> for ControlledCanary {
        async fn generate(
            &self,
            input: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            let (_, ctx) = input.into_parts();
            *self.context.lock() = Some(ctx.context());
            let receiver = self.response.lock().take().expect("one canary per engine");
            Ok(ResponseStream::new(
                Box::pin(tokio_stream::wrappers::ReceiverStream::new(receiver)),
                ctx.context(),
            ))
        }
    }

    #[tokio::test]
    async fn test_canary_stalled_tail_demotes_and_releases_stream() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_stalled_tail";
        let (sender, receiver) = tokio::sync::mpsc::channel(2);
        sender
            .send(Annotated::from_data(serde_json::json!({"token": 1})))
            .await
            .unwrap();
        let engine = Arc::new(ControlledCanary {
            response: Mutex::new(Some(receiver)),
            context: Mutex::new(None),
        });
        register_endpoint(&drt, endpoint, engine.clone());
        let manager = HealthCheckManager::new(
            drt.clone(),
            HealthCheckConfig {
                canary_wait_time: Duration::from_secs(60),
                request_timeout: Duration::from_millis(100),
            },
        );
        let progress = Arc::new(tokio::sync::Notify::new());
        let task = manager
            .send_health_check_request(endpoint, &serde_json::json!({}), progress.clone())
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        assert_status(
            &drt,
            endpoint,
            HealthStatus::NotReady,
            "a stalled tail must fail the canary",
        );
        tokio::time::timeout(Duration::from_secs(1), sender.closed())
            .await
            .expect("the timed-out stream must be released");
        assert!(engine.context.lock().as_ref().unwrap().is_stopped());

        drt.local_endpoint_registry()
            .register(endpoint.to_owned(), MockStreamingEngine::success(1));
        let task = manager
            .send_health_check_request(endpoint, &serde_json::json!({}), progress)
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        assert_status(
            &drt,
            endpoint,
            HealthStatus::Ready,
            "a completed canary must recover readiness",
        );
    }

    #[tokio::test]
    async fn test_canary_shutdown_stops_and_releases_pending_tail() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_shutdown_tail";
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        sender
            .send(Annotated::from_data(serde_json::json!({"token": 1})))
            .await
            .unwrap();
        let engine = Arc::new(ControlledCanary {
            response: Mutex::new(Some(receiver)),
            context: Mutex::new(None),
        });
        register_endpoint(&drt, endpoint, engine.clone());
        let manager = HealthCheckManager::new(
            drt.clone(),
            HealthCheckConfig {
                canary_wait_time: Duration::from_secs(60),
                request_timeout: Duration::from_secs(30),
            },
        );
        let task = manager
            .send_health_check_request(
                endpoint,
                &serde_json::json!({}),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while drt
                .system_health()
                .lock()
                .get_endpoint_health_status(endpoint)
                != Some(HealthStatus::Ready)
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the canary must reach its pending tail before shutdown");
        assert!(!task.is_finished());

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("shutdown must finish the canary before its thirty-second timeout")
            .unwrap();
        assert!(
            sender.is_closed(),
            "shutdown must release the response stream"
        );
        assert!(
            engine.context.lock().as_ref().unwrap().is_stopped(),
            "shutdown must signal the producer to stop"
        );
    }

    #[tokio::test]
    async fn test_canary_first_error_is_not_delayed_by_tail_cleanup() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_first_error";
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        sender
            .send(Annotated::from_error("unhealthy".to_owned()))
            .await
            .unwrap();
        register_endpoint(
            &drt,
            endpoint,
            Arc::new(ControlledCanary {
                response: Mutex::new(Some(receiver)),
                context: Mutex::new(None),
            }),
        );
        drt.system_health()
            .lock()
            .set_endpoint_health_status(endpoint, HealthStatus::Ready);
        let manager = HealthCheckManager::new(
            drt.clone(),
            HealthCheckConfig {
                canary_wait_time: Duration::from_secs(60),
                request_timeout: Duration::from_secs(10),
            },
        );
        let task = manager
            .send_health_check_request(
                endpoint,
                &serde_json::json!({}),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while drt
                .system_health()
                .lock()
                .get_endpoint_health_status(endpoint)
                != Some(HealthStatus::NotReady)
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first-item failure must be published before the ten-second drain timeout");
        assert!(
            !task.is_finished(),
            "the canary must track its pending tail"
        );
        drop(sender);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        assert_status(
            &drt,
            endpoint,
            HealthStatus::NotReady,
            "cleanup must not recover a failed canary",
        );
    }

    #[tokio::test]
    async fn test_canary_tail_completion_preserves_newer_health_status() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_completion_order";
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        sender
            .send(Annotated::from_data(serde_json::json!({"token": 1})))
            .await
            .unwrap();
        register_endpoint(
            &drt,
            endpoint,
            Arc::new(ControlledCanary {
                response: Mutex::new(Some(receiver)),
                context: Mutex::new(None),
            }),
        );
        let manager = HealthCheckManager::new(
            drt.clone(),
            HealthCheckConfig {
                canary_wait_time: Duration::from_secs(60),
                request_timeout: Duration::from_secs(10),
            },
        );
        let task = manager
            .send_health_check_request(
                endpoint,
                &serde_json::json!({}),
                Arc::new(tokio::sync::Notify::new()),
            )
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while drt
                .system_health()
                .lock()
                .get_endpoint_health_status(endpoint)
                != Some(HealthStatus::Ready)
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        drt.system_health()
            .lock()
            .set_endpoint_health_status(endpoint, HealthStatus::NotReady);
        drop(sender);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        assert_status(
            &drt,
            endpoint,
            HealthStatus::NotReady,
            "old tail completion must not overwrite a newer failure",
        );
    }

    /// Helper: create ingress pipeline with given engine and notifier.
    fn create_ingress(
        _drt: &crate::DistributedRuntime,
        engine: Arc<MockStreamingEngine>,
        notifier: Arc<tokio::sync::Notify>,
    ) -> Arc<Ingress<SingleIn<TestRequest>, ManyOut<TestResponse>>> {
        let ingress =
            Ingress::<SingleIn<TestRequest>, ManyOut<TestResponse>>::for_engine(engine).unwrap();
        ingress
            .set_endpoint_health_check_notifier(notifier)
            .unwrap();
        ingress
            .set_quic_response_client_pool(
                crate::pipeline::network::quic_response::process_client_pool_from_env().unwrap(),
            )
            .unwrap();
        ingress
    }

    /// Helper: start HealthCheckManager with given canary wait.
    async fn start_manager(drt: &crate::DistributedRuntime, canary_wait_ms: u64) {
        let config = HealthCheckConfig {
            canary_wait_time: Duration::from_millis(canary_wait_ms),
            request_timeout: Duration::from_secs(1),
        };
        let manager = Arc::new(HealthCheckManager::new(drt.clone(), config));
        manager.start().await.unwrap();
    }

    /// Starts a manager with the same ownership shape used in production.
    async fn start_manager_weak(
        drt: &crate::DistributedRuntime,
        canary_wait_ms: u64,
    ) -> std::sync::Weak<HealthCheckManager> {
        let config = HealthCheckConfig {
            canary_wait_time: Duration::from_millis(canary_wait_ms),
            request_timeout: Duration::from_secs(1),
        };
        let manager = Arc::new(HealthCheckManager::new(drt.clone(), config));
        let weak = Arc::downgrade(&manager);
        manager.start().await.unwrap();
        weak
    }

    // =================================================================
    // Test 1: Successful streaming → notification → Ready
    // Canary engine returns errors, so Ready can only come from notify.
    // =================================================================
    #[tokio::test]
    async fn test_successful_streaming_sets_ready() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.successful_streaming";

        let notifier = register_endpoint(&drt, endpoint, MockStreamingEngine::all_errors(1));
        assert_status(&drt, endpoint, HealthStatus::NotReady, "initial");

        let ingress = create_ingress(&drt, MockStreamingEngine::success(5), notifier);
        start_manager(&drt, 500).await;

        send_request(&ingress).await;
        tokio::time::sleep(Duration::from_millis(200)).await;

        // Ready can only come from notification (canary engine errors)
        assert_status(
            &drt,
            endpoint,
            HealthStatus::Ready,
            "successful streaming should set Ready via notification path",
        );
    }

    // =================================================================
    // Test 2: Idle engine → canary fires → successful health check → Ready
    // =================================================================
    #[tokio::test]
    async fn test_canary_fires_on_idle_engine() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_idle";

        let _notifier = register_endpoint(&drt, endpoint, MockStreamingEngine::success(1));
        assert_status(&drt, endpoint, HealthStatus::NotReady, "initial");

        start_manager(&drt, 50).await;
        tokio::time::sleep(Duration::from_millis(300)).await;

        // No requests sent — canary fired and succeeded
        assert_status(
            &drt,
            endpoint,
            HealthStatus::Ready,
            "canary should fire and set Ready on idle engine",
        );
    }

    // =================================================================
    // Test 3: Error streaming → no notification → canary errors → NotReady
    // =================================================================
    #[tokio::test]
    async fn test_error_streaming_stays_not_ready() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.error_streaming";

        let notifier = register_endpoint(&drt, endpoint, MockStreamingEngine::all_errors(1));
        assert_status(&drt, endpoint, HealthStatus::NotReady, "initial");

        // Pipeline streams only errors — no notifications sent
        let ingress = create_ingress(&drt, MockStreamingEngine::all_errors(3), notifier);
        start_manager(&drt, 50).await;

        send_request(&ingress).await;
        // Wait for canary to fire (50ms wait + margin)
        tokio::time::sleep(Duration::from_millis(300)).await;

        // Error streaming didn't notify, canary fired but engine also errored
        assert_status(
            &drt,
            endpoint,
            HealthStatus::NotReady,
            "error streaming should not notify, canary also errors — stays NotReady",
        );
    }

    // =================================================================
    // Test 4: Idle engine → canary fires → failing health check → NotReady
    // =================================================================
    #[tokio::test]
    async fn test_idle_engine_with_failing_canary() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.canary_fails";

        let _notifier = register_endpoint(&drt, endpoint, MockStreamingEngine::all_errors(1));
        assert_status(&drt, endpoint, HealthStatus::NotReady, "initial");

        start_manager(&drt, 50).await;
        tokio::time::sleep(Duration::from_millis(300)).await;

        // No requests sent, canary fired but engine returned error
        assert_status(
            &drt,
            endpoint,
            HealthStatus::NotReady,
            "canary fired but engine errored, status stays NotReady",
        );
    }

    // =================================================================
    // Test 5: Mixed streaming (success + trailing error) → Ready
    // Successful chunks notify before the error, so status becomes Ready.
    // Canary engine errors, proving Ready came from notification path.
    // =================================================================
    #[tokio::test]
    async fn test_mixed_streaming_sets_ready() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.mixed_streaming";

        let notifier = register_endpoint(&drt, endpoint, MockStreamingEngine::all_errors(1));
        assert_status(&drt, endpoint, HealthStatus::NotReady, "initial");

        // 5 chunks: 4 success + error at index 4
        let ingress = create_ingress(
            &drt,
            MockStreamingEngine::with_error_at(5, vec![4]),
            notifier,
        );
        start_manager(&drt, 500).await;

        send_request(&ingress).await;
        tokio::time::sleep(Duration::from_millis(200)).await;

        // Successful chunks notified before the error chunk
        assert_status(
            &drt,
            endpoint,
            HealthStatus::Ready,
            "successful chunks should set Ready despite trailing error",
        );
    }

    /// Checks that shutdown releases the manager and stops further canary requests.
    #[tokio::test]
    async fn test_manager_tasks_exit_on_runtime_shutdown() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.shutdown_stops_tasks";

        let engine = MockStreamingEngine::success(1);
        let canary_calls = engine.call_count();
        let _notifier = register_endpoint(&drt, endpoint, engine);

        let weak_manager = start_manager_weak(&drt, 50).await;

        // Confirm the loop ran before checking that shutdown stops it.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let calls_before_shutdown = canary_calls.load(Ordering::SeqCst);
        assert!(
            calls_before_shutdown > 0,
            "canary should have fired at least once before shutdown"
        );

        drt.shutdown();

        tokio::time::timeout(Duration::from_secs(5), async {
            while weak_manager.upgrade().is_some() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("health check manager tasks should exit once runtime shutdown begins");

        tokio::time::sleep(Duration::from_millis(100)).await;
        let calls_after_shutdown = canary_calls.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(
            canary_calls.load(Ordering::SeqCst),
            calls_after_shutdown,
            "no canary request should begin after runtime shutdown"
        );
    }

    /// Engine whose `generate` never returns.
    struct MockBlockingEngine {
        in_flight: Arc<AtomicUsize>,
    }

    /// Records when cancellation drops the blocked future.
    struct InFlightGuard(Arc<AtomicUsize>);

    impl Drop for InFlightGuard {
        /// Records that the request future has been dropped.
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<TestRequest>, ManyOut<TestResponse>, anyhow::Error>
        for MockBlockingEngine
    {
        /// Keeps a request pending until cancellation drops its tracking guard.
        async fn generate(
            &self,
            _input: SingleIn<TestRequest>,
        ) -> anyhow::Result<ManyOut<TestResponse>> {
            self.in_flight.fetch_add(1, Ordering::SeqCst);
            let _guard = InFlightGuard(self.in_flight.clone());
            std::future::pending::<()>().await;
            unreachable!("blocking engine never completes");
        }
    }

    /// Checks that shutdown drops a pending request before its timeout can expire.
    #[tokio::test]
    async fn test_in_flight_health_check_cancelled_on_runtime_shutdown() {
        let drt = create_test_drt_async().await;
        let endpoint = "test.shutdown_cancels_in_flight";

        let in_flight = Arc::new(AtomicUsize::new(0));
        let engine = Arc::new(MockBlockingEngine {
            in_flight: in_flight.clone(),
        });
        let _notifier = register_endpoint(&drt, endpoint, engine);

        // The long request timeout distinguishes cancellation from timeout expiry.
        let config = HealthCheckConfig {
            canary_wait_time: Duration::from_millis(50),
            request_timeout: Duration::from_secs(30),
        };
        Arc::new(HealthCheckManager::new(drt.clone(), config))
            .start()
            .await
            .unwrap();

        tokio::time::timeout(Duration::from_secs(5), async {
            while in_flight.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("a canary request should be in flight before shutdown");

        drt.shutdown();

        // The two-second bound is well inside the request timeout.
        tokio::time::timeout(Duration::from_secs(2), async {
            while in_flight.load(Ordering::SeqCst) != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("in-flight health check should be cancelled when runtime shutdown begins");
    }
}

// ===============================
// Integration Tests (require DRT)
// ===============================
#[cfg(all(test, feature = "integration"))]
mod integration_tests {
    use super::*;
    use crate::distributed::distributed_test_utils::create_test_drt_async;
    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test]
    async fn test_initialization() {
        let drt = create_test_drt_async().await;

        let canary_wait_time = Duration::from_secs(5);
        let request_timeout = Duration::from_secs(3);

        let config = HealthCheckConfig {
            canary_wait_time,
            request_timeout,
        };

        let manager = HealthCheckManager::new(drt.clone(), config);

        assert_eq!(manager.config.canary_wait_time, canary_wait_time);
        assert_eq!(manager.config.request_timeout, request_timeout);
    }

    #[tokio::test]
    async fn test_payload_registration() {
        let drt = create_test_drt_async().await;

        let endpoint = "test.endpoint";
        let payload = serde_json::json!({
            "prompt": "test",
            "_health_check": true
        });

        drt.system_health().lock().register_health_check_target(
            endpoint,
            crate::component::Instance {
                component: "test_component".to_string(),
                endpoint: "test_endpoint".to_string(),
                namespace: "test_namespace".to_string(),
                instance_id: 12345,
                transport: crate::component::TransportType::Nats(endpoint.to_string()),
                device_type: None,
                request_plane_codec: None,
            },
            payload.clone(),
        );

        let retrieved = drt
            .system_health()
            .lock()
            .get_health_check_target(endpoint)
            .map(|t| t.payload);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap(), payload);

        // Verify endpoint appears in the list
        let endpoints = drt.system_health().lock().get_health_check_endpoints();
        assert!(endpoints.contains(&endpoint.to_string()));
    }

    #[tokio::test]
    async fn test_spawn_per_endpoint_tasks() {
        let drt = create_test_drt_async().await;

        for i in 0..3 {
            let endpoint = format!("test.endpoint.{}", i);
            let payload = serde_json::json!({
                "prompt": format!("test{}", i),
                "_health_check": true
            });
            drt.system_health().lock().register_health_check_target(
                &endpoint,
                crate::component::Instance {
                    component: "test_component".to_string(),
                    endpoint: format!("test_endpoint_{}", i),
                    namespace: "test_namespace".to_string(),
                    instance_id: i,
                    transport: crate::component::TransportType::Nats(endpoint.clone()),
                    device_type: None,
                    request_plane_codec: None,
                },
                payload,
            );
        }

        let config = HealthCheckConfig {
            canary_wait_time: Duration::from_secs(5),
            request_timeout: Duration::from_secs(1),
        };

        let manager = Arc::new(HealthCheckManager::new(drt.clone(), config));
        manager.clone().start().await.unwrap();

        // Verify all endpoints have their own health check tasks
        let tasks = manager.endpoint_tasks.lock();
        // Should have 3 tasks (one for each endpoint)
        assert_eq!(tasks.len(), 3);
        // Check that all endpoints are represented in tasks
        let endpoints: Vec<String> = tasks.keys().cloned().collect();
        assert!(endpoints.contains(&"test.endpoint.0".to_string()));
        assert!(endpoints.contains(&"test.endpoint.1".to_string()));
        assert!(endpoints.contains(&"test.endpoint.2".to_string()));
    }

    #[tokio::test]
    async fn test_endpoint_health_check_notifier_created() {
        let drt = create_test_drt_async().await;

        let endpoint = "test.endpoint.notifier";
        let payload = serde_json::json!({
            "prompt": "test",
            "_health_check": true
        });

        // Register the endpoint
        drt.system_health().lock().register_health_check_target(
            endpoint,
            crate::component::Instance {
                component: "test_component".to_string(),
                endpoint: "test_endpoint_notifier".to_string(),
                namespace: "test_namespace".to_string(),
                instance_id: 999,
                transport: crate::component::TransportType::Nats(endpoint.to_string()),
                device_type: None,
                request_plane_codec: None,
            },
            payload.clone(),
        );

        // Verify that a notifier was created for this endpoint
        let notifier = drt
            .system_health()
            .lock()
            .get_endpoint_health_check_notifier(endpoint);

        assert!(
            notifier.is_some(),
            "Endpoint should have a notifier created"
        );

        // Verify we can notify it without panicking
        if let Some(notifier) = notifier {
            notifier.notify_one();
        }

        // Initially, the endpoint should be Ready (default after registration)
        let status = drt
            .system_health()
            .lock()
            .get_endpoint_health_status(endpoint);
        assert_eq!(status, Some(HealthStatus::NotReady));
    }
}
