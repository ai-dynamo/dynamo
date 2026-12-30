// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::config::HealthStatus;
use crate::config::environment_names::runtime::canary as env_canary;
use crate::config::environment_names::runtime::system as env_system;
use crate::distributed::distributed_test_utils::create_test_drt_async;
use rstest::rstest;
use std::sync::Arc;
use tokio::time::Duration;

#[tokio::test]
async fn test_uptime_gauge_updates() {
    // Test that the uptime gauge is properly updated and increases over time
    temp_env::async_with_vars([(env_system::DYN_SYSTEM_PORT, None::<&str>)], async {
        let drt = create_test_drt_async().await;

        // Get initial uptime
        let initial_uptime = drt.system_health().lock().uptime();

        // Update the gauge with initial value
        drt.system_health().lock().update_uptime_gauge();

        // Sleep for 100ms
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        // Get uptime after sleep
        let uptime_after_sleep = drt.system_health().lock().uptime();

        // Update the gauge again
        drt.system_health().lock().update_uptime_gauge();

        // Verify uptime increased by at least 100ms
        let elapsed = uptime_after_sleep - initial_uptime;
        assert!(
            elapsed >= std::time::Duration::from_millis(100),
            "Uptime should have increased by at least 100ms after sleep, but only increased by {:?}",
            elapsed
        );
    })
    .await;
}

/// This test verifies the health and liveness endpoints of the system status server.
/// It checks that the endpoints respond with the correct HTTP status codes and bodies
/// based on the initial health status and any custom endpoint paths provided via environment variables.
/// The test is parameterized using multiple #[case] attributes to cover various scenarios,
/// including different initial health states ("ready" and "notready"), default and custom endpoint paths,
/// and expected response codes and bodies.
#[rstest]
#[case("ready", 200, "ready", None, None, 3)]
#[case("notready", 503, "notready", None, None, 3)]
#[case("ready", 200, "ready", Some("/custom/health"), Some("/custom/live"), 5)]
#[case(
    "notready",
    503,
    "notready",
    Some("/custom/health"),
    Some("/custom/live"),
    5
)]
#[tokio::test]
#[cfg(feature = "integration")]
async fn test_health_endpoints(
    #[case] starting_health_status: &'static str,
    #[case] expected_status: u16,
    #[case] expected_body: &'static str,
    #[case] custom_health_path: Option<&'static str>,
    #[case] custom_live_path: Option<&'static str>,
    #[case] expected_num_tests: usize,
) {
    use std::sync::Arc;
    // use tokio::io::{AsyncReadExt, AsyncWriteExt};
    // use reqwest for HTTP requests

    // Closure call is needed here to satisfy async_with_vars

    crate::logging::init();

    #[allow(clippy::redundant_closure_call)]
    temp_env::async_with_vars(
        [
            (env_system::DYN_SYSTEM_PORT, Some("0")),
            (
                env_system::DYN_SYSTEM_STARTING_HEALTH_STATUS,
                Some(starting_health_status),
            ),
            (env_system::DYN_SYSTEM_HEALTH_PATH, custom_health_path),
            (env_system::DYN_SYSTEM_LIVE_PATH, custom_live_path),
        ],
        (async || {
            let drt = Arc::new(create_test_drt_async().await);

            // Get system status server info from DRT (instead of manually spawning)
            let system_info = drt
                .system_status_server_info()
                .expect("System status server should be started by DRT");
            let addr = system_info.socket_addr;

            let client = reqwest::Client::new();

            // Prepare test cases
            let mut test_cases = vec![];
            match custom_health_path {
                None => {
                    // When using default paths, test the default paths
                    test_cases.push(("/health", expected_status, expected_body));
                }
                Some(chp) => {
                    // When using custom paths, default paths should not exist
                    test_cases.push(("/health", 404, "Route not found"));
                    test_cases.push((chp, expected_status, expected_body));
                }
            }
            match custom_live_path {
                None => {
                    // When using default paths, test the default paths
                    test_cases.push(("/live", expected_status, expected_body));
                }
                Some(clp) => {
                    // When using custom paths, default paths should not exist
                    test_cases.push(("/live", 404, "Route not found"));
                    test_cases.push((clp, expected_status, expected_body));
                }
            }
            test_cases.push(("/someRandomPathNotFoundHere", 404, "Route not found"));
            assert_eq!(test_cases.len(), expected_num_tests);

            for (path, expect_status, expect_body) in test_cases {
                println!("[test] Sending request to {}", path);
                let url = format!("http://{}{}", addr, path);
                let response = client.get(&url).send().await.unwrap();
                let status = response.status();
                let body = response.text().await.unwrap();
                println!(
                    "[test] Response for {}: status={}, body={:?}",
                    path, status, body
                );
                assert_eq!(
                    status, expect_status,
                    "Response: status={}, body={:?}",
                    status, body
                );
                assert!(
                    body.contains(expect_body),
                    "Response: status={}, body={:?}",
                    status,
                    body
                );
            }
        })(),
    )
    .await;
}

#[tokio::test]
async fn test_health_endpoint_with_changing_health_status() {
    // Test health endpoint starts in not ready status, then becomes ready
    // when endpoints are created (DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS=generate)
    const ENDPOINT_NAME: &str = "generate";
    const ENDPOINT_HEALTH_CONFIG: &str = "[\"generate\"]";
    temp_env::async_with_vars(
        [
            (env_system::DYN_SYSTEM_PORT, Some("0")),
            (env_system::DYN_SYSTEM_STARTING_HEALTH_STATUS, Some("notready")),
            (env_system::DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS, Some(ENDPOINT_HEALTH_CONFIG)),
        ],
        async {
            let drt = Arc::new(create_test_drt_async().await);

            // Check if system status server was started
            let system_info_opt = drt.system_status_server_info();

            // Ensure system status server was spawned by DRT
            assert!(
                system_info_opt.is_some(),
                "System status server was not spawned by DRT. Expected DRT to spawn server when DYN_SYSTEM_PORT is set to a positive value, but system_status_server_info() returned None. Environment: DYN_SYSTEM_PORT={:?}",
                std::env::var(env_system::DYN_SYSTEM_PORT)
            );

            // Get the system status server info from DRT - this should never fail now due to above check
            let system_info = system_info_opt.unwrap();
            let addr = system_info.socket_addr;

            // Initially check health - should be not ready
            let client = reqwest::Client::new();
            let health_url = format!("http://{}/health", addr);

            let response = client.get(&health_url).send().await.unwrap();
            let status = response.status();
            let body = response.text().await.unwrap();

            // Health should be not ready (503) initially
            assert_eq!(status, 503, "Health should be 503 (not ready) initially, got: {}", status);
            assert!(body.contains("\"status\":\"notready\""), "Health should contain status notready");

            // Now create a namespace, component, and endpoint to make the system healthy
            let namespace = drt.namespace("ns1234").unwrap();
            let component = namespace.component("comp1234").unwrap();

            // Create a simple test handler
            use crate::pipeline::{
                AsyncEngine, AsyncEngineContextProvider, ManyOut, SingleIn, async_trait,
                network::Ingress,
            };
            use crate::protocols::annotated::Annotated;

            struct TestHandler;

            #[async_trait]
            impl AsyncEngine<SingleIn<String>, ManyOut<Annotated<String>>, anyhow::Error> for TestHandler {
                async fn generate(&self, input: SingleIn<String>) -> anyhow::Result<ManyOut<Annotated<String>>> {
                    let (data, ctx) = input.into_parts();
                    let response = Annotated::from_data(format!("You responded: {}", data));
                    Ok(crate::pipeline::ResponseStream::new(
                        Box::pin(crate::stream::iter(vec![response])),
                        ctx.context()
                    ))
                }
            }

            // Create the ingress and start the endpoint service
            let ingress = Ingress::for_engine(std::sync::Arc::new(TestHandler)).unwrap();

            // Start the service and endpoint with a health check payload
            // This will automatically register the endpoint for health monitoring
            tokio::spawn(async move {
                let _ = component.endpoint(ENDPOINT_NAME)
                    .endpoint_builder()
                    .handler(ingress)
                    .health_check_payload(serde_json::json!({
                        "test": "health_check"
                    }))
                    .start()
                    .await;
            });

            // Hit health endpoint 200 times to verify consistency
            let mut success_count = 0;
            let mut failures = Vec::new();

            for i in 1..=200 {
                let response = client.get(&health_url).send().await.unwrap();
                let status = response.status();
                let body = response.text().await.unwrap();

                if status == 200 && body.contains("\"status\":\"ready\"") {
                    success_count += 1;
                } else {
                    failures.push((i, status.as_u16(), body.clone()));
                    if failures.len() <= 5 {  // Only log first 5 failures
                        tracing::warn!("Request {}: status={}, body={}", i, status, body);
                    }
                }
            }

            tracing::info!("Health endpoint test results: {success_count}/200 requests succeeded");
            if !failures.is_empty() {
                tracing::warn!("Failed requests: {}", failures.len());
            }

            // Expect at least 150 out of 200 requests to be successful
            assert!(success_count >= 150, "Expected at least 150 out of 200 requests to succeed, but only {} succeeded", success_count);
        },
    )
    .await;
}

#[tokio::test]
async fn test_payloadless_endpoint_is_healthy_with_canary_enabled() {
    temp_env::async_with_vars(
        [
            (env_system::DYN_SYSTEM_PORT, Some("0")),
            (
                env_system::DYN_SYSTEM_STARTING_HEALTH_STATUS,
                Some("notready"),
            ),
            ("DYN_HEALTH_CHECK_ENABLED", Some("true")),
        ],
        async {
            let runtime = crate::Runtime::from_current().unwrap();
            let drt = Arc::new(
                crate::DistributedRuntime::new(
                    runtime,
                    crate::distributed::DistributedConfig::process_local(),
                )
                .await
                .unwrap(),
            );
            let addr = drt
                .system_status_server_info()
                .expect("System status server should be started")
                .socket_addr;

            use crate::pipeline::{
                AsyncEngine, AsyncEngineContextProvider, ManyOut, SingleIn, async_trait,
                network::Ingress,
            };
            use crate::protocols::annotated::Annotated;

            struct PayloadlessHandler;

            #[async_trait]
            impl AsyncEngine<SingleIn<String>, ManyOut<Annotated<String>>, anyhow::Error>
                for PayloadlessHandler
            {
                async fn generate(
                    &self,
                    input: SingleIn<String>,
                ) -> anyhow::Result<ManyOut<Annotated<String>>> {
                    let (data, ctx) = input.into_parts();
                    Ok(crate::pipeline::ResponseStream::new(
                        Box::pin(crate::stream::iter(vec![Annotated::from_data(data)])),
                        ctx.context(),
                    ))
                }
            }

            let namespace = drt.namespace("test").unwrap();
            let component = namespace.component("backend").unwrap();
            let ingress = Ingress::for_engine(Arc::new(PayloadlessHandler)).unwrap();
            tokio::spawn(async move {
                // Unified decode workers deliberately follow this path: the
                // endpoint is registered without a canary payload.
                let _ = component
                    .endpoint("generate")
                    .endpoint_builder()
                    .handler(ingress)
                    .start()
                    .await;
            });

            let client = reqwest::Client::new();
            for path in ["/health", "/live"] {
                let url = format!("http://{addr}{path}");
                let mut last_response = None;
                for _ in 0..50 {
                    let response = client.get(&url).send().await.unwrap();
                    let status = response.status();
                    let body = response.text().await.unwrap();
                    if status == 200 && body.contains("\"status\":\"ready\"") {
                        last_response = Some((status, body));
                        break;
                    }
                    last_response = Some((status, body));
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                let (status, body) = last_response.unwrap();
                assert_eq!(status, 200, "{path} response: {body}");
                assert!(
                    body.contains("\"status\":\"ready\""),
                    "{path} response: {body}"
                );
            }
        },
    )
    .await;
}

#[cfg(feature = "integration")]
#[tokio::test]
async fn test_health_check_with_payload_and_timeout() {
    // Test the complete health check flow with the new canary-based system:
    crate::logging::init();

    temp_env::async_with_vars(
        [
            (env_system::DYN_SYSTEM_PORT, Some("0")),
            (
                env_system::DYN_SYSTEM_STARTING_HEALTH_STATUS,
                Some("notready"),
            ),
            (
                env_system::DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS,
                Some("[\"test.endpoint\"]"),
            ),
            // Enable health check with short intervals for testing
            ("DYN_HEALTH_CHECK_ENABLED", Some("true")),
            (env_canary::DYN_CANARY_WAIT_TIME, Some("1")), // Send canary after 1 second of inactivity
            ("DYN_HEALTH_CHECK_REQUEST_TIMEOUT", Some("1")), // Immediately timeout to mimic unresponsiveness
            ("RUST_LOG", Some("info")),                      // Enable logging for test
        ],
        async {
            let drt = Arc::new(create_test_drt_async().await);

            // Get system status server info
            let system_info = drt
                .system_status_server_info()
                .expect("System status server should be started");
            let addr = system_info.socket_addr;

            let client = reqwest::Client::new();
            let health_url = format!("http://{}/health", addr);

            // Register an endpoint with health check payload
            let endpoint = "test.endpoint";
            let health_check_payload = serde_json::json!({
                "prompt": "health check test",
                "_health_check": true
            });

            // Register the endpoint and its health check payload
            {
                let system_health = drt.system_health();
                let system_health_lock = system_health.lock();
                system_health_lock.register_health_check_target(
                    endpoint,
                    crate::component::Instance {
                        component: "test_component".to_string(),
                        endpoint: "health".to_string(),
                        namespace: "test_namespace".to_string(),
                        instance_id: 1,
                        transport: crate::component::TransportType::Nats(endpoint.to_string()),
                        device_type: None,
                        request_plane_codec: None,
                    },
                    health_check_payload.clone(),
                );
            }

            // Check initial health - should be ready (default state)
            let response = client.get(&health_url).send().await.unwrap();
            let status = response.status();
            let body = response.text().await.unwrap();
            assert_eq!(status, 503, "Should be unhealthy initially (default state)");
            assert!(
                body.contains("\"status\":\"notready\""),
                "Should show notready status initially"
            );

            // Set endpoint to healthy state
            drt.system_health()
                .lock()
                .set_endpoint_health_status(endpoint, HealthStatus::Ready);

            // Check health again - should now be healthy
            let response = client.get(&health_url).send().await.unwrap();
            let status = response.status();
            let body = response.text().await.unwrap();

            assert_eq!(status, 200, "Should be healthy due to recent response");
            assert!(
                body.contains("\"status\":\"ready\""),
                "Should show ready status after response"
            );

            // Verify the endpoint status in SystemHealth directly
            let endpoint_status = drt
                .system_health()
                .lock()
                .get_endpoint_health_status(endpoint);
            assert_eq!(
                endpoint_status,
                Some(HealthStatus::Ready),
                "SystemHealth should show endpoint as Ready after response"
            );
        },
    )
    .await;
}

/// `/v1/loras` compat shim: with the legacy local registry empty, a LoRA
/// update registered in `engine_routes()` under `update/<name>` resolves via
/// the fallback and its JSON response is parsed into a `LoraResponse`. This
/// is the path unified-backend workers take for `/v1/loras`.
#[tokio::test]
async fn test_call_lora_endpoint_resolves_via_engine_routes() {
    temp_env::async_with_vars([(env_system::DYN_SYSTEM_PORT, None::<&str>)], async {
        let drt = create_test_drt_async().await;

        let callback: crate::engine_routes::EngineRouteCallback = Arc::new(|_body| {
            Box::pin(async move {
                Ok(serde_json::json!({
                    "status": "success",
                    "lora_name": "adapterA",
                    "lora_id": 42,
                }))
            })
        });
        // Unified Worker registers LoRA ops under the `update/` namespace.
        drt.engine_routes().register("update/load_lora", callback);

        // Local registry is empty, so resolution must fall through to
        // engine_routes.
        assert!(drt.local_endpoint_registry().get("load_lora").is_none());

        let response = call_lora_endpoint(
            &drt,
            "load_lora",
            serde_json::json!({"lora_name": "adapterA"}),
        )
        .await
        .expect("engine_routes fallback should resolve the control");

        assert_eq!(response.status, "success");
        assert_eq!(response.lora_name.as_deref(), Some("adapterA"));
        assert_eq!(response.lora_id, Some(42));
    })
    .await;
}

/// When neither the local registry nor `engine_routes()` holds the name,
/// the caller gets an explicit "LoRA management not available" error
/// rather than an opaque "endpoint not found".
#[tokio::test]
async fn test_call_lora_endpoint_missing_returns_clean_error() {
    temp_env::async_with_vars([(env_system::DYN_SYSTEM_PORT, None::<&str>)], async {
        let drt = create_test_drt_async().await;

        let err = call_lora_endpoint(&drt, "load_lora", serde_json::json!({}))
            .await
            .expect_err("missing handler must error");

        assert!(
            err.to_string().contains("LoRA management not available"),
            "expected explicit unavailable message, got: {err}"
        );
    })
    .await;
}

/// An update callback that returns `{"status":"error",...}` (rather than
/// raising) surfaces as a `LoraResponse{status:"error"}`. The `/v1/loras`
/// load/unload handlers map this to HTTP 500, preserving legacy semantics;
/// the direct `/engine/*` route would instead return HTTP 200 + this JSON.
#[tokio::test]
async fn test_call_lora_endpoint_propagates_error_status() {
    temp_env::async_with_vars([(env_system::DYN_SYSTEM_PORT, None::<&str>)], async {
        let drt = create_test_drt_async().await;

        let callback: crate::engine_routes::EngineRouteCallback = Arc::new(|_body| {
            Box::pin(async move {
                Ok(serde_json::json!({
                    "status": "error",
                    "message": "adapter not found",
                }))
            })
        });
        // Unified Worker registers LoRA ops under the `update/` namespace.
        drt.engine_routes().register("update/unload_lora", callback);

        let response = call_lora_endpoint(&drt, "unload_lora", serde_json::json!({}))
            .await
            .expect("a non-raising callback returns Ok even on logical error");

        assert_eq!(response.status, "error");
        assert_eq!(response.message.as_deref(), Some("adapter not found"));
    })
    .await;
}
