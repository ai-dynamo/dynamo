// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::http::HeaderMap;
use dynamo_runtime::config::environment_names::llm::request_trace as env;
use dynamo_telemetry::request_trace::{self, payload};
use tokio_util::sync::CancellationToken;

// Keep this test in its own binary because request-trace policy is cached per process.
#[tokio::test]
async fn payload_sampling_gates_handles_and_headers() {
    temp_env::async_with_vars(
        [
            (env::DYN_REQUEST_TRACE_RECORDS, Some("request_payload")),
            (env::DYN_REQUEST_TRACE_SINKS, Some("stderr")),
            (env::DYN_REQUEST_TRACE_PAYLOAD_SAMPLE_RATIO, Some("0.5")),
            (
                env::DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST,
                Some("x-request-id"),
            ),
        ],
        async {
            let shutdown = CancellationToken::new();
            request_trace::init_from_env_with_shutdown(shutdown.clone())
                .await
                .unwrap();

            let request = serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}],
            }))
            .unwrap();
            let mut headers = HeaderMap::new();
            headers.insert("x-request-id", "client-id".parse().unwrap());

            // These request IDs fall on opposite sides of the 0.5 cutoff.
            for (request_id, kept) in [("req-0", true), ("req-3", false)] {
                let captured = payload::capture_http_headers(request_id, &headers);
                assert_eq!(captured.is_some(), kept, "headers for {request_id}");
                let handle = payload::create_handle(&request, request_id, captured.map(Into::into));
                assert_eq!(handle.is_some(), kept, "handle for {request_id}");
            }

            shutdown.cancel();
            request_trace::shutdown_workers().await;
        },
    )
    .await;
}
