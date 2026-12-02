// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::{DisaggregationMode, DynamoError};
use dynamo_frontend_protocols::systemone::{VllmScoreCollector, causal_scoring_request};
use dynamo_llm::generate_format::{ClientRequest, GenerateFormat, Worker};
use tokio::time::{Instant, timeout_at};

use crate::client::{self, VllmClient};
use crate::convert::{ResponseState, build_generate_request};
use crate::generate_format::VllmFormat;

pub(crate) async fn probe(
    client: &VllmClient,
    deadline: Instant,
    model: &str,
) -> Result<(), DynamoError> {
    let id = format!(
        "dynamo-decision-probe-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    );
    let outcome = timeout_at(deadline, async {
        let native = causal_scoring_request(&[1, 2], &[3, 4], &id)
            .map_err(|error| client::invalid_argument(error.to_string()))?;
        let body = serde_json::to_vec(&native)
            .map_err(|error| client::invalid_argument(error.to_string()))?;
        let headers = [(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        )]
        .into_iter()
        .collect();
        let opened = VllmFormat
            .open(ClientRequest {
                body: &body,
                headers: &headers,
                default_request_id: &id,
            })
            .map_err(|error| client::invalid_argument(error.message))?;
        opened
            .validation
            .map_err(|error| client::invalid_argument(error.message))?;
        let request = (opened.bind)(&Worker {
            model,
            engine_info: &serde_json::Value::Null,
            kv_cache_block_size: 0,
            lora_name: None,
            tower_connector_lora_enabled: false,
            supports_content_parts: false,
        })
        .map_err(|error| client::invalid_argument(error.message))?
        .request;
        let mut state = ResponseState::new(&request, DisaggregationMode::Aggregated);
        let request = build_generate_request(request, id.clone(), DisaggregationMode::Aggregated)?;
        let mut stream = client.generate_stream(request, None).await?;
        let mut collector = VllmScoreCollector::new(vec![3, 4], 2)
            .map_err(|error| client::protocol_error(error.to_string()))?;
        while let Some(frame) = stream
            .message()
            .await
            .map_err(|status| client::stream_status_to_dynamo("decision scoring probe", status))?
        {
            if let Some(output) = state.convert(frame)? {
                let terminal = output.finish_reason.is_some();
                collector
                    .observe(&output)
                    .map_err(|error| client::protocol_error(error.to_string()))?;
                if terminal {
                    break;
                }
            }
        }
        collector.finish().map_err(|error| {
            client::protocol_error(format!("decision scoring probe failed: {error}"))
        })?;
        Ok(())
    })
    .await
    .unwrap_or_else(|_| {
        Err(dynamo_backend_common::error::connection_timeout(
            "decision scoring probe exceeded startup deadline",
        ))
    });
    if outcome.is_err() {
        // Closing GenerateStream alone does not abort a queued vLLM request.
        if !matches!(
            tokio::time::timeout(std::time::Duration::from_secs(1), client.abort(id)).await,
            Ok(Ok(()))
        ) {
            tracing::warn!("failed to abort the vLLM decision startup probe");
        }
    }
    outcome
}
