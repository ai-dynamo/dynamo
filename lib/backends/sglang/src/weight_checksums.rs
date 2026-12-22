// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use axum::http::StatusCode;
use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_runtime::engine_routes::{EngineHttpRequest, EngineHttpResponse, EngineRouteRegistry};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const ROUTE: &str = "control/weights_checker";
const TIMEOUT: Duration = Duration::from_secs(300);

pub(crate) fn register(
    registry: &EngineRouteRegistry,
    client: reqwest::Client,
    endpoint: HttpEndpoint,
    shutdown: CancellationToken,
    engine_cleanup: CancellationToken,
    engine_lost: CancellationToken,
) -> anyhow::Result<()> {
    registry.register_http(
        ROUTE.into(),
        Arc::new(move |request| {
            let client = client.clone();
            let endpoint = endpoint.clone();
            let shutdown = shutdown.clone();
            let engine_cleanup = engine_cleanup.clone();
            let engine_lost = engine_lost.clone();
            Box::pin(async move {
                let response = tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "Worker is shutting down"),
                    _ = engine_cleanup.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "SGLang engine has stopped"),
                    _ = engine_lost.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "SGLang engine is unavailable"),
                    result = tokio::time::timeout(TIMEOUT, check(&client, &endpoint, request)) => {
                        result.unwrap_or_else(|_| failure(StatusCode::GATEWAY_TIMEOUT, "SGLang weight check timed out"))
                    }
                };
                Ok(response)
            })
        }),
    )
}

async fn check(
    client: &reqwest::Client,
    endpoint: &HttpEndpoint,
    request: EngineHttpRequest,
) -> EngineHttpResponse {
    if !request.path.is_empty() {
        return failure(StatusCode::NOT_FOUND, "Unknown engine route");
    }
    if request.method != "POST" {
        return failure(StatusCode::METHOD_NOT_ALLOWED, "Use POST");
    }
    let body = if request.body.is_null() {
        json!({})
    } else {
        request.body
    };
    match validate(&body) {
        Err(error) => return failure(StatusCode::BAD_REQUEST, error),
        Ok(true) => match single_shard(client, endpoint).await {
            Ok(true) => {}
            Ok(false) => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    "Tensor names require SGLang to report TP=PP=1",
                );
            }
            Err(error) => return failure(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
        },
        Ok(false) => {}
    }

    // One listener fans the check out to the deployment's scheduler ranks.
    let response = match client
        .post(endpoint.with_path("/weights_checker"))
        .json(&body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => return failure(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
    };
    let status = response.status();
    let result = match response.json::<Value>().await {
        Ok(result) => result,
        Err(_) => {
            return failure(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("SGLang weight check returned HTTP {status} without a JSON report"),
            );
        }
    };
    if !status.is_success() || result["success"].as_bool() != Some(true) {
        return failure(
            StatusCode::INTERNAL_SERVER_ERROR,
            result["message"]
                .as_str()
                .unwrap_or("SGLang weight check failed"),
        );
    }
    let complete_ranks = result["ranks"].as_array().is_some_and(|ranks| {
        !ranks.is_empty()
            && ranks.iter().all(|rank| {
                rank["per_gpu_checksum"]
                    .as_str()
                    .is_some_and(|digest| !digest.is_empty())
                    && rank["checksums"].is_object()
                    && rank["parallelism_info"]
                        .as_array()
                        .is_some_and(|layout| !layout.is_empty())
            })
    });
    if !complete_ranks
        || result["per_engine_checksum"]
            .as_str()
            .is_none_or(str::is_empty)
    {
        return failure(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Incomplete SGLang weight checksum report",
        );
    }
    EngineHttpResponse {
        status: StatusCode::OK.as_u16(),
        body: result,
    }
}

/// Returns whether this request needs the tensor and pipeline topology checked.
fn validate(body: &Value) -> Result<bool, &'static str> {
    let body = body.as_object().ok_or("Expected a JSON object")?;
    if body
        .keys()
        .any(|key| !matches!(key.as_str(), "action" | "selector" | "names"))
    {
        return Err("Expected only action, selector and names");
    }
    let action = match body.get("action") {
        None => "checksum",
        Some(value) => value.as_str().ok_or("Use checksum or raw_checksum")?,
    };
    if !matches!(action, "checksum" | "raw_checksum") {
        return Err("Use checksum or raw_checksum");
    }
    if let Some(selector) = body.get("selector")
        && !matches!(selector.as_str(), Some("all" | "target" | "draft"))
    {
        return Err("Use selector all, target or draft");
    }
    let Some(names) = body.get("names") else {
        return Ok(false);
    };
    if action != "raw_checksum"
        || !names.as_array().is_some_and(|names| {
            !names.is_empty()
                && names
                    .iter()
                    .all(|name| name.as_str().is_some_and(|s| !s.is_empty()))
        })
    {
        return Err("names requires raw_checksum and a nonempty list of tensor names");
    }
    Ok(true)
}

async fn single_shard(
    client: &reqwest::Client,
    endpoint: &HttpEndpoint,
) -> Result<bool, reqwest::Error> {
    let info: Value = client
        .get(endpoint.with_path("/server_info"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(info["tp_size"].as_u64() == Some(1) && info["pp_size"].as_u64() == Some(1))
}

fn failure(status: StatusCode, message: impl Into<String>) -> EngineHttpResponse {
    EngineHttpResponse {
        status: status.as_u16(),
        body: json!({"success": false, "message": message.into()}),
    }
}
