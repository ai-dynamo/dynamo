// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, sync::Arc, time::Duration};

use axum::http::{HeaderValue, StatusCode, header::AUTHORIZATION};
use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_runtime::engine_routes::{EngineHttpRequest, EngineHttpResponse, EngineRouteRegistry};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const ROUTE: &str = "control/weights_checker";
const TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone)]
struct NativeCredentials {
    admin: Option<HeaderValue>,
    api: Option<HeaderValue>,
}

fn credential(name: &str) -> anyhow::Result<Option<HeaderValue>> {
    match std::env::var(name) {
        Ok(key) if !key.is_empty() => {
            let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| anyhow::anyhow!("invalid bearer key in {name}"))?;
            value.set_sensitive(true);
            Ok(Some(value))
        }
        Ok(_) | Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => anyhow::bail!("invalid bearer key in {name}"),
    }
}

pub(crate) fn register(
    registry: &EngineRouteRegistry,
    client: reqwest::Client,
    endpoint: HttpEndpoint,
    token: &str,
    replica_dp: bool,
    [shutdown, engine_cleanup, engine_lost]: [CancellationToken; 3],
) -> anyhow::Result<()> {
    let credentials = NativeCredentials {
        admin: credential("SGLANG_ADMIN_API_KEY")?,
        api: credential("SGLANG_API_KEY")?,
    };
    registry.register_http_with_bearer_token(
        ROUTE.into(),
        token,
        Arc::new(move |request| {
            let client = client.clone();
            let endpoint = endpoint.clone();
            let credentials = credentials.clone();
            let shutdown = shutdown.clone();
            let engine_cleanup = engine_cleanup.clone();
            let engine_lost = engine_lost.clone();
            Box::pin(async move {
                let response = tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "Worker is shutting down"),
                    _ = engine_cleanup.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "SGLang engine has stopped"),
                    _ = engine_lost.cancelled() => failure(StatusCode::SERVICE_UNAVAILABLE, "SGLang engine is unavailable"),
                    result = tokio::time::timeout(TIMEOUT, check(&client, &endpoint, &credentials, replica_dp, request)) => {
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
    credentials: &NativeCredentials,
    replica_dp: bool,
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
    if let Err(error) = validate(&body) {
        return failure(StatusCode::BAD_REQUEST, error);
    }
    if replica_dp {
        return failure(
            StatusCode::BAD_REQUEST,
            "SGLang weight checks do not support multiple data-parallel replicas",
        );
    }
    if body.get("names").is_some() {
        match single_shard(client, endpoint, credentials.api.as_ref()).await {
            Ok(true) => {}
            Ok(false) => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    "Tensor names require SGLang to report TP=PP=1",
                );
            }
            Err(error) => {
                if matches!(
                    error.status(),
                    Some(StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
                ) {
                    return failure(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "SGLang rejected /server_info; check SGLANG_API_KEY",
                    );
                }
                return failure(StatusCode::INTERNAL_SERVER_ERROR, error.to_string());
            }
        }
    }

    let mut native_request = client
        .post(endpoint.with_path("/weights_checker"))
        .json(&body);
    if let Some(admin) = &credentials.admin {
        native_request = native_request.header(AUTHORIZATION, admin.clone());
    }
    let response = match native_request.send().await {
        Ok(response) => response,
        Err(error) => return failure(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
    };
    let status = response.status();
    if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
        return failure(
            StatusCode::INTERNAL_SERVER_ERROR,
            "SGLang rejected /weights_checker; check SGLANG_ADMIN_API_KEY",
        );
    }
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
    if !result["ranks"]
        .as_array()
        .is_some_and(|ranks| complete_report(ranks))
        || result["per_engine_checksum"]
            .as_str()
            .is_none_or(str::is_empty)
    {
        return failure(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Incomplete or duplicate SGLang weight checksum report; weight checks require PP=1",
        );
    }
    EngineHttpResponse {
        status: StatusCode::OK.as_u16(),
        body: result,
    }
}

// Each native record describes one WORLD rank. Its target and draft
// roles must agree on rank and size, and the records must cover that world once.
fn complete_report(ranks: &[Value]) -> bool {
    let size = ranks.len() as u64;
    let mut seen_ranks = HashSet::new();
    !ranks.is_empty()
        && ranks.iter().all(|record| {
            record["per_gpu_checksum"]
                .as_str()
                .is_some_and(|digest| !digest.is_empty())
                && record["checksums"].is_object()
                && record["parallelism_info"].as_array().is_some_and(|roles| {
                    let Some(rank) = roles.first().and_then(|role| role["rank"].as_u64()) else {
                        return false;
                    };
                    let mut seen_roles = HashSet::new();
                    rank < size
                        && seen_ranks.insert(rank)
                        && roles.iter().all(|role| {
                            role["role"]
                                .as_str()
                                .is_some_and(|name| !name.is_empty() && seen_roles.insert(name))
                                && role["rank"].as_u64() == Some(rank)
                                && role["size"].as_u64() == Some(size)
                                && role["pp_size"].as_u64() == Some(1)
                                && role["pp_rank"].as_u64() == Some(0)
                        })
                })
        })
}

fn validate(body: &Value) -> Result<(), &'static str> {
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
        return Ok(());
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
    Ok(())
}

async fn single_shard(
    client: &reqwest::Client,
    endpoint: &HttpEndpoint,
    api_key: Option<&HeaderValue>,
) -> Result<bool, reqwest::Error> {
    let mut request = client.get(endpoint.with_path("/server_info"));
    if let Some(api_key) = api_key {
        request = request.header(AUTHORIZATION, api_key.clone());
    }
    let info: Value = request.send().await?.error_for_status()?.json().await?;
    Ok(info["tp_size"].as_u64() == Some(1) && info["pp_size"].as_u64() == Some(1))
}

fn failure(status: StatusCode, message: impl Into<String>) -> EngineHttpResponse {
    EngineHttpResponse {
        status: status.as_u16(),
        body: json!({"success": false, "message": message.into()}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::transport::GrpcEndpoint;

    #[tokio::test]
    async fn replica_dp_rejects_checks_before_contacting_the_engine() {
        let grpc = GrpcEndpoint::parse("127.0.0.1:30001", "test").unwrap();
        let endpoint = HttpEndpoint::from_grpc(&grpc, 1).unwrap();
        let response = check(
            &reqwest::Client::new(),
            &endpoint,
            &NativeCredentials {
                admin: None,
                api: None,
            },
            true,
            EngineHttpRequest {
                method: "POST".into(),
                path: String::new(),
                body: json!({"action":"raw_checksum","names":["model.w"]}),
            },
        )
        .await;
        assert_eq!(response.status, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(
            response.body["message"],
            "SGLang weight checks do not support multiple data-parallel replicas"
        );
    }
}
