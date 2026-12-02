// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use axum::body::{Body, to_bytes};
use dynamo_backend_common::{
    DynamoError,
    error::{cannot_connect, invalid_argument},
};
use serde::Deserialize;
use tokio_tungstenite::Connector;

use super::IO_TIMEOUT;

#[derive(Deserialize)]
struct Models {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
}

impl Models {
    fn select(self, requested: Option<&str>) -> Result<String, DynamoError> {
        let mut ids: BTreeSet<_> = self
            .data
            .into_iter()
            .map(|entry| entry.id)
            .filter(|id| !id.trim().is_empty())
            .collect();
        match requested {
            Some(id) => ids.take(id).ok_or_else(|| {
                invalid_argument(format!(
                    "vLLM does not serve the configured ASR model {id:?}. Advertised model IDs: {ids:?}"
                ))
            }),
            None if ids.len() > 1 => Err(invalid_argument(format!(
                "vLLM advertises multiple model IDs. Select one with --model: {ids:?}"
            ))),
            None => ids
                .pop_first()
                .ok_or_else(|| invalid_argument("vLLM /v1/models advertises no model IDs")),
        }
    }
}

pub(super) async fn resolve_model(
    url: &str,
    requested: Option<&str>,
    connector: &Connector,
) -> Result<String, DynamoError> {
    let mut client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(IO_TIMEOUT);
    if let Connector::Rustls(config) = connector {
        client = client.use_preconfigured_tls(config.as_ref().clone());
    }
    let response = client
        .build()
        .map_err(|error| cannot_connect(format!("ASR HTTP setup failed: {error}")))?
        .get(url)
        .send()
        .await
        .map_err(|error| {
            cannot_connect(format!(
                "vLLM /v1/models request failed: {}",
                error.without_url()
            ))
        })?;
    if !response.status().is_success() {
        return Err(cannot_connect(format!(
            "vLLM /v1/models returned HTTP {}",
            response.status()
        )));
    }
    let body = to_bytes(Body::from_stream(response.bytes_stream()), 4 * 1024 * 1024)
        .await
        .map_err(|_| cannot_connect("vLLM /v1/models response incomplete or exceeds 4 MiB"))?;
    let models: Models = serde_json::from_slice(&body)
        .map_err(|_| cannot_connect("invalid model list from vLLM /v1/models"))?;
    models.select(requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_counts_distinct_nonempty_ids() {
        let models = Models {
            data: ["", " ", "Qwen/ASR", "Qwen/ASR"]
                .map(|id| Model { id: id.into() })
                .into(),
        };
        assert_eq!(models.select(None).unwrap(), "Qwen/ASR");
    }
}
