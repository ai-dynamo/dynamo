// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use axum::body::{Body, to_bytes};
use dynamo_backend_common::{
    DynamoError, EngineConfig,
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
    root: Option<String>,
    parent: Option<String>,
}

impl Models {
    fn select(mut self, requested: Option<&str>) -> Result<EngineConfig, DynamoError> {
        self.data.retain(|entry| !entry.id.trim().is_empty());
        let mut ids: BTreeSet<_> = self.data.iter().map(|entry| entry.id.as_str()).collect();
        // /v1/models lists LoRA adapters, but realtime session.update only accepts base names.
        for card in self
            .data
            .iter()
            .filter(|card| card.parent.as_deref().is_some_and(|p| !p.trim().is_empty()))
        {
            if requested == Some(card.id.as_str()) {
                return Err(invalid_argument(format!(
                    "vLLM realtime ASR does not support adapter model {:?}. Select a base model ID with --model",
                    card.id
                )));
            }
            ids.remove(card.id.as_str());
        }
        let (primary, aliases) = match requested {
            Some(id) if ids.contains(id) => (id, Vec::new()),
            Some(id) => return Err(invalid_argument(format!(
                "vLLM does not serve the configured ASR model {id:?}. Available base model IDs: {ids:?}"
            ))),
            None if self.data.is_empty() => {
                return Err(invalid_argument("vLLM /v1/models advertises no model IDs"));
            }
            None if ids.is_empty() => {
                return Err(invalid_argument("vLLM /v1/models advertises only adapter IDs. Realtime ASR requires a base model ID"));
            }
            None => self.base_names(ids.len() > 1).ok_or_else(|| {
                invalid_argument(format!(
                    "vLLM catalog does not identify a unique base model. Select one with --model: {ids:?}"
                ))
            })?,
        };
        Ok(EngineConfig {
            model: primary.to_owned(),
            served_model_name: Some(primary.to_owned()),
            model_aliases: aliases,
            ..Default::default()
        })
    }

    fn base_names(&self, multiple_ids: bool) -> Option<(&str, Vec<String>)> {
        // vLLM emits --served-model-name entries in order with the same root.
        // LoRA cards have a parent and describe separate models.
        let mut base = self.data.iter().filter(|entry| entry.parent.is_none());
        let primary = base.next()?;
        if multiple_ids && primary.root.as_deref().is_none_or(|r| r.trim().is_empty()) {
            return None;
        }
        let mut seen = BTreeSet::from([primary.id.as_str()]);
        let mut aliases = Vec::new();
        for entry in base {
            if entry.root != primary.root {
                return None;
            }
            if seen.insert(entry.id.as_str()) {
                aliases.push(entry.id.clone());
            }
        }
        if self.data.iter().any(|entry| {
            entry
                .parent
                .as_ref()
                .is_some_and(|parent| parent.trim().is_empty() || seen.contains(entry.id.as_str()))
        }) {
            return None;
        }
        Some((&primary.id, aliases))
    }
}

pub(super) async fn resolve_model(
    url: &str,
    requested: Option<&str>,
    connector: &Connector,
) -> Result<EngineConfig, DynamoError> {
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
        let models = serde_json::from_value::<Models>(serde_json::json!({"data": [
            {"id": ""}, {"id": " "}, {"id": "Qwen/ASR"}, {"id": "Qwen/ASR"},
            {"id": "adapter", "parent": "Qwen/ASR"}
        ]}))
        .unwrap();
        let config = models.select(None).unwrap();
        assert_eq!(config.model, "Qwen/ASR");
        assert!(config.model_aliases.is_empty());
    }

    #[test]
    fn base_names_follow_upstream_order_and_exclude_adapters() {
        let catalog = serde_json::json!({"data": [
            {"id": "adapter", "root": "/adapter", "parent": "z"},
            {"id": "z", "root": "/base"}, {"id": "b", "root": "/base"},
            {"id": "z", "root": "/base"}, {"id": "a", "root": "/base"}
        ]});
        let config = serde_json::from_value::<Models>(catalog.clone())
            .unwrap()
            .select(None)
            .unwrap();
        assert_eq!(config.served_model_name.as_deref(), Some("z"));
        assert_eq!(config.model_aliases, ["b", "a"]);
        let config = serde_json::from_value::<Models>(catalog)
            .unwrap()
            .select(Some("a"))
            .unwrap();
        assert_eq!(config.model, "a");
        assert!(config.model_aliases.is_empty());
    }

    #[test]
    fn ambiguous_cards_require_explicit_selection() {
        use serde_json::json;
        for second in [
            json!({"id": "b"}),
            json!({"id": "b", "root": " "}),
            json!({"id": "b", "root": "/other"}),
            json!({"id": "b", "parent": ""}),
        ] {
            let models = serde_json::from_value::<Models>(json!({"data": [
                {"id": "a", "root": "/base"}, second
            ]}))
            .unwrap();
            let error = models.select(None).unwrap_err().to_string();
            assert!(error.contains("--model"));
            assert!(error.contains("\"a\"") && error.contains("\"b\""));
        }
    }

    #[test]
    fn parented_id_is_unavailable_even_with_explicit_selection() {
        use serde_json::json;
        for data in [
            json!([{"id": "a", "parent": "base"}]),
            json!([{"id": "a", "root": "base"}, {"id": "a", "parent": "base"}]),
        ] {
            let catalog = json!({"data": data});
            let models = serde_json::from_value::<Models>(catalog.clone()).unwrap();
            assert!(
                models
                    .select(None)
                    .unwrap_err()
                    .to_string()
                    .contains("adapter")
            );
            let error = serde_json::from_value::<Models>(catalog)
                .unwrap()
                .select(Some("a"))
                .unwrap_err()
                .to_string();
            assert!(error.contains("does not support adapter model \"a\""));
        }
    }

    #[test]
    fn conflicting_roots_for_one_base_name_require_explicit_selection() {
        let catalog = serde_json::json!({"data": [
            {"id": "a", "root": "base"}, {"id": "a", "root": "other"}
        ]});
        let models = serde_json::from_value::<Models>(catalog.clone()).unwrap();
        assert!(
            models
                .select(None)
                .unwrap_err()
                .to_string()
                .contains("--model")
        );
        let model = serde_json::from_value::<Models>(catalog)
            .unwrap()
            .select(Some("a"))
            .unwrap();
        assert_eq!(model.model, "a");
        assert!(model.model_aliases.is_empty());
    }
}
