// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A fake Kubernetes API for the directories' tests. It lists EndpointSlices
//! filtered by each request's label selector, as the API server does, so a
//! test sees which slices a directory's selector leaves out.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::response::IntoResponse;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::Client;
use kube::core::{Expression, SelectorExt};

/// The path and label selector of each request, in order.
pub(super) type Requests = Arc<Mutex<Vec<(String, String)>>>;

/// Serves `slices` and holds every watch open. Returns a client for it and
/// the requests it gets.
pub(super) async fn serve(slices: &[EndpointSlice]) -> (Client, Requests) {
    let requests = Requests::default();
    let recorded = Arc::clone(&requests);
    let slices: Arc<[EndpointSlice]> = slices.into();
    let app = axum::Router::new().fallback(move |request: axum::extract::Request| {
        let (slices, recorded) = (Arc::clone(&slices), Arc::clone(&recorded));
        async move {
            let query = request.uri().query().unwrap_or_default();
            let selector = url::form_urlencoded::parse(query.as_bytes())
                .find(|(key, _)| key == "labelSelector")
                .map(|(_, selector)| selector.into_owned())
                .unwrap_or_default();
            let path = request.uri().path().to_owned();
            recorded.lock().unwrap().push((path, selector.clone()));
            if query.contains("watch=true") {
                std::future::pending::<()>().await;
            }
            let unlabelled = BTreeMap::new();
            let items: Vec<&EndpointSlice> = slices
                .iter()
                .filter(|slice| {
                    is_selected(
                        &selector,
                        slice.metadata.labels.as_ref().unwrap_or(&unlabelled),
                    )
                })
                .collect();
            axum::Json(serde_json::json!({
                "apiVersion": "discovery.k8s.io/v1", "kind": "EndpointSliceList",
                "metadata": {"resourceVersion": "1"}, "items": items,
            }))
            .into_response()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    let client = Client::try_from(kube::Config::new(url.parse().unwrap())).unwrap();
    (client, requests)
}

/// Whether `labels` match `selector` in the API server's syntax: `k=v`,
/// `k==v`, `k!=v`, `k in (a,b)`, `k notin (a,b)`, `k` and `!k`, joined by
/// commas. An empty selector matches every slice.
fn is_selected(selector: &str, labels: &BTreeMap<String, String>) -> bool {
    let mut depth = 0;
    selector
        .split(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            c == ',' && depth == 0
        })
        .map(str::trim)
        .filter(|requirement| !requirement.is_empty())
        .all(|requirement| expression(requirement).matches(labels))
}

fn expression(requirement: &str) -> Expression {
    let owned = |text: &str| text.trim().to_owned();
    let set = |values: &str| {
        values
            .trim()
            .trim_start_matches('(')
            .trim_end_matches(')')
            .split(',')
            .map(owned)
            .collect()
    };
    if let Some((key, values)) = requirement.split_once(" notin ") {
        Expression::NotIn(owned(key), set(values))
    } else if let Some((key, values)) = requirement.split_once(" in ") {
        Expression::In(owned(key), set(values))
    } else if let Some((key, value)) = requirement.split_once("!=") {
        Expression::NotEqual(owned(key), owned(value))
    } else if let Some((key, value)) = requirement.split_once('=') {
        Expression::Equal(owned(key), owned(value.trim_start_matches('=')))
    } else if let Some(key) = requirement.strip_prefix('!') {
        Expression::DoesNotExist(owned(key))
    } else {
        Expression::Exists(owned(requirement))
    }
}
