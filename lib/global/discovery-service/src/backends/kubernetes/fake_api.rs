// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A fake Kubernetes API for the directories' tests. It lists the
//! EndpointSlices that each expected selector takes, as the API server would,
//! and refuses a request with any other selector, so a test sees which slices
//! the directories' selectors leave out.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use axum::response::IntoResponse;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::Client;
use kube::core::{Selector, SelectorExt};

use super::mcs::imported_selector;

/// The path and label selector of each request, in order.
pub(super) type Requests = Arc<Mutex<Vec<(String, String)>>>;

/// Serves `slices` to requests with [`imported_selector`]; see
/// [`serve_selected`].
pub(super) async fn serve(slices: &[EndpointSlice]) -> (Client, Requests) {
    serve_selected(slices, [imported_selector()]).await
}

/// Serves `slices` to requests with one of `selectors`, and holds every
/// watch open. Returns a client for it and the requests it gets.
pub(super) async fn serve_selected(
    slices: &[EndpointSlice],
    selectors: impl IntoIterator<Item = Selector>,
) -> (Client, Requests) {
    let requests = Requests::default();
    let recorded = Arc::clone(&requests);
    let unlabelled = BTreeMap::new();
    let selected: Arc<HashMap<String, Vec<EndpointSlice>>> = Arc::new(
        selectors
            .into_iter()
            .map(|selector| {
                let matched = slices
                    .iter()
                    .filter(|slice| {
                        selector.matches(slice.metadata.labels.as_ref().unwrap_or(&unlabelled))
                    })
                    .cloned()
                    .collect();
                (selector.to_string(), matched)
            })
            .collect(),
    );
    let app = axum::Router::new().fallback(move |request: axum::extract::Request| {
        let (selected, recorded) = (Arc::clone(&selected), Arc::clone(&recorded));
        async move {
            let query = request.uri().query().unwrap_or_default();
            let selector = url::form_urlencoded::parse(query.as_bytes())
                .find(|(key, _)| key == "labelSelector")
                .map(|(_, selector)| selector.into_owned())
                .unwrap_or_default();
            let path = request.uri().path().to_owned();
            recorded.lock().unwrap().push((path, selector.clone()));
            let Some(items) = selected.get(&selector) else {
                return (StatusCode::BAD_REQUEST, "unexpected label selector").into_response();
            };
            if query.contains("watch=true") {
                std::future::pending::<()>().await;
            }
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
