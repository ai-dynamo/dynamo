// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, sync::Arc, time::Duration};

use anyhow::ensure;
use axum::{
    Router,
    body::Body,
    extract::{Query, State},
    http::{HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use futures::StreamExt;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use super::RouteDoc;

pub(super) const PATH: &str = "/v1/monitor_scores";

struct Scorers {
    endpoints: HashMap<String, Url>,
    client: Client,
    shutdown: CancellationToken,
}

pub(super) fn router(
    mut endpoints: HashMap<String, Url>,
    shutdown: CancellationToken,
) -> anyhow::Result<(Vec<RouteDoc>, Router)> {
    for (owner, url) in &mut endpoints {
        ensure!(
            !owner.is_empty()
                && matches!(url.scheme(), "http" | "https")
                && url.host_str().is_some()
                && url.username().is_empty()
                && url.password().is_none()
                && url.path() == "/"
                && url.query().is_none()
                && url.fragment().is_none(),
            "each monitor scorer needs a name and an HTTP(S) origin without credentials, path, query or fragment"
        );
        url.set_path(PATH);
    }
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .retry(reqwest::retry::never())
        .build()?;
    Ok((
        vec![RouteDoc::new(Method::GET, PATH)],
        Router::new()
            .route(PATH, get(scores))
            .with_state(Arc::new(Scorers {
                endpoints,
                client,
                shutdown,
            })),
    ))
}

#[derive(Deserialize, Serialize)]
struct ScoreQuery {
    #[serde(skip_serializing)]
    owner: String,
    rid: String,
    scope: Option<String>,
    since: Option<String>,
    limit: Option<String>,
    stream: Option<String>,
}

async fn scores(State(state): State<Arc<Scorers>>, Query(query): Query<ScoreQuery>) -> Response {
    let Some(endpoint) = state.endpoints.get(&query.owner) else {
        return (StatusCode::NOT_FOUND, "Unknown monitor scorer").into_response();
    };
    let send = state.client.get(endpoint.clone()).query(&query).send();
    // Bound time to response headers while allowing a healthy SSE stream to stay open.
    let upstream = tokio::select! {
        _ = state.shutdown.cancelled() => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
        result = tokio::time::timeout(Duration::from_secs(30), send) => match result {
            Ok(Ok(response)) if !response.status().is_redirection() => response,
            Ok(_) => return StatusCode::BAD_GATEWAY.into_response(),
            Err(_) => return StatusCode::GATEWAY_TIMEOUT.into_response(),
        },
    };
    let mut response = Response::new(Body::empty());
    *response.status_mut() = upstream.status();
    for name in [
        header::CONTENT_TYPE,
        header::CONTENT_ENCODING,
        header::RETRY_AFTER,
    ] {
        if let Some(value) = upstream.headers().get(&name) {
            response.headers_mut().insert(name, value.clone());
        }
    }
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    *response.body_mut() = Body::from_stream(
        upstream
            .bytes_stream()
            .take_until(state.shutdown.clone().cancelled_owned()),
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;
    use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
    use dynamo_router_host::scorer_pools::Pools;
    use std::convert::Infallible;
    use tokio::{net::TcpListener, sync::mpsc, task::JoinSet};
    use tokio_stream::wrappers::ReceiverStream;

    async fn serve(servers: &mut JoinSet<()>, router: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        servers.spawn(async move { axum::serve(listener, router).await.unwrap() });
        origin
    }

    #[test]
    fn rejects_unsafe_origins_at_startup() {
        for origin in [
            "file:///etc/hosts",
            "http://user@scorer",
            "http://scorer/private",
        ] {
            let origins = HashMap::from([("a".to_string(), origin.parse().unwrap())]);
            assert!(router(origins, CancellationToken::new()).is_err());
        }
    }

    #[tokio::test]
    async fn looks_up_only_the_named_owner_and_preserves_the_scorer_response() {
        const EVENT: &str = "event: scores\ndata: {}\n\n";
        let mut servers = JoinSet::new();
        async fn snapshot(
            Query(q): Query<HashMap<String, String>>,
            h: HeaderMap,
        ) -> impl IntoResponse {
            assert!(!h.contains_key(header::AUTHORIZATION));
            assert!(!h.contains_key(header::COOKIE));
            (StatusCode::CONFLICT, axum::Json(q))
        }
        let first = serve(&mut servers, Router::new().route(PATH, get(snapshot))).await;
        let (tx, mut rx) = mpsc::channel(1);
        let stream = get(move |Query(q): Query<HashMap<String, String>>| {
            let tx = tx.clone();
            async move {
                assert_eq!(q["rid"], "sample/1");
                assert_eq!(q["stream"], "true");
                let (writer, reader) = mpsc::channel::<Result<&'static str, Infallible>>(1);
                writer.try_send(Ok(EVENT)).unwrap();
                tx.try_send(writer).unwrap();
                (
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(ReceiverStream::new(reader)),
                )
            }
        });
        let second = serve(&mut servers, Router::new().route(PATH, stream)).await;
        let first_addr = first.strip_prefix("http://").unwrap();
        let second_addr = second.strip_prefix("http://").unwrap();
        let config = serde_json::json!({"model-a":[first_addr], "model-b":[second_addr]});
        let pools = Pools::parse(Some(&config.to_string()), None).unwrap();
        let assigned_owner = |model: &str| {
            let mut req = PreprocessedRequest::builder()
                .model(model.to_string())
                .token_ids(vec![1])
                .sampling_options(Default::default())
                .stop_conditions(Default::default())
                .output_options(Default::default())
                .build()
                .unwrap();
            pools.admit(model, &mut req, Some("session"));
            req.scorer_assignment.unwrap().owner
        };
        let a = assigned_owner("model-a");
        let b = assigned_owner("model-b");
        let (_, proxy) = router(pools.origins().clone(), CancellationToken::new()).unwrap();
        let url = format!("{}{PATH}", serve(&mut servers, proxy).await);
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let get = |owner| {
            client
                .get(&url)
                .query(&[("owner", owner), ("rid", "sample/1")])
        };

        let snapshot = get(&a)
            .query(&[
                ("scope", "input"),
                ("since", "uuid:input:17"),
                ("limit", "2"),
            ])
            .bearer_auth("client-only")
            .header(header::COOKIE, "client-only")
            .send()
            .await
            .unwrap();
        assert_eq!(snapshot.status(), StatusCode::CONFLICT);
        assert_eq!(snapshot.headers()[header::CONTENT_TYPE], "application/json");
        assert_eq!(
            snapshot.json::<serde_json::Value>().await.unwrap(),
            serde_json::json!({"rid":"sample/1","scope":"input","since":"uuid:input:17","limit":"2"})
        );

        let mut events = get(&b).query(&[("stream", "true")]).send().await.unwrap();
        assert_eq!(events.headers()[header::CONTENT_TYPE], "text/event-stream");
        assert_eq!(events.chunk().await.unwrap().unwrap(), EVENT);
        let writer = rx.recv().await.unwrap();
        drop(events);
        tokio::time::timeout(Duration::from_secs(5), writer.closed())
            .await
            .expect("dropping the client must release the upstream SSE stream");

        assert_eq!(
            get(first_addr).send().await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }
}
