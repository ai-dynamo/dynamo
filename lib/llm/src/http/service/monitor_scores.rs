// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, sync::Arc, time::Duration};

use anyhow::{Context, ensure};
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

const PATH: &str = "/v1/monitor_scores";

mod inline;
mod reader;
pub(super) use inline::{InlineScores, ScoreConfig};
pub(super) use reader::ScoreReader;

pub(super) struct Scorers {
    endpoints: HashMap<String, Url>,
    client: Client,
    shutdown: CancellationToken,
}

impl Scorers {
    pub(super) fn new(origins: &str, shutdown: CancellationToken) -> anyhow::Result<Arc<Self>> {
        let mut endpoints: HashMap<String, Url> =
            serde_json::from_str(origins).context("invalid DYN_MONITOR_SCORES_ENDPOINTS")?;
        ensure!(
            !endpoints.is_empty(),
            "at least one monitor scorer is required"
        );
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
        Ok(Arc::new(Self {
            endpoints,
            client,
            shutdown,
        }))
    }
}

pub(super) fn router(scorers: Arc<Scorers>) -> (Vec<RouteDoc>, Router) {
    (
        vec![RouteDoc::new(Method::GET, PATH)],
        Router::new().route(PATH, get(scores)).with_state(scorers),
    )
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

/// Older workers can ignore unknown fields. Check once at completion so a
/// buffered handle can arrive on any chunk and backend errors keep their cause.
pub(super) fn require_handle<S, T>(
    source: S,
    required: bool,
    fields: fn(&T) -> (&Option<serde_json::Value>, bool),
) -> impl futures::Stream<Item = crate::types::Annotated<T>> + Send
where
    S: futures::Stream<Item = crate::types::Annotated<T>> + Send,
    T: Send,
{
    use crate::types::Annotated;
    if !required {
        return futures::future::Either::Left(source);
    }
    futures::future::Either::Right(async_stream::stream! {
        futures::pin_mut!(source);
        let mut seen = false;
        while let Some(frame) = source.next().await {
            if !frame.is_ok() || frame.error.is_some() {
                yield frame;
                return;
            }
            if !seen && let Some(data) = &frame.data {
                let (nvext, finished) = fields(data);
                seen = nvext.as_ref().and_then(|ext| ext.get("monitor_scores_handle"))
                    .is_some_and(|h| ["owner", "rid"].iter().all(|k|
                        h[*k].as_str().is_some_and(|v| !v.is_empty())));
                if finished && !seen {
                    break;
                }
            }
            yield frame;
        }
        if !seen {
            const MESSAGE: &str = "The selected worker did not return the requested monitor_scores_handle";
            let mut frame = Annotated::from_error(MESSAGE);
            frame.error = Some(super::error::invalid_argument(MESSAGE));
            yield frame;
        }
    })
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
    use std::convert::Infallible;
    use tokio::{net::TcpListener, sync::mpsc, task::JoinSet};
    use tokio_stream::wrappers::ReceiverStream;

    pub(super) async fn serve(servers: &mut JoinSet<()>, router: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        servers.spawn(async move { axum::serve(listener, router).await.unwrap() });
        origin
    }

    #[tokio::test]
    async fn explicit_handle_allows_late_delivery_and_rejects_legacy_workers() {
        use crate::types::Annotated;
        use serde_json::{Value, json};
        let source = |values: Vec<(Option<Value>, bool)>| {
            futures::stream::iter(values.into_iter().map(Annotated::from_data))
        };
        let handle = json!({"monitor_scores_handle": {"owner":"zone-a", "rid":"r1"}});
        fn fields(frame: &(Option<Value>, bool)) -> (&Option<Value>, bool) {
            (&frame.0, frame.1)
        }
        let delivered = require_handle(
            source(vec![(None, false), (Some(handle), true)]),
            true,
            fields,
        )
        .collect::<Vec<_>>()
        .await;
        assert_eq!(delivered.len(), 2);
        assert!(delivered.iter().all(Annotated::is_ok));
        for terminal in [false, true] {
            let legacy = || source(vec![(None, terminal)]);
            let frames = require_handle(legacy(), true, fields)
                .collect::<Vec<_>>()
                .await;
            assert!(!frames.last().unwrap().is_ok());
            assert!(
                require_handle(legacy(), false, fields)
                    .collect::<Vec<_>>()
                    .await[0]
                    .is_ok()
            );
        }
    }

    #[test]
    fn rejects_unsafe_origins_at_startup() {
        for origin in [
            "file:///etc/hosts",
            "http://user@scorer",
            "http://scorer/private",
        ] {
            let origins = serde_json::json!({"a":origin}).to_string();
            assert!(Scorers::new(&origins, CancellationToken::new()).is_err());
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
        let origins = serde_json::json!({"a":first,"b":second}).to_string();
        let (_, proxy) = router(Scorers::new(&origins, CancellationToken::new()).unwrap());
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

        let snapshot = get("a")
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

        let mut events = get("b").query(&[("stream", "true")]).send().await.unwrap();
        assert_eq!(events.headers()[header::CONTENT_TYPE], "text/event-stream");
        assert_eq!(events.chunk().await.unwrap().unwrap(), EVENT);
        let writer = rx.recv().await.unwrap();
        drop(events);
        tokio::time::timeout(Duration::from_secs(5), writer.closed())
            .await
            .expect("dropping the client must release the upstream SSE stream");

        assert_eq!(
            get(&first).send().await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }
}
