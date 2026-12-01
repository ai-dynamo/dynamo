// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use anyhow::{Context, ensure};
use futures::future::BoxFuture;
use reqwest::{StatusCode, Url};
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio::time::{Instant, sleep_until, timeout_at};

use super::Scorers;

const PAGE_SIZE: usize = 128;
const MAX_PAGE_BYTES: usize = 1 << 20;
const POLL_INTERVAL: Duration = Duration::from_millis(25);
const RETRY_INTERVAL: Duration = Duration::from_millis(250);

#[derive(Deserialize)]
struct Monitor {
    outputs: Vec<Value>,
    // Both sidecars publish FP32 rows. Preserve those values through the JSON round trip.
    scores: Vec<Option<Vec<f32>>>,
    valid: Vec<bool>,
}

#[derive(Deserialize)]
struct Page {
    rid: String,
    scorer_instance_id: String,
    scope: Option<String>,
    offset: usize,
    cursor: String,
    monitors: BTreeMap<String, Monitor>,
    status: String,
    invalid_from: Option<usize>,
    complete: bool,
    has_more: bool,
    output_length: Option<usize>,
}

type PageRead = BoxFuture<'static, anyhow::Result<Option<Page>>>;

pub(in crate::http::service) struct ScoreReader {
    scorers: Arc<Scorers>,
    endpoint: Url,
    rid: String,
    cursor: String,
    schema: Option<(String, BTreeMap<String, Vec<Value>>)>,
    offset: usize,
    buffered: std::vec::IntoIter<Value>,
    done: bool,
    poll_after: Instant,
    pending: Option<PageRead>,
}

impl Scorers {
    pub(in crate::http::service) fn reader(
        self: &Arc<Self>,
        handle: &Value,
    ) -> Option<ScoreReader> {
        let endpoint = self.endpoints.get(handle.get("owner")?.as_str()?)?.clone();
        let rid = handle.get("rid")?.as_str()?.to_owned();
        if rid.is_empty() {
            return None;
        }
        Some(ScoreReader {
            scorers: self.clone(),
            endpoint,
            rid,
            cursor: "0".into(),
            schema: None,
            offset: 0,
            buffered: Vec::new().into_iter(),
            done: false,
            poll_after: Instant::now(),
            pending: None,
        })
    }
}

impl ScoreReader {
    /// Absolute generated-token positions. A late page may span tokens already released as null.
    pub(in crate::http::service) async fn rows(
        &mut self,
        start: usize,
        count: usize,
        deadline: Instant,
        full: impl std::future::Future<Output = ()>,
    ) -> Vec<Value> {
        if count == 0 {
            return Vec::new();
        }
        let mut rows = vec![Value::Null; count];
        let end = start.saturating_add(count);
        let shutdown = self.scorers.shutdown.clone();
        let read = async {
            loop {
                let first = self.offset - self.buffered.len();
                for pos in first..end.min(self.offset) {
                    let row = self.buffered.next().unwrap();
                    if pos >= start {
                        rows[pos - start] = row;
                    }
                }
                let now = Instant::now();
                if self.offset >= end || self.done || now >= deadline {
                    break;
                }
                if self.pending.is_none() {
                    if self.poll_after > now {
                        sleep_until(self.poll_after).await;
                        continue;
                    }
                    self.poll_after = now + POLL_INTERVAL;
                    // Releasing a chunk at its deadline must not cancel a scorer read.
                    self.pending = Some(self.page());
                }
                let result = self.pending.as_mut().unwrap().await;
                self.pending = None;
                let page = match result {
                    Ok(Some(page)) => page,
                    Ok(None) => continue,
                    Err(error) if error.is::<reqwest::Error>() => {
                        self.poll_after = Instant::now() + RETRY_INTERVAL;
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                let invalid_from = if page.status == "unavailable" {
                    Some(0)
                } else {
                    page.invalid_from
                };
                self.accept(page)?;
                if let Some(pos) = invalid_from {
                    rows[pos.saturating_sub(start).min(count)..].fill(Value::Null);
                }
                if self.buffered.len() > 0 {
                    self.poll_after = Instant::now();
                }
            }
            anyhow::Ok(())
        };
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => {},
            result = timeout_at(deadline, read) => if let Ok(Err(error)) = result {
                tracing::debug!(%error, "Inline monitor scores unavailable");
                self.done = true;
            },
            _ = full => {},
        }
        rows
    }

    fn page(&self) -> PageRead {
        let first = self.schema.is_none();
        let request = self.scorers.client.get(self.endpoint.clone()).query(&[
            ("rid", self.rid.as_str()),
            ("scope", "output"),
            ("since", self.cursor.as_str()),
            ("limit", &PAGE_SIZE.to_string()),
        ]);
        Box::pin(Self::fetch(request, first))
    }

    async fn fetch(request: reqwest::RequestBuilder, first: bool) -> anyhow::Result<Option<Page>> {
        let mut response = request.send().await?;
        let status = response.status();
        // The first generation result can arrive before the sidecar registers its request.
        if status == StatusCode::NOT_FOUND && first {
            return Ok(None);
        }
        if status.is_server_error()
            || matches!(
                status,
                StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
            )
        {
            response.error_for_status_ref()?;
        }
        ensure!(status.is_success(), "scorer HTTP {status}");
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                chunk.len() <= MAX_PAGE_BYTES - body.len(),
                "oversized score page"
            );
            body.extend_from_slice(&chunk);
        }
        Ok(Some(serde_json::from_slice(&body)?))
    }

    fn accept(&mut self, page: Page) -> anyhow::Result<()> {
        ensure!(
            page.rid == self.rid
                && page.offset == self.offset
                && page.scope.as_deref().unwrap_or("output") == "output",
            "wrong score page"
        );
        let count = page
            .monitors
            .values()
            .next()
            .context("empty monitors")?
            .scores
            .len();
        let end = self
            .offset
            .checked_add(count)
            .context("invalid score offset")?;
        ensure!(
            count <= PAGE_SIZE
                && page.output_length.is_none_or(|n| end <= n)
                && !page.cursor.is_empty()
                && (count == 0 || self.cursor != page.cursor)
                && (!page.has_more || count > 0),
            "invalid score cursor or extent"
        );
        ensure!(
            matches!(
                page.status.as_str(),
                "running" | "completed" | "unavailable" | "partial"
            ),
            "unknown score status"
        );
        // Transposing from probe-first pages repeats each probe name for every token.
        let key_bytes: usize = page.monitors.keys().map(String::len).sum();
        ensure!(
            key_bytes.saturating_mul(count) <= MAX_PAGE_BYTES,
            "oversized inline score keys"
        );
        let mut descriptors = BTreeMap::new();
        let mut rows = vec![Map::new(); count];
        for (name, monitor) in page.monitors {
            ensure!(
                !name.is_empty()
                    && !monitor.outputs.is_empty()
                    && monitor.scores.len() == count
                    && monitor.valid.len() == count,
                "inconsistent monitor page"
            );
            for (i, (row, valid)) in monitor.scores.into_iter().zip(monitor.valid).enumerate() {
                let value = match row {
                    Some(values)
                        if valid
                            && values.iter().all(|v| v.is_finite())
                            && values.len() == monitor.outputs.len()
                            && page.status != "unavailable"
                            && page.invalid_from.is_none_or(|pos| self.offset + i < pos) =>
                    {
                        Value::from(values)
                    }
                    _ => Value::Null,
                };
                rows[i].insert(name.clone(), value);
            }
            descriptors.insert(name, monitor.outputs);
        }
        let schema = (page.scorer_instance_id, descriptors);
        ensure!(
            self.schema.as_ref().is_none_or(|old| old == &schema),
            "score owner or outputs changed"
        );
        self.schema = Some(schema);
        self.cursor = page.cursor;
        self.offset = end;
        self.buffered = rows
            .into_iter()
            .map(|row| {
                if row.values().all(Value::is_null) {
                    Value::Null
                } else {
                    Value::Object(row)
                }
            })
            .collect::<Vec<_>>()
            .into_iter();
        self.done = (page.complete && !page.has_more)
            || page.status == "unavailable"
            || page.invalid_from.is_some_and(|pos| end >= pos);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::Query, response::IntoResponse, routing::get};
    use serde_json::json;
    use std::{
        collections::HashMap,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio::task::JoinSet;
    use tokio_util::sync::CancellationToken;

    fn page(offset: usize, cursor: &str, rows: &[Option<f64>]) -> Value {
        let scores: Vec<_> = rows.iter().map(|value| value.map(|v| vec![v])).collect();
        json!({
            "rid":"gen/a", "scorer_instance_id":"replica-1", "cursor":cursor, "offset":offset,
            "status":"running", "complete":false, "has_more":false,
            "monitors":{
                "cyber":{"outputs":[{"name":"risk","score_type":"logit"}],
                    "scores":scores, "valid":rows.iter().map(Option::is_some).collect::<Vec<_>>()},
                "other":{"outputs":[{"name":"other","score_type":"logit"}],
                         "scores":vec![Value::Null;rows.len()], "valid":vec![false;rows.len()]}
            }
        })
    }

    #[test]
    fn rejects_cross_request_positions_and_monitor_layout_changes() {
        let scorers =
            Scorers::new(r#"{"a":"http://localhost"}"#, CancellationToken::new()).unwrap();
        let mut reader = scorers.reader(&json!({"owner":"a","rid":"gen/a"})).unwrap();
        let first = page(0, "first", &[Some(1.0)]);
        reader
            .accept(serde_json::from_value(first).unwrap())
            .unwrap();
        let second = page(1, "second", &[Some(2.0)]);
        for (path, value) in [
            ("/rid", json!("another request")),
            ("/offset", json!(0)),
            ("/scorer_instance_id", json!("another replica")),
            ("/monitors/cyber/outputs/0/name", json!("another column")),
        ] {
            let mut bad = second.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(reader.accept(serde_json::from_value(bad).unwrap()).is_err());
        }
    }

    #[tokio::test]
    async fn an_in_flight_page_survives_the_first_chunks_deadline() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let attempts = Arc::new(AtomicUsize::new(0));
        let route = get({
            let (started, release, attempts) = (started.clone(), release.clone(), attempts.clone());
            move || {
                let (started, release) = (started.clone(), release.clone());
                attempts.fetch_add(1, Ordering::SeqCst);
                async move {
                    started.notify_one();
                    release.notified().await;
                    Json(page(0, "next", &[Some(0.0), Some(1.0)]))
                }
            }
        });
        let mut servers = JoinSet::new();
        let origin = super::super::tests::serve(
            &mut servers,
            Router::new().route(super::super::PATH, route),
        )
        .await;
        let scorers =
            Scorers::new(&json!({"a":origin}).to_string(), CancellationToken::new()).unwrap();
        let mut reader = scorers.reader(&json!({"owner":"a","rid":"gen/a"})).unwrap();
        {
            let deadline = Instant::now() + Duration::from_secs(5);
            let first = reader.rows(0, 1, deadline, std::future::pending());
            tokio::pin!(first);
            tokio::select! {
                _ = started.notified() => {},
                _ = &mut first => panic!("first chunk finished before the GET arrived"),
            }
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(5)).await;
            assert_eq!(first.await, [Value::Null]);
            tokio::time::resume();
        }
        release.notify_one();
        let rows = reader
            .rows(
                1,
                1,
                Instant::now() + Duration::from_secs(5),
                std::future::pending(),
            )
            .await;
        assert_eq!(rows, [json!({"cyber":[1.0],"other":null})]);
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reads_owner_pages_by_output_position_even_after_a_timed_out_range() {
        let ready = Arc::new(AtomicBool::new(false));
        let attempts = Arc::new(AtomicUsize::new(0));
        let route = get({
            let ready = ready.clone();
            let attempts = attempts.clone();
            move |Query(q): Query<HashMap<String, String>>| {
                let ready = ready.clone();
                let attempts = attempts.clone();
                async move {
                    assert_eq!((&q["scope"][..], &q["rid"][..]), ("output", "gen/a"));
                    let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                    let body = match &q["since"][..] {
                        "0" if attempt == 0 => return StatusCode::NOT_FOUND.into_response(),
                        "0" => page(0, "opaque-a", &[Some(0.0), Some(1.0), None]),
                        "opaque-a" if attempt == 3 => {
                            return StatusCode::SERVICE_UNAVAILABLE.into_response();
                        }
                        "opaque-a" if !ready.load(Ordering::SeqCst) => page(3, "opaque-a", &[]),
                        "opaque-a" => {
                            let mut p = page(3, "opaque-b", &[Some(3.0), Some(4.0), Some(5.0)]);
                            p["complete"] = true.into();
                            p["status"] = "partial".into();
                            p["invalid_from"] = 5.into();
                            p
                        }
                        _ => panic!("unexpected cursor"),
                    };
                    Json(body).into_response()
                }
            }
        });
        let mut servers = JoinSet::new();
        let origin = super::super::tests::serve(
            &mut servers,
            Router::new().route(super::super::PATH, route),
        )
        .await;
        let scorers = Scorers::new(
            &json!({"owner":origin}).to_string(),
            CancellationToken::new(),
        )
        .unwrap();
        assert!(
            scorers
                .reader(&json!({"owner":origin, "rid":"gen/a"}))
                .is_none()
        );
        let mut reader = scorers
            .reader(&json!({"owner":"owner","rid":"gen/a"}))
            .unwrap();
        let rows = reader
            .rows(
                0,
                1,
                Instant::now() + Duration::from_secs(5),
                std::future::pending(),
            )
            .await;
        assert_eq!(rows, vec![json!({"cyber":[0.0],"other":null})]);
        assert_eq!(
            reader
                .rows(
                    1,
                    3,
                    Instant::now() + Duration::from_millis(100),
                    std::future::pending()
                )
                .await,
            vec![
                json!({"cyber":[1.0],"other":null}),
                Value::Null,
                Value::Null
            ]
        );
        ready.store(true, Ordering::SeqCst);
        assert_eq!(
            reader
                .rows(
                    4,
                    4,
                    Instant::now() + Duration::from_secs(5),
                    std::future::pending()
                )
                .await,
            vec![
                json!({"cyber":[4.0],"other":null}),
                Value::Null,
                Value::Null,
                Value::Null
            ]
        );
    }
}
