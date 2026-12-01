// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::VecDeque,
    future::{Future, pending},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, ensure};
use dynamo_runtime::config::environment_names::llm as env;
use futures::{Stream, StreamExt, future::Either};
use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{ScoreReader, Scorers};
use dynamo_frontend_protocols::nvext::NvExt;
use dynamo_frontend_protocols::types::Annotated;

pub(in crate::http::service) struct ScoreConfig {
    pub(in crate::http::service) scorers: Option<Arc<Scorers>>,
    wait: Duration,
}

impl ScoreConfig {
    pub(in crate::http::service) fn from_env(shutdown: CancellationToken) -> anyhow::Result<Self> {
        let scorers = std::env::var_os(env::DYN_MONITOR_SCORES_ENDPOINTS)
            .map(|origins| {
                Scorers::new(
                    origins
                        .to_str()
                        .context("DYN_MONITOR_SCORES_ENDPOINTS must be UTF-8")?,
                    shutdown,
                )
            })
            .transpose()?;
        let wait_ms = std::env::var_os(env::DYN_MONITOR_SCORES_WAIT_MS)
            .map(|ms| {
                ms.to_str()
                    .and_then(|s| s.parse::<u64>().ok())
                    .context("DYN_MONITOR_SCORES_WAIT_MS must be an integer")
            })
            .transpose()?
            .unwrap_or(50);
        ensure!(
            wait_ms <= 5000,
            "DYN_MONITOR_SCORES_WAIT_MS must be at most 5000"
        );
        Ok(Self {
            scorers,
            wait: Duration::from_millis(wait_ms),
        })
    }

    pub(in crate::http::service) fn prepare(&self, ext: Option<&NvExt>) -> Option<InlineScores> {
        let ext = ext?;
        ext.requests_extra_field("activation_scores")
            .then(|| InlineScores {
                scorers: self.scorers.clone(),
                wait: self.wait,
                return_handle: ext.requests_extra_field("monitor_scores_handle"),
                reader: None,
                position: 0,
            })
    }
}

pub(in crate::http::service) struct InlineScores {
    scorers: Option<Arc<Scorers>>,
    wait: Duration,
    return_handle: bool,
    reader: Option<ScoreReader>,
    position: usize,
}

// Limit per-request read-ahead when the scorer falls behind generation.
const MAX_PENDING_FRAMES: usize = 16;

impl InlineScores {
    pub(in crate::http::service) async fn attach(&mut self, nvext: &mut Option<Value>) {
        self.attach_until(nvext, Instant::now() + self.wait, pending())
            .await;
    }

    async fn attach_until(
        &mut self,
        nvext: &mut Option<Value>,
        deadline: Instant,
        full: impl Future<Output = ()>,
    ) {
        let Some(ext) = nvext.as_mut().and_then(Value::as_object_mut) else {
            return;
        };
        if self.reader.is_none()
            && let (Some(scorers), Some(handle)) = (&self.scorers, ext.get("monitor_scores_handle"))
        {
            self.reader = scorers.reader(handle);
        }
        if !self.return_handle {
            ext.remove("monitor_scores_handle");
        }
        let Some(ids) = ext.get("completion_token_ids").and_then(Value::as_array) else {
            return;
        };
        let count = ids.len();
        if count == 0 {
            return;
        }
        let rows = match self.reader.as_mut() {
            Some(reader) => reader.rows(self.position, count, deadline, full).await,
            None => vec![Value::Null; count],
        };
        self.position += count;
        ext.insert("activation_scores".into(), Value::Array(rows));
    }

    /// Poll generation during score reads so token metrics observe arrivals before delivery.
    pub(in crate::http::service) fn stream<S, T>(
        join: Option<Self>,
        source: S,
        nvext: fn(&mut T) -> &mut Option<Value>,
    ) -> impl Stream<Item = Annotated<T>> + Send
    where
        S: Stream<Item = Annotated<T>> + Send,
        T: Send,
    {
        match join {
            None => Either::Left(source),
            Some(mut join) => Either::Right(async_stream::stream! {
                let source = source.fuse();
                futures::pin_mut!(source);
                let mut queued = VecDeque::new();
                loop {
                    let (mut chunk, arrived) = if let Some(next) = queued.pop_front() {
                        next
                    } else if let Some(frame) = source.next().await {
                        (frame, Instant::now())
                    } else {
                        break;
                    };
                    if let Some(data) = chunk.data.as_mut() {
                        let full = async {
                            while queued.len() < MAX_PENDING_FRAMES {
                                match source.next().await {
                                    Some(frame) => queued.push_back((frame, Instant::now())),
                                    // The last buffered frames still get their normal deadline.
                                    None => pending::<()>().await,
                                }
                            }
                        };
                        join.attach_until(nvext(data), arrived + join.wait, full).await;
                    }
                    yield chunk;
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn full_buffer_releases_the_oldest_frame_and_preserves_order() {
        // Accept TCP but never send score headers.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origins = json!({"owner": format!("http://{}", listener.local_addr().unwrap())});
        let join = InlineScores {
            scorers: Some(Scorers::new(&origins.to_string(), CancellationToken::new()).unwrap()),
            wait: Duration::from_secs(30),
            return_handle: false,
            reader: None,
            position: 0,
        };
        let polled = AtomicUsize::new(0);
        let source = futures::stream::iter(0..MAX_PENDING_FRAMES + 2).map(|i| {
            polled.fetch_add(1, Ordering::Relaxed);
            let mut ext = json!({"completion_token_ids":[i]});
            if i == 0 {
                ext["monitor_scores_handle"] = json!({"owner":"owner","rid":"r"});
            }
            Annotated::from_data(Some(ext))
        });
        let stream = InlineScores::stream(Some(join), source, |ext| ext);
        futures::pin_mut!(stream);
        for i in 0..2 {
            let frame = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                frame.data.unwrap().unwrap(),
                json!({"completion_token_ids":[i],"activation_scores":[null]})
            );
            assert_eq!(polled.load(Ordering::Relaxed), 1 + MAX_PENDING_FRAMES + i);
        }
    }
}
