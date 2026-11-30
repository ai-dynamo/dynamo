// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use anyhow::{Context, ensure};
use dynamo_runtime::config::environment_names::llm as env;
use futures::{Stream, StreamExt, future::Either};
use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{ScoreReader, Scorers};
use crate::protocols::common::extensions::NvExt;
use crate::types::Annotated;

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

    pub(in crate::http::service) fn prepare(
        &self,
        ext: Option<&mut NvExt>,
    ) -> Option<InlineScores> {
        let ext = ext?;
        ext.prepare_activation_scores().then(|| InlineScores {
            scorers: self.scorers.clone(),
            wait: self.wait,
            return_handle: ext
                .extra_fields
                .iter()
                .flatten()
                .any(|f| f == "monitor_scores_handle"),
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

impl InlineScores {
    pub(in crate::http::service) async fn attach(&mut self, nvext: &mut Option<Value>) {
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
            Some(reader) => {
                reader
                    .rows(self.position, count, Instant::now() + self.wait)
                    .await
            }
            None => vec![Value::Null; count],
        };
        self.position += count;
        ext.insert("activation_scores".into(), Value::Array(rows));
    }

    /// Pull one generation chunk at a time so slow score reads apply backpressure.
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
                futures::pin_mut!(source);
                while let Some(mut chunk) = source.next().await {
                    if let Some(data) = chunk.data.as_mut() {
                        join.attach(nvext(data)).await;
                    }
                    yield chunk;
                }
            }),
        }
    }
}
