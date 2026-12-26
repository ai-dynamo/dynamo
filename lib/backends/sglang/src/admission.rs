// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One discovery entry covers every local DP listener. A grant therefore
//! requires an uninterrupted observation of the same weights on all of them.

use std::time::Duration;

use dynamo_backend_common::DynamoError;
use dynamo_backend_common::admission::AdmissionIdentity;
use dynamo_backend_common::serving::{EngineServingState, EngineServingStates};
use futures::{StreamExt, future::try_join_all, stream::FuturesUnordered};
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tonic_v14::Streaming;

use crate::client::{self, Client, Pool};
use crate::discovery::EngineInfo;
use crate::proto::{EngineStateSnapshot, WatchEngineStateRequest};

// SGLang refreshes after five idle seconds plus a scheduler read (20s by default).
const WATCH_TIMEOUT: Duration = Duration::from_secs(30);
const RPC: &str = "WatchEngineState";

#[derive(Clone)]
struct Listener {
    client: Client,
    instance_id: String,
}

type Stream = Streaming<EngineStateSnapshot>;

async fn snapshot(
    stream: &mut Stream,
    deadline: Instant,
) -> Result<EngineStateSnapshot, DynamoError> {
    client::rpc_with_deadline(RPC, deadline, stream.message())
        .await?
        .ok_or_else(|| client::engine_shutdown("SGLang WatchEngineState ended"))
}

async fn subscribe(
    listeners: &[Listener],
    deadline: Instant,
) -> Result<(Vec<EngineStateSnapshot>, Vec<Stream>), DynamoError> {
    let watches = try_join_all(listeners.iter().map(|listener| async move {
        let mut stream = client::contract_rpc_with_deadline(
            RPC,
            client::GRPC_SERVICE,
            deadline,
            listener
                .client
                .clone()
                .watch_engine_state(WatchEngineStateRequest {}),
        )
        .await?
        .into_inner();
        let initial = snapshot(&mut stream, deadline).await?;
        if initial.instance_id.trim().is_empty() || initial.revision == 0 {
            return Err(client::protocol_error(
                "WatchEngineState must identify the discovered SGLang runtime",
            ));
        }
        if initial.instance_id != listener.instance_id {
            return Err(client::invalid_argument(
                "SGLang runtime changed since discovery",
            ));
        }
        Ok((initial, stream))
    }))
    .await?;
    Ok(watches.into_iter().unzip())
}

fn version(states: &[EngineStateSnapshot]) -> Option<String> {
    let version = states.first()?.weight_version.as_deref()?;
    (!version.trim().is_empty()
        && states
            .iter()
            .all(|s| s.ready && s.weight_version.as_deref() == Some(version)))
    .then(|| version.to_owned())
}

async fn next(
    index: usize,
    mut stream: Stream,
) -> Result<(usize, EngineStateSnapshot, Stream), DynamoError> {
    let update = snapshot(&mut stream, Instant::now() + WATCH_TIMEOUT).await?;
    Ok((index, update, stream))
}

async fn observe(
    mut states: Vec<EngineStateSnapshot>,
    streams: Vec<Stream>,
    tx: &watch::Sender<Option<EngineServingState>>,
    state: &mut EngineServingState,
) -> Result<(), DynamoError> {
    let mut pending: FuturesUnordered<_> = streams
        .into_iter()
        .enumerate()
        .map(|(i, s)| next(i, s))
        .collect();
    let mut publish = |states: &[EngineStateSnapshot]| {
        let weights = version(states);
        // A watch receiver may coalesce pause/resume or A -> B -> A.
        if state.ready && weights != state.weight_version {
            state.observation_epoch += 1;
        }
        state.revision += 1;
        state.ready = weights.is_some();
        state.weight_version = weights;
        tx.send_replace(Some(state.clone()));
    };
    publish(&states);
    while let Some(update) = pending.next().await {
        let (index, update, stream) = update?;
        let previous = &states[index];
        if update.instance_id != previous.instance_id || update.revision <= previous.revision {
            return Err(client::protocol_error(
                "SGLang WatchEngineState lost continuity",
            ));
        }
        let changed =
            update.ready != previous.ready || update.weight_version != previous.weight_version;
        states[index] = update;
        pending.push(next(index, stream));
        if changed {
            publish(&states);
        }
    }
    Err(client::engine_shutdown("SGLang has no state streams"))
}

pub(crate) struct Admission {
    listeners: Vec<Listener>,
    pub states: EngineServingStates,
    pub stop: CancellationToken,
}

impl Admission {
    pub async fn start(
        started: &[(Pool, EngineInfo)],
        deadline: Instant,
        retry: Duration,
        stop: CancellationToken,
    ) -> Result<Self, DynamoError> {
        let listeners: Vec<_> = started
            .iter()
            .map(|(pool, info)| Listener {
                client: pool.control_client(),
                instance_id: info.instance_id.clone(),
            })
            .collect();
        let mut subscription = subscribe(&listeners, deadline).await?;
        let ids: Vec<_> = listeners.iter().map(|l| l.instance_id.as_str()).collect();
        let mut state = EngineServingState {
            instance_id: match ids.as_slice() {
                [id] => id.to_string(),
                _ => serde_json::Value::from(ids).to_string(),
            },
            revision: 0,
            observation_epoch: 1,
            ready: false,
            weight_version: None,
        };
        let (tx, states) = watch::channel(None);
        let admission = Self {
            listeners: listeners.clone(),
            states,
            stop: stop.clone(),
        };
        tokio::spawn(async move {
            let run = async {
                loop {
                    let (initial, streams) = subscription;
                    let result = observe(initial, streams, &tx, &mut state).await;
                    tx.send_replace(None);
                    state.observation_epoch += 1;
                    state.ready = false;
                    tracing::warn!(?result, "SGLang state lost, withdrawing worker");
                    loop {
                        tokio::time::sleep(retry).await;
                        match subscribe(&listeners, Instant::now() + WATCH_TIMEOUT).await {
                            Ok(watches) => {
                                subscription = watches;
                                break;
                            }
                            Err(error) => tracing::debug!(%error, "SGLang state reconnect failed"),
                        }
                    }
                }
            };
            tokio::select! {
                _ = stop.cancelled() => {}
                _ = tx.closed() => {}
                _ = run => {}
            }
        });
        Ok(admission)
    }

    pub async fn verify(&self, expected: &AdmissionIdentity) -> Result<(), DynamoError> {
        // A new subscription starts with a fresh scheduler read on each rank.
        let (fresh, _) = subscribe(&self.listeners, Instant::now() + WATCH_TIMEOUT).await?;
        let matches = self.states.borrow().as_ref().is_some_and(|s| {
            s.ready
                && s.instance_id == expected.engine_instance_id
                && s.observation_epoch == expected.observation_epoch
                && s.weight_version.as_ref() == Some(&expected.weight_version)
        });
        if self.stop.is_cancelled() || self.states.has_changed().is_err() {
            return Err(client::engine_shutdown("SGLang observation stopped"));
        }
        if !matches || version(&fresh).as_ref() != Some(&expected.weight_version) {
            return Err(client::invalid_argument(
                "SGLang no longer serves the requested weights",
            ));
        }
        Ok(())
    }
}
