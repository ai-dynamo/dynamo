// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::Path, time::Duration};

use anyhow::{Context, Result};
use dynamo_fpm::{FpmDirectPublisher, FpmEventRelay};
use dynamo_mocker::common::protocols::{ForwardPassSnapshot, FpmPublisher};
use dynamo_runtime::component::Endpoint;
use dynamo_runtime::config::environment_names::{event_plane, llm, zmq_broker};
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_runtime::transports::zmq::sockets::{SharedPubSocket, bind_pub_socket, send_multipart};
use dynamo_runtime::{DistributedRuntime, Runtime};
use serde_json::{Value, json};

enum Producer {
    Direct {
        _publisher: FpmDirectPublisher,
        sinks: Vec<FpmPublisher>,
    },
    Relay {
        _relay: FpmEventRelay,
        sockets: Vec<SharedPubSocket>,
    },
}

impl Producer {
    async fn send(&self, rank: usize, id: Option<u64>) -> Result<()> {
        let count = if rank == 1 && id.is_some_and(|id| id % 4 == 1) {
            64
        } else {
            1
        };
        let wall = if id.is_some() { 0.01 } else { 0.0 };
        match self {
            Self::Direct { sinks, .. } => sinks[rank].publish_with_iteration_id(
                ForwardPassSnapshot {
                    wall_time_secs: wall,
                    num_decode_requests: count,
                    ..Default::default()
                },
                id,
            ),
            Self::Relay { sockets, .. } => {
                let load = json!({
                    "num_decode_requests": count, "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0, "sum_decode_kv_tokens": 0,
                });
                let payload = rmp_serde::to_vec_named(&json!({
                    "version": 1, "worker_id": "worker", "dp_rank": 4 + rank,
                    "wall_time": wall, "iteration_id": id,
                    "scheduled_requests": load, "queued_requests": load,
                }))?;
                send_multipart(&sockets[rank], vec![vec![], vec![], payload]).await
            }
        }
    }
}

async fn check_wire(endpoint: &Endpoint, producer: Producer, first_rank: usize) -> Result<()> {
    let mut subscriber = EventSubscriber::for_endpoint(endpoint, "forward-pass-metrics").await?;
    // Establish the subscription before asserting on every numbered frame.
    loop {
        producer.send(0, None).await?;
        if let Ok(Some(event)) =
            tokio::time::timeout(Duration::from_millis(55), subscriber.next()).await
        {
            event?;
            break;
        }
    }
    let mut received = [Vec::new(), Vec::new()];
    let mut id = 0;
    let mut tick = tokio::time::interval(Duration::from_millis(4));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    while received.iter().any(|ids| ids.len() < 3) {
        tokio::select! {
            _ = tick.tick() => {
                id += 1;
                producer.send(0, Some(id)).await?;
                // Rank 1 lags by one step and misses every even iteration.
                if id % 2 == 0 {
                    producer.send(1, Some(id - 1)).await?;
                }
            }
            event = subscriber.next() => {
                let event = event.context("FPM stream closed")??;
                let frame: Value = rmp_serde::from_slice(&event.payload)?;
                if let Some(id) = frame["iteration_id"].as_u64() {
                    let rank = frame["dp_rank"].as_u64().unwrap() as usize - first_rank;
                    received[rank].push(id);
                }
            }
        }
    }
    assert_eq!(received[0], received[1], "endpoint {}", endpoint.name());
    assert!(received[0].iter().all(|id| id % 2 == 1));
    Ok(())
}

async fn check_publishers(ipc_dir: &Path) -> Result<()> {
    let drt = DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
        .await?;
    let component = drt.namespace("test")?.component("worker")?;
    let direct = component.endpoint("direct");
    let (publisher, sinks) = FpmDirectPublisher::new(direct.clone(), "worker".into(), 2).await?;
    publisher.disable_idle_heartbeat();
    check_wire(
        &direct,
        Producer::Direct {
            _publisher: publisher,
            sinks,
        },
        0,
    )
    .await?;

    let endpoint = component.endpoint("relay");
    let mut urls = Vec::new();
    let mut sockets = Vec::new();
    for rank in 4..6 {
        let url = format!("ipc://{}/rank-{rank}", ipc_dir.display());
        sockets.push(bind_pub_socket(&url).await?);
        urls.push(url);
    }
    let relay =
        tokio::task::block_in_place(|| FpmEventRelay::for_ranks(endpoint.clone(), 4, urls))?;
    check_wire(
        &endpoint,
        Producer::Relay {
            _relay: relay,
            sockets,
        },
        4,
    )
    .await?;
    drt.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_publishers_emit_matching_iterations_with_skewed_ranks() -> Result<()> {
    for minimum in [None, Some("50")] {
        let dir = tempfile::tempdir()?;
        temp_env::async_with_vars(
            [
                (llm::DYN_FPM_PUBLISH_MODE, None),
                (llm::DYN_FPM_MIN_PUBLISH_INTERVAL_MS, minimum),
                (llm::DYN_FPM_MAX_PUBLISH_INTERVAL_MS, None),
                (llm::fpm_trace::DYN_FPM_TRACE, None),
                (event_plane::DYN_EVENT_PLANE_HOST, Some("127.0.0.1")),
                (zmq_broker::DYN_ZMQ_BROKER_ENABLED, None),
                (zmq_broker::DYN_ZMQ_BROKER_URL, None),
            ],
            tokio::time::timeout(Duration::from_secs(10), check_publishers(dir.path())),
        )
        .await
        .context("timed out waiting for aligned FPM frames")??;
    }
    Ok(())
}
