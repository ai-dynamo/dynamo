// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generic per-request engine work-step telemetry wire schema and relay.
//!
//! Published on a dedicated sibling topic (`request-work-steps`) so the
//! existing `forward-pass-metrics` N-2 wire contract remains unchanged.
//! Engines opt into emitting [`WorkStepBatchWire`] frames over a local ZMQ PUB
//! socket; [`WorkStepsEventRelay`] relays those raw msgpack frames onto the
//! Dynamo event plane for classifiers that declare `wants_work_steps() == true`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Result;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use dynamo_runtime::component::Endpoint;
use dynamo_runtime::transports::event_plane::EventPublisher;
use dynamo_runtime::transports::zmq::sockets::{connect_sub_socket, multipart_message};

/// Event-plane topic for opt-in per-request work-step batches.
pub const WORK_STEPS_TOPIC: &str = "request-work-steps";

/// Wire schema version for [`WorkStepBatchWire`].
pub const WORK_STEPS_VERSION: u32 = 1;

/// Execution phase of a single request within an engine scheduler iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkStepPhaseWire {
    Prefill,
    Decode,
}

/// One per-request work record emitted for a completed engine scheduler step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestWorkStepWire {
    pub request_id: String,
    pub phase: WorkStepPhaseWire,
    /// Tokens scheduled in this iteration (`p`).
    pub scheduled_tokens: usize,
    /// Prefix tokens already computed/cached before this iteration (`d`).
    pub computed_tokens: usize,
    /// Whether the iteration's work was accepted (false when preempted/rejected).
    pub accepted: bool,
}

/// One engine scheduler iteration's per-request work-step batch.
///
/// Mirrors `ForwardPassMetrics` worker/rank/sequence framing so consumers can
/// detect gaps via `counter_id` per `(worker_id, dp_rank)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkStepBatchWire {
    pub version: u32,
    pub worker_id: String,
    pub dp_rank: u32,
    pub counter_id: u64,
    pub iteration_id: Option<u64>,
    pub wall_time_ns: u64,
    pub steps: Vec<RequestWorkStepWire>,
}

impl WorkStepBatchWire {
    /// Encode as msgpack bytes matching Python `msgspec.msgpack.encode`.
    pub fn to_msgpack(&self) -> Result<Vec<u8>> {
        Ok(rmp_serde::to_vec_named(self)?)
    }

    /// Decode from msgpack bytes produced by Python `msgspec.msgpack.encode`
    /// or [`Self::to_msgpack`].
    pub fn from_msgpack(bytes: &[u8]) -> Result<Self> {
        Ok(rmp_serde::from_slice(bytes)?)
    }
}

/// Relays raw msgpack [`WorkStepBatchWire`] frames from a local engine ZMQ PUB
/// socket onto the Dynamo event plane (`request-work-steps` topic).
pub struct WorkStepsEventRelay {
    shutdown: CancellationToken,
    running: Arc<AtomicBool>,
}

impl WorkStepsEventRelay {
    pub fn new(endpoint: Endpoint, zmq_endpoint: String) -> Result<Self> {
        let shutdown = CancellationToken::new();
        let running = Arc::new(AtomicBool::new(true));
        let task_shutdown = shutdown.clone();
        let task_running = Arc::clone(&running);

        tokio::spawn(async move {
            if let Err(err) =
                run_relay_loop(endpoint, &zmq_endpoint, task_shutdown, task_running).await
            {
                tracing::error!(error = %err, zmq_endpoint, "WorkStepsEventRelay exited with error");
            }
        });

        Ok(Self { shutdown, running })
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn shutdown(&self) {
        self.shutdown.cancel();
    }
}

impl Drop for WorkStepsEventRelay {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

async fn run_relay_loop(
    endpoint: Endpoint,
    zmq_endpoint: &str,
    shutdown: CancellationToken,
    running: Arc<AtomicBool>,
) -> Result<()> {
    let publisher = EventPublisher::for_component(endpoint.component(), WORK_STEPS_TOPIC).await?;
    let mut socket = connect_sub_socket(zmq_endpoint, Some("")).await?;

    let result: Result<()> = loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => break Ok(()),
            msg = socket.next() => {
                let Some(msg) = msg else {
                    break Ok(());
                };
                match msg {
                    Ok(multipart) => {
                        let frames = multipart_message(multipart);
                        let Some(payload) = frames.last() else {
                            continue;
                        };
                        if let Err(err) = publisher.publish_bytes(payload.to_vec()).await {
                            tracing::warn!(error = %err, "Failed to publish work-step batch");
                            tokio::time::sleep(Duration::from_millis(50)).await;
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "ZMQ work-steps receive error");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
        }
    };

    running.store(false, Ordering::Relaxed);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msgpack_round_trip_preserves_work_step_batch() {
        let batch = WorkStepBatchWire {
            version: WORK_STEPS_VERSION,
            worker_id: "worker-1".to_string(),
            dp_rank: 0,
            counter_id: 7,
            iteration_id: Some(42),
            wall_time_ns: 12_500_000,
            steps: vec![
                RequestWorkStepWire {
                    request_id: "req-a".to_string(),
                    phase: WorkStepPhaseWire::Prefill,
                    scheduled_tokens: 512,
                    computed_tokens: 1024,
                    accepted: true,
                },
                RequestWorkStepWire {
                    request_id: "req-b".to_string(),
                    phase: WorkStepPhaseWire::Decode,
                    scheduled_tokens: 1,
                    computed_tokens: 2048,
                    accepted: false,
                },
            ],
        };

        let encoded = batch.to_msgpack().expect("encode work-step batch");
        let decoded = WorkStepBatchWire::from_msgpack(&encoded).expect("decode work-step batch");
        assert_eq!(decoded, batch);
    }
}
