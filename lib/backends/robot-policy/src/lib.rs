// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::Duration,
};

mod openpi;

use bytes::Bytes;
use dynamo_backend_common::{
    DynamoError, EngineConfig, EngineKind, ModelInput, WorkerConfig,
    direct::{DirectEngineFactory, DirectEngineOptions, DirectEngineSpec},
    error::{cannot_connect, engine_shutdown},
    experimental::actions::{
        ActionEngine, ActionFrame, ActionResponse, OPENPI_PREDICTION_CONTRACT, PolicyOperation,
    },
    transport::{GrpcEndpoint, lazy_channel},
};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn};
use futures::FutureExt;
use openpi::PolicyRequest;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{DescribeRequest, PolicyInfo, policy_scheduler_client::PolicySchedulerClient};

const COMPONENT: &str = "policy-scheduler";

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_millis(250);
/// Consecutive health rounds where the replica fails to serve before it is reported lost (~3 s).
const LOST_AFTER_FAILED_ROUNDS: u32 = 12;
/// How long a Predict call that carries no `remaining_ms` waits for its reply.
const UNBUDGETED_PREDICT_TIMEOUT: Duration = Duration::from_secs(30);
/// HTTP/2 keepalive: ping a scheduler that has sent nothing for the interval, and drop the
/// connection when the ping is not answered within the timeout.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(5);
// Sized for 1-16 MiB camera observation frames without stalling on default 64 KiB HTTP/2 windows.
const HTTP2_STREAM_WINDOW: u32 = 16 * 1024 * 1024;
const HTTP2_CONN_WINDOW: u32 = 64 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
// Room for the bounded IDs and protobuf headers around one OpenPI frame.
const MAX_RPC_BYTES: usize = MAX_FRAME_BYTES + 2 * 1024;
type Client = PolicySchedulerClient<Channel>;

const UNKNOWN: u8 = 0;
const SERVING: u8 = 1;
const NOT_SERVING: u8 = 2;

/// Why a replica cannot serve.
#[derive(Debug)]
enum ProbeFailure {
    NoAnswer,
    Status(tonic::Status),
    EmptyModel,
    OtherModel { expected: String, actual: String },
    NoBatch,
    OtherMetadata,
}

impl std::fmt::Display for ProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAnswer => write!(f, "no answer in {PROBE_TIMEOUT:?}"),
            Self::Status(status) => write!(f, "{:?}: {}", status.code(), status.message()),
            Self::EmptyModel => f.write_str("reports empty model name"),
            Self::OtherModel { expected, actual } => {
                write!(f, "serves model {actual:?} instead of {expected:?}")
            }
            Self::OtherMetadata => f.write_str("handshake metadata changed"),
            Self::NoBatch => f.write_str("reports max_batch 0"),
        }
    }
}

/// One gRPC policy scheduler replica, hosted directly by Dynamo as a single [`ActionEngine`].
struct PolicyReplica {
    url: String,
    client: Client,
    state: AtomicU8,
    /// Model and handshake bytes published in this worker's discovery contract.
    contract: OnceLock<(String, Bytes)>,
    estimated_finish_ms: Arc<AtomicU64>,
    closed: CancellationToken,
}

impl PolicyReplica {
    fn new(url: String, client: Client) -> Self {
        Self {
            url,
            client,
            state: AtomicU8::new(UNKNOWN),
            contract: OnceLock::new(),
            estimated_finish_ms: Arc::new(AtomicU64::new(0)),
            closed: CancellationToken::new(),
        }
    }

    fn connect(endpoint: &GrpcEndpoint) -> Result<Self, DynamoError> {
        // The host probes a scheduler that is down every 1 to 30 s, so dial through
        // the shared transport, which rejects a loopback socket connected to itself.
        let channel = lazy_channel(endpoint, |endpoint| {
            endpoint
                .tcp_nodelay(true)
                .initial_stream_window_size(Some(HTTP2_STREAM_WINDOW))
                .initial_connection_window_size(Some(HTTP2_CONN_WINDOW))
                .connect_timeout(PROBE_TIMEOUT)
                // A host that vanishes sends no FIN or RST. Fail its calls in flight and
                // reconnect, instead of waiting for TCP to give up on the connection.
                .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
                .keep_alive_timeout(KEEPALIVE_TIMEOUT)
                .keep_alive_while_idle(true)
        })?;
        let client = Client::new(channel)
            .max_encoding_message_size(MAX_RPC_BYTES)
            .max_decoding_message_size(MAX_RPC_BYTES);
        Ok(Self::new(endpoint.as_str().to_string(), client))
    }

    fn observed(&self, failure: Option<&ProbeFailure>) {
        let state = if failure.is_none() {
            SERVING
        } else {
            NOT_SERVING
        };
        if self.state.swap(state, Ordering::Relaxed) == state {
            return;
        }
        match failure {
            None => tracing::info!(url = %self.url, "policy scheduler replica is serving"),
            Some(reason) => {
                tracing::warn!(url = %self.url, %reason, "policy scheduler replica is not serving")
            }
        }
    }

    async fn describe(&self) -> Result<PolicyInfo, ProbeFailure> {
        let mut client = self.client.clone();
        let describe = client.describe(DescribeRequest {});
        let info = match tokio::time::timeout(PROBE_TIMEOUT, describe).await {
            Err(_) => return Err(ProbeFailure::NoAnswer),
            Ok(Err(status)) => return Err(ProbeFailure::Status(status)),
            Ok(Ok(info)) => info.into_inner(),
        };
        if let Some((model, metadata)) = self.contract.get() {
            if &info.model != model {
                return Err(ProbeFailure::OtherModel {
                    expected: model.clone(),
                    actual: info.model,
                });
            }
            if info.metadata != metadata {
                return Err(ProbeFailure::OtherMetadata);
            }
        }
        if info.model.is_empty() {
            return Err(ProbeFailure::EmptyModel);
        }
        if info.max_batch == 0 {
            return Err(ProbeFailure::NoBatch);
        }
        Ok(info)
    }

    fn unserved(&self, failure: &ProbeFailure) -> DynamoError {
        cannot_connect(format!("{}: {failure}", self.url))
    }

    async fn check(&self) -> Result<(), ProbeFailure> {
        match self.describe().await {
            Ok(info) => {
                self.estimated_finish_ms
                    .store(info.estimated_finish_ms, Ordering::Relaxed);
                self.observed(None);
                Ok(())
            }
            Err(failure) => {
                self.observed(Some(&failure));
                Err(failure)
            }
        }
    }
}

/// Runs one health round per `HEALTH_CHECK_INTERVAL` and returns the error of the round
/// that changes the published contract or completes `LOST_AFTER_FAILED_ROUNDS` failures in a row.
///
/// Transient transport failures can recover on the next round. A changed model or metadata
/// invalidates the replica's advertised prediction contract immediately.
async fn lost_after<F>(mut round: impl FnMut() -> F) -> ProbeFailure
where
    F: Future<Output = Result<(), ProbeFailure>>,
{
    let mut failed = 0;
    loop {
        tokio::time::sleep(HEALTH_CHECK_INTERVAL).await;
        match round().await {
            Ok(()) => failed = 0,
            Err(e @ (ProbeFailure::OtherModel { .. } | ProbeFailure::OtherMetadata)) => return e,
            Err(e) => {
                failed += 1;
                if failed == LOST_AFTER_FAILED_ROUNDS {
                    return e;
                }
            }
        }
    }
}

/// Build one [`ActionEngine`] per listed gRPC policy-scheduler endpoint.
///
/// Each replica registers its own Actions card under its reported model name and joins the
/// same `WorkerSet`, so the frontend's router (`round-robin`, `random`, or `least-loaded`)
/// routes predictions and discovery handles per-replica withdrawal and recovery.
pub fn direct_engine_factory(options: DirectEngineOptions) -> DirectEngineFactory {
    Arc::new(move |spec: &DirectEngineSpec| {
        let options = options.clone();
        let url = spec.url.clone();
        async move {
            let endpoint = GrpcEndpoint::parse(&url, "--engine-url")?;
            let replica = PolicyReplica::connect(&endpoint)?;
            let mut config = WorkerConfig {
                component: COMPONENT.into(),
                model_input: ModelInput::Text,
                ..WorkerConfig::default()
            };
            options.apply(&mut config);
            Ok((EngineKind::Action(Arc::new(replica)), config))
        }
        .boxed()
    })
}

#[async_trait::async_trait]
impl ActionEngine for PolicyReplica {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        let info = self.describe().await.map_err(|failure| {
            self.observed(Some(&failure));
            self.unserved(&failure)
        })?;
        self.observed(None);
        self.estimated_finish_ms
            .store(info.estimated_finish_ms, Ordering::Relaxed);
        let (model, metadata) = self.contract.get_or_init(|| (info.model, info.metadata));
        let contract = vec![model.clone(), blake3::hash(metadata).to_hex().to_string()];
        Ok(EngineConfig {
            model: model.clone(),
            runtime_data: [(OPENPI_PREDICTION_CONTRACT.to_owned(), contract.into())].into(),
            ..Default::default()
        })
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        if self.closed.is_cancelled() {
            return Err(engine_shutdown("policy replica stopped"));
        }
        let (_, metadata) = self
            .contract
            .get()
            .ok_or_else(|| cannot_connect("policy replica has not started"))?;
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => ActionFrame::binary(metadata.clone()),
            PolicyOperation::Predict(observation) => tokio::select! {
                biased;
                _ = self.closed.cancelled() => return Err(engine_shutdown("policy replica stopped")),
                frame = PolicyRequest::from(observation).predict(self.client.clone(), UNBUDGETED_PREDICT_TIMEOUT) => frame,
            },
        };
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([ActionResponse::from_data(frame)])),
            context.context(),
        ))
    }

    async fn engine_lost(&self) -> DynamoError {
        let failure = lost_after(|| self.check()).await;
        self.closed.cancel();
        self.unserved(&failure)
    }

    fn advisory_load_handle(&self) -> Option<Arc<AtomicU64>> {
        Some(self.estimated_finish_ms.clone())
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.closed.cancel();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
