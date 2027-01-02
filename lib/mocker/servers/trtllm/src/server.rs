// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_v14 as tonic;

use std::collections::VecDeque;
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use clap::ValueEnum;
use dashmap::DashMap;
use dynamo_mocker::common::protocols::{EngineType, MockerConfig, WorkerType};
use dynamo_mocker::live::{LiveEngine, LiveEngineConfig, LiveRequest, RequestOutputBuffering};
use dynamo_mocker::scheduler::MockerMetrics;
use dynamo_trtllm::proto as pb;
use futures::Stream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use request::PreparedRequest;

#[path = "server_handoff.rs"]
mod handoff;
#[path = "server_request.rs"]
mod request;

const DP_RANK: u32 = 0;
const DEFAULT_MAX_CONCURRENT_REQUESTS: usize = 256;
/// Recorded requests are a test affordance, not a log; keep the window small.
const MAX_RECORDED_REQUESTS: usize = 256;
/// `ServerInfo.schema_revision` is documented as "zero is invalid".
const SCHEMA_REVISION: u32 = 1;
type BoxedStatusResult<T> = Result<T, Box<Status>>;

/// Wire-level role exposed by one mock server process.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum ServerMode {
    Aggregated,
    Prefill,
    Decode,
}

impl fmt::Display for ServerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Aggregated => "aggregated",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        })
    }
}

/// TensorRT-LLM release this mocker matches, checked by `tests/sidecar.rs::parity_with_live_engine`.
pub const ENGINE_VERSION: &str = "1.4.0rc5";

#[derive(Clone, Debug)]
pub struct MockerServerConfig {
    pub model: String,
    pub mode: ServerMode,
    pub seed: u64,
    /// Surfaced as `ModelInfo.max_context_length`. The TensorRT-LLM sidecar
    /// refuses to start without a positive value, and derives a default
    /// `max_tokens` from it when a request omits one.
    pub context_length: u32,
    /// TensorRT-LLM's `context_parallel_size`. Surfaced as
    /// `ParallelismInfo.decode_context_parallel_size`, and divides the prompt
    /// length before it is checked against `max_num_tokens`.
    pub context_parallel_size: u32,
    pub max_concurrent_requests: usize,
    pub kv_host: String,
    pub kv_port: u16,
    pub is_request_recording_enabled: bool,
}

impl Default for MockerServerConfig {
    fn default() -> Self {
        Self {
            model: "mocker-model".to_string(),
            mode: ServerMode::Aggregated,
            seed: 42,
            context_length: 32_768,
            context_parallel_size: 1,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT_REQUESTS,
            kv_host: "127.0.0.1".to_string(),
            kv_port: 5600,
            is_request_recording_enabled: false,
        }
    }
}

struct InFlight {
    uuid: Uuid,
    has_kv_session: bool,
    /// Set by whichever of `Abort` and the response stream reaches the
    /// request's end first. Both then agree on the outcome without a lock:
    /// the winner picks the terminal event, the loser reports that it lost.
    /// The claim has to be the single decision point because
    /// `LiveEngine::cancel` tears the response channel down *before* it
    /// returns, so anything derived from its result is already stale.
    claimed: Arc<AtomicBool>,
}

/// Removes the in-flight entry however the response stream ends -- terminal
/// event, error, or the client dropping it. Leaking an entry would make Abort
/// report a dead request as live and wedge its id against reuse.
struct InFlightGuard {
    inflight: Arc<DashMap<String, InFlight>>,
    request_id: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.inflight.remove(&self.request_id);
    }
}

/// Mocker-backed TensorRT-LLM OpenEngine services.
#[derive(Clone)]
pub struct TrtllmMockerService {
    config: Arc<MockerServerConfig>,
    model_info: Arc<pb::ModelInfo>,
    server_info: Arc<pb::ServerInfo>,
    engine: LiveEngine,
    /// The engine's `max_num_tokens` when it limits a prompt at admission,
    /// which TensorRT-LLM does only with chunked prefill disabled.
    max_num_tokens: Option<usize>,
    request_permits: Arc<Semaphore>,
    inflight: Arc<DashMap<String, InFlight>>,
    received: Option<Arc<Mutex<VecDeque<pb::GenerateRequest>>>>,
    /// Test hook: holds a request between registering it and handing it to the
    /// scheduler. That window is the one place an `Abort` cannot be carried out
    /// by `LiveEngine::cancel`, and it is too narrow to hit by racing.
    #[cfg(test)]
    submit_gate: Option<Arc<tokio::sync::Notify>>,
}

impl TrtllmMockerService {
    pub fn new(config: MockerServerConfig, engine_args: MockerConfig) -> anyhow::Result<Self> {
        // Normalizing first is what applies the TensorRT-LLM rules: block-size
        // floor and default, the max_model_len rejection, and the capacity
        // scheduler policy check.
        let engine_args = engine_args.normalized()?;
        anyhow::ensure!(
            engine_args.backend == EngineType::Trtllm,
            "Mocker engine_type must be trtllm"
        );
        anyhow::ensure!(engine_args.dp_size == 1, "Mocker dp_size must be 1");
        anyhow::ensure!(
            engine_args.worker_type == WorkerType::Aggregated,
            "Mocker worker_type must be aggregated; use the server mode for the emulated wire role"
        );
        anyhow::ensure!(!config.model.trim().is_empty(), "model must be non-empty");
        anyhow::ensure!(
            config.context_length > 0,
            "context_length must be greater than 0"
        );
        anyhow::ensure!(
            config.context_parallel_size > 0,
            "context_parallel_size must be greater than 0"
        );
        anyhow::ensure!(
            config.max_concurrent_requests > 0,
            "max_concurrent_requests must be greater than 0"
        );
        anyhow::ensure!(
            config.mode == ServerMode::Aggregated || config.kv_port != 0,
            "kv_port must be non-zero in prefill and decode modes"
        );

        let max_concurrent_requests = config.max_concurrent_requests;
        let model_info = pb::ModelInfo {
            model_id: config.model.clone(),
            served_model_name: config.model.clone(),
            served_model_aliases: Vec::new(),
            max_context_length: Some(config.context_length),
            // Preserve the sidecar's default budget when max_tokens is omitted.
            // Explicit requests may use the larger request::MAX_NEW_TOKENS cap.
            max_output_tokens: Some(32_768),
            tokenizer_modes: Vec::new(),
            supports_text_input: Some(false),
            supports_token_ids_input: Some(true),
            generation: Some(pb::GenerationCapabilities {
                prompt_logprobs: Some(pb::LogprobCapabilities {
                    supported: Some(true),
                    candidate_selection_modes: candidate_modes(),
                    max_top_n: Some(request::MAX_CANDIDATES as u32),
                }),
                output_logprobs: Some(pb::LogprobCapabilities {
                    supported: Some(true),
                    candidate_selection_modes: candidate_modes(),
                    max_top_n: Some(request::MAX_CANDIDATES as u32),
                }),
                guided_decoding: None,
                max_num_sequences: Some(1),
                supports_priority: Some(false),
                supports_stop_in_output: Some(true),
                supports_cache_salt: Some(false),
                supports_prefix_cache_bypass: Some(false),
            }),
            supports_lora: Some(false),
            supports_multimodal: Some(false),
            reasoning_parser: String::new(),
            tool_call_parser: String::new(),
            extra: None,
        };
        let server_info = pb::ServerInfo {
            engine_name: "tensorrt_llm".to_string(),
            engine_version: ENGINE_VERSION.to_string(),
            engine_role: match config.mode {
                ServerMode::Aggregated => pb::EngineRole::Aggregated,
                ServerMode::Prefill => pb::EngineRole::Prefill,
                ServerMode::Decode => pb::EngineRole::Decode,
            } as i32,
            instance_id: format!("dynamo-trtllm-mocker-{}", config.mode),
            supported_models: vec![config.model.clone()],
            parallelism: Some(pb::ParallelismInfo {
                tensor_parallel_size: Some(1),
                pipeline_parallel_size: Some(1),
                data_parallel_size: Some(engine_args.dp_size),
                data_parallel_rank: Some(DP_RANK),
                data_parallel_start_rank: Some(DP_RANK),
                decode_context_parallel_size: Some(config.context_parallel_size),
            }),
            kv_connector: Some(pb::KvConnectorInfo {
                enabled: Some(config.mode != ServerMode::Aggregated),
                transfer_backend: handoff::TRANSFER_BACKEND.to_string(),
                local_endpoints: vec![pb::KvEndpoint {
                    host: config.kv_host.clone(),
                    port: u32::from(config.kv_port),
                    protocol: handoff::KV_PROTOCOL.to_string(),
                }],
                supported_protocols: vec![handoff::KV_PROTOCOL.to_string()],
                supports_remote_prefill: Some(true),
                supports_decode_pull: Some(false),
                supports_abort_cleanup: Some(false),
                schema_version: Some(SCHEMA_REVISION),
            }),
            schema_revision: SCHEMA_REVISION,
            minimum_client_revision: SCHEMA_REVISION,
            schema_release: String::new(),
            capacity: Some(pb::DeploymentCapacity {
                kv_block_size: Some(
                    u32::try_from(engine_args.block_size)
                        .map_err(|_| anyhow::anyhow!("block_size exceeds the Control API range"))?,
                ),
                total_kv_blocks: Some(u64::try_from(engine_args.num_gpu_blocks).map_err(|_| {
                    anyhow::anyhow!("num_gpu_blocks exceeds the Control API range")
                })?),
                max_running_requests: (engine_args.max_num_seqs != usize::MAX)
                    .then_some(engine_args.max_num_seqs)
                    .map(u64::try_from)
                    .transpose()
                    .map_err(|_| anyhow::anyhow!("max_num_seqs exceeds the Control API range"))?,
                max_batched_tokens: (engine_args.max_num_batched_tokens != usize::MAX)
                    .then_some(engine_args.max_num_batched_tokens)
                    .map(u64::try_from)
                    .transpose()
                    .map_err(|_| {
                        anyhow::anyhow!("max_num_batched_tokens exceeds the Control API range")
                    })?,
                max_loras: None,
            }),
            extra: None,
        };

        let max_num_tokens = (!engine_args.enable_chunked_prefill
            && engine_args.max_num_batched_tokens != usize::MAX)
            .then_some(engine_args.max_num_batched_tokens);
        // `max_num_tokens` is a per-rank budget, and each context-parallel rank
        // takes its share of a prompt, so one step can schedule `cp` times it.
        let mut engine_args = engine_args;
        engine_args.max_num_batched_tokens = engine_args
            .max_num_batched_tokens
            .saturating_mul(config.context_parallel_size as usize);
        let received = config
            .is_request_recording_enabled
            .then(|| Arc::new(Mutex::new(VecDeque::new())));
        Ok(Self {
            config: Arc::new(config),
            model_info: Arc::new(model_info),
            server_info: Arc::new(server_info),
            // `FullResponse`, not the default `CancelOnOverflow { capacity: 8 }`.
            // A mocker exists to be driven hard by tests, and shedding a
            // request because its consumer was briefly slow surfaces to the
            // client as an internal error -- a failure mode of the harness, not
            // of the thing under test. Buffering the declared response removes
            // the race outright instead of widening the window.
            engine: LiveEngine::start_with_config_and_request_output_buffering(
                engine_args,
                DP_RANK,
                LiveEngineConfig::default(),
                RequestOutputBuffering::FullResponse,
            )?,
            max_num_tokens,
            request_permits: Arc::new(Semaphore::new(max_concurrent_requests)),
            inflight: Arc::new(DashMap::new()),
            received,
            #[cfg(test)]
            submit_gate: None,
        })
    }

    /// Holds every request in the window between registration and submission
    /// until the returned gate is notified, so a test can land an `Abort`
    /// there.
    #[cfg(test)]
    fn gate_submissions(&mut self) -> Arc<tokio::sync::Notify> {
        let gate = Arc::new(tokio::sync::Notify::new());
        self.submit_gate = Some(Arc::clone(&gate));
        gate
    }

    pub fn config(&self) -> &MockerServerConfig {
        &self.config
    }

    pub fn active_request_count(&self) -> usize {
        self.engine.active_request_count()
    }

    /// Requests the server has accepted, including any not yet handed to the
    /// scheduler. `active_request_count` reports the scheduler's view, which
    /// lags this one.
    #[cfg(test)]
    fn registered_request_count(&self) -> usize {
        self.inflight.len()
    }

    pub fn metrics_receiver(&self) -> tokio::sync::watch::Receiver<MockerMetrics> {
        self.engine.metrics_receiver()
    }

    /// Requests the server accepted, oldest first, up to `MAX_RECORDED_REQUESTS`.
    pub fn received_requests(&self) -> Vec<pb::GenerateRequest> {
        let Some(received) = &self.received else {
            return Vec::new();
        };
        received
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    /// Stop the simulated engine and report any scheduler failure it collected.
    pub async fn shutdown(&self) -> anyhow::Result<()> {
        self.engine.shutdown().await
    }

    async fn start_generation(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<
        (
            PreparedRequest,
            anyhow::Result<LiveRequest>,
            OwnedSemaphorePermit,
            InFlightGuard,
            Arc<AtomicBool>,
        ),
        Status,
    > {
        // Rejecting an overload before parsing keeps the cheap path cheap.
        let permit = self
            .request_permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("Mocker concurrent request limit reached"))?;
        let request = request.into_inner();
        let recorded = self.received.as_ref().map(|_| request.clone());
        let mut prepared = PreparedRequest::new(request, &self.config, self.max_num_tokens)
            .map_err(|status| *status)?;
        // Claim the id before submitting: LiveEngine would otherwise reject the
        // duplicate with an anyhow that surfaces as an opaque INTERNAL.
        let claimed = Arc::new(AtomicBool::new(false));
        let entry = InFlight {
            uuid: prepared.uuid,
            has_kv_session: prepared.has_kv_session,
            claimed: Arc::clone(&claimed),
        };
        match self.inflight.entry(prepared.request_id.clone()) {
            dashmap::mapref::entry::Entry::Occupied(_) => {
                return Err(Status::already_exists(format!(
                    "request_id '{}' is already in flight",
                    prepared.request_id
                )));
            }
            dashmap::mapref::entry::Entry::Vacant(vacant) => {
                vacant.insert(entry);
            }
        }
        let guard = InFlightGuard {
            inflight: Arc::clone(&self.inflight),
            request_id: prepared.request_id.clone(),
        };

        #[cfg(test)]
        if let Some(gate) = &self.submit_gate {
            gate.notified().await;
        }

        let direct = prepared.direct_request();
        let live = async {
            if prepared.has_kv_session {
                let (registration, live) = self.engine.prepare_request(direct)?;
                // Register before checking for an Abort that beat scheduler submission.
                if claimed.load(Ordering::Acquire) {
                    drop(registration);
                } else {
                    self.engine.submit_decode_prepared(registration).await?;
                }
                Ok(live)
            } else {
                self.engine.submit(direct).await
            }
        }
        .await;
        if live.is_ok()
            && let (Some(received), Some(request)) = (&self.received, recorded)
        {
            let mut received = received.lock().unwrap_or_else(|poison| poison.into_inner());
            if received.len() == MAX_RECORDED_REQUESTS {
                received.pop_front();
            }
            received.push_back(request);
        }
        Ok((prepared, live, permit, guard, claimed))
    }

    async fn abort_uuid(&self, request_id: &str) -> Result<pb::AbortStatus, Status> {
        // The DashMap guard is a temporary of this `let`, so it is released
        // before the `.await` below. Do not restructure this into an `if let`
        // that spans the await: a live shard guard would block every task that
        // touches the same shard, including InFlightGuard::drop.
        let Some((uuid, claimed)) = self
            .inflight
            .get(request_id)
            .map(|entry| (entry.uuid, Arc::clone(&entry.claimed)))
        else {
            return Ok(pb::AbortStatus::AlreadyFinished);
        };
        // Claim the request *before* cancelling. `LiveEngine::cancel` closes the
        // response channel synchronously, so by the time it returns the stream
        // may already have reached its tail; a transition recorded afterwards
        // would arrive too late to shape the terminal event.
        if claimed.swap(true, Ordering::AcqRel) {
            return Ok(pb::AbortStatus::AlreadyFinished);
        }
        // Only cleanup from here on. `cancel` reporting that it found nothing
        // to stop does not mean the request finished normally -- the route is
        // not registered until `submit` returns, so an abort that lands in
        // that window would read as "already finished" and let the request
        // stream out in full. The claim above is the decision.
        self.engine
            .cancel(uuid)
            .await
            .map_err(|error| Status::internal(format!("Mocker abort failed: {error}")))?;
        Ok(pb::AbortStatus::Aborted)
    }
}

fn candidate_modes() -> Vec<i32> {
    vec![
        pb::CandidateTokenSelectionMode::TopN as i32,
        pb::CandidateTokenSelectionMode::TokenIds as i32,
        pb::CandidateTokenSelectionMode::All as i32,
    ]
}

/// Why the response loop stopped. Keeping the reason separate from the terminal
/// event is what lets the terminal be emitted in exactly one place.
enum Exit {
    /// The scheduler refused the request for capacity.
    Rejected,
    /// The engine produced an output signal with no token in it.
    MissingToken,
    /// The engine finished the request normally.
    Completed,
    /// A generated token matched one of the request's stop conditions.
    Stopped(u32),
    /// The engine's channel closed without a completion.
    Closed,
    /// An `Abort` claimed the request while it was streaming.
    Aborted,
}

/// The one place a `GenerateResponse` is built, so no call site can emit an
/// empty `event` oneof or attach usage to a non-terminal event.
pub(super) fn response_with_usage(
    request_id: &str,
    event: pb::generate_response::Event,
    usage: Option<pb::Usage>,
) -> pb::GenerateResponse {
    pb::GenerateResponse {
        request_id: request_id.to_string(),
        event: Some(event),
        usage,
    }
}

fn response(request_id: &str, event: pb::generate_response::Event) -> pb::GenerateResponse {
    response_with_usage(request_id, event, None)
}

/// A context request's terminal event. The real server reports the context
/// phase's usage here -- the decode leg cannot reconstruct its cache-hit count
/// -- so the mocker must too.
fn prefill_ready(
    request_id: &str,
    ready: pb::PrefillReady,
    usage: pb::Usage,
) -> pb::GenerateResponse {
    response_with_usage(
        request_id,
        pb::generate_response::Event::PrefillReady(ready),
        Some(usage),
    )
}

fn engine_error(
    request_id: &str,
    code: pb::ErrorCode,
    message: &str,
    retryable: bool,
) -> pb::GenerateResponse {
    response(
        request_id,
        pb::generate_response::Event::Error(pb::EngineError {
            code: code as i32,
            message: message.to_string(),
            retryable,
        }),
    )
}

#[tonic::async_trait]
impl pb::inference_server::Inference for TrtllmMockerService {
    type GenerateStream =
        Pin<Box<dyn Stream<Item = Result<pb::GenerateResponse, Status>> + Send + 'static>>;

    async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let (prepared, live, permit, guard, claimed) = self.start_generation(request).await?;
        let config = Arc::clone(&self.config);

        let stream = async_stream::try_stream! {
            let _permit = permit;
            let _guard = guard;
            let request_id = prepared.request_id.as_str();
            let mut live = match live {
                Ok(live) => live,
                Err(error) => {
                    if claimed.swap(true, Ordering::AcqRel) {
                        yield prepared.finished(pb::FinishReason::Cancelled, 0, None);
                    } else {
                        yield engine_error(
                            request_id,
                            pb::ErrorCode::Internal,
                            &format!("Mocker request submission failed: {error}"),
                            false,
                        );
                    }
                    return;
                }
            };

            if let Some(prompt) = prepared.prompt_output() {
                yield response(request_id, pb::generate_response::Event::Prompt(prompt));
            }

            let mut generated = 0usize;
            let mut cached_tokens = None;
            let exit = loop {
                // An abort claims the request before it cancels the engine, and
                // `LiveEngine::cancel` cannot stop a request whose route is not
                // registered yet (the window between inserting the in-flight
                // entry and `submit` returning). Honouring the claim here is
                // what actually stops generation in that window; without it an
                // aborted request streams its whole budget and only the
                // terminal reason differs.
                if claimed.load(Ordering::Acquire) {
                    break Exit::Aborted;
                }
                let Some(signal) = live.recv().await else {
                    break Exit::Closed;
                };
                if signal.rejected {
                    break Exit::Rejected;
                }
                cached_tokens = cached_tokens.or(signal.cached_tokens);
                let Some(token_id) = signal.token_id else {
                    break Exit::MissingToken;
                };
                let stopped = prepared.is_stop_token(token_id, generated);
                if !stopped || prepared.streams_stop_token() {
                    // Position before the increment: the first output token is 0,
                    // which is the one a decode request replays from the handoff.
                    let position = generated;
                    generated += 1;
                    yield response(
                        request_id,
                        pb::generate_response::Event::Token(prepared.token_output(token_id, position)),
                    );
                }
                if stopped {
                    break Exit::Stopped(token_id);
                }
                if signal.completed {
                    break Exit::Completed;
                }
            };

            // Exactly one terminal event, chosen here and nowhere else. Whoever
            // claims first decides: an abort that beat the stream reports
            // CANCELLED, including on a context request -- an aborted one must
            // not hand a session to the decode leg.
            if claimed.swap(true, Ordering::AcqRel) {
                yield prepared.finished(pb::FinishReason::Cancelled, generated, cached_tokens);
            } else {
                match exit {
                    // An accepted request fails in-band and the RPC still closes
                    // OK; a non-OK status is reserved for validation and
                    // transport failures.
                    // `Internal`, not `Overloaded`, because that is what the
                    // servicer does: a failure after acceptance lands in its
                    // broad `except Exception` and is reported through
                    // `_engine_error_response`, whose defaults are
                    // ERROR_CODE_INTERNAL and retryable=false
                    // (`grpc/openengine/servicer.py`, `formatting.py`).
                    // `ERROR_CODE_OVERLOADED` has exactly one emitter upstream
                    // -- the consumer-stall watchdog -- so spending it on
                    // capacity here would teach the sidecar a mapping no real
                    // server produces.
                    Exit::Rejected => yield engine_error(
                        request_id,
                        pb::ErrorCode::Internal,
                        "request exceeds the simulated KV-cache capacity",
                        false,
                    ),
                    Exit::MissingToken => yield engine_error(
                        request_id,
                        pb::ErrorCode::Internal,
                        "Mocker output signal is missing a token ID",
                        false,
                    ),
                    // The sidecar fails a stream that ends without a terminal.
                    Exit::Closed => yield engine_error(
                        request_id,
                        pb::ErrorCode::Internal,
                        "Mocker output channel closed before a terminal response",
                        false,
                    ),
                    Exit::Completed if config.mode == ServerMode::Prefill => {
                        // PrefillReady is the terminal event for a context
                        // request; a `finished` after it reads as "request
                        // complete" and the decode leg never runs.
                        yield prefill_ready(
                            request_id,
                            prepared.prefill_ready(&config),
                            prepared.usage(generated, cached_tokens),
                        );
                    }
                    Exit::Completed => {
                        yield prepared.finished(pb::FinishReason::Length, generated, cached_tokens);
                    }
                    Exit::Stopped(token_id) => {
                        yield prepared.stopped(token_id, generated, cached_tokens);
                    }
                    // The claim above is the only way to reach this arm, and it
                    // took the CANCELLED branch.
                    Exit::Aborted => unreachable!("an aborted exit has already claimed"),
                }
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
}

#[tonic::async_trait]
impl pb::control_server::Control for TrtllmMockerService {
    async fn get_server_info(
        &self,
        _request: Request<pb::GetServerInfoRequest>,
    ) -> Result<Response<pb::ServerInfo>, Status> {
        Ok(Response::new((*self.server_info).clone()))
    }

    async fn get_model_info(
        &self,
        request: Request<pb::GetModelInfoRequest>,
    ) -> Result<Response<pb::ModelInfo>, Status> {
        // Any name, like the real server: it loads one model and reports it
        // whatever the request asks for, so a mismatch is not detectable over
        // this contract and must not be invented here.
        let _ = request;
        Ok(Response::new((*self.model_info).clone()))
    }

    async fn get_load(
        &self,
        _request: Request<pb::GetLoadRequest>,
    ) -> Result<Response<pb::LoadInfo>, Status> {
        let metrics = self.engine.metrics_receiver().borrow().clone();
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| Status::internal(error.to_string()))?
            .as_nanos() as u64;
        let dp_size = self
            .server_info
            .parallelism
            .as_ref()
            .and_then(|parallelism| parallelism.data_parallel_size)
            .unwrap_or(1);
        Ok(Response::new(pb::LoadInfo {
            instance_id: self.server_info.instance_id.clone(),
            timestamp_unix_nanos: Some(timestamp),
            running_requests: Some(metrics.running_requests as u32),
            queued_requests: Some(metrics.waiting_requests as u32),
            active_kv_sessions: (self.config.mode != ServerMode::Aggregated).then(|| {
                self.inflight
                    .iter()
                    .filter(|entry| entry.has_kv_session)
                    .count() as u32
            }),
            used_kv_blocks: Some(metrics.active_decode_blocks),
            total_kv_blocks: Some(metrics.total_blocks),
            running_tokens: None,
            waiting_tokens: None,
            prefill_batch_size: None,
            decode_batch_size: None,
            ranks: (0..dp_size)
                .map(|rank| pb::RankLoadInfo {
                    data_parallel_rank: Some(rank),
                    used_kv_blocks: Some(metrics.active_decode_blocks),
                    total_kv_blocks: Some(metrics.total_blocks),
                    ..Default::default()
                })
                .collect(),
            attributes: None,
        }))
    }

    async fn health(
        &self,
        request: Request<pb::HealthRequest>,
    ) -> Result<Response<pb::HealthResponse>, Status> {
        if request.into_inner().include_inference_probe {
            return unsupported("Health with an inference probe");
        }
        let check = |name: &str| pb::HealthCheck {
            name: name.to_string(),
            state: pb::HealthState::Ready as i32,
            message: String::new(),
        };
        Ok(Response::new(pb::HealthResponse {
            state: pb::HealthState::Ready as i32,
            checks: vec![check("grpc"), check("scheduler"), check("model")],
        }))
    }

    async fn abort(
        &self,
        request: Request<pb::AbortRequest>,
    ) -> Result<Response<pb::AbortResponse>, Status> {
        // ABORT_STATUS_UNSPECIFIED is a protocol error to the sidecar, so every
        // path below returns ABORTED or ALREADY_FINISHED.
        let status = match request.into_inner().target {
            Some(pb::abort_request::Target::RequestId(request_id)) => {
                self.abort_uuid(&request_id).await?
            }
            Some(pb::abort_request::Target::KvSession(_)) => {
                return unsupported("Abort by KV session");
            }
            Some(pb::abort_request::Target::AllRequests(_)) => {
                // Collect first: holding shard guards across the awaits below
                // would block every task touching the same shard.
                let request_ids: Vec<String> = self
                    .inflight
                    .iter()
                    .map(|entry| entry.key().clone())
                    .collect();
                let mut aborted = pb::AbortStatus::AlreadyFinished;
                let mut failures = Vec::new();
                for request_id in request_ids {
                    // Keep going on failure: stopping here would leave the
                    // sweep half-applied with no way to tell how far it got.
                    match self.abort_uuid(&request_id).await {
                        Ok(pb::AbortStatus::Aborted) => aborted = pb::AbortStatus::Aborted,
                        Ok(_) => {}
                        Err(error) => failures.push(format!("{request_id}: {error}")),
                    }
                }
                if !failures.is_empty() {
                    return Err(Status::internal(format!(
                        "Mocker aborted what it could; {} request(s) failed: {}",
                        failures.len(),
                        failures.join(", ")
                    )));
                }
                aborted
            }
            None => return Err(Status::invalid_argument("Abort requires a target")),
        };
        Ok(Response::new(pb::AbortResponse {
            status: status as i32,
            message: String::new(),
        }))
    }

    async fn load_lora(
        &self,
        _request: Request<pb::LoadLoraRequest>,
    ) -> Result<Response<pb::LoadLoraResponse>, Status> {
        unsupported("LoadLora")
    }

    async fn unload_lora(
        &self,
        _request: Request<pb::UnloadLoraRequest>,
    ) -> Result<Response<pb::UnloadLoraResponse>, Status> {
        unsupported("UnloadLora")
    }

    async fn list_loras(
        &self,
        _request: Request<pb::ListLorasRequest>,
    ) -> Result<Response<pb::ListLorasResponse>, Status> {
        unsupported("ListLoras")
    }

    // KV events stay UNIMPLEMENTED on purpose: the real TensorRT-LLM OpenEngine
    // server does not implement them, and a mocker that did would let a test
    // pass here and fail against a real engine.
    async fn shutdown(
        &self,
        _request: Request<pb::ShutdownRequest>,
    ) -> Result<Response<pb::ShutdownResponse>, Status> {
        Err(Status::unimplemented("engine shutdown is not implemented"))
    }

    async fn get_kv_event_sources(
        &self,
        _request: Request<pb::GetKvEventSourcesRequest>,
    ) -> Result<Response<pb::GetKvEventSourcesResponse>, Status> {
        unsupported("GetKvEventSources")
    }

    type SubscribeKvEventsStream =
        Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send + 'static>>;

    async fn subscribe_kv_events(
        &self,
        _request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        unsupported("SubscribeKvEvents")
    }
}

#[allow(clippy::result_large_err)]
fn unsupported<T>(rpc: &str) -> Result<Response<T>, Status> {
    Err(Status::unimplemented(format!(
        "{rpc} is not implemented by the TensorRT-LLM OpenEngine server"
    )))
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
