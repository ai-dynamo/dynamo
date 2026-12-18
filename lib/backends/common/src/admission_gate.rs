// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend admission gates: one per backend worker, shared by every backend
//! request path that serves for that worker.
//!
//! Admission happens where a backend receives its typed requests, never in the
//! generic transport. The request planes keep routing serialized requests,
//! responses, cancellation and errors to registered endpoints; a backend's own
//! engine wrapper admits each request through its worker's gate —
//! [`BackendAdmissionGate::admit`], directly or through [`AdmissionEngine`] —
//! before handing it to its engine, and the stream that comes back holds the
//! request's capacity.
//!
//! ```text
//!                                      ┌─> native backend (PreprocessedRequest) ─┐
//! TCP / NATS request plane ─> Ingress ─┤                                         ├─> worker's gate ─> engine
//!                                      └─> Python backend (PythonPayload) ───────┘
//! ```
//!
//! Each backend worker owns its gate through a [`WorkerAdmissionGate`] held by
//! the object that is the worker — the backend-common `Worker`, a native
//! `EngineConfig::InProcessTokens`, or the Python `DistributedRuntime` that
//! serves a Python backend's endpoints — and every endpoint serving for that
//! worker is built with a clone of it. Endpoints of one worker therefore draw
//! on the same capacity, while independent workers, even in one process, share
//! none; nothing ever looks a gate up. Ordinary runtime endpoints — control,
//! indexer and other RPCs, and generic Python endpoints — never reach a gate,
//! and neither do a worker's local health-check canaries, which call its engine
//! directly.
//!
//! # Engine limits
//!
//! Two independent limits govern entry to the engine, and a request enters only
//! when both have room:
//!
//! - The **engine request limit** bounds admitted requests that have not
//!   finished. A request holds request capacity from admission until its
//!   response stream ends or is dropped, however long it then runs.
//! - The **engine request waiting limit** bounds admitted requests still
//!   waiting for their engine's output. A request holds waiting capacity from
//!   admission until the gate observes its first generated token or its
//!   completion, whichever comes first, on every worker role (see
//!   [`ResponseOutput::ends_wait`]). Interim responses — metadata or control
//!   only, such as a disaggregation bootstrap announcement or a cache report —
//!   leave it waiting. The backend classifies its own responses through
//!   [`AdmissionResponse`]; the gate never parses a payload. Obtaining the
//!   stream is not a response.
//!
//! Either limit may be unlimited: it then always has room, but its occupancy is
//! still counted and published. With both unlimited, admission control is
//! disabled (see [Configuration](#configuration)).
//!
//! Admission reserves both together, under one lock, so no request ever holds
//! one while it waits for the other. A request whose stream never produces a
//! response that ends its wait — `generate` fails, the stream ends or fails
//! first, or the request is cancelled or dropped — releases both on the way
//! out. A request whose wait has ended, even by a completion, keeps its request
//! capacity until its stream ends. Every release hands capacity to the queues,
//! so queued work proceeds as soon as it has room.
//!
//! # DP ranks
//!
//! A worker may serve several data-parallel ranks, which its model card reports
//! as a range of global rank IDs: start rank `A` and count `N` serve
//! `A..A + N`. Every limit applies to each rank, and the worker-wide limits
//! aggregate that same capacity, `N` times each per-rank limit, without adding
//! any. A request is admitted under the rank its own decoded body names, read
//! through [`AdmissionRequest`] from the field the backend also reads to choose
//! its engine rank, when that rank is one the worker serves: it then needs room
//! under both its rank's limits and the worker-wide ones, and counts at both.
//! Any other request — naming no rank, arriving before the worker has reported
//! its ranks, or naming a rank the worker does not serve — is admitted as
//! **unspecified**: it needs room under the worker-wide limits only and counts
//! only there, sharing, not adding to, the capacity of every rank. A request
//! keeps the rank it was classified under for its whole stay, however the
//! reported ranks later change, so every release returns exactly what it took.
//!
//! # Queues
//!
//! A request that cannot enter immediately waits in a bounded FIFO queue,
//! holding no engine capacity while it does. Each served rank has its own
//! queue, bounded by the queue limit, and unspecified requests share one more;
//! all of them together are bounded by the worker-wide queue limit. A new
//! arrival is admitted directly only when its own queue is empty, so it never
//! bypasses an older request in it. Whenever capacity is released, the oldest
//! request at the head of any queue that now has all the room it needs is
//! admitted, so a rank at its own limit never blocks another queue and no
//! eligible queue starves. When its queue is full the request is rejected before
//! it reaches the engine; a queue limit of zero disables queueing. Queue
//! residence has no age limit: a request leaves the queue only by admission or
//! cancellation.
//!
//! A rejection is [`ErrorType::WorkerRankOverloaded`] with the request's rank
//! when it is limited to that rank and the worker could still admit or queue
//! other work. Otherwise it is [`ErrorType::WorkerOverloaded`]. A rank-local
//! rejection does not make routing back off from the whole worker.
//!
//! Every queue operation is O(1) in the queue's length: the queues are doubly
//! linked lists threaded through one preallocated pool of slots, and a queued
//! request keeps a handle to its own slot, so a cancellation unlinks exactly
//! that entry without searching, and its slot is reused at once.
//!
//! Choosing the next request to admit scans no queues either. The gate keeps
//! the head of every queue whose rank has room for it in a schedule ordered by
//! arrival, and a transition reschedules only the queues it changed, each at
//! O(log Q) in the Q queues there are: one per rank with queued requests, served
//! or no longer, and one for unspecified work. A head stays scheduled while only
//! the worker-wide limits are full, so whatever frees worker-wide room hands it
//! to the oldest scheduled head at once. Only a change of limits or ranks
//! reschedules every queue.
//!
//! # Configuration
//!
//! Each setting is a per-rank limit, read once when a worker's gate is created,
//! from the first of its environment names that holds a valid value:
//!
//! | Setting | Environment names, in precedence order | Default |
//! |---|---|---|
//! | Engine request limit | `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT`, `DYN_ENGINE_REQUEST_LIMIT` | unlimited |
//! | Engine request waiting limit | `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT`, `DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT` | unlimited |
//! | Request queue limit | `DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT`, `DYN_DYNAMO_REQUEST_QUEUE_LIMIT` | `0` |
//!
//! Engine limits must be positive integers, and the queue limit a non-negative
//! one. A value that is set but invalid is warned about and passed over. A
//! Python worker that accepts `--engine-request-limit` applies its value to the
//! canonical engine request limit name before the gate is created, so an
//! explicit flag takes precedence over both environment names.
//!
//! Setting either engine limit enables admission control, and an engine limit
//! left unset stays unlimited. With both unset, the default, admission control
//! is disabled: [`BackendAdmissionGate::admit`] passes every request straight
//! to its engine without taking the gate's lock, counting it or queueing it, so
//! the gate neither delays nor refuses any request and its metrics stay at
//! zero. A positive queue limit then fails the gate's creation, and with it the
//! worker's startup; a queue limit of zero is accepted. Queue storage follows
//! the queue limit either way, so the default queue allocates none.
//!
//! The per-rank limits never change once the gate is created. The engine's
//! reported `max_num_seqs` is only logged, to help tune them. Its reported DP
//! ranks set how many ranks the worker-wide limits aggregate over, at any time,
//! without resetting live occupancy; until they are reported the gate assumes
//! one rank. A lower aggregate evicts nothing: it holds further admission back
//! until occupancy falls below it.
//!
//! TCP requests pass through the TCP work queue and worker pool before reaching
//! this gate, then keep their worker-pool permit while waiting here. The TCP
//! pool can therefore limit how many requests reach the gate at once. Its
//! `DYN_TCP_WORKER_POOL_SIZE` / `DYN_TCP_WORK_QUEUE_SIZE` controls remain
//! separately configured from this gate; NATS has no corresponding TCP-side
//! bound.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::Poll;

use dynamo_runtime::component::Component;
use dynamo_runtime::engine::{
    AsyncEngine, AsyncEngineContext, AsyncEngineContextProvider, AsyncEngineStream, Data,
    EngineStream,
};
use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
use dynamo_runtime::pipeline::{ManyOut, ServiceEngine, SingleIn};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::Stream;
use parking_lot::Mutex;
use tokio::sync::oneshot;

use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::model_card::ModelDeploymentCard;

mod metrics;

use metrics::{AdmissionSource, BackendAdmissionMetrics, DP_RANK_UNSPECIFIED, RankSeries};

/// Maximum admitted requests that have not finished, per DP rank.
/// `--engine-request-limit` reaches the gate through this name.
const DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT: &str =
    "DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT";

/// Legacy alias of [`DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT`].
const DYN_ENGINE_REQUEST_LIMIT: &str = "DYN_ENGINE_REQUEST_LIMIT";

/// Maximum admitted requests still waiting for the engine's output — a first
/// generated token or a completion, whichever comes first — per DP rank.
const DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT: &str =
    "DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT";

/// Former name of [`DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT`], still
/// accepted as its alias.
const DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT: &str = "DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT";

/// Maximum requests waiting in each DP rank's gate queue.
const DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT: &str = "DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT";

/// Legacy alias of [`DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT`].
const DYN_DYNAMO_REQUEST_QUEUE_LIMIT: &str = "DYN_DYNAMO_REQUEST_QUEUE_LIMIT";

const DEFAULT_REQUEST_QUEUE_LIMIT: usize = 0;

/// How far a limit may exceed the engine's reported capacity before the gate
/// warns that it is unlikely to hold any work back.
const CAPACITY_WARNING_FACTOR: usize = 10;

/// One configuration setting: its environment names in precedence order, and
/// the smallest value it accepts.
struct Setting {
    names: &'static [&'static str],
    min: usize,
}

const ENGINE_REQUEST_LIMIT: Setting = Setting {
    names: &[
        DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT,
        DYN_ENGINE_REQUEST_LIMIT,
    ],
    min: 1,
};

const ENGINE_REQUEST_WAITING_LIMIT: Setting = Setting {
    names: &[
        DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT,
        DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT,
    ],
    min: 1,
};

/// Zero is valid: it disables queueing.
const REQUEST_QUEUE_LIMIT: Setting = Setting {
    names: &[
        DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT,
        DYN_DYNAMO_REQUEST_QUEUE_LIMIT,
    ],
    min: 0,
};

impl Setting {
    /// The first name `lookup` finds valid, with its value, or `None` when the
    /// setting is left at its default.
    ///
    /// A value that is set but is not an integer of at least `min` is warned
    /// about and passed over, so it cannot hide a valid value behind it.
    fn resolve(&self, lookup: &impl Fn(&str) -> Option<String>) -> Option<(&'static str, usize)> {
        for &name in self.names {
            let Some(raw) = lookup(name) else {
                continue;
            };
            match raw.trim().parse::<usize>() {
                Ok(value) if value >= self.min => return Some((name, value)),
                _ => tracing::warn!(
                    env = name,
                    value = %raw,
                    minimum = self.min,
                    "Ignoring invalid backend admission setting; expected an integer no less \
                     than the minimum"
                ),
            }
        }
        None
    }
}

/// The per-rank values configured explicitly, each `None` when left at its
/// default. Read once, when the gate is created; nothing ever replaces one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExplicitLimits {
    engine_request_limit: Option<usize>,
    engine_request_waiting_limit: Option<usize>,
    request_queue_limit: Option<usize>,
}

impl ExplicitLimits {
    fn from_environment() -> Result<Self, DynamoError> {
        Self::resolve(|name| std::env::var(name).ok())
    }

    /// Resolve every setting through `lookup`. Pure, so the names, their
    /// precedence and their validation are testable without touching the
    /// process environment.
    ///
    /// A positive queue limit with neither engine limit set is an error: with
    /// admission control disabled, nothing would ever be queued.
    fn resolve(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, DynamoError> {
        let value = |setting: &Setting| setting.resolve(&lookup).map(|(_, value)| value);
        let engine_request_limit = value(&ENGINE_REQUEST_LIMIT);
        let engine_request_waiting_limit = value(&ENGINE_REQUEST_WAITING_LIMIT);
        let request_queue_limit = REQUEST_QUEUE_LIMIT.resolve(&lookup);
        let explicit = Self {
            engine_request_limit,
            engine_request_waiting_limit,
            request_queue_limit: request_queue_limit.map(|(_, limit)| limit),
        };
        if let Some((name, limit)) = request_queue_limit
            && limit > 0
            && !explicit.admission_enabled()
        {
            return Err(DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message(format!(
                    "Backend admission request queue limit {name}={limit} requires an engine \
                     limit: set {DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT} (or \
                     --engine-request-limit) or {DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT}, \
                     or set {name} to 0"
                ))
                .build());
        }
        Ok(explicit)
    }

    /// Whether these settings enable admission control: either engine limit is
    /// set. A queue limit alone does not.
    fn admission_enabled(&self) -> bool {
        self.engine_request_limit.is_some() || self.engine_request_waiting_limit.is_some()
    }
}

/// The global DP ranks a worker serves, as its model card reports
/// them: `start` through `start + count - 1`, which map to local slots `0`
/// through `count - 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RankRange {
    start: u32,
    /// At least one.
    count: u32,
}

impl RankRange {
    fn contains(&self, rank: u32) -> bool {
        rank.checked_sub(self.start)
            .is_some_and(|slot| slot < self.count)
    }

    fn ranks(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.count).map_while(|slot| self.start.checked_add(slot))
    }
}

impl std::fmt::Display for RankRange {
    /// As the half-open range of global rank IDs, e.g. `[4, 6)`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let end = u64::from(self.start) + u64::from(self.count);
        write!(f, "[{}, {end})", self.start)
    }
}

/// The limits the gate enforces. Each is per DP rank; its worker-wide limit is
/// the same capacity aggregated over `rank_count` ranks. An engine limit of
/// `None` is unlimited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdmissionLimits {
    /// Admitted requests that have not finished.
    engine_request_limit: Option<usize>,
    /// Admitted requests still waiting for the engine's output.
    engine_request_waiting_limit: Option<usize>,
    /// Requests waiting in a queue.
    request_queue_limit: usize,
    /// The ranks the worker serves: one until it reports them.
    rank_count: usize,
}

impl AdmissionLimits {
    /// The limits for these explicit settings over `rank_count` ranks. Each
    /// setting resolves independently, to its explicit value or its default:
    /// unlimited for an engine limit, and no queue. The engine's capacity never
    /// enters into them.
    fn resolve(explicit: &ExplicitLimits, rank_count: usize) -> Self {
        Self {
            engine_request_limit: explicit.engine_request_limit,
            engine_request_waiting_limit: explicit.engine_request_waiting_limit,
            request_queue_limit: explicit
                .request_queue_limit
                .unwrap_or(DEFAULT_REQUEST_QUEUE_LIMIT),
            rank_count,
        }
    }

    /// The worker-wide limit for a per-rank one.
    fn aggregate(&self, per_rank_limit: usize) -> usize {
        per_rank_limit.saturating_mul(self.rank_count)
    }
}

/// The capacity a worker's engine has reported to its gate: its `max_num_seqs`
/// per rank and the DP ranks it serves, each `None` until reported. Logged with
/// the configuration to help tune the limits; it never sets one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DetectedCapacity {
    max_num_seqs: Option<usize>,
    served: Option<RankRange>,
}

/// The effective configuration, copied out of the gate's state so it is logged
/// with no lock held.
#[derive(Clone, Copy, Debug)]
struct LimitsSnapshot {
    limits: AdmissionLimits,
    detected: DetectedCapacity,
}

impl LimitsSnapshot {
    /// Log it at INFO: each per-rank limit, an unset engine limit as
    /// `unlimited`, and the engine's detected DP ranks and `max_num_seqs`,
    /// each still unreported as `unavailable`.
    fn log(&self) {
        fn shown(value: Option<impl std::fmt::Display>, missing: &str) -> String {
            value.map_or_else(|| missing.to_string(), |value| value.to_string())
        }
        let limits = self.limits;
        tracing::info!(
            engine_request_limit = %shown(limits.engine_request_limit, "unlimited"),
            engine_request_waiting_limit = %shown(limits.engine_request_waiting_limit, "unlimited"),
            request_queue_limit = limits.request_queue_limit,
            detected_dp_ranks = %shown(self.detected.served, "unavailable"),
            detected_max_num_seqs = %shown(self.detected.max_num_seqs, "unavailable"),
            "Backend admission configuration"
        );
    }
}

/// A nonzero limit more than [`CAPACITY_WARNING_FACTOR`] times the engine's
/// reported capacity, which is unlikely to hold any work back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapacityWarning {
    setting: &'static str,
    per_rank_limit: usize,
    max_num_seqs: usize,
    rank_count: usize,
}

impl CapacityWarning {
    /// Every limit in `limits` that exceeds `max_num_seqs` by more than the
    /// warning factor; an unlimited one is no such limit. A per-rank limit is
    /// compared with per-rank capacity; the worker-wide one with the worker's
    /// capacity, which is the same ratio.
    fn check(limits: &AdmissionLimits, max_num_seqs: usize) -> Vec<Self> {
        let threshold = max_num_seqs.saturating_mul(CAPACITY_WARNING_FACTOR);
        [
            (
                DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT,
                limits.engine_request_limit,
            ),
            (
                DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT,
                limits.engine_request_waiting_limit,
            ),
            (
                DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT,
                Some(limits.request_queue_limit),
            ),
        ]
        .into_iter()
        .filter_map(|(setting, limit)| limit.map(|limit| (setting, limit)))
        .filter(|&(_, limit)| limit > threshold)
        .map(|(setting, per_rank_limit)| Self {
            setting,
            per_rank_limit,
            max_num_seqs,
            rank_count: limits.rank_count,
        })
        .collect()
    }

    fn log(&self) {
        tracing::warn!(
            setting = self.setting,
            per_rank_limit = self.per_rank_limit,
            per_rank_capacity = self.max_num_seqs,
            worker_limit = self.per_rank_limit.saturating_mul(self.rank_count),
            worker_capacity = self.max_num_seqs.saturating_mul(self.rank_count),
            "Backend admission limit is more than {CAPACITY_WARNING_FACTOR}x the engine's \
             reported max_num_seqs, so it is unlikely to hold work back"
        );
    }
}

/// The message a shed request is refused with when the worker can take no more
/// work.
const OVERLOADED_MESSAGE: &str = "Server overloaded: worker at capacity";

/// The message a shed request is refused with when only its DP rank is full.
const RANK_OVERLOADED_MESSAGE: &str = "Server overloaded: DP rank at capacity";

/// The message a request cancelled while queued is refused with. It is
/// deliberately not an overload: the caller went away, which is not
/// backpressure.
const CANCELLED_MESSAGE: &str = "Request cancelled while queued for backend admission";

/// Shares one worker's gate between model registration and endpoint serving
/// setup, which Python backends can run concurrently. Serving paths therefore
/// need a shared handle before registration initializes the gate.
///
/// Model registration supplies the component needed to register gate metrics
/// and initializes the gate before publishing the backend. Invalid gate
/// configuration aborts registration, so model requests should always find an
/// initialized gate; the error from `get()` is only a failsafe.
///
/// Initializing during endpoint serving setup instead would leave model-card
/// reports from earlier registration waiting for a gate, requiring additional
/// coordination. Remove this wrapper when startup runs model registration to
/// completion before constructing the serving paths; those paths can then
/// receive the initialized `Arc<BackendAdmissionGate>` directly.
///
/// Clones share one gate; separately created handles never do.
#[derive(Clone, Default)]
pub struct WorkerAdmissionGate(Arc<OnceLock<Arc<BackendAdmissionGate>>>);

impl WorkerAdmissionGate {
    /// The worker's gate, created by the first call — as the worker first
    /// registers or serves as a model backend — with its settings read from
    /// the environment then, once. An invalid configuration fails the call
    /// and creates nothing, so the worker must not start serving.
    ///
    /// `component` is the one the worker serves. It only labels the gate's
    /// metric family and exposes it, once, on that component's registry when
    /// the gate is created (see [`metrics`]); it never selects a gate, and a
    /// later call through any endpoint of the worker returns the same one.
    pub fn get_or_create(
        &self,
        component: &Component,
    ) -> Result<Arc<BackendAdmissionGate>, DynamoError> {
        if let Some(gate) = self.0.get() {
            return Ok(Arc::clone(gate));
        }
        let explicit = ExplicitLimits::from_environment()?;
        Ok(Arc::clone(self.0.get_or_init(|| {
            BackendAdmissionGate::for_component(component, explicit)
        })))
    }

    /// Return the gate initialized during backend startup, or log and return
    /// an error if startup has not initialized it.
    pub fn get(&self) -> Result<Arc<BackendAdmissionGate>, DynamoError> {
        self.0.get().cloned().ok_or_else(|| {
            let message = "Backend admission gate has not been initialized";
            tracing::error!("{message}");
            DynamoError::builder()
                .error_type(ErrorType::Internal)
                .message(message)
                .build()
        })
    }
}

/// A backend request, which may name the global DP rank its router selected
/// for it.
///
/// Only backend request types implement this, at the boundary where their
/// backend admits them; the generic transport never asks. The gate admits a
/// request under this rank, so it must be the rank in the request's own body —
/// the field the backend reads to choose the engine rank that serves it — set
/// by routing for each dispatch. It is read once, before admission, so it must
/// be a constant-time read of the decoded request, never a parse.
pub trait AdmissionRequest {
    /// The global DP rank this request names, or `None` when it names none.
    fn dp_rank(&self) -> Option<u32>;
}

/// The worker's backend admission gate admits a request under `routing.dp_rank`:
/// the rank routing selected for this dispatch, which the backend serves it on.
impl AdmissionRequest for PreprocessedRequest {
    fn dp_rank(&self) -> Option<u32> {
        self.routing.as_ref().and_then(|routing| routing.dp_rank)
    }
}

/// What one backend response carries, as far as its request's wait for the
/// engine is concerned: the backend's own reading of its response contract.
///
/// The two facts are independent. A response may carry both — a last token
/// with its finish reason — or neither: an interim response, metadata or
/// control only, such as a disaggregation bootstrap announcement, a cache
/// report or an annotation. A completion response may report an error finish
/// reason; an annotated error frame remains interim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResponseOutput {
    /// It carries at least one generated token.
    pub generated_token: bool,
    /// It is the backend's completion response for the request, which need
    /// not carry a token.
    pub completion: bool,
}

impl ResponseOutput {
    /// Metadata or control only.
    pub const INTERIM: Self = Self {
        generated_token: false,
        completion: false,
    };

    /// Whether a response carrying this output ends its request's wait: it
    /// carries a generated token or is the completion. The gate applies this
    /// one rule to every worker role, and reads no classification after the
    /// first response that ends the wait, so a backend classifying its
    /// responses as it produces them can stop there too.
    #[inline]
    pub fn ends_wait(self) -> bool {
        self.generated_token || self.completion
    }
}

/// A backend response type, which classifies each of its items for admission.
///
/// The backend implements this from its own response contract, at its own
/// boundary; the gate only applies [`ResponseOutput::ends_wait`] to the
/// classification and never interprets a payload itself. It is asked about
/// each item while the request still holds waiting capacity, so it must be a
/// cheap read of the item, never a parse.
pub trait AdmissionResponse {
    fn admission_output(&self) -> ResponseOutput;
}

/// Only an annotated response's data can carry output: an error frame, or an
/// event or comment without data, is interim.
impl<T: AdmissionResponse> AdmissionResponse for Annotated<T> {
    fn admission_output(&self) -> ResponseOutput {
        match &self.data {
            Some(data) if !self.is_error() => data.admission_output(),
            _ => ResponseOutput::INTERIM,
        }
    }
}

/// What an engine output carries for the worker's backend admission gate, by
/// the native backend contract: its `token_ids` are the tokens it generated,
/// and a `finish_reason` marks the one terminal output that completes the
/// request — a prefill or encode handoff's included, which may carry no token.
/// A token-less output without one, such as a disaggregation bootstrap
/// announcement, is interim. Usage is not a completion marker: an engine may
/// report it early.
impl AdmissionResponse for LLMEngineOutput {
    fn admission_output(&self) -> ResponseOutput {
        ResponseOutput {
            generated_token: !self.token_ids.is_empty(),
            completion: self.finish_reason.is_some(),
        }
    }
}

/// A backend engine whose inference requests pass through its worker's gate:
/// the typed wrapper a native backend serves on its network ingress.
///
/// Each request is admitted under the rank it names, and its stream holds
/// waiting capacity until the first response that ends the wait. Serve only
/// the network path through it: local callers and health-check canaries use
/// the inner engine, outside admission.
pub struct AdmissionEngine<Req: Data, Resp: Data> {
    gate: Arc<BackendAdmissionGate>,
    engine: ServiceEngine<SingleIn<Req>, ManyOut<Resp>>,
    is_cleanup: Option<Box<CleanupPredicate<Req>>>,
}

type CleanupPredicate<Req> = dyn Fn(&Req) -> bool + Send + Sync;

impl<Req: Data, Resp: Data> AdmissionEngine<Req, Resp> {
    /// Admit `engine`'s network requests through `gate`, its worker's.
    pub fn new(
        gate: Arc<BackendAdmissionGate>,
        engine: ServiceEngine<SingleIn<Req>, ManyOut<Resp>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            gate,
            engine,
            is_cleanup: None,
        })
    }

    /// Bypass inference admission only for controls recognized by the backend.
    pub fn new_with_cleanup(
        gate: Arc<BackendAdmissionGate>,
        engine: ServiceEngine<SingleIn<Req>, ManyOut<Resp>>,
        is_cleanup: impl Fn(&Req) -> bool + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            gate,
            engine,
            is_cleanup: Some(Box::new(is_cleanup)),
        })
    }
}

#[async_trait::async_trait]
impl<Req, Resp> AsyncEngine<SingleIn<Req>, ManyOut<Resp>, anyhow::Error>
    for AdmissionEngine<Req, Resp>
where
    Req: Data + AdmissionRequest,
    Resp: Data + AdmissionResponse,
{
    async fn generate(&self, request: SingleIn<Req>) -> anyhow::Result<ManyOut<Resp>> {
        if !self.gate.enabled
            || self
                .is_cleanup
                .as_ref()
                .is_some_and(|is_cleanup| is_cleanup(&request))
        {
            return self.engine.generate(request).await;
        }
        let context = request.context();
        let dp_rank = AdmissionRequest::dp_rank(&*request);
        self.gate
            .admit(&context, dp_rank, self.engine.generate(request))
            .await
    }
}

/// Why the gate refused a request. Private: callers see only the typed error
/// [`reject`] builds from it, so no admission state escapes this module.
enum Rejection {
    /// The request could not be admitted and its queue had no room for it.
    /// `dp_rank` is its DP rank when the worker could still take other work
    /// (see [`GateState::refusal_rank`]), or `None` for the whole worker.
    QueueFull { dp_rank: Option<u32> },
    /// The request was cancelled before it was admitted.
    Cancelled,
}

/// Trace a refusal against the request it refused, and build the error the
/// caller fails it with.
///
/// Shedding is backpressure on this one worker, so it carries
/// [`ErrorType::WorkerOverloaded`], or [`ErrorType::WorkerRankOverloaded`] when
/// it is limited to the request's DP rank. A cancellation is not backpressure: the
/// caller went away, so classifying it as an overload would misreport a worker
/// that never refused anything.
fn reject(rejection: Rejection, context: Option<&Arc<dyn AsyncEngineContext>>) -> DynamoError {
    let request_id = context.map(|context| context.id()).unwrap_or_default();
    let (error_type, message) = match rejection {
        Rejection::QueueFull { dp_rank: None } => {
            tracing::warn!(
                request_id,
                "Worker at capacity (an engine limit and the queue are both full), rejecting \
                 request"
            );
            (ErrorType::WorkerOverloaded, OVERLOADED_MESSAGE)
        }
        Rejection::QueueFull {
            dp_rank: Some(dp_rank),
        } => {
            tracing::warn!(
                request_id,
                dp_rank,
                "DP rank at capacity while the worker can still take other work, rejecting \
                 request"
            );
            (
                ErrorType::WorkerRankOverloaded(dp_rank),
                RANK_OVERLOADED_MESSAGE,
            )
        }
        Rejection::Cancelled => {
            tracing::debug!(request_id, "{CANCELLED_MESSAGE}");
            (ErrorType::Cancelled, CANCELLED_MESSAGE)
        }
    };
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

/// The occupancy a request is counted under for its whole stay at the gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AdmissionRank {
    /// A global DP rank the worker served when the request arrived.
    Rank(u32),
    /// No usable rank: none was supplied, the worker had not reported its
    /// ranks yet, or it does not serve the supplied one.
    Unspecified,
}

impl AdmissionRank {
    /// The `dp_rank` label of this rank's metric series.
    fn label(self) -> String {
        match self {
            AdmissionRank::Rank(rank) => rank.to_string(),
            AdmissionRank::Unspecified => DP_RANK_UNSPECIFIED.to_string(),
        }
    }
}

/// Why a request that supplied a rank is admitted as unspecified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RankFallback {
    /// The worker has not reported which ranks it serves yet.
    RanksUnreported { supplied: u32 },
    /// The worker does not serve the supplied rank.
    OutOfRange { supplied: u32, served: RankRange },
}

impl RankFallback {
    fn warn(self, request_id: &str) {
        match self {
            RankFallback::RanksUnreported { supplied } => tracing::warn!(
                request_id,
                dp_rank = supplied,
                "DP rank setup is not reported yet; admitting the request as unspecified-rank \
                 work"
            ),
            RankFallback::OutOfRange { supplied, served } => tracing::warn!(
                request_id,
                dp_rank = supplied,
                served_dp_ranks = %served,
                "Request names a DP rank this worker does not serve; admitting it as \
                 unspecified-rank work"
            ),
        }
    }
}

/// Classify a request's supplied rank against the ranks the worker serves.
///
/// A rank inside the served range is used as is. Without a supplied rank the
/// request is unspecified, with nothing to warn about. A supplied rank the gate
/// cannot use — the ranks are not reported yet, or it is outside them — is
/// also unspecified, never rejected, and reported as a fallback to warn about.
/// The request's own routing fields are untouched either way.
fn classify(
    supplied: Option<u32>,
    served: Option<RankRange>,
) -> (AdmissionRank, Option<RankFallback>) {
    match (supplied, served) {
        (None, _) => (AdmissionRank::Unspecified, None),
        (Some(supplied), None) => (
            AdmissionRank::Unspecified,
            Some(RankFallback::RanksUnreported { supplied }),
        ),
        (Some(rank), Some(served)) if served.contains(rank) => (AdmissionRank::Rank(rank), None),
        (Some(supplied), Some(served)) => (
            AdmissionRank::Unspecified,
            Some(RankFallback::OutOfRange { supplied, served }),
        ),
    }
}

/// Occupancy of one admission measure across a worker's DP ranks.
///
/// The gate keeps three: engine requests, engine-waiting requests and queued
/// requests. Each owns its measure's limits and counts and nothing else — no
/// lock, no queue, no request lifetimes. The gate checks every measure a
/// transition needs before changing any of them, under its one mutex, so the
/// three always change together.
///
/// A request with a rank counts at that rank and in the worker total; an
/// unspecified one counts only in the total, through the unspecified count. The
/// total is therefore always the ranks' counts plus the unspecified count, and
/// both kinds draw on the one aggregate limit: unspecified requests have no
/// capacity of their own. An unlimited measure always has room, and counts all
/// the same.
#[derive(Debug)]
struct DpRankCounts {
    /// Each rank's limit, or `None` when unlimited.
    per_rank_limit: Option<usize>,
    /// The worker-wide limit: the per-rank limit over every served rank.
    aggregate_limit: Option<usize>,
    /// Each rank's count, for ranks with any; a rank that drains is dropped.
    ranks: HashMap<u32, usize>,
    /// Requests counted without a rank.
    unspecified: usize,
    /// Every request counted, with a rank or without.
    total: usize,
}

impl DpRankCounts {
    fn new(per_rank_limit: Option<usize>, rank_count: usize) -> Self {
        Self {
            per_rank_limit,
            aggregate_limit: per_rank_limit.map(|limit| limit.saturating_mul(rank_count)),
            ranks: HashMap::new(),
            unspecified: 0,
            total: 0,
        }
    }

    /// Replace the limits, keeping every count: a lower limit evicts nothing,
    /// it only holds further acquisitions back until the counts fall below it.
    fn set_limits(&mut self, per_rank_limit: Option<usize>, rank_count: usize) {
        self.per_rank_limit = per_rank_limit;
        self.aggregate_limit = per_rank_limit.map(|limit| limit.saturating_mul(rank_count));
    }

    /// Whether one more request fits under the worker-wide limit, whatever
    /// its rank.
    fn has_aggregate_room(&self) -> bool {
        self.aggregate_limit.is_none_or(|limit| self.total < limit)
    }

    /// Whether one more request of `rank` fits under its rank's own limit,
    /// whatever the worker-wide one: always, for an unspecified request, which
    /// has no rank limit.
    fn has_rank_room(&self, rank: AdmissionRank) -> bool {
        match rank {
            AdmissionRank::Rank(_) => self
                .per_rank_limit
                .is_none_or(|limit| self.count(rank) < limit),
            AdmissionRank::Unspecified => true,
        }
    }

    /// Whether one more request of `rank` fits: under the worker-wide limit,
    /// and under its rank's limit when it has one.
    fn has_room(&self, rank: AdmissionRank) -> bool {
        self.has_aggregate_room() && self.has_rank_room(rank)
    }

    /// Count one request of `rank`. The caller has already checked
    /// [`Self::has_room`] for everything the transition needs.
    fn acquire(&mut self, rank: AdmissionRank) {
        match rank {
            AdmissionRank::Rank(rank) => *self.ranks.entry(rank).or_default() += 1,
            AdmissionRank::Unspecified => self.unspecified += 1,
        }
        self.total += 1;
    }

    /// Stop counting one request of `rank`, which it acquired under that same
    /// rank.
    fn release(&mut self, rank: AdmissionRank) {
        match rank {
            AdmissionRank::Rank(rank) => {
                let count = self
                    .ranks
                    .get_mut(&rank)
                    .expect("released a DP rank that holds no count");
                *count -= 1;
                if *count == 0 {
                    self.ranks.remove(&rank);
                }
            }
            AdmissionRank::Unspecified => {
                self.unspecified = self
                    .unspecified
                    .checked_sub(1)
                    .expect("released an unspecified count that was never acquired");
            }
        }
        self.total -= 1;
    }

    /// The count of `rank`: one rank's, or the unspecified count.
    fn count(&self, rank: AdmissionRank) -> usize {
        match rank {
            AdmissionRank::Rank(rank) => self.ranks.get(&rank).copied().unwrap_or_default(),
            AdmissionRank::Unspecified => self.unspecified,
        }
    }

    /// Every request counted, with a rank or without.
    #[cfg(test)]
    fn total(&self) -> usize {
        self.total
    }
}

/// No slot: the end of a list.
const NIL: u32 = u32::MAX;

/// One FIFO of queued requests: its two ends in the shared [`QueueSlots`]
/// pool. Each rank with queued requests has one, and so do unspecified
/// requests.
#[derive(Debug)]
struct Fifo {
    head: u32,
    tail: u32,
    /// The arrival its head is scheduled under in [`GateState::schedule`],
    /// while it is scheduled.
    scheduled: Option<u64>,
}

impl Fifo {
    fn new() -> Self {
        Self {
            head: NIL,
            tail: NIL,
            scheduled: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.head == NIL
    }
}

/// Where a queued request sits: its slot, and the generation the slot had when
/// the request took it. Every release of a slot advances its generation, so a
/// handle that outlives its entry can never reach the request that reuses the
/// slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueHandle {
    slot: u32,
    generation: u64,
}

/// A queued request, as the gate sees it.
struct Waiter {
    /// Sending on it hands the request engine capacity already reserved for
    /// it. Dropping it unsent tells the request the gate discarded it,
    /// cancelled, at its dequeue.
    grant: oneshot::Sender<()>,
    /// Arrival order across every queue, so capacity goes to the oldest
    /// request that can use it.
    arrival: u64,
    /// The caller's context, checked once more at the dequeue decision.
    context: Option<Arc<dyn AsyncEngineContext>>,
}

/// One entry of the slot pool: either queued, and linked into its FIFO, or
/// free, and linked into the free list through `next`.
struct Slot {
    prev: u32,
    next: u32,
    generation: u64,
    waiter: Option<Waiter>,
}

/// Storage for every gate queue: one pool of slots, threaded into doubly
/// linked FIFOs and a free list.
///
/// Every operation is O(1) in the queue's length — enqueue, inspecting and
/// removing the head, and removing any entry through its handle, which unlinks
/// exactly that slot from its neighbours with no search. A removed slot is
/// reused at once, so storage stays bounded by the most requests ever queued
/// at the same time. Slots are allocated only by [`Self::reserve`], when the
/// gate is created or its queue capacity grows, never by a queue operation.
struct QueueSlots {
    slots: Vec<Slot>,
    /// The first free slot, or [`NIL`] when every slot is taken.
    free: u32,
    /// Slot reads and writes, so tests can prove an operation does constant
    /// work however long the queue is.
    #[cfg(test)]
    steps: usize,
}

impl QueueSlots {
    /// The most slots the pool can index; [`NIL`] is reserved.
    const MAX_SLOTS: usize = NIL as usize;

    fn with_capacity(capacity: usize) -> Self {
        let mut slots = Self {
            slots: Vec::new(),
            free: NIL,
            #[cfg(test)]
            steps: 0,
        };
        slots.reserve(capacity);
        slots
    }

    /// Slots in the pool, free or queued.
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Grow the pool to hold at least `capacity` requests at once. Never
    /// shrinks it, so every live handle stays valid. If the allocation fails,
    /// the pool keeps its size and the gate rejects what it cannot queue.
    fn reserve(&mut self, capacity: usize) {
        let capacity = capacity.min(Self::MAX_SLOTS);
        let additional = capacity.saturating_sub(self.slots.len());
        if additional == 0 {
            return;
        }
        if let Err(error) = self.slots.try_reserve_exact(additional) {
            tracing::error!(
                %error,
                capacity,
                "Cannot allocate backend admission queue storage; requests beyond the existing \
                 storage will be rejected"
            );
            return;
        }
        // New slots go to the front of the free list, each pointing at the one
        // after it and the last at the old head.
        let first = self.slots.len() as u32;
        let last = (self.slots.len() + additional - 1) as u32;
        for index in first..=last {
            let next = if index == last { self.free } else { index + 1 };
            self.slots.push(Slot {
                prev: NIL,
                next,
                generation: 0,
                waiter: None,
            });
        }
        self.free = first;
    }

    fn slot(&self, index: u32) -> &Slot {
        &self.slots[index as usize]
    }

    fn slot_mut(&mut self, index: u32) -> &mut Slot {
        #[cfg(test)]
        {
            self.steps += 1;
        }
        &mut self.slots[index as usize]
    }

    /// Whether the pool has a free slot, so a request can queue.
    fn has_free_slot(&self) -> bool {
        self.free != NIL
    }

    /// Queue `waiter` at the tail of `fifo`, or hand it back when the pool is
    /// full.
    fn push_back(&mut self, fifo: &mut Fifo, waiter: Waiter) -> Result<QueueHandle, Waiter> {
        let index = self.free;
        if index == NIL {
            return Err(waiter);
        }
        let tail = fifo.tail;
        let slot = self.slot_mut(index);
        let free = slot.next;
        slot.prev = tail;
        slot.next = NIL;
        slot.waiter = Some(waiter);
        let generation = slot.generation;
        self.free = free;
        if tail == NIL {
            fifo.head = index;
        } else {
            self.slot_mut(tail).next = index;
        }
        fifo.tail = index;
        Ok(QueueHandle {
            slot: index,
            generation,
        })
    }

    /// The request at the head of `fifo`.
    fn front(&self, fifo: &Fifo) -> Option<&Waiter> {
        if fifo.is_empty() {
            return None;
        }
        self.slot(fifo.head).waiter.as_ref()
    }

    /// Dequeue the request at the head of `fifo`.
    fn pop_front(&mut self, fifo: &mut Fifo) -> Option<Waiter> {
        if fifo.is_empty() {
            return None;
        }
        Some(self.unlink(fifo, fifo.head))
    }

    /// Dequeue the request `handle` names, wherever it is in `fifo`, or `None`
    /// when the handle no longer names a queued request: it was dequeued
    /// already, and its slot may since hold another request.
    fn remove(&mut self, fifo: &mut Fifo, handle: QueueHandle) -> Option<Waiter> {
        let slot = self.slots.get(handle.slot as usize)?;
        if slot.generation != handle.generation || slot.waiter.is_none() {
            return None;
        }
        Some(self.unlink(fifo, handle.slot))
    }

    /// Unlink the queued slot `index` from `fifo` by joining its neighbours —
    /// or moving the head or tail when it is at an end — then free it under a
    /// new generation.
    fn unlink(&mut self, fifo: &mut Fifo, index: u32) -> Waiter {
        let free = self.free;
        let slot = self.slot_mut(index);
        let (prev, next) = (slot.prev, slot.next);
        let waiter = slot
            .waiter
            .take()
            .expect("unlinked a slot that holds no queued request");
        slot.generation += 1;
        slot.prev = NIL;
        slot.next = free;
        self.free = index;
        if prev == NIL {
            fifo.head = next;
        } else {
            self.slot_mut(prev).next = next;
        }
        if next == NIL {
            fifo.tail = prev;
        } else {
            self.slot_mut(next).prev = prev;
        }
        waiter
    }
}

/// The gate's state, behind its one lock.
struct GateState {
    explicit: ExplicitLimits,
    /// The engine's `max_num_seqs` per rank and the ranks the worker serves,
    /// each once a model card reports it.
    detected: DetectedCapacity,
    limits: AdmissionLimits,
    /// Admitted requests that have not finished, including those whose wait
    /// for the engine's output has already ended.
    engine_requests: DpRankCounts,
    /// Admitted requests still waiting for the engine's output; each is also
    /// counted in `engine_requests`.
    engine_requests_waiting: DpRankCounts,
    /// Requests waiting in a queue; they hold neither engine count.
    queued: DpRankCounts,
    /// The queue of each rank with queued requests, and of unspecified ones.
    /// Never empty: a queue is dropped as its last request leaves.
    queues: HashMap<AdmissionRank, Fifo>,
    /// The candidates for the next admission: the head of every queue whose
    /// rank's own limits have room for it, by arrival, oldest first. The
    /// worker-wide limits are the same for every queue, so they are checked
    /// apart, and a head stays scheduled while only they are full.
    schedule: BTreeMap<u64, AdmissionRank>,
    slots: QueueSlots,
    next_arrival: u64,
    metrics: BackendAdmissionMetrics,
    /// Each rank's series, resolved once, and whether the current transition
    /// changed its occupancy.
    series: HashMap<AdmissionRank, RankMetrics>,
    /// Ranks whose occupancy the current transition changed, each once, to
    /// publish.
    touched: Vec<AdmissionRank>,
    /// The limits and capacity the capacity warning was last checked for, so
    /// a repeated report does not repeat it.
    capacity_checked: Option<(AdmissionLimits, usize)>,
    /// Queues the scheduler examined, so tests can prove a transition examines
    /// only those it changed, however many there are.
    #[cfg(test)]
    schedule_steps: usize,
    /// Ranks published, so tests can prove a transition publishes each rank it
    /// changed exactly once, and no other.
    #[cfg(test)]
    publications: usize,
}

/// One rank's metric series, resolved once so the gate never formats a label
/// on its hot path, and whether the current transition has changed the rank's
/// occupancy, so it is listed for publication once however often it changes.
struct RankMetrics {
    series: Arc<RankSeries>,
    touched: bool,
}

impl GateState {
    fn new(explicit: ExplicitLimits, metrics: BackendAdmissionMetrics) -> Self {
        let limits = AdmissionLimits::resolve(&explicit, 1);
        let mut state = Self {
            explicit,
            detected: DetectedCapacity::default(),
            limits,
            engine_requests: DpRankCounts::new(limits.engine_request_limit, limits.rank_count),
            engine_requests_waiting: DpRankCounts::new(
                limits.engine_request_waiting_limit,
                limits.rank_count,
            ),
            queued: DpRankCounts::new(Some(limits.request_queue_limit), limits.rank_count),
            queues: HashMap::new(),
            schedule: BTreeMap::new(),
            slots: QueueSlots::with_capacity(limits.aggregate(limits.request_queue_limit)),
            next_arrival: 0,
            metrics,
            series: HashMap::new(),
            touched: Vec::new(),
            capacity_checked: None,
            #[cfg(test)]
            schedule_steps: 0,
            #[cfg(test)]
            publications: 0,
        };
        // Scrapeable at zero before the first request.
        state.series(AdmissionRank::Unspecified);
        state
    }

    fn snapshot(&self) -> LimitsSnapshot {
        LimitsSnapshot {
            limits: self.limits,
            detected: self.detected,
        }
    }

    /// The metrics of `rank`, its series created at zero on first use.
    fn rank_metrics(&mut self, rank: AdmissionRank) -> &mut RankMetrics {
        let metrics = &self.metrics;
        self.series.entry(rank).or_insert_with(|| RankMetrics {
            series: Arc::new(metrics.series(&rank.label())),
            touched: false,
        })
    }

    /// The metric series of `rank`, created at zero on first use.
    fn series(&mut self, rank: AdmissionRank) -> Arc<RankSeries> {
        Arc::clone(&self.rank_metrics(rank).series)
    }

    /// Note that `rank`'s occupancy changed, so the transition publishes it,
    /// once however often it changes: its own flag says whether it is listed
    /// already, so noting it is O(1) however many ranks the transition changes.
    fn touch(&mut self, rank: AdmissionRank) {
        if !std::mem::replace(&mut self.rank_metrics(rank).touched, true) {
            self.touched.push(rank);
        }
    }

    /// Publish the occupancy of every rank the transition changed, from the
    /// authoritative counts, and nothing else. The scratch list keeps its
    /// capacity, so a warm gate allocates nothing here.
    fn publish(&mut self) {
        let mut touched = std::mem::take(&mut self.touched);
        for rank in touched.drain(..) {
            let engine_requests = self.engine_requests.count(rank);
            let waiting = self.engine_requests_waiting.count(rank);
            let queued = self.queued.count(rank);
            let metrics = self
                .series
                .get_mut(&rank)
                .expect("a touched rank has its series");
            metrics.touched = false;
            metrics
                .series
                .set_occupancy(engine_requests, waiting, queued);
            #[cfg(test)]
            {
                self.publications += 1;
            }
        }
        self.touched = touched;
    }

    /// Whether the worker-wide limits of both engine measures have room for
    /// one more request, whatever its rank.
    fn has_aggregate_engine_room(&self) -> bool {
        self.engine_requests.has_aggregate_room()
            && self.engine_requests_waiting.has_aggregate_room()
    }

    /// Whether `rank`'s own limits of both engine measures have room for one
    /// more of its requests: always, for unspecified work.
    fn has_rank_engine_room(&self, rank: AdmissionRank) -> bool {
        self.engine_requests.has_rank_room(rank) && self.engine_requests_waiting.has_rank_room(rank)
    }

    /// Whether one more request of `rank` can enter the engine: both engine
    /// measures need room, at its rank and worker-wide.
    fn has_engine_room(&self, rank: AdmissionRank) -> bool {
        self.has_aggregate_engine_room() && self.has_rank_engine_room(rank)
    }

    /// The DP rank to limit the refusal of a request of `rank` to, when it
    /// could neither enter the engine nor queue: its own while the worker could
    /// still take other work, or `None` to refuse it for the whole worker.
    ///
    /// Whichever limit refused this request, the worker could take other work
    /// in either of two ways. An unspecified request could enter the engine at
    /// once while both engine measures have worker-wide room, since no
    /// unspecified request is left queued then; and it could queue while the
    /// worker-wide queue limit has room and the queue storage, which every
    /// queue shares, has a free slot. Only when neither holds is the refusal
    /// the whole worker's, as an unspecified request's refusal therefore
    /// always is.
    fn refusal_rank(&self, rank: AdmissionRank) -> Option<u32> {
        let AdmissionRank::Rank(rank) = rank else {
            return None;
        };
        let can_enter = self.has_aggregate_engine_room();
        let can_queue = self.queued.has_aggregate_room() && self.slots.has_free_slot();
        (can_enter || can_queue).then_some(rank)
    }

    /// Reserve both engine measures for one request of `rank` entering the
    /// engine. Always together, so no request holds one while it waits for the
    /// other.
    fn take_engine(&mut self, rank: AdmissionRank) {
        self.engine_requests.acquire(rank);
        self.engine_requests_waiting.acquire(rank);
        self.touch(rank);
        self.reschedule(rank);
    }

    /// Bring `rank`'s queue up to date in the schedule after its head, or its
    /// rank's room, changed: its head is scheduled under its own arrival
    /// exactly while its rank's limits have room for it. A queue left empty is
    /// dropped.
    ///
    /// Examines that one queue, at O(log Q) in the Q queues scheduled, so a
    /// transition never revisits a queue it did not change. A rank with no
    /// queue, the usual case, costs one lookup.
    fn reschedule(&mut self, rank: AdmissionRank) {
        let Some(fifo) = self.queues.get_mut(&rank) else {
            return;
        };
        #[cfg(test)]
        {
            self.schedule_steps += 1;
        }
        let head = self.slots.front(fifo).map(|waiter| waiter.arrival);
        // [`Self::has_rank_engine_room`], on the counts beside the queue.
        let scheduled = head.filter(|_| {
            self.engine_requests.has_rank_room(rank)
                && self.engine_requests_waiting.has_rank_room(rank)
        });
        if fifo.scheduled != scheduled {
            if let Some(arrival) = fifo.scheduled {
                self.schedule.remove(&arrival);
            }
            if let Some(arrival) = scheduled {
                self.schedule.insert(arrival, rank);
            }
            fifo.scheduled = scheduled;
        }
        if head.is_none() {
            self.queues.remove(&rank);
        }
    }

    /// Reschedule every queue at once, after a change of limits, which may
    /// change any rank's room: served ranks', retired ranks' still holding
    /// queued requests, and unspecified work's.
    fn reschedule_all(&mut self) {
        let Self {
            queues,
            schedule,
            slots,
            engine_requests,
            engine_requests_waiting,
            ..
        } = self;
        schedule.clear();
        for (&rank, fifo) in queues.iter_mut() {
            let has_room =
                engine_requests.has_rank_room(rank) && engine_requests_waiting.has_rank_room(rank);
            fifo.scheduled = slots
                .front(fifo)
                .map(|waiter| waiter.arrival)
                .filter(|_| has_room);
            if let Some(arrival) = fifo.scheduled {
                schedule.insert(arrival, rank);
            }
        }
        #[cfg(test)]
        {
            self.schedule_steps += self.queues.len();
        }
    }

    /// Queue one request of `rank` at the tail of its rank's FIFO, counting it
    /// there. `None` when the queue storage could not be allocated.
    fn enqueue(
        &mut self,
        rank: AdmissionRank,
        context: Option<Arc<dyn AsyncEngineContext>>,
    ) -> Option<(QueueHandle, oneshot::Receiver<()>)> {
        let (grant, granted) = oneshot::channel();
        let waiter = Waiter {
            grant,
            arrival: self.next_arrival,
            context,
        };
        let fifo = self.queues.entry(rank).or_insert_with(Fifo::new);
        let handle = match self.slots.push_back(fifo, waiter) {
            Ok(handle) => handle,
            Err(_) => {
                if fifo.is_empty() {
                    self.queues.remove(&rank);
                }
                return None;
            }
        };
        self.next_arrival += 1;
        self.queued.acquire(rank);
        self.touch(rank);
        // The request heads its queue when the queue was empty.
        self.reschedule(rank);
        Some((handle, granted))
    }

    /// Dequeue the request `handle` names from `rank`'s FIFO, if it is still
    /// queued there, releasing its queue place.
    fn remove_queued(&mut self, rank: AdmissionRank, handle: QueueHandle) -> Option<Waiter> {
        let fifo = self.queues.get_mut(&rank)?;
        let waiter = self.slots.remove(fifo, handle)?;
        self.queued.release(rank);
        self.touch(rank);
        // A removed head hands the schedule to the request behind it, if any.
        self.reschedule(rank);
        Some(waiter)
    }

    /// Hand engine capacity to queued requests for as long as the worker-wide
    /// limits have room and a queue's head is scheduled, oldest arrival first.
    /// Each admission reads the schedule's oldest head and reschedules only that
    /// head's queue, so it never scans the other queues.
    ///
    /// The head is checked for cancellation once more at this dequeue
    /// decision: a request whose caller has gone is discarded without engine
    /// capacity, counted as cancelled here, and dropping its grant unsent tells
    /// it so; processing continues with the next. A grant the request then
    /// refuses is refunded by its ticket, which calls back here.
    fn admit_queued(&mut self) {
        while self.has_aggregate_engine_room() {
            let Some((_, &rank)) = self.schedule.first_key_value() else {
                break;
            };
            #[cfg(test)]
            {
                self.schedule_steps += 1;
            }
            let fifo = self
                .queues
                .get_mut(&rank)
                .expect("a scheduled queue exists");
            let waiter = self
                .slots
                .pop_front(fifo)
                .expect("a scheduled queue has a head");
            self.queued.release(rank);
            self.touch(rank);
            if waiter
                .context
                .as_ref()
                .is_some_and(|context| context.is_stopped())
            {
                self.series(rank).cancelled();
                self.reschedule(rank);
                continue;
            }
            // A successful send means the ticket is still there to receive the
            // offer, not that it will take it: a request cancelled while queued
            // may still refuse the capacity, refunding it as it settles. The
            // capacity moves here because the ticket now owns it; the admission
            // is counted only once the request actually reaches the engine.
            if waiter.grant.send(()).is_ok() {
                // Reschedules the queue for its new head and its rank's room.
                self.take_engine(rank);
            } else {
                // Its ticket was dropped without leaving the queue first, which
                // no ticket does; account for it here rather than lose it.
                self.series(rank).cancelled();
                self.reschedule(rank);
            }
        }
    }

    /// Release the waiting measure of a request of `rank` whose wait has
    /// ended, and pass the capacity on.
    fn release_waiting(&mut self, rank: AdmissionRank) {
        self.engine_requests_waiting.release(rank);
        self.touch(rank);
        self.reschedule(rank);
        self.admit_queued();
    }

    /// Release the request measure of a request of `rank` that finished,
    /// failed or went away, or of an offer a queued request refused — with its
    /// waiting measure too when it still holds that — and pass the capacity
    /// on.
    fn release_engine(&mut self, rank: AdmissionRank, holds_waiting: bool) {
        self.engine_requests.release(rank);
        if holds_waiting {
            self.engine_requests_waiting.release(rank);
        }
        self.touch(rank);
        self.reschedule(rank);
        self.admit_queued();
    }

    /// Apply a model card's report, returning what changed for logging. The
    /// reported ranks set the rank count the limits aggregate over; a reported
    /// `max_num_seqs` changes no limit.
    fn apply_report(
        &mut self,
        max_num_seqs: Option<usize>,
        served: Option<RankRange>,
    ) -> ReportOutcome {
        let before = self.detected;
        if max_num_seqs.is_some() {
            self.detected.max_num_seqs = max_num_seqs;
        }
        if served.is_some() {
            self.detected.served = served;
        }
        let rank_count = self
            .detected
            .served
            .map_or(1, |served| served.count as usize);
        let limits = AdmissionLimits::resolve(&self.explicit, rank_count);
        if limits != self.limits {
            self.set_limits(limits);
        }
        if let Some(served) = self.detected.served {
            // Every served rank is scrapeable at zero before its first request.
            for rank in served.ranks() {
                self.series(AdmissionRank::Rank(rank));
            }
        }
        // Only an enabled gate's limits can hold work back: a disabled gate
        // leaves even its queue unused.
        let warnings = match self.detected.max_num_seqs {
            Some(max_num_seqs)
                if self.explicit.admission_enabled()
                    && self.capacity_checked != Some((limits, max_num_seqs)) =>
            {
                self.capacity_checked = Some((limits, max_num_seqs));
                CapacityWarning::check(&limits, max_num_seqs)
            }
            _ => Vec::new(),
        };
        ReportOutcome {
            changed: (self.detected != before).then(|| self.snapshot()),
            warnings,
        }
    }

    /// Put new limits in force without resetting any occupancy, queue handle
    /// or permit: queue storage only grows, and a raised limit admits whatever
    /// it now fits.
    fn set_limits(&mut self, limits: AdmissionLimits) {
        self.limits = limits;
        self.engine_requests
            .set_limits(limits.engine_request_limit, limits.rank_count);
        self.engine_requests_waiting
            .set_limits(limits.engine_request_waiting_limit, limits.rank_count);
        self.queued
            .set_limits(Some(limits.request_queue_limit), limits.rank_count);
        self.slots
            .reserve(limits.aggregate(limits.request_queue_limit));
        self.reschedule_all();
        self.admit_queued();
    }
}

/// What a model card's report changed, logged once the lock is released.
struct ReportOutcome {
    /// The configuration, when the report changed the detected capacity.
    changed: Option<LimitsSnapshot>,
    warnings: Vec<CapacityWarning>,
}

/// One worker's two engine limits plus bounded FIFO queues, per DP rank,
/// shared by every endpoint serving for that worker. Reached only through the
/// [`WorkerAdmissionGate`] its worker holds.
pub struct BackendAdmissionGate {
    /// Whether admission control is enabled: either engine limit is set.
    /// Fixed as the gate is created; while it is not, every request bypasses
    /// `state`.
    enabled: bool,
    state: Mutex<GateState>,
}

impl BackendAdmissionGate {
    /// The gate of a worker serving `component`, with the settings read from
    /// the environment, and its metric family created, once, on `component`,
    /// as the component's own metrics are.
    fn for_component(component: &Component, explicit: ExplicitLimits) -> Arc<Self> {
        let metrics = BackendAdmissionMetrics::new(component);
        Self::with_metrics(explicit, metrics)
    }

    /// Build a standalone gate whose metrics are exposed nowhere, so tests
    /// never contend for any worker's capacity.
    #[cfg(test)]
    fn new(explicit: ExplicitLimits) -> Arc<Self> {
        Self::with_metrics(
            explicit,
            BackendAdmissionMetrics::new(&metrics::TestHierarchy::standalone()),
        )
    }

    /// Build the gate and log its configuration, with no capacity detected
    /// yet.
    fn with_metrics(explicit: ExplicitLimits, metrics: BackendAdmissionMetrics) -> Arc<Self> {
        let state = GateState::new(explicit, metrics);
        // The limits are not exported as metrics.
        state.snapshot().log();
        Arc::new(Self {
            enabled: explicit.admission_enabled(),
            state: Mutex::new(state),
        })
    }

    /// Run `generate` under engine capacity reserved for one backend request
    /// of this gate's worker, under the DP rank it names, and return the
    /// engine's own stream, which holds waiting capacity until the first
    /// response that ends the wait (see [`ResponseOutput::ends_wait`]) and
    /// request capacity until the stream ends.
    ///
    /// This is a backend boundary's whole admission interface. Call it inside
    /// the backend's typed `generate`, with the request's own context, before
    /// the request reaches the engine: capacity is reserved *before* `generate`
    /// is polled, so a refused request never reaches the engine, and the
    /// refusal is this call's error — [`ErrorType::WorkerOverloaded`] when the
    /// gate is full, or [`ErrorType::WorkerRankOverloaded`] while the worker
    /// could still take other work — before any response stream exists. The gate watches
    /// `context` while the request is queued, and refuses it as
    /// [`ErrorType::Cancelled`] once stopped. An engine failure keeps its own
    /// error untouched.
    ///
    /// While admission control is disabled, with neither engine limit set,
    /// this is `generate` alone: the request is neither counted, queued nor
    /// refused, and its stream is returned as the engine produced it.
    pub async fn admit<R, F>(
        self: &Arc<Self>,
        context: &Arc<dyn AsyncEngineContext>,
        dp_rank: Option<u32>,
        generate: F,
    ) -> anyhow::Result<EngineStream<R>>
    where
        R: Data + AdmissionResponse,
        F: Future<Output = anyhow::Result<EngineStream<R>>>,
    {
        self.admit_inner(Some(context), dp_rank, generate).await
    }

    /// Accept the capacity and DP ranks a model card this worker registered
    /// reports, once its registration has succeeded. A LoRA adapter's card
    /// carries no capacity of its own, so it changes nothing.
    pub fn record_model_card(&self, card: &ModelDeploymentCard) {
        if card.lora.is_some() {
            return;
        }
        self.record_engine_capacity(
            card.runtime_config.max_num_seqs,
            card.runtime_config.data_parallel_start_rank,
            card.runtime_config.data_parallel_size,
        );
    }

    /// Apply one state transition under the lock, then publish the occupancy
    /// it changed from the authoritative counts. Every mutation goes through
    /// here, so no transition can drift a gauge, and nothing is awaited while
    /// the lock is held.
    fn transition<T>(&self, apply: impl FnOnce(&mut GateState) -> T) -> T {
        let mut state = self.state.lock();
        let result = apply(&mut state);
        state.publish();
        result
    }

    /// Run `generate` under engine capacity reserved by both limits, for the
    /// DP rank the request names (see [`AdmissionRequest`]), if any, watching
    /// `context` when there is one: [`Self::admit`], which tests also drive
    /// without a context.
    ///
    /// The result is exactly [`AsyncEngine::generate`]'s own result type:
    /// capacity is reserved *before* `generate` is polled, so a refused request
    /// never reaches the engine, and what comes back is the engine's stream —
    /// no permit, no admission outcome, nothing to match on. The stream holds
    /// request capacity until it ends or is dropped, and waiting capacity until
    /// the first response that ends the wait; a `generate` that fails after
    /// admission releases both at once.
    ///
    /// Every request entering here is counted as received, and one that
    /// reaches `generate` as admitted, under the rank it is admitted as. A
    /// refusal is traced and classified here and surfaces as the standardized
    /// [`DynamoError`]; an engine failure keeps its own error untouched. While
    /// admission control is disabled, nothing here happens: the request goes
    /// straight to `generate`.
    async fn admit_inner<R, F>(
        self: &Arc<Self>,
        context: Option<&Arc<dyn AsyncEngineContext>>,
        dp_rank: Option<u32>,
        generate: F,
    ) -> anyhow::Result<EngineStream<R>>
    where
        R: Data + AdmissionResponse,
        F: Future<Output = anyhow::Result<EngineStream<R>>>,
    {
        if !self.enabled {
            return generate.await;
        }
        // Time queued for capacity, tagged with the request id; ends before the engine
        // handoff. Test-only callers pass no context and get no range.
        let nvtx_wait = match context {
            Some(context) => {
                dynamo_runtime::dynamo_nvtx_request_range!(
                    "worker.admission_gate.wait",
                    context.id()
                )
            }
            None => dynamo_runtime::nvtx::NvtxRangeGuard::inactive(),
        };
        let (permit, source) = self
            .acquire(context, dp_rank)
            .await
            .map_err(anyhow::Error::new)?;
        drop(nvtx_wait);
        // Polling `generate` is the engine handoff, and nothing can intervene
        // between here and that first poll, so this — not reserving capacity —
        // is where the request is counted as admitted, exactly once. Whatever
        // the engine then does with it does not undo that.
        permit.series.admitted(source);
        let stream = generate.await?;
        Ok(Box::pin(AdmittedStream {
            inner: stream,
            permit: Some(permit),
        }))
    }

    /// Classify the request's rank and reserve engine capacity for it under
    /// both limits, waiting in its rank's FIFO when it cannot enter yet, and
    /// report whether it had to queue.
    ///
    /// The lock is never held across an await: the decision is made under the
    /// lock, and only the handoff is awaited.
    async fn acquire(
        self: &Arc<Self>,
        context: Option<&Arc<dyn AsyncEngineContext>>,
        dp_rank: Option<u32>,
    ) -> Result<(EnginePermit, AdmissionSource), DynamoError> {
        enum Decision {
            Cancelled,
            Admitted,
            Queued(QueueHandle, oneshot::Receiver<()>),
            Rejected(Option<u32>),
        }

        let (rank, fallback, series, decision) = self.transition(|state| {
            let (rank, fallback) = classify(dp_rank, state.detected.served);
            let series = state.series(rank);
            series.received();
            // A caller that has already gone away must neither queue nor enter
            // the engine. Direct admission never awaits, so this is the only
            // point at which that can be caught before `generate` is polled;
            // the queued path checks again while it waits and at its dequeue.
            let decision = if context.is_some_and(|context| context.is_stopped()) {
                // Counted as a cancellation, which a rejection never is.
                series.cancelled();
                Decision::Cancelled
            } else if !state.queues.contains_key(&rank) && state.has_engine_room(rank) {
                // Direct admission only when nothing of its rank is waiting, so
                // a new request never bypasses an older one in its queue.
                state.take_engine(rank);
                Decision::Admitted
            } else if let Some((handle, granted)) = state
                .queued
                .has_room(rank)
                .then(|| state.enqueue(rank, context.cloned()))
                .flatten()
            {
                Decision::Queued(handle, granted)
            } else {
                series.rejected();
                // Scoped under the same lock, from the state that refused it.
                Decision::Rejected(state.refusal_rank(rank))
            };
            (rank, fallback, series, decision)
        });

        if let Some(fallback) = fallback {
            fallback.warn(context.map(|context| context.id()).unwrap_or_default());
        }
        match decision {
            Decision::Cancelled => Err(reject(Rejection::Cancelled, context)),
            Decision::Admitted => Ok((
                EnginePermit::new(Arc::clone(self), rank, series),
                AdmissionSource::Direct,
            )),
            Decision::Rejected(dp_rank) => Err(reject(Rejection::QueueFull { dp_rank }, context)),
            Decision::Queued(handle, granted) => {
                let permit = AdmissionTicket {
                    gate: Arc::clone(self),
                    rank,
                    series,
                    handle,
                    granted,
                    settled: false,
                }
                .wait(context)
                .await?;
                Ok((permit, AdmissionSource::Queue))
            }
        }
    }

    /// Release the waiting capacity of a request whose wait has ended, and
    /// pass it on to the queues.
    fn release_waiting(&self, rank: AdmissionRank) {
        self.transition(|state| state.release_waiting(rank));
    }

    /// Release the request capacity of a request that finished, failed or went
    /// away, or of an offer a queued request refused — with its waiting
    /// capacity too when it still holds that — and pass it on to the queues.
    fn release_request(&self, rank: AdmissionRank, holds_waiting: bool) {
        self.transition(|state| state.release_engine(rank, holds_waiting));
    }

    /// Remove an abandoned request from its queue in O(1) through its handle,
    /// freeing its queue place at once and counting its cancellation, if it is
    /// still queued. `false` when the gate dequeued it first.
    fn remove_queued(&self, rank: AdmissionRank, handle: QueueHandle, series: &RankSeries) -> bool {
        let removed = self.transition(|state| {
            let removed = state.remove_queued(rank, handle);
            if removed.is_some() {
                series.cancelled();
            }
            removed
        });
        // Its context and grant are dropped outside the lock.
        removed.is_some()
    }

    /// Accept the capacity and DP ranks this worker's engine reports:
    /// `max_num_seqs` per rank, and the ranks `data_parallel_start_rank`
    /// through `data_parallel_start_rank + data_parallel_size - 1`.
    ///
    /// Sets the rank count the worker-wide limits aggregate over, whenever a
    /// report arrives or changes; no report changes a per-rank limit. A report
    /// that changes the detected `max_num_seqs` or ranks logs the
    /// configuration again, with them, to help tune the limits; one that
    /// changes neither logs no configuration. Live occupancy, queued requests
    /// and outstanding permits are kept; a request already classified keeps its
    /// rank.
    pub fn record_engine_capacity(
        &self,
        max_num_seqs: Option<u64>,
        data_parallel_start_rank: u32,
        data_parallel_size: u32,
    ) {
        let max_num_seqs = match max_num_seqs {
            Some(0) => {
                tracing::warn!("Ignoring a reported max_num_seqs of 0 for backend admission");
                None
            }
            max_num_seqs => max_num_seqs.map(|value| usize::try_from(value).unwrap_or(usize::MAX)),
        };
        let served = if data_parallel_size == 0 {
            tracing::warn!(
                data_parallel_start_rank,
                "Ignoring a reported data_parallel_size of 0 for backend admission"
            );
            None
        } else {
            Some(RankRange {
                start: data_parallel_start_rank,
                count: data_parallel_size,
            })
        };
        let outcome = self.transition(|state| state.apply_report(max_num_seqs, served));
        if let Some(snapshot) = outcome.changed {
            snapshot.log();
        }
        for warning in outcome.warnings {
            warning.log();
        }
    }
}

/// Engine capacity held by one admitted request: request capacity until it
/// finishes, and waiting capacity until the response that ends its wait, both
/// under the rank it was admitted as. Private, and never named in any signature
/// a caller can reach: only `admit` and the [`AdmittedStream`] it returns ever
/// own one, so no caller can hold, forget or forge one.
struct EnginePermit {
    gate: Arc<BackendAdmissionGate>,
    rank: AdmissionRank,
    series: Arc<RankSeries>,
    /// Still waiting for the engine's output, so still holding waiting
    /// capacity.
    holds_waiting: bool,
}

impl EnginePermit {
    fn new(gate: Arc<BackendAdmissionGate>, rank: AdmissionRank, series: Arc<RankSeries>) -> Self {
        Self {
            gate,
            rank,
            series,
            holds_waiting: true,
        }
    }

    /// The response that ends the request's wait: release waiting capacity,
    /// exactly once, and keep request capacity while the request continues.
    fn end_waiting(&mut self) {
        if std::mem::take(&mut self.holds_waiting) {
            self.gate.release_waiting(self.rank);
        }
    }
}

impl Drop for EnginePermit {
    fn drop(&mut self) {
        // The request finished, failed or went away: release everything it
        // still holds.
        self.gate.release_request(self.rank, self.holds_waiting);
    }
}

/// The engine's own response stream, holding the capacity it was admitted on.
///
/// It is an [`EngineStream`] like any other — item type, items and context are
/// all the engine's — so the caller sees no admission type at all.
struct AdmittedStream<R: Data> {
    inner: EngineStream<R>,
    /// Taken when the stream ends, so its request capacity is released exactly
    /// once; `Drop` covers a stream abandoned before that.
    permit: Option<EnginePermit>,
}

impl<R: Data + AdmissionResponse> Stream for AdmittedStream<R> {
    type Item = R;

    #[inline]
    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let polled = self.inner.as_mut().poll_next(cx);
        match &polled {
            // A response the backend classified. While the request still
            // waits, the first one that ends the wait releases waiting capacity
            // to the queues before the item is forwarded, unchanged; an interim
            // one, and every one after the wait has ended, releases nothing.
            Poll::Ready(Some(item)) => {
                if let Some(permit) = self.permit.as_mut()
                    && permit.holds_waiting
                    && item.admission_output().ends_wait()
                {
                    permit.end_waiting();
                }
            }
            // The stream finished: release everything this request still holds,
            // including waiting capacity if no response ever ended its wait.
            Poll::Ready(None) => drop(self.permit.take()),
            Poll::Pending => {}
        }
        polled
    }
}

impl<R: Data + AdmissionResponse> AsyncEngineContextProvider for AdmittedStream<R> {
    fn context(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.context()
    }
}

impl<R: Data + AdmissionResponse> AsyncEngineStream<R> for AdmittedStream<R> {}

impl<R: Data> std::fmt::Debug for AdmittedStream<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmittedStream")
            .field("inner", &self.inner)
            .finish()
    }
}

/// A place in a FIFO. However the request leaves without becoming an
/// admission — its caller's cancellation is observed, or the whole future is
/// dropped — the ticket settles it exactly once: still queued, it is removed
/// through its handle and counted as cancelled; already offered capacity, the
/// offer is refunded and counted; already discarded at its dequeue, the gate
/// has counted it.
struct AdmissionTicket {
    gate: Arc<BackendAdmissionGate>,
    rank: AdmissionRank,
    series: Arc<RankSeries>,
    handle: QueueHandle,
    granted: oneshot::Receiver<()>,
    /// Set once the request's outcome has been accounted for — converted into
    /// an [`EnginePermit`], or settled as a cancellation — so `Drop` has
    /// nothing left to do.
    settled: bool,
}

/// How a queued request's wait ended.
enum WaitOutcome {
    /// The gate reserved engine capacity for it.
    Granted,
    /// The gate found it cancelled at its dequeue, discarded it and counted it.
    Discarded,
    /// Its caller's context stopped.
    Stopped,
}

impl AdmissionTicket {
    async fn wait(
        mut self,
        context: Option<&Arc<dyn AsyncEngineContext>>,
    ) -> Result<EnginePermit, DynamoError> {
        // Cancellation while queued must be prompt, and it must win a
        // simultaneous offer: one can be sent to this request after its context
        // stopped but before this future is polled again, and admitting then
        // would run a request the caller already abandoned. The precheck plus
        // the biased ordering give the stop strictly higher priority; an offer
        // that had already arrived is then refused in `leave`.
        let outcome = match context {
            Some(context) if context.is_stopped() => WaitOutcome::Stopped,
            Some(context) => tokio::select! {
                biased;
                _ = context.stopped() => WaitOutcome::Stopped,
                granted = &mut self.granted => match granted {
                    Ok(()) => WaitOutcome::Granted,
                    Err(_) => WaitOutcome::Discarded,
                },
            },
            None => match (&mut self.granted).await {
                Ok(()) => WaitOutcome::Granted,
                Err(_) => WaitOutcome::Discarded,
            },
        };
        match outcome {
            // The one place a queued request takes the capacity it was offered:
            // `admit` counts the admission when it hands the request to the
            // engine.
            WaitOutcome::Granted => {
                self.settled = true;
                Ok(EnginePermit::new(
                    Arc::clone(&self.gate),
                    self.rank,
                    Arc::clone(&self.series),
                ))
            }
            WaitOutcome::Discarded => {
                self.settled = true;
                Err(reject(Rejection::Cancelled, context))
            }
            // A cancellation is the caller leaving: never a rejection, and
            // never an admission either.
            WaitOutcome::Stopped => {
                self.leave();
                Err(reject(Rejection::Cancelled, context))
            }
        }
    }

    /// Settle a request leaving without admission, exactly once.
    ///
    /// Removal and dequeue both run under the gate lock, so exactly one of them
    /// takes the request off its queue. If the removal wins, it frees the queue
    /// place and counts the cancellation. Otherwise the gate already dequeued
    /// it: either it sent capacity, which closing the channel first makes this
    /// function's to take and refund — cancellation wins an offer that is
    /// already there, because honoring it would admit a caller that has gone
    /// and hold capacity ahead of live requests — or it discarded the request
    /// as cancelled and counted it, leaving nothing here.
    fn leave(&mut self) {
        self.settled = true;
        if self
            .gate
            .remove_queued(self.rank, self.handle, &self.series)
        {
            return;
        }
        self.granted.close();
        if self.granted.try_recv().is_ok() {
            self.series.cancelled();
            self.gate.release_request(self.rank, true);
        }
    }
}

impl Drop for AdmissionTicket {
    fn drop(&mut self) {
        // Reaching here unsettled means the whole future was dropped while the
        // request waited.
        if !self.settled {
            self.leave();
        }
    }
}

#[cfg(test)]
mod tests;
