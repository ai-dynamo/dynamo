// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for Forward Pass Metrics (FPM = ForwardPassMetrics) event plane integration.
//!
//! - `FpmEventRelay`: thin wrapper around `dynamo_fpm::FpmEventRelay`
//!   (used by the vLLM adapter — ZMQ bridge from EngineCore child process).
//! - `FpmDirectPublisher`: thin wrapper around `dynamo_fpm::FpmDirectPublisher`
//!   (used by the TRT-LLM adapter — direct event-plane publish, no ZMQ hop).
//! - `FpmEventSubscriber`: wraps `EventSubscriber::for_endpoint` for the consumer side.
//!   Supports two mutually exclusive modes:
//!   - **recv mode**: call `recv()` to pull one message at a time (existing behaviour).
//!   - **tracking mode**: call `start_tracking()` once, then `get_recent_stats()` to
//!     retrieve the latest FPM bytes keyed by `(worker_id, dp_rank)`.

use dashmap::DashMap;
use dynamo_mocker::common::protocols::{ForwardPassSnapshot, FpmPublisher};
use futures::StreamExt;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::Endpoint;
use crate::to_pyerr;
use dynamo_fpm::msgpack::{MSGPACK_SKIP_DEPTH, read_msgpack_str, skip_msgpack_value};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_runtime::component::Endpoint as RuntimeEndpoint;
use dynamo_runtime::discovery::{
    DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryQuery, ModelCardInstanceId,
    ModelTaintsUpdate,
};
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventSubscriber;

const FPM_TOPIC: &str = "forward-pass-metrics";
const DEFAULT_FPM_MAX_AGE: Duration = Duration::from_secs(15);
const FPM_CLEANUP_INTERVAL: Duration = Duration::from_secs(1);
/// Frames with an iteration id that the tracker keeps per DP rank, the latest
/// included. A rank can be this many iterations ahead of the slowest rank of
/// its worker, less one, and a snapshot still shows one iteration for all ranks.
const ITERATION_HISTORY: usize = 16;

struct TrackedFpm {
    payload: Vec<u8>,
    received_at: Instant,
    /// The engine iteration that the payload reports, for a publisher that
    /// numbers its iterations.
    iteration_id: Option<u64>,
}

struct RankFpm {
    latest: TrackedFpm,
    /// The frames before `latest`, oldest first, for a read that steps back to
    /// an iteration every rank has reported. Their iteration ids rise. A frame
    /// without an id, such as a heartbeat, empties the list, so that a read
    /// does not step back past the rank's newer report. So does a frame whose
    /// id does not rise: the publisher's counter started again.
    earlier: VecDeque<TrackedFpm>,
}

impl RankFpm {
    fn new(latest: TrackedFpm) -> Self {
        Self {
            latest,
            earlier: VecDeque::new(),
        }
    }

    fn push(&mut self, frame: TrackedFpm) {
        let previous = std::mem::replace(&mut self.latest, frame);
        let rises = matches!(
            (previous.iteration_id, self.latest.iteration_id),
            (Some(before), Some(now)) if before < now
        );
        if !rises {
            self.earlier.clear();
            return;
        }
        self.earlier.push_back(previous);
        if self.earlier.len() >= ITERATION_HISTORY {
            self.earlier.pop_front();
        }
    }

    /// The held frames, newest first.
    fn frames(&self) -> impl Iterator<Item = &TrackedFpm> {
        std::iter::once(&self.latest).chain(self.earlier.iter().rev())
    }

    fn frame_of(&self, iteration_id: u64) -> Option<&TrackedFpm> {
        self.frames()
            .find(|frame| frame.iteration_id == Some(iteration_id))
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
enum FpmWorkerLifecycle {
    #[default]
    Unjoined,
    Active {
        registered_at: Instant,
    },
    Removed {
        last_activity: Instant,
    },
}

#[derive(Default)]
struct WorkerFpm {
    lifecycle: FpmWorkerLifecycle,
    ranks: HashMap<i64, RankFpm>,
    model_cards: WorkerModelCards,
}

impl WorkerFpm {
    fn activate(&mut self, registered_at: Instant) {
        if !matches!(self.lifecycle, FpmWorkerLifecycle::Active { .. }) {
            self.ranks.clear();
            self.lifecycle = FpmWorkerLifecycle::Active { registered_at };
        }
    }

    fn remove(&mut self, removed_at: Instant) {
        self.lifecycle = FpmWorkerLifecycle::Removed {
            last_activity: removed_at,
        };
        self.ranks.clear();
    }

    fn reconcile_ranks(&mut self, previous: Option<Range<u32>>) {
        let expected = self.model_cards.selected_ranks();
        if expected == previous.as_ref() {
            return;
        }
        // Retain already-invalid ranks as evidence of a bad publisher.
        self.ranks.retain(|rank, _| {
            let Ok(rank) = u32::try_from(*rank) else {
                return true;
            };
            !previous.as_ref().is_some_and(|ranks| ranks.contains(&rank))
                || expected.is_some_and(|ranks| ranks.contains(&rank))
        });
    }
}

type FpmSnapshot = HashMap<(String, i64), Vec<u8>>;

/// Fresh samples and completeness diagnostics for the subscribed worker pool.
#[pyclass(get_all)]
#[derive(Default)]
pub(crate) struct FpmHealthSnapshot {
    snapshot: FpmSnapshot,
    unjoined_worker_ids: Vec<String>,
    stale_rank_count: usize,
    missing_rank_count: usize,
}

fn record_fpm(
    workers: &DashMap<String, WorkerFpm>,
    (worker_id, rank): (String, i64),
    iteration_id: Option<u64>,
    payload: Vec<u8>,
    received_at: Instant,
) {
    let mut worker = workers.entry(worker_id).or_default();
    match &mut worker.lifecycle {
        FpmWorkerLifecycle::Active { registered_at } if received_at < *registered_at => return,
        FpmWorkerLifecycle::Removed { last_activity } => {
            *last_activity = (*last_activity).max(received_at);
            return;
        }
        _ => {}
    }
    let frame = TrackedFpm {
        payload,
        received_at,
        iteration_id,
    };
    match worker.ranks.get_mut(&rank) {
        Some(held) => held.push(frame),
        None => {
            worker.ranks.insert(rank, RankFpm::new(frame));
        }
    }
}

/// Freshness window shared by snapshot reads and the tracking task's cleanup,
/// so `set_max_age` reaches a task that already runs.
#[derive(Clone, Debug)]
struct SharedMaxAge(Arc<AtomicU64>);

impl SharedMaxAge {
    fn new(age: Duration) -> Self {
        Self(Arc::new(AtomicU64::new(duration_nanos(age))))
    }

    fn get(&self) -> Duration {
        Duration::from_nanos(self.0.load(Ordering::Relaxed))
    }

    fn set(&self, age: Duration) {
        self.0.store(duration_nanos(age), Ordering::Relaxed);
    }
}

fn duration_nanos(age: Duration) -> u64 {
    u64::try_from(age.as_nanos()).unwrap_or(u64::MAX)
}

/// A freshness window of ``max_age_seconds``; ``None`` unless finite and positive.
fn max_age_from_secs(max_age_seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(max_age_seconds)
        .ok()
        .filter(|age| !age.is_zero())
}

fn parse_max_age(max_age_seconds: f64) -> PyResult<Duration> {
    max_age_from_secs(max_age_seconds)
        .ok_or_else(|| PyValueError::new_err("max_age_seconds must be finite and positive"))
}

fn prune_inactive_workers(workers: &DashMap<String, WorkerFpm>, now: Instant, max_age: Duration) {
    workers.retain(|_, worker| match worker.lifecycle {
        FpmWorkerLifecycle::Active { .. } => true,
        FpmWorkerLifecycle::Removed { last_activity } => {
            now.saturating_duration_since(last_activity) <= max_age
        }
        FpmWorkerLifecycle::Unjoined => {
            worker.ranks.retain(|_, sample| {
                now.saturating_duration_since(sample.latest.received_at) <= max_age
            });
            !worker.ranks.is_empty()
        }
    });
}

fn fresh_fpm_snapshot(
    workers: &DashMap<String, WorkerFpm>,
    now: Instant,
    max_age: Duration,
) -> FpmHealthSnapshot {
    let mut health = FpmHealthSnapshot::default();
    for worker in workers {
        if matches!(worker.lifecycle, FpmWorkerLifecycle::Removed { .. }) {
            continue;
        }
        let expected = worker.model_cards.selected_ranks();
        let is_fresh =
            |frame: &TrackedFpm| now.saturating_duration_since(frame.received_at) <= max_age;
        let mut fresh = Vec::new();
        let mut unjoined = false;
        for (&rank, sample) in &worker.ranks {
            let expired = !is_fresh(&sample.latest);
            let rank_is_expected = expected
                .is_some_and(|ranks| u32::try_from(rank).is_ok_and(|rank| ranks.contains(&rank)));
            if !rank_is_expected {
                unjoined |= !expired;
            } else if expired {
                health.stale_rank_count += 1;
            } else {
                fresh.push((rank, sample));
            }
        }
        let iteration = common_iteration(&fresh, is_fresh);
        for &(rank, sample) in &fresh {
            let frame = iteration
                .and_then(|id| sample.frame_of(id))
                .unwrap_or(&sample.latest);
            health
                .snapshot
                .insert((worker.key().clone(), rank), frame.payload.clone());
        }
        if unjoined {
            health.unjoined_worker_ids.push(worker.key().clone());
        }
        let relays_fpm = expected.is_some_and(|ranks| {
            worker
                .ranks
                .keys()
                .any(|&rank| u32::try_from(rank).is_ok_and(|rank| ranks.contains(&rank)))
        });
        let may_skip = worker.model_cards.selected_fpm_may_be_absent() && !relays_fpm;
        if matches!(worker.lifecycle, FpmWorkerLifecycle::Active { .. }) && !may_skip {
            health.missing_rank_count +=
                expected.map_or(1, |ranks| ranks.len().saturating_sub(fresh.len()));
        }
    }
    health.unjoined_worker_ids.sort_unstable();
    health
}

/// The iteration that a snapshot shows for the DP ranks of one worker: the
/// newest one that every rank still holds. `None` stands for the latest frame
/// of each rank, which applies when a latest frame has no id (a heartbeat, or
/// a publisher that does not number its iterations), since that rank holds no
/// history, and when no iteration is held by every rank.
fn common_iteration(
    ranks: &[(i64, &RankFpm)],
    is_fresh: impl Fn(&TrackedFpm) -> bool,
) -> Option<u64> {
    let ((_, first), _) = ranks.split_first()?;
    first
        .frames()
        .filter_map(|frame| frame.iteration_id)
        .find(|&id| {
            ranks
                .iter()
                .all(|(_, rank)| rank.frame_of(id).is_some_and(&is_fresh))
        })
}

// ---------------------------------------------------------------------------
// Relay: raw ZMQ (child process) -> event plane
// ---------------------------------------------------------------------------

/// Relay that bridges ForwardPassMetrics from a local raw ZMQ PUB socket
/// (InstrumentedScheduler in EngineCore child process) to the Dynamo event
/// plane with automatic discovery registration.
#[pyclass]
pub(crate) struct FpmEventRelay {
    inner: dynamo_fpm::FpmEventRelay,
}

#[pymethods]
impl FpmEventRelay {
    /// Create a relay that bridges raw ZMQ to the event plane.
    ///
    /// Args:
    ///     endpoint: Dynamo component endpoint (provides runtime + discovery).
    ///     zmq_endpoint: Local ZMQ PUB address to subscribe to
    ///         (e.g., "tcp://127.0.0.1:20380").
    #[new]
    #[pyo3(signature = (endpoint, zmq_endpoint))]
    fn new(py: Python<'_>, endpoint: Endpoint, zmq_endpoint: String) -> PyResult<Self> {
        // Don't hold the GIL while blocking on the runtime; its tasks may need it.
        let inner = py
            .detach(move || dynamo_fpm::FpmEventRelay::new(endpoint.inner, zmq_endpoint))
            .map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Subscribe to the ZMQ PUB endpoints of one worker-local group. Frames carry
    /// DP ranks in `first_rank..first_rank + len(zmq_endpoints)`. Endpoint order is arbitrary.
    ///
    /// `worker_id`: when set, re-stamp every frame's ``worker_id`` with it. For engines
    /// started before the serving process's identity was known (the SGLang multi-process
    /// gateway).
    #[staticmethod]
    #[pyo3(signature = (endpoint, first_rank, zmq_endpoints, *, worker_id=None))]
    fn for_ranks(
        py: Python<'_>,
        endpoint: Endpoint,
        first_rank: u32,
        zmq_endpoints: Vec<String>,
        worker_id: Option<String>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(move || {
                dynamo_fpm::FpmEventRelay::for_ranks_with_worker_id(
                    endpoint.inner,
                    first_rank,
                    zmq_endpoints,
                    worker_id,
                )
            })
            .map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Subscribe to the ZMQ PUB endpoints of an engine whose forward-pass metrics
    /// another process publishes, only to report completed passes to this
    /// process's canary health check. Publishes nothing; a no-op when canary
    /// health checks are off. For the SGLang gateway children that do not relay.
    #[staticmethod]
    #[pyo3(signature = (endpoint, zmq_endpoints))]
    fn progress_only(
        py: Python<'_>,
        endpoint: Endpoint,
        zmq_endpoints: Vec<String>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(move || dynamo_fpm::FpmEventRelay::progress_only(endpoint.inner, zmq_endpoints))
            .map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Shut down the relay task.
    fn shutdown(&self) {
        self.inner.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Direct publisher: TRT-LLM adapter -> event plane (no ZMQ hop)
// ---------------------------------------------------------------------------

/// Direct Forward Pass Metrics publisher for in-process producers such as
/// the TRT-LLM adapter. The underlying Rust `FpmDirectPublisher` owns per-DP
/// serialization tasks (each with its own 1s idle heartbeat timer) and a
/// single event-plane publisher task. Python callers do not need to manage
/// heartbeat — the Rust side emits a zeroed snapshot when no data arrives
/// for `IDLE_HEARTBEAT_INTERVAL` (matches vLLM's `HEARTBEAT_INTERVAL = 1.0`),
/// until `disable_idle_heartbeat` is called.
#[pyclass]
pub(crate) struct FpmDirectPublisher {
    // Owns the CancellationToken that drives Drop-based shutdown of all
    // per-rank serialization tasks and the event-plane publisher task. Held
    // by reference only — keep the field non-underscored so a future cleanup
    // pass does not delete it as "dead", which would leak every spawned task.
    inner: dynamo_fpm::FpmDirectPublisher,
    publishers: Vec<FpmPublisher>,
}

#[pymethods]
impl FpmDirectPublisher {
    /// Construct a publisher that owns `dp_size` per-DP-rank channels.
    ///
    /// Args:
    ///     endpoint: Dynamo component endpoint (provides runtime + discovery).
    ///     worker_id: Unique worker identifier stamped on every emitted FPM.
    ///     dp_size: Number of DP ranks to allocate handles for; use 1 when
    ///         attention DP is disabled.
    #[new]
    #[pyo3(signature = (endpoint, worker_id, dp_size=1))]
    fn new(py: Python<'_>, endpoint: Endpoint, worker_id: String, dp_size: u32) -> PyResult<Self> {
        let rt = endpoint.inner.component().drt().runtime().secondary();
        // Don't hold the GIL while blocking on the runtime; its tasks may need it.
        let (inner, publishers) = py
            .detach(move || {
                rt.block_on(dynamo_fpm::FpmDirectPublisher::new(
                    endpoint.inner,
                    worker_id,
                    dp_size,
                ))
            })
            .map_err(to_pyerr)?;
        Ok(Self { inner, publishers })
    }

    /// Publish one iteration's FPM snapshot for the given DP rank.
    ///
    /// All parameters are keyword-only on the Python side — adjacent ints
    /// with similar units (`scheduled_*` vs `queued_*`, `*_prefill_*` vs
    /// `*_decode_*`) cannot be distinguished by the type system, so a
    /// transposition would silently corrupt every published snapshot.
    /// Forcing kwargs at the boundary is a zero-cost guard.
    ///
    /// Variance fields (`var_prefill_length`, `var_decode_kv_tokens`,
    /// `var_queued_prefill_length`, `var_queued_decode_kv_tokens`) are
    /// defaulted to 0.0 per the MVP scope — the active planner does not
    /// consume them on origin/main. A follow-up PR can add Welford-based
    /// variance computation in TRT-LLM's PyExecutor and a new overload here.
    ///
    /// `iteration_id` is the id of the engine iteration that the snapshot
    /// reports, for an engine that numbers them: the snapshots of one
    /// iteration from the DP ranks of a worker carry the same id.
    #[pyo3(signature = (
        *,
        dp_rank,
        scheduled_num_prefill_requests,
        scheduled_sum_prefill_tokens,
        scheduled_sum_prefill_kv_tokens,
        scheduled_num_decode_requests,
        scheduled_sum_decode_kv_tokens,
        queued_num_prefill_requests,
        queued_sum_prefill_tokens,
        queued_num_decode_requests,
        queued_sum_decode_kv_tokens,
        wall_time_secs,
        iteration_id=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        dp_rank: u32,
        scheduled_num_prefill_requests: u32,
        scheduled_sum_prefill_tokens: u64,
        scheduled_sum_prefill_kv_tokens: u64,
        scheduled_num_decode_requests: u32,
        scheduled_sum_decode_kv_tokens: u64,
        queued_num_prefill_requests: u32,
        queued_sum_prefill_tokens: u64,
        queued_num_decode_requests: u32,
        queued_sum_decode_kv_tokens: u64,
        wall_time_secs: f64,
        iteration_id: Option<u64>,
    ) -> PyResult<()> {
        let idx = dp_rank as usize;
        if idx >= self.publishers.len() {
            return Err(PyRuntimeError::new_err(format!(
                "dp_rank {dp_rank} out of range; FpmDirectPublisher was constructed with dp_size={}",
                self.publishers.len()
            )));
        }
        let snapshot = ForwardPassSnapshot {
            num_prefill_requests: scheduled_num_prefill_requests,
            sum_prefill_tokens: scheduled_sum_prefill_tokens,
            var_prefill_length: 0.0,
            sum_prefill_kv_tokens: scheduled_sum_prefill_kv_tokens,
            num_decode_requests: scheduled_num_decode_requests,
            sum_decode_kv_tokens: scheduled_sum_decode_kv_tokens,
            var_decode_kv_tokens: 0.0,
            num_queued_prefill: queued_num_prefill_requests,
            sum_queued_prefill_tokens: queued_sum_prefill_tokens,
            var_queued_prefill_length: 0.0,
            num_queued_decode: queued_num_decode_requests,
            sum_queued_decode_kv_tokens: queued_sum_decode_kv_tokens,
            var_queued_decode_kv_tokens: 0.0,
            wall_time_secs,
            ..Default::default()
        };
        self.publishers[idx]
            .publish_with_iteration_id(snapshot, iteration_id)
            .map_err(to_pyerr)
    }

    /// Leave the 1s idle heartbeats to an engine that reports its own idle
    /// state. A rank keeps them while `publish` is called for its peers and
    /// not for it.
    fn disable_idle_heartbeat(&self) {
        self.inner.disable_idle_heartbeat();
    }

    /// Shut down the publisher and its per-rank serialization tasks.
    fn shutdown(&self) {
        self.inner.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Helpers: partial msgpack decode
// ---------------------------------------------------------------------------

/// Extract `(worker_id, dp_rank)` and the `iteration_id` from a
/// msgspec-encoded `ForwardPassMetrics`.
///
/// msgspec.Struct (without `array_like=True`) encodes as a msgpack **map**:
///   `{"version": 1, "worker_id": "...", "dp_rank": 0, ...}`
///
/// We iterate through the map entries, read these three keys, and skip all
/// other values. An entry that cannot be read ends the scan: the result is
/// `None` unless "worker_id" and "dp_rank" came before it. The iteration id
/// is `None` for a frame without the key, with nil, or with a value that is
/// not a `u64`.
fn extract_fpm_key(data: &[u8]) -> Option<((String, i64), Option<u64>)> {
    use rmp::decode::{read_int, read_map_len};

    let mut cursor = std::io::Cursor::new(data);

    let map_len = read_map_len(&mut cursor).ok()?;

    let mut worker_id: Option<String> = None;
    let mut dp_rank: Option<i64> = None;
    let mut iteration_id: Option<u64> = None;

    for _ in 0..map_len {
        // Read key (always a string in msgspec map encoding)
        let Some(key) = read_msgpack_str(&mut cursor) else {
            break;
        };

        match key {
            "worker_id" => {
                let Some(value) = read_msgpack_str(&mut cursor) else {
                    break;
                };
                worker_id = Some(value.to_owned());
            }
            "dp_rank" => {
                let Ok(value) = read_int(&mut cursor) else {
                    break;
                };
                dp_rank = Some(value);
            }
            "iteration_id" => {
                let value_at = cursor.position();
                iteration_id = read_int(&mut cursor).ok();
                if iteration_id.is_none() {
                    cursor.set_position(value_at);
                    if skip_msgpack_value(&mut cursor, MSGPACK_SKIP_DEPTH).is_none() {
                        break;
                    }
                }
            }
            _ => {
                if skip_msgpack_value(&mut cursor, MSGPACK_SKIP_DEPTH).is_none() {
                    break;
                }
            }
        }
    }

    Some(((worker_id?, dp_rank?), iteration_id))
}

// ---------------------------------------------------------------------------
// Subscriber: event plane -> consumer
// ---------------------------------------------------------------------------

/// Subscriber for ForwardPassMetrics from the event plane.
///
/// Auto-discovers engine publishers via the discovery plane (K8s CRD / etcd / file).
///
/// Two mutually exclusive usage modes:
///
/// 1. **recv mode** (default): call `recv()` to pull individual messages.
/// 2. **tracking mode**: call `start_tracking()` once, then poll `get_recent_stats()`
///    to retrieve the latest FPM bytes keyed by `(worker_id, dp_rank)`.
///
/// Lifecycle, model cards, and rank samples share one worker entry, so registration,
/// removal, event writes, and snapshots never acquire multiple map locks.
#[pyclass]
pub(crate) struct FpmEventSubscriber {
    endpoint: RuntimeEndpoint,
    cancel: CancellationToken,
    recv_started: Arc<AtomicBool>,
    rx: Arc<std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>>>>,
    tracking_started: Arc<AtomicBool>,
    workers: Arc<DashMap<String, WorkerFpm>>,
    max_age: SharedMaxAge,
}

#[derive(Default)]
struct WorkerModelCards {
    cards: HashMap<ModelCardInstanceId, IndexedModelCard>,
    card_ids: Vec<ModelCardInstanceId>,
    base_card_id: Option<ModelCardInstanceId>,
}

struct IndexedModelCard {
    card: String,
    index: usize,
    expected: Option<ExpectedFpm>,
}

/// The FPM that a worker id carrying a model card is expected to relay.
#[derive(Debug, PartialEq, Eq)]
struct ExpectedFpm {
    dp_ranks: Range<u32>,
    /// The card marks its process as one that may relay no FPM, because a
    /// sibling relays the shared engine's FPM. Such a worker id is not missing
    /// FPM until it relays a frame. Siblings can share one worker id
    /// (Kubernetes discovery derives it from the pod), and then the stored card
    /// is whichever sibling registered last, so the flag cannot mean that
    /// frames under this id are unexpected.
    may_be_absent: bool,
}

fn expected_fpm(card: &str) -> anyhow::Result<ExpectedFpm> {
    let mut card: serde_json::Map<String, serde_json::Value> = serde_json::from_str(card)?;
    let config: ModelRuntimeConfig = match card.get_mut("runtime_config") {
        Some(config) => serde_json::from_value(config.take())?,
        None => ModelRuntimeConfig::default(),
    };
    let dp_ranks = config
        .data_parallel_rank_range()
        .map_err(anyhow::Error::msg)?;
    // A malformed flag must not cost the worker its DP ranks: ignore it.
    let may_be_absent = match config.get_engine_specific::<bool>(dynamo_fpm::FPM_PUBLISHER_KEY) {
        Ok(publisher) => publisher == Some(false),
        Err(error) => {
            tracing::warn!(key = dynamo_fpm::FPM_PUBLISHER_KEY, error = %error,
                "FPM tracker: ignoring a non-boolean model-card value");
            false
        }
    };
    Ok(ExpectedFpm {
        dp_ranks,
        may_be_absent,
    })
}

impl WorkerModelCards {
    fn insert(&mut self, card_id: ModelCardInstanceId, card: String) {
        let expected = match expected_fpm(&card) {
            Ok(expected) => Some(expected),
            Err(error) => {
                tracing::warn!(worker_id = card_id.instance_id, error = %error,
                    "FPM tracker: invalid model-card runtime configuration");
                None
            }
        };
        if let Some(existing) = self.cards.get_mut(&card_id) {
            existing.card = card;
            existing.expected = expected;
            return;
        }

        if card_id.model_suffix.is_none() {
            self.base_card_id = Some(card_id.clone());
        }
        let index = self.card_ids.len();
        self.card_ids.push(card_id.clone());
        self.cards.insert(
            card_id,
            IndexedModelCard {
                card,
                index,
                expected,
            },
        );
    }

    fn remove(&mut self, card_id: &ModelCardInstanceId) {
        let Some(removed) = self.cards.remove(card_id) else {
            return;
        };

        let last_id = self
            .card_ids
            .pop()
            .expect("the card index must contain every stored card");
        if removed.index < self.card_ids.len() {
            self.card_ids[removed.index] = last_id.clone();
            self.cards
                .get_mut(&last_id)
                .expect("the swapped card must remain stored")
                .index = removed.index;
        }

        if self.base_card_id.as_ref() == Some(card_id) {
            self.base_card_id = None;
        }
    }

    fn selected_card(&self) -> Option<&str> {
        self.selected_entry().map(|entry| entry.card.as_str())
    }

    fn selected_ranks(&self) -> Option<&Range<u32>> {
        Some(&self.selected_entry()?.expected.as_ref()?.dp_ranks)
    }

    fn selected_fpm_may_be_absent(&self) -> bool {
        self.selected_entry()
            .and_then(|entry| entry.expected.as_ref())
            .is_some_and(|expected| expected.may_be_absent)
    }

    fn selected_entry(&self) -> Option<&IndexedModelCard> {
        let card_id = self
            .base_card_id
            .as_ref()
            .or_else(|| self.card_ids.first())?;
        self.cards.get(card_id)
    }

    fn is_empty(&self) -> bool {
        self.card_ids.is_empty()
    }
}

fn insert_worker_model_card(
    workers: &DashMap<String, WorkerFpm>,
    worker_id: String,
    card_id: ModelCardInstanceId,
    card: String,
) {
    let mut worker = workers.entry(worker_id).or_default();
    worker.activate(Instant::now());
    let previous = worker.model_cards.selected_ranks().cloned();
    worker.model_cards.insert(card_id, card);
    worker.reconcile_ranks(previous);
}

fn update_worker_model_card_taints(
    workers: &DashMap<String, WorkerFpm>,
    update: &ModelTaintsUpdate,
) -> anyhow::Result<bool> {
    let worker_id = update.id.instance_id.to_string();
    let Some(mut worker) = workers.get_mut(&worker_id) else {
        return Ok(false);
    };
    let Some(indexed) = worker.model_cards.cards.get_mut(&update.id) else {
        return Ok(false);
    };
    let mut card: serde_json::Value = serde_json::from_str(&indexed.card)?;
    let runtime_config = card
        .get_mut("runtime_config")
        .and_then(serde_json::Value::as_object_mut)
        .ok_or_else(|| anyhow::anyhow!("model card is missing runtime_config"))?;
    let taints = serde_json::Value::Array(
        update
            .taints
            .iter()
            .cloned()
            .map(serde_json::Value::String)
            .collect(),
    );
    if runtime_config.get("taints") == Some(&taints) {
        return Ok(false);
    }
    runtime_config.insert("taints".to_string(), taints);
    indexed.card = serde_json::to_string(&card)?;
    Ok(true)
}

fn remove_worker_model_card(
    workers: &DashMap<String, WorkerFpm>,
    worker_id: &str,
    card_id: &ModelCardInstanceId,
) -> bool {
    let mut worker = workers.entry(worker_id.to_string()).or_default();
    let previous = worker.model_cards.selected_ranks().cloned();
    worker.model_cards.remove(card_id);
    if !worker.model_cards.is_empty() {
        worker.reconcile_ranks(previous);
        return true;
    }
    worker.remove(Instant::now());
    false
}

#[pymethods]
impl FpmEventSubscriber {
    /// Create a subscriber that auto-discovers FPM publishers.
    ///
    /// No background tasks are started until `recv()` or `start_tracking()` is called.
    ///
    /// Args:
    ///     endpoint: Dynamo component endpoint (provides runtime + discovery).
    #[new]
    #[pyo3(signature = (endpoint,))]
    fn new(endpoint: Endpoint) -> PyResult<Self> {
        Ok(Self {
            endpoint: endpoint.inner,
            cancel: CancellationToken::new(),
            recv_started: Arc::new(AtomicBool::new(false)),
            rx: Arc::new(std::sync::Mutex::new(None)),
            tracking_started: Arc::new(AtomicBool::new(false)),
            workers: Arc::new(DashMap::new()),
            max_age: SharedMaxAge::new(DEFAULT_FPM_MAX_AGE),
        })
    }

    /// Blocking receive of next message bytes. Releases the GIL while waiting.
    ///
    /// On the first call a background subscriber task is spawned (recv mode).
    /// Cannot be used after `start_tracking()`.
    ///
    /// Returns the raw msgspec payload, or None if the stream is closed.
    fn recv(&self, py: Python) -> PyResult<Option<Vec<u8>>> {
        if self.tracking_started.load(Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err(
                "Cannot call recv() after start_tracking()",
            ));
        }

        // Lazily start the recv-mode subscriber task on the first call.
        if !self.recv_started.swap(true, Ordering::SeqCst) {
            let endpoint = self.endpoint.clone();
            let cancel = self.cancel.clone();
            let (tx, rx_new) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();

            {
                let mut guard = self.rx.lock().map_err(|e| to_pyerr(format!("{e}")))?;
                *guard = Some(rx_new);
            }

            let rt = endpoint.component().drt().runtime().secondary();
            rt.spawn(async move {
                let mut subscriber = match EventSubscriber::for_endpoint(&endpoint, FPM_TOPIC).await
                {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::error!("FPM subscriber (recv): failed to create: {e}");
                        return;
                    }
                };

                tracing::info!("FPM subscriber (recv): listening for forward-pass-metrics events");

                loop {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            tracing::info!("FPM subscriber (recv): shutting down");
                            break;
                        }
                        event = subscriber.next() => {
                            match event {
                                Some(Ok(envelope)) => {
                                    if tx.send(envelope.payload.to_vec()).is_err() {
                                        tracing::info!(
                                            "FPM subscriber (recv): receiver dropped, exiting"
                                        );
                                        break;
                                    }
                                }
                                Some(Err(e)) => {
                                    tracing::warn!("FPM subscriber (recv): event error: {e}");
                                }
                                None => {
                                    tracing::info!("FPM subscriber (recv): stream ended");
                                    break;
                                }
                            }
                        }
                    }
                }
            });
        }

        let rx = self.rx.clone();
        py.detach(move || {
            let mut guard = rx
                .lock()
                .map_err(|e| to_pyerr(format!("lock poisoned: {e}")))?;
            match guard.as_mut() {
                Some(rx) => Ok(rx.blocking_recv()),
                None => Ok(None),
            }
        })
    }

    /// Track samples and discovery state with a freshness and cleanup window.
    /// Legacy snapshots retain samples until worker removal; health snapshots filter by age.
    /// `set_max_age` changes the window later.
    #[pyo3(signature = (max_age_seconds = DEFAULT_FPM_MAX_AGE.as_secs_f64()))]
    fn start_tracking(&mut self, max_age_seconds: f64) -> PyResult<()> {
        let max_age = parse_max_age(max_age_seconds)?;
        if self.recv_started.load(Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err(
                "Cannot call start_tracking() after recv()",
            ));
        }
        if self.tracking_started.swap(true, Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err("Tracking already started"));
        }

        let endpoint = self.endpoint.clone();
        let rt = endpoint.component().drt().runtime().secondary();
        let cancel = self.cancel.clone();
        self.max_age.set(max_age);
        let max_age = self.max_age.clone();
        let workers = self.workers.clone();

        rt.spawn({
            let cancel = cancel.clone();
            let endpoint = endpoint.clone();
            let workers = workers.clone();
            async move {
                let mut subscriber =
                    match EventSubscriber::for_endpoint(&endpoint, FPM_TOPIC).await {
                        Ok(s) => s,
                        Err(e) => {
                            tracing::error!("FPM tracker: failed to create subscriber: {e}");
                            return;
                        }
                    };

                tracing::info!("FPM tracker: listening for forward-pass-metrics events");
                let mut cleanup_tick = tokio::time::interval(FPM_CLEANUP_INTERVAL);
                cleanup_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

                loop {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            tracing::info!("FPM tracker: shutting down event task");
                            break;
                        }
                        _ = cleanup_tick.tick() => {
                            prune_inactive_workers(&workers, Instant::now(), max_age.get());
                        }
                        event = subscriber.next() => {
                            match event {
                                Some(Ok(envelope)) => {
                                    let payload = envelope.payload.to_vec();
                                    if let Some((key, iteration_id)) = extract_fpm_key(&payload) {
                                        record_fpm(
                                            &workers,
                                            key,
                                            iteration_id,
                                            payload,
                                            Instant::now(),
                                        );
                                    } else {
                                        tracing::warn!(
                                            "FPM tracker: failed to extract key from payload ({} bytes)",
                                            envelope.payload.len()
                                        );
                                    }
                                }
                                Some(Err(e)) => {
                                    tracing::warn!("FPM tracker: event error: {e}");
                                }
                                None => {
                                    tracing::info!("FPM tracker: event stream ended");
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });

        rt.spawn({
            let cancel = cancel.clone();
            let endpoint = endpoint.clone();
            async move {
                let discovery = endpoint.component().drt().discovery();
                let endpoint_id = endpoint.id();
                let query = DiscoveryQuery::EndpointModels {
                    namespace: endpoint_id.namespace,
                    component: endpoint_id.component,
                    endpoint: endpoint_id.name,
                };

                let stream = match discovery.list_and_watch(query, Some(cancel.clone())).await {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::error!("FPM tracker: failed to create discovery watch: {e}");
                        return;
                    }
                };

                tracing::info!("FPM tracker: watching MDC discovery for engine lifecycle");

                let mut stream = stream;
                loop {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            tracing::info!("FPM tracker: shutting down discovery task");
                            break;
                        }
                        event = stream.next() => {
                            match event {
                                Some(Ok(DiscoveryEvent::Added(instance))) => {
                                    let wid = instance.instance_id().to_string();
                                    // Capture the full card JSON so connectors can build WorkerInfo
                                    // from runtime_config / display_name / kv_cache_block_size / etc.
                                    // without the subscriber having to know which fields matter.
                                    if let DiscoveryInstance::Model { ref card_json, .. } = instance {
                                        match serde_json::to_string(card_json) {
                                            Ok(s) => {
                                                let DiscoveryInstanceId::Model(card_id) = instance.id() else {
                                                    unreachable!("model instance must have a model identity");
                                                };
                                                insert_worker_model_card(
                                                    &workers,
                                                    wid.clone(),
                                                    card_id,
                                                    s,
                                                );
                                            }
                                            Err(e) => {
                                                tracing::warn!(
                                                    "FPM tracker: failed to serialize card_json for {wid}: {e}"
                                                );
                                            }
                                        }
                                    }
                                    tracing::debug!(worker_id = %wid, "FPM tracker: model card added");
                                }
                                Some(Ok(DiscoveryEvent::ModelTaintsUpdated(update))) => {
                                    match update_worker_model_card_taints(&workers, &update) {
                                        Ok(true) => tracing::debug!(
                                            instance_id = update.id.instance_id,
                                            "FPM tracker: model-card taints updated"
                                        ),
                                        Ok(false) => tracing::debug!(
                                            instance_id = update.id.instance_id,
                                            "FPM tracker: ignored unknown or duplicate taint update"
                                        ),
                                        Err(error) => tracing::warn!(
                                            instance_id = update.id.instance_id,
                                            %error,
                                            "FPM tracker: failed to update model-card taints"
                                        ),
                                    }
                                }
                                Some(Ok(DiscoveryEvent::Removed(id))) => {
                                    let DiscoveryInstanceId::Model(card_id) = id else {
                                        tracing::warn!(
                                            "FPM tracker: endpoint model watch returned non-model removal"
                                        );
                                        continue;
                                    };
                                    let removed_id = card_id.instance_id.to_string();
                                    if remove_worker_model_card(&workers, &removed_id, &card_id) {
                                        tracing::debug!(
                                            "FPM tracker: model card removed for worker {removed_id}; \
                                             other cards remain"
                                        );
                                        continue;
                                    }

                                    tracing::debug!(worker_id = %removed_id, "FPM tracker: worker removed");
                                }
                                Some(Ok(DiscoveryEvent::Resync(_))) => {}
                                Some(Err(e)) => {
                                    tracing::warn!("FPM tracker: discovery error: {e}");
                                }
                                None => {
                                    tracing::info!("FPM tracker: discovery stream ended");
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });

        Ok(())
    }

    /// Latest samples for active workers, without age filtering (legacy API).
    /// The DP ranks of a worker are not aligned to one iteration here;
    /// `get_recent_stats_with_health` returns that view.
    fn get_recent_stats(&self) -> PyResult<FpmSnapshot> {
        if !self.tracking_started.load(Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err(
                "start_tracking() has not been called",
            ));
        }
        let mut snapshot = HashMap::new();
        for worker in self.workers.iter() {
            if matches!(worker.lifecycle, FpmWorkerLifecycle::Active { .. }) {
                for (&rank, sample) in &worker.ranks {
                    snapshot.insert((worker.key().clone(), rank), sample.latest.payload.clone());
                }
            }
        }
        Ok(snapshot)
    }

    /// Freshness uses local receive time, including idle heartbeats. When the DP
    /// ranks of a worker last reported different iteration ids, the snapshot holds
    /// the newest iteration that every rank still holds, and the latest frame of
    /// each rank when there is none.
    fn get_recent_stats_with_health(&self) -> PyResult<FpmHealthSnapshot> {
        if !self.tracking_started.load(Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err(
                "start_tracking() has not been called",
            ));
        }
        Ok(fresh_fpm_snapshot(
            &self.workers,
            Instant::now(),
            self.max_age.get(),
        ))
    }

    /// Change the freshness and cleanup window after `start_tracking`, which sets
    /// it from its own `max_age_seconds` and so replaces a value set earlier.
    /// Tracked samples are kept; reads and the next cleanup use the new age.
    #[pyo3(signature = (max_age_seconds,))]
    fn set_max_age(&self, max_age_seconds: f64) -> PyResult<()> {
        self.max_age.set(parse_max_age(max_age_seconds)?);
        Ok(())
    }

    /// Selected model deployment cards for active workers, as serialized JSON.
    fn get_model_cards(&self) -> PyResult<HashMap<String, String>> {
        if !self.tracking_started.load(Ordering::SeqCst) {
            return Err(PyRuntimeError::new_err(
                "start_tracking() has not been called",
            ));
        }
        Ok(self
            .workers
            .iter()
            .filter(|worker| matches!(worker.lifecycle, FpmWorkerLifecycle::Active { .. }))
            .filter_map(|worker| {
                worker
                    .model_cards
                    .selected_card()
                    .map(|card| (worker.key().clone(), card.to_string()))
            })
            .collect())
    }

    /// Shut down the subscriber (all background tasks).
    fn shutdown(&self) {
        self.cancel.cancel();
    }
}

impl Drop for FpmEventSubscriber {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_max_age_reaches_a_captured_clone() {
        let max_age = SharedMaxAge::new(Duration::from_secs(10));
        // What the tracking task captures when it starts.
        let captured = max_age.clone();
        let workers = DashMap::new();
        let now = Instant::now();
        record_fpm(&workers, ("worker".to_string(), 0), None, vec![1], now);
        let later = now + Duration::from_secs(5);
        prune_inactive_workers(&workers, later, captured.get());
        assert!(workers.contains_key("worker"));
        assert_eq!(
            fresh_fpm_snapshot(&workers, later, max_age.get()).unjoined_worker_ids,
            vec!["worker".to_string()]
        );

        max_age.set(Duration::from_secs(2));
        assert_eq!(captured.get(), Duration::from_secs(2));
        assert!(
            fresh_fpm_snapshot(&workers, later, max_age.get())
                .unjoined_worker_ids
                .is_empty()
        );
        prune_inactive_workers(&workers, later, captured.get());
        assert!(!workers.contains_key("worker"));
    }

    #[test]
    fn max_age_rejects_non_positive_and_non_finite() {
        // The pure parser: a PyErr in the test binary would need libpython,
        // which the extension-module build does not link.
        assert_eq!(max_age_from_secs(1.5), Some(Duration::from_millis(1500)));
        assert_eq!(max_age_from_secs(0.0), None);
        assert_eq!(max_age_from_secs(-1.0), None);
        assert_eq!(max_age_from_secs(f64::NAN), None);
        assert_eq!(max_age_from_secs(f64::INFINITY), None);
    }

    fn active_worker(ranks: Range<u32>, now: Instant) -> WorkerFpm {
        let mut worker = WorkerFpm::default();
        worker.activate(now);
        worker.model_cards.insert(
            card_id(42, None),
            serde_json::json!({
                "runtime_config": {
                    "data_parallel_start_rank": ranks.start,
                    "data_parallel_size": ranks.len(),
                }
            })
            .to_string(),
        );
        worker
    }

    #[test]
    fn re_registration_discards_prior_lifecycle_samples() {
        let workers = DashMap::new();
        let now = Instant::now();
        workers.insert("worker".to_string(), active_worker(0..2, now));
        record_fpm(&workers, ("worker".to_string(), 0), None, vec![1], now);
        workers.get_mut("worker").unwrap().remove(now);
        let registered_at = now + Duration::from_secs(1);
        workers.get_mut("worker").unwrap().activate(registered_at);
        // A write captured before registration cannot repopulate the new epoch.
        record_fpm(&workers, ("worker".to_string(), 1), None, vec![2], now);
        let health = fresh_fpm_snapshot(&workers, registered_at, Duration::from_secs(2));
        assert!(health.snapshot.is_empty());
        assert_eq!(health.missing_rank_count, 2);
        record_fpm(
            &workers,
            ("worker".to_string(), 0),
            None,
            vec![3],
            registered_at,
        );
        workers
            .get_mut("worker")
            .unwrap()
            .activate(registered_at + Duration::from_secs(1));
        assert_eq!(
            workers.get("worker").unwrap().ranks[&0].latest.payload,
            vec![3]
        );
    }

    #[test]
    fn stale_samples_are_missing_until_a_fresh_idle_heartbeat() {
        let workers = DashMap::new();
        let now = Instant::now();
        workers.insert("worker".to_string(), active_worker(0..1, now));
        record_fpm(&workers, ("worker".to_string(), 0), None, vec![0], now);
        let later = now + Duration::from_secs(2);
        let health = fresh_fpm_snapshot(&workers, later, Duration::from_secs(1));
        assert!(health.snapshot.is_empty());
        assert_eq!(health.stale_rank_count, 1);
        assert_eq!(health.missing_rank_count, 1);
        assert_eq!(workers.get("worker").unwrap().ranks.len(), 1);
        record_fpm(&workers, ("worker".to_string(), 0), None, vec![0], later);
        let health = fresh_fpm_snapshot(&workers, later, Duration::from_secs(1));
        assert_eq!(health.snapshot.len(), 1);
        assert_eq!(health.stale_rank_count, 0);
        assert_eq!(health.missing_rank_count, 0);
    }

    #[test]
    fn partial_dp_pool_reports_missing_ranks_and_unknown_publishers() {
        let workers = DashMap::new();
        let now = Instant::now();
        workers.insert("worker".to_string(), active_worker(4..6, now));
        workers.insert("silent".to_string(), active_worker(0..1, now));
        record_fpm(&workers, ("worker".to_string(), 4), None, vec![1], now);
        record_fpm(&workers, ("orphan".to_string(), 0), None, vec![2], now);
        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert_eq!(health.snapshot.len(), 1);
        assert_eq!(health.missing_rank_count, 2);
        assert_eq!(health.unjoined_worker_ids, ["orphan"]);
        for (worker, rank) in [("worker", 5), ("silent", 0)] {
            record_fpm(&workers, (worker.to_string(), rank), None, vec![3], now);
        }
        assert_eq!(
            fresh_fpm_snapshot(&workers, now, Duration::from_secs(1)).missing_rank_count,
            0
        );
    }

    /// A frame as far as the tracker reads it:
    /// `{"worker_id": "worker", "dp_rank": <rank>, "iteration_id": <id or nil>}`.
    fn frame(rank: i64, iteration_id: Option<u64>) -> Vec<u8> {
        let mut payload = Vec::new();
        rmp::encode::write_map_len(&mut payload, 3).unwrap();
        rmp::encode::write_str(&mut payload, "worker_id").unwrap();
        rmp::encode::write_str(&mut payload, "worker").unwrap();
        rmp::encode::write_str(&mut payload, "dp_rank").unwrap();
        rmp::encode::write_sint(&mut payload, rank).unwrap();
        rmp::encode::write_str(&mut payload, "iteration_id").unwrap();
        match iteration_id {
            Some(id) => drop(rmp::encode::write_uint(&mut payload, id).unwrap()),
            None => rmp::encode::write_nil(&mut payload).unwrap(),
        }
        payload
    }

    /// The frames that one rank reported: `(seconds after start, iteration id)`.
    type Reports<'a> = &'a [(u64, Option<u64>)];

    /// The iteration ids that a snapshot shows for a worker after each of
    /// its ranks reported its frames.
    fn snapshot_iterations<const N: usize>(reports: [Reports; N]) -> [Option<u64>; N] {
        let workers = DashMap::new();
        let start = Instant::now();
        workers.insert("worker".to_string(), active_worker(0..N as u32, start));
        let mut read_at = start;
        for (rank, reports) in (0..).zip(reports) {
            for &(seconds, iteration_id) in reports {
                let received_at = start + Duration::from_secs(seconds);
                read_at = read_at.max(received_at);
                let payload = frame(rank, iteration_id);
                let (key, iteration_id) = extract_fpm_key(&payload).unwrap();
                record_fpm(&workers, key, iteration_id, payload, received_at);
            }
        }
        let health = fresh_fpm_snapshot(&workers, read_at, Duration::from_secs(10));
        std::array::from_fn(|rank| {
            let payload = &health.snapshot[&("worker".to_string(), rank as i64)];
            extract_fpm_key(payload).unwrap().1
        })
    }

    #[test]
    fn snapshot_shows_the_newest_iteration_that_every_rank_reported() {
        // Rank 0 reported as many iterations as the tracker keeps. Rank 1 is
        // behind by all but one of them, then by fewer, then by none.
        let newest = ITERATION_HISTORY as u64;
        let rank0: Vec<_> = (1..=newest).map(|id| (0, Some(id))).collect();
        for newest_of_rank1 in 1..=newest {
            let rank1: Vec<_> = (1..=newest_of_rank1).map(|id| (0, Some(id))).collect();
            assert_eq!(
                snapshot_iterations([&rank0, &rank1]),
                [Some(newest_of_rank1); 2]
            );
        }
    }

    #[test]
    fn snapshot_shows_latest_frames_without_a_usable_common_iteration() {
        let beyond_history: Vec<_> = (0..=ITERATION_HISTORY as u64)
            .map(|id| (0, Some(id)))
            .collect();
        let cases: [[Reports; 2]; 6] = [
            // The latest frame of a rank has no id.
            [&[(0, Some(7)), (0, Some(8))], &[(0, Some(7)), (0, None)]],
            // A frame without an id came after the common iteration.
            [&[(0, Some(7)), (0, None), (0, Some(8))], &[(0, Some(7))]],
            // An iteration that one rank reported before its heartbeat and
            // the other after its own, as an engine that delivers its last
            // iterations late does.
            [
                &[(0, Some(7)), (0, Some(8)), (0, None), (0, Some(9))],
                &[(0, Some(7)), (0, None), (0, Some(8))],
            ],
            // The ranks share no id.
            [&[(0, Some(1)), (0, Some(2))], &[(0, Some(5)), (0, Some(6))]],
            // A frame of the common iteration is past the freshness window.
            [&[(0, Some(7)), (11, Some(8))], &[(11, Some(7))]],
            // Rank 0 no longer holds the common iteration.
            [&beyond_history, &[(0, Some(0))]],
        ];
        for reports in cases {
            let latest = reports.map(|reports| reports.last().unwrap().1);
            assert_eq!(snapshot_iterations(reports), latest);
        }
    }

    #[test]
    fn snapshot_steps_back_only_through_rising_ids() {
        // Iterations that arrive after a heartbeat align among themselves.
        assert_eq!(
            snapshot_iterations([
                &[
                    (0, Some(7)),
                    (0, None),
                    (0, Some(8)),
                    (0, Some(9)),
                    (0, Some(10))
                ],
                &[(0, Some(7)), (0, None), (0, Some(8)), (0, Some(9))],
            ]),
            [Some(9); 2]
        );
        // Three ranks, each at another iteration.
        assert_eq!(
            snapshot_iterations([
                &[(0, Some(5)), (0, Some(6)), (0, Some(7))],
                &[(0, Some(5)), (0, Some(6))],
                &[(0, Some(5)), (0, Some(6)), (0, Some(7)), (0, Some(8))],
            ]),
            [Some(6); 3]
        );
        // A counter that started again: rank 0's new iteration 3 is not paired
        // with the iteration 3 that rank 1 reported before, whichever rank the
        // search starts from.
        let held = |ids: &[u64]| {
            let mut frames = ids.iter().map(|&id| TrackedFpm {
                payload: Vec::new(),
                received_at: Instant::now(),
                iteration_id: Some(id),
            });
            let mut rank = RankFpm::new(frames.next().unwrap());
            frames.for_each(|frame| rank.push(frame));
            rank
        };
        let rank0 = held(&[3, 4, 5, 0, 1, 2, 3]);
        let rank1 = held(&[3, 4, 5, 0, 1, 2]);
        for ranks in [[(0, &rank0), (1, &rank1)], [(1, &rank1), (0, &rank0)]] {
            assert_eq!(common_iteration(&ranks, |_| true), Some(2));
        }
    }

    #[test]
    fn deeply_nested_frame_does_not_exhaust_the_stack() {
        // {"worker_id": "w", "dp_rank": 0, "x": [[[...]]], "iteration_id": 5}
        let mut payload = Vec::new();
        rmp::encode::write_map_len(&mut payload, 4).unwrap();
        rmp::encode::write_str(&mut payload, "worker_id").unwrap();
        rmp::encode::write_str(&mut payload, "w").unwrap();
        rmp::encode::write_str(&mut payload, "dp_rank").unwrap();
        rmp::encode::write_uint(&mut payload, 0).unwrap();
        rmp::encode::write_str(&mut payload, "x").unwrap();
        payload.extend_from_slice(&[0x91; 100_000]); // an array of one array of ...
        rmp::encode::write_nil(&mut payload).unwrap();
        rmp::encode::write_str(&mut payload, "iteration_id").unwrap();
        rmp::encode::write_uint(&mut payload, 5).unwrap();

        assert_eq!(
            extract_fpm_key(&payload),
            Some((("w".to_string(), 0), None))
        );
    }

    #[test]
    fn key_scan_reads_the_iteration_id_in_any_position() {
        let entry = |key: &str, value: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = Vec::new();
            rmp::encode::write_str(&mut bytes, key).unwrap();
            value(&mut bytes);
            bytes
        };
        let worker = entry("worker_id", &|b| {
            rmp::encode::write_str(b, "worker").unwrap();
        });
        let rank = entry("dp_rank", &|b| {
            rmp::encode::write_uint(b, 3).unwrap();
        });
        let id = entry("iteration_id", &|b| {
            rmp::encode::write_uint(b, 9).unwrap();
        });
        let nil = entry("iteration_id", &|b| {
            rmp::encode::write_nil(b).unwrap();
        });
        let text = entry("iteration_id", &|b| {
            rmp::encode::write_str(b, "9").unwrap();
        });
        let frame = |entries: &[&Vec<u8>]| {
            let mut payload = Vec::new();
            rmp::encode::write_map_len(&mut payload, entries.len() as u32).unwrap();
            for entry in entries {
                payload.extend_from_slice(entry);
            }
            payload
        };
        let key = ("worker".to_string(), 3);
        for (entries, iteration_id) in [
            (vec![&worker, &rank, &id], Some(9)),
            (vec![&id, &worker, &rank], Some(9)),
            (vec![&worker, &rank], None),
            // A value that is not a `u64` is stepped over.
            (vec![&nil, &worker, &rank], None),
            (vec![&worker, &text, &rank], None),
        ] {
            assert_eq!(
                extract_fpm_key(&frame(&entries)),
                Some((key.clone(), iteration_id))
            );
        }
        // An entry that cannot be read ends the scan.
        let cut = frame(&[&worker, &rank, &id]);
        assert_eq!(extract_fpm_key(&cut[..cut.len() - 1]), Some((key, None)));
        assert_eq!(extract_fpm_key(&cut[..worker.len() + 2]), None);
    }

    #[test]
    fn cleanup_reclaims_quiet_workers_without_storing_removed_samples() {
        let workers = DashMap::new();
        let now = Instant::now();
        let mut removed = WorkerFpm::default();
        removed.remove(now + Duration::from_millis(500));
        workers.insert("removed".to_string(), removed);
        record_fpm(&workers, ("removed".to_string(), 0), None, vec![0], now);
        assert_eq!(
            workers.get("removed").unwrap().lifecycle,
            FpmWorkerLifecycle::Removed {
                last_activity: now + Duration::from_millis(500)
            }
        );
        record_fpm(
            &workers,
            ("removed".to_string(), 0),
            None,
            vec![1],
            now + Duration::from_millis(750),
        );
        record_fpm(&workers, ("orphan".to_string(), 0), None, vec![2], now);
        assert!(workers.get("removed").unwrap().ranks.is_empty());
        prune_inactive_workers(
            &workers,
            now + Duration::from_millis(1600),
            Duration::from_secs(1),
        );
        assert!(workers.contains_key("removed"));
        assert!(!workers.contains_key("orphan"));
        prune_inactive_workers(
            &workers,
            now + Duration::from_secs(2),
            Duration::from_secs(1),
        );
        assert!(workers.is_empty());
    }

    #[test]
    fn expected_ranks_use_runtime_config_defaults_and_validation() {
        assert!(expected_fpm("[]").is_err());
        assert_eq!(expected_fpm("{}").unwrap().dp_ranks, 0..1);
        assert_eq!(
            expected_fpm(r#"{"runtime_config":{"unknown_future_field":true}}"#)
                .unwrap()
                .dp_ranks,
            0..1
        );
        assert_eq!(
            expected_fpm(
                r#"{"runtime_config":{"data_parallel_start_rank":4,"data_parallel_size":2}}"#
            )
            .unwrap()
            .dp_ranks,
            4..6
        );
        for invalid in [0, 4097] {
            assert!(
                expected_fpm(
                    &serde_json::json!({"runtime_config":{"data_parallel_size":invalid}})
                        .to_string()
                )
                .is_err()
            );
        }
        assert!(expected_fpm(r#"{"runtime_config":{"data_parallel_size":"bad"}}"#).is_err());
    }

    #[test]
    fn card_update_drops_obsolete_rank_and_preserves_valid_sample() {
        let workers = DashMap::new();
        let now = Instant::now();
        workers.insert("42".to_string(), active_worker(4..6, now));
        for rank in [4, 5] {
            record_fpm(&workers, ("42".to_string(), rank), None, vec![1], now);
        }
        insert_worker_model_card(
            &workers,
            "42".to_string(),
            card_id(42, None),
            serde_json::json!({
                "runtime_config": {"data_parallel_start_rank": 5, "data_parallel_size": 1}
            })
            .to_string(),
        );

        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert_eq!(
            health.snapshot,
            HashMap::from([(("42".to_string(), 5), vec![1])])
        );
        assert!(health.unjoined_worker_ids.is_empty());
        assert_eq!(health.missing_rank_count, 0);
    }

    #[test]
    fn gateway_siblings_that_do_not_publish_fpm_are_not_missing() {
        // One engine behind two gateway processes: child 0 relays the shared
        // schedulers' FPM under its own identity, child 1 marks its card as not
        // publishing. The pool is complete with one sample per engine rank.
        let workers = DashMap::new();
        let card = |publisher: Option<bool>| {
            let mut runtime_config = serde_json::json!({"data_parallel_size": 2});
            if let Some(publisher) = publisher {
                let mut runtime_data = serde_json::Map::new();
                runtime_data.insert(dynamo_fpm::FPM_PUBLISHER_KEY.to_string(), publisher.into());
                runtime_config["runtime_data"] = runtime_data.into();
            }
            serde_json::json!({ "runtime_config": runtime_config }).to_string()
        };
        insert_worker_model_card(&workers, "1".to_string(), card_id(1, None), card(None));
        insert_worker_model_card(
            &workers,
            "2".to_string(),
            card_id(2, None),
            card(Some(false)),
        );
        // After registration: a frame older than its worker's card is discarded.
        let now = Instant::now();
        for rank in 0..2 {
            record_fpm(&workers, ("1".to_string(), rank), None, vec![1], now);
        }

        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert_eq!(health.snapshot.len(), 2);
        assert!(health.unjoined_worker_ids.is_empty());
        assert_eq!(health.missing_rank_count, 0);

        assert!(!expected_fpm(&card(None)).unwrap().may_be_absent);
        assert!(!expected_fpm(&card(Some(true))).unwrap().may_be_absent);
        assert!(expected_fpm(&card(Some(false))).unwrap().may_be_absent);
        // A non-boolean flag is ignored: the ranks stay expected.
        for malformed in [
            serde_json::json!("false"),
            serde_json::Value::Null,
            serde_json::json!(0),
        ] {
            let mut runtime_data = serde_json::Map::new();
            runtime_data.insert(dynamo_fpm::FPM_PUBLISHER_KEY.to_string(), malformed);
            let card = serde_json::json!({"runtime_config": {
                "data_parallel_size": 2,
                "runtime_data": runtime_data,
            }})
            .to_string();
            let expected = expected_fpm(&card).unwrap();
            assert!(!expected.may_be_absent);
            assert_eq!(expected.dp_ranks, 0..2);
        }
    }

    #[test]
    fn gateway_siblings_sharing_one_worker_id_still_join_fpm() {
        // Kubernetes discovery gives every gateway process of a pod the same
        // worker id, so the stored card can be a non-relaying sibling's. The
        // frames child 0 relays under that id must still join, and a rank
        // that then goes quiet is missing.
        let workers = DashMap::new();
        let mut runtime_data = serde_json::Map::new();
        runtime_data.insert(dynamo_fpm::FPM_PUBLISHER_KEY.to_string(), false.into());
        let card = serde_json::json!({"runtime_config": {
            "data_parallel_size": 2,
            "runtime_data": runtime_data,
        }})
        .to_string();
        insert_worker_model_card(&workers, "1".to_string(), card_id(1, None), card);
        let now = Instant::now();

        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert!(health.snapshot.is_empty());
        assert_eq!(health.missing_rank_count, 0);

        record_fpm(&workers, ("1".to_string(), 0), None, vec![1], now);
        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert_eq!(
            health.snapshot,
            HashMap::from([(("1".to_string(), 0), vec![1])])
        );
        assert!(health.unjoined_worker_ids.is_empty());
        assert_eq!(health.missing_rank_count, 1);

        record_fpm(&workers, ("1".to_string(), 1), None, vec![2], now);
        let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
        assert_eq!(health.snapshot.len(), 2);
        assert_eq!(health.missing_rank_count, 0);
    }

    fn card_id(instance_id: u64, model_suffix: Option<&str>) -> ModelCardInstanceId {
        ModelCardInstanceId {
            namespace: "ns".to_string(),
            component: "worker".to_string(),
            endpoint: "generate".to_string(),
            instance_id,
            model_suffix: model_suffix.map(str::to_string),
        }
    }

    #[test]
    fn base_model_card_wins_over_lora_cards() {
        let mut cards = WorkerModelCards::default();
        cards.insert(card_id(42, Some("adapter-a")), "lora".to_string());
        cards.insert(card_id(42, None), "base".to_string());
        cards.insert(card_id(42, Some("adapter-b")), "lora-2".to_string());

        assert_eq!(cards.selected_card(), Some("base"));
    }

    #[test]
    fn removing_cards_keeps_worker_live_until_last_card() {
        let cards = DashMap::new();
        let base = card_id(42, None);
        let lora_a = card_id(42, Some("adapter-a"));
        let lora_b = card_id(42, Some("adapter-b"));
        insert_worker_model_card(&cards, "42".to_string(), base.clone(), "base".to_string());
        insert_worker_model_card(
            &cards,
            "42".to_string(),
            lora_a.clone(),
            "lora-a".to_string(),
        );
        insert_worker_model_card(
            &cards,
            "42".to_string(),
            lora_b.clone(),
            "lora-b".to_string(),
        );

        assert!(remove_worker_model_card(&cards, "42", &base));
        assert_eq!(
            cards.get("42").unwrap().model_cards.selected_card(),
            Some("lora-b")
        );

        assert!(remove_worker_model_card(&cards, "42", &lora_b));
        assert_eq!(
            cards.get("42").unwrap().model_cards.selected_card(),
            Some("lora-a")
        );
        assert!(matches!(
            cards.get("42").unwrap().lifecycle,
            FpmWorkerLifecycle::Active { .. }
        ));

        assert!(!remove_worker_model_card(&cards, "42", &lora_a));
        assert!(matches!(
            cards.get("42").unwrap().lifecycle,
            FpmWorkerLifecycle::Removed { .. }
        ));
    }

    #[test]
    fn scoped_taint_update_refreshes_retained_base_card() {
        let cards = DashMap::new();
        let id = card_id(42, None);
        insert_worker_model_card(
            &cards,
            "42".to_string(),
            id.clone(),
            serde_json::json!({"runtime_config": {"taints": ["old"]}}).to_string(),
        );

        assert!(
            update_worker_model_card_taints(
                &cards,
                &ModelTaintsUpdate {
                    id: id.clone(),
                    taints: vec!["blue".to_string(), "gpu".to_string()],
                },
            )
            .unwrap()
        );
        let card: serde_json::Value = serde_json::from_str(
            cards
                .get("42")
                .unwrap()
                .model_cards
                .selected_card()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            card["runtime_config"]["taints"],
            serde_json::json!(["blue", "gpu"])
        );

        assert!(
            !update_worker_model_card_taints(
                &cards,
                &ModelTaintsUpdate {
                    id: card_id(99, None),
                    taints: vec!["unknown".to_string()],
                },
            )
            .unwrap()
        );
        assert_eq!(cards.len(), 1);
    }
}
