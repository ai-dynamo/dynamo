// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{AsyncEngineContextProvider, ResponseStream};
use crate::error::{BackendError, DynamoError, ErrorType, match_error_chain};
use crate::pipeline::network::egress::route_span::{
    error_type_from_chain, get_route_trace_context, instrument_bidirectional_setup,
    record_route_error, record_route_span_start, wrap_route_span,
};
use crate::{
    component::{Client, DeviceType, Endpoint, Instance, RoutingInstances},
    discovery::EndpointInstanceId,
    dynamo_nvtx_request_range,
    engine::{AsyncEngine, AsyncEngineContext, Data},
    metrics::frontend_perf::{STAGE_DURATION_SECONDS, STAGE_ROUTE},
    pipeline::{
        AddressedPushRouter, AddressedRequest, Error, ManyIn, ManyOut, SingleIn, StreamingDispatch,
        error::{PipelineError, PipelineErrorExt},
    },
    protocols::{EndpointId, maybe_error::MaybeError},
    routing_policy::{
        InstanceSelector, ModeSelectors, OccupancyReservation, RouteCandidate, RouteContext,
        RouteDevice, RouteTarget, RoutingOccupancyState, get_or_create_routing_occupancy_state,
    },
    traits::DistributedRuntimeProvider,
};
use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    marker::PhantomData,
    pin::Pin,
    sync::{Arc, atomic::AtomicU64},
    task::Poll,
    time::Instant,
};
use tokio_stream::StreamExt;
use tracing::Instrument;

/// The stable reason of a worker's overload refusal.
///
/// Across the request plane a refusal keeps its semantic class and reason but
/// decodes with the legacy type `ResourceExhausted`, which it shares with
/// pool-wide exhaustion (`capacity.pool_exhausted`), so the reason, not the
/// legacy type, identifies a worker-scoped overload.
const WORKER_OVERLOADED_REASON: &str = "capacity.worker_overloaded";

/// A worker's overload refusal, wherever it appears in an error chain.
///
/// A worker refusing a request it has no capacity for is backpressure from a
/// healthy worker. The refusal reaches the router as the cause of a pre-stream
/// `CannotConnect`, so only a walk of the whole chain finds it.
fn worker_overload<'a>(err: &'a (dyn std::error::Error + 'static)) -> Option<&'a DynamoError> {
    let mut current = Some(err);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && error.class() == ErrorType::CapacityExhausted
            && error.reason().as_str() == WORKER_OVERLOADED_REASON
        {
            return Some(error);
        }
        current = error.source();
    }
    None
}

/// Whether a worker's overload appears anywhere in an error chain: see
/// [`worker_overload`].
fn is_worker_overloaded(err: &(dyn std::error::Error + 'static)) -> bool {
    worker_overload(err).is_some()
}

/// Check if an error chain indicates the worker should be reported as down.
///
/// Never for a chain that carries a worker's overload, whatever wraps it: see
/// [`is_worker_overloaded`].
fn is_inhibited(err: &(dyn std::error::Error + 'static)) -> bool {
    const INHIBITED: &[ErrorType] = &[
        ErrorType::CannotConnect,
        ErrorType::Disconnected,
        ErrorType::ConnectionTimeout,
        ErrorType::ResponseTimeout,
        ErrorType::Backend(BackendError::EngineShutdown),
        // A stream that ends mid-generation means this worker dropped the
        // request. Quarantine it, or a migration retry can reselect the same
        // worker before discovery removal catches up.
        ErrorType::Backend(BackendError::StreamIncomplete),
        // The addressed server has no handler for this instance: discovery is
        // stale or the worker is shutting down. Same reasoning as above.
        ErrorType::WorkerUnavailable,
    ];
    // Pre-stream request rejections can carry an outer CannotConnect wrapper.
    // A `Conflict` is a worker refusing a request id it is still serving.
    !is_worker_overloaded(err)
        && match_error_chain(
            err,
            INHIBITED,
            &[
                ErrorType::InvalidRequest,
                ErrorType::InvalidArgument,
                ErrorType::Backend(BackendError::InvalidArgument),
                ErrorType::Conflict,
            ],
        )
}

/// Read the backend response inactivity timeout from the environment.
/// Reuses `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS` — the same env var
/// as the HTTP-layer safety net in `disconnect.rs`.
fn response_inactivity_timeout() -> Option<std::time::Duration> {
    use crate::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;
    std::env::var(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(std::time::Duration::from_secs)
}

/// Read the response-stream establish timeout from the environment.
fn response_stream_establish_timeout() -> Option<std::time::Duration> {
    use crate::config::environment_names::response_plane::DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS;
    std::env::var(DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(std::time::Duration::from_secs)
}

/// RAII handle for one in-flight unit of work charged against
/// [`RoutingOccupancyState`]. The counter is incremented at construction; the
/// matching decrement is emitted on drop (or by [`Self::into_tracked_stream`]).
struct OccupancyPermit {
    reservation: Option<OccupancyReservation>,
}

impl OccupancyPermit {
    fn acquire(state: Arc<RoutingOccupancyState>, instance_id: u64) -> Self {
        Self {
            reservation: Some(state.reserve(instance_id)),
        }
    }

    fn from_counter(
        state: Arc<RoutingOccupancyState>,
        instance_id: u64,
        counter: Arc<AtomicU64>,
    ) -> Self {
        Self {
            reservation: Some(OccupancyReservation::from_counter(
                state,
                instance_id,
                counter,
            )),
        }
    }

    fn from_reservation(reservation: OccupancyReservation) -> Self {
        Self {
            reservation: Some(reservation),
        }
    }

    fn retarget(&mut self, instance_id: u64) {
        self.reservation
            .as_mut()
            .expect("occupancy permit must be armed before stream tracking")
            .retarget(instance_id);
    }

    fn into_tracked_stream<U: Data + MaybeError>(mut self, stream: ManyOut<U>) -> ManyOut<U> {
        let engine_ctx = stream.context();
        ResponseStream::new(
            Box::pin(OccupancyTrackedStream {
                inner: stream,
                reservation: self.reservation.take(),
            }),
            engine_ctx,
        )
    }
}

/// Trait for monitoring worker load and determining overload state.
/// Implementations can define custom load metrics and overload thresholds.
#[async_trait]
pub trait WorkerLoadMonitor: Send + Sync {
    /// Start background monitoring of worker load.
    /// This should spawn background tasks that update the client's overloaded instances.
    async fn start_monitoring(&self) -> anyhow::Result<()>;
}

/// Query interface for routing against multimodal embedding cache state.
pub trait MultimodalCacheIndex: Send + Sync {
    fn workers_with_cache_key_hits(&self, cache_keys: &[String]) -> Vec<(u64, usize)>;
    fn remove_worker(&self, worker_id: u64);
}

pub type MultimodalCacheKeyExtractor<T> = Arc<dyn Fn(&T) -> Vec<String> + Send + Sync>;

mod pinned_route;
pub use pinned_route::PinnedRoute;

#[derive(Clone)]
pub struct PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de>,
{
    // TODO: This shouldn't be pub, but lib/bindings/python/rust/lib.rs exposes it.
    /// The Client is how we gather remote endpoint information from etcd.
    pub client: Client,

    /// How we choose which instance to send traffic to.
    ///
    /// Setting this to KV means we never intend to call `generate` on this PushRouter. We are
    /// not using it as an AsyncEngine.
    /// Instead we will decide whether to call random/round_robin/direct ourselves and call them directly.
    /// dynamo-llm's KV Routing does this.
    router_mode: RouterMode,

    /// Instance selectors for the modes this router picks by: the configured mode, plus
    /// round-robin and random, which [`Self::round_robin`] and [`Self::random`] use whatever
    /// the mode. Resolved once at construction from [`PushRouterOptions::selectors`].
    selectors: Vec<(RouterMode, Arc<dyn InstanceSelector>)>,

    /// The final hop: after selecting an instance, `PushRouter` hands it to this
    /// `StreamingDispatch` (`TransportDispatch` by default: the request plane,
    /// or the registered direct dispatch for `Direct` instances).
    /// A trait object so an alternate transport can swap it out.
    addressed: Arc<dyn StreamingDispatch<T, U>>,

    /// When false, `generate_with_fault_detection` skips fault detection logic:
    /// it won't call `report_instance_down` on errors, and it uses the raw discovery
    /// instance list instead of the filtered avail list. Use for recovery/query paths
    /// where transient failures are expected.
    fault_detection_enabled: bool,

    /// Cached response inactivity timeout. Read once at construction from
    /// [`environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS`](crate::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS) to avoid a syscall per request.
    response_timeout: Option<std::time::Duration>,

    /// Cached bound on the wait for a worker's response stream after the worker
    /// ACKs a unary request. Read once at construction from
    /// [`environment_names::response_plane::DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS`](crate::config::environment_names::response_plane::DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS).
    /// Applied only when fault detection is enabled.
    establish_timeout: Option<std::time::Duration>,

    /// Shared request occupancy state, present when the mode or a selector reads in-flight counts.
    occupancy_state: Option<Arc<RoutingOccupancyState>>,

    /// Optional cache index for direct multimodal embedding cache lookups.
    /// Currently consumed by `RouterMode::DeviceAwareWeighted`.
    multimodal_cache_indexer: Option<Arc<dyn MultimodalCacheIndex>>,

    /// Optional typed request extractor for multimodal embedding cache keys.
    multimodal_cache_key_extractor: Option<MultimodalCacheKeyExtractor<T>>,

    /// An internal Rust type. This says that PushRouter is generic over the T and U types,
    /// which are the input and output types of it's `generate` function. It allows the
    /// compiler to specialize us at compile time.
    _phantom: PhantomData<(T, U)>,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterMode {
    #[default]
    RoundRobin,
    Random,
    /// `--router-mode power-of-two`, removed in v1.7. Cards from v1.5 and v1.6 workers can still
    /// carry it, so it stays decodable; building a router with it fails.
    // TODO(v1.9): Remove when v1.6 falls outside the N-2 compatibility window.
    PowerOfTwoChoices,
    KV,
    Direct,
    LeastLoaded,
    /// Device-aware weighted routing for heterogeneous workers.
    DeviceAwareWeighted,
}

#[derive(Clone, Copy)]
enum TransportFallback<'a> {
    Allow,
    Deny,
    Within(&'a HashSet<u64>),
}

#[derive(Clone, Copy)]
enum OverloadCheck {
    Required,
    AlreadyAdmitted,
}

struct DeviceAwareCandidates {
    candidates: Vec<RouteCandidate>,
    context: RouteContext,
    embedding_cache_hit: bool,
    request_cache_keys: usize,
}

/// A DeviceAware policy decision whose optional occupancy booking is owned by
/// the caller's request lifecycle.
pub struct DeviceAwareSelection {
    worker_id: u64,
    candidate_count: usize,
    load: u64,
    is_cpu: bool,
    embedding_cache_hit: bool,
    request_cache_keys: usize,
    reservation: Option<OccupancyReservation>,
}

impl DeviceAwareSelection {
    pub fn worker_id(&self) -> u64 {
        self.worker_id
    }

    pub fn candidate_count(&self) -> usize {
        self.candidate_count
    }

    pub fn load(&self) -> u64 {
        self.load
    }

    pub fn is_cpu(&self) -> bool {
        self.is_cpu
    }

    pub fn embedding_cache_hit(&self) -> bool {
        self.embedding_cache_hit
    }

    pub fn request_cache_keys(&self) -> usize {
        self.request_cache_keys
    }

    pub fn into_reservation(self) -> Option<OccupancyReservation> {
        self.reservation
    }
}

impl RouterMode {
    pub const fn telemetry_label(self) -> &'static str {
        match self {
            Self::RoundRobin => "round-robin",
            Self::Random => "random",
            Self::PowerOfTwoChoices => "power-of-two-choices",
            Self::KV => "kv",
            Self::Direct => "direct",
            Self::LeastLoaded => "least-loaded",
            Self::DeviceAwareWeighted => "device-aware-weighted",
        }
    }

    pub fn is_kv_routing(&self) -> bool {
        *self == RouterMode::KV
    }

    pub fn is_direct_routing(&self) -> bool {
        *self == RouterMode::Direct
    }

    /// Whether this mode admits requests against host-owned occupancy counters.
    pub const fn requires_occupancy(self) -> bool {
        matches!(self, Self::LeastLoaded | Self::DeviceAwareWeighted)
    }

    /// Whether this mode picks with an [`InstanceSelector`] passed in
    /// [`PushRouterOptions::selectors`].
    pub const fn picks_with_selector(self) -> bool {
        matches!(self, Self::RoundRobin | Self::Random | Self::LeastLoaded)
    }

    /// Whether this mode can route bidirectional action-policy sessions.
    pub const fn supports_actions(self) -> bool {
        matches!(self, Self::RoundRobin | Self::Random | Self::LeastLoaded)
    }
}

/// The selectors a router keeps: its configured mode's, required when that mode picks with
/// one, and round-robin's and random's when the caller provides them.
fn resolve_selectors(
    router_mode: RouterMode,
    selectors: Option<&ModeSelectors>,
    selector_override: Option<Arc<dyn InstanceSelector>>,
) -> anyhow::Result<Vec<(RouterMode, Arc<dyn InstanceSelector>)>> {
    // TODO(v1.9): Remove with the `PowerOfTwoChoices` wire value.
    anyhow::ensure!(
        router_mode != RouterMode::PowerOfTwoChoices,
        "the power-of-two router mode was removed in Dynamo v1.7; use another router mode"
    );
    let mut resolved = Vec::with_capacity(3);
    if let Some(override_selector) = selector_override {
        resolved.push((router_mode, override_selector));
    } else if router_mode.picks_with_selector() {
        let Some(selectors) = selectors else {
            anyhow::bail!(
                "{router_mode:?} routing needs instance selectors; pass PushRouterOptions::selectors"
            );
        };
        let selector = selectors(router_mode)
            .ok_or_else(|| anyhow::anyhow!("no instance selector for {router_mode:?} routing"))?;
        resolved.push((router_mode, selector));
    }
    if let Some(selectors) = selectors {
        for mode in [RouterMode::RoundRobin, RouterMode::Random] {
            if mode != router_mode
                && let Some(selector) = selectors(mode)
            {
                resolved.push((mode, selector));
            }
        }
    }
    Ok(resolved)
}

/// One instance picked by an [`InstanceSelector`], booked when the selector reads load.
struct SelectedInstance {
    instance_id: u64,
    candidate_count: usize,
    load: Option<u64>,
    permit: Option<OccupancyPermit>,
}

/// At most one `list_and_watch` per endpoint, across all `PushRouter`
/// instances. Entry removed on watcher exit so a later router can re-arm.
static ENDPOINT_WATCHER_ACTIVE: std::sync::OnceLock<dashmap::DashMap<EndpointId, ()>> =
    std::sync::OnceLock::new();

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RuntimeEndpointId {
    connection_id: u64,
    endpoint_id: EndpointId,
}

impl RuntimeEndpointId {
    fn for_endpoint(endpoint: &Endpoint) -> Self {
        Self {
            connection_id: endpoint.drt().connection_id(),
            endpoint_id: endpoint.id(),
        }
    }
}

/// At most one multimodal cache cleanup watcher per runtime endpoint.
static ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE: std::sync::OnceLock<
    dashmap::DashMap<RuntimeEndpointId, ()>,
> = std::sync::OnceLock::new();

/// Watch discovery for instance removals and cancel pending response-stream
/// registrations on the removed instance, unblocking queued requests with
/// a migratable `Disconnected` error. Uses raw `list_and_watch` events
/// (not a coalesced snapshot diff) so a rapid remove→re-add of the same
/// identity is not silently swallowed. Keyed by full `EndpointInstanceId`.
fn spawn_instance_removal_watcher<T, U>(
    endpoint: Endpoint,
    dispatch: Arc<dyn StreamingDispatch<T, U>>,
    cancel_token: tokio_util::sync::CancellationToken,
) where
    T: Data + Serialize + 'static,
    U: Data + for<'de> Deserialize<'de> + MaybeError + 'static,
{
    use crate::discovery::{
        DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryQuery,
    };
    use tokio_stream::StreamExt as _;

    // One watcher per endpoint: if one is already running, skip.
    let guard = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
    let endpoint_id = endpoint.id();
    if guard.insert(endpoint_id.clone(), ()).is_some() {
        tracing::debug!(
            ?endpoint_id,
            "Instance removal watcher already running for this endpoint, skipping"
        );
        return;
    }

    let endpoint_name = endpoint.name().to_string();

    tokio::spawn(async move {
        // Release on every exit path (including panic); a leaked entry
        // silently disables removal cancellation until process restart.
        struct GuardRelease(EndpointId);
        impl Drop for GuardRelease {
            fn drop(&mut self) {
                if let Some(map) = ENDPOINT_WATCHER_ACTIVE.get() {
                    map.remove(&self.0);
                }
            }
        }
        let _release = GuardRelease(endpoint_id);

        let namespace = endpoint.component().namespace().name();
        let component = endpoint.component().name().to_string();

        // Reconnect on transient discovery failure; cancel-aware backoff.
        const RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);
        'reconnect: loop {
            let query = DiscoveryQuery::Endpoint {
                namespace: namespace.clone(),
                component: component.clone(),
                endpoint: endpoint_name.clone(),
            };

            let mut stream = match endpoint.drt().discovery().list_and_watch(query, None).await {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!(
                        endpoint = %endpoint_name,
                        "Failed to start instance removal watcher (will retry): {e}"
                    );
                    tokio::select! {
                        _ = tokio::time::sleep(RECONNECT_BACKOFF) => continue 'reconnect,
                        _ = cancel_token.cancelled() => break 'reconnect,
                    }
                }
            };

            loop {
                tokio::select! {
                    event = stream.next() => {
                        match event {
                            Some(Ok(DiscoveryEvent::Removed(id))) => {
                                if let DiscoveryInstanceId::Endpoint(eid) = &id {
                                    dispatch.on_instance_removed(eid).await;
                                }
                            }
                            Some(Ok(DiscoveryEvent::Added(DiscoveryInstance::Endpoint(inst)))) => {
                                let eid: EndpointInstanceId = inst.endpoint_instance_id();
                                dispatch.on_instance_added(&eid).await;
                            }
                            Some(Ok(DiscoveryEvent::Added(_)))
                            | Some(Ok(DiscoveryEvent::ModelTaintsUpdated(_)))
                            | Some(Ok(DiscoveryEvent::Resync(_))) => {}
                            Some(Err(e)) => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "Instance removal watcher stream error: {e}"
                                );
                            }
                            None => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "Instance removal watcher stream ended; reconnecting"
                                );
                                continue 'reconnect;
                            }
                        }
                    }
                    _ = cancel_token.cancelled() => {
                        break 'reconnect;
                    }
                }
            }
        }

        tracing::debug!(endpoint = %endpoint_name, "Instance removal watcher exiting");
    });
}

/// Watch discovery removals for cache-aware routers and drop stale worker cache entries.
fn spawn_multimodal_cache_cleanup_watcher(
    endpoint: Endpoint,
    indexer: Arc<dyn MultimodalCacheIndex>,
    cancel_token: tokio_util::sync::CancellationToken,
) {
    use crate::discovery::{DiscoveryEvent, DiscoveryInstanceId, DiscoveryQuery};
    use tokio_stream::StreamExt as _;

    let guard = ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
    let watcher_id = RuntimeEndpointId::for_endpoint(&endpoint);
    if guard.insert(watcher_id.clone(), ()).is_some() {
        tracing::debug!(
            connection_id = watcher_id.connection_id,
            ?watcher_id.endpoint_id,
            "Multimodal cache cleanup watcher already running for this runtime endpoint, skipping"
        );
        return;
    }

    let endpoint_name = endpoint.name().to_string();
    let namespace = endpoint.component().namespace().name();
    let component = endpoint.component().name().to_string();

    tokio::spawn(async move {
        struct GuardRelease(RuntimeEndpointId);
        impl Drop for GuardRelease {
            fn drop(&mut self) {
                if let Some(map) = ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE.get() {
                    map.remove(&self.0);
                }
            }
        }
        let _release = GuardRelease(watcher_id);

        const RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);
        'reconnect: loop {
            let query = DiscoveryQuery::Endpoint {
                namespace: namespace.clone(),
                component: component.clone(),
                endpoint: endpoint_name.clone(),
            };

            let mut stream = match endpoint.drt().discovery().list_and_watch(query, None).await {
                Ok(stream) => stream,
                Err(error) => {
                    tracing::warn!(
                        endpoint = %endpoint_name,
                        "Failed to start multimodal cache cleanup watcher (will retry): {error}"
                    );
                    tokio::select! {
                        _ = tokio::time::sleep(RECONNECT_BACKOFF) => continue 'reconnect,
                        _ = cancel_token.cancelled() => break 'reconnect,
                    }
                }
            };

            loop {
                tokio::select! {
                    event = stream.next() => {
                        match event {
                            Some(Ok(DiscoveryEvent::Removed(DiscoveryInstanceId::Endpoint(eid)))) => {
                                indexer.remove_worker(eid.instance_id);
                            }
                            Some(Ok(DiscoveryEvent::Added(_)))
                            | Some(Ok(DiscoveryEvent::ModelTaintsUpdated(_)))
                            | Some(Ok(DiscoveryEvent::Removed(_)))
                            | Some(Ok(DiscoveryEvent::Resync(_))) => {}
                            Some(Err(error)) => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "Multimodal cache cleanup watcher stream error: {error}"
                                );
                                continue 'reconnect;
                            }
                            None => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "Multimodal cache cleanup watcher stream ended; reconnecting"
                                );
                                continue 'reconnect;
                            }
                        }
                    }
                    _ = cancel_token.cancelled() => break 'reconnect,
                }
            }
        }

        tracing::debug!(endpoint = %endpoint_name, "Multimodal cache cleanup watcher exiting");
    });
}

async fn addressed_router(endpoint: &Endpoint) -> anyhow::Result<Arc<AddressedPushRouter>> {
    AddressedPushRouter::from_runtime_provider(endpoint).await
}

/// The default final hop: the request plane, except for instances that
/// advertise `TransportType::Direct`, which go to the dispatch registered with
/// [`DistributedRuntime::register_direct_dispatch`](crate::DistributedRuntime::register_direct_dispatch).
struct TransportDispatch<T, U> {
    request_plane: Arc<AddressedPushRouter>,
    drt: crate::DistributedRuntime,
    /// The registered direct dispatch, cached on first use so the request path
    /// does not take the registry lock. A miss is not cached, so a dispatch
    /// registered after this router is built is still found.
    direct: std::sync::OnceLock<Arc<dyn StreamingDispatch<T, U>>>,
}

impl<T, U> TransportDispatch<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// A missing registration is a process misconfiguration, not a worker
    /// fault: `Internal` fails the request without reporting the worker down.
    fn direct(&self, instance_id: u64) -> Result<&Arc<dyn StreamingDispatch<T, U>>, Error> {
        if let Some(dispatch) = self.direct.get() {
            return Ok(dispatch);
        }
        let dispatch = self.drt.direct_dispatch::<T, U>().ok_or_else(|| {
            DynamoError::builder()
                .error_type(ErrorType::Internal)
                .message(format!(
                    "instance {instance_id} is reached directly, but no direct dispatch is registered"
                ))
                .build()
        })?;
        Ok(self.direct.get_or_init(|| dispatch))
    }
}

fn is_direct(instance: &Instance) -> bool {
    matches!(
        instance.transport,
        crate::component::TransportType::Direct(_)
    )
}

#[async_trait]
impl<T, U> StreamingDispatch<T, U> for TransportDispatch<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>, Error> {
        match request.instance().filter(|instance| is_direct(instance)) {
            Some(instance) => self.direct(instance.id())?.generate(request).await,
            // Call what the request plane's own `StreamingDispatch` impl
            // forwards to, here and in `generate_bidirectional`: going through
            // that impl would box one more future per request.
            None => {
                AsyncEngine::<SingleIn<AddressedRequest<T>>, ManyOut<U>, Error>::generate(
                    self.request_plane.as_ref(),
                    request,
                )
                .await
            }
        }
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        address: String,
        input: ManyIn<T>,
    ) -> Result<ManyOut<U>, Error> {
        if is_direct(&instance) {
            self.direct(instance.id())?
                .generate_bidirectional(instance, address, input)
                .await
        } else {
            self.request_plane
                .dispatch_bidirectional(instance, address, input)
                .await
        }
    }

    // The hooks notify every registered direct dispatch, not only the one for
    // `T` and `U`: an endpoint has one instance watcher, which runs through the
    // first router built for it, and routers of other types reach that endpoint.
    async fn on_instance_removed(&self, id: &EndpointInstanceId) {
        StreamingDispatch::<T, U>::on_instance_removed(self.request_plane.as_ref(), id).await;
        for direct in self.drt.direct_dispatch_entries() {
            direct.on_instance_removed(id).await;
        }
    }

    async fn on_instance_added(&self, id: &EndpointInstanceId) {
        StreamingDispatch::<T, U>::on_instance_added(self.request_plane.as_ref(), id).await;
        for direct in self.drt.direct_dispatch_entries() {
            direct.on_instance_added(id).await;
        }
    }
}

/// Optional capabilities of a [`PushRouter`], for [`PushRouter::from_client_with_options`].
///
/// Every named constructor on [`PushRouter`] is a shorthand for one of these.
pub struct PushRouterOptions<T, U> {
    /// Durable overload detection, driven through `client.set_overloaded_instances(...)`.
    pub worker_monitor: Option<Arc<dyn WorkerLoadMonitor>>,
    /// Multimodal embedding-cache state for `RouterMode::DeviceAwareWeighted`.
    pub multimodal_cache_indexer: Option<Arc<dyn MultimodalCacheIndex>>,
    pub multimodal_cache_key_extractor: Option<MultimodalCacheKeyExtractor<T>>,
    /// A caller-supplied final hop for every instance. Without one, the router
    /// reaches `TransportType::Direct` instances through the runtime's registered
    /// direct dispatch and all others over the request plane. Its `ErrorType`
    /// mapping drives report-down, overload and migration as usual.
    pub dispatch: Option<Arc<dyn StreamingDispatch<T, U>>>,
    /// Report transient worker errors to discovery (`report_instance_down`) and
    /// route `direct()` through the filtered available list. Off for recovery and
    /// query paths that must reach a worker regardless of its health.
    pub fault_detection: bool,
    /// Instance selectors for round-robin, random and least-loaded. Required
    /// when the router's mode is one of them; also backs [`PushRouter::round_robin`] and
    /// [`PushRouter::random`] on routers of any mode.
    pub selectors: Option<ModeSelectors>,
    /// Optional explicit instance selector for the router's configured mode, used when a
    /// configured router-policy plugin runs directly on `PushRouter` as a hosted picker.
    pub selector_override: Option<Arc<dyn InstanceSelector>>,
}

impl<T, U> Default for PushRouterOptions<T, U> {
    fn default() -> Self {
        Self {
            worker_monitor: None,
            multimodal_cache_indexer: None,
            multimodal_cache_key_extractor: None,
            dispatch: None,
            fault_detection: true,
            selectors: None,
            selector_override: None,
        }
    }
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    pub fn router_mode(&self) -> RouterMode {
        self.router_mode
    }

    /// Create a new PushRouter without a worker load monitor (no overload detection)
    pub async fn from_client(client: Client, router_mode: RouterMode) -> anyhow::Result<Self> {
        Self::from_client_with_options(client, router_mode, PushRouterOptions::default()).await
    }

    /// Create a new PushRouter with fault detection disabled.
    ///
    /// Unlike `from_client`, this router will not call `report_instance_down` on
    /// transient errors, and `direct()` uses the raw discovery instance list instead
    /// of the filtered avail list. Use for recovery/query paths.
    pub async fn from_client_no_fault_detection(
        client: Client,
        router_mode: RouterMode,
    ) -> anyhow::Result<Self> {
        Self::from_client_with_options(
            client,
            router_mode,
            PushRouterOptions {
                fault_detection: false,
                ..PushRouterOptions::default()
            },
        )
        .await
    }

    /// Create a new PushRouter with an optional worker load monitor.
    ///
    /// The rejection path is gated by `fault_detection_enabled` (true here);
    /// durable overload detection is driven by the monitor through
    /// `client.set_overloaded_instances(...)`. Worker responses can also create
    /// bounded request-path overload leases.
    pub async fn from_client_with_monitor(
        client: Client,
        router_mode: RouterMode,
        worker_monitor: Option<Arc<dyn WorkerLoadMonitor>>,
    ) -> anyhow::Result<Self> {
        Self::from_client_with_options(
            client,
            router_mode,
            PushRouterOptions {
                worker_monitor,
                ..PushRouterOptions::default()
            },
        )
        .await
    }

    /// Create a new PushRouter from `client` with the given optional capabilities.
    /// A caller-supplied `dispatch` replaces the default final hop;
    /// fault detection stays on, so its `ErrorType` mapping drives report-down,
    /// overload and migration as usual.
    pub async fn from_client_with_options(
        client: Client,
        router_mode: RouterMode,
        options: PushRouterOptions<T, U>,
    ) -> anyhow::Result<Self> {
        let PushRouterOptions {
            worker_monitor,
            multimodal_cache_indexer,
            multimodal_cache_key_extractor,
            dispatch,
            fault_detection,
            selectors,
            selector_override,
        } = options;
        let selectors = resolve_selectors(router_mode, selectors.as_ref(), selector_override)?;

        // Type-erase to the seam so discovery-removal cleanup runs through it.
        let addressed: Arc<dyn StreamingDispatch<T, U>> = match dispatch {
            Some(dispatch) => dispatch,
            None => Arc::new(TransportDispatch {
                request_plane: addressed_router(&client.endpoint).await?,
                drt: client.endpoint.drt().clone(),
                direct: std::sync::OnceLock::new(),
            }),
        };

        // Start worker monitor if provided and in dynamic mode
        if let Some(monitor) = worker_monitor.as_ref() {
            monitor.start_monitoring().await?;
        }

        let occupancy_state = if router_mode.requires_occupancy()
            || selectors.iter().any(|(_, selector)| {
                selector.reads_active_requests() || selector.reads_advisory_load()
            }) {
            Some(get_or_create_routing_occupancy_state(&client.endpoint).await)
        } else {
            None
        };

        spawn_instance_removal_watcher(
            client.endpoint.clone(),
            addressed.clone(),
            client.endpoint.drt().primary_token(),
        );

        // Drop stale cache-index entries when workers leave discovery.
        if let Some(indexer) = multimodal_cache_indexer.clone() {
            spawn_multimodal_cache_cleanup_watcher(
                client.endpoint.clone(),
                indexer,
                client.endpoint.drt().primary_token(),
            );
        }
        Ok(PushRouter {
            client,
            addressed,
            router_mode,
            selectors,
            fault_detection_enabled: fault_detection,
            response_timeout: response_inactivity_timeout(),
            establish_timeout: response_stream_establish_timeout(),
            occupancy_state,
            multimodal_cache_indexer,
            multimodal_cache_key_extractor,
            _phantom: PhantomData,
        })
    }

    /// `ResourceExhausted` when workers are routable but all overloaded;
    /// `Unavailable` when no routable workers exist.
    fn empty_free_pool_error(&self, routing_instances: &RoutingInstances) -> anyhow::Error {
        if !routing_instances.routable_ids().is_empty() {
            let cause = PipelineError::ServiceOverloaded(
                "All workers are busy, please retry later".to_string(),
            );
            return DynamoError::builder()
                .error_type(ErrorType::ResourceExhausted)
                .message("All workers are busy, please retry later")
                .cause(cause)
                .build()
                .into();
        }
        DynamoError::builder()
            .error_type(ErrorType::Unavailable)
            .message(format!(
                "No workers available for endpoint {}",
                self.client.endpoint.id()
            ))
            .build()
            .into()
    }

    fn selector(&self, mode: RouterMode) -> anyhow::Result<&dyn InstanceSelector> {
        self.selectors
            .iter()
            .find(|(selector_mode, _)| *selector_mode == mode)
            .map(|(_, selector)| selector.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no instance selector for {mode:?} routing on endpoint {}",
                    self.client.endpoint.id()
                )
            })
    }

    /// Pick a free instance by `mode`. A selector that reads in-flight counts picks under
    /// the admission lock, and the pick is booked before the lock is released.
    fn select_by(&self, mode: RouterMode) -> anyhow::Result<SelectedInstance> {
        let selector = self.selector(mode)?;
        let routing_instances = self.client.routing_instances();
        let candidates = routing_instances.free_ids();
        if candidates.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        if !selector.reads_active_requests() {
            let instance_id = if selector.reads_advisory_load() {
                let state = self.occupancy_state()?;
                selector.select_instance_with_advisory(
                    candidates,
                    &|_| 0,
                    &|id| state.advisory_load(id),
                    false,
                )
            } else {
                selector.select_instance(candidates, &|_| 0, false)
            }
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
            return Ok(SelectedInstance {
                instance_id,
                candidate_count: candidates.len(),
                load: None,
                permit: None,
            });
        }
        let state = self.occupancy_state()?;
        let selection = state.select_and_reserve_with(candidates, |active_requests| {
            selector
                .select_instance_with_advisory(
                    candidates,
                    active_requests,
                    &|id| state.advisory_load(id),
                    false,
                )
                .ok_or_else(|| self.empty_free_pool_error(&routing_instances))
        })?;
        Ok(SelectedInstance {
            instance_id: selection.worker_id(),
            candidate_count: selection.candidate_count(),
            load: Some(selection.load()),
            permit: Some(OccupancyPermit::from_reservation(
                selection.into_reservation(),
            )),
        })
    }

    /// Snapshot workers currently eligible for a new routing decision.
    ///
    /// Selection stays outside `PushRouter`; this is the discovery/admission
    /// boundary used by routing hosts that own their policy lifecycle.
    pub fn selectable_worker_ids(&self) -> anyhow::Result<Vec<u64>> {
        self.with_selectable_worker_ids(<[u64]>::to_vec)
    }

    /// Borrow workers currently eligible for a new routing decision.
    pub fn with_selectable_worker_ids<R>(
        &self,
        select: impl FnOnce(&[u64]) -> R,
    ) -> anyhow::Result<R> {
        let routing_instances = self.client.routing_instances();
        if routing_instances.free_ids().is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        Ok(select(routing_instances.free_ids()))
    }

    /// Shared O(1) occupancy capability for load-aware routing hosts.
    pub fn routing_occupancy_state(&self) -> Option<Arc<RoutingOccupancyState>> {
        self.occupancy_state.clone()
    }

    /// Select a DeviceAware worker while leaving request-lifecycle cleanup to
    /// the routing host. Request and device metadata is prepared before the
    /// occupancy admission lock is acquired.
    pub fn select_device_aware_and_reserve(
        &self,
        request: &T,
        pinned_worker: Option<u64>,
    ) -> anyhow::Result<DeviceAwareSelection> {
        anyhow::ensure!(
            self.router_mode == RouterMode::DeviceAwareWeighted,
            "{:?} routing is not DeviceAwareWeighted",
            self.router_mode
        );

        let state = self.occupancy_state()?;
        if let Some(worker_id) = pinned_worker {
            self.ensure_routable(worker_id)?;
            let selection = self.device_aware_candidates(request, &[worker_id]);
            let is_cpu = selection
                .candidates
                .first()
                .is_some_and(|candidate| candidate.device == RouteDevice::Cpu);
            let reservation = state.reserve(worker_id);
            let load = reservation.load();
            return Ok(DeviceAwareSelection {
                worker_id,
                candidate_count: 1,
                load,
                is_cpu,
                embedding_cache_hit: selection.embedding_cache_hit,
                request_cache_keys: selection.request_cache_keys,
                reservation: Some(reservation),
            });
        }

        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();
        if instance_ids.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        let selection = self.device_aware_candidates(request, instance_ids);
        let (decision, counter) = state
            .select_and_admit_device_aware(&selection.candidates, selection.context)
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
        let worker_id = decision.target.worker_id;
        let is_cpu = selection.candidates.iter().any(|candidate| {
            candidate.target.worker_id == worker_id && candidate.device == RouteDevice::Cpu
        });
        let reservation = counter
            .map(|counter| OccupancyReservation::from_counter(state.clone(), worker_id, counter));

        Ok(DeviceAwareSelection {
            worker_id,
            candidate_count: selection.candidates.len(),
            load: state.load(worker_id),
            is_cpu,
            embedding_cache_hit: selection.embedding_cache_hit,
            request_cache_keys: selection.request_cache_keys,
            reservation,
        })
    }

    /// Reject an exact target that local fault detection has removed from routing.
    pub fn ensure_routable(&self, instance_id: u64) -> anyhow::Result<()> {
        if self
            .client
            .routing_instances()
            .routable_ids()
            .contains(&instance_id)
        {
            return Ok(());
        }
        anyhow::bail!(
            "instance_id={instance_id} not found for endpoint {}",
            self.client.endpoint.id()
        )
    }

    fn ensure_discovered_for_dispatch(&self, instance_id: u64) -> anyhow::Result<()> {
        if self.client.is_instance_live(instance_id) {
            return Ok(());
        }
        Err(DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message(format!(
                "instance_id={instance_id} not found for endpoint {}",
                self.client.endpoint.id()
            ))
            .build()
            .into())
    }

    /// Issue a request to the next instance in round-robin order.
    pub async fn round_robin(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::RoundRobin, request).await
    }

    /// Issue a request to a random instance.
    pub async fn random(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::Random, request).await
    }

    /// Issue a request to the instance with the fewest requests in flight.
    pub async fn least_loaded(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.dispatch_by(RouterMode::LeastLoaded, request).await
    }

    async fn dispatch_by(
        &self,
        mode: RouterMode,
        request: SingleIn<T>,
    ) -> anyhow::Result<ManyOut<U>> {
        self.select_and_dispatch_by(mode, request, |_, _| Ok(()))
            .await
            .map(|(_, stream)| stream)
    }

    /// Pick an instance by `mode`, prepare the request for the instance that survives
    /// transport resolution, then dispatch with normal fallback behavior.
    async fn select_and_dispatch_by<M, F>(
        &self,
        mode: RouterMode,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let selected = self.select_by(mode)?;
        tracing::info!(
            router_mode = mode.telemetry_label(),
            worker_id = selected.instance_id,
            candidate_count = selected.candidate_count,
            load = selected.load,
            "Selected worker"
        );
        self.dispatch_selected(selected.instance_id, request, selected.permit, prepare)
            .await
    }

    /// Issue a request to exactly one endpoint without transport fallback.
    pub async fn direct(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        tracing::info!(
            router_mode = "direct",
            worker_id = instance_id,
            "Selected worker"
        );
        self.generate_with_fault_detection(instance_id, request, TransportFallback::Deny)
            .await
    }

    /// Dispatch to a selected endpoint with transport fallback.
    ///
    /// Unlike [`Self::direct`], if the selected instance disappears between selection and
    /// dispatch, this method may reselect another worker. When `allowed_fallback` is `Some`,
    /// reselection is constrained to that set; callers that pre-narrowed the candidates (e.g.
    /// LoRA replica-set filtering) use it to prevent fallback to an arbitrary worker.
    pub async fn direct_within(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
        allowed_fallback: Option<&HashSet<u64>>,
    ) -> anyhow::Result<ManyOut<U>> {
        self.direct_within_prepared(request, instance_id, allowed_fallback, |_, _| Ok(()))
            .await
            .map(|(_, stream)| stream)
    }

    /// Like [`Self::direct_within`], but prepares the request after transport resolution and
    /// returns the preparation metadata alongside the response stream.
    pub async fn direct_within_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
        allowed_fallback: Option<&HashSet<u64>>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        let fallback = allowed_fallback
            .map(TransportFallback::Within)
            .unwrap_or(TransportFallback::Allow);
        self.direct_prepared_with_fallback(instance_id, request, fallback, prepare)
            .await
    }

    /// Dispatch a worker already selected by a routing host.
    ///
    /// `PushRouter` may still resolve transport fallback if the selected worker
    /// disappears before dispatch. The callback receives that final worker so
    /// the caller can retarget its own reservation and telemetry.
    pub async fn dispatch_preselected_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        self.dispatch_preselected_with_fallback(
            instance_id,
            request,
            TransportFallback::Allow,
            prepare,
        )
        .await
    }

    async fn direct_prepared_with_fallback<M, F>(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        // Fallback resolution owns the unavailable-target decision. Allowing it
        // to see a worker already absent from discovery preserves Direct's
        // historical standalone fallback; `Deny` remains exact-target behavior.
        let selected_is_discovered = self.client.is_instance_live(instance_id);
        if !selected_is_discovered {
            let fallback_is_available = self
                .client
                .routing_instances()
                .free_ids()
                .iter()
                .copied()
                .any(|candidate| {
                    candidate != instance_id
                        && match fallback {
                            TransportFallback::Allow => true,
                            TransportFallback::Deny => false,
                            TransportFallback::Within(allowed) => allowed.contains(&candidate),
                        }
                });
            if !fallback_is_available {
                self.ensure_discovered_for_dispatch(instance_id)?;
            }
        }
        let ((metadata, resolved_instance_id), response_stream) = self
            .generate_with_fault_detection_prepared(
                instance_id,
                request,
                fallback,
                |request, resolved_instance_id| {
                    prepare(request, resolved_instance_id)
                        .map(|metadata| (metadata, resolved_instance_id))
                },
            )
            .await?;
        tracing::info!(
            router_mode = self.router_mode.telemetry_label(),
            worker_id = resolved_instance_id,
            "Selected worker"
        );
        Ok((metadata, response_stream))
    }

    async fn dispatch_preselected_with_fallback<M, F>(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        // Fallback-enabled dispatch still honors a selected worker while it remains in
        // discovery. Local inhibition only filters worker selection owned by this router;
        // fallback is considered only if the selected worker disappears after this check.
        self.ensure_discovered_for_dispatch(instance_id)?;

        self.generate_with_fault_detection_prepared(instance_id, request, fallback, prepare)
            .await
    }

    /// Dispatch to exactly one worker without transport fallback.
    ///
    /// The worker is revalidated against the latest discovery and overload
    /// state immediately before dispatch.
    pub async fn dispatch_exact(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        self.generate_with_fault_detection(instance_id, request, TransportFallback::Deny)
            .await
    }

    /// Dispatch exactly to a worker whose KV selection step already performed
    /// overload admission.
    ///
    /// Discovery and fault detection are still enforced. The shared client
    /// overload state is not rechecked because admission may synchronously
    /// publish this request's own load before dispatch begins.
    pub async fn dispatch_kv_admitted(
        &self,
        request: SingleIn<T>,
        instance_id: u64,
    ) -> anyhow::Result<ManyOut<U>> {
        if !self.router_mode.is_kv_routing() {
            anyhow::bail!("admitted dispatch is only valid in KV routing mode");
        }
        self.generate_with_fault_detection_inner(
            instance_id,
            request,
            TransportFallback::Deny,
            OverloadCheck::AlreadyAdmitted,
        )
        .await
    }

    /// Select and book one worker, prepare the request for that exact worker,
    /// then dispatch without reselection or transport fallback.
    pub async fn select_and_dispatch_exact<M, F>(
        &self,
        mut request: SingleIn<T>,
        pinned_worker: Option<u64>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        let (instance_id, permit) = self
            .select_exact_target(request.content(), pinned_worker)
            .await?;
        let metadata = prepare(&mut request, instance_id)?;
        let stream = self.dispatch_exact(request, instance_id).await?;
        let stream = match permit {
            Some(permit) => permit.into_tracked_stream(stream),
            None => stream,
        };
        Ok((metadata, stream))
    }

    /// Select a worker using the configured routing mode, prepare the request with the worker
    /// that survives transport resolution, then dispatch with normal fallback behavior.
    pub async fn select_and_dispatch<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        self.select_and_dispatch_instance(request, |request, instance| {
            prepare(request, instance.id())
        })
        .await
    }

    /// Retain the resolved instance transport independently of discovery updates.
    pub async fn select_and_dispatch_with_pinned_route(
        &self,
        request: SingleIn<T>,
    ) -> anyhow::Result<(PinnedRoute<T, U>, ManyOut<U>)> {
        self.select_and_dispatch_instance(request, |_, instance| {
            Ok(PinnedRoute::new(
                self.addressed.clone(),
                instance,
                self.establish_timeout
                    .filter(|_| self.fault_detection_enabled),
            ))
        })
        .await
    }

    async fn select_and_dispatch_instance<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        match self.router_mode {
            RouterMode::DeviceAwareWeighted => {
                self.device_aware_weighted_prepared(request, prepare).await
            }
            RouterMode::KV => anyhow::bail!("KV routing should not call select_and_dispatch"),
            RouterMode::Direct => anyhow::bail!(
                "Direct routing should use direct_within_prepared instead of select_and_dispatch"
            ),
            mode => self.select_and_dispatch_by(mode, request, prepare).await,
        }
    }

    async fn dispatch_selected<M, F>(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        mut permit: Option<OccupancyPermit>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let (metadata, stream) = self
            .generate_with_fault_detection_prepared_inner(
                instance_id,
                request,
                TransportFallback::Allow,
                OverloadCheck::Required,
                |request, instance| {
                    if let Some(permit) = permit.as_mut() {
                        permit.retarget(instance.id());
                    }
                    prepare(request, instance)
                },
            )
            .await?;
        let stream = match permit {
            Some(permit) => permit.into_tracked_stream(stream),
            None => stream,
        };
        Ok((metadata, stream))
    }

    /// Issue a request using device-aware weighted routing.
    ///
    /// Instances are partitioned by device type (CPU vs non-CPU), then the router
    /// applies a budget policy and selects the least-loaded instance within the
    /// chosen group.
    ///
    /// If only one device class exists (all CPU or all non-CPU), this naturally
    /// degenerates to least-loaded routing over the available instances.
    pub async fn device_aware_weighted(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.device_aware_weighted_prepared(request, |_, _| Ok(()))
            .await
            .map(|(_, stream)| stream)
    }

    async fn device_aware_weighted_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let state = self.occupancy_state()?;
        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();

        if instance_ids.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }

        // Apply a unified policy for all endpoints.
        let endpoint_id = self.client.endpoint.id();

        let selection = self.device_aware_candidates(request.content(), instance_ids);

        // Only full cache hits bypass weighted accounting; partial hits still follow the
        // device-aware ratio because some image encoding remains for this request.
        let (decision, counter) = state
            .select_and_admit_device_aware(&selection.candidates, selection.context)
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
        let instance_id = decision.target.worker_id;
        let permit = counter
            .map(|counter| OccupancyPermit::from_counter(state.clone(), instance_id, counter));
        let is_cpu = selection.candidates.iter().any(|candidate| {
            candidate.target.worker_id == instance_id && candidate.device == RouteDevice::Cpu
        });
        tracing::info!(
            router_mode = "device-aware-weighted",
            worker_id = instance_id,
            candidate_count = selection.candidates.len(),
            load = state.load(instance_id),
            endpoint = %endpoint_id,
            is_cpu,
            embedding_cache_hit = selection.embedding_cache_hit,
            request_cache_keys = selection.request_cache_keys,
            "Selected worker"
        );

        self.dispatch_selected(instance_id, request, permit, prepare)
            .await
    }

    fn device_aware_candidates(&self, request: &T, instance_ids: &[u64]) -> DeviceAwareCandidates {
        let device_type_map = self
            .client
            .instances()
            .iter()
            .map(|instance| {
                let device = if matches!(instance.device_type, Some(DeviceType::Cpu)) {
                    RouteDevice::Cpu
                } else {
                    RouteDevice::Accelerator
                };
                (instance.instance_id, device)
            })
            .collect::<HashMap<_, _>>();
        let cuda_to_cpu_ratio = std::env::var("DYN_ENCODER_CUDA_TO_CPU_RATIO")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(8);

        let (request_cache_keys, cache_matched_candidates) =
            if let (Some(indexer), Some(extractor)) = (
                self.multimodal_cache_indexer.as_ref(),
                self.multimodal_cache_key_extractor.as_ref(),
            ) {
                let request_cache_keys = extractor(request);
                let matched = if request_cache_keys.is_empty() {
                    Vec::new()
                } else {
                    let mut matched = indexer.workers_with_cache_key_hits(&request_cache_keys);
                    matched.retain(|(id, _)| instance_ids.contains(id));
                    matched
                };
                (request_cache_keys, matched)
            } else {
                (Vec::new(), Vec::new())
            };

        let embedding_cache_hit = !cache_matched_candidates.is_empty();
        let cache_hits = cache_matched_candidates
            .into_iter()
            .collect::<HashMap<_, _>>();
        let request_cache_key_count = request_cache_keys
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len();
        let candidates = instance_ids
            .iter()
            .map(|worker_id| RouteCandidate {
                target: RouteTarget::worker(*worker_id),
                device: device_type_map.get(worker_id).copied().unwrap_or_default(),
                cache_hits: cache_hits.get(worker_id).copied().unwrap_or_default(),
            })
            .collect::<Vec<_>>();

        DeviceAwareCandidates {
            candidates,
            context: RouteContext {
                required_cache_hits: request_cache_key_count,
                non_cpu_to_cpu_ratio: cuda_to_cpu_ratio,
            },
            embedding_cache_hit,
            request_cache_keys: request_cache_keys.len(),
        }
    }

    /// Select the next worker according to the routing mode.
    /// Increments round-robin counter if applicable.
    /// Returns None for modes that require request lifecycle tracking or explicit routing hints.
    pub fn select_next_worker(&self) -> Option<u64> {
        match self.router_mode {
            RouterMode::KV => {
                panic!(
                    "select_next_worker should not be called for {:?} routing mode",
                    self.router_mode
                )
            }
            RouterMode::Direct | RouterMode::DeviceAwareWeighted => None,
            mode => {
                let selector = self.selector(mode).ok()?;
                if selector.reads_active_requests() {
                    return None;
                }
                let routing_instances = self.client.routing_instances();
                let instance_ids = routing_instances.free_ids();
                if instance_ids.is_empty() {
                    return None;
                }
                selector.select_instance(instance_ids, &|_| 0, false)
            }
        }
    }

    /// Peek the next worker according to the routing mode without incrementing the counter.
    /// Useful for checking if a worker is suitable before committing to it.
    ///
    /// `None` for [`RouterMode::Direct`] (caller-supplied routing); panics for
    /// [`RouterMode::KV`], which selects via `kv_chooser::find_best_match`.
    pub fn peek_next_worker(&self) -> Option<u64> {
        // Select among free (admission-eligible) workers — see select_next_worker
        // for the per-mode selection rationale.
        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();
        if instance_ids.is_empty() {
            return None;
        }

        match self.router_mode {
            RouterMode::DeviceAwareWeighted => {
                let state = self.occupancy_state.as_deref()?;
                let device_type_map: HashMap<u64, Option<DeviceType>> = self
                    .client
                    .instances()
                    .iter()
                    .map(|instance| (instance.instance_id, instance.device_type.clone()))
                    .collect();
                let cuda_to_cpu_ratio = std::env::var("DYN_ENCODER_CUDA_TO_CPU_RATIO")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|value| *value >= 1)
                    .unwrap_or(8);
                let candidates = instance_ids
                    .iter()
                    .map(|worker_id| RouteCandidate {
                        target: RouteTarget::worker(*worker_id),
                        device: if matches!(
                            device_type_map.get(worker_id),
                            Some(Some(DeviceType::Cpu))
                        ) {
                            RouteDevice::Cpu
                        } else {
                            RouteDevice::Accelerator
                        },
                        cache_hits: 0,
                    })
                    .collect::<Vec<_>>();
                state
                    .peek_device_aware(
                        &candidates,
                        RouteContext {
                            required_cache_hits: 0,
                            non_cpu_to_cpu_ratio: cuda_to_cpu_ratio,
                        },
                    )
                    .map(|decision| decision.target.worker_id)
            }
            RouterMode::Direct => None,
            RouterMode::KV => {
                panic!(
                    "peek_next_worker should not be called for {:?} routing mode",
                    self.router_mode
                )
            }
            mode => {
                let selector = self.selector(mode).ok()?;
                if selector.reads_active_requests() {
                    let state = self.occupancy_state.as_deref()?;
                    selector.select_instance(instance_ids, &|id| state.load(id), true)
                } else {
                    selector.select_instance(instance_ids, &|_| 0, true)
                }
            }
        }
    }

    #[cfg(any(test, feature = "testing"))]
    #[doc(hidden)]
    pub fn occupancy_for_test(&self, worker_id: u64) -> u64 {
        self.occupancy_state
            .as_deref()
            .map(|state| state.load(worker_id))
            .unwrap_or(0)
    }

    async fn select_exact_target(
        &self,
        request: &T,
        pinned_worker: Option<u64>,
    ) -> anyhow::Result<(u64, Option<OccupancyPermit>)> {
        if let Some(instance_id) = pinned_worker {
            let routing_instances = self.client.routing_instances();
            if !routing_instances.routable_ids().contains(&instance_id) {
                return Err(anyhow::anyhow!(
                    "instance_id={instance_id} not found for endpoint {}",
                    self.client.endpoint.id()
                ));
            }
            let permit = self
                .occupancy_state
                .clone()
                .map(|state| OccupancyPermit::acquire(state, instance_id));
            return Ok((instance_id, permit));
        }

        match self.router_mode {
            RouterMode::DeviceAwareWeighted => {
                let state = self.occupancy_state()?;
                let routing_instances = self.client.routing_instances();
                let instance_ids = routing_instances.free_ids();
                if instance_ids.is_empty() {
                    return Err(self.empty_free_pool_error(&routing_instances));
                }
                let selection = self.device_aware_candidates(request, instance_ids);
                let (decision, counter) = state
                    .select_and_admit_device_aware(&selection.candidates, selection.context)
                    .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
                let instance_id = decision.target.worker_id;
                let permit = counter
                    .map(|counter| OccupancyPermit::from_counter(state, instance_id, counter));
                Ok((instance_id, permit))
            }
            RouterMode::Direct => Err(anyhow::anyhow!(
                "Worker ID required for exact dispatch in Direct routing mode"
            )),
            RouterMode::KV => Err(anyhow::anyhow!(
                "select_and_dispatch_exact cannot select workers in KV routing mode"
            )),
            mode => self
                .select_by(mode)
                .map(|selected| (selected.instance_id, selected.permit)),
        }
    }

    fn occupancy_state(&self) -> anyhow::Result<Arc<RoutingOccupancyState>> {
        self.occupancy_state.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "routing occupancy state not initialized for endpoint {}",
                self.client.endpoint.id()
            )
        })
    }

    /*
    pub async fn r#static(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        let subject = self.client.endpoint.subject();
        tracing::debug!("static got subject: {subject}");
        let request = request.map(|req| AddressedRequest::new(req, subject));
        tracing::debug!("router generate");
        self.addressed.generate(request).await
    }
    */

    async fn generate_with_fault_detection(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
    ) -> anyhow::Result<ManyOut<U>> {
        self.generate_with_fault_detection_inner(
            instance_id,
            request,
            fallback,
            OverloadCheck::Required,
        )
        .await
    }

    async fn generate_with_fault_detection_inner(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        overload_check: OverloadCheck,
    ) -> anyhow::Result<ManyOut<U>> {
        self.generate_with_fault_detection_prepared_inner(
            instance_id,
            request,
            fallback,
            overload_check,
            |_, _| Ok(()),
        )
        .await
        .map(|(_, stream)| stream)
    }

    async fn generate_with_fault_detection_prepared<M, F>(
        &self,
        instance_id: u64,
        request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, u64) -> anyhow::Result<M>,
    {
        self.generate_with_fault_detection_prepared_inner(
            instance_id,
            request,
            fallback,
            OverloadCheck::Required,
            |request, instance| prepare(request, instance.id()),
        )
        .await
    }

    async fn generate_with_fault_detection_prepared_inner<M, F>(
        &self,
        instance_id: u64,
        mut request: SingleIn<T>,
        fallback: TransportFallback<'_>,
        overload_check: OverloadCheck,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let route_start = Instant::now();
        let request_id = request.id().to_string();
        let route_trace_context = get_route_trace_context(&request);
        let route_span = if matches!(self.router_mode, RouterMode::KV) {
            tracing::Span::none()
        } else {
            tracing::info_span!(
                target: "request_span",
                "router.route_request",
                otel.kind = "client",
                request_id = %request_id,
                worker_id = tracing::field::Empty,
                router_mode = ?self.router_mode,
                "request.attempt" = tracing::field::Empty,
                "request.outcome" = tracing::field::Empty,
                "migration.is_retry" = tracing::field::Empty,
                "migration.reason" = tracing::field::Empty,
                "migration.from_worker_id" = tracing::field::Empty,
                "migration.tokens_completed" = tracing::field::Empty,
                "cancellation.signal" = tracing::field::Empty,
                "error.type" = tracing::field::Empty,
                otel.status_code = tracing::field::Empty,
                otel.status_description = tracing::field::Empty,
            )
        };
        let (instance_id, address, transport_kind, instance) = match self
            .resolve_transport(instance_id, fallback)
        {
            Ok(resolved) => resolved,
            Err(error) => {
                record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
        if matches!(overload_check, OverloadCheck::Required)
            && let Err(error) = self.check_workers_available(instance_id, &request_id)
        {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }

        let metadata = match prepare(&mut request, &instance) {
            Ok(metadata) => metadata,
            Err(error) => {
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        let establish_timeout = self
            .establish_timeout
            .filter(|_| self.fault_detection_enabled);
        let request = request.map(|req| {
            AddressedRequest::with_instance(req, address, instance)
                .with_establish_timeout(establish_timeout)
        });

        STAGE_DURATION_SECONDS
            .with_label_values(&[STAGE_ROUTE])
            .observe(route_start.elapsed().as_secs_f64());

        let _nvtx_transport = dynamo_nvtx_request_range!(transport_kind, &request_id);
        let stream = self
            .addressed
            .generate(request)
            .instrument(route_span.clone())
            .await;
        let stream = self.wrap_with_fault_detection(stream, instance_id, route_span)?;
        Ok((metadata, stream))
    }

    /// Reject early if the selected worker is overloaded and fault detection
    /// is enabled. The request_id is only used for the debug-level "checked
    /// worker overload state" trace; pass an empty string from callers that
    /// don't have one handy.
    fn check_workers_available(&self, instance_id: u64, request_id: &str) -> anyhow::Result<()> {
        if !self.fault_detection_enabled {
            return Ok(());
        }
        let routing_instances = self.client.routing_instances();
        let selected_worker_overloaded = routing_instances.is_overloaded(instance_id);
        let counts = routing_instances.counts();
        if tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                request_id,
                instance_id,
                router_mode = ?self.router_mode,
                free_workers = counts.free,
                overloaded_workers = counts.overloaded,
                total_workers = counts.discovered,
                selected_worker_overloaded,
                "checked worker overload state"
            );
        }
        if !selected_worker_overloaded {
            return Ok(());
        }
        tracing::warn!(
            instance_id,
            overloaded_workers = counts.overloaded,
            total_workers = counts.discovered,
            "Rejecting request: selected worker is overloaded"
        );
        let cause = PipelineError::ServiceOverloaded(
            "Selected worker is overloaded, please retry later".into(),
        );
        Err(DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("Selected worker is overloaded, please retry later")
            .cause(cause)
            .build()
            .into())
    }

    /// Resolve `(instance_id, address, transport_kind_label, Instance)` for
    /// the selected worker. If that worker has disappeared, apply the caller's
    /// fallback policy. `CannotConnect` is returned when fallback is forbidden
    /// or when a selected fallback disappears before its transport can be
    /// resolved.
    fn resolve_transport(
        &self,
        instance_id: u64,
        fallback: TransportFallback<'_>,
    ) -> anyhow::Result<(u64, String, &'static str, Instance)> {
        use crate::component::TransportType;

        let lookup = |id: u64| {
            self.client.instance_by_id(id).map(|instance| {
                let (addr, kind) = match &instance.transport {
                    TransportType::Tcp(tcp_endpoint) => {
                        (tcp_endpoint.clone(), "transport.tcp.request")
                    }
                    TransportType::Nats(subject) => (subject.clone(), "transport.nats.request"),
                    TransportType::Direct(endpoint) => {
                        (endpoint.clone(), "transport.direct.request")
                    }
                };
                (addr, kind, instance)
            })
        };

        if let Some((addr, kind, inst)) = lookup(instance_id) {
            return Ok((instance_id, addr, kind, inst));
        }
        let allowed_fallback = match fallback {
            TransportFallback::Allow => None,
            TransportFallback::Deny => {
                return Err(DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(format!(
                        "instance_id={instance_id} not found for endpoint {}",
                        self.client.endpoint.id()
                    ))
                    .build()
                    .into());
            }
            TransportFallback::Within(allowed) => Some(allowed),
        };

        let routing_instances = self.client.routing_instances();
        let fallback_id = routing_instances.free_ids().iter().copied().find(|&id| {
            id != instance_id && allowed_fallback.is_none_or(|allowed| allowed.contains(&id))
        });
        match fallback_id {
            Some(id) => {
                tracing::warn!(
                    original_instance = instance_id,
                    fallback_instance = id,
                    "Instance disappeared during routing, reselecting"
                );
                let (addr, kind, inst) = lookup(id).ok_or_else(|| {
                    DynamoError::builder()
                        .error_type(ErrorType::CannotConnect)
                        .message(format!(
                            "Fallback instance {} also not found for endpoint {}",
                            id,
                            self.client.endpoint.id()
                        ))
                        .build()
                })?;
                Ok((id, addr, kind, inst))
            }
            // The selected instance vanished from discovery and no permitted
            // fallback is free. Typed rather than a bare `anyhow!` so
            // `error_type_from_chain` (route spans) and the frontend's status
            // mapping see a real category instead of `unknown`/500.
            //
            // Uniformly `Unavailable`, not a pool-state split: reaching here
            // means *this request's* worker is gone, which is a discovery fact,
            // and `transport_resolution_precedes_stale_overload_check` requires
            // that a vanished instance is never redressed as overload. Nor
            // `CannotConnect`, which stays the signature of exact dispatch
            // (`TransportFallback::Deny`) and must remain distinguishable from a
            // fallback-enabled failure.
            None => Err(DynamoError::builder()
                .error_type(ErrorType::Unavailable)
                .message(format!(
                    "Instance {} not found and no other instances available for endpoint {}",
                    instance_id,
                    self.client.endpoint.id()
                ))
                .build()
                .into()),
        }
    }

    /// Wrap a dispatched stream with fault detection + inactivity timeout.
    /// `is_inhibited` errors trigger `report_instance_down`; the timeout
    /// (driven by `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS`) yields a synthetic
    /// `ResponseTimeout` and quarantines the worker.
    fn wrap_with_fault_detection(
        &self,
        stream: anyhow::Result<ManyOut<U>>,
        instance_id: u64,
        route_span: tracing::Span,
    ) -> anyhow::Result<ManyOut<U>> {
        let stream = match stream {
            Ok(stream) => stream,
            Err(err) => {
                record_route_error(&route_span, err.as_ref());
                if self.fault_detection_enabled {
                    // Overload first: a worker's refusal arrives as the cause
                    // of a pre-stream `CannotConnect`, which on its own would
                    // report a healthy worker down.
                    if let Some(refusal) = worker_overload(err.as_ref()) {
                        match refusal.error_type() {
                            // Backpressure from one DP rank. The worker's other
                            // ranks may still have room, which a lease on the
                            // whole worker would withhold.
                            ErrorType::WorkerRankOverloaded(dp_rank) => tracing::debug!(
                                instance_id,
                                dp_rank,
                                class = %refusal.class(),
                                reason = %refusal.reason(),
                                "Leaving instance routable: overload is limited to one DP rank"
                            ),
                            _ if self.router_mode.is_direct_routing() => tracing::debug!(
                                instance_id,
                                class = %refusal.class(),
                                reason = %refusal.reason(),
                                "Leaving instance routable in direct mode; returning refusal to caller"
                            ),
                            // Backpressure: the worker said "my queue is full,
                            // retry later". A bounded lease prevents an immediate
                            // retry loop. Fresh monitor data clears the lease early.
                            // Lease expiry permits a recovery probe when load events
                            // remain unchanged. This is not a fault quarantine.
                            _ => {
                                tracing::debug!(
                                    instance_id,
                                    class = %refusal.class(),
                                    reason = %refusal.reason(),
                                    "Marking instance overloaded due to backpressure"
                                );
                                self.client.mark_overloaded_immediate(instance_id);
                            }
                        }
                    } else if is_inhibited(err.as_ref()) {
                        tracing::debug!(
                            instance_id,
                            error_type = ?error_type_from_chain(err.as_ref()),
                            "Reporting instance down due to error"
                        );
                        self.client.report_instance_down(instance_id);
                    }
                }
                return Err(err);
            }
        };

        if !self.fault_detection_enabled {
            return Ok(wrap_route_span(stream, route_span));
        }

        let engine_ctx = stream.context();
        let client = self.client.clone();
        let client_for_timeout = self.client.clone();
        let stream = stream.map(move |res| {
            if let Some(err) = res.err()
                && is_inhibited(&err)
            {
                tracing::debug!(
                    instance_id,
                    class = %err.class(),
                    reason = %err.reason(),
                    "Reporting instance down due to migratable error"
                );
                client.report_instance_down(instance_id);
            }
            res
        });

        let stream: Pin<Box<dyn Stream<Item = U> + Send>> =
            if let Some(timeout) = self.response_timeout {
                Box::pin(async_stream::stream! {
                    let mut inner = Box::pin(stream);
                    loop {
                        tokio::select! {
                            biased;
                            item = inner.next() => {
                                match item {
                                    Some(item) => yield item,
                                    None => break,
                                }
                            }
                            _ = tokio::time::sleep(timeout) => {
                                tracing::warn!(
                                    instance_id,
                                    timeout_secs = timeout.as_secs(),
                                    "backend response inactivity timeout — quarantining worker"
                                );
                                client_for_timeout.report_instance_down(instance_id);
                                yield U::from_err(
                                    crate::error::DynamoError::builder()
                                        .error_type(crate::error::ErrorType::ResponseTimeout)
                                        .message("backend response inactivity timeout")
                                        .build()
                                );
                                break;
                            }
                        }
                    }
                })
            } else {
                Box::pin(stream)
            };

        Ok(wrap_route_span(
            ResponseStream::new(stream, engine_ctx),
            route_span,
        ))
    }
}

#[async_trait]
impl<T, U> AsyncEngine<SingleIn<T>, ManyOut<U>, Error> for PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<T>) -> Result<ManyOut<U>, Error> {
        match self.router_mode {
            RouterMode::KV => {
                anyhow::bail!("KV routing should not call generate on PushRouter");
            }
            RouterMode::Direct => {
                anyhow::bail!(
                    "Direct routing should not call generate on PushRouter directly; use RoutingHost"
                );
            }
            RouterMode::DeviceAwareWeighted => self.device_aware_weighted(request).await,
            mode => self.dispatch_by(mode, request).await,
        }
    }
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Bidirectional sibling of [`Self::generate_with_fault_detection`].
    async fn bidirectional_dispatch(
        &self,
        instance_id: u64,
        input: ManyIn<T>,
        mut permit: Option<OccupancyPermit>,
    ) -> anyhow::Result<ManyOut<U>> {
        let route_start = Instant::now();
        let request_id = input.context().id().to_string();
        let route_trace_context = get_route_trace_context(&input);
        let route_span = tracing::info_span!(
            target: "request_span",
            "router.route_request_bidirectional",
            otel.kind = "client",
            request_id = %request_id,
            worker_id = tracing::field::Empty,
            router_mode = ?self.router_mode,
            "request.attempt" = tracing::field::Empty,
            "request.outcome" = tracing::field::Empty,
            "migration.is_retry" = tracing::field::Empty,
            "migration.reason" = tracing::field::Empty,
            "migration.from_worker_id" = tracing::field::Empty,
            "migration.tokens_completed" = tracing::field::Empty,
            "cancellation.signal" = tracing::field::Empty,
            "error.type" = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            otel.status_description = tracing::field::Empty,
        );

        let (instance_id, address, transport_kind, instance) = match self
            .resolve_transport(instance_id, TransportFallback::Allow)
        {
            Ok(resolved) => resolved,
            Err(error) => {
                record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
                record_route_error(&route_span, error.as_ref());
                return Err(error);
            }
        };
        if let Some(permit) = permit.as_mut() {
            permit.retarget(instance_id);
        }
        record_route_span_start(&route_span, route_trace_context.as_deref(), instance_id);
        if let Err(error) = self.check_workers_available(instance_id, &request_id) {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }

        STAGE_DURATION_SECONDS
            .with_label_values(&[STAGE_ROUTE])
            .observe(route_start.elapsed().as_secs_f64());

        let _nvtx_transport = dynamo_nvtx_request_range!(transport_kind, &request_id);
        let setup = self
            .addressed
            .generate_bidirectional(instance, address, input);
        let stream = instrument_bidirectional_setup(&route_span, setup).await;
        let stream = self.wrap_with_fault_detection(stream, instance_id, route_span)?;
        Ok(match permit {
            Some(permit) => permit.into_tracked_stream(stream),
            None => stream,
        })
    }
}

/// Bidirectional `AsyncEngine` impl for streaming-input workloads (e.g. the
/// OpenAI Realtime API). Reserves a sticky worker up front — before any
/// inbound frame is observed — and binds the whole input stream to that
/// worker. KV and Direct modes inherit the same `bail!` invariants as the
/// unary impl.
///
/// **Reserve-before-observe rationale.** The router-mode strategies
/// (`RoundRobin`, `Random`, `LeastLoaded`) don't depend on frame contents, so selection
/// runs immediately and connection setup proceeds in parallel with the
/// client producing its first frame. A client that connects but never
/// sends one still releases the slot via the response-stream-drop path;
/// the dispatch-side `cancel_both` cleanup covers the early-bail case.
#[async_trait]
impl<T, U> AsyncEngine<ManyIn<T>, ManyOut<U>, Error> for PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, input: ManyIn<T>) -> Result<ManyOut<U>, Error> {
        let mode = match self.router_mode {
            RouterMode::KV => {
                anyhow::bail!("KV routing should not call generate on PushRouter");
            }
            RouterMode::Direct => {
                anyhow::bail!(
                    "Direct routing should not call generate on PushRouter directly; use RoutingHost"
                );
            }
            RouterMode::PowerOfTwoChoices | RouterMode::DeviceAwareWeighted => {
                anyhow::bail!(
                    "{:?} routing is not yet supported for bidirectional dispatch",
                    self.router_mode
                );
            }
            mode @ (RouterMode::RoundRobin | RouterMode::Random | RouterMode::LeastLoaded) => mode,
        };

        let selected = self.select_by(mode)?;
        tracing::info!(
            router_mode = mode.telemetry_label(),
            worker_id = selected.instance_id,
            candidate_count = selected.candidate_count,
            load = selected.load,
            "Selected worker"
        );
        self.bidirectional_dispatch(selected.instance_id, input, selected.permit)
            .await
    }
}

struct OccupancyTrackedStream<U: Data + MaybeError> {
    inner: ManyOut<U>,
    reservation: Option<OccupancyReservation>,
}

impl<U: Data + MaybeError> OccupancyTrackedStream<U> {
    fn release(&mut self) {
        drop(self.reservation.take());
    }
}

impl<U: Data + MaybeError> Drop for OccupancyTrackedStream<U> {
    fn drop(&mut self) {
        self.release();
    }
}

impl<U: Data + MaybeError> std::fmt::Debug for OccupancyTrackedStream<U> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OccupancyTrackedStream")
            .field(
                "instance_id",
                &self
                    .reservation
                    .as_ref()
                    .map(OccupancyReservation::worker_id),
            )
            .finish()
    }
}

impl<U: Data + MaybeError> Stream for OccupancyTrackedStream<U> {
    type Item = U;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.inner.as_mut().poll_next(cx);
        if matches!(&poll, Poll::Ready(None))
            || matches!(&poll, Poll::Ready(Some(item)) if item.err().is_some())
        {
            self.release();
        }
        poll
    }
}

impl<U: Data + MaybeError> AsyncEngineContextProvider for OccupancyTrackedStream<U> {
    fn context(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.context()
    }
}

impl<U: Data + MaybeError> crate::engine::AsyncEngineStream<U> for OccupancyTrackedStream<U> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        DistributedRuntime, Runtime,
        distributed::DistributedConfig,
        error::DynamoError,
        pipeline::{
            RequestStream, ResponseStream,
            context::{Context, Controller},
            network::egress::route_span,
        },
    };
    use serde::{Deserialize, Serialize};

    /// A stand-in for the router-mode plugins, which own and test the real algorithms. It
    /// rotates through the instances, or takes the least loaded (first on ties) when it reads
    /// load, so these tests exercise transport, occupancy and fallback.
    struct TestSelector {
        reads_load: bool,
        cursor: AtomicUsize,
    }

    impl TestSelector {
        fn new(reads_load: bool) -> Self {
            Self {
                reads_load,
                cursor: AtomicUsize::new(0),
            }
        }
    }

    impl InstanceSelector for TestSelector {
        fn reads_active_requests(&self) -> bool {
            self.reads_load
        }

        fn select_instance(
            &self,
            instance_ids: &[u64],
            active_requests: &dyn Fn(u64) -> u64,
            preview: bool,
        ) -> Option<u64> {
            if self.reads_load {
                return instance_ids
                    .iter()
                    .copied()
                    .min_by_key(|id| active_requests(*id));
            }
            let cursor = if preview {
                self.cursor.load(Ordering::Relaxed)
            } else {
                self.cursor.fetch_add(1, Ordering::Relaxed)
            };
            instance_ids.get(cursor % instance_ids.len()).copied()
        }
    }

    fn test_selectors() -> ModeSelectors {
        Arc::new(|mode| {
            mode.picks_with_selector().then(|| {
                Arc::new(TestSelector::new(mode.requires_occupancy())) as Arc<dyn InstanceSelector>
            })
        })
    }

    impl<T, U> PushRouter<T, U>
    where
        T: Data + Serialize,
        U: Data + for<'de> Deserialize<'de> + MaybeError,
    {
        async fn for_test(client: Client, router_mode: RouterMode) -> anyhow::Result<Self> {
            Self::from_client_with_options(
                client,
                router_mode,
                PushRouterOptions {
                    selectors: Some(test_selectors()),
                    ..PushRouterOptions::default()
                },
            )
            .await
        }
    }

    #[derive(Clone, Debug, Deserialize, Serialize)]
    struct TestResponse {
        error: Option<DynamoError>,
    }

    impl MaybeError for TestResponse {
        fn from_err(err: impl std::error::Error + 'static) -> Self {
            Self {
                error: Some(DynamoError::from(
                    Box::new(err) as Box<dyn std::error::Error + 'static>
                )),
            }
        }

        fn err(&self) -> Option<DynamoError> {
            self.error.clone()
        }
    }

    fn assert_cannot_connect(error: &anyhow::Error) {
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::CannotConnect], &[]),
            "expected CannotConnect error, got: {error}"
        );
        assert!(
            !match_error_chain(error.as_ref(), &[ErrorType::ResourceExhausted], &[]),
            "CannotConnect failure must not be masked as ResourceExhausted: {error}"
        );
    }

    fn assert_not_cannot_connect(error: &anyhow::Error) {
        assert!(
            !match_error_chain(error.as_ref(), &[ErrorType::CannotConnect], &[]),
            "fallback-enabled failure must preserve its existing error semantics: {error}"
        );
    }

    /// The no-permitted-fallback path must carry a typed `Unavailable`, not a
    /// bare `anyhow!`. Asserted through `error_type_from_chain` because that is
    /// what route spans and the frontend's 503 mapping actually call: an
    /// untyped error classifies as `Unknown` there and is exported as
    /// `error.type=unknown` / HTTP 500.
    fn assert_unavailable(error: &anyhow::Error) {
        assert_eq!(
            route_span::error_type_from_chain(error.as_ref()),
            ErrorType::Unavailable,
            "no-permitted-fallback failure must be typed Unavailable, got: {error}"
        );
        assert_not_cannot_connect(error);
    }

    struct StaticMultimodalCacheIndex {
        worker_id: u64,
    }

    impl MultimodalCacheIndex for StaticMultimodalCacheIndex {
        fn workers_with_cache_key_hits(&self, cache_keys: &[String]) -> Vec<(u64, usize)> {
            vec![(self.worker_id, cache_keys.len())]
        }

        fn remove_worker(&self, _worker_id: u64) {}
    }

    #[test]
    fn router_mode_telemetry_labels_are_stable() {
        assert_eq!(RouterMode::RoundRobin.telemetry_label(), "round-robin");
        assert_eq!(RouterMode::Random.telemetry_label(), "random");
        assert_eq!(
            RouterMode::PowerOfTwoChoices.telemetry_label(),
            "power-of-two-choices"
        );
        assert_eq!(RouterMode::KV.telemetry_label(), "kv");
        assert_eq!(RouterMode::Direct.telemetry_label(), "direct");
        assert_eq!(RouterMode::LeastLoaded.telemetry_label(), "least-loaded");
        assert_eq!(
            RouterMode::DeviceAwareWeighted.telemetry_label(),
            "device-aware-weighted"
        );
    }

    #[test]
    fn selectors_resolve_once_per_mode_and_are_required_for_picking_modes() {
        let modes = |resolved: Vec<(RouterMode, Arc<dyn InstanceSelector>)>| {
            resolved
                .into_iter()
                .map(|(mode, _)| mode)
                .collect::<Vec<_>>()
        };
        let selectors = test_selectors();
        assert_eq!(
            modes(resolve_selectors(RouterMode::KV, Some(&selectors), None).unwrap()),
            [RouterMode::RoundRobin, RouterMode::Random]
        );
        assert_eq!(
            modes(resolve_selectors(RouterMode::RoundRobin, Some(&selectors), None).unwrap()),
            [RouterMode::RoundRobin, RouterMode::Random]
        );
        assert_eq!(
            modes(resolve_selectors(RouterMode::LeastLoaded, Some(&selectors), None).unwrap()),
            [
                RouterMode::LeastLoaded,
                RouterMode::RoundRobin,
                RouterMode::Random
            ]
        );
        assert!(
            resolve_selectors(RouterMode::Direct, None, None)
                .unwrap()
                .is_empty()
        );
        assert!(resolve_selectors(RouterMode::RoundRobin, None, None).is_err());
    }

    #[test]
    fn occupancy_permit_decrements_before_stream_creation() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(42);
        let permit = OccupancyPermit::from_counter(state.clone(), 42, counter);
        assert_eq!(state.load(42), 1);
        drop(permit);
        assert_eq!(state.load(42), 0);
    }

    #[test]
    fn occupancy_tracked_stream_decrements_on_drop() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let permit = OccupancyPermit::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let stream = permit.into_tracked_stream(ResponseStream::new(
            Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
            ctx,
        ));
        assert_eq!(state.load(7), 1);
        drop(stream);
        assert_eq!(state.load(7), 0);
    }

    #[tokio::test]
    async fn occupancy_tracked_stream_decrements_on_completion() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let permit = OccupancyPermit::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let mut stream = permit.into_tracked_stream(ResponseStream::new(
            Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
            ctx,
        ));

        assert!(stream.next().await.unwrap().err().is_none());
        assert_eq!(state.load(7), 1);
        assert!(stream.next().await.is_none());
        assert_eq!(state.load(7), 0);
        drop(stream);
        assert_eq!(state.load(7), 0, "drop must not release twice after EOF");
    }

    #[tokio::test]
    async fn occupancy_tracked_stream_releases_before_yielding_error() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let permit = OccupancyPermit::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let error = DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("worker queue full")
            .build();
        let mut stream = permit.into_tracked_stream(ResponseStream::new(
            Box::pin(tokio_stream::iter(vec![TestResponse {
                error: Some(error),
            }])),
            ctx,
        ));

        let response = stream.next().await.expect("error response");
        assert!(response.err().is_some());
        assert_eq!(
            state.load(7),
            0,
            "occupancy must be released before retry observes the error"
        );
    }

    #[test]
    fn same_id_readd_keeps_existing_permit_accounting() {
        let state = Arc::new(RoutingOccupancyState::default());
        state.retain(&[7]);
        let old_counter = state.increment(7);
        let old_permit = OccupancyPermit::from_counter(state.clone(), 7, old_counter);

        state.retain(&[]);
        assert_eq!(state.load(7), 1);
        state.retain(&[7]);
        let new_permit = OccupancyPermit::acquire(state.clone(), 7);
        assert_eq!(state.load(7), 2);

        drop(old_permit);
        assert_eq!(
            state.load(7),
            1,
            "re-added worker must retain the still-live request"
        );
        drop(new_permit);
        assert_eq!(state.load(7), 0);
    }

    /// A mid-generation stream end means the worker dropped the request, so it
    /// must quarantine — otherwise a migration retry can reselect the same
    /// worker before discovery removal catches up.
    ///
    /// This pins `is_inhibited` against the migration layer's migratable set:
    /// a worker fault that is migratable must also inhibit, or migration
    /// bounces off the same dead worker.
    #[test]
    fn stream_incomplete_quarantines_the_worker() {
        let err = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::StreamIncomplete))
            .message("stream ended before generation completed")
            .build();
        assert!(
            is_inhibited(&err),
            "StreamIncomplete must inhibit; it is migratable, so leaving it out \
             lets a retry reselect the failed worker"
        );

        let cancelled = DynamoError::builder()
            .error_type(ErrorType::Cancelled)
            .message("client went away")
            .build();
        assert!(
            !is_inhibited(&cancelled),
            "client cancellation is not a worker fault"
        );
    }

    #[test]
    fn worker_unavailable_quarantines_the_worker() {
        let err = DynamoError::builder()
            .error_type(ErrorType::WorkerUnavailable)
            .message("Server unavailable: unknown endpoint a/generate")
            .build();
        assert!(is_inhibited(&err));
    }

    #[test]
    fn transport_failure_with_raw_cause_quarantines_the_worker() {
        let error = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("NATS request failed")
            .cause(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "connection refused",
            ))
            .build();

        assert!(is_inhibited(&error), "{error:#}");
    }

    /// A worker's admission refusal as the gate raises it, in process: for
    /// the whole worker, or for DP rank `dp_rank` alone.
    fn refusal(dp_rank: Option<u32>) -> DynamoError {
        DynamoError::builder()
            .error_type(
                dp_rank.map_or(ErrorType::WorkerOverloaded, ErrorType::WorkerRankOverloaded),
            )
            .message("Server overloaded: worker at capacity")
            .build()
    }

    /// The same refusal as the request plane delivers it: carried as JSON in
    /// the response prologue, then made the cause of a pre-stream
    /// `CannotConnect`.
    fn admission_refusal(dp_rank: Option<u32>) -> DynamoError {
        use crate::pipeline::network::{ResponseStreamPrologue, StreamPrologueError};

        let prologue = ResponseStreamPrologue {
            error: Some("Server overloaded: worker at capacity".to_string()),
            typed_error: Some(refusal(dp_rank)),
        };
        let delivered: ResponseStreamPrologue =
            serde_json::from_slice(&serde_json::to_vec(&prologue).unwrap()).unwrap();
        crate::pipeline::network::egress::addressed_router::pre_stream_failure_error(
            StreamPrologueError::new(
                "Server overloaded: worker at capacity",
                delivered
                    .typed_error
                    .expect("the prologue keeps the typed refusal"),
            ),
        )
    }

    /// The overload is found through the `CannotConnect` that wraps it — by
    /// its reason, since the wire decodes its legacy type as the pool-wide
    /// `ResourceExhausted` — and it never inhibits the worker, whether it
    /// applies to the whole worker or names one DP rank, which it keeps.
    /// Pool-wide exhaustion is not a worker's refusal, and a `CannotConnect`
    /// without one is still a connection fault.
    #[test]
    fn a_wrapped_overload_is_backpressure_not_a_fault() {
        let delivered = admission_refusal(None);
        assert_eq!(
            delivered.error_type(),
            ErrorType::CannotConnect,
            "the outer type is unchanged"
        );
        let cause = std::error::Error::source(&delivered)
            .and_then(|source| source.downcast_ref::<DynamoError>())
            .expect("the worker's refusal is the cause");
        assert_eq!(cause.error_type(), ErrorType::ResourceExhausted);
        assert_eq!(cause.reason().as_str(), WORKER_OVERLOADED_REASON);
        assert!(is_worker_overloaded(&delivered));
        assert!(!is_inhibited(&delivered));

        let rank = admission_refusal(Some(4));
        assert_eq!(rank.error_type(), ErrorType::CannotConnect);
        assert!(!is_inhibited(&rank));
        assert_eq!(
            worker_overload(&rank).unwrap().error_type(),
            ErrorType::WorkerRankOverloaded(4)
        );

        let local = refusal(None);
        assert_eq!(local.reason().as_str(), WORKER_OVERLOADED_REASON);
        assert!(is_worker_overloaded(&local));
        assert!(!is_inhibited(&local));

        let pool_exhausted = DynamoError::builder()
            .error_type(ErrorType::ResourceExhausted)
            .message("All workers are busy, please retry later")
            .build();
        assert!(!is_worker_overloaded(&pool_exhausted));

        let connection_failure = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("connection refused")
            .build();
        assert!(!is_worker_overloaded(&connection_failure));
        assert!(is_inhibited(&connection_failure));
    }

    /// Through the router's own fault detection, on one client: a refusal
    /// that names one DP rank leaves the worker selectable for its other work,
    /// while a whole-worker refusal — as an older worker's, which names none,
    /// also is — marks it overloaded, except in direct mode. Time is held still
    /// throughout, so no lease can lapse between a refusal and the check after
    /// it. Neither reports the worker down; a real connection failure still does.
    #[tokio::test]
    async fn fault_detection_marks_only_a_whole_worker_refusal_overloaded_and_never_down() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_admission_refusal_fault_detection".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        assert!(poll_until(|| client.instance_ids_avail().contains(&instance_id)).await);
        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let direct =
            PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::Direct)
                .await
                .unwrap();

        let refuse = |router: &PushRouter<u64, TestResponse>, dp_rank: Option<u32>| {
            let error = router
                .wrap_with_fault_detection(
                    Err(admission_refusal(dp_rank).into()),
                    instance_id,
                    tracing::Span::none(),
                )
                .expect_err("the refusal propagates");
            assert!(
                is_worker_overloaded(error.as_ref()),
                "the overload survives for the frontend to map"
            );
        };
        let overloaded = || {
            client
                .overloaded_instance_ids()
                .is_some_and(|overloaded| overloaded.contains(&instance_id))
        };

        tokio::time::pause();
        refuse(&direct, None);
        assert!(!overloaded(), "a refusal in direct mode marks nothing");
        refuse(&router, Some(4));
        assert!(!overloaded(), "a refusal for one rank marks nothing");
        assert!(
            router
                .check_workers_available(instance_id, "sibling")
                .is_ok(),
            "so the same router still dispatches the worker's other work"
        );
        refuse(&router, None);
        assert!(overloaded(), "a whole-worker refusal marks it overloaded");
        assert!(
            router.check_workers_available(instance_id, "next").is_err(),
            "so the same router holds new work for it back"
        );
        tokio::time::resume();
        assert!(
            client.instance_ids_avail().contains(&instance_id),
            "a refusing worker is never reported down"
        );

        let connection_failure = DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("connection refused")
            .build();
        let _ = router.wrap_with_fault_detection(
            Err(connection_failure.into()),
            instance_id,
            tracing::Span::none(),
        );
        assert!(
            !client.instance_ids_avail().contains(&instance_id),
            "a real connection failure still reports the worker down"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn fault_detection_logs_do_not_expose_worker_diagnostics() {
        use std::io::{Read, Seek, SeekFrom};
        use tracing::instrument::WithSubscriber;

        let _interest_guard = crate::test_utils::tracing_interest_guard();
        const SECRET: &str = "opaque:///private-reference?token=private-token";
        let (client, rt) = options_test_client("test_fault_log_privacy").await;
        let instance_id = client.instance_ids()[0];
        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let direct = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::Direct)
            .await
            .unwrap();
        let mut output = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .without_time()
            .with_ansi(false)
            .with_writer(output.try_clone().unwrap())
            .finish();

        async {
            for (router, dp_rank) in [(&direct, None), (&router, Some(4)), (&router, None)] {
                let error = DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(SECRET)
                    .cause(
                        DynamoError::builder()
                            .error_type(dp_rank.map_or(
                                ErrorType::WorkerOverloaded,
                                ErrorType::WorkerRankOverloaded,
                            ))
                            .message(SECRET)
                            .build(),
                    )
                    .build();
                let returned = router
                    .wrap_with_fault_detection(
                        Err(error.into()),
                        instance_id,
                        tracing::Span::none(),
                    )
                    .unwrap_err();
                assert!(returned.to_string().contains(SECRET));
                assert!(is_worker_overloaded(returned.as_ref()));
            }
            let fault = DynamoError::builder()
                .error_type(ErrorType::CannotConnect)
                .message(SECRET)
                .build();
            let returned = router
                .wrap_with_fault_detection(
                    Err(fault.clone().into()),
                    instance_id,
                    tracing::Span::none(),
                )
                .unwrap_err();
            assert!(returned.to_string().contains(SECRET));
            let response = TestResponse::from_err(fault);
            let input = ResponseStream::new(
                Box::pin(tokio_stream::iter([response])),
                Context::new(()).context(),
            );
            let mut stream = router
                .wrap_with_fault_detection(Ok(input), instance_id, tracing::Span::none())
                .unwrap();
            let returned = stream.next().await.unwrap().err().unwrap();
            assert_eq!(returned.message(), SECRET);
        }
        .with_subscriber(subscriber)
        .await;

        output.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        output.read_to_string(&mut logs).unwrap();
        assert!(logs.contains("Leaving instance"), "{logs}");
        assert!(logs.contains("Marking instance"), "{logs}");
        assert!(logs.contains("Reporting instance"), "{logs}");
        for secret in [SECRET, "private-reference", "private-token"] {
            assert!(!logs.contains(secret), "worker diagnostic leaked: {logs}");
        }
        assert!(logs.contains("capacity.worker_overloaded"), "{logs}");
        assert!(
            logs.contains(&format!("instance_id={instance_id}")),
            "{logs}"
        );
        rt.shutdown();
    }

    #[test]
    fn pre_stream_failure_preserves_worker_health_classification() {
        use crate::pipeline::network::{
            StreamPrologueError, egress::addressed_router::pre_stream_failure_error,
        };

        for (error_type, expected_type, is_worker_fault) in [
            (ErrorType::InvalidRequest, ErrorType::InvalidRequest, false),
            (
                ErrorType::InvalidArgument,
                ErrorType::InvalidArgument,
                false,
            ),
            (
                ErrorType::Backend(BackendError::InvalidArgument),
                ErrorType::Backend(BackendError::InvalidArgument),
                false,
            ),
            (ErrorType::Conflict, ErrorType::CannotConnect, false),
            (ErrorType::NotImplemented, ErrorType::NotImplemented, false),
            (ErrorType::Internal, ErrorType::CannotConnect, true),
            (
                ErrorType::Backend(BackendError::Unknown),
                ErrorType::CannotConnect,
                true,
            ),
            (ErrorType::CannotConnect, ErrorType::CannotConnect, true),
            (ErrorType::Unavailable, ErrorType::CannotConnect, true),
        ] {
            let rejection = DynamoError::builder()
                .error_type(error_type)
                .message("native request failed")
                .build();
            let error =
                pre_stream_failure_error(StreamPrologueError::new("Generate Error", rejection));
            assert_eq!(is_inhibited(&error), is_worker_fault, "{error_type:?}");
            assert_eq!(
                crate::pipeline::network::egress::route_span::error_type_from_chain(&error),
                expected_type,
                "unexpected route classification for {error_type:?}: {error}"
            );
        }
    }

    #[test]
    fn occupancy_permits_track_inflight_counts_with_shared_tracker() {
        let state = Arc::new(RoutingOccupancyState::default());
        let mut permits = Vec::new();
        for selected in [1, 2, 1, 2, 1] {
            permits.push(OccupancyPermit::acquire(state.clone(), selected));
        }

        let total = state.load(1) + state.load(2);
        assert_eq!(total, 5, "5 in-flight requests should be tracked");

        drop(permits);
        let total = state.load(1) + state.load(2);
        assert_eq!(total, 0, "All guards dropped, counts should be 0");
    }

    #[tokio::test]
    async fn load_reading_selection_books_its_pick_until_the_permit_drops() {
        let state = Arc::new(RoutingOccupancyState::default());
        state.increment(1);
        state.increment(1);
        state.increment(2);

        let selector = TestSelector::new(true);
        let selection = state
            .select_and_reserve_with(&[1, 2, 3], |active_requests| {
                selector
                    .select_instance(&[1, 2, 3], active_requests, false)
                    .ok_or(())
            })
            .unwrap();
        let selected = selection.worker_id();
        assert_eq!(selected, 3);

        let permit = OccupancyPermit::from_reservation(selection.into_reservation());
        assert_eq!(state.load(selected), 1);
        drop(permit);
        assert_eq!(state.load(selected), 0);
    }

    #[tokio::test]
    async fn bidirectional_generate_bails_with_no_instances() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_no_instances".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail when no instances are registered"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_bails_for_kv_router_mode() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_kv_mode".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::KV)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail for RouterMode::KV"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("KV") || err_msg.contains("kv"),
            "error should mention KV: got {err_msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_bails_for_direct_router_mode() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_direct_mode".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::from_client(client, RouterMode::Direct)
            .await
            .unwrap();

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let result = router.generate(input).await;
        assert!(
            result.is_err(),
            "bidirectional generate must bail for RouterMode::Direct"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("Direct") || err_msg.contains("direct"),
            "error should mention Direct: got {err_msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_generate_rejects_unsupported_load_aware_modes() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_bidi_load_aware".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();

        for mode in [RouterMode::DeviceAwareWeighted] {
            let endpoint = component.endpoint("test_endpoint".to_string());
            let client = endpoint.client().await.unwrap();
            let router = PushRouter::<u64, TestResponse>::for_test(client, mode)
                .await
                .unwrap();

            let input: ManyIn<u64> =
                Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
            let result = router.generate(input).await;
            assert!(
                result.is_err(),
                "bidirectional generate must reject {mode:?} (not yet supported)"
            );
            let err_msg = format!("{:?}", result.unwrap_err());
            assert!(
                err_msg.contains("not yet supported for bidirectional dispatch"),
                "error should explain the mode is unsupported, not 'no instances': got {err_msg}"
            );
        }

        rt.shutdown();
    }

    #[tokio::test]
    async fn bidirectional_least_loaded_tracks_session_occupancy_until_closed() {
        struct EchoBidiDispatch {
            picked: std::sync::Mutex<Vec<u64>>,
            fail_next: std::sync::atomic::AtomicBool,
        }

        #[async_trait]
        impl StreamingDispatch<u64, TestResponse> for EchoBidiDispatch {
            async fn generate(
                &self,
                _request: SingleIn<AddressedRequest<u64>>,
            ) -> Result<ManyOut<TestResponse>, Error> {
                unreachable!("bidirectional test only")
            }

            async fn generate_bidirectional(
                &self,
                instance: Instance,
                _address: String,
                input: ManyIn<u64>,
            ) -> Result<ManyOut<TestResponse>, Error> {
                self.picked.lock().unwrap().push(instance.id());
                if self.fail_next.swap(false, Ordering::SeqCst) {
                    return Err(DynamoError::builder()
                        .error_type(ErrorType::Cancelled)
                        .message("session cancelled")
                        .build()
                        .into());
                }
                let ctx = input.context();
                let (stream, _) = input.into_parts();
                let stream = stream.take().unwrap();
                let out = stream.map(|_| TestResponse { error: None });
                Ok(ResponseStream::new(Box::pin(out), ctx))
            }
        }

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_bidi_least_loaded".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let id = endpoint.id();
        for (instance_id, url) in [(101u64, "http://a:1"), (202u64, "http://b:1")] {
            drt.discovery()
                .register_instance(crate::discovery::DiscoveryInstance::Endpoint(Instance {
                    namespace: id.namespace.clone(),
                    component: id.component.clone(),
                    endpoint: id.name.clone(),
                    instance_id,
                    transport: crate::component::TransportType::Direct(url.to_string()),
                    device_type: None,
                    request_plane_codec: None,
                }))
                .await
                .unwrap();
        }
        let client = endpoint.client().await.unwrap();
        assert!(poll_until(|| client.instance_ids().len() == 2).await);

        let dispatch = Arc::new(EchoBidiDispatch {
            picked: std::sync::Mutex::new(Vec::new()),
            fail_next: std::sync::atomic::AtomicBool::new(false),
        });
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::LeastLoaded,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let (tx1, rx1) = tokio::sync::mpsc::channel(4);
        let in1: ManyIn<u64> = Context::new(RequestStream::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx1),
        )));
        let mut s1 = router.generate(in1).await.unwrap();
        let first = *dispatch.picked.lock().unwrap().last().unwrap();
        let other = if first == 101 { 202 } else { 101 };
        assert_eq!(router.occupancy_for_test(first), 1);
        assert_eq!(router.occupancy_for_test(other), 0);

        // Sending normal frames keeps occupancy pinned at 1 for the entire session.
        tx1.send(1).await.unwrap();
        assert!(s1.next().await.unwrap().err().is_none());
        assert_eq!(router.occupancy_for_test(first), 1);

        // A second concurrent session goes to the idle worker.
        let (tx2, rx2) = tokio::sync::mpsc::channel(4);
        let in2: ManyIn<u64> = Context::new(RequestStream::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx2),
        )));
        let s2 = router.generate(in2).await.unwrap();
        assert_eq!(*dispatch.picked.lock().unwrap().last().unwrap(), other);
        assert_eq!(router.occupancy_for_test(first), 1);
        assert_eq!(router.occupancy_for_test(other), 1);

        // Dropping session 2 releases its occupancy immediately.
        drop(tx2);
        drop(s2);
        assert_eq!(router.occupancy_for_test(other), 0);
        assert_eq!(router.occupancy_for_test(first), 1);

        // A failed setup releases its occupancy immediately.
        dispatch.fail_next.store(true, Ordering::SeqCst);
        let in_fail: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        assert!(router.generate(in_fail).await.is_err());
        assert_eq!(router.occupancy_for_test(other), 0);

        // Closing session 1 to EOF releases its occupancy.
        drop(tx1);
        assert!(s1.next().await.is_none());
        assert_eq!(router.occupancy_for_test(first), 0);

        rt.shutdown();
    }

    #[tokio::test]
    async fn least_loaded_peek_returns_available_worker_select_stays_none() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_least_loaded_router".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::LeastLoaded)
            .await
            .unwrap();

        // LeastLoaded selection tracks request occupancy, so the advisory API is
        // separate from select_next_worker().
        assert_eq!(router.select_next_worker(), None);
        assert!(
            router.peek_next_worker().is_some(),
            "LeastLoaded peek must return the available worker for disagg bootstrap"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn exact_selection_releases_occupancy_when_preparation_fails() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_exact_prepare_failure".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::LeastLoaded)
            .await
            .unwrap();
        let state = router.occupancy_state.clone().unwrap();
        let result = router
            .select_and_dispatch_exact(SingleIn::new(42), None, |_, _| {
                Err::<(), _>(anyhow::anyhow!("metadata preparation failed"))
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            state.load(worker_id),
            0,
            "preparation failure must release the selected worker"
        );
        rt.shutdown();
    }

    #[tokio::test]
    async fn exact_dispatch_revalidates_overload_after_preparation() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_exact_overload_revalidation".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::LeastLoaded)
                .await
                .unwrap();
        let state = router.occupancy_state.clone().unwrap();
        let result = router
            .select_and_dispatch_exact(SingleIn::new(42), Some(worker_id), |_, worker_id| {
                client.set_overloaded_instances(&[worker_id]);
                Ok(())
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            state.load(worker_id),
            0,
            "validation failure must release the selected worker"
        );
        rt.shutdown();
    }

    #[tokio::test]
    async fn transport_resolution_precedes_stale_overload_check() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_transport_precedes_stale_overload".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        let stale_id = 99999;
        client.override_instance_avail(vec![stale_id]);
        client.set_overloaded_instances(&[stale_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let unary_error = router
            .direct(SingleIn::new(42), stale_id)
            .await
            .unwrap_err();
        assert_cannot_connect(&unary_error);

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let bidirectional_error = router
            .bidirectional_dispatch(stale_id, input, None)
            .await
            .unwrap_err();
        assert_not_cannot_connect(&bidirectional_error);
        assert!(
            !match_error_chain(
                bidirectional_error.as_ref(),
                &[ErrorType::ResourceExhausted],
                &[]
            ),
            "transport resolution must precede the stale overload check: {bidirectional_error}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn selected_overloaded_worker_is_rejected_before_dispatch() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_selected_overloaded_worker_rejected".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        for _ in 0..10 {
            if client.instance_ids_avail().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }
        assert!(
            client.instance_ids_avail().contains(&worker_id),
            "worker should be routable before marking it overloaded"
        );

        client.set_overloaded_instances(&[worker_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let result = router.generate(SingleIn::new(42u64)).await;
        assert!(result.is_err());
        let msg = format!("{}", result.unwrap_err());
        // With pre-selection filtering on free_ids, the single-overloaded-worker
        // case is now caught before selection rather than after — the chosen
        // worker is never overloaded because the candidate pool excludes it.
        // The post-selection check in route() remains as a race-condition
        // backstop.
        assert!(
            msg.contains("All workers are busy"),
            "expected empty-free-pool rejection, got: {msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn direct_within_rejects_overloaded_constrained_target() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_direct_within_overload_rejection".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();
        client.set_overloaded_instances(&[worker_id]);

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();
        let allowed = HashSet::from([worker_id]);
        let error = router
            .direct_within(SingleIn::new(42), worker_id, Some(&allowed))
            .await
            .unwrap_err();

        // A *selected* worker being overloaded is single-worker overload, distinct
        // from pool-wide exhaustion: migration may retry elsewhere. Previously
        // both collapsed to ResourceExhausted, which blocked that retry.
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::WorkerOverloaded],
            &[]
        ));
        assert!(
            error.to_string().contains("Selected worker is overloaded"),
            "expected overload rejection, got: {error}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn no_workers_is_reported_as_unavailable() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_no_workers_unavailable".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let error = router.generate(SingleIn::new(42)).await.unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::Unavailable],
            &[]
        ));

        rt.shutdown();
    }

    #[tokio::test]
    async fn round_robin_excludes_overloaded_workers_from_candidates() {
        // Long reconcile interval so the synthetic override below survives
        // the test. We still register a real endpoint instance up front so
        // the initial reconcile (which fires immediately when the monitor
        // task spawns) settles on a non-empty source — without that, the
        // first reconcile would clobber the override before it takes effect.
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_round_robin_excludes_overloaded".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let real_id = instances[0].id();
        for _ in 0..50 {
            if client.instance_ids_avail().contains(&real_id) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Now override with two synthetic IDs and mark one overloaded.
        // round_robin must never select the overloaded one — that's the
        // whole point of selecting from free_ids instead of routable_ids.
        // The post-selection overload check in route() would otherwise return 529
        // one of N requests on each pass, which is the bug this PR closes
        // for non-KV selectors.
        client.override_instance_avail(vec![1, 2]);
        client.set_overloaded_instances(&[1]);

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        // Round-robin over N requests should land on worker 2 every time.
        // We use peek_next_worker for a side-effect-free probe.
        for _ in 0..6 {
            let selected = router
                .peek_next_worker()
                .expect("peek should succeed with a free worker");
            assert_eq!(
                selected, 2,
                "overloaded worker 1 must not appear in the candidate set"
            );
        }

        rt.shutdown();
    }

    #[tokio::test]
    async fn device_aware_weighted_peek_returns_available_worker_select_stays_none() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_device_aware_router".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router =
            PushRouter::<u64, TestResponse>::from_client(client, RouterMode::DeviceAwareWeighted)
                .await
                .unwrap();

        // DeviceAwareWeighted degenerates to least-loaded for peek (device-class
        // partitioning happens at dispatch); select_next_worker stays None.
        assert_eq!(router.select_next_worker(), None);
        assert!(
            router.peek_next_worker().is_some(),
            "DeviceAwareWeighted peek must return the available worker for disagg bootstrap"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn device_aware_exact_selection_preserves_full_multimodal_cache_hit() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_device_aware_affinity_cache".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let cache_worker = client.wait_for_instances().await.unwrap()[0].id();

        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client,
            RouterMode::DeviceAwareWeighted,
            PushRouterOptions {
                multimodal_cache_indexer: Some(Arc::new(StaticMultimodalCacheIndex {
                    worker_id: cache_worker,
                })),
                multimodal_cache_key_extractor: Some(Arc::new(|_| vec!["image-key".to_string()])),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let selection = router.select_device_aware_and_reserve(&42, None).unwrap();
        assert_eq!(selection.worker_id(), cache_worker);
        assert!(
            selection.into_reservation().is_none(),
            "full cache hits bypass occupancy charging"
        );

        rt.shutdown();
    }

    /// Direct dispatch honors an upstream-selected worker even after local inhibition.
    #[tokio::test]
    async fn direct_dispatch_ignores_local_inhibition() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_direct_bypasses_inhibition".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        // KV routing selects upstream and dispatches through PushRouter::direct.
        let router = PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::KV)
            .await
            .unwrap();

        client.report_instance_down(instance_id);
        assert!(
            !client.instance_ids_avail().contains(&instance_id),
            "precondition: worker should be locally inhibited"
        );

        let result = router
            .direct_within_prepared(
                SingleIn::new(42),
                instance_id,
                None,
                |_, selected_instance_id| {
                    assert_eq!(selected_instance_id, instance_id);
                    Err::<(), _>(anyhow::anyhow!("direct prepare sentinel"))
                },
            )
            .await;
        let error = match result {
            Ok(_) => panic!("direct dispatch should reach request preparation"),
            Err(error) => error,
        };
        assert_eq!(error.to_string(), "direct prepare sentinel");

        let missing_instance_id = instance_id.wrapping_add(1);
        let result = router
            .direct_within_prepared(SingleIn::new(42), missing_instance_id, None, |_, _| {
                Ok::<(), anyhow::Error>(())
            })
            .await;
        let error = match result {
            Ok(_) => panic!("direct dispatch should reject a worker absent from discovery"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains(&format!("instance_id={missing_instance_id} not found")),
            "unexpected missing-worker error: {error}"
        );

        rt.shutdown();
    }

    /// When the router selects an instance that has deregistered between selection
    /// and transport resolution, it should fall back to another available instance
    /// rather than returning a 500 error.
    #[tokio::test]
    async fn transport_resolution_falls_back_when_selected_instance_disappears() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_transport_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        // Register one real instance so it appears in instance_source.
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let real_id = client.instance_ids()[0];

        // Inject a stale ID into instance_avail that does NOT exist in
        // instance_source. This simulates the race window where an instance
        // deregistered after selection but before transport resolution.
        let stale_id = real_id + 1000;
        client.override_instance_avail(vec![stale_id, real_id]);

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();

        // Exercise transport resolution directly. Sending a request to this
        // registration would wait forever because the test intentionally has
        // no worker handler.
        let (resolved_id, _, _, _) = router
            .resolve_transport(stale_id, TransportFallback::Allow)
            .expect("normal routing should fall back from a stale worker");
        assert_eq!(resolved_id, real_id);

        rt.shutdown();
    }

    #[tokio::test]
    async fn prepared_dispatch_observes_worker_after_transport_fallback() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_prepared_transport_fallback".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let real_id = client.wait_for_instances().await.unwrap()[0].id();
        let stale_id = real_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, real_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::LeastLoaded)
            .await
            .unwrap();
        let state = router.occupancy_state.clone().unwrap();
        state.increment(real_id);
        let state_for_prepare = state.clone();
        let observed = Arc::new(AtomicU64::new(0));
        let observed_for_prepare = observed.clone();

        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            router.select_and_dispatch(SingleIn::new(42), move |_, worker_id| {
                assert_eq!(state_for_prepare.load(stale_id), 0);
                assert_eq!(state_for_prepare.load(worker_id), 2);
                observed_for_prepare.store(worker_id, Ordering::Relaxed);
                Ok(())
            }),
        )
        .await;

        assert_eq!(observed.load(Ordering::Relaxed), real_id);
        assert_eq!(state.load(real_id), 1);
        state.decrement(real_id);
        rt.shutdown();
    }

    /// When no instances are available at all (both primary and fallback),
    /// the router should return a clear error.
    #[tokio::test]
    async fn transport_resolution_errors_when_no_instances_available() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_transport_no_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        // Freeze `monitor_instance_source` before staging routing state. That
        // task reconciles `routable_ids` back to the real discovered set on
        // every discovery change *and* every `reconcile_interval` (5s by
        // default), so it silently undoes `override_instance_avail` mid-test.
        // Cancelling before registration means the only writer left is this
        // test. Safe because `wait_for_instances` reads `instance_source`
        // directly rather than the reconciled routing snapshot.
        let monitor = tokio_util::sync::CancellationToken::new();
        let client = endpoint
            .client_with_cancellation(monitor.clone())
            .await
            .unwrap();
        monitor.cancel();

        // Register an instance so we can create the router (needs transport setup).
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();

        // Override avail to contain only a stale ID with no real backing
        // instance AND no other available fallback.
        let stale_id = 99999;
        client.override_instance_avail(vec![stale_id]);

        let request = SingleIn::new(42u64);
        let result = router.generate(request).await;

        assert!(result.is_err());
        let error = result.unwrap_err();
        assert_unavailable(&error);
        let msg = error.to_string();
        assert!(
            msg.contains("not found") && msg.contains("no other instances available"),
            "Expected clear error about missing instance with no fallback, got: {msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn transport_resolution_honors_fallback_policy() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_exact_transport_no_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        // Freeze `monitor_instance_source` before staging routing state. That
        // task reconciles `routable_ids` back to the real discovered set on
        // every discovery change *and* every `reconcile_interval` (5s by
        // default), so it silently undoes `override_instance_avail` mid-test.
        // Cancelling before registration means the only writer left is this
        // test. Safe because `wait_for_instances` reads `instance_source`
        // directly rather than the reconciled routing snapshot.
        let monitor = tokio_util::sync::CancellationToken::new();
        let client = endpoint
            .client_with_cancellation(monitor.clone())
            .await
            .unwrap();
        monitor.cancel();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let real_id = instances[0].id();

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let stale_id = real_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, real_id]);

        assert!(
            router
                .resolve_transport(stale_id, TransportFallback::Allow)
                .is_ok(),
            "normal dispatch should preserve transport fallback"
        );
        let allowed = HashSet::from([real_id]);
        assert!(
            router
                .resolve_transport(stale_id, TransportFallback::Within(&allowed))
                .is_ok(),
            "constrained dispatch should fall back within the allowed worker set"
        );
        let disallowed = HashSet::new();
        let disallowed_error = router
            .resolve_transport(stale_id, TransportFallback::Within(&disallowed))
            .unwrap_err();
        assert_unavailable(&disallowed_error);

        let exact_error = router
            .resolve_transport(stale_id, TransportFallback::Deny)
            .unwrap_err();
        assert_cannot_connect(&exact_error);

        let second_stale_id = stale_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, second_stale_id]);
        let stale_fallback_error = router
            .resolve_transport(stale_id, TransportFallback::Allow)
            .unwrap_err();
        assert_cannot_connect(&stale_fallback_error);
        assert!(
            stale_fallback_error
                .to_string()
                .contains("Fallback instance"),
            "expected fallback lookup failure, got: {stale_fallback_error}"
        );
        rt.shutdown();
    }

    /// The watcher dedup guard must be released even if the spawned task panics.
    /// Without this, a panic anywhere in the watcher body would leave a stale
    /// `ENDPOINT_WATCHER_ACTIVE` entry, silently disabling orphaned-pending-
    /// request cancellation for that endpoint until process restart.
    ///
    /// We exercise the Drop-guard pattern directly against the same static
    /// rather than driving `spawn_instance_removal_watcher` end-to-end (which
    /// would require staging a panicking discovery stream). The test mirrors
    /// the production code's GuardRelease shape; if the production code stops
    /// using a Drop guard, the integration would regress and the existing
    /// orphan-cancellation tests would fail.
    #[tokio::test]
    async fn watcher_dedup_guard_released_on_panic() {
        let endpoint_id = EndpointId {
            namespace: "panic-test-ns".to_string(),
            component: "panic-test-comp".to_string(),
            name: "panic-test-endpoint".to_string(),
        };

        // Mimic the production code's pre-spawn dedup insert.
        let map = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
        map.insert(endpoint_id.clone(), ());

        let endpoint_id_clone = endpoint_id.clone();
        let join = tokio::spawn(async move {
            // Same shape as in spawn_instance_removal_watcher.
            struct GuardRelease(EndpointId);
            impl Drop for GuardRelease {
                fn drop(&mut self) {
                    if let Some(map) = ENDPOINT_WATCHER_ACTIVE.get() {
                        map.remove(&self.0);
                    }
                }
            }
            let _release = GuardRelease(endpoint_id_clone);
            panic!("simulated watcher-task panic");
        });

        let result = join.await;
        assert!(result.is_err() && result.unwrap_err().is_panic());
        assert!(
            !map.contains_key(&endpoint_id),
            "Drop guard must release the dedup entry even on panic"
        );
    }

    /// Normal-exit path: the Drop guard releases the entry when the task
    /// finishes without panicking. This is the everyday case (cancel_token
    /// fires or discovery stream closes).
    #[tokio::test]
    async fn watcher_dedup_guard_released_on_normal_exit() {
        let endpoint_id = EndpointId {
            namespace: "normal-test-ns".to_string(),
            component: "normal-test-comp".to_string(),
            name: "normal-test-endpoint".to_string(),
        };

        let map = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
        map.insert(endpoint_id.clone(), ());

        let endpoint_id_clone = endpoint_id.clone();
        tokio::spawn(async move {
            struct GuardRelease(EndpointId);
            impl Drop for GuardRelease {
                fn drop(&mut self) {
                    if let Some(map) = ENDPOINT_WATCHER_ACTIVE.get() {
                        map.remove(&self.0);
                    }
                }
            }
            let _release = GuardRelease(endpoint_id_clone);
            // task body returns normally
        })
        .await
        .unwrap();

        assert!(!map.contains_key(&endpoint_id));
    }

    #[tokio::test]
    async fn cache_cleanup_watcher_identity_includes_runtime() {
        let runtime = Runtime::from_current().unwrap();
        let first = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let second = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = |distributed: &DistributedRuntime| {
            distributed
                .namespace("cache-watcher-identity".to_string())
                .unwrap()
                .component("workers".to_string())
                .unwrap()
                .endpoint("generate".to_string())
        };
        let first = RuntimeEndpointId::for_endpoint(&endpoint(&first));
        let second = RuntimeEndpointId::for_endpoint(&endpoint(&second));

        assert_eq!(first.endpoint_id, second.endpoint_id);
        assert_ne!(first.connection_id, second.connection_id);
        assert_ne!(first, second);

        runtime.shutdown();
    }

    /// A `StreamingDispatch` that records what the router hands the seam, so the
    /// test can assert a *caller-supplied* dispatch (not just the default
    /// `TransportDispatch`) receives the selected address/instance and the
    /// discovery lifecycle events.
    #[derive(Default)]
    struct RecordingDispatch {
        unary: std::sync::Mutex<Vec<(u64, String, Option<u64>)>>,
        bidi: std::sync::Mutex<Vec<(String, u64)>>,
        added: std::sync::Mutex<Vec<u64>>,
        removed: std::sync::Mutex<Vec<u64>>,
    }

    impl RecordingDispatch {
        fn canned_stream() -> ManyOut<TestResponse> {
            let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
            ResponseStream::new(
                Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
                ctx,
            )
        }
    }

    #[async_trait::async_trait]
    impl<T> StreamingDispatch<T, TestResponse> for RecordingDispatch
    where
        T: Data + Serialize + Into<u64>,
    {
        async fn generate(
            &self,
            request: SingleIn<AddressedRequest<T>>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            let (addressed, _ctx) = request.transfer(());
            let (payload, address, instance) = addressed.into_parts();
            self.unary
                .lock()
                .unwrap()
                .push((payload.into(), address, instance.map(|i| i.id())));
            Ok(Self::canned_stream())
        }

        async fn generate_bidirectional(
            &self,
            instance: Instance,
            address: String,
            _input: ManyIn<T>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            self.bidi.lock().unwrap().push((address, instance.id()));
            Ok(Self::canned_stream())
        }

        async fn on_instance_removed(&self, id: &EndpointInstanceId) {
            self.removed.lock().unwrap().push(id.instance_id);
        }

        async fn on_instance_added(&self, id: &EndpointInstanceId) {
            self.added.lock().unwrap().push(id.instance_id);
        }
    }

    /// The transport seam must deliver to a caller-supplied `StreamingDispatch`:
    /// unary and bidirectional requests arrive with the selected address and
    /// instance, and discovery removal/re-addition reach its lifecycle hooks.
    #[tokio::test]
    async fn from_client_with_dispatch_delivers_requests_and_lifecycle() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_dispatch_seam".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let dispatch = Arc::new(RecordingDispatch::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        // Unary hop reaches the supplied dispatch with the selected worker.
        let mut stream = router.generate(SingleIn::new(42u64)).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let unary = dispatch.unary.lock().unwrap();
            assert_eq!(unary.len(), 1, "one unary dispatch expected");
            let (payload, address, dispatched) = &unary[0];
            assert_eq!(*payload, 42);
            assert_eq!(*dispatched, Some(instance_id));
            assert!(!address.is_empty(), "selected transport address expected");
        }

        // Bidirectional hop reaches the supplied dispatch with the same worker.
        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let mut stream = router.generate(input).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let bidi = dispatch.bidi.lock().unwrap();
            assert_eq!(bidi.len(), 1, "one bidirectional dispatch expected");
            assert_eq!(bidi[0].1, instance_id);
            assert!(!bidi[0].0.is_empty());
        }

        // Gate on the initial-snapshot add before mutating discovery: this both
        // asserts on_instance_added is delivered and guarantees the watcher is
        // subscribed, so the removal broadcast can't race ahead of it.
        assert!(
            poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
            "on_instance_added (initial snapshot) not delivered to the supplied dispatch"
        );

        endpoint.unregister_endpoint_instance().await.unwrap();
        assert!(
            poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
            "on_instance_removed not delivered to the supplied dispatch"
        );

        // A fresh add after re-registration must also reach the hook.
        let adds_before = dispatch.added.lock().unwrap().len();
        endpoint.register_endpoint_instance().await.unwrap();
        assert!(
            poll_until(|| dispatch.added.lock().unwrap().len() > adds_before).await,
            "on_instance_added (re-registration) not delivered to the supplied dispatch"
        );

        rt.shutdown();
    }

    /// Register this runtime's own instance of `endpoint` as one reached directly.
    async fn register_direct_instance(drt: &DistributedRuntime, endpoint: &Endpoint) {
        let id = endpoint.id();
        drt.discovery()
            .register(crate::discovery::DiscoverySpec::Endpoint {
                namespace: id.namespace,
                component: id.component,
                endpoint: id.name,
                transport: crate::component::TransportType::Direct(
                    "http://engine:30001".to_string(),
                ),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
    }

    /// A router built without a dispatch reaches direct instances through the
    /// runtime's registered direct dispatch, with its lifecycle hooks.
    #[tokio::test]
    async fn direct_instances_use_the_registered_direct_dispatch() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let dispatch = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
            .unwrap();
        assert!(
            drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
                .is_err(),
            "a second direct dispatch for the same types must be refused"
        );
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let mut stream = router.generate(SingleIn::new(7u64)).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let unary = dispatch.unary.lock().unwrap();
            assert_eq!(unary.len(), 1, "one unary dispatch expected");
            assert_eq!(unary[0].0, 7);
            assert_eq!(unary[0].1, "http://engine:30001");
            assert_eq!(unary[0].2, Some(instance_id));
        }

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let mut stream = router.generate(input).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            dispatch.bidi.lock().unwrap()[..],
            [("http://engine:30001".to_string(), instance_id)]
        );

        assert!(
            poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
            "on_instance_added not delivered to the direct dispatch"
        );
        drt.discovery()
            .unregister(crate::discovery::DiscoveryInstance::Endpoint(
                client.wait_for_instances().await.unwrap()[0].clone(),
            ))
            .await
            .unwrap();
        assert!(
            poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
            "on_instance_removed not delivered to the direct dispatch"
        );

        rt.shutdown();
    }

    /// A direct instance with no registered direct dispatch fails the request
    /// as `Internal` and is not reported down. The router does not cache that
    /// miss: once a dispatch is registered, the same router reaches it.
    #[tokio::test]
    async fn direct_instances_fail_internal_until_a_dispatch_is_registered() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch_missing".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let Err(error) = router.generate(SingleIn::new(1u64)).await else {
            panic!("no dispatch is registered for direct instances");
        };
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::Internal], &[]),
            "{error}"
        );
        assert!(!is_inhibited(error.as_ref()), "{error}");
        assert_eq!(
            client.instance_ids_avail().len(),
            1,
            "a missing registration must not report the worker down"
        );

        let dispatch = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
            .unwrap();
        let mut stream = router.generate(SingleIn::new(2u64)).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            dispatch.unary.lock().unwrap()[..],
            [(2, "http://engine:30001".to_string(), Some(instance_id))],
            "a dispatch registered after the router missed it must be found"
        );

        rt.shutdown();
    }

    /// An endpoint has one instance watcher, driven through the first router
    /// built for it. Its events must also reach the direct dispatch of a router
    /// with other request and response types on that endpoint.
    #[tokio::test]
    async fn instance_events_reach_the_direct_dispatch_of_every_type_pair() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch_type_pairs".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let first = Arc::new(RecordingDispatch::default());
        let second = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(first.clone())
            .unwrap();
        drt.register_direct_dispatch::<u32, TestResponse>(second.clone())
            .unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance = client.wait_for_instances().await.unwrap()[0].clone();
        let instance_id = instance.id();

        let _first_router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let second_router = PushRouter::<u32, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let mut stream = second_router.generate(SingleIn::new(7u32)).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            second.unary.lock().unwrap()[..],
            [(7, "http://engine:30001".to_string(), Some(instance_id))]
        );

        for (name, dispatch) in [("first", &first), ("second", &second)] {
            assert!(
                poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
                "on_instance_added not delivered to the {name} router's direct dispatch"
            );
        }
        drt.discovery()
            .unregister(crate::discovery::DiscoveryInstance::Endpoint(instance))
            .await
            .unwrap();
        for (name, dispatch) in [("first", &first), ("second", &second)] {
            assert!(
                poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
                "on_instance_removed not delivered to the {name} router's direct dispatch"
            );
        }

        rt.shutdown();
    }

    #[tokio::test]
    async fn admitted_dispatch_does_not_reject_the_load_it_just_booked() {
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_admitted_dispatch".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        for _ in 0..50 {
            if client.instance_ids_avail().contains(&instance_id) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(client.instance_ids_avail().contains(&instance_id));
        let dispatch = Arc::new(RecordingDispatch::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::KV,
            PushRouterOptions {
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        client.set_overloaded_instances(&[instance_id]);
        let error = router
            .dispatch_exact(SingleIn::new(41), instance_id)
            .await
            .unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::WorkerOverloaded],
            &[]
        ));
        assert!(dispatch.unary.lock().unwrap().is_empty());

        let mut stream = router
            .dispatch_kv_admitted(SingleIn::new(42), instance_id)
            .await
            .unwrap();
        while stream.next().await.is_some() {}
        let unary = dispatch.unary.lock().unwrap();
        assert_eq!(unary.len(), 1);
        assert_eq!(unary[0].0, 42);
        assert!(!unary[0].1.is_empty());
        assert_eq!(unary[0].2, Some(instance_id));
        drop(unary);

        rt.shutdown();
    }

    /// Records the establish timeout each unary dispatch carries.
    #[derive(Default)]
    struct DeadlineRecordingDispatch {
        seen: std::sync::Mutex<Vec<Option<std::time::Duration>>>,
    }

    #[async_trait::async_trait]
    impl StreamingDispatch<u64, TestResponse> for DeadlineRecordingDispatch {
        async fn generate(
            &self,
            request: SingleIn<AddressedRequest<u64>>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            self.seen
                .lock()
                .unwrap()
                .push(request.content().establish_timeout());
            Ok(RecordingDispatch::canned_stream())
        }

        async fn generate_bidirectional(
            &self,
            _instance: Instance,
            _address: String,
            _input: ManyIn<u64>,
        ) -> Result<ManyOut<TestResponse>, Error> {
            Ok(RecordingDispatch::canned_stream())
        }
    }

    async fn establish_timeout_seen_by_dispatch(
        namespace: &str,
        fault_detection_enabled: bool,
    ) -> Option<std::time::Duration> {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();
        assert!(
            poll_until(|| client.instance_ids_avail().contains(&instance_id)).await,
            "precondition: worker should be available"
        );

        let dispatch = Arc::new(DeadlineRecordingDispatch::default());
        let mut router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        router.establish_timeout = Some(std::time::Duration::from_millis(200));
        router.fault_detection_enabled = fault_detection_enabled;

        let mut stream = router.generate(SingleIn::new(42u64)).await.unwrap();
        while stream.next().await.is_some() {}

        let seen = dispatch.seen.lock().unwrap().clone();
        rt.shutdown();
        assert_eq!(seen.len(), 1, "expected exactly one unary dispatch");
        seen[0]
    }

    /// The deadline rides on the addressed request so the transport can start
    /// it at the worker's ACK rather than around local admission and send.
    #[tokio::test]
    async fn establish_timeout_is_passed_to_dispatch() {
        assert_eq!(
            establish_timeout_seen_by_dispatch("test_establish_timeout", true).await,
            Some(std::time::Duration::from_millis(200))
        );
    }

    /// A monitor that records whether the router started it.
    #[derive(Default)]
    struct CountingMonitor {
        started: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl WorkerLoadMonitor for CountingMonitor {
        async fn start_monitoring(&self) -> anyhow::Result<()> {
            self.started.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    async fn options_test_client(namespace: &str) -> (Client, Runtime) {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();
        (client, rt)
    }

    #[tokio::test]
    async fn named_constructors_set_fault_detection_as_advertised() {
        let (client, rt) = options_test_client("test_options_fault_detection").await;
        let default =
            PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::Direct)
                .await
                .unwrap();
        assert!(default.fault_detection_enabled);
        let recovery = PushRouter::<u64, TestResponse>::from_client_no_fault_detection(
            client,
            RouterMode::Direct,
        )
        .await
        .unwrap();
        assert!(!recovery.fault_detection_enabled);
        rt.shutdown();
    }

    #[tokio::test]
    async fn options_combine_a_dispatch_with_a_monitor() {
        let (client, rt) = options_test_client("test_options_dispatch_and_monitor").await;
        let dispatch = Arc::new(RecordingDispatch::default());
        let monitor = Arc::new(CountingMonitor::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client,
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                worker_monitor: Some(monitor.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(monitor.started.load(Ordering::SeqCst), 1);
        assert!(router.fault_detection_enabled);

        let mut stream = router.generate(SingleIn::new(7u64)).await.unwrap();
        while stream.next().await.is_some() {}
        let unary = dispatch.unary.lock().unwrap();
        assert_eq!(
            unary.len(),
            1,
            "the request must reach the supplied dispatch"
        );
        assert_eq!(unary[0].0, 7);
        drop(unary);
        rt.shutdown();
    }

    #[tokio::test]
    async fn establish_timeout_skipped_without_fault_detection() {
        assert_eq!(
            establish_timeout_seen_by_dispatch("test_establish_timeout_no_fd", false).await,
            None,
            "routers without fault detection must not bound dispatch"
        );
    }

    /// Poll a predicate until it holds or a short deadline elapses; discovery
    /// events reach the watcher's spawned task asynchronously.
    async fn poll_until(mut pred: impl FnMut() -> bool) -> bool {
        for _ in 0..200 {
            if pred() {
                return true;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        pred()
    }
}
