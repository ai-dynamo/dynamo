// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{marker::PhantomData, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    component::Client,
    engine::Data,
    pipeline::{AddressedPushRouter, StreamingDispatch},
    protocols::maybe_error::MaybeError,
    routing_policy::{
        InstanceSelector, ModeSelectors, RoutingOccupancyState,
        experimental::{
            WorkerMetricsStore, get_or_create_worker_metrics_store, worker_metrics_enabled,
        },
        get_or_create_routing_occupancy_state,
    },
    traits::DistributedRuntimeProvider,
};

mod dispatch;
mod fault_detection;
mod occupancy;
mod pinned_route;
mod selection;
#[cfg(test)]
mod test_support;
mod transport;
mod watchers;

pub use pinned_route::PinnedRoute;

use fault_detection::{response_inactivity_timeout, response_stream_establish_timeout};
use transport::TransportDispatch;
use watchers::{spawn_instance_removal_watcher, spawn_multimodal_cache_cleanup_watcher};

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

    /// Shared per-endpoint worker metrics store, present when a selector reads worker metrics.
    worker_metrics: Option<Arc<WorkerMetricsStore>>,

    /// Optional cache index for direct multimodal embedding cache lookups.
    /// Read only by `RouterMode::DeviceAwareWeighted`, before its selector runs.
    multimodal_cache_indexer: Option<Arc<dyn MultimodalCacheIndex>>,

    /// Optional typed request extractor for multimodal embedding cache keys.
    multimodal_cache_key_extractor: Option<MultimodalCacheKeyExtractor<T>>,

    /// An internal Rust type. This says that PushRouter is generic over the T and U types,
    /// which are the input and output types of it's `generate` function. It allows the
    /// compiler to specialize us at compile time.
    _phantom: PhantomData<(T, U)>,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
        *self == Self::KV
    }

    pub fn is_direct_routing(&self) -> bool {
        *self == Self::Direct
    }

    /// Whether this mode admits requests against host-owned occupancy counters.
    const fn requires_occupancy(self) -> bool {
        matches!(self, Self::LeastLoaded | Self::DeviceAwareWeighted)
    }

    /// Whether this mode picks with an [`InstanceSelector`] passed in
    /// [`PushRouterOptions::selectors`].
    const fn picks_with_selector(self) -> bool {
        matches!(
            self,
            Self::RoundRobin | Self::Random | Self::LeastLoaded | Self::DeviceAwareWeighted
        )
    }

    /// Whether the bidirectional `generate` routes this mode, whatever the session carries.
    /// It picks the session's worker with a selector before any frame arrives. That leaves
    /// out `DeviceAwareWeighted`, which also has a selector but first reads the request for
    /// its embedding cache keys.
    pub const fn supports_bidirectional(self) -> bool {
        matches!(self, Self::RoundRobin | Self::Random | Self::LeastLoaded)
    }
}

/// The selectors a router keeps: its configured mode's, required when that mode picks with
/// one, and round-robin's and random's when the caller provides them. An occupancy mode also
/// keeps the other occupancy mode's, so a least-loaded router answers `device_aware_weighted()`
/// and a device-aware router selects by `LeastLoaded` from the same counters.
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
    let mut resolved = Vec::with_capacity(4);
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
        let occupancy_modes: &[RouterMode] = if router_mode.requires_occupancy() {
            &[RouterMode::LeastLoaded, RouterMode::DeviceAwareWeighted]
        } else {
            &[]
        };
        for &mode in occupancy_modes
            .iter()
            .chain(&[RouterMode::RoundRobin, RouterMode::Random])
        {
            if mode != router_mode
                && let Some(selector) = selectors(mode)
            {
                resolved.push((mode, selector));
            }
        }
    }
    Ok(resolved)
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
                request_plane: AddressedPushRouter::from_runtime_provider(&client.endpoint).await?,
                drt: client.endpoint.drt().clone(),
                direct: std::sync::OnceLock::new(),
            }),
        };

        // Start worker monitor if provided and in dynamic mode
        if let Some(monitor) = worker_monitor.as_ref() {
            monitor.start_monitoring().await?;
        }

        let occupancy_state = if router_mode.requires_occupancy()
            || selectors
                .iter()
                .any(|(_, selector)| selector.reads_active_requests())
        {
            Some(get_or_create_routing_occupancy_state(&client.endpoint).await)
        } else {
            None
        };

        let worker_metrics = if worker_metrics_enabled()
            && selectors
                .iter()
                .any(|(_, selector)| selector.reads_worker_metrics())
        {
            Some(get_or_create_worker_metrics_store(&client.endpoint).await)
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
        Ok(Self {
            client,
            addressed,
            router_mode,
            selectors,
            fault_detection_enabled: fault_detection,
            response_timeout: response_inactivity_timeout(),
            establish_timeout: response_stream_establish_timeout(),
            occupancy_state,
            worker_metrics,
            multimodal_cache_indexer,
            multimodal_cache_key_extractor,
            _phantom: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio_stream::StreamExt;

    use super::{
        test_support::{RecordingDispatch, TestResponse, options_test_client, test_selectors},
        *,
    };
    use crate::{engine::AsyncEngine, pipeline::SingleIn};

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
                RouterMode::DeviceAwareWeighted,
                RouterMode::RoundRobin,
                RouterMode::Random
            ]
        );
        assert_eq!(
            modes(
                resolve_selectors(RouterMode::DeviceAwareWeighted, Some(&selectors), None).unwrap()
            ),
            [
                RouterMode::DeviceAwareWeighted,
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

    #[tokio::test]
    async fn fault_detection_defaults_on_and_can_be_disabled() {
        let (client, rt) = options_test_client("test_options_fault_detection").await;
        let default =
            PushRouter::<u64, TestResponse>::from_client(client.clone(), RouterMode::Direct)
                .await
                .unwrap();
        assert!(default.fault_detection_enabled);
        let recovery = PushRouter::<u64, TestResponse>::from_client_with_options(
            client,
            RouterMode::Direct,
            PushRouterOptions {
                fault_detection: false,
                ..PushRouterOptions::default()
            },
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
}
