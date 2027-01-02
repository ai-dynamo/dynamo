// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_scheduler::host::PrefillLoadEstimator;
use dynamo_worker_selection::host::{ConditionalDisaggConfig, make_conditional_disagg_policy};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context as _, Result};
use tokio::sync::{oneshot, watch};

use dynamo_runtime::{
    component::Endpoint, discovery::DiscoveryQuery, pipeline::RouterMode,
    prelude::DistributedRuntimeProvider,
};

use super::{
    PrefillBinding, PrefillBuildContext, PrefillEndpointProvider, PrefillKvRouterArgs,
    PrefillLifecycleState, PrefillRouter,
};

use crate::{
    RoutingHost, SelectionPolicySource,
    role_routing::{self, DecodeRouting},
    session_affinity::{SessionAffinityMode, create_affinity_coordinator},
    worker_set_target::WorkerSetTarget,
};
use dynamo_frontend_protocols::{
    request_state::tracker::WORKER_TYPE_PREFILL,
    worker::preprocessor::{PreprocessedRequest, REQUIRES_ENCODER_RESULT},
};
use dynamo_model_card::{model_card::ModelDeploymentCard, router_config::RouterConfig};
use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};

/// Routing state of a prefill hop, resolved atomically by [`PrefillRouter::activation_snapshot`].
pub(super) enum ActivationSnapshot {
    Active(Arc<PrefillBinding>),
    /// A target is set but its binding is not published yet: fail closed.
    Pending,
    /// No active prefill target; request policy decides whether decode is safe.
    Untargeted,
}
/// What the prefill worker set's cards say about how to route to it.
#[derive(Debug)]
struct PrefillAdvertisement {
    /// The `router_config` the prefill workers advertise. `None` when they
    /// declared nothing, so the decode set's settings apply;
    /// `role_routing::prefill_routing` combines the two.
    router_config: Option<RouterConfig>,
    lookahead_tokens: u32,
    encoder_result_requires_prefill: bool,
    /// The prefill workers' own block size, which is what their KV events are
    /// keyed on. The decode set's value would index this pool at the wrong
    /// granularity if the two ever differ.
    kv_cache_block_size: u32,
}

fn requires_encoder_result(card: &ModelDeploymentCard) -> bool {
    matches!(
        card.runtime_config
            .runtime_data
            .get(REQUIRES_ENCODER_RESULT),
        Some(serde_json::Value::Bool(true))
    )
}

/// Read the prefill worker set's advertisement from its cards. The first card
/// speaks for the set; `decode_router_mode` only decides whether the others
/// agree with it.
fn resolve_advertisement_from_cards(
    cards: &[ModelDeploymentCard],
    decode_router_mode: RouterMode,
) -> Result<PrefillAdvertisement> {
    let mode_of = |card: &ModelDeploymentCard| {
        card.router_config
            .as_ref()
            .map_or(decode_router_mode, |config| config.router_mode)
    };

    let Some(first) = cards.first() else {
        anyhow::bail!("no readable prefill model card; cannot resolve prefill routing");
    };

    let advertisement = PrefillAdvertisement {
        router_config: first.router_config.clone(),
        lookahead_tokens: first.runtime_config.hash_lookahead_tokens(),
        encoder_result_requires_prefill: cards.iter().any(requires_encoder_result),
        kv_cache_block_size: first.kv_cache_block_size,
    };

    // Only legacy explicit endpoints can supply multiple cards here; managed
    // topology supplies the selected card and filters incompatible workers.
    let resolved_mode = mode_of(first);
    let disagreeing = cards
        .iter()
        .skip(1)
        .filter(|card| mode_of(card) != resolved_mode)
        .count();
    if disagreeing > 0 {
        tracing::warn!(
            ?resolved_mode,
            disagreeing,
            total = cards.len(),
            "Prefill workers advertise conflicting router modes; using the first"
        );
    }

    Ok(advertisement)
}

impl PrefillRouter {
    /// Create a disabled prefill router that will never activate (passthrough only)
    pub fn disabled(
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        session_affinity_ttl_secs: Option<u64>,
    ) -> Arc<Self> {
        Self::disabled_with_session_affinity_mode(
            provider,
            decode_router_mode,
            session_affinity_ttl_secs,
            SessionAffinityMode::Hard,
        )
    }

    /// `decode_router_mode` is the owning decode worker set's mode. It governs
    /// decode-side decisions and is the fallback for the prefill hop; a prefill
    /// worker that advertises its own `router_config` overrides the latter.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        activation_rx: oneshot::Receiver<Endpoint>,
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: SessionAffinityMode,
        model_name: String,
        namespace: String,
        load_thresholds: LoadThresholdHandle,
        parent_token: tokio_util::sync::CancellationToken,
    ) -> Arc<Self> {
        Self::new_with_selection_policy(
            Some(activation_rx),
            provider,
            decode_router_mode,
            false,
            kv_cache_block_size,
            kv_router_config,
            SelectionPolicySource::Registry,
            prefill_load_estimator,
            session_affinity_ttl_secs,
            session_affinity_mode,
            model_name,
            namespace,
            load_thresholds,
            parent_token,
            None,
        )
    }
}

impl PrefillRouter {
    pub fn disabled_with_session_affinity_mode(
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: SessionAffinityMode,
    ) -> Arc<Self> {
        Arc::new(Self {
            binding: arc_swap::ArcSwapOption::empty(),
            handoff_needs_prefill: std::sync::atomic::AtomicBool::new(false),
            target: parking_lot::Mutex::new(None),
            target_tx: None,
            decode_routing_host: std::sync::OnceLock::new(),
            selection_policy: None,
            plugins: None,
            admission_configured: false,
            queueing_configured: false,
            classifier_runtime: Arc::new(std::sync::OnceLock::new()),
            classifier_workers: Arc::new(parking_lot::RwLock::new(None)),
            provider,
            cancel_token: tokio_util::sync::CancellationToken::new(),
            decode_router_mode,
            decode_supports_prefill_cancellation: false,
            session_affinity_ttl: session_affinity_ttl_secs.map(std::time::Duration::from_secs),
            session_affinity_mode,
            conditional_disagg_policy: make_conditional_disagg_policy(None),
            conditional_disagg_media_requires_prefill: false,
            conditional_disagg_prefill_busy_threshold: None,
            conditional_disagg_decode_busy_threshold: None,
            prefill_load_estimator: None,
            model_name: String::new(), // Not used for disabled router
            namespace: String::new(),  // Not used for disabled router
            task_guard: None,
            lifecycle: std::sync::atomic::AtomicU8::new(PrefillLifecycleState::Pending as u8),
            #[cfg(test)]
            activation_task_state: Arc::new(()),
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub fn new_with_selection_policy(
        activation_rx: Option<oneshot::Receiver<Endpoint>>,
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        decode_supports_prefill_cancellation: bool,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        selection_policy: SelectionPolicySource,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: SessionAffinityMode,
        model_name: String,
        namespace: String,
        load_thresholds: LoadThresholdHandle,
        parent_token: tokio_util::sync::CancellationToken,
        task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    ) -> Arc<Self> {
        Self::new_inner(
            activation_rx,
            provider,
            decode_router_mode,
            decode_supports_prefill_cancellation,
            kv_cache_block_size,
            kv_router_config,
            selection_policy,
            None,
            prefill_load_estimator,
            session_affinity_ttl_secs,
            session_affinity_mode,
            model_name,
            namespace,
            load_thresholds,
            parent_token,
            task_guard,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn new_with_plugins(
        activation_rx: Option<oneshot::Receiver<Endpoint>>,
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        decode_supports_prefill_cancellation: bool,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        plugins: crate::plugins::RouterPluginBuilder,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: SessionAffinityMode,
        model_name: String,
        namespace: String,
        load_thresholds: LoadThresholdHandle,
        parent_token: tokio_util::sync::CancellationToken,
        task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    ) -> Arc<Self> {
        let selection_policy = plugins.selection_policy();
        Self::new_inner(
            activation_rx,
            provider,
            decode_router_mode,
            decode_supports_prefill_cancellation,
            kv_cache_block_size,
            kv_router_config,
            selection_policy,
            Some(plugins),
            prefill_load_estimator,
            session_affinity_ttl_secs,
            session_affinity_mode,
            model_name,
            namespace,
            load_thresholds,
            parent_token,
            task_guard,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn new_inner(
        activation_rx: Option<oneshot::Receiver<Endpoint>>,
        provider: Arc<dyn PrefillEndpointProvider>,
        decode_router_mode: RouterMode,
        decode_supports_prefill_cancellation: bool,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        selection_policy: SelectionPolicySource,
        plugins: Option<crate::plugins::RouterPluginBuilder>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: SessionAffinityMode,
        model_name: String,
        namespace: String,
        load_thresholds: LoadThresholdHandle,
        parent_token: tokio_util::sync::CancellationToken,
        task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    ) -> Arc<Self> {
        let cancel_token = parent_token.child_token();
        let (target_tx, target_rx) = watch::channel(None);
        let conditional_disagg_policy = make_conditional_disagg_policy(
            kv_router_config
                .as_ref()
                .map(ConditionalDisaggConfig::from)
                .as_ref(),
        );
        let conditional_disagg_prefill_busy_threshold = kv_router_config.as_ref().and_then(|c| {
            c.conditional_disagg_prefill_busy_threshold
                .or(c.router_queue_threshold)
        });
        let conditional_disagg_decode_busy_threshold = kv_router_config
            .as_ref()
            .and_then(|c| c.conditional_disagg_decode_busy_threshold);
        let queueing_configured = enables_queueing(kv_router_config.as_ref(), &model_name);
        let admission_configured = queueing_configured
            || plugins
                .as_ref()
                .is_some_and(crate::plugins::RouterPluginBuilder::has_request_classifier);

        let router = Arc::new(Self {
            binding: arc_swap::ArcSwapOption::empty(),
            handoff_needs_prefill: std::sync::atomic::AtomicBool::new(false),
            target: parking_lot::Mutex::new(None),
            target_tx: Some(target_tx),
            decode_routing_host: std::sync::OnceLock::new(),
            selection_policy: Some(selection_policy),
            plugins,
            admission_configured,
            queueing_configured,
            classifier_runtime: Arc::new(std::sync::OnceLock::new()),
            classifier_workers: Arc::new(parking_lot::RwLock::new(None)),
            provider: provider.clone(),
            cancel_token: cancel_token.clone(),
            decode_router_mode,
            decode_supports_prefill_cancellation,
            session_affinity_ttl: session_affinity_ttl_secs.map(std::time::Duration::from_secs),
            session_affinity_mode,
            conditional_disagg_policy,
            conditional_disagg_media_requires_prefill: kv_router_config
                .as_ref()
                .is_some_and(|config| config.conditional_disagg_media_requires_prefill),
            conditional_disagg_prefill_busy_threshold,
            conditional_disagg_decode_busy_threshold,
            prefill_load_estimator,
            model_name,
            namespace,
            task_guard: task_guard.clone(),
            lifecycle: std::sync::atomic::AtomicU8::new(PrefillLifecycleState::Pending as u8),
            #[cfg(test)]
            activation_task_state: Arc::new(()),
        });

        if router.admission_configured {
            tracing::info!(
                model_name = %router.model_name,
                namespace = %router.namespace,
                "Admission for this decode set runs on its prefill hop: a KV-routed prefill \
                 target classifies requests and queues them as its own router configuration \
                 says; in every other state requests are neither classified nor queued"
            );
        }

        let router_weak = Arc::downgrade(&router);
        let drive_cancel_token = cancel_token.clone();
        let drive_task_guard = task_guard.clone();
        #[cfg(test)]
        let drive_task_state = router.activation_task_state.clone();
        tokio::spawn(async move {
            let _drive_task_guard = drive_task_guard;
            #[cfg(test)]
            let _drive_task_state = drive_task_state;
            Self::drive_target(
                router_weak,
                target_rx,
                drive_cancel_token,
                kv_cache_block_size,
                kv_router_config,
                load_thresholds,
            )
            .await;
        });
        if let Some(activation_rx) = activation_rx {
            let router = Arc::downgrade(&router);
            let activation_task_guard = task_guard;
            #[cfg(test)]
            let activation_task_state = router
                .upgrade()
                .expect("prefill router exists during construction")
                .activation_task_state
                .clone();
            tokio::spawn(async move {
                let _activation_task_guard = activation_task_guard;
                #[cfg(test)]
                let _activation_task_state = activation_task_state;
                tokio::select! {
                    result = activation_rx => {
                        if let (Ok(endpoint), Some(router)) = (result, router.upgrade()) {
                            router.set_target(Some(WorkerSetTarget::Legacy(endpoint)));
                        }
                    }
                    _ = cancel_token.cancelled() => {}
                }
            });
        }

        router
    }

    async fn build_binding(
        context: &PrefillBuildContext,
        target: WorkerSetTarget,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
    ) -> Result<PrefillBinding> {
        let target_id = target.id();
        let endpoint = target.endpoint();
        let endpoint_id = endpoint.id();
        let client = target.client(context.parent_token.clone()).await?;

        // Start runtime config watcher for this endpoint (needed for prefill_worker_info)
        // This must be done before creating the router so bootstrap info is available
        context
            .provider
            .get_or_create_runtime_config_watcher(endpoint)
            .await?;

        let advertisement = match &target {
            WorkerSetTarget::Committed(target) => resolve_advertisement_from_cards(
                std::slice::from_ref(target.card.as_ref()),
                context.decode_router_mode,
            )?,
            WorkerSetTarget::Legacy(endpoint) => {
                Self::resolve_prefill_advertisement(context, endpoint).await?
            }
        };
        // Everything the hop uses comes from the prefill card when it says so,
        // falling back to the decode set.
        let routing = role_routing::prefill_routing(
            advertisement.router_config,
            DecodeRouting {
                router_mode: context.decode_router_mode,
                kv_router_config,
                session_affinity_ttl: context.session_affinity_ttl,
                session_affinity_mode: context.session_affinity_mode,
            },
        )
        .map_err(anyhow::Error::msg)?;
        let prefill_router_mode = routing.router_mode;

        // A block size of 0 means the card never declared one, so it cannot be
        // trusted over the decode set's.
        let prefill_block_size = match advertisement.kv_cache_block_size {
            0 => kv_cache_block_size,
            advertised => advertised,
        };
        let load_context = RoutingLoadContext::start(
            client.clone(),
            RouterLoadSource::Prefill,
            context.load_thresholds.clone(),
            &context.parent_token,
            context.task_guard.clone(),
        )
        .await?;

        // Logged once per activation, and deliberately the *resolved* values
        // rather than what the card asked for. An advertisement replaces the
        // decode set's configuration rather than merging with it, its policy
        // file aside, so a worker that names a mode without restating tuning
        // silently gets defaults -- this line is what makes that answerable
        // without a rebuild.
        tracing::info!(
            ?prefill_router_mode,
            decode_router_mode = ?context.decode_router_mode,
            advertised = routing.is_advertised,
            lookahead_tokens = advertisement.lookahead_tokens,
            block_size = prefill_block_size,
            session_affinity_ttl = ?routing.session_affinity_ttl,
            session_affinity_mode = ?routing.session_affinity_mode,
            kv_tuning = ?routing.kv_router_config,
            "Activating prefill router"
        );

        let mut owns_request_classifier = false;
        let mut pending_classifier_commit = None;
        let router = if prefill_router_mode.is_kv_routing() {
            if let (Some(plugins), Some(config)) =
                (&context.plugins, routing.kv_router_config.as_ref())
            {
                plugins.validate_config(config)?;
            }
            if drops_frontend_queueing(
                context.queueing_configured,
                routing.kv_router_config.as_ref(),
                &context.model_name,
            ) {
                tracing::warn!(
                    %endpoint_id,
                    "Request queueing is configured on the frontend, but this prefill target \
                     advertises its own router configuration, which replaces the frontend's \
                     and enables no queueing: the frontend's queue thresholds do not apply \
                     to requests through this prefill target"
                );
            }
            if routing.is_advertised
                && let Some(config) = routing.kv_router_config.as_ref()
                && config
                    .policy_profile(Some(&context.model_name))
                    .is_ok_and(|profile| profile.has_decode_busy_threshold())
            {
                tracing::warn!(
                    model = %context.model_name,
                    %endpoint_id,
                    "`decode_busy_threshold_frac` is set in the prefill router policy but \
                     is not enforced in disaggregated serving: the prefill router tracks no \
                     decode load"
                );
            }
            // Create KV chooser using the endpoint (this is a prefill router)
            let kv_chooser = context
                .provider
                .kv_chooser_for_with_policy_and_client(PrefillKvRouterArgs {
                    client: client.clone(),
                    kv_cache_block_size: prefill_block_size,
                    policy: context.selection_policy.clone(),
                    kv_router_config: routing.kv_router_config,
                    prefill_load_estimator: context.prefill_load_estimator.clone(),
                    worker_role: Some(dynamo_router_protocol::worker_type::WorkerType::Prefill),
                    metric_worker_type: WORKER_TYPE_PREFILL,
                    model_name: Some(context.model_name.clone()),
                    lookahead_tokens: advertisement.lookahead_tokens,
                    scheduler_load: load_context.scheduler_load_sender(),
                    cancellation_token: load_context.cancellation_token(),
                })
                .await?;
            if let Some(plugins) = &context.plugins
                && plugins.has_request_classifier()
            {
                let block_size = kv_chooser.block_size();
                let (block_size_cell, runtime) = {
                    if let Some((cell, runtime)) = context.classifier_runtime.get() {
                        (Arc::clone(cell), Arc::clone(runtime))
                    } else {
                        let cell = Arc::new(std::sync::atomic::AtomicU32::new(block_size));
                        let workers_slot = Arc::clone(&context.classifier_workers);
                        let classifier_ctx = dynamo_admission::host::request_classifier_context(
                            Arc::clone(&cell),
                            move || {
                                let guard = workers_slot.read();
                                let Some(watch) = guard.as_ref() else {
                                    return Vec::new();
                                };
                                crate::KvRouter::worker_infos_from_configs(&watch.borrow())
                            },
                        );
                        let runtime = plugins
                            .build_request_classifier_runtime(
                                classifier_ctx,
                                context.router_token.child_token(),
                            )
                            .expect("has_request_classifier guarantees factory");
                        (cell, runtime)
                    }
                };
                kv_chooser.install_request_classifier_runtime(Arc::clone(&runtime))?;
                pending_classifier_commit = Some((
                    block_size,
                    block_size_cell,
                    runtime,
                    kv_chooser.workers_with_configs.clone(),
                ));
                owns_request_classifier = true;
            }

            let affinity = create_affinity_coordinator(
                routing.session_affinity_ttl,
                routing.session_affinity_mode,
                client.clone(),
            )
            .await?;

            Arc::new(
                RoutingHost::builder(client, RouterMode::KV)
                    .kv_router(kv_chooser)
                    .load_context(load_context.clone())
                    .affinity_coordinator(affinity)
                    .build()
                    .await?,
            )
        } else {
            crate::check_hint_policies_route_on_kv_path(
                prefill_router_mode,
                &routing.kv_router_config.unwrap_or_default(),
                &[dynamo_router_protocol::worker_type::WorkerType::Prefill],
            )?;
            if context.admission_configured {
                tracing::warn!(
                    ?prefill_router_mode,
                    %endpoint_id,
                    "A request classifier or request queueing is configured, but both run \
                     only on a KV-routed prefill hop: requests through this prefill target \
                     are neither classified nor queued"
                );
            }
            let affinity = create_affinity_coordinator(
                routing.session_affinity_ttl,
                routing.session_affinity_mode,
                client.clone(),
            )
            .await?;

            // Note: Per-worker metrics (active_prefill_tokens, active_decode_blocks) are only
            // available in KV routing mode where the router has actual bookkeeping.
            Arc::new(
                RoutingHost::builder(client, prefill_router_mode)
                    .load_context(load_context.clone())
                    .affinity_coordinator(affinity)
                    .build()
                    .await?,
            )
        };

        if let Some((block_size, block_size_cell, runtime, workers)) = pending_classifier_commit {
            block_size_cell.store(block_size, Ordering::Release);
            *context.classifier_workers.write() = Some(workers);
            // One task builds a router's bindings, so the first commit sets the runtime and
            // every later one finds its own.
            let _ = context.classifier_runtime.set((block_size_cell, runtime));
        }
        Ok(PrefillBinding {
            target_id,
            endpoint_id,
            router,
            prefill_router_mode,
            encoder_result_requires_prefill: advertisement.encoder_result_requires_prefill,
            owns_request_classifier,
        })
    }

    /// Fetch the prefill worker set's own cards and resolve how the prefill hop
    /// should be routed.
    ///
    /// Returns `Err` rather than silently inheriting when the cards cannot be
    /// read. `drive_target` retries activation with backoff, and a delayed
    /// activation is far cheaper than routing an entire deployment with the
    /// wrong strategy because of one transient discovery miss — a downgrade that
    /// would persist until the binding was rebuilt.
    async fn resolve_prefill_advertisement(
        context: &PrefillBuildContext,
        endpoint: &Endpoint,
    ) -> Result<PrefillAdvertisement> {
        let endpoint_id = endpoint.id();
        let instances = endpoint
            .component()
            .drt()
            .discovery()
            .list(DiscoveryQuery::EndpointModels {
                namespace: endpoint_id.namespace.clone(),
                component: endpoint_id.component.clone(),
                endpoint: endpoint_id.name.clone(),
            })
            .await
            .with_context(|| format!("listing prefill model cards for {endpoint_id}"))?;

        // An unparseable card is not just a missing EAGLE hint any more: it
        // drops a worker out of the vote that decides how this hop is routed.
        let cards: Vec<ModelDeploymentCard> = instances
            .into_iter()
            .filter_map(|instance| {
                instance
                    .deserialize_model::<ModelDeploymentCard>()
                    .inspect_err(|error| {
                        tracing::debug!(%error, %endpoint_id, "Skipping unreadable prefill card")
                    })
                    .ok()
            })
            .collect();

        resolve_advertisement_from_cards(&cards, context.decode_router_mode)
            .with_context(|| format!("prefill endpoint {endpoint_id}"))
    }

    async fn drive_target(
        router: std::sync::Weak<Self>,
        mut target_rx: watch::Receiver<Option<WorkerSetTarget>>,
        cancel_token: tokio_util::sync::CancellationToken,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        load_thresholds: LoadThresholdHandle,
    ) {
        loop {
            let target = target_rx.borrow_and_update().clone();
            let Some(target) = target else {
                tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => return,
                    changed = target_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                }
                continue;
            };
            let target_id = target.id();
            let endpoint_id = target.endpoint().id();
            let Some(router_ref) = router.upgrade() else {
                return;
            };
            let reuses_binding = router_ref
                .binding
                .load_full()
                .is_some_and(|binding| binding.target_id == target_id)
                && router_ref.lifecycle_state() == PrefillLifecycleState::Active;
            if reuses_binding {
                drop(router_ref);
                tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => return,
                    changed = target_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                }
                continue;
            }
            let build_context = PrefillBuildContext {
                provider: router_ref.provider.clone(),
                decode_router_mode: router_ref.decode_router_mode,
                selection_policy: router_ref
                    .selection_policy
                    .clone()
                    .expect("enabled prefill router has a selection policy"),
                plugins: router_ref.plugins.clone(),
                admission_configured: router_ref.admission_configured,
                queueing_configured: router_ref.queueing_configured,
                classifier_runtime: router_ref.classifier_runtime.clone(),
                classifier_workers: router_ref.classifier_workers.clone(),
                prefill_load_estimator: router_ref.prefill_load_estimator.clone(),
                session_affinity_ttl: router_ref.session_affinity_ttl,
                session_affinity_mode: router_ref.session_affinity_mode,
                model_name: router_ref.model_name.clone(),
                load_thresholds: load_thresholds.clone(),
                parent_token: cancel_token.child_token(),
                router_token: cancel_token.clone(),
                task_guard: router_ref.task_guard.clone(),
            };
            drop(router_ref);
            let build = Self::build_binding(
                &build_context,
                target,
                kv_cache_block_size,
                kv_router_config.clone(),
            );
            tokio::pin!(build);
            let result = tokio::select! {
                biased;
                _ = cancel_token.cancelled() => return,
                changed = target_rx.changed() => {
                    if changed.is_err() {
                        return;
                    }
                    continue;
                }
                result = &mut build => result,
            };
            let Some(router_ref) = router.upgrade() else {
                return;
            };
            match result {
                Ok(binding) => {
                    let current_target = router_ref.target.lock();
                    if current_target.as_ref() != Some(&target_id) {
                        continue;
                    }
                    router_ref
                        .handoff_needs_prefill
                        .store(binding.encoder_result_requires_prefill, Ordering::Release);
                    if router_ref.conditional_disagg_policy.is_enabled()
                        && router_ref.queueing_configured
                        && router_ref
                            .conditional_disagg_decode_busy_threshold
                            .is_none()
                    {
                        // With the decode busy threshold set, a bypass goes only to a decode
                        // worker under it, and a request for a busier one takes the remote
                        // prefill path and its queue.
                        tracing::warn!(
                            model_name = %router_ref.model_name,
                            namespace = %router_ref.namespace,
                            %endpoint_id,
                            "Conditional disaggregation is enabled with request queueing and no \
                             decode busy threshold: a request that bypasses remote prefill is \
                             not queued, because it skips the prefill hop's queue and the decode \
                             set's queue is a pass-through. Set `decode_busy_threshold` in \
                             `--router-conditional-disagg-config` to keep such requests off busy \
                             decode workers"
                        );
                    }
                    router_ref.binding.store(Some(Arc::new(binding)));
                    router_ref
                        .lifecycle
                        .store(PrefillLifecycleState::Active as u8, Ordering::Release);
                    drop(current_target);
                    tracing::info!(
                        model_name = %router_ref.model_name,
                        namespace = %router_ref.namespace,
                        %endpoint_id,
                        "Prefill router target activated"
                    );
                }
                Err(error) => {
                    if router_ref.target.lock().as_ref() != Some(&target_id) {
                        continue;
                    }
                    tracing::error!(
                        %error,
                        model_name = %router_ref.model_name,
                        namespace = %router_ref.namespace,
                        %endpoint_id,
                        "Failed to activate prefill router target"
                    );
                    drop(router_ref);
                    tokio::select! {
                        biased;
                        _ = cancel_token.cancelled() => return,
                        changed = target_rx.changed() => {
                            if changed.is_err() {
                                return;
                            }
                        }
                        _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
                    }
                }
            }
        }
    }

    /// Update the desired Prefill endpoint. Clearing is synchronous so requests
    /// holding an older catalog snapshot cannot use a removed endpoint after the
    /// replacement catalog is published.
    pub fn set_target(&self, target: Option<WorkerSetTarget>) {
        let target_id = target.as_ref().map(WorkerSetTarget::id);
        let mut current = self.target.lock();
        if *current == target_id {
            return;
        }
        if let Some(WorkerSetTarget::Committed(target)) = &target {
            self.handoff_needs_prefill
                .store(requires_encoder_result(&target.card), Ordering::Release);
        }
        *current = target_id.clone();
        if target.is_none() && self.admission_configured {
            tracing::warn!(
                model_name = %self.model_name,
                namespace = %self.namespace,
                "Prefill target removed while a request classifier or request queueing is \
                 configured: requests pass through to decode, which neither classifies nor \
                 queues them, until a prefill target is set"
            );
        }
        let reuses_binding = target_id.is_some()
            && self
                .binding
                .load_full()
                .is_some_and(|binding| Some(&binding.target_id) == target_id.as_ref());
        let lifecycle = if target.is_none() {
            PrefillLifecycleState::Unavailable
        } else if reuses_binding {
            PrefillLifecycleState::Active
        } else {
            self.binding.store(None);
            PrefillLifecycleState::Pending
        };
        self.lifecycle.store(lifecycle as u8, Ordering::Release);
        if let Some(target_tx) = &self.target_tx {
            target_tx.send_replace(target);
        }
    }

    pub(super) fn lifecycle_state(&self) -> PrefillLifecycleState {
        PrefillLifecycleState::from_atomic(self.lifecycle.load(Ordering::Acquire))
    }

    /// One consistent view of target, lifecycle and binding, read under the
    /// target lock. Both publishers (`set_target` and the build loop) store the
    /// binding and lifecycle while holding that lock, so a routing decision made
    /// from this snapshot cannot interleave with a Pending->Active transition the
    /// way two separate lock-free reads can.
    pub(super) fn activation_snapshot(&self) -> ActivationSnapshot {
        let target = self.target.lock();
        self.snapshot_for_target(target.is_some())
    }

    fn snapshot_for_target(&self, targeted: bool) -> ActivationSnapshot {
        match self.lifecycle_state() {
            PrefillLifecycleState::Active => match self.binding.load_full() {
                Some(binding) => ActivationSnapshot::Active(binding),
                // The binding is stored before `Active` under this lock, so this
                // arm is not expected; resolve by target rather than panicking.
                None if targeted => ActivationSnapshot::Pending,
                None => ActivationSnapshot::Untargeted,
            },
            PrefillLifecycleState::Pending if targeted => ActivationSnapshot::Pending,
            PrefillLifecycleState::Pending | PrefillLifecycleState::Unavailable => {
                ActivationSnapshot::Untargeted
            }
        }
    }

    pub(super) fn binding(&self) -> Option<Arc<PrefillBinding>> {
        self.binding.load_full()
    }

    pub(super) fn binding_for_request(
        &self,
        request: &PreprocessedRequest,
    ) -> Result<Option<Arc<PrefillBinding>>> {
        if self.lifecycle_state() == PrefillLifecycleState::Active
            && let Some(binding) = self.binding.load_full()
        {
            return Ok(Some(binding));
        }
        let target = self.target.lock();
        match self.snapshot_for_target(target.is_some()) {
            ActivationSnapshot::Active(binding) => Ok(Some(binding)),
            ActivationSnapshot::Pending => Err(super::prefill_activation_pending_error(
                &self.model_name,
                &self.namespace,
            )),
            ActivationSnapshot::Untargeted => {
                self.validate_passthrough(
                    request,
                    self.handoff_needs_prefill.load(Ordering::Acquire),
                )?;
                Ok(None)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_test_binding(&self, binding: Option<Arc<PrefillBinding>>) {
        let _target = self.target.lock();
        if let Some(binding) = &binding {
            self.handoff_needs_prefill
                .store(binding.encoder_result_requires_prefill, Ordering::Release);
        }
        let state = if binding.is_some() {
            PrefillLifecycleState::Active
        } else {
            PrefillLifecycleState::Pending
        };
        self.binding.store(binding);
        self.lifecycle.store(state as u8, Ordering::Release);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn target_endpoint_id(&self) -> Option<dynamo_runtime::protocols::EndpointId> {
        self.target_tx
            .as_ref()
            .and_then(|tx| tx.borrow().as_ref().map(|target| target.endpoint().id()))
    }
}

/// Whether `config` holds requests for `model_name` in a queue. An invalid policy file reads
/// as no queueing: the KV router build fails on it and reports it.
fn enables_queueing(config: Option<&KvRouterConfig>, model_name: &str) -> bool {
    config.is_some_and(|config| config.queueing_enabled(Some(model_name)).unwrap_or(false))
}

/// Whether a KV-routed prefill target leaves the frontend's request queueing unapplied.
/// `resolved` is the configuration its router runs with: a card that advertises a
/// `router_config` replaces the frontend's router settings, a queue threshold among them, and
/// keeps only the policy file (`role_routing::prefill_routing`).
fn drops_frontend_queueing(
    frontend_queueing: bool,
    resolved: Option<&KvRouterConfig>,
    model_name: &str,
) -> bool {
    frontend_queueing && !enables_queueing(resolved, model_name)
}

#[cfg(test)]
mod tests;
