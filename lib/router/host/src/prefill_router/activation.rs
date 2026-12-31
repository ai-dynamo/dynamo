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
            binding_changes: watch::channel(()).0,
            handoff_needs_prefill: std::sync::atomic::AtomicBool::new(false),
            target: parking_lot::Mutex::new(None),
            target_tx: None,
            decode_routing_host: std::sync::OnceLock::new(),
            selection_policy: None,
            plugins: None,
            admission_configured: false,
            queueing_configured: false,
            classifier_runtime: Arc::new(std::sync::OnceLock::new()),
            classifier_pools: Arc::default(),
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
            binding_changes: watch::channel(()).0,
            handoff_needs_prefill: std::sync::atomic::AtomicBool::new(false),
            target: parking_lot::Mutex::new(None),
            target_tx: Some(target_tx),
            decode_routing_host: std::sync::OnceLock::new(),
            selection_policy: Some(selection_policy),
            plugins,
            admission_configured,
            queueing_configured,
            classifier_runtime: Arc::new(std::sync::OnceLock::new()),
            classifier_pools: Arc::default(),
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
                        let own_pool = Arc::clone(&context.classifier_pools);
                        let pools = Arc::clone(&context.classifier_pools);
                        let passes = context.classifier_pools.forward_passes.clone();
                        let classifier_ctx = dynamo_admission::host::with_pools(
                            dynamo_admission::host::request_classifier_context(
                                Arc::clone(&cell),
                                move || own_pool.prefill_infos(),
                            ),
                            move |role| pools.read(role),
                        );
                        let classifier_ctx = dynamo_admission::host::with_forward_passes(
                            classifier_ctx,
                            move || passes.subscribe(),
                        );
                        let classifier_ctx = dynamo_admission::host::with_metrics(
                            classifier_ctx,
                            context.classifier_pools.metrics.registry(
                                kv_chooser.client.endpoint.component(),
                                &context.model_name,
                            ),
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
                    kv_chooser.pool_source(),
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

        if let Some((block_size, block_size_cell, runtime, pool)) = pending_classifier_commit {
            block_size_cell.store(block_size, Ordering::Release);
            *context.classifier_pools.prefill.write() = Some(pool);
            context
                .classifier_pools
                .forward_passes
                .add_pool(router.endpoint().clone(), load_context.cancellation_token());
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
                classifier_pools: router_ref.classifier_pools.clone(),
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
                    router_ref.binding_changes.send_replace(());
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
        if target.is_none() && self.configures_request_classifier() {
            tracing::warn!(
                model_name = %self.model_name,
                namespace = %self.namespace,
                "Prefill target removed while a request classifier is configured: new requests \
                 are refused until a prefill target is set, because only the prefill hop \
                 classifies them"
            );
        } else if target.is_none() && self.admission_configured {
            tracing::warn!(
                model_name = %self.model_name,
                namespace = %self.namespace,
                "Prefill target removed while request queueing is configured: requests pass \
                 through to decode, which does not queue them, until a prefill target is set"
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
        self.binding_changes.send_replace(());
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
mod tests {
    use dynamo_runtime::protocols::maybe_error::MaybeError;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::prefill_router::{PrefillRouterLifecycle, provider::TestEndpointProvider};
    use crate::worker_set_target::CommittedWorkerSetTarget;
    use dynamo_admission::{DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck};
    use dynamo_frontend_protocols::worker::llm_backend::{
        FinishReason, LLMEngineOutput, PreprocessedRequest,
    };
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory;
    use dynamo_model_card::local_model::runtime_config::{
        DisaggregatedEndpoint, ModelRuntimeConfig,
    };
    use dynamo_model_card::router_config::RouterConfig;
    use dynamo_runtime::protocols::annotated::Annotated;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        discovery::{DiscoverySpec, EventTransportKind},
        distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
        error::{ErrorType, match_error_chain},
        pipeline::{
            AsyncEngine, AsyncEngineContextProvider, ManyOut, Operator, ResponseStream, SingleIn,
            network::Ingress,
        },
        storage::kv,
    };
    use dynamo_scheduler::host::RoutingConstraints;
    use futures::StreamExt;
    use std::collections::HashSet;

    fn card(router_config: Option<RouterConfig>) -> ModelDeploymentCard {
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.router_config = router_config;
        card
    }

    #[test]
    fn advertisement_is_read_from_the_first_card() {
        let advertised = vec![
            card(Some(RouterConfig::new(
                RouterMode::KV,
                KvRouterConfig::default(),
            ))),
            card(None),
        ];
        let resolved = resolve_advertisement_from_cards(&advertised, RouterMode::RoundRobin)
            .expect("resolves");
        assert_eq!(
            resolved.router_config.map(|config| config.router_mode),
            Some(RouterMode::KV)
        );
    }

    #[test]
    fn prefill_handoff_policy_defaults_to_optional_and_uses_strictest_card() {
        let optional = card(None);
        assert!(
            !resolve_advertisement_from_cards(std::slice::from_ref(&optional), RouterMode::KV)
                .unwrap()
                .encoder_result_requires_prefill
        );
        let mut required = card(None);
        required
            .runtime_config
            .runtime_data
            .insert(REQUIRES_ENCODER_RESULT.into(), serde_json::json!(true));
        for cards in [[optional.clone(), required.clone()], [required, optional]] {
            assert!(
                resolve_advertisement_from_cards(&cards, RouterMode::KV)
                    .unwrap()
                    .encoder_result_requires_prefill
            );
        }
    }

    #[test]
    fn no_readable_card_is_an_error_not_a_silent_inherit() {
        // Activation must fail and be retried rather than quietly routing the
        // whole deployment with the decode set's mode.
        let error = resolve_advertisement_from_cards(&[], RouterMode::KV)
            .expect_err("empty card list must not resolve");
        assert!(
            error.to_string().contains("no readable prefill model card"),
            "unexpected error: {error}"
        );
    }

    struct PrefillWorker(u32, Option<Arc<AtomicUsize>>);

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for PrefillWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            if let Some(calls) = &self.1 {
                calls.fetch_add(1, Ordering::Relaxed);
            }
            let mut output = LLMEngineOutput::stop();
            output.token_ids = vec![self.0];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_data(output)])),
                request.context(),
            ))
        }
    }

    struct PassThroughClassifier;

    impl dynamo_kv_router::plugins::request_classifier::RequestClassifier for PassThroughClassifier {
        fn classify(
            &mut self,
            request: dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
            _workers: dynamo_kv_router::plugins::worker_selection::WorkerCandidates<'_>,
        ) -> Result<
            dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
            Box<dynamo_kv_router::plugins::request_classifier::RequestClassifierError>,
        > {
            Ok(request)
        }
    }

    fn request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test-model".into())
            .token_ids(vec![1; 128])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    async fn prefilled_worker(router: &PrefillRouter) -> u32 {
        let mut response = router
            .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
            .await
            .unwrap();
        let worker = response.next().await.unwrap().data.unwrap().token_ids[0];
        while response.next().await.is_some() {}
        worker
    }

    /// Worker 99 is the downstream aggregated path, which must never be reached.
    async fn await_activation(router: &PrefillRouter, expected_prefill_worker: u32) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match router
                    .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
                    .await
                {
                    Err(error) => {
                        assert!(
                            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
                            "activation window must surface WorkerUnavailable, got: {error}"
                        );
                        tokio::task::yield_now().await;
                    }
                    Ok(mut response) => {
                        let worker = response.next().await.unwrap().data.unwrap().token_ids[0];
                        while response.next().await.is_some() {}
                        assert_eq!(
                            worker, expected_prefill_worker,
                            "activated router must route through prefill"
                        );
                        break;
                    }
                }
            }
        })
        .await
        .expect("committed prefill target must activate");
    }

    #[tokio::test]
    async fn admission_is_configured_by_request_queueing_or_a_request_classifier() {
        // What decides whether the router logs the states in which nothing admits requests.
        let router = |kv_config, plugins: Option<crate::plugins::RouterPluginBuilder>| {
            let args = (
                Arc::new(TestEndpointProvider::default()),
                LoadThresholdHandle::new(Default::default()),
                tokio_util::sync::CancellationToken::new(),
            );
            match plugins {
                Some(plugins) => PrefillRouter::new_with_plugins(
                    None,
                    args.0,
                    RouterMode::KV,
                    false,
                    16,
                    kv_config,
                    plugins,
                    None,
                    None,
                    SessionAffinityMode::Hard,
                    "test-model".into(),
                    "test-admission-configured".into(),
                    args.1,
                    args.2,
                    None,
                ),
                None => PrefillRouter::new_with_selection_policy(
                    None,
                    args.0,
                    RouterMode::KV,
                    false,
                    16,
                    kv_config,
                    SelectionPolicySource::Registry,
                    None,
                    None,
                    SessionAffinityMode::Hard,
                    "test-model".into(),
                    "test-admission-configured".into(),
                    args.1,
                    args.2,
                    None,
                ),
            }
        };
        assert!(!router(None, None).admission_configured);
        assert!(!router(Some(KvRouterConfig::default()), None).admission_configured);
        let queueing = KvRouterConfig {
            router_queue_threshold: Some(0.5),
            ..Default::default()
        };
        assert!(router(Some(queueing), None).admission_configured);
        let classifier = crate::plugins::RouterPluginBuilder::new(
            dynamo_kv_router::plugins::host::RouterPlugins::default()
                .with_request_classifier(Arc::new(|_context| Box::new(PassThroughClassifier))),
        );
        assert!(router(None, Some(classifier)).admission_configured);
    }

    #[test]
    fn advertised_prefill_config_without_thresholds_drops_the_frontends_queueing() {
        let frontend = KvRouterConfig {
            router_queue_threshold: Some(0.5),
            ..Default::default()
        };
        // The configuration a KV-routed prefill binding runs with, as `build_binding`
        // resolves it from what the prefill card advertises.
        let resolved = |advertised: Option<KvRouterConfig>| {
            crate::role_routing::prefill_routing(
                advertised.map(|config| RouterConfig::new(RouterMode::KV, config)),
                crate::role_routing::DecodeRouting {
                    router_mode: RouterMode::KV,
                    kv_router_config: Some(frontend.clone()),
                    session_affinity_ttl: None,
                    session_affinity_mode: SessionAffinityMode::Hard,
                },
            )
            .unwrap()
            .kv_router_config
        };
        let drops = |frontend_queueing, advertised| {
            drops_frontend_queueing(frontend_queueing, resolved(advertised).as_ref(), "model")
        };
        // A card that advertises nothing inherits the frontend's thresholds.
        assert!(!drops(true, None));
        // An advertised configuration replaces them, unless it restates them.
        assert!(drops(true, Some(KvRouterConfig::default())));
        assert!(!drops(true, Some(frontend.clone())));
        // Nothing to lose when the frontend configures no queueing.
        assert!(!drops(false, Some(KvRouterConfig::default())));
    }

    #[tokio::test]
    async fn committed_prefill_uses_selected_card_and_admission_across_endpoint_reuse() {
        // The request-plane server is process-global, but other Tokio tests
        // destroy the runtime that owns its accept loop.
        const TEST: &str = concat!(
            module_path!(),
            "::committed_prefill_uses_selected_card_and_admission_across_endpoint_reuse"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                // The debug routing future exceeds libtest's default 2 MiB stack.
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("prefill subprocess must finish within its deadline")
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("prefill-admission-{}", uuid::Uuid::new_v4());
        let mut workers = Vec::new();
        let mut runtimes = Vec::new();
        for marker in 0..3 {
            let drt = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("prefill");
            workers.push(
                endpoint
                    .endpoint_builder()
                    .handler(Ingress::for_engine(Arc::new(PrefillWorker(marker, None))).unwrap())
                    .start_with_registration()
                    .await
                    .unwrap(),
            );
            // Raw cards provide per-worker runtime data, but the hop's effective
            // routing configuration must come from its committed target.
            let mut advertised = card(Some(RouterConfig::new(
                RouterMode::RoundRobin,
                KvRouterConfig::default(),
            )));
            advertised.kv_cache_block_size = if marker == 2 { 32 } else { 64 };
            drt.discovery()
                .register(
                    DiscoverySpec::from_model(
                        namespace.clone(),
                        "workers".into(),
                        "prefill".into(),
                        &advertised,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
            runtimes.push(drt);
        }
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let raw_client = endpoint.client().await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut instances = raw_client.instance_source.as_ref().clone();
            while instances.borrow_and_update().len() != 3 {
                instances.changed().await.unwrap();
            }
        })
        .await
        .expect("raw endpoint discovery must contain every worker");
        let ids: Vec<_> = workers
            .iter()
            .map(|worker| worker.instance().id())
            .collect();
        // What a prefill worker started with `--router-track-output-blocks` advertises.
        let kv_config = KvRouterConfig {
            use_kv_events: false,
            router_track_output_blocks: true,
            ..Default::default()
        };
        let group_id = endpoint.id().to_string();
        let target = |generation, block_size, admitted_ids| {
            let mut selected = card(Some(RouterConfig::new(RouterMode::KV, kv_config.clone())));
            selected.kv_cache_block_size = block_size;
            WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                endpoint: endpoint.clone(),
                group: endpoint.id().to_string(),
                generation,
                card: Arc::new(selected),
                admitted_ids,
                excludes_images: false,
            })
        };
        // The frontend's plugin bundle carries a request classifier, as `ModelWatcher` hands
        // it to the prefill router of a decode set.
        let classifiers_built = Arc::new(AtomicUsize::new(0));
        let classifier_context = Arc::new(parking_lot::Mutex::new(None));
        let plugins = crate::plugins::RouterPluginBuilder::new(
            dynamo_kv_router::plugins::host::RouterPlugins::default().with_request_classifier(
                Arc::new({
                    let classifiers_built = classifiers_built.clone();
                    let classifier_context = classifier_context.clone();
                    move |context| {
                        classifiers_built.fetch_add(1, Ordering::Relaxed);
                        *classifier_context.lock() = Some(context);
                        Box::new(PassThroughClassifier)
                    }
                }),
            ),
        );
        let classifier_block_size = || {
            classifier_context
                .lock()
                .as_ref()
                .map(|context| context.block_size())
        };
        let router = PrefillRouter::new_with_plugins(
            None,
            Arc::new(TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            false,
            16,
            None,
            plugins,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace,
            LoadThresholdHandle::new(Default::default()),
            drt.child_token(),
            None,
        );
        let (admissions, admitted_ids) = watch::channel(vec![ids[0]]);
        router.set_target(Some(target(1, 64, admitted_ids)));
        await_activation(&router, 0).await;
        let classifier_runtime = |binding: &PrefillBinding| {
            assert!(binding.owns_request_classifier);
            binding
                .router
                .kv_router_if_enabled()
                .and_then(|chooser| chooser.request_classifier_runtime())
                .expect("a KV prefill binding installs the configured classifier")
        };
        let retired_classifier = classifier_runtime(&router.binding().unwrap());
        assert_eq!(classifier_block_size(), Some(64));
        use dynamo_router_protocol::worker_type::WorkerType;
        // Each worker the classifier sees in `role`'s pool, with its block size.
        let pool = |role| {
            let context = classifier_context.lock().clone().unwrap();
            let mut pool: Vec<_> = context
                .pool(role)
                .iter()
                .map(|worker| (worker.info().worker().worker_id, worker.block_size()))
                .collect();
            pool.sort_unstable();
            pool
        };
        let with_block_size = |size| {
            let mut pool: Vec<_> = ids.iter().map(|&id| (id, Some(size))).collect();
            pool.sort_unstable();
            pool
        };
        assert!(router.configures_request_classifier());
        assert_eq!(pool(WorkerType::Prefill), with_block_size(64));
        assert_eq!(pool(WorkerType::Aggregated), []);
        assert_eq!(pool(WorkerType::Decode), []);
        // Any KV host stands in for the decode host.
        router.attach_decode_pool(&router.binding().unwrap().router, None);
        assert_eq!(pool(WorkerType::Decode), with_block_size(64));
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::from([ids[0]]))
        );
        assert!(
            router
                .available_worker_ids_for("other-group", &endpoint.id())
                .is_none()
        );
        let retired = router.binding().unwrap();
        let chooser = retired
            .router
            .kv_router_if_enabled()
            .expect("selected KV mode must override raw RR cards");
        assert_eq!(chooser.block_size(), 64);
        for _ in 0..6 {
            assert_eq!(prefilled_worker(&router).await, 0);
        }
        let reservation = router
            .reserve_prefill_worker(
                "committed-prefill",
                &[1; 128],
                None,
                None,
                None,
                0.0,
                0,
                None,
                None,
                RoutingConstraints::default(),
            )
            .await
            .unwrap();
        assert_eq!(reservation.worker_id(), ids[0]);
        assert_eq!(reservation.dp_rank(), Some(0));
        reservation.release().await.unwrap();

        admissions.send_replace(vec![ids[0], ids[1]]);
        admissions.send_replace(vec![ids[1]]);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let reservation = router
                    .reserve_prefill_worker(
                        "admitted-probe",
                        &[1; 128],
                        None,
                        None,
                        None,
                        0.0,
                        0,
                        None,
                        None,
                        RoutingConstraints::default(),
                    )
                    .await
                    .expect("prefill reservation must remain routable");
                let worker_id = reservation.worker_id();
                reservation.release().await.unwrap();
                assert!(
                    ids[..2].contains(&worker_id),
                    "rejected prefill worker became selectable"
                );
                if worker_id == ids[1] {
                    break;
                }
            }
        })
        .await
        .expect("compatible replacement must route through the existing channel");
        assert_eq!(prefilled_worker(&router).await, 1);
        let mut retained_response = retired
            .router
            .generate(SingleIn::new(request()))
            .await
            .unwrap();
        assert_eq!(
            retained_response
                .next()
                .await
                .unwrap()
                .data
                .unwrap()
                .token_ids,
            vec![1]
        );
        while retained_response.next().await.is_some() {}

        admissions.send_replace(Vec::new());
        drop(admissions);
        router.set_target(None);
        assert!(
            router
                .available_worker_ids_for(&group_id, &endpoint.id())
                .is_none()
        );
        let (_successor_admissions, successor_ids) = watch::channel(vec![ids[2]]);
        router.set_target(Some(target(2, 32, successor_ids)));
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::new())
        );
        assert!(
            router
                .available_worker_ids_for("other-group", &endpoint.id())
                .is_none()
        );
        await_activation(&router, 2).await;
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::from([ids[2]]))
        );
        // The rebuilt binding serves the classifier the retired one did, so the classifier
        // keeps its state across the rebuild.
        assert!(Arc::ptr_eq(
            &classifier_runtime(&router.binding().unwrap()),
            &retired_classifier
        ));
        assert_eq!(classifiers_built.load(Ordering::Relaxed), 1);
        // The one classifier reads the block size of the binding that serves now.
        assert_eq!(classifier_block_size(), Some(32));
        // So does its view of the prefill pool. The decode pool did not change.
        assert_eq!(pool(WorkerType::Prefill), with_block_size(32));
        assert_eq!(pool(WorkerType::Decode), with_block_size(64));
        assert_eq!(
            router
                .binding()
                .unwrap()
                .router
                .kv_router_if_enabled()
                .unwrap()
                .block_size(),
            32
        );
        for _ in 0..6 {
            assert_eq!(prefilled_worker(&router).await, 2);
        }
        assert!(
            tokio::time::timeout(
                Duration::from_secs(5),
                retired.router.generate(SingleIn::new(request()),)
            )
            .await
            .expect("retired prefill admission must fail promptly")
            .is_err()
        );

        for kill in [false, true] {
            let mut input = request();
            input.encoder_result = Some(serde_json::json!({"opaque": "legacy-producer"}));
            input.annotations.push("query_instance_id:".into());
            let input = SingleIn::new(input);
            if kill {
                input.context().kill();
            } else {
                input.context().stop_generating();
            }
            let mut response = tokio::time::timeout(
                Duration::from_secs(5),
                router.generate(input, Arc::new(PrefillWorker(99, None))),
            )
            .await
            .unwrap()
            .expect("producer without release support still needs consumption");
            let output = response.next().await.unwrap().data.unwrap();
            assert_eq!(
                output.token_ids,
                vec![2],
                "Prefill must consume the cancelled handoff"
            );
            assert!(response.next().await.is_none());
        }

        drop(router);
        for worker in workers {
            worker.shutdown().await.unwrap();
        }
        runtime.shutdown();
    }

    struct WaitingPrefillWorker(tokio::sync::mpsc::UnboundedSender<String>);

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for WaitingPrefillWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let context = request.context();
            let worker_context = context.clone();
            let cancelled = self.0.clone();
            let response = async_stream::stream! {
                yield Annotated::from_data(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(serde_json::json!({
                        "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                    }))),
                    ..Default::default()
                });
                worker_context.stopped().await;
                let _ = cancelled.send(worker_context.id().to_string());
            };
            Ok(ResponseStream::new(Box::pin(response), context))
        }
    }

    struct RejectingDecodeHost {
        stream: bool,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for RejectingDecodeHost
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let error = dynamo_runtime::error::DynamoError::builder()
                .error_type(dynamo_runtime::error::ErrorType::WorkerOverloaded)
                .message("decode admission rejected")
                .build();
            if !self.stream {
                return Err(error.into());
            }
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_err(error)])),
                request.context(),
            ))
        }
    }

    #[tokio::test]
    async fn decode_rejection_reaches_remote_prefill_context() {
        // Isolate the process-global TCP request server, as in the routing-hop test above.
        const TEST: &str = concat!(
            module_path!(),
            "::decode_rejection_reaches_remote_prefill_context"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .unwrap()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("prefill-rejection-{}", uuid::Uuid::new_v4());
        let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let worker_endpoint = worker_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let (cancelled, mut cancellations) = tokio::sync::mpsc::unbounded_channel();
        let worker = worker_endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(WaitingPrefillWorker(cancelled))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        // The prefill pool advertises nothing, so the hop inherits the frontend's
        // config: its policy file turns block tracking on, and the frontend hands
        // the config down with active blocks off.
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            "router:\n  router_track_active_blocks: true\n  router_track_output_blocks: true\n",
        )
        .unwrap();
        let mut kv_config = KvRouterConfig {
            use_kv_events: false,
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        kv_config.apply_policy_config().unwrap();
        kv_config.router_track_active_blocks = false;
        let mut silent = card(None);
        silent.kv_cache_block_size = 64;
        worker_runtime
            .discovery()
            .register(
                DiscoverySpec::from_model(
                    namespace.clone(),
                    "workers".into(),
                    "prefill".into(),
                    &silent,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
        let endpoint = frontend_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let router = PrefillRouter::new_with_selection_policy(
            None,
            Arc::new(TestEndpointProvider::default()),
            RouterMode::KV,
            false,
            64,
            Some(kv_config),
            SelectionPolicySource::Registry,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace,
            LoadThresholdHandle::new(Default::default()),
            frontend_runtime.child_token(),
            None,
        );
        let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
        router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            group: endpoint.id().to_string(),
            endpoint,
            generation: 1,
            card: Arc::new(silent),
            admitted_ids,
            excludes_images: false,
        })));
        tokio::time::timeout(Duration::from_secs(5), async {
            while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(_)) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill target must activate");
        let binding = router.binding.load_full().unwrap();
        let hop_config = binding
            .router
            .kv_router_if_enabled()
            .expect("the hop inherits KV mode")
            .kv_router_config();
        assert!(
            !hop_config.router_track_active_blocks && !hop_config.router_track_output_blocks,
            "the policy file must not turn block tracking back on for the prefill hop"
        );

        // Exercise the production generate path, discovery, TCP dispatch, and
        // cancellation propagation for all output modes and both refusal paths.
        for annotations in [
            vec![],
            vec!["prefill_output"],
            vec!["prefill_output", "prefill_output_first"],
        ] {
            for streamed in [false, true] {
                let mut input = request();
                input.annotations = annotations.iter().map(|s| s.to_string()).collect();
                let input = SingleIn::new(input);
                let id = input.context().id().to_string();
                let downstream = Arc::new(RejectingDecodeHost { stream: streamed });
                let result = tokio::time::timeout(
                    Duration::from_secs(5),
                    router.generate(input, downstream),
                )
                .await
                .unwrap();
                if streamed {
                    let mut response = result.unwrap();
                    let item = tokio::time::timeout(Duration::from_secs(5), response.next())
                        .await
                        .unwrap()
                        .unwrap();
                    assert!(item.err().is_some());
                } else {
                    assert!(result.is_err());
                }
                let cancelled = tokio::time::timeout(Duration::from_secs(5), cancellations.recv())
                    .await
                    .expect("decode refusal did not cancel the dispatched prefill worker")
                    .unwrap();
                assert_eq!(
                    cancelled, id,
                    "must cancel the matching remote prefill request"
                );
            }
        }
        drop(router);
        worker.shutdown().await.unwrap();
        frontend_runtime.shutdown();
        worker_runtime.shutdown();
    }

    /// Holds each prefill in flight after bootstrap until the worker context is
    /// stopped, reporting that cancellation, or until the test releases it.
    struct HeldPrefillWorker {
        cancelled: tokio::sync::mpsc::UnboundedSender<String>,
        held: tokio_util::sync::CancellationToken,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for HeldPrefillWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let context = request.context();
            let worker_context = context.clone();
            let cancelled = self.cancelled.clone();
            let held = self.held.clone();
            let response = async_stream::stream! {
                yield Annotated::from_data(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(serde_json::json!({
                        "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                    }))),
                    ..Default::default()
                });
                tokio::select! {
                    _ = worker_context.stopped() => {
                        let _ = cancelled.send(worker_context.id().to_string());
                    }
                    _ = held.cancelled() => {}
                }
            };
            Ok(ResponseStream::new(Box::pin(response), context))
        }
    }

    /// Fails its first `failures` calls with a migratable error, at dispatch or
    /// as the first stream item, then streams token 7. The token is not
    /// terminal, so it is not held back while prefill is in flight.
    struct UnreachableDecodeHost {
        stream: bool,
        failures: std::sync::atomic::AtomicU32,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for UnreachableDecodeHost
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            use std::sync::atomic::Ordering;
            if self
                .failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_err()
            {
                let token = LLMEngineOutput {
                    token_ids: vec![7],
                    ..Default::default()
                };
                return Ok(ResponseStream::new(
                    Box::pin(futures::stream::iter([
                        Annotated::from_data(token),
                        Annotated::from_data(LLMEngineOutput::stop()),
                    ])),
                    request.context(),
                ));
            }
            let error = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::CannotConnect)
                .message("decode worker unreachable")
                .build();
            if !self.stream {
                return Err(error.into());
            }
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_err(error)])),
                request.context(),
            ))
        }
    }

    /// Remote prefill followed by decode, as the pipeline below `Migration`.
    /// Records each attempt's dispatch error.
    struct PrefillThenDecode {
        router: Arc<PrefillRouter>,
        decode: dynamo_runtime::pipeline::ServerStreamingEngine<
            PreprocessedRequest,
            Annotated<LLMEngineOutput>,
        >,
        errors: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for PrefillThenDecode
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let result = self.router.generate(request, self.decode.clone()).await;
            if let Err(error) = &result {
                self.errors.lock().unwrap().push(format!("{error:#}"));
            }
            result
        }
    }

    /// Run one request through `Migration` with up to one retry, returning its
    /// first decode tokens or the error the client would see. The error carries
    /// each attempt's dispatch error as context: when a retry cannot dispatch,
    /// Migration returns the earlier attempt's error, so only that context shows
    /// why the retry failed.
    async fn migrate(
        router: &Arc<PrefillRouter>,
        id: &str,
        decode: UnreachableDecodeHost,
    ) -> Result<Vec<u32>> {
        let migration = crate::migration::Migration::new(
            1,
            None,
            "test-model".into(),
            Arc::new(dynamo_metrics::request::Metrics::new()),
        );
        let pipeline = Arc::new(PrefillThenDecode {
            router: router.clone(),
            decode: Arc::new(decode),
            errors: Default::default(),
        });
        let next: dynamo_runtime::pipeline::ServerStreamingEngine<
            PreprocessedRequest,
            Annotated<LLMEngineOutput>,
        > = pipeline.clone();
        let request = dynamo_runtime::pipeline::Context::with_id_and_metadata(
            request(),
            id.to_string(),
            Default::default(),
        );
        let result: Result<Vec<u32>> = async {
            let mut response = migration.generate(request, next).await?;
            let item = response.next().await.expect("decode must respond");
            if let Some(error) = item.err() {
                return Err(error.into());
            }
            Ok(item.data.map(|data| data.token_ids).unwrap_or_default())
        }
        .await;
        result.with_context(|| format!("dispatch errors: {:?}", pipeline.errors.lock().unwrap()))
    }

    #[tokio::test]
    async fn migration_releases_prefill_booking_only_for_committed_retry() {
        // Isolate the process-global TCP request server, as in the routing-hop test above.
        const TEST: &str = concat!(
            module_path!(),
            "::migration_releases_prefill_booking_only_for_committed_retry"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .unwrap()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("prefill-retry-{}", uuid::Uuid::new_v4());
        let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let worker_endpoint = worker_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let (cancelled, mut cancellations) = tokio::sync::mpsc::unbounded_channel();
        let held = tokio_util::sync::CancellationToken::new();
        let worker = worker_endpoint
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(HeldPrefillWorker {
                    cancelled,
                    held: held.clone(),
                }))
                .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();
        let kv_config = KvRouterConfig {
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        };
        let mut advertised = card(Some(RouterConfig::new(RouterMode::KV, kv_config)));
        advertised.kv_cache_block_size = 64;
        worker_runtime
            .discovery()
            .register(
                DiscoverySpec::from_model(
                    namespace.clone(),
                    "workers".into(),
                    "prefill".into(),
                    &advertised,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
        let endpoint = frontend_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let router = PrefillRouter::new_with_selection_policy(
            None,
            Arc::new(TestEndpointProvider::default()),
            RouterMode::KV,
            false,
            64,
            None,
            SelectionPolicySource::Registry,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace,
            LoadThresholdHandle::new(Default::default()),
            frontend_runtime.child_token(),
            None,
        );
        let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
        router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            group: endpoint.id().to_string(),
            endpoint,
            generation: 1,
            card: Arc::new(advertised),
            admitted_ids,
            excludes_images: false,
        })));
        tokio::time::timeout(Duration::from_secs(5), async {
            while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(_)) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill target must activate");

        // Migration retries a failed attempt under the same request ID, starting
        // again from remote prefill. Each attempt's prefill is still in flight
        // when its decode fails, as when a decode worker dies between discovery
        // and dispatch or fails before its first token.
        for streamed in [false, true] {
            let decode = |failures: u32| UnreachableDecodeHost {
                stream: streamed,
                failures: failures.into(),
            };
            let id = uuid::Uuid::new_v4().to_string();
            let tokens =
                tokio::time::timeout(Duration::from_secs(5), migrate(&router, &id, decode(1)))
                    .await
                    .expect("retry must not hang")
                    .unwrap_or_else(|error| {
                        panic!("migration retry must re-book remote prefill: {error:#}")
                    });
            assert_eq!(tokens, vec![7]);

            // Once retries run out, the last attempt's prefill keeps its booking
            // while it runs.
            let id = uuid::Uuid::new_v4().to_string();
            let error =
                tokio::time::timeout(Duration::from_secs(5), migrate(&router, &id, decode(2)))
                    .await
                    .expect("exhausted migration must not hang")
                    .expect_err("every decode attempt fails");
            assert!(
                crate::migration::is_migratable(error.as_ref()),
                "decode failure must be migratable: {error:#}"
            );
            let rebook = router
                .generate(
                    dynamo_runtime::pipeline::Context::with_id_and_metadata(
                        request(),
                        id,
                        Default::default(),
                    ),
                    Arc::new(PrefillWorker(7, None)),
                )
                .await;
            match rebook {
                Ok(_) => panic!("the final attempt's prefill booking must be retained"),
                Err(error) => assert!(
                    format!("{error:#}").contains("already exists"),
                    "unexpected re-book failure: {error:#}"
                ),
            }
        }
        // An unreachable decode worker may still have received the request, so
        // its prefill must stay alive to serve the KV transfer.
        assert!(
            cancellations.try_recv().is_err(),
            "a transport failure must not cancel the remote prefill"
        );
        held.cancel();
        drop(router);
        worker.shutdown().await.unwrap();
        frontend_runtime.shutdown();
        worker_runtime.shutdown();
    }

    fn token(id: u32) -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            token_ids: vec![id],
            ..Default::default()
        })
    }

    /// Prefill worker. Every request first sends bootstrap details, as SGLang's
    /// prefill worker does. The first request across the workers sharing `calls`
    /// then waits for `fail` and fails with a migratable error, as when the
    /// worker is lost mid-transfer. Later requests finish.
    struct FailingPrefillWorker {
        calls: Arc<std::sync::atomic::AtomicU32>,
        fail: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for FailingPrefillWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
            let context = request.context();
            let fail = self.fail.clone();
            let response = async_stream::stream! {
                yield Annotated::from_data(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(serde_json::json!({
                        "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                    }))),
                    ..Default::default()
                });
                if first {
                    fail.notified().await;
                    yield Annotated::from_err(
                        dynamo_runtime::error::DynamoError::builder()
                            .error_type(ErrorType::Backend(
                                dynamo_runtime::error::BackendError::Disconnected,
                            ))
                            .message("prefill worker lost mid-transfer")
                            .build(),
                    );
                }
            };
            Ok(ResponseStream::new(Box::pin(response), context))
        }
    }

    /// Decode worker. The first request across the workers sharing `calls`
    /// streams `first_tokens` and then waits for KV that never arrives, until
    /// stopped or released. Later requests stream token 7 and finish.
    struct WaitingDecodeWorker {
        calls: Arc<std::sync::atomic::AtomicU32>,
        first_tokens: &'static [u32],
        held: tokio_util::sync::CancellationToken,
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for WaitingDecodeWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
            let first_tokens = self.first_tokens;
            let context = request.context();
            let worker_context = context.clone();
            let held = self.held.clone();
            let response = async_stream::stream! {
                if !first {
                    yield Annotated::from_data(LLMEngineOutput {
                        token_ids: vec![7],
                        finish_reason: Some(FinishReason::Stop),
                        ..Default::default()
                    });
                    return;
                }
                for &id in first_tokens {
                    yield token(id);
                }
                tokio::select! {
                    _ = worker_context.stopped() => {}
                    _ = held.cancelled() => {}
                }
            };
            Ok(ResponseStream::new(Box::pin(response), context))
        }
    }

    use dynamo_kv_router::plugins::request_classifier::{
        ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
    };

    /// Records what decode's classifier sees, in order: each `classify` call
    /// and each lifecycle event.
    struct RecordingClassifier(tokio::sync::mpsc::UnboundedSender<&'static str>);

    #[async_trait::async_trait]
    impl RequestClassifier for RecordingClassifier {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: dynamo_kv_router::plugins::worker_selection::WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            let _ = self.0.send("classify");
            Ok(request)
        }

        async fn on_event(&mut self, event: ClassifyEvent) {
            let _ = self.0.send(match event {
                ClassifyEvent::Sent { .. } => "sent",
                ClassifyEvent::DecodeSent { .. } => "decode_sent",
                ClassifyEvent::PrefillDone { .. } => "prefill_done",
                ClassifyEvent::Responding { .. } => "responding",
                ClassifyEvent::Completed { .. } => "completed",
                ClassifyEvent::Aborted { .. } => "aborted",
                _ => "other",
            });
        }
    }

    /// The hop whose router classifies requests in the bootstrap test.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum ClassifierOn {
        Neither,
        /// Decode's own `KvRouter` has the classifier and owns the lifecycle.
        Decode,
        /// The prefill router installs the classifier on its KV-routed binding and owns the
        /// lifecycle, as discovery wires a decode set.
        Prefill,
    }

    /// On the bootstrap path decode runs while prefill finishes. Prefill fails
    /// with a migratable error after decode streamed `decode_tokens`, and
    /// Migration retries under the same request ID: the retry must book decode
    /// again and stream from it. With a classifier on either hop, the retry must
    /// continue the failed attempt's classifier lifecycle, as after a decode
    /// failure: one classification, no abort.
    async fn bootstrap_prefill_failure_rebooks_decode(
        decode_tokens: &'static [u32],
        classifier: ClassifierOn,
    ) {
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("prefill-failure-{}", uuid::Uuid::new_v4());
        let fail_prefill = Arc::new(tokio::sync::Notify::new());
        let held = tokio_util::sync::CancellationToken::new();
        let kv_config = KvRouterConfig {
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        };
        // The card publishes a bootstrap endpoint, so the router dispatches
        // decode right after it dispatches prefill.
        let mut advertised = card(Some(RouterConfig::new(RouterMode::KV, kv_config)));
        advertised.kv_cache_block_size = 64;
        advertised.runtime_config.disaggregated_endpoint = Some(DisaggregatedEndpoint {
            bootstrap_host: Some("127.0.0.1".to_string()),
            bootstrap_port: Some(1),
        });
        // Each worker gets its own runtime, so its own instance ID, as separate
        // processes do. Migration excludes the failed prefill worker, so the
        // retry needs a second one.
        let prefill_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut prefill_workers = Vec::new();
        for _ in 0..2 {
            let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let worker = worker_runtime
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("prefill")
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(FailingPrefillWorker {
                        calls: prefill_calls.clone(),
                        fail: fail_prefill.clone(),
                    }))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap();
            worker_runtime
                .discovery()
                .register(
                    DiscoverySpec::from_model(
                        namespace.clone(),
                        "workers".into(),
                        "prefill".into(),
                        &advertised,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
            prefill_workers.push((worker_runtime, worker));
        }
        // Two decode workers, so the retry may pick another one.
        let decode_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut decode_workers = Vec::new();
        for _ in 0..2 {
            let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let worker = worker_runtime
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("decode")
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(WaitingDecodeWorker {
                        calls: decode_calls.clone(),
                        first_tokens: decode_tokens,
                        held: held.clone(),
                    }))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap();
            decode_workers.push((worker_runtime, worker));
        }
        let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
        let frontend_workers = frontend_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap();
        let prefill_endpoint = frontend_workers.endpoint("prefill");
        let (classifier_events, mut seen) = tokio::sync::mpsc::unbounded_channel();
        let router = if classifier == ClassifierOn::Prefill {
            let events = classifier_events.clone();
            PrefillRouter::new_with_plugins(
                None,
                Arc::new(TestEndpointProvider::default()),
                RouterMode::KV,
                false,
                64,
                None,
                crate::plugins::RouterPluginBuilder::new(
                    dynamo_kv_router::plugins::host::RouterPlugins::default()
                        .with_request_classifier(Arc::new(move |_context| {
                            Box::new(RecordingClassifier(events.clone()))
                        })),
                ),
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                namespace,
                LoadThresholdHandle::new(Default::default()),
                frontend_runtime.child_token(),
                None,
            )
        } else {
            PrefillRouter::new_with_selection_policy(
                None,
                Arc::new(TestEndpointProvider::default()),
                RouterMode::KV,
                false,
                64,
                None,
                SelectionPolicySource::Registry,
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                namespace,
                LoadThresholdHandle::new(Default::default()),
                frontend_runtime.child_token(),
                None,
            )
        };
        let (_admissions, admitted_ids) = watch::channel(
            prefill_workers
                .iter()
                .map(|(_, worker)| worker.instance().id())
                .collect(),
        );
        router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            group: prefill_endpoint.id().to_string(),
            endpoint: prefill_endpoint,
            generation: 1,
            card: Arc::new(advertised),
            admitted_ids,
            excludes_images: false,
        })));
        tokio::time::timeout(Duration::from_secs(5), async {
            while router.lifecycle_state() != PrefillLifecycleState::Active {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill target must activate");

        // Decode is KV-routed, so each attempt books its request ID in the
        // decode scheduler, whichever of the two decode workers it picks.
        let decode_endpoint = frontend_workers.endpoint("decode");
        let decode_client = decode_endpoint.client().await.unwrap();
        tokio::time::timeout(
            Duration::from_secs(5),
            decode_client
                .instance_avail_watcher()
                .wait_for(|ids| ids.len() == decode_workers.len()),
        )
        .await
        .expect("every decode worker must be discovered")
        .unwrap();
        let (_decode_configs, decode_configs) = watch::channel(
            decode_workers
                .iter()
                .map(|(_, worker)| (worker.instance().id(), ModelRuntimeConfig::default()))
                .collect(),
        );
        let mut decode_router = crate::KvRouter::new(
            decode_endpoint,
            decode_client.clone(),
            decode_configs,
            None,
            64,
            SelectionPolicySource::Registry,
            // Default block tracking. KV events would need a source-membership
            // watch, and selection here does not depend on cached blocks.
            Some(KvRouterConfig {
                skip_initial_worker_wait: true,
                use_kv_events: false,
                ..Default::default()
            }),
            None,
            "decode",
            Some("test-model".into()),
            0,
            None,
            None,
        )
        .await
        .unwrap();
        if classifier == ClassifierOn::Decode {
            decode_router = decode_router
                .with_request_classifier(RecordingClassifier(classifier_events))
                .unwrap();
        }
        let decode = Arc::new(
            RoutingHost::builder(decode_client, RouterMode::KV)
                .kv_router(Arc::new(decode_router))
                .build()
                .await
                .unwrap(),
        );
        let pipeline = Arc::new(PrefillThenDecode {
            router: router.clone(),
            decode,
            errors: Default::default(),
        });
        let migration = crate::migration::Migration::new(
            1,
            None,
            "test-model".into(),
            Arc::new(dynamo_metrics::request::Metrics::new()),
        );
        let next: dynamo_runtime::pipeline::ServerStreamingEngine<
            PreprocessedRequest,
            Annotated<LLMEngineOutput>,
        > = pipeline.clone();
        let request = dynamo_runtime::pipeline::Context::with_id_and_metadata(
            request(),
            uuid::Uuid::new_v4().to_string(),
            Default::default(),
        );
        let result = tokio::time::timeout(Duration::from_secs(10), async {
            // Returns once decode's dispatch returns, while prefill still runs.
            let mut response = migration.generate(request, next).await?;
            let mut tokens = Vec::new();
            let mut failed = false;
            loop {
                // Fail prefill once decode's tokens reach the client.
                if !failed && tokens.len() == decode_tokens.len() {
                    fail_prefill.notify_one();
                    failed = true;
                }
                // Read to the end, so the retry's decode completes its lifecycle.
                let Some(item) = response.next().await else {
                    return Ok(tokens);
                };
                if let Some(error) = item.err() {
                    return Err(anyhow::Error::from(error));
                }
                tokens.extend(item.data.map(|data| data.token_ids).unwrap_or_default());
            }
        })
        .await
        .expect("migration must not hang");
        let report = format!(
            "decode tokens before the failure: {decode_tokens:?}, classifier: {classifier:?}\n\
             retry dispatch errors: {:#?}\nprefill dispatches: {}, decode dispatches: {}",
            pipeline.errors.lock().unwrap(),
            prefill_calls.load(Ordering::SeqCst),
            decode_calls.load(Ordering::SeqCst),
        );
        match result {
            Ok(tokens) => assert_eq!(tokens, [decode_tokens, &[7]].concat(), "{report}"),
            Err(error) => panic!(
                "the migration retry must book decode under the same request ID again; client \
                 got: {error:#}\n{report}"
            ),
        }
        if classifier != ClassifierOn::Neither {
            // Only the prefill hop reports the two legs of an attempt.
            let (sent, responding): (&[_], &[_]) = if classifier == ClassifierOn::Prefill {
                (&["sent", "decode_sent"], &["prefill_done", "responding"])
            } else {
                (&["sent"], &["responding"])
            };
            let mut expected = [&["classify"], sent].concat();
            if !decode_tokens.is_empty() {
                expected.extend(responding);
            }
            expected.extend([sent, responding, &["completed"]].concat());
            let events = tokio::time::timeout(Duration::from_secs(5), async {
                let mut events = Vec::new();
                while let Some(event) = seen.recv().await {
                    events.push(event);
                    if matches!(event, "completed" | "aborted") {
                        break;
                    }
                }
                events
            })
            .await
            .expect("the classifier must see the request end");
            assert_eq!(events, expected, "{report}");
        }
        held.cancel();
        drop(pipeline);
        drop(router);
        for (worker_runtime, worker) in decode_workers.into_iter().chain(prefill_workers) {
            worker.shutdown().await.unwrap();
            worker_runtime.shutdown();
        }
        frontend_runtime.shutdown();
    }

    #[tokio::test]
    async fn migration_rebooks_decode_after_bootstrap_prefill_failure() {
        // Isolate the process-global TCP request server, as in the routing-hop test above.
        const TEST: &str = concat!(
            module_path!(),
            "::migration_rebooks_decode_after_bootstrap_prefill_failure"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            // Longer than the five scenarios' timed waits (up to 25 s each), so a
            // hang in one of them fails inside the child, whose output shows where
            // it stopped.
            let output = tokio::time::timeout(Duration::from_secs(150), child.output())
                .await
                .unwrap()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        // Decode has streamed a token when prefill fails.
        bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Neither).await;
        // Decode routing classifies requests, so the failed attempt's decode
        // also holds a classifier lifecycle under the request ID, before and
        // after decode's first token.
        bootstrap_prefill_failure_rebooks_decode(&[], ClassifierOn::Decode).await;
        bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Decode).await;
        // The prefill router classifies and owns the lifecycle: the failure reaches it as
        // an item of decode's response, and it parks the lifecycle for the retry.
        bootstrap_prefill_failure_rebooks_decode(&[], ClassifierOn::Prefill).await;
        bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Prefill).await;
    }

    #[tokio::test]
    async fn runtime_lora_rejected_before_prefill_dispatch() {
        const TEST: &str = concat!(
            module_path!(),
            "::runtime_lora_rejected_before_prefill_dispatch"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("prefill subprocess must finish within its deadline")
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(
            runtime.clone(),
            DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(kv::Selector::Memory),
                nats_config: None,
                request_plane: RequestPlaneMode::Tcp,
                response_plane: None,
                event_transport_kind: EventTransportKind::Zmq,
            },
        )
        .await
        .unwrap();
        let namespace = format!("runtime-lora-prefill-{}", uuid::Uuid::new_v4());
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(PrefillWorker(0, Some(calls.clone())))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        let runtime_request = || {
            let mut req = request();
            req.routing_mut().runtime_lora.lora_resolution_version =
                Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
            req
        };
        drt.discovery()
            .register(
                DiscoverySpec::from_model(
                    namespace.clone(),
                    "workers".into(),
                    "prefill".into(),
                    &card(None),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let manager = Arc::new(TestEndpointProvider::default());
        let disabled = PrefillRouter::disabled(manager.clone(), RouterMode::RoundRobin, None);
        let mut output = disabled
            .generate(
                SingleIn::new(runtime_request()),
                Arc::new(PrefillWorker(99, None)),
            )
            .await
            .unwrap();
        assert_eq!(
            output.next().await.unwrap().data.unwrap().token_ids,
            vec![99]
        );
        drop(output);
        for (generation, mode) in [(1, RouterMode::RoundRobin), (2, RouterMode::KV)] {
            let selected = card(Some(RouterConfig::new(
                mode,
                KvRouterConfig {
                    use_kv_events: false,
                    router_track_active_blocks: false,
                    ..Default::default()
                },
            )));
            let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
            let target = WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                endpoint: endpoint.clone(),
                group: endpoint.id().to_string(),
                generation,
                card: Arc::new(selected),
                admitted_ids,
                excludes_images: false,
            });
            let target_id = target.id();
            let router = PrefillRouter::new_with_selection_policy(
                None,
                manager.clone(),
                mode,
                false,
                16,
                None,
                SelectionPolicySource::Registry,
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                namespace.clone(),
                LoadThresholdHandle::new(Default::default()),
                drt.child_token(),
                None,
            );
            router.set_target(Some(target));
            tokio::time::timeout(Duration::from_secs(5), async {
                while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(binding)
                    if binding.target_id == target_id)
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("prefill routing mode must activate");
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if let Ok(mut output) = router
                        .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
                        .await
                    {
                        assert_eq!(
                            output.next().await.unwrap().data.unwrap().token_ids,
                            vec![0]
                        );
                        while output.next().await.is_some() {}
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("ordinary request must reach the discovered prefill worker");
            let calls_before = calls.load(Ordering::Relaxed);
            let error = router
                .generate(
                    SingleIn::new(runtime_request()),
                    Arc::new(PrefillWorker(99, Some(calls.clone()))),
                )
                .await
                .expect_err("runtime LoRA must fail before prefill dispatch");
            assert_eq!(
                error.to_string(),
                "InvalidRequest: runtime_lora_disaggregated_unsupported"
            );
            assert!(dynamo_runtime::error::match_error_chain(
                error.as_ref(),
                &[dynamo_runtime::error::ErrorType::InvalidArgument],
                &[],
            ));
            assert_eq!(calls.load(Ordering::Relaxed), calls_before);
        }

        worker.shutdown().await.unwrap();
        runtime.shutdown();
    }

    /// Input length of the request that [`HoldingClassifier`]'s gate holds.
    const HELD_LEN: usize = 77;

    /// Holds requests of [`HELD_LEN`] tokens in the router queue until it is opened.
    #[derive(Default)]
    struct HoldGate {
        open: std::sync::atomic::AtomicBool,
        recheck: std::sync::OnceLock<DispatchRecheck>,
    }

    impl HoldGate {
        fn open(&self) {
            self.open.store(true, Ordering::Release);
            self.recheck.get().expect("gate is attached").notify();
        }
    }

    impl DispatchGate for HoldGate {
        fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
            if head.info().isl_tokens() == HELD_LEN && !self.open.load(Ordering::Acquire) {
                DispatchDecision::Hold { until: None }
            } else {
                DispatchDecision::Go {
                    target: None,
                    backend_priority: None,
                }
            }
        }

        fn attach(&self, recheck: DispatchRecheck) {
            let _ = self.recheck.set(recheck);
        }
    }

    struct HoldingClassifier {
        gate: Arc<HoldGate>,
        held_classified: Arc<AtomicUsize>,
    }

    impl RequestClassifier for HoldingClassifier {
        fn classify(
            &mut self,
            mut request: ClassifyRequest,
            _workers: dynamo_kv_router::plugins::worker_selection::WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            // A lane of its own, so that it holds no other request.
            if request.info().isl_tokens() == HELD_LEN {
                self.held_classified.fetch_add(1, Ordering::Relaxed);
                request.set_lane_key("held");
            }
            Ok(request)
        }

        fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
            Some(self.gate.clone())
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_request_queued_for_a_replaced_prefill_target_moves_to_the_new_one() {
        // The request-plane server is process-global, but other Tokio tests
        // destroy the runtime that owns its accept loop.
        const TEST: &str = concat!(
            module_path!(),
            "::a_request_queued_for_a_replaced_prefill_target_moves_to_the_new_one"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                // The debug routing future exceeds libtest's default 2 MiB stack.
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(60), child.output())
                .await
                .expect("prefill subprocess must finish within its deadline")
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("prefill-replaced-{}", uuid::Uuid::new_v4());
        let mut kv_card = card(Some(RouterConfig::new(
            RouterMode::KV,
            KvRouterConfig {
                use_kv_events: false,
                ..Default::default()
            },
        )));
        kv_card.kv_cache_block_size = 16;
        let mut workers = Vec::new();
        for marker in 0..2 {
            let drt = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("prefill");
            let worker = endpoint
                .endpoint_builder()
                .handler(Ingress::for_engine(Arc::new(PrefillWorker(marker, None))).unwrap())
                .start_with_registration()
                .await
                .unwrap();
            let model = DiscoverySpec::from_model(
                namespace.clone(),
                "workers".into(),
                "prefill".into(),
                &kv_card,
            );
            drt.discovery().register(model.unwrap()).await.unwrap();
            workers.push((worker, drt));
        }
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let client = endpoint.client().await.unwrap();
        let mut instances = client.instance_source.as_ref().clone();
        tokio::time::timeout(
            Duration::from_secs(5),
            instances.wait_for(|instances| instances.len() == 2),
        )
        .await
        .expect("both prefill workers must be discovered")
        .unwrap();
        // Each target admits a pool of one worker.
        let admissions: Vec<_> = workers
            .iter()
            .map(|(worker, _)| watch::channel(vec![worker.instance().id()]))
            .collect();
        let target = |pool: usize| {
            WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                endpoint: endpoint.clone(),
                group: endpoint.id().to_string(),
                generation: pool as u64,
                card: Arc::new(kv_card.clone()),
                admitted_ids: admissions[pool].1.clone(),
                excludes_images: false,
            })
        };

        let gate = Arc::new(HoldGate::default());
        let held_classified = Arc::new(AtomicUsize::new(0));
        let factory: RequestClassifierFactory = Arc::new({
            let (gate, held_classified) = (gate.clone(), held_classified.clone());
            move |_| {
                Box::new(HoldingClassifier {
                    gate: gate.clone(),
                    held_classified: held_classified.clone(),
                })
            }
        });
        let router = PrefillRouter::new_with_plugins(
            None,
            Arc::new(TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            false,
            16,
            None,
            crate::plugins::RouterPluginBuilder::new(
                dynamo_kv_router::plugins::host::RouterPlugins::default()
                    .with_request_classifier(factory),
            ),
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace,
            LoadThresholdHandle::new(Default::default()),
            drt.child_token(),
            None,
        );
        let queued = |binding: &PrefillBinding| {
            binding
                .router
                .kv_router_if_enabled()
                .unwrap()
                .pending_count()
        };
        let hold_one = || {
            let router = router.clone();
            tokio::spawn(async move {
                let mut held = request();
                held.token_ids = vec![1; HELD_LEN].into();
                let mut response = router
                    .generate(SingleIn::new(held), Arc::new(PrefillWorker(99, None)))
                    .await?;
                let worker = response.next().await.unwrap().data.unwrap().token_ids[0];
                while response.next().await.is_some() {}
                anyhow::Ok(worker)
            })
        };

        router.set_target(Some(target(0)));
        await_activation(&router, 0).await;
        let first = router.binding().unwrap();

        let held = hold_one();
        wait_until("the first pool's queue holds the request", || {
            queued(&first) == 1
        })
        .await;
        router.set_target(None);
        let error = tokio::time::timeout(Duration::from_secs(5), held)
            .await
            .expect("no pool can serve the request")
            .unwrap()
            .unwrap_err();
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "{error}"
        );
        wait_until("the request leaves the queue", || queued(&first) == 0).await;

        router.set_target(Some(target(0)));
        let held = hold_one();
        wait_until("the first pool's queue holds the request", || {
            queued(&first) == 1
        })
        .await;
        admissions[0].0.send_replace(vec![]);
        router.set_target(Some(target(1)));
        await_activation(&router, 1).await;
        let second = router.binding().unwrap();
        wait_until("the request moves to the second pool's queue", || {
            (queued(&first), queued(&second)) == (0, 1)
        })
        .await;
        gate.open();
        let worker = tokio::time::timeout(Duration::from_secs(5), held)
            .await
            .expect("the open gate lets the request go")
            .unwrap()
            .unwrap();
        assert_eq!(worker, 1);
        assert_eq!(
            held_classified.load(Ordering::Relaxed),
            2,
            "each request is classified once"
        );

        drop((first, second, router));
        for (worker, _) in workers {
            worker.shutdown().await.unwrap();
        }
        runtime.shutdown();
    }

    async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !done() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
    }
}
