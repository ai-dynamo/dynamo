// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding: the draft model's worker sets, bound into the prefill
//! router of a target model's decode set.
//!
//! Discovery links each target decode set to its draft model's sets in the same namespace
//! ([`SpecDecodeLink`]). The router builds one [`PrefillBinding`] per linked set, as activation
//! builds the prefill hop's, so each draft set gets its own selection and KV index, keyed by the
//! draft model. A router that is never enabled as a target behaves as before.
//!
//! The settings that dispatch to these bindings: [`decode_first`] (Topology A) and [`session`]
//! (Topology B). [`inputs`] holds what every target refuses, and the draft model's prompt;
//! [`domain`], the KV-transfer domains both settings keep.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use arc_swap::ArcSwap;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::spec_decode::{
    DEFAULT_ACCEPTANCE_TIMEOUT, DEFAULT_SESSION_TIMEOUT, DRAFT_PREFILL_SERVER_KEY, SpecDecodeOrder,
    paired_draft_decoder,
};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::protocols::EndpointId;
use dynamo_state_sync::{load::LoadThresholdHandle, runtime_configs::RuntimeConfigWatch};
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;

use super::{PrefillBinding, PrefillBuildContext, PrefillRouter};
use crate::worker_set_target::{CommittedWorkerSetTarget, WorkerSetTarget, WorkerSetTargetId};

mod decode_first;
mod domain;
mod inputs;
mod session;
#[cfg(test)]
mod test_workers;

use decode_first::DecodeFirstRoute;
pub(super) use session::{SessionRoute, SessionStart};

/// How long the driver waits before it retries a draft set whose binding failed to build.
const RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

/// The stage a draft worker set serves for its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftStage {
    /// The draft model's prefill workers in Topology A; its registered draft prefill servers in
    /// Topology B, when the frontend chooses one per session.
    Prefill,
    /// Topology B: the draft model's adapters, one worker per draft decoder.
    Adapter,
}

impl DraftStage {
    /// The worker type of the stage's sets. It picks the binding's load source, metric labels
    /// and KV routing role.
    pub const fn worker_type(self) -> WorkerType {
        match self {
            Self::Prefill => WorkerType::Prefill,
            Self::Adapter => WorkerType::Decode,
        }
    }
}

/// A draft worker set discovery links to a target decode set.
#[derive(Clone)]
pub struct DraftSetTarget {
    pub stage: DraftStage,
    pub target: CommittedWorkerSetTarget,
}

/// The draft model's worker sets linked to one target decode set.
#[derive(Clone)]
pub struct SpecDecodeLink {
    /// The setting the target's decoders pick.
    pub order: SpecDecodeOrder,
    pub draft_model: String,
    /// At most one set per stage. Empty while the draft model has no usable set.
    pub sets: Vec<DraftSetTarget>,
}

impl SpecDecodeLink {
    fn key(&self) -> LinkKey {
        LinkKey {
            order: self.order,
            draft_model: self.draft_model.clone(),
            sets: self
                .sets
                .iter()
                .map(|set| (set.stage, target_id(&set.target)))
                .collect(),
        }
    }
}

/// What makes two links the same: the setting, the draft model, and each set's committed
/// generation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LinkKey {
    order: SpecDecodeOrder,
    draft_model: String,
    sets: Vec<(DraftStage, WorkerSetTargetId)>,
}

impl LinkKey {
    fn links(&self, stage: DraftStage, id: &WorkerSetTargetId) -> bool {
        self.sets
            .iter()
            .any(|(linked_stage, linked_id)| *linked_stage == stage && linked_id == id)
    }
}

fn target_id(target: &CommittedWorkerSetTarget) -> WorkerSetTargetId {
    WorkerSetTargetId::Committed {
        group: target.group.clone(),
        generation: target.generation,
    }
}

/// The target model's decoders, which Topology B readiness pairs with live adapters.
#[derive(Clone)]
pub struct TargetDecoders {
    /// The decode endpoint, by which the provider reads each decoder's KV-transfer domain.
    pub endpoint_id: EndpointId,
    /// The decode set's live worker ids.
    pub live: watch::Receiver<Vec<u64>>,
    /// The decode endpoint's per-worker runtime configs. Their taints name each decoder's draft
    /// decoder.
    pub configs: RuntimeConfigWatch,
    /// The target's context length, from the set's card; `None` when the card gives none. A
    /// Topology B target needs it to fill a request's `max_tokens`, and is not ready without.
    pub context_length: Option<u32>,
    /// Topology B: the set's card says `release_only: true`, so its decoders take a release
    /// request.
    pub takes_release: bool,
    /// Topology B: the sampling values the target model's generation config gives, which fill
    /// those a request leaves open.
    pub sampling_defaults: SamplingDefaults,
}

/// The temperature, `top_p` and `top_k` a target model's generation config gives, which vLLM
/// workers sample with by default; `None` for each value the config does not give.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
}

/// The frontend's settings for its speculative-decoding targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecDecodeSettings {
    /// Topology A: the wait from the offer to the decoder's acceptance. Past it the request
    /// fails with `capacity.worker_overloaded`.
    pub acceptance_timeout: Duration,
    /// Topology B: the wait from the session request to the adapter's "ready". Past it the
    /// request fails with `capacity.worker_overloaded`.
    pub session_timeout: Duration,
    /// Topology B: choose a draft prefill server for each session, from the draft model's
    /// registered servers. A target then needs a live one to be ready.
    pub choose_draft_prefill: bool,
}

impl Default for SpecDecodeSettings {
    fn default() -> Self {
        Self {
            acceptance_timeout: DEFAULT_ACCEPTANCE_TIMEOUT,
            session_timeout: DEFAULT_SESSION_TIMEOUT,
            choose_draft_prefill: false,
        }
    }
}

/// Which setting a request to a speculative-decoding target takes.
pub(in crate::prefill_router) enum SpecDecodeRoute {
    DecodeFirst(DecodeFirstRoute),
    Session(SessionRoute),
}

/// A bound draft set.
pub struct DraftBinding {
    pub stage: DraftStage,
    pub(super) binding: Arc<PrefillBinding>,
    /// The set's per-worker runtime configs: each adapter's pairing taint, each prefill worker's
    /// KV-transfer topology.
    configs: RuntimeConfigWatch,
    /// The token ids the draft's prompt leaves out, from the set's cards: normally the
    /// target's image token. Empty when the cards give none.
    drop_token_ids: Vec<u32>,
    /// Topology B adapters: the set's card says `cache_salt: true`.
    cache_salt: bool,
    /// Topology B adapters: the release limit the set's card gives.
    release_timeout: Option<Duration>,
}

impl DraftBinding {
    /// The set's live worker ids, as its binding's selection sees them.
    pub fn live_worker_ids(&self) -> HashSet<u64> {
        self.binding.router.available_worker_ids()
    }

    /// The addresses of the set's live draft prefill servers, by worker id.
    fn draft_prefill_servers(&self) -> Vec<(u64, serde_json::Value)> {
        let configs = self.configs.borrow();
        let mut servers = self
            .live_worker_ids()
            .into_iter()
            .filter_map(|worker_id| {
                let address = configs
                    .get(&worker_id)?
                    .runtime_data
                    .get(DRAFT_PREFILL_SERVER_KEY)?;
                Some((worker_id, address.clone()))
            })
            .collect::<Vec<_>>();
        servers.sort_by_key(|(worker_id, _)| *worker_id);
        servers
    }
}

/// The bindings of the current link.
#[derive(Default)]
pub struct DraftBindings {
    /// The setting and the draft model; `None` while the router is not linked.
    link: Option<(SpecDecodeOrder, String)>,
    sets: Vec<Arc<DraftBinding>>,
}

impl DraftBindings {
    pub fn order(&self) -> Option<SpecDecodeOrder> {
        self.link.as_ref().map(|(order, _)| *order)
    }

    pub fn draft_model(&self) -> Option<&str> {
        self.link
            .as_ref()
            .map(|(_, draft_model)| draft_model.as_str())
    }

    /// The bound set of `stage`, once its binding is built.
    pub fn stage(&self, stage: DraftStage) -> Option<&Arc<DraftBinding>> {
        self.sets.iter().find(|binding| binding.stage == stage)
    }

    fn holds(&self, stage: DraftStage, id: &WorkerSetTargetId) -> bool {
        self.sets
            .iter()
            .any(|binding| binding.stage == stage && &binding.binding.target_id == id)
    }
}

/// What the driver builds bindings with. Taken from the router's construction; `None` on a
/// disabled router, which never links.
pub(super) struct BuildInputs {
    pub(super) kv_cache_block_size: u32,
    pub(super) kv_router_config: Option<KvRouterConfig>,
    pub(super) load_thresholds: LoadThresholdHandle,
}

/// How many sessions this frontend has open on each adapter, by worker id.
type OpenSessions = Arc<parking_lot::Mutex<HashMap<u64, usize>>>;

/// A router's speculative-decoding state.
pub(super) struct SpecDecodeState {
    inputs: Option<BuildInputs>,
    /// Set once, when discovery enables the router as a speculative-decoding target.
    decoders: OnceLock<TargetDecoders>,
    /// Set with `decoders`.
    settings: OnceLock<SpecDecodeSettings>,
    /// Topology B: the sessions this frontend has open, by adapter. An adapter's free room is
    /// its `max_num_seqs` less these.
    sessions: OpenSessions,
    /// The generation and key of the current link. Link changes and the driver's publications
    /// both run under this lock, so a binding built for a superseded link is never published.
    desired: Mutex<(u64, Option<LinkKey>)>,
    link_tx: watch::Sender<(u64, Option<SpecDecodeLink>)>,
    published: ArcSwap<DraftBindings>,
}

impl SpecDecodeState {
    pub(super) fn new(inputs: Option<BuildInputs>) -> Self {
        Self {
            inputs,
            decoders: OnceLock::new(),
            settings: OnceLock::new(),
            sessions: OpenSessions::default(),
            desired: Mutex::new((0, None)),
            link_tx: watch::Sender::new((0, None)),
            published: ArcSwap::from_pointee(DraftBindings::default()),
        }
    }

    /// Replace the link. Bindings of sets that are no longer linked are dropped at once, so a
    /// request that reads them after discovery republishes its catalog cannot reach a removed
    /// set.
    fn set_link(&self, link: Option<SpecDecodeLink>) -> bool {
        let key = link.as_ref().map(SpecDecodeLink::key);
        let mut desired = self.desired.lock();
        if desired.1 == key {
            return false;
        }
        desired.0 += 1;
        let published = self.published.load();
        let kept = published
            .sets
            .iter()
            .filter(|binding| {
                key.as_ref()
                    .is_some_and(|key| key.links(binding.stage, &binding.binding.target_id))
            })
            .cloned()
            .collect();
        self.published.store(Arc::new(DraftBindings {
            link: link
                .as_ref()
                .map(|link| (link.order, link.draft_model.clone())),
            sets: kept,
        }));
        desired.1 = key;
        self.link_tx.send_replace((desired.0, link));
        true
    }

    /// Publish a binding built for link `generation`, unless the link has changed since.
    fn publish(&self, generation: u64, binding: DraftBinding) -> bool {
        let desired = self.desired.lock();
        if desired.0 != generation {
            return false;
        }
        let published = self.published.load();
        let mut sets = published
            .sets
            .iter()
            .filter(|existing| existing.stage != binding.stage)
            .cloned()
            .collect::<Vec<_>>();
        sets.push(Arc::new(binding));
        self.published.store(Arc::new(DraftBindings {
            link: published.link.clone(),
            sets,
        }));
        true
    }

    /// Whether this target can serve, as far as its draft model goes; `None` when the router is
    /// not a linked speculative-decoding target.
    ///
    /// Topology A needs nothing from the draft model: a target whose draft has no prefill worker
    /// leaves the draft out of its offers. Topology B needs its context length, a live adapter
    /// whose draft decoder a live target decoder is paired with, and, when the frontend chooses
    /// a draft prefill server per session, a live server.
    fn ready(&self) -> Option<bool> {
        let decoders = self.decoders.get()?;
        let published = self.published.load();
        match published.order()? {
            SpecDecodeOrder::DecodeFirst => Some(true),
            SpecDecodeOrder::Session => {
                if decoders.context_length.is_none() {
                    return Some(false);
                }
                let Some(adapters) = published.stage(DraftStage::Adapter) else {
                    return Some(false);
                };
                if self
                    .settings
                    .get()
                    .is_some_and(|settings| settings.choose_draft_prefill)
                    && published
                        .stage(DraftStage::Prefill)
                        .is_none_or(|servers| servers.draft_prefill_servers().is_empty())
                {
                    return Some(false);
                }
                let live_adapters = adapters.live_worker_ids();
                let adapter_configs = adapters.configs.borrow();
                let draft_decoders = live_adapters
                    .iter()
                    .filter_map(|worker_id| adapter_configs.get(worker_id))
                    .filter_map(|config| paired_draft_decoder(&config.taints))
                    .collect::<HashSet<_>>();
                if draft_decoders.is_empty() {
                    return Some(false);
                }
                let decoder_configs = decoders.configs.borrow();
                let live_decoders = decoders.live.borrow();
                Some(
                    live_decoders
                        .iter()
                        .filter_map(|worker_id| decoder_configs.get(worker_id))
                        .filter_map(|config| paired_draft_decoder(&config.taints))
                        .any(|draft_decoder| draft_decoders.contains(draft_decoder)),
                )
            }
        }
    }
}

impl PrefillRouter {
    /// Check a request to a speculative-decoding target: refuse input its setting cannot take,
    /// and return the route its link picks. Any other router, or a target not yet linked, is
    /// left alone.
    pub(in crate::prefill_router) fn spec_decode_route(
        &self,
        request: &PreprocessedRequest,
    ) -> anyhow::Result<Option<SpecDecodeRoute>> {
        if !self.is_spec_decode_target() {
            return Ok(None);
        }
        let bindings = self.draft_bindings();
        let has_images = {
            let drop_token_ids = bindings
                .stage(DraftStage::Prefill)
                .map_or(&[][..], |draft| draft.drop_token_ids.as_slice());
            inputs::check_request(request, bindings.order(), drop_token_ids)?
        };
        Ok(match bindings.order() {
            Some(SpecDecodeOrder::DecodeFirst) => {
                Some(SpecDecodeRoute::DecodeFirst(DecodeFirstRoute {
                    bindings,
                    has_images,
                }))
            }
            Some(SpecDecodeOrder::Session) => {
                let decoders = self.spec_decode.decoders.get();
                Some(SpecDecodeRoute::Session(SessionRoute {
                    bindings,
                    context_length: decoders.and_then(|decoders| decoders.context_length),
                    sampling_defaults: decoders
                        .map(|decoders| decoders.sampling_defaults)
                        .unwrap_or_default(),
                }))
            }
            None => None,
        })
    }

    /// Make this router a speculative-decoding target: discovery's links bind the draft model's
    /// sets from now on, and requests take the setting its link names. Called once, for a decode
    /// set whose cards name a draft model; a disabled router ignores it.
    pub fn enable_spec_decode(
        self: &Arc<Self>,
        decoders: TargetDecoders,
        settings: SpecDecodeSettings,
    ) {
        if self.spec_decode.inputs.is_none() || self.spec_decode.decoders.set(decoders).is_err() {
            return;
        }
        let _ = self.spec_decode.settings.set(settings);
        let router = Arc::downgrade(self);
        let link_rx = self.spec_decode.link_tx.subscribe();
        let cancel_token = self.cancel_token.clone();
        let task_guard = self.task_guard.clone();
        #[cfg(test)]
        let task_state = self.activation_task_state.clone();
        tokio::spawn(async move {
            let _task_guard = task_guard;
            #[cfg(test)]
            let _task_state = task_state;
            Self::drive_spec_decode_link(router, link_rx, cancel_token).await;
        });
    }

    pub(super) fn set_spec_decode_link(&self, link: Option<SpecDecodeLink>) -> bool {
        if self.spec_decode.decoders.get().is_none() {
            return false;
        }
        let changed = self.spec_decode.set_link(link);
        if changed {
            let published = self.spec_decode.published.load();
            tracing::info!(
                model_name = %self.model_name,
                namespace = %self.namespace,
                order = published.order().map(SpecDecodeOrder::as_str),
                draft_model = published.draft_model(),
                "Speculative-decoding link changed"
            );
        }
        changed
    }

    pub(super) fn spec_decode_ready(&self) -> Option<bool> {
        self.spec_decode.ready()
    }

    /// The draft sets bound for the current link.
    pub fn draft_bindings(&self) -> Arc<DraftBindings> {
        self.spec_decode.published.load_full()
    }

    /// Whether discovery made this router a speculative-decoding target. Such a router routes
    /// decode itself, so it needs the decode `RoutingHost` (`set_decode_routing_host`).
    pub fn is_spec_decode_target(&self) -> bool {
        self.spec_decode.decoders.get().is_some()
    }

    /// The frontend's speculative-decoding settings, as discovery gave them when it enabled this
    /// router; the defaults before.
    pub fn spec_decode_settings(&self) -> SpecDecodeSettings {
        self.spec_decode.settings.get().copied().unwrap_or_default()
    }

    /// Build a binding for each linked draft set that has none, and publish it while its link is
    /// current. Mirrors `drive_target`: holds the router weakly, stops with it, and retries a
    /// failed build after [`RETRY_DELAY`].
    async fn drive_spec_decode_link(
        router: Weak<Self>,
        mut link_rx: watch::Receiver<(u64, Option<SpecDecodeLink>)>,
        cancel_token: CancellationToken,
    ) {
        'link: loop {
            let (generation, link) = link_rx.borrow_and_update().clone();
            let missing = match &link {
                Some(link) => {
                    let Some(router_ref) = router.upgrade() else {
                        return;
                    };
                    let published = router_ref.spec_decode.published.load();
                    link.sets
                        .iter()
                        .filter(|set| !published.holds(set.stage, &target_id(&set.target)))
                        .cloned()
                        .collect::<Vec<_>>()
                }
                None => Vec::new(),
            };
            let mut failed = false;
            for set in missing {
                let Some(router_ref) = router.upgrade() else {
                    return;
                };
                let Some((context, kv_cache_block_size, kv_router_config)) = router_ref
                    .draft_build_context(
                        set.stage,
                        link.as_ref().map_or("", |link| link.draft_model.as_str()),
                    )
                else {
                    return;
                };
                drop(router_ref);
                let build = Self::build_draft_binding(
                    context,
                    set.clone(),
                    kv_cache_block_size,
                    kv_router_config,
                );
                tokio::pin!(build);
                let result = tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => return,
                    changed = link_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        continue 'link;
                    }
                    result = &mut build => result,
                };
                let Some(router_ref) = router.upgrade() else {
                    return;
                };
                let endpoint_id = set.target.endpoint.id();
                match result {
                    Ok(binding) => {
                        if router_ref.spec_decode.publish(generation, binding) {
                            tracing::info!(
                                model_name = %router_ref.model_name,
                                namespace = %router_ref.namespace,
                                draft_model = link.as_ref().map(|link| link.draft_model.as_str()),
                                stage = ?set.stage,
                                %endpoint_id,
                                "Speculative-decoding draft set bound"
                            );
                        }
                    }
                    Err(error) => {
                        failed = true;
                        tracing::error!(
                            %error,
                            model_name = %router_ref.model_name,
                            namespace = %router_ref.namespace,
                            draft_model = link.as_ref().map(|link| link.draft_model.as_str()),
                            stage = ?set.stage,
                            %endpoint_id,
                            "Failed to bind speculative-decoding draft set"
                        );
                    }
                }
            }
            tokio::select! {
                biased;
                _ = cancel_token.cancelled() => return,
                changed = link_rx.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
                _ = tokio::time::sleep(RETRY_DELAY), if failed => {}
            }
        }
    }

    /// The context a draft set's binding is built with: this router's settings, keyed by the
    /// draft model, with the stage's worker role.
    fn draft_build_context(
        &self,
        stage: DraftStage,
        draft_model: &str,
    ) -> Option<(PrefillBuildContext, u32, Option<KvRouterConfig>)> {
        let inputs = self.spec_decode.inputs.as_ref()?;
        let context = PrefillBuildContext {
            provider: self.provider.clone(),
            worker_role: stage.worker_type(),
            decode_router_mode: self.decode_router_mode,
            selection_policy: self.selection_policy.clone()?,
            // A draft set's binding neither classifies nor queues requests.
            plugins: None,
            admission_configured: false,
            queueing_configured: false,
            classifier_runtime: Arc::new(OnceLock::new()),
            classifier_workers: Arc::new(parking_lot::RwLock::new(None)),
            prefill_load_estimator: self.prefill_load_estimator.clone(),
            session_affinity_ttl: self.session_affinity_ttl,
            session_affinity_mode: self.session_affinity_mode,
            model_name: draft_model.to_string(),
            load_thresholds: inputs.load_thresholds.clone(),
            parent_token: self.cancel_token.child_token(),
            router_token: self.cancel_token.clone(),
            task_guard: self.task_guard.clone(),
        };
        Some((
            context,
            inputs.kv_cache_block_size,
            inputs.kv_router_config.clone(),
        ))
    }

    async fn build_draft_binding(
        context: PrefillBuildContext,
        set: DraftSetTarget,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
    ) -> anyhow::Result<DraftBinding> {
        let binding = Self::build_binding(
            &context,
            WorkerSetTarget::Committed(set.target.clone()),
            kv_cache_block_size,
            kv_router_config,
        )
        .await?;
        let configs = context
            .provider
            .get_or_create_runtime_config_watcher(&set.target.endpoint)
            .await?;
        // Discovery binds only a set whose block it could read.
        let keys = set.target.card.spec_decode().unwrap_or_default();
        Ok(DraftBinding {
            stage: set.stage,
            binding: Arc::new(binding),
            configs,
            drop_token_ids: keys.drop_token_ids().to_vec(),
            cache_salt: keys.keeps_cache_salts_apart(),
            release_timeout: keys.release_timeout(),
        })
    }
}

#[cfg(test)]
mod tests;
