// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone multi-slot host for persistent KV state agents.

use std::{collections::HashMap, sync::Arc};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use async_trait::async_trait;
#[cfg(test)]
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_router_protocol::identity::CacheOwnerId;
use dynamo_runtime::{
    component::{Component, Endpoint, StartedEndpoint},
    discovery::{
        DiscoveryEvent, DiscoveryInstance, DiscoveryQuery, DiscoverySpec, EventScope,
        EventSourceQuery,
    },
    metrics::MetricsHierarchy,
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn,
        network::Ingress,
    },
    stream,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{SharedZmqPublisherSocket, uses_direct_zmq},
};
use futures::StreamExt;
use prometheus::{IntCounter, IntGaugeVec};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use dynamo_state_sync::direct_zmq_sub_pool::{DirectZmqSubPool, KV_ZMQ_RCVHWM};
use dynamo_state_sync::membership::kv_state_agent::{
    KV_STATE_ATTACHMENT_INTENT_TOPIC_V2, KV_STATE_EVENT_TOPIC_V2, KV_STATE_HOST_TOPIC_V2,
    KvStateAttachmentIntent, KvStateHostAdvertisement, KvStateHostControlRequest,
    KvStateHostStatus, KvStateIngressProtocol, RouterHintAdvertisement,
};

use crate::state_agent::{
    KvStateAgent, KvStateAgentAttachmentConfig, KvStateAgentConfig, KvStateAgentSlotConfig,
    KvStateAgentSockets, KvStateAgentVllmSource,
};

pub const DEFAULT_KV_STATE_AGENT_MAX_SLOTS: usize = 8;
pub const DEFAULT_KV_STATE_AGENT_SLOTS_PER_SOCKET: usize = 1;

#[derive(Clone)]
pub struct KvStateAgentHostConfig {
    pub endpoint: Endpoint,
    pub max_slots: usize,
    /// Slots that share one output PUB socket and one raw-input SUB socket.
    ///
    /// Above one, routers older than shared-endpoint support open one connection
    /// per slot to each shared PUB and receive every co-located slot's traffic.
    pub slots_per_socket: usize,
}

/// Sockets the host's slots share, `slots_per_socket` to each.
struct HostSockets {
    slots_per_socket: usize,
    /// Brokered and NATS transports have no per-publisher socket to share.
    share_publishers: bool,
    // Entries stay in place so hosted slots can retain their publisher index.
    publishers: Vec<(SharedZmqPublisherSocket, usize)>,
    raw_pool: Option<DirectZmqSubPool>,
}

impl HostSockets {
    fn new(
        component: &Component,
        slots_per_socket: usize,
        cancel: CancellationToken,
    ) -> Result<Self> {
        let pooled = slots_per_socket > 1;
        Ok(Self {
            slots_per_socket,
            share_publishers: pooled
                && uses_direct_zmq(component.drt().default_event_transport_kind()),
            publishers: Vec::new(),
            raw_pool: pooled
                .then(|| DirectZmqSubPool::new_raw(slots_per_socket, KV_ZMQ_RCVHWM, cancel))
                .transpose()?,
        })
    }

    fn for_new_slot(&mut self) -> Result<(KvStateAgentSockets, Option<usize>)> {
        let publisher_index = if self.share_publishers {
            let index = match self
                .publishers
                .iter()
                .position(|(_, slots)| *slots < self.slots_per_socket)
            {
                Some(index) => index,
                None => {
                    let socket = SharedZmqPublisherSocket::bind(KV_STATE_EVENT_TOPIC_V2)
                        .context("failed to bind a shared state-agent event socket")?;
                    self.publishers.push((socket, 0));
                    self.publishers.len() - 1
                }
            };
            self.publishers[index].1 += 1;
            Some(index)
        } else {
            None
        };
        Ok((
            KvStateAgentSockets {
                event_socket: publisher_index.map(|index| self.publishers[index].0.clone()),
                raw_pool: self.raw_pool.clone(),
            },
            publisher_index,
        ))
    }
    fn release(&mut self, publisher_index: Option<usize>) {
        if let Some(index) = publisher_index {
            self.publishers[index].1 -= 1;
        }
    }

    fn remove_slot(&mut self, owner: CacheOwnerId, slots: &mut HashMap<CacheOwnerId, HostedSlot>) {
        if let Some(slot) = slots.remove(&owner) {
            self.release(slot.publisher_index);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotLifecycle {
    Active,
    Detached,
    Failed,
}

struct HostedSlot {
    intent_incarnation: Option<u64>,
    producer_instance: Option<dynamo_runtime::component::Instance>,
    lifecycle: SlotLifecycle,
    agent: Option<Arc<KvStateAgent>>,
    publisher_index: Option<usize>,
    global_dp_rank: u32,
    kv_state_endpoint: dynamo_runtime::protocols::EndpointId,
    indexer_domain_id: dynamo_router_protocol::identity::IndexerDomainId,
    kv_block_size: u32,
    ingress_protocol: KvStateIngressProtocol,
    process_local_inventory: bool,
    /// The transfer endpoint the slot's source advertises.
    router_hint_source: RouterHintAdvertisement,
}

impl HostedSlot {
    fn matches(&self, intent: &KvStateAttachmentIntent) -> bool {
        self.global_dp_rank == intent.worker.dp_rank
            && self.kv_state_endpoint == intent.kv_state_endpoint
            && self.indexer_domain_id == intent.indexer_domain_id
            && self.kv_block_size == intent.kv_block_size
            && self.ingress_protocol == intent.ingress_protocol
    }

    /// The slot's source no longer describes the pool `intent` claims, so the
    /// slot is rebuilt instead of reattached. The router treats a source
    /// record as immutable; only a new agent can advertise a different one.
    fn is_superseded_by(&self, intent: &KvStateAttachmentIntent) -> bool {
        let process_local = intent.has_process_local_inventory();
        self.matches(intent)
            && (self.process_local_inventory != process_local
                || self.router_hint_source.requires_native_ids() != intent.router_hint_source.requires_native_ids()
                // An engine-local source names its own engine's transfer endpoint.
                || (process_local && self.router_hint_source != intent.router_hint_source))
    }
}

struct HostMetrics {
    slots: IntGaugeVec,
    capacity_rejected: IntCounter,
}

impl HostMetrics {
    fn new(component: &Component) -> Result<Self> {
        let metrics = component.metrics();
        let slots = metrics
            .create_intgaugevec(
                "kv_state_agent_slots",
                "KV state-agent slots by lifecycle state",
                &["state"],
                &[],
            )
            .context("failed to register KV state-agent slot metrics")?;
        let capacity_rejected = metrics
            .create_intcounter(
                "kv_state_agent_capacity_rejected_total",
                "Attachment intents rejected because the host slot limit was reached",
                &[],
            )
            .context("failed to register KV state-agent capacity metric")?;
        Ok(Self {
            slots,
            capacity_rejected,
        })
    }

    fn publish(&self, status: &KvStateHostStatus) {
        self.slots
            .with_label_values(&["total"])
            .set(status.total_slots as i64);
        self.slots
            .with_label_values(&["active"])
            .set(status.active_slots as i64);
        self.slots
            .with_label_values(&["detached"])
            .set(status.detached_slots as i64);
        self.slots
            .with_label_values(&["failed"])
            .set(status.failed_slots as i64);
    }
}

struct HostControlEngine {
    status: Arc<ArcSwap<KvStateHostStatus>>,
}

#[async_trait]
impl AsyncEngine<SingleIn<KvStateHostControlRequest>, ManyOut<KvStateHostStatus>, anyhow::Error>
    for HostControlEngine
{
    async fn generate(
        &self,
        request: SingleIn<KvStateHostControlRequest>,
    ) -> Result<ManyOut<KvStateHostStatus>> {
        let (request, context) = request.into_parts();
        match request {
            KvStateHostControlRequest::Status => {}
        }
        Ok(ResponseStream::new(
            Box::pin(stream::iter(vec![(*self.status.load_full()).clone()])),
            context.context(),
        ))
    }
}

/// One process-level host sharing a DRT and Tokio runtime across stable slots.
pub struct KvStateAgentHost {
    component: Component,
    status: Arc<ArcSwap<KvStateHostStatus>>,
    cancel: CancellationToken,
    supervisor: Mutex<Option<tokio::task::JoinHandle<()>>>,
    control_endpoint: Mutex<Option<StartedEndpoint>>,
    host_advertisement: Arc<Mutex<Option<DiscoveryInstance>>>,
    terminated: CancellationToken,
}

impl KvStateAgentHost {
    pub async fn start(config: KvStateAgentHostConfig) -> Result<Arc<Self>> {
        if config.max_slots == 0 {
            anyhow::bail!("max_slots must be greater than zero");
        }
        if config.slots_per_socket == 0 {
            anyhow::bail!("slots_per_socket must be greater than zero");
        }

        let component = config.endpoint.component().clone();
        let slots = Arc::new(Mutex::new(HashMap::new()));
        let status = Arc::new(ArcSwap::from_pointee(KvStateHostStatus {
            healthy: true,
            ..Default::default()
        }));
        let control = config
            .endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(HostControlEngine {
                status: status.clone(),
            }))?)
            .graceful_shutdown(true)
            .start_with_registration()
            .await
            .context("failed to start KV state-agent host control endpoint")?;
        let control_target = control.instance().clone();
        let discovery_id = host_discovery_id(component.drt().connection_id());
        let host_ad = KvStateHostAdvertisement {
            protocol_version: dynamo_kv_indexer::host::KvStateProtocolVersion::V2,
            host_instance: control_target.clone(),
            control_target: control_target.clone(),
            max_slots: config.max_slots,
        };
        let host_advertisement = match component
            .drt()
            .discovery()
            .register(DiscoverySpec::EventSource {
                scope: component_scope(&component),
                topic: KV_STATE_HOST_TOPIC_V2.to_string(),
                publisher_id: discovery_id,
                metadata: serde_json::to_value(host_ad)?,
            })
            .await
        {
            Ok(instance) => instance,
            Err(error) => {
                let _ = control.shutdown().await;
                return Err(error).context("failed to advertise KV state-agent host");
            }
        };

        let watch_cancel = CancellationToken::new();
        let stream = match component
            .drt()
            .discovery()
            .list_and_watch(
                DiscoveryQuery::EventSources(EventSourceQuery::topic(
                    component.namespace().name(),
                    component.name(),
                    KV_STATE_ATTACHMENT_INTENT_TOPIC_V2,
                )),
                Some(watch_cancel.clone()),
            )
            .await
        {
            Ok(stream) => stream,
            Err(error) => {
                let _ = component
                    .drt()
                    .discovery()
                    .unregister(host_advertisement)
                    .await;
                let _ = control.shutdown().await;
                return Err(error).context("failed to watch KV state-agent attachment intents");
            }
        };

        let metrics = match HostMetrics::new(&component) {
            Ok(metrics) => metrics,
            Err(error) => {
                let _ = component
                    .drt()
                    .discovery()
                    .unregister(host_advertisement)
                    .await;
                let _ = control.shutdown().await;
                return Err(error);
            }
        };
        let host_advertisement = Arc::new(Mutex::new(Some(host_advertisement)));
        let cancel = CancellationToken::new();
        let sockets = HostSockets::new(&component, config.slots_per_socket, cancel.child_token())?;
        let terminated = CancellationToken::new();
        let supervisor_cancel = cancel.clone();
        let supervisor_component = component.clone();
        let supervisor_status = status.clone();
        let supervisor_slots = slots.clone();
        let supervisor_host_advertisement = host_advertisement.clone();
        let supervisor_terminated = terminated.clone();
        let supervisor = component.drt().runtime().secondary().spawn(async move {
            run_host_supervisor(
                supervisor_component,
                control_target,
                config.max_slots,
                sockets,
                stream,
                supervisor_slots,
                supervisor_status,
                metrics,
                supervisor_cancel,
                supervisor_host_advertisement,
            )
            .await;
            watch_cancel.cancel();
            supervisor_terminated.cancel();
        });

        Ok(Arc::new(Self {
            component,
            status,
            cancel,
            supervisor: Mutex::new(Some(supervisor)),
            control_endpoint: Mutex::new(Some(control)),
            host_advertisement,
            terminated,
        }))
    }

    pub fn status(&self) -> Arc<KvStateHostStatus> {
        self.status.load_full()
    }

    pub async fn wait_terminated(&self) {
        self.terminated.cancelled().await;
    }

    pub async fn shutdown(&self) -> Result<()> {
        self.cancel.cancel();
        if let Some(supervisor) = self.supervisor.lock().await.take() {
            let _ = supervisor.await;
        }
        let unregister_result = match self.host_advertisement.lock().await.take() {
            Some(advertisement) => self
                .component
                .drt()
                .discovery()
                .unregister(advertisement)
                .await
                .context("failed to remove KV state-agent host advertisement"),
            None => Ok(()),
        };
        let endpoint_result = match self.control_endpoint.lock().await.take() {
            Some(endpoint) => endpoint.shutdown().await,
            None => Ok(()),
        };
        unregister_result?;
        endpoint_result?;
        Ok(())
    }
}

impl Drop for KvStateAgentHost {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_host_supervisor(
    component: Component,
    host_instance: dynamo_runtime::component::Instance,
    max_slots: usize,
    mut sockets: HostSockets,
    mut stream: dynamo_runtime::discovery::DiscoveryStream,
    slots: Arc<Mutex<HashMap<CacheOwnerId, HostedSlot>>>,
    status: Arc<ArcSwap<KvStateHostStatus>>,
    metrics: HostMetrics,
    cancel: CancellationToken,
    host_advertisement: Arc<Mutex<Option<DiscoveryInstance>>>,
) {
    let mut intents: HashMap<CacheOwnerId, HashMap<u64, KvStateAttachmentIntent>> = HashMap::new();
    let mut intent_owners: HashMap<u64, CacheOwnerId> = HashMap::new();
    let mut capacity_rejected_total = 0u64;
    let mut watch_ended = false;

    loop {
        let event = tokio::select! {
            biased;
            _ = cancel.cancelled() => break,
            event = stream.next() => event,
        };
        let Some(event) = event else {
            tracing::error!("KV state-agent attachment-intent watch ended");
            watch_ended = true;
            break;
        };
        let owner =
            match reconcile_intent_event(event, &host_instance, &mut intents, &mut intent_owners) {
                Ok(owner) => owner,
                Err(error) => {
                    tracing::warn!(%error, "Ignoring invalid KV state-agent attachment intent");
                    continue;
                }
            };
        let Some(owner) = owner else {
            continue;
        };
        let mut slots_guard = slots.lock().await;
        if let Err(error) = reconcile_owner(
            &component,
            owner,
            &intents,
            &mut slots_guard,
            max_slots,
            &mut sockets,
            &mut capacity_rejected_total,
            &metrics,
        )
        .await
        {
            tracing::error!(%owner, %error, "Failed to reconcile KV state-agent slot");
        }
        publish_host_status(
            &slots_guard,
            capacity_rejected_total,
            true,
            &status,
            &metrics,
        );
    }

    let mut slots = slots.lock().await;
    publish_host_status(&slots, capacity_rejected_total, false, &status, &metrics);
    for slot in slots.values_mut() {
        if let Some(agent) = slot.agent.take()
            && let Err(error) = agent.shutdown().await
        {
            tracing::warn!(%error, "Failed to stop hosted KV state agent");
        }
    }
    drop(slots);
    if let Some(raw_pool) = &sockets.raw_pool {
        raw_pool.shutdown().await;
    }
    if watch_ended {
        let current = host_advertisement.lock().await.clone();
        if let Some(current) = current {
            if let Err(error) = component
                .drt()
                .discovery()
                .unregister(current.clone())
                .await
            {
                tracing::error!(%error, "Failed to withdraw unhealthy KV state-agent host advertisement");
            } else {
                let mut advertisement = host_advertisement.lock().await;
                if advertisement.as_ref() == Some(&current) {
                    *advertisement = None;
                }
            }
        }
    }
}

fn reconcile_intent_event(
    event: Result<DiscoveryEvent>,
    host_instance: &dynamo_runtime::component::Instance,
    intents: &mut HashMap<CacheOwnerId, HashMap<u64, KvStateAttachmentIntent>>,
    intent_owners: &mut HashMap<u64, CacheOwnerId>,
) -> Result<Option<CacheOwnerId>> {
    let event = event?;
    let (scope, topic, publisher_id, metadata) = match event {
        DiscoveryEvent::Added(DiscoveryInstance::EventSource {
            scope,
            topic,
            publisher_id,
            metadata,
        }) => (scope, topic, publisher_id, metadata),
        DiscoveryEvent::Removed(dynamo_runtime::discovery::DiscoveryInstanceId::EventSource(
            id,
        )) => {
            if id.scope
                != (EventScope::Component {
                    namespace: host_instance.namespace.clone(),
                    component: host_instance.component.clone(),
                })
                || id.topic != KV_STATE_ATTACHMENT_INTENT_TOPIC_V2
            {
                return Ok(None);
            }
            let Some(owner) = intent_owners.remove(&id.publisher_id) else {
                return Ok(None);
            };
            if let Some(owner_intents) = intents.get_mut(&owner) {
                owner_intents.remove(&id.publisher_id);
                if owner_intents.is_empty() {
                    intents.remove(&owner);
                }
            }
            return Ok(Some(owner));
        }
        DiscoveryEvent::Added(_)
        | DiscoveryEvent::Removed(_)
        | DiscoveryEvent::ModelTaintsUpdated(_)
        | DiscoveryEvent::Resync(_) => return Ok(None),
    };
    if scope
        != (EventScope::Component {
            namespace: host_instance.namespace.clone(),
            component: host_instance.component.clone(),
        })
        || topic != KV_STATE_ATTACHMENT_INTENT_TOPIC_V2
    {
        anyhow::bail!("attachment intent has an unexpected scope or topic");
    }
    let intent: KvStateAttachmentIntent = serde_json::from_value(metadata)?;
    validate_intent(&intent, host_instance, publisher_id)?;
    let owner = intent.cache_owner_id;
    if let Some(previous_owner) = intent_owners.get(&publisher_id)
        && *previous_owner != owner
    {
        anyhow::bail!("intent discovery identity changed its CacheOwnerId");
    }
    let owner_intents = intents.entry(owner).or_default();
    if owner_intents
        .get(&publisher_id)
        .is_some_and(|previous| previous != &intent)
    {
        anyhow::bail!("intent incarnation changed its immutable descriptor");
    }
    owner_intents.insert(publisher_id, intent);
    intent_owners.insert(publisher_id, owner);
    Ok(Some(owner))
}

fn validate_intent(
    intent: &KvStateAttachmentIntent,
    host_instance: &dynamo_runtime::component::Instance,
    publisher_id: u64,
) -> Result<()> {
    if &intent.target_host != host_instance {
        anyhow::bail!("attachment intent targets another host incarnation");
    }
    if intent.intent_incarnation != publisher_id {
        anyhow::bail!("intent incarnation does not match its discovery identity");
    }
    if intent.kv_block_size == 0 {
        anyhow::bail!("attachment intent has zero KV block size");
    }
    if intent.cache_owner_id.pool().indexer_domain() != intent.indexer_domain_id {
        anyhow::bail!("attachment intent indexer domain disagrees with CacheOwnerId");
    }
    if !intent.ingress_protocol.supports_owned_residency() {
        anyhow::bail!("unsupported state-agent raw ingress protocol");
    }
    if intent.raw_zmq_endpoint.is_empty() {
        anyhow::bail!("attachment intent must supply a resolved raw endpoint");
    }
    if !intent.raw_zmq_endpoint.starts_with("tcp://") {
        anyhow::bail!("attachment intent raw endpoint must use the tcp:// scheme");
    }
    Ok(())
}

fn slot_endpoint_name(owner: CacheOwnerId) -> String {
    let pool = owner.pool();
    let domain = pool.indexer_domain();
    format!(
        "slot_{}_{}_{}_{}",
        domain.cache_semantics(),
        domain.routing_scope(),
        pool.cluster_id(),
        owner.slot()
    )
}

#[allow(clippy::too_many_arguments)]
async fn reconcile_owner(
    component: &Component,
    owner: CacheOwnerId,
    intents: &HashMap<CacheOwnerId, HashMap<u64, KvStateAttachmentIntent>>,
    slots: &mut HashMap<CacheOwnerId, HostedSlot>,
    max_slots: usize,
    sockets: &mut HostSockets,
    capacity_rejected_total: &mut u64,
    metrics: &HostMetrics,
) -> Result<()> {
    let matching = intents.get(&owner);
    let intent = match matching.map(HashMap::len).unwrap_or(0) {
        0 => {
            if let Some(slot) = slots.get_mut(&owner) {
                if slot.process_local_inventory {
                    release_slot(owner, slots, sockets).await;
                } else {
                    detach_slot(slot).await?;
                    if slot.agent.is_none() {
                        sockets.remove_slot(owner, slots);
                    }
                }
            }
            return Ok(());
        }
        1 => matching.and_then(|items| items.values().next()).cloned(),
        _ => {
            if let Some(slot) = slots.get_mut(&owner) {
                detach_slot(slot).await?;
                slot.lifecycle = SlotLifecycle::Failed;
            }
            tracing::warn!(%owner, "Ambiguous attachment intents; slot remains detached");
            return Ok(());
        }
    };
    let intent = intent.expect("one intent was counted");

    if slots
        .get(&owner)
        .is_some_and(|slot| slot.is_superseded_by(&intent))
    {
        tracing::info!(%owner, "Rebuilding KV state-agent slot for a changed inventory lifetime or transfer endpoint");
        release_slot(owner, slots, sockets).await;
    }

    if !slots.contains_key(&owner) {
        // NOTE: Detached persistent agents retain CacheOwner/index/recovery state
        // and count against max_slots. Engine-local slots release their capacity
        // when their last intent disappears. A superseded slot was released just
        // above and takes its capacity back here. Failed construction remains
        // reserved only until its matching intent disappears.
        // TODO(#13044): require explicit decommission/migration authority
        // before reclaiming a durable owner from a long-lived host.
        if slots.len() >= max_slots {
            *capacity_rejected_total = capacity_rejected_total.saturating_add(1);
            metrics.capacity_rejected.inc();
            tracing::warn!(%owner, max_slots, "Rejecting KV state-agent intent at capacity");
            return Ok(());
        }
        let slot_shape = HostedSlot {
            intent_incarnation: Some(intent.intent_incarnation),
            producer_instance: Some(intent.producer_instance.clone()),
            lifecycle: SlotLifecycle::Failed,
            agent: None,
            publisher_index: None,
            global_dp_rank: intent.worker.dp_rank,
            kv_state_endpoint: intent.kv_state_endpoint.clone(),
            indexer_domain_id: intent.indexer_domain_id,
            kv_block_size: intent.kv_block_size,
            ingress_protocol: intent.ingress_protocol,
            process_local_inventory: intent.has_process_local_inventory(),
            router_hint_source: intent.router_hint_source.clone(),
        };
        slots.insert(owner, slot_shape);
        let (slot_sockets, publisher_index) = sockets.for_new_slot()?;
        let agent = match KvStateAgent::start(KvStateAgentConfig {
            endpoint: component.endpoint(slot_endpoint_name(owner)),
            kv_state_endpoint: intent.kv_state_endpoint.clone(),
            slot: KvStateAgentSlotConfig {
                cache_owner_id: owner,
                global_dp_rank: intent.worker.dp_rank,
                router_hint_source: intent.router_hint_source.clone(),
            },
            kv_block_size: intent.kv_block_size,
            ingress_protocol: intent.ingress_protocol,
            process_local_inventory: intent.has_process_local_inventory(),
            sockets: slot_sockets.clone(),
        })
        .await
        {
            Ok(agent) => Arc::new(agent),
            Err(error) => {
                // Keep the failed reservation until this exact intent disappears.
                // It remains capacity-accounted and avoids implicit construction
                // retries under an unchanged lease-owned request. Its socket share
                // is returned now; the slot never published on it.
                sockets.release(publisher_index);
                return Err(error).context("failed to construct stable state-agent slot");
            }
        };
        let slot = slots.get_mut(&owner).expect("inserted above");
        slot.agent = Some(agent);
        slot.publisher_index = publisher_index;
    }

    let slot = slots.get_mut(&owner).expect("slot exists");
    if !slot.matches(&intent) {
        slot.lifecycle = SlotLifecycle::Failed;
        anyhow::bail!("attachment intent conflicts with immutable stable slot properties");
    }
    if slot.intent_incarnation == Some(intent.intent_incarnation)
        && slot.lifecycle == SlotLifecycle::Active
    {
        return Ok(());
    }
    detach_slot(slot).await?;
    let agent = slot
        .agent
        .as_ref()
        .context("failed slot has no state agent")?;
    agent
        .attach(KvStateAgentAttachmentConfig {
            producer_instance: intent.producer_instance.clone(),
            intent_incarnation: intent.intent_incarnation,
            worker: intent.worker,
            router_hint_source: intent.router_hint_source.metadata().cloned(),
            vllm_source: KvStateAgentVllmSource {
                endpoint: intent.raw_zmq_endpoint.clone(),
                topic: intent.raw_topic.clone(),
                image_token_id: intent.image_token_id,
                video_token_id: intent.video_token_id,
                engine_owned_mm_identity: intent.engine_owned_mm_identity,
                mm_request_cache_scope: intent.mm_request_cache_scope,
                ingress_protocol: intent.ingress_protocol,
            },
        })
        .await
        .context("failed to attach raw KV source")?;
    slot.intent_incarnation = Some(intent.intent_incarnation);
    slot.producer_instance = Some(intent.producer_instance);
    slot.lifecycle = SlotLifecycle::Active;
    Ok(())
}

/// Stops a slot's agent, which withdraws its source, and frees the slot.
async fn release_slot(
    owner: CacheOwnerId,
    slots: &mut HashMap<CacheOwnerId, HostedSlot>,
    sockets: &mut HostSockets,
) {
    let Some(slot) = slots.get_mut(&owner) else {
        return;
    };
    if let Err(error) = detach_slot(slot).await {
        tracing::warn!(%owner, %error, "Failed to detach released KV state-agent slot");
    }
    if let Some(agent) = slot.agent.take()
        && let Err(error) = agent.shutdown().await
    {
        tracing::warn!(%owner, %error, "Failed to stop released KV state agent");
    }
    sockets.remove_slot(owner, slots);
}

async fn detach_slot(slot: &mut HostedSlot) -> Result<()> {
    slot.intent_incarnation = None;
    slot.producer_instance = None;
    slot.lifecycle = SlotLifecycle::Failed;
    let Some(agent) = slot.agent.as_ref() else {
        return Ok(());
    };
    if let Some(attachment) = agent.status().attachment.as_ref() {
        agent.detach(attachment.generation).await?;
    }
    slot.lifecycle = SlotLifecycle::Detached;
    Ok(())
}

fn publish_host_status(
    slots: &HashMap<CacheOwnerId, HostedSlot>,
    capacity_rejected_total: u64,
    healthy: bool,
    destination: &Arc<ArcSwap<KvStateHostStatus>>,
    metrics: &HostMetrics,
) {
    let status = KvStateHostStatus {
        healthy,
        total_slots: slots.len(),
        active_slots: slots
            .values()
            .filter(|slot| slot.lifecycle == SlotLifecycle::Active)
            .count(),
        detached_slots: slots
            .values()
            .filter(|slot| slot.lifecycle == SlotLifecycle::Detached)
            .count(),
        failed_slots: slots
            .values()
            .filter(|slot| slot.lifecycle == SlotLifecycle::Failed)
            .count(),
        capacity_rejected_total,
        error: (!healthy).then(|| "KV state-agent host supervisor is not running".to_string()),
    };
    metrics.publish(&status);
    destination.store(Arc::new(status));
}

fn component_scope(component: &Component) -> EventScope {
    EventScope::Component {
        namespace: component.namespace().name(),
        component: component.name().to_string(),
    }
}

fn host_discovery_id(instance_id: u64) -> u64 {
    const JSON_SAFE_MASK: u64 = (1u64 << 53) - 1;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"dynamo/kv-state-host/v2");
    hasher.update(&instance_id.to_be_bytes());
    let value = u64::from_be_bytes(
        hasher.finalize().as_bytes()[..8]
            .try_into()
            .expect("BLAKE3 digest has eight prefix bytes"),
    );
    (value & JSON_SAFE_MASK).max(1)
}

#[cfg(test)]
mod tests {
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_runtime::component::{Instance, TransportType};
    use dynamo_runtime::discovery::DiscoveryInstanceId;
    use dynamo_runtime::protocols::EndpointId;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    use super::*;
    use dynamo_state_sync::membership::kv_state_agent::{
        KV_STATE_SOURCE_TOPIC_V2, KvStateSourceAdvertisement,
    };

    #[test]
    fn failed_slot_returns_its_shared_socket_share() {
        let mut sockets = HostSockets {
            slots_per_socket: 2,
            share_publishers: true,
            publishers: Vec::new(),
            raw_pool: None,
        };
        sockets.for_new_slot().unwrap();
        let (_, failed) = sockets.for_new_slot().unwrap();
        sockets.release(failed);
        assert_eq!(sockets.for_new_slot().unwrap().1, failed);

        assert_eq!(sockets.publishers.len(), 1);
        assert_eq!(sockets.publishers[0].1, 2);
    }

    #[test]
    fn removed_slots_reuse_their_shared_publisher() {
        let mut sockets = HostSockets {
            slots_per_socket: 2,
            share_publishers: true,
            publishers: Vec::new(),
            raw_pool: None,
        };
        let mut slots = HashMap::new();
        for _ in 0..4 {
            for id in [1, 2] {
                let owner = owner(id);
                slots.insert(
                    owner,
                    HostedSlot {
                        intent_incarnation: None,
                        producer_instance: None,
                        lifecycle: SlotLifecycle::Detached,
                        agent: None,
                        publisher_index: sockets.for_new_slot().unwrap().1,
                        global_dp_rank: 0,
                        kv_state_endpoint: EndpointId::from("ns.backend.generate"),
                        indexer_domain_id: owner.pool().indexer_domain(),
                        kv_block_size: 64,
                        ingress_protocol: KvStateIngressProtocol::SglangHiCacheV1,
                        process_local_inventory: true,
                        router_hint_source: Default::default(),
                    },
                );
            }
            assert_eq!(sockets.publishers.len(), 1);
            assert_eq!(sockets.publishers[0].1, 2);
            sockets.remove_slot(owner(1), &mut slots);
            assert_eq!(sockets.publishers[0].1, 1);
            sockets.remove_slot(owner(2), &mut slots);
            assert!(slots.is_empty());
            assert_eq!(sockets.publishers[0].1, 0);
        }
    }

    async fn test_component() -> Component {
        DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap()
        .namespace("state-agent-host-test")
        .unwrap()
        .component("host")
        .unwrap()
    }

    #[test]
    fn missing_intent_releases_failed_engine_local_slot_but_retains_durable_slot() {
        for (protocol, declared, has_process_local_inventory) in [
            (KvStateIngressProtocol::SglangHiCacheV1, false, true),
            (KvStateIngressProtocol::VllmResidencyV1, true, true),
            (KvStateIngressProtocol::VllmResidencyV1, false, false),
        ] {
            let agent_runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let (mut slots, mut sockets, mut request) = agent_runtime.block_on(async {
                let component = test_component().await;
                let raw = SharedZmqPublisherSocket::bind("raw-kv").unwrap();
                let mut request = intent(
                    &instance("kv_state_agent", 1),
                    instance("producer", 11),
                    owner(4),
                    WorkerWithDpRank::new(17, 4),
                    101,
                );
                request.ingress_protocol = protocol;
                request.process_local_inventory = declared;
                request.raw_zmq_endpoint = raw.endpoint().to_string();
                let mut slots = HashMap::new();
                let mut sockets = HostSockets {
                    slots_per_socket: 2,
                    share_publishers: true,
                    publishers: Vec::new(),
                    raw_pool: None,
                };
                reconcile_owner(
                    &component,
                    request.cache_owner_id,
                    &HashMap::from([(
                        request.cache_owner_id,
                        HashMap::from([(request.intent_incarnation, request.clone())]),
                    )]),
                    &mut slots,
                    1,
                    &mut sockets,
                    &mut 0,
                    &HostMetrics::new(&component).unwrap(),
                )
                .await
                .unwrap();
                assert_eq!(
                    slots[&request.cache_owner_id].lifecycle,
                    SlotLifecycle::Active
                );
                (slots, sockets, request)
            });
            let agent = slots[&request.cache_owner_id]
                .agent
                .as_ref()
                .unwrap()
                .clone();
            let generation = agent.status().attachment.as_ref().unwrap().generation;
            let publisher_index = slots[&request.cache_owner_id].publisher_index;
            // Abort the real coordinator and recovery endpoint: detach encounters
            // a closed channel, and shutdown encounters the endpoint's JoinError.
            drop(agent_runtime);

            let host_runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            host_runtime.block_on(async {
                let component = test_component().await;
                let metrics = HostMetrics::new(&component).unwrap();
                let mut rejected = 0;
                assert!(agent.detach(generation).await.is_err());
                let result = reconcile_owner(
                    &component,
                    request.cache_owner_id,
                    &HashMap::new(),
                    &mut slots,
                    1,
                    &mut sockets,
                    &mut rejected,
                    &metrics,
                )
                .await;
                if has_process_local_inventory {
                    result.unwrap();
                    assert!(slots.is_empty());
                    assert_eq!(Arc::strong_count(&agent), 1);
                    assert_eq!(sockets.publishers[0].1, 0);
                    // Shutdown must already have consumed the aborted endpoint.
                    agent.shutdown().await.unwrap();
                } else {
                    assert!(result.is_err());
                    assert_eq!(
                        slots[&request.cache_owner_id].lifecycle,
                        SlotLifecycle::Failed
                    );
                    assert!(Arc::ptr_eq(
                        slots[&request.cache_owner_id].agent.as_ref().unwrap(),
                        &agent
                    ));
                    assert_eq!(sockets.publishers[0].1, 1);
                }

                let raw = SharedZmqPublisherSocket::bind("replacement-kv").unwrap();
                request.cache_owner_id = owner(5);
                request.raw_zmq_endpoint = raw.endpoint().to_string();
                reconcile_owner(
                    &component,
                    request.cache_owner_id,
                    &HashMap::from([(
                        request.cache_owner_id,
                        HashMap::from([(request.intent_incarnation, request.clone())]),
                    )]),
                    &mut slots,
                    1,
                    &mut sockets,
                    &mut rejected,
                    &metrics,
                )
                .await
                .unwrap();
                assert_eq!(slots.len(), 1);
                assert_eq!(sockets.publishers.len(), 1);
                assert_eq!(sockets.publishers[0].1, 1);
                if has_process_local_inventory {
                    let replacement = &slots[&request.cache_owner_id];
                    assert_eq!(replacement.lifecycle, SlotLifecycle::Active);
                    assert_eq!(replacement.publisher_index, publisher_index);
                    assert_eq!(rejected, 0);
                    replacement
                        .agent
                        .as_ref()
                        .unwrap()
                        .shutdown()
                        .await
                        .unwrap();
                } else {
                    assert!(!slots.contains_key(&request.cache_owner_id));
                    assert_eq!(rejected, 1);
                }
            });
        }
    }

    fn instance(component: &str, instance_id: u64) -> Instance {
        Instance {
            namespace: "ns".to_string(),
            component: component.to_string(),
            endpoint: "control".to_string(),
            instance_id,
            transport: TransportType::Tcp(format!("tcp://127.0.0.1:{}", 10_000 + instance_id)),
            device_type: None,
            request_plane_codec: None,
        }
    }

    fn owner(slot: u8) -> CacheOwnerId {
        CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
        )
    }

    fn intent(
        host: &Instance,
        producer: Instance,
        owner: CacheOwnerId,
        worker: WorkerWithDpRank,
        incarnation: u64,
    ) -> KvStateAttachmentIntent {
        KvStateAttachmentIntent {
            target_host: host.clone(),
            producer_instance: producer,
            intent_incarnation: incarnation,
            cache_owner_id: owner,
            worker,
            kv_state_endpoint: EndpointId::from("ns.backend.generate"),
            indexer_domain_id: owner.pool().indexer_domain(),
            kv_block_size: 64,
            ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
            raw_zmq_endpoint: format!("tcp://127.0.0.1:{}", 20_000 + worker.dp_rank),
            raw_topic: "kv-events-residency-v1".to_string(),
            image_token_id: None,
            video_token_id: None,
            engine_owned_mm_identity: false,
            mm_request_cache_scope: false,
            process_local_inventory: false,
            router_hint_source: Default::default(),
        }
    }

    #[test]
    fn router_hint_metadata_does_not_change_stable_slot_identity() {
        let host = instance("kv_state_agent", 1);
        let owner = owner(4);
        let original = intent(
            &host,
            instance("producer", 2),
            owner,
            WorkerWithDpRank::new(17, 3),
            71,
        );
        let mut slot = HostedSlot {
            intent_incarnation: None,
            producer_instance: None,
            lifecycle: SlotLifecycle::Detached,
            agent: None,
            publisher_index: None,
            global_dp_rank: original.worker.dp_rank,
            kv_state_endpoint: original.kv_state_endpoint.clone(),
            indexer_domain_id: original.indexer_domain_id,
            kv_block_size: original.kv_block_size,
            ingress_protocol: original.ingress_protocol,
            process_local_inventory: original.has_process_local_inventory(),
            router_hint_source: original.router_hint_source.clone(),
        };
        let mut upgraded = original.clone();
        upgraded.router_hint_source = RouterHintAdvertisement::new(
            Some(RouterHintSourceMetadata {
                source_control_endpoint: "tcp://persistent-owner:23280".to_string(),
                worker_type: "prefill".to_string(),
                topology_domains: Default::default(),
                remote_fetch_capabilities: Default::default(),
            }),
            false,
        );

        assert!(slot.matches(&original));
        assert!(slot.matches(&upgraded));
        // A durable slot keeps its agent, and so its inventory, across a hint change.
        assert!(!slot.is_superseded_by(&original));
        assert!(!slot.is_superseded_by(&upgraded));

        // A durable source must also withdraw the old hint endpoint when its
        // producer starts publishing canonical event IDs.
        let mut canonical = upgraded.clone();
        canonical.router_hint_source =
            RouterHintAdvertisement::new(upgraded.router_hint_source.metadata().cloned(), true);
        assert!(slot.is_superseded_by(&canonical));

        // A changed lifetime needs a new source, in either direction.
        let mut engine_local = original.clone();
        engine_local.process_local_inventory = true;
        assert!(slot.matches(&engine_local));
        assert!(slot.is_superseded_by(&engine_local));
        slot.process_local_inventory = true;
        assert!(!slot.is_superseded_by(&engine_local));
        assert!(slot.is_superseded_by(&original));

        // So does an engine-local slot whose engine moved.
        engine_local.router_hint_source = upgraded.router_hint_source.clone();
        assert!(slot.is_superseded_by(&engine_local));

        // A changed identity still fails the slot instead of rebuilding it.
        engine_local.kv_block_size += 1;
        assert!(!slot.matches(&engine_local));
        assert!(!slot.is_superseded_by(&engine_local));
    }

    #[tokio::test]
    async fn superseded_slot_is_rebuilt_from_the_claiming_intent() {
        let hint = |host: &str, canonical: bool| {
            RouterHintAdvertisement::new(
                Some(RouterHintSourceMetadata {
                    source_control_endpoint: format!("tcp://{host}:23280"),
                    worker_type: "aggregated".to_string(),
                    topology_domains: Default::default(),
                    remote_fetch_capabilities: Default::default(),
                }),
                canonical,
            )
        };
        // A worker upgraded under a running host declares a new lifetime after
        // its old intent is gone; a replacement pod overlaps the pod it replaces.
        for overlap in [false, true] {
            let component = test_component().await;
            let metrics = HostMetrics::new(&component).unwrap();
            let raw = SharedZmqPublisherSocket::bind("raw-kv").unwrap();
            let mut first = intent(
                &instance("kv_state_agent", 1),
                instance("producer", 11),
                owner(4),
                WorkerWithDpRank::new(17, 4),
                101,
            );
            first.raw_zmq_endpoint = raw.endpoint().to_string();
            first.process_local_inventory = overlap;
            first.router_hint_source = hint("old-pod", false);
            let mut second = first.clone();
            second.producer_instance = instance("producer", 12);
            second.worker = WorkerWithDpRank::new(18, 4);
            second.intent_incarnation = 102;
            second.process_local_inventory = true;
            second.mm_request_cache_scope = true;
            second.router_hint_source = hint("new-pod", true);
            let owner = first.cache_owner_id;
            let claims = |intents: &[&KvStateAttachmentIntent]| {
                let claims: HashMap<_, _> = intents
                    .iter()
                    .map(|intent| (intent.intent_incarnation, (*intent).clone()))
                    .collect();
                if claims.is_empty() {
                    HashMap::new()
                } else {
                    HashMap::from([(owner, claims)])
                }
            };

            let mut slots = HashMap::new();
            let mut sockets = HostSockets {
                slots_per_socket: 2,
                share_publishers: true,
                publishers: Vec::new(),
                raw_pool: None,
            };
            let mut rejected = 0;
            let between: &[&KvStateAttachmentIntent] =
                if overlap { &[&first, &second] } else { &[] };
            let mut publishers = Vec::new();
            for step in [&[&first][..], between, &[&second][..]] {
                reconcile_owner(
                    &component,
                    owner,
                    &claims(step),
                    &mut slots,
                    1,
                    &mut sockets,
                    &mut rejected,
                    &metrics,
                )
                .await
                .unwrap();
                let agent = slots[&owner].agent.as_ref().unwrap();
                publishers.push(agent.identity().publisher_id);
            }

            let slot = &slots[&owner];
            assert_eq!(slot.lifecycle, SlotLifecycle::Active);
            assert!(slot.process_local_inventory);
            assert_eq!(rejected, 0);
            assert_eq!(sockets.publishers[0].1, 1);
            let agent = slot.agent.as_ref().unwrap();
            // The slot keeps its agent until the claiming intent supersedes it.
            assert_eq!(publishers[0], publishers[1]);
            assert_ne!(publishers[0], publishers[2]);
            let advertised: Vec<KvStateSourceAdvertisement> = component
                .drt()
                .discovery()
                .list(DiscoveryQuery::EventSources(
                    EventSourceQuery::endpoint_topic(
                        first.kv_state_endpoint.clone(),
                        KV_STATE_SOURCE_TOPIC_V2,
                    ),
                ))
                .await
                .unwrap()
                .into_iter()
                .map(|source| match source {
                    DiscoveryInstance::EventSource { metadata, .. } => {
                        serde_json::from_value(metadata).unwrap()
                    }
                    other => panic!("unexpected discovery record: {other:?}"),
                })
                .collect();
            assert_eq!(
                advertised.len(),
                1,
                "the superseded source must be withdrawn"
            );
            assert_eq!(advertised[0].publisher_id, agent.identity().publisher_id);
            let wire = serde_json::to_value(&advertised[0]).unwrap();
            assert!(wire.get("router_hint_source").is_none());
            assert_eq!(
                wire["router_hint_native_ids_source"]["source_control_endpoint"],
                "tcp://new-pod:23280"
            );
            assert_eq!(advertised[0].router_hint_source, second.router_hint_source);
            agent.shutdown().await.unwrap();
        }
    }

    fn added(
        host: &Instance,
        publisher_id: u64,
        intent: &KvStateAttachmentIntent,
    ) -> DiscoveryEvent {
        DiscoveryEvent::Added(DiscoveryInstance::EventSource {
            scope: EventScope::Component {
                namespace: host.namespace.clone(),
                component: host.component.clone(),
            },
            topic: KV_STATE_ATTACHMENT_INTENT_TOPIC_V2.to_string(),
            publisher_id,
            metadata: serde_json::to_value(intent).unwrap(),
        })
    }

    #[test]
    fn producer_owned_global_rank_slices_do_not_collide() {
        let host = instance("kv_state_agent", 1);
        let leader_worker_id = 17;
        let first = intent(
            &host,
            instance("sglang_node_a", 11),
            owner(4),
            WorkerWithDpRank::new(leader_worker_id, 4),
            101,
        );
        let second = intent(
            &host,
            instance("sglang_node_b", 12),
            owner(7),
            WorkerWithDpRank::new(leader_worker_id, 7),
            202,
        );
        let mut intents = HashMap::new();
        let mut intent_owners = HashMap::new();
        assert_eq!(
            reconcile_intent_event(
                Ok(added(&host, 101, &first)),
                &host,
                &mut intents,
                &mut intent_owners,
            )
            .unwrap(),
            Some(first.cache_owner_id)
        );
        assert_eq!(
            reconcile_intent_event(
                Ok(added(&host, 202, &second)),
                &host,
                &mut intents,
                &mut intent_owners,
            )
            .unwrap(),
            Some(second.cache_owner_id)
        );
        assert_eq!(intents.len(), 2);

        let removed = DiscoveryEvent::Removed(DiscoveryInstanceId::EventSource(
            dynamo_runtime::discovery::EventSourceInstanceId {
                scope: EventScope::Component {
                    namespace: host.namespace.clone(),
                    component: host.component.clone(),
                },
                topic: KV_STATE_ATTACHMENT_INTENT_TOPIC_V2.to_string(),
                publisher_id: 101,
            },
        ));
        assert_eq!(
            reconcile_intent_event(Ok(removed), &host, &mut intents, &mut intent_owners,).unwrap(),
            Some(first.cache_owner_id)
        );
        assert!(!intents.contains_key(&first.cache_owner_id));
        assert_eq!(
            intents[&second.cache_owner_id][&202].worker,
            WorkerWithDpRank::new(leader_worker_id, 7)
        );
    }

    #[test]
    fn changed_intent_incarnation_does_not_replace_the_accepted_descriptor() {
        let host = instance("kv_state_agent", 1);
        let accepted = intent(
            &host,
            instance("vllm", 11),
            owner(4),
            WorkerWithDpRank::new(17, 4),
            101,
        );
        let mut changed = accepted.clone();
        changed.raw_topic = "changed-topic".to_string();
        let mut intents = HashMap::new();
        let mut intent_owners = HashMap::new();

        reconcile_intent_event(
            Ok(added(&host, 101, &accepted)),
            &host,
            &mut intents,
            &mut intent_owners,
        )
        .unwrap();
        assert!(
            reconcile_intent_event(
                Ok(added(&host, 101, &changed)),
                &host,
                &mut intents,
                &mut intent_owners,
            )
            .is_err()
        );
        assert_eq!(intents[&accepted.cache_owner_id][&101], accepted);
        assert_eq!(intent_owners[&101], accepted.cache_owner_id);

        let moved = intent(
            &host,
            instance("vllm", 11),
            owner(5),
            WorkerWithDpRank::new(17, 4),
            101,
        );
        assert!(
            reconcile_intent_event(
                Ok(added(&host, 101, &moved)),
                &host,
                &mut intents,
                &mut intent_owners,
            )
            .is_err()
        );
        assert!(!intents.contains_key(&moved.cache_owner_id));
        assert_eq!(intent_owners[&101], accepted.cache_owner_id);
    }

    #[test]
    fn intent_rejects_non_tcp_raw_endpoint() {
        let host = instance("kv_state_agent", 1);
        let mut invalid = intent(
            &host,
            instance("vllm", 11),
            owner(4),
            WorkerWithDpRank::new(17, 4),
            101,
        );
        invalid.raw_zmq_endpoint = "ipc:///tmp/kv-events".to_string();

        let error = validate_intent(&invalid, &host, 101).unwrap_err();
        assert!(error.to_string().contains("tcp://"));
    }

    #[test]
    fn slot_endpoint_name_includes_pool_identity() {
        let first = owner(4);
        let second = CacheOwnerId::new(
            PoolId::new(first.pool().indexer_domain(), ClusterId::new(4)),
            first.slot(),
        );

        assert_ne!(slot_endpoint_name(first), slot_endpoint_name(second));
    }
}
