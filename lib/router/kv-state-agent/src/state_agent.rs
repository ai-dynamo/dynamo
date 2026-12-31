// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Externalizable vLLM KV state agent.
//!
//! One instance owns exactly one stable DP slot, one local recovery index, one
//! semantic event publisher, and one outbound cursor. A standalone host may
//! multiplex these per-slot agents on one DRT without coupling their durable
//! identity to its connection ID.
//!
//! Cross-incarnation KVCR continuity is not implemented by this foundation.
//! CacheOwner routing is advisory: live sequence gaps are reported but do not
//! claim that every committed KVCR residency transition reached this agent.
//!
//! CacheOwner events bypass Worker refcount bookkeeping because KVCR guarantees
//! at most one logical residency per (CacheOwner, tier, block hash). This avoids
//! amplifying replayed Stores, but does not make arbitrary duplicate Removes or
//! out-of-order delivery replay-convergent. Missing a committed transition is
//! not recoverable from the live stream alone.
//!
//! TODO(#13044): require replacement KVCR/vLLM ingress to provide at-least-once
//! delivery across the incarnation boundary using an overlapping journal suffix
//! followed atomically by live events. The later authoritative mode must keep
//! CacheOwner unready after a detected gap or replay-window miss until a fuller
//! resynchronization completes.

use std::time::Duration;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex as StdMutex},
};

use anyhow::{Context, Result};
use dynamo_kv_events::event::{KvCacheEvent, KvCacheEventData};
use dynamo_kv_events::placement::PlacementEvent;
use dynamo_kv_events::residency::{ResidencyDomain, ResidencyOwner, StorageTier};
use dynamo_kv_events::zmq_wire::{
    EventDedupFilter, EventDedupPolicy, KvEventOwnership, ZmqEventFilterReason, ZmqEventNormalizer,
};
use dynamo_kv_indexer::host::{
    CanonicalIdentityMaterial, ExplicitIdentityMap, KvIndexerMetrics, KvStateAgentIdentity,
    KvStateAgentStatus, KvStateAttachmentStatus, KvStateProtocolVersion, LocalKvIndexer,
};
use dynamo_router_protocol::identity::{CacheOwnerId, StableDpSlotId};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::{
    component::{Component, Endpoint, StartedEndpoint},
    discovery::{Discovery, DiscoveryInstance, DiscoverySpec, EventScope},
    protocols::EndpointId,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{EventPublisher, SharedZmqPublisherSocket},
};
use futures::StreamExt;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use dynamo_backend_common::kv_publisher::{
    KvStateAgentStatusCell, WORKER_KV_INDEXER_BUFFER_SIZE, metrics::kv_publisher_metrics,
    start_worker_kv_query_endpoint_with_status,
};
use dynamo_runtime::transports::zmq::{
    MultipartMessage,
    sockets::{SubSocket, connect_sub_socket, multipart_message},
};
use dynamo_state_sync::{
    direct_zmq_sub_pool::{DirectZmqSubPool, DirectZmqSubRegistration, RawZmqFrames},
    membership::kv_state_agent::{
        KV_STATE_ATTACHMENT_TOPIC_V2, KV_STATE_EVENT_TOPIC_V2, KV_STATE_SOURCE_TOPIC_V2,
        KvStateAttachmentAdvertisement, KvStateIngressProtocol, KvStateSourceAdvertisement,
        RouterHintAdvertisement, attachment_record_id,
    },
};

use dynamo_backend_common::kv_publisher::{
    DEFAULT_MAX_BATCH_BLOCKS,
    batching::PlacementEventCoalescer,
    sinks::{EventPlanePublisher, RouterEventBatchSink, admit_local_event},
    zmq_listener::{DecodedZmqKvBatch, decode_zmq_kv_batch},
};

const CONTROL_QUEUE_CAPACITY: usize = 16;
const MAX_INGRESS_EVENTS: usize = 128;
const MAX_INGRESS_BLOCKS: usize = 8_192;
const MAX_ZMQ_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;

/// Resolve an operator-supplied durable slot name once on the control path.
pub fn resolve_stable_dp_slot_id(explicit_slot: &str) -> Result<StableDpSlotId> {
    let explicit = ExplicitIdentityMap::new(BTreeMap::from([(
        "slot".to_string(),
        explicit_slot.to_string(),
    )]))?;
    let material = CanonicalIdentityMaterial::stable_dp_slot(&explicit);
    let digest = blake3::hash(material.bytes()).as_bytes()[..16]
        .try_into()
        .expect("BLAKE3 output is 32 bytes");
    Ok(StableDpSlotId::new(digest, material.source()))
}

#[derive(Debug, Clone)]
pub struct KvStateAgentSlotConfig {
    pub cache_owner_id: CacheOwnerId,
    pub global_dp_rank: u32,
    pub router_hint_source: RouterHintAdvertisement,
}

#[derive(Debug, Clone)]
pub struct KvStateAgentVllmSource {
    pub endpoint: String,
    pub topic: String,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub engine_owned_mm_identity: bool,
    pub mm_request_cache_scope: bool,
    pub ingress_protocol: KvStateIngressProtocol,
}

impl KvStateAgentVllmSource {
    fn normalizer(&self, kv_block_size: u32) -> ZmqEventNormalizer {
        ZmqEventNormalizer::new(kv_block_size)
            .with_image_token_id(self.image_token_id)
            .with_video_token_id(self.video_token_id)
            .with_engine_owned_mm_identity(self.engine_owned_mm_identity)
            .with_mm_request_cache_scope(self.mm_request_cache_scope)
    }
}

#[derive(Debug, Clone)]
pub struct KvStateAgentAttachmentConfig {
    pub producer_instance: dynamo_runtime::component::Instance,
    pub intent_incarnation: u64,
    pub worker: WorkerWithDpRank,
    pub vllm_source: KvStateAgentVllmSource,
}

#[derive(Clone)]
pub struct KvStateAgentConfig {
    pub endpoint: Endpoint,
    pub kv_state_endpoint: EndpointId,
    pub slot: KvStateAgentSlotConfig,
    pub kv_block_size: u32,
    pub ingress_protocol: KvStateIngressProtocol,
    /// The cache owner's inventory dies with the attached engine.
    pub process_local_inventory: bool,
    /// Sockets shared with sibling slots; `Default::default()` binds dedicated ones.
    pub sockets: KvStateAgentSockets,
}

/// Host-wide sockets a slot can share with its siblings.
#[derive(Clone, Default)]
pub struct KvStateAgentSockets {
    /// Output PUB shared with other slots; `None` binds one for this slot.
    pub(crate) event_socket: Option<SharedZmqPublisherSocket>,
    /// Pooled raw-input SUBs; `None`, or a source without a topic, connects a
    /// dedicated SUB.
    pub(crate) raw_pool: Option<DirectZmqSubPool>,
}

#[derive(Debug, Clone)]
struct Attachment {
    generation: u64,
    producer_instance: dynamo_runtime::component::Instance,
    intent_incarnation: u64,
    worker: WorkerWithDpRank,
    vllm_zmq_endpoint: String,
    raw_topic: String,
    ingress_protocol: KvStateIngressProtocol,
    ready: bool,
    ready_at_outbound_cursor: u64,
}

impl Attachment {
    fn status(&self) -> KvStateAttachmentStatus {
        KvStateAttachmentStatus {
            generation: self.generation,
            worker: self.worker,
            ready: self.ready,
            ready_at_outbound_cursor: self.ready_at_outbound_cursor,
        }
    }
}

#[derive(Debug)]
struct IngressBatch {
    generation: u64,
    source_cursor: u64,
    chunk_index: u32,
    final_chunk: bool,
    events: Vec<PlacementEvent>,
    source_fault: Option<&'static str>,
    cache_owner_fault: Option<&'static str>,
}

#[derive(Default)]
struct SourceCursorState {
    completed: Option<u64>,
    active: Option<(u64, u32)>,
}

impl SourceCursorState {
    fn observe(&mut self, batch: &IngressBatch) -> bool {
        if batch.chunk_index == 0 {
            if self.active.is_some()
                || self
                    .completed
                    .is_some_and(|previous| previous.checked_add(1) != Some(batch.source_cursor))
            {
                return false;
            }
        } else if self.active != Some((batch.source_cursor, batch.chunk_index - 1)) {
            return false;
        }

        if batch.final_chunk {
            self.completed = Some(batch.source_cursor);
            self.active = None;
        } else {
            self.active = Some((batch.source_cursor, batch.chunk_index));
        }
        true
    }

    fn accept_after_loss(&mut self, batch: &IngressBatch) {
        if batch.final_chunk {
            self.completed = Some(batch.source_cursor);
            self.active = None;
        } else {
            self.active = Some((batch.source_cursor, batch.chunk_index));
        }
    }
}

enum ControlCommand {
    Attach {
        attachment: Attachment,
        response: oneshot::Sender<Result<Attachment>>,
    },
    BeginDetach {
        generation: u64,
        response: oneshot::Sender<Result<()>>,
    },
    CompleteDetach {
        generation: u64,
        response: oneshot::Sender<Result<u64>>,
    },
    Quarantine {
        generation: u64,
        reason: &'static str,
        response: oneshot::Sender<()>,
    },
    AbortAttach {
        generation: u64,
        response: oneshot::Sender<()>,
    },
    Shutdown {
        response: oneshot::Sender<()>,
    },
}

struct Coordinator<P> {
    publisher: P,
    local_indexer: Arc<LocalKvIndexer>,
    identity: KvStateAgentIdentity,
    slot_dp_rank: u32,
    /// The cache owner's inventory dies with the attached engine.
    process_local_inventory: bool,
    status: Arc<KvStateAgentStatusCell>,
    withdrawal_tx: mpsc::UnboundedSender<u64>,
    control_rx: mpsc::Receiver<ControlCommand>,
    ingress_rx: mpsc::UnboundedReceiver<IngressBatch>,
    attachment: Option<Attachment>,
    ingress_generation: Option<u64>,
    next_outbound_id: u64,
    next_attachment_generation: u64,
    source_cursor: SourceCursorState,
    dedup: EventDedupFilter,
    worker_domain_failed: bool,
    cache_owner_domain_failed: bool,
    source_failed: bool,
}

impl<P: RouterEventBatchSink + 'static> Coordinator<P> {
    async fn run(mut self, cancel: CancellationToken) {
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                command = self.control_rx.recv() => {
                    let Some(command) = command else { break };
                    if self.handle_control(command).await {
                        break;
                    }
                }
                batch = self.ingress_rx.recv() => {
                    let Some(batch) = batch else { continue };
                    if let Err(error) = self.handle_ingress(batch).await {
                        tracing::error!(%error, "KV state-agent ingress failed");
                    }
                }
            }
        }
    }

    async fn handle_control(&mut self, command: ControlCommand) -> bool {
        match command {
            ControlCommand::Attach {
                mut attachment,
                response,
            } => {
                let result = self.attach(&mut attachment).await.map(|()| attachment);
                let _ = response.send(result);
                false
            }
            ControlCommand::BeginDetach {
                generation,
                response,
            } => {
                let result = self.begin_detach(generation);
                let _ = response.send(result);
                false
            }
            ControlCommand::CompleteDetach {
                generation,
                response,
            } => {
                let result = self.complete_detach(generation).await;
                let _ = response.send(result);
                false
            }
            ControlCommand::Quarantine {
                generation,
                reason,
                response,
            } => {
                let current = self
                    .attachment
                    .as_ref()
                    .is_some_and(|attachment| attachment.generation == generation);
                self.quarantine(generation, reason);
                if current {
                    self.request_attachment_withdrawal(generation);
                }
                let _ = response.send(());
                false
            }
            ControlCommand::AbortAttach {
                generation,
                response,
            } => {
                if self
                    .attachment
                    .as_ref()
                    .is_some_and(|attachment| attachment.generation == generation)
                {
                    self.attachment = None;
                    self.ingress_generation = None;
                    self.source_cursor = SourceCursorState::default();
                    self.publish_status();
                }
                let _ = response.send(());
                false
            }
            ControlCommand::Shutdown { response } => {
                let _ = response.send(());
                true
            }
        }
    }

    async fn attach(&mut self, attachment: &mut Attachment) -> Result<()> {
        if self.worker_domain_failed {
            anyhow::bail!("Worker domain is retired after a local/publish failure");
        }
        if self.attachment.is_some() {
            anyhow::bail!("KV state agent already has an attachment");
        }

        attachment.generation = self.next_attachment_generation;
        self.next_attachment_generation = self
            .next_attachment_generation
            .checked_add(1)
            .context("attachment generation exhausted")?;

        attachment.ready = false;
        self.attachment = Some(attachment.clone());
        self.publish_status();

        let mut barrier_cursor = match self
            .apply_and_publish_reset(attachment.worker, ResidencyDomain::Worker)
            .await
        {
            Ok(cursor) => cursor,
            Err(error) => {
                self.worker_domain_failed = true;
                self.quarantine(attachment.generation, "attach reset transaction failed");
                return Err(error)
                    .context("failed to establish Worker reset barrier before attach");
            }
        };
        if self.process_local_inventory {
            barrier_cursor = match self
                .apply_and_publish_reset(attachment.worker, ResidencyDomain::CacheOwner)
                .await
            {
                Ok(cursor) => cursor,
                Err(error) => {
                    self.fail_cache_owner(attachment.generation, "KVCR attach reset failed");
                    return Err(error).context("failed to reset process-local KVCR inventory");
                }
            };
            self.cache_owner_domain_failed = false;
        }
        attachment.ready_at_outbound_cursor = barrier_cursor;
        self.ingress_generation = Some(attachment.generation);
        attachment.ready = true;
        // Resetting this per-attachment cursor does not prove KVCR continuity.
        // CacheOwner remains advisory; authoritative cross-incarnation replay is
        // separate from attachment readiness.
        self.source_cursor = SourceCursorState::default();
        self.attachment = Some(attachment.clone());
        self.publish_status();
        Ok(())
    }

    fn begin_detach(&mut self, generation: u64) -> Result<()> {
        let attachment = self
            .attachment
            .as_mut()
            .context("KV state agent is not attached")?;
        if attachment.generation != generation {
            anyhow::bail!("stale attachment generation {generation}");
        }
        attachment.ready = false;
        if self.process_local_inventory {
            self.cache_owner_domain_failed = true;
        }
        self.publish_status();
        Ok(())
    }

    async fn complete_detach(&mut self, generation: u64) -> Result<u64> {
        let attachment = self
            .attachment
            .as_ref()
            .context("KV state agent is not attached")?
            .clone();
        if attachment.generation != generation || attachment.ready {
            anyhow::bail!("attachment must be unready before detach cleanup");
        }
        self.ingress_generation = None;

        // Worker mutations queued for this attachment may be discarded because the
        // ordered Worker reset supersedes them. CacheOwner mutations are post-commit
        // residency truth and must be drained or fail CacheOwner closed.
        self.drain_detaching_cache_owner(generation).await;

        let mut cursor = match self
            .apply_and_publish_reset(attachment.worker, ResidencyDomain::Worker)
            .await
        {
            Ok(cursor) => cursor,
            Err(error) => {
                self.worker_domain_failed = true;
                self.publish_status();
                return Err(error).context("failed to publish final Worker detach barrier");
            }
        };
        if self.process_local_inventory {
            cursor = self
                .apply_and_publish_reset(attachment.worker, ResidencyDomain::CacheOwner)
                .await
                .context("failed to clear process-local KVCR inventory on detach")?;
        }
        self.attachment = None;
        self.source_cursor = SourceCursorState::default();
        self.publish_status();
        Ok(cursor)
    }

    fn quarantine(&mut self, generation: u64, reason: &'static str) {
        let Some(attachment) = self.attachment.as_mut() else {
            return;
        };
        if attachment.generation != generation {
            return;
        }
        attachment.ready = false;
        self.ingress_generation = None;
        tracing::warn!(generation, reason, "Quarantining KV ingress");
        self.publish_status();
    }

    async fn handle_ingress(&mut self, batch: IngressBatch) -> Result<()> {
        let valid_generation = self.ingress_generation == Some(batch.generation)
            && !self.worker_domain_failed
            && !self.source_failed;
        if !valid_generation {
            anyhow::bail!(
                "ingress is closed for attachment generation {}",
                batch.generation
            );
        }

        if batch.events.len() > MAX_INGRESS_EVENTS
            || (batch.events.len() > 1 && event_block_count(&batch.events) > MAX_INGRESS_BLOCKS)
        {
            self.fail_source(batch.generation, "oversized ingress envelope");
            anyhow::bail!("oversized ingress envelope");
        }

        if !self.observe_source_cursor(&batch, "live ingress") {
            anyhow::bail!("raw KV source retired after a sequence gap");
        }

        if let Some(reason) = batch.source_fault {
            self.fail_source(batch.generation, reason);
            anyhow::bail!("incompatible raw source: {reason}");
        }
        if let Some(reason) = batch.cache_owner_fault {
            self.fail_cache_owner(batch.generation, reason);
        }

        let events = batch
            .events
            .into_iter()
            .filter(|event| {
                event.placement.residency_domain != ResidencyDomain::CacheOwner
                    || !self.cache_owner_domain_failed
            })
            .collect();
        self.apply_and_publish_chunk(events).await
    }

    async fn drain_detaching_cache_owner(&mut self, generation: u64) {
        while let Ok(batch) = self.ingress_rx.try_recv() {
            if batch.generation != generation {
                tracing::warn!(
                    queued_generation = batch.generation,
                    generation,
                    "Discarding ingress from a non-current attachment generation"
                );
                continue;
            }

            if !self.observe_source_cursor(&batch, "detach drain") {
                continue;
            }
            if let Some(reason) = batch.source_fault {
                self.fail_source(generation, reason);
                continue;
            }
            if let Some(reason) = batch.cache_owner_fault {
                self.fail_cache_owner(generation, reason);
            }

            let cache_owner_events = batch
                .events
                .into_iter()
                .filter(|event| {
                    event.placement.residency_domain == ResidencyDomain::CacheOwner
                        && !self.cache_owner_domain_failed
                })
                .collect();
            if let Err(error) = self.apply_and_publish_chunk(cache_owner_events).await {
                tracing::error!(%error, "Failed to drain CacheOwner residency during detach");
            }
        }
        if self.source_cursor.active.is_some() {
            tracing::warn!(generation, "Detaching after an incomplete raw source batch");
            if let Some(metrics) = kv_publisher_metrics() {
                metrics.increment_engines_dropped_events(1);
            }
            self.source_cursor = SourceCursorState::default();
        }
    }

    fn observe_source_cursor(&mut self, batch: &IngressBatch, phase: &'static str) -> bool {
        if self.source_cursor.observe(batch) {
            return true;
        }
        let previous_cursor = self.source_cursor.completed;
        let missing = previous_cursor
            .and_then(|previous| batch.source_cursor.checked_sub(previous.checked_add(1)?))
            .filter(|missing| *missing > 0)
            .unwrap_or(1);
        if let Some(metrics) = kv_publisher_metrics() {
            metrics.increment_engines_dropped_events(missing);
        }
        if self
            .attachment
            .as_ref()
            .is_some_and(|attachment| attachment.ingress_protocol.retires_source_on_cursor_gap())
        {
            tracing::error!(
                generation = batch.generation,
                source_cursor = batch.source_cursor,
                ?previous_cursor,
                chunk_index = batch.chunk_index,
                phase,
                "Raw KV source cursor gap; process-local inventory retired until engine restart"
            );
            self.fail_source(batch.generation, "process-local inventory cursor gap");
            return false;
        }
        tracing::warn!(
            generation = batch.generation,
            source_cursor = batch.source_cursor,
            ?previous_cursor,
            chunk_index = batch.chunk_index,
            phase,
            "Raw KV source cursor gap or regression; continuing with advisory residency"
        );
        self.source_cursor.accept_after_loss(batch);
        true
    }

    fn fail_source(&mut self, generation: u64, reason: &'static str) {
        self.source_failed = true;
        self.worker_domain_failed = true;
        self.cache_owner_domain_failed = true;
        self.quarantine(generation, reason);
        self.request_attachment_withdrawal(generation);
    }

    fn fail_cache_owner(&mut self, generation: u64, reason: &'static str) {
        self.cache_owner_domain_failed = true;
        self.ingress_generation = None;
        self.quarantine(generation, reason);
        self.request_attachment_withdrawal(generation);
        tracing::error!(generation, reason, "CacheOwner residency failed closed");
    }

    async fn apply_and_publish_chunk(
        &mut self,
        placement_events: Vec<PlacementEvent>,
    ) -> Result<()> {
        let attachment = self
            .attachment
            .as_ref()
            .context("KV state agent has no framework attachment")?;
        let attachment_worker = attachment.worker;
        let worker_dedup_policy = if attachment.ingress_protocol.has_idempotent_stores() {
            EventDedupPolicy::SetLike
        } else {
            EventDedupPolicy::RefCounted
        };
        let mut coalescer = PlacementEventCoalescer::new(DEFAULT_MAX_BATCH_BLOCKS);
        let mut coalesced = Vec::with_capacity(placement_events.len());
        for placement_event in placement_events {
            if matches!(placement_event.event.data, KvCacheEventData::Cleared) {
                coalesced.extend(coalescer.clear(placement_event).into_iter().flatten());
                continue;
            }
            let exact_owner = match placement_event.placement.residency_domain {
                ResidencyDomain::Worker => ResidencyOwner::Worker(attachment_worker),
                ResidencyDomain::CacheOwner => {
                    ResidencyOwner::CacheOwner(self.identity.cache_owner_id)
                }
            };
            let key = (
                exact_owner,
                self.identity.cache_owner_id,
                placement_event.placement.tier,
                placement_event.placement.kv_cache_group,
            );
            coalesced.extend(coalescer.push(key, placement_event).into_iter().flatten());
        }
        while let Some(event) = coalescer.flush() {
            coalesced.push(event);
        }
        let event_worker_id = attachment_worker.worker_id;
        let mut output = Vec::with_capacity(coalesced.len());
        let mut cleared_domains = Vec::new();
        let mut failed_barrier = None;

        for placement_event in coalesced {
            if placement_event.event.dp_rank != self.slot_dp_rank {
                self.fail_source(
                    self.attachment
                        .as_ref()
                        .expect("attachment was checked above")
                        .generation,
                    "ingress rank does not match stable slot",
                );
                anyhow::bail!(
                    "ingress rank {} does not match stable slot rank {}",
                    placement_event.event.dp_rank,
                    self.slot_dp_rank
                );
            }
            let dedup_policy = match placement_event.placement.residency_domain {
                ResidencyDomain::Worker => worker_dedup_policy,
                // This state agent creates CacheOwner events only from KVCR ownership.
                ResidencyDomain::CacheOwner => EventDedupPolicy::SetLike,
            };
            let Some(placement_event) = self.dedup.admit(dedup_policy, placement_event) else {
                continue;
            };
            let domain = placement_event.placement.residency_domain;
            let mut router_event = placement_event
                .into_router_event_for_worker(event_worker_id)
                .with_state_source(self.identity.cache_owner_id);
            let mut event = router_event.event;
            event.event_id = self.next_outbound_id;
            let Some(next_outbound_id) = self.next_outbound_id.checked_add(1) else {
                self.fail_source(
                    self.attachment
                        .as_ref()
                        .expect("attachment was checked above")
                        .generation,
                    "state-agent outbound cursor exhausted",
                );
                anyhow::bail!("state-agent outbound cursor exhausted");
            };
            self.next_outbound_id = next_outbound_id;

            router_event.event = event;
            // NOTE: Stored/Removed intentionally use the legacy lossy contract: queue
            // admission and one best-effort publish, with no completion acknowledgement.
            // Cleared is stronger and completes every affected tier before publication.
            // Do not add per-event completion or listener stop-and-wait without changing
            // this invariant and revalidating ingestion throughput.
            if let Err(error) = admit_local_event(Some(&self.local_indexer), &router_event).await {
                if matches!(router_event.event.data, KvCacheEventData::Cleared) {
                    self.fail_domain(
                        self.attachment
                            .as_ref()
                            .expect("attachment was checked above")
                            .generation,
                        domain,
                        "local reset barrier failed",
                    );
                    failed_barrier =
                        Some(anyhow::Error::new(error).context("local reset barrier failed"));
                    break;
                }
                tracing::warn!(
                    worker_id = event_worker_id,
                    dp_rank = router_event.event.dp_rank,
                    ?domain,
                    %error,
                    "Failed to admit ordinary residency event locally; continuing lossy stream"
                );
            }
            if matches!(router_event.event.data, KvCacheEventData::Cleared) {
                cleared_domains.push(domain);
            }
            output.push(router_event);
        }

        if !output.is_empty()
            && let Err(error) = self.publisher.publish_events(&output).await
        {
            if cleared_domains.is_empty() {
                tracing::warn!(
                    attempted_event_count = output.len(),
                    %error,
                    "Failed to publish ordinary state-agent events; continuing lossy stream"
                );
            } else {
                let generation = self
                    .attachment
                    .as_ref()
                    .expect("attachment was checked above")
                    .generation;
                for domain in cleared_domains {
                    self.fail_domain(generation, domain, "reset barrier publication failed");
                }
                self.publish_status();
                return Err(error).context("failed to publish reset barrier");
            }
        }
        // Lifecycle changes publish the full snapshot; a chunk only advances
        // the cursor, still after publish_events.
        self.status.store_outbound_cursor(self.outbound_cursor());
        if let Some(error) = failed_barrier {
            return Err(error);
        }
        Ok(())
    }

    async fn apply_and_publish_reset(
        &mut self,
        worker: WorkerWithDpRank,
        domain: ResidencyDomain,
    ) -> Result<u64> {
        let placement = dynamo_kv_events::placement::Placement {
            owner: dynamo_kv_events::placement::PlacementOwner::LocalWorker(worker),
            tier: StorageTier::Device,
            residency_domain: domain,
            kv_cache_group: None,
        };
        self.apply_and_publish_chunk(vec![PlacementEvent::new(
            placement,
            KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Cleared,
                dp_rank: worker.dp_rank,
            },
        )])
        .await?;
        Ok(self.outbound_cursor())
    }

    fn fail_domain(&mut self, generation: u64, domain: ResidencyDomain, reason: &'static str) {
        match domain {
            ResidencyDomain::Worker => {
                self.worker_domain_failed = true;
                self.ingress_generation = None;
                self.quarantine(generation, reason);
                self.request_attachment_withdrawal(generation);
            }
            ResidencyDomain::CacheOwner => self.fail_cache_owner(generation, reason),
        }
    }

    fn request_attachment_withdrawal(&self, generation: u64) {
        if self.withdrawal_tx.send(generation).is_err() {
            tracing::warn!(
                generation,
                "KV state-agent attachment withdrawal supervisor is closed"
            );
        }
    }

    fn publish_status(&self) {
        self.status.store(KvStateAgentStatus {
            identity: self.identity.clone(),
            attachment: self.attachment.as_ref().map(Attachment::status),
            // Process-local inventory exists only while its engine is attached.
            cache_owner_ready: !self.cache_owner_domain_failed
                && (!self.process_local_inventory
                    || self
                        .attachment
                        .as_ref()
                        .is_some_and(|attachment| attachment.ready)),
            outbound_cursor: self.outbound_cursor(),
        });
    }

    fn outbound_cursor(&self) -> u64 {
        self.next_outbound_id
            .checked_sub(1)
            .expect("next outbound ID is initialized to one")
    }
}

/// Handle for one per-slot state agent.
pub struct KvStateAgent {
    component: Component,
    kv_state_endpoint: EndpointId,
    kv_block_size: u32,
    slot_dp_rank: u32,
    ingress_protocol: KvStateIngressProtocol,
    recovery_target: dynamo_runtime::component::Instance,
    identity: KvStateAgentIdentity,
    control_tx: mpsc::Sender<ControlCommand>,
    ingress_tx: mpsc::UnboundedSender<IngressBatch>,
    raw_pool: Option<DirectZmqSubPool>,
    status: Arc<KvStateAgentStatusCell>,
    cancel: CancellationToken,
    coordinator: StdMutex<Option<tokio::task::JoinHandle<()>>>,
    withdrawal_supervisor: StdMutex<Option<tokio::task::JoinHandle<()>>>,
    vllm_listener: Mutex<Option<VllmListener>>,
    recovery_endpoint: Mutex<Option<StartedEndpoint>>,
    lifecycle: Mutex<()>,
    persistent_source: Arc<Mutex<Option<DiscoveryInstance>>>,
    attachment_source: Arc<Mutex<Option<DiscoveryInstance>>>,
    attachment: Mutex<Option<Attachment>>,
}

impl KvStateAgent {
    pub async fn start(config: KvStateAgentConfig) -> Result<Self> {
        if config.kv_block_size == 0 {
            anyhow::bail!("kv_block_size cannot be zero");
        }
        let component = config.endpoint.component().clone();
        let cancel = component.drt().primary_token().child_token();
        let local_indexer = Arc::new(LocalKvIndexer::new(
            cancel.child_token(),
            config.kv_block_size,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            WORKER_KV_INDEXER_BUFFER_SIZE,
        ));

        if !config.ingress_protocol.supports_owned_residency() {
            anyhow::bail!("external state-agent slots require an owned-residency ingress");
        }
        let event_publisher = match &config.sockets.event_socket {
            Some(socket) => {
                EventPublisher::for_endpoint_id_on_shared_socket(
                    config.endpoint.drt(),
                    &config.kv_state_endpoint,
                    socket,
                )
                .await
            }
            None => {
                EventPublisher::for_endpoint_id(
                    config.endpoint.drt(),
                    &config.kv_state_endpoint,
                    KV_STATE_EVENT_TOPIC_V2,
                )
                .await
            }
        }
        .context("failed to create state-agent event publisher")?;
        let publisher_id = event_publisher.publisher_id();
        let identity = KvStateAgentIdentity {
            cache_owner_id: config.slot.cache_owner_id,
            publisher_id,
            protocol_version: KvStateProtocolVersion::V2,
        };
        let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
            identity: identity.clone(),
            attachment: None,
            cache_owner_ready: !config.process_local_inventory,
            outbound_cursor: 0,
        }));

        let recovery_endpoint = start_worker_kv_query_endpoint_with_status(
            component.clone(),
            publisher_id,
            0,
            config.slot.global_dp_rank,
            local_indexer.clone(),
            Some(status.clone()),
        )
        .await
        .context("failed to start state-agent recovery/control endpoint")?;

        let recovery_target = recovery_endpoint.instance().clone();
        let persistent_ad = KvStateSourceAdvertisement {
            cache_owner_id: identity.cache_owner_id,
            global_dp_rank: config.slot.global_dp_rank,
            kv_state_endpoint: config.kv_state_endpoint.clone(),
            indexer_domain_id: identity.cache_owner_id.pool().indexer_domain(),
            kv_block_size: config.kv_block_size,
            ingress_protocol: config.ingress_protocol,
            publisher_id,
            protocol_version: identity.protocol_version,
            event_topic: KV_STATE_EVENT_TOPIC_V2.to_string(),
            recovery_control_target: recovery_target.clone(),
            router_hint_source: config.slot.router_hint_source.clone(),
        };
        let persistent_source = match register_advertisement(
            &component,
            EventScope::Endpoint {
                endpoint: config.kv_state_endpoint.clone(),
            },
            KV_STATE_SOURCE_TOPIC_V2,
            publisher_id,
            &persistent_ad,
        )
        .await
        {
            Ok(instance) => instance,
            Err(error) => {
                let _ = recovery_endpoint.shutdown().await;
                return Err(error).context("failed to advertise persistent state source");
            }
        };

        let persistent_source = Arc::new(Mutex::new(Some(persistent_source)));
        let attachment_source = Arc::new(Mutex::new(None));
        let (withdrawal_tx, withdrawal_rx) = mpsc::unbounded_channel();
        let withdrawal_supervisor =
            component
                .drt()
                .runtime()
                .secondary()
                .spawn(run_attachment_withdrawal_supervisor(
                    component.clone(),
                    publisher_id,
                    attachment_source.clone(),
                    withdrawal_rx,
                    cancel.child_token(),
                ));

        let (control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
        let (ingress_tx, ingress_rx) = mpsc::unbounded_channel();
        let coordinator_cancel = cancel.child_token();
        let coordinator = component.drt().runtime().secondary().spawn(
            Coordinator {
                publisher: EventPlanePublisher(event_publisher),
                local_indexer,
                identity: identity.clone(),
                slot_dp_rank: config.slot.global_dp_rank,
                process_local_inventory: config.process_local_inventory,
                status: status.clone(),
                withdrawal_tx,
                control_rx,
                ingress_rx,
                attachment: None,
                ingress_generation: None,
                next_outbound_id: 1,
                next_attachment_generation: 1,
                source_cursor: SourceCursorState::default(),
                dedup: EventDedupFilter::new(),
                worker_domain_failed: false,
                cache_owner_domain_failed: false,
                source_failed: false,
            }
            .run(coordinator_cancel),
        );

        let agent = Self {
            component,
            kv_state_endpoint: config.kv_state_endpoint,
            kv_block_size: config.kv_block_size,
            slot_dp_rank: config.slot.global_dp_rank,
            ingress_protocol: config.ingress_protocol,
            recovery_target,
            identity,
            control_tx,
            ingress_tx,
            raw_pool: config.sockets.raw_pool,
            status,
            cancel,
            coordinator: StdMutex::new(Some(coordinator)),
            withdrawal_supervisor: StdMutex::new(Some(withdrawal_supervisor)),
            vllm_listener: Mutex::new(None),
            recovery_endpoint: Mutex::new(Some(recovery_endpoint)),
            lifecycle: Mutex::new(()),
            persistent_source,
            attachment_source,
            attachment: Mutex::new(None),
        };

        Ok(agent)
    }

    pub fn identity(&self) -> &KvStateAgentIdentity {
        &self.identity
    }

    pub fn status(&self) -> Arc<KvStateAgentStatus> {
        Arc::new(self.status.load())
    }

    pub async fn quarantine_vllm(&self, generation: u64, reason: &'static str) -> Result<()> {
        let _lifecycle = self.lifecycle.lock().await;
        let (response, received) = oneshot::channel();
        self.control_tx
            .send(ControlCommand::Quarantine {
                generation,
                reason,
                response,
            })
            .await
            .context("state-agent coordinator is closed")?;
        received
            .await
            .context("state-agent quarantine acknowledgement was dropped")?;
        unregister_required(
            &*self.component.drt().discovery(),
            &self.attachment_source,
            "attachment advertisement",
            &self.cancel,
        )
        .await?;
        if let Some(listener) = self.vllm_listener.lock().await.take() {
            listener.stop().await;
        }
        Ok(())
    }

    /// Attach a new engine incarnation after the prior attachment has fully detached.
    ///
    /// The API accepts a different WorkerId at the stable slot's global rank.
    /// Publishing the attachment advertisement commits listener readiness: it
    /// happens only after the raw event listener is established. Projection is
    /// separately recovery-gated; do not add another readability phase.
    pub async fn attach(
        &self,
        config: KvStateAgentAttachmentConfig,
    ) -> Result<KvStateAttachmentStatus> {
        let _lifecycle = self.lifecycle.lock().await;
        let KvStateAgentAttachmentConfig {
            producer_instance,
            intent_incarnation,
            worker,
            vllm_source,
        } = config;
        if worker.dp_rank != self.slot_dp_rank {
            anyhow::bail!("attachment DP rank does not match the stable state-agent slot");
        }
        if vllm_source.ingress_protocol != self.ingress_protocol {
            anyhow::bail!("raw KV protocol mode is immutable for one state-agent publisher");
        }
        if self.attachment.lock().await.is_some()
            || self.attachment_source.lock().await.is_some()
            || self.vllm_listener.lock().await.is_some()
        {
            anyhow::bail!("previous engine attachment has not fully detached");
        }

        let attachment = send_attach(
            &self.control_tx,
            Attachment {
                generation: 0,
                producer_instance,
                intent_incarnation,
                worker,
                vllm_zmq_endpoint: vllm_source.endpoint.clone(),
                raw_topic: vllm_source.topic.clone(),
                ingress_protocol: vllm_source.ingress_protocol,
                ready: false,
                ready_at_outbound_cursor: 0,
            },
        )
        .await?;

        let listener = match start_vllm_listener(
            self.component.clone(),
            vllm_source,
            worker,
            attachment.generation,
            self.kv_block_size,
            self.raw_pool.as_ref(),
            self.identity.publisher_id,
            self.ingress_tx.clone(),
            self.control_tx.clone(),
            self.status.clone(),
            self.cancel.child_token(),
        )
        .await
        {
            Ok(listener) => listener,
            Err(error) => {
                abort_attach(&self.control_tx, attachment.generation).await;
                return Err(error).context("failed to start the attached raw KV listener");
            }
        };

        let attachment_ad =
            attachment_advertisement(&self.identity, &self.recovery_target, &attachment);
        let attachment_source = match register_advertisement(
            &self.component,
            EventScope::Endpoint {
                endpoint: self.kv_state_endpoint.clone(),
            },
            KV_STATE_ATTACHMENT_TOPIC_V2,
            attachment_record_id(self.identity.publisher_id, attachment.generation),
            &attachment_ad,
        )
        .await
        {
            Ok(source) => source,
            Err(error) => {
                if let Err(rollback_error) =
                    rollback_started_attach(&self.control_tx, listener, attachment.generation).await
                {
                    tracing::error!(%rollback_error, "Failed to roll back active KV attachment");
                }
                return Err(error).context("failed to advertise reattached engine attachment");
            }
        };

        if !self
            .status()
            .attachment
            .as_ref()
            .is_some_and(|current| current.ready && current.generation == attachment.generation)
        {
            let _ = self
                .component
                .drt()
                .discovery()
                .unregister(attachment_source)
                .await;
            rollback_started_attach(&self.control_tx, listener, attachment.generation)
                .await
                .context("failed to roll back terminated KV attachment")?;
            anyhow::bail!("raw KV listener terminated before attachment advertisement completed");
        }

        *self.attachment_source.lock().await = Some(attachment_source);
        *self.attachment.lock().await = Some(attachment.clone());
        *self.vllm_listener.lock().await = Some(listener);
        Ok(attachment.status())
    }

    pub async fn detach(&self, generation: u64) -> Result<u64> {
        let _lifecycle = self.lifecycle.lock().await;
        let (response, received) = oneshot::channel();
        self.control_tx
            .send(ControlCommand::BeginDetach {
                generation,
                response,
            })
            .await
            .context("state-agent coordinator is closed")?;
        received
            .await
            .context("state-agent detach begin was dropped")??;

        unregister_required(
            &*self.component.drt().discovery(),
            &self.attachment_source,
            "attachment advertisement",
            &self.cancel,
        )
        .await?;

        if let Some(listener) = self.vllm_listener.lock().await.take() {
            listener.stop().await;
        }
        let (response, received) = oneshot::channel();
        self.control_tx
            .send(ControlCommand::CompleteDetach {
                generation,
                response,
            })
            .await
            .context("state-agent coordinator is closed")?;
        let cursor = received
            .await
            .context("state-agent detach completion was dropped")??;

        *self.attachment.lock().await = None;
        Ok(cursor)
    }

    pub async fn shutdown(&self) -> Result<()> {
        let _lifecycle = self.lifecycle.lock().await;

        if let Some(generation) = self
            .status()
            .attachment
            .as_ref()
            .map(|attachment| attachment.generation)
        {
            let (response, received) = oneshot::channel();
            if self
                .control_tx
                .send(ControlCommand::Quarantine {
                    generation,
                    reason: "state-agent shutdown",
                    response,
                })
                .await
                .is_ok()
            {
                let _ = received.await;
            }
        }
        // This agent's own token is cancelled below, so a withdrawal that has to
        // be retried runs on the runtime's.
        let discovery = self.component.drt().discovery();
        let runtime = self.component.drt().runtime().secondary();
        let runtime_cancel = self.component.drt().primary_token();
        // Withdraw readiness before stopping ingress or the coordinator. The
        // persistent source is removed later, after coordination is quiescent.
        withdraw_on_shutdown(
            discovery.clone(),
            &runtime,
            &self.attachment_source,
            "attachment advertisement",
            runtime_cancel.clone(),
        )
        .await;
        if let Some(listener) = self.vllm_listener.lock().await.take() {
            listener.stop().await;
        }

        let (response, received) = oneshot::channel();
        if self
            .control_tx
            .send(ControlCommand::Shutdown { response })
            .await
            .is_ok()
        {
            let _ = received.await;
        }
        self.cancel.cancel();
        let coordinator = self.coordinator.lock().unwrap().take();
        if let Some(coordinator) = coordinator {
            let _ = coordinator.await;
        }
        let withdrawal_supervisor = self.withdrawal_supervisor.lock().unwrap().take();
        if let Some(withdrawal_supervisor) = withdrawal_supervisor {
            let _ = withdrawal_supervisor.await;
        }

        *self.attachment.lock().await = None;
        withdraw_on_shutdown(
            discovery,
            &runtime,
            &self.persistent_source,
            "persistent source advertisement",
            runtime_cancel,
        )
        .await;
        if let Some(endpoint) = self.recovery_endpoint.lock().await.take() {
            endpoint.shutdown().await?;
        }
        Ok(())
    }
}

impl Drop for KvStateAgent {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Ok(mut coordinator) = self.coordinator.lock()
            && let Some(coordinator) = coordinator.take()
        {
            coordinator.abort();
        }
        if let Ok(mut supervisor) = self.withdrawal_supervisor.lock()
            && let Some(supervisor) = supervisor.take()
        {
            supervisor.abort();
        }
    }
}

async fn run_attachment_withdrawal_supervisor(
    component: Component,
    publisher_id: u64,
    attachment_source: Arc<Mutex<Option<DiscoveryInstance>>>,
    mut withdrawals: mpsc::UnboundedReceiver<u64>,
    cancel: CancellationToken,
) {
    loop {
        let generation = tokio::select! {
            biased;
            _ = cancel.cancelled() => break,
            generation = withdrawals.recv() => generation,
        };
        let Some(generation) = generation else {
            break;
        };
        let mut delay = Duration::from_millis(100);
        loop {
            match unregister_attachment_generation(
                &component,
                &attachment_source,
                publisher_id,
                generation,
            )
            .await
            {
                Ok(()) => break,
                Err(error) => {
                    tracing::warn!(generation, %error, ?delay, "Retrying failed KV state attachment withdrawal");
                }
            }
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(delay) => {}
            }
            delay = delay.saturating_mul(2).min(Duration::from_secs(5));
        }
    }
}

async fn send_attach(
    control_tx: &mpsc::Sender<ControlCommand>,
    attachment: Attachment,
) -> Result<Attachment> {
    let (response, received) = oneshot::channel();
    control_tx
        .send(ControlCommand::Attach {
            attachment,
            response,
        })
        .await
        .context("state-agent coordinator is closed")?;
    received.await.context("state-agent attach was dropped")?
}

async fn abort_attach(control_tx: &mpsc::Sender<ControlCommand>, generation: u64) {
    let (response, received) = oneshot::channel();
    if control_tx
        .send(ControlCommand::AbortAttach {
            generation,
            response,
        })
        .await
        .is_ok()
    {
        let _ = received.await;
    }
}

async fn rollback_started_attach(
    control_tx: &mpsc::Sender<ControlCommand>,
    listener: VllmListener,
    generation: u64,
) -> Result<()> {
    let (response, received) = oneshot::channel();
    let begin = async {
        control_tx
            .send(ControlCommand::BeginDetach {
                generation,
                response,
            })
            .await
            .context("state-agent coordinator is closed")?;
        received
            .await
            .context("state-agent detach begin was dropped")?
    }
    .await;
    listener.stop().await;
    begin?;

    let (response, received) = oneshot::channel();
    control_tx
        .send(ControlCommand::CompleteDetach {
            generation,
            response,
        })
        .await
        .context("state-agent coordinator is closed")?;
    received
        .await
        .context("state-agent detach completion was dropped")??;
    Ok(())
}

fn attachment_advertisement(
    identity: &KvStateAgentIdentity,
    recovery_target: &dynamo_runtime::component::Instance,
    attachment: &Attachment,
) -> KvStateAttachmentAdvertisement {
    KvStateAttachmentAdvertisement {
        cache_owner_id: identity.cache_owner_id,
        publisher_id: identity.publisher_id,
        protocol_version: identity.protocol_version,
        recovery_control_target: recovery_target.clone(),
        attachment_generation: attachment.generation,
        producer_instance: attachment.producer_instance.clone(),
        intent_incarnation: attachment.intent_incarnation,
        worker: attachment.worker,
        ingress_protocol: attachment.ingress_protocol,
        raw_zmq_endpoint: attachment.vllm_zmq_endpoint.clone(),
        raw_topic: attachment.raw_topic.clone(),
        ready_at_outbound_cursor: attachment.ready_at_outbound_cursor,
    }
}

async fn register_advertisement<T: serde::Serialize>(
    component: &Component,
    scope: EventScope,
    topic: &str,
    publisher_id: u64,
    advertisement: &T,
) -> Result<DiscoveryInstance> {
    let metadata = serde_json::to_value(advertisement)?;
    component
        .drt()
        .discovery()
        .register(DiscoverySpec::EventSource {
            scope,
            topic: topic.to_string(),
            publisher_id,
            metadata,
        })
        .await
}

/// Withdraws a record whose agent is stopping. A failed first attempt is retried
/// in the background until `cancel`: a record that outlives its agent stays
/// advertised beside a replacement slot's, and the router then accepts neither.
async fn withdraw_on_shutdown(
    discovery: Arc<dyn Discovery>,
    runtime: &tokio::runtime::Handle,
    instance: &Arc<Mutex<Option<DiscoveryInstance>>>,
    description: &'static str,
    cancel: CancellationToken,
) {
    let current = instance.lock().await.clone();
    let Some(current) = current else {
        return;
    };
    if let Err(error) = discovery.unregister(current.clone()).await {
        tracing::warn!(%error, description, "Failed to withdraw on KV state-agent shutdown; retrying in the background");
        let instance = instance.clone();
        runtime.spawn(async move {
            if let Err(error) =
                unregister_required(&*discovery, &instance, description, &cancel).await
            {
                tracing::warn!(%error, description, "Abandoned KV state-agent discovery withdrawal");
            }
        });
        return;
    }
    let mut instance = instance.lock().await;
    if instance.as_ref() == Some(&current) {
        *instance = None;
    }
}

async fn unregister_attachment_generation(
    component: &Component,
    instance: &Arc<Mutex<Option<DiscoveryInstance>>>,
    publisher_id: u64,
    generation: u64,
) -> Result<()> {
    let expected_id = attachment_record_id(publisher_id, generation);
    let current = instance.lock().await.clone();
    let Some(current) = current else {
        return Ok(());
    };
    let matches_generation = matches!(
        &current,
        DiscoveryInstance::EventSource {
            publisher_id: record_id,
            topic,
            ..
        } if *record_id == expected_id && topic == KV_STATE_ATTACHMENT_TOPIC_V2
    );
    if !matches_generation {
        return Ok(());
    }
    component
        .drt()
        .discovery()
        .unregister(current.clone())
        .await
        .context("failed to withdraw failed KV state attachment")?;
    let mut instance = instance.lock().await;
    if instance.as_ref() == Some(&current) {
        *instance = None;
    }
    Ok(())
}

async fn unregister_required(
    discovery: &dyn Discovery,
    instance: &Arc<Mutex<Option<DiscoveryInstance>>>,
    description: &str,
    cancel: &CancellationToken,
) -> Result<()> {
    let current = instance.lock().await.clone();
    let Some(current) = current else {
        return Ok(());
    };
    let mut delay = Duration::from_millis(100);
    loop {
        match discovery.unregister(current.clone()).await {
            Ok(()) => break,
            Err(error) => {
                tracing::warn!(%error, ?delay, description, "Retrying required discovery withdrawal");
            }
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                anyhow::bail!("state-agent lease ended before {description} was withdrawn");
            }
            _ = tokio::time::sleep(delay) => {}
        }
        delay = delay.saturating_mul(2).min(Duration::from_secs(5));
    }
    let mut instance = instance.lock().await;
    if instance.as_ref() == Some(&current) {
        *instance = None;
    }
    Ok(())
}

fn event_block_count(events: &[PlacementEvent]) -> usize {
    events.iter().map(PlacementEvent::block_count).sum()
}

struct VllmListener {
    cancel: CancellationToken,
    handle: tokio::task::JoinHandle<()>,
}

impl VllmListener {
    async fn stop(self) {
        self.cancel.cancel();
        let mut handle = self.handle;
        if tokio::time::timeout(Duration::from_secs(2), &mut handle)
            .await
            .is_err()
        {
            tracing::warn!("Timed out joining framework KV listener");
            handle.abort();
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn start_vllm_listener(
    component: Component,
    source: KvStateAgentVllmSource,
    worker: WorkerWithDpRank,
    generation: u64,
    kv_block_size: u32,
    raw_pool: Option<&DirectZmqSubPool>,
    route_id: u64,
    ingress_tx: mpsc::UnboundedSender<IngressBatch>,
    control_tx: mpsc::Sender<ControlCommand>,
    status: Arc<KvStateAgentStatusCell>,
    cancel: CancellationToken,
) -> Result<VllmListener> {
    let socket = match raw_pool.filter(|_| !source.topic.is_empty()) {
        Some(pool) => RawSubscription::Pooled(
            pool.register_raw(route_id, &source.endpoint, &source.topic, generation)
                .await?,
        ),
        // Without a pool, or for a source without a topic (vLLM workers that
        // predate per-worker topics), connect a dedicated SUB with its own context.
        None => RawSubscription::Dedicated(
            connect_sub_socket(&source.endpoint, Some(&source.topic)).await?,
        ),
    };
    let listener_cancel = cancel.child_token();
    let task_cancel = listener_cancel.clone();
    let handle = component.drt().runtime().secondary().spawn(async move {
        let result = run_vllm_listener(VllmListenerTask {
            source: &source,
            worker,
            generation,
            kv_block_size,
            ingress_tx,
            socket,
            status,
            cancel: task_cancel.clone(),
        })
        .await;
        if !task_cancel.is_cancelled() {
            if let Err(error) = result {
                tracing::error!(
                    endpoint = %source.endpoint,
                    generation,
                    %error,
                    "vLLM KV listener failed"
                );
            }
            let (response, received) = oneshot::channel();
            let command = ControlCommand::Quarantine {
                generation,
                reason: "framework listener terminated",
                response,
            };
            if control_tx.send(command).await.is_ok() {
                let _ = received.await;
            }
            // The acknowledged quarantine enqueues a generation-fenced
            // withdrawal retained by the agent supervisor until discovery
            // accepts it or this source lease ends.
        }
    });
    Ok(VllmListener {
        cancel: listener_cancel,
        handle,
    })
}

struct VllmListenerTask<'a> {
    source: &'a KvStateAgentVllmSource,
    worker: WorkerWithDpRank,
    generation: u64,
    kv_block_size: u32,
    ingress_tx: mpsc::UnboundedSender<IngressBatch>,
    socket: RawSubscription,
    status: Arc<KvStateAgentStatusCell>,
    cancel: CancellationToken,
}

/// One attachment's raw KV stream: its own SUB, or a route on the host's pooled
/// SUBs keyed by the source's topic.
enum RawSubscription {
    Dedicated(SubSocket),
    Pooled(DirectZmqSubRegistration<RawZmqFrames>),
}

impl RawSubscription {
    async fn next(&mut self) -> Option<Result<MultipartMessage>> {
        match self {
            Self::Dedicated(socket) => Some(
                socket
                    .next()
                    .await?
                    .map(multipart_message)
                    .map_err(Into::into),
            ),
            Self::Pooled(route) => tokio::select! {
                biased;
                frames = route.receiver.recv() => frames.map(Ok),
                _ = route.disconnected.cancelled() => None,
            },
        }
    }
}

async fn run_vllm_listener(task: VllmListenerTask<'_>) -> Result<()> {
    let VllmListenerTask {
        source,
        worker,
        generation,
        kv_block_size,
        ingress_tx,
        mut socket,
        status,
        cancel,
    } = task;
    let mut framework_normalizer = source.normalizer(kv_block_size);
    let mut cache_owner_normalizer = source.normalizer(kv_block_size);
    loop {
        if !status
            .load()
            .attachment
            .as_ref()
            .is_some_and(|attachment| attachment.generation == generation && attachment.ready)
        {
            return Ok(());
        }
        let frames = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(()),
            frames = socket.next() => frames,
        };
        let frames = match frames {
            Some(Ok(frames)) => frames,
            Some(Err(error)) => return Err(error).context("ZMQ receive failed"),
            None => anyhow::bail!("ZMQ stream ended"),
        };
        if frames
            .get(2)
            .is_some_and(|payload| payload.len() > MAX_ZMQ_PAYLOAD_BYTES)
        {
            anyhow::bail!("ZMQ payload exceeds {MAX_ZMQ_PAYLOAD_BYTES} bytes");
        }
        let DecodedZmqKvBatch {
            source_cursor,
            batch,
        } = decode_zmq_kv_batch(frames).context("failed to decode framework KV event batch")?;
        let dp_rank = batch.data_parallel_rank.unwrap_or(0).cast_unsigned();
        if dp_rank != worker.dp_rank {
            anyhow::bail!(
                "vLLM batch rank {dp_rank} does not match configured rank {}",
                worker.dp_rank
            );
        }

        let NormalizedRawBatch {
            events,
            source_fault,
            cache_owner_fault,
        } = normalize_raw_batch(
            batch.events,
            worker,
            kv_block_size,
            source.ingress_protocol,
            &mut framework_normalizer,
            &mut cache_owner_normalizer,
        );

        let chunks = bounded_ingress_chunks(events);
        let final_chunk_index = chunks.len().saturating_sub(1);
        for (chunk_index, events) in chunks.into_iter().enumerate() {
            let envelope = IngressBatch {
                generation,
                source_cursor,
                chunk_index: u32::try_from(chunk_index)
                    .context("vLLM batch has too many chunks")?,
                final_chunk: chunk_index == final_chunk_index,
                events,
                source_fault: (chunk_index == 0).then_some(source_fault).flatten(),
                cache_owner_fault: (chunk_index == 0).then_some(cache_owner_fault).flatten(),
            };
            if cancel.is_cancelled() {
                return Ok(());
            }
            admit_ingress(&ingress_tx, envelope)?;
        }
    }
}

fn admit_ingress(
    ingress_tx: &mpsc::UnboundedSender<IngressBatch>,
    envelope: IngressBatch,
) -> Result<()> {
    ingress_tx
        .send(envelope)
        .context("state-agent ingress coordinator is closed")
}

struct NormalizedRawBatch {
    events: Vec<PlacementEvent>,
    source_fault: Option<&'static str>,
    cache_owner_fault: Option<&'static str>,
}

fn normalize_raw_batch(
    raw_events: Vec<dynamo_kv_events::zmq_wire::RawKvEvent>,
    worker: WorkerWithDpRank,
    kv_block_size: u32,
    ingress_protocol: KvStateIngressProtocol,
    framework_normalizer: &mut ZmqEventNormalizer,
    cache_owner_normalizer: &mut ZmqEventNormalizer,
) -> NormalizedRawBatch {
    // Index main-attention prefixes; vLLM still verifies all groups before reuse.
    // Filter known non-main groups; unknown or incompatible owner events fault.
    let mut events = Vec::with_capacity(raw_events.len().min(MAX_INGRESS_EVENTS));
    let mut source_fault = None;
    let mut cache_owner_fault = None;
    for raw_event in raw_events {
        let ownership = match raw_event.ownership() {
            Ok(ownership) => ownership,
            Err(_) => {
                source_fault.get_or_insert("unknown raw event ownership");
                continue;
            }
        };
        if ownership == KvEventOwnership::Kvcr && !ingress_protocol.supports_owned_residency() {
            source_fault.get_or_insert("KVCR event on framework-only raw protocol");
            continue;
        }
        if ownership == KvEventOwnership::Kvcr
            && !matches!(
                raw_event.medium(),
                Some("CPU" | "CPU_PINNED" | "STORAGE" | "DISK")
            )
            && !matches!(
                raw_event,
                dynamo_kv_events::zmq_wire::RawKvEvent::AllBlocksCleared { .. }
            )
        {
            cache_owner_fault.get_or_insert("KVCR ownership has an unsupported storage medium");
            continue;
        }
        let normalizer = match ownership {
            KvEventOwnership::Framework => &mut *framework_normalizer,
            KvEventOwnership::Kvcr => &mut *cache_owner_normalizer,
        };
        let raw_event = match normalizer.preprocess_residency_with_reason(raw_event, worker) {
            Ok(raw_event) => raw_event,
            Err(
                ZmqEventFilterReason::NonMainAttentionKind
                | ZmqEventFilterReason::NonMainAttentionGroup
                | ZmqEventFilterReason::UnscopedMultimodalRequest
                | ZmqEventFilterReason::CheckpointUnchanged
                | ZmqEventFilterReason::RecurrentPlaceholder
                | ZmqEventFilterReason::RecurrentBlockSize
                | ZmqEventFilterReason::RecurrentDuplicateHash,
            ) => continue,
            Err(reason) if ownership == KvEventOwnership::Kvcr => {
                tracing::warn!(?reason, "KVCR event enrichment failed");
                cache_owner_fault.get_or_insert("KVCR event enrichment failed");
                continue;
            }
            Err(_) => continue,
        };
        if ownership == KvEventOwnership::Kvcr
            && let dynamo_kv_events::zmq_wire::RawKvEvent::BlockStored {
                block_size,
                group_idx,
                kv_cache_spec_kind,
                medium,
                ..
            } = &raw_event
            && *block_size != kv_block_size as usize
        {
            if cache_owner_fault.is_none() {
                tracing::warn!(
                    expected_block_size = kv_block_size,
                    actual_block_size = *block_size,
                    ?group_idx,
                    ?kv_cache_spec_kind,
                    ?medium,
                    "Incompatible KVCR block geometry; withdrawing cache owner"
                );
            }
            cache_owner_fault.get_or_insert("KVCR block size is incompatible");
            continue;
        }
        let Some(mut event) = normalizer.normalize_preprocessed(raw_event, 0, worker) else {
            if ownership == KvEventOwnership::Kvcr {
                cache_owner_fault.get_or_insert("KVCR event canonicalization failed");
            }
            continue;
        };
        match ownership {
            KvEventOwnership::Framework => {
                event.placement.residency_domain = ResidencyDomain::Worker;
            }
            KvEventOwnership::Kvcr => {
                if !matches!(
                    (&event.event.data, event.placement.tier),
                    (KvCacheEventData::Cleared, _)
                        | (_, StorageTier::HostPinned | StorageTier::Disk)
                ) {
                    cache_owner_fault.get_or_insert("unsupported KVCR storage medium");
                    continue;
                }
                event.placement.residency_domain = ResidencyDomain::CacheOwner;
            }
        }
        events.push(event);
    }
    NormalizedRawBatch {
        events,
        source_fault,
        cache_owner_fault,
    }
}

/// Split a raw batch into bounded ingress chunks. An event larger than the block bound is
/// still interpretable, so it travels alone rather than failing the source.
fn bounded_ingress_chunks(events: Vec<PlacementEvent>) -> Vec<Vec<PlacementEvent>> {
    if events.is_empty() {
        return vec![Vec::new()];
    }
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut current_blocks = 0usize;
    for event in events {
        let blocks = event_block_count(std::slice::from_ref(&event));
        if !current.is_empty()
            && (current.len() == MAX_INGRESS_EVENTS
                || current_blocks.saturating_add(blocks) > MAX_INGRESS_BLOCKS)
        {
            chunks.push(std::mem::take(&mut current));
            current_blocks = 0;
        }
        current_blocks = current_blocks.saturating_add(blocks);
        current.push(event);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[cfg(test)]
mod tests;
