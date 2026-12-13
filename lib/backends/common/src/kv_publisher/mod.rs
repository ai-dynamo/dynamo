// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use dynamo_kv_events::event::{KV_EVENT_SUBJECT, KvCacheEvent, KvCacheEventData, KvCacheStoreData};
#[cfg(test)]
use dynamo_kv_events::event::{KvCacheRemoveData, KvCacheStoredBlockData, RouterEvent};
use dynamo_kv_events::placement::{Placement, PlacementEvent};
use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};
#[cfg(test)]
use dynamo_kv_events::residency::{ResetScope, ResidencyDomain};
pub use dynamo_kv_events::zmq_wire::create_stored_blocks;
#[cfg(test)]
use dynamo_kv_events::zmq_wire::{
    BlockHashValue, ExtraKeyItem, KvEventBatch, RawKvEvent, convert_event,
    create_stored_block_from_parts, extra_keys_to_block_mm_infos,
};
#[cfg(test)]
use dynamo_kv_hashing::multimodal::parse_mm_hash_from_extra_key;
#[cfg(test)]
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::{KvIndexerMetrics, LocalKvIndexer};
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_runtime::component::{Component, Endpoint};
use dynamo_runtime::config::environment_names::llm::DYN_KV_WORKER_EVENT_BUFFER_SIZE;
use dynamo_runtime::discovery::{DiscoverySpec, EventScope};
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::traits::DistributedRuntimeProvider;

use dynamo_state_sync::membership::KvEventSource as DiscoveredKvEventSource;

pub mod batching;
mod event_processor;
pub mod metrics;
mod multimodal_embedding_cache;
#[cfg(test)]
mod session_alias_tests;
pub mod sinks;
#[cfg(test)]
mod tests;
mod worker_metrics;
mod worker_query_endpoint;
pub mod zmq_listener;
mod zmq_recovery;
pub use zmq_recovery::{KvStreamCommand, KvStreamStatus, ZmqRecoveryConfig};

use dynamo_kv_events::zmq_wire::EventDedupPolicy;
#[cfg(test)]
use event_processor::run_event_processor_loop;
use event_processor::start_event_processor;
use metrics::KvPublisherMetrics;
pub use multimodal_embedding_cache::MultimodalEmbeddingCachePublisher;
use sinks::EventPlanePublisher;
pub use worker_metrics::WorkerMetricsPublisher;
pub use worker_query_endpoint::{
    KvStateAgentStatusCell, start_worker_kv_query_endpoint_with_status,
};
use zmq_listener::start_zmq_listener;

/// Default number of recent events a worker rank keeps for router queries.
pub const WORKER_KV_INDEXER_BUFFER_SIZE: usize = 4_096;
/// Replay capacity per rank, read once by the process hosting the local KV index.
pub fn worker_kv_indexer_buffer_size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| {
        let Some(raw) = std::env::var_os(DYN_KV_WORKER_EVENT_BUFFER_SIZE) else {
            return WORKER_KV_INDEXER_BUFFER_SIZE;
        };
        match raw
            .to_str()
            .and_then(|s| s.trim().parse::<NonZeroUsize>().ok())
        {
            Some(size) => size.get(),
            None => {
                tracing::warn!(
                    variable = DYN_KV_WORKER_EVENT_BUFFER_SIZE,
                    default = WORKER_KV_INDEXER_BUFFER_SIZE,
                    "Invalid worker KV replay capacity; expected a positive integer"
                );
                WORKER_KV_INDEXER_BUFFER_SIZE
            }
        }
    })
}

const MAX_BATCHING_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_BATCHING_TIMEOUT_MS: Option<u64> = None;
pub const DEFAULT_MAX_BATCH_BLOCKS: usize = 128;

/// Configure the source of KV events.
/// Currently, only ZMQ is supported.
pub enum KvEventSourceConfig {
    Zmq {
        endpoint: String,
        topic: String,
        /// Model image-placeholder token id, used by the normalizer to rewrite
        /// vLLM BlockStored events to the canonical pad_value scheme. `None`
        /// for text-only / non-MM deployments (normalization is a no-op).
        image_token_id: Option<u32>,
        /// Model video-placeholder token id. `None` leaves video runs on the
        /// engine's native hashing path.
        video_token_id: Option<u32>,
        /// Source rank when this socket is dedicated to one DP rank.
        expected_rank: Option<u32>,
        /// Expected source rank and negotiated heartbeat timeout.
        /// Cannot be combined with `recovery`.
        liveness: Option<(u32, std::time::Duration)>,
        /// The source derives multimodal pad values from engine identities.
        /// Tokens at or above `MM_PAD_SHIFT_VALUE` are excluded unless the
        /// separately enabled span translation maps them.
        engine_owned_mm_identity: bool,
        /// Translate SGLang routing-label spans so every block of the source
        /// gets a Dynamo canonical ID; native aliases remain for transfer hints.
        mm_request_cache_scope: bool,
        /// The source emits one remove per block however many times it stored
        /// it (SGLang), so the publisher does not count repeated Worker-domain
        /// stores on any tier. Otherwise stores are refcounted, because vLLM
        /// emits a remove per store.
        idempotent_stores: bool,
        recurrent_groups: Option<Vec<u32>>,
        /// Tokens after each block that the worker's registered block hashes
        /// cover. Stores whose lookahead differs are dropped with a warning,
        /// because the router cannot match them. `None` checks nothing.
        hash_lookahead_tokens: Option<u32>,
        /// Opt-in replay recovery that gates readiness on verified continuity.
        /// Cannot be combined with `liveness`.
        recovery: Option<ZmqRecoveryConfig>,
    },
}

enum KvEventSource {
    Zmq {
        listener_abort_handle: tokio::task::AbortHandle,
        supervisor_handle: parking_lot::Mutex<Option<tokio::task::JoinHandle<bool>>>,
    },
}

async fn supervise_zmq_listener(
    listener_handle: tokio::task::JoinHandle<()>,
    endpoint: String,
    topic: String,
    cancellation_token: CancellationToken,
) -> bool {
    let result = listener_handle.await;
    if cancellation_token.is_cancelled() {
        return false;
    }

    match result {
        Ok(()) => {
            tracing::error!(
                %endpoint,
                %topic,
                "ZMQ listener terminated unexpectedly; stopping KV event publisher"
            );
        }
        Err(error) => {
            tracing::error!(
                %endpoint,
                %topic,
                %error,
                "ZMQ listener task failed unexpectedly; stopping KV event publisher"
            );
        }
    }
    cancellation_token.cancel();
    true
}

impl KvEventSource {
    fn start(
        component: Component,
        worker_id: WorkerId,
        kv_block_size: u32,
        source_config: KvEventSourceConfig,
        cancellation_token: CancellationToken,
        tx: mpsc::UnboundedSender<PublisherInput>,
        next_event_id: Arc<AtomicU64>,
    ) -> Result<Self> {
        match source_config {
            KvEventSourceConfig::Zmq {
                endpoint,
                topic,
                image_token_id,
                video_token_id,
                expected_rank,
                liveness,
                engine_owned_mm_identity,
                mm_request_cache_scope,
                idempotent_stores,
                recurrent_groups,
                hash_lookahead_tokens,
                recovery,
            } => {
                anyhow::ensure!(
                    recovery.is_none() || liveness.is_none(),
                    "KV replay recovery and heartbeat liveness cannot be combined"
                );
                let listener_handle =
                    component
                        .drt()
                        .runtime()
                        .secondary()
                        .spawn(start_zmq_listener(
                            endpoint.clone(),
                            topic.clone(),
                            worker_id,
                            tx,
                            cancellation_token.clone(),
                            kv_block_size,
                            next_event_id,
                            image_token_id,
                            video_token_id,
                            expected_rank,
                            liveness,
                            engine_owned_mm_identity,
                            mm_request_cache_scope,
                            idempotent_stores,
                            recurrent_groups,
                            hash_lookahead_tokens,
                            recovery,
                        ));
                let listener_abort_handle = listener_handle.abort_handle();
                let supervisor_handle =
                    component
                        .drt()
                        .runtime()
                        .secondary()
                        .spawn(supervise_zmq_listener(
                            listener_handle,
                            endpoint,
                            topic,
                            cancellation_token,
                        ));

                Ok(KvEventSource::Zmq {
                    listener_abort_handle,
                    supervisor_handle: parking_lot::Mutex::new(Some(supervisor_handle)),
                })
            }
        }
    }

    fn shutdown(&self) {
        match self {
            KvEventSource::Zmq {
                listener_abort_handle,
                ..
            } => {
                listener_abort_handle.abort();
            }
        }
    }

    async fn stop_and_wait(&self) -> Result<()> {
        self.shutdown();
        match self {
            Self::Zmq {
                supervisor_handle, ..
            } => {
                let handle = supervisor_handle.lock().take();
                if let Some(handle) = handle {
                    handle.await?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) enum PublisherInput {
    Events(Vec<PlacementEvent>),
    /// Replies once the processor and local index have finished every earlier input.
    Barrier(tokio::sync::oneshot::Sender<anyhow::Result<()>>),
}

impl From<Vec<PlacementEvent>> for PublisherInput {
    fn from(events: Vec<PlacementEvent>) -> Self {
        Self::Events(events)
    }
}

impl PublisherInput {
    fn into_events(self) -> Vec<PlacementEvent> {
        match self {
            Self::Events(events) => events,
            Self::Barrier(..) => unreachable!("event send returned a barrier"),
        }
    }
}

/// A publisher of KV events.
///
/// The engine-side publisher lifetime is coupled to this Dynamo publisher and its advertised
/// publisher ID. Restarting the engine publisher independently while this value survives is not
/// supported. Future independent restart support must either emit an ordered rank-scoped
/// `Cleared` event before the new stream or create a new Dynamo publisher ID.
pub struct KvEventPublisher {
    /// The size of the KV block.
    kv_block_size: u32,
    /// The source of KV events.
    /// Can be `None` if all events are provided through
    /// [`KvEventPublisher::publish`] or [`KvEventPublisher::publish_batch`].
    source: Option<KvEventSource>,
    /// The cancellation token.
    cancellation_token: CancellationToken,
    /// The ID of the local worker emitting placement events.
    worker_id: WorkerId,
    /// The channel to send events to.
    tx: mpsc::UnboundedSender<PublisherInput>,
    /// Internal monotonic event ID counter. Shared with the ZMQ listener if present.
    next_event_id: Arc<AtomicU64>,
    /// Local pipeline initialization, independent of remote source activity.
    startup: Option<oneshot::Receiver<()>>,
    /// Locked only because `stop_and_wait` runs through shared `Arc` handles.
    processor_handle: parking_lot::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

/// Whether the source publishes recurrent checkpoints, after checking that it
/// can: a hybrid worker's checkpoints must survive a router restart, which
/// takes the local indexer, and the normalizer joins at most 32 groups, one
/// bit each. A group list it cannot join would announce a hybrid worker that
/// never publishes a checkpoint.
fn publishes_recurrent_checkpoints(
    source_config: Option<&KvEventSourceConfig>,
    enable_local_indexer: bool,
) -> Result<bool> {
    let Some(KvEventSourceConfig::Zmq {
        recurrent_groups: Some(groups),
        mm_request_cache_scope,
        ..
    }) = source_config
    else {
        return Ok(false);
    };
    anyhow::ensure!(
        enable_local_indexer,
        "Recurrent KV events require the local recovery indexer"
    );
    anyhow::ensure!(
        (1..=u32::BITS as usize).contains(&groups.len()),
        "Recurrent KV events need between 1 and 32 recurrent groups; got {}",
        groups.len()
    );
    // Checkpoints and attention must name the same positional block. Only
    // attention events carry the token hashes needed to derive routing IDs.
    anyhow::ensure!(
        !*mm_request_cache_scope,
        "recurrent_groups requires native block IDs and cannot be combined with mm_request_cache_scope"
    );
    Ok(true)
}

/// Make a worker known as hybrid before it holds any checkpoint. Its local
/// indexer is told, so a dump of a worker with no checkpoint still carries
/// it, and a tagged store that names no checkpoint is published. Until a
/// router has seen one of the two it credits the worker's attention blocks as
/// if no checkpoint were needed.
fn announce_recurrent_worker(
    tx: &mpsc::UnboundedSender<PublisherInput>,
    local_indexer: &LocalKvIndexer,
    worker: WorkerWithDpRank,
    next_event_id: &AtomicU64,
) -> Result<()> {
    local_indexer.declare_recurrent_layout(worker);
    let mut announce = PlacementEvent::new(
        Placement::local_gpu(worker.worker_id, worker.dp_rank),
        KvCacheEvent {
            event_id: next_event_id.fetch_add(1, Ordering::SeqCst),
            dp_rank: worker.dp_rank,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: Vec::new(),
            }),
        },
    );
    announce.placement.kv_cache_group = Some(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });
    tx.send(PublisherInput::Events(vec![announce]))
        .map_err(|_| anyhow::anyhow!("publisher startup channel closed"))?;
    // Flush the announcement even when event batching has a nonzero timeout.
    let (reply, _receipt) = oneshot::channel();
    tx.send(PublisherInput::Barrier(reply))
        .map_err(|_| anyhow::anyhow!("publisher startup channel closed"))?;
    Ok(())
}

impl KvEventPublisher {
    pub fn new(
        endpoint: Endpoint,
        kv_block_size: u32,
        source_config: Option<KvEventSourceConfig>,
    ) -> Result<Self> {
        Self::new_with_local_indexer(
            endpoint,
            kv_block_size,
            source_config,
            false,
            0,
            DEFAULT_BATCHING_TIMEOUT_MS,
        )
    }

    pub fn new_with_local_indexer(
        endpoint: Endpoint,
        kv_block_size: u32,
        source_config: Option<KvEventSourceConfig>,
        enable_local_indexer: bool,
        dp_rank: DpRank,
        batching_timeout_ms: Option<u64>,
    ) -> Result<Self> {
        let kv_state_endpoint = endpoint.id();
        Self::new_with_local_indexer_at(
            endpoint,
            kv_state_endpoint,
            kv_block_size,
            source_config,
            enable_local_indexer,
            dp_rank,
            batching_timeout_ms,
        )
    }

    pub fn new_with_local_indexer_at(
        endpoint: Endpoint,
        kv_state_endpoint: EndpointId,
        kv_block_size: u32,
        source_config: Option<KvEventSourceConfig>,
        enable_local_indexer: bool,
        dp_rank: DpRank,
        batching_timeout_ms: Option<u64>,
    ) -> Result<Self> {
        Self::new_with_local_indexer_and_worker_id_at(
            endpoint,
            kv_state_endpoint,
            None,
            kv_block_size,
            source_config,
            enable_local_indexer,
            dp_rank,
            batching_timeout_ms,
        )
    }

    pub fn new_with_local_indexer_and_worker_id(
        endpoint: Endpoint,
        worker_id: Option<WorkerId>,
        kv_block_size: u32,
        source_config: Option<KvEventSourceConfig>,
        enable_local_indexer: bool,
        dp_rank: DpRank,
        batching_timeout_ms: Option<u64>,
    ) -> Result<Self> {
        let kv_state_endpoint = endpoint.id();
        Self::new_with_local_indexer_and_worker_id_at(
            endpoint,
            kv_state_endpoint,
            worker_id,
            kv_block_size,
            source_config,
            enable_local_indexer,
            dp_rank,
            batching_timeout_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_local_indexer_and_worker_id_at(
        endpoint: Endpoint,
        kv_state_endpoint: EndpointId,
        worker_id: Option<WorkerId>,
        kv_block_size: u32,
        source_config: Option<KvEventSourceConfig>,
        enable_local_indexer: bool,
        dp_rank: DpRank,
        batching_timeout_ms: Option<u64>,
    ) -> Result<Self> {
        let component = endpoint.component().clone();
        let cancellation_token = CancellationToken::new();
        let batching_timeout_ms = batching_timeout_ms
            .filter(|&ms| {
                if ms > MAX_BATCHING_TIMEOUT_MS {
                    tracing::warn!(
                        requested_ms = ms,
                        max_ms = MAX_BATCHING_TIMEOUT_MS,
                        "batching_timeout_ms too high, capping to 15s"
                    );
                }
                ms > 0
            })
            .map(|ms| ms.min(MAX_BATCHING_TIMEOUT_MS));

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let worker_id = worker_id.unwrap_or_else(|| component.drt().connection_id());

        let _ = KvPublisherMetrics::from_component(&component);

        let endpoint_id = endpoint.id();
        tracing::info!(
            %kv_state_endpoint,
            "Initializing KvEventPublisher for worker {worker_id} on serving endpoint {endpoint_id}"
        );

        if enable_local_indexer {
            tracing::info!(
                "LocalKvIndexer enabled for worker {worker_id} on endpoint {endpoint_id}"
            );
        }

        let next_event_id = Arc::new(AtomicU64::new(0));

        anyhow::ensure!(
            enable_local_indexer
                || !matches!(
                    &source_config,
                    Some(KvEventSourceConfig::Zmq {
                        recovery: Some(_),
                        ..
                    })
                ),
            "KV replay recovery requires the local indexer"
        );
        // The source's normalizer joins the engine's recurrent groups; here it
        // only matters whether the source publishes checkpoints at all.
        let recurrent_events_enabled =
            publishes_recurrent_checkpoints(source_config.as_ref(), enable_local_indexer)?;
        let local_indexer = if enable_local_indexer {
            let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
            Some(Arc::new(LocalKvIndexer::new(
                cancellation_token.clone(),
                kv_block_size,
                metrics,
                worker_kv_indexer_buffer_size(),
            )))
        } else {
            None
        };
        // Before the source starts, so the announcement takes the first event id.
        if let (Some(indexer), true) = (&local_indexer, recurrent_events_enabled) {
            announce_recurrent_worker(
                &tx,
                indexer,
                WorkerWithDpRank::new(worker_id, dp_rank),
                &next_event_id,
            )?;
        }
        let worker_dedup_policy = if matches!(
            source_config,
            Some(KvEventSourceConfig::Zmq {
                idempotent_stores: true,
                ..
            })
        ) {
            EventDedupPolicy::SetLike
        } else {
            EventDedupPolicy::RefCounted
        };
        let mut source = None;
        if let Some(config) = source_config {
            source = Some(KvEventSource::start(
                component.clone(),
                worker_id,
                kv_block_size,
                config,
                cancellation_token.clone(),
                tx.clone(),
                next_event_id.clone(),
            )?);
        }

        let cancellation_token_clone = cancellation_token.clone();
        let local_indexer_clone = local_indexer.clone();

        tracing::info!("Using event plane for KV event publishing");
        let endpoint_clone = endpoint.clone();
        let (startup_tx, startup) = oneshot::channel();
        let processor_handle = component.drt().runtime().secondary().spawn(async move {
            let event_publisher =
                match dynamo_runtime::transports::event_plane::EventPublisher::for_endpoint_id(
                    endpoint_clone.drt(),
                    &kv_state_endpoint,
                    KV_EVENT_SUBJECT,
                )
                .await
                {
                    Ok(publisher) => publisher,
                    Err(e) => {
                        tracing::error!("Failed to create event publisher: {}", e);
                        return;
                    }
                };
            let publisher_id = event_publisher.publisher_id();

            let recovery_endpoint = if let Some(local_indexer) = local_indexer_clone.as_ref() {
                match start_worker_kv_query_endpoint_with_status(
                    component.clone(),
                    publisher_id,
                    worker_id,
                    dp_rank,
                    local_indexer.clone(),
                    None,
                )
                .await
                {
                    Ok(endpoint) => Some(endpoint),
                    Err(error) => {
                        if recurrent_events_enabled {
                            tracing::error!(
                                %error,
                                worker_id,
                                dp_rank,
                                publisher_id,
                                "Recurrent KV events require a recovery endpoint; source startup failed"
                            );
                            return;
                        }
                        tracing::error!(
                            %error,
                            worker_id,
                            dp_rank,
                            publisher_id,
                            "KV recovery endpoint failed; advertising a live-only KV source"
                        );
                        None
                    }
                }
            } else {
                None
            };

            if cancellation_token_clone.is_cancelled() {
                if let Some(endpoint) = recovery_endpoint {
                    let _ = endpoint.shutdown().await;
                }
                return;
            }

            let source = DiscoveredKvEventSource {
                kv_state_endpoint: kv_state_endpoint.clone(),
                worker: WorkerWithDpRank::new(worker_id, dp_rank),
                publisher_id,
                recovery_target: recovery_endpoint
                    .as_ref()
                    .map(|endpoint| endpoint.instance().clone()),
            };
            let source_spec = DiscoverySpec::EventSource {
                scope: EventScope::Endpoint {
                    endpoint: kv_state_endpoint.clone(),
                },
                topic: KV_EVENT_SUBJECT.to_string(),
                publisher_id,
                metadata: match serde_json::to_value(&source) {
                    Ok(metadata) => metadata,
                    Err(error) => {
                        tracing::error!(%error, "Failed to encode KV event source advertisement");
                        if let Some(endpoint) = recovery_endpoint {
                            let _ = endpoint.shutdown().await;
                        }
                        return;
                    }
                },
            };
            let source_instance = match component.drt().discovery().register(source_spec).await {
                Ok(instance) => instance,
                Err(error) => {
                    tracing::error!(%error, "Failed to advertise KV event source");
                    if let Some(endpoint) = recovery_endpoint {
                        let _ = endpoint.shutdown().await;
                    }
                    return;
                }
            };

            let _ = startup_tx.send(());
            start_event_processor(
                EventPlanePublisher(event_publisher),
                worker_id,
                cancellation_token_clone,
                rx,
                local_indexer_clone,
                batching_timeout_ms,
                worker_dedup_policy,
            )
            .await;

            if let Err(error) = component
                .drt()
                .discovery()
                .unregister(source_instance)
                .await
            {
                tracing::warn!(%error, publisher_id, "Failed to unregister KV event source");
            }
            if let Some(endpoint) = recovery_endpoint
                && let Err(error) = endpoint.shutdown().await
            {
                tracing::warn!(%error, publisher_id, "Failed to stop KV recovery endpoint");
            }
        });

        Ok(Self {
            kv_block_size,
            source,
            cancellation_token,
            worker_id,
            tx,
            next_event_id,
            startup: Some(startup),
            processor_handle: parking_lot::Mutex::new(Some(processor_handle)),
        })
    }

    /// Wait for local publication and discovery initialization, not a remote event.
    pub async fn ready(&mut self) -> Result<()> {
        if let Some(startup) = self.startup.take() {
            tokio::select! {
                result = startup => result.map_err(|_| anyhow::anyhow!("KV event publisher initialization failed"))?,
                _ = self.cancellation_token.cancelled() => anyhow::bail!("KV event listener stopped during initialization"),
            }
        }
        let is_stopped = self
            .processor_handle
            .get_mut()
            .as_ref()
            .is_none_or(|handle| handle.is_finished());
        anyhow::ensure!(
            !self.cancellation_token.is_cancelled() && !is_stopped,
            "KV event publisher stopped during initialization"
        );
        Ok(())
    }

    /// Observe fatal termination. Ordinary gaps and heartbeat expiry keep listening.
    pub async fn terminated(&mut self) {
        let processor = self.processor_handle.get_mut();
        let Some(handle) = processor.as_mut() else {
            return;
        };
        tokio::select! {
            _ = handle => {
                processor.take();
            }
            _ = self.cancellation_token.cancelled() => {}
        }
    }

    pub fn publish(&self, event: KvCacheEvent) -> Result<(), mpsc::error::SendError<KvCacheEvent>> {
        self.send_singleton(PlacementEvent::local_gpu(self.worker_id, event))
    }

    /// Publish an ordered list of engine events as one processor input.
    ///
    /// The processor handles the complete list without receiving another list
    /// or servicing its batching timer between source events. Existing
    /// coalescing and block-count limits still apply within the list. Empty
    /// lists are ignored.
    pub fn publish_batch(
        &self,
        events: Vec<KvCacheEvent>,
    ) -> Result<(), mpsc::error::SendError<Vec<KvCacheEvent>>> {
        if events.is_empty() {
            return Ok(());
        }

        let placement_events = events
            .into_iter()
            .map(|event| PlacementEvent::local_gpu(self.worker_id, event))
            .collect();
        self.tx
            .send(PublisherInput::Events(placement_events))
            .map_err(|err| {
                mpsc::error::SendError(
                    err.0
                        .into_events()
                        .into_iter()
                        .map(|event| event.event)
                        .collect(),
                )
            })
    }

    pub fn publish_with_storage_tier(
        &self,
        event: KvCacheEvent,
        storage_tier: StorageTier,
    ) -> Result<(), mpsc::error::SendError<KvCacheEvent>> {
        let placement_event = PlacementEvent::new(
            Placement::local_worker(self.worker_id, event.dp_rank, storage_tier),
            event,
        );
        self.send_singleton(placement_event)
    }

    /// Publishes events that share one source visibility boundary.
    pub fn publish_batch_with_storage_tiers(
        &self,
        events: Vec<(KvCacheEvent, StorageTier)>,
    ) -> Result<(), mpsc::error::SendError<Vec<KvCacheEvent>>> {
        self.publish_batch_with_session_ids(
            events
                .into_iter()
                .map(|(event, tier)| (event, tier, None))
                .collect(),
        )
    }

    /// Publishes session-attributed events as one processor input.
    pub fn publish_batch_with_session_ids(
        &self,
        events: Vec<(KvCacheEvent, StorageTier, Option<String>)>,
    ) -> Result<(), mpsc::error::SendError<Vec<KvCacheEvent>>> {
        if events.is_empty() {
            return Ok(());
        }
        let events = events
            .into_iter()
            .map(|(event, storage_tier, session_id)| {
                let mut event = PlacementEvent::new(
                    Placement::local_worker(self.worker_id, event.dp_rank, storage_tier),
                    event,
                );
                event.session_id = session_id;
                event
            })
            .collect();

        self.tx.send(PublisherInput::Events(events)).map_err(|err| {
            mpsc::error::SendError(
                err.0
                    .into_events()
                    .into_iter()
                    .map(|event| event.event)
                    .collect(),
            )
        })
    }

    fn send_singleton(
        &self,
        event: PlacementEvent,
    ) -> Result<(), mpsc::error::SendError<KvCacheEvent>> {
        self.tx
            .send(PublisherInput::Events(vec![event]))
            .map_err(|err| {
                mpsc::error::SendError(
                    err.0
                        .into_events()
                        .into_iter()
                        .next()
                        .expect("singleton publish returned an empty failed batch")
                        .event,
                )
            })
    }

    pub fn next_event_id(&self) -> u64 {
        self.next_event_id.fetch_add(1, Ordering::SeqCst)
    }

    pub fn kv_block_size(&self) -> u32 {
        self.kv_block_size
    }

    pub fn shutdown(&mut self) {
        if !self.cancellation_token.is_cancelled() {
            self.cancellation_token.cancel();
        }

        if let Some(source) = self.source.take() {
            source.shutdown();
        }
    }

    /// Retire the source before attaching a replacement engine's publishers.
    pub async fn stop_and_wait(&self) -> Result<()> {
        self.cancellation_token.cancel();
        if let Some(source) = &self.source {
            source.stop_and_wait().await?;
        }
        let handle = self.processor_handle.lock().take();
        if let Some(handle) = handle {
            handle.await?;
        }
        Ok(())
    }
}

impl Drop for KvEventPublisher {
    fn drop(&mut self) {
        self.shutdown();
    }
}
