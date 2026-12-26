// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use dashmap::DashMap;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_indexer::host::{
    IndexerQueryRequest, IndexerQueryResponse, IndexerRecordRoutingDecisionRequest,
    IndexerRecordRoutingDecisionResponse, KV_INDEXER_QUERY_ENDPOINT,
    KV_INDEXER_RECORD_ROUTING_DECISION_ENDPOINT,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::component::{Client, Component};
use dynamo_runtime::discovery::{DiscoveryInstance, DiscoveryQuery};
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyOut, ModeSelectors, PushRouterOptions,
    ResponseStream, RouterMode, SingleIn, async_trait, network::Ingress,
    network::egress::push_router::PushRouter,
};
use dynamo_runtime::stream;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_tokens::SequenceHash;
use futures::StreamExt;
use parking_lot::RwLock;
use tokio::sync::Mutex;

use crate::indexer::reply::{IndexerQueryReply, IndexerRecordRoutingDecisionReply};
use crate::metrics::RemoteIndexerMetrics;

use super::{Indexer, TieredMatchDetails};

pub struct RemoteIndexer {
    query_router: PushRouter<IndexerQueryRequest, IndexerQueryReply>,
    query_client: Client,
    record_router:
        Option<PushRouter<IndexerRecordRoutingDecisionRequest, IndexerRecordRoutingDecisionReply>>,
    record_client: Client,
    component: Component,
    model_name: String,
    metrics: Arc<RemoteIndexerMetrics>,
    use_kv_events: bool,
}

impl RemoteIndexer {
    /// `selectors` are the router-mode selectors the two request-plane routers pick with; the
    /// router host supplies them, because they resolve the installed router plugins.
    pub(super) async fn new(
        component: &Component,
        model_name: String,
        use_kv_events: bool,
        selectors: ModeSelectors,
    ) -> Result<Self> {
        let query_client = component
            .endpoint(KV_INDEXER_QUERY_ENDPOINT)
            .client()
            .await?;
        let query_router = PushRouter::from_client_with_options(
            query_client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                fault_detection: false,
                selectors: Some(selectors.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await?;
        let record_client = component
            .endpoint(KV_INDEXER_RECORD_ROUTING_DECISION_ENDPOINT)
            .client()
            .await?;
        let record_router = if use_kv_events {
            None
        } else {
            Some(
                PushRouter::from_client_with_options(
                    record_client.clone(),
                    RouterMode::RoundRobin,
                    PushRouterOptions {
                        fault_detection: false,
                        selectors: Some(selectors),
                        ..PushRouterOptions::default()
                    },
                )
                .await?,
            )
        };
        let metrics = RemoteIndexerMetrics::from_component(component);
        Ok(Self {
            query_router,
            query_client,
            record_router,
            record_client,
            component: component.clone(),
            model_name,
            metrics,
            use_kv_events,
        })
    }

    pub(super) async fn record_hashed_routing_decision(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: Vec<LocalBlockHash>,
        sequence_hashes: Vec<SequenceHash>,
    ) -> Result<()> {
        self.validate_topology_if_ready().await.inspect_err(|_| {
            self.metrics.increment_write_failures();
        })?;

        let record_router = self.record_router.as_ref().ok_or_else(|| {
            self.metrics.increment_write_failures();
            anyhow::anyhow!("remote approximate indexer is not configured for writes")
        })?;
        let request = IndexerRecordRoutingDecisionRequest {
            model_name: self.model_name.clone(),
            worker,
            local_hashes,
            sequence_hashes,
        };
        let mut stream: ManyOut<IndexerRecordRoutingDecisionReply> = record_router
            .round_robin(SingleIn::new(request))
            .await
            .inspect_err(|_| {
                self.metrics.increment_write_failures();
            })?;

        match stream
            .next()
            .await
            .map(IndexerRecordRoutingDecisionResponse::from)
        {
            Some(IndexerRecordRoutingDecisionResponse::Recorded) => Ok(()),
            Some(IndexerRecordRoutingDecisionResponse::Error(msg)) => {
                self.metrics.increment_write_failures();
                Err(anyhow::anyhow!("Remote indexer write error: {}", msg))
            }
            None => {
                self.metrics.increment_write_failures();
                Err(anyhow::anyhow!(
                    "Remote indexer returned empty write response"
                ))
            }
        }
    }

    async fn validate_topology_if_ready(&self) -> Result<()> {
        let query_instances = cached_instance_ids(&self.query_client);
        let record_instances = cached_instance_ids(&self.record_client);

        if query_instances.is_empty() && record_instances.is_empty() {
            return Ok(());
        }

        if self.use_kv_events {
            if !record_instances.is_empty() {
                anyhow::bail!(
                    "remote indexer component {}.{} mixes event-driven and approximate endpoints",
                    self.component.namespace().name(),
                    self.component.name()
                );
            }
            return Ok(());
        }

        if query_instances.len() != 1 || record_instances.len() != 1 {
            anyhow::bail!(
                "approximate remote indexer component {}.{} must expose exactly one query endpoint and one record endpoint",
                self.component.namespace().name(),
                self.component.name()
            );
        }
        if query_instances != record_instances {
            anyhow::bail!(
                "approximate remote indexer component {}.{} must expose query and record endpoints from the same singleton instance",
                self.component.namespace().name(),
                self.component.name()
            );
        }

        Ok(())
    }
}

#[async_trait::async_trait]
impl dynamo_kv_indexer::host::RemotePrimary for RemoteIndexer {
    async fn find_matches_by_tier(
        &self,
        block_hashes: Vec<LocalBlockHash>,
        device_only: bool,
    ) -> Result<TieredMatchDetails> {
        self.find_matches_by_tier_with_limit(block_hashes, device_only, None)
            .await
    }

    async fn find_matches_by_tier_with_limit(
        &self,
        block_hashes: Vec<LocalBlockHash>,
        device_only: bool,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails> {
        self.validate_topology_if_ready().await.inspect_err(|_| {
            self.metrics.increment_query_failures();
        })?;

        let request = IndexerQueryRequest {
            model_name: self.model_name.clone(),
            block_hashes,
            device_only,
            max_reusable_blocks,
        };
        let mut stream: ManyOut<IndexerQueryReply> = self
            .query_router
            .round_robin(SingleIn::new(request))
            .await
            .inspect_err(|_| {
                self.metrics.increment_query_failures();
            })?;

        match stream.next().await.map(IndexerQueryResponse::from) {
            Some(IndexerQueryResponse::TieredScores(wire)) => Ok(wire.into()),
            Some(IndexerQueryResponse::Error(msg)) => {
                self.metrics.increment_query_failures();
                Err(anyhow::anyhow!("Remote indexer error: {}", msg))
            }
            None => {
                self.metrics.increment_query_failures();
                Err(anyhow::anyhow!("Remote indexer returned empty response"))
            }
        }
    }

    async fn record_routing_decision(
        &self,
        worker: WorkerWithDpRank,
        hashes: dynamo_kv_indexer::host::RoutingDecisionHashes,
    ) -> Result<()> {
        self.record_hashed_routing_decision(worker, hashes.local_hashes, hashes.sequence_hashes)
            .await
    }

    fn use_kv_events(&self) -> bool {
        self.use_kv_events
    }
}

fn cached_instance_ids(client: &Client) -> HashSet<u64> {
    client.instance_ids_avail().iter().copied().collect()
}

type ServiceKey = (u64, String, String);

static SERVED_INDEXER_SERVICES: LazyLock<DashMap<ServiceKey, Arc<ServedIndexerService>>> =
    LazyLock::new(DashMap::new);
static SERVICE_CREATION_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServedIndexerMode {
    EventDriven,
    Approximate,
}

impl ServedIndexerMode {
    pub fn from_use_kv_events(use_kv_events: bool) -> Self {
        if use_kv_events {
            Self::EventDriven
        } else {
            Self::Approximate
        }
    }

    fn topology_label(self) -> &'static str {
        match self {
            Self::EventDriven => "event-driven",
            Self::Approximate => "approximate",
        }
    }
}

struct ServedIndexerService {
    mode: ServedIndexerMode,
    bindings: Arc<RwLock<HashMap<String, Indexer>>>,
}

impl ServedIndexerService {
    async fn start(component: Component, mode: ServedIndexerMode) -> Result<Arc<Self>> {
        verify_service_topology(&component, mode).await?;

        let bindings = Arc::new(RwLock::new(HashMap::new()));
        start_query_endpoint(component.clone(), bindings.clone())?;
        if mode == ServedIndexerMode::Approximate {
            start_record_endpoint(component.clone(), bindings.clone())?;
        }

        Ok(Arc::new(Self { mode, bindings }))
    }
}

pub struct ServedIndexerHandle {
    service: Arc<ServedIndexerService>,
    model_name: String,
}

impl Drop for ServedIndexerHandle {
    fn drop(&mut self) {
        self.service.bindings.write().remove(&self.model_name);
    }
}

pub async fn ensure_served_indexer_service(
    component: Component,
    mode: ServedIndexerMode,
    model_name: String,
    indexer: Indexer,
) -> Result<ServedIndexerHandle> {
    let service = get_or_start_service(component.clone(), mode).await?;

    if service.mode != mode {
        anyhow::bail!(
            "cannot mix {} and {} served indexers under {}.{}",
            service.mode.topology_label(),
            mode.topology_label(),
            component.namespace().name(),
            component.name()
        );
    }

    {
        let mut bindings = service.bindings.write();
        if bindings.contains_key(&model_name) {
            anyhow::bail!(
                "served indexer for model {} is already registered under {}.{}",
                model_name,
                component.namespace().name(),
                component.name(),
            );
        }

        bindings.insert(model_name.clone(), indexer);
    }

    Ok(ServedIndexerHandle {
        service,
        model_name,
    })
}

async fn get_or_start_service(
    component: Component,
    mode: ServedIndexerMode,
) -> Result<Arc<ServedIndexerService>> {
    let key = service_key(&component);
    if let Some(existing) = SERVED_INDEXER_SERVICES.get(&key) {
        return Ok(existing.clone());
    }

    let _guard = SERVICE_CREATION_LOCK.lock().await;
    if let Some(existing) = SERVED_INDEXER_SERVICES.get(&key) {
        return Ok(existing.clone());
    }

    let service = ServedIndexerService::start(component, mode).await?;
    SERVED_INDEXER_SERVICES.insert(key, service.clone());
    Ok(service)
}

async fn verify_service_topology(component: &Component, mode: ServedIndexerMode) -> Result<()> {
    let discovery = component.drt().discovery();
    let endpoints = discovery
        .list(DiscoveryQuery::ComponentEndpoints {
            namespace: component.namespace().name(),
            component: component.name().to_string(),
        })
        .await?;

    let mut query_instances = HashSet::new();
    let mut record_instances = HashSet::new();

    for endpoint in endpoints {
        let DiscoveryInstance::Endpoint(instance) = endpoint else {
            continue;
        };
        match instance.endpoint.as_str() {
            KV_INDEXER_QUERY_ENDPOINT => {
                query_instances.insert(instance.instance_id);
            }
            KV_INDEXER_RECORD_ROUTING_DECISION_ENDPOINT => {
                record_instances.insert(instance.instance_id);
            }
            _ => {}
        }
    }

    match mode {
        ServedIndexerMode::EventDriven => {
            if !record_instances.is_empty() {
                anyhow::bail!(
                    "cannot start event-driven served indexer on {}.{}: approximate endpoint already exists",
                    component.namespace().name(),
                    component.name()
                );
            }
        }
        ServedIndexerMode::Approximate => {
            if !query_instances.is_empty() || !record_instances.is_empty() {
                anyhow::bail!(
                    "cannot start approximate served indexer on {}.{}: indexer endpoint already exists",
                    component.namespace().name(),
                    component.name()
                );
            }
        }
    }

    Ok(())
}

fn start_query_endpoint(
    component: Component,
    bindings: Arc<RwLock<HashMap<String, Indexer>>>,
) -> Result<()> {
    let engine = Arc::new(ServedIndexerQueryEngine { bindings });
    let ingress =
        Ingress::<SingleIn<IndexerQueryRequest>, ManyOut<IndexerQueryReply>>::for_engine(engine)?;
    tokio::spawn(async move {
        if let Err(error) = component
            .endpoint(KV_INDEXER_QUERY_ENDPOINT)
            .endpoint_builder()
            .handler(ingress)
            .graceful_shutdown(true)
            .start()
            .await
        {
            tracing::error!(error = %error, "served indexer query endpoint failed");
        }
    });
    Ok(())
}

fn start_record_endpoint(
    component: Component,
    bindings: Arc<RwLock<HashMap<String, Indexer>>>,
) -> Result<()> {
    let engine = Arc::new(ServedIndexerRecordEngine { bindings });
    let ingress = Ingress::<
        SingleIn<IndexerRecordRoutingDecisionRequest>,
        ManyOut<IndexerRecordRoutingDecisionReply>,
    >::for_engine(engine)?;
    tokio::spawn(async move {
        if let Err(error) = component
            .endpoint(KV_INDEXER_RECORD_ROUTING_DECISION_ENDPOINT)
            .endpoint_builder()
            .handler(ingress)
            .graceful_shutdown(true)
            .start()
            .await
        {
            tracing::error!(error = %error, "served indexer record endpoint failed");
        }
    });
    Ok(())
}

struct ServedIndexerQueryEngine {
    bindings: Arc<RwLock<HashMap<String, Indexer>>>,
}

#[async_trait]
impl AsyncEngine<SingleIn<IndexerQueryRequest>, ManyOut<IndexerQueryReply>, anyhow::Error>
    for ServedIndexerQueryEngine
{
    async fn generate(
        &self,
        request: SingleIn<IndexerQueryRequest>,
    ) -> Result<ManyOut<IndexerQueryReply>> {
        let (request, ctx) = request.into_parts();
        let indexer = self.bindings.read().get(&request.model_name).cloned();

        let response = match indexer {
            Some(indexer) => {
                // Skip the per-tier walk when the caller only needs the device
                // overlap; saves server-side CPU and wire bytes.
                let result: Result<TieredMatchDetails, _> = if request.device_only {
                    indexer
                        .find_primary_match_details_with_limit(
                            request.block_hashes,
                            request.max_reusable_blocks,
                        )
                        .await
                        .map(|device| TieredMatchDetails {
                            device,
                            lower_tier: HashMap::new(),
                        })
                } else {
                    indexer
                        .find_primary_matches_by_tier_with_limit(
                            request.block_hashes,
                            request.max_reusable_blocks,
                        )
                        .await
                };
                match result {
                    Ok(tiered) => IndexerQueryResponse::TieredScores((&tiered).into()),
                    Err(error) => IndexerQueryResponse::Error(error.to_string()),
                }
            }
            None => IndexerQueryResponse::Error(format!(
                "served indexer model {} is not registered",
                request.model_name
            )),
        };

        Ok(ResponseStream::new(
            Box::pin(stream::iter(vec![IndexerQueryReply(response)])),
            ctx.context(),
        ))
    }
}

struct ServedIndexerRecordEngine {
    bindings: Arc<RwLock<HashMap<String, Indexer>>>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<IndexerRecordRoutingDecisionRequest>,
        ManyOut<IndexerRecordRoutingDecisionReply>,
        anyhow::Error,
    > for ServedIndexerRecordEngine
{
    async fn generate(
        &self,
        request: SingleIn<IndexerRecordRoutingDecisionRequest>,
    ) -> Result<ManyOut<IndexerRecordRoutingDecisionReply>> {
        let (request, ctx) = request.into_parts();
        let indexer = self.bindings.read().get(&request.model_name).cloned();

        let response = match indexer {
            Some(indexer) => match indexer
                .record_hashed_routing_decision(
                    request.worker,
                    request.local_hashes,
                    request.sequence_hashes,
                )
                .await
            {
                Ok(()) => IndexerRecordRoutingDecisionResponse::Recorded,
                Err(error) => IndexerRecordRoutingDecisionResponse::Error(error.to_string()),
            },
            None => IndexerRecordRoutingDecisionResponse::Error(format!(
                "served indexer model {} is not registered",
                request.model_name
            )),
        };

        Ok(ResponseStream::new(
            Box::pin(stream::iter(vec![IndexerRecordRoutingDecisionReply(
                response,
            )])),
            ctx.context(),
        ))
    }
}

fn service_key(component: &Component) -> ServiceKey {
    (
        component.drt().connection_id(),
        component.namespace().name(),
        component.name().to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::test_util::store_event;
    use crate::indexer::{LowerTierIndexers, SideIndexer};
    use std::time::Duration;

    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
    use dynamo_kv_indexer::host::{KvIndexer, KvIndexerInterface, KvIndexerMetrics, PruneConfig};
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn query_engine_enforces_hybrid_prompt_limit_for_device_and_tiered_queries() {
        use dynamo_kv_events::event::{
            KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
        };
        use dynamo_kv_events::residency::KvCacheGroupTag;
        use dynamo_kv_hashing::ExternalSequenceBlockHash;
        let worker = WorkerWithDpRank::new(7, 0);
        let primary = KvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
        );
        let indexer = Indexer::Single {
            primary: primary.clone(),
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        };
        let hashes = vec![LocalBlockHash(11), LocalBlockHash(12)];
        let chain = compute_seq_hash_for_block(&hashes);
        indexer
            .apply_event_routed(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        let tag: KvCacheGroupTag =
            serde_json::from_value(serde_json::json!({"kind":"recurrent_checkpoint"})).unwrap();
        indexer
            .apply_event_routed(
                RouterEvent::new(
                    7,
                    KvCacheEvent {
                        event_id: 2,
                        dp_rank: 0,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: None,
                            start_position: None,
                            blocks: chain
                                .into_iter()
                                .map(|hash| KvCacheStoredBlockData {
                                    block_hash: ExternalSequenceBlockHash(hash),
                                    tokens_hash: LocalBlockHash(0),
                                    mm_extra_info: None,
                                    lookahead_tokens_hash: None,
                                })
                                .collect(),
                        }),
                    },
                )
                .with_kv_cache_group(tag),
            )
            .await
            .unwrap();
        let _ = primary.flush().await;
        // The checkpoint is applied on the table's own lanes, not by `apply_event_routed`.
        let Indexer::Single { lower_tier, .. } = &indexer else {
            unreachable!()
        };
        lower_tier.flush_checkpoints().await.unwrap();
        let engine = ServedIndexerQueryEngine {
            bindings: Arc::new(RwLock::new(HashMap::from([("m".to_string(), indexer)]))),
        };
        for device_only in [false, true] {
            let mut response = engine
                .generate(SingleIn::new(IndexerQueryRequest {
                    model_name: "m".to_string(),
                    block_hashes: hashes.clone(),
                    device_only,
                    max_reusable_blocks: Some(1),
                }))
                .await
                .unwrap();
            let Some(IndexerQueryResponse::TieredScores(wire)) =
                response.next().await.map(IndexerQueryResponse::from)
            else {
                panic!("scores");
            };
            assert_eq!(wire.device.scores, vec![(worker, 1)]);
        }
    }

    #[tokio::test]
    async fn query_engine_supports_multiple_model_bindings() {
        let bindings = Arc::new(RwLock::new(HashMap::from([
            ("model-a".to_string(), Indexer::None),
            ("model-b".to_string(), Indexer::None),
        ])));
        let engine = ServedIndexerQueryEngine { bindings };
        let request = SingleIn::new(IndexerQueryRequest {
            model_name: "model-b".to_string(),
            block_hashes: vec![LocalBlockHash(1)],
            device_only: false,
            max_reusable_blocks: None,
        });

        let mut stream = engine.generate(request).await.unwrap();

        assert!(matches!(
            stream.next().await.map(IndexerQueryResponse::from),
            Some(IndexerQueryResponse::TieredScores(_))
        ));
    }

    #[tokio::test]
    async fn query_engine_does_not_serve_side_indexer_matches() {
        let worker = WorkerWithDpRank::new(7, 0);
        let block_hashes = vec![LocalBlockHash(11), LocalBlockHash(12)];
        let sequence_hashes = compute_seq_hash_for_block(&block_hashes);
        let side = KvIndexer::new_with_pruning(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            Some(PruneConfig {
                ttl: Duration::from_secs(60),
            }),
        );
        side.process_routing_decision_with_hashes(worker, block_hashes.clone(), sequence_hashes)
            .await
            .unwrap();
        let _ = side.flush().await;

        let indexer = Indexer::Single {
            primary: KvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
            ),
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: Some(SideIndexer::KvIndexer(side)),
            primary_records_routing_decisions: false,
            session_updates: None,
        };

        assert_eq!(
            indexer
                .find_match_details(block_hashes.clone())
                .await
                .unwrap()
                .overlap_scores
                .scores
                .get(&worker)
                .copied(),
            Some(2),
            "local router queries should still use the side indexer"
        );

        let bindings = Arc::new(RwLock::new(HashMap::from([("m".to_string(), indexer)])));
        let engine = ServedIndexerQueryEngine { bindings };
        let mut stream = engine
            .generate(SingleIn::new(IndexerQueryRequest {
                model_name: "m".to_string(),
                block_hashes,
                device_only: false,
                max_reusable_blocks: None,
            }))
            .await
            .unwrap();

        let Some(IndexerQueryResponse::TieredScores(wire)) =
            stream.next().await.map(IndexerQueryResponse::from)
        else {
            panic!("expected TieredScores response");
        };

        assert!(
            wire.device.scores.iter().all(|(w, _)| *w != worker),
            "served indexer queries must expose only the primary indexer, got {:?}",
            wire.device.scores
        );
    }

    /// Verifies the served query engine returns a tiered payload with populated
    /// lower-tier hits, and that the wire value round-trips through the client
    /// conversion back to native `TieredMatchDetails`.
    #[tokio::test]
    async fn query_engine_returns_tiered_scores_with_lower_tier() {
        let worker = WorkerWithDpRank::new(7, 0);
        let indexer = Indexer::Single {
            primary: KvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
            ),
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        };

        // Worker owns [11, 12] on device and [11, 12, 13] on host-pinned.
        indexer
            .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        let Indexer::Single {
            primary,
            lower_tier,
            ..
        } = &indexer
        else {
            unreachable!()
        };
        let _ = primary.flush().await;
        for lt in lower_tier.all() {
            let _ = lt.dump_events().await.unwrap();
        }

        let bindings = Arc::new(RwLock::new(HashMap::from([("m".to_string(), indexer)])));
        let engine = ServedIndexerQueryEngine { bindings };
        let mut stream = engine
            .generate(SingleIn::new(IndexerQueryRequest {
                model_name: "m".to_string(),
                block_hashes: vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)],
                device_only: false,
                max_reusable_blocks: None,
            }))
            .await
            .unwrap();

        let Some(IndexerQueryResponse::TieredScores(wire)) =
            stream.next().await.map(IndexerQueryResponse::from)
        else {
            panic!("expected TieredScores response");
        };

        assert_eq!(
            wire.device
                .scores
                .iter()
                .find(|(w, _)| *w == worker)
                .map(|(_, s)| *s),
            Some(2),
            "device should report 2 overlap blocks"
        );
        let (_, host_hits) = wire
            .lower_tier
            .iter()
            .find(|(tier, _)| *tier == StorageTier::HostPinned)
            .expect("host-pinned tier should be present");
        assert_eq!(
            host_hits
                .hits
                .iter()
                .find(|(w, _)| *w == worker)
                .map(|(_, h)| *h),
            Some(1),
            "host-pinned should report 1 hit beyond device"
        );

        // Round-trip through the client conversion mirrors what RemoteIndexer does.
        let native: TieredMatchDetails = wire.into();
        assert_eq!(
            native.device.overlap_scores.scores.get(&worker).copied(),
            Some(2)
        );
        assert_eq!(
            native
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|d| d.hits.get(&worker).copied()),
            Some(1)
        );
    }

    /// `device_only=true` must skip the lower-tier walk: the response carries
    /// the device overlap but no per-tier entries, even when the underlying
    /// indexer holds host-pinned data.
    #[tokio::test]
    async fn query_engine_device_only_skips_lower_tiers() {
        let worker = WorkerWithDpRank::new(7, 0);
        let indexer = Indexer::Single {
            primary: KvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
            ),
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        };

        indexer
            .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        let Indexer::Single {
            primary,
            lower_tier,
            ..
        } = &indexer
        else {
            unreachable!()
        };
        let _ = primary.flush().await;
        for lt in lower_tier.all() {
            let _ = lt.dump_events().await.unwrap();
        }

        let bindings = Arc::new(RwLock::new(HashMap::from([("m".to_string(), indexer)])));
        let engine = ServedIndexerQueryEngine { bindings };
        let mut stream = engine
            .generate(SingleIn::new(IndexerQueryRequest {
                model_name: "m".to_string(),
                block_hashes: vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)],
                device_only: true,
                max_reusable_blocks: None,
            }))
            .await
            .unwrap();

        let Some(IndexerQueryResponse::TieredScores(wire)) =
            stream.next().await.map(IndexerQueryResponse::from)
        else {
            panic!("expected TieredScores response");
        };

        assert_eq!(
            wire.device
                .scores
                .iter()
                .find(|(w, _)| *w == worker)
                .map(|(_, s)| *s),
            Some(2),
            "device should still report 2 overlap blocks"
        );
        assert!(
            wire.lower_tier.is_empty(),
            "device_only=true must omit lower-tier entries, got {:?}",
            wire.lower_tier
        );
    }
}
