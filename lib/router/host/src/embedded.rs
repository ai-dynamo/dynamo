// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Embedded selection backend for the frontend `KvRouter`.
//!
//! The runtime-config watch feeds one selection partition's worker catalog.
//! Runtime ingress feeds the partition's index, and the frontend prepares overlap
//! and request constraints before scheduling directly on that partition. The
//! frontend retains transport, stream leases, and request-expiry ownership.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result};
use dynamo_admission::host::{QueueLimitKind, QueueRejection};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicyFactory;
use dynamo_kv_router::services::selection::{SelectionService, SelectionServiceBuilder};
use dynamo_router_protocol::identity::{DEFAULT_ROUTING_GROUP, RoutingPartitionId};
use dynamo_router_protocol::worker::DEFAULT_MAX_BATCHED_TOKENS;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_scheduler::host::{
    CatalogReconciler, DEFAULT_MODEL_NAME, HostCache, HostHints, HostLoad, HostReplication,
    HostTelemetry, KvEventIngress, KvIndexSource, NonMaxOverlapSelectionObserver,
    OverloadedWorkerProvider, PrefillLoadEstimator, RejectThresholdsProvider, SelectionHost,
    SelectionOperation, SelectionOutcome, SelectionPartition, SelectionRun, SelectionScheduler,
    WorkerAvailabilityProvider, WorkerCatalogSource, WorkerConfigLike, WorkerRequest,
};
use dynamo_slot_tracker::host::{LocalWorkerLoad, ReplicaWorkerPolicy};
use tokio_util::sync::CancellationToken;

use crate::metrics::{
    ActiveSequenceIngressMetrics, ROUTER_QUEUE_METRICS, RouterQueueMetricHandles,
    RouterRequestMetrics,
};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_state_sync::metrics::{RegistrationAvailabilityProvider, WORKER_LOAD_METRICS};
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;

/// Inputs the embedded backend needs from the router at construction.
pub(crate) struct EmbeddedSelectionArgs {
    pub kv_router_config: KvRouterConfig,
    pub worker_role: Option<WorkerType>,
    pub metric_worker_type: &'static str,
    pub model_name: Option<String>,
    pub block_size: u32,
    pub lookahead_tokens: u32,
    pub prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    pub overloaded_worker_provider: OverloadedWorkerProvider,
    /// Live busy thresholds the queue applies at selection.
    pub reject_thresholds: Option<RejectThresholdsProvider>,
    pub available_worker_provider: WorkerAvailabilityProvider,
    pub registration_availability_provider: RegistrationAvailabilityProvider,
    pub shared_cache: Option<Arc<dyn dynamo_scheduler::host::SharedKvCache>>,
    /// Builds and feeds the router's index from the runtime; the partition
    /// takes its index from it.
    pub ingress: Arc<dyn KvEventIngress>,
    /// Scheduler-owned load snapshots for the worker monitor's overload
    /// detection.
    pub scheduler_load: dynamo_state_sync::load::SchedulerLoadSender,
    /// Endpoint whose event plane carries replica sync when
    /// `router_replica_sync` is set.
    pub endpoint: dynamo_runtime::component::Endpoint,
    /// This router replica's id (ignored on receipt of its own events).
    pub router_id: u64,
    /// Builds the partition's worker-selection policy (see
    /// `SelectionPolicySource::resolve`).
    pub policy_factory: WorkerSelectionPolicyFactory,
    /// The partition's hint policies, resolved from router configuration.
    pub hint_policies: dynamo_kv_router::plugins::host::HintPolicyFactory,
}

fn record_queue_rejection(
    per_class: &[RouterQueueMetricHandles],
    indices: &HashMap<String, usize>,
    rejection: &QueueRejection,
) {
    let Some(handles) = indices
        .get(&rejection.policy_class)
        .and_then(|index| per_class.get(*index))
    else {
        return;
    };
    match rejection.limit_kind {
        QueueLimitKind::Requests => handles.request_limit_rejections.inc(),
        QueueLimitKind::RawIslTokens => handles.raw_isl_limit_rejections.inc(),
        QueueLimitKind::CachedTokens => handles.cached_token_limit_rejections.inc(),
    }
}

fn update_queue_metrics(
    per_class: &[RouterQueueMetricHandles],
    mut stats_for: impl FnMut(usize) -> Option<dynamo_scheduler::host::ClassQueueStats>,
) {
    for (class_index, handles) in per_class.iter().enumerate() {
        let Some(stats) = stats_for(class_index) else {
            debug_assert!(
                false,
                "missing queue counters for policy class {class_index}"
            );
            continue;
        };
        handles.update_admission(
            stats.received_total,
            stats.rejected_due_time_passed_total,
            stats.rejected_queue_size_exceeded_total,
        );
        handles.pending_requests.set(stats.pending_count as i64);
        handles
            .pending_isl_tokens
            .set(stats.pending_isl_tokens as i64);
        handles
            .pending_cached_tokens
            .set(stats.pending_cached_tokens as i64);
    }
}

/// Refresh queue gauges on worker-config changes and at least once a minute.
fn spawn_queue_metrics_updater(
    partition: SelectionPartition,
    handles: Vec<RouterQueueMetricHandles>,
    cancellation_token: CancellationToken,
) {
    let mut queue_updates = partition.scheduler().subscribe_queue_updates();
    tokio::spawn(async move {
        let period = Duration::from_secs(60);
        let mut recheck = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        loop {
            update_queue_metrics(&handles, |index| {
                partition.scheduler().class_queue_stats(index)
            });
            tokio::select! {
                _ = cancellation_token.cancelled() => break,
                changed = queue_updates.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                _ = recheck.tick() => {}
            }
        }
    });
}

fn non_max_overlap_observer(worker_type: &'static str) -> NonMaxOverlapSelectionObserver {
    Arc::new(move |request_id, selection| {
        let overlap_blocks_lost = selection.overlap_blocks_lost();
        if let Some(metrics) = RouterRequestMetrics::get() {
            metrics.observe_non_max_overlap_selection(worker_type, overlap_blocks_lost);
        }
        tracing::debug!(
            request_id,
            worker_type,
            selected_worker_id = selection.selected_worker.worker_id,
            selected_dp_rank = selection.selected_worker.dp_rank,
            selected_overlap_blocks = selection.selected_overlap_blocks,
            highest_overlap_worker_id = selection.highest_overlap_worker.worker_id,
            highest_overlap_dp_rank = selection.highest_overlap_worker.dp_rank,
            highest_overlap_blocks = selection.highest_overlap_blocks,
            overlap_blocks_lost,
            "Router selected a worker with lower KV cache overlap"
        );
    })
}

/// The partition an embedded router serves: `model_name` (or the default) in
/// the default routing group. The prepared policy probes the same key, so the
/// instance it inspected is the one this partition receives.
pub(crate) fn embedded_partition_key(model_name: Option<&str>) -> RoutingPartitionId {
    RoutingPartitionId::new(
        model_name.unwrap_or(DEFAULT_MODEL_NAME),
        DEFAULT_ROUTING_GROUP,
    )
}

/// One `SelectionService` partition driven directly by the router.
pub(crate) struct EmbeddedSelection {
    #[cfg(feature = "redis-admission")]
    pub(crate) redis: Option<dynamo_scheduler::host::RedisAdmission>,
    /// Keeps the service (listeners, sweep, replica sync) alive for as long as
    /// the router holds the partition.
    service: Arc<SelectionService>,
    _worker_registration: Arc<dynamo_state_sync::metrics::RouterWorkerRegistration>,
    partition: SelectionPartition,
    affinity: OnceLock<crate::session_affinity::AffinityCoordinator>,
    worker_type: &'static str,
    /// Queue gauges and rejection counters per policy class, index-aligned with
    /// the scheduler's `class_queue_stats`.
    queue_metrics: Vec<RouterQueueMetricHandles>,
    queue_metric_indices: HashMap<String, usize>,
}

/// Bridges the partition's scheduler load snapshots to the router's
/// `SchedulerLoadSender`, which feeds `KvWorkerMonitor`, and its per-worker
/// load to the frontend gauges.
struct SenderLoadSink {
    sender: dynamo_state_sync::load::SchedulerLoadSender,
    worker_type: &'static str,
}

impl dynamo_scheduler::host::SchedulerLoadSink for SenderLoadSink {
    fn publish(&self, snapshot: dynamo_slot_tracker::host::SchedulerLoadSnapshot) {
        self.sender.publish(snapshot);
    }

    fn publish_batch(&self, snapshots: Vec<dynamo_slot_tracker::host::SchedulerLoadSnapshot>) {
        self.sender.publish_batch(snapshots);
    }

    fn observe_local_load(&self, worker: &WorkerWithDpRank, load: LocalWorkerLoad) {
        WORKER_LOAD_METRICS.observe(worker.worker_id, worker.dp_rank, self.worker_type, load);
    }
}

impl EmbeddedSelection {
    /// Returns the partition's inbound replica ingress, not yet running. The
    /// caller starts it only after the lease manager it passed as
    /// `request_leases` has its scheduler set, so no lifecycle event reaches
    /// the manager before it can release the booking.
    pub(crate) async fn start(
        args: EmbeddedSelectionArgs,
        workers_with_configs: RuntimeConfigWatch,
        request_leases: Option<Arc<dyn dynamo_slot_tracker::host::ReplicaRequestLeaseObserver>>,
        cancellation_token: CancellationToken,
    ) -> Result<(Self, dynamo_state_sync::sequence::ReplicaIngress)> {
        let worker_registration =
            dynamo_state_sync::metrics::RouterWorkerStatusMetrics::from_component(
                args.endpoint.component(),
            )
            .watch_workers(
                workers_with_configs.clone(),
                args.metric_worker_type,
                cancellation_token.clone(),
                Some(args.registration_availability_provider),
            );
        let worker_type = args.worker_role.unwrap_or(WorkerType::Aggregated);
        let key = embedded_partition_key(args.model_name.as_deref());

        // Replica sync rides the runtime event plane. Worker-origin completion
        // marks are consumed even when router-to-router replica sync is
        // disabled; only publishing is gated.
        let (mut channels, replica_ingress) = dynamo_state_sync::sequence::host_replica_channels(
            &args.endpoint,
            args.router_id,
            args.kv_router_config.router_replica_sync,
            cancellation_token.child_token(),
        )
        .await
        .context("start replica sync for the embedded selection partition")?;
        channels.ingress_observer = Some(Arc::new(
            ActiveSequenceIngressMetrics::from_component(args.endpoint.component()).handles(
                &key.model_name,
                &key.routing_group,
                args.metric_worker_type,
            ),
        ));
        #[cfg(feature = "redis-admission")]
        let redis = {
            let delay = std::env::var("DYN_DEMO_HOP_MS")
                .unwrap_or_else(|_| "0".into())
                .parse::<u64>()?;
            if delay > 0
                && let Some(tx) = channels.outbound.take()
            {
                use futures::StreamExt;
                let (egress, mut rx) = tokio::sync::mpsc::channel(4096);
                channels.outbound = Some(egress);
                let cancel = cancellation_token.child_token();
                tokio::spawn(async move {
                    let mut ordered = futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
                        .map(move |event| async move {
                            tokio::time::sleep(Duration::from_millis(delay)).await;
                            event
                        })
                        .buffered(4096);
                    loop {
                        let event = tokio::select! {
                            _ = cancel.cancelled() => break,
                            event = ordered.next() => event,
                        };
                        let Some(event) = event else { break };
                        if tx.send(event).await.is_err() {
                            break;
                        }
                    }
                });
            }
            if let Ok(url) = std::env::var("DYN_ROUTER_REDIS_URL") {
                anyhow::ensure!(
                    worker_type == WorkerType::Aggregated
                        && !args.kv_router_config.router_replica_sync,
                    "Redis admission needs aggregated workers with peer sync disabled"
                );
                let namespace = std::env::var("DYN_ROUTER_REDIS_NAMESPACE")?;
                let cap = std::env::var("DYN_ROUTER_REDIS_BLOCKS")?.parse::<usize>()?;
                anyhow::ensure!(
                    !namespace.is_empty() && cap > 0,
                    "A namespace and positive booking limit are required"
                );
                let host_weight = args.kv_router_config.host_cache_hit_weight;
                let picker = Arc::new(
                    move |rows: &[dynamo_scheduler::host::RedisCandidate], blocks: usize| {
                        let counts: Vec<_> =
                            rows.iter().map(|row| row.active_requests as u64).collect();
                        dynamo_router_policies::select_two_tier_default(
                            &counts,
                            blocks as u64,
                            |i| {
                                rows[i].device_blocks as f64
                                    + host_weight * rows[i].host_blocks as f64
                            },
                        )
                    },
                );
                Some(
                    dynamo_scheduler::host::RedisAdmission::new(
                        &url,
                        &format!("{namespace}:{}", key.model_name),
                        delay,
                        cap,
                        picker,
                    )
                    .await?,
                )
            } else {
                None
            }
        };
        let slot = std::sync::Mutex::new(Some(channels));
        let replica_sync: Option<dynamo_scheduler::host::HostReplicaSyncFactory> =
            Some(Arc::new(move |_partition| {
                slot.lock().ok().and_then(|mut s| s.take())
            }));

        // The registry is only consulted when no factory is set; `policy_factory`
        // always is, so the builder never reads it.
        let service = SelectionServiceBuilder::new(
            args.kv_router_config.clone(),
            worker_type,
            RouterPluginRegistry::default(),
        )
        .worker_selection_policy_factory(args.policy_factory)
        .host_manages_request_lifecycle()
        .indexer_threads(1)
        .host(SelectionHost {
            load: HostLoad {
                prefill_estimator: args.prefill_load_estimator,
                overloaded_workers: Some(args.overloaded_worker_provider),
                available_workers: Some(args.available_worker_provider),
                reject_thresholds: args.reject_thresholds,
            },
            cache: HostCache {
                shared: args.shared_cache,
                index: KvIndexSource::Owned(args.ingress),
            },
            telemetry: HostTelemetry {
                scheduler_load: Some(Arc::new(SenderLoadSink {
                    sender: args.scheduler_load,
                    worker_type: args.metric_worker_type,
                })),
            },
            replication: HostReplication {
                channels: replica_sync,
                request_leases,
                replica_worker_policy: ReplicaWorkerPolicy::LazyRegister,
            },
            hints: HostHints {
                policies: Some(args.hint_policies),
            },
        })
        .build()
        .await
        .context("failed to start embedded selection service")?;
        let service = Arc::new(service);
        let partition = service
            .core()
            .ensure_partition(key.clone(), args.block_size, args.lookahead_tokens)
            .context("failed to create embedded selection partition")?;
        if let Some(spec) = dynamo_telemetry::request_trace::router_selection_spec()
            && !partition.scheduler().set_selection_trace(spec)
        {
            anyhow::bail!("selection trace spec is already installed");
        }

        // Same profile the partition scheduler resolved, so class indices align.
        let profile = args
            .kv_router_config
            .policy_profile(Some(&key.model_name))
            .context("failed to resolve the embedded selection policy profile")?;
        let queue_metrics: Vec<_> = profile
            .classes()
            .iter()
            .map(|class| {
                ROUTER_QUEUE_METRICS.handles(&key.model_name, args.metric_worker_type, &class.name)
            })
            .collect();
        let queue_metric_indices = profile
            .classes()
            .iter()
            .enumerate()
            .map(|(index, class)| (class.name.clone(), index))
            .collect();
        spawn_queue_metrics_updater(
            partition.clone(),
            queue_metrics.clone(),
            cancellation_token.child_token(),
        );
        if worker_type == WorkerType::Prefill
            && !partition
                .scheduler()
                .set_non_max_overlap_selection_observer(non_max_overlap_observer(
                    args.metric_worker_type,
                ))
        {
            anyhow::bail!("non-max-overlap observer is already installed");
        }

        let mut source = RuntimeDiscoverySource {
            watch: workers_with_configs,
            key,
            block_size: args.block_size,
            lookahead_tokens: args.lookahead_tokens,
            primed: false,
        };
        let mut reconciler = CatalogReconciler::new(Arc::clone(service.core()));
        // The current membership is in the catalog before the router serves.
        if let Some(snapshot) = source.next_snapshot().await
            && let Err(error) = reconciler.apply(&snapshot).await
        {
            tracing::warn!(%error, "embedded selection: initial membership reconcile failed");
        }
        tokio::spawn(reconciler.run(source, cancellation_token.child_token()));
        crate::scheduler_load::start_scheduler_load_publisher(
            &args.endpoint,
            Arc::clone(&service),
            args.kv_router_config.router_replica_sync,
            cancellation_token.child_token(),
        );

        tracing::info!(
            worker_type = %worker_type,
            "KvRouter scheduling on embedded selection partition"
        );
        Ok((
            Self {
                #[cfg(feature = "redis-admission")]
                redis,
                service,
                _worker_registration: worker_registration,
                partition,
                affinity: OnceLock::new(),
                worker_type: args.metric_worker_type,
                queue_metrics,
                queue_metric_indices,
            },
            replica_ingress,
        ))
    }

    fn observe_queue(&self, rejection: Option<&QueueRejection>) {
        if let Some(rejection) = rejection {
            record_queue_rejection(&self.queue_metrics, &self.queue_metric_indices, rejection);
        }
        update_queue_metrics(&self.queue_metrics, |index| {
            self.partition.scheduler().class_queue_stats(index)
        });
    }

    pub(crate) fn affinity_coordinator(
        &self,
        ttl: Duration,
        mode: crate::session_affinity::SessionAffinityMode,
    ) -> Result<crate::session_affinity::AffinityCoordinator> {
        let table = self
            .partition
            .session_affinity(crate::session_affinity::affinity_config(ttl, mode)?)?;
        Ok(self
            .affinity
            .get_or_init(|| crate::session_affinity::AffinityCoordinator::wrap(table))
            .clone())
    }

    #[cfg(feature = "redis-admission")]
    pub(crate) fn core(&self) -> &dynamo_scheduler::host::SelectionCore {
        self.service.core()
    }

    pub(crate) fn partition_key(&self) -> &RoutingPartitionId {
        self.partition.key()
    }

    pub(crate) async fn run_selection_with_refresh(
        &self,
        operation: SelectionOperation<'_>,
        allow_cache_credit: bool,
        refresh: Option<dynamo_scheduler::host::RequestEligibilityRefresh>,
    ) -> SelectionRun {
        // Keep the selection state out of the frontend's nested request future.
        let run = Box::pin(self.service.core().run_selection_with_refresh(
            operation,
            allow_cache_credit,
            refresh,
        ))
        .await;
        self.observe_queue(match &run.result {
            Ok(SelectionOutcome::QueueRejected { rejection }) => Some(rejection),
            _ => None,
        });
        run
    }

    pub(crate) fn worker_type(&self) -> &'static str {
        self.worker_type
    }

    /// The partition's scheduler, for bookings and load queries.
    pub(crate) fn scheduler(&self) -> &SelectionScheduler {
        self.partition.scheduler()
    }
}

/// The runtime-config watch as worker membership for the partition.
struct RuntimeDiscoverySource {
    watch: RuntimeConfigWatch,
    key: RoutingPartitionId,
    block_size: u32,
    lookahead_tokens: u32,
    primed: bool,
}

#[async_trait::async_trait]
impl WorkerCatalogSource for RuntimeDiscoverySource {
    async fn next_snapshot(&mut self) -> Option<Vec<WorkerRequest>> {
        if self.primed {
            self.watch.changed().await.ok()?;
        }
        self.primed = true;
        let snapshot = self
            .watch
            .borrow_and_update()
            .iter()
            .map(|(worker_id, config)| {
                worker_request_from_runtime_config(
                    *worker_id,
                    config,
                    &self.key,
                    self.block_size,
                    self.lookahead_tokens,
                )
            })
            .collect();
        Some(snapshot)
    }
}

/// Build the catalog record for a discovered worker. The endpoint is a
/// placeholder: dispatch stays on the router's request transport, keyed by
/// worker id.
pub(crate) fn worker_request_from_runtime_config(
    worker_id: WorkerId,
    config: &ModelRuntimeConfig,
    key: &RoutingPartitionId,
    block_size: u32,
    lookahead_tokens: u32,
) -> WorkerRequest {
    let dp_start = config.data_parallel_start_rank();
    let dp_size = config.data_parallel_size();
    let mut router_hint_worker_type = None;
    let mut router_hint_source_control_endpoints = HashMap::new();
    for dp_rank in dp_start..dp_start.saturating_add(dp_size) {
        if let Some(metadata) = config.kv_hint_transfer_metadata_for_dp_rank(dp_rank) {
            router_hint_worker_type.get_or_insert_with(|| metadata.worker_type.to_string());
            if let Some(endpoint) = metadata.source_control_endpoint {
                router_hint_source_control_endpoints.insert(dp_rank, endpoint.to_string());
            }
        }
    }
    // An engine the frontend dials directly names its own KV-event publishers,
    // which the ZMQ ingress subscribes to per rank.
    let kv_events_endpoints: HashMap<u32, String> = config
        .runtime_data
        .get(dynamo_model_card::local_model::runtime_config::DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY)
        .and_then(serde_json::Value::as_object)
        .map(|endpoints| {
            endpoints
                .iter()
                .filter_map(|(rank, endpoint)| {
                    Some((rank.parse().ok()?, endpoint.as_str()?.to_string()))
                })
                .collect()
        })
        .unwrap_or_default();
    let idempotent_stores = config
        .runtime_data
        .get(dynamo_model_card::local_model::runtime_config::DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY)
        .and_then(serde_json::Value::as_bool);
    WorkerRequest {
        worker_id,
        model_name: key.model_name.clone(),
        routing_group: key.routing_group.clone(),
        endpoint: Some(format!("dyn://{worker_id}")),
        kv_events_endpoints,
        idempotent_stores,
        block_size: Some(block_size),
        data_parallel_start_rank: Some(dp_start),
        data_parallel_size: Some(dp_size),
        // Default unreported capacity so the catalog's queueing gate does not
        // mark the worker Incomplete; the scheduler applies the same fallback.
        max_num_batched_tokens: Some(
            config
                .max_num_batched_tokens
                .unwrap_or(DEFAULT_MAX_BATCHED_TOKENS),
        ),
        total_kv_blocks: config.total_kv_blocks,
        max_num_seqs: config.max_num_seqs,
        cache_owner_capacity_blocks: config.cache_owner_capacity_blocks,
        stable_routing_id: config.stable_routing_id.clone(),
        lookahead_tokens: Some(lookahead_tokens),
        taints: config.taints().clone(),
        topology_domains: config.topology_domains.clone(),
        kv_transfer_domain: config.kv_transfer_domain.clone(),
        kv_transfer_enforcement: config.kv_transfer_enforcement,
        kv_transfer_preferred_weight: config.kv_transfer_preferred_weight,
        router_hint_native_ids_worker_type: if config.router_hint_requires_native_block_ids() {
            router_hint_worker_type.take()
        } else {
            None
        },
        router_hint_worker_type,
        router_hint_source_control_endpoints,
        kv_event_source_mode: config.kv_event_source_mode.clone(),
        ..WorkerRequest::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_scheduler::host::SchedulerLoadSink;

    #[test]
    fn queue_metrics_are_updated_by_class_index() {
        let handles = ["latency", "bulk"]
            .map(|class| ROUTER_QUEUE_METRICS.handles("index-test", "decode", class));
        let stats = [
            dynamo_scheduler::host::ClassQueueStats {
                received_total: 10,
                rejected_due_time_passed_total: 1,
                rejected_queue_size_exceeded_total: 4,
                pending_count: 2,
                pending_isl_tokens: 128,
                pending_cached_tokens: 64,
            },
            dynamo_scheduler::host::ClassQueueStats {
                received_total: 20,
                rejected_due_time_passed_total: 3,
                rejected_queue_size_exceeded_total: 0,
                pending_count: 3,
                pending_isl_tokens: 384,
                pending_cached_tokens: 192,
            },
        ];

        update_queue_metrics(&handles, |index| stats.get(index).copied());
        update_queue_metrics(&handles, |index| stats.get(index).copied());
        for (handles, stats) in handles.iter().zip(stats) {
            assert_eq!(handles.received_total.get(), stats.received_total);
            assert_eq!(
                handles.rejected_due_time_passed_total.get(),
                stats.rejected_due_time_passed_total
            );
            assert_eq!(
                handles.rejected_queue_size_exceeded_total.get(),
                stats.rejected_queue_size_exceeded_total
            );
            assert_eq!(handles.pending_requests.get(), stats.pending_count as i64);
            assert_eq!(
                handles.pending_isl_tokens.get(),
                stats.pending_isl_tokens as i64
            );
            assert_eq!(
                handles.pending_cached_tokens.get(),
                stats.pending_cached_tokens as i64
            );
        }
    }

    #[test]
    fn worker_request_mirrors_runtime_config() {
        let mut config = ModelRuntimeConfig {
            data_parallel_start_rank: 2,
            data_parallel_size: 2,
            max_num_batched_tokens: Some(8192),
            total_kv_blocks: Some(4096),
            max_num_seqs: Some(128),
            cache_owner_capacity_blocks: Some(1024),
            stable_routing_id: Some("worker-0".to_string()),
            ..ModelRuntimeConfig::default()
        };
        config.taints.insert("gpu=h100".to_string());
        config.runtime_data.insert(
            dynamo_kv_hints::KV_HINT_TRANSFER_CAPABILITY_KEY.to_string(),
            serde_json::Value::Bool(true),
        );
        config.runtime_data.insert(
            dynamo_kv_hints::KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY.to_string(),
            serde_json::Value::String("decode".to_string()),
        );
        config.runtime_data.insert(
            dynamo_kv_hints::KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY.to_string(),
            serde_json::json!({"2": "tcp://w:9002", "3": "tcp://w:9003"}),
        );
        let key = RoutingPartitionId::new("model", DEFAULT_ROUTING_GROUP);
        let request = worker_request_from_runtime_config(7, &config, &key, 16, 0);
        assert_eq!(request.worker_id, 7);
        assert_eq!(request.model_name, "model");
        assert_eq!(request.endpoint.as_deref(), Some("dyn://7"));
        assert_eq!(request.block_size, Some(16));
        assert_eq!(request.data_parallel_start_rank, Some(2));
        assert_eq!(request.data_parallel_size, Some(2));
        assert_eq!(request.max_num_batched_tokens, Some(8192));
        assert_eq!(request.total_kv_blocks, Some(4096));
        assert_eq!(request.max_num_seqs, Some(128));
        assert_eq!(request.cache_owner_capacity_blocks, Some(1024));
        assert_eq!(request.stable_routing_id.as_deref(), Some("worker-0"));
        assert!(request.taints.contains("gpu=h100"));
        assert_eq!(request.router_hint_worker_type.as_deref(), Some("decode"));
        assert_eq!(
            request.router_hint_source_control_endpoints,
            HashMap::from([
                (2, "tcp://w:9002".to_string()),
                (3, "tcp://w:9003".to_string())
            ])
        );
    }

    #[test]
    fn worker_request_defaults_unreported_capacity() {
        let key = RoutingPartitionId::new("model", DEFAULT_ROUTING_GROUP);
        let request =
            worker_request_from_runtime_config(7, &ModelRuntimeConfig::default(), &key, 16, 0);
        assert_eq!(
            request.max_num_batched_tokens,
            Some(DEFAULT_MAX_BATCHED_TOKENS)
        );
    }

    #[test]
    fn direct_kv_publishers_reach_the_catalog_record() {
        let key = RoutingPartitionId::new("model", DEFAULT_ROUTING_GROUP);
        let mut config = ModelRuntimeConfig {
            data_parallel_size: 2,
            ..ModelRuntimeConfig::default()
        };
        config.runtime_data.insert(
            dynamo_model_card::local_model::runtime_config::DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY
                .to_string(),
            serde_json::json!({"0": "tcp://engine:5557", "1": "tcp://engine:5558"}),
        );
        let request = worker_request_from_runtime_config(7, &config, &key, 16, 0);
        assert_eq!(
            request.kv_events_endpoints,
            HashMap::from([
                (0, "tcp://engine:5557".to_string()),
                (1, "tcp://engine:5558".to_string())
            ])
        );
        // Unsaid, the listener counts a remove per store.
        assert_eq!(request.idempotent_stores, None);

        config.runtime_data.insert(
            dynamo_model_card::local_model::runtime_config::DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY
                .to_string(),
            true.into(),
        );
        let request = worker_request_from_runtime_config(7, &config, &key, 16, 0);
        assert_eq!(request.idempotent_stores, Some(true));
    }

    #[test]
    fn local_load_observation_sets_worker_gauges() {
        let sink = SenderLoadSink {
            sender: dynamo_state_sync::load::SchedulerLoadSender::disabled(CancellationToken::new()),
            worker_type: "decode",
        };
        sink.observe_local_load(
            &WorkerWithDpRank::new(3, 1),
            LocalWorkerLoad {
                active_blocks: 5,
                active_tokens: 7,
                active_requests: 4,
                prefill_requests: 1,
            },
        );
        let m = &*WORKER_LOAD_METRICS;
        let labels = ["3", "1", "decode"];
        let requests = |phase| {
            m.active_requests
                .with_label_values(&["3", "1", "decode", phase])
                .get()
        };
        assert_eq!(m.active_decode_blocks.with_label_values(&labels).get(), 5);
        assert_eq!(m.active_prefill_tokens.with_label_values(&labels).get(), 7);
        assert_eq!((requests("prefill"), requests("decode")), (1, 3));
        m.remove(3, 1, "decode");
    }

    #[test]
    fn queue_rejections_count_against_their_policy_class() {
        let per_class = vec![
            ROUTER_QUEUE_METRICS.handles("m-reject", "decode", "interactive"),
            ROUTER_QUEUE_METRICS.handles("m-reject", "decode", "batch"),
        ];
        let indices = HashMap::from([("interactive".to_string(), 0), ("batch".to_string(), 1)]);
        record_queue_rejection(
            &per_class,
            &indices,
            &QueueRejection {
                policy_class: "batch".to_string(),
                limit_kind: QueueLimitKind::RawIslTokens,
                current: 9,
                limit: 8,
            },
        );
        assert_eq!(per_class[1].raw_isl_limit_rejections.get(), 1);
        assert_eq!(per_class[0].raw_isl_limit_rejections.get(), 0);
        assert_eq!(per_class[1].request_limit_rejections.get(), 0);
    }
}
