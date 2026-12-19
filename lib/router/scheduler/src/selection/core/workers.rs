// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker membership: catalog upserts, patches and deletes, partition
//! creation, indexer registration and scheduler config publication.

use std::collections::HashSet;

use super::reservations::{ReservationIndexObserver, spawn_reservation_index_sweep};
use super::*;
use crate::hint_policy::RoleHintPolicies;
use crate::kv_hints::hint_capable_partition;
use crate::resolve::resolve_role;
use crate::selector::WorkerCapacityExt;
use dynamo_kv_indexer::Indexer;
use dynamo_kv_indexer::ResidentBlockCountsHandle;
use dynamo_router_data_layer::{DataLayerWriter, WorkerLoadTotals};
use dynamo_router_protocol::worker::WorkerCapacity;
use dynamo_slot_tracker::MAX_DATA_PARALLEL_RANKS_PER_WORKER;
use dynamo_worker_selection::WorkerSelectionPolicyContext;
use dynamo_worker_selection::host::{PoolStateLink, WorkerSelectionPolicyContextHostExt};

impl SelectionCore {
    pub async fn upsert_worker(
        &self,
        req: WorkerRequest,
    ) -> Result<WorkerCatalogRecord, SelectionError> {
        self.upsert_workers(vec![req])
            .await
            .pop()
            .expect("one result per request")
    }

    /// Upsert one membership snapshot under a single catalog lock, publishing
    /// each affected partition's scheduler config once after every record has
    /// committed. Results are positional; one failure does not block the rest.
    pub async fn upsert_workers(
        &self,
        requests: Vec<WorkerRequest>,
    ) -> Vec<Result<WorkerCatalogRecord, SelectionError>> {
        // Partition policy factories may construct independently. Only committing
        // membership and reconciling ingress needs the catalog mutation lock.
        let prepared: Vec<Result<WorkerCatalogRecord, SelectionError>> = requests
            .into_iter()
            .map(|req| {
                self.ensure_running()?;
                #[cfg(test)]
                if self.fail_upsert_for.lock().contains(&req.worker_id) {
                    return Err(SelectionError::Internal(format!(
                        "test hook: upsert of worker {} fails",
                        req.worker_id
                    )));
                }
                let mut record = WorkerCatalogRecord::new(req);
                self.prepare_worker(&mut record)?;
                Ok(record)
            })
            .collect();
        let _update = self.catalog_updates.lock().await;
        let mut affected: HashSet<RoutingPartitionId> = HashSet::new();
        let mut results = Vec::with_capacity(prepared.len());
        for record in prepared {
            let result = match (record, self.ensure_running()) {
                (Ok(record), Ok(())) => {
                    let previous = self.catalog.get(record.worker_id);
                    self.reconcile_worker(record, previous, Some(&mut affected))
                        .await
                }
                (Err(error), _) | (_, Err(error)) => Err(error),
            };
            results.push(result);
        }
        for key in &affected {
            self.publish_scheduler_config(key);
        }
        results
    }

    pub async fn patch_worker(
        &self,
        worker_id: WorkerId,
        patch: WorkerPatchRequest,
    ) -> Result<WorkerCatalogRecord, SelectionError> {
        let _update = self.catalog_updates.lock().await;
        self.ensure_running()?;
        let previous = self
            .catalog
            .get(worker_id)
            .ok_or_else(|| SelectionError::NotFound(format!("worker {worker_id} not found")))?;
        let mut record = previous.clone();
        record.apply_patch(patch);
        self.prepare_worker(&mut record)?;
        self.reconcile_worker(record, Some(previous), None).await
    }

    pub async fn delete_worker(
        &self,
        worker_id: WorkerId,
    ) -> Result<WorkerCatalogRecord, SelectionError> {
        let _update = self.catalog_updates.lock().await;
        let Some(previous) = self.catalog.get(worker_id) else {
            return Err(SelectionError::NotFound(format!(
                "worker {worker_id} not found"
            )));
        };
        let key = previous.key();
        self.catalog
            .set_lifecycle(worker_id, WorkerLifecycle::Draining, Vec::new());
        self.publish_scheduler_config(&key);
        self.cleanup_indexer_registration(&previous).await;
        let record = self
            .catalog
            .set_lifecycle(worker_id, WorkerLifecycle::Unschedulable, Vec::new())
            .ok_or_else(|| SelectionError::NotFound(format!("worker {worker_id} not found")))?;
        self.publish_scheduler_config(&key);
        // Departed workers do not linger: every reader treats a missing record
        // like an unschedulable one, and the catalog stays bounded by live ids.
        self.catalog.remove(worker_id);
        Ok(record)
    }

    pub fn list_workers(
        &self,
        model_name: Option<&str>,
        routing_group: Option<&str>,
    ) -> Vec<WorkerCatalogRecord> {
        self.catalog.list(model_name, routing_group)
    }

    pub fn ready(&self) -> ReadyResponse {
        let schedulable_workers = self.catalog.schedulable_count();
        let workers = self.catalog.list(None, None);
        ReadyResponse {
            ready: !self.cancel_token.is_cancelled() && schedulable_workers > 0,
            schedulable_workers,
            workers,
        }
    }

    fn prepare_worker(&self, record: &mut WorkerCatalogRecord) -> Result<(), SelectionError> {
        if record.dp_start().checked_add(record.dp_size()).is_none() {
            return Err(SelectionError::BadRequest(
                "data parallel rank range overflows u32".to_string(),
            ));
        }
        // Reject before any per-rank work so an oversized range cannot allocate per rank.
        if record.dp_size() > MAX_DATA_PARALLEL_RANKS_PER_WORKER {
            return Err(SelectionError::BadRequest(format!(
                "data_parallel_size {} exceeds the maximum {MAX_DATA_PARALLEL_RANKS_PER_WORKER}",
                record.dp_size()
            )));
        }
        let queueing_enabled = self
            .config
            .queueing_enabled(Some(&record.model_name))
            .map_err(|error| SelectionError::BadRequest(error.to_string()))?;
        record.not_schedulable_reasons = record.missing_schedulable_metadata(queueing_enabled);
        if let Some(ingress) = self.ingress() {
            record
                .not_schedulable_reasons
                .extend(ingress.missing_metadata(record));
        }
        if record.not_schedulable_reasons.is_empty()
            && let Err(error) = self.ensure_entry(record)
        {
            record
                .not_schedulable_reasons
                .push(format!("reconciliation failed: {error}"));
        }

        Ok(())
    }

    /// Commit `record`. With `deferred`, the final publish for the record's
    /// partition is recorded there instead of sent, so a snapshot publishes
    /// once per partition. Two publishes stay immediate even then: the
    /// Draining publish on a partition move or loss of schedulability, which
    /// must precede the indexer cleanup that follows it, and the publish of a
    /// completed move, so the destination partition becomes routable before
    /// the rest of the batch (which may block in indexer cleanup) finishes.
    async fn reconcile_worker(
        &self,
        mut record: WorkerCatalogRecord,
        previous: Option<WorkerCatalogRecord>,
        deferred: Option<&mut HashSet<RoutingPartitionId>>,
    ) -> Result<WorkerCatalogRecord, SelectionError> {
        // A cancelled removal can leave a committed Draining record. Finish
        // withdrawing its indexer registration before reusing the worker ID.
        if let Some(old) = previous
            .as_ref()
            .filter(|old| old.lifecycle == WorkerLifecycle::Draining)
        {
            self.cleanup_indexer_registration(old).await;
        }
        let previous = previous.filter(|old| old.lifecycle == WorkerLifecycle::Schedulable);
        let moved_partition = previous
            .as_ref()
            .is_some_and(|old| old.key() != record.key());
        let previous = if let Some(old) = previous.as_ref()
            && (old.key() != record.key() || !record.not_schedulable_reasons.is_empty())
        {
            self.catalog
                .set_lifecycle(old.worker_id, WorkerLifecycle::Draining, Vec::new());
            self.publish_scheduler_config(&old.key());
            self.cleanup_indexer_registration(old).await;
            None
        } else {
            previous
        };

        if record.not_schedulable_reasons.is_empty()
            && let Some(ingress) = self.ingress()
            && let Err(error) = ingress.reconcile(previous.as_ref(), &record).await
        {
            self.cleanup_indexer_registration(&record).await;
            record
                .not_schedulable_reasons
                .push(format!("reconciliation failed: {error}"));
        }
        record.lifecycle = if record.not_schedulable_reasons.is_empty() {
            WorkerLifecycle::Schedulable
        } else {
            WorkerLifecycle::Incomplete
        };
        // Readers see only committed metadata. A valid capacity/topology update preserves
        // live bookings on ranks present in both the old and new snapshots.
        self.catalog.replace(record.clone());
        match deferred {
            Some(affected) if !moved_partition => {
                affected.insert(record.key());
            }
            _ => self.publish_scheduler_config(&record.key()),
        }
        Ok(record)
    }

    fn ensure_entry(
        &self,
        record: &WorkerCatalogRecord,
    ) -> Result<Arc<SelectionEntry>, SelectionError> {
        let block_size = record
            .block_size
            .ok_or_else(|| SelectionError::BadRequest("block_size is required".to_string()))?;
        self.ensure_entry_for(
            record.key(),
            block_size,
            record.lookahead_tokens.unwrap_or(0),
        )
    }

    /// Create the partition scheduler and indexer for `key` before any worker
    /// registers, so an embedding host can hold the scheduler handle from
    /// construction. Idempotent; a later worker with a different block size or
    /// eagle setting is rejected at reconciliation.
    pub fn ensure_partition(
        &self,
        key: RoutingPartitionId,
        block_size: u32,
        lookahead_tokens: u32,
    ) -> Result<SelectionPartition, SelectionError> {
        self.ensure_running()?;
        if block_size == 0 {
            return Err(SelectionError::BadRequest(
                "block_size must be greater than 0".to_string(),
            ));
        }
        self.ensure_entry_for(key, block_size, lookahead_tokens)
            .map(SelectionPartition)
    }

    fn ensure_entry_for(
        &self,
        key: RoutingPartitionId,
        block_size: u32,
        lookahead_tokens: u32,
    ) -> Result<Arc<SelectionEntry>, SelectionError> {
        self.reservation_sweep_started.get_or_init(|| {
            spawn_reservation_index_sweep(
                Arc::clone(&self.entries),
                Arc::clone(&self.reservation_index),
                self.cancel_token.child_token(),
            );
        });

        let entry_cell = { self.entries.read().get(&key).cloned() };
        let entry_cell = entry_cell.unwrap_or_else(|| {
            self.entries
                .write()
                .entry(key.clone())
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone()
        });
        let entry = entry_cell
            .get_or_try_init(|| -> Result<Arc<SelectionEntry>, SelectionError> {
                // Fail before starting tasks or opening the indexer: a failed init reruns on every
                // later upsert to this partition.
                let pool_state = PoolStateLink::new();
                let selector = (self.worker_selection_policy_factory)(
                    WorkerSelectionPolicyContext::new(
                        &self.config.selection,
                        self.worker_type,
                        key.as_ref(),
                    )
                    .with_pool_state(&pool_state),
                );
                // A host wrapper may have handed over the pool of a policy it built earlier.
                let (data_layer, policy_subscribed_pool_state) = pool_state.into_parts();
                // Checked per partition, since the factory may build a different policy for each.
                let inputs =
                    WorkerSelector::<SelectionWorkerConfig>::required_worker_inputs(&selector);
                if inputs.contains(WorkerInputs::RESIDENT_BLOCKS)
                    && !inputs.contains(WorkerInputs::CACHE)
                {
                    return Err(SelectionError::BadRequest(format!(
                        "RESIDENT_BLOCKS requires the worker-selection policy for {key} to declare WorkerInputs::CACHE"
                    )));
                }
                let profile = (self.config.profiles)(Some(&key.model_name))
                    .map_err(|error| SelectionError::BadRequest(error.to_string()))?;
                let (workers_tx, workers_rx) = watch::channel(HashMap::new());
                let host_replica = self
                    .host
                    .replication
                    .channels
                    .as_ref()
                    .and_then(|factory| factory(&key));
                let scoped_replica_sync = setup_scoped_replica_sync(
                    self.replica_config.as_ref(),
                    &key,
                    block_size,
                    host_replica,
                );
                // Instantiate and check the plugins before any partition task starts, so a
                // rejected configuration leaves nothing but the partition's index.
                let KvIndexSource::Owned(ingress) = &self.host.cache.index;
                let indexer = ingress.open(&self.index_registry, &key, block_size);
                let responsibilities = self.partition_responsibilities(
                    &key,
                    &selector,
                    indexer.supports_kv_transfer_chain_retention(),
                )?;
                let worker_label = self.worker_type.as_str();
                let slots = Arc::new(ActiveSequencesMultiWorker::new_with_options(
                    scoped_replica_sync
                        .publisher
                        .with_load_sink(self.host.telemetry.scheduler_load.clone()),
                    block_size as usize,
                    HashMap::new(),
                    scoped_replica_sync.enabled,
                    scoped_replica_sync.process_id,
                    worker_label,
                    SequenceTrackerOptions {
                        replica_worker_policy: self.host.replication.replica_worker_policy,
                        expiry_duration: self
                            .host
                            .replication
                            .request_leases
                            .is_none()
                            .then(active_request_expiry_duration),
                    },
                ));
                slots.set_replica_request_lease_observer(Arc::new(ReservationIndexObserver {
                    index: Arc::clone(&self.reservation_index),
                    partition: key.clone(),
                    host: self.host.replication.request_leases.clone(),
                }));
                let replica_inbox = scoped_replica_sync.channel.map(|(replica_tx, subscriber)| {
                    slots.start_replica_sync(subscriber, self.cancel_token.child_token());
                    ReplicaInbox::new(replica_tx)
                });
                if self.host.replication.request_leases.is_none() {
                    slots.start_periodic_force_expiry_across_all_workers(
                        self.cancel_token.child_token(),
                    );
                }

                let overlap_refresh = indexer.supports_overlap_refresh().then(|| {
                    Arc::new(TieredOverlapRefresher::new(
                        indexer.clone(),
                        CacheHitWeights::from(&self.config.selection),
                        block_size,
                    ))
                });
                let resident_blocks = track_resident_blocks(&key, inputs, &indexer);
                let sampler_slots = Arc::clone(&slots);
                let scheduler = LocalScheduler::new(
                    slots,
                    workers_rx,
                    profile,
                    block_size,
                    selector,
                    self.host.load.prefill_estimator.clone(),
                    overlap_refresh,
                    // Standalone selection has no router Client snapshot, so
                    // these stay `None` unless an embedding host injects them.
                    self.host.load.overloaded_workers.clone(),
                    self.host.load.available_workers.clone(),
                    self.host.load.reject_thresholds.clone(),
                    self.config.queue_recheck_interval,
                    self.config.track_prefill_tokens,
                    self.cancel_token.child_token(),
                    worker_label,
                    true,
                );
                if let Some(counts) = resident_blocks {
                    scheduler.set_resident_block_counts(counts);
                }
                let needs_worker_metrics = inputs.contains(WorkerInputs::WORKER_METRICS);
                if needs_worker_metrics {
                    scheduler.set_pool_state(data_layer.subscribe());
                }
                // Nobody reads the pool of a policy that neither declared the input nor took
                // the handle, so such a partition keeps it empty and starts no sampler.
                let pool_state_consumer = policy_subscribed_pool_state || needs_worker_metrics;
                if pool_state_consumer {
                    spawn_pool_state_sampler(
                        data_layer.clone(),
                        // Rows read custom metrics only; loads reach a policy through its handle.
                        policy_subscribed_pool_state.then_some(sampler_slots),
                        self.cancel_token.child_token(),
                    );
                }
                Ok(Arc::new(SelectionEntry {
                    key: key.clone(),
                    block_size,
                    lookahead_tokens,
                    indexer,
                    workers_tx,
                    hint_capable_workers: AtomicBool::new(false),
                    responsibilities,
                    copy_sources_warning: std::sync::Once::new(),
                    scheduler,
                    data_layer,
                    pool_state_consumer,
                    replica_inbox,
                    affinity: OnceCell::new(),
                    replica_config: self.replica_config.clone(),
                    affinity_replication: self.session_binding_sink(&key),
                }))
            })?
            .clone();
        if entry.block_size != block_size {
            return Err(SelectionError::Conflict(format!(
                "block_size mismatch for {key}: existing={} requested={block_size}",
                entry.block_size
            )));
        }
        if entry.lookahead_tokens != lookahead_tokens {
            return Err(SelectionError::Conflict(format!(
                "lookahead_tokens mismatch for {key}: existing={} requested={lookahead_tokens}",
                entry.lookahead_tokens
            )));
        }
        if let Some(config) = self.session_affinity {
            entry.session_affinity(config)?;
        }
        Ok(entry)
    }

    /// The ingress feeding core-owned indexes, when this core listens for KV events.
    fn ingress(&self) -> Option<&dyn KvEventIngress> {
        let KvIndexSource::Owned(ingress) = &self.host.cache.index;
        self.listens_for_kv_events.then_some(ingress.as_ref())
    }

    async fn cleanup_indexer_registration(&self, record: &WorkerCatalogRecord) {
        let KvIndexSource::Owned(ingress) = &self.host.cache.index;
        ingress.detach(record).await;
    }

    /// Construct this partition's hint policies and resolve its role's responsibilities with its
    /// worker-selection policy.
    fn partition_responsibilities(
        &self,
        key: &RoutingPartitionId,
        selector: &WorkerSelectionPolicy,
        kv_chain_retention: bool,
    ) -> Result<RouterResponsibilities, SelectionError> {
        let hint_policies = match &self.host.hints.policies {
            Some(factory) => {
                factory.instances(&self.config.selection, self.worker_type, key.as_ref())
            }
            None => RoleHintPolicies::none(),
        };
        resolve_role(
            self.worker_type,
            selector,
            hint_policies,
            kv_chain_retention,
        )
        .map_err(|error| SelectionError::Internal(error.to_string()))
    }

    pub(super) fn publish_scheduler_config(&self, key: &RoutingPartitionId) {
        let Some(entry) = self.entry(key) else {
            return;
        };
        let workers = self.catalog.scheduler_configs_for_key(key);
        // Selections read this per request instead of scanning the map.
        entry
            .hint_capable_workers
            .store(hint_capable_partition(&workers), Ordering::Relaxed);
        // Lifecycle transitions between non-schedulable states publish the same
        // map; skipping them saves the scheduler a wake and a full map clone.
        let modified = entry.workers_tx.send_if_modified(|current| {
            if *current == workers {
                false
            } else {
                *current = workers;
                true
            }
        });
        if modified {
            if entry.pool_state_consumer {
                let workers = entry.workers_tx.borrow();
                let mut ranks = Vec::with_capacity(workers.len());
                for (&worker_id, config) in workers.iter() {
                    let capacity = WorkerCapacity::of(config);
                    let start = config.data_parallel_start_rank;
                    for dp_rank in start..start.saturating_add(config.data_parallel_size) {
                        ranks.push((WorkerWithDpRank::new(worker_id, dp_rank), capacity));
                    }
                }
                drop(workers);
                entry.data_layer.set_workers(ranks);
                entry.data_layer.flush();
            }
            entry.scheduler.apply_published_worker_configs();
            #[cfg(test)]
            self.publish_count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// How often a partition whose policy reads pool state samples worker loads and publishes
/// what is pending. A policy's background loop sees a load at most this old, and a metric
/// sample that only refreshed its timestamp is published within it. While a prefill runs its
/// decayed token count changes on every sample, so this is also the rate at which such a
/// partition publishes snapshots.
const POOL_STATE_SAMPLE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Runs a partition's pool-state sampler until `cancel`: every [`POOL_STATE_SAMPLE_INTERVAL`]
/// it writes each rank's load, when `sample_loads` holds the slot tracker to read it from, and
/// publishes a snapshot if anything changed.
fn spawn_pool_state_sampler<P: dynamo_slot_tracker::SequencePublisher + 'static>(
    writer: DataLayerWriter,
    sample_loads: Option<Arc<ActiveSequencesMultiWorker<P>>>,
    cancel: CancellationToken,
) {
    let pool_state = writer.subscribe();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(POOL_STATE_SAMPLE_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut loads = Vec::new();
        loop {
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = ticker.tick() => {}
            }
            if let Some(slots) = &sample_loads {
                let snapshot = pool_state.load();
                if !snapshot.is_empty() {
                    loads.clear();
                    let reader = slots.worker_load_reader(tokio::time::Instant::now());
                    // Every rank in snapshot order, so the writer compares the column in place.
                    loads.extend(snapshot.workers().iter().map(|&worker| {
                        let totals =
                            reader
                                .get(worker)
                                .map_or_else(WorkerLoadTotals::default, |load| {
                                    WorkerLoadTotals::new(
                                        load.active_requests as u64,
                                        load.active_prefill_tokens as u64,
                                        load.active_decode_blocks as u64,
                                    )
                                });
                        (worker, totals)
                    }));
                    drop(reader);
                    drop(snapshot);
                    writer.replace_loads(&loads);
                }
            }
            writer.flush();
        }
    });
}

/// Starts live resident block counts for a policy that reads them. Warns when the partition has
/// no local indexer, since those components can only ever read `None`.
pub(super) fn track_resident_blocks(
    key: &RoutingPartitionId,
    inputs: WorkerInputs,
    indexer: &Indexer,
) -> Option<ResidentBlockCountsHandle> {
    if !inputs.contains(WorkerInputs::RESIDENT_BLOCKS) {
        return None;
    }
    let counts = indexer.track_resident_blocks();
    if counts.is_none() {
        tracing::warn!(
            partition = %key,
            "Worker-selection policy reads resident block counts, but the partition has no local indexer; components will read None"
        );
    }
    counts
}
