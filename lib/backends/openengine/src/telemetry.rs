// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_backend_common::snapshot_publisher::{component_snapshot, snapshot_timestamp_is_fresh};
use dynamo_backend_common::{ComponentSnapshot, SnapshotPublisher};
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData,
};
use dynamo_kv_hashing::{
    ExternalSequenceBlockHash,
    routing::{BlockHashOptions, compute_block_hash, compute_block_hash_for_seq},
};
use tokio::time::{Instant, MissedTickBehavior, interval};

use super::*;

const STALENESS_LIMIT: Duration = Duration::from_secs(30);

pub(super) struct LastContact {
    start: Instant,
    elapsed_ns: AtomicU64,
}

impl LastContact {
    pub(super) fn new() -> Self {
        Self {
            start: Instant::now(),
            elapsed_ns: AtomicU64::new(0),
        }
    }

    pub(super) fn record(&self) {
        self.elapsed_ns
            .fetch_max(self.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

pub fn is_grpc_kv_source(source: &pb::KvEventSource) -> bool {
    source.transport == "grpc" && source.encoding == "protobuf" && source.schema_version == Some(1)
}

pub fn grpc_kv_source(
    client: Client,
    rank: u32,
    block_size: u32,
    shutdown: CancellationToken,
    tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
) -> KvEventSource {
    KvEventSource::Push {
        dp_rank: rank,
        on_ready: Box::new(move |publisher| {
            let stop = shutdown.clone();
            spawn(&tasks, &shutdown, async move {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => {}
                    result = watch_kv(client, rank, block_size, |events| publisher.publish_batch(events)
                        .map_err(|_| engine_shutdown("OpenEngine KV publisher closed"))) => {
                            if let Err(error) = result {
                                tracing::warn!(%error, rank, "OpenEngine KV subscription failed");
                            }
                    }
                }
            })
        }),
    }
}

pub(super) fn spawn(
    tasks: &Mutex<Vec<JoinHandle<()>>>,
    shutdown: &CancellationToken,
    task: impl Future<Output = ()> + Send + 'static,
) -> Result<(), DynamoError> {
    let mut tasks = tasks
        .lock()
        .map_err(|_| engine_shutdown("OpenEngine task lock poisoned"))?;
    if shutdown.is_cancelled() {
        return Err(engine_shutdown("OpenEngine already shut down"));
    }
    tasks.push(tokio::spawn(task));
    Ok(())
}

pub(super) async fn health(pool: &Client) -> Result<Option<bool>, DynamoError> {
    Ok(optional_rpc("Health", pool.health())
        .await?
        .map(|response| response.state == pb::HealthState::Ready as i32))
}

pub(super) async fn watch_health(
    pool: Client,
    ready: watch::Sender<bool>,
    shutdown: CancellationToken,
) {
    let mut ticks = interval(Duration::from_secs(1));
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => break,
            value = async { ticks.tick().await; health(&pool).await } => {
                ready.send_replace(matches!(value, Ok(Some(true))));
            }
        }
    }
}

async fn load(
    pool: &Client,
    last_contact: &LastContact,
) -> Result<Option<pb::LoadInfo>, DynamoError> {
    let load = optional_rpc("GetLoad", pool.load(true)).await?;
    if load.is_some() {
        last_contact.record();
    }
    Ok(load)
}

pub(super) async fn watch_server_info(
    pool: Client,
    shutdown: CancellationToken,
    lost: CancellationToken,
    last_contact: Arc<LastContact>,
) {
    watch_liveness(shutdown, lost, &last_contact, || async {
        match rpc("GetServerInfo", pool.server_info()).await {
            Ok(_) => Ok(()),
            Err(error) => match optional_rpc("GetLoad", pool.load(false)).await {
                Ok(Some(_)) => Ok(()),
                _ => Err(error),
            },
        }
    })
    .await;
}

async fn watch_liveness<F>(
    shutdown: CancellationToken,
    lost: CancellationToken,
    last_contact: &LastContact,
    mut probe: impl FnMut() -> F,
) where
    F: Future<Output = Result<(), DynamoError>>,
{
    let mut warned = false;
    loop {
        let last_ns = last_contact.elapsed_ns.load(Ordering::Relaxed);
        let stale_at = last_contact.start + Duration::from_nanos(last_ns) + STALENESS_LIMIT;
        let result = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            _ = tokio::time::sleep_until(stale_at) => {
                // A concurrent RPC can extend the deadline before withdrawal.
                if last_contact.elapsed_ns.compare_exchange(
                    last_ns, u64::MAX, Ordering::Relaxed, Ordering::Relaxed,
                ).is_ok() {
                    lost.cancel();
                    return;
                }
                continue;
            }
            result = async {
                sleep(Duration::from_secs(1)).await;
                probe().await
            } => result,
        };
        match result {
            Ok(()) => {
                last_contact.record();
                warned = false;
            }
            Err(error) if !warned => {
                warned = true;
                tracing::warn!(error = %error.to_string().escape_debug(), "OpenEngine liveness probe failed; suppressing repeated warnings");
            }
            Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn successful_probe_resets_the_liveness_recovery_window() {
        let lost = CancellationToken::new();
        let start = Instant::now();
        let last_contact = LastContact::new();
        let recovered_at = STALENESS_LIMIT - Duration::from_secs(5);
        let watch = watch_liveness(
            CancellationToken::new(),
            lost.clone(),
            &last_contact,
            || {
                std::future::ready(if start.elapsed() == recovered_at {
                    Ok(())
                } else {
                    Err(connection_timeout("probe failed"))
                })
            },
        );
        let observe = async {
            sleep(recovered_at + STALENESS_LIMIT - Duration::from_secs(1)).await;
            assert!(!lost.is_cancelled());
            timeout(Duration::from_secs(2), lost.cancelled())
                .await
                .expect("prolonged failures mark the engine lost");
            assert!(start.elapsed() >= recovered_at + STALENESS_LIMIT);
        };
        tokio::join!(watch, observe);
    }
}

fn snapshots(load: pb::LoadInfo) -> Result<BTreeMap<u32, Option<ComponentSnapshot>>, DynamoError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    if !load
        .timestamp_unix_nanos
        .is_some_and(|at| snapshot_timestamp_is_fresh(at, now, Duration::from_secs(5)))
    {
        return Err(protocol_error(PEER, "GetLoad returned no fresh load"));
    }
    let mut result = BTreeMap::new();
    for rank in load.ranks {
        let (Some(dp_rank), Some(total)) = (rank.data_parallel_rank, rank.total_kv_blocks) else {
            return Err(protocol_error(PEER, "GetLoad omitted rank counters"));
        };
        let invalid = || protocol_error(PEER, "GetLoad returned invalid rank counters");
        if total == 0 || result.contains_key(&dp_rank) {
            return Err(invalid());
        }
        let snapshot = rank
            .used_kv_blocks
            .map(|used| component_snapshot(dp_rank, used, total).ok_or_else(invalid))
            .transpose()?;
        result.insert(dp_rank, snapshot);
    }
    Ok(result)
}

pub(super) async fn load_ranks(
    pool: &Client,
    rank_count: u32,
    last_contact: &LastContact,
) -> Result<Vec<u32>, DynamoError> {
    let Some(sample) = load(pool, last_contact).await? else {
        return Ok(Vec::new());
    };
    if sample.ranks.is_empty()
        || sample
            .ranks
            .iter()
            .all(|rank| rank.total_kv_blocks.unwrap_or(0) == 0)
    {
        return Ok(Vec::new());
    }
    let snapshots = snapshots(sample)?;
    if snapshots.keys().copied().ne(0..rank_count) {
        return Err(protocol_error(
            PEER,
            "GetLoad ranks do not match the advertised parallelism",
        ));
    }
    if snapshots.values().any(Option::is_none) {
        return Ok(Vec::new());
    }
    Ok(snapshots.into_keys().collect())
}

pub(super) fn metrics(
    engine: &OpenEngine,
    state: &Connected,
) -> Result<MetricsBindings, DynamoError> {
    let ranks = state.load_ranks.clone();
    if ranks.is_empty() {
        return Ok(MetricsBindings::default());
    }
    let pool = state.pool.clone();
    let shutdown = engine.shutdown.clone();
    let lost = state.readiness.is_some().then(|| engine.lost.clone());
    let last_contact = state.last_contact.clone();
    let tasks = Arc::clone(&engine.tasks);
    Ok(MetricsBindings {
        dp_ranks: ranks.clone(),
        on_publisher_ready: Some(Box::new(move |publisher| {
            spawn(
                &tasks,
                &shutdown,
                poll_generic_load(pool, publisher, ranks, shutdown.clone(), lost, last_contact),
            )
        })),
    })
}

#[derive(Clone, Copy)]
pub enum LoadPollLogging {
    Silent,
    Plain,
    Escaped,
}

pub struct LoadPollPolicy {
    pub interval: Duration,
    pub staleness_limit: Duration,
    pub logging: LoadPollLogging,
}

pub async fn poll_load<F, S>(
    policy: LoadPollPolicy,
    publisher: Arc<SnapshotPublisher>,
    shutdown: CancellationToken,
    lost: CancellationToken,
    sample: impl FnMut() -> F,
) where
    F: Future<Output = Result<S, DynamoError>>,
    S: IntoIterator<Item = ComponentSnapshot>,
{
    poll_load_inner(policy, publisher, shutdown, Some(lost), &[], sample).await;
}

async fn poll_load_inner<F, S>(
    policy: LoadPollPolicy,
    publisher: Arc<SnapshotPublisher>,
    shutdown: CancellationToken,
    lost: Option<CancellationToken>,
    ranks_to_clear: &[u32],
    mut sample: impl FnMut() -> F,
) where
    F: Future<Output = Result<S, DynamoError>>,
    S: IntoIterator<Item = ComponentSnapshot>,
{
    let mut ticks = interval(policy.interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut stale_at = Some(Instant::now() + policy.staleness_limit);
    let mut warned = false;
    loop {
        let result = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            _ = async {
                if let Some(deadline) = stale_at {
                    tokio::time::sleep_until(deadline).await;
                }
            }, if stale_at.is_some() => {
                if let Some(lost) = &lost {
                    lost.cancel();
                    return;
                }
                for &dp_rank in ranks_to_clear {
                    // Omitting kv_used_blocks leaves the router's overload latch unchanged.
                    publisher.publish(dp_rank, ComponentSnapshot { dp_rank, ..Default::default() });
                }
                stale_at = None;
                continue;
            }
            result = async { ticks.tick().await; sample().await } => result,
        };
        match result {
            Ok(snapshots) => {
                stale_at = Some(Instant::now() + policy.staleness_limit);
                warned = false;
                for snapshot in snapshots {
                    publisher.publish(snapshot.dp_rank, snapshot);
                }
            }
            Err(error) => match policy.logging {
                LoadPollLogging::Silent => {}
                LoadPollLogging::Plain => log_poll_failure(&error, &mut warned),
                LoadPollLogging::Escaped => {
                    log_poll_failure(error.to_string().escape_debug(), &mut warned)
                }
            },
        }
    }
}

fn log_poll_failure(error: impl std::fmt::Display, warned: &mut bool) {
    if *warned {
        tracing::debug!(%error, "GetLoad poll failed");
    } else {
        *warned = true;
        tracing::warn!(%error, "GetLoad poll failed; suppressing repeated warnings");
    }
}

async fn poll_generic_load(
    pool: Client,
    publisher: Arc<SnapshotPublisher>,
    ranks: Vec<u32>,
    shutdown: CancellationToken,
    lost: Option<CancellationToken>,
    last_contact: Arc<LastContact>,
) {
    poll_load_inner(
        LoadPollPolicy {
            interval: Duration::from_millis(100),
            staleness_limit: STALENESS_LIMIT,
            logging: LoadPollLogging::Silent,
        },
        publisher,
        shutdown,
        lost,
        &ranks,
        || async {
            let sample = load(&pool, &last_contact)
                .await?
                .ok_or_else(|| protocol_error(PEER, "GetLoad answered UNIMPLEMENTED"))?;
            let snapshots = snapshots(sample)?;
            if !snapshots.keys().copied().eq(ranks.iter().copied()) {
                return Err(protocol_error(
                    PEER,
                    "GetLoad ranks do not match the advertised parallelism",
                ));
            }
            snapshots
                .into_values()
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| protocol_error(PEER, "GetLoad omitted rank counters"))
        },
    )
    .await;
}

pub(super) async fn kv_ranks(
    pool: &Client,
    rank_count: u32,
    block_size: Option<u32>,
) -> Result<Vec<u32>, DynamoError> {
    let Some(sources) = optional_rpc("GetKvEventSources", pool.kv_event_sources()).await? else {
        return Ok(Vec::new());
    };
    let mut ranks = Vec::new();
    for source in sources {
        if source.transport != "grpc" {
            continue;
        }
        if !is_grpc_kv_source(&source) || block_size.is_none() {
            return Err(protocol_error(PEER, "invalid gRPC KV event source"));
        }
        let rank = source
            .data_parallel_rank
            .filter(|rank| *rank < rank_count)
            .ok_or_else(|| protocol_error(PEER, "invalid gRPC KV event source rank"))?;
        ranks.push(rank);
    }
    ranks.sort_unstable();
    ranks.dedup();
    Ok(ranks)
}

pub(super) fn kv_sources(
    engine: &OpenEngine,
    state: &Connected,
) -> Result<Vec<KvEventSource>, DynamoError> {
    let Some(block_size) = state
        .config
        .llm
        .as_ref()
        .and_then(|llm| llm.kv_cache_block_size)
    else {
        return Ok(Vec::new());
    };
    Ok(state
        .kv_ranks
        .iter()
        .copied()
        .map(|rank| {
            grpc_kv_source(
                state.pool.clone(),
                rank,
                block_size,
                engine.shutdown.clone(),
                Arc::clone(&engine.tasks),
            )
        })
        .collect())
}

pub(super) async fn watch_kv(
    pool: Client,
    rank: u32,
    block_size: u32,
    mut publish: impl FnMut(Vec<KvCacheEvent>) -> Result<(), DynamoError>,
) -> Result<(), DynamoError> {
    let mut stream = rpc(
        "SubscribeKvEvents",
        pool.subscribe_kv_events(pb::SubscribeKvEventsRequest {
            data_parallel_ranks: vec![rank],
            include_snapshot: true,
            start_sequence_number: 0,
        }),
    )
    .await?;
    let mut sequence = 0;
    let result = async {
        while let Some(message) = stream
            .message()
            .await
            .map_err(|status| stream_status_to_dynamo("SubscribeKvEvents", status))?
        {
            let Some(pb::subscribe_kv_events_response::Event::Batch(batch)) = message.event else {
                return Err(protocol_error(
                    PEER,
                    "SubscribeKvEvents returned an error or missing batch",
                ));
            };
            if batch.data_parallel_rank != rank {
                return Err(protocol_error(
                    PEER,
                    "SubscribeKvEvents returned a batch for the wrong rank",
                ));
            }
            let mut next_sequence = sequence;
            let events = batch
                .events
                .into_iter()
                .filter_map(|event| translate(event, block_size).transpose())
                .map(|event| {
                    let event = KvCacheEvent {
                        event_id: next_sequence,
                        dp_rank: rank,
                        data: event?,
                    };
                    next_sequence += 1;
                    Ok(event)
                })
                .collect::<Result<Vec<_>, DynamoError>>()?;
            publish(events)?;
            sequence = next_sequence;
        }
        Ok(())
    }
    .await;
    let _ = publish(vec![KvCacheEvent {
        event_id: sequence,
        dp_rank: rank,
        data: KvCacheEventData::Cleared,
    }]);
    result
}

fn hash(value: pb::KvBlockHash) -> ExternalSequenceBlockHash {
    ExternalSequenceBlockHash(compute_block_hash(&value.value).0)
}

fn translate(event: pb::KvEvent, block_size: u32) -> Result<Option<KvCacheEventData>, DynamoError> {
    use pb::kv_event::Event;
    let gpu = |medium| {
        matches!(
            pb::StorageMedium::try_from(medium),
            Ok(pb::StorageMedium::Gpu)
        )
    };
    match event.event {
        Some(Event::BlockStored(stored)) if gpu(stored.medium) && stored.group_idx == 0 => {
            if stored.block_size != block_size
                || !stored.extra_keys.is_empty()
                || stored.kv_cache_spec_sliding_window != 0
            {
                return Err(protocol_error(
                    PEER,
                    "unsupported OpenEngine KV block layout",
                ));
            }
            let hashes = compute_block_hash_for_seq(
                &stored.token_ids,
                block_size,
                BlockHashOptions {
                    lora_name: Some(&stored.lora_name),
                    ..Default::default()
                },
            );
            if hashes.len() != stored.block_hashes.len()
                || stored.token_ids.len() % block_size as usize != 0
            {
                return Err(protocol_error(
                    PEER,
                    "OpenEngine KV store token and hash counts disagree",
                ));
            }
            let blocks = stored
                .block_hashes
                .into_iter()
                .zip(hashes)
                .map(|(id, tokens_hash)| KvCacheStoredBlockData {
                    block_hash: hash(id),
                    tokens_hash,
                    mm_extra_info: None,
                })
                .collect();
            Ok(Some(KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: stored.parent_block_hash.map(hash),
                start_position: None,
                blocks,
            })))
        }
        Some(Event::BlockRemoved(removed)) if gpu(removed.medium) && removed.group_idx == 0 => {
            Ok(Some(KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: removed.block_hashes.into_iter().map(hash).collect(),
            })))
        }
        Some(Event::AllBlocksCleared(_)) => Ok(Some(KvCacheEventData::Cleared)),
        Some(_) => Ok(None),
        None => Err(protocol_error(
            PEER,
            "SubscribeKvEvents returned an empty event",
        )),
    }
}
