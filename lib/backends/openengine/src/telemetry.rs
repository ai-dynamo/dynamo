// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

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

pub(super) async fn health(pool: &GrpcChannelPool) -> Result<Option<bool>, DynamoError> {
    Ok(
        optional_rpc("Health", control(pool).health(pb::HealthRequest::default()))
            .await?
            .map(|response| response.state == pb::HealthState::Ready as i32),
    )
}

pub(super) async fn watch_health(
    pool: Arc<GrpcChannelPool>,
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

async fn load(pool: &GrpcChannelPool) -> Result<Option<pb::LoadInfo>, DynamoError> {
    optional_rpc(
        "GetLoad",
        control(pool).get_load(pb::GetLoadRequest {
            include_per_rank: true,
        }),
    )
    .await
}

fn snapshots(load: pb::LoadInfo) -> Result<BTreeMap<u32, ComponentSnapshot>, DynamoError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    if !load.timestamp_unix_nanos.map(u128::from).is_some_and(|at| {
        now.saturating_sub(at) <= Duration::from_secs(5).as_nanos()
            && at.saturating_sub(now) <= Duration::from_secs(1).as_nanos()
    }) {
        return Err(protocol_error(PEER, "GetLoad returned no fresh load"));
    }
    let mut result = BTreeMap::new();
    for rank in load.ranks {
        let (Some(dp_rank), Some(used), Some(total)) = (
            rank.data_parallel_rank,
            rank.used_kv_blocks,
            rank.total_kv_blocks,
        ) else {
            return Err(protocol_error(PEER, "GetLoad omitted rank counters"));
        };
        if total == 0
            || used > total
            || result
                .insert(
                    dp_rank,
                    ComponentSnapshot {
                        dp_rank,
                        kv_used_blocks: used,
                        kv_total_blocks: total,
                        gpu_cache_usage: used as f32 / total as f32,
                        kv_cache_hit_rate: None,
                    },
                )
                .is_some()
        {
            return Err(protocol_error(
                PEER,
                "GetLoad returned invalid rank counters",
            ));
        }
    }
    Ok(result)
}

pub(super) async fn load_ranks(
    pool: &GrpcChannelPool,
    rank_count: u32,
) -> Result<Vec<u32>, DynamoError> {
    let Some(sample) = load(pool).await? else {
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
    let ranks: Vec<_> = snapshots(sample)?.into_keys().collect();
    if ranks.iter().copied().ne(0..rank_count) {
        return Err(protocol_error(
            PEER,
            "GetLoad ranks do not match the advertised parallelism",
        ));
    }
    Ok(ranks)
}

pub(super) fn metrics(
    engine: &OpenEngine,
    state: &Connected,
) -> Result<MetricsBindings, DynamoError> {
    let ranks = state.load_ranks.clone();
    if ranks.is_empty() {
        return Ok(MetricsBindings::default());
    }
    let pool = Arc::clone(&state.pool);
    let shutdown = engine.shutdown.clone();
    let lost = engine.lost.clone();
    let tasks = Arc::clone(&engine.tasks);
    Ok(MetricsBindings {
        dp_ranks: ranks.clone(),
        on_publisher_ready: Some(Box::new(move |publisher| {
            spawn(
                &tasks,
                &shutdown,
                poll_load(pool, publisher, ranks, shutdown.clone(), lost),
            )
        })),
    })
}

async fn poll_load(
    pool: Arc<GrpcChannelPool>,
    publisher: Arc<SnapshotPublisher>,
    ranks: Vec<u32>,
    shutdown: CancellationToken,
    lost: CancellationToken,
) {
    let mut ticks = interval(Duration::from_millis(100));
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut stale_at = Instant::now() + STALENESS_LIMIT;
    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            _ = tokio::time::sleep_until(stale_at) => {
                lost.cancel();
                return;
            }
            value = async { ticks.tick().await; load(&pool).await } => {
                if let Ok(Some(sample)) = value
                    && let Ok(snapshots) = snapshots(sample)
                    && snapshots.keys().copied().eq(ranks.iter().copied())
                {
                    stale_at = Instant::now() + STALENESS_LIMIT;
                    for (rank, snapshot) in snapshots {
                        publisher.publish(rank, snapshot);
                    }
                }
            }
        }
    }
}

pub(super) async fn kv_ranks(
    pool: &GrpcChannelPool,
    rank_count: u32,
    block_size: Option<u32>,
) -> Result<Vec<u32>, DynamoError> {
    let Some(response) = optional_rpc(
        "GetKvEventSources",
        control(pool).get_kv_event_sources(pb::GetKvEventSourcesRequest::default()),
    )
    .await?
    else {
        return Ok(Vec::new());
    };
    let mut ranks = Vec::new();
    for source in response.sources {
        if source.transport != "grpc" {
            continue;
        }
        if source.encoding != "protobuf" || source.schema_version != Some(1) || block_size.is_none()
        {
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
            let pool = Arc::clone(&state.pool);
            let shutdown = engine.shutdown.clone();
            let tasks = Arc::clone(&engine.tasks);
            KvEventSource::Push {
                dp_rank: rank,
                on_ready: Box::new(move |publisher| {
                    let stop = shutdown.clone();
                    spawn(&tasks, &shutdown, async move {
                        tokio::select! {
                            biased;
                            _ = stop.cancelled() => {}
                        result = watch_kv(pool, rank, block_size, |events| publisher.publish_batch(events)
                            .map_err(|_| engine_shutdown("OpenEngine KV publisher closed"))) => {
                                tracing::warn!(?result, rank, "OpenEngine KV subscription ended");
                            }
                        }
                    })
                }),
            }
        })
        .collect())
}

pub(super) async fn watch_kv(
    pool: Arc<GrpcChannelPool>,
    rank: u32,
    block_size: u32,
    mut publish: impl FnMut(Vec<KvCacheEvent>) -> Result<(), DynamoError>,
) -> Result<(), DynamoError> {
    let mut stream = rpc(
        "SubscribeKvEvents",
        control(&pool).subscribe_kv_events(pb::SubscribeKvEventsRequest {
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
            let events = batch
                .events
                .into_iter()
                .filter_map(|event| translate(event, block_size).transpose())
                .map(|event| {
                    let event = KvCacheEvent {
                        event_id: sequence,
                        dp_rank: rank,
                        data: event?,
                    };
                    sequence += 1;
                    Ok(event)
                })
                .collect::<Result<Vec<_>, DynamoError>>()?;
            publish(events)?;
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
