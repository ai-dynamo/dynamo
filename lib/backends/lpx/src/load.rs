// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine's load from `Control.GetLoad`, published as the router's load
//! signal and the worker's KV cache gauges.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dynamo_backend_common::snapshot_publisher::{component_snapshot, snapshot_timestamp_is_fresh};
use dynamo_backend_common::{ComponentSnapshot, DynamoError, SnapshotPublisher};
use dynamo_openengine::telemetry::{LoadPollLogging, LoadPollPolicy, poll_load};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::client::{OpenEngineClient, protocol_error};
use crate::pb;

/// The one data-parallel rank the sidecar registers.
pub(crate) const RANK: u32 = 0;
/// How long the load may go without a valid answer before the worker
/// withdraws.
pub(crate) const STALENESS_LIMIT: Duration = Duration::from_secs(30);
pub(crate) const GET_LOAD_TIMEOUT: Duration = Duration::from_secs(2);
const POLL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_AGE: Duration = Duration::from_secs(5);

/// Rank 0's load from a `GetLoad` answer. It must be fresh and carry exactly
/// that rank, with no more blocks used than there are.
pub(crate) fn snapshot(peer: &str, load: pb::LoadInfo) -> Result<ComponentSnapshot, DynamoError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let fresh = load
        .timestamp_unix_nanos
        .is_some_and(|at| snapshot_timestamp_is_fresh(at, now, MAX_AGE));
    if !fresh {
        return Err(protocol_error(peer, "GetLoad returned no fresh load"));
    }
    match load.ranks.as_slice() {
        [rank] => match (
            rank.data_parallel_rank,
            rank.used_kv_blocks,
            rank.total_kv_blocks,
        ) {
            (Some(RANK), Some(used), Some(total)) => component_snapshot(RANK, used, total)
                .ok_or_else(|| protocol_error(peer, "GetLoad returned invalid rank 0 counters")),
            _ => Err(protocol_error(
                peer,
                "GetLoad returned invalid rank 0 counters",
            )),
        },
        ranks => Err(protocol_error(
            peer,
            format!("GetLoad returned {} ranks for one", ranks.len()),
        )),
    }
}

/// Publishes the engine's load every [`POLL_INTERVAL`] until `shutdown`. Once
/// no poll has succeeded for [`STALENESS_LIMIT`], it cancels `lost` and stops.
pub(crate) async fn poll(
    client: Arc<OpenEngineClient>,
    publisher: Arc<SnapshotPublisher>,
    shutdown: CancellationToken,
    lost: CancellationToken,
) {
    poll_load(
        LoadPollPolicy {
            interval: POLL_INTERVAL,
            staleness_limit: STALENESS_LIMIT,
            logging: LoadPollLogging::Escaped,
        },
        publisher,
        shutdown,
        lost,
        || async {
            let load = client
                .load(Instant::now() + GET_LOAD_TIMEOUT)
                .await?
                .ok_or_else(|| protocol_error(client.peer(), "GetLoad answered UNIMPLEMENTED"))?;
            snapshot(client.peer(), load).map(|snapshot| [snapshot])
        },
    )
    .await;
}
