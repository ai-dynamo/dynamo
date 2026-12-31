// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What an engine reports about one forward pass.

use std::time::Duration;

use dynamo_router_protocol::worker::WorkerWithDpRank;
use tokio::time::Instant;

/// The prompt tokens of one request in a pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillProgress {
    pub request_id: String,
    /// Prompt tokens computed in this pass.
    pub tokens: u64,
    /// Prompt tokens in KV before it: cached, loaded or from earlier chunks.
    pub computed_before: u64,
}

/// A load of KV into a worker's device cache, which a request waits for.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLoad {
    pub request_id: String,
    pub tokens: u64,
    /// When the engine saw the load start, on the clock of [`RequestDetail::end_time`].
    pub start_time: f64,
    /// `None` while the load runs.
    pub finish_time: Option<f64>,
}

/// What a pass did for single requests.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestDetail {
    pub prefills: Vec<PrefillProgress>,
    /// The loads that started or finished since the pass before.
    pub kv_loads: Vec<KvLoad>,
    /// When the pass ended, in Unix seconds on the worker's own clock. Compare it with other
    /// times of the same worker, not with the router's.
    pub end_time: f64,
}

/// One engine forward pass on one worker rank: what it scheduled, what stayed queued, and how
/// long it took. Read with `RequestClassifierContext::forward_passes`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ForwardPass {
    pub worker: WorkerWithDpRank,
    pub scheduled_prefill_requests: u32,
    /// New prompt tokens computed in this pass.
    pub scheduled_prefill_tokens: u64,
    /// Prompt tokens of those requests that were already in KV, so not computed.
    pub scheduled_prefill_kv_tokens: u64,
    pub scheduled_decode_requests: u32,
    /// The summed context of the decoding requests in this pass.
    pub scheduled_decode_kv_tokens: u64,
    pub queued_prefill_requests: u32,
    pub queued_prefill_tokens: u64,
    pub queued_decode_requests: u32,
    pub queued_decode_kv_tokens: u64,
    /// Zero for a heartbeat, which reports no finished pass.
    pub wall_time: Duration,
    /// Shared by the passes of one engine step, for a worker whose ranks step together.
    pub iteration_id: Option<u64>,
    /// Reports of this rank that did not arrive since the one before this: the worker left them
    /// out, as it does by default while its load is steady, or they were lost. Zero for the
    /// first report and after the engine restarts.
    pub missed_reports: u64,
    /// `None` unless the workers publish it: vLLM does with `DYN_FPM_REQUEST_DETAIL=1`.
    pub request_detail: Option<RequestDetail>,
    /// When the router received the report, on the clock of `RequestClassifierContext::now`.
    pub received_at: Instant,
}

impl ForwardPass {
    /// A pass with nothing scheduled or queued. Set the counts on the result.
    pub fn new(worker: WorkerWithDpRank, wall_time: Duration, received_at: Instant) -> Self {
        Self {
            worker,
            scheduled_prefill_requests: 0,
            scheduled_prefill_tokens: 0,
            scheduled_prefill_kv_tokens: 0,
            scheduled_decode_requests: 0,
            scheduled_decode_kv_tokens: 0,
            queued_prefill_requests: 0,
            queued_prefill_tokens: 0,
            queued_decode_requests: 0,
            queued_decode_kv_tokens: 0,
            wall_time,
            iteration_id: None,
            missed_reports: 0,
            request_detail: None,
            received_at,
        }
    }

    /// The engine finished no pass; the queued counts can still be current.
    pub fn is_heartbeat(&self) -> bool {
        self.wall_time.is_zero()
    }

    /// The requests the engine holds: in this pass or waiting in its queue.
    pub fn active_requests(&self) -> u32 {
        self.scheduled_prefill_requests
            .saturating_add(self.scheduled_decode_requests)
            .saturating_add(self.queued_prefill_requests)
            .saturating_add(self.queued_decode_requests)
    }
}
