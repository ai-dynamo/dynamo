// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KVCR's `kv.fetch` hint, which the `kvcr` worker-selection policy attaches to its picker.
//!
//! The rule attaches the hint to every pick. After booking, the payload names the booked worker's
//! KV copy: a peer or cache owner that holds a longer prefix of the request. When there is no such
//! copy, or its source is no longer reachable, the hint sends nothing.

use dynamo_kv_hints::KvSourceLocationsPayload;
use dynamo_worker_selection::WorkerInputs;
use dynamo_worker_selection::experimental::hint::{BookedWorkerHintContext, SelectionHint};

/// KVCR's point-to-point fetch action.
pub(crate) const KV_FETCH_ACTION_TYPE: &str = "kv.fetch";
/// The `kv.fetch` payload version this hint sends.
pub(crate) const KV_FETCH_ACTION_VERSION: &str = "1.0";

/// A fetch of the booked worker's KV copy. The `kvcr` policy that `dynamo-router-policies` ships
/// attaches it to its picker with a rule that returns it for every pick; the payload sends nothing
/// when there is no copy. A custom policy can attach it the same way.
///
/// A fetch needs the router's KV index, which the router keeps only when some component of the
/// policy reads [`WorkerInputs::CACHE`] or [`WorkerInputs::KV_COPY`]; a policy that reads neither
/// can declare `CACHE` on the rule that attaches the fetch. It also needs another worker that
/// holds a longer prefix of the prompt than the booked worker.
///
/// [`WorkerInputs::CACHE`]: dynamo_worker_selection::WorkerInputs::CACHE
/// [`WorkerInputs::KV_COPY`]: dynamo_worker_selection::WorkerInputs::KV_COPY
pub struct KvFetch;

impl SelectionHint for KvFetch {
    const TYPE: &'static str = KV_FETCH_ACTION_TYPE;
    const VERSION: &'static str = KV_FETCH_ACTION_VERSION;
    const INPUTS: WorkerInputs = WorkerInputs::KV_COPY;
    type Payload = KvSourceLocationsPayload;

    fn payload(&self, context: &BookedWorkerHintContext<'_>) -> Option<Self::Payload> {
        let copy = context.kv_copy_locations()?;
        Some(KvSourceLocationsPayload {
            source_control_endpoint: copy.source_address().to_string(),
            // kv.fetch@1.0 wants every hash from block 0 through the source's prefix; the target
            // fetches what it lacks.
            block_hashes: copy.chain()[..copy.source_prefix_blocks()].to_vec(),
        })
    }
}
