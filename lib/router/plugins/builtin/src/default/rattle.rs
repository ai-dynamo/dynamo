// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The default cost, computed by the Rattle worker cost in `lib/router/rattle/worker_cost`.
//! These mirror its `#[repr(C)]` structs, field for field.

#[repr(C)]
pub(super) struct Weights {
    pub overlap_score_credit: f64,
    pub overlap_score_credit_decay: f64,
    pub host_cache_hit_weight: f64,
    pub disk_cache_hit_weight: f64,
    pub shared_cache_multiplier: f64,
    pub decode_active_request_weight: f64,
    pub prefill_load_scale: f64,
    pub request_cost: bool,
    pub shared_credit: bool,
}

#[repr(C)]
pub(super) struct Request {
    pub block_size: u64,
    pub request_blocks: u64,
    pub isl_tokens: u64,
    pub tracks_prefill_tokens: bool,
    pub needs_decay: bool,
    pub needs_decode_subtraction: bool,
    pub min_prefill: u64,
}

#[repr(C)]
pub(super) struct Worker {
    pub active_prefill_tokens: u64,
    pub active_requests: u64,
    pub decode_cost_blocks: f64,
    pub is_available: bool,
    pub has_cache: bool,
    pub cached_tokens: u64,
    pub device_blocks: f64,
    pub host_blocks: f64,
    pub disk_blocks: f64,
    pub shared_blocks: u64,
    pub copyable: f64,
    pub taint: f64,
}

#[link(name = "rattle_kv_indexer")]
unsafe extern "C" {
    fn rattle_worker_cost(weights: &Weights, request: &Request, worker: &Worker) -> f64;
}

pub(super) fn cost(weights: &Weights, request: &Request, worker: &Worker) -> f64 {
    // SAFETY: the function reads its three arguments and nothing else.
    unsafe { rattle_worker_cost(weights, request, worker) }
}
