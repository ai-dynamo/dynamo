// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The policy queue decisions proved in Rattle (`lib/router/rattle/queue_admission`).

use crate::profile::{PolicyClassConfig, RouterQueuePolicy};
use crate::queue::{PolicyQueueStats, QueueLimitKind};

/// Mirrors `Limits` in `lib/router/rattle/queue_admission`.
#[repr(C)]
struct Limits {
    has_requests: bool,
    requests: u64,
    has_raw_isl_tokens: bool,
    raw_isl_tokens: u64,
    has_cached_tokens: bool,
    cached_tokens: u64,
}

/// Mirrors `Usage` in `lib/router/rattle/queue_admission`.
#[repr(C)]
struct Usage {
    requests: u64,
    raw_isl_tokens: u64,
    cached_tokens: u64,
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn rattle_queue_enqueue(
        limits: &Limits,
        usage: &Usage,
        workers: u64,
        limit: &mut u64,
        policy: u8,
        cost: u64,
        arrival_offset_secs: f64,
        priority_jump: f64,
        score: &mut f64,
    ) -> u8;
    #[cfg(test)]
    fn rattle_queue_rejection(limits: &Limits, usage: &Usage, workers: u64, limit: &mut u64) -> u8;
    #[cfg(test)]
    fn rattle_queue_score(
        policy: u8,
        cost: u64,
        arrival_offset_secs: f64,
        priority_jump: f64,
    ) -> f64;
    fn rattle_drr_visit(deficit: &mut u64, quantum: u64, cost: u64) -> bool;
    fn rattle_drr_rounds(cost: u64, deficit: u64, quantum: u64) -> u64;
    fn rattle_drr_grant(deficit: u64, quantum: u64, rounds: u64) -> u64;
    fn rattle_drr_settle(deficit: u64, cost: u64, admitted: bool, empty: bool) -> u64;
}

fn limits(config: &PolicyClassConfig) -> Limits {
    let limit_of = |limit: Option<usize>| (limit.is_some(), limit.unwrap_or(0) as u64);
    let (has_requests, requests) = limit_of(config.request_queue_limit_per_worker);
    let (has_raw_isl_tokens, raw_isl_tokens) =
        limit_of(config.raw_isl_token_queue_limit_per_worker);
    let (has_cached_tokens, cached_tokens) = limit_of(config.cached_token_queue_limit_per_worker);
    Limits {
        has_requests,
        requests,
        has_raw_isl_tokens,
        raw_isl_tokens,
        has_cached_tokens,
        cached_tokens,
    }
}

fn usage(stats: PolicyQueueStats) -> Usage {
    Usage {
        requests: stats.requests as u64,
        raw_isl_tokens: stats.raw_isl_tokens as u64,
        cached_tokens: stats.cached_tokens as u64,
    }
}

fn policy(queue_policy: RouterQueuePolicy) -> u8 {
    match queue_policy {
        RouterQueuePolicy::Edf => 0,
        RouterQueuePolicy::Fcfs => 1,
        RouterQueuePolicy::Lcfs => 2,
        RouterQueuePolicy::Wspt => 3,
    }
}

/// The limit kind a Rattle result names, with the usage it compared.
fn limit_kind(kind: u8, stats: PolicyQueueStats) -> Option<(QueueLimitKind, usize)> {
    match kind {
        1 => Some((QueueLimitKind::Requests, stats.requests)),
        2 => Some((QueueLimitKind::RawIslTokens, stats.raw_isl_tokens)),
        3 => Some((QueueLimitKind::CachedTokens, stats.cached_tokens)),
        _ => None,
    }
}

/// An enqueue's decisions in one call: the request's policy score, or the first limit the
/// class's queued usage has reached with `worker_count` workers, the usage, and the scaled limit.
pub(crate) fn enqueue(
    config: &PolicyClassConfig,
    stats: PolicyQueueStats,
    worker_count: usize,
    cost: usize,
    arrival_offset_secs: f64,
    priority_jump: f64,
) -> Result<f64, (QueueLimitKind, usize, usize)> {
    let mut limit = 0;
    let mut score = 0.0;
    // SAFETY: the function reads its by-value and shared arguments and writes only `limit` and
    // `score`.
    let kind = unsafe {
        rattle_queue_enqueue(
            &limits(config),
            &usage(stats),
            worker_count as u64,
            &mut limit,
            policy(config.queue_policy),
            cost as u64,
            arrival_offset_secs,
            priority_jump,
            &mut score,
        )
    };
    match limit_kind(kind, stats) {
        Some((kind, current)) => Err((kind, current, limit as usize)),
        None => Ok(score),
    }
}

#[cfg(test)]
pub(crate) fn rejection(
    config: &PolicyClassConfig,
    stats: PolicyQueueStats,
    worker_count: usize,
) -> Option<(QueueLimitKind, usize, usize)> {
    let mut limit = 0;
    // SAFETY: the function reads its first three arguments and writes only `limit`.
    let kind = unsafe {
        rattle_queue_rejection(
            &limits(config),
            &usage(stats),
            worker_count as u64,
            &mut limit,
        )
    };
    limit_kind(kind, stats).map(|(kind, current)| (kind, current, limit as usize))
}

#[cfg(test)]
pub(crate) fn score(
    queue_policy: RouterQueuePolicy,
    cost: usize,
    arrival_offset_secs: f64,
    priority_jump: f64,
) -> f64 {
    // SAFETY: the function reads its arguments and nothing else.
    unsafe {
        rattle_queue_score(
            policy(queue_policy),
            cost as u64,
            arrival_offset_secs,
            priority_jump,
        )
    }
}

/// One ordinary DRR visit; whether the class dispatches a head of `cost`.
#[inline]
pub(crate) fn visit(deficit: &mut usize, quantum: usize, cost: usize) -> bool {
    let mut credit = *deficit as u64;
    // SAFETY: the function reads its arguments and writes only `credit`.
    let take = unsafe { rattle_drr_visit(&mut credit, quantum as u64, cost as u64) };
    *deficit = credit as usize;
    take
}

pub(crate) fn rounds(cost: usize, deficit: usize, quantum: usize) -> usize {
    // SAFETY: the function reads its arguments and nothing else.
    unsafe { rattle_drr_rounds(cost as u64, deficit as u64, quantum as u64) as usize }
}

pub(crate) fn grant(deficit: usize, quantum: usize, rounds: usize) -> usize {
    // SAFETY: the function reads its arguments and nothing else.
    unsafe { rattle_drr_grant(deficit as u64, quantum as u64, rounds as u64) as usize }
}

pub(crate) fn settle(deficit: usize, cost: usize, admitted: bool, empty: bool) -> usize {
    // SAFETY: the function reads its arguments and nothing else.
    unsafe { rattle_drr_settle(deficit as u64, cost as u64, admitted, empty) as usize }
}
