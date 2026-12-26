// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use dynamo_runtime::config::environment_names::llm::{
    DYN_FPM_MAX_PUBLISH_INTERVAL_MS, DYN_FPM_MIN_PUBLISH_INTERVAL_MS, DYN_FPM_PUBLISH_MODE,
};
use serde::Deserialize;
use tokio::time::Instant;

use super::{FPM_VERSION, PendingFpm};

// Independent relays see the same engine iteration IDs without a cross-rank barrier.
const SYNC_ITERATION_STRIDE: u64 = 16;

#[derive(Clone, Copy, Deserialize)]
struct RequestLoad {
    num_prefill_requests: u32,
    num_decode_requests: u32,
    sum_prefill_tokens: u64,
    sum_decode_kv_tokens: u64,
}

impl RequestLoad {
    fn changed(&self, last: &Self) -> bool {
        count_changed(self.num_prefill_requests, last.num_prefill_requests)
            || count_changed(self.num_decode_requests, last.num_decode_requests)
            || significant_delta(self.sum_prefill_tokens, last.sum_prefill_tokens, 256)
            || significant_delta(self.sum_decode_kv_tokens, last.sum_decode_kv_tokens, 256)
    }
}

/// Only the fields used for event-plane selection. The original payload is forwarded intact.
#[derive(Clone, Copy, Deserialize)]
pub(super) struct Frame {
    version: i32,
    dp_rank: u32,
    pub(super) wall_time: f64,
    iteration_id: Option<u64>,
    scheduled_requests: RequestLoad,
    queued_requests: RequestLoad,
}

impl Frame {
    pub(super) fn from_relay(payload: &[u8]) -> Option<Self> {
        let frame: Self = rmp_serde::from_slice(payload).ok()?;
        (frame.version == FPM_VERSION).then_some(frame)
    }

    pub(super) fn from_direct(pending: &PendingFpm) -> Self {
        let snapshot = &pending.snapshot;
        Self {
            version: FPM_VERSION,
            dp_rank: pending.dp_rank,
            wall_time: snapshot.wall_time_secs,
            iteration_id: pending.iteration_id,
            scheduled_requests: RequestLoad {
                num_prefill_requests: snapshot.num_prefill_requests,
                num_decode_requests: snapshot.num_decode_requests,
                sum_prefill_tokens: snapshot.sum_prefill_tokens,
                sum_decode_kv_tokens: snapshot.sum_decode_kv_tokens,
            },
            queued_requests: RequestLoad {
                num_prefill_requests: snapshot.num_queued_prefill,
                num_decode_requests: snapshot.num_queued_decode,
                sum_prefill_tokens: snapshot.sum_queued_prefill_tokens,
                sum_decode_kv_tokens: snapshot.sum_queued_decode_kv_tokens,
            },
        }
    }

    fn changed_since(&self, previous: &Self) -> bool {
        if self.wall_time == 0.0 || previous.wall_time == 0.0 {
            return true;
        }
        // Choose the same IDs across ranks, even if one missed the first step of a group.
        let sync_sample = match (self.iteration_id, previous.iteration_id) {
            (Some(id), Some(last)) => id < last || id % SYNC_ITERATION_STRIDE < 2,
            (id, last) => id != last,
        };
        if sync_sample {
            return true;
        }
        self.load_changed(previous)
    }

    fn load_changed(&self, previous: &Self) -> bool {
        self.scheduled_requests
            .changed(&previous.scheduled_requests)
            || self.queued_requests.changed(&previous.queued_requests)
    }
}

/// A completed pass carries an iteration ID only when the engine numbers steps
/// across its synchronized ranks. Keep a bounded window for skewed or missing frames.
const PENDING_ITERATIONS: usize = 16;

struct RankSamples<T> {
    generation: u64,
    last_id: Option<u64>,
    first_input: Option<Instant>,
    retry_at: Option<Instant>,
    unsent: VecDeque<(Frame, T)>,
}

impl<T> RankSamples<T> {
    fn sample(&self, id: u64) -> Option<&(Frame, T)> {
        self.unsent
            .iter()
            .rev()
            .find(|(frame, _)| frame.iteration_id == Some(id))
    }
}

struct IterationGroups<T> {
    first_rank: u32,
    generation: u64,
    ranks: Vec<RankSamples<T>>,
    // Count only unsent samples from the current run. Each rank contributes once per ID.
    members: BTreeMap<u64, usize>,
    common: Option<(u64, Instant)>,
    next_refresh: Option<Instant>,
    warned_out_of_range: bool,
}

impl<T: Clone> IterationGroups<T> {
    fn rank_index(&self, rank: u32) -> Option<usize> {
        let index = rank.checked_sub(self.first_rank)? as usize;
        (index < self.ranks.len()).then_some(index)
    }

    fn discard(&mut self, index: usize, count: usize) {
        let rank = &mut self.ranks[index];
        for (frame, _) in rank.unsent.drain(..count) {
            if rank.generation == self.generation
                && let Some(id) = frame.iteration_id
                && let Some(n) = self.members.get_mut(&id)
            {
                *n -= 1;
                if *n == 0 {
                    self.members.remove(&id);
                }
                if self.common.is_some_and(|(common, _)| common == id) {
                    self.common = None;
                }
            }
        }
    }

    fn push(
        &mut self,
        index: usize,
        frame: Frame,
        payload: T,
        now: Instant,
        policy: &PublishPolicy,
    ) {
        if let Some(id) = frame.iteration_id {
            let last = self.ranks[index].last_id;
            if self.ranks[index].generation == self.generation {
                if last == Some(id) {
                    return;
                }
                if last.is_some_and(|last| id < last) {
                    self.generation += 1;
                    self.members.clear();
                    self.common = None;
                    for rank in &mut self.ranks {
                        rank.unsent.clear();
                    }
                    self.ranks[index].generation = self.generation;
                }
            } else if last.is_none_or(|last| id <= last) {
                self.ranks[index].unsent.clear();
                self.ranks[index].generation = self.generation;
            }
            self.ranks[index].last_id = Some(id);
        }
        if self.ranks[index].unsent.len() == PENDING_ITERATIONS {
            self.discard(index, 1);
        }
        let rank_count = self.ranks.len();
        let rank = &mut self.ranks[index];
        if rank.retry_at.take().is_some() || rank.unsent.is_empty() {
            let first = *rank.first_input.get_or_insert(now);
            if let Some(due) = policy.refresh_at(frame.dp_rank, first) {
                self.next_refresh = Some(self.next_refresh.map_or(due, |old| old.min(due)));
            }
        }
        rank.unsent.push_back((frame, payload));
        if rank.generation == self.generation
            && let Some(id) = frame.iteration_id
        {
            let n = self.members.entry(id).or_default();
            *n += 1;
            if *n == rank_count {
                let frames = self
                    .ranks
                    .iter()
                    .map(|rank| &rank.sample(id).expect("complete iteration").0);
                self.common = policy.group_ready_at(frames, now).map(|at| (id, at));
            }
        }
    }

    fn select(
        &mut self,
        now: Instant,
        policy: &PublishPolicy,
        skip_rank: Option<u32>,
        ready: &mut Vec<(Option<Frame>, T)>,
    ) {
        if skip_rank.is_none()
            && let Some((id, at)) = self.common
            && now >= at
        {
            ready.extend(self.ranks.iter().map(|rank| {
                let (frame, payload) = rank.sample(id).expect("retained common iteration");
                (Some(*frame), payload.clone())
            }));
            return;
        }
        if self.next_refresh.is_none_or(|due| now < due) {
            return;
        }
        self.next_refresh = None;
        for rank in &self.ranks {
            if let Some((frame, payload)) = rank.unsent.back()
                && let Some(due) = policy.refresh_at(
                    frame.dp_rank,
                    rank.first_input.expect("queued sample has an arrival time"),
                )
            {
                let due = rank.retry_at.map_or(due, |retry| retry.max(due));
                if now >= due && skip_rank != Some(frame.dp_rank) {
                    ready.push((Some(*frame), payload.clone()));
                }
                self.next_refresh = Some(self.next_refresh.map_or(due, |old| old.min(due)));
            }
        }
    }

    fn sent(&mut self, frame: Frame) {
        let Some(index) = self.rank_index(frame.dp_rank) else {
            return;
        };
        let rank = &self.ranks[index];
        let count = match frame.iteration_id {
            Some(id) => rank
                .unsent
                .iter()
                .rposition(|(f, _)| f.iteration_id == Some(id))
                .map_or(0, |pos| pos + 1),
            None => rank.unsent.len(),
        };
        self.discard(index, count);
        self.ranks[index].retry_at = None;
        // A peer that missed the counter rollback can rejoin after its latest
        // frame has been delivered independently at the refresh boundary.
        self.ranks[index].generation = self.generation;
    }
}

pub(super) struct Sampler<T> {
    pub(super) policy: PublishPolicy,
    groups: Option<IterationGroups<T>>,
}

impl<T: Clone> Sampler<T> {
    pub(super) fn new(policy: PublishPolicy, first_rank: u32, rank_count: usize) -> Self {
        let groups = (rank_count > 1 && policy.is_on_change()).then(|| IterationGroups {
            first_rank,
            generation: 0,
            ranks: (0..rank_count)
                .map(|_| RankSamples {
                    generation: 0,
                    last_id: None,
                    first_input: None,
                    retry_at: None,
                    unsent: VecDeque::new(),
                })
                .collect(),
            members: BTreeMap::new(),
            common: None,
            next_refresh: None,
            warned_out_of_range: false,
        });
        Self { policy, groups }
    }

    pub(super) fn select(
        &mut self,
        frame: Option<Frame>,
        payload: T,
        ready: &mut Vec<(Option<Frame>, T)>,
    ) -> Option<(Option<Frame>, T)> {
        let Some(groups) = &mut self.groups else {
            return self
                .policy
                .should_publish(frame.as_ref())
                .then_some((frame, payload));
        };
        let now = Instant::now();
        let mut exclude = None;
        let mut single = None;
        if let Some(frame) = frame {
            let index = groups.rank_index(frame.dp_rank);
            if index.is_none() && !groups.warned_out_of_range {
                tracing::warn!(
                    dp_rank = frame.dp_rank,
                    first_rank = groups.first_rank,
                    rank_count = groups.ranks.len(),
                    "FPM rank outside the sampling group uses per-rank publication"
                );
                groups.warned_out_of_range = true;
            }
            if let Some(index) = index
                && frame.iteration_id.is_some()
            {
                groups.push(index, frame, payload, now, &self.policy);
            } else if self.policy.should_publish(Some(&frame)) {
                if let Some(index) = index
                    && groups.ranks[index].last_id.is_some()
                {
                    groups.push(index, frame, payload.clone(), now, &self.policy);
                }
                exclude = index.map(|_| frame.dp_rank);
                single = Some((Some(frame), payload));
            } else if let Some(index) = index
                && groups.ranks[index].last_id.is_some()
            {
                groups.push(index, frame, payload, now, &self.policy);
            }
        } else {
            single = Some((None, payload));
        }
        groups.select(now, &self.policy, exclude, ready);
        single
    }

    pub(super) fn record_send(&mut self, frame: Option<Frame>, result: Result<()>) {
        if let Err(error) = result {
            tracing::warn!(%error, "FPM event plane publication failed");
            if let (Some(groups), Some(frame), PublishPolicy::OnChange { max_interval, .. }) =
                (&mut self.groups, frame, &self.policy)
                && let Some(index) = groups.rank_index(frame.dp_rank)
                && !groups.ranks[index].unsent.is_empty()
                && let Some(retry) = Instant::now().checked_add(*max_interval)
            {
                // A peer's traffic should not retry an entire failed group on every pass.
                // A fresh sample can supersede the failed one before the next refresh.
                groups.ranks[index].retry_at = Some(retry);
                if let Some((id, at)) = &mut groups.common
                    && Some(*id) == frame.iteration_id
                {
                    *at = (*at).max(retry);
                }
            }
            return;
        }
        if let (Some(groups), Some(frame)) = (&mut self.groups, frame) {
            groups.sent(frame);
        }
        self.policy.sent(frame);
    }
}

fn count_changed(current: u32, last: u32) -> bool {
    (current == 0) != (last == 0) || significant_delta(current.into(), last.into(), 8)
}

fn significant_delta(current: u64, last: u64, minimum: u64) -> bool {
    current.abs_diff(last) >= minimum.max(last.div_ceil(4))
}

/// One publisher owns one worker's rank history. Full mode never inspects the payload.
pub(super) enum PublishPolicy {
    Full,
    OnChange {
        ranks: HashMap<u32, (Frame, Instant)>,
        min_interval: Duration,
        max_interval: Duration,
    },
}

const DEFAULT_INTERVALS: (Duration, Duration) =
    (Duration::from_millis(10), Duration::from_millis(500));

fn interval_from_env(name: &'static str, default: Duration) -> Result<Duration> {
    match std::env::var(name) {
        Ok(value) if value.trim().is_empty() => Ok(default),
        Ok(value) => value
            .trim()
            .parse()
            .map(Duration::from_millis)
            .with_context(|| format!("{name} must be an unsigned integer in milliseconds")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error).context(name),
    }
}

fn publish_intervals_from_env() -> Result<(Duration, Duration)> {
    let min = interval_from_env(DYN_FPM_MIN_PUBLISH_INTERVAL_MS, DEFAULT_INTERVALS.0)?;
    let max = interval_from_env(DYN_FPM_MAX_PUBLISH_INTERVAL_MS, DEFAULT_INTERVALS.1)?;
    ensure!(
        min <= max,
        "{DYN_FPM_MIN_PUBLISH_INTERVAL_MS} must not exceed {DYN_FPM_MAX_PUBLISH_INTERVAL_MS}"
    );
    Ok((min, max))
}

impl PublishPolicy {
    pub(super) fn from_env() -> Self {
        let value = std::env::var_os(DYN_FPM_PUBLISH_MODE).unwrap_or_else(|| "on_change".into());
        match value.to_str().map(str::trim) {
            Some(mode) if mode.eq_ignore_ascii_case("on_change") => {
                let (min_interval, max_interval) = publish_intervals_from_env().unwrap_or_else(|error| {
                    tracing::warn!(%error, min_ms = DEFAULT_INTERVALS.0.as_millis(), max_ms = DEFAULT_INTERVALS.1.as_millis(), "Invalid FPM publish intervals, using defaults");
                    DEFAULT_INTERVALS
                });
                Self::OnChange {
                    ranks: HashMap::new(),
                    min_interval,
                    max_interval,
                }
            }
            Some(mode) if mode.eq_ignore_ascii_case("full") => Self::Full,
            _ => {
                tracing::warn!(
                    variable = DYN_FPM_PUBLISH_MODE,
                    ?value,
                    "Invalid FPM publish mode, using full"
                );
                Self::Full
            }
        }
    }

    pub(super) fn is_on_change(&self) -> bool {
        matches!(self, Self::OnChange { .. })
    }

    pub(super) fn should_publish(&self, frame: Option<&Frame>) -> bool {
        let (
            Self::OnChange {
                ranks,
                min_interval,
                max_interval,
            },
            Some(frame),
        ) = (self, frame)
        else {
            // Full mode, unknown schema, or opaque legacy payload.
            return true;
        };
        ranks.get(&frame.dp_rank).is_none_or(|(last, sent)| {
            let elapsed = sent.elapsed();
            elapsed >= *min_interval && (elapsed >= *max_interval || frame.changed_since(last))
        })
    }

    fn refresh_at(&self, rank: u32, first_input: Instant) -> Option<Instant> {
        let Self::OnChange {
            ranks,
            max_interval,
            ..
        } = self
        else {
            return None;
        };
        ranks
            .get(&rank)
            .map_or(first_input, |(_, sent)| *sent)
            .checked_add(*max_interval)
    }

    // Evaluate once per complete iteration. Partial arrivals only check the cached deadline.
    fn group_ready_at<'a>(
        &self,
        batch: impl Iterator<Item = &'a Frame>,
        now: Instant,
    ) -> Option<Instant> {
        let Self::OnChange {
            ranks,
            min_interval,
            max_interval,
        } = self
        else {
            return Some(now);
        };
        let mut earliest = now;
        let mut refresh: Option<Instant> = None;
        let mut changed = false;
        for frame in batch {
            if let Some((last, sent)) = ranks.get(&frame.dp_rank) {
                earliest = earliest.max(sent.checked_add(*min_interval)?);
                if let Some(due) = sent.checked_add(*max_interval) {
                    refresh = Some(refresh.map_or(due, |old| old.min(due)));
                }
                changed |= last.iteration_id.is_none()
                    || frame.iteration_id < last.iteration_id
                    || frame.load_changed(last);
            } else {
                changed = true;
            }
        }
        if changed {
            Some(earliest)
        } else {
            refresh.map(|due| due.max(earliest))
        }
    }

    fn sent(&mut self, frame: Option<Frame>) {
        if let (Self::OnChange { ranks, .. }, Some(frame)) = (self, frame) {
            ranks.insert(frame.dp_rank, (frame, Instant::now()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serialize_fpm_into;
    use dynamo_mocker::common::protocols::ForwardPassSnapshot;

    fn decode_pass() -> PendingFpm {
        PendingFpm {
            snapshot: ForwardPassSnapshot {
                wall_time_secs: 0.01,
                num_decode_requests: 64,
                ..Default::default()
            },
            iteration_id: None,
            dp_rank: 0,
            counter_id: 1,
            passes: Default::default(),
        }
    }

    fn policy_from_env(mode: Option<&str>, min: Option<&str>, max: Option<&str>) -> PublishPolicy {
        temp_env::with_vars(
            [
                (DYN_FPM_PUBLISH_MODE, mode),
                (DYN_FPM_MIN_PUBLISH_INTERVAL_MS, min),
                (DYN_FPM_MAX_PUBLISH_INTERVAL_MS, max),
            ],
            PublishPolicy::from_env,
        )
    }

    #[test]
    fn publish_mode_from_env() {
        for (value, on_change) in [
            (None, true),
            (Some(" full "), false),
            (Some("FULL"), false),
            (Some(" ON_Change "), true),
            (Some("on_change"), true),
            (Some("on-change"), false),
        ] {
            assert_eq!(policy_from_env(value, None, None).is_on_change(), on_change);
        }
    }

    #[test]
    fn blank_intervals_use_individual_defaults_and_invalid_pairs_use_both_defaults() {
        for (min, max, expected) in [
            (None, None, (10, 500)),
            (Some(""), Some(" 200 "), (10, 200)),
            (Some("50"), Some("  "), (50, 500)),
            (Some("0"), Some("0"), (0, 0)),
            (Some("-1"), Some("200"), (10, 500)),
            (Some("50"), Some("abc"), (10, 500)),
            (Some("501"), None, (10, 500)),
        ] {
            let PublishPolicy::OnChange {
                min_interval,
                max_interval,
                ..
            } = policy_from_env(Some("on_change"), min, max)
            else {
                panic!("expected on_change");
            };
            assert_eq!(
                (min_interval.as_millis(), max_interval.as_millis()),
                expected
            );
        }
        assert!(!policy_from_env(Some("full"), Some("50"), Some("bad")).is_on_change());
    }

    #[test]
    fn changes_use_last_published_load() {
        let mut pending = decode_pass();
        let previous = Frame::from_direct(&pending);
        let select = |pending: &PendingFpm| Frame::from_direct(pending).changed_since(&previous);
        assert!(!select(&pending));
        pending.snapshot.num_decode_requests = 79;
        assert!(!select(&pending));
        pending.snapshot.num_decode_requests = 80;
        assert!(select(&pending));
        pending.snapshot.num_decode_requests = 48;
        assert!(select(&pending));
        pending.snapshot.num_decode_requests = 64;
        pending.snapshot.num_queued_prefill = 1;
        assert!(select(&pending));
        pending.snapshot.num_queued_prefill = 0;
        pending.snapshot.sum_prefill_tokens = 256;
        assert!(select(&pending));
    }

    #[test]
    fn token_pressure_can_change_while_request_counts_stay_constant() {
        let mut pending = decode_pass();
        pending.snapshot.num_queued_prefill = 2;
        pending.snapshot.num_queued_decode = 1;
        pending.snapshot.sum_queued_prefill_tokens = 800;
        pending.snapshot.sum_decode_kv_tokens = 8_000;
        pending.snapshot.sum_queued_decode_kv_tokens = 400;
        let last = Frame::from_direct(&pending);
        let check = |pending: &PendingFpm| {
            let mut bytes = Vec::new();
            serialize_fpm_into(
                &mut bytes,
                &pending.snapshot,
                "worker",
                0,
                2,
                None,
                pending.passes,
            )
            .unwrap();
            for frame in [
                Frame::from_direct(pending),
                Frame::from_relay(&bytes).unwrap(),
            ] {
                assert!(frame.changed_since(&last));
            }
        };
        pending.snapshot.sum_queued_prefill_tokens = 80_000;
        check(&pending);
        pending.snapshot.sum_queued_prefill_tokens = 800;
        pending.snapshot.sum_decode_kv_tokens = 12_000;
        check(&pending);
        pending.snapshot.sum_decode_kv_tokens = 8_000;
        pending.snapshot.sum_queued_decode_kv_tokens = 2_000;
        check(&pending);
    }

    #[tokio::test(start_paused = true)]
    async fn synchronized_ranks_retain_common_frames_despite_different_loads() {
        let mut policy = policy_from_env(Some("on_change"), Some("0"), Some("100"));
        let mut pending = decode_pass();
        for id in 0..=33 {
            pending.iteration_id = Some(id);
            for rank in 0..2 {
                // Rank 1 has no measurement for the first step of each group.
                if rank == 1 && id % SYNC_ITERATION_STRIDE == 0 {
                    continue;
                }
                pending.dp_rank = rank;
                pending.snapshot.num_decode_requests = if rank == 0 { 64 } else { id as u32 * 8 };
                let frame = Frame::from_direct(&pending);
                let selected = policy.should_publish(Some(&frame));
                if selected {
                    policy.sent(Some(frame));
                }
                if id % SYNC_ITERATION_STRIDE < 2 {
                    assert!(selected, "rank {rank} skipped shared iteration {id}");
                } else if rank == 0 {
                    assert!(!selected);
                }
            }
        }
        pending.iteration_id = Some(0);
        assert!(policy.should_publish(Some(&Frame::from_direct(&pending))));
    }

    #[tokio::test(start_paused = true)]
    async fn configured_intervals_bound_each_rank_from_its_last_successful_send() {
        let mut policy = policy_from_env(Some("on_change"), Some("50"), Some("200"));
        let stable = Frame {
            iteration_id: Some(14),
            ..Frame::from_direct(&decode_pass())
        };
        let heartbeat = Frame {
            wall_time: 0.0,
            ..stable
        };
        let sync = Frame {
            iteration_id: Some(16),
            ..stable
        };
        let mut changed = stable;
        changed.queued_requests.num_prefill_requests = 1;

        assert!(policy.should_publish(Some(&stable)));
        policy.sent(Some(stable));
        tokio::time::advance(Duration::from_millis(49)).await;
        for frame in [&heartbeat, &sync, &changed] {
            assert!(!policy.should_publish(Some(frame)));
        }
        let rank1 = Frame {
            dp_rank: 1,
            ..stable
        };
        assert!(policy.should_publish(Some(&rank1)));
        policy.sent(Some(rank1));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!policy.should_publish(Some(&stable)));
        for frame in [&heartbeat, &sync, &changed] {
            assert!(policy.should_publish(Some(frame)));
        }
        // Rank 1 published later, so the same sync iteration is still inside its minimum.
        assert!(!policy.should_publish(Some(&Frame { dp_rank: 1, ..sync })));
        policy.sent(Some(heartbeat));
        assert!(!policy.should_publish(Some(&stable)));

        tokio::time::advance(Duration::from_millis(198)).await;
        assert!(!policy.should_publish(Some(&rank1)));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(policy.should_publish(Some(&rank1)));
    }

    #[tokio::test(start_paused = true)]
    async fn relay_and_direct_publish_identical_frames_and_retry_failed_sends() {
        let mut pending = decode_pass();
        let mut payload = Vec::new();
        for relay in [false, true] {
            let mut sampler = Sampler::new(policy_from_env(None, Some("0"), Some("100")), 0, 2);
            let mut ready = Vec::new();
            let mut selected = Vec::new();
            // Same-rank steady passes, another rank, heartbeat, first pass after idle.
            for (counter, rank, wall) in [
                (1, 0, 0.01),
                (2, 0, 0.01),
                (3, 0, 0.01),
                (4, 1, 0.01),
                (5, 0, 0.0),
                (6, 0, 0.0),
                (7, 0, 0.01),
            ] {
                pending.counter_id = counter;
                pending.dp_rank = rank;
                pending.snapshot.wall_time_secs = wall;
                serialize_fpm_into(
                    &mut payload,
                    &pending.snapshot,
                    "w",
                    rank,
                    counter,
                    None,
                    pending.passes,
                )
                .unwrap();
                let frame = if relay {
                    Frame::from_relay(&payload).unwrap()
                } else {
                    Frame::from_direct(&pending)
                };
                if let Some((frame, counter)) = sampler.select(Some(frame), counter, &mut ready) {
                    let result = if counter == 1 {
                        Err(anyhow::anyhow!("transport unavailable"))
                    } else {
                        selected.push(counter);
                        Ok(())
                    };
                    sampler.record_send(frame, result);
                }
            }
            assert_eq!(selected, [2, 4, 5, 6, 7]);
            let stable = Frame::from_direct(&pending);
            tokio::time::advance(Duration::from_millis(99)).await;
            assert!(sampler.select(Some(stable), 8, &mut ready).is_none());
            tokio::time::advance(Duration::from_millis(1)).await;
            let (refresh, _) = sampler.select(Some(stable), 9, &mut ready).unwrap();
            sampler.record_send(refresh, Err(anyhow::anyhow!("transport unavailable")));
            let (retry, _) = sampler.select(Some(stable), 10, &mut ready).unwrap();
            sampler.record_send(retry, Ok(()));
            assert!(sampler.select(Some(stable), 11, &mut ready).is_none());
        }
    }

    fn submit(
        sampler: &mut Sampler<()>,
        rank: u32,
        id: Option<u64>,
        decode: u32,
    ) -> Vec<(u32, Option<u64>)> {
        let mut pending = decode_pass();
        pending.dp_rank = rank;
        pending.iteration_id = id;
        pending.snapshot.num_decode_requests = decode;
        let mut ready = Vec::new();
        let single = sampler.select(Some(Frame::from_direct(&pending)), (), &mut ready);
        single
            .into_iter()
            .chain(ready)
            .map(|(frame, ())| {
                sampler.record_send(frame, Ok(()));
                let frame = frame.unwrap();
                (frame.dp_rank, frame.iteration_id)
            })
            .collect()
    }

    #[tokio::test(start_paused = true)]
    async fn default_intervals_limit_changes_at_10_ms_and_refresh_at_500_ms() {
        let mut sampler = Sampler::new(policy_from_env(None, None, None), 0, 1);
        assert_eq!(submit(&mut sampler, 0, None, 1), [(0, None)]);
        tokio::time::advance(Duration::from_millis(9)).await;
        assert!(submit(&mut sampler, 0, None, 0).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(submit(&mut sampler, 0, None, 0), [(0, None)]);
        tokio::time::advance(Duration::from_millis(499)).await;
        assert!(submit(&mut sampler, 0, None, 0).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(submit(&mut sampler, 0, None, 0), [(0, None)]);
    }

    #[tokio::test(start_paused = true)]
    async fn synchronized_ranks_publish_the_same_iteration_at_50_and_100_ms() {
        let mut sampler = Sampler::new(
            policy_from_env(Some("on_change"), Some("50"), Some("100")),
            4,
            2,
        );
        assert!(submit(&mut sampler, 4, Some(1), 8).is_empty());
        assert_eq!(
            submit(&mut sampler, 5, Some(1), 8),
            [(4, Some(1)), (5, Some(1))]
        );

        tokio::time::advance(Duration::from_millis(49)).await;
        // A complete changed group is too early. Rank 5 then misses iteration 3.
        assert!(submit(&mut sampler, 4, Some(2), 8).is_empty());
        assert!(submit(&mut sampler, 5, Some(2), 32).is_empty());
        assert!(submit(&mut sampler, 4, Some(3), 8).is_empty());
        assert!(submit(&mut sampler, 4, Some(4), 8).is_empty());
        assert!(submit(&mut sampler, 4, None, 0).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            submit(&mut sampler, 5, Some(4), 32),
            [(4, Some(4)), (5, Some(4))]
        );

        tokio::time::advance(Duration::from_millis(99)).await;
        assert!(submit(&mut sampler, 4, Some(5), 8).is_empty());
        assert!(submit(&mut sampler, 5, Some(5), 32).is_empty());
        assert!(submit(&mut sampler, 5, Some(6), 32).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            submit(&mut sampler, 4, Some(6), 8),
            [(4, Some(6)), (5, Some(6))]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn unnumbered_streams_keep_independent_clocks_at_50_and_100_ms() {
        let mut sampler = Sampler::new(
            policy_from_env(Some("on_change"), Some("50"), Some("100")),
            0,
            2,
        );
        assert_eq!(submit(&mut sampler, 0, None, 8), [(0, None)]);
        tokio::time::advance(Duration::from_millis(49)).await;
        assert_eq!(submit(&mut sampler, 1, None, 8), [(1, None)]);
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(submit(&mut sampler, 0, None, 32), [(0, None)]);
        assert!(submit(&mut sampler, 1, None, 32).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_restarted_rank_does_not_join_a_late_frame_from_the_previous_run() {
        let mut sampler = Sampler::new(
            policy_from_env(Some("on_change"), Some("0"), Some("100")),
            0,
            2,
        );
        assert!(submit(&mut sampler, 0, Some(1), 8).is_empty());
        assert_eq!(submit(&mut sampler, 1, Some(1), 8).len(), 2);
        for id in 2..=32 {
            assert!(submit(&mut sampler, 0, Some(id), 8).is_empty());
        }
        assert_eq!(
            sampler.groups.as_ref().unwrap().ranks[0].unsent.len(),
            PENDING_ITERATIONS
        );
        assert!(submit(&mut sampler, 0, Some(1), 32).is_empty());
        assert!(submit(&mut sampler, 0, Some(2), 8).is_empty());
        assert!(submit(&mut sampler, 1, Some(2), 8).is_empty());
        assert_eq!(
            submit(&mut sampler, 1, Some(1), 8),
            [(0, Some(1)), (1, Some(1))]
        );
        assert_eq!(
            submit(&mut sampler, 1, Some(2), 8),
            [(0, Some(2)), (1, Some(2))]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn max_prefers_a_retained_common_iteration_then_the_latest_unsent_per_rank() {
        let mut sampler = Sampler::new(policy_from_env(None, Some("50"), Some("100")), 0, 2);
        assert!(submit(&mut sampler, 0, Some(1), 8).is_empty());
        assert_eq!(submit(&mut sampler, 1, Some(1), 8).len(), 2);
        assert!(submit(&mut sampler, 0, Some(2), 8).is_empty());
        assert!(submit(&mut sampler, 1, Some(2), 8).is_empty());
        assert!(submit(&mut sampler, 1, Some(3), 8).is_empty());
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_eq!(
            submit(&mut sampler, 0, Some(4), 8),
            [(0, Some(2)), (1, Some(2))]
        );
        tokio::time::advance(Duration::from_millis(99)).await;
        assert!(submit(&mut sampler, 0, Some(5), 8).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            submit(&mut sampler, 0, Some(6), 8),
            [(0, Some(6)), (1, Some(3))]
        );
        // The quiet rank has nothing new, even after another refresh interval.
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_eq!(submit(&mut sampler, 0, Some(7), 8), [(0, Some(7))]);
        assert!(submit(&mut sampler, 0, Some(8), 8).is_empty());
        tokio::time::advance(Duration::from_millis(50)).await;
        assert_eq!(
            submit(&mut sampler, 1, Some(8), 32),
            [(0, Some(8)), (1, Some(8))]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn rank_that_misses_a_restart_refreshes_and_rejoins() {
        let mut sampler = Sampler::new(policy_from_env(None, Some("50"), Some("100")), 0, 2);
        assert!(submit(&mut sampler, 0, Some(1), 8).is_empty());
        assert_eq!(submit(&mut sampler, 1, Some(1), 8).len(), 2);
        assert!(submit(&mut sampler, 0, Some(20), 8).is_empty());
        assert!(submit(&mut sampler, 0, Some(0), 8).is_empty());
        assert!(submit(&mut sampler, 1, Some(5), 8).is_empty());
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_eq!(
            submit(&mut sampler, 0, Some(6), 8),
            [(0, Some(6)), (1, Some(5))]
        );
        tokio::time::advance(Duration::from_millis(50)).await;
        assert!(submit(&mut sampler, 1, Some(7), 32).is_empty());
        assert_eq!(
            submit(&mut sampler, 0, Some(7), 8),
            [(0, Some(7)), (1, Some(7))]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn first_incomplete_group_uses_independent_refresh_deadlines() {
        let mut sampler = Sampler::new(policy_from_env(None, Some("50"), Some("100")), 0, 2);
        assert!(submit(&mut sampler, 0, Some(1), 8).is_empty());
        tokio::time::advance(Duration::from_millis(49)).await;
        assert!(submit(&mut sampler, 1, Some(11), 8).is_empty());
        tokio::time::advance(Duration::from_millis(51)).await;
        assert_eq!(submit(&mut sampler, 0, Some(2), 8), [(0, Some(2))]);
        tokio::time::advance(Duration::from_millis(48)).await;
        assert!(submit(&mut sampler, 0, Some(3), 8).is_empty());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(submit(&mut sampler, 0, Some(4), 8), [(1, Some(11))]);
    }

    #[tokio::test(start_paused = true)]
    async fn failed_refresh_retries_only_the_unsent_peer_sample() {
        let mut sampler = Sampler::new(policy_from_env(None, Some("50"), Some("100")), 0, 2);
        assert!(submit(&mut sampler, 0, Some(1), 8).is_empty());
        assert!(submit(&mut sampler, 1, Some(2), 8).is_empty());
        tokio::time::advance(Duration::from_millis(100)).await;
        let mut input = decode_pass();
        input.iteration_id = Some(3);
        let mut ready = Vec::new();
        assert!(
            sampler
                .select(Some(Frame::from_direct(&input)), (), &mut ready)
                .is_none()
        );
        assert_eq!(ready.len(), 2);
        for (member, ()) in ready {
            let member = member.unwrap();
            let result = if member.dp_rank == 1 {
                Err(anyhow::anyhow!("send failed"))
            } else {
                Ok(())
            };
            sampler.record_send(Some(member), result);
        }
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(submit(&mut sampler, 0, Some(4), 8).is_empty());
        tokio::time::advance(Duration::from_millis(99)).await;
        assert_eq!(
            submit(&mut sampler, 0, Some(5), 8),
            [(0, Some(5)), (1, Some(2))]
        );
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_eq!(submit(&mut sampler, 0, Some(6), 8), [(0, Some(6))]);
    }

    #[test]
    fn full_mode_and_unrecognized_wire_payloads_pass_through() {
        let pass = Frame::from_direct(&decode_pass());
        for (policy, frame) in [
            (policy_from_env(Some("full"), None, None), Some(pass)),
            (
                policy_from_env(Some("on_change"), Some("50"), None),
                Frame::from_relay(b"opaque"),
            ),
        ] {
            let mut sampler = Sampler::new(policy, 0, 1);
            let mut ready = Vec::new();
            for _ in 0..3 {
                let (frame, ()) = sampler.select(frame, (), &mut ready).unwrap();
                sampler.record_send(frame, Ok(()));
            }
        }
    }
}
