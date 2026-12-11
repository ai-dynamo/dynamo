// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::future::Future;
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
        self.scheduled_requests
            .changed(&previous.scheduled_requests)
            || self.queued_requests.changed(&previous.queued_requests)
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

fn interval_from_env(name: &'static str, default_ms: u64) -> Result<Duration> {
    let ms = match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse()
            .with_context(|| format!("{name} must be an unsigned integer in milliseconds"))?,
        Err(std::env::VarError::NotPresent) => default_ms,
        Err(error) => return Err(error).context(name),
    };
    Ok(Duration::from_millis(ms))
}

impl PublishPolicy {
    pub(super) fn from_env() -> Result<Self> {
        let Some(value) = std::env::var_os(DYN_FPM_PUBLISH_MODE) else {
            return Ok(Self::Full);
        };
        Ok(match value.to_str().map(str::trim) {
            Some(mode) if mode.eq_ignore_ascii_case("on_change") => {
                let min_interval = interval_from_env(DYN_FPM_MIN_PUBLISH_INTERVAL_MS, 0)?;
                let max_interval = interval_from_env(DYN_FPM_MAX_PUBLISH_INTERVAL_MS, 100)?;
                ensure!(
                    min_interval <= max_interval,
                    "{DYN_FPM_MIN_PUBLISH_INTERVAL_MS} must not exceed {DYN_FPM_MAX_PUBLISH_INTERVAL_MS}"
                );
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
        })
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

    pub(super) async fn publish(
        &mut self,
        frame: Option<Frame>,
        send: impl Future<Output = Result<()>>,
    ) -> Result<()> {
        send.await?;
        if let (Self::OnChange { ranks, .. }, Some(frame)) = (self, frame) {
            ranks.insert(frame.dp_rank, (frame, Instant::now()));
        }
        Ok(())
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
        }
    }

    fn policy_from_env(
        mode: Option<&str>,
        min: Option<&str>,
        max: Option<&str>,
    ) -> Result<PublishPolicy> {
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
            (None, false),
            (Some(" full "), false),
            (Some("FULL"), false),
            (Some(" ON_Change "), true),
            (Some("on_change"), true),
            (Some("on-change"), false),
        ] {
            assert_eq!(
                policy_from_env(value, None, None).unwrap().is_on_change(),
                on_change
            );
        }
    }

    #[test]
    fn intervals_are_validated_only_for_on_change() {
        for (min, max, invalid) in [
            ("-1", "100", DYN_FPM_MIN_PUBLISH_INTERVAL_MS),
            ("50", "abc", DYN_FPM_MAX_PUBLISH_INTERVAL_MS),
            ("101", "100", DYN_FPM_MIN_PUBLISH_INTERVAL_MS),
        ] {
            let error = policy_from_env(Some("on_change"), Some(min), Some(max))
                .err()
                .unwrap();
            assert!(error.to_string().contains(invalid));
            assert!(
                !policy_from_env(Some("full"), Some(min), Some(max))
                    .unwrap()
                    .is_on_change()
            );
        }
        assert!(policy_from_env(Some("on_change"), Some("0"), Some("0")).is_ok());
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
            serialize_fpm_into(&mut bytes, &pending.snapshot, "worker", 0, 2, None).unwrap();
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
    async fn synchronized_ranks_retain_common_frames_despite_different_loads() -> Result<()> {
        let mut policy = policy_from_env(Some("on_change"), None, None)?;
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
                    policy.publish(Some(frame), async { Ok(()) }).await?;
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
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn configured_intervals_bound_each_rank_from_its_last_successful_send() -> Result<()> {
        let mut policy = policy_from_env(Some("on_change"), Some("50"), Some("200"))?;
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
        policy.publish(Some(stable), async { Ok(()) }).await?;
        tokio::time::advance(Duration::from_millis(49)).await;
        for frame in [&heartbeat, &sync, &changed] {
            assert!(!policy.should_publish(Some(frame)));
        }
        let rank1 = Frame {
            dp_rank: 1,
            ..stable
        };
        assert!(policy.should_publish(Some(&rank1)));
        policy.publish(Some(rank1), async { Ok(()) }).await?;
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!policy.should_publish(Some(&stable)));
        for frame in [&heartbeat, &sync, &changed] {
            assert!(policy.should_publish(Some(frame)));
        }
        // Rank 1 published later, so the same sync iteration is still inside its minimum.
        assert!(!policy.should_publish(Some(&Frame { dp_rank: 1, ..sync })));
        policy.publish(Some(heartbeat), async { Ok(()) }).await?;
        assert!(!policy.should_publish(Some(&stable)));

        tokio::time::advance(Duration::from_millis(198)).await;
        assert!(!policy.should_publish(Some(&rank1)));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(policy.should_publish(Some(&rank1)));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn relay_and_direct_publish_identical_frames_and_retry_failed_sends() {
        let mut pending = decode_pass();
        let mut payload = Vec::new();
        for relay in [false, true] {
            let mut policy = policy_from_env(Some("on_change"), None, None).unwrap();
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
                serialize_fpm_into(&mut payload, &pending.snapshot, "w", rank, counter, None)
                    .unwrap();
                let frame = if relay {
                    Frame::from_relay(&payload).unwrap()
                } else {
                    Frame::from_direct(&pending)
                };
                if !policy.should_publish(Some(&frame)) {
                    continue;
                }
                let result = policy
                    .publish(Some(frame), async {
                        if counter == 1 {
                            anyhow::bail!("transport unavailable");
                        }
                        selected.push(counter);
                        Ok(())
                    })
                    .await;
                assert_eq!(result.is_err(), counter == 1);
            }
            assert_eq!(selected, [2, 4, 5, 6, 7]);
            let stable = Frame::from_direct(&pending);
            tokio::time::advance(Duration::from_millis(99)).await;
            assert!(!policy.should_publish(Some(&stable)));
            tokio::time::advance(Duration::from_millis(1)).await;
            assert!(policy.should_publish(Some(&stable)));
        }
    }

    #[tokio::test]
    async fn full_mode_and_unrecognized_wire_payloads_pass_through() {
        let pass = Frame::from_direct(&decode_pass());
        let mut sent = 0;
        for (mut policy, frame) in [
            (PublishPolicy::Full, Some(pass)),
            (
                policy_from_env(Some("on_change"), Some("50"), None).unwrap(),
                Frame::from_relay(b"opaque"),
            ),
        ] {
            for _ in 0..3 {
                assert!(policy.should_publish(frame.as_ref()));
                policy
                    .publish(frame, async {
                        sent += 1;
                        Ok(())
                    })
                    .await
                    .unwrap();
            }
        }
        assert_eq!(sent, 6);
    }
}
