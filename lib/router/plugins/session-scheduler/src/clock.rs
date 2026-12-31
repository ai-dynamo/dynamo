// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler's one source of time.
//!
//! Every time the plugin reads (due times, hold deadlines, idle end, rotation, steering windows,
//! the sweep, the decision logs' `t`) comes from a [`Clock`]. In the router the clock is the
//! classifier context's ([`RequestClassifierContext::now`]): a live router gives
//! `tokio::time::Instant::now`, offline replay gives its virtual clock, so the same scheduler runs
//! at simulated speed there and the same input gives the same decisions. Tests use
//! [`Clock::manual`]. `tests/no_system_clock.rs` fails if any other module reads the system clock
//! outside its tests.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::RequestClassifierContext;
use tokio::time::Instant;

/// A source of `Instant`s on the host's clock (the clock of `ingress_at` and `queued_at`).
#[derive(Clone)]
pub struct Clock {
    now: Arc<dyn Fn() -> Instant + Send + Sync>,
}

impl Clock {
    /// The classifier context's clock: tokio's in a live router, the virtual clock in replay.
    pub fn from_context(context: &RequestClassifierContext) -> Self {
        let context = context.clone();
        Self::from_fn(move || context.now())
    }

    /// Tokio's clock, which follows paused time in tests.
    pub fn tokio() -> Self {
        Self::from_fn(Instant::now)
    }

    pub fn from_fn(now: impl Fn() -> Instant + Send + Sync + 'static) -> Self {
        Self { now: Arc::new(now) }
    }

    /// A clock moved only by hand, from a fixed origin.
    pub fn manual() -> (Self, ManualClock) {
        let hand = ManualClock {
            origin: Instant::now(),
            nanos: Arc::new(AtomicU64::new(0)),
        };
        let reader = hand.clone();
        (Self::from_fn(move || reader.now()), hand)
    }

    pub fn now(&self) -> Instant {
        (self.now)()
    }
}

impl fmt::Debug for Clock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Clock").finish_non_exhaustive()
    }
}

/// The hand that moves a [`Clock::manual`].
#[derive(Clone, Debug)]
pub struct ManualClock {
    origin: Instant,
    nanos: Arc<AtomicU64>,
}

impl ManualClock {
    pub fn now(&self) -> Instant {
        self.origin + Duration::from_nanos(self.nanos.load(Ordering::Relaxed))
    }

    pub fn advance(&self, by: Duration) {
        let nanos = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        self.nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    /// The origin: the instant the clock read when it was made.
    pub fn origin(&self) -> Instant {
        self.origin
    }
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::with_clock;

    use super::*;

    #[test]
    fn a_manual_clock_moves_only_when_told() {
        let (clock, hand) = Clock::manual();
        let t0 = clock.now();
        assert_eq!(t0, hand.origin());
        hand.advance(Duration::from_secs(90));
        assert_eq!(clock.now() - t0, Duration::from_secs(90));
    }

    #[test]
    fn the_context_clock_is_followed() {
        let (virt, hand) = Clock::manual();
        let context = with_clock(RequestClassifierContext::new(16, Vec::new), move || {
            virt.now()
        });
        let clock = Clock::from_context(&context);
        let t0 = clock.now();
        hand.advance(Duration::from_secs(3600));
        assert_eq!(clock.now() - t0, Duration::from_secs(3600));
    }
}
