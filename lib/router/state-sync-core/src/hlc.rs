// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Default upper bound on how far ahead of local wall time a remote HLC
/// timestamp may push this clock. Rejects skewed or corrupt peer timestamps.
pub const DEFAULT_MAX_CLOCK_DRIFT_MS: u64 = 60_000;

pub trait TimeSource: Send + Sync {
    fn now_ms(&self) -> u64;
}

#[derive(Debug, Default)]
pub struct SystemTimeSource;

impl TimeSource for SystemTimeSource {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .try_into()
            .unwrap_or(u64::MAX)
    }
}

#[derive(Debug)]
pub struct ManualTimeSource {
    now_ms: AtomicU64,
}

impl ManualTimeSource {
    pub fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
        }
    }

    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        self.now_ms
            .fetch_add(delta_ms, Ordering::SeqCst)
            .saturating_add(delta_ms)
    }

    pub fn set_ms(&self, value_ms: u64) {
        self.now_ms.store(value_ms, Ordering::SeqCst);
    }
}

impl TimeSource for ManualTimeSource {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct HlcTimestamp {
    pub physical_ms: u64,
    pub logical: u32,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct HlcVersion {
    pub physical_ms: u64,
    pub logical: u32,
    pub writer_id: u64,
}

impl HlcVersion {
    pub fn timestamp(self) -> HlcTimestamp {
        HlcTimestamp {
            physical_ms: self.physical_ms,
            logical: self.logical,
        }
    }
}

pub fn generate_incarnation_id() -> u64 {
    loop {
        let id = fastrand::u64(..);
        if id != 0 {
            return id;
        }
    }
}

pub struct HlcClock {
    writer_id: u64,
    max_drift_ms: u64,
    state: Mutex<HlcTimestamp>,
    time_source: Arc<dyn TimeSource>,
}

impl HlcClock {
    pub fn new(writer_id: u64) -> Self {
        Self::with_time_source(writer_id, Arc::new(SystemTimeSource))
    }

    pub fn with_time_source(writer_id: u64, time_source: Arc<dyn TimeSource>) -> Self {
        Self::with_time_source_and_max_drift(writer_id, time_source, DEFAULT_MAX_CLOCK_DRIFT_MS)
    }

    pub fn with_time_source_and_max_drift(
        writer_id: u64,
        time_source: Arc<dyn TimeSource>,
        max_drift_ms: u64,
    ) -> Self {
        let physical_ms = time_source.now_ms();
        Self {
            writer_id,
            max_drift_ms,
            state: Mutex::new(HlcTimestamp {
                physical_ms,
                logical: 0,
            }),
            time_source,
        }
    }

    pub fn writer_id(&self) -> u64 {
        self.writer_id
    }

    pub fn max_drift_ms(&self) -> u64 {
        self.max_drift_ms
    }

    pub fn now_ms(&self) -> u64 {
        self.time_source.now_ms()
    }

    pub fn current(&self) -> HlcTimestamp {
        *self.state.lock()
    }

    pub fn tick(&self) -> HlcVersion {
        let now = self.time_source.now_ms();
        let mut state = self.state.lock();
        if now > state.physical_ms {
            state.physical_ms = now;
            state.logical = 0;
        } else if let Some(next_logical) = state.logical.checked_add(1) {
            state.logical = next_logical;
        } else {
            state.physical_ms = state.physical_ms.saturating_add(1);
            state.logical = 0;
        }
        HlcVersion {
            physical_ms: state.physical_ms,
            logical: state.logical,
            writer_id: self.writer_id,
        }
    }

    /// Observe a remote HLC timestamp without minting a local event.
    ///
    /// Returns `false` and leaves the local clock unchanged if `remote.physical_ms`
    /// exceeds local wall time by more than `max_drift_ms`.
    pub fn observe(&self, remote: HlcTimestamp) -> bool {
        let now = self.time_source.now_ms();
        if remote.physical_ms > now.saturating_add(self.max_drift_ms) {
            tracing::warn!(
                remote_physical_ms = remote.physical_ms,
                local_now_ms = now,
                max_drift_ms = self.max_drift_ms,
                "ignoring remote HLC timestamp exceeding max drift"
            );
            return false;
        }
        let mut state = self.state.lock();
        if remote.physical_ms > state.physical_ms {
            *state = remote;
        } else if remote.physical_ms == state.physical_ms {
            state.logical = state.logical.max(remote.logical);
        }
        true
    }
}
