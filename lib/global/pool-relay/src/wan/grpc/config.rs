// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::SocketAddr;
use std::time::Duration;

const CBI1_ENVELOPE_HEADROOM: usize = 64 * 1024;
// Keep configured deadlines inside a conservative one-year horizon, below
// Tokio's roughly two-year millisecond timer-wheel range.
const MAX_TIMER_DURATION_MS: u64 = 365 * 24 * 60 * 60 * 1_000;
// Tokio's broadcast channel retains this many load-update messages and rounds the
// allocation up to a power of two. Keep the operator-controlled allocation bounded.
const MAX_LOAD_FANOUT_CAPACITY: usize = 65_536;

/// Plaintext gRPC transport tuning for the Relay publication server.
#[derive(Debug, Clone)]
pub struct PoolRelayGrpcConfig {
    /// Address the gRPC server listens on.
    pub bind: SocketAddr,
    /// Largest gRPC message accepted or sent.
    pub max_message_bytes: usize,
    /// Interval between HTTP/2 keepalive pings, in milliseconds.
    pub keepalive_interval_ms: u64,
    /// Time to wait for a keepalive acknowledgement, in milliseconds.
    pub keepalive_timeout_ms: u64,
    /// How often an idle catalog stream repeats its last pool catalog, in milliseconds.
    pub pool_heartbeat_interval_ms: u64,
    /// How often readiness is repeated to an idle subscriber, in milliseconds.
    pub readiness_heartbeat_interval_ms: u64,
    /// Time allowed for a snapshot to make progress, in milliseconds.
    pub snapshot_progress_timeout_ms: u64,
    /// Length of one serving-load aggregation window, in milliseconds.
    pub load_window_ms: u64,
    /// Per-subscriber serving-load channel capacity.
    pub load_fanout_capacity: usize,
    /// Frames buffered per publication subscriber.
    pub publication_queue_capacity: usize,
    /// Bytes buffered per publication subscriber.
    pub publication_queue_bytes: usize,
    /// Snapshot encodes allowed to run at once.
    pub publication_encoding_concurrency: usize,
    /// Concurrent catalog subscribers.
    pub max_catalog_subscribers: usize,
    /// Concurrent pool publication streams.
    pub max_pool_streams_total: usize,
    /// Subscribers per pool publication.
    pub max_subscribers_per_pool: usize,
    /// Pools with an initialized publication hub.
    pub max_initialized_pool_hubs: usize,
    /// Concurrent readiness subscribers.
    pub max_readiness_subscribers: usize,
    /// Concurrent KV load subscribers.
    pub max_load_subscribers: usize,
    /// Concurrent serving-load subscribers.
    pub max_serving_load_subscribers: usize,
}

impl PoolRelayGrpcConfig {
    /// Plaintext gRPC transport configuration with default tuning bounds.
    pub fn new(bind: SocketAddr) -> Self {
        Self {
            bind,
            max_message_bytes: 8 * 1024 * 1024,
            keepalive_interval_ms: 20_000,
            keepalive_timeout_ms: 10_000,
            pool_heartbeat_interval_ms: 10_000,
            readiness_heartbeat_interval_ms: 10_000,
            snapshot_progress_timeout_ms: 60_000,
            load_window_ms: 1_000,
            load_fanout_capacity: 16,
            publication_queue_capacity: 16,
            publication_queue_bytes: 16 * 1024 * 1024,
            publication_encoding_concurrency: 2,
            max_catalog_subscribers: 64,
            max_pool_streams_total: 64,
            max_subscribers_per_pool: 64,
            max_initialized_pool_hubs: 64,
            max_readiness_subscribers: 64,
            max_load_subscribers: 64,
            max_serving_load_subscribers: 64,
        }
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        let now = tokio::time::Instant::now();
        for (name, millis) in [
            ("keepalive_interval_ms", self.keepalive_interval_ms),
            ("keepalive_timeout_ms", self.keepalive_timeout_ms),
            (
                "pool_heartbeat_interval_ms",
                self.pool_heartbeat_interval_ms,
            ),
            (
                "readiness_heartbeat_interval_ms",
                self.readiness_heartbeat_interval_ms,
            ),
            (
                "snapshot_progress_timeout_ms",
                self.snapshot_progress_timeout_ms,
            ),
            ("load_window_ms", self.load_window_ms),
        ] {
            anyhow::ensure!(millis != 0, "Pool Relay WAN {name} must be positive");
            anyhow::ensure!(
                millis <= MAX_TIMER_DURATION_MS,
                "Pool Relay WAN {name} value {millis} exceeds the maximum timer duration {MAX_TIMER_DURATION_MS} ms"
            );
            anyhow::ensure!(
                now.checked_add(Duration::from_millis(millis)).is_some(),
                "Pool Relay WAN {name} value {millis} exceeds the Tokio instant range"
            );
        }
        anyhow::ensure!(
            self.load_fanout_capacity != 0
                && self.publication_queue_capacity != 0
                && self.publication_encoding_concurrency != 0,
            "Pool Relay WAN queue and encoding limits must be positive"
        );
        anyhow::ensure!(
            self.max_catalog_subscribers != 0
                && self.max_pool_streams_total != 0
                && self.max_subscribers_per_pool != 0
                && self.max_initialized_pool_hubs != 0
                && self.max_readiness_subscribers != 0
                && self.max_load_subscribers != 0
                && self.max_serving_load_subscribers != 0,
            "Pool Relay WAN stream and publication limits must be positive"
        );
        anyhow::ensure!(
            self.load_fanout_capacity <= MAX_LOAD_FANOUT_CAPACITY,
            "Pool Relay WAN load_fanout_capacity {} exceeds the maximum buffered update capacity {}",
            self.load_fanout_capacity,
            MAX_LOAD_FANOUT_CAPACITY
        );
        for (name, capacity) in [
            (
                "publication_queue_capacity",
                self.publication_queue_capacity,
            ),
            (
                "publication_encoding_concurrency",
                self.publication_encoding_concurrency,
            ),
            ("max_catalog_subscribers", self.max_catalog_subscribers),
            ("max_pool_streams_total", self.max_pool_streams_total),
            ("max_initialized_pool_hubs", self.max_initialized_pool_hubs),
            ("max_readiness_subscribers", self.max_readiness_subscribers),
            ("max_load_subscribers", self.max_load_subscribers),
            (
                "max_serving_load_subscribers",
                self.max_serving_load_subscribers,
            ),
        ] {
            anyhow::ensure!(
                capacity <= tokio::sync::Semaphore::MAX_PERMITS,
                "Pool Relay WAN {name} value {capacity} exceeds the Tokio semaphore limit {}",
                tokio::sync::Semaphore::MAX_PERMITS
            );
        }
        let minimum_message =
            super::protocol::wire::images::IMAGES_MAX_FRAME_BYTES + CBI1_ENVELOPE_HEADROOM;
        anyhow::ensure!(
            self.max_message_bytes >= minimum_message,
            "Pool Relay WAN max_message_bytes {} is below the CBI1 frame requirement {}",
            self.max_message_bytes,
            minimum_message
        );
        let minimum_queue = super::protocol::wire::images::IMAGES_MAX_FRAME_BYTES + 256;
        anyhow::ensure!(
            self.publication_queue_bytes >= minimum_queue,
            "Pool Relay WAN publication_queue_bytes {} cannot hold one maximum frame of {} bytes",
            self.publication_queue_bytes,
            minimum_queue
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> PoolRelayGrpcConfig {
        PoolRelayGrpcConfig::new("127.0.0.1:0".parse().unwrap())
    }

    #[test]
    fn transport_configuration_validates_bounds_and_preserves_bind() {
        let wildcard: SocketAddr = "0.0.0.0:5561".parse().unwrap();
        let config = PoolRelayGrpcConfig::new(wildcard);
        assert_eq!(config.bind, wildcard);
        config.validate().unwrap();

        let mut max_timers = valid_config();
        max_timers.keepalive_interval_ms = MAX_TIMER_DURATION_MS;
        max_timers.keepalive_timeout_ms = MAX_TIMER_DURATION_MS;
        max_timers.pool_heartbeat_interval_ms = MAX_TIMER_DURATION_MS;
        max_timers.readiness_heartbeat_interval_ms = MAX_TIMER_DURATION_MS;
        max_timers.snapshot_progress_timeout_ms = MAX_TIMER_DURATION_MS;
        max_timers.load_window_ms = MAX_TIMER_DURATION_MS;
        max_timers.validate().unwrap();

        let above_semaphore_limit = tokio::sync::Semaphore::MAX_PERMITS.checked_add(1).unwrap();
        let cases: &[(&str, fn(&mut PoolRelayGrpcConfig), &str)] = &[
            (
                "zero max_pool_streams_total",
                |c| c.max_pool_streams_total = 0,
                "positive",
            ),
            (
                "zero max_subscribers_per_pool",
                |c| c.max_subscribers_per_pool = 0,
                "positive",
            ),
            (
                "zero max_initialized_pool_hubs",
                |c| c.max_initialized_pool_hubs = 0,
                "positive",
            ),
            (
                "zero max_serving_load_subscribers",
                |c| c.max_serving_load_subscribers = 0,
                "positive",
            ),
            (
                "zero publication_queue_capacity",
                |c| c.publication_queue_capacity = 0,
                "positive",
            ),
            (
                "zero keepalive_timeout_ms",
                |c| c.keepalive_timeout_ms = 0,
                "keepalive_timeout_ms",
            ),
            (
                "zero snapshot_progress_timeout_ms",
                |c| c.snapshot_progress_timeout_ms = 0,
                "snapshot_progress_timeout_ms",
            ),
            (
                "undersized max_message_bytes",
                |c| {
                    c.max_message_bytes =
                        super::super::protocol::wire::images::IMAGES_MAX_FRAME_BYTES
                },
                "max_message_bytes",
            ),
            (
                "undersized publication_queue_bytes",
                |c| {
                    c.publication_queue_bytes =
                        super::super::protocol::wire::images::IMAGES_MAX_FRAME_BYTES
                },
                "publication_queue_bytes",
            ),
            (
                "excessive load_fanout_capacity",
                |c| c.load_fanout_capacity = MAX_LOAD_FANOUT_CAPACITY + 1,
                "load_fanout_capacity",
            ),
            (
                "excessive keepalive_interval_ms",
                |c| c.keepalive_interval_ms = u64::MAX,
                "keepalive_interval_ms",
            ),
            (
                "excessive keepalive_timeout_ms",
                |c| c.keepalive_timeout_ms = u64::MAX,
                "keepalive_timeout_ms",
            ),
            (
                "excessive pool_heartbeat_interval_ms",
                |c| c.pool_heartbeat_interval_ms = u64::MAX,
                "pool_heartbeat_interval_ms",
            ),
            (
                "excessive readiness_heartbeat_interval_ms",
                |c| c.readiness_heartbeat_interval_ms = u64::MAX,
                "readiness_heartbeat_interval_ms",
            ),
            (
                "excessive snapshot_progress_timeout_ms",
                |c| c.snapshot_progress_timeout_ms = u64::MAX,
                "snapshot_progress_timeout_ms",
            ),
            (
                "excessive load_window_ms",
                |c| c.load_window_ms = u64::MAX,
                "load_window_ms",
            ),
        ];
        for (name, mutate, expected_substring) in cases {
            let mut invalid = valid_config();
            mutate(&mut invalid);
            let error = invalid.validate().unwrap_err().to_string();
            assert!(
                error.contains(expected_substring),
                "{name}: unexpected validation error: {error}"
            );
        }

        for (field, set_above_limit) in [
            (
                "publication_queue_capacity",
                (|c: &mut PoolRelayGrpcConfig, v| c.publication_queue_capacity = v)
                    as fn(&mut PoolRelayGrpcConfig, usize),
            ),
            ("publication_encoding_concurrency", |c, v| {
                c.publication_encoding_concurrency = v
            }),
            ("max_catalog_subscribers", |c, v| {
                c.max_catalog_subscribers = v
            }),
            ("max_pool_streams_total", |c, v| {
                c.max_pool_streams_total = v
            }),
            ("max_initialized_pool_hubs", |c, v| {
                c.max_initialized_pool_hubs = v
            }),
            ("max_readiness_subscribers", |c, v| {
                c.max_readiness_subscribers = v
            }),
            ("max_load_subscribers", |c, v| c.max_load_subscribers = v),
            ("max_serving_load_subscribers", |c, v| {
                c.max_serving_load_subscribers = v
            }),
        ] {
            let mut invalid = valid_config();
            set_above_limit(&mut invalid, above_semaphore_limit);
            let error = invalid.validate().unwrap_err().to_string();
            assert!(error.contains(field), "{field}: {error}");
        }
    }
}
