// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_metrics::format_instance_id_label;
use dynamo_metrics::prometheus_names::{labels, name_prefix, routing_overhead as names};
use prometheus::{IntCounter, IntCounterVec, IntGauge, Opts, Registry};

#[derive(Default)]
pub(super) struct BatchStats {
    pub received: usize,
    pub duplicate: usize,
    pub wrong_tenant: usize,
    pub missing_key: usize,
    pub unknown_type: usize,
    pub entries: Option<usize>,
}

struct Metrics {
    connected: IntGauge,
    reconnects: IntCounter,
    received: IntCounter,
    filtered: IntCounterVec,
    entries: IntGauge,
    last_event: IntGauge,
}

static METRICS: OnceLock<Metrics> = OnceLock::new();

impl Metrics {
    fn new(router_id: u64) -> Self {
        let id = format_instance_id_label(router_id);
        let opts = |suffix: &str, help: &str| {
            Opts::new(format!("{}_{suffix}", name_prefix::ROUTER), help)
                .const_label(labels::ROUTER_ID, &id)
        };
        let gauge = |name, help| IntGauge::with_opts(opts(name, help)).unwrap();
        let counter = |name, help| IntCounter::with_opts(opts(name, help)).unwrap();
        let filtered = IntCounterVec::new(
            opts(
                names::SHARED_CACHE_EVENTS_FILTERED_TOTAL,
                "Decoded Mooncake events ignored by the subscriber",
            ),
            &[labels::REASON],
        )
        .unwrap();
        for reason in ["duplicate", "wrong_tenant", "missing_key", "unknown_type"] {
            filtered.with_label_values(&[reason]);
        }
        Self {
            connected: gauge(
                names::SHARED_CACHE_CONNECTED,
                "Mooncake subscriptions with a live ZMTP handshake",
            ),
            reconnects: counter(
                names::SHARED_CACHE_RECONNECTS_TOTAL,
                "Successful Mooncake handshakes after the first per subscriber",
            ),
            received: counter(
                names::SHARED_CACHE_EVENTS_RECEIVED_TOTAL,
                "Decoded Mooncake events before filtering",
            ),
            filtered,
            entries: gauge(
                names::SHARED_CACHE_INDEX_ENTRIES,
                "Object, linker page and group entries in active Mooncake indexes",
            ),
            last_event: gauge(
                names::SHARED_CACHE_LAST_EVENT_TIMESTAMP_SECONDS,
                "Unix time in seconds of the latest decoded Mooncake event",
            ),
        }
    }

    fn register(&self, registry: &Registry) -> Result<(), prometheus::Error> {
        registry.register(Box::new(self.connected.clone()))?;
        registry.register(Box::new(self.reconnects.clone()))?;
        registry.register(Box::new(self.received.clone()))?;
        registry.register(Box::new(self.filtered.clone()))?;
        registry.register(Box::new(self.entries.clone()))?;
        registry.register(Box::new(self.last_event.clone()))
    }
}

/// Register alongside the frontend's shared-cache query metrics.
pub fn register_shared_cache_metrics(
    registry: &Registry,
    router_id: u64,
) -> Result<(), prometheus::Error> {
    METRICS
        .get_or_init(|| Metrics::new(router_id))
        .register(registry)
}

/// A subscriber contributes only its own share of the process-wide gauges.
#[derive(Default)]
pub(super) struct Subscription<'a> {
    metrics: Option<&'a Metrics>,
    pub connected: bool,
    ever_connected: bool,
    entries: i64,
}

impl Subscription<'_> {
    pub fn handshake(&mut self) {
        if self.connected {
            return;
        }
        self.connected = true;
        if let Some(m) = self.metrics.or_else(|| METRICS.get()) {
            self.metrics = Some(m);
            m.connected.inc();
            if self.ever_connected {
                m.reconnects.inc();
            }
        }
        self.ever_connected = true;
    }

    pub fn disconnect(&mut self) {
        if self.connected
            && let Some(m) = self.metrics
        {
            m.connected.dec();
            m.entries.sub(self.entries);
        }
        self.connected = false;
        self.entries = 0;
    }

    pub fn set_entries(&mut self, entries: usize) {
        if let Some(m) = self.metrics {
            m.entries.add(entries as i64 - self.entries);
            self.entries = entries as i64;
        }
    }

    pub fn observe(&mut self, batch: BatchStats) {
        let Some(m) = self.metrics else { return };
        if let Some(entries) = batch.entries {
            self.set_entries(entries);
        }
        if batch.received == 0 {
            return;
        }
        m.received.inc_by(batch.received as u64);
        if let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) {
            m.last_event.set(now.as_secs() as i64);
        }
        for (reason, count) in [
            ("duplicate", batch.duplicate),
            ("wrong_tenant", batch.wrong_tenant),
            ("missing_key", batch.missing_key),
            ("unknown_type", batch.unknown_type),
        ] {
            if count > 0 {
                m.filtered.with_label_values(&[reason]).inc_by(count as u64);
            }
        }
    }
}

impl Drop for Subscription<'_> {
    fn drop(&mut self) {
        self.disconnect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_cache::{HicacheSharedKvCache, MooncakeKeyLayout, MooncakeObjectEvent};

    #[test]
    fn aggregate_only_live_subscriptions_and_count_filtered_events_once() {
        let metrics = Metrics::new(42);
        let registry = Registry::new();
        metrics.register(&registry).unwrap();
        let families = registry.gather();
        assert_eq!(families.len(), 6);
        assert_eq!(
            families.iter().map(|f| f.get_metric().len()).sum::<usize>(),
            9
        );
        for family in &families {
            let filtered = family.name() == "dynamo_router_shared_cache_events_filtered_total";
            for sample in family.get_metric() {
                let labels = sample.get_label();
                assert_eq!(labels.len(), if filtered { 2 } else { 1 });
                assert!(labels.iter().any(|label| label.name() == labels::ROUTER_ID));
                if filtered {
                    assert!(labels.iter().any(|label| label.name() == labels::REASON));
                }
            }
        }
        let subscription = || Subscription {
            metrics: Some(&metrics),
            ..Default::default()
        };
        let mut a = subscription();
        let mut b = subscription();
        a.handshake();
        b.handshake();
        b.set_entries(3);
        assert_eq!(metrics.connected.get(), 2);
        assert_eq!(metrics.reconnects.get(), 0);
        assert_eq!(metrics.last_event.get(), 0);

        let (_tx, watch) = tokio::sync::watch::channel(Default::default());
        let cache = HicacheSharedKvCache::new(watch);
        let apply = |seq, events| {
            cache.apply_batch(&"default".into(), MooncakeKeyLayout::Hicache, seq, events)
        };
        let stored = || MooncakeObjectEvent {
            event_type: "stored".into(),
            object_key: Some("key".into()),
            group_id: Some("group".into()),
            ..Default::default()
        };
        a.observe(apply(
            1,
            vec![
                stored(),
                MooncakeObjectEvent {
                    tenant_id: "other".into(),
                    ..stored()
                },
                MooncakeObjectEvent {
                    object_key: None,
                    ..stored()
                },
                MooncakeObjectEvent {
                    event_type: "unknown".into(),
                    ..stored()
                },
            ],
        ));
        a.observe(apply(1, vec![stored()]));
        assert_eq!(metrics.entries.get(), 5);
        assert_eq!(metrics.received.get(), 5);
        assert!(metrics.last_event.get() > 0);
        for reason in ["duplicate", "wrong_tenant", "missing_key", "unknown_type"] {
            assert_eq!(metrics.filtered.with_label_values(&[reason]).get(), 1);
        }

        a.observe(apply(
            2,
            vec![MooncakeObjectEvent {
                event_type: "cleared".into(),
                ..Default::default()
            }],
        ));
        assert_eq!(metrics.entries.get(), 3);
        a.disconnect();
        a.handshake();
        assert_eq!(metrics.reconnects.get(), 1);
        drop(b);
        assert_eq!(metrics.entries.get(), 0);
        assert_eq!(metrics.connected.get(), 1);
        drop(a);
        assert_eq!(metrics.connected.get(), 0);
    }
}
