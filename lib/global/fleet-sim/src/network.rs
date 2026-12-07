// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inter-region network: RTT, jitter, shared link bandwidth, per-connection
//! caps, loss, and egress cost.

use std::collections::HashMap;

use crate::config::LinkConfig;

/// Same-region one-way delay.
pub(crate) const LOCAL_ONE_WAY_MS: f64 = 0.5;

/// Deterministic xorshift64* PRNG, so runs are reproducible.
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

/// One direction of a link, with its shared serialization queue.
struct LinkState {
    base_rtt_ms: f64,
    jitter_ms: f64,
    base_bandwidth_gbps: f64,
    per_conn_mbps: Option<f64>,
    base_loss_rate: f64,
    egress_cost_per_gb: f64,
    override_rtt_ms: Option<f64>,
    override_bandwidth_gbps: Option<f64>,
    override_loss_rate: Option<f64>,
    busy_until_ms: f64,
}

impl LinkState {
    fn new(cfg: &LinkConfig) -> Self {
        Self {
            base_rtt_ms: cfg.rtt_ms,
            jitter_ms: cfg.jitter_ms,
            base_bandwidth_gbps: cfg.bandwidth_gbps,
            per_conn_mbps: cfg.per_conn_mbps,
            base_loss_rate: cfg.loss_rate,
            egress_cost_per_gb: cfg.egress_cost_per_gb,
            override_rtt_ms: None,
            override_bandwidth_gbps: None,
            override_loss_rate: None,
            busy_until_ms: 0.0,
        }
    }

    fn effective_rtt_ms(&self) -> f64 {
        self.override_rtt_ms.unwrap_or(self.base_rtt_ms)
    }

    fn effective_bandwidth_bps(&self) -> f64 {
        let bw_gbps = self
            .override_bandwidth_gbps
            .unwrap_or(self.base_bandwidth_gbps)
            .max(0.001);
        let shared = bw_gbps * 1e9;
        match self.per_conn_mbps {
            Some(cap_mbps) => shared.min(cap_mbps.max(0.1) * 1e6),
            None => shared,
        }
    }

    fn effective_loss(&self) -> f64 {
        self.override_loss_rate.unwrap_or(self.base_loss_rate)
    }

    fn transmit(&mut self, now_ms: f64, bytes: u64, rng: &mut Rng) -> Transmission {
        if self.effective_loss() > 0.0 && rng.next_f64() < self.effective_loss() {
            return Transmission {
                delay_ms: self.effective_rtt_ms() * 0.5,
                dropped: true,
                cost_usd: 0.0,
            };
        }
        let jitter = if self.jitter_ms > 0.0 {
            (rng.next_f64() * 2.0 - 1.0) * self.jitter_ms
        } else {
            0.0
        };
        let prop_ms = (self.effective_rtt_ms() * 0.5 + jitter).max(0.05);
        let ser_ms = ((bytes as f64) * 8.0 / self.effective_bandwidth_bps()) * 1000.0;
        let queue_start = self.busy_until_ms.max(now_ms);
        let queue_wait_ms = queue_start - now_ms;
        self.busy_until_ms = queue_start + ser_ms;
        Transmission {
            delay_ms: prop_ms + queue_wait_ms + ser_ms,
            dropped: false,
            cost_usd: (bytes as f64 / GIB) * self.egress_cost_per_gb,
        }
    }
}

pub(crate) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Transmission {
    pub(crate) delay_ms: f64,
    pub(crate) dropped: bool,
    pub(crate) cost_usd: f64,
}

/// Directional links between every pair of regions. Unlisted reverse
/// directions mirror the listed one; unlisted pairs use the defaults.
pub(crate) struct Network {
    links: HashMap<(String, String), LinkState>,
    default_rtt_ms: f64,
}

impl Network {
    pub(crate) fn new(
        links: &[LinkConfig],
        regions: &[String],
        default_rtt_ms: f64,
        default_bandwidth_gbps: f64,
    ) -> Self {
        let mut states = HashMap::new();
        for l in links {
            states.insert(
                (l.from_region.clone(), l.to_region.clone()),
                LinkState::new(l),
            );
        }
        for l in links {
            states
                .entry((l.to_region.clone(), l.from_region.clone()))
                .or_insert_with(|| LinkState::new(l));
        }
        for r1 in regions {
            for r2 in regions {
                if r1 != r2 {
                    states.entry((r1.clone(), r2.clone())).or_insert_with(|| {
                        LinkState::new(&LinkConfig {
                            from_region: r1.clone(),
                            to_region: r2.clone(),
                            rtt_ms: default_rtt_ms,
                            jitter_ms: 0.0,
                            bandwidth_gbps: default_bandwidth_gbps,
                            per_conn_mbps: None,
                            loss_rate: 0.0,
                            egress_cost_per_gb: 0.0,
                        })
                    });
                }
            }
        }
        Self {
            links: states,
            default_rtt_ms,
        }
    }

    pub(crate) fn rtt_ms(&self, from: &str, to: &str) -> f64 {
        self.links
            .get(&(from.to_string(), to.to_string()))
            .map(LinkState::effective_rtt_ms)
            .unwrap_or(self.default_rtt_ms)
    }

    /// One-way propagation delay, without queueing, for control messages.
    pub(crate) fn one_way_ms(&self, from: &str, to: &str) -> f64 {
        if from == to {
            LOCAL_ONE_WAY_MS
        } else {
            self.rtt_ms(from, to) * 0.5
        }
    }

    /// Send `bytes` of request or response payload from `from` to `to`.
    pub(crate) fn transmit(
        &mut self,
        from: &str,
        to: &str,
        now_ms: f64,
        bytes: u64,
        rng: &mut Rng,
    ) -> Transmission {
        if from == to {
            return Transmission {
                delay_ms: LOCAL_ONE_WAY_MS,
                dropped: false,
                cost_usd: 0.0,
            };
        }
        match self.links.get_mut(&(from.to_string(), to.to_string())) {
            Some(link) => link.transmit(now_ms, bytes, rng),
            None => Transmission {
                delay_ms: self.default_rtt_ms * 0.5,
                dropped: false,
                cost_usd: 0.0,
            },
        }
    }

    /// Override both directions of a link; `None` keeps the current value,
    /// except loss, which is always replaced.
    pub(crate) fn degrade(
        &mut self,
        a: &str,
        b: &str,
        rtt_ms: Option<f64>,
        bandwidth_gbps: Option<f64>,
        loss_rate: Option<f64>,
    ) {
        for pair in [
            (a.to_string(), b.to_string()),
            (b.to_string(), a.to_string()),
        ] {
            if let Some(link) = self.links.get_mut(&pair) {
                if let Some(rtt) = rtt_ms {
                    link.override_rtt_ms = Some(rtt);
                }
                if let Some(bw) = bandwidth_gbps {
                    link.override_bandwidth_gbps = Some(bw);
                }
                link.override_loss_rate = loss_rate;
            }
        }
    }

    pub(crate) fn restore(&mut self, a: &str, b: &str) {
        for pair in [
            (a.to_string(), b.to_string()),
            (b.to_string(), a.to_string()),
        ] {
            if let Some(link) = self.links.get_mut(&pair) {
                link.override_rtt_ms = None;
                link.override_bandwidth_gbps = None;
                link.override_loss_rate = None;
            }
        }
    }
}
