// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A report of what the sidecar host wires, not a probe of engine behavior.

use std::collections::BTreeMap;

use crate::{DisaggregationMode, EngineConfig, EngineKind};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum Capability {
    KvAwareRouting,
    LoadSnapshot,
    CapacityHints,
    Disaggregation,
    Migration,
    Cancellation,
    HealthCanary,
    Readiness,
    Drain,
    Controls,
    Updates,
    EngineLost,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Status {
    On,
    Off { reason: &'static str },
    NotApplicable,
}

impl Status {
    fn from_wiring(enabled: bool, reason: &'static str) -> Self {
        if enabled {
            Self::On
        } else {
            Self::Off { reason }
        }
    }
}

#[derive(Debug)]
pub struct CapabilityReport(BTreeMap<Capability, Status>);

/// Observations from the sidecar host's startup. Conformance supplies the same
/// declarations without starting publishers or registering routes.
#[derive(Default)]
pub(crate) struct Observations {
    pub(crate) kv_event_sources: bool,
    pub(crate) snapshot_ranks: bool,
    pub(crate) health_canary: bool,
    pub(crate) readiness: bool,
    pub(crate) controls: bool,
    pub(crate) updates: bool,
}

impl CapabilityReport {
    pub fn status(&self, capability: Capability) -> Status {
        self.0[&capability]
    }

    pub(crate) fn for_worker(
        kind: &EngineKind,
        config: &EngineConfig,
        kv_routing_enabled: bool,
        mode: DisaggregationMode,
        observed: &Observations,
    ) -> Option<Self> {
        let is_llm = match kind {
            EngineKind::Llm(_) => true,
            EngineKind::Raw(_) => false,
            EngineKind::Frames(_) => return None,
        };
        Some(Self::from_wiring(
            is_llm,
            config,
            kv_routing_enabled,
            mode,
            observed,
        ))
    }

    pub(crate) fn from_wiring(
        is_llm: bool,
        config: &EngineConfig,
        kv_routing_enabled: bool,
        mode: DisaggregationMode,
        observed: &Observations,
    ) -> Self {
        use Capability::*;
        use Status::{NotApplicable, Off, On};

        let llm = config.llm.as_ref();
        let kv_routing = if !is_llm {
            NotApplicable
        } else if !kv_routing_enabled {
            Off {
                reason: "disabled in worker configuration",
            }
        } else if !llm
            .and_then(|config| config.kv_cache_block_size)
            .is_some_and(|size| size > 0)
        {
            Off {
                reason: "no positive KV block size",
            }
        } else {
            Status::from_wiring(observed.kv_event_sources, "no KV event sources")
        };
        let load = if kv_routing_enabled {
            Status::from_wiring(observed.snapshot_ranks, "no snapshot ranks")
        } else {
            Off {
                reason: "snapshot publishing disabled with KV routing",
            }
        };
        let on = Status::from_wiring;
        let token_only = |status| if is_llm { status } else { NotApplicable };
        Self(BTreeMap::from([
            (KvAwareRouting, kv_routing),
            (LoadSnapshot, load),
            (
                CapacityHints,
                token_only(on(
                    llm.is_some_and(|c| {
                        c.total_kv_blocks.is_some_and(|n| n > 0)
                            || c.max_num_seqs.is_some_and(|n| n > 0)
                            || c.max_num_batched_tokens.is_some_and(|n| n > 0)
                    }),
                    "no capacity hints advertised",
                )),
            ),
            (
                Disaggregation,
                token_only(on(
                    mode != DisaggregationMode::Aggregated,
                    "aggregated worker",
                )),
            ),
            (
                Migration,
                token_only(Off {
                    reason: "frontend policy is not available to the worker",
                }),
            ),
            // The adapters propagate cancellation and Worker supervises engine_lost.
            // These do not establish whether an optional backend hook does work.
            (Cancellation, On),
            (
                HealthCanary,
                on(observed.health_canary, "no valid canary payload"),
            ),
            (
                Readiness,
                token_only(on(observed.readiness, "no engine readiness channel")),
            ),
            (
                Drain,
                token_only(on(
                    mode.is_prefill(),
                    "only prefill workers drain KV transfers",
                )),
            ),
            (
                Controls,
                token_only(on(observed.controls, "no engine controls registered")),
            ),
            (
                Updates,
                token_only(on(observed.updates, "no engine updates registered")),
            ),
            (EngineLost, On),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LlmRegistration;

    #[test]
    fn kv_routing_and_snapshot_are_independent() {
        let config = EngineConfig {
            llm: Some(LlmRegistration {
                kv_cache_block_size: Some(16),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut observed = Observations {
            snapshot_ranks: true,
            ..Default::default()
        };
        let report = CapabilityReport::from_wiring(
            true,
            &config,
            true,
            DisaggregationMode::Aggregated,
            &observed,
        );
        assert_eq!(
            report.status(Capability::KvAwareRouting),
            Status::Off {
                reason: "no KV event sources"
            }
        );
        assert_eq!(report.status(Capability::LoadSnapshot), Status::On);

        observed.kv_event_sources = true;
        let report = CapabilityReport::from_wiring(
            true,
            &config,
            true,
            DisaggregationMode::Prefill,
            &observed,
        );
        assert_eq!(report.status(Capability::KvAwareRouting), Status::On);
        assert_eq!(report.status(Capability::Drain), Status::On);
        let report = CapabilityReport::from_wiring(
            false,
            &EngineConfig::default(),
            true,
            DisaggregationMode::Aggregated,
            &observed,
        );
        assert_eq!(
            report.status(Capability::KvAwareRouting),
            Status::NotApplicable
        );
        assert_eq!(report.status(Capability::LoadSnapshot), Status::On);
    }
}
