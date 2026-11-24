// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded request diagnostics for Disk-backed KV fetch offers and actions.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_kv_hints::KvHint;
use dynamo_kv_indexer::{
    KvTransferCandidateSource, KvTransferCandidates, ResidencyRoutingSnapshot,
};
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

use crate::kv_hints::{KvCopyLocations, disk_source_endpoint};
use crate::protocols::WorkerConfigLike;
use crate::types::TierOverlapBlocks;

pub(crate) const TARGET: &str = "dynamo_scheduler::disk_kv_hint";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rejection {
    Disabled,
    UnsupportedLookup,
    UnsupportedReceiver,
    UnsupportedSource,
    StaleOwner,
    MissingChain,
    IncompatibleProtocol,
    IncompatibleTopology,
    NotSelected,
    Policy,
}

impl Rejection {
    fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::UnsupportedLookup => "unsupported_lookup",
            Self::UnsupportedReceiver => "unsupported_receiver",
            Self::UnsupportedSource => "unsupported_source",
            Self::StaleOwner => "stale_owner",
            Self::MissingChain => "missing_chain",
            Self::IncompatibleProtocol => "incompatible_protocol",
            Self::IncompatibleTopology => "incompatible_topology",
            Self::NotSelected => "not_selected",
            Self::Policy => "policy",
        }
    }
}

pub(crate) fn enabled() -> bool {
    tracing::enabled!(target: TARGET, tracing::Level::DEBUG)
}

fn record(stage: &'static str, outcome: &'static str, request_id: Option<&str>) {
    tracing::debug!(target: TARGET, stage, outcome, request_id, "Disk KV hint decision");
}

pub(crate) fn rejected(stage: &'static str, reason: Rejection, request_id: Option<&str>) {
    tracing::debug!(
        target: TARGET,
        stage,
        outcome = "rejected",
        reason = reason.as_str(),
        request_id,
        "Disk KV hint decision"
    );
}

pub(crate) fn lookup(
    stage: &'static str,
    request_id: Option<&str>,
    overlap: &TierOverlapBlocks,
    candidates: Option<&KvTransferCandidates>,
    blocked: Option<Rejection>,
    current_snapshot: impl FnOnce() -> Option<Arc<ResidencyRoutingSnapshot>>,
) {
    let retained = candidates.is_some_and(|candidates| disk_offers(candidates).next().is_some());
    let matched = retained || overlap.disk.values().any(|&blocks| blocks != 0);
    if matched {
        record(stage, "matched", request_id);
    }
    if retained {
        record(stage, "candidate_retained", request_id);
    } else if matched || blocked == Some(Rejection::UnsupportedLookup) {
        let reason = blocked.unwrap_or_else(|| {
            let published = current_snapshot().is_some_and(|snapshot| {
                snapshot.disk_hint_sources().any(|source| {
                    overlap
                        .disk
                        .get(&source.worker)
                        .is_some_and(|&blocks| blocks != 0)
                })
            });
            if published {
                Rejection::MissingChain
            } else {
                Rejection::UnsupportedSource
            }
        });
        rejected(stage, reason, request_id);
    }
}

// Inspect only the rank the scheduler selected. The retained snapshot has
// already been checked against live publications before the actor scores rows.
pub(crate) fn selection<C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    candidates: &KvTransferCandidates,
    target: WorkerWithDpRank,
    local_frontier: usize,
    request_id: Option<&str>,
) {
    let mut offers = disk_offers(candidates).peekable();
    if offers.peek().is_none() {
        return;
    }
    let reason = offers
        .filter(|&(_, _, end)| end > local_frontier)
        .map(|(owner, start, end)| {
            if start >= end || end > candidates.block_hashes.len() {
                return Rejection::MissingChain;
            }
            if start > local_frontier {
                return Rejection::MissingChain;
            }
            disk_source_endpoint(
                workers,
                owner,
                target,
                candidates.routing_snapshot.as_deref(),
                candidates.routing_snapshot.as_deref(),
            )
            .err()
            .unwrap_or(Rejection::NotSelected)
        })
        .max()
        .unwrap_or(Rejection::NotSelected);
    rejected("selection", reason, request_id);
}

// Attribute the action to the chosen Disk copy by its endpoint and full
// root-aligned prefix. Unrelated plugin actions and legacy fallbacks do not
// count, even if the booking attached a hint.
pub(crate) fn booking(request_id: &str, hint: Option<&KvHint>, locations: &KvCopyLocations<'_>) {
    let emitted = hint.is_some_and(|hint| {
        hint.actions.iter().any(|action| {
            action.action_type == "kv.fetch"
                && action.action_version == "1.0"
                && action
                    .payload
                    .get("source_control_endpoint")
                    .and_then(serde_json::Value::as_str)
                    == Some(locations.source_address())
                && action
                    .payload
                    .get("block_hashes")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|hashes| {
                        let expected = &locations.chain()[..locations.source_prefix_blocks()];
                        hashes.len() == expected.len()
                            && hashes
                                .iter()
                                .zip(expected)
                                .all(|(hash, expected)| hash.as_u64() == Some(expected.0))
                    })
        })
    });
    if emitted {
        record("booking", "emitted", Some(request_id));
    } else {
        rejected("booking", Rejection::Policy, Some(request_id));
    }
}

fn disk_offers(
    candidates: &KvTransferCandidates,
) -> impl Iterator<Item = (dynamo_kv_indexer::ResidencyOwnerKey, usize, usize)> + '_ {
    candidates
        .owner_prefix_blocks
        .iter()
        .map(|&(source, end)| (source, 0, end))
        .chain(
            candidates
                .source_intervals
                .iter()
                .map(|interval| (interval.source, interval.start, interval.end)),
        )
        .filter_map(|(source, start, end)| match source {
            KvTransferCandidateSource::DiskCacheOwner(owner) => Some((owner, start, end)),
            _ => None,
        })
}

#[cfg(test)]
pub(crate) mod capture {
    use super::TARGET;
    use std::sync::{Arc, Mutex};
    use tracing::{Event, Metadata, Subscriber, field, span};

    #[derive(Clone, Default)]
    pub(crate) struct Capture(Arc<Mutex<Vec<Decision>>>);

    #[derive(Debug, Default)]
    struct Decision {
        stage: String,
        outcome: String,
        reason: String,
        request_id: String,
    }

    impl Capture {
        pub(crate) fn assert_decision(&self, stage: &str, outcome: &str, reason: &str) {
            let events = self.0.lock().unwrap();
            assert!(
                events.iter().any(|event| {
                    event.stage == stage && event.outcome == outcome && event.reason == reason
                }),
                "missing {stage} {outcome} {reason} in {events:?}"
            );
            eprintln!("stage={stage} outcome={outcome} reason={reason}");
        }

        pub(crate) fn assert_request_id(&self, stage: &str, request_id: &str) {
            let events = self.0.lock().unwrap();
            assert!(
                events
                    .iter()
                    .any(|event| event.stage == stage && event.request_id == request_id),
                "missing {stage} request_id={request_id} in {events:?}"
            );
        }

        pub(crate) fn clear(&self) {
            self.0.lock().unwrap().clear();
        }
    }

    impl Subscriber for Capture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == TARGET
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut decision = Decision::default();
            event.record(&mut decision);
            self.0.lock().unwrap().push(decision);
        }

        fn enter(&self, _: &span::Id) {}

        fn exit(&self, _: &span::Id) {}
    }

    impl field::Visit for Decision {
        fn record_debug(&mut self, _: &field::Field, _: &dyn std::fmt::Debug) {}

        fn record_str(&mut self, field: &field::Field, value: &str) {
            let output = match field.name() {
                "stage" => &mut self.stage,
                "outcome" => &mut self.outcome,
                "reason" => &mut self.reason,
                "request_id" => &mut self.request_id,
                _ => return,
            };
            *output = value.to_string();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use dynamo_kv_indexer::{
        DiskHintSourceIdentity, ResolvedDiskHintSource, RouterHintSourceMetadata,
    };
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    #[test]
    fn a_disk_match_can_lack_a_retained_chain() {
        let capture = capture::Capture::default();
        let _subscriber = tracing::subscriber::set_default(capture.clone());
        let worker = WorkerWithDpRank::new(1, 0);
        let overlap = TierOverlapBlocks {
            disk: [(worker, 3)].into_iter().collect(),
            ..Default::default()
        };
        lookup(
            "lookup",
            None,
            &overlap,
            None,
            Some(Rejection::Disabled),
            || panic!("the disabled path must not load source metadata"),
        );
        capture.assert_decision("lookup", "matched", "");
        capture.assert_decision("lookup", "rejected", "disabled");

        capture.clear();
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let mut metadata = RouterHintSourceMetadata {
            source_control_endpoint: "tcp://disk:9000".into(),
            worker_type: "decode".into(),
            topology_domains: HashMap::new(),
            remote_fetch_capabilities: Default::default(),
        };
        metadata
            .remote_fetch_capabilities
            .disk
            .insert("adapter.v1".into());
        let source = ResolvedDiskHintSource::new(
            DiskHintSourceIdentity {
                cache_owner_id: owner,
                publisher_id: 1,
                attachment_generation: 1,
                readiness_epoch: 1,
            },
            worker,
            metadata,
        )
        .unwrap();
        lookup("refresh", None, &overlap, None, None, || {
            Some(Arc::new(
                ResidencyRoutingSnapshot::default().with_disk_hint_sources([source]),
            ))
        });
        capture.assert_decision("refresh", "matched", "");
        capture.assert_decision("refresh", "rejected", "missing_chain");
    }
}
