// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session affinity decisions proved in Rattle (`lib/router/rattle/session_binding`).

use crate::{AffinityTarget, AffinityVersion, ReplicaApplyOutcome};

/// Mirrors `Target` in `lib/router/rattle/session_binding`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Target {
    worker_id: u64,
    has_rank: bool,
    dp_rank: u32,
}

/// Mirrors `Version` in `lib/router/rattle/session_binding`.
#[repr(C)]
struct Version {
    sequence: u64,
    writer_id: u64,
}

/// Mirrors `Entry` in `lib/router/rattle/session_binding`.
#[repr(C)]
struct Entry {
    initializing: bool,
    expired: bool,
    target: Target,
    version: Version,
}

unsafe extern "C" {
    fn rattle_replica_outcome(entry: &Entry, target: &Target, version: &Version) -> u8;
    fn rattle_rebound_target(bound: &Target, dispatched: &Target, out: &mut Target);
    fn rattle_dispatch_check(bound: &Target, dispatched: &Target) -> u8;
}

impl From<AffinityTarget> for Target {
    fn from(target: AffinityTarget) -> Self {
        Self {
            worker_id: target.worker_id,
            has_rank: target.dp_rank.is_some(),
            dp_rank: target.dp_rank.unwrap_or(0),
        }
    }
}

impl From<Target> for AffinityTarget {
    fn from(target: Target) -> Self {
        AffinityTarget::new(target.worker_id, target.has_rank.then_some(target.dp_rank))
    }
}

impl From<AffinityVersion> for Version {
    fn from(version: AffinityVersion) -> Self {
        Self {
            sequence: version.sequence,
            writer_id: version.writer_id,
        }
    }
}

/// What a replica update does to an occupied entry. `bound` is `None` while the entry is
/// initializing, else the binding's target, version, and whether it has expired.
pub(crate) fn replica_outcome(
    bound: Option<(AffinityTarget, AffinityVersion, bool)>,
    target: AffinityTarget,
    version: AffinityVersion,
) -> ReplicaApplyOutcome {
    let entry = match bound {
        None => Entry {
            initializing: true,
            expired: false,
            target: Target::default(),
            version: Version {
                sequence: 0,
                writer_id: 0,
            },
        },
        Some((existing, existing_version, expired)) => Entry {
            initializing: false,
            expired,
            target: existing.into(),
            version: existing_version.into(),
        },
    };
    // SAFETY: the function reads its three arguments and nothing else.
    let code = unsafe { rattle_replica_outcome(&entry, &target.into(), &version.into()) };
    match code {
        1 => ReplicaApplyOutcome::ReplacedExpired,
        2 => ReplicaApplyOutcome::Refreshed,
        3 => ReplicaApplyOutcome::ReplacedNewer,
        4 => ReplicaApplyOutcome::IgnoredInitializing,
        _ => ReplicaApplyOutcome::IgnoredConflict,
    }
}

pub(crate) fn rebound_target(bound: AffinityTarget, dispatched: AffinityTarget) -> AffinityTarget {
    let mut out = Target::default();
    // SAFETY: the function reads its first two arguments and writes only the third.
    unsafe { rattle_rebound_target(&bound.into(), &dispatched.into(), &mut out) };
    out.into()
}

/// Why a hard-mode dispatch went somewhere its session isn't bound, if it did.
pub(crate) enum DispatchMismatch {
    Worker,
    Rank,
    NoRank,
}

pub(crate) fn dispatch_check(
    bound: AffinityTarget,
    dispatched: AffinityTarget,
) -> Option<DispatchMismatch> {
    // SAFETY: the function reads its two arguments and nothing else.
    match unsafe { rattle_dispatch_check(&bound.into(), &dispatched.into()) } {
        0 => None,
        1 => Some(DispatchMismatch::Worker),
        2 => Some(DispatchMismatch::Rank),
        _ => Some(DispatchMismatch::NoRank),
    }
}
