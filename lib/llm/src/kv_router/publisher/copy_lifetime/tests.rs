// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn event(kind: &str, hashes: &[u64], medium: &str, group: Option<u32>) -> RawKvEvent {
    serde_json::from_value(serde_json::json!({
        "type": kind, "block_hashes": hashes, "medium": medium, "group_idx": group,
        "parent_block_hash": null, "token_ids": [], "block_size": 16
    }))
    .unwrap()
}

struct Harness {
    tracker: CopyLifetimeTracker,
}

impl Harness {
    fn new(idempotent: bool) -> Self {
        let metrics = Arc::new(KvPublisherMetrics::for_test());
        Self {
            tracker: CopyLifetimeTracker::new(Some(metrics.clone()), idempotent),
        }
    }
    fn apply(&mut self, ts: f64, rank: u32, events: Vec<RawKvEvent>) {
        let batch = KvEventBatch {
            ts,
            events,
            data_parallel_rank: Some(rank as i32),
        };
        self.tracker.observe(&batch, rank);
    }
    fn series(&self, rank: u32, tier: StorageTier, group: u32) -> &CopySeries {
        &self.tracker.series[&(rank, tier, Some(group))]
    }
}

#[test]
fn oldest_copy_is_removed_first_including_zero_lifetime() {
    let mut h = Harness::new(false);
    h.apply(1., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(4., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(11., 0, vec![event("BlockRemoved", &[42], "GPU", Some(0))]);
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.lifetime.get_sample_sum(), 10.);
    assert_eq!(s.stores[&42].front(), Some(&4.));
    h.apply(20., 0, vec![event("BlockRemoved", &[42], "GPU", Some(0))]);
    h.apply(20., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(20., 0, vec![event("BlockRemoved", &[42], "GPU", Some(0))]);
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.lifetime.get_sample_count(), 3);
    assert_eq!(s.lifetime.get_sample_sum(), 26.);
    assert_eq!(s.outcomes[Outcome::Stored as usize].get(), 3);
    assert_eq!(s.outcomes[Outcome::Removed as usize].get(), 3);
    assert_eq!(s.resident.get(), 0);
    assert!(s.stores.is_empty());
}

#[test]
fn observation_window_does_not_invent_copies() {
    let mut h = Harness::new(false);
    h.apply(1., 0, vec![event("BlockRemoved", &[1], "GPU", Some(0))]);
    h.apply(3., 0, vec![event("BlockStored", &[2], "GPU", Some(0))]);
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.lifetime.get_sample_count(), 0);
    assert_eq!(s.outcomes[Outcome::RemovedWithoutStore as usize].get(), 1);
    assert_eq!(s.outcomes[Outcome::Stored as usize].get(), 1);
    assert_eq!(s.resident.get(), 1);
}

#[test]
fn clear_is_rank_local_and_drop_preserves_other_listeners() {
    let mut h = Harness::new(false);
    for rank in 0..2 {
        h.apply(1., rank, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    }
    h.apply(
        9.,
        0,
        vec![RawKvEvent::AllBlocksCleared { ownership: None }],
    );
    assert_eq!(h.tracker.series.len(), 2);
    for ((rank, _, _), s) in &h.tracker.series {
        assert_eq!(s.resident.get(), if *rank == 0 { 0 } else { 1 });
        assert_eq!(
            s.outcomes[Outcome::Cleared as usize].get(),
            if *rank == 0 { 1 } else { 0 }
        );
    }
    let mut other = Harness {
        tracker: CopyLifetimeTracker::new(h.tracker.metrics.clone(), false),
    };
    other.apply(1., 1, vec![event("BlockStored", &[99], "GPU", Some(0))]);
    let resident = h.series(1, StorageTier::Device, 0).resident.clone();
    let cleared = h.series(1, StorageTier::Device, 0).outcomes[Outcome::Cleared as usize].clone();
    drop(h.tracker);
    assert_eq!(resident.get(), 1);
    assert_eq!(cleared.get(), 1);
    drop(other);
    assert_eq!(resident.get(), 0);
    assert_eq!(cleared.get(), 2);
}

#[test]
fn exposed_labels_use_storage_tier_and_cache_group_strings() {
    let mut h = Harness::new(false);
    h.apply(1., 0, vec![event("BlockStored", &[1], "CPU", Some(1))]);
    let disk_without_group = event("BlockStored", &[2], "DISK", None);
    h.apply(2., 0, vec![disk_without_group]);

    let metrics = h.tracker.metrics.as_ref().unwrap();
    assert_eq!(
        metrics
            .copies_resident
            .with_label_values(&["host_pinned", "1", "0"])
            .get(),
        1
    );
    assert_eq!(
        metrics
            .copies_resident
            .with_label_values(&["disk", "unknown", "0"])
            .get(),
        1
    );
}

#[test]
fn invalid_durations_consume_copies_and_count_once_without_samples() {
    let mut h = Harness::new(false);
    h.apply(
        10.,
        0,
        vec![event("BlockStored", &[1, 2, 3], "GPU", Some(0))],
    );
    h.apply(9., 0, vec![event("BlockRemoved", &[1], "GPU", Some(0))]);
    h.apply(
        f64::NAN,
        0,
        vec![event("BlockRemoved", &[2], "GPU", Some(0))],
    );
    h.apply(
        f64::INFINITY,
        0,
        vec![event("BlockRemoved", &[3], "GPU", Some(0))],
    );
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.resident.get(), 0);
    assert_eq!(s.outcomes[Outcome::Removed as usize].get(), 0);
    assert_eq!(s.outcomes[Outcome::InvalidTimestamp as usize].get(), 3);
    assert_eq!(s.lifetime.get_sample_count(), 0);
}

#[test]
fn remote_owned_and_unknown_medium_are_excluded() {
    let mut h = Harness::new(false);
    let mut remote = event("BlockStored", &[1], "GPU", Some(0));
    if let RawKvEvent::BlockStored { locality, .. } = &mut remote {
        *locality = Some(Locality::Remote);
    }
    let mut owned = event("BlockStored", &[1], "GPU", Some(0));
    if let RawKvEvent::BlockStored { ownership, .. } = &mut owned {
        *ownership = Some("kvcr".to_string());
    }
    h.apply(
        1.,
        0,
        vec![
            remote,
            owned,
            event("BlockStored", &[1], "unrecognized", Some(0)),
        ],
    );
    assert!(h.tracker.series.is_empty());
}

#[test]
fn sglang_idempotent_stores_keep_first_timestamp_without_leaking() {
    let mut h = Harness::new(true);
    h.apply(1., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(5., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(9., 0, vec![event("BlockRemoved", &[42], "GPU", Some(0))]);
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.lifetime.get_sample_count(), 1);
    assert_eq!(s.lifetime.get_sample_sum(), 8.);
    assert_eq!(s.resident.get(), 0);
    assert!(s.stores.is_empty());
    assert_eq!(s.outcomes[Outcome::Stored as usize].get(), 1);
    h.apply(100., 0, vec![event("BlockStored", &[42], "GPU", Some(0))]);
    h.apply(101., 0, vec![event("BlockRemoved", &[42], "GPU", Some(0))]);
    let s = h.series(0, StorageTier::Device, 0);
    assert_eq!(s.lifetime.get_sample_count(), 2);
    assert_eq!(s.lifetime.get_sample_sum(), 9.);
    assert_eq!(s.resident.get(), 0);
}
