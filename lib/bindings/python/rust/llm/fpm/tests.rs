// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn shared_max_age_reaches_a_captured_clone() {
    let max_age = SharedMaxAge::new(Duration::from_secs(10));
    // What the tracking task captures when it starts.
    let captured = max_age.clone();
    let workers = DashMap::new();
    let now = Instant::now();
    record_fpm(&workers, ("worker".to_string(), 0), None, vec![1], now);
    let later = now + Duration::from_secs(5);
    prune_inactive_workers(&workers, later, captured.get());
    assert!(workers.contains_key("worker"));
    assert_eq!(
        fresh_fpm_snapshot(&workers, later, max_age.get()).unjoined_worker_ids,
        vec!["worker".to_string()]
    );

    max_age.set(Duration::from_secs(2));
    assert_eq!(captured.get(), Duration::from_secs(2));
    assert!(
        fresh_fpm_snapshot(&workers, later, max_age.get())
            .unjoined_worker_ids
            .is_empty()
    );
    prune_inactive_workers(&workers, later, captured.get());
    assert!(!workers.contains_key("worker"));
}

#[test]
fn max_age_rejects_non_positive_and_non_finite() {
    // The pure parser: a PyErr in the test binary would need libpython,
    // which the extension-module build does not link.
    assert_eq!(max_age_from_secs(1.5), Some(Duration::from_millis(1500)));
    assert_eq!(max_age_from_secs(0.0), None);
    assert_eq!(max_age_from_secs(-1.0), None);
    assert_eq!(max_age_from_secs(f64::NAN), None);
    assert_eq!(max_age_from_secs(f64::INFINITY), None);
}

fn active_worker(ranks: Range<u32>, now: Instant) -> WorkerFpm {
    let mut worker = WorkerFpm::default();
    worker.activate(now);
    worker.model_cards.insert(
        card_id(42, None),
        serde_json::json!({
            "runtime_config": {
                "data_parallel_start_rank": ranks.start,
                "data_parallel_size": ranks.len(),
            }
        })
        .to_string(),
    );
    worker
}

#[test]
fn re_registration_discards_prior_lifecycle_samples() {
    let workers = DashMap::new();
    let now = Instant::now();
    workers.insert("worker".to_string(), active_worker(0..2, now));
    record_fpm(&workers, ("worker".to_string(), 0), None, vec![1], now);
    workers.get_mut("worker").unwrap().remove(now);
    let registered_at = now + Duration::from_secs(1);
    workers.get_mut("worker").unwrap().activate(registered_at);
    // A write captured before registration cannot repopulate the new epoch.
    record_fpm(&workers, ("worker".to_string(), 1), None, vec![2], now);
    let health = fresh_fpm_snapshot(&workers, registered_at, Duration::from_secs(2));
    assert!(health.snapshot.is_empty());
    assert_eq!(health.missing_rank_count, 2);
    record_fpm(
        &workers,
        ("worker".to_string(), 0),
        None,
        vec![3],
        registered_at,
    );
    workers
        .get_mut("worker")
        .unwrap()
        .activate(registered_at + Duration::from_secs(1));
    assert_eq!(
        workers.get("worker").unwrap().ranks[&0].latest.payload,
        vec![3]
    );
}

#[test]
fn stale_samples_are_missing_until_a_fresh_idle_heartbeat() {
    let workers = DashMap::new();
    let now = Instant::now();
    workers.insert("worker".to_string(), active_worker(0..1, now));
    record_fpm(&workers, ("worker".to_string(), 0), None, vec![0], now);
    let later = now + Duration::from_secs(2);
    let health = fresh_fpm_snapshot(&workers, later, Duration::from_secs(1));
    assert!(health.snapshot.is_empty());
    assert_eq!(health.stale_rank_count, 1);
    assert_eq!(health.missing_rank_count, 1);
    assert_eq!(workers.get("worker").unwrap().ranks.len(), 1);
    record_fpm(&workers, ("worker".to_string(), 0), None, vec![0], later);
    let health = fresh_fpm_snapshot(&workers, later, Duration::from_secs(1));
    assert_eq!(health.snapshot.len(), 1);
    assert_eq!(health.stale_rank_count, 0);
    assert_eq!(health.missing_rank_count, 0);
}

#[test]
fn partial_dp_pool_reports_missing_ranks_and_unknown_publishers() {
    let workers = DashMap::new();
    let now = Instant::now();
    workers.insert("worker".to_string(), active_worker(4..6, now));
    workers.insert("silent".to_string(), active_worker(0..1, now));
    record_fpm(&workers, ("worker".to_string(), 4), None, vec![1], now);
    record_fpm(&workers, ("orphan".to_string(), 0), None, vec![2], now);
    let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
    assert_eq!(health.snapshot.len(), 1);
    assert_eq!(health.missing_rank_count, 2);
    assert_eq!(health.unjoined_worker_ids, ["orphan"]);
    for (worker, rank) in [("worker", 5), ("silent", 0)] {
        record_fpm(&workers, (worker.to_string(), rank), None, vec![3], now);
    }
    assert_eq!(
        fresh_fpm_snapshot(&workers, now, Duration::from_secs(1)).missing_rank_count,
        0
    );
}

/// A frame as far as the tracker reads it:
/// `{"worker_id": "worker", "dp_rank": <rank>, "iteration_id": <id or nil>}`.
fn frame(rank: i64, iteration_id: Option<u64>) -> Vec<u8> {
    let mut payload = Vec::new();
    rmp::encode::write_map_len(&mut payload, 3).unwrap();
    rmp::encode::write_str(&mut payload, "worker_id").unwrap();
    rmp::encode::write_str(&mut payload, "worker").unwrap();
    rmp::encode::write_str(&mut payload, "dp_rank").unwrap();
    rmp::encode::write_sint(&mut payload, rank).unwrap();
    rmp::encode::write_str(&mut payload, "iteration_id").unwrap();
    match iteration_id {
        Some(id) => drop(rmp::encode::write_uint(&mut payload, id).unwrap()),
        None => rmp::encode::write_nil(&mut payload).unwrap(),
    }
    payload
}

/// The frames that one rank reported: `(seconds after start, iteration id)`.
type Reports<'a> = &'a [(u64, Option<u64>)];

/// The iteration ids that a snapshot shows for a worker after each of
/// its ranks reported its frames.
fn snapshot_iterations<const N: usize>(reports: [Reports; N]) -> [Option<u64>; N] {
    let workers = DashMap::new();
    let start = Instant::now();
    workers.insert("worker".to_string(), active_worker(0..N as u32, start));
    let mut read_at = start;
    for (rank, reports) in (0..).zip(reports) {
        for &(seconds, iteration_id) in reports {
            let received_at = start + Duration::from_secs(seconds);
            read_at = read_at.max(received_at);
            let payload = frame(rank, iteration_id);
            let (key, iteration_id) = extract_fpm_key(&payload).unwrap();
            record_fpm(&workers, key, iteration_id, payload, received_at);
        }
    }
    let health = fresh_fpm_snapshot(&workers, read_at, Duration::from_secs(10));
    std::array::from_fn(|rank| {
        let payload = &health.snapshot[&("worker".to_string(), rank as i64)];
        extract_fpm_key(payload).unwrap().1
    })
}

#[test]
fn snapshot_shows_the_newest_iteration_that_every_rank_reported() {
    // Rank 0 reported as many iterations as the tracker keeps. Rank 1 is
    // behind by all but one of them, then by fewer, then by none.
    let newest = ITERATION_HISTORY as u64;
    let rank0: Vec<_> = (1..=newest).map(|id| (0, Some(id))).collect();
    for newest_of_rank1 in 1..=newest {
        let rank1: Vec<_> = (1..=newest_of_rank1).map(|id| (0, Some(id))).collect();
        assert_eq!(
            snapshot_iterations([&rank0, &rank1]),
            [Some(newest_of_rank1); 2]
        );
    }
}

#[test]
fn snapshot_shows_latest_frames_without_a_usable_common_iteration() {
    let beyond_history: Vec<_> = (0..=ITERATION_HISTORY as u64)
        .map(|id| (0, Some(id)))
        .collect();
    let cases: [[Reports; 2]; 6] = [
        // The latest frame of a rank has no id.
        [&[(0, Some(7)), (0, Some(8))], &[(0, Some(7)), (0, None)]],
        // A frame without an id came after the common iteration.
        [&[(0, Some(7)), (0, None), (0, Some(8))], &[(0, Some(7))]],
        // An iteration that one rank reported before its heartbeat and
        // the other after its own, as an engine that delivers its last
        // iterations late does.
        [
            &[(0, Some(7)), (0, Some(8)), (0, None), (0, Some(9))],
            &[(0, Some(7)), (0, None), (0, Some(8))],
        ],
        // The ranks share no id.
        [&[(0, Some(1)), (0, Some(2))], &[(0, Some(5)), (0, Some(6))]],
        // A frame of the common iteration is past the freshness window.
        [&[(0, Some(7)), (11, Some(8))], &[(11, Some(7))]],
        // Rank 0 no longer holds the common iteration.
        [&beyond_history, &[(0, Some(0))]],
    ];
    for reports in cases {
        let latest = reports.map(|reports| reports.last().unwrap().1);
        assert_eq!(snapshot_iterations(reports), latest);
    }
}

#[test]
fn snapshot_steps_back_only_through_rising_ids() {
    // Iterations that arrive after a heartbeat align among themselves.
    assert_eq!(
        snapshot_iterations([
            &[
                (0, Some(7)),
                (0, None),
                (0, Some(8)),
                (0, Some(9)),
                (0, Some(10))
            ],
            &[(0, Some(7)), (0, None), (0, Some(8)), (0, Some(9))],
        ]),
        [Some(9); 2]
    );
    // Three ranks, each at another iteration.
    assert_eq!(
        snapshot_iterations([
            &[(0, Some(5)), (0, Some(6)), (0, Some(7))],
            &[(0, Some(5)), (0, Some(6))],
            &[(0, Some(5)), (0, Some(6)), (0, Some(7)), (0, Some(8))],
        ]),
        [Some(6); 3]
    );
    // A counter that started again: rank 0's new iteration 3 is not paired
    // with the iteration 3 that rank 1 reported before, whichever rank the
    // search starts from.
    let held = |ids: &[u64]| {
        let mut frames = ids.iter().map(|&id| TrackedFpm {
            payload: Vec::new(),
            received_at: Instant::now(),
            iteration_id: Some(id),
        });
        let mut rank = RankFpm::new(frames.next().unwrap());
        frames.for_each(|frame| rank.push(frame));
        rank
    };
    let rank0 = held(&[3, 4, 5, 0, 1, 2, 3]);
    let rank1 = held(&[3, 4, 5, 0, 1, 2]);
    for ranks in [[(0, &rank0), (1, &rank1)], [(1, &rank1), (0, &rank0)]] {
        assert_eq!(common_iteration(&ranks, |_| true), Some(2));
    }
}

#[test]
fn deeply_nested_frame_does_not_exhaust_the_stack() {
    // {"worker_id": "w", "dp_rank": 0, "x": [[[...]]], "iteration_id": 5}
    let mut payload = Vec::new();
    rmp::encode::write_map_len(&mut payload, 4).unwrap();
    rmp::encode::write_str(&mut payload, "worker_id").unwrap();
    rmp::encode::write_str(&mut payload, "w").unwrap();
    rmp::encode::write_str(&mut payload, "dp_rank").unwrap();
    rmp::encode::write_uint(&mut payload, 0).unwrap();
    rmp::encode::write_str(&mut payload, "x").unwrap();
    payload.extend_from_slice(&[0x91; 100_000]); // an array of one array of ...
    rmp::encode::write_nil(&mut payload).unwrap();
    rmp::encode::write_str(&mut payload, "iteration_id").unwrap();
    rmp::encode::write_uint(&mut payload, 5).unwrap();

    assert_eq!(
        extract_fpm_key(&payload),
        Some((("w".to_string(), 0), None))
    );
}

#[test]
fn key_scan_reads_the_iteration_id_in_any_position() {
    let entry = |key: &str, value: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = Vec::new();
        rmp::encode::write_str(&mut bytes, key).unwrap();
        value(&mut bytes);
        bytes
    };
    let worker = entry("worker_id", &|b| {
        rmp::encode::write_str(b, "worker").unwrap();
    });
    let rank = entry("dp_rank", &|b| {
        rmp::encode::write_uint(b, 3).unwrap();
    });
    let id = entry("iteration_id", &|b| {
        rmp::encode::write_uint(b, 9).unwrap();
    });
    let nil = entry("iteration_id", &|b| {
        rmp::encode::write_nil(b).unwrap();
    });
    let text = entry("iteration_id", &|b| {
        rmp::encode::write_str(b, "9").unwrap();
    });
    let frame = |entries: &[&Vec<u8>]| {
        let mut payload = Vec::new();
        rmp::encode::write_map_len(&mut payload, entries.len() as u32).unwrap();
        for entry in entries {
            payload.extend_from_slice(entry);
        }
        payload
    };
    let key = ("worker".to_string(), 3);
    for (entries, iteration_id) in [
        (vec![&worker, &rank, &id], Some(9)),
        (vec![&id, &worker, &rank], Some(9)),
        (vec![&worker, &rank], None),
        // A value that is not a `u64` is stepped over.
        (vec![&nil, &worker, &rank], None),
        (vec![&worker, &text, &rank], None),
    ] {
        assert_eq!(
            extract_fpm_key(&frame(&entries)),
            Some((key.clone(), iteration_id))
        );
    }
    // An entry that cannot be read ends the scan.
    let cut = frame(&[&worker, &rank, &id]);
    assert_eq!(extract_fpm_key(&cut[..cut.len() - 1]), Some((key, None)));
    assert_eq!(extract_fpm_key(&cut[..worker.len() + 2]), None);
}

#[test]
fn cleanup_reclaims_quiet_workers_without_storing_removed_samples() {
    let workers = DashMap::new();
    let now = Instant::now();
    let mut removed = WorkerFpm::default();
    removed.remove(now + Duration::from_millis(500));
    workers.insert("removed".to_string(), removed);
    record_fpm(&workers, ("removed".to_string(), 0), None, vec![0], now);
    assert_eq!(
        workers.get("removed").unwrap().lifecycle,
        FpmWorkerLifecycle::Removed {
            last_activity: now + Duration::from_millis(500)
        }
    );
    record_fpm(
        &workers,
        ("removed".to_string(), 0),
        None,
        vec![1],
        now + Duration::from_millis(750),
    );
    record_fpm(&workers, ("orphan".to_string(), 0), None, vec![2], now);
    assert!(workers.get("removed").unwrap().ranks.is_empty());
    prune_inactive_workers(
        &workers,
        now + Duration::from_millis(1600),
        Duration::from_secs(1),
    );
    assert!(workers.contains_key("removed"));
    assert!(!workers.contains_key("orphan"));
    prune_inactive_workers(
        &workers,
        now + Duration::from_secs(2),
        Duration::from_secs(1),
    );
    assert!(workers.is_empty());
}

#[test]
fn expected_ranks_use_runtime_config_defaults_and_validation() {
    assert!(expected_fpm_ranks("[]").is_err());
    assert_eq!(expected_fpm_ranks("{}").unwrap(), 0..1);
    assert_eq!(
        expected_fpm_ranks(r#"{"runtime_config":{"unknown_future_field":true}}"#).unwrap(),
        0..1
    );
    assert_eq!(
        expected_fpm_ranks(
            r#"{"runtime_config":{"data_parallel_start_rank":4,"data_parallel_size":2}}"#
        )
        .unwrap(),
        4..6
    );
    for invalid in [0, 4097] {
        assert!(
            expected_fpm_ranks(
                &serde_json::json!({"runtime_config":{"data_parallel_size":invalid}}).to_string()
            )
            .is_err()
        );
    }
    assert!(expected_fpm_ranks(r#"{"runtime_config":{"data_parallel_size":"bad"}}"#).is_err());
}

#[test]
fn card_update_drops_obsolete_rank_and_preserves_valid_sample() {
    let workers = DashMap::new();
    let now = Instant::now();
    workers.insert("42".to_string(), active_worker(4..6, now));
    for rank in [4, 5] {
        record_fpm(&workers, ("42".to_string(), rank), None, vec![1], now);
    }
    insert_worker_model_card(
        &workers,
        "42".to_string(),
        card_id(42, None),
        serde_json::json!({
            "runtime_config": {"data_parallel_start_rank": 5, "data_parallel_size": 1}
        })
        .to_string(),
    );

    let health = fresh_fpm_snapshot(&workers, now, Duration::from_secs(1));
    assert_eq!(
        health.snapshot,
        HashMap::from([(("42".to_string(), 5), vec![1])])
    );
    assert!(health.unjoined_worker_ids.is_empty());
    assert_eq!(health.missing_rank_count, 0);
}

fn card_id(instance_id: u64, model_suffix: Option<&str>) -> ModelCardInstanceId {
    ModelCardInstanceId {
        namespace: "ns".to_string(),
        component: "worker".to_string(),
        endpoint: "generate".to_string(),
        instance_id,
        model_suffix: model_suffix.map(str::to_string),
    }
}

#[test]
fn base_model_card_wins_over_lora_cards() {
    let mut cards = WorkerModelCards::default();
    cards.insert(card_id(42, Some("adapter-a")), "lora".to_string());
    cards.insert(card_id(42, None), "base".to_string());
    cards.insert(card_id(42, Some("adapter-b")), "lora-2".to_string());

    assert_eq!(cards.selected_card(), Some("base"));
}

#[test]
fn removing_cards_keeps_worker_live_until_last_card() {
    let cards = DashMap::new();
    let base = card_id(42, None);
    let lora_a = card_id(42, Some("adapter-a"));
    let lora_b = card_id(42, Some("adapter-b"));
    insert_worker_model_card(&cards, "42".to_string(), base.clone(), "base".to_string());
    insert_worker_model_card(
        &cards,
        "42".to_string(),
        lora_a.clone(),
        "lora-a".to_string(),
    );
    insert_worker_model_card(
        &cards,
        "42".to_string(),
        lora_b.clone(),
        "lora-b".to_string(),
    );

    assert!(remove_worker_model_card(&cards, "42", &base));
    assert_eq!(
        cards.get("42").unwrap().model_cards.selected_card(),
        Some("lora-b")
    );

    assert!(remove_worker_model_card(&cards, "42", &lora_b));
    assert_eq!(
        cards.get("42").unwrap().model_cards.selected_card(),
        Some("lora-a")
    );
    assert!(matches!(
        cards.get("42").unwrap().lifecycle,
        FpmWorkerLifecycle::Active { .. }
    ));

    assert!(!remove_worker_model_card(&cards, "42", &lora_a));
    assert!(matches!(
        cards.get("42").unwrap().lifecycle,
        FpmWorkerLifecycle::Removed { .. }
    ));
}

#[test]
fn scoped_taint_update_refreshes_retained_base_card() {
    let cards = DashMap::new();
    let id = card_id(42, None);
    insert_worker_model_card(
        &cards,
        "42".to_string(),
        id.clone(),
        serde_json::json!({"runtime_config": {"taints": ["old"]}}).to_string(),
    );

    assert!(
        update_worker_model_card_taints(
            &cards,
            &ModelTaintsUpdate {
                id: id.clone(),
                taints: vec!["blue".to_string(), "gpu".to_string()],
            },
        )
        .unwrap()
    );
    let card: serde_json::Value = serde_json::from_str(
        cards
            .get("42")
            .unwrap()
            .model_cards
            .selected_card()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        card["runtime_config"]["taints"],
        serde_json::json!(["blue", "gpu"])
    );

    assert!(
        !update_worker_model_card_taints(
            &cards,
            &ModelTaintsUpdate {
                id: card_id(99, None),
                taints: vec!["unknown".to_string()],
            },
        )
        .unwrap()
    );
    assert_eq!(cards.len(), 1);
}
