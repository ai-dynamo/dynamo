// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use std::collections::{HashMap, HashSet};

use dynamo_kv_router::plugins::testing::registered_policy;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_router_policies::{default_registry, register};
use dynamo_scheduler::host::{
    KvSchedulerError, ScheduleMode, SchedulingRequest, WorkerConfigLike, WorkerSelectionInput,
    WorkerSelector,
};
use dynamo_slot_tracker::WorkerLoadProjection;

const POLICY: &str = r#"
default:
  group: normal
buckets:
  - name: long-cold
    group: long
    match:
      min_input_tokens: 512
      cache_hit_ratio_below: 0.25
    borrow_by_default:
      enabled: true
      default_busy_threshold: 0.8
"#;

struct TestWorker {
    taints: HashSet<String>,
}

impl WorkerConfigLike for TestWorker {
    fn data_parallel_start_rank(&self) -> u32 {
        0
    }
    fn data_parallel_size(&self) -> u32 {
        1
    }
    fn max_num_batched_tokens(&self) -> Option<u64> {
        Some(1024)
    }
    fn total_kv_blocks(&self) -> Option<u64> {
        Some(16384)
    }
    fn taints(&self) -> &HashSet<String> {
        &self.taints
    }
}

fn case(prompt_tokens: usize) -> (HashMap<u64, TestWorker>, SchedulingRequest) {
    let (_, mut request) = support::fixture(0, prompt_tokens);
    // This is a scored KV request with Prefill accounting and a projected load snapshot.
    request.mode = ScheduleMode::QueryOnly {
        request_id: Some("request".into()),
    };
    let workers = [(1, "normal"), (2, "normal"), (3, "long")]
        .into_iter()
        .map(|(id, group)| {
            (
                id,
                TestWorker {
                    taints: HashSet::from([format!("prefill-group={group}")]),
                },
            )
        })
        .collect();
    for id in 1..=3 {
        set_load(&mut request, id, 0);
    }
    (workers, request)
}

fn set_load(request: &mut SchedulingRequest, id: u64, active_prefill_tokens: usize) {
    request.worker_loads.insert(
        WorkerWithDpRank::new(id, 0),
        WorkerLoadProjection {
            active_prefill_tokens,
            ..Default::default()
        },
    );
}

fn policy(yaml: &str) -> WorkerSelectionPolicy {
    let mut registry = default_registry();
    register(&mut registry).unwrap();
    registered_policy(&registry, "prefill-buckets", yaml, WorkerType::Prefill).unwrap()
}

fn select(
    policy: &WorkerSelectionPolicy,
    workers: &HashMap<u64, TestWorker>,
    request: &SchedulingRequest,
    overloaded: Option<&HashSet<u64>>,
) -> Result<u64, KvSchedulerError> {
    let input = match overloaded {
        Some(ids) => WorkerSelectionInput::configured(
            workers,
            request,
            request.eligibility_with_overloaded(Some(ids)),
            16,
        ),
        None => support::selection_input(workers, request, 16),
    };
    policy
        .select_worker(input)
        .map(|selected| selected.worker.worker_id)
}

#[test]
fn long_cold_uses_only_the_dedicated_group() {
    let (mut workers, mut request) = case(1024);
    let policy = policy(POLICY);
    assert_eq!(select(&policy, &workers, &request, None).unwrap(), 3);

    // Exactly 25% is not below the threshold.
    request
        .overlap
        .tier_overlap_blocks
        .device
        .insert(WorkerWithDpRank::new(2, 0), 16);
    assert!(matches!(
        select(&policy, &workers, &request, None).unwrap(),
        1 | 2
    ));
    request.overlap.tier_overlap_blocks.device.clear();
    workers.remove(&3);
    assert!(matches!(
        select(&policy, &workers, &request, None),
        Err(KvSchedulerError::AllEligibleWorkersOverloaded)
    ));
}

#[test]
fn omitted_or_null_hit_ratio_routes_by_input_length() {
    let (workers, mut at_threshold) = case(512);
    let (_, below_threshold) = case(511);
    at_threshold
        .overlap
        .tier_overlap_blocks
        .device
        .insert(WorkerWithDpRank::new(2, 0), 16);

    for ratio_line in ["", "      cache_hit_ratio_below: null\n"] {
        let policy = policy(&POLICY.replace("      cache_hit_ratio_below: 0.25\n", ratio_line));
        assert_eq!(select(&policy, &workers, &at_threshold, None).unwrap(), 3);
        assert!(matches!(
            select(&policy, &workers, &below_threshold, None).unwrap(),
            1 | 2
        ));
    }
}

#[test]
fn borrow_requires_every_compatible_default_rank_and_falls_back_when_long_cannot_fit() {
    let (workers, mut request) = case(128);
    let policy = policy(&POLICY.replace("0.8", "0.75"));
    set_load(&mut request, 1, 768);
    set_load(&mut request, 2, 970);
    assert!(matches!(
        select(&policy, &workers, &request, None).unwrap(),
        1 | 2
    ));

    // The warm worker excluded by overload filtering still participates in the busy check.
    let overloaded = HashSet::from([1]);
    assert_eq!(
        select(&policy, &workers, &request, Some(&overloaded)).unwrap(),
        2
    );

    set_load(&mut request, 1, 769);
    assert_eq!(select(&policy, &workers, &request, None).unwrap(), 3);
    set_load(&mut request, 3, 1024 - 128);
    assert_eq!(select(&policy, &workers, &request, None).unwrap(), 3);
    set_load(&mut request, 3, 1024 - 128 + 1);
    assert!(matches!(
        select(&policy, &workers, &request, None).unwrap(),
        1 | 2
    ));
}

#[test]
fn each_dedicated_bucket_applies_its_own_default_busy_threshold() {
    let (mut workers, mut request) = case(128);
    workers.insert(
        4,
        TestWorker {
            taints: HashSet::from(["prefill-group=extra-long".to_string()]),
        },
    );
    let extra_bucket = r#"
  - name: extra-long-cold
    group: extra-long
    match:
      min_input_tokens: 2048
    borrow_by_default:
      enabled: true
      default_busy_threshold: 0.875
"#;
    let configured = policy(&format!("{POLICY}{extra_bucket}"));
    set_load(&mut request, 1, 896);
    set_load(&mut request, 2, 970);
    set_load(&mut request, 3, 250);
    set_load(&mut request, 4, 0);

    assert_eq!(select(&configured, &workers, &request, None).unwrap(), 3);
    set_load(&mut request, 1, 897);
    assert_eq!(select(&configured, &workers, &request, None).unwrap(), 4);

    let disabled = extra_bucket.replace("enabled: true", "enabled: false");
    let configured = policy(&format!("{POLICY}{disabled}"));
    assert_eq!(select(&configured, &workers, &request, None).unwrap(), 3);
}
