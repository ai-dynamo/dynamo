// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Microbenchmarks for the `prefix_primer` classifier and dispatch gate on the hot actor path.

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchHead};
use dynamo_kv_router::plugins::request_classifier::*;
use dynamo_kv_router::plugins::testing::{
    classify, classify_request_with_hashes, registered_classifier,
};
use tokio::time::Instant;

const BLOCK_SIZE: u32 = 64;
const ISL: usize = 4_096;

fn make_hashes(seed: u64, blocks: usize) -> Vec<SequenceHash> {
    (0..blocks as u64).map(|i| seed * 10_000 + i).collect()
}

fn build_classifier(yaml: &str) -> Box<dyn RequestClassifier> {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    registered_classifier(
        &registry,
        "prefix_primer",
        yaml,
        RequestClassifierContext::new(BLOCK_SIZE, Vec::new),
    )
    .unwrap()
}

fn bench_prefix_primer(c: &mut Criterion) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let mut group = c.benchmark_group("prefix_primer");

    // 1) Hot gate check on a held sibling lane with 1,000 tracked prefixes in table.
    {
        let mut clf = build_classifier("prefix_blocks: 8\nmax_hold_ms: 60000\n");
        let gate = clf.dispatch_gate().unwrap();
        for seed in 0..1_000u64 {
            let h = make_hashes(seed, 16);
            let p = classify_request_with_hashes(
                ISL,
                0,
                Some(&format!("p-{seed}")),
                None,
                None,
                Some(&h),
            );
            classify(clf.as_mut(), p).unwrap();
            let s = classify_request_with_hashes(
                ISL,
                0,
                Some(&format!("s-{seed}")),
                None,
                None,
                Some(&h),
            );
            classify(clf.as_mut(), s).unwrap();
        }
        let now = Instant::now();
        let head = DispatchHead::new(Some("s-500"), None, ISL, None, "default", now);
        assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));
        group.throughput(Throughput::Elements(1));
        group.bench_function("check_held_1000_prefixes", |b| {
            b.iter(|| {
                let decision = gate.check(&head);
                std::hint::black_box(decision)
            });
        });
    }

    // 2) Classify and dispatch a warm hit, including the TTL check and cleanup.
    {
        let mut clf = build_classifier("prefix_blocks: 8\nwarm_ttl_secs: 300\n");
        let h = make_hashes(42, 16);
        let p = classify_request_with_hashes(ISL, 0, Some("primer"), None, None, Some(&h));
        classify(clf.as_mut(), p).unwrap();
        rt.block_on(clf.on_event(ClassifyEvent::Responding {
            request_id: "primer".to_owned(),
            worker: WorkerWithDpRank::new(1, 0),
        }));
        let gate = clf.dispatch_gate().unwrap();
        let head = DispatchHead::new(Some("warm-req"), None, ISL, None, "default", Instant::now());
        group.bench_function("warm_hit_and_dispatch", |b| {
            b.iter_batched(
                || classify_request_with_hashes(ISL, 0, Some("warm-req"), None, None, Some(&h)),
                |req| {
                    std::hint::black_box(classify(clf.as_mut(), req).unwrap());
                    std::hint::black_box(gate.check(&head));
                    gate.dispatched(&head, None);
                },
                BatchSize::SmallInput,
            );
        });
    }

    // Compare steady churn with the table full at two cardinalities. Each completed
    // primer replaces a different warm prefix, keeping the number of live entries fixed.
    for capacity in [256, 16_384] {
        let mut clf = build_classifier(&format!(
            "max_tracked_prefixes: {capacity}\nwarm_ttl_secs: 300\n"
        ));
        let mut seed = 0;
        let mut next = || {
            seed += 1;
            classify_request_with_hashes(
                ISL,
                0,
                Some("churn"),
                None,
                None,
                Some(&make_hashes(seed, 8)),
            )
        };
        let mut prime = |request| {
            classify(clf.as_mut(), request).unwrap();
            rt.block_on(clf.on_event(ClassifyEvent::Responding {
                request_id: "churn".into(),
                worker: WorkerWithDpRank::new(1, 0),
            }));
        };
        for _ in 0..capacity {
            prime(next());
        }
        group.bench_function(format!("evict_and_warm_{capacity}"), |b| {
            b.iter_batched(&mut next, &mut prime, BatchSize::SmallInput);
        });
    }

    group.finish();
}

criterion_group!(benches, bench_prefix_primer);
criterion_main!(benches);
