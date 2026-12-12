// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection cost of the `lmetric` policy at the worker counts a deployment runs.
//!
//! Run with: `cargo bench -p dynamo-custom-policy-example-lmetric --bench lmetric_selection`
//!
//! Each arm runs `SelectionCase::select`, which includes the harness's own per-selection work,
//! so read the arms against `product_only`, not as absolute policy cost.
//!
//! - `product_only`: the policy with the detector off, on a request whose prefix a few workers hold.
//! - `detector_no_owner`: detector on, no worker holds the prefix, so it only scans the owners.
//! - `detector_alarm`: detector on, every request hits the same 4 owners, so the alarm stays
//!   raised and the policy diverts once per `2 * 4` selections.
//! - `detector_churn`: detector on, requests rotate over 64 owner sets, so the window holds many
//!   classes.

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use dynamo_custom_policy_example_lmetric::register;
use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, registered_policy};
use dynamo_kv_router::plugins::worker_selection::*;

const BLOCK_SIZE: u32 = 16;
const PROMPT_TOKENS: usize = 2048;
const PROMPT_BLOCKS: usize = PROMPT_TOKENS / BLOCK_SIZE as usize;
const WORKER_COUNTS: [u64; 4] = [8, 64, 256, 1024];
const HOT_OWNERS: u64 = 4;
const CHURN_SETS: u64 = 64;

fn policy(parameters: &str) -> WorkerSelectionPolicy {
    let mut registry = RouterPluginRegistry::default();
    register(&mut registry).expect("register lmetric");
    registered_policy(&registry, "lmetric", parameters, WorkerType::Aggregated)
        .expect("build lmetric policy")
}

/// `workers` workers with ids `1..=workers` and mixed load; each id in `owners` holds the whole
/// prompt. An owner's score stays below every other worker's, so the product alone always picks
/// an owner.
fn case(workers: u64, owners: &[u64]) -> SelectionCase {
    let mut case = SelectionCase::new(PROMPT_TOKENS, BLOCK_SIZE).request_id("bench");
    for id in 1..=workers {
        let worker = if owners.contains(&id) {
            CaseWorker::new()
                .device_overlap_blocks(PROMPT_BLOCKS)
                .active_requests(8)
                .active_prefill_tokens(128)
        } else {
            CaseWorker::new()
                .active_requests((id * 7 % 5) as usize)
                .active_prefill_tokens((id * 13 % 4) as usize * 256)
        };
        case = case.worker(id, worker);
    }
    case
}

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("lmetric_selection");
    group
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(500))
        .sample_size(30)
        .nresamples(1_000);
    for workers in WORKER_COUNTS {
        let owners: Vec<u64> = (1..=HOT_OWNERS).collect();
        let hot = case(workers, &owners);
        let cold = case(workers, &[]);

        let product = policy("");
        group.bench_function(BenchmarkId::new("product_only", workers), |b| {
            b.iter(|| black_box(hot.select(&product).unwrap()))
        });

        let detector = policy("hotspot_detector: true");
        group.bench_function(BenchmarkId::new("detector_no_owner", workers), |b| {
            b.iter(|| black_box(cold.select(&detector).unwrap()))
        });

        let detector = policy("hotspot_detector: true");
        group.bench_function(BenchmarkId::new("detector_alarm", workers), |b| {
            b.iter(|| black_box(hot.select(&detector).unwrap()))
        });

        let sets = CHURN_SETS.min(workers);
        let rotation: Vec<SelectionCase> = (0..sets)
            .map(|set| case(workers, &[set % workers + 1, (set + 1) % workers + 1]))
            .collect();
        let detector = policy("hotspot_detector: true");
        let mut next = 0;
        group.bench_function(BenchmarkId::new("detector_churn", workers), |b| {
            b.iter(|| {
                next = (next + 1) % rotation.len();
                black_box(rotation[next].select(&detector).unwrap())
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
