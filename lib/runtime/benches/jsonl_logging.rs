// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use criterion::{Criterion, criterion_group, criterion_main};
use dynamo_runtime::logging::jsonl_benchmark_subscriber;

fn bench_jsonl_logging(c: &mut Criterion) {
    tracing::subscriber::with_default(jsonl_benchmark_subscriber(), || {
        let mut group = c.benchmark_group("jsonl_logging");
        group.bench_function("no_span", |b| {
            b.iter(|| tracing::info!(status = 200, "response sent"));
        });
        group.bench_function("in_span", |b| {
            let span = tracing::info_span!(
                "http-request",
                request_id = "c78f041c-b4dc-42aa-87ea-7b5ff6bcbab9",
                model = "example-model",
                method = "POST",
                path = "/v1/chat/completions",
                stream = true,
            );
            let _entered = span.enter();
            b.iter(|| tracing::info!(status = 200, "response sent"));
        });
        group.bench_function("many_fields", |b| {
            b.iter(|| {
                tracing::info!(
                    status = 200,
                    method = "POST",
                    path = "/v1/chat/completions",
                    model = "example-model",
                    request_id = "c78f041c-b4dc-42aa-87ea-7b5ff6bcbab9",
                    worker = "worker-1",
                    stream = true,
                    input_tokens = 432,
                    output_tokens = 125,
                    latency_ms = 94.125,
                    ttft_ms = 22.125,
                    cache_hit = false,
                    "response sent"
                )
            });
        });
        group.finish();
    });
}

criterion_group!(benches, bench_jsonl_logging);
criterion_main!(benches);
