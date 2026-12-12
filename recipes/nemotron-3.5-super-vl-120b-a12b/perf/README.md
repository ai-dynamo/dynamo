<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SWE-bench Pro Trace Benchmarking

Replay recorded SWE-bench Pro agent trajectories with AIPerf 0.13 to measure serving throughput and latency. This benchmark does not run repository tasks or measure task-resolution accuracy.

## Prepare the traces

The benchmark uses 400 JSON trajectories in AIPerf's `weka_trace` format, under `swe-bench-pro__super-3dot5__stacked/`. The records contain `models`, `requests`, `totals`, `block_size`, and `hash_id_scope`. The dataset uses Super 3.5 formatting and block size 64. Keep it unchanged when reproducing a run.

The trace archive is downloaded on demand and is no longer tracked in current checkouts. To prepare this benchmark, run the standard-library helper with Python 3.9 or later from the repository root; Git LFS is not required:

```bash
TRACE_DIR="$(python3 recipes/nemotron-3.5-super-vl-120b-a12b/perf/prepare_traces.py)"
export TRACE_DIR
```

The helper downloads 341,523,707 bytes from the [historical GitHub LFS archive](https://github.com/ai-dynamo/dynamo/blob/1dbec828989cae88db84717096c428de2e41e0c1/recipes/nemotron-3.5-super-vl-120b-a12b/perf/traces/swe-bench-pro-trace.tar.gz) at a fixed revision and checks SHA-256 `7be7eb6716d743601a8a308948730c1e07409be2e799c5e0b1fffbe388e2e1a4` before extracting 1,940,285,327 bytes. The historical LFS object must remain available as the download source. Allow about 2.3 GB of free space. The helper stores the archive and extracted files in `${XDG_CACHE_HOME:-~/.cache}/dynamo/benchmark-data/<sha256>/`. Pass `--cache-dir /path/to/cache` to select another location.

Standard output contains only the absolute trajectory directory; progress and errors go to standard error. Concurrent callers share a lock, and completed extractions appear atomically under `complete/`. Repeated runs verify the cached archive and each extracted file against the manifest without network access. If verification fails, inspect the reported cache entry and remove it manually or choose a different cache directory; the helper preserves existing entries.

An archive-only cache can be seeded at `<cache-dir>/<sha256>/swe-bench-pro-trace.tar.gz`. The helper verifies it and prepares the extracted files without downloading it again. A completed entry with missing or changed files is an error, rather than an archive-only seed.

## Run the benchmark

Copy the directory in `$TRACE_DIR` to the `shared-model-cache` persistent volume claim (PVC) at `/shared-model-cache/traces/swe-bench-pro__super-3dot5__stacked`. If you use another path, update `TRACE_DIR` in [perf.yaml](perf.yaml). The Job uses the same cached tokenizer as the serving workers and needs network access to install AIPerf.

The Job sets these defaults: `BENCHMARK_DURATION` 3600 seconds,
`WARMUP_GRACE_PERIOD` 1800 seconds, `REQUEST_TIMEOUT_SECONDS` 7200 seconds,
and `MAX_CONTEXT_LENGTH` 1048576 tokens.
Set the empty Job environment values in `perf.yaml`: `ENDPOINT`, `CONCURRENCY`,
`ARTIFACT_DIR`, and `CACHE_SALT`.
Use a new artifact directory and cache salt for each run.
Set `NAMESPACE` to your deployment namespace, then apply the Job:

```bash
kubectl apply -f recipes/nemotron-3.5-super-vl-120b-a12b/perf/perf.yaml -n "${NAMESPACE}"
kubectl logs -f job/swe-bench-pro-aiperf-job -n "${NAMESPACE}"
```
