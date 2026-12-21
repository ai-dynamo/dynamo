<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Router stages in Rattle

Parts of the KV router written in [Rattle](https://github.com/anthropics/rattle), a Rust-like
language whose contracts are proved in AnTT. Each crate states what its Rust counterpart computes;
`kv_indexer_ffi` joins them into one shared object, `librattle_kv_indexer.so`, with a C ABI.

| Crate | Rust counterpart |
|---|---|
| `block_hash` | XXH3-64 with a seed, which `dynamo-kv-hashing` hashes every KV block with |
| `cache_hits` | `cache_hit_estimates_from_tiered_matches` in `dynamo-scheduler`: weighted lower-tier hits and the cached tokens they cover |
| `conditional_disagg` | conditional disaggregation's bypass decision (`IslBoundingPolicy`, `net_new_tokens`, the decode gate) and the prefill and decode busy lines, in `dynamo-worker-selection`, `dynamo-router-host` and `dynamo-scheduler` |
| `kv_indexer` | the KV indexer's primary tree: stores, removes, clears, matches and dumps per worker rank |
| `lower_tier` | `LowerTierIndexer`'s continuation edges and each owner's block index in `dynamo-kv-indexer`: stores, removes, clears, and the owners of an edge |
| `router_modes` | the round-robin, random, least-loaded and device-aware-weighted pickers in `dynamo-router-policies` |
| `queue_admission` | `PolicyQueue`'s queue limits, policy score and DRR credit in `dynamo-admission` |
| `session_binding` | `apply_replica_update`'s outcome, `rebound_target` and `validate_dispatch_target` in `dynamo-session-affinity` |
| `slot_limits` | `BusyThresholds::has_room` and `PrefillLoadSnapshot::active_tokens_at` in `dynamo-slot-tracker` |
| `worker_cost` | the default policy's per-candidate cost in `dynamo-router-policies` |
| `worker_pick` | `softmax_sample_index` in `dynamo-worker-selection` |
| `kv_indexer_ffi` | the exported C functions; foreign code calls it, so its own body is not proved |
| `sys` | `dynamo-rattle-sys`, the Cargo crate that links the shared object |

## Build

Build the Rattle compiler first, at the commit in `RATTLE_COMMIT`, as its README says; it has
`rattle/build/rattle` once done. CI's `rust-rattle` job caches it under that commit. Then:

```bash
RATTLE_DIR=/path/to/rattle/rattle lib/router/rattle/build.sh
```

This proves every crate, runs `//kv_indexer:tests`, and copies the shared object to
`lib/router/rattle/out/` (set `OUT_DIR` to change it).

## Use from Dynamo

The `rattle` Cargo feature of `dynamo-kv-hashing`, `dynamo-kv-indexer`, `dynamo-scheduler`, `dynamo-slot-tracker`,
`dynamo-worker-selection`, `dynamo-kv-router`, `dynamo-router-policies`, `dynamo-router-host` and the Python bindings
links the shared object. `DYNAMO_RATTLE_KV_INDEXER_DIR` names its folder if it isn't `out/`, and
tests in dependent crates need it on `LD_LIBRARY_PATH`.

With `dynamo-kv-router`'s `rattle` feature, block hashing, cache-hit estimates, session binding,
worker cost, the softmax draw and the primary KV indexer run in Rattle, and with
`dynamo-router-policies`' `rattle` feature so do the routing modes' picks. Rust keeps the
round-robin cursor and draws the random numbers. With Rattle's primary indexer, approximate
(predict-on-route) mode's indexer is a Rattle tree too. `dynamo-router-host`'s `rattle` feature,
with `dynamo-kv-router`'s, makes conditional disaggregation's bypass decision and its prefill and
decode busy lines in Rattle. `DYN_ROUTER_KV_INDEXER_BACKEND=default` switches the primary and
approximate indexers back to Rust, and leaves the other parts in Rattle; without the feature, `rattle` there logs a warning and
keeps the default indexer.

`dynamo-kv-router`'s `rattle-all` feature also turns on the four parts below, and the Python
bindings' `rattle` feature uses it, so `python3 -m dynamo.frontend` from a `rattle` build runs its
router on Rattle in every router mode. It logs the stages at startup (`Router stages running in
Rattle: ...`), and `dynamo._core.rattle_router_stages()` lists them.

The four are separate features because each makes a small decision per call, and a call into
Rattle costs about 10 ns (its foreign entry looks up the thread's record), against about 1 ns
for the inlined Rust:

- **`rattle-queue`** decides queue limits and the policy score in one call per enqueue, and DRR
  credit per class visit and settle. On `policy_queue` that is 5–14% slower on drains and
  12–34% on a single pop.
- **`rattle-slot-limits`** judges rank fullness and prefill decay. The projection pass judges
  all its ranks in one call, but a lane's capacity check and prefill decay still make one call
  per rank they read. On `admission_core` it is 20–55% slower, and on `selection_core` at 4,096
  workers about 3–8% slower.

- **`rattle-lower-tier`** keeps the lower tier's edges and each owner's blocks in Rattle; the
  walk over them stays in Rust. An edge with more than two owners keeps them in std's proved
  `HashSet`, and the contracts of its insert, remove and contains say which owners it holds after
  each. On `lower_tier_timing` (1,000 workers whose chains branch off 32 shared prefixes, one
  thread, 3 runs each) it applies events 10–20% faster, 118–127 against 143–148 ns per block,
  and queries take 44.4–44.7 against 45.5–47.2 µs. A walk keeps the owner ids of its workers,
  hint sources and fetch sources, so an edge with many owners costs one call into Rattle for all
  of them. On `mooncake_bench`'s lower-tier mode (256 or 65,536 host blocks, huge pages on both,
  2 runs each) both keep up and its drain is shorter, 24–39 against 55–74 ms, but its query p50
  is still higher, 386–423 against 343–409 µs, so it is off under plain `rattle`.

`dynamo-slot-tracker`'s `rattle-membership` feature also holds active prompts in a Rattle
`kv_indexer` tree instead of the Rust prompt trie. Plain `rattle` leaves it off because it is slower:
on `active_sequences_bench` (Mooncake, 128 ranks, jemalloc, one backend lane), project and add
p50 are both 2.6 µs against 1.3 µs, and with seven lanes its single lock raises project p99
from about 6 µs to 19–54 µs.

Build the Python extension in release for end-to-end tests. A debug build overflows a tokio
worker's 2 MiB stack on the frontend's disaggregated prefill path, so the frontend crashes and
the disaggregated tests time out, with either indexer.

```bash
(cd lib/bindings/python && maturin develop --release --uv --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,rattle)
ldd lib/bindings/python/src/dynamo/_core.abi3.so | grep rattle   # the RPATH wins over LD_LIBRARY_PATH
python3 -m pytest tests/router/test_router_e2e_with_mockers.py -q
```

The extension's RPATH lists `$ORIGIN` first, so a wheel carries the shared object next to
`dynamo/_core.abi3.so`. `tests/wheels` rejects libraries that `auditwheel` grafts into
`ai_dynamo_runtime.libs/`, so exclude it from the repair:

```bash
cp lib/router/rattle/out/librattle_kv_indexer.so lib/bindings/python/src/dynamo/
export DYNAMO_RATTLE_KV_INDEXER_DIR=$PWD/lib/bindings/python/src/dynamo   # RPATH is then $ORIGIN only
(cd lib/bindings/python && maturin build --release --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,rattle --auditwheel skip --out target/wheels)
auditwheel repair --exclude librattle_kv_indexer.so --plat "$MANYLINUX_POLICY" lib/bindings/python/target/wheels/ai_dynamo_runtime-*.whl
```

The shared object must be linked in the wheel builder's image: one linked on glibc 2.35 needs
`pthread_*@GLIBC_2.34`, above the CUDA wheels' `manylinux_2_28` floor. `container/render.py
--enable-rattle` (linux/amd64 only) does all of this in the wheel builder, given a built
anthropics/rattle checkout as the `rattle` build context:

```bash
container/render.py --framework vllm --target runtime --enable-rattle --output-short-filename
docker build --build-context rattle=/path/to/anthropics/rattle -f container/rendered.Dockerfile .
```

Each Rust counterpart stays in place, and with the feature on, its crate's tests check the Rattle
result against it.
