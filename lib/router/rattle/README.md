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
| `kv_indexer` | the KV indexer's primary tree: stores, removes, clears, matches and dumps per worker rank |
| `session_binding` | `apply_replica_update`'s outcome, `rebound_target` and `validate_dispatch_target` in `dynamo-session-affinity` |
| `slot_limits` | `BusyThresholds::has_room` and `PrefillLoadSnapshot::active_tokens_at` in `dynamo-slot-tracker` |
| `worker_cost` | the default policy's per-candidate cost in `dynamo-router-policies` |
| `worker_pick` | `softmax_sample_index` in `dynamo-worker-selection` |
| `kv_indexer_ffi` | the exported C functions; foreign code calls it, so its own body is not proved |
| `sys` | `dynamo-rattle-sys`, the Cargo crate that links the shared object |

## Build

Build the Rattle compiler first, as its README says; it has `rattle/build/rattle` once done. Then:

```bash
RATTLE_DIR=/path/to/rattle/rattle lib/router/rattle/build.sh
```

This proves every crate, runs `//kv_indexer:tests`, and copies the shared object to
`lib/router/rattle/out/` (set `OUT_DIR` to change it).

## Use from Dynamo

The `rattle` Cargo feature of `dynamo-kv-hashing`, `dynamo-kv-indexer`, `dynamo-scheduler`, `dynamo-slot-tracker`,
`dynamo-worker-selection`, `dynamo-kv-router`, `dynamo-router-policies` and the Python bindings
links the shared object. `DYNAMO_RATTLE_KV_INDEXER_DIR` names its folder if it isn't `out/`, and
tests in dependent crates need it on `LD_LIBRARY_PATH`.

With the feature, block hashing, cache-hit estimates, the slot limits, prefill decay, worker cost and softmax draw run in Rattle.
The indexer runs in Rattle when `DYN_ROUTER_KV_INDEXER_BACKEND=rattle` is set; without the
feature that setting logs a warning and keeps the default indexer.

`dynamo-slot-tracker`'s `rattle-membership` feature also holds active prompts in a Rattle
`kv_indexer` tree instead of the Rust prompt trie. `rattle` leaves it off because it is slower:
on `active_sequences_bench` (Mooncake, 128 ranks, jemalloc, one backend lane), project and add
p50 are both 2.6 µs against 1.3 µs, and with seven lanes its single lock raises project p99
from about 6 µs to 19–54 µs.

```bash
cd lib/bindings/python
maturin develop --uv --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,rattle
DYN_ROUTER_KV_INDEXER_BACKEND=rattle python3 -m pytest tests/router/test_router_e2e_with_mockers.py -q
```

Each Rust counterpart stays in place, and with the feature on, its crate's tests check the Rattle
result against it.
