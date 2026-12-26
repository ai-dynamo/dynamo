<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-kv-indexer

`dynamo-kv-indexer` tracks which KV cache blocks each worker holds and, for a request, how much of its prefix each worker already has cached. It applies KV events to one of several index structures (radix tree, positional index, concurrent compressed radix tree, and thread-pool and branch-sharded wrappers around them), and also holds the lower-tier (CPU and disk) continuation index, approximate LRU retention, and the cuckoo-filter index the DC relay uses. Design notes: [src/README.md](src/README.md).

The intended public API is two modules: `host`, what in-tree hosts (the frontend, `dynamo-kv-router`) import, and `cuckoo`, the DC relay contract. Most other crate-root exports exist so `dynamo-kv-router`'s `compat.rs` can keep paths in the supported public 1.7 Rust API compiling through v1.8.0 and v1.9.0, except those in the deprecations page's **Removed** table. Those compatibility exports are removed with that shim in v1.10.0, and the module visibility is tightened in the next PR of this stack.

`HashInput` is an exception: `dynamo_kv_indexer::HashInput` is its only import path, and whether it stays after v1.10.0 is undecided.
