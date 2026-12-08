<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-state-sync-core

Runtime-free leaf contract for multi-replica router state synchronization:

- `ReplicaBus` / `ReplicaChannel` / `ReplicaOp`: synchronous topic-multiplexed SPI implemented by transport backends (`dynamo-state-sync` event plane, standalone ZMQ peer mesh, BYO stores like Redis, or `InMemoryReplicaCluster`).
- `StateSyncHandle<T>`: thin, zero-storage user API on top of `ReplicaBus` providing namespaced topics, msgpack serialization, `HlcClock` versioning, snapshot hooks, and drop-safe task teardown while letting consumers keep one authoritative local copy of their state.
- `HlcClock` / `HlcVersion`: Hybrid Logical Clock ordering verified by TLA+ (`specs/StateSync.tla`).
