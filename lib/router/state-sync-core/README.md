<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-state-sync-core

Runtime-free leaf contract for best-effort multi-replica router event synchronization:

- `ReplicaBus` / `ReplicaChannel`: synchronous topic-scoped pub/sub SPI implemented by `EventPlaneSubjectBus` in `dynamo-state-sync` (and `InMemoryReplicaCluster` under the `testing` feature).
- `StateSyncHandle<T>`: thin, zero-storage typed wrapper on top of `ReplicaBus` providing msgpack encoding/decoding, inbound task management, and drop-safe teardown while letting consumers keep one authoritative local copy of their state.
