<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-state-sync

`dynamo-state-sync` keeps a router's view of its workers up to date, covering KV event ingest, recovery, and the remote indexer, active-sequence replica sync, worker load tracking, KV event-source membership, per-worker runtime-config watches, and shared direct-ZMQ subscriptions.
