<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-pool-relay

`dynamo-pool-relay` runs the per-cluster Pool Relay, supervising endpoint-local CKF pool actors, projecting worker discovery and serving load into pool topology snapshots, and streaming updates to global routers over gRPC.
