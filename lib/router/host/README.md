<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-router-host

`dynamo-router-host` hosts the router request path around the `dynamo-kv-router` selection core, including `KvRouter`, `RoutingHost`, prefill and encode hops, per-role routing resolution, session affinity, request migration, and LoRA routing policies.
