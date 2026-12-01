// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What dynamo-llm keeps of the KV router: the worker-side KV event publisher.
//! The request path (`KvRouter`, `RoutingHost`, the prefill and encode hops) is the crate
//! `dynamo-router-host`, and the HiCache shared KV cache client is `dynamo_discovery::shared_cache`.

pub mod publisher;
