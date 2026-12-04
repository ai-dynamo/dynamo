// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The identities and worker-facing vocabulary every Dynamo router crate names.
//!
//! A type enters this crate only if it is serialized across a process boundary to an
//! engine, a worker, or a sidecar, or is an identity every crate names. Nothing here
//! runs: no tasks, no IO, no traits with behavior, no hashing. Dependencies are exactly
//! `serde`, `serde_json`, and `thiserror`.
//!
//! Deliberately elsewhere: KV event types, their engine codec, and the residency vocabulary
//! (`dynamo-kv-events`), KV transfer hints and the worker transfer keys (`dynamo-kv-hints`),
//! the cache-owner hint-source metadata (`dynamo-kv-indexer`), the block hash identities, the
//! hash functions, and multimodal identity (`dynamo-kv-hashing`, its `multimodal` module), the
//! scheduling request, eligibility, and host hooks (`dynamo-scheduler`), candidate rows
//! (`dynamo-worker-selection`), queue rejection (`dynamo-admission`), the fullness rule and
//! the scheduler-load replica wire (`dynamo-slot-tracker`), and the active-load message
//! workers publish on the event plane (`dynamo-state-sync`, `load::ActiveLoad`: its subscribers
//! live there and its publisher lives in `dynamo-backend-common`).

pub mod attempt;
pub mod columns;
pub mod endpoint;
pub mod identity;
pub mod session;
pub mod worker;
pub mod worker_type;

pub use endpoint::EndpointId;
pub use worker_type::WorkerType;
