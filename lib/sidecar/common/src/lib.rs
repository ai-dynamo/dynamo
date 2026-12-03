// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared infrastructure for Rust sidecars.

mod args;
mod error;
mod run;

pub use args::{GrpcTransportArgs, SidecarArgs};
#[cfg(feature = "jemalloc")]
pub use dynamo_allocator::jemalloc_global_allocator;
pub use error::SidecarStartupError;

pub use run::{EngineBootstrapResult, run, run_task, run_with_drt};
