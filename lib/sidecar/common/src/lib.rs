// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared infrastructure for Rust sidecars.

#[cfg(feature = "jemalloc")]
#[doc(hidden)]
pub mod allocator;
mod args;
mod error;
mod plugin;
mod run;

pub use args::{GrpcTransportArgs, SidecarArgs};
pub use error::SidecarStartupError;
pub use plugin::run_target;

pub use run::{EngineBootstrapResult, run, run_engine, run_task, run_with_drt};
