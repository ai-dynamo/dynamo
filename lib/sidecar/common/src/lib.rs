// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared infrastructure for Rust sidecars.

#[cfg(feature = "jemalloc")]
#[doc(hidden)]
pub mod allocator;
mod args;
mod error;
mod run;

pub use args::{GrpcTransportArgs, SidecarArgs};
pub use error::SidecarStartupError;

pub use run::{
    EngineBootstrapResult, engine_bootstrap, engine_bootstrap_with_reconnect, run, run_engine,
    run_task,
};
