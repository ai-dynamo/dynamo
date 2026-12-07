// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One tokio runtime for every test execution in a test process.
//!
//! The process-wide TCP request-plane listener runs its accept loop on the
//! tokio runtime that started it, and the loop stops when that runtime is
//! dropped. `#[tokio::test]` builds and drops a runtime per execution, so a
//! test retried in the same process (as CI's flaky-test retries do) registers
//! its worker on a listener that no longer accepts connections.

use std::future::Future;
use std::sync::LazyLock;

static RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
});

pub fn run<F, Fut>(scenario: F)
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = ()>,
{
    RUNTIME.block_on(scenario());
}
