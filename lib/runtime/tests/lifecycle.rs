// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/fresh_process.rs"]
mod fresh_process;

use anyhow::Result;

use dynamo_runtime::{Runtime, worker::Worker};

async fn hello_world(_runtime: Runtime) -> Result<()> {
    Ok(())
}

/// `Worker::from_settings` sets the process runtime once per process, so the body runs in a
/// fresh child process.
#[test]
fn test_lifecycle() {
    if !fresh_process::in_fresh_child("test_lifecycle") {
        return;
    }
    let worker = Worker::from_settings().unwrap();
    worker.execute(hello_world).unwrap();
}

/// A harness rerun in the same process must still pass: each call runs the body in a new child.
#[test]
fn test_lifecycle_passes_when_run_twice_in_one_process() {
    test_lifecycle();
    test_lifecycle();
}
