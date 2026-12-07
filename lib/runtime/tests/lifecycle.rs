// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_runtime::worker::Worker;

// Worker owns a process-global runtime, so exercise its lifecycle once in this binary.
#[test]
fn application_failure_preserves_error_and_completes_teardown() {
    let worker = Worker::from_settings().unwrap();
    let stopped = worker.runtime().primary_token();
    let err = worker
        .execute(|_| async { anyhow::bail!("application failed") })
        .unwrap_err();
    assert_eq!(err.to_string(), "application failed");
    assert!(
        stopped.is_cancelled(),
        "runtime teardown must finish on application error"
    );
}
