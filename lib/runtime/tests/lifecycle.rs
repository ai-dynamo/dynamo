// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "common/fresh_process.rs"]
mod fresh_process;

use dynamo_runtime::worker::Worker;

#[test]
fn application_failure_preserves_error_and_completes_teardown() {
    if !fresh_process::in_fresh_child("application_failure_preserves_error_and_completes_teardown")
    {
        return;
    }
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
