// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runs a test body in a fresh child copy of the test binary.
//!
//! For tests whose body sets process-global state that cannot be reset, such as `Worker`'s
//! `OnceCell`s. The test harness may run a test more than once in one process (Datadog reruns
//! do), and the second run would find that state already set.

use std::process::Command;

const CHILD_ENV: &str = "DYNAMO_FRESH_PROCESS_TEST_CHILD";

/// Returns `true` in the child, where the caller runs the test body. In the parent, runs
/// `test_name` (its full path, e.g. `integration::main`) once in a child process, asserts that
/// it passed, and returns `false`.
pub fn in_fresh_child(test_name: &str) -> bool {
    if std::env::var_os(CHILD_ENV).is_some() {
        return true;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env(CHILD_ENV, "1")
        // Datadog test visibility off in the child, so the body runs exactly once there.
        .env("DD_CIVISIBILITY_ENABLED", "false")
        .output()
        .expect("failed to spawn the test child process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Through the parent's own capture, so `--nocapture` on the parent still shows it.
    print!("{stdout}");
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "child process must run `{test_name}` once and pass (child {})",
        output.status
    );
    false
}
