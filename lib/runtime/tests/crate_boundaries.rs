// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check resolved dependencies one package at a time. A workspace-wide build
//! unifies features and enables the runtime's legacy error conversions.

use std::process::Command;

#[test]
fn execution_and_communication_build_independently() {
    for (package, excluded) in [
        (
            "dynamo-pipeline",
            &[
                "dynamo-planes",
                "dynamo-transports",
                "dynamo-runtime",
                "async-nats",
                "velo",
                "quinn",
                "zmq",
                "kube",
                "etcd-client",
            ][..],
        ),
        ("dynamo-planes", &["dynamo-pipeline", "dynamo-runtime"][..]),
        (
            "dynamo-transports",
            &["dynamo-pipeline", "dynamo-planes", "dynamo-runtime"][..],
        ),
    ] {
        let output = Command::new(env!("CARGO"))
            // Inspect the graph a standalone consumer resolves, even when the
            // build runner unifies features across all workspace members.
            .env_remove("CARGO_RESOLVER_FEATURE_UNIFICATION")
            .args([
                "tree",
                "--offline",
                "--locked",
                "--edges",
                "normal",
                "--prefix",
                "none",
                "-p",
                package,
            ])
            .output()
            .expect("run cargo tree");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8(output.stdout).unwrap();
        for dep in tree
            .lines()
            .filter_map(|line| line.split_whitespace().next())
        {
            assert!(!excluded.contains(&dep), "{package} pulls in {dep}");
        }
    }
}
