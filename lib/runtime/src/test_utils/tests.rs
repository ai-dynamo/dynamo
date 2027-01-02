// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::test_utils::*;

#[test]
fn isolated_commands_own_distinct_tokenizer_caches() {
    let _interest_guard = tracing_interest_guard();
    let commands = [
        isolated_command("cache-probe"),
        isolated_command("cache-probe"),
    ];
    let paths: Vec<_> = commands
        .iter()
        .map(|command| {
            let path = command
                .get_envs()
                .find_map(|(key, value)| {
                    (key == "TIKTOKEN_RS_CACHE_DIR").then_some(value).flatten()
                })
                .expect("isolated cache override");
            let path = std::path::PathBuf::from(path);
            assert!(path.is_dir());
            assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
            let child_tmpdir = command
                .get_envs()
                .find_map(|(key, value)| (key == "TMPDIR").then_some(value).flatten());
            assert_eq!(child_tmpdir, std::env::var_os("TMPDIR").as_deref());
            path
        })
        .collect();
    assert_ne!(paths[0], paths[1]);
}

#[test]
fn isolated_command_removes_tokenizer_cache_after_child_exit() {
    let mut command = isolated_command("__dynamo_nonexistent_isolated_test__");
    let cache = command
        .get_envs()
        .find_map(|(key, value)| (key == "TIKTOKEN_RS_CACHE_DIR").then_some(value).flatten())
        .expect("isolated cache override");
    let cache = std::path::PathBuf::from(cache);
    assert!(cache.is_dir());

    let output = command.output().expect("run isolated test executable");
    drop(command);

    assert!(output.status.success());
    assert!(!cache.exists());
}

#[tokio::test]
async fn isolated_tokio_command_removes_tokenizer_cache_after_child_exit() {
    let command = isolated_command("__dynamo_nonexistent_isolated_test__");
    let cache = command
        .get_envs()
        .find_map(|(key, value)| (key == "TIKTOKEN_RS_CACHE_DIR").then_some(value).flatten())
        .expect("isolated cache override");
    let cache = std::path::PathBuf::from(cache);
    assert!(cache.is_dir());

    let output = command
        .into_tokio()
        .output()
        .await
        .expect("run isolated test executable");

    assert!(output.status.success());
    assert!(!cache.exists());
}

#[test]
fn isolated_success_rejects_unmatched_test_filter() {
    let output = isolated_command("__dynamo_nonexistent_isolated_test__")
        .output()
        .expect("run isolated test executable");
    assert!(
        output.status.success(),
        "libtest accepts an unmatched filter"
    );
    assert!(std::panic::catch_unwind(|| assert_isolated_success(&output)).is_err());
}
