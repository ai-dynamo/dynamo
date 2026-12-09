// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The process-wide engine plugin registry. It is installed once per process, so this test has
//! its own binary.

use std::sync::Arc;

use dynamo_backend_common::plugins::{
    EngineHost, EngineParameters, EnginePluginRegistry, EngineProviderError,
};
use dynamo_engine_plugins::{
    default_registry, engine_plugin_registry, install_engine_plugin_registry,
};

fn engine_types(registry: &EnginePluginRegistry) -> Vec<String> {
    registry.engine_types().map(str::to_owned).collect()
}

#[test]
fn the_first_installed_registry_is_the_one_every_caller_gets() {
    // Reading the fallback must not count as an install.
    assert_eq!(
        engine_types(engine_plugin_registry()),
        ["lpx", "sglang", "triton", "trtllm", "vllm"]
    );

    let mut registry = default_registry();
    registry
        .register(
            "catalog-engine",
            &[EngineHost::Direct],
            Arc::new(|_: &EngineParameters| {
                Err(EngineProviderError::new("not built in this test"))
            }),
        )
        .unwrap();
    assert!(install_engine_plugin_registry(registry));
    assert_eq!(
        engine_types(engine_plugin_registry()),
        [
            "catalog-engine",
            "lpx",
            "sglang",
            "triton",
            "trtllm",
            "vllm"
        ]
    );

    assert!(!install_engine_plugin_registry(
        EnginePluginRegistry::default()
    ));
    assert_eq!(
        engine_types(engine_plugin_registry()),
        [
            "catalog-engine",
            "lpx",
            "sglang",
            "triton",
            "trtllm",
            "vllm"
        ]
    );
}
