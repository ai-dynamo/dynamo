// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine plugins Dynamo ships.
//!
//! Hosts link this crate through [`default_registry`], then add the image's catalog
//! (`dynamo-engine-catalog`, or the crate a custom image replaces it with). Each engine lives in
//! its own crate under `lib/backends/` and owns its `register`; this crate only lists them.

use std::sync::OnceLock;

use dynamo_backend_common::plugins::{EnginePluginRegistry, EnginePluginRegistryError};

static INSTALLED: OnceLock<EnginePluginRegistry> = OnceLock::new();
/// What [`engine_plugin_registry`] returns while nothing is installed. It is kept apart from
/// `INSTALLED` so that reading the fallback does not make a later install fail.
static SHIPPED: OnceLock<EnginePluginRegistry> = OnceLock::new();

/// Install the engine plugins a process links, once, at its startup: the Python extension
/// installs the shipped engines and the image's catalog when it is imported, as it does its
/// router plugins. Returns `false`, and changes nothing, if a registry is already installed.
pub fn install_engine_plugin_registry(registry: EnginePluginRegistry) -> bool {
    INSTALLED.set(registry).is_ok()
}

/// The installed engine plugins, or the shipped ones ([`default_registry`]) when none were
/// installed.
pub fn engine_plugin_registry() -> &'static EnginePluginRegistry {
    INSTALLED
        .get()
        .unwrap_or_else(|| SHIPPED.get_or_init(default_registry))
}

/// Register the engine types Dynamo ships for a host that resolves them by name. A later catalog
/// that reuses one of these names fails registration rather than replacing it.
///
/// An engine type whose only host is its own sidecar (`lpx`, `triton`, `trtllm`, `vllm`) is not
/// listed: its sidecar calls its plugin's factory itself, and listing it here would link its
/// engine crate into the frontend, which cannot serve it. List it once it supports
/// `EngineHost::Direct`.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    dynamo_openai::plugin::register(registry)?;
    dynamo_robot_policy::plugin::register(registry)?;
    dynamo_sglang::plugin::register(registry)?;
    Ok(())
}

/// A registry with the engine types Dynamo ships.
pub fn default_registry() -> EnginePluginRegistry {
    let mut registry = EnginePluginRegistry::default();
    register(&mut registry).expect("the shipped engine types have distinct names");
    registry
}

/// Normalize addresses before the host derives instance IDs and checks duplicates.
/// Catalog engines retain the original gRPC address convention.
pub fn direct_url(backend: &str, url: &str) -> Result<String, dynamo_backend_common::DynamoError> {
    if backend == dynamo_openai::plugin::ENGINE_TYPE {
        return dynamo_openai::normalize_url(url)
            .map(String::from)
            .map_err(|e| {
                dynamo_backend_common::error::invalid_argument(format!("--engine-url: {e}"))
            });
    }
    Ok(
        dynamo_backend_common::transport::GrpcEndpoint::parse(url, "--engine-url")?
            .as_str()
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::plugins::EngineHost;

    use super::*;

    #[test]
    fn with_none_installed_the_registry_is_the_shipped_one() {
        let types: Vec<_> = engine_plugin_registry()
            .engine_types()
            .map(str::to_owned)
            .collect();
        assert_eq!(types, ["openai", "policy-scheduler", "sglang"]);
    }

    #[test]
    fn shipped_plugins_register_for_their_hosts() {
        let registry = default_registry();
        assert_eq!(
            registry.engine_types().collect::<Vec<_>>(),
            ["openai", "policy-scheduler", "sglang"]
        );
        assert_eq!(registry.hosts("openai"), Some(&[EngineHost::Direct][..]));
        assert_eq!(
            registry.hosts("policy-scheduler"),
            Some(&[EngineHost::Direct][..])
        );
        assert_eq!(
            registry.hosts("sglang"),
            Some(&[EngineHost::Direct, EngineHost::Sidecar][..])
        );
    }
}
