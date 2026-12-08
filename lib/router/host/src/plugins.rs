// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host construction for the resolved router plugin bundle.

use std::sync::{Arc, OnceLock};

use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::worker_selection::{WorkerInputs, WorkerSelectionPolicyFactory};
use dynamo_runtime::pipeline::{InstanceSelector, ModeSelectors, PushRouterOptions};
use dynamo_worker_selection::host::{HostedSelectionRequest, HostedWorkerPicker};

use super::{KvRouter, SelectionPolicySource};

static INSTALLED_PLUGINS: OnceLock<RouterPluginRegistry> = OnceLock::new();

/// The worker-selection policy hosts run when no policy is configured, including for a
/// `default` selection. Every host install path reads it from here, so changing the default
/// policy is a change to this function alone.
fn host_default_factory() -> WorkerSelectionPolicyFactory {
    let factory = dynamo_router_policies::two_tier_cost_fn_factory();
    Arc::new(move |context| factory(context).with_exclusive_affinity(true))
}

/// Install the linked catalog once for frontend and embedded router construction, adding
/// Dynamo's default and any routing mode it lacks. Returns `false` if a catalog has already
/// been installed.
pub fn install_router_plugin_registry(registry: RouterPluginRegistry) -> bool {
    INSTALLED_PLUGINS
        .set(
            dynamo_router_policies::with_defaults(registry)
                .with_default_factory(host_default_factory()),
        )
        .is_ok()
}

/// The installed catalog, or the required builtin default policy.
pub fn router_plugin_registry() -> RouterPluginRegistry {
    INSTALLED_PLUGINS.get().cloned().unwrap_or_else(|| {
        dynamo_router_policies::default_registry().with_default_factory(host_default_factory())
    })
}

/// The router-mode plugins as `PushRouter` instance selectors, resolved from the installed
/// catalog. Each call to the returned function builds a fresh plugin, so every router keeps
/// its own state, such as its round-robin rotation.
pub fn mode_selectors() -> ModeSelectors {
    Arc::new(|mode| {
        let picker = super::routing_host::hosted_picker(mode)
            .inspect_err(|error| {
                tracing::warn!(?mode, %error, "router-mode plugin unavailable");
            })
            .ok()?;
        Some(Arc::new(HostedInstanceSelector(picker)) as Arc<dyn InstanceSelector>)
    })
}

/// Lets `PushRouter` run a hosted picker. Its callers carry no LLM request, so the selection
/// sees a zero-token request. The runtime names no router crate, so the frontend host, which
/// depends on both, carries the adapter.
struct HostedInstanceSelector(HostedWorkerPicker);

impl InstanceSelector for HostedInstanceSelector {
    fn reads_active_requests(&self) -> bool {
        self.0.inputs().contains(WorkerInputs::ACTIVE_REQUESTS)
    }

    fn select_instance(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        preview: bool,
    ) -> Option<u64> {
        let request = HostedSelectionRequest::new(0).with_preview(preview);
        let active_requests = self.reads_active_requests().then_some(active_requests);
        self.0.select(instance_ids, active_requests, &request).ok()
    }
}

/// `PushRouter` options that pick with the router-mode plugins.
pub fn push_router_options<T, U>() -> PushRouterOptions<T, U> {
    PushRouterOptions {
        selectors: Some(mode_selectors()),
        ..PushRouterOptions::default()
    }
}

/// Carries configured plugins through the host's shared router construction.
#[derive(Clone, Default)]
pub struct RouterPluginBuilder {
    plugins: RouterPlugins,
}

impl RouterPluginBuilder {
    pub fn new(plugins: RouterPlugins) -> Self {
        Self { plugins }
    }

    pub fn validate_config(
        &self,
        config: &dynamo_kv_router::config::KvRouterConfig,
    ) -> anyhow::Result<()> {
        if config.request_classifier_config()?.is_some()
            && self.plugins.request_classifier().is_none()
        {
            anyhow::bail!(
                "request_classifier is configured but not installed; supply a resolved RouterPlugins bundle"
            );
        }
        Ok(())
    }

    pub fn has_custom_worker_selection(&self) -> bool {
        self.plugins.has_custom_worker_selection()
    }

    pub fn selection_policy(&self) -> SelectionPolicySource {
        self.plugins.worker_selection().cloned().map_or(
            SelectionPolicySource::Registry,
            SelectionPolicySource::Factory,
        )
    }

    pub fn install(&self, router: &KvRouter) -> anyhow::Result<()> {
        if let Some(factory) = self.plugins.request_classifier() {
            router.install_request_classifier(factory(router.request_classifier_context()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_kv_router::plugins::worker_selection::{
        RoutingPartitionRef, SelectionConfig, WorkerSelectionPolicyContext, WorkerType,
    };

    #[test]
    fn host_defaults_to_two_tier_and_accepts_explicit_additive_policy() {
        temp_env::with_var(
            dynamo_kv_router::plugins::host::DYN_ROUTER_WORKER_SELECTION_POLICY,
            None::<&str>,
            assert_host_policy_resolution,
        );
    }

    fn assert_host_policy_resolution() {
        let mut registry = router_plugin_registry();
        dynamo_router_policies::register(&mut registry).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            "worker_selection:\n  aggregated: dynamo-default-cost-fn\n  prefill: default\n  encode: dynamo-two-tier-cost-fn\n",
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            ..Default::default()
        };

        let unconfigured = KvRouterConfig::default();
        for (config, role, two_tier, exclusive_affinity) in [
            (&unconfigured, WorkerType::Aggregated, true, true),
            (&config, WorkerType::Aggregated, false, true),
            (&config, WorkerType::Prefill, true, true),
            (&config, WorkerType::Decode, true, true),
            (&config, WorkerType::Encode, true, false),
        ] {
            let factory = registry
                .resolve_for_worker_type(config, role)
                .unwrap()
                .unwrap();
            let policy = factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(config),
                role,
                RoutingPartitionRef::new("model", "default"),
            ));
            assert_eq!(policy.uses_exclusive_affinity_target(), exclusive_affinity);
            if two_tier {
                assert_eq!(
                    policy.required_worker_inputs(),
                    WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
                );
            } else {
                assert!(policy.runtime_config().is_ok());
            }
        }
    }
}
