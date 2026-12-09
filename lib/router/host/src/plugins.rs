// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host construction for the resolved router plugin bundle.

use std::sync::{Arc, OnceLock};

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::host::{
    RouterPluginRegistryHostExt, RouterPlugins, WorkerSelectionPolicyHostExt,
};
use dynamo_kv_router::plugins::worker_selection::{
    WorkerInputs, WorkerSelectionPolicyContext, WorkerSelectionPolicyFactory,
};
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_runtime::pipeline::{InstanceSelector, ModeSelectors, PushRouterOptions};
use dynamo_worker_selection::host::{HostedSelectionRequest, HostedWorkerPicker, SelectionConfig};

use super::{KvRouter, SelectionPolicySource};

static INSTALLED_PLUGINS: OnceLock<RouterPluginRegistry> = OnceLock::new();

/// The worker-selection policy hosts run when no policy is configured, including for a
/// `default` selection. Every host install path reads it from here, so changing the default
/// policy is a change to this function alone.
fn host_default_factory() -> WorkerSelectionPolicyFactory {
    dynamo_router_policies::default_factory()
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

    fn reads_advisory_load(&self) -> bool {
        self.0.inputs().contains(WorkerInputs::ADVISORY_LOAD)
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

    fn select_instance_with_advisory(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        advisory_load: &dyn Fn(u64) -> Option<u64>,
        preview: bool,
    ) -> Option<u64> {
        let request = HostedSelectionRequest::new(0).with_preview(preview);
        let active_requests = self.reads_active_requests().then_some(active_requests);
        let advisory_load = self.reads_advisory_load().then_some(advisory_load);
        self.0
            .select_with_advisory_load(instance_ids, active_requests, advisory_load, &request)
            .ok()
    }
}

/// `PushRouter` options that pick with the router-mode plugins.
pub fn push_router_options<T, U>() -> PushRouterOptions<T, U> {
    PushRouterOptions {
        selectors: Some(mode_selectors()),
        ..PushRouterOptions::default()
    }
}

/// `PushRouter` options that install a configured hosted worker-selection plugin when present
/// on `plugins` (for example, `dynamo-action-load` configured via `--router-policy-config`),
/// falling back to [`push_router_options`] otherwise.
pub fn push_router_options_for_policy<T, U>(
    plugins: &RouterPluginBuilder,
    worker_type: WorkerType,
    kv_config: &KvRouterConfig,
    model_name: &str,
    namespace: &str,
) -> anyhow::Result<PushRouterOptions<T, U>> {
    let mut options = push_router_options::<T, U>();
    if plugins.has_custom_worker_selection()
        && let Some(factory) = plugins.plugins.worker_selection()
    {
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(kv_config),
            worker_type,
            RoutingPartitionRef::new(model_name, namespace),
        ));
        let picker = policy.into_hosted_picker().map_err(|_| {
            anyhow::anyhow!(
                "configured worker-selection policy for {worker_type:?} requires KV routing"
            )
        })?;
        options.selector_override =
            Some(Arc::new(HostedInstanceSelector(picker)) as Arc<dyn InstanceSelector>);
    }
    Ok(options)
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
