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
use dynamo_runtime::component::DeviceType;
use dynamo_runtime::pipeline::{InstanceSelector, ModeSelectors, PushRouterOptions};
use dynamo_worker_selection::WorkerDevice;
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

    fn reads_worker_metrics(&self) -> bool {
        self.0.inputs().contains(WorkerInputs::WORKER_METRICS)
    }

    fn select_instance(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        device_type: &dyn Fn(u64) -> Option<DeviceType>,
        preview: bool,
    ) -> Option<u64> {
        self.select_instance_with_metrics(
            instance_ids,
            active_requests,
            device_type,
            &|_, _| None,
            preview,
        )
    }

    fn select_instance_with_metrics(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        device_type: &dyn Fn(u64) -> Option<DeviceType>,
        worker_metrics: &dyn Fn(u64, &str) -> Option<u64>,
        preview: bool,
    ) -> Option<u64> {
        let request = HostedSelectionRequest::new(0).with_preview(preview);
        let active_requests = self.reads_active_requests().then_some(active_requests);
        let devices = |instance_id| device_type(instance_id).map(worker_device);
        let worker_metrics = self.reads_worker_metrics().then_some(worker_metrics);
        self.0
            .select_with_worker_metrics(
                instance_ids,
                active_requests,
                Some(&devices),
                worker_metrics,
                &request,
            )
            .ok()
    }
}

/// A registered device in the plugin API's terms.
pub(crate) fn worker_device(device: DeviceType) -> WorkerDevice {
    match device {
        DeviceType::Cpu => WorkerDevice::Cpu,
        DeviceType::Cuda => WorkerDevice::Accelerator,
    }
}

/// `PushRouter` options that pick with the router-mode plugins.
pub fn push_router_options<T, U>() -> PushRouterOptions<T, U> {
    PushRouterOptions {
        selectors: Some(mode_selectors()),
        ..PushRouterOptions::default()
    }
}

/// Build and validate a hosted picker for `plugins` when a custom worker-selection policy is
/// configured. Shared by startup validation and `PushRouter` construction.
pub fn resolve_hosted_picker(
    plugins: &RouterPlugins,
    worker_type: WorkerType,
    kv_config: &KvRouterConfig,
    model_name: &str,
    namespace: &str,
) -> Result<Option<HostedWorkerPicker>, &'static str> {
    if plugins.request_classifier().is_some() {
        return Err("linked router plugins require --router-mode kv");
    }
    if !plugins.has_custom_worker_selection() {
        return Ok(None);
    }
    let Some(factory) = plugins.worker_selection() else {
        return Err("linked router plugins require --router-mode kv");
    };
    let picker = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(kv_config),
        worker_type,
        RoutingPartitionRef::new(model_name, namespace),
    ))
    .into_hosted_picker()
    .map_err(|_| "linked router plugins require --router-mode kv")?;
    if picker.inputs().contains(WorkerInputs::WORKER_METRICS)
        && !dynamo_runtime::pipeline::experimental::worker_metrics_enabled()
    {
        return Err("experimental worker metrics require DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS=1");
    }
    Ok(Some(picker))
}

/// `PushRouter` options that install a configured hosted worker-selection plugin when present
/// on `plugins`, falling back to [`push_router_options`] otherwise.
pub fn push_router_options_for_policy<T, U>(
    plugins: &RouterPluginBuilder,
    worker_type: WorkerType,
    kv_config: &KvRouterConfig,
    model_name: &str,
    namespace: &str,
) -> anyhow::Result<PushRouterOptions<T, U>> {
    let mut options = push_router_options::<T, U>();
    if let Some(picker) = resolve_hosted_picker(
        &plugins.plugins,
        worker_type,
        kv_config,
        model_name,
        namespace,
    )
    .map_err(anyhow::Error::msg)?
    {
        options.selector_override =
            Some(Arc::new(HostedInstanceSelector(picker)) as Arc<dyn InstanceSelector>);
    }
    Ok(options)
}

/// Carries configured plugins through the host's shared router construction.
#[derive(Clone)]
pub struct RouterPluginBuilder {
    plugins: RouterPlugins,
    install_request_classifier: bool,
}

impl Default for RouterPluginBuilder {
    fn default() -> Self {
        Self {
            plugins: RouterPlugins::default(),
            install_request_classifier: true,
        }
    }
}

impl RouterPluginBuilder {
    pub fn new(plugins: RouterPlugins) -> Self {
        Self {
            plugins,
            install_request_classifier: true,
        }
    }

    pub fn has_request_classifier(&self) -> bool {
        self.install_request_classifier && self.plugins.request_classifier().is_some()
    }

    pub fn without_request_classifier(&self) -> Self {
        Self {
            plugins: self.plugins.clone(),
            install_request_classifier: false,
        }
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
        if config.conditional_disagg_enabled && self.plugins.request_classifier().is_some() {
            anyhow::bail!(
                "conditional_disagg_enabled cannot be combined with a request_classifier"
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

    pub(crate) fn build_request_classifier_runtime(
        &self,
        context: dynamo_kv_router::plugins::request_classifier::RequestClassifierContext,
        shutdown: tokio_util::sync::CancellationToken,
    ) -> Option<Arc<dynamo_admission::RequestClassifierRuntime>> {
        self.install_request_classifier
            .then(|| self.plugins.request_classifier())
            .flatten()
            .map(|factory| {
                dynamo_admission::RequestClassifierRuntime::new(factory(context), shutdown)
            })
    }

    pub fn install(&self, router: &KvRouter) -> anyhow::Result<()> {
        if self.install_request_classifier
            && let Some(factory) = self.plugins.request_classifier()
        {
            router.install_request_classifier(factory(router.request_classifier_context()))?;
        }
        Ok(())
    }
}
