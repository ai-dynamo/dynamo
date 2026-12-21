// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host construction for the resolved router plugin bundle.

use std::sync::{Arc, OnceLock};

use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_kv_router::plugins::worker_selection::{WorkerInputs, WorkerSelectionPolicyFactory};
use dynamo_runtime::component::DeviceType;
use dynamo_runtime::pipeline::{InstanceSelector, ModeSelectors, PushRouterOptions};
use dynamo_worker_selection::WorkerDevice;
use dynamo_worker_selection::host::{HostedSelectionRequest, HostedWorkerPicker};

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
        Some(Arc::new(HostedInstanceSelector { picker, name: None }) as Arc<dyn InstanceSelector>)
    })
}

/// Lets `PushRouter` run a hosted picker. Its callers carry no LLM request, so the selection
/// sees a zero-token request. The runtime names no router crate, so the frontend host, which
/// depends on both, carries the adapter.
pub(crate) struct HostedInstanceSelector {
    pub(crate) picker: HostedWorkerPicker,
    pub(crate) name: Option<String>,
}

impl InstanceSelector for HostedInstanceSelector {
    fn reads_active_requests(&self) -> bool {
        let inputs = self.picker.inputs();
        inputs.contains(WorkerInputs::ACTIVE_REQUESTS)
            || inputs.contains(WorkerInputs::ENCODER_WORK)
    }

    fn policy_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    fn try_select_instance(
        &self,
        ids: &[u64],
        active: &dyn Fn(u64) -> u64,
        device: &dyn Fn(u64) -> Option<DeviceType>,
    ) -> anyhow::Result<Option<u64>> {
        if self.name.is_none() {
            return Ok(self.select_instance(ids, active, device, false));
        }
        self.pick(ids, active, device, false).map(Some)
    }

    fn select_instance(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        device_type: &dyn Fn(u64) -> Option<DeviceType>,
        preview: bool,
    ) -> Option<u64> {
        self.pick(instance_ids, active_requests, device_type, preview)
            .ok()
    }
}

impl HostedInstanceSelector {
    fn pick(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        device_type: &dyn Fn(u64) -> Option<DeviceType>,
        preview: bool,
    ) -> anyhow::Result<u64> {
        let request = HostedSelectionRequest::new(0).with_preview(preview);
        let active_requests = self.reads_active_requests().then_some(active_requests);
        let devices = |instance_id| device_type(instance_id).map(worker_device);
        self.picker
            .select_with_devices(instance_ids, active_requests, &devices, &request)
            .map_err(Into::into)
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

    pub(crate) fn dedicated_encoder(
        &self,
        file: Option<&dynamo_kv_router::plugins::host::WorkerSelectionConfig>,
    ) -> anyhow::Result<Option<(String, WorkerSelectionPolicyFactory)>> {
        Ok(self
            .plugins
            .resolve_dedicated_encoder(file, router_plugin_registry)?)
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
