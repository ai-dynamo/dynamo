// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup registration for statically linked router plugins.

use std::collections::HashMap;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use thiserror::Error;

use super::hint_policy::{
    HintHost, HintPolicyFactory, HintPolicyProvider, HintPolicyRegistry, HintPolicyRegistryError,
};
use super::request_classifier::registry::RequestClassifierRegistry;
use super::request_classifier::{
    RequestClassifierFactory, RequestClassifierProvider, RequestClassifierRegistryError,
};
use super::worker_selection::WorkerSelectionPolicyFactory;
use super::worker_selection::config::{WorkerSelectionConfig, WorkerSelectionPolicySelection};
use crate::config::KvRouterConfig;
pub use crate::scheduling::config::DYN_ROUTER_DECODE_POLICY;
pub use crate::scheduling::config::DYN_ROUTER_PREFILL_POLICY;
pub use crate::scheduling::config::DYN_ROUTER_WORKER_SELECTION_POLICY;
use crate::scheduling::config::{
    WorkerSelectionPolicyConfigError, WorkerSelectionPolicySelections,
};
use dynamo_router_protocol::WorkerType;

/// Configured factories shared across router construction, with fresh instances per router.
#[derive(Clone, Default)]
pub struct RouterPlugins {
    worker_selection: Option<WorkerSelectionPolicyFactory>,
    dedicated_encoder: Option<(String, WorkerSelectionPolicyFactory)>,
    encoder_registry: Option<Arc<RouterPluginRegistry>>,
    custom_worker_selection: bool,
    request_classifier: Option<RequestClassifierFactory>,
}

impl RouterPlugins {
    pub fn with_worker_selection(mut self, factory: WorkerSelectionPolicyFactory) -> Self {
        self.worker_selection = Some(factory);
        self.custom_worker_selection = true;
        self
    }

    /// Opt a dedicated encoder into a hosted picker independently of the KV choosers.
    pub fn with_dedicated_encoder(
        mut self,
        name: String,
        factory: WorkerSelectionPolicyFactory,
    ) -> Self {
        self.dedicated_encoder = Some((name, factory));
        self
    }

    /// Resolve only the dedicated hop. A worker-advertised file without a
    /// startup bundle uses the host's linked registry.
    pub fn resolve_dedicated_encoder(
        &self,
        file: Option<&WorkerSelectionConfig>,
        linked: impl FnOnce() -> RouterPluginRegistry,
    ) -> Result<Option<(String, WorkerSelectionPolicyFactory)>, WorkerSelectionPolicyRegistryError>
    {
        if let Some(selection) = &self.dedicated_encoder {
            return Ok(Some(selection.clone()));
        }
        let Some(entry) = file
            .and_then(WorkerSelectionConfig::encode)
            .filter(|entry| !entry.is_default())
        else {
            return Ok(None);
        };
        let registry = self
            .encoder_registry
            .clone()
            .unwrap_or_else(|| Arc::new(linked()));
        Ok(registry
            .resolve_selected(file, Some(entry))?
            .map(|factory| (entry.label().to_owned(), factory)))
    }

    pub fn with_request_classifier(mut self, factory: RequestClassifierFactory) -> Self {
        self.request_classifier = Some(factory);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.worker_selection.is_none()
            && self.dedicated_encoder.is_none()
            && self.request_classifier.is_none()
    }

    /// Whether worker selection was explicitly supplied, rather than filled by the host default.
    /// Hosts use this to require typed worker discovery without delaying stock router startup.
    pub fn has_custom_worker_selection(&self) -> bool {
        self.custom_worker_selection
    }

    /// Whether explicit policy or classifier choices require custom-plugin frontend support.
    pub fn has_custom_plugins(&self) -> bool {
        self.custom_worker_selection
            || self.dedicated_encoder.is_some()
            || self.request_classifier.is_some()
    }

    pub fn worker_selection(&self) -> Option<&WorkerSelectionPolicyFactory> {
        self.worker_selection.as_ref()
    }

    pub fn request_classifier(&self) -> Option<&RequestClassifierFactory> {
        self.request_classifier.as_ref()
    }
}

/// Parses one policy instance's YAML parameters and creates its partition factory.
pub type WorkerSelectionPolicyProvider = Arc<
    dyn Fn(
            &WorkerSelectionPolicyParameters,
        ) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError>
        + Send
        + Sync,
>;

/// YAML parameters passed to a linked worker-selection policy provider.
#[derive(Debug, Clone)]
pub struct WorkerSelectionPolicyParameters(serde_yaml::Value);

impl WorkerSelectionPolicyParameters {
    fn new(value: serde_yaml::Value) -> Self {
        Self(value)
    }

    /// Deserialize this policy instance's parameter mapping into a policy-owned type.
    pub fn deserialize<T: DeserializeOwned>(
        &self,
    ) -> Result<T, WorkerSelectionPolicyProviderError> {
        serde_yaml::from_value(self.0.clone())
            .map_err(|source| WorkerSelectionPolicyProviderError::new(source.to_string()))
    }
}

/// A policy-owned validation failure while creating a parameterized policy factory.
#[derive(Debug, Error)]
#[error("{message}")]
pub struct WorkerSelectionPolicyProviderError {
    message: String,
}

impl WorkerSelectionPolicyProviderError {
    /// Construct an error suitable for user-facing startup diagnostics.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// A startup-only registry of worker-selection and request-classifier plugins linked into an
/// image.
#[derive(Clone, Default)]
pub struct RouterPluginRegistry {
    providers: HashMap<String, WorkerSelectionPolicyProvider>,
    request_classifiers: RequestClassifierRegistry,
    hint_policies: HintPolicyRegistry,
    default_factory: Option<WorkerSelectionPolicyFactory>,
}

/// An error from policy registration or startup resolution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum WorkerSelectionPolicyRegistryError {
    #[error("worker-selection policy type must not be empty")]
    EmptyName,
    #[error("routing host must supply a default worker-selection policy factory")]
    MissingDefault,
    #[error("worker-selection policy type 'default' is reserved for Dynamo's built-in selector")]
    ReservedDefault,
    #[error("worker-selection policy type {name:?} is already registered")]
    Duplicate { name: String },
    /// The policy selection in the router configuration could not be read. It carries the
    /// configuration error as its message and source only: that error's type is the host's.
    #[error(transparent)]
    Selection(Box<dyn std::error::Error + Send + Sync>),
    #[error("unknown worker-selection policy type {name:?}; available: {available}")]
    UnknownType { name: String, available: String },
    #[error("invalid parameters for worker-selection policy type {policy_type:?}: {source}")]
    Provider {
        policy_type: String,
        #[source]
        source: WorkerSelectionPolicyProviderError,
    },
}

/// A configuration error as the registry error that carries it.
fn selection_error(error: WorkerSelectionPolicyConfigError) -> WorkerSelectionPolicyRegistryError {
    WorkerSelectionPolicyRegistryError::Selection(Box::new(error))
}

impl RouterPluginRegistry {
    /// Register a worker-selection provider through the common plugin catalog.
    pub fn register_worker_selection(
        &mut self,
        name: impl Into<String>,
        provider: WorkerSelectionPolicyProvider,
    ) -> Result<(), WorkerSelectionPolicyRegistryError> {
        let name = name.into();
        if name.is_empty() {
            return Err(WorkerSelectionPolicyRegistryError::EmptyName);
        }
        if name == "default" {
            return Err(WorkerSelectionPolicyRegistryError::ReservedDefault);
        }
        if self.providers.contains_key(&name) {
            return Err(WorkerSelectionPolicyRegistryError::Duplicate { name });
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    /// Register a request-classifier type through the same catalog entry point as worker selection.
    pub fn register_request_classifier(
        &mut self,
        name: impl Into<String>,
        provider: RequestClassifierProvider,
    ) -> Result<(), RequestClassifierRegistryError> {
        self.request_classifiers.register(name, provider)
    }

    /// Register a hint-policy type
    /// with its hosts: the worker-selection plugins it runs under by default.
    ///
    /// Any role may list the hint in its `worker_selection` entry's `hints`. A role whose entry
    /// lists no `hints` runs the hints whose hosts include its worker-selection type, directly or
    /// through [`HintHost::AnyWorkerSelection`]. A hint with no hosts runs only where a role lists
    /// it. Hosts must be distinct, and the host's `resolve_plugins` rejects one that no linked plugin
    /// registers.
    ///
    /// Default hints are passive: the router starts no resources for what they read, and a non-KV
    /// routing mode skips them instead of failing, so they act only where the role's own
    /// configuration already provides their inputs.
    pub(crate) fn register_hint_policy(
        &mut self,
        name: impl Into<String>,
        provider: HintPolicyProvider,
        hosts: impl IntoIterator<Item = HintHost>,
    ) -> Result<(), HintPolicyRegistryError> {
        self.hint_policies.register(name, provider, hosts)
    }

    /// Register the hint policies Dynamo ships. `dynamo-router-policies` calls this from its
    /// `register`, next to the `kvcr` worker-selection type they run under by default.
    #[doc(hidden)]
    pub fn register_builtin_hint_policies(
        &mut self,
    ) -> Result<(), super::RouterPluginRegistryError> {
        Ok(super::hint_policy::register_builtin(self)?)
    }

    fn resolve_selections(
        &self,
        policy_config: Option<&WorkerSelectionConfig>,
        selected: WorkerSelectionPolicySelections,
    ) -> Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError> {
        let mut resolved = Vec::with_capacity(4);
        let aggregated = self.resolve_selected_cached(
            policy_config,
            selected.aggregated.as_ref(),
            &mut resolved,
        )?;
        let prefill =
            self.resolve_selected_cached(policy_config, selected.prefill.as_ref(), &mut resolved)?;
        let decode =
            self.resolve_selected_cached(policy_config, selected.decode.as_ref(), &mut resolved)?;
        let encode =
            self.resolve_selected_cached(policy_config, selected.encode.as_ref(), &mut resolved)?;

        if aggregated.is_none() && prefill.is_none() && decode.is_none() && encode.is_none() {
            return Ok(self.default_factory.clone());
        }

        let [aggregated, prefill, decode, encode] = [aggregated, prefill, decode, encode]
            .map(|factory| factory.or_else(|| self.default_factory.clone()));
        let required = |factory: Option<WorkerSelectionPolicyFactory>| {
            factory.ok_or(WorkerSelectionPolicyRegistryError::MissingDefault)
        };
        let (aggregated, prefill, decode, encode) = (
            required(aggregated)?,
            required(prefill)?,
            required(decode)?,
            required(encode)?,
        );
        Ok(Some(Arc::new(move |context| {
            let selected = match context.worker_type() {
                WorkerType::Aggregated => &aggregated,
                WorkerType::Prefill => &prefill,
                WorkerType::Decode => &decode,
                WorkerType::Encode => &encode,
            };
            selected(context)
        })))
    }

    fn resolve_selected_cached(
        &self,
        config: Option<&WorkerSelectionConfig>,
        selected: Option<&WorkerSelectionPolicySelection>,
        resolved: &mut Vec<(WorkerSelectionPolicySelection, WorkerSelectionPolicyFactory)>,
    ) -> Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError> {
        let Some(selected) = selected else {
            return Ok(None);
        };
        if let Some((_, factory)) = resolved.iter().find(|(known, _)| known == selected) {
            return Ok(Some(factory.clone()));
        }
        let factory = self.resolve_selected(config, Some(selected))?;
        if let Some(factory) = factory {
            resolved.push((selected.clone(), factory.clone()));
            Ok(Some(factory))
        } else {
            Ok(None)
        }
    }

    /// Resolve one role's selection to a factory.
    ///
    /// A bare name is the reserved `default`, a registered policy type with default parameters,
    /// or (deprecated) an entry in `worker_selection.instances`. An inline spec names its type
    /// and parameters directly. Roles selecting the same policy share one factory.
    fn resolve_selected(
        &self,
        config: Option<&WorkerSelectionConfig>,
        selected: Option<&WorkerSelectionPolicySelection>,
    ) -> Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError> {
        let Some(selected) = selected else {
            return Ok(self.default_factory.clone());
        };
        let (policy_type, parameters) = match selected {
            WorkerSelectionPolicySelection::Named(name) if name == "default" => {
                return Ok(self.default_factory.clone());
            }
            WorkerSelectionPolicySelection::Named(name) => {
                match config.and_then(|config| config.instance(name)) {
                    Some(instance) => (instance.policy_type(), instance.parameters().clone()),
                    None if self.providers.contains_key(name.as_str()) => (
                        name.as_str(),
                        serde_yaml::Value::Mapping(Default::default()),
                    ),
                    None => {
                        return Err(WorkerSelectionPolicyRegistryError::UnknownType {
                            name: name.clone(),
                            available: self.available_selections(config),
                        });
                    }
                }
            }
            WorkerSelectionPolicySelection::Inline(instance) => {
                (instance.policy_type(), instance.parameters().clone())
            }
        };
        let provider = self.providers.get(policy_type).ok_or_else(|| {
            WorkerSelectionPolicyRegistryError::UnknownType {
                name: policy_type.to_owned(),
                available: self.available_policy_types(),
            }
        })?;
        provider(&WorkerSelectionPolicyParameters::new(parameters))
            .map(Some)
            .map_err(|source| WorkerSelectionPolicyRegistryError::Provider {
                policy_type: policy_type.to_owned(),
                source,
            })
    }

    /// Everything a bare selection string may name: registered types, then deprecated instances.
    fn available_selections(&self, config: Option<&WorkerSelectionConfig>) -> String {
        let mut available = self.providers.keys().cloned().collect::<Vec<_>>();
        available.sort_unstable();
        available.extend(
            config
                .map(WorkerSelectionConfig::instance_names)
                .unwrap_or_default(),
        );
        if available.is_empty() {
            "<none>".to_owned()
        } else {
            available.join(", ")
        }
    }

    /// Build the factory for one registered policy type from `parameters`, the mapping a policy
    /// file would give it.
    pub(crate) fn resolve_type_with(
        &self,
        policy_type: &str,
        parameters: serde_yaml::Value,
    ) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyRegistryError> {
        let provider = self.providers.get(policy_type).ok_or_else(|| {
            WorkerSelectionPolicyRegistryError::UnknownType {
                name: policy_type.to_owned(),
                available: self.available_policy_types(),
            }
        })?;
        provider(&WorkerSelectionPolicyParameters::new(parameters)).map_err(|source| {
            WorkerSelectionPolicyRegistryError::Provider {
                policy_type: policy_type.to_owned(),
                source,
            }
        })
    }

    /// Build the factory for one registered classifier type from `parameters`, the mapping a
    /// policy file would give it.
    pub(crate) fn resolve_classifier_type_with(
        &self,
        classifier_type: &str,
        parameters: serde_yaml::Value,
    ) -> Result<RequestClassifierFactory, RequestClassifierRegistryError> {
        self.request_classifiers
            .resolve_type_with(classifier_type, parameters, 1, false)
    }

    fn available_policy_types(&self) -> String {
        let mut available = self.providers.keys().cloned().collect::<Vec<_>>();
        available.sort_unstable();
        if available.is_empty() {
            "<none>".to_owned()
        } else {
            available.join(", ")
        }
    }
}

impl crate::plugins::host::RouterPluginRegistryHostExt for RouterPluginRegistry {
    fn with_default_factory(mut self, factory: WorkerSelectionPolicyFactory) -> Self {
        self.default_factory = Some(factory);
        self
    }

    fn resolve_plugins(
        &self,
        config: &KvRouterConfig,
    ) -> Result<RouterPlugins, super::RouterPluginRegistryError> {
        self.hint_policies.check_hosts(|host| match host {
            HintHost::AnyWorkerSelection => true,
            HintHost::WorkerSelection(policy_type) => {
                policy_type == "default" || self.providers.contains_key(policy_type)
            }
        })?;
        let mut plugins = RouterPlugins {
            worker_selection: self.resolve(config)?,
            custom_worker_selection: config
                .selected_worker_selection_policy_instance()
                .map_err(selection_error)?
                .is_some(),
            request_classifier: self.resolve_request_classifier(config)?,
            ..Default::default()
        };
        let file = config.worker_selection_config().map_err(|source| {
            selection_error(WorkerSelectionPolicyConfigError::Config { source })
        })?;
        if let Some(entry) = file
            .and_then(WorkerSelectionConfig::encode)
            .filter(|entry| !entry.is_default())
        {
            let selected = config
                .selected_worker_selection_policy_instances()
                .map_err(selection_error)?;
            if selected.encode.as_ref() == Some(entry) {
                plugins.dedicated_encoder = plugins
                    .worker_selection
                    .clone()
                    .map(|factory| (entry.label().to_owned(), factory));
            } else {
                // A KV override masked this entry. Defer it until discovery
                // actually needs a dedicated encoder, retaining private providers.
                plugins.encoder_registry = Some(Arc::new(self.clone()));
            }
        }
        Ok(plugins)
    }

    fn resolve_request_classifier(
        &self,
        config: &KvRouterConfig,
    ) -> Result<Option<RequestClassifierFactory>, RequestClassifierRegistryError> {
        self.request_classifiers.resolve(config)
    }

    fn resolve_hint_policies(
        &self,
        config: &KvRouterConfig,
    ) -> Result<HintPolicyFactory, HintPolicyRegistryError> {
        self.hint_policies.resolve(config)
    }

    fn is_empty(&self) -> bool {
        self.providers.is_empty()
            && self.request_classifiers.is_empty()
            && self.hint_policies.is_empty()
    }

    fn resolve(
        &self,
        config: &KvRouterConfig,
    ) -> Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError> {
        let selected = config
            .selected_worker_selection_policy_instances()
            .map_err(selection_error)?;
        let policy_config = config.worker_selection_config().map_err(|source| {
            selection_error(WorkerSelectionPolicyConfigError::Config { source })
        })?;
        self.resolve_selections(policy_config, selected)
    }

    fn resolve_for_worker_type(
        &self,
        config: &KvRouterConfig,
        worker_type: WorkerType,
    ) -> Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError> {
        let selected = config
            .selected_worker_selection_policy_instances()
            .map_err(selection_error)?;
        let selected = match worker_type {
            WorkerType::Aggregated => selected.aggregated,
            WorkerType::Prefill => selected.prefill,
            WorkerType::Decode => selected.decode,
            WorkerType::Encode => selected.encode,
        };
        let policy_config = config.worker_selection_config().map_err(|source| {
            selection_error(WorkerSelectionPolicyConfigError::Config { source })
        })?;
        self.resolve_selected(policy_config, selected.as_ref())
    }

    fn resolve_type(
        &self,
        policy_type: &str,
    ) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyRegistryError> {
        self.resolve_type_with(policy_type, serde_yaml::Value::Mapping(Default::default()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::host::RouterPluginRegistryHostExt;
    use crate::plugins::worker_selection::SelectionConfig;
    use dynamo_router_protocol::identity::RoutingPartitionRef;
    use dynamo_worker_selection::WorkerSelectionPolicyError;
    use dynamo_worker_selection::{
        WorkerInputView, WorkerPicker, WorkerSelectionPolicy, WorkerSelectionPolicyContext,
        WorkerSelectionRequest,
    };
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Parameters {
        threshold: usize,
    }

    fn policy(_context: WorkerSelectionPolicyContext<'_>) -> WorkerSelectionPolicy {
        unreachable!("registry tests never invoke policy factories")
    }

    fn provider(
        parameters: &WorkerSelectionPolicyParameters,
    ) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
        let parameters: Parameters = parameters.deserialize()?;
        if parameters.threshold == 0 {
            return Err(WorkerSelectionPolicyProviderError::new(
                "threshold must be greater than zero",
            ));
        }
        Ok(Arc::new(policy))
    }

    struct NeverPicker;

    impl WorkerPicker for NeverPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            unreachable!("registry tests only construct policies")
        }
    }

    fn recording_provider(
        provider_calls: Arc<AtomicUsize>,
        factory_calls: Arc<Mutex<Vec<(usize, String)>>>,
    ) -> WorkerSelectionPolicyProvider {
        Arc::new(move |parameters| {
            let parameters: Parameters = parameters.deserialize()?;
            provider_calls.fetch_add(1, Ordering::Relaxed);
            let factory_calls = factory_calls.clone();
            Ok(Arc::new(move |context| {
                factory_calls
                    .lock()
                    .unwrap()
                    .push((parameters.threshold, context.worker_type().to_string()));
                WorkerSelectionPolicy::new(
                    context.worker_type().as_str(),
                    Vec::new(),
                    Box::new(NeverPicker),
                )
            }))
        })
    }

    fn named(name: &str) -> WorkerSelectionPolicySelection {
        WorkerSelectionPolicySelection::Named(name.to_owned())
    }

    fn selection(yaml: &str) -> WorkerSelectionConfig {
        crate::scheduling::RouterPolicyConfig::from_yaml(yaml)
            .unwrap()
            .worker_selection()
            .unwrap()
            .clone()
    }

    /// The deprecated `instances:` form: roles reference a named `{type, parameters}` pair.
    fn config() -> WorkerSelectionConfig {
        selection(
            r#"
worker_selection:
  aggregated: first
  encode: second
  instances:
    - name: first
      type: alpha
      parameters:
        threshold: 1
    - name: second
      type: beta
      parameters:
        threshold: 2
"#,
        )
    }

    #[test]
    fn inline_specs_and_bare_types_resolve_and_share_factories() {
        let provider_calls = Arc::new(AtomicUsize::new(0));
        let factory_calls = Arc::new(Mutex::new(Vec::new()));
        let mut registry = RouterPluginRegistry::default();
        registry
            .register_worker_selection(
                "alpha",
                recording_provider(provider_calls.clone(), factory_calls.clone()),
            )
            .unwrap();
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            r#"
worker_selection:
  aggregated:
    type: alpha
    parameters:
      threshold: 1
  prefill: {type: alpha, parameters: {threshold: 1}}
  decode:
    type: alpha
    parameters:
      threshold: 2
  encode: default
"#,
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        let factory = registry
            .with_default_factory(Arc::new(policy))
            .resolve(&config)
            .unwrap()
            .unwrap();
        let partition = RoutingPartitionRef::new("model", "default");
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Aggregated,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Prefill,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            partition,
        ));
        // Two distinct inline specs: identical ones share a factory.
        assert_eq!(provider_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            *factory_calls.lock().unwrap(),
            vec![
                (1, "aggregated".to_string()),
                (1, "prefill".to_string()),
                (2, "decode".to_string()),
            ]
        );

        // A bare string that is a registered type resolves with default parameters; the test
        // provider requires `threshold`, so that surfaces as a provider error rather than an
        // unknown-type error.
        let registry = {
            let mut registry = RouterPluginRegistry::default();
            registry
                .register_worker_selection("alpha", Arc::new(provider))
                .unwrap();
            registry
        };
        assert!(matches!(
            registry.resolve_selected(None, Some(&named("alpha"))),
            Err(WorkerSelectionPolicyRegistryError::Provider { policy_type, .. })
                if policy_type == "alpha"
        ));
        // Deprecated instance names still win over a type of the same spelling.
        let shadowing = selection(
            r#"
worker_selection:
  aggregated: alpha
  instances:
    - name: alpha
      type: alpha
      parameters:
        threshold: 3
"#,
        );
        assert!(
            registry
                .resolve_selected(Some(&shadowing), Some(&named("alpha")))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn classifier_only_catalog_resolves_through_common_bundle() {
        struct PassThrough;
        impl super::super::request_classifier::RequestClassifier for PassThrough {}

        let provider_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = RouterPluginRegistry::default();
        assert!(registry.is_empty());
        registry
            .register_request_classifier(
                "test",
                Arc::new({
                    let provider_calls = provider_calls.clone();
                    move |_| {
                        provider_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(Arc::new(|_| Box::new(PassThrough)))
                    }
                }),
            )
            .unwrap();
        assert!(!registry.is_empty());
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy_file.path(), "request_classifier:\n  type: test\n").unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        let plugins = registry.resolve_plugins(&config).unwrap();
        assert!(!plugins.is_empty());
        assert!(plugins.worker_selection().is_none());
        let _first = plugins.request_classifier().unwrap()(
            crate::plugins::request_classifier::RequestClassifierContext::new(16, Vec::new),
        );
        let _second = plugins.clone().request_classifier().unwrap()(
            crate::plugins::request_classifier::RequestClassifierContext::new(16, Vec::new),
        );
        assert_eq!(provider_calls.load(Ordering::Relaxed), 1);
        assert!(
            RouterPluginRegistry::default()
                .resolve_plugins(&KvRouterConfig::default())
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            RouterPluginRegistry::default().resolve_plugins(&config),
            Err(super::super::RouterPluginRegistryError::RequestClassifier(
                RequestClassifierRegistryError::UnknownType { .. }
            ))
        ));
    }

    #[test]
    fn resolved_factory_dispatches_role_specific_instances() {
        let provider_calls = Arc::new(AtomicUsize::new(0));
        let factory_calls = Arc::new(Mutex::new(Vec::new()));
        let mut registry = RouterPluginRegistry::default();
        registry
            .register_worker_selection(
                "alpha",
                recording_provider(provider_calls.clone(), factory_calls.clone()),
            )
            .unwrap();
        registry
            .register_worker_selection(
                "beta",
                recording_provider(provider_calls.clone(), factory_calls.clone()),
            )
            .unwrap();
        let config = config();
        let factory = registry
            .resolve_selections(
                Some(&config),
                WorkerSelectionPolicySelections {
                    aggregated: Some(named("first")),
                    prefill: Some(named("first")),
                    decode: Some(named("second")),
                    encode: Some(named("second")),
                },
            )
            .unwrap()
            .unwrap();
        let router_config = KvRouterConfig::default();
        let partition = RoutingPartitionRef::new("model", "default");

        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&router_config),
            WorkerType::Prefill,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&router_config),
            WorkerType::Decode,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&router_config),
            WorkerType::Aggregated,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&router_config),
            WorkerType::Encode,
            partition,
        ));

        assert_eq!(provider_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            *factory_calls.lock().unwrap(),
            vec![
                (1, "prefill".to_string()),
                (2, "decode".to_string()),
                (1, "aggregated".to_string()),
                (2, "encode".to_string()),
            ]
        );
    }

    #[test]
    fn partial_role_selection_requires_an_explicit_fallback() {
        let mut registry = RouterPluginRegistry::default();
        registry
            .register_worker_selection("alpha", Arc::new(provider))
            .unwrap();
        let config = config();
        let selections = WorkerSelectionPolicySelections {
            aggregated: Some(named("first")),
            prefill: None,
            decode: None,
            encode: None,
        };
        assert!(matches!(
            registry.resolve_selections(Some(&config), selections),
            Err(WorkerSelectionPolicyRegistryError::MissingDefault)
        ));
    }

    #[test]
    fn role_scoped_resolution_ignores_unlinked_policy_types_for_other_roles() {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            r#"
worker_selection:
  aggregated:
    type: alpha
    parameters:
      threshold: 1
  prefill: unlinked
"#,
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        let mut registry = RouterPluginRegistry::default();
        registry
            .register_worker_selection("alpha", Arc::new(provider))
            .unwrap();

        assert!(
            registry
                .resolve_for_worker_type(&config, WorkerType::Aggregated)
                .unwrap()
                .is_some()
        );
        assert!(matches!(
            registry.resolve(&config),
            Err(WorkerSelectionPolicyRegistryError::UnknownType { name, .. }) if name == "unlinked"
        ));
    }

    #[test]
    fn inline_spec_errors_name_the_offending_key() {
        let typo = crate::scheduling::RouterPolicyConfig::from_yaml(
            r#"
worker_selection:
  aggregated:
    type: alpha
    paramters:
      x: 1
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(typo.contains("worker_selection.aggregated"), "{typo}");
        assert!(typo.contains("paramters"), "{typo}");

        let scalar =
            crate::scheduling::RouterPolicyConfig::from_yaml("worker_selection:\n  decode: 5\n")
                .unwrap_err()
                .to_string();
        assert!(
            scalar.contains("worker_selection.decode must be a policy type name"),
            "{scalar}"
        );
    }

    #[test]
    fn rejects_invalid_and_unknown_names() {
        let mut registry = RouterPluginRegistry::default();
        let provider: WorkerSelectionPolicyProvider = Arc::new(provider);

        assert!(matches!(
            registry.resolve_selected(None, Some(&named("missing"))),
            Err(WorkerSelectionPolicyRegistryError::UnknownType { available, .. }) if available == "<none>"
        ));
        assert!(matches!(
            registry.register_worker_selection("", provider.clone()),
            Err(WorkerSelectionPolicyRegistryError::EmptyName)
        ));
        assert!(matches!(
            registry.register_worker_selection("default", provider.clone()),
            Err(WorkerSelectionPolicyRegistryError::ReservedDefault)
        ));
        registry
            .register_worker_selection("alpha", provider.clone())
            .unwrap();
        assert!(matches!(
            registry.register_worker_selection("alpha", provider),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "alpha"
        ));

        let missing_type = selection(
            r#"
worker_selection:
  aggregated:
    type: missing
    parameters: {}
"#,
        );
        assert!(matches!(
            registry.resolve_selected(Some(&missing_type), missing_type.aggregated()),
            Err(WorkerSelectionPolicyRegistryError::UnknownType { name, available })
                if name == "missing" && available == "alpha"
        ));
        // A bare name that is neither a type nor a deprecated instance lists both.
        let shadow = selection(
            r#"
worker_selection:
  aggregated: nope
  instances:
    - name: legacy
      type: alpha
"#,
        );
        assert!(matches!(
            registry.resolve_selected(Some(&shadow), shadow.aggregated()),
            Err(WorkerSelectionPolicyRegistryError::UnknownType { name, available })
                if name == "nope" && available == "alpha, legacy"
        ));

        let config = selection(
            r#"
worker_selection:
  aggregated:
    type: alpha
    parameters:
      threshold: 0
"#,
        );
        assert!(matches!(
            registry.resolve_selected(Some(&config), config.aggregated()),
            Err(WorkerSelectionPolicyRegistryError::Provider { policy_type, .. })
                if policy_type == "alpha"
        ));
    }
}
