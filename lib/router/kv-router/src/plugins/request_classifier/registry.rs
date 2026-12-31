// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup registration for statically linked request-classifier plugins.

use std::collections::HashMap;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use thiserror::Error;

use super::{RequestClassifier, RequestClassifierContext};
use crate::config::KvRouterConfig;
use crate::scheduling::RouterPolicyConfig;
use dynamo_admission::PolicyClassTargets;

/// Creates one classifier per routed model during router construction, not per request.
pub type RequestClassifierFactory =
    Arc<dyn Fn(RequestClassifierContext) -> Box<dyn RequestClassifier> + Send + Sync>;

/// Validates plugin-owned YAML parameters once and returns a per-router factory.
pub type RequestClassifierProvider = Arc<
    dyn Fn(
            &RequestClassifierParameters,
        ) -> Result<RequestClassifierFactory, RequestClassifierProviderError>
        + Send
        + Sync,
>;

/// YAML parameters passed to a linked request-classifier provider, and what it may read of the
/// policy file they come from.
#[derive(Debug, Clone)]
pub struct RequestClassifierParameters {
    parameters: serde_yaml::Value,
    max_policy_classes: usize,
    has_non_queueing_class: bool,
    policy_classes: Vec<PolicyClassTargets>,
}

impl RequestClassifierParameters {
    /// `parameters` alone, as a file that declares no policy classes gives them.
    pub(crate) fn new(parameters: serde_yaml::Value) -> Self {
        Self {
            parameters,
            max_policy_classes: 1,
            has_non_queueing_class: false,
            policy_classes: Vec::new(),
        }
    }

    /// The parameters `policy` gives its classifier.
    fn from_policy(policy: &RouterPolicyConfig, parameters: serde_yaml::Value) -> Self {
        Self {
            parameters,
            max_policy_classes: policy.max_policy_classes(),
            has_non_queueing_class: policy.has_non_queueing_class(),
            policy_classes: policy.policy_class_targets(),
        }
    }

    /// Every policy class the file declares, with its `slo_ttft_ms` and `slo_itl_ms`: the root
    /// profile's classes, then each model's in name order. Empty when it declares none.
    pub fn policy_classes(&self) -> &[PolicyClassTargets] {
        &self.policy_classes
    }

    /// Largest number of classes in any one policy profile, including model overrides.
    pub fn max_policy_classes(&self) -> usize {
        self.max_policy_classes
    }

    /// Whether any class bypasses the dispatch gate, including in model overrides.
    pub fn has_non_queueing_class(&self) -> bool {
        self.has_non_queueing_class
    }

    /// Deserialize the parameter mapping into the plugin's own configuration type.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, RequestClassifierProviderError> {
        serde_yaml::from_value(self.parameters.clone())
            .map_err(|source| RequestClassifierProviderError::new(source.to_string()))
    }
}

/// A plugin-owned parameter validation failure reported during startup.
#[derive(Debug, Error)]
#[error("{message}")]
pub struct RequestClassifierProviderError {
    message: String,
}

impl RequestClassifierProviderError {
    /// Construct an error suitable for user-facing startup diagnostics.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct RequestClassifierRegistry {
    providers: HashMap<String, RequestClassifierProvider>,
}

/// An error from classifier registration or startup resolution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RequestClassifierRegistryError {
    #[error("request-classifier type must not be empty")]
    EmptyName,
    #[error("request-classifier type 'default' is reserved for Dynamo's pass-through behavior")]
    ReservedDefault,
    #[error("request-classifier type {name:?} is already registered")]
    Duplicate { name: String },
    /// It carries the configuration error as its message and source only: that error's type
    /// is the host's.
    #[error("could not load request_classifier from router_policy_config: {source}")]
    Config {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("unknown request-classifier type {name:?}; linked classifier types: {available}")]
    UnknownType { name: String, available: String },
    #[error("invalid parameters for request-classifier type {classifier_type:?}: {source}")]
    Provider {
        classifier_type: String,
        #[source]
        source: RequestClassifierProviderError,
    },
}

impl RequestClassifierRegistry {
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        provider: RequestClassifierProvider,
    ) -> Result<(), RequestClassifierRegistryError> {
        let name = name.into();
        if name.is_empty() {
            return Err(RequestClassifierRegistryError::EmptyName);
        }
        if name == "default" {
            return Err(RequestClassifierRegistryError::ReservedDefault);
        }
        if self.providers.contains_key(&name) {
            return Err(RequestClassifierRegistryError::Duplicate { name });
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    pub fn resolve(
        &self,
        config: &KvRouterConfig,
    ) -> Result<Option<RequestClassifierFactory>, RequestClassifierRegistryError> {
        let Some(policy) = config.loaded_policy_config().map_err(|source| {
            RequestClassifierRegistryError::Config {
                source: Box::new(source),
            }
        })?
        else {
            return Ok(None);
        };
        self.resolve_policy(policy)
    }

    /// Build the factory for the classifier `policy` configures, if any.
    pub(crate) fn resolve_policy(
        &self,
        policy: &RouterPolicyConfig,
    ) -> Result<Option<RequestClassifierFactory>, RequestClassifierRegistryError> {
        policy
            .request_classifier()
            .map(|classifier| {
                self.resolve_type_with(
                    classifier.classifier_type(),
                    RequestClassifierParameters::from_policy(
                        policy,
                        classifier.parameters().clone(),
                    ),
                )
            })
            .transpose()
    }

    /// Build the factory for one registered classifier type from `parameters`.
    pub(crate) fn resolve_type_with(
        &self,
        classifier_type: &str,
        parameters: RequestClassifierParameters,
    ) -> Result<RequestClassifierFactory, RequestClassifierRegistryError> {
        let provider = self.providers.get(classifier_type).ok_or_else(|| {
            RequestClassifierRegistryError::UnknownType {
                name: classifier_type.to_owned(),
                available: self.available_classifier_types(),
            }
        })?;
        provider(&parameters).map_err(|source| RequestClassifierRegistryError::Provider {
            classifier_type: classifier_type.to_owned(),
            source,
        })
    }

    fn available_classifier_types(&self) -> String {
        let mut available = self.providers.keys().cloned().collect::<Vec<_>>();
        available.sort_unstable();
        if available.is_empty() {
            "<none>".to_owned()
        } else {
            available.join(", ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::request_classifier::RequestClassifier;

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Parameters {
        limit: usize,
    }

    struct PassThrough;

    impl RequestClassifier for PassThrough {}

    fn provider(
        parameters: &RequestClassifierParameters,
    ) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
        let parameters: Parameters = parameters.deserialize()?;
        if parameters.limit == 0 {
            return Err(RequestClassifierProviderError::new(
                "limit must be greater than zero",
            ));
        }
        Ok(Arc::new(|_| Box::new(PassThrough)))
    }

    fn config(yaml: &str) -> (tempfile::NamedTempFile, KvRouterConfig) {
        let policy = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy.path(), yaml).unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..Default::default()
        };
        (policy, config)
    }

    const VALID_CONFIG: &str = r#"
request_classifier:
  type: test
  parameters:
    limit: 4
"#;

    #[test]
    fn resolves_linked_classifier_and_validates_parameters() {
        let mut registry = RequestClassifierRegistry::default();
        registry.register("test", Arc::new(provider)).unwrap();
        let (_policy, valid_config) = config(VALID_CONFIG);
        let factory = registry.resolve(&valid_config).unwrap().unwrap();
        let classifier = factory(RequestClassifierContext::new(16, Vec::new));
        let _: Box<dyn RequestClassifier> = classifier;

        let (_policy, invalid) = config(
            r#"
request_classifier:
  type: test
  parameters:
    limit: 0
"#,
        );
        assert!(matches!(
            registry.resolve(&invalid),
            Err(RequestClassifierRegistryError::Provider {
                classifier_type,
                ..
            }) if classifier_type == "test"
        ));
    }

    #[test]
    fn rejects_duplicate_reserved_and_unknown_types() {
        let provider: RequestClassifierProvider = Arc::new(provider);
        let mut registry = RequestClassifierRegistry::default();
        assert!(matches!(
            registry.register("", provider.clone()),
            Err(RequestClassifierRegistryError::EmptyName)
        ));
        assert!(matches!(
            registry.register("default", provider.clone()),
            Err(RequestClassifierRegistryError::ReservedDefault)
        ));
        registry.register("test", provider.clone()).unwrap();
        assert!(matches!(
            registry.register("test", provider),
            Err(RequestClassifierRegistryError::Duplicate { .. })
        ));

        let (_policy, config) = config(VALID_CONFIG);
        let empty = RequestClassifierRegistry::default();
        assert!(matches!(
            empty.resolve(&config),
            Err(RequestClassifierRegistryError::UnknownType { name, .. }) if name == "test"
        ));
    }
}
