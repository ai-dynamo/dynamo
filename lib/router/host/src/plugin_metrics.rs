// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Prometheus registry a request classifier registers its own metrics on
//! (`RequestClassifierContext::metrics`), served with the router's.

use std::collections::HashMap;
use std::sync::OnceLock;

use dynamo_metrics::prometheus_names::{labels, name_prefix};
use dynamo_metrics::{AttachedPrometheusRegistry, MetricsHierarchy};

/// One classifier's registry. It is served from the first [`Self::registry`] call until this is
/// dropped with the router, so a model that goes away takes its classifier's series with it.
#[derive(Default)]
pub(crate) struct PluginMetrics(OnceLock<(prometheus::Registry, AttachedPrometheusRegistry)>);

impl PluginMetrics {
    /// The registry, which names a metric `dynamo_component_router_plugin_<name>` and adds the
    /// labels of `component` and `model`. The model keeps the classifiers of two models on one
    /// frontend apart.
    pub(crate) fn registry(
        &self,
        component: &impl MetricsHierarchy,
        model: &str,
    ) -> prometheus::Registry {
        let (registry, _) = self.0.get_or_init(|| {
            let parents = component.parent_hierarchies();
            // The runtime root, then the namespace.
            let namespace = parents.get(1).map(|namespace| namespace.basename());
            let labels = HashMap::from([
                (labels::NAMESPACE.to_owned(), namespace.unwrap_or_default()),
                (labels::COMPONENT.to_owned(), component.basename()),
                (labels::MODEL.to_owned(), model.to_owned()),
            ]);
            let prefix = format!("{}_router_plugin", name_prefix::COMPONENT);
            let registry = prometheus::Registry::new_custom(Some(prefix), Some(labels))
                .expect("the prefix is not empty");
            let attached = component
                .get_metrics_registry()
                .add_prometheus_registry(registry.clone());
            (registry, attached)
        });
        registry.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::test_fixtures::FakeHierarchy;

    fn counter(registry: &prometheus::Registry) -> prometheus::IntCounterVec {
        let opts = prometheus::Opts::new("turns_total", "Turns");
        let turns = prometheus::IntCounterVec::new(opts, &["kind"]).unwrap();
        registry.register(Box::new(turns.clone())).unwrap();
        turns
    }

    #[test]
    fn a_plugins_metrics_are_served_per_model_until_its_router_is_dropped() {
        let component = FakeHierarchy::component("dynamo", "frontend", 0x42);
        let (first, second) = (PluginMetrics::default(), PluginMetrics::default());
        let turns = counter(&first.registry(&component, "model-a"));
        counter(&second.registry(&component, "model-b"))
            .with_label_values(&["warm"])
            .inc();
        turns.with_label_values(&["cold"]).inc_by(2);

        // The value of the series with these labels, if it is served.
        let served = |kind: &str, model: &str| {
            let text = component.registry.prometheus_expfmt_combined().unwrap();
            text.lines()
                .filter(|line| line.starts_with("dynamo_component_router_plugin_turns_total{"))
                .filter(|line| line.contains(r#"dynamo_namespace="dynamo""#))
                .filter(|line| line.contains(r#"dynamo_component="frontend""#))
                .filter(|line| line.contains(&format!("kind=\"{kind}\"")))
                .find(|line| line.contains(&format!("model=\"{model}\"")))
                .map(|line| line.rsplit(' ').next().unwrap().to_owned())
        };
        assert_eq!(served("cold", "model-a").as_deref(), Some("2"));
        assert_eq!(served("warm", "model-b").as_deref(), Some("1"));
        assert_eq!(served("warm", "model-a"), None);
        // Asking again returns the same registry, not a second one.
        assert_eq!(first.registry(&component, "model-a").gather().len(), 1);

        drop(first);
        assert_eq!(served("cold", "model-a"), None);
        assert_eq!(served("warm", "model-b").as_deref(), Some("1"));
    }
}
