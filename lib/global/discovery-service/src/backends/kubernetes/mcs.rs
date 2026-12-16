// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How MCS implementations name the EndpointSlices they import. Each slice is
//! read the way its labels call for: by the standard labels, or by Karmada's
//! names through the [`karmada`] adapter, the only production code that names
//! a product. The slices hold the endpoints, their readiness, the source
//! cluster, and optionally that cluster's region.

use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::core::{Expression, Selector};

/// Standard MCS: About API cluster ID of the cluster a slice came from.
pub const SOURCE_CLUSTER_LABEL: &str = "multicluster.kubernetes.io/source-cluster";

/// Standard MCS: name of the imported Service a slice belongs to.
pub const SERVICE_NAME_LABEL: &str = "multicluster.kubernetes.io/service-name";

/// Kubernetes well-known topology label: the region of the cluster a slice
/// came from. Optional. A standard MCS controller that knows the exporting
/// cluster's region sets it on the slices it imports, as
/// `deploy/global-discovery-mcs` does. Not every implementation sets it.
pub const REGION_LABEL: &str = "topology.kubernetes.io/region";

/// Kubernetes: name of the Service a slice belongs to.
pub const KUBERNETES_SERVICE_NAME_LABEL: &str = "kubernetes.io/service-name";

/// Kubernetes: the controller that manages a slice.
pub const MANAGED_BY_LABEL: &str = "endpointslice.kubernetes.io/managed-by";

/// The manager of the slices that Kubernetes makes for a Service's pods.
const ENDPOINTSLICE_CONTROLLER: &str = "endpointslice-controller.k8s.io";

/// The managers of the slices that Kubernetes' own controllers make for
/// local Services: from their pods, and mirrored from their Endpoints.
const KUBERNETES_SLICE_MANAGERS: [&str; 2] = [
    ENDPOINTSLICE_CONTROLLER,
    "endpointslicemirroring-controller.k8s.io",
];

/// Label selector for the slices that MCS may have imported: every one that
/// Kubernetes' own controllers do not manage. No one selector matches both
/// naming schemes, so [`Import::from_slice`] filters the rest.
pub fn imported_selector() -> Selector {
    Expression::NotIn(
        MANAGED_BY_LABEL.to_owned(),
        KUBERNETES_SLICE_MANAGERS.map(str::to_owned).into(),
    )
    .into()
}

/// Label selector for the slices that Kubernetes makes for the pods of
/// `service` in this cluster, which [`imported_selector`] leaves out. Slices
/// mirrored from hand-made Endpoints are left out: they can list any address.
pub fn local_selector(service: &str) -> Selector {
    Selector::from_iter([
        Expression::Equal(KUBERNETES_SERVICE_NAME_LABEL.to_owned(), service.to_owned()),
        Expression::Equal(
            MANAGED_BY_LABEL.to_owned(),
            ENDPOINTSLICE_CONTROLLER.to_owned(),
        ),
    ])
}

/// The longest Service name that every MCS implementation can import. Some
/// import a Service as `derived-<name>`, which must fit a 63-character label
/// value.
pub const MAX_SERVICE_NAME: usize = 55;

/// The Service an imported slice belongs to, and the cluster it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import<'a> {
    /// The Service's name as exported.
    pub service: &'a str,
    /// `None` when the slice does not say.
    pub cluster: Option<&'a str>,
}

impl<'a> Import<'a> {
    /// From the standard labels when the slice has a source-cluster label,
    /// else through the [`karmada`] adapter. A slice with only the standard
    /// service-name label names no cluster, so the directory that wants its
    /// Service logs it rather than drop it unseen. `None` for other slices.
    pub fn from_slice(slice: &'a EndpointSlice) -> Option<Self> {
        let labels = slice.metadata.labels.as_ref()?;
        let Some(cluster) = labels.get(SOURCE_CLUSTER_LABEL) else {
            return karmada::import(slice, labels).or_else(|| {
                Some(Self {
                    service: labels.get(SERVICE_NAME_LABEL)?,
                    cluster: None,
                })
            });
        };
        Some(Self {
            service: labels.get(SERVICE_NAME_LABEL)?,
            cluster: Some(cluster.as_str()).filter(|cluster| !cluster.is_empty()),
        })
    }
}

/// The imported slices that name no cluster, each logged once, as a slice
/// created again under a new name is. Such a slice is skipped, so its pool or
/// router replica is not listed.
#[derive(Debug, Default)]
pub struct ClusterlessImports(Mutex<HashSet<String>>);

impl ClusterlessImports {
    /// Logs a slice of a Service the directory wants, but from an unknown
    /// cluster, unless that slice was logged before. True when it logged.
    pub fn warn_once(&self, slice: &EndpointSlice, service: &str) -> bool {
        let namespace = slice.metadata.namespace.as_deref().unwrap_or_default();
        let name = slice.metadata.name.as_deref().unwrap_or_default();
        let first = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(format!("{namespace}/{name}"));
        if !first {
            return false;
        }
        tracing::warn!(
            slice = name,
            namespace,
            service,
            "skipping an imported EndpointSlice that does not say which cluster it came from: it \
             has no non-empty multicluster.kubernetes.io/source-cluster label, and its name does \
             not name a cluster the way its MCS implementation names imports"
        );
        true
    }
}

/// The region of the cluster the slice came from: its [`REGION_LABEL`], read
/// the same way for every implementation. `None` without the label, or with
/// an empty one.
pub fn source_region(slice: &EndpointSlice) -> Option<&str> {
    slice
        .metadata
        .labels
        .as_ref()?
        .get(REGION_LABEL)
        .map(String::as_str)
        .filter(|region| !region.is_empty())
}

/// Karmada names the imported Service `derived-<service>` and each slice
/// `imported-<source cluster>-<source slice>`, and sets no MCS labels. Only
/// [`Import::from_slice`] calls this adapter, so removing it changes no other
/// production code.
pub mod karmada {
    use std::collections::BTreeMap;

    use k8s_openapi::api::discovery::v1::EndpointSlice;

    use super::{Import, KUBERNETES_SERVICE_NAME_LABEL, MANAGED_BY_LABEL, MAX_SERVICE_NAME};

    /// The `endpointslice.kubernetes.io/managed-by` value on the slices that
    /// Karmada imports.
    pub const SLICE_MANAGER: &str = "endpointslice-controller.karmada.io";

    /// Imported slices belong to a Service named `derived-<service>`, through
    /// the usual `kubernetes.io/service-name` label.
    pub const DERIVED_PREFIX: &str = "derived-";

    /// Each imported slice is named `imported-<cluster>-<source slice>`.
    pub const IMPORTED_PREFIX: &str = "imported-";

    // `derived-<service>` is a Service name and a label value.
    const _: () = assert!(DERIVED_PREFIX.len() + MAX_SERVICE_NAME <= 63);

    /// A slice that Karmada manages, of a `derived-` Service.
    pub(super) fn import<'a>(
        slice: &'a EndpointSlice,
        labels: &'a BTreeMap<String, String>,
    ) -> Option<Import<'a>> {
        if labels.get(MANAGED_BY_LABEL).map(String::as_str) != Some(SLICE_MANAGER) {
            return None;
        }
        let service = labels
            .get(KUBERNETES_SERVICE_NAME_LABEL)?
            .strip_prefix(DERIVED_PREFIX)?;
        Some(Import {
            service,
            cluster: source_cluster(slice, service),
        })
    }

    /// The member's name in Karmada, from the slice name, where the source
    /// slice's name starts with `<service>-`. That name is the same on the
    /// control plane and in members, unlike the `work.karmada.io/namespace`
    /// annotation, which names the member it was propagated to.
    fn source_cluster<'a>(slice: &'a EndpointSlice, service: &str) -> Option<&'a str> {
        let rest = slice
            .metadata
            .name
            .as_deref()?
            .strip_prefix(IMPORTED_PREFIX)?;
        // The last `-<service>-` ends the cluster name.
        rest.rmatch_indices(service)
            .find_map(|(start, _)| {
                let cluster = rest[..start].strip_suffix('-')?;
                rest[start + service.len()..]
                    .starts_with('-')
                    .then_some(cluster)
            })
            .filter(|cluster| !cluster.is_empty())
    }
}

/// The directories' test slices, named the way each scheme imports a
/// Service, so a change to a scheme's names changes the tests here only.
#[cfg(test)]
pub(super) mod testing {
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

    use super::karmada::{DERIVED_PREFIX, IMPORTED_PREFIX, SLICE_MANAGER};
    use super::{
        KUBERNETES_SERVICE_NAME_LABEL, MANAGED_BY_LABEL, SERVICE_NAME_LABEL, SOURCE_CLUSTER_LABEL,
    };

    #[derive(Clone, Copy)]
    pub(crate) enum Scheme {
        Standard,
        Karmada,
    }

    /// The name, namespace `dynamo` and labels of a slice of `service`, from
    /// `cluster`, whose source slice is `<service>-<suffix>`.
    pub(crate) fn imported(
        scheme: Scheme,
        cluster: &str,
        service: &str,
        suffix: &str,
    ) -> ObjectMeta {
        let (name, labels) = match scheme {
            Scheme::Standard => (
                format!("{service}-{suffix}"),
                [
                    (SOURCE_CLUSTER_LABEL, cluster.to_owned()),
                    (SERVICE_NAME_LABEL, service.to_owned()),
                ],
            ),
            Scheme::Karmada => (
                format!("{IMPORTED_PREFIX}{cluster}-{service}-{suffix}"),
                [
                    (MANAGED_BY_LABEL, SLICE_MANAGER.to_owned()),
                    (
                        KUBERNETES_SERVICE_NAME_LABEL,
                        format!("{DERIVED_PREFIX}{service}"),
                    ),
                ],
            ),
        };
        ObjectMeta {
            name: Some(name),
            namespace: Some("dynamo".to_owned()),
            labels: Some(
                labels
                    .into_iter()
                    .map(|(key, value)| (key.to_owned(), value))
                    .collect(),
            ),
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;
    use kube::core::SelectorExt;

    use super::karmada::{DERIVED_PREFIX, SLICE_MANAGER};
    use super::*;

    fn slice(name: &str, labels: &[(&str, &str)]) -> EndpointSlice {
        EndpointSlice {
            address_type: "IPv4".to_owned(),
            endpoints: Vec::new(),
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                labels: Some(
                    labels
                        .iter()
                        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                        .collect::<BTreeMap<_, _>>(),
                ),
                ..Default::default()
            },
            ports: None,
        }
    }

    fn karmada_slice(name: &str, service: &str) -> EndpointSlice {
        slice(
            name,
            &[
                (MANAGED_BY_LABEL, SLICE_MANAGER),
                (
                    KUBERNETES_SERVICE_NAME_LABEL,
                    &format!("{DERIVED_PREFIX}{service}"),
                ),
            ],
        )
    }

    fn import<'a>(service: &'a str, cluster: Option<&'a str>) -> Option<Import<'a>> {
        Some(Import { service, cluster })
    }

    // Karmada's names as Karmada v1.19 created them in a two-cluster test.
    #[test]
    fn each_slice_is_read_the_way_its_labels_call_for() {
        let standard = slice(
            "pool-relay-x7k2p",
            &[
                (SOURCE_CLUSTER_LABEL, "west"),
                (SERVICE_NAME_LABEL, "pool-relay"),
            ],
        );
        assert_eq!(
            Import::from_slice(&standard),
            import("pool-relay", Some("west"))
        );
        let karmada = karmada_slice(
            "imported-aws-west-relay-mocker-west-1-28g2h",
            "relay-mocker-west-1",
        );
        assert_eq!(
            Import::from_slice(&karmada),
            import("relay-mocker-west-1", Some("aws-west"))
        );
        // Karmada's names from another controller are not an import, and
        // neither is a slice without labels.
        let mut other = karmada.clone();
        other.metadata.labels.as_mut().unwrap().insert(
            MANAGED_BY_LABEL.to_owned(),
            "endpointslice-controller.example.com".to_owned(),
        );
        assert_eq!(Import::from_slice(&other), None);
        let mut unlabelled = standard.clone();
        unlabelled.metadata.labels = None;
        assert_eq!(Import::from_slice(&unlabelled), None);
    }

    #[test]
    fn a_slice_with_both_shapes_is_read_by_its_standard_labels() {
        let both = |cluster: &str| {
            let mut slice = karmada_slice("imported-east-svc-x1y2z", "svc");
            let labels = slice.metadata.labels.as_mut().unwrap();
            labels.insert(SOURCE_CLUSTER_LABEL.to_owned(), cluster.to_owned());
            labels.insert(SERVICE_NAME_LABEL.to_owned(), "other".to_owned());
            slice
        };
        assert_eq!(
            Import::from_slice(&both("west")),
            import("other", Some("west"))
        );
        // An empty source-cluster label names no cluster.
        assert_eq!(Import::from_slice(&both("")), import("other", None));
    }

    #[test]
    fn a_slice_with_only_the_service_name_label_names_no_cluster() {
        // It is still an import of the Service, so the directory that wants
        // the Service warns that it skips the slice.
        let slice = slice("pool-relay-x7k2p", &[(SERVICE_NAME_LABEL, "pool-relay")]);
        assert_eq!(Import::from_slice(&slice), import("pool-relay", None));
        // Karmada's names still come first.
        let mut karmada = karmada_slice("imported-west-svc-x1y2z", "svc");
        karmada
            .metadata
            .labels
            .as_mut()
            .unwrap()
            .insert(SERVICE_NAME_LABEL.to_owned(), "other".to_owned());
        assert_eq!(Import::from_slice(&karmada), import("svc", Some("west")));
    }

    #[test]
    fn each_slice_that_names_no_cluster_is_logged_once() {
        let clusterless = ClusterlessImports::default();
        let mut slice = slice("pool-relay-x7k2p", &[(SERVICE_NAME_LABEL, "pool-relay")]);
        let mut logged = Vec::new();
        for (namespace, name) in [
            ("dynamo", "x7k2p"),
            ("dynamo", "x7k2p"),
            ("dynamo", "a8b9c"),
            ("other", "x7k2p"),
        ] {
            slice.metadata.namespace = Some(namespace.to_owned());
            slice.metadata.name = Some(format!("pool-relay-{name}"));
            logged.push(clusterless.warn_once(&slice, "pool-relay"));
        }
        assert_eq!(logged, [true, false, true, true]);
    }

    #[test]
    fn the_selector_leaves_out_only_the_slices_of_kubernetes_own_controllers() {
        let managed_by =
            |manager: &str| BTreeMap::from([(MANAGED_BY_LABEL.to_owned(), manager.to_owned())]);
        let selector = imported_selector();
        for manager in [
            "endpointslice-controller.k8s.io",
            "endpointslicemirroring-controller.k8s.io",
        ] {
            assert!(!selector.matches(&managed_by(manager)), "{manager}");
        }
        assert!(selector.matches(&managed_by(SLICE_MANAGER)));
        assert!(selector.matches(&BTreeMap::new()));
    }

    #[test]
    fn the_local_selector_takes_only_the_services_own_slices() {
        let labels = |service: &str, manager: &str| {
            BTreeMap::from([
                (KUBERNETES_SERVICE_NAME_LABEL.to_owned(), service.to_owned()),
                (MANAGED_BY_LABEL.to_owned(), manager.to_owned()),
            ])
        };
        let selector = local_selector("global-router");
        assert!(selector.matches(&labels("global-router", ENDPOINTSLICE_CONTROLLER)));
        assert!(!selector.matches(&labels("echo", ENDPOINTSLICE_CONTROLLER)));
        // Nor do slices mirrored from Endpoints, or imports, however they name
        // the Service.
        let mirrored = "endpointslicemirroring-controller.k8s.io";
        assert!(!selector.matches(&labels("global-router", mirrored)));
        assert!(!selector.matches(&labels("global-router", SLICE_MANAGER)));
        assert!(!selector.matches(&labels("derived-global-router", SLICE_MANAGER)));
    }

    #[test]
    fn a_karmada_cluster_name_may_contain_the_service_name() {
        let slice = karmada_slice("imported-a-svc-b-svc-x1y2z", "svc");
        assert_eq!(Import::from_slice(&slice), import("svc", Some("a-svc-b")));
    }

    #[test]
    fn karmada_slices_with_unexpected_names_name_no_cluster() {
        let service = "relay-mocker-west-1";
        // Not imported by Karmada.
        let local = karmada_slice("relay-mocker-west-1-28g2h", service);
        assert_eq!(Import::from_slice(&local), import(service, None));
        // The source slice is not named after the Service.
        let misnamed = karmada_slice("imported-west-relay-mock-28g2h", service);
        assert_eq!(Import::from_slice(&misnamed), import(service, None));
        // No cluster before the service name.
        let empty = karmada_slice("imported--svc-x1y2z", "svc");
        assert_eq!(Import::from_slice(&empty), import("svc", None));
        // Not a derived Service.
        let plain = slice(
            "imported-west-svc-x1y2z",
            &[
                (MANAGED_BY_LABEL, SLICE_MANAGER),
                (KUBERNETES_SERVICE_NAME_LABEL, "svc"),
            ],
        );
        assert_eq!(Import::from_slice(&plain), None);
    }
}
