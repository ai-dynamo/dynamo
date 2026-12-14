// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How each MCS implementation names imported EndpointSlices. Only the
//! slices are read: they hold the endpoints, their readiness, the source
//! cluster, and optionally that cluster's region.

use k8s_openapi::api::discovery::v1::EndpointSlice;

/// How the MCS implementation names imported EndpointSlices. Not
/// `non_exhaustive`: the MCS backend handles every variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McsImplementation {
    /// The `multicluster.kubernetes.io` labels (Submariner, Cilium, GKE).
    Standard,
    /// Karmada's own names: a `derived-<service>` Service, and slices named
    /// `imported-<source cluster>-<source slice>`.
    Karmada,
}

/// Standard MCS: About API cluster ID of the cluster a slice came from.
pub const SOURCE_CLUSTER_LABEL: &str = "multicluster.kubernetes.io/source-cluster";

/// Standard MCS: name of the imported Service a slice belongs to.
pub const SERVICE_NAME_LABEL: &str = "multicluster.kubernetes.io/service-name";

/// Kubernetes well-known topology label: the region of the cluster a slice
/// came from. Optional. A standard MCS controller that knows the exporting
/// cluster's region sets it on the slices it imports, as
/// `deploy/global-discovery-mcs` does. Karmada does not set it.
pub const REGION_LABEL: &str = "topology.kubernetes.io/region";

/// Kubernetes: name of the Service a slice belongs to.
pub const KUBERNETES_SERVICE_NAME_LABEL: &str = "kubernetes.io/service-name";

/// Kubernetes: the controller that manages a slice.
pub const MANAGED_BY_LABEL: &str = "endpointslice.kubernetes.io/managed-by";

/// Karmada: imported slices belong to a Service named `derived-<service>`,
/// through the usual `kubernetes.io/service-name` label.
pub const KARMADA_DERIVED_PREFIX: &str = "derived-";

/// Karmada names each imported slice `imported-<cluster>-<source slice>`.
pub const KARMADA_IMPORTED_PREFIX: &str = "imported-";

/// Karmada's `endpointslice.kubernetes.io/managed-by` value on the slices it
/// collects.
pub const KARMADA_SLICE_MANAGER: &str = "endpointslice-controller.karmada.io";

/// Label selector for every imported slice. Narrowed further by name, since
/// not every implementation copies `exportedLabels`.
pub fn imported_selector(mcs: McsImplementation) -> String {
    match mcs {
        McsImplementation::Standard => SOURCE_CLUSTER_LABEL.to_owned(),
        McsImplementation::Karmada => format!("{MANAGED_BY_LABEL}={KARMADA_SLICE_MANAGER}"),
    }
}

/// Label selector for one imported Service's slices.
pub fn service_selector(mcs: McsImplementation, service: &str) -> String {
    match mcs {
        McsImplementation::Standard => format!("{SERVICE_NAME_LABEL}={service}"),
        McsImplementation::Karmada => {
            format!("{KUBERNETES_SERVICE_NAME_LABEL}={KARMADA_DERIVED_PREFIX}{service}")
        }
    }
}

/// The imported Service's name as exported, without Karmada's prefix.
pub fn service_name(mcs: McsImplementation, slice: &EndpointSlice) -> Option<&str> {
    let labels = slice.metadata.labels.as_ref()?;
    match mcs {
        McsImplementation::Standard => labels.get(SERVICE_NAME_LABEL).map(String::as_str),
        McsImplementation::Karmada => labels
            .get(KUBERNETES_SERVICE_NAME_LABEL)?
            .strip_prefix(KARMADA_DERIVED_PREFIX),
    }
}

/// The longest a Service name, or a label value, may be.
const MAX_NAME_LENGTH: usize = 63;

/// The longest Service name Karmada can import. Karmada names the imported
/// Service `derived-<service>`, and puts that name in each imported slice's
/// `kubernetes.io/service-name` label, so a longer name gets neither.
pub const KARMADA_MAX_SERVICE_NAME: usize = MAX_NAME_LENGTH - KARMADA_DERIVED_PREFIX.len();

impl McsImplementation {
    /// Whether this implementation can import a Service of this name: with
    /// Karmada, one of at most [`KARMADA_MAX_SERVICE_NAME`] characters. A
    /// directory lists nothing for a Service it cannot import.
    pub fn can_import(self, service: &str) -> bool {
        match self {
            Self::Standard => true,
            Self::Karmada => service.len() <= KARMADA_MAX_SERVICE_NAME,
        }
    }
}

/// Logs a slice of a Service the directory wants, but from an unknown
/// cluster. Such a slice is skipped, so its pool or router replica is not
/// listed.
pub fn warn_unknown_cluster(slice: &EndpointSlice, service: &str) {
    tracing::warn!(
        slice = slice.metadata.name.as_deref().unwrap_or_default(),
        service,
        "skipping an imported EndpointSlice that does not say which cluster it came from; with Karmada, its name must be imported-<cluster>-<service>-<suffix>"
    );
}

/// The cluster the slice came from. With Karmada this is the Karmada member
/// name, which must equal the About API cluster ID.
///
/// Karmada has no source-cluster label, so the cluster comes from the slice
/// name: `imported-<cluster>-<source slice>`, where the source slice name
/// starts with `<service>-`. The name is the same on the Karmada control
/// plane and in member clusters. The `work.karmada.io/namespace` annotation
/// is not used: it names the source cluster (`karmada-es-<cluster>`) only on
/// the control plane, and the destination cluster on copies that Karmada
/// propagates into members.
pub fn source_cluster(mcs: McsImplementation, slice: &EndpointSlice) -> Option<&str> {
    match mcs {
        McsImplementation::Standard => slice
            .metadata
            .labels
            .as_ref()?
            .get(SOURCE_CLUSTER_LABEL)
            .map(String::as_str),
        McsImplementation::Karmada => {
            let service = service_name(mcs, slice)?;
            let rest = slice
                .metadata
                .name
                .as_deref()?
                .strip_prefix(KARMADA_IMPORTED_PREFIX)?;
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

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
                (MANAGED_BY_LABEL, KARMADA_SLICE_MANAGER),
                (
                    KUBERNETES_SERVICE_NAME_LABEL,
                    &format!("{KARMADA_DERIVED_PREFIX}{service}"),
                ),
            ],
        )
    }

    #[test]
    fn selectors() {
        assert_eq!(
            imported_selector(McsImplementation::Standard),
            "multicluster.kubernetes.io/source-cluster"
        );
        assert_eq!(
            imported_selector(McsImplementation::Karmada),
            "endpointslice.kubernetes.io/managed-by=endpointslice-controller.karmada.io"
        );
        assert_eq!(
            service_selector(McsImplementation::Standard, "pool-relay"),
            "multicluster.kubernetes.io/service-name=pool-relay"
        );
        assert_eq!(
            service_selector(McsImplementation::Karmada, "pool-relay"),
            "kubernetes.io/service-name=derived-pool-relay"
        );
    }

    #[test]
    fn standard_reads_labels() {
        let slice = slice(
            "pool-relay-x7k2p",
            &[
                (SOURCE_CLUSTER_LABEL, "west"),
                (SERVICE_NAME_LABEL, "pool-relay"),
            ],
        );
        assert_eq!(
            service_name(McsImplementation::Standard, &slice),
            Some("pool-relay")
        );
        assert_eq!(
            source_cluster(McsImplementation::Standard, &slice),
            Some("west")
        );
    }

    // Names as Karmada v1.19 created them in a two-cluster test.
    #[test]
    fn karmada_reads_service_and_cluster() {
        let slice = karmada_slice(
            "imported-aws-west-relay-mocker-west-1-28g2h",
            "relay-mocker-west-1",
        );
        assert_eq!(
            service_name(McsImplementation::Karmada, &slice),
            Some("relay-mocker-west-1")
        );
        assert_eq!(
            source_cluster(McsImplementation::Karmada, &slice),
            Some("aws-west")
        );
    }

    #[test]
    fn karmada_cluster_name_may_contain_the_service_name() {
        let slice = karmada_slice("imported-a-svc-b-svc-x1y2z", "svc");
        assert_eq!(
            source_cluster(McsImplementation::Karmada, &slice),
            Some("a-svc-b")
        );
    }

    #[test]
    fn karmada_rejects_unexpected_names() {
        // Not imported by Karmada.
        let local = karmada_slice("relay-mocker-west-1-28g2h", "relay-mocker-west-1");
        assert_eq!(source_cluster(McsImplementation::Karmada, &local), None);
        // The source slice is not named after the Service.
        let misnamed = karmada_slice("imported-west-relay-mock-28g2h", "relay-mocker-west-1");
        assert_eq!(source_cluster(McsImplementation::Karmada, &misnamed), None);
        // No cluster before the service name.
        let empty = karmada_slice("imported--svc-x1y2z", "svc");
        assert_eq!(source_cluster(McsImplementation::Karmada, &empty), None);
        // Not a derived Service.
        let plain = slice(
            "imported-west-svc-x1y2z",
            &[(KUBERNETES_SERVICE_NAME_LABEL, "svc")],
        );
        assert_eq!(service_name(McsImplementation::Karmada, &plain), None);
    }

    #[test]
    fn karmada_imports_names_of_up_to_55_characters() {
        assert_eq!(KARMADA_MAX_SERVICE_NAME, 55);
        assert!(McsImplementation::Karmada.can_import(&"a".repeat(55)));
        assert!(!McsImplementation::Karmada.can_import(&"a".repeat(56)));
        assert!(McsImplementation::Standard.can_import(&"a".repeat(56)));
    }
}
