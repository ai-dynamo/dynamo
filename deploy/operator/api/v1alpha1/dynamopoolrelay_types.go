/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package v1alpha1

import (
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// The spec rule repeats the clusterId format because Kubernetes ratchets a field's
// own rules while its value is unchanged: only this rule stops a relay stored with
// an older clusterId from setting globalDiscovery.

// DynamoPoolRelaySpec configures Relay Pods for the DGD with the same name and namespace.
// +kubebuilder:validation:XValidation:rule=`!has(self.globalDiscovery) || self.clusterId.matches(r'^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$')`,message="clusterId must be a DNS-1123 subdomain when globalDiscovery is set",fieldPath=".clusterId"
type DynamoPoolRelaySpec struct {
	// ClusterID is the Relay's stable logical cluster ID across restarts. It is a
	// DNS-1123 subdomain, the format of a cluster's ID in its ClusterSet
	// (KEP-2149). With globalDiscovery, it names the pool.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=128
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$`
	ClusterID string `json:"clusterId"`

	// PodTemplate configures Relay Pods. Its main container needs an image with
	// dynamo.pool_relay and --sources-file support from the operator's revision. The
	// controller sets the main command, listener probes, source volume, service account,
	// and Relay env, with registration env only under globalDiscovery. The main container
	// cannot use envFrom or set those names; the "Deploy the Pool Relay" guide lists them.
	// +required
	PodTemplate *corev1.PodTemplateSpec `json:"podTemplate"`

	// Replicas sets the number of active Relay Pods. Each watches the DGD.
	// +optional
	// +kubebuilder:default=2
	// +kubebuilder:validation:Minimum=1
	Replicas *int32 `json:"replicas,omitempty"`

	// GlobalDiscovery connects the pool, as `<clusterId>/<namespace>/<name>`, to a
	// Global Discovery Service and its Global Routers, so that the routers send it
	// requests. Unset, the operator sets no registration env. Set, it reserves the env
	// names that the "Deploy the Pool Relay" guide lists.
	// +optional
	GlobalDiscovery *DynamoPoolRelayGlobalDiscovery `json:"globalDiscovery,omitempty"`

	// Export says how the pool's PoolRelay and frontend Services reach the other clusters
	// of the ClusterSet. ServiceExport exports each with a multicluster.x-k8s.io ServiceExport,
	// which the cluster's Multi-Cluster Services (MCS) implementation imports into the others.
	// None exports nothing and withdraws the exports that the relay controls. Unset, the pool
	// is exported only while the deprecated operator setting multiCluster.mcsImplementation is set.
	// +optional
	Export DynamoPoolRelayExport `json:"export,omitempty"`
}

// DynamoPoolRelayExport says how a pool is exported to the other clusters of its ClusterSet.
// +kubebuilder:validation:Enum=None;ServiceExport
type DynamoPoolRelayExport string

const (
	// DynamoPoolRelayExportNone exports nothing.
	DynamoPoolRelayExportNone DynamoPoolRelayExport = "None"
	// DynamoPoolRelayExportServiceExport exports the pool with multicluster.x-k8s.io ServiceExports.
	DynamoPoolRelayExportServiceExport DynamoPoolRelayExport = "ServiceExport"
)

// DynamoPoolRelayGlobalDiscovery says which Global Discovery Service the pool
// connects to, and where Global Routers send its requests.
// +kubebuilder:validation:XValidation:rule="!has(self.frontends) || self.frontends.all(f, isURL(f) && url(f).getScheme() in ['http', 'https'] && size(url(f).getHostname()) > 0)",message="each frontend must be an absolute HTTP(S) URL with a hostname",fieldPath=".frontends"
// +kubebuilder:validation:XValidation:rule="!has(self.frontends) || self.frontends.all(f, !f.contains(','))",message="frontends must not contain a comma, which separates them in the Relay's settings",fieldPath=".frontends"
// +kubebuilder:validation:XValidation:rule="!has(self.frontends) || self.frontends.all(f, !f.matches('^[A-Za-z][-+.A-Za-z0-9]*://[^/?#]*@'))",message="frontends must not contain user information, such as credentials",fieldPath=".frontends"
// +kubebuilder:validation:XValidation:rule="has(self.region) == has(self.frontends)",message="region and frontends must be set together"
type DynamoPoolRelayGlobalDiscovery struct {
	// URL is the root of the Global Discovery Service: an absolute HTTP(S) URL
	// with a host and no user information, such as credentials, made only of the
	// characters that RFC 3986 allows in a URL.
	// +required
	// +kubebuilder:validation:MaxLength=512
	// +kubebuilder:validation:Pattern=`^[-A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%]+$`
	// +kubebuilder:validation:XValidation:rule="isURL(self) && url(self).getScheme() in ['http', 'https'] && size(url(self).getHostname()) > 0",message="must be an absolute HTTP(S) URL with a hostname"
	// +kubebuilder:validation:XValidation:rule="!self.matches('^[A-Za-z][-+.A-Za-z0-9]*://[^/?#]*@')",message="must not contain user information, such as credentials"
	URL string `json:"url"`

	// Region is the region that the pool registers in, in the format of the
	// topology.kubernetes.io/region label value. Set it together with frontends. Only
	// a Global Discovery Service run with --pool-discovery registrations reads it; one
	// that finds pools through MCS places each pool by its cluster instead (see that
	// service's --cluster-region).
	// +optional
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=63
	// +kubebuilder:validation:Pattern=`^[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?$`
	Region string `json:"region,omitempty"`

	// Frontends are the HTTP(S) URLs that Global Routers send the pool's requests
	// to, each absolute, with a host and no user information, made only of the
	// characters that RFC 3986 allows in a URL, and with no comma. Set them
	// together with region; like it, only a Global Discovery Service run with
	// --pool-discovery registrations reads them.
	// +optional
	// +listType=set
	// +kubebuilder:validation:MinItems=1
	// +kubebuilder:validation:MaxItems=16
	// +kubebuilder:validation:items:MaxLength=512
	// +kubebuilder:validation:items:Pattern=`^[-A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%]+$`
	Frontends []string `json:"frontends,omitempty"`
}

// DynamoPoolRelayStatus reports listener availability. It does not report KV or model readiness.
type DynamoPoolRelayStatus struct {
	// ObservedGeneration is the Relay resource generation last reconciled by the operator.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`
	// Endpoint is the cluster-local `<dgd>-pool-relay.<namespace>.svc:5561` address.
	// It is empty after withdrawal or a failed reconciliation.
	// +optional
	Endpoint string `json:"endpoint,omitempty"`
	// AvailableReplicas is the number of Relay Pods the Deployment reports available.
	// +optional
	AvailableReplicas int32 `json:"availableReplicas,omitempty"`
	// Conditions includes Ready for listener availability, not model or KV readiness, with reason ListenerAvailable,
	// DeploymentProgressing, DGDNotFound, DGDTerminating, UnsupportedDiscovery, UnsupportedSourceScope, NoWorkers,
	// InvalidConfiguration, ReconcileFailed, or ResourceOwnershipConflict. While the pool is to be exported, Exported is
	// True with reason Exported, or False with reason Withdrawn, ServiceNotOwned, InvalidServiceName, ServiceNameTooLong,
	// NoFrontend, ClusterIDMismatch, ServiceExportUnavailable, or ExportFailed; otherwise it is removed once the operator has withdrawn the exports.
	// +optional
	// +listType=map
	// +listMapKey=type
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// DynamoPoolRelay deploys active-active Relay Pods for one DGD.
// The resource name matches its DGD; the Service name adds the -pool-relay suffix.
// The DGD needs Kubernetes pod-mode discovery and at least one worker component.
// Worker and frontend components cannot use globalDynamoNamespace. The DGD name
// must produce a DNS-1035 Service name, so it starts with a lowercase letter,
// uses only lowercase letters, digits, and hyphens, and is at most 52 characters.
// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:scope=Namespaced,shortName=dprelay
// +kubebuilder:printcolumn:name="Ready",type=string,JSONPath=`.status.conditions[?(@.type=="Ready")].status`
// +kubebuilder:printcolumn:name="Endpoint",type=string,JSONPath=`.status.endpoint`
type DynamoPoolRelay struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`
	// +required
	Spec DynamoPoolRelaySpec `json:"spec"`
	// +optional
	Status DynamoPoolRelayStatus `json:"status,omitempty"`
}

// DynamoPoolRelayList contains DynamoPoolRelay resources.
// +kubebuilder:object:root=true
type DynamoPoolRelayList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []DynamoPoolRelay `json:"items"`
}
