/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package v1alpha1

import (
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// DynamoPoolRelaySpec configures Relay Pods for the DGD with the same name and namespace.
type DynamoPoolRelaySpec struct {
	// ClusterID is the Relay's logical cluster ID. Omitted, it is the operator's
	// multiCluster.clusterId, or else, with mcsImplementation mcs, the cluster's ID in
	// its ClusterSet from the About API's ClusterProperty cluster.clusterset.k8s.io.
	// Set it when the main container sets DYN_RELAY_ROUTING_POOL itself. A changed ID
	// restarts the Relay's Pods.
	// +optional
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=128
	// +kubebuilder:validation:Pattern=`^[^\p{Cc}\p{Z}/]([^\p{Cc}/]*[^\p{Cc}\p{Z}/])?$`
	ClusterID string `json:"clusterId,omitempty"`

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

	// GlobalDiscovery connects the pool, as `<cluster ID>/<namespace>/<name>`, to the
	// operator's Global Discovery Service and its Global Routers, so that the routers send
	// it requests. Unset, the operator sets no registration env. Set, it reserves the env
	// names that the "Deploy the Pool Relay" guide lists; until the operator has a Global
	// Discovery URL, the Relay is left as it is and reported unready.
	// +optional
	GlobalDiscovery *DynamoPoolRelayGlobalDiscovery `json:"globalDiscovery,omitempty"`
}

// DynamoPoolRelayGlobalDiscovery connects the pool to Global Discovery. The Global
// Discovery Service's URL and the region are the operator's settings.
type DynamoPoolRelayGlobalDiscovery struct {
	// Frontends are the HTTP(S) URLs that Global Routers send the pool's
	// requests to. Only a Global Discovery Service that takes pools from
	// registrations, rather than from MCS, needs them.
	// +optional
	// +listType=set
	// +kubebuilder:validation:MaxItems=16
	// +kubebuilder:validation:items:MaxLength=512
	// +kubebuilder:validation:items:Pattern=`^https?://(([A-Za-z0-9]([-A-Za-z0-9]*[A-Za-z0-9])?[.])*([0-9]*[A-Za-z]([-A-Za-z0-9]*[A-Za-z0-9])?|[0-9]+-[-A-Za-z0-9]*[A-Za-z0-9])|((25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])[.]){3}(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])|\[[0-9A-Fa-f:.]+\])(:(6553[0-5]|655[0-2][0-9]|65[0-4][0-9]{2}|6[0-4][0-9]{3}|[1-5][0-9]{4}|[1-9][0-9]{0,3}))?([/?#][^\p{Cc}\p{Z},]*)?$`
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
	// Conditions includes Ready, whose reason is ListenerAvailable, DeploymentProgressing,
	// DGDNotFound, DGDTerminating, UnsupportedDiscovery, UnsupportedSourceScope, NoWorkers,
	// InvalidConfiguration, ClusterIDUnavailable, GlobalDiscoveryNotConfigured, ReconcileFailed,
	// or ResourceOwnershipConflict. With multi-cluster export configured, it also includes
	// Exported, whose reasons the "Deploy the Pool Relay" guide lists.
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
