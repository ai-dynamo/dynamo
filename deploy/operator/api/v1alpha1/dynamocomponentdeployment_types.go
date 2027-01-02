/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 Atalaya Tech. Inc
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * Modifications Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES
 */

package v1alpha1

import (
	"fmt"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apixv1alpha1 "sigs.k8s.io/gateway-api-inference-extension/apix/config/v1alpha1"
)

const (
	DynamoGraphDeploymentConditionTypeAvailable            = "Available"
	DynamoGraphDeploymentConditionTypeDynamoComponentReady = "DynamoComponentReady"
)

// EDIT THIS FILE!  THIS IS SCAFFOLDING FOR YOU TO OWN!
// NOTE: json tags are required.  Any new fields you add must have json tags for the fields to be serialized.

// DynamoComponentDeploymentSpec defines the desired state of DynamoComponentDeployment
// +kubebuilder:validation:XValidation:rule="!(has(self.componentType) && self.componentType == 'lpx')",message="standalone LPX DynamoComponentDeployments are not supported; use DynamoGraphDeployment"
// +kubebuilder:validation:XValidation:rule="!has(oldSelf.minAvailable) || (has(self.minAvailable) && self.minAvailable == oldSelf.minAvailable)",message="minAvailable is immutable after creation"
type DynamoComponentDeploymentSpec struct {
	// BackendFramework specifies the backend framework (e.g., "sglang", "vllm", "trtllm")
	// +kubebuilder:validation:Enum=sglang;vllm;trtllm
	// +optional
	BackendFramework string `json:"backendFramework,omitempty"`

	// Env supplies general environment defaults, distinct from component Envs
	// and extraPodSpec.mainContainer.env. It maps directly to v1beta1 spec.env.
	// Container-specific definitions take precedence. Semantic ordering is
	// selected by the immutable operator origin; older origins retain legacy
	// composition. No default is applied.
	// For origins >= 1.8.0, admission requires unique names within this list,
	// even when the list is unchanged on update. Component overrides remain allowed.
	// +optional
	Env []corev1.EnvVar `json:"env,omitempty"`

	// DynamoComponentDeploymentSharedSpec embeds common deployment and runtime
	// settings that apply to the component (resources, scaling, ingress, etc.).
	DynamoComponentDeploymentSharedSpec `json:",inline"`
}

// +kubebuilder:validation:XValidation:rule="!has(self.minAvailable) || (!has(self.replicas) && has(self.componentType) && self.componentType == 'lpx') || (has(self.replicas) && self.replicas == 0) || self.minAvailable <= (has(self.replicas) ? self.replicas : 1)",message="minAvailable must be less than or equal to replicas unless replicas is 0"
// +kubebuilder:validation:XValidation:rule="!has(oldSelf.componentType) || (has(self.componentType) && self.componentType == oldSelf.componentType)",message="componentType is immutable after it is set"
// +kubebuilder:validation:XValidation:rule="!has(self.lpx) || (has(self.componentType) && self.componentType == 'lpx')",message="lpx may only be set when componentType is lpx"
// +kubebuilder:validation:XValidation:rule="!(has(self.componentType) && self.componentType == 'lpx') || has(self.lpx)",message="lpx is required when componentType is lpx"
// +kubebuilder:validation:XValidation:rule="!(has(self.componentType) && self.componentType == 'lpx' && has(self.replicas) && self.replicas < 1)",message="replicas must be positive when componentType is lpx"
// +kubebuilder:validation:XValidation:rule="!(has(self.componentType) && self.componentType == 'lpx' && has(self.scalingAdapter) && has(self.scalingAdapter.enabled) && self.scalingAdapter.enabled == true)",message="scalingAdapter is not supported when componentType is lpx"
type DynamoComponentDeploymentSharedSpec struct {
	// INSERT ADDITIONAL SPEC FIELDS - desired state of cluster
	// Important: Run "make" to regenerate code after modifying this file

	// ProviderOverride configures the primary Grove unit representing this DGD
	// component. With apiVersion `grove.io/v1alpha1`, target is
	// `PodCliqueTemplateSpec` for a single-node component or
	// `PodCliqueScalingGroupConfig` for a PCSG-backed component; value may set
	// `topologyConstraint` and `rollingUpdate.maxUnavailable`. Standalone DCD
	// OpenAPI omits this field.
	// +optional
	ProviderOverride *ProviderOverride `json:"providerOverride,omitempty"`

	// Annotations to add to generated Kubernetes resources for this component
	// (such as Pod, Service, and Ingress when applicable).
	// +optional
	Annotations map[string]string `json:"annotations,omitempty"`
	// Labels to add to generated Kubernetes resources for this component.
	// +optional
	Labels map[string]string `json:"labels,omitempty"`

	// The name of the component
	// +optional
	ServiceName string `json:"serviceName,omitempty"`

	// ComponentType indicates the role of this component (for example, "main").
	//
	// The DGD-only "lpx" type is experimental, requires the operator's
	// lpx.enabled setting, and may change incompatibly.
	// +optional
	ComponentType string `json:"componentType,omitempty"`

	// Retune requests operator-owned trace storage and frontend admin wiring for
	// a Planner component. It is a native field with the same semantics as beta:
	// only componentType planner accepts it, and enabled Retune requires exactly
	// one frontend selected by type in the DGD and a traceStorage PVC reference.
	// Absent or disabled Retune does not change ordinary rendering or autoscaling.
	// +optional
	Retune *v1beta1.RetuneSpec `json:"retune,omitempty"`

	// SubComponentType indicates the sub-role of this component (for example, "prefill").
	// +optional
	SubComponentType string `json:"subComponentType,omitempty"`

	// RuntimeVersionOverride declares the Dynamo runtime version in this component's
	// runtime image. Paths below are relative to the component spec.
	// Use extraPodSpec.initContainers[name=runtime].image when the Dynamo runtime sidecar
	// is present, otherwise extraPodSpec.mainContainer.image, or the main image in each
	// selected role PodTemplate. For frontend, worker, prefill, decode, planner, and epp components,
	// DGD admission requires it when any selected runtime image has no parseable semantic-version tag;
	// controller-generated DCDs may omit it. Untyped components and custom component types do not require it.
	// Set it also when the parsed tag is not the Dynamo runtime version. Use the canonical MAJOR.MINOR.PATCH value, for example "1.4.0".
	// It does not change the image. Setting or changing an override that resolves to version 1.5.0 or
	// later may trigger a rollout. Keep it consistent with every selected template's runtime version.
	// +kubebuilder:validation:Pattern=`^(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})$`
	// +optional
	RuntimeVersionOverride string `json:"runtimeVersionOverride,omitempty"`

	// DynamoNamespace is deprecated and will be removed in a future version.
	// The DGD Kubernetes namespace and DynamoGraphDeployment name are used to construct the Dynamo namespace for each component
	// +optional
	DynamoNamespace *string `json:"dynamoNamespace,omitempty"`

	// GlobalDynamoNamespace indicates that the Component will be placed in the global Dynamo namespace
	// +optional
	GlobalDynamoNamespace bool `json:"globalDynamoNamespace,omitempty"`

	// Resources requested and limits for this component, including CPU, memory,
	// GPUs/devices, and any runtime-specific resources.
	// +optional
	Resources *Resources `json:"resources,omitempty"`
	// Deprecated: This field is deprecated and ignored. Use DynamoGraphDeploymentScalingAdapter
	// with HPA, KEDA, or Planner for autoscaling instead. See docs/kubernetes/autoscaling.md
	// for migration guidance. This field will be removed in a future API version.
	// +optional
	Autoscaling *Autoscaling `json:"autoscaling,omitempty"`
	// Envs defines additional environment variables to inject into the component containers.
	// +optional
	Envs []corev1.EnvVar `json:"envs,omitempty"`
	// EnvFromSecret references a Secret whose key/value pairs will be exposed as
	// environment variables in the component containers.
	// +optional
	EnvFromSecret *string `json:"envFromSecret,omitempty"`
	// VolumeMounts references PVCs defined at the top level for volumes to be mounted by the component.
	// +optional
	VolumeMounts []VolumeMount `json:"volumeMounts,omitempty"`

	// Ingress config to expose the component outside the cluster (or through a service mesh).
	// +optional
	Ingress *IngressSpec `json:"ingress,omitempty"`

	// ModelRef references a model that this component serves
	// When specified, a headless service will be created for endpoint discovery
	// +optional
	ModelRef *ModelReference `json:"modelRef,omitempty"`

	// SharedMemory controls the tmpfs mounted at /dev/shm (enable/disable and size).
	// +optional
	SharedMemory *SharedMemorySpec `json:"sharedMemory,omitempty"`

	// +optional
	// ExtraPodMetadata adds labels/annotations to the created Pods.
	ExtraPodMetadata *ExtraPodMetadata `json:"extraPodMetadata,omitempty"`
	// +optional
	// ExtraPodSpec allows to override the main pod spec configuration.
	// It is a k8s standard PodSpec. It also contains a MainContainer (standard k8s Container) field
	// that allows overriding the main container configuration. New components must set
	// extraPodSpec and provide a non-empty mainContainer image. Existing components created
	// without extraPodSpec may remain unchanged.
	ExtraPodSpec *ExtraPodSpec `json:"extraPodSpec,omitempty"`

	// LivenessProbe to detect and restart unhealthy containers.
	// +optional
	LivenessProbe *corev1.Probe `json:"livenessProbe,omitempty"`
	// ReadinessProbe to signal when the container is ready to receive traffic.
	// +optional
	ReadinessProbe *corev1.Probe `json:"readinessProbe,omitempty"`
	// Replicas is the desired number of Pods for this component.
	// When scalingAdapter is enabled, this field is managed by the
	// DynamoGraphDeploymentScalingAdapter and should not be modified directly;
	// a DynamoGraphDeployment update that omits it keeps the current count.
	// +kubebuilder:validation:Minimum=0
	// +optional
	Replicas *int32 `json:"replicas,omitempty"`

	// MinAvailable maps to Grove PodClique minAvailable for single-node and
	// Grove PodCliqueScalingGroup minAvailable for multi-node components.
	// This field determines 1) the minimum number of replicas guaranteed to be
	// gang-scheduled, and 2) when violating minAvailable replicas triggers gang
	// termination.
	//
	// Deprecated: use providerOverride.value.spec.minAvailable for a standalone
	// Grove PodClique, or providerOverride.value.minAvailable for a scaling group.
	// The effective minimum is immutable after creation; moving the same value
	// to the new form is supported without changing the update strategy.
	// Grove uses RollingRecreate unless a strategy annotation explicitly overrides it.
	// New Grove deployments default the provider-native form to 1. Scale-to-zero
	// preserves the minimum until replicas becomes positive again.
	//
	// For non-Grove deployments, setting this field will result in a validation error.
	// +kubebuilder:validation:Minimum=1
	// +optional
	MinAvailable *int32 `json:"minAvailable,omitempty"`

	// Multinode configures worker, prefill, or decode components that span
	// multiple Pods.
	// +optional
	Multinode *MultinodeSpec `json:"multinode,omitempty"`
	// Roles expose the named Pod-producing parts inside a compound component.
	// When set for a multinode component, this list must contain exactly one
	// leader and one worker role. Admission defaults omitted replicas to 1 for
	// leader and multinode.nodeCount minus 1 for worker. Omitting the roles list
	// preserves the implicit multinode role layout.
	//
	// LPX components each require an agent role. A DGD may contain independent
	// LPX components, each serving through its own conductor role or agent
	// runtime init container, or a draft and target pair in which only the
	// target serves. Every LPX role requires its own podTemplate.
	// +optional
	// +kubebuilder:validation:MaxItems=2
	// +listType=map
	// +listMapKey=name
	Roles []ComponentRoleSpec `json:"roles,omitempty"`

	// ScalingAdapter configures whether this service uses the DynamoGraphDeploymentScalingAdapter.
	// When enabled, replicas are managed by the DGDSA and external autoscalers scale the service
	// via the Scale subresource; when disabled, replicas are set directly. Opt in with
	// `scalingAdapter: {enabled: true}` -- a bare `scalingAdapter: {}` is disabled because
	// `enabled` defaults to false.
	// +optional
	ScalingAdapter *ScalingAdapter `json:"scalingAdapter,omitempty"`

	// EPPConfig defines legacy Go-EPP configuration for Endpoint Picker Plugin components.
	// Only applicable when ComponentType is "epp".
	//
	// Deprecated: omit this field for the native Rust EPP. Presence of eppConfig
	// keeps the Go EPP Pod contract until migration clears it.
	// +optional
	EPPConfig *EPPConfig `json:"eppConfig,omitempty"`

	// FrontendSidecar configures an auto-generated frontend sidecar container.
	// When specified, the operator injects a fully configured frontend container
	// with all standard Dynamo environment variables, health probes, and ports.
	// This eliminates the need to manually specify these in extraPodSpec.containers. (GAIE)
	// +optional
	FrontendSidecar *FrontendSidecarSpec `json:"frontendSidecar,omitempty"`

	// LPX holds LPX integration configuration. Only meaningful when
	// ComponentType is "lpx".
	//
	// Experimental: requires the operator's lpx.enabled setting and may change incompatibly.
	// +optional
	LPX *v1beta1.LPXConfig `json:"lpx,omitempty"`

	// Checkpoint configures container checkpointing for this service.
	// When enabled, pods can be restored from a checkpoint files for faster cold start.
	// +optional
	Checkpoint *ServiceCheckpointConfig `json:"checkpoint,omitempty"`

	// TopologyConstraint for this service. packDomain is required.
	// When both this and spec.topologyConstraint.packDomain are set, packDomain
	// must be narrower than or equal to the spec-level packDomain.
	// +optional
	TopologyConstraint *TopologyConstraint `json:"topologyConstraint,omitempty"`

	// GPUMemoryService configures the GPU Memory Service (GMS) sidecar.
	// When enabled, a GMS sidecar is injected and GPU access is managed via DRA.
	// +optional
	GPUMemoryService *GPUMemoryServiceSpec `json:"gpuMemoryService,omitempty"`

	// Failover configures GMS (GPU Memory Service) failover for this service.
	// For intraPod mode: the main container is cloned into two engine containers (active + standby).
	// For interPod mode: the operator creates a dedicated GMS weight server pod and
	// multiple engine pods per rank that share GPUs via DRA resource claims.
	// +optional
	Failover *FailoverSpec `json:"failover,omitempty"`
}

type MultinodeSpec struct {
	// +kubebuilder:default=2
	// Indicates the number of nodes to deploy for multinode components.
	// Total number of GPUs is NumberOfNodes * GPU limit.
	// Must be greater than 1 and is immutable after creation.
	// +kubebuilder:validation:Minimum=2
	// +optional
	NodeCount int32 `json:"nodeCount"`
}

type IngressTLSSpec struct {
	// SecretName is the name of a Kubernetes Secret containing the TLS certificate and key.
	// +optional
	SecretName string `json:"secretName,omitempty"`
}

type IngressSpec struct {
	// Enabled exposes the component through an ingress or virtual service when true.
	// +optional
	Enabled bool `json:"enabled,omitempty"`
	// Host is the base host name to route external traffic to this component.
	// +optional
	Host string `json:"host,omitempty"`
	// UseVirtualService indicates whether to configure a service-mesh VirtualService instead of a standard Ingress.
	// +optional
	UseVirtualService bool `json:"useVirtualService,omitempty"`
	// VirtualServiceGateway optionally specifies the gateway name to attach the VirtualService to.
	// +optional
	VirtualServiceGateway *string `json:"virtualServiceGateway,omitempty"`
	// HostPrefix is an optional prefix added before the host.
	// +optional
	HostPrefix *string `json:"hostPrefix,omitempty"`
	// Annotations to set on the generated Ingress/VirtualService resources.
	// +optional
	Annotations map[string]string `json:"annotations,omitempty"`
	// Labels to set on the generated Ingress/VirtualService resources.
	// +optional
	Labels map[string]string `json:"labels,omitempty"`
	// TLS holds the TLS configuration used by the Ingress/VirtualService.
	// +optional
	TLS *IngressTLSSpec `json:"tls,omitempty"`
	// HostSuffix is an optional suffix appended after the host.
	// +optional
	HostSuffix *string `json:"hostSuffix,omitempty"`
	// IngressControllerClassName selects the ingress controller class (e.g., "nginx").
	// +optional
	IngressControllerClassName *string `json:"ingressControllerClassName,omitempty"`
}

func (i *IngressSpec) IsVirtualServiceEnabled() bool {
	if i == nil {
		return false
	}
	return i.Enabled && i.UseVirtualService && i.VirtualServiceGateway != nil
}

// DynamoComponentDeploymentStatus defines the observed state of DynamoComponentDeployment
type DynamoComponentDeploymentStatus struct {
	// INSERT ADDITIONAL STATUS FIELD - define observed state of cluster
	// Important: Run "make" to regenerate code after modifying this file

	// ObservedGeneration is the most recent generation observed by the controller.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// Conditions captures the latest observed state of the component (including
	// availability and readiness) using standard Kubernetes condition types.
	// +required
	Conditions []metav1.Condition `json:"conditions"`

	// PodSelector contains the labels that can be used to select Pods belonging to
	// this component deployment.
	// +optional
	PodSelector map[string]string `json:"podSelector,omitempty"`

	// Service contains replica status information for this service.
	// +optional
	Service *ServiceReplicaStatus `json:"service,omitempty"`
}

// +genclient
// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:deprecatedversion:warning="nvidia.com/v1alpha1 DynamoComponentDeployment is deprecated; use nvidia.com/v1beta1 DynamoComponentDeployment"
// +kubebuilder:printcolumn:name="DynamoComponent",type="string",JSONPath=".spec.dynamoComponent",description="Dynamo component"
// +kubebuilder:printcolumn:name="Available",type="string",JSONPath=".status.conditions[?(@.type=='Available')].status",description="Available"
// +kubebuilder:printcolumn:name="Backend",type="string",JSONPath=`.spec.backendFramework`,description="Backend framework (sglang, vllm, trtllm)"
// +kubebuilder:printcolumn:name="Age",type="date",JSONPath=".metadata.creationTimestamp"
// +kubebuilder:resource:shortName=dcd
// DynamoComponentDeployment is the Schema for the dynamocomponentdeployments API
type DynamoComponentDeployment struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// Spec defines the desired state for this Dynamo component deployment.
	// +optional
	Spec DynamoComponentDeploymentSpec `json:"spec,omitempty"`
	// Status reflects the current observed state of the component deployment.
	// +optional
	Status DynamoComponentDeploymentStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// DynamoComponentDeploymentList contains a list of DynamoComponentDeployment
type DynamoComponentDeploymentList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []DynamoComponentDeployment `json:"items"`
}

func (s *DynamoComponentDeployment) IsReady() (bool, string) {
	if s.Status.ObservedGeneration < s.Generation {
		return false, fmt.Sprintf("spec not yet processed: generation=%d, observedGeneration=%d", s.Generation, s.Status.ObservedGeneration)
	}
	return s.Status.IsReady()
}

// GetState returns "ready" or "not_ready" based on conditions
func (d *DynamoComponentDeployment) GetState() string {
	ready, _ := d.IsReady()
	if ready {
		return commonconsts.ResourceStateReady
	}
	return commonconsts.ResourceStateNotReady
}

func (s *DynamoComponentDeployment) GetServiceStatuses() map[string]ServiceReplicaStatus {
	if s.Status.Service == nil {
		return map[string]ServiceReplicaStatus{}
	}
	return map[string]ServiceReplicaStatus{s.Spec.ServiceName: *s.Status.Service}
}

func (s *DynamoComponentDeploymentStatus) IsReady() (bool, string) {
	for _, condition := range s.Conditions {
		if condition.Type == DynamoGraphDeploymentConditionTypeAvailable && condition.Status == metav1.ConditionTrue {
			return true, ""
		}
	}
	return false, "Component deployment not ready - Available condition not true"
}

func (s *DynamoComponentDeployment) GetSpec() any {
	return s.Spec
}

func (s *DynamoComponentDeployment) SetSpec(spec any) {
	s.Spec = spec.(DynamoComponentDeploymentSpec)
}

func (s *DynamoComponentDeployment) IsFrontendComponent() bool {
	return s.Spec.ComponentType == commonconsts.ComponentTypeFrontend
}

func (s *DynamoComponentDeployment) GetDynamoDeploymentConfig() []byte {
	for _, env := range s.Spec.Envs {
		if env.Name == commonconsts.DynamoDeploymentConfigEnvVar {
			return []byte(env.Value)
		}
	}
	return nil
}

func (s *DynamoComponentDeployment) SetDynamoDeploymentConfig(config []byte) {
	for i, env := range s.Spec.Envs {
		if env.Name == commonconsts.DynamoDeploymentConfigEnvVar {
			s.Spec.Envs[i].Value = string(config)
			return
		}
	}
	s.Spec.Envs = append(s.Spec.Envs, corev1.EnvVar{
		Name:  commonconsts.DynamoDeploymentConfigEnvVar,
		Value: string(config),
	})
}

func (s *DynamoComponentDeployment) IsMultinode() bool {
	return s.Spec.IsMultinode()
}

func (s *DynamoComponentDeployment) GetNumberOfNodes() int32 {
	return s.Spec.GetNumberOfNodes()
}

// IsLPX reports whether this shared spec uses the LPX integration.
func (s *DynamoComponentDeploymentSharedSpec) IsLPX() bool {
	return s.ComponentType == string(v1beta1.ComponentTypeLPX)
}

func (s *DynamoComponentDeploymentSharedSpec) IsMultinode() bool {
	return s.GetNumberOfNodes() > 1
}

func (s *DynamoComponentDeploymentSharedSpec) GetNumberOfNodes() int32 {
	if s.Multinode != nil {
		return s.Multinode.NodeCount
	}
	return 1
}

// IsInterPodGMSEnabled reports whether the inter-pod GMS layout is requested
// (dedicated GMS weight-server pod per rank + engine pods, sharing GPUs via
// DRA). This is a layout-only signal and does NOT imply failover is enabled;
// callers deciding whether to add shadow engine pods or apply failover-group
// cascade labels must additionally consult IsInterPodFailoverEnabled().
func (s *DynamoComponentDeploymentSharedSpec) IsInterPodGMSEnabled() bool {
	return s.GPUMemoryService != nil && s.GPUMemoryService.Enabled &&
		s.GPUMemoryService.Mode == GMSModeInterPod
}

// IsInterPodFailoverEnabled reports whether failover with hot-spare shadow
// engine pods is configured for the inter-pod GMS layout. When true, the
// service also implies IsInterPodGMSEnabled() (the layout invariant is
// enforced by admission). Use this to gate shadow-pod expansion and
// failover-cascade labels; use IsInterPodGMSEnabled() for layout-only
// decisions (weight-server PCLQ, DRA claims, Grove pathway gating, etc.).
func (s *DynamoComponentDeploymentSharedSpec) IsInterPodFailoverEnabled() bool {
	return s.Failover != nil && s.Failover.Enabled && s.Failover.Mode == GMSModeInterPod
}

// GetNumShadows returns the number of shadow engine replicas configured for
// inter-pod GMS failover. It returns 0 when inter-pod failover is disabled
// (including the standalone inter-pod GMS layout and intra-pod failover).
// Defaults to 1 if inter-pod failover is enabled but NumShadows is unset or <1.
//
// Callers that iterate "engine roles" must gate on IsInterPodFailoverEnabled()
// first — treating a 0 return as "just the primary" is a bug, because the
// primary is still modeled as a regular single-pod service in that case.
func (s *DynamoComponentDeploymentSharedSpec) GetNumShadows() int32 {
	if !s.IsInterPodFailoverEnabled() {
		return 0
	}
	if s.Failover.NumShadows < 1 {
		return 1
	}
	return s.Failover.NumShadows
}

// GetTotalEnginePods returns the total number of engine pods (primary +
// shadows) for the inter-pod GMS layout. Returns 1 for the standalone
// inter-pod layout (no failover) — a single engine pod paired with a
// dedicated weight-server pod — and N+1 when inter-pod failover is enabled.
// Returns 1 for non-inter-pod layouts as a sizing convenience.
//
// Callers that iterate "engine roles" must gate on IsInterPodGMSEnabled()
// first — the 1 return for non-inter-pod services is a convenience for sizing
// math, NOT a signal that there is a "primary role" to iterate over; the
// non-inter-pod path models the service as a single clique, not as primary +
// shadows.
func (s *DynamoComponentDeploymentSharedSpec) GetTotalEnginePods() int32 {
	return s.GetNumShadows() + 1
}

func (s *DynamoComponentDeployment) GetParentGraphDeploymentName() string {
	for _, ownerRef := range s.ObjectMeta.OwnerReferences {
		if ownerRef.Kind == "DynamoGraphDeployment" {
			return ownerRef.Name
		}
	}
	return ""
}

func (s *DynamoComponentDeployment) GetParentGraphDeploymentNamespace() string {
	return s.GetNamespace()
}

// GetDynamoNamespace returns the Dynamo namespace for this component.
func (s *DynamoComponentDeployment) GetDynamoNamespace() string {
	return ComputeDynamoNamespace(s.Spec.GlobalDynamoNamespace, s.GetNamespace(), s.GetParentGraphDeploymentName())
}

// ComputeDynamoNamespace uses the hub API's namespace computation so both API
// versions preserve the same runtime identity and Kubernetes label value.
func ComputeDynamoNamespace(globalDynamoNamespace bool, k8sNamespace, dgdName string) string {
	return v1beta1.ComputeDynamoNamespace(globalDynamoNamespace, k8sNamespace, dgdName)
}

// ModelReference identifies a model served by this component
type ModelReference struct {
	// Name is the base model identifier (e.g., "llama-3-70b-instruct-v1")
	// +required
	Name string `json:"name"`

	// Revision is the model revision/version (optional)
	// +optional
	Revision string `json:"revision,omitempty"`
}

// EPPConfig contains configuration for the legacy Go EPP (Endpoint Picker Plugin).
//
// Deprecated: Go EPP is deprecated. New EPP components should omit eppConfig and
// use the native Rust EPP. Kept for round-trip and upgrade compatibility.
type EPPConfig struct {
	// ConfigMapRef references a user-provided ConfigMap containing EPP configuration.
	// The ConfigMap should contain EndpointPickerConfig YAML.
	// Mutually exclusive with Config.
	// +optional
	ConfigMapRef *corev1.ConfigMapKeySelector `json:"configMapRef,omitempty"`

	// Config allows specifying EPP EndpointPickerConfig directly as a structured object.
	// The operator will marshal this to YAML and create a ConfigMap automatically.
	// Mutually exclusive with ConfigMapRef.
	// One of ConfigMapRef or Config must be specified (no default configuration).
	// Uses the upstream type from github.com/kubernetes-sigs/gateway-api-inference-extension
	// +optional
	// +kubebuilder:validation:Type=object
	// +kubebuilder:pruning:PreserveUnknownFields
	Config *apixv1alpha1.EndpointPickerConfig `json:"config,omitempty"`
}

// FrontendSidecarSpec configures the auto-generated frontend sidecar container.
// The operator uses these fields together with built-in frontend defaults (command, probes, ports,
// and Dynamo env vars) to produce a fully configured sidecar container.
type FrontendSidecarSpec struct {
	// Image is the container image for the frontend sidecar.
	// +required
	Image string `json:"image"`

	// Args overrides the default frontend arguments. When specified, these replace
	// the default ["-m", "dynamo.frontend"] entirely.
	// For example, ["-m", "dynamo.frontend", "--router-mode", "direct"] for GAIE deployments.
	// +optional
	Args []string `json:"args,omitempty"`

	// EnvFromSecret references a Secret whose key/value pairs will be exposed as
	// environment variables in the frontend sidecar container.
	// +optional
	EnvFromSecret *string `json:"envFromSecret,omitempty"`

	// Envs defines additional environment variables for the frontend sidecar.
	// These are merged with (and can override) the auto-generated Dynamo env vars.
	// +optional
	Envs []corev1.EnvVar `json:"envs,omitempty"`
}
