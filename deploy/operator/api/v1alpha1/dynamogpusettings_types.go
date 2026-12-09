/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// DynamoGPUSettingsSpec holds one power controller's GPU settings for one pool of Pods.
// A GPU takes each setting from its gpus entry, else from its Pod's pods entry, else from default.
// The power limit is the only setting in this version.
// +kubebuilder:validation:XValidation:rule="self.powerControllerTerm > oldSelf.powerControllerTerm || (self.powerControllerTerm == oldSelf.powerControllerTerm && self.decisionNumber >= oldSelf.decisionNumber)",message="powerControllerTerm must not decrease, and decisionNumber must not decrease within the same term"
type DynamoGPUSettingsSpec struct {
	// Controller names the power controller that writes these settings. power-agent applies them
	// only to Pods in this namespace whose nvidia.com/dynamo-power-controller label has this
	// value. It cannot change after the object is created.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=63
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$`
	// +kubebuilder:validation:XValidation:rule="self == oldSelf",message="controller is immutable"
	Controller string `json:"controller"`

	// PodSelector selects the pool's Pods in this namespace, for example by the
	// nvidia.com/dynamo-graph-deployment-name and nvidia.com/dynamo-component labels.
	// It must name at least one label or expression, because an empty selector selects every Pod.
	// Each expression uses In or NotIn with values, or Exists or DoesNotExist without values.
	// +required
	// +kubebuilder:validation:XValidation:rule="(has(self.matchLabels) && size(self.matchLabels) > 0) || (has(self.matchExpressions) && size(self.matchExpressions) > 0)",message="podSelector must select by at least one label"
	// +kubebuilder:validation:XValidation:rule="!has(self.matchExpressions) || self.matchExpressions.all(e, e.operator in ['In', 'NotIn', 'Exists', 'DoesNotExist'] && ((e.operator in ['In', 'NotIn']) == (has(e.values) && size(e.values) > 0)))",message="podSelector expressions must use In or NotIn with values, or Exists or DoesNotExist without values"
	PodSelector metav1.LabelSelector `json:"podSelector"`

	// PowerControllerTerm is the leadership term of the controller copy that writes this object.
	// A controller that runs more than one copy copies it from its leader-election Lease's
	// leaseTransitions, never from this object, and a new leader writes before anything else;
	// the API server then refuses every write from a former leader, whose term is lower. A
	// controller that runs one copy leaves it at 0. A newer decision has a higher term, or the
	// same term and a higher decisionNumber.
	// +optional
	// +kubebuilder:default=0
	// +kubebuilder:validation:Minimum=0
	PowerControllerTerm int64 `json:"powerControllerTerm,omitempty"`

	// DecisionNumber counts the controller's decisions within one powerControllerTerm. The
	// controller raises it with every write, including a write that only renews the object
	// without changing a setting, and power-agent reports the number it applied. The API server
	// refuses a write that lowers it within the same term, but does not check that a write raises
	// it; a higher term may start it again at 1.
	// +required
	// +kubebuilder:validation:Minimum=1
	DecisionNumber int64 `json:"decisionNumber"`

	// Default holds the settings for every GPU of a selected Pod that has no pods entry, such as a
	// replacement Pod. power-agent applies them within seconds of the kubelet giving such a Pod its
	// GPUs; until then, the Pod's GPUs keep their current limit.
	// +required
	Default DynamoGPUSettingValues `json:"default"`

	// Pods sets the settings for every GPU of a named Pod. An entry for a Pod that podSelector
	// does not select has no effect.
	// +optional
	// +listType=map
	// +listMapKey=podName
	// +kubebuilder:validation:MaxItems=2048
	Pods []DynamoGPUSettingsPod `json:"pods,omitempty"`

	// GPUs sets the settings of one GPU, named by its UUID. It overrides the pods entry of the Pod
	// that holds the GPU. An entry for a GPU that no selected Pod holds has no effect.
	// +optional
	// +listType=map
	// +listMapKey=gpuUUID
	// +kubebuilder:validation:MaxItems=4096
	GPUs []DynamoGPUSettingsGPU `json:"gpus,omitempty"`

	// Fallback holds the settings that power-agent applies when the controller stops renewing this object.
	// +required
	Fallback DynamoGPUSettingsFallback `json:"fallback"`
}

// DynamoGPUSettingValues are the settings for one GPU. The power limit is the only one in this
// version; a later setting, such as memory clock, is added here as an optional field.
type DynamoGPUSettingValues struct {
	// PowerLimitWatts is the GPU's power limit, in watts. power-agent still refuses a value
	// outside the GPU's own allowed range.
	// +required
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=10000
	PowerLimitWatts int32 `json:"powerLimitWatts"`
}

// DynamoGPUSettingsPod holds the settings for every GPU of one Pod.
type DynamoGPUSettingsPod struct {
	// PodName is the name of a Pod in this namespace.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=253
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$`
	PodName string `json:"podName"`

	DynamoGPUSettingValues `json:",inline"`
}

// DynamoGPUSettingsGPU holds the settings for one GPU.
type DynamoGPUSettingsGPU struct {
	// GPUUUID is the GPU's UUID as NVML and power-agent report it, for example
	// GPU-0b0a5d5a-ec0b-c0f1-d3e4-1234567890ab.
	// +required
	// +kubebuilder:validation:MaxLength=40
	// +kubebuilder:validation:Pattern=`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`
	GPUUUID string `json:"gpuUUID"`

	DynamoGPUSettingValues `json:",inline"`
}

// DynamoGPUSettingsFallback holds the settings that power-agent applies on its own when the
// controller goes quiet.
type DynamoGPUSettingsFallback struct {
	// AfterSeconds is how long power-agent waits for a newer decision before it applies
	// these settings to every GPU this object covers. The lower bound keeps a short API or watch
	// delay from starting the fallback; the upper bound is one day.
	// +required
	// +kubebuilder:validation:Minimum=30
	// +kubebuilder:validation:Maximum=86400
	AfterSeconds int32 `json:"afterSeconds"`

	DynamoGPUSettingValues `json:",inline"`
}

// DynamoGPUSettings carries one power controller's GPU settings for one pool of Pods in its
// namespace; the power limit is the only setting in this version. The controller writes it, and
// Kubernetes RBAC decides who may. power-agent, on each GPU node it serves, applies the settings
// to the GPUs of the selected Pods whose nvidia.com/dynamo-power-controller label names the
// controller, and publishes each GPU's result on its /metrics, so this resource has no status.
// This version defines the API only: power-agent does not act on it yet.
// +kubebuilder:object:root=true
// +kubebuilder:resource:path=dynamogpusettings,scope=Namespaced,shortName=dgpuset
// +kubebuilder:printcolumn:name="Controller",type=string,JSONPath=`.spec.controller`
// +kubebuilder:printcolumn:name="Decision",type=integer,JSONPath=`.spec.decisionNumber`
// +kubebuilder:printcolumn:name="Default-Watts",type=integer,JSONPath=`.spec.default.powerLimitWatts`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
type DynamoGPUSettings struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`
	// +required
	Spec DynamoGPUSettingsSpec `json:"spec"`
}

// DynamoGPUSettingsList contains DynamoGPUSettings resources.
// +kubebuilder:object:root=true
type DynamoGPUSettingsList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []DynamoGPUSettings `json:"items"`
}
