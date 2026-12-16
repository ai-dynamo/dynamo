/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
 */

package controller

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/modelendpoint"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/podcache"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
)

func TestDynamoModelCandidatesFollowLPXServingPods(t *testing.T) {
	t.Log("Publish a shared model slice with Agent ranks, Cyborg Pods, and another backend")
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, discoveryv1.AddToScheme(scheme))
	model := &v1alpha1.DynamoModel{Namespace: "test", Spec: v1alpha1.DynamoModelSpec{BaseModelName: "test/model"}}
	modelHash := dynamo.HashModelName(model.Spec.BaseModelName)
	slice := &discoveryv1.EndpointSlice{
		Name: "shared", Namespace: model.Namespace,
		Labels:      map[string]string{consts.KubeLabelDynamoBaseModelHash: modelHash, discoveryv1.LabelServiceName: "shared-model"},
		AddressType: discoveryv1.AddressTypeIPv4,
	}
	objects := []client.Object{slice}
	for i, tc := range []struct {
		name  string
		role  string
		index string
		port  int32
		named bool
	}{
		{name: "agent-zero", role: lpxv1alpha1.PodRoleAgent, index: "0", port: 18090},
		{name: "agent-standby", role: lpxv1alpha1.PodRoleAgent, index: "1", port: 18090},
		{name: "cyborg-zero", role: lpxv1alpha1.PodRoleCyborgWorker, index: "0", port: 19091, named: true},
		{name: "cyborg-one", role: lpxv1alpha1.PodRoleCyborgWorker, index: "1", port: 19092, named: true},
		{name: "other-backend", index: "1", port: 9090},
	} {
		ready := true
		slice.Endpoints = append(slice.Endpoints, discoveryv1.Endpoint{
			Addresses:  []string{fmt.Sprintf("10.0.0.%d", i+1)},
			TargetRef:  &corev1.ObjectReference{Kind: "Pod", Name: tc.name},
			Conditions: discoveryv1.EndpointConditions{Ready: &ready},
		})
		// Other backends retain their existing discovery path without a Pod lookup.
		if tc.role == "" {
			continue
		}
		pod := &corev1.Pod{
			Name: tc.name, Namespace: model.Namespace,
			Labels: map[string]string{
				consts.KubeLabelDynamoBaseModelHash: modelHash,
				dynamo.LPXServingLabel:              consts.KubeLabelValueTrue,
				grovecommon.LabelPodCliquePodIndex:  tc.index,
			},
			Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: tc.role},
			Spec: corev1.PodSpec{HostNetwork: true, InitContainers: []corev1.Container{{
				Name: consts.RuntimeContainerName, Env: []corev1.EnvVar{{Name: "DYN_SYSTEM_PORT", Value: fmt.Sprint(tc.port)}},
			}}},
		}
		if tc.named {
			pod.Spec.InitContainers[0].Ports = []corev1.ContainerPort{{Name: consts.DynamoSystemPortName, ContainerPort: tc.port}}
		}
		objects = append(objects, podcache.Project(pod))
	}
	r := &DynamoModelReconciler{Client: fake.NewClientBuilder().WithScheme(scheme).WithObjects(objects...).Build()}

	t.Log("Keep the serving Agent and every Cyborg, using each live runtime's port")
	candidates, services, err := r.getEndpointCandidates(t.Context(), model)
	require.NoError(t, err)
	want := map[string]string{
		"agent-zero":    "http://10.0.0.1:18090",
		"cyborg-zero":   "http://10.0.0.3:19091",
		"cyborg-one":    "http://10.0.0.4:19092",
		"other-backend": "http://10.0.0.5:9090",
	}
	actual := make(map[string]string)
	for _, candidate := range candidates {
		actual[candidate.PodName] = candidate.Address
		require.True(t, candidate.KubernetesReady)
	}
	require.Equal(t, want, actual)
	require.Equal(t, map[string]bool{"shared-model": true}, services)

	t.Log("Observe a Pod port change even when the shared slice stays unchanged")
	pod := &corev1.Pod{}
	require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: model.Namespace, Name: "agent-zero"}, pod))
	pod.Spec.InitContainers[0].Env[0].Value = "18091"
	require.NoError(t, r.Update(t.Context(), pod))
	candidates, _, err = r.getEndpointCandidates(t.Context(), model)
	require.NoError(t, err)
	actual = make(map[string]string)
	for _, candidate := range candidates {
		actual[candidate.PodName] = candidate.Address
	}
	want["agent-zero"] = "http://10.0.0.1:18091"
	require.Equal(t, want, actual)
}

func TestDynamoModelDiscoveryResourceMapping(t *testing.T) {
	t.Log("Index the model for both shared slices and LPX Pod changes")
	scheme := runtime.NewScheme()
	require.NoError(t, v1alpha1.AddToScheme(scheme))
	model := &v1alpha1.DynamoModel{Name: "model", Namespace: "test", Spec: v1alpha1.DynamoModelSpec{BaseModelName: "test/model"}}
	r := &DynamoModelReconciler{Client: fake.NewClientBuilder().WithScheme(scheme).WithObjects(model).
		WithIndex(&v1alpha1.DynamoModel{}, dynamoModelBaseModelHashIndex, func(obj client.Object) []string {
			return []string{dynamo.HashModelName(obj.(*v1alpha1.DynamoModel).Spec.BaseModelName)}
		}).Build()}
	modelHash := dynamo.HashModelName(model.Spec.BaseModelName)

	t.Log("Only LPX serving Pods add a new trigger; shared slices still trigger discovery")
	for _, tc := range []struct {
		name      string
		obj       client.Object
		wantCount int
	}{
		{name: "slice", obj: &discoveryv1.EndpointSlice{Namespace: "test", Labels: map[string]string{consts.KubeLabelDynamoBaseModelHash: modelHash}}, wantCount: 1},
		{name: "LPX Pod", obj: &corev1.Pod{Namespace: "test", Labels: map[string]string{consts.KubeLabelDynamoBaseModelHash: modelHash, dynamo.LPXServingLabel: consts.KubeLabelValueTrue}}, wantCount: 1},
		{name: "other backend Pod", obj: &corev1.Pod{Namespace: "test", Labels: map[string]string{consts.KubeLabelDynamoBaseModelHash: modelHash}}},
		{name: "unknown model", obj: &corev1.Pod{Namespace: "test", Labels: map[string]string{consts.KubeLabelDynamoBaseModelHash: "other", dynamo.LPXServingLabel: consts.KubeLabelValueTrue}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requests := r.findModelsForDiscoveryResource(t.Context(), tc.obj)
			require.Len(t, requests, tc.wantCount)
			if tc.wantCount > 0 {
				require.Equal(t, client.ObjectKeyFromObject(model), requests[0].NamespacedName)
			}
		})
	}
}

func TestWithPodIdentityClassifiesLoRAFallback(t *testing.T) {
	tests := []struct {
		name      string
		labels    map[string]string
		command   []string
		args      []string
		wantAllow bool
		wantGroup string
	}{
		{
			name: "vLLM prefill in graph",
			labels: map[string]string{
				consts.KubeLabelDynamoComponentType:       consts.ComponentTypePrefill,
				consts.KubeLabelDynamoGraphDeploymentName: "graph",
			},
			command:   []string{"python3", "-m", "dynamo.vllm"},
			wantAllow: true,
			wantGroup: "graph:graph",
		},
		{
			name: "legacy vLLM prefill workload",
			labels: map[string]string{
				consts.KubeLabelDynamoComponentType:    consts.ComponentTypeWorker,
				consts.KubeLabelDynamoSubComponentType: consts.ComponentTypePrefill,
				consts.KubeLabelDynamoSelector:         "standalone-prefill",
			},
			command:   []string{"python3"},
			args:      []string{"-m", "dynamo.vllm"},
			wantAllow: true,
			wantGroup: "workload:standalone-prefill",
		},
		{
			name: "vLLM decode",
			labels: map[string]string{
				consts.KubeLabelDynamoComponentType:       consts.ComponentTypeDecode,
				consts.KubeLabelDynamoGraphDeploymentName: "graph",
			},
			command: []string{"python3", "-m", "dynamo.vllm"},
		},
		{
			name: "SGLang prefill",
			labels: map[string]string{
				consts.KubeLabelDynamoComponentType:       consts.ComponentTypePrefill,
				consts.KubeLabelDynamoGraphDeploymentName: "graph",
			},
			command: []string{"python3", "-m", "dynamo.sglang"},
		},
		{
			name: "vLLM prefill without topology",
			labels: map[string]string{
				consts.KubeLabelDynamoComponentType: consts.ComponentTypePrefill,
			},
			command: []string{"python3", "-m", "dynamo.vllm"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pod := &corev1.Pod{
				Labels: tt.labels,
				Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name:    consts.MainContainerName,
					Command: tt.command,
					Args:    tt.args,
				}}},
			}
			identified := withPodIdentity(modelendpoint.Candidate{}, pod)
			if identified.AllowLoRAManagementUnavailable != tt.wantAllow || identified.LoRAFallbackGroup != tt.wantGroup {
				t.Fatalf("unexpected fallback classification: %#v", identified)
			}
		})
	}
}

func TestWithPodIdentityFillsSharedModelSliceMetadata(t *testing.T) {
	candidate := modelendpoint.Candidate{PodName: "prefill-0"}
	pod := &corev1.Pod{Labels: map[string]string{
		consts.KubeLabelDynamoSelector:            "graph-prefill-hash",
		consts.KubeLabelDynamoComponent:           "prefill",
		consts.KubeLabelDynamoGraphDeploymentName: "graph",
	}}

	identified := withPodIdentity(candidate, pod)
	if identified.WorkloadName != "graph-prefill-hash" || identified.GraphDeploymentName != "graph" {
		t.Fatalf("expected pod identity fallback, got %#v", identified)
	}
	if candidate.WorkloadName != "" || candidate.GraphDeploymentName != "" {
		t.Fatal("pod identity fallback must not mutate the input candidate")
	}
}

// TestWithPodIdentityClassifiesNativeSidecarLoRAFallback uses the engine
// launch independently of the runtime to decide whether prefill fallback is
// supported. Only Dynamo launchers are detected; native engine commands such as
// vllm-rs stay undetected (#15463, #17543).
func TestWithPodIdentityClassifiesNativeSidecarLoRAFallback(t *testing.T) {
	cases := []struct {
		name    string
		command []string
		engine  []string
		allow   bool
	}{
		{name: "vLLM launcher prefill", engine: []string{"python3", "-m", "dynamo.vllm"}, command: []string{"dynamo-vllm-sidecar"}, allow: true},
		{name: "native vLLM engine is not detected", engine: []string{"vllm-rs"}, command: []string{"dynamo-vllm-sidecar"}},
		{name: "SGLang engine", engine: []string{"python3", "-m", "dynamo.sglang"}, command: []string{"dynamo-vllm-sidecar"}},
		{name: "opaque engine", command: []string{"dynamo-vllm-sidecar"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Configure a prefill Pod with separate engine and runtime launches")
			pod := &corev1.Pod{
				Labels: map[string]string{
					consts.KubeLabelDynamoComponentType: consts.ComponentTypePrefill, consts.KubeLabelDynamoGraphDeploymentName: "graph",
				},
				Spec: corev1.PodSpec{
					Containers:     []corev1.Container{{Name: consts.MainContainerName, Command: tc.engine}},
					InitContainers: []corev1.Container{{Name: "runtime", Command: tc.command}},
				},
			}
			original := pod.DeepCopy()

			t.Log("Classify LoRA fallback from the engine without mutating the Pod")
			identified := withPodIdentity(modelendpoint.Candidate{}, pod)
			require.Equal(t, tc.allow, identified.AllowLoRAManagementUnavailable)
			if tc.allow {
				require.Equal(t, "graph:graph", identified.LoRAFallbackGroup)
			} else {
				require.Empty(t, identified.LoRAFallbackGroup)
			}
			require.Equal(t, original, pod)
		})
	}
}

func TestWithPodIdentityUsesControllerOwnerWhenSelectorIsAbsent(t *testing.T) {
	controller := true
	pod := &corev1.Pod{
		Labels: map[string]string{
			consts.KubeLabelDynamoComponent:           "prefill",
			consts.KubeLabelDynamoGraphDeploymentName: "graph",
		},
		OwnerReferences: []metav1.OwnerReference{{
			Kind:       "LeaderWorkerSet",
			Name:       "graph-prefill-hash",
			Controller: &controller,
		}}}

	identified := withPodIdentity(modelendpoint.Candidate{PodName: "prefill-0"}, pod)
	if identified.WorkloadName != "graph-prefill-hash" {
		t.Fatalf("expected controller owner identity fallback, got %#v", identified)
	}
}

func TestWithPodIdentityUsesActualPodReadiness(t *testing.T) {
	tests := []struct {
		name      string
		condition corev1.ConditionStatus
		ready     bool
	}{
		{name: "ready", condition: corev1.ConditionTrue, ready: true},
		{name: "not ready", condition: corev1.ConditionFalse, ready: false},
		{name: "unknown", condition: corev1.ConditionUnknown, ready: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pod := &corev1.Pod{Status: corev1.PodStatus{Conditions: []corev1.PodCondition{{
				Type:   corev1.PodReady,
				Status: tt.condition,
			}}}}
			identified := withPodIdentity(modelendpoint.Candidate{KubernetesReady: !tt.ready}, pod)
			if identified.KubernetesReady != tt.ready {
				t.Fatalf("expected readiness %t from Pod condition, got %#v", tt.ready, identified)
			}
		})
	}
}
