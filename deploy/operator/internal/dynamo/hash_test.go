/*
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
 */

package dynamo

import (
	"context"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	runtimefeatures "github.com/ai-dynamo/dynamo/deploy/operator/internal/features/runtime"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apimachinery/pkg/api/resource"
)

func baseDGD(services map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec) *v1alpha1.DynamoGraphDeployment {
	return &v1alpha1.DynamoGraphDeployment{
		Name: "test", Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{Services: services},
	}
}

func rawBetaDGD(t testing.TB, src *v1alpha1.DynamoGraphDeployment) *v1beta1.DynamoGraphDeployment {
	t.Helper()
	dst := &v1beta1.DynamoGraphDeployment{}
	if err := src.ConvertTo(dst); err != nil {
		t.Fatalf("convert test DGD to v1beta1: %v", err)
	}
	return dst
}

func mustComputeBetaDGDWorkersSpecHash(t testing.TB, dgd *v1beta1.DynamoGraphDeployment) string {
	t.Helper()
	hash, err := ComputeDGDWorkersSpecHash(dgd)
	if err != nil {
		t.Fatalf("compute v1beta1 DGD worker hash: %v", err)
	}
	return hash
}

func betaDGDWithRuntimeVersion(t testing.TB, image, override string) *v1beta1.DynamoGraphDeployment {
	t.Helper()

	// Convert the standard worker fixture to the current API version.
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker},
	}))

	// Configure the inputs used to resolve the worker runtime version.
	dgd.Spec.Components[0].RuntimeVersionOverride = override
	dgd.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name:  commonconsts.MainContainerName,
				Image: image,
			}},
		},
	}

	return dgd
}

func TestComputeBetaDGDWorkersSpecHash_Deterministic(t *testing.T) {
	dgd := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: commonconsts.ComponentTypePrefill, Replicas: new(int32(2))},
		"decode":  {ComponentType: commonconsts.ComponentTypeDecode, Replicas: new(int32(3))},
	})
	h1 := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd))
	h2 := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd))
	assert.Equal(t, h1, h2)
	assert.Len(t, h1, 8)
	t.Log("Ordinary worker revisions remain stable")
	ordinary := betaDGDWithRuntimeVersion(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0", "")
	require.Equal(t, "5a3243f6", mustComputeBetaDGDWorkersSpecHash(t, ordinary))
}

func TestComputeBetaDGDWorkersSpecHash_CanonicalizesForceScalingGroupFalse(t *testing.T) {
	t.Log("Build a worker with omitted experimental configuration")
	base := betaDGDWithRuntimeVersion(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0", "")
	base.Spec.Components[0].Experimental = nil
	omittedHash := mustComputeBetaDGDWorkersSpecHash(t, base)
	omittedRendered, err := GenerateGrovePodCliqueSet(context.Background(), base, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)

	t.Log("Compare optional outer objects and explicit false with complete omission")
	cases := []struct {
		name         string
		experimental *v1beta1.ExperimentalSpec
	}{
		{"empty_experimental", &v1beta1.ExperimentalSpec{}},
		{"empty_grove", &v1beta1.ExperimentalSpec{Grove: &v1beta1.GroveSpec{}}},
		{"explicit_false", &v1beta1.ExperimentalSpec{Grove: &v1beta1.GroveSpec{ForceScalingGroup: new(false)}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Render an equivalent configuration")
			candidate := base.DeepCopy()
			candidate.Spec.Components[0].Experimental = tc.experimental
			original := candidate.DeepCopy()
			rendered, err := GenerateGrovePodCliqueSet(context.Background(), candidate, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			require.Equal(t, omittedRendered.Spec, rendered.Spec, "precondition: effective workload must be identical")

			t.Log("Verify the worker hash is unchanged")
			actual := mustComputeBetaDGDWorkersSpecHash(t, candidate)
			require.Equal(t, omittedHash, actual)

			t.Log("Verify rendering and hashing do not mutate the input")
			require.Equal(t, original, candidate)
		})
	}

	t.Log("Verify the effective true opt-in still changes the worker generation")
	explicitTrue := base.DeepCopy()
	explicitTrue.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{
		Grove: &v1beta1.GroveSpec{ForceScalingGroup: new(true)},
	}
	assert.NotEqual(t, omittedHash, mustComputeBetaDGDWorkersSpecHash(t, explicitTrue))
}

func TestWorkerHashSpec_PreservesOtherExperimentalFeatures(t *testing.T) {
	t.Log("Cover other experimental features alongside an ineffective Grove option")
	cases := []struct {
		name         string
		experimental v1beta1.ExperimentalSpec
	}{
		{"gms", v1beta1.ExperimentalSpec{GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{}}},
		{"failover", v1beta1.ExperimentalSpec{Failover: &v1beta1.FailoverSpec{}}},
		{"enabled_checkpoint", v1beta1.ExperimentalSpec{Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Add explicit false alongside another experimental feature")
			dcd := &v1beta1.DynamoComponentDeployment{}
			dcd.Spec.Experimental = tc.experimental.DeepCopy()
			dcd.Spec.Experimental.Grove = &v1beta1.GroveSpec{ForceScalingGroup: new(false)}
			original := dcd.DeepCopy()

			t.Log("Hash normalization removes only Grove and leaves the original input intact")
			normalized := workerHashSpec(dcd)
			require.Equal(t, &tc.experimental, normalized.Experimental)
			require.Equal(t, original, dcd)
		})
	}
}

func TestComputeBetaDGDWorkersSpecHash_EquivalentExplicitRolesDoNotRoll(t *testing.T) {
	t.Log("Build a multinode worker with the established implicit leader and worker layout")
	implicit := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &v1alpha1.MultinodeSpec{NodeCount: 4},
		},
	}))

	t.Log("Make the same semantic role structure explicit in reverse declaration order")
	explicit := implicit.DeepCopy()
	explicit.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{Name: v1beta1.ComponentRoleWorker},
		{Name: v1beta1.ComponentRoleLeader},
	}

	t.Log("Verify the representation-only migration keeps the worker generation stable")
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, implicit), mustComputeBetaDGDWorkersSpecHash(t, explicit))
}

func TestComputeBetaDGDWorkersSpecHash_CanonicalizesExplicitRoleOrder(t *testing.T) {
	t.Log("Build explicit multinode roles with a worker provider override")
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &v1alpha1.MultinodeSpec{NodeCount: 4},
		},
	}))
	dgd.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{Name: v1beta1.ComponentRoleLeader},
		{
			Name: v1beta1.ComponentRoleWorker,
			ProviderOverride: &v1beta1.ProviderOverride{
				APIVersion: "grove.io/v1alpha1",
				Target:     "PodCliqueTemplateSpec",
				Value: apiextensionsv1.JSON{Raw: []byte(
					`{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"rack"}}}`,
				)},
			},
		},
	}

	t.Log("Reverse the map-list declaration order without changing its semantic content")
	reordered := dgd.DeepCopy()
	reordered.Spec.Components[0].Roles[0], reordered.Spec.Components[0].Roles[1] =
		reordered.Spec.Components[0].Roles[1], reordered.Spec.Components[0].Roles[0]

	t.Log("Verify the order-only update keeps the worker generation stable")
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, dgd), mustComputeBetaDGDWorkersSpecHash(t, reordered))

	t.Log("Make the same cardinality assertions explicit")
	explicitReplicas := dgd.DeepCopy()
	explicitReplicas.Spec.Components[0].Roles[0].Replicas = new(int32(1))
	explicitReplicas.Spec.Components[0].Roles[1].Replicas = new(int32(3))

	t.Log("Verify optional role cardinality assertions do not create a worker generation")
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, dgd), mustComputeBetaDGDWorkersSpecHash(t, explicitReplicas))
}

func TestComputeBetaDGDWorkersSpecHash_RolePodTemplatesCreateRollout(t *testing.T) {
	t.Log("Build the same multinode role cardinality with a global template")
	global := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &v1alpha1.MultinodeSpec{NodeCount: 2},
		},
	}))
	global.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
		Name: commonconsts.MainContainerName, Image: "global:1.5.0",
	}}}}

	t.Log("Replace the global source with complete role templates")
	roleTemplates := global.DeepCopy()
	roleTemplates.Spec.Components[0].PodTemplate = nil
	roleTemplates.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{
			Name: v1beta1.ComponentRoleLeader,
			PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name: commonconsts.MainContainerName, Image: "leader:1.5.0",
			}}}},
		},
		{
			Name: v1beta1.ComponentRoleWorker,
			PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name: commonconsts.MainContainerName, Image: "worker:1.5.0",
			}}}},
		},
	}

	t.Log("Verify the template-source transition creates a worker generation")
	assert.NotEqual(t, mustComputeBetaDGDWorkersSpecHash(t, global), mustComputeBetaDGDWorkersSpecHash(t, roleTemplates))
}

func TestComputeBetaDGDWorkersSpecHash_RolePodTemplatesAreOrderIndependent(t *testing.T) {
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &v1alpha1.MultinodeSpec{NodeCount: 2},
		},
	}))
	dgd.Spec.Components[0].PodTemplate = nil
	dgd.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{Name: v1beta1.ComponentRoleLeader, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "leader:1.5.0"}}}}},
		{Name: v1beta1.ComponentRoleWorker, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "worker:1.5.0"}}}}},
	}
	reordered := dgd.DeepCopy()
	reordered.Spec.Components[0].Roles[0], reordered.Spec.Components[0].Roles[1] = reordered.Spec.Components[0].Roles[1], reordered.Spec.Components[0].Roles[0]

	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, dgd), mustComputeBetaDGDWorkersSpecHash(t, reordered))
}

func TestComputeBetaDGDWorkersSpecHash_RoleRuntimeVersionOverrideCreatesRollout(t *testing.T) {
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &v1alpha1.MultinodeSpec{NodeCount: 2},
		},
	}))
	dgd.Spec.Components[0].PodTemplate = nil
	dgd.Spec.Components[0].RuntimeVersionOverride = "1.5.0"
	dgd.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{Name: v1beta1.ComponentRoleLeader, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "leader:latest"}}}}},
		{Name: v1beta1.ComponentRoleWorker, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "worker:latest"}}}}},
	}
	updated := dgd.DeepCopy()
	updated.Spec.Components[0].RuntimeVersionOverride = "1.6.0"

	assert.NotEqual(t, mustComputeBetaDGDWorkersSpecHash(t, dgd), mustComputeBetaDGDWorkersSpecHash(t, updated))
}

func TestComputeBetaDGDWorkersSpecHash_IgnoresNonWorkers(t *testing.T) {
	withFrontend := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker":   {ComponentType: commonconsts.ComponentTypeWorker},
		"frontend": {ComponentType: commonconsts.ComponentTypeFrontend},
	})
	withoutFrontend := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker},
	})
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, withFrontend)), mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, withoutFrontend)))
}

func TestComputeBetaDGDWorkersSpecHash_IgnoresGeneratedDCDObjectIdentity(t *testing.T) {
	dgd := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType:         commonconsts.ComponentTypeWorker,
			GlobalDynamoNamespace: true,
		},
	})
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd))

	changed := dgd.DeepCopy()
	changed.Namespace = "other"
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, changed)))
}

func TestComputeBetaDGDWorkersSpecHash_NoWorkers(t *testing.T) {
	dgd := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"frontend": {ComponentType: commonconsts.ComponentTypeFrontend},
	})
	h := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd))
	assert.Len(t, h, 8)
}

func TestComputeBetaDGDWorkersSpecHash_ChangesOnPodAffectingFields(t *testing.T) {
	base := func() *v1alpha1.DynamoGraphDeployment {
		return baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: commonconsts.ComponentTypeWorker},
		})
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, base()))

	// Image change (via Resources)
	dgd := base()
	dgd.Spec.Services["worker"].Resources = &v1alpha1.Resources{
		Requests: &v1alpha1.ResourceItem{CPU: "2"},
	}
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd)), "resource change should change hash")

	// Env change
	dgd2 := base()
	dgd2.Spec.Services["worker"].Envs = []corev1.EnvVar{{Name: "FOO", Value: "bar"}}
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd2)), "env change should change hash")

	// SharedMemory change
	dgd3 := base()
	dgd3.Spec.Services["worker"].SharedMemory = &v1alpha1.SharedMemorySpec{
		Size: resource.MustParse("1Gi"),
	}
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd3)), "shared memory change should change hash")

	// GlobalDynamoNamespace change
	dgd4 := base()
	dgd4.Spec.Services["worker"].GlobalDynamoNamespace = true
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd4)), "global dynamo namespace change should change hash")

	// Converted v1alpha1 ExtraPodMetadata lands in podTemplate metadata.
	dgd5 := base()
	dgd5.Spec.Services["worker"].ExtraPodMetadata = &v1alpha1.ExtraPodMetadata{
		Labels: map[string]string{"rollout": "required"},
	}
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd5)), "extra pod metadata change should change hash")

	// Native v1beta1 podTemplate metadata is also pod-affecting.
	dgd6 := betaDGD(t, base())
	dgd6.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{
		Annotations: map[string]string{"rollout": "required"},
	}
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, dgd6), "podTemplate metadata change should change hash")
}

func TestComputeBetaDGDWorkersSpecHash_TracksPropagatedDGDObjectAnnotations(t *testing.T) {
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker},
	}))
	dgd.Annotations = map[string]string{
		commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, dgd)

	changed := dgd.DeepCopy()
	changed.Annotations[commonconsts.KubeAnnotationVLLMDistributedExecutorBackend] = "mp"
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, changed))
}

func TestComputeBetaDGDWorkersSpecHash_IgnoresOverriddenDGDObjectAnnotations(t *testing.T) {
	dgd := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker},
	}))
	dgd.Annotations = map[string]string{
		commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
	}
	dgd.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{
		Annotations: map[string]string{
			commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "component",
		},
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, dgd)

	changed := dgd.DeepCopy()
	changed.Annotations[commonconsts.KubeAnnotationVLLMDistributedExecutorBackend] = "mp"
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, changed))
}

func TestComputeBetaDGDWorkersSpecHash_TracksGeneratedDCDSpecAndMetadata(t *testing.T) {
	base := func() *v1alpha1.DynamoGraphDeployment {
		return baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: commonconsts.ComponentTypeWorker},
		})
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, base()))

	namespace := base()
	namespace.Namespace = "other"
	assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, namespace)))
}

func TestComputeBetaDGDWorkersSpecHash_IgnoresNonRolloutFields(t *testing.T) {
	base := func() *v1alpha1.DynamoGraphDeployment {
		return baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: commonconsts.ComponentTypeWorker},
		})
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, base()))

	replicas := base()
	replicas.Spec.Services["worker"].Replicas = new(int32(99))
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, replicas)))

	scaleToZero := betaDGD(t, base())
	scaleToZero.Spec.Components[0].Replicas = new(int32(0))
	scaleToZero.Spec.Components[0].MinAvailable = new(int32(1))
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, scaleToZero))

	scalingAdapter := betaDGD(t, base())
	scalingAdapter.Spec.Components[0].ScalingAdapter = &v1beta1.ScalingAdapter{}
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, scalingAdapter))

	serviceName := base()
	serviceName.Spec.Services["worker"].ServiceName = "changed"
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, serviceName)))

	ingress := base()
	ingress.Spec.Services["worker"].Ingress = &v1alpha1.IngressSpec{Enabled: true}
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, ingress)))

	disabledScalingAdapter := base()
	disabledScalingAdapter.Spec.Services["worker"].ScalingAdapter = &v1alpha1.ScalingAdapter{}
	assert.Equal(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, disabledScalingAdapter)))
}

func TestComputeBetaDGDWorkersSpecHash_UsesResolvedRuntimeVersion(t *testing.T) {
	t.Log("define resolved-runtime-version hash comparisons")
	tests := []struct {
		name          string
		leftImage     string
		leftOverride  string
		rightImage    string
		rightOverride string
		wantEqual     bool
	}{
		{
			name:          "omits resolved versions before 1.5",
			leftImage:     "registry.example/runtime:custom",
			rightImage:    "registry.example/runtime:custom",
			rightOverride: "1.4.9",
			wantEqual:     true,
		},
		{
			name:          "canonicalizes equivalent implicit and explicit versions",
			leftImage:     "nvcr.io/nvidia/ai-dynamo/runtime:v1.5.0-cuda13",
			rightImage:    "nvcr.io/nvidia/ai-dynamo/runtime:v1.5.0-cuda13",
			rightOverride: "1.5.0",
			wantEqual:     true,
		},
		{
			name:          "changes at the 1.5 boundary",
			leftImage:     "registry.example/runtime:custom",
			leftOverride:  "1.4.9",
			rightImage:    "registry.example/runtime:custom",
			rightOverride: "1.5.0",
		},
		{
			name:          "tracks override changes after 1.5",
			leftImage:     "registry.example/runtime:custom",
			leftOverride:  "1.5.0",
			rightImage:    "registry.example/runtime:custom",
			rightOverride: "1.5.1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("compute worker hashes for the compared runtime versions")
			left := mustComputeBetaDGDWorkersSpecHash(t, betaDGDWithRuntimeVersion(t, tt.leftImage, tt.leftOverride))
			right := mustComputeBetaDGDWorkersSpecHash(t, betaDGDWithRuntimeVersion(t, tt.rightImage, tt.rightOverride))

			t.Log("assert whether the resolved versions share a worker generation")
			if tt.wantEqual {
				assert.Equal(t, left, right)
			} else {
				assert.NotEqual(t, left, right)
			}
		})
	}
}

func TestRuntimeFeatureGatesDoNotPrecedeVersionHashing(t *testing.T) {
	tests := []struct {
		name                  string
		minimumRuntimeVersion runtimeversion.Version
	}{
		{name: "canary health checks", minimumRuntimeVersion: runtimefeatures.CanaryHealthChecks.MinRuntimeVersion},
		{name: "frontend startup probe", minimumRuntimeVersion: compatibility.FrontendStartupProbe.MinRuntimeVersion},
		{name: "increased worker failure threshold", minimumRuntimeVersion: runtimefeatures.IncreasedWorkerFailureThreshold.MinRuntimeVersion},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("ensure runtime-gated rendering cannot change a legacy unhashed worker generation")
			assert.GreaterOrEqual(t, tt.minimumRuntimeVersion.Compare(minimumHashedRuntimeVersion), 0)
		})
	}
}

func TestComputeBetaDGDWorkersSpecHash_TracksPreservedAlphaResourceMetadata(t *testing.T) {
	base := func() *v1alpha1.DynamoGraphDeployment {
		return baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: commonconsts.ComponentTypeWorker},
		})
	}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, rawBetaDGD(t, base()))

	tests := []struct {
		name   string
		mutate func(*v1alpha1.DynamoGraphDeployment)
	}{
		{"annotations", func(d *v1alpha1.DynamoGraphDeployment) {
			d.Spec.Services["worker"].Annotations = map[string]string{"foo": "bar"}
		}},
		{"labels", func(d *v1alpha1.DynamoGraphDeployment) {
			d.Spec.Services["worker"].Labels = map[string]string{"foo": "bar"}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := base()
			tt.mutate(dgd)
			assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, rawBetaDGD(t, dgd)), "preserved alpha resource metadata is rendered onto workloads")
		})
	}
}

func TestComputeBetaDGDWorkersSpecHash_EnvOrderMatters(t *testing.T) {
	dgd1 := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "B", Value: "2"}, {Name: "A", Value: "1"}},
		},
	})
	dgd2 := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "A", Value: "1"}, {Name: "B", Value: "2"}},
		},
	})
	assert.NotEqual(t, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd1)), mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd2)))
}

func TestComputeBetaDGDWorkersSpecHash_AllWorkerTypes(t *testing.T) {
	// All three worker types are included
	dgd := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"w": {ComponentType: commonconsts.ComponentTypeWorker},
		"p": {ComponentType: commonconsts.ComponentTypePrefill},
		"d": {ComponentType: commonconsts.ComponentTypeDecode},
	})
	// Changing any one of them changes the hash
	base := mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd))
	dgd.Spec.Services["p"].Envs = []corev1.EnvVar{{Name: "X", Value: "1"}}
	assert.NotEqual(t, base, mustComputeBetaDGDWorkersSpecHash(t, betaDGD(t, dgd)))
}

func TestSortEnvVars(t *testing.T) {
	envs := []corev1.EnvVar{{Name: "C"}, {Name: "A"}, {Name: "B"}}
	sorted := sortEnvVars(envs)
	assert.Equal(t, "A", sorted[0].Name)
	assert.Equal(t, "B", sorted[1].Name)
	assert.Equal(t, "C", sorted[2].Name)
	// Original not mutated
	assert.Equal(t, "C", envs[0].Name)
}

func TestComputeBetaDGDWorkersSpecHash_CanonicalizesDisabledCheckpoint(t *testing.T) {
	t.Log("Build a worker with omitted checkpoint configuration")
	base := betaDGDWithRuntimeVersion(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0", "")
	base.Spec.Components[0].Experimental = nil

	cases := []struct {
		name       string
		checkpoint *v1beta1.ComponentCheckpointConfig
		grove      *v1beta1.GroveSpec
	}{
		{name: "disabled", checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: false}},
		{name: "disabled_with_options", checkpoint: &v1beta1.ComponentCheckpointConfig{
			Enabled: false, CheckpointRef: new("existing-snapshot"),
			StartupPolicy:  v1beta1.CheckpointStartupPolicyWaitForCheckpoint,
			DeletionPolicy: v1beta1.CheckpointDeletionPolicyRetain,
		}},
		{name: "disabled_with_grove", checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: false},
			grove: &v1beta1.GroveSpec{ForceScalingGroup: new(true)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build equivalent omitted and disabled checkpoint configurations")
			omitted := base.DeepCopy()
			if tc.grove != nil {
				omitted.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{Grove: tc.grove}
			}
			disabled := omitted.DeepCopy()
			if disabled.Spec.Components[0].Experimental == nil {
				disabled.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{}
			}
			disabled.Spec.Components[0].Experimental.Checkpoint = tc.checkpoint
			original := disabled.DeepCopy()

			t.Log("Verify equal rendered workloads and worker hashes")
			omittedRendered, err := GenerateGrovePodCliqueSet(context.Background(), omitted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			disabledRendered, err := GenerateGrovePodCliqueSet(context.Background(), disabled, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			require.Equal(t, omittedRendered.Spec, disabledRendered.Spec)
			assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, omitted), mustComputeBetaDGDWorkersSpecHash(t, disabled))
			assert.Equal(t, original, disabled, "rendering and hashing must preserve the input")
		})
	}

	t.Log("Verify enabling checkpointing still changes the worker hash")
	enabled := base.DeepCopy()
	enabled.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{
		Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true},
	}
	assert.NotEqual(t, mustComputeBetaDGDWorkersSpecHash(t, base), mustComputeBetaDGDWorkersSpecHash(t, enabled))
}

func TestComputeBetaDGDWorkersSpecHash_DeploymentLocalChanges(t *testing.T) {
	t.Log("Prepare a worker with a GPU allocation and an init container")
	dgd := betaDGDWithRuntimeVersion(t, "worker:1.8.0", "")
	dgd.Annotations = map[string]string{
		commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.9.0",
		commonconsts.KubeAnnotationWorkloadProvider:            commonconsts.WorkloadProviderComponent,
	}
	pod := &dgd.Spec.Components[0].PodTemplate.Spec
	pod.Containers[0].Resources.Limits = corev1.ResourceList{
		commonconsts.KubeResourceGPUNvidia: resource.MustParse("1"),
	}
	pod.InitContainers = []corev1.Container{{Name: "helper", Image: "helper:1"}}
	baseline := mustComputeBetaDGDWorkersSpecHash(t, dgd)

	t.Log("Keep the generation when only local resources and health checks change")
	edited := dgd.DeepCopy()
	pod = &edited.Spec.Components[0].PodTemplate.Spec
	pod.Containers[0].Resources.Requests = corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("4")}
	pod.Containers[0].Resources.Limits[corev1.ResourceMemory] = resource.MustParse("16Gi")
	pod.InitContainers[0].Resources.Limits = corev1.ResourceList{corev1.ResourceEphemeralStorage: resource.MustParse("1Gi")}
	pod.Resources = &corev1.ResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("8Gi")}}
	pod.ReadinessGates = []corev1.PodReadinessGate{{ConditionType: "example.com/ready"}}
	pod.Containers[0].ReadinessProbe = &corev1.Probe{PeriodSeconds: 5}
	pod.Containers[0].LivenessProbe = &corev1.Probe{PeriodSeconds: 10}
	pod.InitContainers[0].StartupProbe = &corev1.Probe{PeriodSeconds: 1}
	original := edited.DeepCopy()
	assert.Equal(t, baseline, mustComputeBetaDGDWorkersSpecHash(t, edited))
	assert.Equal(t, original, edited)

	t.Log("Keep the original rollout behavior for Grove and DisaggregatedSet workloads")
	for _, provider := range []string{commonconsts.WorkloadProviderGrove, commonconsts.WorkloadProviderDisaggregatedSet} {
		other := dgd.DeepCopy()
		other.Annotations[commonconsts.KubeAnnotationWorkloadProvider] = provider
		changed := other.DeepCopy()
		changed.Spec.Components[0].PodTemplate.Spec.Containers[0].Resources.Requests = corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("4")}
		assert.NotEqual(t, mustComputeBetaDGDWorkersSpecHash(t, other), mustComputeBetaDGDWorkersSpecHash(t, changed), provider)
	}

	t.Log("Keep device allocations and claims in the generation hash")
	pod.Containers[0].Resources.Limits[commonconsts.KubeResourceGPUNvidia] = resource.MustParse("2")
	assert.NotEqual(t, baseline, mustComputeBetaDGDWorkersSpecHash(t, edited))
	pod.Containers[0].Resources.Limits[commonconsts.KubeResourceGPUNvidia] = resource.MustParse("1")
	pod.Containers[0].Resources.Claims = []corev1.ResourceClaim{{Name: "gpu"}}
	assert.NotEqual(t, baseline, mustComputeBetaDGDWorkersSpecHash(t, edited))
}

func TestComputeBetaDGDWorkersSpecHash_LegacyDeploymentResources(t *testing.T) {
	t.Log("Preserve the stored hash of an existing deployment with explicit resources")
	dgd := betaDGDWithRuntimeVersion(t, "worker:1.8.0", "")
	dgd.Annotations = map[string]string{
		commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0",
		commonconsts.KubeAnnotationWorkloadProvider:            commonconsts.WorkloadProviderComponent,
	}
	main := &dgd.Spec.Components[0].PodTemplate.Spec.Containers[0]
	main.Resources.Limits = corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("16Gi")}
	main.ReadinessProbe = &corev1.Probe{PeriodSeconds: 5}
	assert.Equal(t, "569edcc3", mustComputeBetaDGDWorkersSpecHash(t, dgd))
}

func TestComputeBetaDGDWorkersSpecHash_DefaultSharedMemory(t *testing.T) {
	t.Log("Compare explicit and implicit shared memory defaults on a new worker")
	dgd := betaDGDWithRuntimeVersion(t, "worker:1.8.0", "")
	dgd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.9.0"}
	omitted := mustComputeBetaDGDWorkersSpecHash(t, dgd)
	for _, size := range []string{"8Gi", "8192Mi"} {
		explicit := dgd.DeepCopy()
		explicit.Spec.Components[0].SharedMemorySize = new(resource.MustParse(size))
		original := explicit.DeepCopy()
		assert.Equal(t, omitted, mustComputeBetaDGDWorkersSpecHash(t, explicit), size)
		assert.Equal(t, original, explicit)
	}

	t.Log("Keep disabled and custom shared memory sizes distinct from the default")
	for _, size := range []string{"0", "16Gi"} {
		changed := dgd.DeepCopy()
		changed.Spec.Components[0].SharedMemorySize = new(resource.MustParse(size))
		assert.NotEqual(t, omitted, mustComputeBetaDGDWorkersSpecHash(t, changed), size)
	}

	t.Log("Preserve hashes computed on 06a718fb48 for existing workers with an explicit default")
	for origin, before := range map[string]string{"1.8.0": "a4ddae6e", "": "69d2b9e3"} {
		legacy := dgd.DeepCopy()
		if origin == "" {
			delete(legacy.Annotations, commonconsts.KubeAnnotationDynamoOperatorOriginVersion)
		} else {
			legacy.Annotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion] = origin
		}
		legacy.Spec.Components[0].SharedMemorySize = new(resource.MustParse("8Gi"))
		assert.Equal(t, before, mustComputeBetaDGDWorkersSpecHash(t, legacy), "origin %q", origin)
	}
}

func TestComputeBetaDGDWorkersSpecHash_CanonicalizesCompilationCacheMountPath(t *testing.T) {
	t.Log("Build equivalent omitted and explicit default cache paths")
	omitted := betaDGDWithRuntimeVersion(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0", "")
	omitted.Spec.BackendFramework = string(BackendFrameworkVLLM)
	omitted.Spec.Components[0].CompilationCache = &v1beta1.CompilationCacheConfig{PVCName: "compilation-cache"}
	explicit := omitted.DeepCopy()
	explicit.Spec.Components[0].CompilationCache.MountPath = commonconsts.DefaultVLLMCacheMountPoint
	originalOmitted, originalExplicit := omitted.DeepCopy(), explicit.DeepCopy()

	t.Log("Verify equal rendered workloads and worker hashes without mutating either input")
	omittedRendered, err := GenerateGrovePodCliqueSet(context.Background(), omitted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)
	explicitRendered, err := GenerateGrovePodCliqueSet(context.Background(), explicit, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)
	require.Equal(t, omittedRendered.Spec, explicitRendered.Spec)
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, omitted), mustComputeBetaDGDWorkersSpecHash(t, explicit))
	assert.Equal(t, originalOmitted, omitted)
	assert.Equal(t, originalExplicit, explicit)

	t.Log("Keep custom paths and PVC identity in the worker hash")
	base := betaDGDWithRuntimeVersion(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0", "")
	base.Spec.BackendFramework = string(BackendFrameworkVLLM)
	base.Spec.Components[0].CompilationCache = &v1beta1.CompilationCacheConfig{PVCName: "compilation-cache"}
	baseHash := mustComputeBetaDGDWorkersSpecHash(t, base)
	for _, cache := range []v1beta1.CompilationCacheConfig{
		{PVCName: "compilation-cache", MountPath: "/custom/cache"},
		{PVCName: "other-cache"},
	} {
		changed := base.DeepCopy()
		changed.Spec.Components[0].CompilationCache = &cache
		assert.NotEqual(t, baseHash, mustComputeBetaDGDWorkersSpecHash(t, changed), "cache: %+v", cache)
	}

	t.Log("Preserve explicit paths for a backend without a default cache path")
	dcd := &v1beta1.DynamoComponentDeployment{}
	dcd.Spec.BackendFramework = string(BackendFrameworkSGLang)
	dcd.Spec.CompilationCache = &v1beta1.CompilationCacheConfig{
		PVCName: "compilation-cache", MountPath: commonconsts.DefaultVLLMCacheMountPoint,
	}
	normalized := workerHashSpec(dcd)
	assert.Equal(t, commonconsts.DefaultVLLMCacheMountPoint, normalized.CompilationCache.MountPath)
}

// TestComputeBetaDGDWorkersSpecHash_NativeEngineKeepsLegacyHash pins the worker
// hashes that release/1.6.0 (240b7d359f) computed for a native-sidecar worker
// launching vllm-rs directly. Detecting that command would move the hash and roll
// the workload on an operator-only upgrade (#17543).
func TestComputeBetaDGDWorkersSpecHash_NativeEngineKeepsLegacyHash(t *testing.T) {
	nativeEngine := func(withCache bool, explicitBackend string) *v1beta1.DynamoGraphDeployment {
		always := corev1.ContainerRestartPolicyAlways
		component := v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "worker",
			ComponentType: v1beta1.ComponentTypeWorker,
			Replicas:      new(int32(1)),
			PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				InitContainers: []corev1.Container{{
					Name:          commonconsts.RuntimeContainerName,
					Image:         "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0",
					RestartPolicy: &always,
				}},
				Containers: []corev1.Container{{
					Name:    commonconsts.MainContainerName,
					Image:   "vllm/vllm-rs:0.3.0",
					Command: []string{"/usr/local/bin/vllm-rs"},
					Args:    []string{"--model", "Qwen/Qwen3-0.6B", "--port", "8000"},
				}},
			}},
		}
		if withCache {
			component.CompilationCache = &v1beta1.CompilationCacheConfig{PVCName: "compile-cache", MountPath: "/root/.cache/vllm"}
		}
		return &v1beta1.DynamoGraphDeployment{
			Name: "qwen", Namespace: "demo",
			Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0"},
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: explicitBackend,
				Components:       []v1beta1.DynamoComponentDeploymentSharedSpec{component},
			},
		}
	}

	t.Log("Match the hashes release/1.6.0 computed without and with a compilation cache")
	assert.Equal(t, "8312f8aa", mustComputeBetaDGDWorkersSpecHash(t, nativeEngine(false, "")))
	assert.Equal(t, "66eaf1eb", mustComputeBetaDGDWorkersSpecHash(t, nativeEngine(true, "")))

	t.Log("Match the hash release/1.6.0 computed with an explicit vLLM backend")
	assert.Equal(t, "4a915483", mustComputeBetaDGDWorkersSpecHash(t, nativeEngine(true, "vllm")))
}

// An opted-in spec.backendFramework change relies on the ordinary worker
// rollout: new worker DCDs for the new generation and an untouched frontend.
func TestComputeBetaDGDWorkersSpecHash_BackendFrameworkChangeCreatesRollout(t *testing.T) {
	t.Log("Build a graph whose backend framework comes only from spec.backendFramework")
	current := betaDGD(t, baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
		"frontend": {ComponentType: commonconsts.ComponentTypeFrontend},
		"worker":   {ComponentType: commonconsts.ComponentTypeWorker},
	}))
	current.Spec.BackendFramework = string(BackendFrameworkVLLM)
	currentHash := mustComputeBetaDGDWorkersSpecHash(t, current)

	t.Log("The opt-in annotation alone does not create a worker generation")
	optedIn := current.DeepCopy()
	if optedIn.Annotations == nil {
		optedIn.Annotations = map[string]string{}
	}
	optedIn.Annotations[commonconsts.KubeAnnotationEnableBackendFrameworkChange] = commonconsts.KubeLabelValueTrue
	assert.Equal(t, currentHash, mustComputeBetaDGDWorkersSpecHash(t, optedIn))

	t.Log("A backend framework change creates a worker generation")
	changed := optedIn.DeepCopy()
	changed.Spec.BackendFramework = string(BackendFrameworkSGLang)
	changedHash := mustComputeBetaDGDWorkersSpecHash(t, changed)
	require.NotEqual(t, currentHash, changedHash)

	t.Log("Setting the field to the framework the launcher already selects does not create a worker generation")
	inferred := current.DeepCopy()
	inferred.Spec.BackendFramework = ""
	inferred.GetComponentByName("worker").PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
		Name:    commonconsts.MainContainerName,
		Command: []string{"python3", "-m", "dynamo.vllm"},
	}}}}
	explicit := inferred.DeepCopy()
	explicit.Spec.BackendFramework = string(BackendFrameworkVLLM)
	assert.Equal(t, mustComputeBetaDGDWorkersSpecHash(t, inferred), mustComputeBetaDGDWorkersSpecHash(t, explicit))

	t.Log("Generate the DCDs of both generations")
	currentDCDs, err := GenerateDynamoComponentsDeployments(current, nil, nil, RollingUpdateContext{NewWorkerHash: currentHash})
	require.NoError(t, err)
	changedDCDs, err := GenerateDynamoComponentsDeployments(changed, nil, nil, RollingUpdateContext{NewWorkerHash: changedHash})
	require.NoError(t, err)

	t.Log("The new generation's worker DCD is a new object that carries the new framework")
	assert.NotEqual(t, currentDCDs["worker"].Name, changedDCDs["worker"].Name)
	assert.Equal(t, string(BackendFrameworkSGLang), changedDCDs["worker"].Spec.BackendFramework)

	t.Log("The frontend DCD keeps its name, and differs only in the framework the reconciler preserves")
	assert.Equal(t, currentDCDs["frontend"].Name, changedDCDs["frontend"].Name)
	changedFrontend := changedDCDs["frontend"].DeepCopy()
	changedFrontend.Spec.BackendFramework = currentDCDs["frontend"].Spec.BackendFramework
	assert.Equal(t, currentDCDs["frontend"].Spec, changedFrontend.Spec)
}
