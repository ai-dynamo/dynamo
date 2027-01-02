/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dynamo

import (
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	controllercommon "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestResolveGPUShapeSeparatesEngineWidthFromReplicaCost(t *testing.T) {
	tests := []struct {
		name               string
		sidecarGPU         string
		wantGPUsPerEngine  int64
		wantGPUsPerReplica int64
	}{
		{
			name:               "zero-GPU sidecars preserve the original multinode shape",
			sidecarGPU:         "0",
			wantGPUsPerEngine:  8,
			wantGPUsPerReplica: 8,
		},
		{
			name:               "independent sidecar GPUs increase only replica cost",
			sidecarGPU:         "1",
			wantGPUsPerEngine:  8,
			wantGPUsPerReplica: 10,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a two-node engine with four GPUs and one sidecar per node")
			main := corev1.Container{
				Name: commonconsts.MainContainerName,
				Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
					corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("4"),
				}},
			}
			sidecar := corev1.Container{
				Name: "sidecar",
				Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
					corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse(tt.sidecarGPU),
				}},
			}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeDecode,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{main, sidecar},
				}},
			}
			leader := &corev1.PodSpec{Containers: []corev1.Container{main, sidecar}}
			worker := leader.DeepCopy()

			t.Log("Resolve per-engine width and the unique cost of one component replica")
			shape, err := ResolveGPUShape(
				t.Context(),
				nil,
				"default",
				component,
				[]PodSpecMultiplicity{
					{PodSpec: leader, Count: 1},
					{PodSpec: worker, Count: 1},
				},
			)
			require.NoError(t, err)
			require.NotNil(t, shape)
			assert.Equal(t, tt.wantGPUsPerEngine, shape.GPUsPerEngine)
			assert.Equal(t, tt.wantGPUsPerReplica, shape.GPUsPerReplica)
		})
	}
}

func TestResolveGPUShapeUsesRoleTemplatesForEngineWidth(t *testing.T) {
	leaderMain := gpuContainer(commonconsts.MainContainerName, "1")
	workerMain := corev1.Container{
		Name: commonconsts.MainContainerName,
		Resources: corev1.ResourceRequirements{
			Claims: []corev1.ResourceClaim{{Name: "gpu"}},
		},
	}
	workerPodSpec := corev1.PodSpec{
		ResourceClaims: []corev1.PodResourceClaim{{
			Name:                      "gpu",
			ResourceClaimTemplateName: new("worker-gpu"),
		}},
		Containers: []corev1.Container{workerMain},
	}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "decode",
		ComponentType: v1beta1.ComponentTypeDecode,
		Multinode:     &v1beta1.MultinodeSpec{NodeCount: 3},
		Roles: []v1beta1.ComponentRoleSpec{
			{
				Name:        v1beta1.ComponentRoleLeader,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{leaderMain}}},
			},
			{
				Name:        v1beta1.ComponentRoleWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: workerPodSpec},
			},
		},
	}
	template := &resourcev1.ResourceClaimTemplate{
		Name: "worker-gpu", Namespace: "default",
		Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{
			Devices: resourcev1.DeviceClaim{Requests: []resourcev1.DeviceRequest{{
				Name: "gpu",
				Exactly: &resourcev1.ExactDeviceRequest{
					DeviceClassName: "gpu.nvidia.com",
					AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
					Count:           4,
				},
			}}},
		}},
	}
	scheme := runtime.NewScheme()
	require.NoError(t, resourcev1.AddToScheme(scheme))
	reader := fake.NewClientBuilder().WithScheme(scheme).WithObjects(
		template,
		&resourcev1.DeviceClass{Name: "gpu.nvidia.com"},
	).Build()

	shape, err := ResolveGPUShape(t.Context(), reader, "default", component, []PodSpecMultiplicity{
		{PodSpec: component.Roles[0].PodTemplate.Spec.DeepCopy(), Count: 1},
		{PodSpec: component.Roles[1].PodTemplate.Spec.DeepCopy(), Count: 2},
	})
	require.NoError(t, err)
	assert.Equal(t, &GPUShape{GPUsPerEngine: 9, GPUsPerReplica: 9}, shape)
}

func TestResolveGPUShapeUsesEffectiveInitPeakForReplicaCost(t *testing.T) {
	restartAlways := corev1.ContainerRestartPolicyAlways
	main := gpuContainer(commonconsts.MainContainerName, "4")
	nativeSidecar := gpuContainer("native-sidecar", "1")
	nativeSidecar.RestartPolicy = &restartAlways
	oneShotInit := gpuContainer("one-shot-init", "8")
	podSpec := corev1.PodSpec{
		Containers:     []corev1.Container{main},
		InitContainers: []corev1.Container{nativeSidecar, oneShotInit},
	}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		ComponentType: v1beta1.ComponentTypeDecode,
		Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
		PodTemplate:   &corev1.PodTemplateSpec{Spec: podSpec},
	}

	shape, err := ResolveGPUShape(
		t.Context(),
		nil,
		"default",
		component,
		[]PodSpecMultiplicity{
			{PodSpec: podSpec.DeepCopy(), Count: 1},
			{PodSpec: podSpec.DeepCopy(), Count: 1},
		},
	)
	require.NoError(t, err)
	assert.Equal(t, &GPUShape{GPUsPerEngine: 8, GPUsPerReplica: 18}, shape)
}

func TestResolveGroveGPUShapesIncludesUntypedAndMultinodeComponents(t *testing.T) {
	for _, sidecarGPU := range []string{"0", "1"} {
		t.Run("sidecar GPU "+sidecarGPU, func(t *testing.T) {
			untypedMain := gpuContainer(commonconsts.MainContainerName, "2")
			multinodeMain := gpuContainer(commonconsts.MainContainerName, "4")
			sidecar := gpuContainer("sidecar", sidecarGPU)
			dgd := &v1beta1.DynamoGraphDeployment{
				Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{
						ComponentName: "custom",
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{untypedMain},
						}},
					},
					{
						ComponentName: "decode",
						ComponentType: v1beta1.ComponentTypeDecode,
						Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{multinodeMain, sidecar},
						}},
					},
				}},
			}
			pcs := &grovev1alpha1.PodCliqueSet{Spec: grovev1alpha1.PodCliqueSetSpec{
				Template: grovev1alpha1.PodCliqueSetTemplateSpec{Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
					groveClique("custom", "custom", []corev1.Container{untypedMain}),
					groveClique("decode-ldr", "decode", []corev1.Container{multinodeMain, sidecar}),
					groveClique("decode-wkr", "decode", []corev1.Container{multinodeMain, sidecar}),
				}},
			}}

			shapes, err := ResolveGroveGPUShapes(t.Context(), nil, dgd, nil, pcs)
			require.NoError(t, err)
			assert.Equal(t, GPUShape{GPUsPerEngine: 2, GPUsPerReplica: 2}, shapes["custom"])
			wantReplica := int64(8)
			if sidecarGPU == "1" {
				wantReplica = 10
			}
			assert.Equal(t, GPUShape{GPUsPerEngine: 8, GPUsPerReplica: wantReplica}, shapes["decode"])
		})
	}
}

func TestResolveGroveGPUShapesPublishesExplicitZero(t *testing.T) {
	podSpec := corev1.PodSpec{
		ResourceClaims: []corev1.PodResourceClaim{{
			Name:                      "rdma",
			ResourceClaimTemplateName: new("frontend-rdma"),
		}},
		Containers: []corev1.Container{{
			Name: commonconsts.MainContainerName,
			Resources: corev1.ResourceRequirements{
				Claims: []corev1.ResourceClaim{{Name: "rdma"}},
			},
		}},
	}
	dgd := &v1beta1.DynamoGraphDeployment{
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
			ComponentName: "frontend",
			PodTemplate:   &corev1.PodTemplateSpec{Spec: podSpec},
		}}},
	}
	pcs := &grovev1alpha1.PodCliqueSet{Spec: grovev1alpha1.PodCliqueSetSpec{
		Template: grovev1alpha1.PodCliqueSetTemplateSpec{Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
			{
				Name:   "frontend",
				Labels: map[string]string{commonconsts.KubeLabelDynamoComponent: "frontend"},
				Spec:   grovev1alpha1.PodCliqueSpec{PodSpec: podSpec},
			},
		}},
	}}
	template := &resourcev1.ResourceClaimTemplate{
		Name: "frontend-rdma", Namespace: "default",
		Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{
			Devices: resourcev1.DeviceClaim{Requests: []resourcev1.DeviceRequest{{
				Name: "nic",
				Exactly: &resourcev1.ExactDeviceRequest{
					DeviceClassName: "rdma-nic.example.com",
					AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
					Count:           1,
				},
			}}},
		}},
	}
	deviceClass := &resourcev1.DeviceClass{
		Name: "rdma-nic.example.com",
		Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{
			CEL: &resourcev1.CELDeviceSelector{Expression: `device.driver == "dra.net.example.com"`},
		}}},
	}
	scheme := runtime.NewScheme()
	require.NoError(t, resourcev1.AddToScheme(scheme))
	reader := fake.NewClientBuilder().WithScheme(scheme).WithObjects(template, deviceClass).Build()

	shapes, err := ResolveGroveGPUShapes(t.Context(), reader, dgd, nil, pcs)
	require.NoError(t, err)
	assert.Equal(t, GPUShape{}, shapes["frontend"])
}

func TestResolveGPUShapeDeduplicatesConcreteClaimAcrossNodes(t *testing.T) {
	main := corev1.Container{
		Name: commonconsts.MainContainerName,
		Resources: corev1.ResourceRequirements{
			Claims: []corev1.ResourceClaim{{Name: "gpu"}},
		},
	}
	podSpec := corev1.PodSpec{
		ResourceClaims: []corev1.PodResourceClaim{{
			Name:              "gpu",
			ResourceClaimName: new("shared-gpu"),
		}},
		Containers: []corev1.Container{main},
	}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "decode",
		ComponentType: v1beta1.ComponentTypeDecode,
		Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
		PodTemplate:   &corev1.PodTemplateSpec{Spec: podSpec},
	}
	claim := &resourcev1.ResourceClaim{
		Name: "shared-gpu", Namespace: "default",
		Spec: resourcev1.ResourceClaimSpec{Devices: resourcev1.DeviceClaim{
			Requests: []resourcev1.DeviceRequest{{
				Name: "gpu",
				Exactly: &resourcev1.ExactDeviceRequest{
					DeviceClassName: "gpu.nvidia.com",
					AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
					Count:           2,
				},
			}},
		}},
	}
	scheme := runtime.NewScheme()
	require.NoError(t, resourcev1.AddToScheme(scheme))
	reader := fake.NewClientBuilder().WithScheme(scheme).WithObjects(
		claim,
		&resourcev1.DeviceClass{Name: "gpu.nvidia.com"},
	).Build()

	shape, err := ResolveGPUShape(t.Context(), reader, "default", component, []PodSpecMultiplicity{
		{PodSpec: podSpec.DeepCopy(), Count: 1},
		{PodSpec: podSpec.DeepCopy(), Count: 1},
	})
	require.NoError(t, err)
	assert.Equal(t, &GPUShape{GPUsPerEngine: 2, GPUsPerReplica: 2}, shape)

	t.Log("Omit the shape when a rendered Pod combines the shared GPU claim with Ascend")
	mixed := podSpec.DeepCopy()
	mixed.Containers[0].Resources.Limits = corev1.ResourceList{"huawei.com/Ascend910": resource.MustParse("1")}
	shape, err = ResolveGPUShape(t.Context(), reader, "default", component, []PodSpecMultiplicity{{PodSpec: mixed, Count: 2}})
	require.NoError(t, err)
	assert.Nil(t, shape)
}

func TestResolveGroveGPUShapesCountsInterPodSharedGPUsOnce(t *testing.T) {
	for _, tt := range []struct {
		name        string
		sidecarGPU  string
		wantReplica int64
	}{
		{name: "zero-GPU sidecar preserves engine allocation", sidecarGPU: "0", wantReplica: 8},
		{name: "provider-cloned GPU sidecar increases replica cost", sidecarGPU: "1", wantReplica: 12},
	} {
		t.Run(tt.name, func(t *testing.T) {
			main := gpuContainer(commonconsts.MainContainerName, "4")
			sidecar := gpuContainer("sidecar", tt.sidecarGPU)
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "graph", Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "decode",
						ComponentType: v1beta1.ComponentTypeDecode,
						Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{main, sidecar},
						}},
						Experimental: &v1beta1.ExperimentalSpec{GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{
							Mode: v1beta1.GMSModeInterPod,
						}},
					}},
				},
			}
			pcs, err := GenerateGrovePodCliqueSet(
				t.Context(),
				dgd, nil,
				&configv1alpha1.OperatorConfiguration{
					Discovery: configv1alpha1.DiscoveryConfiguration{Backend: "kubernetes"},
					Infrastructure: configv1alpha1.InfrastructureConfiguration{
						ETCDAddress: "etcd-address",
						NATSAddress: "nats-address",
					},
				},
				&controllercommon.RuntimeConfig{Gate: features.Gates{DRA: true}},
				nil,
				nil,
				nil,
				nil,
				false,
				nil,
			)
			require.NoError(t, err)

			shapes, err := ResolveGroveGPUShapes(t.Context(), nil, dgd, nil, pcs)
			require.NoError(t, err)
			assert.Equal(t, GPUShape{GPUsPerEngine: 8, GPUsPerReplica: tt.wantReplica}, shapes["decode"])
		})
	}
}

func gpuContainer(name, gpuCount string) corev1.Container {
	return corev1.Container{
		Name: name,
		Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
			corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse(gpuCount),
		}},
	}
}

func groveClique(name, component string, containers []corev1.Container) *grovev1alpha1.PodCliqueTemplateSpec {
	return &grovev1alpha1.PodCliqueTemplateSpec{
		Name: name,
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent: component,
		},
		Spec: grovev1alpha1.PodCliqueSpec{
			PodSpec: corev1.PodSpec{Containers: containers},
		},
	}
}

func TestResolveGPUShapeAscend(t *testing.T) {
	const npu corev1.ResourceName = "huawei.com/Ascend910"
	for _, tt := range []struct {
		name    string
		main    corev1.ResourceRequirements
		sidecar corev1.ResourceName
		init    string
		want    *GPUShape
		wantErr string
	}{
		{name: "two nodes with a sidecar", main: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{npu: resource.MustParse("4")},
			Limits:   corev1.ResourceList{npu: resource.MustParse("4")},
		}, sidecar: npu, init: "2", want: &GPUShape{GPUsPerEngine: 8, GPUsPerReplica: 10}},
		{name: "request only with a larger init peak", main: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{npu: resource.MustParse("2")},
		}, sidecar: npu, init: "6", want: &GPUShape{GPUsPerEngine: 4, GPUsPerReplica: 12}},
		{name: "limit only", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("4")},
		}, sidecar: npu, init: "0", want: &GPUShape{GPUsPerEngine: 8, GPUsPerReplica: 10}},
		{name: "equivalent integer quantities", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("4000m")},
		}, sidecar: npu, init: "6.0", want: &GPUShape{GPUsPerEngine: 8, GPUsPerReplica: 12}},
		{name: "negative Ascend resource", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("-1")},
		}, sidecar: npu, init: "0", wantErr: "non-negative integer"},
		{name: "generic NPU sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("4")},
		}, sidecar: "huawei.com/npu", init: "0", want: nil},
		{name: "different Ascend sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("4")},
		}, sidecar: "huawei.com/Ascend310P", init: "0", want: nil},
		{name: "different Ascend init below application peak", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{"huawei.com/Ascend310P": resource.MustParse("4")},
		}, sidecar: "huawei.com/Ascend310P", init: "1", want: nil},
		{name: "different Ascend keys in one container", main: corev1.ResourceRequirements{
			Limits:   corev1.ResourceList{npu: resource.MustParse("1")},
			Requests: corev1.ResourceList{"huawei.com/ascend-1980": resource.MustParse("1")},
		}, sidecar: npu, init: "0", want: nil},
		{name: "mixed GPU sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("1")},
		}, sidecar: commonconsts.KubeResourceGPUNvidia, init: "0", want: nil},
		{name: "shared GPU sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("1")},
		}, sidecar: "nvidia.com/gpu.shared", init: "0", want: nil},
		{name: "AMD partition sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("1")},
		}, sidecar: "amd.com/cpx_nps4", init: "0", want: nil},
		{name: "AMD product sidecar", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("1")},
		}, sidecar: "amd.com/gpu-mi210", init: "0", want: nil},
		{name: "shared GPU without Ascend keeps existing GPU counts", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{commonconsts.KubeResourceGPUNvidia: resource.MustParse("1")},
		}, sidecar: "nvidia.com/gpu.shared", init: "0", want: &GPUShape{GPUsPerEngine: 2, GPUsPerReplica: 2}},
		{name: "mixed devices with invalid init quantity", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("1")},
		}, sidecar: commonconsts.KubeResourceGPUNvidia, init: "500m", wantErr: "non-negative integer"},
		{name: "fractional Ascend resource", main: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{npu: resource.MustParse("500m")},
		}, sidecar: npu, init: "0", wantErr: "non-negative integer"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a two-node worker with an independent sidecar and an init phase")
			spec := corev1.PodSpec{
				Containers: []corev1.Container{
					{Name: commonconsts.MainContainerName, Resources: tt.main},
					{Name: "sidecar", Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{tt.sidecar: resource.MustParse("1")}}},
				},
				InitContainers: []corev1.Container{
					{Name: "init", Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{npu: resource.MustParse(tt.init)}}},
				},
			}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeDecode,
				Multinode:   &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{Spec: spec},
			}
			original := spec.DeepCopy()

			t.Log("Resolve the optional shape without changing the Pod template")
			shape, err := ResolveGPUShape(t.Context(), nil, "default", component, []PodSpecMultiplicity{{PodSpec: &spec, Count: 2}})
			assert.Equal(t, *original, spec)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, shape)
		})
	}
}

func TestResolveGPUShapeAscendResources(t *testing.T) {
	for _, tt := range []struct {
		resource  corev1.ResourceName
		supported bool
	}{
		{"huawei.com/Ascend310", true},
		{"huawei.com/Ascend310P", true},
		{"huawei.com/Ascend910", true},
		{"huawei.com/Ascend910A5", true},
		{"huawei.com/Ascend910B4-1", true},
		{"huawei.com/Ascend950DT", true},
		{"huawei.com/Ascend960", true},
		{"huawei.com/ascend-310", true},
		{"huawei.com/ascend-1980", true},
		{"huawei.com/Ascend", false},
		{"huawei.com/Ascend910-4c", false},
		{"huawei.com/Ascend910B4-1-memory", false},
		{"huawei.com/Ascend910B4-1-core", false},
		{"huawei.com/Ascend310P.shared", false},
		{"huawei.com/ascend-1980-vnpu", false},
		{"huawei.com/npu-core", false},
		{"huawei.com/npu", false},
	} {
		t.Run(string(tt.resource), func(t *testing.T) {
			t.Log("Use the same model in the engine, rendered Pods and native sidecar")
			main := corev1.Container{Name: commonconsts.MainContainerName, Resources: corev1.ResourceRequirements{
				Limits: corev1.ResourceList{tt.resource: resource.MustParse("4"), "rdma.example.com/hca": resource.MustParse("1")},
			}}
			spec := corev1.PodSpec{Containers: []corev1.Container{main}}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: &corev1.PodTemplateSpec{Spec: spec}}
			rendered := spec.DeepCopy()
			rendered.InitContainers = []corev1.Container{{
				Name: "sidecar", RestartPolicy: new(corev1.ContainerRestartPolicyAlways),
				Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{tt.resource: resource.MustParse("1")}},
			}}

			t.Log("Publish whole-device counts only for supported scalar names")
			pods := []PodSpecMultiplicity{{PodSpec: rendered, Count: 1}}
			shape, err := ResolveGPUShape(t.Context(), nil, "default", component, pods)
			require.NoError(t, err)
			if !tt.supported {
				assert.Nil(t, shape)
				return
			}
			assert.Equal(t, &GPUShape{GPUsPerEngine: 4, GPUsPerReplica: 5}, shape)
		})
	}
}

func TestResolveGPUShapeRejectsAscendResourceDrift(t *testing.T) {
	t.Log("Render a different model with the same numeric cost")
	main := corev1.Container{Name: commonconsts.MainContainerName, Resources: corev1.ResourceRequirements{
		Limits: corev1.ResourceList{"huawei.com/Ascend910": resource.MustParse("4")},
	}}
	spec := corev1.PodSpec{Containers: []corev1.Container{main}}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: &corev1.PodTemplateSpec{Spec: spec}}
	rendered := spec.DeepCopy()
	rendered.Containers[0].Resources.Limits = corev1.ResourceList{"huawei.com/ascend-1980": resource.MustParse("4")}

	t.Log("Omit the shape when a whole-device key is paired with a virtual memory allocation")
	partition := spec.DeepCopy()
	partition.Containers[0].Resources.Limits = corev1.ResourceList{
		"huawei.com/Ascend910B4-1":        resource.MustParse("1"),
		"huawei.com/Ascend910B4-1-memory": resource.MustParse("2048"),
	}
	shared := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: &corev1.PodTemplateSpec{Spec: *partition}}
	shape, err := ResolveGPUShape(t.Context(), nil, "default", shared, []PodSpecMultiplicity{{PodSpec: partition, Count: 1}})
	require.NoError(t, err)
	assert.Nil(t, shape)

	t.Log("Omit MindCluster software partitions even when the resource key stays the same")
	soft := component.DeepCopy()
	soft.PodTemplate.Labels = map[string]string{"huawei.com/scheduler.softShareDev.policy": "fixed-share"}
	shape, err = ResolveGPUShape(t.Context(), nil, "default", soft, []PodSpecMultiplicity{{PodSpec: &spec, Count: 1}})
	require.NoError(t, err)
	assert.Nil(t, shape)

	t.Log("Omit mismatches between views and across rendered Pods")
	pods := []PodSpecMultiplicity{{PodSpec: rendered, Count: 1}, {PodSpec: &spec, Count: 1}}
	for i := 1; i <= len(pods); i++ {
		shape, err := ResolveGPUShape(t.Context(), nil, "default", component, pods[:i])
		require.NoError(t, err)
		assert.Nil(t, shape)
	}
}

func TestResolveGPUShapeAscendSharingMetadata(t *testing.T) {
	t.Log("Keep the scalar request identical across whole and shared Ascend Pods")
	main := corev1.Container{Name: commonconsts.MainContainerName, Resources: corev1.ResourceRequirements{
		Limits: corev1.ResourceList{"huawei.com/Ascend910": resource.MustParse("1")},
	}}
	spec := corev1.PodSpec{Containers: []corev1.Container{main}}
	for _, tc := range []struct {
		key, value string
		shared     bool
	}{
		{"huawei.com/scheduler.softShareDev.aicoreQuota", "50", true},
		{"huawei.com/scheduler.softShareDev.hbmQuota", "16384", true},
		{"huawei.com/schedule_policy", "chip1-softShareDev", true},
		{"huawei.com/schedule_policy", "chip8-node8-sp", false},
		{"huawei.com/vnpu-mode", "hami-core", true},
		{"huawei.com/vnpu-mode", "enpu", true},
		{"huawei.com/vnpu-mode", "vcann-rt", true},
		{"huawei.com/enpu-policy", "elastic", true},
		{"huawei.com/vnpu-mode", "template", false},
	} {
		t.Run(tc.key+"="+tc.value, func(t *testing.T) {
			t.Log("Check annotations on a component template")
			template := &corev1.PodTemplateSpec{Spec: spec}
			template.Annotations = map[string]string{tc.key: tc.value}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: template}
			pods := []PodSpecMultiplicity{{PodSpec: &spec, Count: 1}}
			shape, err := ResolveGPUShape(t.Context(), nil, "default", component, pods)
			require.NoError(t, err)
			if tc.shared {
				assert.Nil(t, shape)
			} else {
				assert.Equal(t, &GPUShape{GPUsPerEngine: 1, GPUsPerReplica: 1}, shape)
			}
		})
	}
}

func TestResolveGPUShapeAscendRenderedSharing(t *testing.T) {
	t.Log("Render a graph-level annotation onto an otherwise exclusive worker")
	main := corev1.Container{Name: commonconsts.MainContainerName, Resources: corev1.ResourceRequirements{
		Limits: corev1.ResourceList{"huawei.com/Ascend910": resource.MustParse("1")},
	}}
	template := &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{main}}}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: template}
	rendered := template.DeepCopy()
	rendered.Annotations = map[string]string{"huawei.com/scheduler.softShareDev.policy": "fixed-share"}

	t.Log("Omit both counts when only the rendered workload declares sharing")
	pods := []PodSpecMultiplicity{RenderedPods(rendered, 1)}
	shape, err := ResolveGPUShape(t.Context(), nil, "default", component, pods)
	require.NoError(t, err)
	assert.Nil(t, shape)
}

func TestResolveGroveGPUShapesOmitsOnlyMixedComponents(t *testing.T) {
	t.Log("Render an Ascend sidecar alongside a GPU worker and a separate GPU-only worker")
	main := gpuContainer(commonconsts.MainContainerName, "2")
	sidecar := corev1.Container{
		Name: "sidecar",
		Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
			"huawei.com/Ascend910": resource.MustParse("1"),
		}},
	}
	template := &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{main}}}
	dgd := &v1beta1.DynamoGraphDeployment{
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "mixed", PodTemplate: template},
			{ComponentName: "gpu", PodTemplate: template},
		}},
	}
	pcs := &grovev1alpha1.PodCliqueSet{Spec: grovev1alpha1.PodCliqueSetSpec{
		Template: grovev1alpha1.PodCliqueSetTemplateSpec{Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
			groveClique("mixed", "mixed", []corev1.Container{main, sidecar}),
			groveClique("gpu", "gpu", []corev1.Container{main}),
		}},
	}}

	t.Log("Keep the other worker's counts available without publishing zero for the mixed worker")
	shapes, err := ResolveGroveGPUShapes(t.Context(), nil, dgd, nil, pcs)
	require.NoError(t, err)
	assert.NotContains(t, shapes, "mixed")
	assert.Equal(t, GPUShape{GPUsPerEngine: 2, GPUsPerReplica: 2}, shapes["gpu"])
}
