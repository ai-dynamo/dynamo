/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package podcache

import (
	"testing"

	podcontract "github.com/ai-dynamo/snapshot/api/podcontract"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
)

func TestProjectConsumerContract(t *testing.T) {
	now := metav1.Now()
	mode := int32(0440)
	pod := &corev1.Pod{
		APIVersion: "v1", Kind: "Pod",
		Name:              "worker-0",
		Namespace:         "inference",
		UID:               types.UID("pod-uid"),
		ResourceVersion:   "42",
		Generation:        3,
		Labels:            map[string]string{"dynamo": "worker", "dcd": "old-worker"},
		Annotations:       map[string]string{"topology-label": "topology.kubernetes.io/zone"},
		OwnerReferences:   []metav1.OwnerReference{{Name: "worker", UID: types.UID("owner-uid"), Controller: new(true)}},
		Finalizers:        []string{"test.example/finalizer"},
		DeletionTimestamp: &now,
		ManagedFields:     []metav1.ManagedFieldsEntry{{Manager: "large-manager"}},
		Spec: corev1.PodSpec{
			NodeName:        "node-a",
			SchedulerName:   "lpx-scheduler",
			SchedulingGates: []corev1.PodSchedulingGate{{Name: "grove.io/podgang-pending-creation"}, {Name: "lpx.nvidia.com/fabric-pod-pending"}},
			ResourceClaims: []corev1.PodResourceClaim{{
				Name:              "lpu-partition",
				ResourceClaimName: new("lpu-partition-0"),
			}},
			RestartPolicy: corev1.RestartPolicyNever,
			Containers: []corev1.Container{{
				Name:    "main",
				Image:   "large-image",
				Command: []string{"python"},
				Args:    []string{"-m", "dynamo"},
				Env:     []corev1.EnvVar{{Name: "LARGE", Value: "discard-me"}},
				Resources: corev1.ResourceRequirements{
					Limits: corev1.ResourceList{
						corev1.ResourceMemory:        resourceQuantity("1Gi"),
						consts.KubeResourceGPUNvidia: resourceQuantity("4"),
					},
				},
				ReadinessProbe: &corev1.Probe{InitialDelaySeconds: 10},
			}},
			InitContainers: []corev1.Container{
				{
					Name:          "unrelated-init",
					Image:         "discard-me",
					RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
				},
				{
					Name:          gms.ServerContainerName,
					Image:         "large-init",
					RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
					Env:           []corev1.EnvVar{{Name: "LARGE", Value: "discard-me"}},
				},
			},
			Volumes: []corev1.Volume{
				{
					Name: "pod-labels",
					DownwardAPI: &corev1.DownwardAPIVolumeSource{
						DefaultMode: new(int32(0644)),
						Items: []corev1.DownwardAPIVolumeFile{
							{
								Path: "zone",
								FieldRef: &corev1.ObjectFieldSelector{
									APIVersion: "v1",
									FieldPath:  "metadata.labels['topology.kubernetes.io/zone']",
								},
								Mode: &mode,
							},
							{
								Path:             "resources",
								ResourceFieldRef: &corev1.ResourceFieldSelector{Resource: "limits.memory"},
							},
						},
					},
				},
				{Name: "discarded-secret", Secret: &corev1.SecretVolumeSource{SecretName: "large"}},
				{Name: "discarded-config", ConfigMap: &corev1.ConfigMapVolumeSource{Name: "config"}},
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			PodIP: "10.0.0.1",
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodScheduled, Status: corev1.ConditionTrue, Message: "discard-me"},
				{Type: corev1.PodReady, Status: corev1.ConditionTrue, Reason: "discard-me"},
				{
					Type:    corev1.PodConditionType(podcontract.RestoredCondition),
					Status:  corev1.ConditionFalse,
					Reason:  podcontract.RestoreReasonFailed,
					Message: "discard-me",
				},
				{Type: corev1.DisruptionTarget, Status: corev1.ConditionTrue, Reason: "EvictionByEvictionAPI", Message: "discard-me"},
			},
			ContainerStatuses: []corev1.ContainerStatus{
				{
					Name:         "profiler",
					Ready:        true,
					RestartCount: 7,
					Image:        "discard-me",
					State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{
						Reason: "ImagePullBackOff", Message: "pull failed",
					}},
				},
				{
					Name:         "worker",
					RestartCount: 2,
					State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
						ExitCode: 17, Signal: 9, Reason: "Error", Message: "worker failed", ContainerID: "discard-me",
					}},
					LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
						ExitCode: 1, Reason: "Error", Message: "discard-me", ContainerID: "discard-me",
					}},
				},
				{
					Name:  "main",
					State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: now}},
				},
			},
			InitContainerStatuses: []corev1.ContainerStatus{
				{
					Name:         "unrelated-init",
					RestartCount: 3,
					State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{
						Reason: "ErrImagePull", Message: "init pull failed",
					}},
				},
				{
					Name:         gms.ServerContainerName,
					RestartCount: 5,
					State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
						ExitCode: 1, Reason: "Error", Message: "GMS failed",
					}},
				},
			},
		},
	}
	wantMetadata := *pod.ObjectMeta.DeepCopy()
	wantMetadata.ManagedFields = nil

	got := Project(pod)

	t.Run("metadata supports topology checkpoint snapshot failover and Recreate", func(t *testing.T) {
		assert.Equal(t, wantMetadata, got.ObjectMeta)
	})
	t.Run("topology and snapshot retain node assignment and label field paths", func(t *testing.T) {
		assert.Equal(t, "node-a", got.Spec.NodeName)
		require.Len(t, got.Spec.Volumes, 1)
		require.Len(t, got.Spec.Volumes[0].DownwardAPI.Items, 1)
		assert.Equal(t, "metadata.labels['topology.kubernetes.io/zone']", got.Spec.Volumes[0].DownwardAPI.Items[0].FieldRef.FieldPath)
	})
	t.Run("model retains Ready identity command and arguments", func(t *testing.T) {
		require.Len(t, got.Spec.Containers, 1)
		assert.Equal(t, corev1.Container{
			Name: "main", Command: []string{"python"}, Args: []string{"-m", "dynamo"},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{consts.KubeResourceGPUNvidia: resourceQuantity("4")}},
		}, got.Spec.Containers[0])
	})
	t.Run("snapshot retains restore state", func(t *testing.T) {
		assert.Empty(t, got.Spec.SchedulerName)
		assert.Equal(t, []corev1.PodCondition{
			{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			{
				Type:   corev1.PodConditionType(podcontract.RestoredCondition),
				Status: corev1.ConditionFalse,
				Reason: podcontract.RestoreReasonFailed,
			},
		}, got.Status.Conditions)
	})
	t.Run("failover DGDR GMS replacement and Recreate retain status state", func(t *testing.T) {
		assert.Equal(t, corev1.PodRunning, got.Status.Phase)
		require.Len(t, got.Status.ContainerStatuses, 3)
		assert.Equal(t, "ImagePullBackOff", got.Status.ContainerStatuses[0].State.Waiting.Reason)
		assert.Equal(t, int32(17), got.Status.ContainerStatuses[1].State.Terminated.ExitCode)
		assert.Equal(t, "worker failed", got.Status.ContainerStatuses[1].State.Terminated.Message)
		require.Len(t, got.Status.InitContainerStatuses, 2)
		assert.Equal(t, "ErrImagePull", got.Status.InitContainerStatuses[0].State.Waiting.Reason)
		assert.Equal(t, "GMS failed", got.Status.InitContainerStatuses[1].State.Terminated.Message)
		assert.Equal(t, int32(5), got.Status.InitContainerStatuses[1].RestartCount)
	})
	t.Run("crash-loop detection retains restart counts and last exit", func(t *testing.T) {
		assert.Equal(t, int32(7), got.Status.ContainerStatuses[0].RestartCount)
		assert.Equal(t, int32(2), got.Status.ContainerStatuses[1].RestartCount)
		assert.Equal(t, corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
			ExitCode: 1, Reason: "Error",
		}}, got.Status.ContainerStatuses[1].LastTerminationState)
		assert.Nil(t, got.Status.ContainerStatuses[0].LastTerminationState.Terminated)
		assert.Equal(t, int32(3), got.Status.InitContainerStatuses[0].RestartCount)
	})
	t.Run("GMS replacement retains only native init-sidecar identity", func(t *testing.T) {
		assert.Equal(t, []corev1.Container{{
			Name:          gms.ServerContainerName,
			RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
		}}, got.Spec.InitContainers)
	})
	t.Run("LPX Cyborg placement retains the scheduling gates", func(t *testing.T) {
		assert.Equal(t, []corev1.PodSchedulingGate{
			{Name: "grove.io/podgang-pending-creation"}, {Name: "lpx.nvidia.com/fabric-pod-pending"},
		}, got.Spec.SchedulingGates)
	})
	t.Run("unused heavyweight fields are removed", func(t *testing.T) {
		assert.Nil(t, got.ManagedFields)
		assert.Empty(t, got.Spec.InitContainers[0].Image)
		assert.Empty(t, got.Spec.InitContainers[0].Env)
		assert.Empty(t, got.Spec.Containers[0].Image)
		assert.Empty(t, got.Spec.Containers[0].Env)
		assert.NotContains(t, got.Spec.Containers[0].Resources.Limits, corev1.ResourceMemory)
		assert.Empty(t, got.Spec.Containers[0].Resources.Requests)
		assert.Empty(t, got.Status.ContainerStatuses[0].Image)
		assert.Zero(t, got.Status.ContainerStatuses[1].State.Terminated.Signal)
		assert.Empty(t, got.Status.ContainerStatuses[1].State.Terminated.ContainerID)
		assert.Equal(t, &corev1.ContainerStateRunning{}, got.Status.ContainerStatuses[2].State.Running)
	})

	t.Run("Engine Group runtime retains addressing geometry and restart policy", func(t *testing.T) {
		t.Log("Preserve the small bootstrap and identity fields consumed by cached Engine Group observations")
		assert.Equal(t, "10.0.0.1", got.Status.PodIP)
		assert.Equal(t, corev1.RestartPolicyNever, got.Spec.RestartPolicy)
		assert.Equal(t, resourceQuantity("4"), got.Spec.Containers[0].Resources.Limits[consts.KubeResourceGPUNvidia])
		require.NotNil(t, got.Status.ContainerStatuses[2].State.Running)
	})

	first := got.DeepCopy()
	assert.Equal(t, first, Project(got), "projection must be idempotent")
}

func TestProjectRetainsAllocationReadinessAndRetentionGate(t *testing.T) {
	t.Log("keep launch-consumption readiness distinct from the gate closing a retired allocation")
	gate := corev1.PodConditionType(consts.EngineGroupRetainedReadinessGate)
	pod := &corev1.Pod{
		Spec: corev1.PodSpec{ReadinessGates: []corev1.PodReadinessGate{{ConditionType: gate}}},
		Status: corev1.PodStatus{Conditions: []corev1.PodCondition{
			{Type: corev1.PodScheduled, Status: corev1.ConditionTrue},
			{Type: corev1.ContainersReady, Status: corev1.ConditionTrue},
			{Type: gate, Status: corev1.ConditionFalse},
			{Type: corev1.PodReady, Status: corev1.ConditionFalse},
		}},
	}
	projected := Project(pod)
	require.Equal(t, []corev1.PodReadinessGate{{ConditionType: gate}}, projected.Spec.ReadinessGates)
	require.Equal(t, []corev1.PodCondition{
		{Type: corev1.ContainersReady, Status: corev1.ConditionTrue},
		{Type: gate, Status: corev1.ConditionFalse},
		{Type: corev1.PodReady, Status: corev1.ConditionFalse},
	}, projected.Status.Conditions)
}

func TestTransformLeavesOtherObjectsUnchanged(t *testing.T) {
	configMap := &corev1.ConfigMap{Name: "config"}
	got, err := Transform(configMap)
	require.NoError(t, err)
	assert.Same(t, configMap, got)
}

func TestProjectedPodSupportsNarrowMetadataPatch(t *testing.T) {
	before := Project(&corev1.Pod{
		Name:      "worker-0",
		Namespace: "inference",
		Labels:    map[string]string{"existing": "value"},
		Spec: corev1.PodSpec{
			NodeName: "node-a",
			Containers: []corev1.Container{{
				Name: "main",
			}},
		},
	})
	after := before.DeepCopy()
	after.Labels["topology.kubernetes.io/zone"] = "us-west-2a"

	patch, err := client.MergeFrom(before).Data(after)
	require.NoError(t, err)
	assert.JSONEq(t, `{
		"metadata": {
			"labels": {
				"topology.kubernetes.io/zone": "us-west-2a"
			}
		}
	}`, string(patch))
}

func TestConfigureAddsPodEntry(t *testing.T) {
	options := cache.Options{}
	require.NoError(t, Configure(&options))

	podEntries := 0
	for obj, byObject := range options.ByObject {
		if _, ok := obj.(*corev1.Pod); !ok {
			continue
		}
		podEntries++
		require.NotNil(t, byObject.Transform)
	}
	assert.Equal(t, 1, podEntries)
}

func TestConfigure(t *testing.T) {
	podKey := &corev1.Pod{}
	configMapKey := &corev1.ConfigMap{}
	namespaces := map[string]cache.Config{"inference": {}}
	options := cache.Options{
		DefaultNamespaces: namespaces,
		ByObject: map[client.Object]cache.ByObject{
			podKey:       {Namespaces: namespaces},
			configMapKey: {},
		},
	}

	require.NoError(t, Configure(&options))
	require.NoError(t, Configure(&options), "configuration must be idempotent")

	podEntries := 0
	for obj, byObject := range options.ByObject {
		if _, ok := obj.(*corev1.Pod); !ok {
			continue
		}
		podEntries++
		assert.Equal(t, namespaces, byObject.Namespaces)
		require.NotNil(t, byObject.Transform)
	}
	assert.Equal(t, 1, podEntries)
	_, configMapStillPresent := options.ByObject[configMapKey]
	assert.True(t, configMapStillPresent)
}

func TestConfigureRejectsDuplicatePodEntries(t *testing.T) {
	options := cache.Options{ByObject: map[client.Object]cache.ByObject{
		&corev1.Pod{}: {},
		&corev1.Pod{}: {},
	}}
	assert.ErrorContains(t, Configure(&options), "multiple Pod cache configurations")
}

func resourceQuantity(value string) resource.Quantity {
	return resource.MustParse(value)
}
