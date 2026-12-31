// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"testing"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestLPXStatusUsesOneCurrentChild(t *testing.T) {
	const stale = "stale"
	for _, scenario := range []string{"ready", "no-download", stale, "retiring", "failure"} {
		t.Run(scenario, func(t *testing.T) {
			t.Log("Create three independent components under one child; the third serves through an agent runtime sidecar")
			source := newLPXHandoffSource(t, "node-local-v2-hybrid")
			other := newLPXHandoffSource(t, "node-local-v2-lpu-only").Spec.Components[0]
			other.ComponentName = "other"
			third := *other.DeepCopy()
			third.ComponentName = "third"
			third.Roles = []v1beta1.ComponentRoleSpec{*third.ComponentRole(v1beta1.ComponentRoleLPXAgent)}
			third.Roles[0].PodTemplate.Spec.InitContainers = []corev1.Container{
				{Name: consts.RuntimeContainerName, Image: "sidecar", RestartPolicy: new(corev1.ContainerRestartPolicyAlways)},
			}
			source.Spec.Components = append(source.Spec.Components, other, third)
			kube := fake.NewClientBuilder().WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).WithObjects(source).Build()
			child, err := (&dgdLPXHandoff{client: kube}).Reconcile(t.Context(), source)
			require.NoError(t, err)
			children := &v1alpha1.LPXGraphDeploymentList{}
			require.NoError(t, kube.List(t.Context(), children))
			require.Len(t, children.Items, 1)
			child.Generation = 2

			t.Log("Record one download result for all builds and independent component replica counts")
			checkedAt := metav1.Unix(1, 0)
			child.Status = v1alpha1.LPXGraphDeploymentStatus{
				ObservedGeneration: 2,
				ModelDownload: &v1alpha1.ModelDownloadStatus{
					Builds: []string{"gs://models/first", "gs://models/second"}, LastCheckedAt: &checkedAt,
				},
				Components: map[string]v1alpha1.LPXComponentStatus{},
				Conditions: []metav1.Condition{{Type: "Ready", Status: metav1.ConditionTrue, ObservedGeneration: 2}},
			}
			for i, component := range source.Spec.Components {
				replicas := int32(i + 1)
				child.Status.Components[component.ComponentName] = v1alpha1.LPXComponentStatus{
					Replicas: replicas, UpdatedReplicas: replicas, ReadyReplicas: new(replicas),
					AvailableReplicas: new(replicas), ScheduledReplicas: new(replicas),
					Conditions: []metav1.Condition{{Type: v1alpha1.LPXReadyCondition, Status: metav1.ConditionTrue, ObservedGeneration: child.Generation}},
				}
			}

			t.Log("Gate the graph on the shared child's current lifecycle")
			want := v1beta1.DGDStateSuccessful
			switch scenario {
			case "no-download":
				child.Status.ModelDownload = nil
			case stale:
				child.Status.ObservedGeneration--
				want = v1beta1.DGDStatePending
			case "retiring":
				now := metav1.Now()
				child.DeletionTimestamp = &now
				want = v1beta1.DGDStatePending
			case "failure":
				child.Status.Conditions = []metav1.Condition{{Type: "Ready", Status: metav1.ConditionFalse, ObservedGeneration: 2, Reason: v1alpha1.LPXReadyReasonFailed}}
				want = v1beta1.DGDStateFailed
			}
			before := child.DeepCopy()
			result := mergeLPXChildStatus(source, child, ReconcileResult{State: v1beta1.DGDStateSuccessful})
			require.Equal(t, want, result.State)

			t.Log("Publish per-component replica diagnostics only for a current child")
			if scenario == "ready" || scenario == "failure" || scenario == "no-download" {
				require.Len(t, result.ComponentStatus, len(before.Status.Components))
				for name, component := range before.Status.Components {
					require.Equal(t, component.ComponentReplicaStatus, result.ComponentStatus[name])
				}
			} else {
				for _, component := range result.ComponentStatus {
					require.Zero(t, component.Replicas)
				}
				require.Equal(t, v1beta1.ComponentReplicaStatus{ComponentKind: v1beta1.ComponentKindPodCliqueScalingGroup}, result.ComponentStatus["third"])
			}
			require.Equal(t, before, child)
		})
	}
}

func TestLPXStatusKindFollowsWorkloadOwnership(t *testing.T) {
	t.Log("Author two LPX components with no conductor role and no runtime sidecar")
	source := newLPXHandoffSource(t, "node-local-v2-lpu-only")
	first := source.GetComponentByName("lpx")
	first.Roles = []v1beta1.ComponentRoleSpec{*first.ComponentRole(v1beta1.ComponentRoleLPXAgent)}
	first.Roles[0].PodTemplate.Spec.InitContainers = nil
	second := *first.DeepCopy()
	second.ComponentName = "second"
	source.Spec.Components = append(source.Spec.Components, second)
	child := &v1alpha1.LPXGraphDeployment{}

	t.Log("With no serving component, each one owns a scaling group")
	result := mergeLPXChildStatus(source, child, ReconcileResult{})
	require.Equal(t, v1beta1.ComponentKindPodCliqueScalingGroup, result.ComponentStatus["lpx"].ComponentKind)
	require.Equal(t, v1beta1.ComponentKindPodCliqueScalingGroup, result.ComponentStatus["second"].ComponentKind)

	t.Log("With one serving component, the other is one clique in the target's group")
	target := source.GetComponentByName("second")
	target.Roles[0].PodTemplate.Spec.InitContainers = []corev1.Container{
		{Name: consts.RuntimeContainerName, Image: "sidecar", RestartPolicy: new(corev1.ContainerRestartPolicyAlways)},
	}
	result = mergeLPXChildStatus(source, child, ReconcileResult{})
	require.Equal(t, v1beta1.ComponentKindPodClique, result.ComponentStatus["lpx"].ComponentKind)
	require.Equal(t, v1beta1.ComponentKindPodCliqueScalingGroup, result.ComponentStatus["second"].ComponentKind)
}
