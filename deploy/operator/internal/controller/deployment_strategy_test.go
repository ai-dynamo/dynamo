/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	controller_common "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
)

func TestDeploymentStrategyFromAnnotations(t *testing.T) {
	tests := []struct {
		name        string
		annotations map[string]string
		want        common.DeploymentStrategy
	}{
		{
			name: "missing annotation defaults to RollingUpdate",
			want: common.DeploymentStrategyRollingUpdate,
		},
		{
			name: "explicit RollingUpdate",
			annotations: map[string]string{
				KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRollingUpdate),
			},
			want: common.DeploymentStrategyRollingUpdate,
		},
		{
			name: "explicit Recreate",
			annotations: map[string]string{
				KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
			},
			want: common.DeploymentStrategyRecreate,
		},
		{
			name: "unrecognized value preserves RollingUpdate fallback",
			annotations: map[string]string{
				KubeAnnotationDeploymentStrategy: "recreate",
			},
			want: common.DeploymentStrategyRollingUpdate,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, deploymentStrategyFromAnnotations(tt.annotations))
		})
	}
}

func TestGenerateDeployment_RolloutStrategyAnnotationsUpdateStrategyWithoutPodTemplateRollout(t *testing.T) {
	t.Log("Define a baseline graph-owned worker DGD and verify rollout strategy transitions across 1.9.0 and 1.8.0 origins")
	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	baseDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name:      "graph",
		Namespace: "default",
		UID:       "graph-uid",
		Annotations: map[string]string{
			consts.KubeAnnotationDynamoOperatorOriginVersion: "1.9.0",
		},
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "worker",
					ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					PodTemplate: &corev1.PodTemplateSpec{
						Annotations: map[string]string{
							"example.com/keep":                                  "yes",
							KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
							KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
							KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
						},
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  consts.MainContainerName,
								Image: "worker:1.8.0",
							}},
						},
					},
				},
			},
		},
	}

	steps := []struct {
		story          string
		origin         string
		strategy       string
		maxSurge       string
		maxUnavailable string
		wantStrategy   appsv1.DeploymentStrategy
		expectStripped bool
	}{
		{
			story:          "Render a 1.9.0-origin graph-owned worker Deployment with initial rollout controls",
			origin:         "1.9.0",
			strategy:       "RollingUpdate",
			maxSurge:       "0",
			maxUnavailable: "1",
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromInt(0)),
					MaxUnavailable: new(intstr.FromInt(1)),
				},
			},
			expectStripped: true,
		},
		{
			story:          "Changing max-unavailable and max-surge updates Deployment.Spec.Strategy with identical worker hash and PodTemplate",
			origin:         "1.9.0",
			strategy:       "RollingUpdate",
			maxSurge:       "1",
			maxUnavailable: "2",
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromInt(1)),
					MaxUnavailable: new(intstr.FromInt(2)),
				},
			},
			expectStripped: true,
		},
		{
			story:          "Switching strategy to Recreate updates Deployment.Spec.Strategy with identical worker hash and PodTemplate",
			origin:         "1.9.0",
			strategy:       "Recreate",
			maxSurge:       "1",
			maxUnavailable: "2",
			wantStrategy:   appsv1.DeploymentStrategy{Type: appsv1.RecreateDeploymentStrategyType},
			expectStripped: true,
		},
		{
			story:          "Existing 1.8.0-origin DGD preserves rollout strategy annotations on rendered PodTemplate to avoid an upgrade rollout",
			origin:         "1.8.0",
			strategy:       "RollingUpdate",
			maxSurge:       "0",
			maxUnavailable: "1",
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromInt(0)),
					MaxUnavailable: new(intstr.FromInt(1)),
				},
			},
			expectStripped: false,
		},
	}

	var initialHash string
	var initialTemplate corev1.PodTemplateSpec
	for _, step := range steps {
		t.Log(step.story)
		dgd := baseDGD.DeepCopy()
		dgd.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion] = step.origin
		dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentStrategy] = step.strategy
		dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge] = step.maxSurge
		dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = step.maxUnavailable

		hash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
		require.NoError(t, err)
		dcds, err := dynamo.GenerateDynamoComponentsDeployments(dgd, nil, nil, dynamo.RollingUpdateContext{NewWorkerHash: hash})
		require.NoError(t, err)
		workerDCD := dcds["worker"]
		workerDCD.OwnerReferences = []metav1.OwnerReference{{
			APIVersion: nvidiacomv1beta1.GroupVersion.String(),
			Kind:       "DynamoGraphDeployment",
			Name:       dgd.Name,
			UID:        dgd.UID,
			Controller: new(true),
		}}

		kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(workerDCD).Build()
		reconciler := &DynamoComponentDeploymentReconciler{
			Client:        kubeClient,
			Recorder:      events.NewFakeRecorder(10),
			Config:        &configv1alpha1.OperatorConfiguration{},
			RuntimeConfig: &controller_common.RuntimeConfig{},
			DockerSecretRetriever: &mockDockerSecretRetriever{
				GetSecretsFunc: func(_, _ string) ([]string, error) { return nil, nil },
			},
		}
		depl, toDelete, err := reconciler.generateDeployment(t.Context(), generateResourceOption{dynamoComponentDeployment: workerDCD})
		require.NoError(t, err)
		require.False(t, toDelete)
		require.Equal(t, step.wantStrategy, depl.Spec.Strategy)
		require.Equal(t, "yes", depl.Spec.Template.Annotations["example.com/keep"])

		if step.expectStripped {
			require.NotContains(t, depl.Spec.Template.Annotations, KubeAnnotationDeploymentStrategy)
			require.NotContains(t, depl.Spec.Template.Annotations, KubeAnnotationDeploymentRollingUpdateMaxSurge)
			require.NotContains(t, depl.Spec.Template.Annotations, KubeAnnotationDeploymentRollingUpdateMaxUnavailable)
			if initialHash == "" {
				initialHash = hash
				initialTemplate = *depl.Spec.Template.DeepCopy()
			} else {
				require.Equal(t, initialHash, hash)
				require.Equal(t, initialTemplate, depl.Spec.Template)
			}
		} else {
			require.Equal(t, step.strategy, depl.Spec.Template.Annotations[KubeAnnotationDeploymentStrategy])
			require.Equal(t, step.maxSurge, depl.Spec.Template.Annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge])
			require.Equal(t, step.maxUnavailable, depl.Spec.Template.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable])
		}
	}
}

func TestGenerateDeployment_StandaloneDCDRolloutStrategyOriginBoundary(t *testing.T) {
	for _, tc := range []struct {
		name           string
		objectOrigin   string
		templateOrigin string
		expectStripped bool
	}{
		{name: "1.9.0 standalone DCD strips rollout controls from pod template", objectOrigin: "1.9.0", expectStripped: true},
		{name: "1.8.0 standalone DCD preserves legacy pod template even with template origin", objectOrigin: "1.8.0", templateOrigin: "1.9.0", expectStripped: false},
		{name: "unannotated standalone DCD preserves legacy pod template", templateOrigin: "1.9.0", expectStripped: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build a standalone DCD with rollout controls and test origin annotations")
			podAnnotations := map[string]string{
				"example.com/keep":                                  "yes",
				KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
				KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
			}
			if tc.templateOrigin != "" {
				podAnnotations[consts.KubeAnnotationDynamoOperatorOriginVersion] = tc.templateOrigin
			}
			dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
				Name:      "standalone-worker",
				Namespace: "default",
				Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: "vllm",
					DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      new(int32(2)),
						PodTemplate: &corev1.PodTemplateSpec{
							Annotations: podAnnotations,
							Spec: corev1.PodSpec{
								Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "worker:1.8.0"}},
							},
						},
					},
				},
			}
			if tc.objectOrigin != "" {
				dcd.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: tc.objectOrigin}
			}

			t.Log("Render the standalone Deployment through the DCD reconciler")
			kubeClient := fake.NewClientBuilder().WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).WithObjects(dcd).Build()
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        kubeClient,
				Recorder:      events.NewFakeRecorder(10),
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(_, _ string) ([]string, error) { return nil, nil },
				},
			}
			depl, toDelete, err := reconciler.generateDeployment(t.Context(), generateResourceOption{dynamoComponentDeployment: dcd})
			require.NoError(t, err)
			require.False(t, toDelete)

			t.Log("Verify Deployment.Spec.Strategy and origin-gated pod template annotation stripping")
			require.Equal(t, appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromInt(0)),
					MaxUnavailable: new(intstr.FromInt(1)),
				},
			}, depl.Spec.Strategy)
			require.Equal(t, "yes", depl.Spec.Template.Annotations["example.com/keep"])
			for _, key := range consts.KubeDeploymentStrategyAnnotationKeys() {
				if tc.expectStripped {
					require.NotContains(t, depl.Spec.Template.Annotations, key)
				} else {
					require.Contains(t, depl.Spec.Template.Annotations, key)
				}
			}
		})
	}
}

func TestRolloutStrategyEditInPlaceAppliesToNextWorkerRollout(t *testing.T) {
	t.Log("Create a steady-state 1.9.0-origin Deployment-backed DGD with maxUnavailable=1 and 4 healthy worker replicas")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name:      "graph",
		Namespace: "default",
		UID:       "graph-uid",
		Annotations: map[string]string{
			consts.KubeAnnotationDynamoOperatorOriginVersion: "1.9.0",
		},
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "worker",
					ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
					Replicas:      new(int32(4)),
					PodTemplate: &corev1.PodTemplateSpec{
						Annotations: map[string]string{
							KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
							KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
							KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
						},
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "worker:1.8.0"}},
						},
					},
				},
			},
		},
	}

	initialHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	dgd.Annotations[consts.AnnotationCurrentWorkerHashV2] = initialHash

	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	require.NoError(t, appsv1.AddToScheme(scheme))
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(dgd, &nvidiacomv1beta1.DynamoComponentDeployment{}).WithObjects(dgd).Build()
	recorder := events.NewFakeRecorder(20)
	rollout := newDGDWorkerRolloutReconciler(kubeClient, recorder)
	workloads := newComponentWorkloadsReconciler(kubeClient, recorder, rollout)
	dcdReconciler := &DynamoComponentDeploymentReconciler{
		Client:        kubeClient,
		Recorder:      recorder,
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(_, _ string) ([]string, error) { return nil, nil },
		},
	}

	t.Log("Reconcile initial DCD and Deployment")
	_, err = workloads.Reconcile(t.Context(), dgd, nil, nil)
	require.NoError(t, err)
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, kubeClient.List(t.Context(), dcdList))
	require.Len(t, dcdList.Items, 1)
	initialDCD := dcdList.Items[0].DeepCopy()
	require.Equal(t, initialHash, initialDCD.Labels[consts.KubeLabelDynamoWorkerHash])

	_, initialDepl, err := dcdReconciler.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: initialDCD})
	require.NoError(t, err)
	require.Equal(t, intstr.FromInt(1), *initialDepl.Spec.Strategy.RollingUpdate.MaxUnavailable)

	t.Log("Change only max-unavailable from 1 to 2; verify no worker rollout and identical Deployment PodTemplate")
	dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
	require.NoError(t, kubeClient.Update(t.Context(), dgd))
	trigger, err := rollout.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.False(t, trigger, "strategy-only edit must not start a worker rollout")

	_, err = workloads.Reconcile(t.Context(), dgd, nil, nil)
	require.NoError(t, err)
	dcdList = &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, kubeClient.List(t.Context(), dcdList))
	require.Len(t, dcdList.Items, 1, "existing worker DCD must be updated in place")
	updatedDCD := dcdList.Items[0].DeepCopy()
	require.Equal(t, initialDCD.Name, updatedDCD.Name)
	require.Equal(t, "2", dynamo.GetDCDKubeAnnotations(updatedDCD)[KubeAnnotationDeploymentRollingUpdateMaxUnavailable])

	modified, updatedDepl, err := dcdReconciler.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: updatedDCD})
	require.NoError(t, err)
	require.True(t, modified)
	require.Equal(t, intstr.FromInt(2), *updatedDepl.Spec.Strategy.RollingUpdate.MaxUnavailable)
	require.Empty(t, updatedDepl.Spec.Template.Annotations)
	require.True(t, equality.Semantic.DeepEqual(initialDepl.Spec.Template, updatedDepl.Spec.Template), "PodTemplate must remain unchanged so existing pods are not replaced")

	modifiedAgain, _, err := dcdReconciler.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: updatedDCD})
	require.NoError(t, err)
	require.False(t, modifiedAgain, "subsequent reconcile after in-place strategy update must be a no-op")

	t.Log("Mark active generation healthy and perform a worker image update; verify the revised maxUnavailable=2 governs the rollout")
	updatedDCD.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{
		Replicas:          4,
		AvailableReplicas: new(int32(4)),
	}
	require.NoError(t, kubeClient.Status().Update(t.Context(), updatedDCD))

	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "worker:1.9.0"
	require.NoError(t, kubeClient.Update(t.Context(), dgd))
	trigger, err = rollout.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.True(t, trigger)

	rolloutCtx, err := rollout.buildRollingUpdateContext(t.Context(), dgd)
	require.NoError(t, err)
	require.True(t, rolloutCtx.InProgress())
	require.NotEqual(t, initialHash, rolloutCtx.NewWorkerHash)
	require.Equal(t, int32(2), rolloutCtx.OldWorkerReplicaTargetsByComponent["worker"],
		"next worker rollout must use the revised maxUnavailable=2 step size (4 -> 2, not 4 -> 3)")
}
