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
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
)

func TestDGDWorkloadProgramSelection(t *testing.T) {
	tests := []struct {
		name        string
		provider    workloadProvider
		wantProgram workloadProgram
	}{
		{
			name:        "component provider selects component program",
			provider:    workloadProviderComponent,
			wantProgram: &componentProgram{},
		},
		{
			name:        "Grove provider selects Grove program",
			provider:    workloadProviderGrove,
			wantProgram: &groveProgram{},
		},
		{
			name:        "DisaggregatedSet provider selects DisaggregatedSet program",
			provider:    workloadProviderDisaggregatedSet,
			wantProgram: &disaggregatedSetProgram{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build the program composition root")
			reconciler := &DynamoGraphDeploymentReconciler{
				RuntimeConfig: &commonController.RuntimeConfig{},
			}

			t.Log("Select one complete workload program from the durable provider")
			got, err := reconciler.selectWorkloadProgram(tt.provider)
			require.NoError(t, err)

			assert.IsType(t, tt.wantProgram, got)
			if component, ok := got.(*componentProgram); ok {
				assert.NotNil(t, component.sharedResources)
				assert.NotNil(t, component.rollout)
				assert.NotNil(t, component.restart)
				assert.NotNil(t, component.restartProgress)
				assert.NotNil(t, component.workloads)
				assert.NotNil(t, component.scalingAdapters)
			}
			if grove, ok := got.(*groveProgram); ok {
				assert.NotNil(t, grove.sharedResources)
				assert.NotNil(t, grove.rollout)
				assert.NotNil(t, grove.restart)
				assert.NotNil(t, grove.restartProgress)
				assert.NotNil(t, grove.lpxRestartProgress)
				assert.NotNil(t, grove.workloads)
				assert.NotNil(t, grove.scalingAdapters)
				assert.NotNil(t, grove.topology)
			}
			if disaggregatedSet, ok := got.(*disaggregatedSetProgram); ok {
				assert.NotNil(t, disaggregatedSet.sharedResources)
				assert.NotNil(t, disaggregatedSet.rollout)
				assert.NotNil(t, disaggregatedSet.workloads)
				assert.NotNil(t, disaggregatedSet.scalingAdapters)
			}
		})
	}
}

func TestSelectedGroveProgramDoesNotFallbackWhenUnavailable(t *testing.T) {
	t.Log("Create a DGD request and an unavailable Grove program")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Generation: 3,
	}
	program := &groveProgram{gate: features.Gates{}}

	t.Log("Reconcile the durably selected Grove program while Grove is unavailable")
	result, err := program.Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.Error(t, err)
	assert.ErrorIs(t, err, reconcile.TerminalError(nil))

	t.Log("Verify Grove reports provider unavailability without invoking component reconciliation")
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, string(reasonSelectedWorkloadProviderUnavailable), ready.Reason)
	assert.Contains(t, ready.Message, "Grove is disabled")
}

func TestSelectedDisaggregatedSetProgramDoesNotFallbackWhenUnavailable(t *testing.T) {
	t.Log("Create a DGD request and an unavailable DisaggregatedSet program")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Generation: 3,
	}
	program := &disaggregatedSetProgram{gate: features.Gates{LWS: true}}

	t.Log("Reconcile the durably selected DisaggregatedSet program while prerequisites are unavailable")
	result, err := program.Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.Error(t, err)
	assert.ErrorIs(t, err, reconcile.TerminalError(nil))

	t.Log("Verify DisaggregatedSet reports provider unavailability without falling back")
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, string(reasonSelectedWorkloadProviderUnavailable), ready.Reason)
	assert.Contains(t, ready.Message, "DisaggregatedSet prerequisites are unavailable")
}

func TestComponentProgramRejectsExternallyManagedComponents(t *testing.T) {
	t.Log("Create a component-provider DGD containing an externally managed component")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Generation: 4,
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "serving",
				ComponentType: nvidiacomv1beta1.ComponentTypeLPX,
			}},
		},
	}

	t.Log("Reconcile the component program")
	result, err := (&componentProgram{}).Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.ErrorIs(t, err, reconcile.TerminalError(nil))

	t.Log("Verify the program returns the component rejection without a terminal-error prefix")
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, "UnsupportedComponent", ready.Reason)
	assert.Equal(t, `component "serving" of type "lpx" requires the Grove workload provider`, ready.Message)
}

func TestNewWorkloadProgramResultCopiesStatus(t *testing.T) {
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Status: nvidiacomv1beta1.DynamoGraphDeploymentStatus{
			Checkpoints: map[string]nvidiacomv1beta1.ComponentCheckpointStatus{
				"worker": {},
			},
			RollingUpdate: &nvidiacomv1beta1.RollingUpdateStatus{
				Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
			},
		},
	}

	t.Log("Create a status accumulator independent from request.DGD.Status")
	result := newWorkloadProgramResult(dgd)
	result.Status.Checkpoints["decode"] = nvidiacomv1beta1.ComponentCheckpointStatus{}
	result.Status.RollingUpdate.Phase = nvidiacomv1beta1.RollingUpdatePhaseCompleted

	t.Log("Verify status accumulation does not mutate the request object")
	assert.NotContains(t, dgd.Status.Checkpoints, "decode")
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
}

func TestDisaggregatedSetUnsupportedIntentIsSticky(t *testing.T) {
	dgd := newEnvtestDSHappyPathDGD("unsupported-intent")
	dgd.Generation = 7
	dgd.Spec.Components[0].ScalingAdapter = &nvidiacomv1beta1.ScalingAdapter{}
	program := &disaggregatedSetProgram{gate: features.Gates{LWS: true, DisaggregatedSet: true}}

	result, err := program.Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.NoError(t, err)
	condition := meta.FindStatusCondition(result.Status.Conditions, disaggregatedSetEligibleConditionType)
	require.NotNil(t, condition)
	assert.Equal(t, metav1.ConditionFalse, condition.Status)
	assert.Equal(t, "UnsupportedIntent", condition.Reason)
	assert.Equal(t, int64(7), condition.ObservedGeneration)
	assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
	assert.Equal(t, int64(7), result.Status.ObservedGeneration)
	assert.Contains(t, meta.FindStatusCondition(result.Status.Conditions, "Ready").Message, "scalingAdapter")
	assert.Len(t, result.Events, 1)
}

func TestPersistWorkloadProgramResultEmitsEventsAfterStatusUpdate(t *testing.T) {
	statusUpdateErr := errors.New("status update failed")
	tests := []struct {
		name      string
		updateErr error
		wantEvent bool
	}{
		{
			name:      "successful status update flushes queued events",
			wantEvent: true,
		},
		{
			name:      "failed status update retains queued events without emitting them",
			updateErr: statusUpdateErr,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build an authoritative status result with one queued transition event")
			statusUpdated := false
			kubeClient := fake.NewClientBuilder().
				WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).
				WithInterceptorFuncs(interceptor.Funcs{
					SubResourceUpdate: func(
						context.Context,
						client.Client,
						string,
						client.Object,
						...client.SubResourceUpdateOption,
					) error {
						statusUpdated = true
						return tt.updateErr
					},
				}).
				Build()
			recorder := events.NewFakeRecorder(1)
			reconciler := &DynamoGraphDeploymentReconciler{Client: kubeClient, Recorder: recorder}
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
			result := newWorkloadProgramResult(dgd)
			result.Eventf(corev1.EventTypeNormal, "Transition", "transition persisted")

			t.Log("Persist status through the outer controller boundary")
			err := reconciler.persistWorkloadProgramResult(context.Background(), dgd, result)

			t.Log("Verify event publication is strictly ordered after successful status persistence")
			require.True(t, statusUpdated)
			if tt.updateErr != nil {
				require.ErrorIs(t, err, tt.updateErr)
				assert.Empty(t, recorder.Events)
				return
			}
			require.NoError(t, err)
			if tt.wantEvent {
				assert.Len(t, recorder.Events, 1)
			}
		})
	}
}

func TestWorkloadProgramResultOwnsReadyAndObservedGeneration(t *testing.T) {
	t.Run("success installs Ready and advances observed generation", func(t *testing.T) {
		t.Log("Build a successful workload observation")
		result := newWorkloadProgramResult(&nvidiacomv1beta1.DynamoGraphDeployment{})
		workloads := ReconcileResult{
			State:   nvidiacomv1beta1.DGDStateSuccessful,
			Reason:  "all_resources_are_ready",
			Message: "All resources are ready",
		}

		t.Log("Apply the successful observation to authoritative program status")
		result.applyReconcileResult(7, workloads)

		t.Log("Verify the program owns overall state, Ready, and observed generation")
		assert.Equal(t, nvidiacomv1beta1.DGDStateSuccessful, result.Status.State)
		assert.Equal(t, int64(7), result.Status.ObservedGeneration)
		ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
		require.NotNil(t, ready)
		assert.Equal(t, metav1.ConditionTrue, ready.Status)
		assert.Equal(t, int64(7), ready.ObservedGeneration)
	})

	t.Run("active rolling update keeps an otherwise ready deployment pending", func(t *testing.T) {
		t.Log("Build an otherwise successful workload observation during a rolling update")
		result := newWorkloadProgramResult(&nvidiacomv1beta1.DynamoGraphDeployment{
			Status: nvidiacomv1beta1.DynamoGraphDeploymentStatus{
				RollingUpdate: &nvidiacomv1beta1.RollingUpdateStatus{
					Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
				},
			},
		})
		workloads := ReconcileResult{
			State:   nvidiacomv1beta1.DGDStateSuccessful,
			Reason:  "all_resources_are_ready",
			Message: "All resources are ready",
		}

		t.Log("Apply the workload observation to authoritative program status")
		result.applyReconcileResult(8, workloads)

		t.Log("Verify rollout state owns overall readiness until the transition completes")
		assert.Equal(t, nvidiacomv1beta1.DGDStatePending, result.Status.State)
		assert.Equal(t, int64(8), result.Status.ObservedGeneration)
		ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
		require.NotNil(t, ready)
		assert.Equal(t, metav1.ConditionFalse, ready.Status)
		assert.Equal(t, "rolling_update_in_progress", ready.Reason)
		assert.Equal(t, int64(8), ready.ObservedGeneration)
	})

	t.Run("active rolling update does not mask a failed workload", func(t *testing.T) {
		t.Log("Build a crash-looping workload observation during a rolling update")
		result := newWorkloadProgramResult(&nvidiacomv1beta1.DynamoGraphDeployment{
			Status: nvidiacomv1beta1.DynamoGraphDeploymentStatus{
				RollingUpdate: &nvidiacomv1beta1.RollingUpdateStatus{
					Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
				},
			},
		})
		workloads := ReconcileResult{
			State:   nvidiacomv1beta1.DGDStateFailed,
			Reason:  reasonComponentCrashLooping,
			Message: "Component worker is crash-looping: pod worker-a container main restarted 2 times, last exit code 1",
		}

		t.Log("Apply the workload observation to authoritative program status")
		result.applyReconcileResult(9, workloads)

		t.Log("Verify the failure owns overall state and Ready while the rollout stays in progress")
		assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
		assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, result.Status.RollingUpdate.Phase)
		assert.Equal(t, int64(9), result.Status.ObservedGeneration)
		ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
		require.NotNil(t, ready)
		assert.Equal(t, metav1.ConditionFalse, ready.Status)
		assert.Equal(t, string(reasonComponentCrashLooping), ready.Reason)
		assert.Equal(t, string(workloads.Message), ready.Message)
	})

	t.Run("failure preserves the last successfully observed generation", func(t *testing.T) {
		t.Log("Build status from the last successful generation")
		result := newWorkloadProgramResult(&nvidiacomv1beta1.DynamoGraphDeployment{
			Status: nvidiacomv1beta1.DynamoGraphDeploymentStatus{ObservedGeneration: 5},
		})
		reconcileErr := errors.New("workload failed")

		t.Log("Install a failure for a newer generation")
		result.Fail(6, reasonFailedToReconcileResources, reconcileErr)

		t.Log("Verify only the Ready condition observes the failed attempt")
		assert.Equal(t, int64(5), result.Status.ObservedGeneration)
		assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
		ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
		require.NotNil(t, ready)
		assert.Equal(t, metav1.ConditionFalse, ready.Status)
		assert.Equal(t, int64(6), ready.ObservedGeneration)
		assert.Equal(t, reconcileErr.Error(), ready.Message)
	})
}

func TestComponentProgram_ReconcilePreservesResultOnError(t *testing.T) {
	t.Log("Inject a component-path API failure before new status is produced")
	reconcileErr := errors.New("reconcile failed")
	kubeClient := fake.NewClientBuilder().
		WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).
		WithInterceptorFuncs(interceptor.Funcs{
			List: func(context.Context, client.WithWatch, client.ObjectList, ...client.ListOption) error {
				return reconcileErr
			},
		}).
		Build()
	reconciler := &DynamoGraphDeploymentReconciler{
		Client:        kubeClient,
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &commonController.RuntimeConfig{},
	}
	program := reconciler.newComponentProgram()
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "graph", Namespace: "default",
		Status: nvidiacomv1beta1.DynamoGraphDeploymentStatus{
			State: nvidiacomv1beta1.DGDStatePending,
			Components: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"worker": {Replicas: 1},
			},
		},
	}
	previous := dgd.DeepCopy().Status

	result, err := program.Reconcile(context.Background(), workloadProgramRequest{DGD: dgd})

	t.Log("Verify the error result preserves prior fields and installs authoritative failure status")
	require.ErrorIs(t, err, reconcileErr)
	assert.Equal(t, previous.Components, result.Status.Components)
	assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, string(reasonFailedToInitializeWorkerHash), ready.Reason)
	assert.Equal(t, previous, dgd.Status)
	reason, ok := workloadProgramFailureReason(err)
	require.True(t, ok)
	assert.Equal(t, reasonFailedToInitializeWorkerHash, reason)
}

func TestComponentProgram_ReconcileRejectsInvalidLegacyGMSClient(t *testing.T) {
	t.Log("Build an already-admitted DGD with an unresolved GMS client")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "test-dgd", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name:  commonconsts.MainContainerName,
					Image: "registry.example/runtime:1.1.0",
				}}}},
				Experimental: &nvidiacomv1beta1.ExperimentalSpec{
					GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{
						Mode:                  nvidiacomv1beta1.GMSModeIntraPod,
						ExtraClientContainers: []string{"missing-client"},
					},
				},
			}},
		},
	}
	reconciler := createTestDGDReconcilerWithStatus(dgd)
	program := reconciler.newComponentProgram()

	t.Log("Reconcile the legacy object through the composition-first component program")
	result, err := program.Reconcile(context.Background(), workloadProgramRequest{DGD: dgd})
	require.Error(t, err)
	require.ErrorContains(t, err, "gpuMemoryService.extraClientContainers")
	require.ErrorContains(t, err, "missing-client")

	t.Log("Verify the program reports a bounded failure before creating any DCD")
	assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, string(reasonFailedToInitializeWorkerHash), ready.Reason)
	assert.Contains(t, ready.Message, "gpuMemoryService.extraClientContainers")
	assert.Contains(t, ready.Message, "missing-client")
	dcds := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, reconciler.Client.List(context.Background(), dcds, client.InNamespace(dgd.Namespace)))
	assert.Empty(t, dcds.Items)
}

func TestGroveProgram_ReconcilePreservesResultOnError(t *testing.T) {
	t.Log("Inject a shared-resource failure before the PodCliqueSet sync")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker},
	})
	dgd.Spec.TopologyConstraint = &nvidiacomv1beta1.SpecTopologyConstraint{ClusterTopologyName: "test-topology"}
	kubeClient := fake.NewClientBuilder().
		WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).
		WithObjects(dgd).
		Build()
	reconciler := &DynamoGraphDeploymentReconciler{
		Client:        kubeClient,
		Recorder:      events.NewFakeRecorder(10),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &commonController.RuntimeConfig{Gate: features.Gates{Grove: true}},
	}
	program := reconciler.newGroveProgram()
	oldGPUsPerEngine := int64(4)
	oldGPUsPerReplica := int64(5)
	dgd.Status = nvidiacomv1beta1.DynamoGraphDeploymentStatus{
		State: nvidiacomv1beta1.DGDStatePending,
		Components: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
			"worker": {
				Replicas:       1,
				GPUsPerEngine:  &oldGPUsPerEngine,
				GPUsPerReplica: &oldGPUsPerReplica,
			},
		},
	}
	previous := dgd.DeepCopy().Status

	result, err := program.Reconcile(context.Background(), workloadProgramRequest{DGD: dgd})

	t.Log("Verify the failed shared reconciliation returns failure status without mutating request.DGD.Status")
	require.ErrorContains(t, err, "planner ClusterRole name is required")
	workerStatus := result.Status.Components["worker"]
	assert.Equal(t, int32(1), workerStatus.Replicas)
	assert.Nil(t, workerStatus.GPUsPerEngine)
	assert.Nil(t, workerStatus.GPUsPerReplica)
	assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	assert.Equal(t, metav1.ConditionFalse, ready.Status)
	assert.Equal(t, string(reasonFailedToReconcileResources), ready.Reason)
	assert.Equal(t, previous, dgd.Status)
}

func TestGroveRendererFailsWhenResolvedDRADependencyDisappears(t *testing.T) {
	t.Log("Build a two-node DRA worker and its initially resolvable claim template")
	claimTemplate := &resourcev1.ResourceClaimTemplate{
		Name: "gpu-template", Namespace: "default",
		Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{
			Devices: resourcev1.DeviceClaim{Requests: []resourcev1.DeviceRequest{{
				Name: "gpu",
				Exactly: &resourcev1.ExactDeviceRequest{
					DeviceClassName: "gpu.nvidia.com",
					AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
					Count:           2,
				},
			}}},
		}},
	}
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "graph", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "decode",
				ComponentType: nvidiacomv1beta1.ComponentTypeDecode,
				Replicas:      new(int32(1)),
				Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					ResourceClaims: []corev1.PodResourceClaim{{
						Name:                      "gpu",
						ResourceClaimTemplateName: new("gpu-template"),
					}},
					Containers: []corev1.Container{{
						Name:  commonconsts.MainContainerName,
						Image: "runtime:latest",
						Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{
							Name: "gpu",
						}}},
					}},
				}},
			}},
		},
	}
	kubeClient := fake.NewClientBuilder().
		WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).
		WithObjects(
			claimTemplate,
			&resourcev1.DeviceClass{Name: "gpu.nvidia.com"},
		).
		Build()
	renderer := newGroveWorkloadRenderer(
		kubeClient,
		&configv1alpha1.OperatorConfiguration{},
		&commonController.RuntimeConfig{Gate: features.Gates{DRA: true, Grove: true}},
		nil,
	)

	t.Log("Verify the renderer initially publishes the full multinode shape")
	rendered, err := renderer.Render(t.Context(), groveReconcileRequest{DGD: dgd}, nil, nil, false)
	require.NoError(t, err)
	assert.Equal(t, int64(4), rendered.gpuShapes["decode"].GPUsPerEngine)
	assert.Equal(t, int64(4), rendered.gpuShapes["decode"].GPUsPerReplica)

	t.Log("Delete the dependency without changing DGD generation and render again")
	require.NoError(t, kubeClient.Delete(t.Context(), claimTemplate))
	_, err = renderer.Render(t.Context(), groveReconcileRequest{DGD: dgd}, nil, nil, false)
	require.ErrorContains(t, err, "ResourceClaimTemplate default/gpu-template")
}

func TestComponentProgram_ReconcileReturnsPartialRolloutStatusOnLaterError(t *testing.T) {
	t.Log("Build a worker change that starts rollout before shared input reconciliation")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "new"}},
		},
	})
	dgd.Annotations = map[string]string{
		commonconsts.AnnotationCurrentWorkerHashV2: "old-worker-hash",
	}
	reconciler := createTestDGDReconcilerWithStatus(dgd)
	program := reconciler.newComponentProgram()

	result, err := program.Reconcile(context.Background(), workloadProgramRequest{DGD: dgd})

	t.Log("Verify rollout status is returned on the later shared-input failure")
	require.ErrorContains(t, err, "planner ClusterRole name is required")
	require.NotNil(t, result.Status.RollingUpdate)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, result.Status.RollingUpdate.Phase)
	assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, result.Status.State)
	require.Len(t, result.Events, 1)
	assert.Equal(t, "RollingUpdateStarted", result.Events[0].Reason)
	assert.Nil(t, dgd.Status.RollingUpdate)
}

func TestUnsupportedWorkerRolloutEmitsWarningOnlyAfterHashUpdate(t *testing.T) {
	updateErr := errors.New("update failed")
	tests := []struct {
		name      string
		updateErr error
		wantEvent bool
	}{
		{
			name:      "successful hash update emits warning",
			wantEvent: true,
		},
		{
			name:      "failed hash update does not emit warning",
			updateErr: updateErr,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build an unsupported pathway with a changed worker specification")
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "new"}},
				},
			})
			dgd.Annotations = map[string]string{
				commonconsts.AnnotationCurrentWorkerHashV2: "old-worker-hash",
			}
			kubeClient := fake.NewClientBuilder().
				WithScheme(newDynamoGraphDeploymentControllerTestScheme(t)).
				WithInterceptorFuncs(interceptor.Funcs{
					Update: func(
						context.Context,
						client.WithWatch,
						client.Object,
						...client.UpdateOption,
					) error {
						return tt.updateErr
					},
				}).
				Build()
			recorder := events.NewFakeRecorder(1)
			reconciler := newDGDWorkerRolloutReconciler(kubeClient, recorder)

			t.Log("Advance the unsupported pathway hash")
			transition, err := reconciler.planUnsupportedWorkerHashTransition(dgd)
			require.NoError(t, err)
			commitErr := reconciler.commitUnsupportedWorkerHashTransition(
				context.Background(),
				dgd,
				transition,
				true,
			)

			t.Log("Verify the warning reflects a successfully persisted primary mutation")
			if tt.wantEvent {
				require.NoError(t, commitErr)
				assert.Len(t, recorder.Events, 1)
				return
			}
			require.Error(t, commitErr)
			assert.Empty(t, recorder.Events)
		})
	}
}

func TestRecordRestartTransitionQueuesSupersededTransition(t *testing.T) {
	t.Log("Build an active rolling update that supersedes a new restart request")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			Restart: &nvidiacomv1beta1.Restart{ID: "restart-1"},
		},
	}
	result := newWorkloadProgramResult(dgd)
	result.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}
	reconciler := newDGDRestartReconciler()

	t.Log("Resolve restart state against the program-owned status accumulator")
	restart := reconciler.Resolve(
		context.Background(),
		dgd,
		&result.Status,
		nil,
	)
	recordRestartTransition(result.Status.Restart, restart.Status, &result)
	result.Status.Restart = restart.Status

	t.Log("Verify status and its transition event remain coupled in the result")
	require.NotNil(t, result.Status.Restart)
	assert.Equal(t, nvidiacomv1beta1.RestartPhaseSuperseded, result.Status.Restart.Phase)
	require.Len(t, result.Events, 1)
	assert.Equal(t, "RestartSuperseded", result.Events[0].Reason)
	assert.Empty(t, dgd.Status.Restart)
}

func TestComponentProgram_ReconcileWorkerRollout(t *testing.T) {
	t.Run("single-node component workload starts a managed rollout", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: commonconsts.ComponentTypeWorker,
				Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "new"}},
			},
		})
		dgd.Annotations = map[string]string{
			commonconsts.AnnotationCurrentWorkerHashV2: "old-worker-hash",
		}
		reconciler := createTestDGDReconcilerWithStatus(dgd)
		program := reconciler.newComponentProgram()
		status := dgd.DeepCopy().Status

		_, rolloutErr := program.reconcileWorkerRollout(context.Background(), dgd, &status)
		require.NoError(t, rolloutErr)

		require.NotNil(t, status.RollingUpdate)
		assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, status.RollingUpdate.Phase)
		assert.Nil(t, dgd.Status.RollingUpdate)
		assert.Equal(t, "old-worker-hash", dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])
	})

	t.Run("multinode component workload defers hash projection until target DCD is observed", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: commonconsts.ComponentTypeWorker,
				Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "new"}},
				Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
			},
		})
		dgd.Annotations = map[string]string{
			commonconsts.AnnotationCurrentWorkerHashV2: "old-worker-hash",
		}

		t.Log("No worker DCD with target hash in cache: hash projection must be deferred")
		reconciler := createTestDGDReconcilerWithStatus(dgd)
		program := reconciler.newComponentProgram()
		status := dgd.DeepCopy().Status

		_, rolloutErr := program.reconcileWorkerRollout(context.Background(), dgd, &status)
		require.NoError(t, rolloutErr)

		assert.Nil(t, status.RollingUpdate)
		desired, err := desiredWorkerHashes(dgd)
		require.NoError(t, err)
		assert.False(t, currentWorkerHashesMatchDesired(currentWorkerHashes(dgd), desired))
		assert.Equal(t, "old-worker-hash", dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])
	})

	t.Run("multinode component workload waits for readiness before committing an updated hash", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: commonconsts.ComponentTypeWorker,
				Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "new"}},
				Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
			},
		})
		dgd.Annotations = map[string]string{
			commonconsts.AnnotationCurrentWorkerHashV2: "old-worker-hash",
		}
		desired, err := desiredWorkerHashes(dgd)
		require.NoError(t, err)

		t.Log("Seed the fake cache with a worker DCD carrying the target hash")
		targetDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-" + desired.v2,
			Namespace: dgd.Namespace,
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
				commonconsts.KubeLabelDynamoWorkerHash:          desired.v2,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: commonconsts.ComponentTypeWorker,
					ServiceName:   "worker",
					Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
				},
			},
		})
		reconciler := createTestDGDReconcilerWithStatus(dgd, withObjects(targetDCD))
		program := reconciler.newComponentProgram()
		status := dgd.DeepCopy().Status

		t.Log("An observed replacement without readiness must not advance the current hash")
		_, rolloutErr := program.reconcileWorkerRollout(context.Background(), dgd, &status)
		require.NoError(t, rolloutErr)
		assert.Equal(t, "old-worker-hash", dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])

		t.Log("Reach the DGD's default desired count of one before advancing the hash")
		targetDCD.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{ReadyReplicas: new(int32(1))}
		require.NoError(t, reconciler.Update(context.Background(), targetDCD))
		_, rolloutErr = program.reconcileWorkerRollout(context.Background(), dgd, &status)
		require.NoError(t, rolloutErr)

		assert.Nil(t, status.RollingUpdate)
		assert.Equal(t, desired.v2, dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])
		assert.True(t, currentWorkerHashesMatchDesired(currentWorkerHashes(dgd), desired))
	})

	t.Run("v1-only annotation migrates to v2 without triggering a rollout", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: commonconsts.ComponentTypeWorker,
				Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "v1"}},
			},
		})
		desired, err := desiredWorkerHashes(dgd)
		require.NoError(t, err)
		dgd.Annotations = map[string]string{
			commonconsts.AnnotationCurrentWorkerHash: "pre-v2-hash",
		}
		reconciler := createTestDGDReconcilerWithStatus(dgd)
		program := reconciler.newComponentProgram()
		status := dgd.DeepCopy().Status

		t.Log("Reconcile: migration must write v2 annotation from spec without starting a rollout")
		_, rolloutErr := program.reconcileWorkerRollout(context.Background(), dgd, &status)
		require.NoError(t, rolloutErr)

		assert.Equal(t, desired.v2, dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2],
			"v2 annotation must be populated from the current spec")
		assert.Equal(t, "pre-v2-hash", dgd.Annotations[commonconsts.AnnotationCurrentWorkerHash],
			"v1 annotation must be preserved during migration")
		assert.Nil(t, status.RollingUpdate,
			"migration must not trigger a rollout when the spec has not changed")
	})
}

func TestDGDReconcileRollingUpdateDeadlineThenRevert(t *testing.T) {
	ctx := t.Context()
	const deadlineSeconds = 120
	const workerVersionEnv = "WORKER_VERSION"

	t.Log("Deploy generation A and observe all four replicas serving")
	dgd := createTestDGD("deadline-graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Replicas:      new(int32(4)),
			Envs:          []corev1.EnvVar{{Name: workerVersionEnv, Value: "A"}},
		},
	})
	dgd.UID = types.UID("deadline-graph")
	dgd.Annotations = map[string]string{commonconsts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "120"}
	workerA := dgd.Spec.DeepCopy()
	oldHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	reconciler := createTestDGDReconcilerWithStatus(dgd, func(builder *fake.ClientBuilder) {
		builder.WithStatusSubresource(&nvidiacomv1beta1.DynamoComponentDeployment{})
	})
	reconciler.Config.Namespace.Restricted = dgd.Namespace
	request := reconcile.Request{NamespacedName: client.ObjectKeyFromObject(dgd)}
	_, err = reconciler.Reconcile(ctx, request)
	require.NoError(t, err)
	oldKey := client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.GetDCDResourceName(dgd, "worker", oldHash)}
	oldWorker := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, reconciler.Get(ctx, oldKey, oldWorker))
	// Model the API server's initial generation, which the fake client leaves at zero.
	oldWorker.Generation = 1
	require.NoError(t, reconciler.Update(ctx, oldWorker))
	oldWorker = observeDeadlineWorkerReplicas(t, reconciler.Client, oldKey, 4)
	require.Equal(t, int32(4), *oldWorker.Spec.Replicas)

	t.Log("Roll out B and verify the outer controller schedules the opt-in deadline")
	require.NoError(t, reconciler.Get(ctx, request.NamespacedName, dgd))
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: workerVersionEnv, Value: "B"}}
	require.NoError(t, reconciler.Update(ctx, dgd))
	targetHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	require.NotEqual(t, oldHash, targetHash)
	targetKey := client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.GetDCDResourceName(dgd, "worker", targetHash)}
	result, err := reconciler.Reconcile(ctx, request)
	require.NoError(t, err)
	assert.Equal(t, deadlineSeconds*time.Second, result.RequeueAfter)
	_, err = reconciler.Reconcile(ctx, request)
	require.NoError(t, err)
	require.NoError(t, reconciler.Get(ctx, request.NamespacedName, dgd))
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
	assert.Equal(t, oldHash, currentWorkerHashV2(dgd))

	t.Log("Seed a partially scaled B with surge headroom, then age the persisted start time")
	// The fake client does not advance generation after the rollout scales down A.
	require.NoError(t, reconciler.Get(ctx, oldKey, oldWorker))
	oldWorker.Generation++
	require.NoError(t, reconciler.Update(ctx, oldWorker))
	oldWorker = observeDeadlineWorkerReplicas(t, reconciler.Client, oldKey, 3)
	targetWorker := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, reconciler.Get(ctx, targetKey, targetWorker))
	targetWorker.Spec.Replicas = new(int32(1))
	require.NoError(t, reconciler.Update(ctx, targetWorker))
	targetWorker = observeDeadlineWorkerReplicas(t, reconciler.Client, targetKey, 1)
	require.Equal(t, int32(3), *oldWorker.Spec.Replicas)
	require.Equal(t, int32(1), *targetWorker.Spec.Replicas)
	failedStart := metav1.NewTime(time.Now().Add(-2 * deadlineSeconds * time.Second).Truncate(time.Second))
	dgd.Status.RollingUpdate.StartTime = &failedStart
	setRollingUpdateTargetTracking(dgd, &dgd.Status, targetHash, failedStart.Time, failedStart.Time, deadlineSeconds*time.Second)
	require.NoError(t, reconciler.Status().Update(ctx, dgd))
	queue := reconciler.Recorder.(*events.FakeRecorder).Events
	for len(queue) > 0 {
		<-queue
	}

	t.Log("Check that the deadline freezes both DCDs immediately and emits only one persisted warning")
	for attempt, pass := range []string{"timeout transition", "subsequent failed reconcile"} {
		t.Logf("Reconcile the %s", pass)
		result, err = reconciler.Reconcile(ctx, request)
		require.NoError(t, err)
		assert.Zero(t, result.RequeueAfter)
		require.NoError(t, reconciler.Get(ctx, request.NamespacedName, dgd))
		assert.Equal(t, oldHash, currentWorkerHashV2(dgd))
		assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, dgd.Status.RollingUpdate.Phase)
		require.NotNil(t, dgd.Status.RollingUpdate.EndTime)
		assert.Equal(t, nvidiacomv1beta1.DGDStateFailed, dgd.Status.State)
		ready := meta.FindStatusCondition(dgd.Status.Conditions, "Ready")
		require.NotNil(t, ready)
		assert.Equal(t, metav1.ConditionFalse, ready.Status)
		assert.Equal(t, string(reasonRollingUpdateDeadlineExceeded), ready.Reason)
		assert.Equal(t, "Rolling update exceeded its progress deadline", ready.Message)
		require.NoError(t, reconciler.Get(ctx, oldKey, oldWorker))
		require.NoError(t, reconciler.Get(ctx, targetKey, targetWorker))
		assert.Equal(t, int32(3), *oldWorker.Spec.Replicas)
		assert.Equal(t, int32(1), *targetWorker.Spec.Replicas)

		t.Log("Count only deadline warnings, excluding ordinary resource events")
		var warnings []string
		for len(queue) > 0 {
			if event := <-queue; strings.Contains(event, " RollingUpdateFailed ") {
				warnings = append(warnings, event)
			}
		}
		if attempt == 0 {
			require.Len(t, warnings, 1)
			assert.Contains(t, warnings[0], "Warning RollingUpdateFailed")
			assert.Contains(t, warnings[0], targetHash)
			assert.Contains(t, warnings[0], (deadlineSeconds * time.Second).String())
		} else {
			assert.Empty(t, warnings)
		}
	}

	t.Log("Revert the worker spec to A and restore the active generation while draining B")
	dgd.Spec = *workerA
	require.NoError(t, reconciler.Update(ctx, dgd))
	result, err = reconciler.Reconcile(ctx, request)
	require.NoError(t, err)
	assert.Equal(t, deadlineSeconds*time.Second, result.RequeueAfter)
	require.NoError(t, reconciler.Get(ctx, request.NamespacedName, dgd))
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
	assert.Nil(t, dgd.Status.RollingUpdate.EndTime)
	assert.True(t, dgd.Status.RollingUpdate.StartTime.After(failedStart.Time))
	oldWorker = observeDeadlineWorkerReplicas(t, reconciler.Client, oldKey, 4)
	targetWorker = observeDeadlineWorkerReplicas(t, reconciler.Client, targetKey, 0)
	assert.Equal(t, int32(4), *oldWorker.Spec.Replicas)
	assert.Zero(t, *targetWorker.Spec.Replicas)

	t.Log("Delete drained B, observe its removal, and complete the revert on A")
	for range 2 {
		_, err = reconciler.Reconcile(ctx, request)
		require.NoError(t, err)
	}
	require.NoError(t, reconciler.Get(ctx, request.NamespacedName, dgd))
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
	assert.Equal(t, oldHash, currentWorkerHashV2(dgd))
	require.NoError(t, reconciler.Get(ctx, oldKey, oldWorker))
	assert.Equal(t, int32(4), *oldWorker.Spec.Replicas)
	assert.True(t, apierrors.IsNotFound(reconciler.Get(ctx, targetKey, targetWorker)))
	assert.True(t, meta.IsStatusConditionTrue(dgd.Status.Conditions, "Ready"))
}

func TestFailedRolloutFreezesNewWorkerComponent(t *testing.T) {
	t.Log("Roll out an added worker alongside an existing worker generation")
	ctx := t.Context()
	start := time.Unix(1000, 0)
	now := start
	dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker":     {ComponentType: commonconsts.ComponentTypeWorker, Replicas: new(int32(1))},
		"new-worker": {ComponentType: commonconsts.ComponentTypeWorker, Replicas: new(int32(1))},
	})
	dgd.Annotations = map[string]string{
		commonconsts.AnnotationCurrentWorkerHashV2:                      testOldWorkerHash,
		commonconsts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "1",
	}
	oldWorker := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 1)
	rollout := createTestReconcilerWithStatus(dgd, withObjects(oldWorker))
	rollout.now = func() time.Time { return now }
	workloads := newTestComponentWorkloadsReconciler(rollout)
	for range 2 {
		_, err := rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
		require.NoError(t, err)
		_, err = workloads.Reconcile(ctx, dgd, dgd.Status.RollingUpdate.Phase, nil, nil)
		require.NoError(t, err)
	}
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
	targetHash := betaDGDWorkersSpecHash(t, dgd)
	key := client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.GetDCDResourceName(dgd, "new-worker", targetHash)}
	newWorker := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, rollout.Get(ctx, key, newWorker))
	require.Equal(t, new(int32(1)), newWorker.Spec.Replicas)

	t.Log("Let the rollout time out before the replacement workers are ready")
	now = start.Add(time.Second)
	_, err := rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
	require.NoError(t, err)
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, dgd.Status.RollingUpdate.Phase)

	t.Log("Raise only the added worker's desired replicas and keep its rendered DCD at one")
	for idx := range dgd.Spec.Components {
		if dgd.Spec.Components[idx].ComponentName == "new-worker" {
			dgd.Spec.Components[idx].Replicas = new(int32(3))
		}
	}
	require.Equal(t, targetHash, betaDGDWorkersSpecHash(t, dgd))
	_, err = rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
	require.NoError(t, err)
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, dgd.Status.RollingUpdate.Phase)
	_, err = workloads.Reconcile(ctx, dgd, dgd.Status.RollingUpdate.Phase, nil, nil)
	require.NoError(t, err)
	require.NoError(t, rollout.Get(ctx, key, newWorker))
	assert.Equal(t, new(int32(1)), newWorker.Spec.Replicas)
}

func TestFailedRolloutWorkloadsDoNotPatchOldDCDs(t *testing.T) {
	t.Log("Seed a failed candidate and an old worker whose replica count changes after the first list")
	dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: commonconsts.ComponentTypeWorker, Replicas: new(int32(3))},
	})
	dgd.Annotations = map[string]string{commonconsts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
	old := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 2)
	old.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: 1, ReadyReplicas: new(int32(1))}
	target := deadlineTestWorkerDCD(t, dgd, betaDGDWorkersSpecHash(t, dgd), 1)
	oldKey := client.ObjectKeyFromObject(old)
	patchedOld := false
	advanced := false
	rollout := createTestReconcilerWithStatus(dgd, withObjects(old, target), withInterceptor(interceptor.Funcs{
		List: func(ctx context.Context, kubeClient client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			// Let the first DCD list see the old count before subsequent reads see the new one.
			if err := kubeClient.List(ctx, list, opts...); err != nil {
				return err
			}
			if _, isDCDList := list.(*nvidiacomv1beta1.DynamoComponentDeploymentList); !isDCDList || advanced {
				return nil
			}
			advanced = true
			if err := kubeClient.Get(ctx, oldKey, old); err != nil {
				return err
			}
			old.Spec.Replicas = new(int32(1))
			return kubeClient.Update(ctx, old)
		},
		Patch: func(ctx context.Context, kubeClient client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
			// Observe writes to A without interfering with synchronization of B.
			if _, isDCD := obj.(*nvidiacomv1beta1.DynamoComponentDeployment); isDCD && client.ObjectKeyFromObject(obj) == oldKey {
				patchedOld = true
			}
			return kubeClient.Patch(ctx, obj, patch, opts...)
		},
	}))

	t.Log("Render the failed pass without scaling A back up and still report A's ready replica")
	result, err := newTestComponentWorkloadsReconciler(rollout).Reconcile(t.Context(), dgd, nvidiacomv1beta1.RollingUpdatePhaseFailed, nil, nil)
	require.NoError(t, err)
	require.True(t, advanced)
	assert.False(t, patchedOld)
	require.NoError(t, rollout.Get(t.Context(), oldKey, old))
	assert.Equal(t, int32(1), *old.Spec.Replicas)
	assert.Equal(t, new(int32(1)), result.ComponentStatus["worker"].ReadyReplicas)
	require.NoError(t, rollout.Get(t.Context(), client.ObjectKeyFromObject(target), target))
	assert.Equal(t, int32(1), *target.Spec.Replicas)
}

func TestFailedRolloutWorkloadsPreserveReplacementScale(t *testing.T) {
	for _, test := range []struct {
		name         string
		scaleOnWrite bool
	}{
		{name: "scale after rollout context read"},
		{name: "scale after sync observation", scaleOnWrite: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Seed both worker generations and normalize the replacement spec before injecting a race")
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: commonconsts.ComponentTypeWorker, Replicas: new(int32(3))},
			})
			dgd.Annotations = map[string]string{commonconsts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
			old := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 2)
			targetHash := betaDGDWorkersSpecHash(t, dgd)
			target := deadlineTestWorkerDCD(t, dgd, targetHash, 1)
			targetKey := client.ObjectKeyFromObject(target)
			injectScale := false
			scaleReplacement := func(ctx context.Context, kubeClient client.Client) error {
				injectScale = false
				latest := &nvidiacomv1beta1.DynamoComponentDeployment{}
				if err := kubeClient.Get(ctx, targetKey, latest); err != nil {
					return err
				}
				latest.Spec.Replicas = new(int32(2))
				return kubeClient.Update(ctx, latest)
			}
			rollout := createTestReconcilerWithStatus(dgd, withObjects(old, target), withInterceptor(interceptor.Funcs{
				Get: func(ctx context.Context, kubeClient client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if err := kubeClient.Get(ctx, key, obj, opts...); err != nil {
						return err
					}
					if _, isDCD := obj.(*nvidiacomv1beta1.DynamoComponentDeployment); isDCD && key == targetKey && injectScale && !test.scaleOnWrite {
						return scaleReplacement(ctx, kubeClient)
					}
					return nil
				},
				Update: func(ctx context.Context, kubeClient client.WithWatch, obj client.Object, opts ...client.UpdateOption) error {
					if _, isDCD := obj.(*nvidiacomv1beta1.DynamoComponentDeployment); isDCD && client.ObjectKeyFromObject(obj) == targetKey && injectScale && test.scaleOnWrite {
						if err := scaleReplacement(ctx, kubeClient); err != nil {
							return err
						}
					}
					return kubeClient.Update(ctx, obj, opts...)
				},
			}))
			workloads := newTestComponentWorkloadsReconciler(rollout)
			const failed = nvidiacomv1beta1.RollingUpdatePhaseFailed
			_, err := workloads.Reconcile(t.Context(), dgd, failed, nil, nil)
			require.NoError(t, err)
			require.NoError(t, rollout.Get(t.Context(), targetKey, target))
			require.Equal(t, new(int32(1)), target.Spec.Replicas)
			require.Nil(t, target.Spec.ScalingAdapter)

			t.Log("Change autoscaling ownership without changing the worker generation")
			dgd.Spec.Components[0].ScalingAdapter = &nvidiacomv1beta1.ScalingAdapter{}
			require.Equal(t, targetHash, betaDGDWorkersSpecHash(t, dgd))
			injectScale = true
			_, err = workloads.Reconcile(t.Context(), dgd, failed, nil, nil)
			require.False(t, injectScale, "expected the concurrent scale-up to run")
			if test.scaleOnWrite {
				t.Log("Reject the stale update and leave the committed scale-up untouched")
				require.True(t, apierrors.IsConflict(err), "expected an update conflict, got %v", err)
				require.NoError(t, rollout.Get(t.Context(), targetKey, target))
				require.Equal(t, new(int32(2)), target.Spec.Replicas)
				require.Nil(t, target.Spec.ScalingAdapter)

				t.Log("Retry from a fresh observation")
				_, err = workloads.Reconcile(t.Context(), dgd, failed, nil, nil)
			}
			require.NoError(t, err)

			t.Log("Verify the replacement receives the unrelated spec change but keeps the new scale")
			require.NoError(t, rollout.Get(t.Context(), targetKey, target))
			assert.Equal(t, new(int32(2)), target.Spec.Replicas)
			assert.NotNil(t, target.Spec.ScalingAdapter)
		})
	}
}

func TestFailedRolloutKeepsReadyReasonOnSharedResourcesError(t *testing.T) {
	t.Log("Compare later shared-resource errors before and at the rollout deadline")
	for _, test := range []struct {
		name    string
		elapsed time.Duration
		phase   nvidiacomv1beta1.RollingUpdatePhase
	}{
		{name: "before expiry", elapsed: 29 * time.Second, phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress},
		{name: "at expiry", elapsed: 30 * time.Second, phase: nvidiacomv1beta1.RollingUpdatePhaseFailed},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Configure a timed attempt and a shared RBAC step that will fail after rollout reconciliation")
			start := time.Unix(1000, 0)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: commonconsts.ComponentTypeWorker},
			})
			dgd.Annotations = map[string]string{
				commonconsts.AnnotationCurrentWorkerHashV2:                      testOldWorkerHash,
				commonconsts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "30",
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: &metav1.Time{Time: start},
			}
			program := createTestDGDReconcilerWithStatus(dgd).newComponentProgram()
			program.rollout.now = func() time.Time { return start.Add(test.elapsed) }

			t.Log("Return the shared-resource error and prefer the deadline reason only on rollout failure")
			result, err := program.Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
			require.ErrorContains(t, err, "planner ClusterRole name is required")
			require.NotNil(t, result.Status.RollingUpdate)
			assert.Equal(t, test.phase, result.Status.RollingUpdate.Phase)
			ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
			require.NotNil(t, ready)
			assert.Equal(t, metav1.ConditionFalse, ready.Status)
			if test.phase == nvidiacomv1beta1.RollingUpdatePhaseFailed {
				assert.Equal(t, string(reasonRollingUpdateDeadlineExceeded), ready.Reason)
			} else {
				assert.Equal(t, string(reasonFailedToReconcileResources), ready.Reason)
			}
			assert.Equal(t, err.Error(), ready.Message)
		})
	}
}

// observeDeadlineWorkerReplicas records observed replica counts as the DCD controller would.
// Both t and kubeClient must be non-nil.
func observeDeadlineWorkerReplicas(t *testing.T, kubeClient client.Client, key client.ObjectKey, replicas int32) *nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()

	dcd := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, kubeClient.Get(t.Context(), key, dcd))
	dcd.Status.ObservedGeneration = dcd.Generation
	dcd.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{
		Replicas:          replicas,
		ReadyReplicas:     &replicas,
		AvailableReplicas: &replicas,
	}
	meta.SetStatusCondition(&dcd.Status.Conditions, metav1.Condition{
		Type:               nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
		Status:             metav1.ConditionTrue,
		ObservedGeneration: dcd.Generation,
		Reason:             "ReplicasAvailable",
	})
	require.NoError(t, kubeClient.Status().Update(t.Context(), dcd))
	return dcd
}

func TestComponentWorkloadsReconciler_PreserveExistingDCDState(t *testing.T) {
	tests := []struct {
		name             string
		dcdName          string
		componentType    nvidiacomv1beta1.ComponentType
		rolloutPhase     nvidiacomv1beta1.RollingUpdatePhase
		exists           bool
		existingReplicas *int32
		checkpointInfo   *checkpoint.CheckpointInfo
		wantFramework    string
		wantReplicas     *int32
	}{
		{
			name:             "existing DCD preserves its immutable stored backend",
			dcdName:          "vllm-disagg-planner-frontend",
			componentType:    nvidiacomv1beta1.ComponentTypeFrontend,
			rolloutPhase:     nvidiacomv1beta1.RollingUpdatePhaseFailed,
			exists:           true,
			existingReplicas: new(int32(2)),
			wantFramework:    "",
			wantReplicas:     new(int32(5)),
		},
		{
			name:             "existing DCD follows automatic wait policy while native capture is pending",
			dcdName:          "vllm-disagg-planner-decode-2dad72b9",
			componentType:    nvidiacomv1beta1.ComponentTypeWorker,
			exists:           true,
			existingReplicas: new(int32(2)),
			checkpointInfo: &checkpoint.CheckpointInfo{
				Enabled:          true,
				Exists:           true,
				AutomaticCapture: true,
				StartupPolicy:    nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
			wantFramework: "",
			wantReplicas:  new(int32(0)),
		},
		{
			name:             "explicit pending snapshot applies wait policy to an existing DCD",
			dcdName:          "vllm-disagg-planner-decode-explicit",
			componentType:    nvidiacomv1beta1.ComponentTypeWorker,
			exists:           true,
			existingReplicas: new(int32(2)),
			checkpointInfo: &checkpoint.CheckpointInfo{
				Enabled:       true,
				Exists:        true,
				StartupPolicy: nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
			wantFramework: "",
			wantReplicas:  new(int32(0)),
		},
		{
			name:    "new DCD keeps its inferred backend and remains gated",
			dcdName: "vllm-disagg-planner-vllmdecodeworker-new",
			checkpointInfo: &checkpoint.CheckpointInfo{
				Enabled:          true,
				AutomaticCapture: true,
				StartupPolicy:    nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
			wantFramework: "vllm",
			wantReplicas:  new(int32(0)),
		},
		{
			name:             "failed worker keeps observed replicas despite checkpoint gating",
			dcdName:          "failed-worker",
			componentType:    nvidiacomv1beta1.ComponentTypeWorker,
			rolloutPhase:     nvidiacomv1beta1.RollingUpdatePhaseFailed,
			exists:           true,
			existingReplicas: new(int32(2)),
			checkpointInfo: &checkpoint.CheckpointInfo{
				Enabled:       true,
				Exists:        true,
				StartupPolicy: nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
			wantReplicas: new(int32(2)),
		},
		{
			name:          "failed worker keeps unset observed replicas",
			dcdName:       "failed-worker",
			componentType: nvidiacomv1beta1.ComponentTypeWorker,
			rolloutPhase:  nvidiacomv1beta1.RollingUpdatePhaseFailed,
			exists:        true,
		},
		{
			name:          "missing failed worker starts at zero",
			dcdName:       "failed-worker",
			componentType: nvidiacomv1beta1.ComponentTypeWorker,
			rolloutPhase:  nvidiacomv1beta1.RollingUpdatePhaseFailed,
			wantFramework: "vllm",
			wantReplicas:  new(int32(0)),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build the desired DCD and any existing immutable API state")
			var observed *nvidiacomv1beta1.DynamoComponentDeployment
			if tt.exists {
				observed = &nvidiacomv1beta1.DynamoComponentDeployment{
					Name: tt.dcdName, Namespace: "jsm",
					Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
							ComponentType: tt.componentType,
							Replicas:      tt.existingReplicas,
						},
					},
				}
			}
			workloads := &componentWorkloadsReconciler{}
			desired := &nvidiacomv1beta1.DynamoComponentDeployment{
				Name: tt.dcdName, Namespace: "jsm",
				Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: "vllm",
					DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentType: tt.componentType,
						Replicas:      new(int32(5)),
					},
				},
			}

			t.Log("Apply checkpoint gating, then carry forward the observed state")
			require.NoError(t, workloads.applyCheckpointStartupPolicy(desired, tt.checkpointInfo))
			preserveExistingDCDState(desired, observed, tt.rolloutPhase)

			t.Log("Verify checkpoint gating only yields to observed replica counts for failed workers")
			assert.Equal(t, tt.wantFramework, desired.Spec.BackendFramework)
			assert.Equal(t, tt.wantReplicas, desired.Spec.Replicas)
		})
	}
}

func TestComponentWorkloadsReconciler_ApplyCheckpointStartupPolicy(t *testing.T) {
	workloads := &componentWorkloadsReconciler{}
	tests := []struct {
		name                  string
		replicas              int32
		podTemplate           *corev1.PodTemplateSpec
		checkpointInfo        checkpoint.CheckpointInfo
		wantReplicas          int32
		wantStartupPolicy     nvidiacomv1beta1.CheckpointStartupPolicy
		wantCandidate         bool
		wantCompatibilityHash bool
	}{
		{
			name:     "unready explicit snapshot gates replicas under wait policy",
			replicas: 3,
			checkpointInfo: checkpoint.CheckpointInfo{
				Enabled:        true,
				Exists:         true,
				Ready:          false,
				CheckpointName: "checkpoint-name",
				StartupPolicy:  nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
			wantReplicas:      0,
			wantStartupPolicy: nvidiacomv1beta1.CheckpointStartupPolicyWaitForCheckpoint,
		},
		{
			name:     "pending explicit snapshot under wait policy keeps compatibility hash and gates replicas",
			replicas: 3,
			checkpointInfo: checkpoint.CheckpointInfo{
				Enabled:                   true,
				Exists:                    true,
				Ready:                     false,
				CheckpointName:            "snapshot-name",
				StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
				SnapshotCompatibilityHash: "compatibility-v1",
			},
			wantReplicas:          0,
			wantStartupPolicy:     nvidiacomv1beta1.CheckpointStartupPolicyWaitForCheckpoint,
			wantCompatibilityHash: true,
		},
		{
			name:     "ready explicit snapshot under wait policy stamps candidate and compatibility hash",
			replicas: 2,
			checkpointInfo: checkpoint.CheckpointInfo{
				Enabled:                   true,
				Exists:                    true,
				Ready:                     true,
				CheckpointName:            "snapshot-name",
				StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
				SnapshotCompatibilityHash: "compatibility-v1",
				NativeSnapshot: &checkpoint.ResolvedPodSnapshot{
					UID:                  types.UID("snapshot-uid"),
					BoundContentName:     "content-a",
					CompatibilityVersion: commonconsts.SnapshotCompatibilityVersion,
					GMSMode:              commonconsts.SnapshotGMSModeDisabled,
				},
			},
			wantReplicas:          2,
			wantStartupPolicy:     nvidiacomv1beta1.CheckpointStartupPolicyWaitForCheckpoint,
			wantCandidate:         true,
			wantCompatibilityHash: true,
		},
		{
			name:     "pending explicit snapshot carries compatibility without becoming a restore candidate",
			replicas: 2,
			checkpointInfo: checkpoint.CheckpointInfo{
				Enabled:                   true,
				Exists:                    true,
				Ready:                     false,
				CheckpointName:            "snapshot-name",
				StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyImmediate,
				SnapshotCompatibilityHash: "compatibility-v1",
			},
			wantReplicas:          2,
			wantStartupPolicy:     nvidiacomv1beta1.CheckpointStartupPolicyImmediate,
			wantCompatibilityHash: true,
		},
		{
			name:     "ready snapshot stamps pinned candidate metadata",
			replicas: 2,
			checkpointInfo: checkpoint.CheckpointInfo{
				Enabled:                   true,
				Exists:                    true,
				Ready:                     true,
				CheckpointName:            "snapshot-name",
				StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyImmediate,
				SnapshotCompatibilityHash: "compatibility-v1",
				NativeSnapshot: &checkpoint.ResolvedPodSnapshot{
					UID:                  types.UID("snapshot-uid"),
					BoundContentName:     "content-a",
					CompatibilityVersion: commonconsts.SnapshotCompatibilityVersion,
					GMSMode:              commonconsts.SnapshotGMSModeDisabled,
				},
			},
			wantReplicas:          2,
			wantStartupPolicy:     nvidiacomv1beta1.CheckpointStartupPolicyImmediate,
			wantCandidate:         true,
			wantCompatibilityHash: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a generated DCD and its resolved checkpoint observation")
			dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
				Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						Replicas:    new(tt.replicas),
						PodTemplate: tt.podTemplate,
					},
				},
			}

			t.Log("Apply the checkpoint startup policy before synchronizing the DCD")
			require.NoError(t, workloads.applyCheckpointStartupPolicy(dcd, &tt.checkpointInfo))

			t.Log("Verify the child checkpoint reference, startup policy, and replica gate")
			require.NotNil(t, dcd.Spec.Experimental)
			require.NotNil(t, dcd.Spec.Experimental.Checkpoint)
			require.NotNil(t, dcd.Spec.Experimental.Checkpoint.CheckpointRef)
			assert.Equal(t, tt.checkpointInfo.CheckpointName, *dcd.Spec.Experimental.Checkpoint.CheckpointRef)
			assert.Nil(t, dcd.Spec.Experimental.Checkpoint.Identity)
			assert.Nil(t, dcd.Spec.Experimental.Checkpoint.Job)
			assert.Equal(t, tt.wantStartupPolicy, dcd.Spec.Experimental.Checkpoint.StartupPolicy)
			assert.Equal(t, tt.wantReplicas, *dcd.Spec.Replicas)
			if tt.wantCompatibilityHash {
				require.NotNil(t, dcd.Spec.PodTemplate)
				assert.Equal(t, "compatibility-v1", dcd.Spec.PodTemplate.Annotations[commonconsts.SnapshotCandidateCompatibilityHashAnnotation])
			}
			if !tt.wantCandidate {
				if dcd.Spec.PodTemplate != nil {
					assert.NotContains(t, dcd.Spec.PodTemplate.Annotations, commonconsts.CheckpointRestoreCandidateAnnotation)
				}
				return
			}

			t.Log("Verify a Ready snapshot publishes stable restore-candidate metadata under every startup policy")
			assert.Equal(t, commonconsts.KubeLabelValueTrue, dcd.Spec.PodTemplate.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation])
			assert.Equal(t, tt.checkpointInfo.CheckpointName, dcd.Spec.PodTemplate.Annotations[commonconsts.CheckpointNameAnnotation])
			assert.Equal(t, commonconsts.MainContainerName, dcd.Spec.PodTemplate.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation])
		})
	}
}

func TestComponentWorkloadsReconciler_ApplyPendingAutomaticSnapshotPolicy(t *testing.T) {
	tests := []struct {
		name          string
		startupPolicy nvidiacomv1alpha1.CheckpointStartupPolicy
		wantReplicas  int32
	}{
		{
			name:          "immediate keeps cold-start replicas",
			startupPolicy: nvidiacomv1alpha1.CheckpointStartupPolicyImmediate,
			wantReplicas:  2,
		},
		{
			name:          "wait gates replicas",
			startupPolicy: nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			wantReplicas:  0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a generated DCD while its automatic SnapshotJob has no artifact")
			dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
				Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						Replicas: new(int32(2)),
					},
				},
			}
			info := &checkpoint.CheckpointInfo{
				Enabled:                   true,
				AutomaticCapture:          true,
				StartupPolicy:             tt.startupPolicy,
				SnapshotCompatibilityHash: "compatibility-v1",
				AutomaticSnapshotJob: &checkpoint.SnapshotJobReference{
					Name: "checkpoint-worker",
					UID:  types.UID("snapshot-job-uid"),
				},
			}

			t.Log("Apply startup behavior before a PodSnapshot reference exists")
			reconciler := &componentWorkloadsReconciler{}
			require.NoError(t, reconciler.applyCheckpointStartupPolicy(dcd, info))

			t.Log("Verify every startup policy preserves the automatic job identity")
			assert.Equal(t, tt.wantReplicas, *dcd.Spec.Replicas)
			if dcd.Spec.Experimental != nil && dcd.Spec.Experimental.Checkpoint != nil {
				assert.Nil(t, dcd.Spec.Experimental.Checkpoint.CheckpointRef)
			}
			require.NotNil(t, dcd.Spec.PodTemplate)
			assert.Equal(t, commonconsts.KubeLabelValueTrue,
				dcd.Spec.PodTemplate.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation])
			assert.Equal(t, commonconsts.RestoreCandidateSourceSnapshotJob,
				dcd.Spec.PodTemplate.Annotations[commonconsts.RestoreCandidateSourceKindAnnotation])
			assert.Equal(t, "snapshot-job-uid",
				dcd.Spec.PodTemplate.Annotations[commonconsts.SnapshotJobCandidateUIDAnnotation])
		})
	}
}

// TestComponentWorkloadsReconciler_FirstGenMultinodeStampsWorkerHash guards the full
// render path for brand-new multinode DGDs. The DGD has no worker hash annotations
// (first generation), so workerHashForDCDGeneration must return the v2 hash — not "".
// A regression here deadlocks: the commit gate waits for a DCD labelled H while the
// renderer writes one labelled "", and the two never match.
func TestComponentWorkloadsReconciler_FirstGenMultinodeStampsWorkerHash(t *testing.T) {
	t.Log("Build a brand-new multinode DGD with no worker hash annotations")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
		},
		"decode": {
			ComponentType: commonconsts.ComponentTypeWorker,
			Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
		},
	})

	expectedHash := betaDGDWorkersSpecHash(t, dgd)

	t.Log("Wire the component workloads reconciler backed by a fake client seeded with only the DGD")
	r := createTestDGDReconcilerWithStatus(dgd)
	rollout := newDGDWorkerRolloutReconciler(r.Client, r.Recorder)
	workloads := newComponentWorkloadsReconciler(r.Client, r.Recorder, rollout)

	t.Log("Do not initialize the current hash before any worker DCD is observed")
	program := &componentProgram{rollout: rollout}
	status := dgd.DeepCopy().Status
	_, rolloutErr := program.reconcileWorkerRollout(context.Background(), dgd, &status)
	require.NoError(t, rolloutErr)
	assert.Empty(t, dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])

	t.Log("Reconcile: every generated worker DCD must carry the computed hash in its label and name")
	_, err := workloads.Reconcile(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate), nil, nil)
	require.NoError(t, err)

	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, r.Client.List(context.Background(), dcdList, client.InNamespace(dgd.Namespace)))

	var workerDCDs []*nvidiacomv1beta1.DynamoComponentDeployment
	for i := range dcdList.Items {
		dcd := &dcdList.Items[i]
		if dynamo.IsWorkerComponent(string(dcd.Spec.ComponentType)) {
			workerDCDs = append(workerDCDs, dcd)
		}
	}
	require.Len(t, workerDCDs, 2, "both worker components must produce a DCD")

	for _, dcd := range workerDCDs {
		assert.Equal(t, expectedHash, dcd.Labels[commonconsts.KubeLabelDynamoWorkerHash],
			"DCD %s must carry the worker hash label", dcd.Name)
		assert.True(t, strings.HasSuffix(dcd.Name, expectedHash),
			"DCD %s must have the worker hash as name suffix", dcd.Name)
	}

	t.Log("Initialize the first generation once both DCDs are visible, without requiring readiness")
	_, rolloutErr = program.reconcileWorkerRollout(context.Background(), dgd, &status)
	require.NoError(t, rolloutErr)
	assert.Equal(t, expectedHash, dgd.Annotations[commonconsts.AnnotationCurrentWorkerHashV2])
	assert.Nil(t, status.RollingUpdate)
}

// TestComponentWorkloadsReconciler_RemovedWorkerComponentDrainedToZero guards the
// drain path for a component that has been removed from the DGD spec mid-rollout.
// Without the fix, buildRollingUpdateContext only iterates desired components, so
// the removed component never gets a target in OldWorkerReplicaTargetsByComponent.
// scaleOldWorkerDCDs then skips it, the DCD stays at 1, and completeRollingUpdate
// can never drain-and-delete it — permanently stalling the rollout.
func TestComponentWorkloadsReconciler_RemovedWorkerComponentDrainedToZero(t *testing.T) {
	t.Log("Compute the old hash from the full two-component DGD that existed before the removal")
	fullDGD := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: commonconsts.ComponentTypeWorker},
		"decode":  {ComponentType: commonconsts.ComponentTypeWorker},
	})
	oldHash := betaDGDWorkersSpecHash(t, fullDGD)

	t.Log("Build the reduced DGD with decode removed; annotate it with the old hash to signal an active rollout")
	reducedDGD := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: commonconsts.ComponentTypeWorker},
	})
	reducedDGD.Annotations = map[string]string{
		commonconsts.AnnotationCurrentWorkerHashV2: oldHash,
	}

	t.Log("Seed the fake cache with old-gen DCDs for both prefill and decode carrying the old hash")
	prefillOldDCD := createTestDCD(t, reducedDGD, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name: "test-dgd-prefill-" + oldHash, Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ServiceName:   "prefill",
				Replicas:      new(int32(1)),
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					commonconsts.KubeLabelDynamoWorkerHash:          oldHash,
				},
			},
		},
	})
	decodeOldDCD := createTestDCD(t, reducedDGD, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name: "test-dgd-decode-" + oldHash, Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ServiceName:   "decode",
				Replicas:      new(int32(1)),
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					commonconsts.KubeLabelDynamoWorkerHash:          oldHash,
				},
			},
		},
	})

	r := createTestDGDReconcilerWithStatus(reducedDGD, withObjects(prefillOldDCD, decodeOldDCD))
	rollout := newDGDWorkerRolloutReconciler(r.Client, r.Recorder)
	workloads := newComponentWorkloadsReconciler(r.Client, r.Recorder, rollout)

	t.Log("Reconcile: the removed decode component must be targeted at zero replicas")
	_, err := workloads.Reconcile(context.Background(), reducedDGD, rollingUpdatePhase(reducedDGD.Status.RollingUpdate), nil, nil)
	require.NoError(t, err)

	t.Log("Verify the decode old DCD has been patched to zero replicas so the rollout can drain and complete")
	gotDCD := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, r.Client.Get(context.Background(),
		client.ObjectKeyFromObject(decodeOldDCD), gotDCD))
	require.NotNil(t, gotDCD.Spec.Replicas, "decode old DCD must have an explicit replica count")
	assert.Equal(t, int32(0), *gotDCD.Spec.Replicas,
		"decode old DCD must be scaled to zero so completeRollingUpdate can drain and delete it")
}
