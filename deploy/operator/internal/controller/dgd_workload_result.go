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
	"maps"
	"sort"
	"strings"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

type Reason string
type Message string

type Resource interface {
	IsReady() (ready bool, reason string)
	GetName() string
	GetComponentStatuses() map[string]nvidiacomv1beta1.ComponentReplicaStatus
}

// ReconcileResult is the provider-neutral workload outcome consumed by the
// program that owns final DGD status projection.
type ReconcileResult struct {
	State           nvidiacomv1beta1.DGDState
	Reason          Reason
	Message         Message
	ComponentStatus map[string]nvidiacomv1beta1.ComponentReplicaStatus
	// RetuneTargetsAcknowledged observes the frontend/Planner target-lowering
	// boundary, independently of optional role projection and Pod readiness.
	RetuneTargetsAcknowledged bool
}

// clearComponentGPUShapes removes previously projected GPU shapes before a
// provider can fail while rendering a replacement.
func clearComponentGPUShapes(statuses map[string]nvidiacomv1beta1.ComponentReplicaStatus) {
	for componentName, status := range statuses {
		status.GPUsPerEngine = nil
		status.GPUsPerReplica = nil
		statuses[componentName] = status
	}
}

// clearComponentRuntimeStatuses removes previously projected runtime facts
// before a provider can fail while rendering a replacement.
func clearComponentRuntimeStatuses(statuses map[string]nvidiacomv1beta1.ComponentReplicaStatus) {
	for componentName, status := range statuses {
		status.ServedModelName = ""
		status.RuntimeComponentName = ""
		status.GPUPowerLimitWatts = nil
		statuses[componentName] = status
	}
}

// applyComponentGPUShapes projects provider-resolved shapes onto observed
// component statuses. Explicit zero distinguishes a successful non-GPU
// observation from a missing or cleared shape.
func applyComponentGPUShapes(
	statuses map[string]nvidiacomv1beta1.ComponentReplicaStatus,
	shapes map[string]dynamo.GPUShape,
) {
	for componentName, shape := range shapes {
		status, ok := statuses[componentName]
		if !ok {
			continue
		}
		status.GPUsPerEngine = new(shape.GPUsPerEngine)
		status.GPUsPerReplica = new(shape.GPUsPerReplica)
		statuses[componentName] = status
	}
}

// applyComponentRuntimeStatus projects one resolved serving-role identity onto
// an observed component status.
func applyComponentRuntimeStatus(
	status *nvidiacomv1beta1.ComponentReplicaStatus,
	runtimeStatus dynamo.ComponentRuntimeStatus,
) {
	if status == nil {
		return
	}
	status.ServedModelName = runtimeStatus.ServedModelName
	status.RuntimeComponentName = runtimeStatus.RuntimeComponentName
	status.GPUPowerLimitWatts = runtimeStatus.GPUPowerLimitWatts
}

// applyDesiredPowerCaps projects DGD intent after provider-derived status, because
// generated templates omit managed caps. dgd must be non-nil.
func applyDesiredPowerCaps(
	statuses map[string]nvidiacomv1beta1.ComponentReplicaStatus,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) {
	for componentName, cap := range dynamo.DesiredWorkerPowerCaps(dgd) {
		status, ok := statuses[componentName]
		watts, valid := dynamo.GPUPowerLimitWatts(cap)
		if !ok || !valid {
			continue
		}
		status.GPUPowerLimitWatts = new(watts)
		statuses[componentName] = status
	}
}

// applyComponentRuntimeStatuses projects provider-resolved serving-role
// identities onto observed component statuses.
func applyComponentRuntimeStatuses(
	statuses map[string]nvidiacomv1beta1.ComponentReplicaStatus,
	runtimeStatuses map[string]dynamo.ComponentRuntimeStatus,
) {
	for componentName, runtimeStatus := range runtimeStatuses {
		status, ok := statuses[componentName]
		if !ok {
			continue
		}
		applyComponentRuntimeStatus(&status, runtimeStatus)
		statuses[componentName] = status
	}
}

func checkResourcesReadiness(resources []Resource) ReconcileResult {
	// Sort resources by name to ensure deterministic ordering.
	sort.Slice(resources, func(i, j int) bool {
		return resources[i].GetName() < resources[j].GetName()
	})

	var notReadyReasons []string
	componentStatuses := make(map[string]nvidiacomv1beta1.ComponentReplicaStatus)
	for _, resource := range resources {
		ready, reason := resource.IsReady()

		resourceComponentStatuses := resource.GetComponentStatuses()
		maps.Copy(componentStatuses, resourceComponentStatuses)

		if !ready {
			notReadyReasons = append(notReadyReasons, fmt.Sprintf("%s: %s", resource.GetName(), reason))
		}
	}

	if len(notReadyReasons) == 0 {
		return ReconcileResult{
			State:           nvidiacomv1beta1.DGDStateSuccessful,
			Reason:          "all_resources_are_ready",
			Message:         Message("All resources are ready"),
			ComponentStatus: componentStatuses,
		}
	}
	return ReconcileResult{
		State:           nvidiacomv1beta1.DGDStatePending,
		Reason:          "some_resources_are_not_ready",
		Message:         Message(fmt.Sprintf("Resources not ready: %s", strings.Join(notReadyReasons, "; "))),
		ComponentStatus: componentStatuses,
	}
}

// applyComponentCrashLoops fails the graph while any DCD reports, for its
// current generation, a crash-looping container among its Pods.
func applyComponentCrashLoops(
	result ReconcileResult,
	dcds []*nvidiacomv1beta1.DynamoComponentDeployment,
) ReconcileResult {
	crashLoops := make(map[string]string, len(dcds))
	for _, dcd := range dcds {
		if dcd.Status.ObservedGeneration < dcd.Generation {
			continue
		}
		available := meta.FindStatusCondition(
			dcd.Status.Conditions,
			nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
		)
		if available == nil ||
			available.Status != metav1.ConditionFalse ||
			available.Reason != dcdReasonContainerCrashLooping {
			continue
		}
		crashLoops[dynamo.GetDCDComponentName(dcd)] = available.Message
	}
	return failCrashLoopingComponents(result, crashLoops)
}

// failCrashLoopingComponents fails the graph while crashLoops, a diagnosis by
// component name, is non-empty.
func failCrashLoopingComponents(result ReconcileResult, crashLoops map[string]string) ReconcileResult {
	if len(crashLoops) == 0 {
		return result
	}
	messages := make([]string, 0, len(crashLoops))
	for component, diagnosis := range crashLoops {
		messages = append(messages, fmt.Sprintf("Component %s is crash-looping: %s", component, diagnosis))
	}
	sort.Strings(messages)
	result.State = nvidiacomv1beta1.DGDStateFailed
	result.Reason = reasonComponentCrashLooping
	result.Message = Message(strings.Join(messages, "; "))
	return result
}

func applyCheckpointStartupReadiness(
	result ReconcileResult,
	checkpointInfos map[string]*checkpoint.CheckpointInfo,
) ReconcileResult {
	if result.State == nvidiacomv1beta1.DGDStateFailed {
		return result
	}
	var waiting []string
	for componentName, info := range checkpointInfos {
		if info == nil ||
			!info.Enabled ||
			info.StartupPolicy != nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint ||
			info.Ready {
			continue
		}
		if info.CheckpointName != "" {
			waiting = append(waiting, fmt.Sprintf("%s (%s)", componentName, info.CheckpointName))
		} else {
			waiting = append(waiting, componentName)
		}
	}
	if len(waiting) == 0 {
		return result
	}
	sort.Strings(waiting)
	result.State = nvidiacomv1beta1.DGDStatePending
	result.Reason = reasonWaitingForCheckpoint
	result.Message = Message(fmt.Sprintf("Waiting for checkpoints: %s", strings.Join(waiting, ", ")))
	return result
}
