// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// mergeLPXChildStatus composes a current LGD observation into the ordinary
// Grove result. The outer DGD controller remains the only status writer.
// source selects LPX and child is the nonnil result of a successful handoff.
// The result reuses the child's component status.
func mergeLPXChildStatus(
	source *v1beta1.DynamoGraphDeployment,
	child *v1alpha1.LPXGraphDeployment,
	ordinary ReconcileResult,
) ReconcileResult {
	components := lpx.Components(source)
	groups := lpx.ComponentGroups(source)
	if ordinary.ComponentStatus == nil {
		ordinary.ComponentStatus = make(map[string]v1beta1.ComponentReplicaStatus)
	}
	current := child.DeletionTimestamp.IsZero()
	observed := current && child.Status.ObservedGeneration == child.Generation
	for _, component := range components {
		if observed {
			if observedStatus, found := child.Status.Components[component.ComponentName]; found {
				ordinary.ComponentStatus[component.ComponentName] = observedStatus.ComponentReplicaStatus
				continue
			}
		}
		// A component that owns a workload scales as its group; a shared draft is one clique of its target.
		kind := v1beta1.ComponentKindPodClique
		if _, owns := groups[component.ComponentName]; owns {
			kind = v1beta1.ComponentKindPodCliqueScalingGroup
		}
		ordinary.ComponentStatus[component.ComponentName] = v1beta1.ComponentReplicaStatus{ComponentKind: kind}
	}

	// A current failure is actionable even if reconciliation did not finish.
	if current {
		ready := meta.FindStatusCondition(child.Status.Conditions, "Ready")
		if ordinary.State != v1beta1.DGDStateFailed && ready != nil &&
			ready.ObservedGeneration == child.Generation && ready.Status == metav1.ConditionFalse &&
			ready.Reason == v1alpha1.LPXReadyReasonFailed {
			ordinary.State = v1beta1.DGDStateFailed
			ordinary.Reason, ordinary.Message = Reason(ready.Reason), Message(ready.Message)
			return ordinary
		}
		if observed && ready != nil && ready.ObservedGeneration == child.Generation && ready.Status == metav1.ConditionTrue {
			return ordinary
		}
		if observed && ordinary.State != v1beta1.DGDStateFailed && ready != nil && ready.ObservedGeneration == child.Generation {
			ordinary.State = v1beta1.DGDStatePending
			ordinary.Reason, ordinary.Message = Reason(ready.Reason), Message(ready.Message)
			return ordinary
		}
	}
	if ordinary.State != v1beta1.DGDStateFailed {
		ordinary.State = v1beta1.DGDStatePending
		ordinary.Reason = "LPXChildPending"
		ordinary.Message = "Waiting for the current LPX engine revision and readiness"
	}
	return ordinary
}
