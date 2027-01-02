/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"cmp"
	"context"
	"errors"
	"maps"
	"slices"
	"time"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	ctrl "sigs.k8s.io/controller-runtime"
)

// Keep transient errors from delaying an active scheduling deadline indefinitely.
const pipelineRequestDeadlineRetryInterval = 5 * time.Second

// pipelineRequestDeadlines examines one workload's selected, owned requests without I/O.
// secondsByModel supplies each model's component deadline; nil means unlimited.
// next carries the earliest deadline from any previously examined workloads.
// Creation time bounds the initial wait for the scheduler. On reused requests,
// the scheduler-supplied start takes precedence for later scheduling cycles.
func pipelineRequestDeadlines(requests map[string]*lpxv1alpha1.LPUPipelineRequest, secondsByModel map[string]*int64, next time.Time) ([]*lpxv1alpha1.LPUPipelineRequest, time.Time) {
	if len(secondsByModel) == 0 {
		return nil, next
	}

	var expired []*lpxv1alpha1.LPUPipelineRequest
	now := time.Now()
	for _, request := range requests {
		seconds := secondsByModel[request.Annotations[pipelineRequestModelAnnotation]]
		if seconds == nil || !request.DeletionTimestamp.IsZero() || isPipelineRequestDeadlineExempt(request) {
			continue
		}

		// Desired requests awaiting publication have neither timestamp yet.
		started := pipelineRequestSchedulingStartedAt(request)
		if started.IsZero() {
			continue
		}

		// Track each request's expiration and the earliest remaining deadline.
		deadline := started.Add(time.Duration(*seconds) * time.Second)
		if !now.Before(deadline) {
			expired = append(expired, request)
		} else if next.IsZero() || deadline.Before(next) {
			next = deadline
		}
	}
	return expired, next
}

// pipelineRequestSchedulingStartedAt returns the scheduler's nonzero cycle start,
// or creation time while waiting for the scheduler. request must be non-nil.
func pipelineRequestSchedulingStartedAt(request *lpxv1alpha1.LPUPipelineRequest) time.Time {
	if request.Status == nil || request.Status.SchedulingStartedAt.IsZero() {
		return request.CreationTimestamp.Time
	}
	return request.Status.SchedulingStartedAt.Time
}

// isPipelineRequestDeadlineExempt recognizes current receipts outside the scheduling timer.
// This is not a readiness test: NoFit is still pending, and Bound can later return to Pending.
// request is non-nil; stale receipts cannot exempt its current generation.
func isPipelineRequestDeadlineExempt(request *lpxv1alpha1.LPUPipelineRequest) bool {
	if request.Status == nil || request.Status.ObservedGeneration == nil ||
		*request.Status.ObservedGeneration != request.Generation {
		return false
	}
	switch request.Status.Phase {
	case lpxv1alpha1.RequestPhaseBound, lpxv1alpha1.RequestPhaseNoFit, lpxv1alpha1.RequestPhaseUnsupported:
		return true
	case lpxv1alpha1.RequestPhaseDegraded, lpxv1alpha1.RequestPhaseReleasing, lpxv1alpha1.RequestPhaseReleased:
		committed := request.Status.Committed
		return committed != nil && committed.Execution.AcceptedGeneration != nil &&
			*committed.Execution.AcceptedGeneration == request.Generation
	default:
		return false
	}
}

// requeueForPipelineRequestDeadline preserves deadline wakes and bounds error retries.
// Without a deadline, errors discard unrelated wakeups and use controller-runtime backoff.
// The caller retains the error until status persistence succeeds.
func requeueForPipelineRequestDeadline(
	deadlineAt time.Time,
	result ctrl.Result,
	reconcileErr error,
) ctrl.Result {
	if deadlineAt.IsZero() {
		if reconcileErr != nil {
			return ctrl.Result{}
		}
		return result
	}
	delay := time.Until(deadlineAt)
	if reconcileErr != nil {
		if delay <= 0 || delay > pipelineRequestDeadlineRetryInterval {
			delay = pipelineRequestDeadlineRetryInterval
		}
		return ctrl.Result{RequeueAfter: delay}
	}
	if delay <= 0 {
		delay = time.Nanosecond
	}
	if result.RequeueAfter <= 0 || delay < result.RequeueAfter {
		result.RequeueAfter = delay
	}
	return result
}

// reconcileSchedulingFailure records graph-wide failure before deadline cleanup.
// Each workload removes only its own expired suffix; omitted replicas retain
// external capacity ownership. All configured groups have been observed.
// deployment and requests are validated observations; replica counts are keyed by PCSG name.
func (r *graphReconciler) reconcileSchedulingFailure(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	explicitReplicas map[string]*int32,
	intent map[string]workloadRequests,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
	expired []*lpxv1alpha1.LPUPipelineRequest,
	scalingBlocked bool,
) (ctrl.Result, error) {
	// Persist evidence covering every expired cycle before deleting any expired request.
	if !schedulingFailureCoversPipelineRequests(deployment, expired) {
		starts := make(map[string][]int64)
		for _, request := range requests {
			if request.DeletionTimestamp.IsZero() && coveredCycle(deployment, request) {
				recordSchedulingStart(starts, request)
			}
		}
		for _, request := range expired {
			recordSchedulingStart(starts, request)
		}
		deployment.Status.FailedSchedulingStarts = starts
		setSchedulingFailedCondition(deployment, true)
		return ctrl.Result{RequeueAfter: time.Nanosecond}, nil
	}
	setSchedulingFailedCondition(deployment, false)

	// Ordinals belong to one workload.
	expiredByGroup := make(map[string][]*lpxv1alpha1.LPUPipelineRequest)
	for _, request := range expired {
		name := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name
		expiredByGroup[name] = append(expiredByGroup[name], request)
	}
	var cleanupErr error
	// An interior failure in one workload does not prevent another workload's suffix cleanup.
	for _, name := range slices.Sorted(maps.Keys(expiredByGroup)) {
		// Preserve owned suffixes until their capacity can be reduced before deletion.
		if scalingBlocked && explicitReplicas[name] != nil {
			continue
		}
		if err := r.reconcileExpiredPipelineRequests(ctx, pcsgs[name], intent[name].observed(requests, expiredByGroup[name]), expiredByGroup[name], explicitReplicas[name] != nil); err != nil {
			cleanupErr = errors.Join(cleanupErr, err)
		}
	}
	return ctrl.Result{}, cleanupErr
}

// reconcileExpiredPipelineRequests removes only complete expired trailing replicas.
// pcsg must be non-nil; it and all requests are already validated against their PCS.
// No PodCliques are deleted for interior failures.
// manageReplicas is false for omitted DGD replicas: external scaling retains capacity ownership.
func (r *graphReconciler) reconcileExpiredPipelineRequests(
	ctx context.Context,
	pcsg *grovev1alpha1.PodCliqueScalingGroup,
	requests []*lpxv1alpha1.LPUPipelineRequest,
	expired []*lpxv1alpha1.LPUPipelineRequest,
	manageReplicas bool,
) error {
	// Use the observed capacity to decide which ordinals are safe to remove.
	var minimum *int32
	if manageReplicas {
		minimum = pcsg.Spec.MinAvailable
	}
	replicas, removed := expiredPipelineRequestSuffix(requests, expired, pcsg.Spec.Replicas, minimum)
	if len(removed) == 0 {
		return nil
	}

	// Persist the lower PCSG count before asynchronous LPR/pod cleanup starts.
	if manageReplicas {
		if _, err := scaleDownPodCliqueScalingGroup(ctx, r, pcsg, replicas); err != nil {
			return err
		}
	}

	return r.deletePipelineRequests(ctx, removed)
}

// Cleanup requires every live or still-published ordinal from the first
// expiry onward to have expired. A prior pass may already have removed some
// requests above live capacity. Delete siblings first to preserve evidence.
func expiredPipelineRequestSuffix(
	requests []*lpxv1alpha1.LPUPipelineRequest,
	expired []*lpxv1alpha1.LPUPipelineRequest,
	replicas int32, minimum *int32,
) (int32, []*lpxv1alpha1.LPUPipelineRequest) {
	if len(expired) == 0 {
		return replicas, nil
	}
	failedReplicas := make(map[int64]bool, len(expired))
	expiredNames := make(map[string]bool, len(expired))
	first := expired[0].Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex
	for _, request := range expired {
		ordinal := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex
		first = min(first, ordinal)
		failedReplicas[ordinal] = true
		expiredNames[request.Name] = true
	}
	for ordinal := first; ordinal < int64(replicas); ordinal++ {
		if !failedReplicas[ordinal] {
			return replicas, nil
		}
	}
	siblings := make([]*lpxv1alpha1.LPUPipelineRequest, 0, len(requests))
	for _, request := range requests {
		replica := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex

		if replica < first {
			continue
		}
		if !failedReplicas[replica] {
			return replicas, nil
		}
		if !expiredNames[request.Name] {
			siblings = append(siblings, request)
		}
	}
	// A failed delete must leave a contiguous live suffix for the next pass.
	slices.SortFunc(siblings, func(a, b *lpxv1alpha1.LPUPipelineRequest) int { return cmp.Compare(a.Name, b.Name) })
	removed := append(siblings, expired...)
	slices.SortFunc(removed[len(siblings):], func(a, b *lpxv1alpha1.LPUPipelineRequest) int {
		return cmp.Or(cmp.Compare(a.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex, b.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex), cmp.Compare(a.Name, b.Name))
	})
	remaining := min(replicas, int32(first))
	if minimum != nil && remaining > 0 && remaining < *minimum {
		remaining = min(*minimum, replicas)
		removed = slices.DeleteFunc(removed, func(req *lpxv1alpha1.LPUPipelineRequest) bool {
			return req.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex < int64(remaining)
		})
	}
	return remaining, removed
}
