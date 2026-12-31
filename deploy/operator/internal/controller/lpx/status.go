// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	checkpointMismatchCondition       = "CheckpointMismatch"
	downloadFailedCondition           = "ModelExpressDownloadFailed"
	checkpointDownloadFailedCondition = "ModelExpressCheckpointDownloadFailed"
	refreshFailedCondition            = "ModelExpressRefreshFailed"
	maxConditionMessageSize           = 32768
	maxEventNoteSize                  = 1024
	// SchedulingFailed is durable expiry/retry evidence, separate from aggregate Ready.
	schedulingFailedCondition             = "SchedulingFailed"
	pipelineRequestDeadlineExceededReason = "LPXSchedulingDeadlineExceeded"
)

var errRefreshFailed = errors.New("ModelExpress refresh failed")

func manifestUnavailable(err error) bool {
	return errors.Is(err, lpx.ErrBuildSnapshotAcquisition) &&
		(status.Code(err) == codes.Unavailable || status.Code(err) == codes.DeadlineExceeded)
}

// Only a successful PCS write confirms publication. A newer manifest can
// identify a different checkpoint even if the replacement never rendered.
func updateCheckpointMatch(deployment *v1alpha1.LPXGraphDeployment, pcs *grovev1alpha1.PodCliqueSet,
	builds string, adopt bool, prepared *modelPreparation,
) bool {
	if pcs == nil || pcs.Annotations[buildsAnnotation] != builds {
		return false
	}

	conditions := &deployment.Status.Conditions
	prefix := fmt.Sprintf("CheckpointSetChanged:%s:%t:", builds, adopt)
	expected := emptyCheckpointDigest
	if adopt {
		expected = pcs.Annotations[hybridCheckpointsAnnotation]
	}
	// A status write can conflict after a successful PCS update.
	mismatch := meta.FindStatusCondition(*conditions, checkpointMismatchCondition)
	known := mismatch != nil && strings.HasPrefix(mismatch.Reason, prefix)
	resolved := prepared != nil && prepared.checkpointDigest != ""
	if resolved {
		expected = prepared.checkpointDigest
	} else if known {
		expected = strings.TrimPrefix(mismatch.Reason, prefix)
	}
	match := expected != "" && pcs.Annotations[checkpointsAnnotation] == expected
	if match && (known || resolved) {
		meta.RemoveStatusCondition(conditions, checkpointMismatchCondition)
	} else if resolved {
		meta.SetStatusCondition(conditions, metav1.Condition{
			Type: checkpointMismatchCondition, Status: metav1.ConditionTrue, ObservedGeneration: deployment.Generation,
			Reason: prefix + expected, Message: "The selected checkpoints differ from the published PodCliqueSet",
		})
	}
	return match &&
		pcs.Annotations[inputRevisionAnnotation] == deployment.Spec.InputRevision && !isSchedulingFailedConditionCurrent(deployment)
}

func (r *graphReconciler) applyModelStatus(
	deployment *v1alpha1.LPXGraphDeployment, pcs *grovev1alpha1.PodCliqueSet,
	builds string, adopt bool, prepared *modelPreparation,
) (ctrl.Result, error) {
	clearObsoleteDownloadFailures(deployment, builds)
	refresh := updateCheckpointMatch(deployment, pcs, builds, adopt, prepared)
	if refresh {
		meta.RemoveStatusCondition(&deployment.Status.Conditions, checkpointDownloadFailedCondition)
	} else {
		meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
	}
	if prepared == nil {
		if !refresh {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for ModelExpress to prepare the workload")
			appendDownloadFailure(deployment)
		}
		ready := meta.FindStatusCondition(deployment.Status.Conditions, v1alpha1.LPXReadyCondition)
		if prior := r.modelExpress.failure(client.ObjectKeyFromObject(deployment)); prior != "" && ready.Reason != v1alpha1.LPXReadyReasonFailed {
			setReadyCondition(deployment, v1beta1.DGDStateFailed, prior)
		}
		return ctrl.Result{}, nil
	}

	result, err := prepared.models.applyModels(deployment, refresh)
	updateDownloadFailure(deployment, builds, "", refresh, prepared.models)
	if err != nil || result.RequeueAfter > 0 {
		return result, err
	}
	if err := prepared.manifestErr; err != nil {
		if refresh && manifestUnavailable(err) {
			return ctrl.Result{}, refreshFailure(deployment, err)
		}
		meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
		return ctrl.Result{}, err
	}

	result, err = prepared.checkpoints.applyCheckpoints(deployment, refresh)
	updateDownloadFailure(deployment, builds, prepared.checkpointDigest, refresh, prepared.checkpoints)
	if err != nil || result.RequeueAfter > 0 {
		return result, err
	}

	// An earlier confirmation can expire while another stream is open.
	if expires, ok := downloadRefreshAt(&deployment.Status); ok && !expires.After(time.Now()) {
		if !refresh {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for fresh download confirmations")
		}
		return ctrl.Result{RequeueAfter: modelDownloadRequeueAfter}, nil
	}
	setRefreshCondition(deployment, nil)
	return ctrl.Result{}, nil
}

func refreshFailure(deployment *v1alpha1.LPXGraphDeployment, err error) error {
	err = fmt.Errorf("%w: %w", errRefreshFailed, err)
	setRefreshCondition(deployment, err)
	return err
}

func (d downloadResult) applyModels(deployment *v1alpha1.LPXGraphDeployment, refresh bool) (ctrl.Result, error) {
	if d.complete() && len(d.downloaded) == 0 {
		deployment.Status.ModelDownload = nil
	} else if !refresh || len(d.downloaded) > 0 {
		deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: d.downloaded, LastCheckedAt: d.lastCheckedAt}
	}
	return d.outcome(deployment, refresh, modelDownloadPendingMessage)
}

func (d downloadResult) outcome(deployment *v1alpha1.LPXGraphDeployment, refresh bool, message string) (ctrl.Result, error) {
	if d.err != nil {
		if refresh {
			return ctrl.Result{}, refreshFailure(deployment, d.err)
		}
		return ctrl.Result{}, d.err
	}
	if len(d.pending) == 0 {
		return ctrl.Result{}, nil
	}
	if !refresh {
		setReadyCondition(deployment, v1beta1.DGDStatePending, message)
	}
	return ctrl.Result{RequeueAfter: modelDownloadRequeueAfter}, nil
}

func (d downloadResult) applyCheckpoints(deployment *v1alpha1.LPXGraphDeployment, refresh bool) (ctrl.Result, error) {
	if d.complete() && len(d.downloaded) == 0 {
		// Retain the adoption marker for a build without checkpoints.
		if deployment.Status.CheckpointDownload != nil {
			deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
		}
	} else if !refresh || len(d.downloaded) > 0 {
		deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: d.downloaded, LastCheckedAt: d.lastCheckedAt}
	}
	pending := make([]string, len(d.pending))
	for i, item := range d.pending {
		pending[i] = item.key
	}
	return d.outcome(deployment, refresh, checkpointDownloadPendingMessage+": "+strings.Join(pending, ", "))
}

// downloadRefreshAt returns when the earlier of the recorded build and
// checkpoint download checks expires. found is false when neither check is
// recorded. status is non-nil.
func downloadRefreshAt(status *v1alpha1.LPXGraphDeploymentStatus) (refreshAt time.Time, found bool) {
	var lastChecks []time.Time
	if download := status.ModelDownload; download != nil && download.LastCheckedAt != nil {
		lastChecks = append(lastChecks, download.LastCheckedAt.Time)
	}
	if download := status.CheckpointDownload; download != nil && download.LastCheckedAt != nil {
		lastChecks = append(lastChecks, download.LastCheckedAt.Time)
	}
	if len(lastChecks) == 0 {
		return time.Time{}, false
	}
	return slices.MinFunc(lastChecks, time.Time.Compare).Add(modelDownloadRefreshInterval), true
}

// Download status can describe a replacement while the PCS still serves the
// previous build. Keep one diagnostic per stage for the selected inputs.
func clearObsoleteDownloadFailures(deployment *v1alpha1.LPXGraphDeployment, builds string) {
	for _, kind := range []string{downloadFailedCondition, checkpointDownloadFailedCondition} {
		last := meta.FindStatusCondition(deployment.Status.Conditions, kind)
		if last != nil && (last.ObservedGeneration != deployment.Generation || !strings.HasPrefix(last.Reason, "DownloadFailed:"+builds+":")) {
			meta.RemoveStatusCondition(&deployment.Status.Conditions, kind)
		}
	}
}

func updateDownloadFailure(deployment *v1alpha1.LPXGraphDeployment, builds, checkpoints string, refresh bool, result downloadResult) {
	kind := downloadFailedCondition
	reason := "DownloadFailed:" + builds
	if checkpoints != "" {
		kind = checkpointDownloadFailedCondition
		reason += ":" + checkpoints
	}
	// The digests fix the input order. Only the last failed position matters.
	reasonAt := func(i int) string { return fmt.Sprintf("%s:%d", reason, i) }
	conditions := &deployment.Status.Conditions
	switch {
	case refresh || result.complete():
		meta.RemoveStatusCondition(conditions, kind)
	case result.err != nil:
		meta.SetStatusCondition(conditions, metav1.Condition{
			Type: kind, Status: metav1.ConditionTrue, ObservedGeneration: deployment.Generation,
			Reason: reasonAt(result.failedIndex), Message: truncateMessage(result.err.Error(), maxConditionMessageSize),
		})
	default:
		if last := meta.FindStatusCondition(*conditions, kind); last != nil && !slices.ContainsFunc(result.pending, func(p pendingDownload) bool {
			return last.Reason == reasonAt(p.index)
		}) {
			meta.RemoveStatusCondition(conditions, kind)
		}
		appendDownloadFailure(deployment)
	}
}

func appendDownloadFailure(deployment *v1alpha1.LPXGraphDeployment) {
	conditions := deployment.Status.Conditions
	last := meta.FindStatusCondition(conditions, downloadFailedCondition)
	if last == nil {
		last = meta.FindStatusCondition(conditions, checkpointDownloadFailedCondition)
	}
	if last != nil {
		ready := meta.FindStatusCondition(conditions, v1alpha1.LPXReadyCondition)
		ready.Message = truncateMessage(ready.Message+". Last attempt failed with "+last.Message, maxConditionMessageSize)
	}
}

func setRefreshCondition(deployment *v1alpha1.LPXGraphDeployment, err error) {
	condition := metav1.Condition{Type: refreshFailedCondition, ObservedGeneration: deployment.Generation}
	if err != nil {
		condition.Status = metav1.ConditionTrue
		condition.Reason = "RefreshFailed"
		condition.Message = truncateMessage(err.Error(), maxConditionMessageSize)
	} else if meta.IsStatusConditionTrue(deployment.Status.Conditions, refreshFailedCondition) {
		condition.Status = metav1.ConditionFalse
		condition.Reason = "RefreshSucceeded"
		condition.Message = "ModelExpress refresh succeeded"
	} else {
		return
	}
	meta.SetStatusCondition(&deployment.Status.Conditions, condition)
}

// A refused placement stays first so a long error cannot truncate the refusal.
func recordGraphOutcome(deployment *v1alpha1.LPXGraphDeployment, refused, err error, waiting bool) {
	if err != nil {
		setReadyCondition(deployment, v1beta1.DGDStateFailed, errors.Join(refused, err).Error())
	} else {
		deployment.Status.ObservedGeneration = deployment.Generation
		if refused != nil {
			setReadyCondition(deployment, v1beta1.DGDStateFailed, refused.Error())
		} else if waiting && isSchedulingFailedConditionCurrent(deployment) {
			setSchedulingFailedCondition(deployment, false)
		}
	}
	if isSchedulingFailedConditionCurrent(deployment) {
		meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
	}
}

// updateStatus persists the updated status on the deployment.
func (r *graphReconciler) updateStatus(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, previous *v1alpha1.LPXGraphDeploymentStatus) error {
	for name, component := range deployment.Status.Components {
		ready := meta.FindStatusCondition(component.Conditions, v1alpha1.LPXReadyCondition)
		if ready == nil {
			ready = &metav1.Condition{
				Type: v1alpha1.LPXReadyCondition, Status: metav1.ConditionUnknown,
				ObservedGeneration: deployment.Generation, Reason: "NotObserved",
				Message: "Component readiness has not been observed",
			}
		}
		// Compare the final observation to persisted history, not intermediate states.
		component.Conditions = slices.Clone(previous.Components[name].Conditions)
		meta.SetStatusCondition(&component.Conditions, *ready)
		deployment.Status.Components[name] = component
	}

	// Ready can change there and back in one pass: the readiness step sets it, and
	// an error or a refused plan then replaces it. Only the final status counts as
	// a transition, so an equal final status keeps the stored transition time.
	// So set the final condition on the stored one, as for the components.
	ready := meta.FindStatusCondition(deployment.Status.Conditions, v1alpha1.LPXReadyCondition)
	stored := meta.FindStatusCondition(previous.Conditions, v1alpha1.LPXReadyCondition)
	if ready != nil && stored != nil {
		final := *ready
		*ready = *stored
		meta.SetStatusCondition(&deployment.Status.Conditions, final)
	}

	// Persist the complete observation without overwriting per-workload readiness.
	if apiequality.Semantic.DeepEqual(previous, &deployment.Status) {
		return nil
	}

	if err := r.Status().Update(ctx, deployment); err != nil {
		return fmt.Errorf("persist LPXGraphDeployment status: %w", err)
	}

	return nil
}

func (r *graphReconciler) warnModelExpressFailure(
	dgd *v1beta1.DynamoGraphDeployment, deployment *v1alpha1.LPXGraphDeployment,
	previous *v1alpha1.LPXGraphDeploymentStatus, downloadErr error,
) {
	if downloadErr != nil {
		r.recorder.Eventf(dgd, deployment, "Warning", downloadFailedCondition, "Download", "%s", truncateMessage(downloadErr.Error(), maxEventNoteSize))
	}
	refresh := meta.FindStatusCondition(deployment.Status.Conditions, refreshFailedCondition)
	if refresh != nil && refresh.Status == metav1.ConditionTrue && !meta.IsStatusConditionTrue(previous.Conditions, refreshFailedCondition) {
		r.recorder.Eventf(dgd, deployment, "Warning", refreshFailedCondition, "Refresh", "%s", truncateMessage(refresh.Message, maxEventNoteSize))
	}
}

// setReadyCondition updates the deployment's Ready condition.
func setReadyCondition(deployment *v1alpha1.LPXGraphDeployment, state v1beta1.DGDState, message string) {
	meta.SetStatusCondition(&deployment.Status.Conditions, readyCondition(deployment.Generation, state, message))
}

func readyCondition(generation int64, state v1beta1.DGDState, message string) metav1.Condition {
	status, reason := metav1.ConditionFalse, v1alpha1.LPXReadyReasonPending
	switch state {
	case v1beta1.DGDStateSuccessful:
		status, reason = metav1.ConditionTrue, v1alpha1.LPXReadyReasonReady
	case v1beta1.DGDStateFailed:
		reason = v1alpha1.LPXReadyReasonFailed
	}
	return metav1.Condition{
		Type: v1alpha1.LPXReadyCondition, Status: status, ObservedGeneration: generation,
		Reason: reason, Message: truncateMessage(message, maxConditionMessageSize),
	}
}

// setPipelineRequestReadyCondition reports the first current failure, otherwise the first
// non-Bound request, and returns whether every desired request is Bound.
// Absent receipts and stale receipts are still pending.
func setPipelineRequestReadyCondition(conditions *[]metav1.Condition, generation int64, requests map[string]*lpxv1alpha1.LPUPipelineRequest) bool {
	// Failures outrank pending receipts; stable name order keeps diagnostics consistent.
	allBound := true
	var pending *lpxv1alpha1.LPUPipelineRequestStatus
	for _, name := range slices.Sorted(maps.Keys(requests)) {
		request := requests[name]
		// Only receipts for the request's current generation can prove Bound or failure.
		var status *lpxv1alpha1.LPUPipelineRequestStatus
		if request != nil && request.Status != nil && request.Status.ObservedGeneration != nil && *request.Status.ObservedGeneration == request.Generation {
			status = request.Status
		}

		if status != nil {
			switch status.Phase {
			case lpxv1alpha1.RequestPhaseBound:
				continue
			case lpxv1alpha1.RequestPhasePending, lpxv1alpha1.RequestPhaseNoFit,
				lpxv1alpha1.RequestPhasePlanned, lpxv1alpha1.RequestPhaseReserving,
				lpxv1alpha1.RequestPhaseBinding, lpxv1alpha1.RequestPhaseDegraded,
				lpxv1alpha1.RequestPhaseReleasing, lpxv1alpha1.RequestPhaseReleased:
				// Keep the first pending receipt while checking the remaining requests for failure.
			default:
				setPipelineRequestPhaseCondition(conditions, generation, status)
				return false
			}
		}

		if allBound {
			pending = status
		}
		allBound = false
	}

	if !allBound {
		setPipelineRequestPhaseCondition(conditions, generation, pending)
	}
	return allBound
}

// setPipelineRequestPhaseCondition formats a non-Bound receipt without copying it.
// Nil status means no current scheduler receipt exists.
func setPipelineRequestPhaseCondition(conditions *[]metav1.Condition, generation int64, status *lpxv1alpha1.LPUPipelineRequestStatus) {
	// A missing or stale receipt cannot establish scheduler progress.
	if status == nil {
		meta.SetStatusCondition(conditions, readyCondition(generation, v1beta1.DGDStatePending, "Waiting for a current LPX scheduler receipt"))
		return
	}

	// Scheduler diagnostics describe only the selected current receipt.
	var (
		state   = v1beta1.DGDStatePending
		summary string
	)

	switch status.Phase {
	case lpxv1alpha1.RequestPhasePending:
		summary = "LPX scheduler is waiting to plan the current request"
	case lpxv1alpha1.RequestPhaseNoFit:
		summary = "LPX scheduler found no placement for the current request"
	case lpxv1alpha1.RequestPhaseUnsupported:
		state = v1beta1.DGDStateFailed
		summary = "LPX scheduler cannot support the current request"
	case lpxv1alpha1.RequestPhasePlanned:
		summary = "LPX scheduler committed a placement plan for the current request"
	case lpxv1alpha1.RequestPhaseReserving:
		summary = "LPX scheduler is reserving the planned LPU allocation"
	case lpxv1alpha1.RequestPhaseBinding:
		summary = "LPX scheduler is binding the planned workload Pods"
	case lpxv1alpha1.RequestPhaseDegraded:
		summary = "LPX scheduler is repairing or releasing a degraded placement"
	case lpxv1alpha1.RequestPhaseReleasing:
		summary = "LPX scheduler is releasing the current plan"
	case lpxv1alpha1.RequestPhaseReleased:
		summary = "LPX scheduler released the current plan"
	default:
		state = v1beta1.DGDStateFailed
		summary = fmt.Sprintf("LPX scheduler reported unknown phase %q", status.Phase)
	}

	meta.SetStatusCondition(conditions, readyCondition(generation, state, pipelineRequestDiagnosticMessage(summary, status.Diagnostics)))
}

// isSchedulingFailedConditionCurrent reports whether the current generation must remain
// failed until a later input revision explicitly authorizes another publication.
func isSchedulingFailedConditionCurrent(deployment *v1alpha1.LPXGraphDeployment) bool {
	failed := meta.FindStatusCondition(deployment.Status.Conditions, schedulingFailedCondition)
	return failed != nil && failed.Status == metav1.ConditionTrue && failed.Reason == pipelineRequestDeadlineExceededReason &&
		failed.ObservedGeneration >= deployment.Generation
}

// schedulingFailureCoversPipelineRequests reports whether every expired scheduling cycle
// predates the recorded failure, even after an input edit. A later cycle needs
// its own durable failure before cleanup; cleanup must not consume a retry edit.
func schedulingFailureCoversPipelineRequests(
	deployment *v1alpha1.LPXGraphDeployment,
	requests []*lpxv1alpha1.LPUPipelineRequest,
) bool {
	failed := meta.FindStatusCondition(deployment.Status.Conditions, schedulingFailedCondition)
	if failed == nil || failed.Status != metav1.ConditionTrue || failed.Reason != pipelineRequestDeadlineExceededReason {
		return false
	}
	if failed.LastTransitionTime.IsZero() {
		return false
	}
	for _, request := range requests {
		startedAt := pipelineRequestSchedulingStartedAt(request)
		if startedAt.IsZero() || !startedAt.Before(failed.LastTransitionTime.Time) {
			return false
		}
	}
	return true
}

// setSchedulingFailedCondition updates a non-nil deployment's in-memory failure.
// renew starts a new durable fence; otherwise the original failure time and
// generation survive retries. Reconcile persists this before a later pass deletes LPRs.
func setSchedulingFailedCondition(deployment *v1alpha1.LPXGraphDeployment, renew bool) {
	// Aggregate failure and retry authorization have independent condition lifetimes.
	const message = "An LPX request exceeded its scheduling deadline"
	setReadyCondition(deployment, v1beta1.DGDStateFailed, message)
	if !renew {
		return
	}

	// Even True-to-True renewal needs a fresh timestamp to cover the newly expired cycle.
	meta.RemoveStatusCondition(&deployment.Status.Conditions, schedulingFailedCondition)
	meta.SetStatusCondition(&deployment.Status.Conditions, metav1.Condition{
		Type: schedulingFailedCondition, Status: metav1.ConditionTrue,
		ObservedGeneration: deployment.Generation, Reason: pipelineRequestDeadlineExceededReason, Message: message,
	})
}

// acknowledgeSchedulingRetry marks an older failure superseded by a later generation.
// deployment is non-nil; callers must not use this after observing a current expiry.
func acknowledgeSchedulingRetry(deployment *v1alpha1.LPXGraphDeployment) {
	prior := meta.FindStatusCondition(deployment.Status.Conditions, schedulingFailedCondition)
	if prior == nil || deployment.Generation <= prior.ObservedGeneration {
		return
	}
	meta.SetStatusCondition(&deployment.Status.Conditions, metav1.Condition{
		Type: schedulingFailedCondition, Status: metav1.ConditionFalse,
		ObservedGeneration: deployment.Generation, Reason: "LPXSchedulingRetryAuthorized",
		Message: "The current input revision supersedes the previous scheduling failure",
	})
}

func pipelineRequestDiagnosticMessage(summary string, diagnostics []lpxv1alpha1.StatusDiagnostic) string {
	if len(diagnostics) == 0 {
		return summary
	}
	var message strings.Builder
	message.WriteString(summary)
	message.WriteString(". LPX diagnostics: ")
	for index, diagnostic := range diagnostics {
		if index > 0 {
			message.WriteString("; ")
		}
		message.WriteString(diagnostic.Code)
		message.WriteString(" [")
		message.WriteString(diagnostic.Subject)
		message.WriteString("]: ")
		message.WriteString(diagnostic.Detail)

		// Later diagnostics cannot change the retained prefix.
		if message.Len() > maxConditionMessageSize {
			break
		}
	}
	return truncateMessage(message.String(), maxConditionMessageSize)
}

func truncateMessage(message string, limit int) string {
	if len(message) <= limit {
		return message
	}
	const suffix = "..."
	last := limit - len(suffix)
	for last > 0 && !utf8.ValidString(message[:last]) {
		last--
	}
	return message[:last] + suffix
}
