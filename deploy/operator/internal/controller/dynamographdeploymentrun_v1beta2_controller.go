/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/aisimulate"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dgdrrunpublisher"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
	"sigs.k8s.io/yaml"
)

const (
	dgdrRunJobControllerUIDIndex = ".metadata.dgdrRunControllerUID"
	dgdrRunTraceClaimIndex       = ".spec.workload.trace.source.persistentVolumeClaim.claimName"
	dgdrRunMaxJobNameLength      = 63

	dgdrRunInputKey                = "input.yaml"
	dgdrRunPlannerImageKey         = "planner-image"
	dgdrRunPlannerPullPolicyKey    = "planner-image-pull-policy"
	dgdrRunRuntimeImageSourceKey   = "runtime-image-source"
	dgdrRunPublisherImageKey       = "publisher-image"
	dgdrRunPublisherPullPolicyKey  = "publisher-image-pull-policy"
	dgdrRunDynamoVersionKey        = "dynamo-version"
	dgdrRunSnapshotPathKey         = "snapshot-path"
	dgdrRunImagePullSecretsKey     = "image-pull-secrets.json"
	dgdrRunDefaultHFTokenKey       = "default-hf-token"
	dgdrRunInputMountPath          = "/etc/aisimulate"
	dgdrRunInputPath               = dgdrRunInputMountPath + "/" + dgdrRunInputKey
	dgdrRunSnapshotPath            = "/var/run/aisimulate/output"
	dgdrRunServiceAccountMountPath = "/var/run/secrets/kubernetes.io/serviceaccount"
	dgdrRunPublisherBinary         = "/dgdr-run-publisher"
	dgdrRunSweeperContainer        = "sweeper"
	dgdrRunPublisherContainer      = "publisher"
	dgdrRunInputVolume             = "input"
	dgdrRunSnapshotVolume          = "snapshot"
	dgdrRunTraceVolume             = "trace"
	dgdrRunDataCacheVolume         = "aisim-data-cache"
	dgdrRunDataCacheMountPath      = "/var/cache/aisim"
	dgdrRunServiceAccountVolume    = "publisher-kube-api"
	dgdrRunSnapshotPathAnnotation  = "nvidia.com/dgdr-snapshot-path"
	dgdrRunResourceComponent       = "aisimulate"
	dgdrRunServiceAccountTokenTTL  = int64(3600)
	dgdrRunTraceGroup              = int64(65532)
	dgdrRunLegacyFSGroup           = int64(65532)
	dgdrRunReasonPending           = "JobPending"
	dgdrRunReasonJobCreating       = "JobCreating"
	dgdrRunReasonJobCreateRetrying = "JobCreateRetrying"
	dgdrRunReasonJobMissing        = "JobMissing"
	dgdrRunReasonRunning           = "JobRunning"
	dgdrRunReasonSucceeded         = "SearchSucceeded"
	dgdrRunReasonSearchFailed      = "SearchFailed"
	dgdrRunReasonProtocolViolation = "ProtocolViolation"
	dgdrRunReasonPublicationFailed = "PublicationFailed"
	dgdrRunReasonJobFailed         = "JobFailed"
	dgdrRunReasonSuperseded        = "Superseded"
	dgdrRunReasonInvalidExecution  = "InvalidExecution"
	dgdrRunReasonInvalidResource   = "InvalidResource"
	dgdrRunMessagePending          = "AISimulate Job is waiting to start"
	dgdrRunMessageRunning          = "AISimulate Job is running"
	dgdrRunMessageSucceeded        = "AISimulate search completed successfully"
	dgdrRunExecutionCacheRetry     = time.Second
)

var errDGDRRunExecutionPending = errors.New("immutable execution ConfigMap is not visible")

type dgdrRunPermanentExecutionError struct {
	cause error
}

func (e *dgdrRunPermanentExecutionError) Error() string { return e.cause.Error() }
func (e *dgdrRunPermanentExecutionError) Unwrap() error { return e.cause }

type dgdrRunRetryableError struct {
	cause error
}

func (e *dgdrRunRetryableError) Error() string { return e.cause.Error() }
func (e *dgdrRunRetryableError) Unwrap() error { return e.cause }

type dgdrRunCreateRejection struct {
	runUID      types.UID
	reservation string
	err         error
}

// DynamoGraphDeploymentRunV1beta2Reconciler executes one immutable Run as an
// AISimulate Job. The publisher sidecar owns progress and candidate publication;
// this controller owns the Job reference, execution phase, timestamps and Completed.
type DynamoGraphDeploymentRunV1beta2Reconciler struct {
	client.Client
	APIReader               client.Reader
	Config                  *configv1alpha1.OperatorConfiguration
	RuntimeConfig           *commoncontroller.RuntimeConfig
	PlannerImage            string
	DynamoVersion           string
	OperatorImage           string
	OperatorImagePullPolicy corev1.PullPolicy
	DockerSecretRetriever   DockerSecretRetriever

	// Retain definite rejections until their reservation can be released durably.
	rejectedCreates sync.Map // types.NamespacedName -> dgdrRunCreateRejection
}

// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentruns,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentruns/finalizers,verbs=update
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentruns/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates,verbs=get;list;watch;create;patch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=batch,resources=jobs,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=persistentvolumeclaims,verbs=get;list;watch;patch
// +kubebuilder:rbac:groups="",resources=configmaps;serviceaccounts,verbs=get;list;watch;create;update;patch
// +kubebuilder:rbac:groups=rbac.authorization.k8s.io,resources=roles;rolebindings,verbs=get;list;watch;create;update;patch

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) Reconcile(
	ctx context.Context,
	req ctrl.Request,
) (ctrl.Result, error) {
	if err := r.retryRejectedJobReservation(ctx, req.NamespacedName); err != nil {
		return ctrl.Result{}, err
	}

	run := &nvidiacomv1beta2.DynamoGraphDeploymentRun{}
	if err := r.Get(ctx, req.NamespacedName, run); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if run.DeletionTimestamp != nil {
		// The trace claim reconciler releases the claim once the Jobs of the deleted Run are gone.
		return ctrl.Result{}, nil
	}
	if meta.IsStatusConditionTrue(run.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted) {
		return r.retireCompletedRun(ctx, run)
	}

	if condition := dgdrRunPendingPermanentFailure(run); condition != nil {
		return r.finishPermanentFailure(ctx, run, condition.Reason, errors.New(condition.Message))
	}
	result, err := r.reconcileRun(ctx, run)
	if err == nil || !dgdrRunIsPermanentError(err) {
		return result, err
	}
	reason := dgdrRunReasonInvalidExecution
	if _, ok := errors.AsType[*commoncontroller.OwnershipConflictError](err); ok {
		reason = commoncontroller.EventReasonOwnershipConflict
	} else if apierrors.IsInvalid(err) {
		reason = dgdrRunReasonInvalidResource
	}
	return r.beginPermanentFailure(ctx, run, reason, err)
}

func dgdrRunPendingPermanentFailure(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) *metav1.Condition {
	condition := meta.FindStatusCondition(run.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted)
	if condition == nil || condition.Status != metav1.ConditionFalse {
		return nil
	}
	switch condition.Reason {
	case dgdrRunReasonInvalidExecution, dgdrRunReasonInvalidResource, commoncontroller.EventReasonOwnershipConflict,
		dgdrRunReasonTraceSourceUnavailable:
		return condition
	default:
		return nil
	}
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) beginPermanentFailure(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	reason string,
	cause error,
) (ctrl.Result, error) {
	original := run.DeepCopy()
	meta.SetStatusCondition(&run.Status.Conditions, metav1.Condition{
		Type:               nvidiacomv1beta2.DGDRRunConditionCompleted,
		Status:             metav1.ConditionFalse,
		Reason:             reason,
		Message:            cause.Error(),
		ObservedGeneration: run.Generation,
	})
	// Like every Run status write, the marker carries the resourceVersion the cache showed, so a
	// stale Run cannot overwrite a newer status, such as a terminal cancellation.
	if !apiequality.Semantic.DeepEqual(original.Status, run.Status) {
		if err := r.Status().Patch(ctx, run, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
			return ctrl.Result{}, &dgdrRunRetryableError{cause: fmt.Errorf("record permanent failure for Run %q: %w", run.Name, err)}
		}
	}
	// Deletion is a later observed-state transition. Returning here ensures the
	// controller never acts on a marker that only exists in this local object.
	return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) finishPermanentFailure(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	reason string,
	cause error,
) (ctrl.Result, error) {
	jobs, err := r.ownedJobs(ctx, run)
	if err != nil {
		return ctrl.Result{}, err
	}
	result, err := r.stopAndCompleteRun(ctx, run, jobs, "after permanent failure", reason, cause.Error())
	if err != nil || !result.IsZero() {
		return result, err
	}
	return ctrl.Result{}, reconcile.TerminalError(cause)
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) reconcileRun(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
) (ctrl.Result, error) {
	jobs, err := r.ownedJobs(ctx, run)
	if err != nil {
		return ctrl.Result{}, err
	}
	if len(jobs) > 1 {
		return ctrl.Result{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf(
			"Run %q controls %d Jobs; expected at most one", run.Name, len(jobs))}
	}

	var job *batchv1.Job
	if len(jobs) == 1 {
		job = &jobs[0]
	}
	if supersedingGeneration, cancelRequested := dgdrRunSupersedingGeneration(run); cancelRequested {
		return r.stopAndCompleteRun(ctx, run, jobs, "for supersession", dgdrRunReasonSuperseded,
			fmt.Sprintf("Run was superseded by Request generation %s", supersedingGeneration))
	}
	condition := meta.FindStatusCondition(run.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted)
	creationRecorded := run.Status.JobRef != nil || condition != nil && condition.Reason == dgdrRunReasonJobCreating
	if ref := run.Status.JobRef; job != nil && ref != nil && (ref.Name != job.Name || ref.UID != "" && ref.UID != job.UID) {
		return r.stopAndCompleteRun(ctx, run, jobs, "after Job replacement", dgdrRunReasonJobMissing, "The original Run Job was replaced")
	}

	// The trace claim decides whether the Run may execute, before anything is created for it.
	var claim *corev1.PersistentVolumeClaim
	if source := dgdrRunTraceClaim(run); source != nil {
		claim, err = r.traceClaim(ctx, run, source)
		if err != nil {
			return ctrl.Result{}, err
		}

		// Deleting the claim cancels the Run whatever its pod has started, unless its Job already
		// finished on its own: the Job's own outcome then decides the Run. A Job that is being deleted
		// is cancelled even when it finished, because the Job controller fails a Job whose pod the
		// deletion removes, and a started cancellation must end as one. A claim that is gone after the Run
		// created its Job was protected by the Run, so it was deleted, too. Before the first Job, a
		// missing claim keeps the Run open, and only a claim no Job could ever mount fails it.
		executed := job != nil || creationRecorded
		switch {
		case (claim != nil && claim.DeletionTimestamp != nil) || (claim == nil && executed):
			if job == nil || !dgdrRunJobFinishedOnItsOwn(job) {
				return r.cancelForDeletedTraceClaim(ctx, run, jobs, source)
			}
		case claim == nil:
			return ctrl.Result{}, r.reportMissingTraceClaim(ctx, run, source)
		case !executed:
			if unusable := dgdrRunUnusableTraceClaim(claim); unusable != "" {
				return r.beginPermanentFailure(ctx, run, dgdrRunReasonTraceSourceUnavailable, fmt.Errorf(
					"trace PersistentVolumeClaim %q in namespace %q %s", source.ClaimName, run.Namespace, unusable))
			}
		}
	}

	if job != nil {
		return r.observeRunJob(ctx, run, job, claim)
	}
	if creationRecorded {
		// Confirm absence directly before ending a Run whose Job might still be missing from the cache.
		live, err := r.uncachedOwnedJobs(ctx, run)
		if err != nil {
			return ctrl.Result{}, err
		}
		if len(live) > 0 {
			return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
		}
		return r.completeStoppedRun(ctx, run, dgdrRunReasonJobMissing, "The Run Job is missing. Start a new Run to retry the search.")
	}
	return ctrl.Result{}, r.startRunJob(ctx, run, claim)
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) observeRunJob(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	job *batchv1.Job,
	claim *corev1.PersistentVolumeClaim,
) (ctrl.Result, error) {
	resourceName := dgdrRunResourceName(run.Name)
	if err := r.reconcilePublisherAccess(ctx, run, resourceName); err != nil {
		if !dgdrRunIsPermanentError(err) {
			return ctrl.Result{}, err
		}
		log.FromContext(ctx).Error(err, "Could not reconcile publisher access for existing Run Job", "job", job.Name)
	}

	// Recover the input if the controller created the Job before it could record the input in status.
	var input *runtime.RawExtension
	if run.Status.AISim == nil || run.Status.AISim.Input == nil {
		execution, err := r.reconcileInput(ctx, run, job, resourceName)
		if err != nil {
			if errors.Is(err, errDGDRRunExecutionPending) {
				return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
			}
			if !dgdrRunIsPermanentError(err) {
				return ctrl.Result{}, err
			}
			log.FromContext(ctx).Error(err, "Could not recover execution input for existing Run Job", "job", job.Name)
		}
		input = execution.Input
	}

	if claim != nil {
		if err := r.protectTraceClaim(ctx, run, claim, job); err != nil {
			return ctrl.Result{}, err
		}
	}
	return ctrl.Result{}, r.reconcileRunStatus(ctx, run, job, input)
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) startRunJob(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	claim *corev1.PersistentVolumeClaim,
) error {
	resourceName := dgdrRunResourceName(run.Name)
	if err := r.reconcilePublisherAccess(ctx, run, resourceName); err != nil {
		return err
	}
	execution, err := r.reconcileInput(ctx, run, nil, resourceName)
	if err != nil {
		return err
	}
	if claim != nil {
		if err := r.protectTraceClaim(ctx, run, claim, nil); err != nil {
			return err
		}
	}

	job := r.buildJob(run, resourceName, execution)
	if err := controllerutil.SetControllerReference(run, job, r.Scheme()); err != nil {
		return fmt.Errorf("set Job owner: %w", err)
	}
	if err := validateDGDRRunJobExecution(job, run, resourceName, execution); err != nil {
		return &dgdrRunPermanentExecutionError{cause: fmt.Errorf("validate new Job %q: %w", job.Name, err)}
	}
	// The prior resource version distinguishes attempts even when they start in the same second.
	reservation := "Preparing the Run Job at resource version " + run.ResourceVersion
	if err := r.setRunJobCreationCondition(ctx, run, dgdrRunReasonJobCreating, reservation); err != nil {
		return err
	}
	if err := r.Create(ctx, job); err != nil {
		createErr := fmt.Errorf("create Job %q: %w", job.Name, err)

		// A quota or rate limit rejection permits another attempt to create the first Job.
		if apierrors.IsForbidden(err) || apierrors.IsTooManyRequests(err) {
			if statusErr := r.setRunJobCreationCondition(ctx, run, dgdrRunReasonJobCreateRetrying, createErr.Error()); statusErr != nil {
				r.rejectedCreates.Store(client.ObjectKeyFromObject(run), dgdrRunCreateRejection{runUID: run.UID, reservation: reservation, err: createErr})
				return errors.Join(createErr, statusErr)
			}
		}
		return createErr
	}
	return r.reconcileRunStatus(ctx, run, job, execution.Input)
}

// retryRejectedJobReservation retries the status write before Run reconciliation can treat the
// persisted reservation as an unknown Create outcome. Only the rejected attempt can be released.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) retryRejectedJobReservation(ctx context.Context, key types.NamespacedName) error {
	value, pending := r.rejectedCreates.Load(key)
	if !pending {
		return nil
	}
	rejection := value.(dgdrRunCreateRejection)
	run := &nvidiacomv1beta2.DynamoGraphDeploymentRun{}
	if err := r.APIReader.Get(ctx, key, run); err != nil {
		if apierrors.IsNotFound(err) {
			r.rejectedCreates.Delete(key)
			return nil
		}
		return fmt.Errorf("read rejected Job reservation for Run %q: %w", key, err)
	}

	condition := meta.FindStatusCondition(run.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted)
	_, cancelRequested := dgdrRunSupersedingGeneration(run)
	if cancelRequested || !run.DeletionTimestamp.IsZero() || run.UID != rejection.runUID || run.Status.JobRef != nil ||
		condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != dgdrRunReasonJobCreating || condition.Message != rejection.reservation {
		r.rejectedCreates.Delete(key)
		return nil
	}

	if err := r.setRunJobCreationCondition(ctx, run, dgdrRunReasonJobCreateRetrying, rejection.err.Error()); err != nil {
		return errors.Join(rejection.err, err)
	}
	r.rejectedCreates.Delete(key)
	return rejection.err
}

// setRunJobCreationCondition reserves or releases a create attempt through an optimistic status write.
// run must not be nil and must have no previous Job.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) setRunJobCreationCondition(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	reason string,
	message string,
) error {
	original := run.DeepCopy()
	meta.SetStatusCondition(&run.Status.Conditions, metav1.Condition{
		Type:               nvidiacomv1beta2.DGDRRunConditionCompleted,
		Status:             metav1.ConditionFalse,
		Reason:             reason,
		Message:            message,
		ObservedGeneration: run.Generation,
	})
	if err := r.Status().Patch(ctx, run, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
		return &dgdrRunRetryableError{cause: fmt.Errorf("record Job creation state %s for Run %q: %w", reason, run.Name, err)}
	}
	return nil
}

func dgdrRunSupersedingGeneration(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) (string, bool) {
	runGeneration, err := dgdrV1beta2RunGeneration(run)
	if err != nil {
		return "", false
	}
	cancelGenerationValue, ok := run.Annotations[dgdrV1beta2CancelRequestedByGenerationAnnotation]
	if !ok {
		return "", false
	}
	cancelGeneration, err := strconv.ParseInt(cancelGenerationValue, 10, 64)
	return cancelGenerationValue, err == nil && cancelGeneration > runGeneration
}

// stopAndCompleteRun requeues while Jobs are stopping. Once the API server confirms their absence,
// it completes run as Failed with reason and message. jobs are the Jobs of run the cache shows.
// run must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) stopAndCompleteRun(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	jobs []batchv1.Job,
	action, reason, message string,
) (ctrl.Result, error) {
	stopped, err := r.stopOwnedJobs(ctx, run, jobs, action)
	if err != nil {
		return ctrl.Result{}, err
	}
	if !stopped {
		return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
	}
	return r.completeStoppedRun(ctx, run, reason, message)
}

// completeStoppedRun checks for Pods that may outlive a recorded Job deleted in the background.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) completeStoppedRun(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	reason, message string,
) (ctrl.Result, error) {
	if ref := run.Status.JobRef; ref != nil && ref.UID != "" {
		pods := &corev1.PodList{}
		if err := r.APIReader.List(ctx, pods, client.InNamespace(run.Namespace),
			client.MatchingLabels{batchv1.ControllerUidLabel: string(ref.UID)}); err != nil {
			return ctrl.Result{}, fmt.Errorf("list Pods of stopped Run Job %q: %w", ref.Name, err)
		}
		for i := range pods.Items {
			if phase := pods.Items[i].Status.Phase; phase != corev1.PodSucceeded && phase != corev1.PodFailed {
				return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
			}
		}
	}
	return ctrl.Result{}, r.completeRun(ctx, run, reason, message)
}

// stopOwnedJobs stops every execution visible through either the informer cache or the API
// server. Completion is safe only after the uncached reader also confirms absence. Each deletion is
// fenced by the UID and resourceVersion of the Job as it was read, so a Job that changed since, such
// as one that finished meanwhile, is not stopped on a stale decision: the API server reports a
// Conflict, and the next pass decides again from the changed Job.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) stopOwnedJobs(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	cached []batchv1.Job,
	action string,
) (bool, error) {
	jobs := cached
	if len(jobs) == 0 {
		var err error
		jobs, err = r.uncachedOwnedJobs(ctx, run)
		if err != nil {
			return false, err
		}
	}
	if len(jobs) == 0 {
		return true, nil
	}
	for i := range jobs {
		if !jobs[i].DeletionTimestamp.IsZero() {
			continue
		}
		err := r.Delete(ctx, &jobs[i], client.PropagationPolicy(metav1.DeletePropagationForeground),
			client.Preconditions{UID: &jobs[i].UID, ResourceVersion: &jobs[i].ResourceVersion})
		if err != nil && !apierrors.IsNotFound(err) && !apierrors.IsConflict(err) {
			return false, fmt.Errorf("stop Job %q %s of Run %q: %w", jobs[i].Name, action, run.Name, err)
		}
	}
	return false, nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) completeRun(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	reason, message string,
) error {
	original := run.DeepCopy()
	run.Status.Phase = nvidiacomv1beta2.DGDRRunPhaseFailed
	now := metav1.Now()
	run.Status.CompletionTime = &now
	meta.SetStatusCondition(&run.Status.Conditions, metav1.Condition{
		Type:               nvidiacomv1beta2.DGDRRunConditionCompleted,
		Status:             metav1.ConditionTrue,
		Reason:             reason,
		Message:            message,
		ObservedGeneration: run.Generation,
	})
	if apiequality.Semantic.DeepEqual(original.Status, run.Status) {
		return nil
	}
	// The write carries the resourceVersion the cache showed, so a stale Run conflicts instead of
	// overwriting a newer status.
	if err := r.Status().Patch(ctx, run, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
		return &dgdrRunRetryableError{cause: fmt.Errorf("complete Run %q: %w", run.Name, err)}
	}
	return nil
}

func dgdrRunIsPermanentError(err error) bool {
	if _, ok := errors.AsType[*dgdrRunRetryableError](err); ok {
		return false
	}
	if _, ok := errors.AsType[*dgdrRunPermanentExecutionError](err); ok {
		return true
	}
	_, ownershipConflict := errors.AsType[*commoncontroller.OwnershipConflictError](err)
	return ownershipConflict || apierrors.IsInvalid(err)
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) ownedJobs(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
) ([]batchv1.Job, error) {
	list := &batchv1.JobList{}
	if err := r.List(ctx, list, client.InNamespace(run.Namespace),
		client.MatchingFields{dgdrRunJobControllerUIDIndex: string(run.UID)}); err != nil {
		return nil, fmt.Errorf("list Jobs of Run %q: %w", run.Name, err)
	}
	owned := make([]batchv1.Job, 0, len(list.Items))
	for i := range list.Items {
		if metav1.IsControlledBy(&list.Items[i], run) {
			owned = append(owned, list.Items[i])
		}
	}
	return owned, nil
}

const (
	dgdrRunReasonTraceSourceUnavailable = "TraceSourceUnavailable"
	dgdrRunReasonTraceSourceMissing     = "TraceSourceMissing"
	dgdrRunReasonTraceSourceDeleted     = "TraceSourceDeleted"
	dgdrRunReasonContainerWaiting       = "ContainerWaiting"
	// dgdrRunTraceClaimFinalizerPrefix and the Run UID name the finalizer by which one Run protects
	// its trace claim: nvidia.com/dgdr-run-<run-uid>.
	dgdrRunTraceClaimFinalizerPrefix = "nvidia.com/dgdr-run-"
)

// dgdrRunTraceClaimFinalizer returns the finalizer by which the Run with uid protects its trace
// claim. Each Run holds its own, so Runs that share a claim never release each other's protection.
func dgdrRunTraceClaimFinalizer(uid types.UID) string {
	return dgdrRunTraceClaimFinalizerPrefix + string(uid)
}

// traceClaim returns the claim source names, as the cache shows it, or nil when the cache shows no
// such claim. A claim that has not appeared yet keeps the Run pending, and the claim's events wake
// the Run, so the cache answers. run and source must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) traceClaim(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	source *nvidiacomv1beta2.TracePVCSource,
) (*corev1.PersistentVolumeClaim, error) {
	claim := &corev1.PersistentVolumeClaim{}
	err := r.Get(ctx, types.NamespacedName{Namespace: run.Namespace, Name: source.ClaimName}, claim)
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("get trace PersistentVolumeClaim %q in namespace %q: %w", source.ClaimName, run.Namespace, err)
	}
	return claim, nil
}

// dgdrRunUnusableTraceClaim returns why a Job could never mount claim read-only as a filesystem, or
// "" when it can. Only structured fields decide: a raw block claim, or a claim that lost its
// volume. A Pending claim is usable: a WaitForFirstConsumer claim binds only once its first pod is
// scheduled. Access modes are not checked: whether another pod holds a ReadWriteOnce or
// ReadWriteOncePod claim is a scheduling question. claim must not be nil.
func dgdrRunUnusableTraceClaim(claim *corev1.PersistentVolumeClaim) string {
	switch {
	case claim.Spec.VolumeMode != nil && *claim.Spec.VolumeMode == corev1.PersistentVolumeBlock:
		return "is a raw block volume, not a filesystem"
	case claim.Status.Phase == corev1.ClaimLost:
		return "has lost its PersistentVolume"
	default:
		return ""
	}
}

// reportMissingTraceClaim keeps run open while its trace claim does not exist. The claim's creation
// wakes the Run, which then starts. run and source must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) reportMissingTraceClaim(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	source *nvidiacomv1beta2.TracePVCSource,
) error {
	original := run.DeepCopy()
	run.Status.Phase = nvidiacomv1beta2.DGDRRunPhasePending
	meta.SetStatusCondition(&run.Status.Conditions, metav1.Condition{
		Type:   nvidiacomv1beta2.DGDRRunConditionCompleted,
		Status: metav1.ConditionFalse,
		Reason: dgdrRunReasonTraceSourceMissing,
		Message: fmt.Sprintf("trace PersistentVolumeClaim %q does not exist in namespace %q; the Run starts once it is created",
			source.ClaimName, run.Namespace),
		ObservedGeneration: run.Generation,
	})
	if apiequality.Semantic.DeepEqual(original.Status, run.Status) {
		return nil
	}
	if err := r.Status().Patch(ctx, run, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
		return &dgdrRunRetryableError{cause: fmt.Errorf("report the missing trace claim of Run %q: %w", run.Name, err)}
	}
	return nil
}

// protectTraceClaim adds the finalizer of run to claim, which the cache shows not being deleted.
// Before the Run creates its Job, job is nil and the finalizer is patched even when the cache shows
// it already: the patch carries the resourceVersion the cache showed, so the API server fails it
// when the cached claim is stale, such as when the cache has not shown the claim's deletion yet, and
// a successful patch confirms that the claim is not being deleted. The API server also refuses a new
// finalizer on a claim being deleted. Every failure is retryable: the refused finalizer is reported
// as Invalid, which would otherwise fail the Run permanently, and the next pass reads the claim again
// and cancels the Run if the claim is being deleted. While job runs, a finalizer removed by hand is
// restored; a finished job needs no protection. claim is updated to the stored object. run and claim
// must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) protectTraceClaim(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	claim *corev1.PersistentVolumeClaim,
	job *batchv1.Job,
) error {
	if job != nil && (dgdrRunJobFinished(job) || controllerutil.ContainsFinalizer(claim, dgdrRunTraceClaimFinalizer(run.UID))) {
		return nil
	}
	original := claim.DeepCopy()
	controllerutil.AddFinalizer(claim, dgdrRunTraceClaimFinalizer(run.UID))
	if err := r.Patch(ctx, claim, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
		return &dgdrRunRetryableError{cause: fmt.Errorf("protect trace PersistentVolumeClaim %q for Run %q: %w", claim.Name, run.Name, err)}
	}
	return nil
}

// cancelForDeletedTraceClaim stops the execution of run because its trace claim is being deleted or
// is gone, and then fails run with TraceSourceDeleted. jobs are the Jobs of run the cache shows.
// When the cache shows none, a Job the API server already holds is stopped as well, unless it
// finished on its own: its own outcome decides the Run once the cache shows it. The Run keeps its finalizer on
// the claim until it completes. run and source must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) cancelForDeletedTraceClaim(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	jobs []batchv1.Job,
	source *nvidiacomv1beta2.TracePVCSource,
) (ctrl.Result, error) {
	message := fmt.Sprintf("trace PersistentVolumeClaim %q in namespace %q was deleted, which cancels the Run",
		source.ClaimName, run.Namespace)
	if len(jobs) == 0 {
		live, err := r.uncachedOwnedJobs(ctx, run)
		if err != nil {
			return ctrl.Result{}, err
		}
		for i := range live {
			if dgdrRunJobFinishedOnItsOwn(&live[i]) {
				return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
			}
		}

		// The API server has just confirmed that no Job is left, so the Run completes without
		// listing the Jobs again.
		if len(live) == 0 {
			return r.completeStoppedRun(ctx, run, dgdrRunReasonTraceSourceDeleted, message)
		}
		jobs = live
	}

	return r.stopAndCompleteRun(ctx, run, jobs, "for its deleted trace claim", dgdrRunReasonTraceSourceDeleted, message)
}

// retireCompletedRun keeps a completed Run free of live executions and then releases its trace
// claim. Completed=True means that no execution of the Run is left, but a stale pass can still
// create a Job after the Run completed; such an unfinished Job is stopped. Releasing the claim is an
// absence decision the cache cannot make alone, because the Job cache can miss a Job that was just
// created, so the API server confirms that no unfinished Job of the Run is left first. run must not
// be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) retireCompletedRun(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
) (ctrl.Result, error) {
	jobs, err := r.ownedJobs(ctx, run)
	if err != nil {
		return ctrl.Result{}, err
	}
	unfinished := make([]batchv1.Job, 0, len(jobs))
	for i := range jobs {
		if !dgdrRunJobFinished(&jobs[i]) {
			unfinished = append(unfinished, jobs[i])
		}
	}
	if len(unfinished) > 0 {
		if _, err := r.stopOwnedJobs(ctx, run, unfinished, "of a completed Run"); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
	}

	// Only a trace claim that still carries the Run's finalizer needs the uncached confirmation.
	source := dgdrRunTraceClaim(run)
	if source == nil {
		return ctrl.Result{}, nil
	}
	claim, err := r.traceClaim(ctx, run, source)
	if err != nil || claim == nil || !controllerutil.ContainsFinalizer(claim, dgdrRunTraceClaimFinalizer(run.UID)) {
		return ctrl.Result{}, err
	}
	live, err := r.uncachedOwnedJobs(ctx, run)
	if err != nil {
		return ctrl.Result{}, err
	}
	for i := range live {
		if !dgdrRunJobFinished(&live[i]) {
			return ctrl.Result{RequeueAfter: dgdrRunExecutionCacheRetry}, nil
		}
	}

	original := claim.DeepCopy()
	controllerutil.RemoveFinalizer(claim, dgdrRunTraceClaimFinalizer(run.UID))
	if err := r.Patch(ctx, claim, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
		return ctrl.Result{}, fmt.Errorf("release trace PersistentVolumeClaim %q of Run %q: %w", claim.Name, run.Name, err)
	}
	return ctrl.Result{}, nil
}

// dgdrRunTraceClaim returns the claim the Run's trace is read from, or nil when it replays no trace.
// run must not be nil.
func dgdrRunTraceClaim(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) *nvidiacomv1beta2.TracePVCSource {
	if run.Spec.Workload == nil || run.Spec.Workload.Trace == nil {
		return nil
	}
	return run.Spec.Workload.Trace.Source.PersistentVolumeClaim
}

// dgdrRunTraceClaimNames indexes a Run by the claim its trace is read from.
func dgdrRunTraceClaimNames(obj client.Object) []string {
	run, ok := obj.(*nvidiacomv1beta2.DynamoGraphDeploymentRun)
	if !ok {
		return nil
	}
	if source := dgdrRunTraceClaim(run); source != nil {
		return []string{source.ClaimName}
	}
	return nil
}

// runsForTraceClaim maps a claim event to the Runs in the claim's namespace that read their trace
// from it and that the claim can still affect: a Run that has not completed, or a completed Run
// whose finalizer the claim still carries and that has yet to release it. Many Runs can share one
// claim, so waking every completed Run on each finalizer change would reconcile them all again
// for nothing.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) runsForTraceClaim(ctx context.Context, claim client.Object) []reconcile.Request {
	runs := &nvidiacomv1beta2.DynamoGraphDeploymentRunList{}
	if err := r.List(ctx, runs, client.InNamespace(claim.GetNamespace()),
		client.MatchingFields{dgdrRunTraceClaimIndex: claim.GetName()}); err != nil {
		log.FromContext(ctx).Error(err, "Could not list the Runs that read a trace claim", "claim", claim.GetName())
		return nil
	}
	requests := make([]reconcile.Request, 0, len(runs.Items))
	for i := range runs.Items {
		run := &runs.Items[i]
		if meta.IsStatusConditionTrue(run.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted) &&
			!controllerutil.ContainsFinalizer(claim, dgdrRunTraceClaimFinalizer(run.UID)) {
			continue
		}
		requests = append(requests, reconcile.Request{NamespacedName: client.ObjectKeyFromObject(run)})
	}
	return requests
}

// dgdrRunJobFinished reports whether job has a terminal JobComplete or JobFailed condition. The Job
// controller adds either only after the Job's pod terminated, so a finished Job no longer uses the
// trace claim and its outcome is final. job must not be nil.
func dgdrRunJobFinished(job *batchv1.Job) bool {
	for _, conditionType := range []batchv1.JobConditionType{batchv1.JobComplete, batchv1.JobFailed} {
		if condition := dgdrRunJobCondition(job, conditionType); condition != nil && condition.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

// dgdrRunJobFinishedOnItsOwn reports whether job finished while nothing was deleting it. A Job
// that is being deleted can still be marked failed, because the Job controller counts the pods the
// deletion removes as failed, so its outcome would only echo the deletion. job must not be nil.
func dgdrRunJobFinishedOnItsOwn(job *batchv1.Job) bool {
	return job.DeletionTimestamp.IsZero() && dgdrRunJobFinished(job)
}

// jobPods returns the pods job controls, as the cache shows them. job must not be nil.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) jobPods(ctx context.Context, job *batchv1.Job) ([]corev1.Pod, error) {
	list := &corev1.PodList{}
	if err := r.List(ctx, list, client.InNamespace(job.Namespace), client.MatchingLabels{batchv1.JobNameLabel: job.Name}); err != nil {
		return nil, fmt.Errorf("list pods of Job %q: %w", job.Name, err)
	}
	pods := make([]corev1.Pod, 0, len(list.Items))
	for i := range list.Items {
		if metav1.IsControlledBy(&list.Items[i], job) {
			pods = append(pods, list.Items[i])
		}
	}
	return pods, nil
}

// dgdrRunWaitingContainer returns the first sweeper, then publisher, container of pods that waits
// for a reason other than its ordinary start, such as a mount, configuration or image error. The
// result is only a diagnostic: a waiting container may start once its cause is fixed, so it never
// ends the Run. Only the container name and its waiting reason and message are read, which the
// operator's pod cache keeps.
func dgdrRunWaitingContainer(pods []corev1.Pod) (string, corev1.ContainerStateWaiting, bool) {
	for _, name := range []string{dgdrRunSweeperContainer, dgdrRunPublisherContainer} {
		for i := range pods {
			for _, status := range pods[i].Status.ContainerStatuses {
				waiting := status.State.Waiting
				if status.Name != name || waiting == nil {
					continue
				}
				switch waiting.Reason {
				case "", "ContainerCreating", "PodInitializing":
					continue
				}
				return name, *waiting, true
			}
		}
	}
	return "", corev1.ContainerStateWaiting{}, false
}

// dgdrRunJobPod reports whether obj is a pod of a Job named like a Run's AISimulate Job.
func dgdrRunJobPod(obj client.Object) bool {
	owner := metav1.GetControllerOf(obj)
	return owner != nil && owner.Kind == "Job" && owner.APIVersion == batchv1.SchemeGroupVersion.String() &&
		strings.HasSuffix(owner.Name, "-"+dgdrRunResourceComponent)
}

// runForJobPod maps a pod event to the Run that controls the pod's Job.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) runForJobPod(ctx context.Context, pod client.Object) []reconcile.Request {
	owner := metav1.GetControllerOf(pod)
	if owner == nil {
		return nil
	}
	job := &batchv1.Job{}
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.GetNamespace(), Name: owner.Name}, job); err != nil {
		if !apierrors.IsNotFound(err) {
			log.FromContext(ctx).Error(err, "Could not get the Job of a pod", "pod", pod.GetName(), "job", owner.Name)
		}
		return nil
	}
	run := metav1.GetControllerOf(job)
	if job.UID != owner.UID || run == nil ||
		run.Kind != "DynamoGraphDeploymentRun" || run.APIVersion != nvidiacomv1beta2.GroupVersion.String() {
		return nil
	}
	return []reconcile.Request{{Namespace: job.Namespace, Name: run.Name}}
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) uncachedOwnedJobs(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
) ([]batchv1.Job, error) {
	if r.APIReader == nil {
		return nil, errors.New("API reader is required to confirm Job absence")
	}
	list := &batchv1.JobList{}
	if err := r.APIReader.List(ctx, list, client.InNamespace(run.Namespace)); err != nil {
		return nil, fmt.Errorf("list Jobs of Run %q from the API: %w", run.Name, err)
	}
	owned := make([]batchv1.Job, 0, len(list.Items))
	for i := range list.Items {
		if metav1.IsControlledBy(&list.Items[i], run) {
			owned = append(owned, list.Items[i])
		}
	}
	return owned, nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) reconcilePublisherAccess(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	name string,
) error {
	sa := &corev1.ServiceAccount{Name: name, Namespace: run.Namespace}
	if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, sa, func() error {
		if sa.ResourceVersion != "" {
			if err := commoncontroller.CheckControllerOwnership(sa, run, r.Scheme()); err != nil {
				return err
			}
		}
		return controllerutil.SetControllerReference(run, sa, r.Scheme())
	}); err != nil {
		return fmt.Errorf("reconcile ServiceAccount %q: %w", name, err)
	}

	role := &rbacv1.Role{Name: name, Namespace: run.Namespace}
	if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, role, func() error {
		if role.ResourceVersion != "" {
			if err := commoncontroller.CheckControllerOwnership(role, run, r.Scheme()); err != nil {
				return err
			}
		}
		role.Rules = dgdrRunPublisherRules(run.Name)
		return controllerutil.SetControllerReference(run, role, r.Scheme())
	}); err != nil {
		return fmt.Errorf("reconcile Role %q: %w", name, err)
	}

	binding := &rbacv1.RoleBinding{Name: name, Namespace: run.Namespace}
	if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, binding, func() error {
		if binding.ResourceVersion != "" {
			if err := commoncontroller.CheckControllerOwnership(binding, run, r.Scheme()); err != nil {
				return err
			}
		}
		binding.RoleRef = rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "Role", Name: name}
		binding.Subjects = []rbacv1.Subject{{Kind: "ServiceAccount", Name: name, Namespace: run.Namespace}}
		return controllerutil.SetControllerReference(run, binding, r.Scheme())
	}); err != nil {
		return fmt.Errorf("reconcile RoleBinding %q: %w", name, err)
	}
	return nil
}

func dgdrRunPublisherRules(runName string) []rbacv1.PolicyRule {
	return []rbacv1.PolicyRule{
		{
			APIGroups:     []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources:     []string{"dynamographdeploymentruns"},
			ResourceNames: []string{runName},
			Verbs:         []string{"get", "list", "watch"},
		},
		{
			APIGroups:     []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources:     []string{"dynamographdeploymentruns/finalizers"},
			ResourceNames: []string{runName},
			Verbs:         []string{"update"},
		},
		{
			APIGroups:     []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources:     []string{"dynamographdeploymentruns/status"},
			ResourceNames: []string{runName},
			Verbs:         []string{"get", "update", "patch"},
		},
		{
			APIGroups: []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources: []string{"dynamographdeploymentcandidates"},
			Verbs:     []string{"get", "list", "watch", "create", "patch", "delete"},
		},
		{
			APIGroups: []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources: []string{"dynamographdeploymentcandidates/status"},
			Verbs:     []string{"get", "update", "patch"},
		},
		{
			APIGroups: []string{""},
			Resources: []string{"pods"},
			Verbs:     []string{"get", "list", "watch"},
		},
		{
			APIGroups: []string{nvidiacomv1beta2.GroupVersion.Group},
			Resources: []string{"dynamographdeployments"},
			Verbs:     []string{"create"}, // Server-side dry-run uses the normal create authorization.
		},
	}
}

// reconcileInput reuses a Run's frozen input or creates it before the Job starts.
// run must not be nil; job is nil before the Run has a Job.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) reconcileInput(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	job *batchv1.Job,
	name string,
) (dgdrRunExecution, error) {
	configMap := &corev1.ConfigMap{}
	key := types.NamespacedName{Namespace: run.Namespace, Name: name}
	err := r.Get(ctx, key, configMap)
	if err == nil {
		return r.existingRunExecution(configMap, run)
	}
	if !apierrors.IsNotFound(err) {
		return dgdrRunExecution{}, fmt.Errorf("get ConfigMap %q: %w", name, err)
	}

	if job != nil {
		if r.APIReader != nil {
			// Distinguish cache lag from deletion before declaring frozen input lost.
			// Status and watches cannot prove whether the ConfigMap currently exists;
			// rebuilding it from current operator settings would change this Run's input.
			persisted := &corev1.ConfigMap{}
			apiErr := r.APIReader.Get(ctx, key, persisted)
			if apiErr == nil {
				return dgdrRunExecution{}, fmt.Errorf(
					"%w: ConfigMap %q exists in the API but is not visible in the controller cache",
					errDGDRRunExecutionPending, name,
				)
			}
			if !apierrors.IsNotFound(apiErr) {
				return dgdrRunExecution{}, fmt.Errorf("read ConfigMap %q directly from the API: %w", name, apiErr)
			}
		}
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf(
			"immutable execution ConfigMap %q is missing while Job %q exists; refusing to reconstruct it from current operator configuration",
			name, job.Name,
		)}
	}

	// Require publisher configuration only when freezing a new execution, not when observing an existing Run.
	if r.OperatorImage == "" {
		return dgdrRunExecution{}, errors.New("operator image is required for the DGDR Run publisher; set --operator-image")
	}

	// Resolve every execution value before creating the immutable artifact.
	execution := dgdrRunExecution{
		SnapshotPath:        dgdrRunSnapshotPath,
		PlannerImage:        r.PlannerImage,
		DefaultHFToken:      true,
		PlannerPullPolicy:   corev1.PullIfNotPresent,
		PublisherImage:      r.OperatorImage,
		PublisherPullPolicy: r.OperatorImagePullPolicy,
	}
	if execution.PublisherPullPolicy == "" {
		execution.PublisherPullPolicy = corev1.PullIfNotPresent
	}
	execution.DynamoVersion, err = dgdrRunDynamoVersion(execution.PlannerImage, r.DynamoVersion)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: err}
	}
	execution.RuntimeImageSource, err = dgdrRunRuntimeImageSource(execution.PlannerImage, execution.DynamoVersion)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: err}
	}
	execution.ImagePullSecrets, err = r.dgdrRunImagePullSecrets(run.Namespace, execution.PlannerImage, execution.PublisherImage)
	if err != nil {
		return dgdrRunExecution{}, err
	}

	input, err := dgdrRunInput(run, execution.RuntimeImageSource, execution.DynamoVersion)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: err}
	}
	contents, err := aisimulate.MarshalInput(input)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf("encode AISimulate input: %w", err)}
	}
	execution.Input, err = dgdrRunStatusInput(string(contents))
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: err}
	}
	pullSecrets, err := json.Marshal(execution.ImagePullSecrets)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf("encode image pull secrets: %w", err)}
	}

	configMap = &corev1.ConfigMap{
		Name:      name,
		Namespace: run.Namespace,
		Annotations: map[string]string{
			dgdrRunSnapshotPathAnnotation: execution.SnapshotPath,
		},
		Immutable: new(true),
		Data: map[string]string{
			dgdrRunInputKey:               string(contents),
			dgdrRunPlannerImageKey:        execution.PlannerImage,
			dgdrRunPlannerPullPolicyKey:   string(execution.PlannerPullPolicy),
			dgdrRunRuntimeImageSourceKey:  execution.RuntimeImageSource,
			dgdrRunPublisherImageKey:      execution.PublisherImage,
			dgdrRunPublisherPullPolicyKey: string(execution.PublisherPullPolicy),
			dgdrRunDynamoVersionKey:       execution.DynamoVersion,
			dgdrRunSnapshotPathKey:        execution.SnapshotPath,
			dgdrRunImagePullSecretsKey:    string(pullSecrets),
			dgdrRunDefaultHFTokenKey:      strconv.FormatBool(execution.DefaultHFToken),
		},
	}
	desired := configMap
	configMap = &corev1.ConfigMap{Name: name, Namespace: run.Namespace}
	operation, err := controllerutil.CreateOrUpdate(ctx, r.Client, configMap, func() error {
		if configMap.ResourceVersion != "" {
			return commoncontroller.CheckControllerOwnership(configMap, run, r.Scheme())
		}
		configMap.Annotations = desired.Annotations
		configMap.Immutable = desired.Immutable
		configMap.Data = desired.Data
		return controllerutil.SetControllerReference(run, configMap, r.Scheme())
	})
	if err != nil {
		return dgdrRunExecution{}, fmt.Errorf("reconcile ConfigMap %q: %w", name, err)
	}
	if operation != controllerutil.OperationResultCreated {
		return r.existingRunExecution(configMap, run)
	}
	return execution, nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) existingRunExecution(
	configMap *corev1.ConfigMap,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
) (dgdrRunExecution, error) {
	if err := commoncontroller.CheckControllerOwnership(configMap, run, r.Scheme()); err != nil {
		return dgdrRunExecution{}, err
	}
	if configMap.Immutable == nil || !*configMap.Immutable {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf(
			"execution ConfigMap %q must be immutable", configMap.Name)}
	}
	execution, err := dgdrRunExecutionFromConfigMap(configMap)
	if err != nil {
		return dgdrRunExecution{}, &dgdrRunPermanentExecutionError{cause: fmt.Errorf("read ConfigMap %q: %w", configMap.Name, err)}
	}
	return execution, nil
}

func dgdrRunInput(
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	runtimeImageSource string,
	dynamoVersion string,
) (map[string]any, error) {
	if run.Spec.Recommendation == nil || run.Spec.Recommendation.MaxCandidates < 1 {
		return nil, errors.New("spec.recommendation.maxCandidates must be defaulted before the Run is created")
	}
	output := map[string]any{
		"name":           run.Name,
		"max_candidates": int64(run.Spec.Recommendation.MaxCandidates),
	}
	underlay := map[string]any{"dgdr_run": output}
	input, err := aisimulate.LowerWithUnderlay(&run.Spec.NativeSearchInput, underlay)
	if err != nil {
		return nil, err
	}

	// Apply operator-owned execution values after user overrides have won over public search fields.
	reserved := map[string]any{
		"name":                     run.Name,
		"max_candidates":           int64(run.Spec.Recommendation.MaxCandidates),
		"snapshot_dir":             dgdrRunSnapshotPath,
		"namespace":                run.Namespace,
		"runtime_image":            runtimeImageSource,
		"runtime_version_override": dynamoVersion,
		"derive_runtime_images":    true,
	}
	// Derive is_pareto from the effective optimization.target after inputOverrides have been
	// applied, not from the typed spec.objective.mode, so that override-driven Pareto searches
	// and override-driven scalar downgrades both propagate correctly to the output adapter.
	effectiveTarget, _, err := unstructured.NestedString(input, "optimization", "target")
	if err != nil {
		return nil, fmt.Errorf("read effective optimization.target: %w", err)
	}
	reserved["is_pareto"] = effectiveTarget == aisimulate.TargetPareto
	if effectiveTarget == aisimulate.TargetPareto {
		// Supply the objectives so the adapter can apply Pareto dominance filtering in
		// on_candidate and on_round without having to parse the full workload config.
		// Pareto mode always uses the default pair; override-driven Pareto inherits it too.
		reserved["pareto_objectives"] = []any{"throughput_per_gpu", "throughput_per_user"}
	}
	if run.Spec.Hardware != nil && run.Spec.Hardware.NumGPUsPerNode != nil {
		reserved["num_gpus_per_node"] = int64(*run.Spec.Hardware.NumGPUsPerNode)
	}
	for key, value := range reserved {
		if err := unstructured.SetNestedField(input, value, "dgdr_run", key); err != nil {
			return nil, fmt.Errorf("set operator-owned dgdr_run.%s: %w", key, err)
		}
	}
	return input, nil
}

type dgdrRunExecution struct {
	SnapshotPath        string
	PlannerImage        string
	PlannerPullPolicy   corev1.PullPolicy
	RuntimeImageSource  string
	PublisherImage      string
	PublisherPullPolicy corev1.PullPolicy
	DynamoVersion       string
	ImagePullSecrets    []corev1.LocalObjectReference
	Input               *runtime.RawExtension
	DefaultHFToken      bool
}

func dgdrRunDynamoVersion(plannerImage, dynamoVersion string) (string, error) {
	if version, err := runtimeversion.ParseImageVersion(plannerImage); err == nil {
		return version.String(), nil
	}
	version, err := runtimeversion.Parse(dynamoVersion)
	if err != nil {
		return "", fmt.Errorf("resolve Dynamo version for planner image %q: %w", plannerImage, err)
	}
	return version.String(), nil
}

func dgdrRunRuntimeImageSource(plannerImage, dynamoVersion string) (string, error) {
	ref := strings.TrimSpace(plannerImage)
	nameAndTag, _, hasDigest := strings.Cut(ref, "@")
	lastSlash, lastColon := strings.LastIndex(nameAndTag, "/"), strings.LastIndex(nameAndTag, ":")
	if lastColon > lastSlash && lastColon < len(nameAndTag)-1 {
		return nameAndTag, nil
	}
	if hasDigest {
		return nameAndTag + ":" + dynamoVersion, nil
	}
	return "", fmt.Errorf(
		"resolve runtime images for planner image %q: a shared release tag is required, optionally with a repository-specific digest",
		plannerImage,
	)
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) dgdrRunImagePullSecrets(
	namespace string,
	images ...string,
) ([]corev1.LocalObjectReference, error) {
	if r.DockerSecretRetriever == nil {
		return nil, nil
	}

	// Resolve every execution image against secrets visible in the Run namespace.
	var refs []corev1.LocalObjectReference
	for _, image := range images {
		names, err := r.DockerSecretRetriever.GetSecrets(namespace, image)
		if err != nil {
			return nil, &dgdrRunRetryableError{cause: fmt.Errorf(
				"resolve image pull secrets for %q in namespace %q: %w", image, namespace, err)}
		}
		additional := make([]corev1.LocalObjectReference, 0, len(names))
		for _, name := range names {
			additional = append(additional, corev1.LocalObjectReference{Name: name})
		}
		refs = commoncontroller.AppendUniqueImagePullSecrets(refs, additional)
	}
	return refs, nil
}

func dgdrRunExecutionFromConfigMap(configMap *corev1.ConfigMap) (dgdrRunExecution, error) {
	execution := dgdrRunExecution{
		PlannerImage:        configMap.Data[dgdrRunPlannerImageKey],
		PlannerPullPolicy:   corev1.PullPolicy(configMap.Data[dgdrRunPlannerPullPolicyKey]),
		RuntimeImageSource:  configMap.Data[dgdrRunRuntimeImageSourceKey],
		PublisherImage:      configMap.Data[dgdrRunPublisherImageKey],
		PublisherPullPolicy: corev1.PullPolicy(configMap.Data[dgdrRunPublisherPullPolicyKey]),
		DynamoVersion:       configMap.Data[dgdrRunDynamoVersionKey],
		SnapshotPath:        configMap.Data[dgdrRunSnapshotPathKey],
		DefaultHFToken:      configMap.Data[dgdrRunDefaultHFTokenKey] == "true",
	}
	for key, value := range map[string]string{
		dgdrRunPlannerImageKey:        execution.PlannerImage,
		dgdrRunPlannerPullPolicyKey:   string(execution.PlannerPullPolicy),
		dgdrRunRuntimeImageSourceKey:  execution.RuntimeImageSource,
		dgdrRunPublisherImageKey:      execution.PublisherImage,
		dgdrRunPublisherPullPolicyKey: string(execution.PublisherPullPolicy),
		dgdrRunDynamoVersionKey:       execution.DynamoVersion,
		dgdrRunSnapshotPathKey:        execution.SnapshotPath,
	} {
		if value == "" {
			return dgdrRunExecution{}, fmt.Errorf("data key %q is empty", key)
		}
	}
	if execution.PlannerPullPolicy != corev1.PullAlways &&
		execution.PlannerPullPolicy != corev1.PullIfNotPresent &&
		execution.PlannerPullPolicy != corev1.PullNever {
		return dgdrRunExecution{}, fmt.Errorf("data key %q=%q is not a valid image pull policy", dgdrRunPlannerPullPolicyKey, execution.PlannerPullPolicy)
	}
	if execution.PublisherPullPolicy != corev1.PullAlways &&
		execution.PublisherPullPolicy != corev1.PullIfNotPresent &&
		execution.PublisherPullPolicy != corev1.PullNever {
		return dgdrRunExecution{}, fmt.Errorf("data key %q=%q is not a valid image pull policy", dgdrRunPublisherPullPolicyKey, execution.PublisherPullPolicy)
	}

	// Decode the immutable credentials and effective input.
	var err error
	if err := json.Unmarshal([]byte(configMap.Data[dgdrRunImagePullSecretsKey]), &execution.ImagePullSecrets); err != nil {
		return dgdrRunExecution{}, fmt.Errorf("decode data key %q: %w", dgdrRunImagePullSecretsKey, err)
	}
	execution.Input, err = dgdrRunStatusInput(configMap.Data[dgdrRunInputKey])
	if err != nil {
		return dgdrRunExecution{}, fmt.Errorf("decode data key %q: %w", dgdrRunInputKey, err)
	}
	return execution, nil
}

func validateDGDRRunJobExecution(
	job *batchv1.Job,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	inputConfigMapName string,
	execution dgdrRunExecution,
) error {
	if job.Annotations[dgdrRunSnapshotPathAnnotation] != execution.SnapshotPath {
		return errors.New("snapshot paths differ")
	}
	if err := validateDGDRRunJobSpec(&job.Spec); err != nil {
		return err
	}
	pod := &job.Spec.Template.Spec
	if pod.RestartPolicy != corev1.RestartPolicyNever {
		return errors.New("pod restart policy differs")
	}
	if pod.HostPID || pod.HostIPC || pod.HostNetwork ||
		(pod.ShareProcessNamespace != nil && *pod.ShareProcessNamespace) {
		return errors.New("pod namespace isolation differs")
	}
	if len(pod.InitContainers) != 0 {
		return errors.New("init containers are not allowed")
	}
	if err := validateDGDRRunPodSecurityContext(pod.SecurityContext, run); err != nil {
		return err
	}
	if pod.ServiceAccountName != inputConfigMapName || pod.AutomountServiceAccountToken == nil || *pod.AutomountServiceAccountToken {
		return errors.New("publisher service-account identities differ")
	}
	if len(pod.Containers) != 2 {
		return fmt.Errorf("container count differs: got %d, want 2", len(pod.Containers))
	}

	// Match both container identities, their immutable bindings and all credentials.
	planner, found := dgdrRunContainer(pod.Containers, dgdrRunSweeperContainer)
	if !found {
		return errors.New("planner image identities differ")
	}
	if err := validateDGDRRunPlannerContainer(&planner, run, execution); err != nil {
		return err
	}
	publisher, found := dgdrRunContainer(pod.Containers, dgdrRunPublisherContainer)
	if !found {
		return errors.New("publisher image identities differ")
	}
	if err := validateDGDRRunPublisherContainer(&publisher, run, execution); err != nil {
		return err
	}
	if err := validateDGDRRunVolumes(pod.Volumes, run, inputConfigMapName); err != nil {
		return err
	}
	if !apiequality.Semantic.DeepEqual(pod.ImagePullSecrets, execution.ImagePullSecrets) {
		return errors.New("image pull secrets differ")
	}
	return nil
}

func validateDGDRRunPlannerContainer(
	planner *corev1.Container,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	execution dgdrRunExecution,
) error {
	if planner.Image != execution.PlannerImage || planner.ImagePullPolicy != execution.PlannerPullPolicy {
		return errors.New("planner image identities differ")
	}
	if err := validateDGDRRunContainerSecurityContext(planner.SecurityContext, ptr.To[int64](1000)); err != nil {
		return fmt.Errorf("planner security context differs: %w", err)
	}
	if !apiequality.Semantic.DeepEqual(planner.Command, dgdrRunSweeperCommand()) ||
		!apiequality.Semantic.DeepEqual(planner.Args, dgdrRunSweeperArgs(execution.SnapshotPath)) {
		return errors.New("planner command or arguments differ")
	}
	if !apiequality.Semantic.DeepEqual(planner.Env, dgdrRunSweeperEnv(run, execution.DefaultHFToken)) || len(planner.EnvFrom) != 0 {
		return errors.New("planner environment differs")
	}
	if planner.Lifecycle != nil {
		return errors.New("planner lifecycle differs")
	}
	if !apiequality.Semantic.DeepEqual(planner.VolumeMounts, dgdrRunSweeperVolumeMounts(run, execution.SnapshotPath)) {
		return errors.New("planner volume mounts differ")
	}
	return nil
}

func validateDGDRRunPublisherContainer(
	publisher *corev1.Container,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	execution dgdrRunExecution,
) error {
	if publisher.Image != execution.PublisherImage || publisher.ImagePullPolicy != execution.PublisherPullPolicy {
		return errors.New("publisher image identities differ")
	}
	if err := validateDGDRRunContainerSecurityContext(publisher.SecurityContext, nil); err != nil {
		return fmt.Errorf("publisher security context differs: %w", err)
	}
	if !apiequality.Semantic.DeepEqual(publisher.Command, dgdrRunPublisherCommand()) ||
		!apiequality.Semantic.DeepEqual(publisher.Args, dgdrRunPublisherArgs(run, execution.SnapshotPath)) {
		return errors.New("publisher command, arguments or identity differ")
	}
	if err := validateDGDRRunPublisherEnv(publisher.Env); err != nil {
		return err
	}
	if len(publisher.EnvFrom) != 0 {
		return errors.New("publisher environment differs")
	}
	if publisher.Lifecycle != nil {
		return errors.New("publisher lifecycle differs")
	}
	if !apiequality.Semantic.DeepEqual(publisher.VolumeMounts, dgdrRunPublisherVolumeMounts(execution.SnapshotPath)) {
		return errors.New("publisher volume mounts differ")
	}
	return nil
}

func validateDGDRRunJobSpec(spec *batchv1.JobSpec) error {
	if spec.BackoffLimit == nil || *spec.BackoffLimit != 0 {
		return errors.New("Job backoff limit differs")
	}
	if (spec.Parallelism != nil && *spec.Parallelism != 1) ||
		(spec.Completions != nil && *spec.Completions != 1) {
		return errors.New("Job cardinality differs")
	}
	if spec.CompletionMode != nil && *spec.CompletionMode != batchv1.NonIndexedCompletion {
		return errors.New("Job completion mode differs")
	}
	if (spec.Suspend != nil && *spec.Suspend) || (spec.ManualSelector != nil && *spec.ManualSelector) {
		return errors.New("Job execution policy differs")
	}
	if spec.ActiveDeadlineSeconds != nil || spec.SuccessPolicy != nil ||
		spec.BackoffLimitPerIndex != nil || spec.MaxFailedIndexes != nil ||
		spec.TTLSecondsAfterFinished != nil || spec.ManagedBy != nil {
		return errors.New("Job execution policy differs")
	}
	// Jobs from earlier operators have no pod failure policy. With the disruption rule, a pod is
	// replaced only after it failed, so two publishers never run at once.
	if spec.PodFailurePolicy == nil {
		if spec.PodReplacementPolicy != nil && *spec.PodReplacementPolicy != batchv1.TerminatingOrFailed {
			return errors.New("Job execution policy differs")
		}
	} else if !apiequality.Semantic.DeepEqual(spec.PodFailurePolicy, dgdrRunPodFailurePolicy()) ||
		spec.PodReplacementPolicy == nil || *spec.PodReplacementPolicy != batchv1.Failed {
		return errors.New("Job execution policy differs")
	}
	return nil
}

func validateDGDRRunPodSecurityContext(security *corev1.PodSecurityContext, run *nvidiacomv1beta2.DynamoGraphDeploymentRun) error {
	if security == nil {
		return errors.New("pod fsGroup differs")
	}

	// The pod requests no fsGroup. Earlier operators set fsGroup 65532 on every Run Job; such a Job
	// mounts no trace or data cache claim, so a Run without either keeps accepting it and an operator
	// upgrade does not fail its in-flight sweep.
	if security.FSGroup != nil && (dgdrRunTraceClaim(run) != nil || dgdrRunDataCache(run) != nil ||
		*security.FSGroup != dgdrRunLegacyFSGroup) {
		return errors.New("pod fsGroup differs")
	}
	if !apiequality.Semantic.DeepEqual(security.SupplementalGroups, dgdrRunPodSecurityContext(run).SupplementalGroups) {
		return errors.New("pod supplemental groups differ")
	}
	if security.RunAsNonRoot == nil || !*security.RunAsNonRoot {
		return errors.New("pod runAsNonRoot differs")
	}
	if security.SeccompProfile == nil || security.SeccompProfile.Type != corev1.SeccompProfileTypeRuntimeDefault {
		return errors.New("pod seccomp profile differs")
	}
	return nil
}

func validateDGDRRunContainerSecurityContext(security *corev1.SecurityContext, runAsUser *int64) error {
	if security == nil || security.AllowPrivilegeEscalation == nil || *security.AllowPrivilegeEscalation {
		return errors.New("allowPrivilegeEscalation must be false")
	}
	if security.Privileged != nil && *security.Privileged {
		return errors.New("privileged must be false")
	}
	if security.RunAsNonRoot != nil && !*security.RunAsNonRoot {
		return errors.New("runAsNonRoot cannot be disabled")
	}
	if security.SeccompProfile != nil && security.SeccompProfile.Type != corev1.SeccompProfileTypeRuntimeDefault {
		return errors.New("seccomp profile cannot weaken the pod default")
	}
	if security.ProcMount != nil && *security.ProcMount != corev1.DefaultProcMount {
		return errors.New("procMount cannot weaken the container default")
	}
	if security.Capabilities == nil || len(security.Capabilities.Add) != 0 ||
		!apiequality.Semantic.DeepEqual(security.Capabilities.Drop, []corev1.Capability{"ALL"}) {
		return errors.New("all capabilities must be dropped")
	}
	if !apiequality.Semantic.DeepEqual(security.RunAsUser, runAsUser) {
		return errors.New("runAsUser differs")
	}
	return nil
}

func validateDGDRRunPublisherEnv(env []corev1.EnvVar) error {
	if len(env) != 2 {
		return errors.New("publisher pod identity environment differs")
	}
	for name, fieldPath := range map[string]string{
		"POD_NAMESPACE": "metadata.namespace",
		"POD_NAME":      "metadata.name",
	} {
		found := false
		for i := range env {
			if env[i].Name == name && env[i].Value == "" && env[i].ValueFrom != nil &&
				env[i].ValueFrom.FieldRef != nil && env[i].ValueFrom.FieldRef.FieldPath == fieldPath {
				found = true
				break
			}
		}
		if !found {
			return errors.New("publisher pod identity environment differs")
		}
	}
	return nil
}

func validateDGDRRunVolumes(
	volumes []corev1.Volume,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	inputConfigMapName string,
) error {
	if len(volumes) != len(dgdrRunVolumes(run, inputConfigMapName)) {
		return errors.New("input, snapshot or publisher credential volumes differ")
	}
	input, found := dgdrRunVolume(volumes, dgdrRunInputVolume)
	if !found || input.ConfigMap == nil || input.ConfigMap.Name != inputConfigMapName ||
		len(input.ConfigMap.Items) != 0 || input.ConfigMap.Optional != nil || !dgdrRunDefaultMode(input.ConfigMap.DefaultMode) {
		return errors.New("input, snapshot or publisher credential volumes differ")
	}
	snapshot, found := dgdrRunVolume(volumes, dgdrRunSnapshotVolume)
	if !found || snapshot.EmptyDir == nil || !apiequality.Semantic.DeepEqual(snapshot.EmptyDir, &corev1.EmptyDirVolumeSource{}) {
		return errors.New("input, snapshot or publisher credential volumes differ")
	}
	publisher, found := dgdrRunVolume(volumes, dgdrRunServiceAccountVolume)
	if !found || publisher.Projected == nil ||
		!dgdrRunDefaultMode(publisher.Projected.DefaultMode) ||
		!apiequality.Semantic.DeepEqual(publisher.Projected.Sources, dgdrRunPublisherKubeAPIVolume(run).Projected.Sources) {
		return errors.New("input, snapshot or publisher credential volumes differ")
	}

	// A Run that replays a trace mounts exactly its claim, read-only.
	if source := dgdrRunTraceClaim(run); source != nil {
		trace, found := dgdrRunVolume(volumes, dgdrRunTraceVolume)
		if !found || !apiequality.Semantic.DeepEqual(trace, dgdrRunTraceClaimVolume(source)) {
			return errors.New("trace volume differs")
		}
	}

	if source := dgdrRunDataCache(run); source != nil {
		cache, found := dgdrRunVolume(volumes, dgdrRunDataCacheVolume)
		if !found || !apiequality.Semantic.DeepEqual(cache, dgdrRunDataCacheClaimVolume(source)) {
			return errors.New("data cache volume differs")
		}
	}
	return nil
}

func dgdrRunDefaultMode(mode *int32) bool {
	return mode == nil || *mode == int32(0o644)
}

func dgdrRunVolume(volumes []corev1.Volume, name string) (corev1.Volume, bool) {
	var found *corev1.Volume
	for i := range volumes {
		if volumes[i].Name != name {
			continue
		}
		if found != nil {
			return corev1.Volume{}, false
		}
		found = &volumes[i]
	}
	if found == nil {
		return corev1.Volume{}, false
	}
	return *found, true
}

func dgdrRunContainer(containers []corev1.Container, name string) (corev1.Container, bool) {
	for _, container := range containers {
		if container.Name == name {
			return container, true
		}
	}
	return corev1.Container{}, false
}

func dgdrRunStatusInput(contents string) (*runtime.RawExtension, error) {
	raw, err := yaml.YAMLToJSON([]byte(contents))
	if err != nil {
		return nil, fmt.Errorf("decode AISimulate input: %w", err)
	}
	var input map[string]json.RawMessage
	if err := json.Unmarshal(raw, &input); err != nil {
		return nil, fmt.Errorf("decode AISimulate input: %w", err)
	}
	if input == nil {
		return nil, errors.New("decode AISimulate input: expected an object")
	}
	return &runtime.RawExtension{Raw: raw}, nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) buildJob(
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	name string,
	execution dgdrRunExecution,
) *batchv1.Job {
	// Pin the named planner-image user to its numeric UID so kubelet can enforce runAsNonRoot.
	sweeperSecurityContext := dgdrRunContainerSecurityContext()
	sweeperSecurityContext.RunAsUser = ptr.To[int64](1000)

	job := &batchv1.Job{
		Name:      name,
		Namespace: run.Namespace,
		Annotations: map[string]string{
			dgdrRunSnapshotPathAnnotation: execution.SnapshotPath,
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:         ptr.To[int32](0),
			PodFailurePolicy:     dgdrRunPodFailurePolicy(),
			PodReplacementPolicy: ptr.To(batchv1.Failed),
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					ServiceAccountName:           name,
					AutomountServiceAccountToken: new(false),
					RestartPolicy:                corev1.RestartPolicyNever,
					SecurityContext:              dgdrRunPodSecurityContext(run),
					ImagePullSecrets:             append([]corev1.LocalObjectReference(nil), execution.ImagePullSecrets...),
					Containers: []corev1.Container{
						{
							Name:            dgdrRunSweeperContainer,
							Image:           execution.PlannerImage,
							ImagePullPolicy: execution.PlannerPullPolicy,
							Command:         dgdrRunSweeperCommand(),
							Args:            dgdrRunSweeperArgs(execution.SnapshotPath),
							Env:             dgdrRunSweeperEnv(run, execution.DefaultHFToken),
							SecurityContext: sweeperSecurityContext,
							VolumeMounts:    dgdrRunSweeperVolumeMounts(run, execution.SnapshotPath),
						},
						{
							Name:            dgdrRunPublisherContainer,
							Image:           execution.PublisherImage,
							ImagePullPolicy: execution.PublisherPullPolicy,
							Command:         dgdrRunPublisherCommand(),
							Args:            dgdrRunPublisherArgs(run, execution.SnapshotPath),
							Env:             dgdrRunPublisherEnv(),
							SecurityContext: dgdrRunContainerSecurityContext(),
							VolumeMounts:    dgdrRunPublisherVolumeMounts(execution.SnapshotPath),
						},
					},
					Volumes: dgdrRunVolumes(run, name),
				},
			},
		},
	}
	return job
}

// dgdrRunPodFailurePolicy replaces a pod that a node disruption ended instead of failing the Run;
// the search and its publication are idempotent, so the replacement can run them again.
func dgdrRunPodFailurePolicy() *batchv1.PodFailurePolicy {
	return &batchv1.PodFailurePolicy{Rules: []batchv1.PodFailurePolicyRule{{
		Action: batchv1.PodFailurePolicyActionIgnore,
		OnPodConditions: []batchv1.PodFailurePolicyOnPodConditionsPattern{{
			Type: corev1.DisruptionTarget, Status: corev1.ConditionTrue,
		}},
	}}}
}

func dgdrRunSweeperCommand() []string {
	return []string{"aisimulate"}
}

func dgdrRunSweeperArgs(snapshotPath string) []string {
	return []string{
		"recommend", "--stack", "dynamo",
		"--config", dgdrRunInputPath,
		"--output", "dgdr_run",
		"--output-dir", snapshotPath,
		"--overwrite",
	}
}

func dgdrRunPublisherCommand() []string {
	return []string{dgdrRunPublisherBinary}
}

func dgdrRunPublisherArgs(run *nvidiacomv1beta2.DynamoGraphDeploymentRun, snapshotPath string) []string {
	return []string{
		"--snapshot-dir", snapshotPath,
		"--run-name", run.Name,
		"--run-uid", string(run.UID),
		"--sweeper-container", dgdrRunSweeperContainer,
	}
}

// dgdrRunSweeperEnv returns the token and data cache environment for the Run Job.
// The frozen default only applies when the Run supplies no Secret key reference. run must not be nil.
func dgdrRunSweeperEnv(run *nvidiacomv1beta2.DynamoGraphDeploymentRun, defaultHFToken bool) []corev1.EnvVar {
	var env []corev1.EnvVar
	if run.Spec.AISim != nil && run.Spec.AISim.HuggingFaceToken != nil {
		token := run.Spec.AISim.HuggingFaceToken
		env = append(env, corev1.EnvVar{Name: "HF_TOKEN", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{
			Name: token.Name,
			Key:  token.Key,
		}}})
	} else if defaultHFToken {
		env = append(env, common.HuggingFaceTokenEnv())
	}
	if source := dgdrRunDataCache(run); source != nil {
		env = append(env, corev1.EnvVar{Name: "AISIM_DATA_CACHE", Value: dgdrRunDataCacheMountPath})
		if source.ReadOnly {
			env = append(env, corev1.EnvVar{Name: "AISIM_DATA_OFFLINE", Value: "1"})
		}
	}
	return env
}

// dgdrRunDataCache returns the claim that holds run's AISimulate data cache, or nil when run names
// none. run must not be nil.
func dgdrRunDataCache(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) *nvidiacomv1beta2.AISimDataCachePVCSource {
	if run.Spec.AISim == nil || run.Spec.AISim.DataCache == nil {
		return nil
	}
	return &run.Spec.AISim.DataCache.PersistentVolumeClaim
}

func dgdrRunPublisherEnv() []corev1.EnvVar {
	return []corev1.EnvVar{
		{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}},
		{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}},
	}
}

// dgdrRunPodSecurityContext returns the pod security context of run's Job. The pod sets no
// fsGroup, for which kubelet and CSI drivers may chown and chmod a volume recursively; a Run that
// replays a trace gets the trace group as a supplemental group instead, which changes no volume.
// run must not be nil.
func dgdrRunPodSecurityContext(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) *corev1.PodSecurityContext {
	security := &corev1.PodSecurityContext{
		RunAsNonRoot: new(true),
		SeccompProfile: &corev1.SeccompProfile{
			Type: corev1.SeccompProfileTypeRuntimeDefault,
		},
	}
	if dgdrRunTraceClaim(run) != nil {
		security.SupplementalGroups = []int64{dgdrRunTraceGroup}
	}
	return security
}

// dgdrRunSweeperVolumeMounts returns the sweeper's mounts. Only AISimulate reads the trace: it
// mounts the one trace file read-only through a subPath, which the kubelet resolves inside the
// claim, refusing a symlink that resolves outside it. run must not be nil.
func dgdrRunSweeperVolumeMounts(run *nvidiacomv1beta2.DynamoGraphDeploymentRun, snapshotPath string) []corev1.VolumeMount {
	mounts := []corev1.VolumeMount{
		{Name: dgdrRunInputVolume, MountPath: dgdrRunInputMountPath, ReadOnly: true},
		{Name: dgdrRunSnapshotVolume, MountPath: snapshotPath},
	}
	if source := dgdrRunTraceClaim(run); source != nil {
		mounts = append(mounts, corev1.VolumeMount{
			Name: dgdrRunTraceVolume, MountPath: aisimulate.TracePath(source.SubPath), SubPath: source.SubPath, ReadOnly: true,
		})
	}
	if source := dgdrRunDataCache(run); source != nil {
		mounts = append(mounts, corev1.VolumeMount{
			Name: dgdrRunDataCacheVolume, MountPath: dgdrRunDataCacheMountPath, ReadOnly: source.ReadOnly,
		})
	}
	return mounts
}

func dgdrRunPublisherVolumeMounts(snapshotPath string) []corev1.VolumeMount {
	return []corev1.VolumeMount{
		{Name: dgdrRunSnapshotVolume, MountPath: snapshotPath},
		{Name: dgdrRunServiceAccountVolume, MountPath: dgdrRunServiceAccountMountPath, ReadOnly: true},
	}
}

// dgdrRunVolumes returns the volumes of run's Job, with the trace claim mounted read-only when run
// replays a trace and the data cache claim when run names one. run must not be nil.
func dgdrRunVolumes(run *nvidiacomv1beta2.DynamoGraphDeploymentRun, inputConfigMapName string) []corev1.Volume {
	volumes := []corev1.Volume{
		{Name: dgdrRunInputVolume, ConfigMap: &corev1.ConfigMapVolumeSource{Name: inputConfigMapName}},
		{Name: dgdrRunSnapshotVolume, EmptyDir: &corev1.EmptyDirVolumeSource{}},
		dgdrRunPublisherKubeAPIVolume(run),
	}
	if source := dgdrRunTraceClaim(run); source != nil {
		volumes = append(volumes, dgdrRunTraceClaimVolume(source))
	}
	if source := dgdrRunDataCache(run); source != nil {
		volumes = append(volumes, dgdrRunDataCacheClaimVolume(source))
	}
	return volumes
}

// dgdrRunDataCacheClaimVolume returns the volume of the data cache claim source names. source must not
// be nil.
func dgdrRunDataCacheClaimVolume(source *nvidiacomv1beta2.AISimDataCachePVCSource) corev1.Volume {
	return corev1.Volume{
		Name: dgdrRunDataCacheVolume,
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
			ClaimName: source.ClaimName,
			ReadOnly:  source.ReadOnly,
		},
	}
}

// dgdrRunTraceClaimVolume returns the read-only volume of the claim source names. source must not
// be nil.
func dgdrRunTraceClaimVolume(source *nvidiacomv1beta2.TracePVCSource) corev1.Volume {
	return corev1.Volume{
		Name: dgdrRunTraceVolume,
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
			ClaimName: source.ClaimName,
			ReadOnly:  true,
		},
	}
}

func dgdrRunContainerSecurityContext() *corev1.SecurityContext {
	return &corev1.SecurityContext{
		AllowPrivilegeEscalation: new(false),
		Capabilities: &corev1.Capabilities{
			Drop: []corev1.Capability{"ALL"},
		},
	}
}

func dgdrRunStartConfigMapName(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) string {
	uid := sha256.Sum256([]byte(run.UID))
	return dgdrRunResourceName(run.Name) + "-start-" + hex.EncodeToString(uid[:6])
}

func dgdrRunPublisherKubeAPIVolume(run *nvidiacomv1beta2.DynamoGraphDeploymentRun) corev1.Volume {
	return corev1.Volume{
		Name: dgdrRunServiceAccountVolume,
		Projected: &corev1.ProjectedVolumeSource{
			Sources: []corev1.VolumeProjection{
				{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{
					Path: "token", ExpirationSeconds: new(dgdrRunServiceAccountTokenTTL),
				}},
				{ConfigMap: &corev1.ConfigMapProjection{
					Name:  ConfigMapNameKubeRootCA,
					Items: []corev1.KeyToPath{{Key: "ca.crt", Path: "ca.crt"}},
				}},
				{DownwardAPI: &corev1.DownwardAPIProjection{Items: []corev1.DownwardAPIVolumeFile{{
					Path: "namespace", FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.namespace"},
				}}}},
				{ConfigMap: &corev1.ConfigMapProjection{Name: dgdrRunStartConfigMapName(run)}},
			},
		},
	}
}

// releaseRunJobStart lets kubelet start the containers only after the Run records this Job's UID.
// A Job created after an ambiguous Create was abandoned never gets this required ConfigMap.
func (r *DynamoGraphDeploymentRunV1beta2Reconciler) releaseRunJobStart(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	job *batchv1.Job,
) error {
	name := dgdrRunStartConfigMapName(run)
	volume, ok := dgdrRunVolume(job.Spec.Template.Spec.Volumes, dgdrRunServiceAccountVolume)
	if !ok || volume.Projected == nil {
		return nil
	}

	// Jobs created by earlier controllers have no start ConfigMap to release.
	for _, source := range volume.Projected.Sources {
		if source.ConfigMap == nil || source.ConfigMap.Name != name {
			continue
		}
		gate := &corev1.ConfigMap{Name: name, Namespace: job.Namespace}
		if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, gate, func() error {
			if gate.ResourceVersion != "" {
				return commoncontroller.CheckControllerOwnership(gate, job, r.Scheme())
			}
			gate.Immutable = new(true)

			// Garbage-collect the ConfigMap with the Job without requiring access to jobs/finalizers.
			return controllerutil.SetControllerReference(job, gate, r.Scheme(), controllerutil.WithBlockOwnerDeletion(false))
		}); err != nil {
			return fmt.Errorf("release start of Run Job %q: %w", job.Name, err)
		}
		break
	}
	return nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) reconcileRunStatus(
	ctx context.Context,
	run *nvidiacomv1beta2.DynamoGraphDeploymentRun,
	job *batchv1.Job,
	input *runtime.RawExtension,
) error {
	original := run.DeepCopy()
	if input != nil {
		run.Status.AISim = &nvidiacomv1beta2.AISimRunStatus{Input: input.DeepCopy()}
	}
	run.Status.JobRef = &nvidiacomv1beta2.ResourceReference{Name: job.Name, UID: job.UID}
	run.Status.Phase = nvidiacomv1beta2.DGDRRunPhasePending
	reason, message := dgdrRunReasonPending, dgdrRunMessagePending
	completed := metav1.ConditionFalse

	if job.Status.StartTime != nil {
		run.Status.StartTime = job.Status.StartTime.DeepCopy()
	}
	if condition := dgdrRunJobCondition(job, batchv1.JobComplete); condition != nil && condition.Status == corev1.ConditionTrue {
		run.Status.Phase = nvidiacomv1beta2.DGDRRunPhaseSucceeded
		reason, message = dgdrRunReasonSucceeded, dgdrRunMessageSucceeded
		completed = metav1.ConditionTrue
		run.Status.CompletionTime = dgdrRunCompletionTime(job)
	} else if condition := dgdrRunJobCondition(job, batchv1.JobFailed); condition != nil && condition.Status == corev1.ConditionTrue {
		run.Status.Phase = nvidiacomv1beta2.DGDRRunPhaseFailed
		reason, message = r.dgdrRunFailure(ctx, job, condition)
		completed = metav1.ConditionTrue
		run.Status.CompletionTime = dgdrRunCompletionTime(job)
	} else if job.Status.Active > 0 || job.Status.StartTime != nil {
		run.Status.Phase = nvidiacomv1beta2.DGDRRunPhaseRunning
		reason, message = dgdrRunReasonRunning, dgdrRunMessageRunning
	}

	// A container of the unfinished Job that waits on an error is reported verbatim. It keeps the
	// Run open: the container may start once its cause is fixed, and only the Job's conditions or an
	// explicit cancellation end the Run.
	if completed == metav1.ConditionFalse {
		pods, err := r.jobPods(ctx, job)
		if err != nil {
			return err
		}
		if container, waiting, found := dgdrRunWaitingContainer(pods); found {
			reason = dgdrRunReasonContainerWaiting
			message = fmt.Sprintf("container %q is waiting: %s: %s", container, waiting.Reason, waiting.Message)
		}
	}

	meta.SetStatusCondition(&run.Status.Conditions, metav1.Condition{
		Type:               nvidiacomv1beta2.DGDRRunConditionCompleted,
		Status:             completed,
		Reason:             reason,
		Message:            message,
		ObservedGeneration: run.Generation,
	})

	// A stale Run must not overwrite a newer status, such as a terminal cancellation, so the write
	// carries the resourceVersion the cache showed.
	if !apiequality.Semantic.DeepEqual(original.Status, run.Status) {
		if err := r.Status().Patch(ctx, run, client.MergeFromWithOptions(original, client.MergeFromWithOptimisticLock{})); err != nil {
			return &dgdrRunRetryableError{cause: fmt.Errorf("update Run %q status: %w", run.Name, err)}
		}
	}
	if completed == metav1.ConditionFalse && job.DeletionTimestamp.IsZero() {
		return r.releaseRunJobStart(ctx, run, job)
	}
	return nil
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) dgdrRunFailure(
	ctx context.Context,
	job *batchv1.Job,
	condition *batchv1.JobCondition,
) (string, string) {
	pods := &corev1.PodList{}
	if err := r.List(ctx, pods, client.InNamespace(job.Namespace), client.MatchingLabels{batchv1.JobNameLabel: job.Name}); err != nil {
		log.FromContext(ctx).Error(err, "Could not inspect failed AISimulate Job pods", "job", job.Name)
		return dgdrRunReasonJobFailed, condition.Message
	}
	if terminated := dgdrRunFailedContainer(pods.Items, job, dgdrRunPublisherContainer); terminated != nil {
		message := dgdrRunPublisherFailureMessage(terminated)
		switch int(terminated.ExitCode) {
		case dgdrrunpublisher.ExitRunFailed:
			return dgdrRunReasonSearchFailed, message
		case dgdrrunpublisher.ExitProtocolViolation:
			return dgdrRunReasonProtocolViolation, message
		case dgdrrunpublisher.ExitReconcileFailed:
			return dgdrRunReasonPublicationFailed, message
		default:
			return dgdrRunReasonJobFailed, message
		}
	}
	if terminated := dgdrRunFailedContainer(pods.Items, job, dgdrRunSweeperContainer); terminated != nil {
		return dgdrRunReasonSearchFailed, dgdrRunFailureMessage(dgdrRunSweeperContainer, terminated)
	}
	message := condition.Message
	if message == "" {
		message = "AISimulate Job failed"
	}
	return dgdrRunReasonJobFailed, message
}

func dgdrRunFailedContainer(
	pods []corev1.Pod,
	job *batchv1.Job,
	containerName string,
) *corev1.ContainerStateTerminated {
	for i := range pods {
		// The Job ignored a disrupted pod and replaced it; its containers report the disruption,
		// not the failure.
		if !metav1.IsControlledBy(&pods[i], job) || dgdrRunPodDisrupted(&pods[i]) {
			continue
		}
		for j := range pods[i].Status.ContainerStatuses {
			status := &pods[i].Status.ContainerStatuses[j]
			if status.Name == containerName && status.State.Terminated != nil && status.State.Terminated.ExitCode != 0 {
				return status.State.Terminated
			}
		}
	}
	return nil
}

func dgdrRunPodDisrupted(pod *corev1.Pod) bool {
	for _, condition := range pod.Status.Conditions {
		if condition.Type == corev1.DisruptionTarget && condition.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

func dgdrRunPublisherFailureMessage(terminated *corev1.ContainerStateTerminated) string {
	var outcome dgdrrunpublisher.TerminalOutcome
	if err := json.Unmarshal([]byte(terminated.Message), &outcome); err == nil {
		parts := make([]string, 0, 2)
		for _, part := range []string{outcome.Message, outcome.Error} {
			if part = strings.TrimSpace(part); part != "" {
				parts = append(parts, part)
			}
		}
		if len(parts) > 0 {
			return strings.Join(parts, ": ")
		}
	}
	return dgdrRunFailureMessage(dgdrRunPublisherContainer, terminated)
}

func dgdrRunFailureMessage(containerName string, terminated *corev1.ContainerStateTerminated) string {
	if terminated.Message != "" {
		return terminated.Message
	}
	if terminated.Reason != "" {
		return terminated.Reason
	}
	return fmt.Sprintf("container %s exited with code %d", containerName, terminated.ExitCode)
}

func dgdrRunCompletionTime(job *batchv1.Job) *metav1.Time {
	if job.Status.CompletionTime != nil {
		return job.Status.CompletionTime.DeepCopy()
	}
	for _, condition := range job.Status.Conditions {
		if (condition.Type == batchv1.JobComplete || condition.Type == batchv1.JobFailed) && condition.Status == corev1.ConditionTrue {
			return condition.LastTransitionTime.DeepCopy()
		}
	}
	return nil
}

func dgdrRunJobCondition(job *batchv1.Job, conditionType batchv1.JobConditionType) *batchv1.JobCondition {
	for i := range job.Status.Conditions {
		if job.Status.Conditions[i].Type == conditionType {
			return &job.Status.Conditions[i]
		}
	}
	return nil
}

func dgdrRunResourceName(runName string) string {
	suffix := "-" + dgdrRunResourceComponent
	if len(runName)+len(suffix) <= dgdrRunMaxJobNameLength {
		return runName + suffix
	}
	sum := sha256.Sum256([]byte(runName))
	hash := hex.EncodeToString(sum[:6])
	room := dgdrRunMaxJobNameLength - len(suffix) - len(hash) - 1
	prefix := strings.TrimRight(runName[:room], "-.")
	return prefix + "-" + hash + suffix
}

func (r *DynamoGraphDeploymentRunV1beta2Reconciler) SetupWithManager(mgr ctrl.Manager) error {
	if r.APIReader == nil {
		r.APIReader = mgr.GetAPIReader()
	}
	if r.PlannerImage == "" {
		return errors.New("planner image is required for the DGDR Run sweeper")
	}
	if err := mgr.GetFieldIndexer().IndexField(
		context.Background(), &batchv1.Job{}, dgdrRunJobControllerUIDIndex, dgdrRunJobControllerUIDs,
	); err != nil {
		return fmt.Errorf("index Jobs by Run controller UID: %w", err)
	}
	if err := mgr.GetFieldIndexer().IndexField(
		context.Background(), &nvidiacomv1beta2.DynamoGraphDeploymentRun{}, dgdrRunTraceClaimIndex, dgdrRunTraceClaimNames,
	); err != nil {
		return fmt.Errorf("index Runs by trace claim: %w", err)
	}
	return ctrl.NewControllerManagedBy(mgr).
		Named("dynamographdeploymentrun-v1beta2").
		For(&nvidiacomv1beta2.DynamoGraphDeploymentRun{}, builder.WithPredicates(predicate.Funcs{
			UpdateFunc: dgdrRunUpdateTriggersReconcile,
		})).
		Owns(&batchv1.Job{}).
		Owns(&corev1.ConfigMap{}).
		Owns(&corev1.ServiceAccount{}).
		Owns(&rbacv1.Role{}).
		Owns(&rbacv1.RoleBinding{}).
		Watches(&corev1.PersistentVolumeClaim{}, handler.EnqueueRequestsFromMapFunc(r.runsForTraceClaim)).
		Watches(&corev1.Pod{}, handler.EnqueueRequestsFromMapFunc(r.runForJobPod),
			builder.WithPredicates(predicate.NewPredicateFuncs(dgdrRunJobPod))).
		WithEventFilter(commoncontroller.EphemeralDeploymentEventFilter(r.Config, r.RuntimeConfig)).
		Complete(r)
}

// dgdrRunUpdateTriggersReconcile keeps creation status writes from bypassing the error backoff.
func dgdrRunUpdateTriggersReconcile(update event.UpdateEvent) bool {
	oldRun := update.ObjectOld.(*nvidiacomv1beta2.DynamoGraphDeploymentRun)
	newRun := update.ObjectNew.(*nvidiacomv1beta2.DynamoGraphDeploymentRun)
	if oldRun.Generation != newRun.Generation ||
		!apiequality.Semantic.DeepEqual(oldRun.Annotations, newRun.Annotations) ||
		!oldRun.DeletionTimestamp.Equal(newRun.DeletionTimestamp) {
		return true
	}

	condition := meta.FindStatusCondition(newRun.Status.Conditions, nvidiacomv1beta2.DGDRRunConditionCompleted)
	return condition == nil || condition.Reason != dgdrRunReasonJobCreating && condition.Reason != dgdrRunReasonJobCreateRetrying
}

func dgdrRunJobControllerUIDs(obj client.Object) []string {
	owner := metav1.GetControllerOf(obj)
	if owner == nil || owner.Kind != "DynamoGraphDeploymentRun" || owner.APIVersion != nvidiacomv1beta2.GroupVersion.String() {
		return nil
	}
	return []string{string(owner.UID)}
}
