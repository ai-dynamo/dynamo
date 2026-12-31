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

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	inputRevisionAnnotation     = "lpx.nvidia.com/input-revision"
	buildsAnnotation            = "lpx.nvidia.com/build-urls-digest"
	checkpointsAnnotation       = "lpx.nvidia.com/checkpoints-digest"
	hybridCheckpointsAnnotation = "lpx.nvidia.com/hybrid-checkpoints-digest"
)

// graphReconciler reconciles LPXGraphDeployments using their owning DGD's configuration.
type graphReconciler struct {
	recorder              events.EventRecorder
	runtimeConfig         *commoncontroller.RuntimeConfig
	modelRegistry         lpx.ModelRegistry
	modelExpress          *modelExpressQueue
	config                *configv1alpha1.OperatorConfiguration
	dockerSecretRetriever dynamo.SecretsRetriever
	apiReader             client.Reader

	client.Client
}

// Setup registers the LPX controller and its dependencies when LPX is enabled.
func Setup(mgr ctrl.Manager, config *configv1alpha1.OperatorConfiguration, runtimeConfig *commoncontroller.RuntimeConfig, secrets dynamo.SecretsRetriever) error {
	if !runtimeConfig.Gate.Enabled(features.LPX) {
		return nil
	}

	r := &graphReconciler{
		recorder:              mgr.GetEventRecorder("lpxgraphdeployment"),
		runtimeConfig:         runtimeConfig,
		config:                config,
		dockerSecretRetriever: secrets,
		apiReader:             mgr.GetAPIReader(),
		Client:                mgr.GetClient(),
	}

	if runtimeConfig.Gate.Enabled(features.Grove) {
		var err error
		r.modelRegistry, err = newLPXModelRegistry(config)
		if err != nil {
			return err
		}
	}

	if err := r.setupWithManager(mgr); err != nil {
		return fmt.Errorf("unable to create LPXGraphDeployment controller: %w", err)
	}

	return nil
}

func (r *graphReconciler) GetRecorder() events.EventRecorder {
	return r.recorder
}

// +kubebuilder:rbac:groups=nvidia.com,resources=lpxgraphdeployments,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=lpxgraphdeployments/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=nvidia.com,resources=lpxgraphdeployments/finalizers,verbs=update
// SetControllerReference sets blockOwnerDeletion=true on PCS-owned LPUPipelineRequests,
// requiring update permission on the owner's finalizers subresource.
// +kubebuilder:rbac:groups=grove.io,resources=podcliquesets/finalizers,verbs=update
// +kubebuilder:rbac:groups=grove.io,resources=podcliques/scale;podcliquescalinggroups/scale,verbs=update
// +kubebuilder:rbac:groups=scheduling.lpu.nvidia.com,resources=lpupipelinerequests,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;patch;delete
// +kubebuilder:rbac:groups=core,resources=nodes,verbs=get;list;watch

// Reconcile observes dependencies once, then persists the final child status.
// Workload observations use the cache; Grove validates writes against its installed API.
// Cached misses and write conflicts are retried.
// These observations are not an atomic snapshot; watches converge later edits.
func (r *graphReconciler) Reconcile(ctx context.Context, req ctrl.Request) (result ctrl.Result, err error) {
	// Discard a pass on deletion, handoff, or any exit that is not waiting for a worker.
	var retainResults bool
	var failure string
	if r.modelExpress != nil {
		defer func() {
			if !retainResults {
				r.modelExpress.finish(req.NamespacedName, err != nil, failure)
			}
		}()
	}
	deployment := &v1alpha1.LPXGraphDeployment{}
	if err := r.Get(ctx, req.NamespacedName, deployment); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if !deployment.DeletionTimestamp.IsZero() {
		return ctrl.Result{}, nil
	}

	// A step whose error must not stop the pass, and a final plan that the Cyborg
	// placement refuses.
	var stepErr, refused, refreshErr error
	var dgd *v1beta1.DynamoGraphDeployment

	// Persist the combined outcome before converting errors into bounded retries.
	defer func(previous *v1alpha1.LPXGraphDeploymentStatus) {
		if stepErr != nil {
			err = errors.Join(err, stepErr)
			// A later workload wakeup must not postpone failed release cleanup or placement.
			if result.RequeueAfter > 0 {
				result.RequeueAfter = min(result.RequeueAfter, pipelineRequestDeadlineRetryInterval)
			}
		}

		recordGraphOutcome(deployment, refused, err, retainResults)

		statusErr := r.updateStatus(ctx, deployment, previous)
		// Retry a conflicting status write with the same result. A second
		// download can report only progress and lose the terminal error.
		if statusErr != nil {
			retainResults = true
		} else {
			r.warnModelExpressFailure(dgd, deployment, previous, err)
		}
		if statusErr != nil || refreshErr != nil {
			err = errors.Join(err, statusErr, refreshErr)
			result = ctrl.Result{}
			return
		}

		// Preserve bounded wakeups after reporting the failure; otherwise use error backoff.
		if err != nil && result.RequeueAfter > 0 {
			log.FromContext(ctx).Error(err, "retrying reconciliation after a bounded delay")
			err = nil
		}
	}(deployment.Status.DeepCopy())

	// Retain replica facts but invalidate readiness until this invocation observes the component.
	for name, component := range deployment.Status.Components {
		component.Conditions = nil
		deployment.Status.Components[name] = component
	}

	markBuildCheckpointAdoption(r.config.Infrastructure.ModelExpressURL, deployment)

	if !r.runtimeConfig.Gate.Enabled(features.Grove) {
		setReadyCondition(deployment, v1beta1.DGDStateFailed, "Grove is disabled")
		return ctrl.Result{}, nil
	}

	dgd, err = r.currentDGD(ctx, deployment)
	if err != nil {
		return ctrl.Result{}, err
	}
	if dgd == nil {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the matching DynamoGraphDeployment")
		return ctrl.Result{}, nil
	}

	// Resolve the owned Grove hierarchy from one cache observation. A PCS that does
	// not exist stays nil, and the workload step creates it.
	pcs, err := getPodCliqueSet(ctx, r.Client, deployment)
	if client.IgnoreNotFound(err) != nil {
		return ctrl.Result{}, err
	}

	var (
		pcsgs    map[string]*grovev1alpha1.PodCliqueScalingGroup
		pclqs    map[string]*grovev1alpha1.PodClique
		requests map[string]*lpxv1alpha1.LPUPipelineRequest
	)

	if pcs != nil {
		if !pcs.DeletionTimestamp.IsZero() {
			meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for PodCliqueSet garbage collection")
			return ctrl.Result{}, nil
		}

		// Wait for every configured group before reconciling an existing PCS.
		pcsgs, err = getPodCliqueScalingGroups(ctx, r.Client, pcs)
		if err != nil {
			return ctrl.Result{}, err
		}

		if len(pcsgs) != len(pcs.Spec.Template.PodCliqueScalingGroupConfigs) {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for all LPX scaling groups")
			return ctrl.Result{}, nil
		}

		pclqs, err = getPodCliques(ctx, r.Client, pcs, pcsgs)
		if err != nil {
			return ctrl.Result{}, err
		}

		requests, err = r.getPipelineRequests(ctx, pcs)
		if err != nil {
			return ctrl.Result{}, err
		}

		// ModelExpress can be unavailable before we resolve the desired workloads.
		r.reconcileReadiness(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests)

		// A replacement Cyborg Pod of a serving replica must not wait behind its placement
		// gate for a download. A placement error must not stop the PodCliqueSet write that
		// corrects it.
		refused, stepErr = r.reconcileCyborgPlacement(ctx, pcs, pcsgs, pclqs, requests)
	}

	// Cleanup follows DGD handoff and owned Grove observations, but precedes downloads
	// and desired workload resolution. Before PCS synchronization, Grove may recreate
	// Agents from the old template, requiring another release cycle.
	stepErr = errors.Join(stepErr, r.removeReleasedAgentPods(ctx, pcsgs, requests))

	result, err = r.reconcileWorkloads(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests)
	if errors.Is(err, errModelExpressPending) {
		retainResults = true
		ready := meta.FindStatusCondition(deployment.Status.Conditions, v1alpha1.LPXReadyCondition)
		if prior := r.modelExpress.failure(req.NamespacedName); prior != "" && ready.Reason != v1alpha1.LPXReadyReasonFailed {
			setReadyCondition(deployment, v1beta1.DGDStateFailed, prior)
		}
		return ctrl.Result{}, nil
	}
	if errors.Is(err, errRefreshFailed) {
		refreshErr, err = err, nil
		setRefreshCondition(deployment, refreshErr)
	} else if _, download := errors.AsType[*downloadFailures](err); err != nil && !download {
		failure = truncateMessage(err.Error(), maxConditionMessageSize)
	}
	return result, err
}

// A stale handoff or a missing owner must wait for the DGD watch. Neither
// authorizes publication or cleanup for the preceding graph.
func (r *graphReconciler) currentDGD(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment) (*v1beta1.DynamoGraphDeployment, error) {
	dgd, err := getDynamoGraphDeployment(ctx, r.Client, deployment)
	if err != nil {
		return nil, client.IgnoreNotFound(err)
	}
	if !dgd.DeletionTimestamp.IsZero() || !dgd.HasLPXComponent() {
		return nil, nil
	}
	restartToken := dynamo.LPXRestartToken(dgd, deployment.Annotations[dynamo.LPXRestartAnnotation])
	revision, err := dynamo.LPXInputRevision(dgd, restartToken)
	if err != nil {
		return nil, fmt.Errorf("compute DynamoGraphDeployment input revision: %w", err)
	}
	if deployment.Spec.InputRevision != revision {
		log.FromContext(ctx).V(4).Info("LPXGraphDeployment is outdated", "expectedRevision", revision, "inputRevision", deployment.Spec.InputRevision)
		return nil, nil
	}
	return dgd, nil
}

// reconcileWorkloads consumes owned observations; DGD and deployment are non-nil.
// A nil pcs means initial creation, with no pcsgs, pclqs or requests. Otherwise
// pcsgs contains every configured group; pclqs contains owned, non-deleting cliques.
// On error, Reconcile persists status before applying deadline retries.
//
//nolint:gocyclo // Keep lifecycle ordering explicit in one reconciliation path.
func (r *graphReconciler) reconcileWorkloads(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	pcs *grovev1alpha1.PodCliqueSet,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
) (result ctrl.Result, err error) {
	builds, buildDigest, err := collectBuilds(dgd, r.modelRegistry)
	if err != nil {
		return ctrl.Result{}, err
	}
	if r.modelExpress != nil {
		r.modelExpress.begin(deployment, buildDigest)
	}
	// Only a successful PCS write confirms publication. Status can describe a replacement.
	sameBuilds := pcs != nil && pcs.Annotations[buildsAnnotation] == buildDigest
	published := sameBuilds && pcs.Annotations[inputRevisionAnnotation] == deployment.Spec.InputRevision &&
		!isSchedulingFailedConditionCurrent(deployment)
	// An edit can adopt checkpoints before a manifest read succeeds. Compare
	// the publication with the hybrid inputs recorded from its own snapshot.
	adopt := adoptBuildCheckpoints(r.config.Infrastructure.ModelExpressURL, deployment)
	mismatchPrefix := fmt.Sprintf("CheckpointSetChanged:%s:%t:", buildDigest, adopt)
	refresh := false
	if published {
		expected := emptyCheckpointDigest
		if adopt {
			expected = pcs.Annotations[hybridCheckpointsAnnotation]
		}
		// A later resolution can supersede the snapshot, and its PCS write
		// can succeed even when the following child status write fails.
		mismatch := meta.FindStatusCondition(deployment.Status.Conditions, checkpointMismatchCondition)
		known := mismatch != nil && strings.HasPrefix(mismatch.Reason, mismatchPrefix)
		if known {
			expected = strings.TrimPrefix(mismatch.Reason, mismatchPrefix)
		}
		refresh = expected != "" && expected == pcs.Annotations[checkpointsAnnotation]
		if refresh {
			if known {
				meta.RemoveStatusCondition(&deployment.Status.Conditions, checkpointMismatchCondition)
			}
			clearPublishedCheckpointFailure(deployment, buildDigest, expected)
		}
	}
	if !refresh {
		meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
	}
	result, err = r.reconcileModelDownloads(ctx, deployment, builds, refresh)
	updateDownloadFailure(deployment, buildDigest, "", builds, buildKey, !refresh && (result.RequeueAfter > 0 || err == errModelExpressPending), err)
	if err != nil || result.RequeueAfter > 0 {
		return result, err
	}

	// Resolve and render every workload before deleting the running PCS.
	var workloads []*lpx.Workload
	if r.modelExpress != nil && len(builds) != 0 {
		// Resolve the immutable snapshots in one batch. Rendering, writes and
		// live health always use the latest observations on the graph worker.
		input := *deployment
		resolved := r.modelExpress.lookup(client.ObjectKeyFromObject(deployment), "manifests", func(ctx context.Context, result *modelExpressResult) {
			result.workloads, result.err = r.resolveWorkloads(ctx, &input, dgd)
		})
		if resolved == nil {
			if !refresh {
				setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the LPX compile manifest")
				appendDownloadFailure(deployment)
			}
			return ctrl.Result{}, errModelExpressPending
		}
		workloads, err = resolved.workloads, resolved.err
	} else {
		workloads, err = r.resolveWorkloads(ctx, deployment, dgd)
	}
	if err != nil {
		if refresh && manifestUnavailable(err) {
			return ctrl.Result{}, fmt.Errorf("%w: %w", errRefreshFailed, err)
		}
		meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
		return ctrl.Result{}, err
	}

	// A render failure must not hide a checkpoint change from a later rollback.
	checkpoints := workloadCheckpoints(workloads)
	hybridDigest := downloadDigest(checkpoints, (*lpx.Checkpoint).Key)
	checkpointDigest := hybridDigest
	if !adopt {
		checkpoints = nil
		checkpointDigest = emptyCheckpointDigest
	}
	if sameBuilds {
		if pcs.Annotations[checkpointsAnnotation] == checkpointDigest {
			refresh = published
			meta.RemoveStatusCondition(&deployment.Status.Conditions, checkpointMismatchCondition)
		} else {
			refresh = false
			meta.RemoveStatusCondition(&deployment.Status.Conditions, refreshFailedCondition)
			meta.SetStatusCondition(&deployment.Status.Conditions, metav1.Condition{
				Type: checkpointMismatchCondition, Status: metav1.ConditionTrue, ObservedGeneration: deployment.Generation,
				Reason: mismatchPrefix + checkpointDigest, Message: "The selected checkpoints differ from the published PodCliqueSet",
			})
		}
	}

	// Share the rendered identities with capacity management and request publication.
	desiredPCS, resources, err := r.renderDesiredPodCliqueSet(ctx, deployment, dgd, workloads, pcs)
	if err != nil {
		return ctrl.Result{}, err
	}

	// Validate the complete replacement before starting checkpoint transfers.
	result, err = r.reconcileCheckpointDownloads(ctx, deployment, checkpoints, refresh)
	updateDownloadFailure(deployment, buildDigest, checkpointDigest, checkpoints, (*lpx.Checkpoint).Key, !refresh && (result.RequeueAfter > 0 || err == errModelExpressPending), err)
	if err != nil || result.RequeueAfter > 0 {
		return result, err
	}

	setRefreshCondition(deployment, nil)

	// Grove rolls compatible layouts; immutable structure changes replace the PCS.
	if pcs != nil && !podCliqueSetLayoutMatches(pcs, desiredPCS) {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the previous PodCliqueSet and its requests to be deleted")
		return ctrl.Result{}, deletePodCliqueSet(ctx, r, pcs)
	}

	// Resolve capacity and requests for the complete graph before any group is changed.
	var (
		scalingRequired bool
		scalingBlocked  = dynamo.GroveScalingBlocked(pcs)

		desiredRequests  = make(map[string]*lpxv1alpha1.LPUPipelineRequest)
		explicitReplicas = make(map[string]*int32, len(workloads))
		missingRequests  []*lpxv1alpha1.LPUPipelineRequest
		expiredRequests  []*lpxv1alpha1.LPUPipelineRequest
		deadlineAt       time.Time
	)

	// Prepare requests only after observing the PCS, in publication order.
	if pcs != nil {
		for _, workload := range workloads {
			pcsg := pcsgs[workload.ScalingGroup()]
			// Keep request ordinals aligned with the capacity Grove permits us to manage.
			replicas, explicit, required, err := resolveWorkloadCapacity(dgd.GetComponentByName(workload.ServingComponentName()), pcsg, pclqs, workload, scalingBlocked)
			if err != nil {
				return ctrl.Result{}, err
			}
			explicitReplicas[workload.ScalingGroup()] = explicit
			scalingRequired = scalingRequired || required

			desired, missing := resolvePipelineRequests(deployment, requests, workload, replicas)

			maps.Copy(desiredRequests, desired)
			missingRequests = append(missingRequests, missing...)

			secondsByModel := pipelineRequestDeadlineSeconds(dgd, workload)
			expired, next := pipelineRequestDeadlines(desired, secondsByModel, deadlineAt)
			if explicit != nil {
				_, removed := expiredPipelineRequestSuffix(slices.Collect(maps.Values(desired)), expired, pcsg.Spec.Replicas)
				scalingRequired = scalingRequired || len(removed) > 0
			}
			expiredRequests = append(expiredRequests, expired...)
			deadlineAt = next
		}
	}

	scalingDeferred := scalingBlocked && scalingRequired
	setScalingDeferredCondition(deployment, scalingDeferred)

	// Preserve the earliest deadline across workloads on every subsequent return.
	defer func() {
		result = requeueForPipelineRequestDeadline(deadlineAt, result, err)
	}()

	// Let the API server refuse a new request before a PCS update rolls the running workload to it.
	// PCS replacement is not covered: it deletes the workload before its requests are prepared.
	if len(missingRequests) > 0 {
		change, err := commoncontroller.GetSpecChangeResult(pcs, desiredPCS, commoncontroller.WithPreservedListOrder(true))
		if err == nil && change.SpecNeedsUpdate {
			err = r.validatePipelineRequests(ctx, pcs, missingRequests)
		}
		if err != nil {
			return ctrl.Result{}, err
		}
	}

	// Synchronize configuration before any scale-up, scale-down, or request retirement.
	if err := r.reconcileRuntimeResources(ctx, deployment, resources); err != nil {
		return ctrl.Result{}, err
	}

	modified, err := r.syncPodCliqueSet(ctx, deployment, pcs, desiredPCS, buildDigest, checkpointDigest, hybridDigest)
	if err != nil {
		if apierrors.IsAlreadyExists(err) || apierrors.IsConflict(err) {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the PodCliqueSet cache observation")
			return ctrl.Result{}, nil
		}

		return ctrl.Result{}, err
	}

	meta.RemoveStatusCondition(&deployment.Status.Conditions, checkpointMismatchCondition)

	// The PCS watch must expose a write before requests use its new configuration.
	if modified {
		setScalingDeferredCondition(deployment, scalingRequired)
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the PodCliqueSet cache observation")
		return ctrl.Result{}, nil
	}

	// Scale owned groups only when the rollout permits replica writes.
	capacityChanged, err := r.scaleDownWorkloadCapacity(ctx, pcsgs, explicitReplicas, scalingBlocked)
	if err != nil {
		return ctrl.Result{}, err
	}

	// Retire released requests after scale-down, keeping all removed names pending.
	removed := pipelineRequestsPendingDeletion(requests, desiredRequests)
	if err := r.deletePipelineRequests(ctx, slices.DeleteFunc(slices.Clone(removed), pipelineRequestCommitted)); err != nil {
		return ctrl.Result{}, err
	}

	if capacityChanged {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting to observe LPX capacity changes")
		return ctrl.Result{}, nil
	}

	// Failure blocks publication while each workload independently cleans up expired suffixes.
	if len(expiredRequests) > 0 {
		return r.reconcileSchedulingFailure(ctx, deployment, pcsgs, explicitReplicas, requests, desiredRequests, expiredRequests, scalingBlocked)
	}

	// Keep publication blocked after the failed requests have been removed.
	if isSchedulingFailedConditionCurrent(deployment) {
		setSchedulingFailedCondition(deployment, false)
		return ctrl.Result{}, nil
	}

	acknowledgeSchedulingRetry(deployment)

	// Scale-out proceeds after deleting old names, without waiting for Pods.
	if !scalingBlocked && len(removed) == 0 {
		changed, err := r.reconcileWorkloadCapacities(ctx, dgd, pcsgs, pclqs, workloads)
		if err != nil {
			return ctrl.Result{}, err
		}
		if changed {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting to observe LPX capacity changes")
			return ctrl.Result{}, nil
		}
	}

	// Explicit capacity must converge before publishing new requests at that capacity.
	if scalingDeferred {
		if meta.IsStatusConditionTrue(deployment.Status.Conditions, v1alpha1.LPXReadyCondition) {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Replica changes are deferred until the Grove coherent update completes")
		}
		return ctrl.Result{}, nil
	}

	if len(missingRequests) > 0 {
		return ctrl.Result{}, r.reconcilePipelineRequests(ctx, deployment, pcs, pcsgs, pclqs, requests, missingRequests)
	}

	if len(removed) > 0 {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for removed LPX requests to finish deletion")
		return ctrl.Result{}, nil
	}

	if refreshAt, found := downloadRefreshAt(&deployment.Status); found &&
		meta.IsStatusConditionTrue(deployment.Status.Conditions, v1alpha1.LPXReadyCondition) {
		return ctrl.Result{RequeueAfter: max(modelDownloadRequeueAfter, time.Until(refreshAt))}, nil
	}
	return ctrl.Result{}, nil
}

// SyncObservedResource copies the spec and its own bookkeeping annotations.
// Record the inputs in that write, including when only the metadata changes.
func (r *graphReconciler) syncPodCliqueSet(
	ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, pcs, desired *grovev1alpha1.PodCliqueSet,
	builds, checkpoints, hybrid string,
) (bool, error) {
	revision := deployment.Spec.InputRevision
	changed := pcs != nil && (pcs.Annotations[inputRevisionAnnotation] != revision ||
		pcs.Annotations[buildsAnnotation] != builds || pcs.Annotations[checkpointsAnnotation] != checkpoints ||
		pcs.Annotations[hybridCheckpointsAnnotation] != hybrid)
	target := desired
	if changed {
		pcs = pcs.DeepCopy()
		target = pcs
	}
	metav1.SetMetaDataAnnotation(&target.ObjectMeta, inputRevisionAnnotation, revision)
	metav1.SetMetaDataAnnotation(&target.ObjectMeta, buildsAnnotation, builds)
	metav1.SetMetaDataAnnotation(&target.ObjectMeta, checkpointsAnnotation, checkpoints)
	metav1.SetMetaDataAnnotation(&target.ObjectMeta, hybridCheckpointsAnnotation, hybrid)

	modified, _, err := commoncontroller.SyncObservedResource(ctx, r, deployment, pcs, desired, commoncontroller.WithPreservedListOrder(true))
	if err == nil && !modified && changed {
		err = r.Update(ctx, pcs)
	}
	return modified, err
}

// pipelineRequestDeadlineSeconds selects each model's source component policy.
// The non-nil workload was resolved from the complete, non-nil DGD.
func pipelineRequestDeadlineSeconds(dgd *v1beta1.DynamoGraphDeployment, workload *lpx.Workload) map[string]*int64 {
	secondsByModel := make(map[string]*int64)
	for _, projection := range workload.ModelProjections() {
		if scheduling := dgd.GetComponentByName(projection.ComponentName()).LPX.Scheduling; scheduling != nil {
			secondsByModel[projection.Model()] = scheduling.AttemptDeadlineSeconds
		}
	}
	return secondsByModel
}

// resolveWorkloadCapacity derives request capacity without changing the observed resources.
// Scaling waits retain capacity ownership while request ordinals follow live replicas.
// The returned bool reports a requested group or Cyborg capacity change, independent of the gate.
// All pointer inputs are non-nil. A nil explicit count leaves capacity to Grove or an external scaler.
func resolveWorkloadCapacity(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	pcsg *grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	workload *lpx.Workload,
	scalingBlocked bool,
) (int32, *int32, bool, error) {
	replicas, explicit := pcsg.Spec.Replicas, component.Replicas
	if explicit != nil && !scalingBlocked {
		replicas = *explicit
	}
	required := explicit != nil && *explicit != pcsg.Spec.Replicas
	if workload.Pipeline() == lpx.PipelineHybrid {
		if role := component.ComponentRole(v1beta1.ComponentRoleLPXConductor); role.Replicas != nil {
			for index := range pcsg.Spec.Replicas {
				name := workload.ConductorCliqueName(index)
				// A fabric-pod placement owns the capacity of its PodClique.
				if clique := pclqs[name]; clique == nil || (!hasCyborgPlacement(clique) && clique.Spec.Replicas != *role.Replicas) {
					required = true
				}
			}
		}
	}

	// Live capacity from an external scaler or a scaling wait can exceed the supported range.
	if err := lpx.ValidateReplicas(replicas); err != nil {
		return 0, nil, false, err
	}
	return replicas, explicit, required, nil
}

// scaleDownWorkloadCapacity lowers explicit capacity only when replica writes are allowed.
// Groups are owned observations; nil replica counts retain external capacity ownership.
func (r *graphReconciler) scaleDownWorkloadCapacity(
	ctx context.Context,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	explicitReplicas map[string]*int32,
	scalingBlocked bool,
) (bool, error) {
	if scalingBlocked {
		return false, nil
	}
	var capacityChanged bool
	for groupName, pcsg := range pcsgs {
		if replicas := explicitReplicas[groupName]; replicas != nil {
			changed, err := scaleDownPodCliqueScalingGroup(ctx, r, pcsg, *replicas)
			if err != nil {
				return false, err
			}
			capacityChanged = capacityChanged || changed
		}
	}
	return capacityChanged, nil
}

// setScalingDeferredCondition records a capacity wait on the non-nil deployment.
// Unaffected deployments retain their existing condition layout.
func setScalingDeferredCondition(deployment *v1alpha1.LPXGraphDeployment, scalingDeferred bool) {
	scalingCondition := metav1.Condition{Type: "ScalingDeferred", Status: metav1.ConditionFalse, ObservedGeneration: deployment.Generation, Reason: "ScalingAllowed", Message: "No Grove replica changes are deferred"}
	if scalingDeferred {
		scalingCondition.Status = metav1.ConditionTrue
		scalingCondition.Reason = "GroveUpdatePending"
		scalingCondition.Message = "Replica changes are deferred until Grove observes the desired PodCliqueSet and any coherent update completes"
	}
	if scalingDeferred || meta.FindStatusCondition(deployment.Status.Conditions, "ScalingDeferred") != nil {
		meta.SetStatusCondition(&deployment.Status.Conditions, scalingCondition)
	}
}

// reconcileWorkloadCapacities applies capacity in workload order, stopping after a
// write so request publication uses a fresh observation. The caller establishes
// that the PCS configuration is synchronized and Grove allows replica changes.
func (r *graphReconciler) reconcileWorkloadCapacities(
	ctx context.Context,
	dgd *v1beta1.DynamoGraphDeployment,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	workloads []*lpx.Workload,
) (bool, error) {
	for _, workload := range workloads {
		changed, err := r.reconcileWorkloadCapacity(ctx, dgd.GetComponentByName(workload.ServingComponentName()), pcsgs[workload.ScalingGroup()], pclqs, workload)
		if changed || err != nil {
			return changed, err
		}
	}
	return false, nil
}

// reconcileWorkloadCapacity applies explicit capacity and validates external Cyborg counts.
// Component, pcsg and workload are non-nil. The caller establishes that scaling is allowed.
// Omitted replica counts are never written.
// The returned bool reports successful scale writes that require a fresh observation.
func (r *graphReconciler) reconcileWorkloadCapacity(
	ctx context.Context,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	pcsg *grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	workload *lpx.Workload,
) (bool, error) {
	if replicas := component.Replicas; replicas != nil {
		changed, err := scalePodCliqueScalingGroup(ctx, r, pcsg, *replicas)
		if changed || err != nil {
			return changed, err
		}
	}

	if workload.Pipeline() != lpx.PipelineHybrid {
		return false, nil
	}

	if replicas := component.ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas; replicas != nil {
		return scalePodCliques(ctx, r, pcsg, pclqs, workload.ConductorTemplate(), *replicas)
	}

	for index := range pcsg.Spec.Replicas {
		name := workload.ConductorCliqueName(index)
		pclq := pclqs[name]

		// A fabric-pod placement owns the capacity of its PodClique.
		if pclq == nil || hasCyborgPlacement(pclq) {
			continue
		}

		if err := workload.ValidateConductorReplicas(pclq.Spec.Replicas); err != nil {
			return false, err
		}
	}

	return false, nil
}

// reconcileRuntimeResources synchronizes additional resources for the LPX deployment.
func (r *graphReconciler) reconcileRuntimeResources(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, resources []client.Object) error {
	for _, resource := range resources {
		if _, _, err := commoncontroller.SyncResource(ctx, r, deployment, func(context.Context) (client.Object, bool, error) {
			return resource, false, nil
		}); err != nil {
			return err
		}
	}
	return nil
}

// reconcileReadiness combines scheduler receipts with Grove runtime readiness.
// All pointer inputs are non-nil and refer to the same observed workload.
func (r *graphReconciler) reconcileReadiness(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	pcs *grovev1alpha1.PodCliqueSet,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
) {
	members := lpx.ComponentGroups(dgd)
	groups, receipts := publishedPipelineRequests(deployment, pcs, pcsgs, requests)
	all := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
	readiness := dynamo.GroveReadiness{Ready: true}
	deployment.Status.Components = make(map[string]v1alpha1.LPXComponentStatus)

	for _, name := range slices.Sorted(maps.Keys(members)) {
		group := groups[name]
		observed := dynamo.EvaluateLPXGroveReadiness(ctx, dgd, name, members[name], pcs, pcsgs[group], pclqs)
		if observed.Ready {
			if reason := publishedCapacityMismatch(dgd, name, members[name], pcs, pcsgs[group], pclqs); reason != "" {
				observed.Ready, observed.Message = false, reason
			}
		}

		state := v1beta1.DGDStatePending
		if observed.Ready {
			state = v1beta1.DGDStateSuccessful
		}
		conditions := []metav1.Condition{readyCondition(deployment.Generation, state, observed.Message)}
		setPipelineRequestReadyCondition(&conditions, deployment.Generation, receipts[group])
		maps.Copy(all, receipts[group])
		for name, status := range observed.ComponentStatuses {
			deployment.Status.Components[name] = v1alpha1.LPXComponentStatus{ComponentReplicaStatus: status, Conditions: conditions}
		}

		if !observed.Ready && readiness.Ready {
			readiness = observed
		}
	}

	if !setPipelineRequestReadyCondition(&deployment.Status.Conditions, deployment.Generation, all) {
		return
	}
	if !readiness.Ready {
		setReadyCondition(deployment, v1beta1.DGDStatePending, readiness.Message)
		return
	}
	if len(requests) > len(all) {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for removed LPX requests to finish deletion")
		return
	}
	setReadyCondition(deployment, v1beta1.DGDStateSuccessful, readiness.Message)
}

// Grove checks the live counts, which may still differ from the LPX requirements.
// A ready group has all its cliques.
func publishedCapacityMismatch(
	dgd *v1beta1.DynamoGraphDeployment, name string, members []string, pcs *grovev1alpha1.PodCliqueSet,
	pcsg *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique,
) string {
	conductor := dgd.GetComponentByName(name).ComponentRole(v1beta1.ComponentRoleLPXConductor)
	if conductor == nil && len(members) == 1 {
		return ""
	}

	// A published Agent template represents one model, even at zero live scale.
	agents := make(map[string]int32)
	for _, template := range pcs.Spec.Template.Cliques {
		if !slices.Contains(pcsg.Spec.CliqueNames, template.Name) {
			continue
		}
		role := template.Annotations[lpxv1alpha1.PodRoleAnnotation]
		if role == lpxv1alpha1.PodRoleAgent {
			agents[template.Labels[consts.KubeLabelDynamoComponent]]++
		}
		if conductor == nil || role != lpxv1alpha1.PodRoleCyborgWorker {
			continue
		}

		// The template seeds external scaling with one complete group of compiled clients.
		width := template.Spec.Replicas
		for replica := range pcsg.Spec.Replicas {
			key := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replica)}, template.Name)
			clique := pclqs[key]
			if hasCyborgPlacement(clique) {
				continue
			}
			if want := conductor.Replicas; want != nil {
				if clique.Spec.Replicas != *want {
					return fmt.Sprintf("Cyborg PodClique %q has %d workers, expected %d", key, clique.Spec.Replicas, *want)
				}
			} else if width <= 0 || clique.Spec.Replicas%width != 0 {
				return fmt.Sprintf("Cyborg PodClique %q has %d workers, expected complete groups of %d", key, clique.Spec.Replicas, width)
			}
		}
	}

	for _, member := range members {
		if want := ptr.Deref(dgd.GetComponentByName(member).Replicas, 1); member != name && agents[member] != want {
			return fmt.Sprintf("Waiting for %d draft models for %q, observed %d", want, member, agents[member])
		}
	}
	return ""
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

// podCliqueSetLayoutMatches compares the variable immutable fields emitted by LPX.
func podCliqueSetLayoutMatches(observed, desired *grovev1alpha1.PodCliqueSet) bool {
	layout := func(pcs *grovev1alpha1.PodCliqueSet) grovev1alpha1.PodCliqueSetTemplateSpec {
		result := grovev1alpha1.PodCliqueSetTemplateSpec{TopologyConstraint: pcs.Spec.Template.TopologyConstraint}
		for _, clique := range pcs.Spec.Template.Cliques {
			result.Cliques = append(result.Cliques, &grovev1alpha1.PodCliqueTemplateSpec{
				Name: clique.Name, TopologyConstraint: clique.TopologyConstraint,
				Spec: grovev1alpha1.PodCliqueSpec{MinAvailable: clique.Spec.MinAvailable},
			})
		}
		for _, group := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
			// Grove defaults the rollout policy and rolls workload digests; neither changes the layout.
			group.RollingUpdate, group.Annotations = nil, nil
			result.PodCliqueScalingGroupConfigs = append(result.PodCliqueScalingGroupConfigs, group)
		}
		return result
	}
	return apiequality.Semantic.DeepEqual(layout(observed), layout(desired))
}
