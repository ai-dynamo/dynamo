// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"net/url"
	"slices"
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
	workloadAppliedCondition = "WorkloadApplied"
	capacityPendingMessage   = "Waiting to observe LPX capacity changes"
)

// graphReconciler reconciles LPXGraphDeployments using their owning DGD's configuration.
type graphReconciler struct {
	recorder              events.EventRecorder
	runtimeConfig         *commoncontroller.RuntimeConfig
	modelRegistry         lpx.ModelRegistry
	downloads             *downloadQueue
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
		r.downloads = newDownloadQueue(r.recorder)
		if err := mgr.Add(r.downloads); err != nil {
			return err
		}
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

// A pending download can acknowledge a generation before its workload is applied.
func workloadApplied(deployment *v1alpha1.LPXGraphDeployment) bool {
	applied := meta.FindStatusCondition(deployment.Status.Conditions, workloadAppliedCondition)
	if applied != nil {
		return applied.ObservedGeneration == deployment.Generation && applied.Status == metav1.ConditionTrue
	}
	// Adopt the last successful observation from an older operator.
	if deployment.Status.ObservedGeneration != deployment.Generation || !meta.IsStatusConditionTrue(deployment.Status.Conditions, v1alpha1.LPXReadyCondition) {
		return false
	}
	markWorkloadApplied(deployment)
	return true
}

func markWorkloadApplied(deployment *v1alpha1.LPXGraphDeployment) {
	meta.SetStatusCondition(&deployment.Status.Conditions, metav1.Condition{
		Type: workloadAppliedCondition, Status: metav1.ConditionTrue, ObservedGeneration: deployment.Generation,
		Reason: "PodCliqueSetSynced", Message: "Grove configuration matches the LPX input",
	})
}

func (r *graphReconciler) beginObservation(deployment *v1alpha1.LPXGraphDeployment) {
	// Retain replica facts but invalidate readiness until this invocation observes the component.
	for name, component := range deployment.Status.Components {
		component.Conditions = nil
		deployment.Status.Components[name] = component
	}

	markBuildCheckpointAdoption(r.config.Infrastructure.ModelExpressURL, deployment)
}

// Reconcile observes dependencies once, then persists the final child status.
// Workload observations use the cache; Grove validates writes against its installed API.
// Cached misses and write conflicts are retried.
// These observations are not an atomic snapshot; watches converge later edits.
func (r *graphReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	deployment := &v1alpha1.LPXGraphDeployment{}
	err := r.Get(ctx, req.NamespacedName, deployment)
	if client.IgnoreNotFound(err) != nil {
		return ctrl.Result{}, err
	}
	if err != nil || !deployment.DeletionTimestamp.IsZero() {
		if r.downloads != nil {
			r.downloads.releaseExcept(req.NamespacedName, nil)
		}
		return ctrl.Result{}, nil
	}

	return r.reconcileDeployment(ctx, deployment)
}

func (r *graphReconciler) reconcileDeployment(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment) (result ctrl.Result, err error) {
	// A step whose error must not stop the pass, and a final plan that the Cyborg
	// placement refuses.
	var stepErr, refused, retryErr error

	// Persist the combined outcome before converting errors into bounded retries.
	defer func(previous *v1alpha1.LPXGraphDeploymentStatus) {
		if stepErr != nil {
			err = errors.Join(err, stepErr)
			// A later workload wakeup must not postpone failed release cleanup or placement.
			if result.RequeueAfter > 0 {
				result.RequeueAfter = min(result.RequeueAfter, pipelineRequestDeadlineRetryInterval)
			}
		}

		if err == nil {
			deployment.Status.ObservedGeneration = deployment.Generation
		}
		if failure := errors.Join(refused, err); failure != nil {
			setReadyCondition(deployment, v1beta1.DGDStateFailed, failure.Error())
		}
		if retryErr != nil {
			err = errors.Join(err, retryErr)
		}
		if statusErr := r.updateStatus(ctx, deployment, previous); statusErr != nil {
			err = errors.Join(err, statusErr)
			result = ctrl.Result{}
			return
		}

		// Preserve bounded wakeups after reporting the failure; otherwise use error backoff.
		if err != nil && result.RequeueAfter > 0 {
			log.FromContext(ctx).Error(err, "retrying reconciliation after a bounded delay")
			err = nil
		}
	}(deployment.Status.DeepCopy())

	r.beginObservation(deployment)
	if !r.runtimeConfig.Gate.Enabled(features.Grove) {
		setReadyCondition(deployment, v1beta1.DGDStateFailed, "Grove is disabled")
		return ctrl.Result{}, nil
	}

	dgd, err := r.matchingDGD(ctx, deployment)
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

	var capacityErr error
	var pendingPlacement map[string]bool
	var applied bool
	if pcs != nil {
		adoptCompletedRestart(deployment, dgd, pcs)
		if !pcs.DeletionTimestamp.IsZero() {
			r.waitForGrove(deployment, dgd, pcs)
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for PodCliqueSet garbage collection")
			return ctrl.Result{}, nil
		}

		// Wait for every configured group before reconciling an existing PCS.
		pcsgs, err = getPodCliqueScalingGroups(ctx, r.Client, pcs)
		if err != nil {
			return ctrl.Result{}, err
		}

		if len(pcsgs) != len(pcs.Spec.Template.PodCliqueScalingGroupConfigs) {
			r.waitForGrove(deployment, dgd, pcs)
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

		applied = workloadApplied(deployment)
		capacityErr = validateGroupReplicas(pcsgs)
		// A replacement Cyborg Pod of a serving replica must not wait behind its placement
		// gate for a download. A placement error must not stop the PodCliqueSet write that
		// corrects it.
		if capacityErr == nil {
			pendingPlacement, refused, stepErr = r.reconcileCyborgPlacement(ctx, pcs, pcsgs, pclqs, requests)
		}
	}

	// Cleanup follows DGD handoff and owned Grove observations, but precedes downloads
	// and desired workload resolution. Before PCS synchronization, Grove may recreate
	// Agents from the old template, requiring another release cycle.
	stepErr = errors.Join(stepErr, r.removeReleasedAgentPods(ctx, pcsgs, requests))

	workloads, progress, err := r.prepareWorkloads(ctx, deployment, dgd, pcs != nil)
	var external map[string]bool
	var byComponent map[string]*grovev1alpha1.PodCliqueScalingGroup
	intent := requestsByGroup(deployment, dgd, pcsgs, requests, workloads)
	if pcs == nil {
		if clearUpdatedReplicas(deployment) {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for PodCliqueSet recreation")
			return progress.nextCheck(ctrl.Result{}), err
		}
	} else {
		appliedRequests := appliedPipelineRequests(pcs, pcsgs, requests)
		byComponent, external = r.reconcileReadiness(ctx, deployment, dgd, pcs, pcsgs, pclqs, appliedRequests, intent, pendingPlacement, progress.invalidGroups, applied)
	}
	if capacityErr != nil {
		return ctrl.Result{}, errors.Join(capacityErr, err)
	}
	workerErr := validateWorkers(deployment, dgd, pcs, byComponent, pclqs, intent, applied, progress.incomplete)
	stepErr = errors.Join(stepErr, workerErr)
	if !progress.incomplete {
		result, err = r.reconcileWorkloads(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests, workloads, external, intent, progress.waiting, applied, workerErr != nil)
	} else if pcs != nil {
		if applied && errors.Is(err, lpx.ErrBuildSnapshotAcquisition) {
			// Retry an unavailable manifest without changing the observed workload status.
			retryErr, err = err, nil
		} else if !applied && err == nil {
			setWorkloadPending(deployment, modelDownloadPendingMessage)
		}
		stepErr = errors.Join(stepErr, r.retireExternalRequests(ctx, deployment, external, pcsgs, requests))
	}
	if isSchedulingFailedConditionCurrent(deployment) {
		setSchedulingFailedCondition(deployment, false)
	}
	return progress.nextCheck(result), err
}

func (progress downloadProgress) nextCheck(result ctrl.Result) ctrl.Result {
	if progress.retry && (result.RequeueAfter == 0 || result.RequeueAfter > modelDownloadRequeueAfter) {
		result.RequeueAfter = modelDownloadRequeueAfter
	}
	return result
}

func (r *graphReconciler) matchingDGD(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment) (*v1beta1.DynamoGraphDeployment, error) {
	// DGD identity and input revision are checked before any workload writes.
	// A cache miss or delayed handoff is not cleanup authority; owner GC handles deletion.
	dgd, err := getDynamoGraphDeployment(ctx, r.Client, deployment)
	if client.IgnoreNotFound(err) != nil {
		return nil, err
	}
	if err != nil || !dgd.DeletionTimestamp.IsZero() || !dgd.HasLPXComponent() {
		if r.downloads != nil {
			r.downloads.releaseExcept(client.ObjectKeyFromObject(deployment), nil)
		}
		return nil, nil
	}

	restartToken := dynamo.LPXRestartToken(dgd, deployment.Annotations[dynamo.LPXRestartAnnotation])
	if revision, err := dynamo.LPXInputRevision(dgd, restartToken); err != nil {
		return nil, fmt.Errorf("compute DynamoGraphDeployment input revision: %w", err)
	} else if deployment.Spec.InputRevision != revision || dynamo.LPXRestartPending(dgd, deployment) != 0 {
		if deployment.Status.ObservedGeneration != deployment.Generation {
			clearUpdatedReplicas(deployment)
		}
		log.FromContext(ctx).V(4).Info("LPXDynamoGraphDeployment is outdated", "expectedRevision", revision, "inputRevision", deployment.Spec.InputRevision)
		return nil, nil
	}

	return dgd, nil
}

func (r *graphReconciler) prepareWorkloads(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, existing bool) ([]*lpx.Workload, downloadProgress, error) {
	progress := downloadProgress{selected: make(map[string]bool), incomplete: true}
	builds, byComponent, err := collectBuilds(dgd, r.modelRegistry)
	confirmed, pendingBuilds, oldest := checkDownloads(r.downloads, dgd, &progress, builds, func(build url.URL) string { return build.String() }, r.modelRegistry.EnsureDownloaded)

	owner := client.ObjectKeyFromObject(dgd)
	// A manifest read can block. Stop obsolete builds now, but keep pins until discovery ends.
	oldPins := r.downloads.retainCheckpointSources(dgd, byComponent, &progress)
	defer func() {
		if progress.incomplete && deployment.Status.CheckpointDownload != nil {
			deployment.Status.CheckpointDownload = r.downloads.checkpointStatus(progress.checkpointSources)
		}
		r.downloads.releaseExcept(owner, func(key string, _ downloadOwner) bool {
			_, selected := progress.selected[key]
			return selected || len(progress.checkpointSources[key]) > 0
		})
	}()
	deployment.Status.ModelDownload = nil
	if len(builds) > 0 {
		deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: confirmed, LastCheckedAt: oldest}
	}
	source := dgd
	initialWait := !existing && (progress.waiting || err != nil)
	if initialWait {
		if err == nil {
			setReadyCondition(deployment, v1beta1.DGDStatePending, modelDownloadPendingMessage)
		}
		if len(oldPins) == 0 {
			return nil, progress, err
		}
		// A ready successor can share an old checkpoint while another build is cold.
		dgd = availableCheckpointSources(dgd, byComponent, pendingBuilds)
	}
	workloads, evidence, failures := lpx.ResolveWorkloadGroups(ctx, r.Client, dgd, dynamo.PCSNameForLPX(deployment), r.workloadRegistry(deployment))
	progress.invalidGroups = evidence.InvalidGroups
	if initialWait {
		maps.DeleteFunc(evidence.Checkpoints, func(_ string, pin *lpx.Checkpoint) bool { return !oldPins[pin.Key()] })
	}
	progress.incomplete = initialWait || err != nil || len(failures) > 0
	if !progress.incomplete {
		clear(progress.checkpointSources)
	}
	checkpoints := workloadCheckpoints(byComponent, evidence.Checkpoints, progress.checkpointSources)
	confirmed, pending, oldest := checkDownloads(r.downloads, source, &progress, checkpoints, (*lpx.Checkpoint).Key, r.modelRegistry.EnsureCheckpointDownloaded)
	if initialWait {
		return nil, progress, err
	}
	if progress.incomplete {
		var unavailable error
		invalid := err
		for _, failure := range failures {
			if snapshot, ok := errors.AsType[*lpx.BuildSnapshotError](failure); !ok {
				invalid = errors.Join(invalid, failure)
			} else if !progress.selected[byComponent[snapshot.Component]] {
				unavailable = errors.Join(unavailable, failure)
			}
		}
		if invalid != nil {
			return workloads, progress, invalid
		}
		return workloads, progress, unavailable
	}
	if len(checkpoints) > 0 || deployment.Status.CheckpointDownload != nil {
		deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: confirmed, LastCheckedAt: oldest}
	}
	progress.checkExpiry()
	if progress.waiting && !existing {
		progress.incomplete = true
		setReadyCondition(deployment, v1beta1.DGDStatePending, cmp.Or(checkpointMessage(pending), modelDownloadPendingMessage))
		return nil, progress, nil
	}
	return workloads, progress, nil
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
	workloads []*lpx.Workload,
	external map[string]bool,
	intent map[string]workloadRequests,
	waiting, applied, invalidWorkers bool,
) (result ctrl.Result, err error) {
	// Share the rendered identities with capacity management and request publication.
	desiredPCS, resources, err := r.renderDesiredPodCliqueSet(ctx, deployment, dgd, workloads, pcs, !waiting)
	if err != nil {
		return ctrl.Result{}, errors.Join(err, r.retireExternalRequests(ctx, deployment, external, pcsgs, requests))
	}

	layoutMatches := pcs == nil || desiredPCS != nil && podCliqueSetLayoutMatches(pcs, desiredPCS)
	if !layoutMatches && !waiting {
		setWorkloadPending(deployment, "Waiting for the previous PodCliqueSet and its requests to be deleted")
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
	if pcs != nil && layoutMatches {
		for _, workload := range workloads {
			pcsg := pcsgs[workload.ScalingGroup()]
			component := dgd.GetComponentByName(workload.ServingComponentName())
			explicit := component.Replicas
			replicas := ptr.Deref(explicit, pcsg.Spec.Replicas)
			explicitReplicas[pcsg.Name] = explicit
			scalingRequired = scalingRequired || replicas != pcsg.Spec.Replicas || workerScalingRequired(component, pcsg, pclqs, workload)

			selected := intent[pcsg.Name]
			maps.Copy(desiredRequests, selected.retained)
			for _, request := range selected.missing {
				desiredRequests[request.Name] = request
			}
			missingRequests = append(missingRequests, selected.missing...)
			secondsByModel := pipelineRequestDeadlineSeconds(dgd, workload)
			expired, next := pipelineRequestDeadlines(selected.retained, secondsByModel, deadlineAt)
			if !scalingRequired && explicit != nil && len(expired) > 0 {
				remaining, _ := expiredPipelineRequestSuffix(slices.Collect(maps.Values(selected.retained)), expired, pcsg.Spec.Replicas, pcsg.Spec.MinAvailable)
				scalingRequired = remaining < pcsg.Spec.Replicas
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

	needsUpdate := !layoutMatches
	if pcs != nil && layoutMatches && (waiting || len(missingRequests) > 0) {
		change, err := commoncontroller.GetSpecChangeResult(pcs, desiredPCS, commoncontroller.WithPreservedListOrder(true))
		if err != nil {
			return ctrl.Result{}, err
		}
		needsUpdate = change.SpecNeedsUpdate
	}
	if waiting && needsUpdate {
		if !applied {
			setWorkloadPending(deployment, modelDownloadPendingMessage)
		}
		return ctrl.Result{}, r.retireExternalRequests(ctx, deployment, external, pcsgs, requests)
	}
	if !waiting {
		if pcs == nil {
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the PodCliqueSet cache observation")
		}
		if needsUpdate && len(missingRequests) > 0 {
			if err := r.validatePipelineRequests(ctx, pcs, missingRequests); err != nil {
				return ctrl.Result{}, err
			}
		}
		// Synchronize configuration before any scale-up, scale-down, or request retirement.
		if err := r.reconcileRuntimeResources(ctx, deployment, resources); err != nil {
			return ctrl.Result{}, err
		}

		modified, _, err := commoncontroller.SyncObservedResource(ctx, r, deployment, pcs, desiredPCS, commoncontroller.WithPreservedListOrder(true))
		if err != nil {
			if apierrors.IsAlreadyExists(err) || apierrors.IsConflict(err) {
				setWorkloadPending(deployment, "Waiting for the PodCliqueSet cache observation")
				return ctrl.Result{}, nil
			}

			return ctrl.Result{}, err
		}

		// The PCS watch must expose a write before requests use its new configuration.
		if modified {
			setScalingDeferredCondition(deployment, scalingRequired && dynamo.GroveCoherentUpdateSelected(desiredPCS))
			setWorkloadPending(deployment, "Waiting for the PodCliqueSet cache observation")
			return ctrl.Result{}, nil
		}
	}
	markWorkloadApplied(deployment)
	// Scale owned groups only when the rollout permits replica writes.
	capacityChanged, failedScales, scaleErr := r.scaleDownWorkloadCapacity(ctx, pcsgs, explicitReplicas, scalingBlocked)
	// Retire released requests after scale-down, keeping all removed names pending.
	if isSchedulingFailedConditionCurrent(deployment) || len(expiredRequests) > 0 && schedulingFailureCoversPipelineRequests(deployment, expiredRequests) {
		retireReplacedRequests(pcsgs, requests, desiredRequests, missingRequests, expiredRequests)
	}
	removed := pipelineRequestsPendingDeletion(requests, desiredRequests)
	// Grove can still need a departing ordinal even though its deadline no longer applies.
	released := slices.DeleteFunc(slices.Clone(removed), func(request *lpxv1alpha1.LPUPipelineRequest) bool {
		ref := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		return pipelineRequestCommitted(request) || ref != nil && (scalingBlocked || failedScales[ref.Name]) && explicitReplicas[ref.Name] != nil && ref.ReplicaIndex < int64(pcsgs[ref.Name].Spec.Replicas)
	})
	releaseErr := r.deletePipelineRequests(ctx, released)
	if scaleErr != nil {
		if len(expiredRequests) > 0 {
			result, err = r.reconcileSchedulingFailure(ctx, deployment, pcsgs, explicitReplicas, intent, requests, expiredRequests, scalingBlocked)
		}
		return result, errors.Join(scaleErr, releaseErr, err)
	}
	if releaseErr != nil && (capacityChanged || len(expiredRequests) == 0) {
		return ctrl.Result{}, releaseErr
	}

	if capacityChanged {
		setWorkloadPending(deployment, capacityPendingMessage)
		return ctrl.Result{}, nil
	}

	// Failure blocks publication while each workload independently cleans up expired suffixes.
	if len(expiredRequests) > 0 {
		result, err = r.reconcileSchedulingFailure(ctx, deployment, pcsgs, explicitReplicas, intent, requests, expiredRequests, scalingBlocked)
		return result, errors.Join(releaseErr, err)
	}

	if invalidWorkers {
		return ctrl.Result{}, nil
	}

	// Keep publication blocked after the failed requests have been removed.
	if isSchedulingFailedConditionCurrent(deployment) {
		return ctrl.Result{}, nil
	}

	if !waiting && !scalingDeferred && (scalingRequired || len(missingRequests) > 0) {
		// A deadline failure can reach the API before its cache event.
		latest := &v1alpha1.LPXGraphDeployment{}
		if err := r.apiReader.Get(ctx, client.ObjectKeyFromObject(deployment), latest); err != nil {
			return ctrl.Result{}, err
		}
		if latest.UID != deployment.UID || latest.Generation != deployment.Generation || !latest.DeletionTimestamp.IsZero() || isSchedulingFailedConditionCurrent(latest) {
			return ctrl.Result{}, nil
		}
	}
	if len(removed) == 0 && !slices.ContainsFunc(missingRequests, func(request *lpxv1alpha1.LPUPipelineRequest) bool { return requests[request.Name] != nil }) {
		acknowledgeSchedulingRetry(deployment, requests)
	}
	if len(removed) > 0 {
		markRetiringRequests(deployment)
	} else if !scalingBlocked {
		changed, err := r.reconcileWorkloadCapacities(ctx, dgd, pcsgs, pclqs, workloads, waiting)
		if err != nil {
			return ctrl.Result{}, err
		}
		if changed {
			setWorkloadPending(deployment, capacityPendingMessage)
			return ctrl.Result{}, nil
		}
	}

	if len(missingRequests) == 0 || scalingDeferred {
		return ctrl.Result{}, nil
	}
	if waiting {
		setWorkloadPending(deployment, "Waiting for download confirmation before publishing LPUPipelineRequests")
		return ctrl.Result{}, nil
	}
	return ctrl.Result{}, r.reconcilePipelineRequests(ctx, deployment, pcs, pcsgs, pclqs, requests, missingRequests)
}

// A concurrent capacity or publication wait must not hide a scheduler rejection.
func setWorkloadPending(deployment *v1alpha1.LPXGraphDeployment, message string) {
	if ready := meta.FindStatusCondition(deployment.Status.Conditions, v1alpha1.LPXReadyCondition); ready != nil && ready.ObservedGeneration == deployment.Generation && ready.Reason == v1alpha1.LPXReadyReasonFailed {
		return
	}
	setReadyCondition(deployment, v1beta1.DGDStatePending, message)
}

func markRetiringRequests(deployment *v1alpha1.LPXGraphDeployment) {
	if meta.IsStatusConditionTrue(deployment.Status.Conditions, v1alpha1.LPXReadyCondition) {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for removed LPX requests to finish deletion")
	}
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

func validateGroupReplicas(groups map[string]*grovev1alpha1.PodCliqueScalingGroup) error {
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		if err := lpx.ValidateReplicas(groups[name].Spec.Replicas); err != nil {
			return err
		}
	}
	return nil
}

func validateWorkers(deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet, byComponent map[string]*grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique, intent map[string]workloadRequests, applied, incomplete bool) error {
	var failures error
	for _, name := range slices.Sorted(maps.Keys(byComponent)) {
		component := dgd.GetComponentByName(name)
		role := component.ComponentRole(v1beta1.ComponentRoleLPXConductor)
		if role == nil {
			continue
		}
		group := byComponent[name]
		workload := intent[group.Name].workload
		if workload != nil && (workload.ServingComponentName() != name || workload.Pipeline() != lpx.PipelineHybrid) {
			continue
		}
		var err error
		if role.Replicas != nil {
			if workload != nil {
				err = workload.ValidateConductorReplicas(*role.Replicas)
			}
		} else {
			live := group.Spec.Replicas
			for index := range min(live, ptr.Deref(component.Replicas, live)) {
				if workload != nil {
					clique := pclqs[workload.ConductorCliqueName(index)]
					if matchesConductor(clique, workload.Digest().String()) {
						err = workload.ValidateConductorReplicas(clique.Spec.Replicas)
					}
				} else if applied {
					err = validateAppliedWorkers(pcs, group, pclqs, index)
				}
				if err != nil {
					break
				}
			}
		}
		if err != nil {
			status := deployment.Status.Components[name]
			set := meta.FindStatusCondition(status.Conditions, v1alpha1.LPXReadyCondition)
			if set == nil || set.Reason != v1alpha1.LPXReadyReasonFailed {
				meta.SetStatusCondition(&status.Conditions, readyCondition(deployment.Generation, v1beta1.DGDStateFailed, err.Error()))
				deployment.Status.Components[name] = status
			}
			// A full render returns the explicit count error itself.
			if role.Replicas == nil || incomplete {
				failures = errors.Join(failures, err)
			}
		}
	}
	return failures
}

// With omitted worker capacity the applied conductor template starts at one
// complete compiler group. Its width remains available during manifest outages.
func validateAppliedWorkers(pcs *grovev1alpha1.PodCliqueSet, group *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique, index int32) error {
	hash := pcs.Status.CurrentGenerationHash
	if hash == nil || ptr.Deref(pcs.Status.ObservedGeneration, -1) != pcs.Generation || ptr.Deref(group.Status.CurrentPodCliqueSetGenerationHash, "") != *hash {
		return nil
	}
	for _, template := range pcs.Spec.Template.Cliques {
		if !slices.Contains(group.Spec.CliqueNames, template.Name) || template.Annotations[lpxv1alpha1.PodRoleAnnotation] != lpxv1alpha1.PodRoleCyborgWorker {
			continue
		}
		name := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: group.Name, Replica: int(index)}, template.Name)
		clique := pclqs[name]
		digest := template.Annotations[lpx.WorkloadDigestAnnotation]
		if digest == "" || digest != group.Annotations[lpx.WorkloadDigestAnnotation] || !matchesConductor(clique, digest) || ptr.Deref(clique.Status.CurrentPodCliqueSetGenerationHash, "") != *hash {
			continue
		}
		if width := template.Spec.Replicas; width > 0 && clique.Spec.Replicas%width != 0 {
			return fmt.Errorf("Cyborg replicas %d for %s must be a multiple of %d", clique.Spec.Replicas, name, width)
		}
	}
	return nil
}

func workerScalingRequired(component *v1beta1.DynamoComponentDeploymentSharedSpec, pcsg *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique, workload *lpx.Workload) bool {
	if workload.Pipeline() != lpx.PipelineHybrid {
		return false
	}
	workers := component.ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas
	if workers == nil {
		return false
	}
	for index := range pcsg.Spec.Replicas {
		clique := pclqs[workload.ConductorCliqueName(index)]
		if clique == nil || !hasCyborgPlacement(clique) && clique.Spec.Replicas != *workers {
			return true
		}
	}
	return false
}

// scaleDownWorkloadCapacity lowers explicit capacity only when replica writes are allowed.
// Groups are owned observations; nil replica counts retain external capacity ownership.
func (r *graphReconciler) scaleDownWorkloadCapacity(
	ctx context.Context,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	explicitReplicas map[string]*int32,
	scalingBlocked bool,
) (bool, map[string]bool, error) {
	if scalingBlocked {
		return false, nil, nil
	}
	var capacityChanged bool
	failed := map[string]bool{}
	var failures error
	for _, groupName := range slices.Sorted(maps.Keys(pcsgs)) {
		pcsg := pcsgs[groupName]
		if replicas := explicitReplicas[groupName]; replicas != nil {
			changed, err := scaleDownPodCliqueScalingGroup(ctx, r, pcsg, *replicas)
			if err != nil {
				failed[groupName] = true
				failures = errors.Join(failures, err)
			}
			capacityChanged = capacityChanged || changed
		}
	}
	return capacityChanged, failed, failures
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
	waiting bool,
) (bool, error) {
	for _, workload := range workloads {
		component := dgd.GetComponentByName(workload.ServingComponentName())
		pcsg := pcsgs[workload.ScalingGroup()]
		if replicas := component.Replicas; replicas != nil && !waiting {
			changed, err := scalePodCliqueScalingGroup(ctx, r, pcsg, *replicas)
			if changed || err != nil {
				return changed, err
			}
		}
		if workload.Pipeline() != lpx.PipelineHybrid {
			continue
		}
		if placed, _ := cyborgPlacementApplies(component, workload); placed {
			continue
		}
		if replicas := component.ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas; replicas != nil {
			changed, err := scalePodCliques(ctx, r, pcsg, pclqs, workload.ConductorTemplate(), workload.Digest().String(), *replicas, waiting)
			if changed || err != nil {
				return changed, err
			}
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

func templateCurrent(template *grovev1alpha1.PodCliqueTemplateSpec, hash string, annotations map[string]string) bool {
	token := annotations[dynamo.LPXRestartAnnotation]
	revision := dynamo.LPXRestartRevision(annotations)
	return template.Labels[consts.KubeLabelDynamoWorkerHash] == hash &&
		(token == "" || template.Annotations[consts.RestartAnnotation] == token) &&
		(revision == "" || template.Annotations[dynamo.LPXRestartRevisionAnnotation] == revision)
}

func observedMembers(dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet, group *grovev1alpha1.PodCliqueScalingGroup, hash string, annotations map[string]string) (string, []string, bool) {
	var owner string
	var members []string
	current := pcs.Spec.Template.PriorityClassName == dgd.Spec.PriorityClassName
	for _, template := range pcs.Spec.Template.Cliques {
		if !slices.Contains(group.Spec.CliqueNames, template.Name) {
			continue
		}
		name := template.Labels[consts.KubeLabelDynamoComponent]
		if dgd.GetComponentByName(name) == nil {
			return "", nil, false
		}
		if !slices.Contains(members, name) {
			members = append(members, name)
		}
		if template.Labels[dynamo.LPXServingLabel] == consts.KubeLabelValueTrue {
			owner = name
		}
		if !templateCurrent(template, hash, annotations) {
			current = false
		}
	}
	if len(members) == 1 {
		owner = members[0]
	}
	slices.Sort(members)
	return owner, members, current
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
	appliedRequests map[string]*lpxv1alpha1.LPUPipelineRequest,
	intent map[string]workloadRequests,
	pendingPlacement, invalidGroups map[string]bool,
	applied bool,
) (map[string]*grovev1alpha1.PodCliqueScalingGroup, map[string]bool) {
	external := make(map[string]bool)
	if !dynamo.GroveScalingBlocked(pcs) {
		setScalingDeferredCondition(deployment, false)
	}
	byComponent := make(map[string]*grovev1alpha1.PodCliqueScalingGroup)
	// The input handoff already verified that the serving hash can be computed.
	hash, _ := dynamo.ComputeDGDWorkersSpecHash(dgd)

	readiness := dynamo.GroveReadiness{Ready: true}
	previous := deployment.Status.Components
	deployment.Status.Components = make(map[string]v1alpha1.LPXComponentStatus)

	applicable := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
	for _, selected := range intent {
		maps.Copy(applicable, selected.retained)
	}
	groups := lpx.ComponentGroups(dgd)
	for _, key := range slices.Sorted(maps.Keys(pcsgs)) {
		pcsg := pcsgs[key]
		name, members, current := observedMembers(dgd, pcs, pcsg, hash, deployment.Annotations)
		if name == "" {
			continue
		}
		external[pcsg.Name] = externallyScaled(dgd, groups, name, members, len(pcsgs))
		observed := dynamo.EvaluateLPXGroveReadiness(ctx, dgd, name, members, pcs, pcsg, pclqs, appliedRequests)
		for _, member := range members {
			if slices.Contains(groups[name], member) {
				byComponent[member] = pcsg
			}
		}
		selected := intent[pcsg.Name]
		if selected.workload != nil && selected.workload.ServingComponentName() != name {
			selected = workloadRequests{}
		}
		groupRequests, matching, verified := selected.forStatus(appliedRequests, pcsg, pcs, dgd, name, len(groups[name]), applied && !invalidGroups[name])
		maps.Copy(applicable, groupRequests)
		current = current && matching && slices.Equal(members, groups[name])
		if invalidGroups[name] {
			current = current && verified
		}
		checkConvergence(&observed, name, pendingPlacement[pcsg.Name] || placementWidthPending(pcs, selected.workload), current && verified && len(selected.missing) == 0)
		conditions := []metav1.Condition{readyCondition(deployment.Generation, readinessState(observed), observed.Message)}
		setPipelineRequestReadyCondition(&conditions, deployment.Generation, groupRequests)
		for name, status := range observed.ComponentStatuses {
			status.RuntimeNamespace = cmp.Or(status.RuntimeNamespace, previous[name].RuntimeNamespace, dgd.Status.Components[name].RuntimeNamespace)
			if !current {
				status.UpdatedReplicas = 0
			}
			component := v1alpha1.LPXComponentStatus{ComponentReplicaStatus: status}
			if byComponent[name] == pcsg {
				component.Conditions = conditions
			}
			deployment.Status.Components[name] = component
		}

		if !observed.Ready && readiness.Ready {
			readiness = observed
		}
	}

	for _, name := range slices.Sorted(maps.Keys(groups)) {
		for _, member := range groups[name] {
			if byComponent[member] != nil {
				continue
			}
			readiness = dynamo.GroveReadiness{Message: "Waiting for the LPX scaling group for " + name}
			if _, observed := deployment.Status.Components[member]; observed {
				continue
			}
			prior, ok := previous[member]
			if !ok {
				prior.ComponentReplicaStatus = dgd.Status.Components[member]
			}
			if prior.ComponentKind == "" {
				prior.ComponentKind = v1beta1.ComponentKindPodClique
				if member == name {
					prior.ComponentKind = v1beta1.ComponentKindPodCliqueScalingGroup
				}
			}
			prior.UpdatedReplicas = 0
			prior.Conditions = nil
			deployment.Status.Components[member] = prior
		}
	}
	if !setPipelineRequestReadyCondition(&deployment.Status.Conditions, deployment.Generation, applicable) {
		return byComponent, external
	}

	setReadyCondition(deployment, readinessState(readiness), readiness.Message)
	return byComponent, external
}

func readinessState(observed dynamo.GroveReadiness) v1beta1.DGDState {
	if observed.Ready {
		return v1beta1.DGDStateSuccessful
	}
	return v1beta1.DGDStatePending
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

func checkConvergence(observed *dynamo.GroveReadiness, name string, placing, matched bool) {
	if observed.Ready && placing {
		observed.Ready = false
		observed.Message = "Waiting for per-fabric Cyborg capacity for " + name
	}
	if observed.Ready && !matched {
		observed.Ready = false
		observed.Message = "Waiting for the requested LPX workload for " + name
	}
}

func externallyScaled(dgd *v1beta1.DynamoGraphDeployment, groups map[string][]string, owner string, members []string, observed int) bool {
	if _, ok := groups[owner]; ok {
		return dgd.GetComponentByName(owner).Replicas == nil
	}
	// A target swap can preserve the same external group without transferring readiness.
	if observed == 1 && len(groups) == 1 {
		for name, desired := range groups {
			return slices.Equal(members, desired) && dgd.GetComponentByName(name).Replicas == nil
		}
	}
	return false
}

func placementWidthPending(pcs *grovev1alpha1.PodCliqueSet, w *lpx.Workload) bool {
	if w == nil || w.Pipeline() != lpx.PipelineHybrid {
		return false
	}
	for _, template := range pcs.Spec.Template.Cliques {
		if template.Name == w.ConductorTemplate() && template.Labels[cyborgPlacementLabel] == cyborgPlacementPerFabricPod {
			return template.Spec.Replicas != w.ConductorReplicas()
		}
	}
	return false
}

// A legacy operator can complete a restart with the bare token while leaving
// the newer child annotation intact. Use that template for this observation.
func adoptCompletedRestart(child *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) {
	restart := dgd.Status.Restart
	if restart == nil || restart.Phase != v1beta1.RestartPhaseCompleted && (child.Status.ObservedGeneration != child.Generation || !meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition)) || restart.ObservedID != child.Annotations[dynamo.LPXRestartAnnotation] || dynamo.LPXRestartRevision(child.Annotations) == "" {
		return
	}
	for _, template := range pcs.Spec.Template.Cliques {
		if template.Annotations[consts.RestartAnnotation] != restart.ObservedID || template.Annotations[dynamo.LPXRestartRevisionAnnotation] == child.Annotations[dynamo.LPXRestartRevisionAnnotation] {
			return
		}
	}
	child.Annotations = maps.Clone(child.Annotations)
	delete(child.Annotations, dynamo.LPXRestartRevisionAnnotation)
}

func clearUpdatedReplicas(deployment *v1alpha1.LPXGraphDeployment) bool {
	changed := false
	for name, status := range deployment.Status.Components {
		if status.UpdatedReplicas != 0 {
			status.UpdatedReplicas = 0
			deployment.Status.Components[name] = status
			changed = true
		}
	}
	return changed
}

func (r *graphReconciler) waitForGrove(deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) {
	builds, _, _ := collectBuilds(dgd, r.modelRegistry)
	r.downloads.releaseExcept(client.ObjectKeyFromObject(dgd), func(key string, ref downloadOwner) bool {
		return ref.dgd.UID == dgd.UID && (len(ref.checkpointSources) > 0 || slices.ContainsFunc(builds, func(u url.URL) bool { return u.String() == key }))
	})
	if len(deployment.Status.Components) == 0 {
		return
	}
	counts := map[string]int32{}
	if pcs.Spec.Template.PriorityClassName == dgd.Spec.PriorityClassName {
		hash, _ := dynamo.ComputeDGDWorkersSpecHash(dgd)
		for _, template := range pcs.Spec.Template.Cliques {
			if templateCurrent(template, hash, deployment.Annotations) {
				counts[template.Labels[consts.KubeLabelDynamoComponent]]++
			}
		}
	}
	for name, members := range lpx.ComponentGroups(dgd) {
		for _, member := range members {
			status, ok := deployment.Status.Components[member]
			if !ok {
				continue
			}
			if counts[member] == 0 || member != name && counts[member] != ptr.Deref(dgd.GetComponentByName(member).Replicas, 1) {
				status.UpdatedReplicas = 0
				deployment.Status.Components[member] = status
			}
		}
	}
}

func availableCheckpointSources(dgd *v1beta1.DynamoGraphDeployment, byComponent map[string]string, pendingBuilds []string) *v1beta1.DynamoGraphDeployment {
	groups := lpx.ComponentGroups(dgd)
	dgd = dgd.DeepCopy()
	dgd.Spec.Components = slices.DeleteFunc(dgd.Spec.Components, func(c v1beta1.DynamoComponentDeploymentSharedSpec) bool {
		key := byComponent[c.ComponentName]
		return len(groups[c.ComponentName]) != 1 || !lpx.CanUseCheckpoint(&c) || key == "" || slices.Contains(pendingBuilds, key)
	})
	return dgd
}

func (q *downloadQueue) retainCheckpointSources(dgd *v1beta1.DynamoGraphDeployment, byComponent map[string]string, progress *downloadProgress) map[string]bool {
	groups := lpx.ComponentGroups(dgd)
	consumers := map[string]bool{}
	for name, key := range byComponent {
		if (len(groups[name]) == 1 || len(groups) > 1) && lpx.CanUseCheckpoint(dgd.GetComponentByName(name)) {
			consumers[key] = true
		}
	}
	oldPins := make(map[string]bool)
	progress.checkpointSources = make(map[string][]string)
	q.releaseExcept(client.ObjectKeyFromObject(dgd), func(key string, ref downloadOwner) bool {
		if ref.dgd.UID != dgd.UID {
			return false
		}
		if len(ref.checkpointSources) > 0 {
			if len(consumers) == 0 {
				return false
			}
			oldPins[key] = true
			for _, source := range ref.checkpointSources {
				if consumers[source] {
					progress.checkpointSources[key] = append(progress.checkpointSources[key], source)
				}
			}
			return true
		}
		_, selected := progress.selected[key]
		return selected
	})
	return oldPins
}
