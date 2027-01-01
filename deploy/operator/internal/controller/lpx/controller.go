// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/url"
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
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const workloadAppliedCondition = "WorkloadApplied"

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
	if err := r.Get(ctx, req.NamespacedName, deployment); err != nil {
		if apierrors.IsNotFound(err) && r.downloads != nil {
			r.downloads.releaseExcept(req.NamespacedName, nil)
		}
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if !deployment.DeletionTimestamp.IsZero() {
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
	var stepErr, refused error
	var snapshotUnavailable bool

	// Persist the combined outcome before converting errors into bounded retries.
	defer func(previous *v1alpha1.LPXGraphDeploymentStatus) {
		if stepErr != nil {
			err = errors.Join(err, stepErr)
			// A later workload wakeup must not postpone failed release cleanup or placement.
			if result.RequeueAfter > 0 {
				result.RequeueAfter = min(result.RequeueAfter, pipelineRequestDeadlineRetryInterval)
			}
		}

		switch {
		case snapshotUnavailable && stepErr == nil && refused == nil:
			deployment.Status.ObservedGeneration = deployment.Generation
		// An error does not hide a refused plan of the same pass. The refusal is
		// first: the condition message has a size limit, and a long error must not
		// cut the refusal.
		case err != nil:
			setReadyCondition(deployment, v1beta1.DGDStateFailed, errors.Join(refused, err).Error())
		// A retry cannot change a refused plan. Report it and stop: the status write
		// occurs one time, and the report stays until the user changes the workload,
		// because the scheduler does not plan a committed request again.
		case refused != nil:
			setReadyCondition(deployment, v1beta1.DGDStateFailed, refused.Error())
			deployment.Status.ObservedGeneration = deployment.Generation
		default:
			deployment.Status.ObservedGeneration = deployment.Generation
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

	if pcs != nil {
		if !pcs.DeletionTimestamp.IsZero() {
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

		// A replacement Cyborg Pod of a serving replica must not wait behind its placement
		// gate for a download. A placement error must not stop the PodCliqueSet write that
		// corrects it.
		refused, stepErr = r.reconcileCyborgPlacement(ctx, pcs, pcsgs, pclqs, requests)
	}

	// Cleanup follows DGD handoff and owned Grove observations, but precedes downloads
	// and desired workload resolution. Before PCS synchronization, Grove may recreate
	// Agents from the old template, requiring another release cycle.
	stepErr = errors.Join(stepErr, r.removeReleasedAgentPods(ctx, pcsgs, requests))

	applied := pcs != nil && workloadApplied(deployment)
	workloads, progress, err := r.prepareWorkloads(ctx, deployment, dgd, pcs != nil)
	snapshotUnavailable = applied && errors.Is(err, lpx.ErrBuildSnapshotAcquisition)
	if workloads != nil {
		result, err = r.reconcileWorkloads(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests, workloads, progress.waiting)
	}
	if applied && (workloads == nil || err != nil) {
		retire := workloads == nil && (snapshotUnavailable || err == nil)
		stepErr = errors.Join(stepErr, r.observeApplied(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests, retire))
	}
	if isSchedulingFailedConditionCurrent(deployment) {
		setSchedulingFailedCondition(deployment, false)
	}
	return progress.nextCheck(result), err
}

func (r *graphReconciler) observeApplied(
	ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment,
	pcs *grovev1alpha1.PodCliqueSet, pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique, requests map[string]*lpxv1alpha1.LPUPipelineRequest, retire bool,
) error {
	current := appliedPipelineRequests(pcs, pcsgs, requests)
	r.reconcileReadiness(ctx, deployment, dgd, pcs, pcsgs, pclqs, current, meta.IsStatusConditionTrue(deployment.Status.Conditions, "ScalingDeferred"))
	if retire {
		return r.retireExternalRequests(ctx, deployment, dgd, pcs, pcsgs, requests)
	}
	return nil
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
	} else if deployment.Spec.InputRevision != revision {
		log.FromContext(ctx).V(4).Info("LPXDynamoGraphDeployment is outdated", "expectedRevision", revision, "inputRevision", deployment.Spec.InputRevision)
		return nil, nil
	}

	return dgd, nil
}

func (r *graphReconciler) prepareWorkloads(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, existing bool) ([]*lpx.Workload, downloadProgress, error) {
	progress := downloadProgress{keys: make(map[string]bool)}
	builds, byComponent, err := collectBuilds(dgd, r.modelRegistry)
	confirmed, _, oldest := checkDownloads(r.downloads, dgd, &progress, builds, func(build url.URL) string { return build.String() }, r.modelRegistry.EnsureDownloaded)
	for _, key := range byComponent {
		progress.keys[key] = true
	}
	defer func() {
		r.downloads.releaseExcept(client.ObjectKeyFromObject(dgd), func(key string, ref downloadOwner) bool {
			return ref.dgd.UID == dgd.UID && progress.retains(key, ref)
		})
	}()
	deployment.Status.ModelDownload = nil
	if len(builds) > 0 {
		deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: confirmed, LastCheckedAt: oldest}
	}
	if err != nil {
		return nil, progress, err
	}
	if progress.waiting {
		setReadyCondition(deployment, v1beta1.DGDStatePending, modelDownloadPendingMessage)
		if !existing || progress.cold && progress.retry {
			return nil, progress, nil
		}
	}
	workloads, err := r.resolveWorkloads(ctx, deployment, dgd)
	if err != nil {
		return nil, progress, err
	}
	checkpoints, sources := workloadCheckpoints(byComponent, workloads)
	progress.checkpointSources = sources
	confirmed, pending, oldest := checkDownloads(r.downloads, dgd, &progress, checkpoints, (*lpx.Checkpoint).Key, r.modelRegistry.EnsureCheckpointDownloaded)
	if len(checkpoints) > 0 || deployment.Status.CheckpointDownload != nil {
		deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: confirmed, LastCheckedAt: oldest}
	}
	if len(pending) > 0 {
		setReadyCondition(deployment, v1beta1.DGDStatePending, checkpointDownloadPendingMessage+": "+strings.Join(pending, ", "))
		if !existing || progress.cold && progress.retry {
			return nil, progress, nil
		}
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
	waiting bool,
) (result ctrl.Result, err error) {
	// Share the rendered identities with capacity management and request publication.
	desiredPCS, resources, err := r.renderDesiredPodCliqueSet(ctx, deployment, dgd, workloads, pcs)
	if err != nil {
		return ctrl.Result{}, err
	}

	// An expired download permits cleanup only for the synchronized template.
	if waiting {
		change, err := commoncontroller.GetSpecChangeResult(pcs, desiredPCS, commoncontroller.WithPreservedListOrder(true))
		if err != nil {
			return ctrl.Result{}, err
		}
		if change.SpecNeedsUpdate || !podCliqueSetLayoutMatches(pcs, desiredPCS) {
			if workloadApplied(deployment) {
				return ctrl.Result{}, r.observeApplied(ctx, deployment, dgd, pcs, pcsgs, pclqs, requests, true)
			}
			return ctrl.Result{}, nil
		}
	} else if pcs != nil && !podCliqueSetLayoutMatches(pcs, desiredPCS) {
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

	// Preserve live readiness while configuration and replica changes are pending.
	if pcs != nil {
		r.reconcileReadiness(ctx, deployment, dgd, pcs, pcsgs, pclqs, desiredRequests, scalingDeferred)
	}

	// Let the API server refuse a new request before a PCS update rolls the running workload to it.
	// PCS replacement is not covered: it deletes the workload before its requests are prepared.
	if !waiting {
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

		modified, _, err := commoncontroller.SyncObservedResource(ctx, r, deployment, pcs, desiredPCS, commoncontroller.WithPreservedListOrder(true))
		if err != nil {
			if apierrors.IsAlreadyExists(err) || apierrors.IsConflict(err) {
				setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the PodCliqueSet cache observation")
				return ctrl.Result{}, nil
			}

			return ctrl.Result{}, err
		}

		// The PCS watch must expose a write before requests use its new configuration.
		if modified {
			setScalingDeferredCondition(deployment, scalingRequired)
			setReadyCondition(deployment, v1beta1.DGDStatePending, "Waiting for the PodCliqueSet cache observation")
			return ctrl.Result{}, nil
		}

		markWorkloadApplied(deployment)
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
		return ctrl.Result{}, nil
	}

	if len(removed) > 0 {
		markRetiringRequests(deployment)
	}
	if waiting {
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
		return ctrl.Result{}, nil
	}

	if len(missingRequests) > 0 {
		return ctrl.Result{}, r.reconcilePipelineRequests(ctx, deployment, pcs, pcsgs, pclqs, requests, missingRequests)
	}

	return ctrl.Result{}, nil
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
	if err := workload.ValidateReplicas(replicas); err != nil {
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

func scalingGroupsByComponent(pcs *grovev1alpha1.PodCliqueSet, pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup) map[string]*grovev1alpha1.PodCliqueScalingGroup {
	byComponent := make(map[string]*grovev1alpha1.PodCliqueScalingGroup)
	for _, pcsg := range pcsgs {
		for _, template := range pcs.Spec.Template.Cliques {
			if slices.Contains(pcsg.Spec.CliqueNames, template.Name) {
				byComponent[template.Labels[consts.KubeLabelDynamoComponent]] = pcsg
			}
		}
	}
	return byComponent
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
	scalingDeferred bool,
) {
	readiness := dynamo.GroveReadiness{Ready: true}
	deployment.Status.Components = make(map[string]v1alpha1.LPXComponentStatus)

	byComponent := scalingGroupsByComponent(pcs, pcsgs)
	groups := lpx.ComponentGroups(dgd)
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		pcsg := byComponent[name]
		groupRequests := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
		for key, request := range requests {
			if ref := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef; pcsg != nil && ref != nil && ref.Name == pcsg.Name {
				groupRequests[key] = request
			}
		}
		observed := dynamo.EvaluateLPXGroveReadiness(ctx, dgd, name, groups[name], pcs, pcsg, pclqs, groupRequests)

		state := v1beta1.DGDStatePending
		if observed.Ready {
			state = v1beta1.DGDStateSuccessful
		}
		conditions := []metav1.Condition{readyCondition(deployment.Generation, state, observed.Message)}
		setPipelineRequestReadyCondition(&conditions, deployment.Generation, groupRequests)
		for name, status := range observed.ComponentStatuses {
			deployment.Status.Components[name] = v1alpha1.LPXComponentStatus{ComponentReplicaStatus: status, Conditions: conditions}
		}

		if !observed.Ready && readiness.Ready {
			readiness = observed
		}
	}

	if !setPipelineRequestReadyCondition(&deployment.Status.Conditions, deployment.Generation, requests) {
		return
	}

	if !readiness.Ready {
		setReadyCondition(deployment, v1beta1.DGDStatePending, readiness.Message)
		return
	}

	if scalingDeferred {
		setReadyCondition(deployment, v1beta1.DGDStatePending, "Replica changes are deferred until the Grove coherent update completes")
		return
	}

	setReadyCondition(deployment, v1beta1.DGDStateSuccessful, readiness.Message)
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
