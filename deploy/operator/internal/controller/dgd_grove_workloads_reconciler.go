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
	"fmt"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// groveWorkloadResult retains Grove's scaling wait alongside the workload observation.
type groveWorkloadResult struct {
	ReconcileResult
	ScalingDeferred bool
}

// groveWorkloadsReconciler owns the complete provider workload sequence while
// exposing no dependency on the top-level DGD controller.
type groveWorkloadsReconciler struct {
	syncer          dgdResourceSyncer
	rollout         *dgdWorkerRolloutReconciler
	reader          client.Reader
	apiReader       client.Reader
	renderer        *groveWorkloadRenderer
	scaler          *groveScaler
	stableResources *groveStableResourcesReconciler
}

func newGroveWorkloadsReconciler(
	kubeClient client.Client,
	recorder events.EventRecorder,
	rollout *dgdWorkerRolloutReconciler,
	config *configv1alpha1.OperatorConfiguration,
	runtimeConfig *commoncontroller.RuntimeConfig,
	dockerSecretRetriever DockerSecretRetriever,
) *groveWorkloadsReconciler {
	return &groveWorkloadsReconciler{
		syncer:  newDGDResourceSyncer(kubeClient, recorder),
		rollout: rollout,
		reader:  kubeClient,
		renderer: newGroveWorkloadRenderer(
			kubeClient,
			config,
			runtimeConfig,
			dockerSecretRetriever,
		),
		scaler:          newGroveScaler(kubeClient),
		stableResources: newGroveStableResourcesReconciler(kubeClient, recorder, config),
	}
}

func (r *groveWorkloadsReconciler) Reconcile(
	ctx context.Context,
	req groveReconcileRequest,
	restartState *dynamo.RestartState,
	checkpointInfos map[string]*checkpoint.CheckpointInfo,
) (groveWorkloadResult, error) {
	managedComponents := req.ManagedComponents()

	// A graph with only external components still reconciles graph-wide stable resources.
	if len(managedComponents) == 0 {
		stableResources, err := r.stableResources.Reconcile(ctx, req, nil)
		if err != nil {
			return groveWorkloadResult{}, err
		}
		return groveWorkloadResult{ReconcileResult: checkResourcesReadiness(stableResources)}, nil
	}

	logger := log.FromContext(ctx)

	workerHashTransition, err := r.rollout.planUnsupportedWorkerHashTransition(req.DGD)
	if err != nil {
		return groveWorkloadResult{}, failWorkloadProgram(reasonRollingUpdateFailed, err)
	}
	renderedPodCliqueSet, err := r.renderer.Render(
		ctx,
		req,
		restartState,
		checkpointInfos,
		workerHashTransition.hashChanged,
	)
	if err == nil {
		err = r.prepareRuntimeUpdate(ctx, req.DGD, renderedPodCliqueSet)
	}
	if err != nil {
		logger.Error(err, "failed to generate the Grove GangSet")
		// A rejected revision must not leave an earlier drain authorization active.
		return groveWorkloadResult{}, errors.Join(
			fmt.Errorf("failed to generate the Grove GangSet: %w", err),
			r.revokeSidecarAuthorization(ctx, req),
		)
	}

	// Converge the ordinary PCS before rollout or readiness observation.
	syncedPodCliqueSet, pcsWasWritten, err := r.reconcilePodCliqueSet(ctx, req.DGD, renderedPodCliqueSet)
	if err != nil {
		return groveWorkloadResult{}, fmt.Errorf("failed to reconcile the Grove PodCliqueSet: %w", err)
	}

	// Defer commit if the PCS was written this reconcile; the informer hasn't caught up yet.
	if workerHashTransition.needsCommit() && !pcsWasWritten {
		// Pre-existing legacy PCS without a suffix is the only case where unstamped is valid.
		isLegacyUnsuffixed := workerHashTransition.noCurrentAnnotation &&
			renderedPodCliqueSet.existing != nil &&
			!podCliqueSetUsesGroveWorkerHashSuffix(req, renderedPodCliqueSet.existing)
		observed, err := podCliqueSetObservesWorkerHash(req, renderedPodCliqueSet.existing, isLegacyUnsuffixed)
		if err != nil {
			return groveWorkloadResult{}, failWorkloadProgram(
				reasonRollingUpdateFailed,
				fmt.Errorf("observe Grove worker hash before projection: %w", err),
			)
		}
		if observed {
			if err := r.rollout.commitUnsupportedWorkerHashTransition(ctx, req.DGD, workerHashTransition, true); err != nil {
				return groveWorkloadResult{}, failWorkloadProgram(
					reasonRollingUpdateFailed,
					fmt.Errorf("project observed Grove worker hash: %w", err),
				)
			}
		}
	}

	// Wait for cached PCS intent, Coherent generation acknowledgement, and completion.
	scalingBlocked := pcsWasWritten || dynamo.GroveScalingBlocked(syncedPodCliqueSet)
	scalingDeferred, scaleErr := r.scaler.Reconcile(ctx, req, checkpointInfos, scalingBlocked)
	if scaleErr != nil {
		scaleErr = fmt.Errorf("failed to reconcile Grove scaling: %w", scaleErr)
	}

	// Preserve readiness and component observations even when a scale write fails.
	stableResources, err := r.stableResources.Reconcile(ctx, req, syncedPodCliqueSet)
	if err != nil {
		return groveWorkloadResult{}, errors.Join(scaleErr, err)
	}
	podCliqueSetResource, readiness, err := r.observePodCliqueSetReadiness(
		ctx,
		req,
		syncedPodCliqueSet,
	)
	if err != nil {
		return groveWorkloadResult{}, errors.Join(scaleErr, err)
	}

	resources := append(stableResources, podCliqueSetResource)
	result := checkGroveResourcesReadiness(resources, readiness.Classification)
	applyComponentGPUShapes(result.ComponentStatus, renderedPodCliqueSet.gpuShapes)
	applyComponentRuntimeStatuses(result.ComponentStatus, renderedPodCliqueSet.runtimeStatuses)

	return groveWorkloadResult{ReconcileResult: result, ScalingDeferred: scalingDeferred}, scaleErr
}

func (r *groveWorkloadsReconciler) prepareRuntimeUpdate(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, rendered *grovePodCliqueSetRender) error {
	// Resolve the revision against the template after replica preservation.
	update, err := dynamo.ResolveGroveRuntimeUpdate(dgd, rendered.desired, rendered.existing)
	if err != nil || update == nil {
		return err
	}
	liveWorker, err := observeGroveRuntimeWorker(ctx, r.reader, rendered.existing, update.WorkerName)
	if err != nil {
		return err
	}

	// Run normal workload reconciliation while the revision waits for capacity.
	hasCapacity := update.HasSpareCapacity(rendered.existing, liveWorker)
	update.Stage(rendered.existing, hasCapacity)
	rendered.runtimeStatuses = dynamo.ResolveGroveComponentRuntimeStatuses(dgd, rendered.desired)
	if hasCapacity && rendered.existing != nil {
		rendered.sidecarAuthorization = update.Authorization()
	}
	return nil
}

// reconcilePodCliqueSet returns the current PCS and whether it was created or updated.
// The rendered desired PCS must be non-nil.
func (r *groveWorkloadsReconciler) reconcilePodCliqueSet(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rendered *grovePodCliqueSetRender,
) (*grovev1alpha1.PodCliqueSet, bool, error) {
	// Compose opaque provider fields only at the serialization boundary.
	desiredProviderObject, err := provideroverride.ComposeGroveOverrides(dgd, rendered.desired)
	if err != nil {
		_, revokeErr := r.revokeObservedSidecarAuthorization(ctx, dgd, rendered.existing)
		return nil, false, errors.Join(fmt.Errorf("compose Grove provider overrides: %w", err), revokeErr)
	}

	// Serialize the exact typed observation selected during rendering.
	observed := rendered.existing
	want := rendered.sidecarAuthorization
	options := []commoncontroller.SyncOption{
		commoncontroller.WithPreservedListOrder(compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations)),
	}
	var observedProviderObject *unstructured.Unstructured
	var revoked bool
	if observed != nil {
		object, conversionErr := runtime.DefaultUnstructuredConverter.ToUnstructured(observed)
		if conversionErr != nil {
			return nil, false, fmt.Errorf("convert observed Grove PodCliqueSet to unstructured: %w", conversionErr)
		}
		observedProviderObject = &unstructured.Unstructured{Object: object}
		observedProviderObject.SetGroupVersionKind(desiredProviderObject.GroupVersionKind())

		// A structural write must not carry old drain permission, even for the same UID.
		if current := observed.Annotations[dynamo.GroveSidecarRequestAnnotation]; current != "" {
			change, changeErr := commoncontroller.GetSpecChangeResult(observedProviderObject, desiredProviderObject, options...)
			if changeErr != nil || current != want || change.SpecNeedsUpdate {
				observed = observed.DeepCopy()
				revoked, err = r.revokeObservedSidecarAuthorization(ctx, dgd, observed)
				if err != nil || changeErr != nil {
					return nil, revoked, errors.Join(changeErr, err)
				}
				observedProviderObject.SetAnnotations(observed.GetAnnotations())
				observedProviderObject.SetResourceVersion(observed.ResourceVersion)
			}
		}
	}

	// Synchronize without rereading or mutating the render observation.
	wasWritten, synced, err := commoncontroller.SyncObservedResource(
		ctx,
		&r.syncer,
		dgd,
		observedProviderObject,
		desiredProviderObject,
		options...,
	)
	if err != nil {
		return nil, false, fmt.Errorf("sync Grove PodCliqueSet: %w", err)
	}

	// Adapt the synchronized wire object to the typed Grove readiness view.
	podCliqueSet := &grovev1alpha1.PodCliqueSet{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(synced.Object, podCliqueSet); err != nil {
		return nil, false, fmt.Errorf("convert synchronized Grove PodCliqueSet: %w", err)
	}

	// Only publish a request for an eligible worker in the synchronized PCS.
	if want != "" && podCliqueSet.Annotations[dynamo.GroveSidecarRequestAnnotation] != want {
		var eligible string
		eligible, err = r.currentRuntimeAuthorization(ctx, dgd, podCliqueSet)
		if err != nil {
			return nil, false, err
		}
		if eligible != want {
			want = ""
		}
	}
	authWritten, err := r.syncSidecarAuthorization(ctx, podCliqueSet, want)
	if err != nil {
		return nil, false, err
	}

	return podCliqueSet, wasWritten || revoked || authWritten, nil
}

// observePodCliqueSetReadiness takes the authoritative Grove snapshot after
// structural and scale reconciliation, then adapts it to the common Resource
// readiness interface without further Kubernetes reads.
func (r *groveWorkloadsReconciler) observePodCliqueSetReadiness(
	ctx context.Context,
	req groveReconcileRequest,
	podCliqueSet *grovev1alpha1.PodCliqueSet,
) (*commoncontroller.Resource, dynamo.GroveReadiness, error) {
	readiness, err := dynamo.EvaluateGroveReadiness(ctx, r.reader, req.DGD, req.IsDelegated, podCliqueSet)
	if err != nil {
		return nil, dynamo.GroveReadiness{}, err
	}
	resource, err := commoncontroller.NewResourceWithComponentStatuses(
		podCliqueSet,
		func() (bool, string, map[string]nvidiacomv1beta1.ComponentReplicaStatus) {
			return readiness.Ready, readiness.Message, readiness.ComponentStatuses
		},
	)
	if err != nil {
		return nil, dynamo.GroveReadiness{}, fmt.Errorf("failed to create the Grove PodCliqueSet resource: %w", err)
	}
	return resource, readiness, nil
}

func checkGroveResourcesReadiness(
	resources []Resource,
	classification string,
) ReconcileResult {
	result := checkResourcesReadiness(resources)
	if result.State == nvidiacomv1beta1.DGDStateSuccessful {
		return result
	}
	if classification != "" {
		result.Reason = Reason(classification)
	}
	return result
}

// revokeSidecarAuthorization clears the previous request when there is no valid render.
func (r *groveWorkloadsReconciler) revokeSidecarAuthorization(ctx context.Context, req groveReconcileRequest) error {
	pcs, err := observeGrovePodCliqueSet(ctx, r.reader, req)
	if err != nil {
		return err
	}
	_, err = r.revokeObservedSidecarAuthorization(ctx, req.DGD, pcs)
	return err
}

func (r *groveWorkloadsReconciler) revokeStaleSidecarAuthorization(ctx context.Context, req groveReconcileRequest) (bool, error) {
	// Only DGDs with an active grant need revision or capacity checks before rendering.
	pcs, err := observeGrovePodCliqueSet(ctx, r.reader, req)
	if err != nil || pcs == nil || pcs.Annotations[dynamo.GroveSidecarRequestAnnotation] == "" {
		return false, err
	}
	want, checkErr := groveRuntimeAuthorization(ctx, r.reader, req.DGD, pcs)
	if checkErr == nil && pcs.Annotations[dynamo.GroveSidecarRequestAnnotation] == want {
		return false, nil
	}
	revoked, revokeErr := r.revokeObservedSidecarAuthorization(ctx, req.DGD, pcs)
	return revoked, errors.Join(checkErr, revokeErr)
}

func (r *groveWorkloadsReconciler) currentRuntimeAuthorization(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) (string, error) {
	// Before publishing new permission, bypass the cache for its independent DGD
	// and PodClique inputs. The PCS resource version guards its own write only.
	reader := r.apiReader
	if reader == nil {
		reader = r.reader
	}
	current := &nvidiacomv1beta1.DynamoGraphDeployment{}
	if err := reader.Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
		return "", client.IgnoreNotFound(err)
	}
	if current.UID != dgd.UID || current.Generation != dgd.Generation || !current.DeletionTimestamp.IsZero() {
		return "", nil
	}
	return groveRuntimeAuthorization(ctx, reader, current, pcs)
}

func groveRuntimeAuthorization(ctx context.Context, reader client.Reader, dgd *nvidiacomv1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) (string, error) {
	// Compare the DGD request with the effective PCS before accepting any authorization.
	update, err := dynamo.ResolveGroveRuntimeUpdate(dgd, pcs, pcs)
	if err != nil || update == nil {
		return "", nil
	}
	authorization := update.Authorization()
	if authorization == "" {
		return "", nil
	}
	hash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	if err != nil || hash != update.WorkerHash {
		return "", err
	}

	// Recheck the owned child's capacity instead of relying on the rendered replica count.
	liveWorker, err := observeGroveRuntimeWorker(ctx, reader, pcs, update.WorkerName)
	if err != nil || !update.HasSpareCapacity(pcs, liveWorker) {
		return "", err
	}
	return authorization, nil
}

func (r *groveWorkloadsReconciler) revokeObservedSidecarAuthorization(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) (bool, error) {
	if pcs == nil || pcs.Annotations[dynamo.GroveSidecarRequestAnnotation] == "" {
		return false, nil
	}

	// Require exact controller ownership before writing parent-owned permission.
	if !metav1.IsControlledBy(pcs, dgd) {
		return false, fmt.Errorf("cannot revoke sidecar authorization on PodCliqueSet %s without its DGD owner", client.ObjectKeyFromObject(pcs))
	}
	return r.syncSidecarAuthorization(ctx, pcs, "")
}

func (r *groveWorkloadsReconciler) syncSidecarAuthorization(ctx context.Context, pcs *grovev1alpha1.PodCliqueSet, want string) (bool, error) {
	// Only the request key belongs to this controller.
	const key = dynamo.GroveSidecarRequestAnnotation
	if pcs.Annotations[key] == want {
		return false, nil
	}

	// Reject a stale write if the template or authorization changed concurrently.
	before := pcs.DeepCopy()
	if want == "" {
		delete(pcs.Annotations, key)
	} else {
		metav1.SetMetaDataAnnotation(&pcs.ObjectMeta, key, want)
	}
	if err := r.syncer.Patch(ctx, pcs, client.MergeFromWithOptions(before, client.MergeFromWithOptimisticLock{})); err != nil {
		return false, fmt.Errorf("sync Grove sidecar authorization: %w", err)
	}

	// Record the metadata update only after the authorization write succeeds.
	if recorder := r.syncer.GetRecorder(); recorder != nil {
		recorder.Eventf(pcs, nil, corev1.EventTypeNormal, "UpdatePodCliqueSet", "Update", "Updated runtime sidecar authorization")
	}
	return true, nil
}
