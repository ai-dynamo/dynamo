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
		return nil, false, fmt.Errorf("compose Grove provider overrides: %w", err)
	}

	// Serialize the exact typed observation selected during rendering.
	var observedProviderObject *unstructured.Unstructured
	if rendered.existing != nil {
		object, conversionErr := runtime.DefaultUnstructuredConverter.ToUnstructured(rendered.existing)
		if conversionErr != nil {
			return nil, false, fmt.Errorf("convert observed Grove PodCliqueSet to unstructured: %w", conversionErr)
		}
		observedProviderObject = &unstructured.Unstructured{Object: object}
		observedProviderObject.SetGroupVersionKind(desiredProviderObject.GroupVersionKind())
	}

	// Synchronize without rereading or mutating the render observation.
	wasWritten, synced, err := commoncontroller.SyncObservedResource(
		ctx,
		&r.syncer,
		dgd,
		observedProviderObject,
		desiredProviderObject,
		commoncontroller.WithPreservedListOrder(compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations)),
	)
	if err != nil {
		return nil, false, fmt.Errorf("sync Grove PodCliqueSet: %w", err)
	}

	// Adapt the synchronized wire object to the typed Grove readiness view.
	podCliqueSet := &grovev1alpha1.PodCliqueSet{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(synced.Object, podCliqueSet); err != nil {
		return nil, false, fmt.Errorf("convert synchronized Grove PodCliqueSet: %w", err)
	}

	// Spec sync ignores metadata-only changes such as advancing the drained Pod UID.
	want := rendered.desired.Annotations[dynamo.GroveSidecarRequestAnnotation]
	authWritten, err := r.syncSidecarAuthorization(ctx, podCliqueSet, want)
	if err != nil {
		return nil, false, err
	}

	return podCliqueSet, wasWritten || authWritten, nil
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

// revokeSidecarAuthorization removes only the authorization on an owned PCS.
// A failed render has no desired spec to pass to the normal sync path.
func (r *groveWorkloadsReconciler) revokeSidecarAuthorization(ctx context.Context, req groveReconcileRequest) error {
	// Re-read the last applied PCS without depending on a successful render.
	pcs := &grovev1alpha1.PodCliqueSet{}
	key := client.ObjectKey{Name: dynamo.PCSNameForDGD(req.DGD, req.IsDelegated), Namespace: req.DGD.Namespace}
	if err := r.reader.Get(ctx, key, pcs); err != nil {
		return client.IgnoreNotFound(err)
	}
	if pcs.Annotations[dynamo.GroveSidecarRequestAnnotation] == "" {
		return nil
	}

	// Apply the same ownership check as SyncObservedResource before patching.
	if err := commoncontroller.CheckControllerOwnership(pcs, req.DGD, r.syncer.Scheme()); err != nil {
		return err
	}
	_, err := r.syncSidecarAuthorization(ctx, pcs, "")
	return err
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
