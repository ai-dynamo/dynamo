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
	"fmt"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// componentWorkloadsReconciler owns the component pathway's complete DCD graph
// reconciliation without depending on the top-level DGD reconciler.
type componentWorkloadsReconciler struct {
	syncer  dgdResourceSyncer
	rollout *dgdWorkerRolloutReconciler
}

func newComponentWorkloadsReconciler(
	kubeClient client.Client,
	recorder events.EventRecorder,
	rollout *dgdWorkerRolloutReconciler,
) *componentWorkloadsReconciler {
	return &componentWorkloadsReconciler{
		syncer:  newDGDResourceSyncer(kubeClient, recorder),
		rollout: rollout,
	}
}

// Reconcile syncs one DCD per component of dgd and returns their readiness. The
// graph fails while any DCD reports a crash-looping container. dgd must be non-nil; restartState may be nil when no restart is active.
func (r *componentWorkloadsReconciler) Reconcile(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rolloutPhase nvidiacomv1beta1.RollingUpdatePhase,
	restartState *dynamo.RestartState,
	checkpointInfos map[string]*checkpoint.CheckpointInfo,
) (ReconcileResult, error) {
	resources := []Resource{}
	syncedDCDs := []*nvidiacomv1beta1.DynamoComponentDeployment{}
	logger := log.FromContext(ctx)

	rollingUpdateCtx, err := r.rollout.buildRollingUpdateContext(ctx, dgd, rolloutPhase)
	if err != nil {
		return ReconcileResult{}, fmt.Errorf("failed to build rolling update context: %w", err)
	}

	existingRestartAnnotations, err := r.getExistingRestartAnnotationsDCD(ctx, dgd)
	if err != nil {
		logger.Error(err, "failed to get existing restart annotations")
		return ReconcileResult{}, fmt.Errorf("failed to get existing restart annotations: %w", err)
	}
	if rollingUpdateCtx.InProgress() {
		logger.Info("Rolling update in progress",
			"newWorkerHash", rollingUpdateCtx.NewWorkerHash,
			"oldWorkerComponentReplicas", rollingUpdateCtx.OldWorkerReplicaTargetsByComponent)
	}

	dcds, err := dynamo.GenerateDynamoComponentsDeployments(
		dgd,
		restartState,
		existingRestartAnnotations,
		rollingUpdateCtx,
	)
	if err != nil {
		logger.Error(err, "failed to generate the DynamoComponentsDeployments")
		return ReconcileResult{}, fmt.Errorf("failed to generate the DynamoComponentsDeployments: %w", err)
	}

	for key, dcd := range dcds {
		if err := r.applyCheckpointStartupPolicy(dcd, checkpointInfos[key]); err != nil {
			return ReconcileResult{}, fmt.Errorf("failed to apply checkpoint startup policy for %s: %w", key, err)
		}
		logger.Info("Reconciling DynamoComponentDeployment", "key", key, "name", dcd.Name)
		observedDCD, err := observeExistingDCD(ctx, &r.syncer, dcd)
		if err != nil {
			logger.Error(err, "failed to observe existing DynamoComponentDeployment", "name", dcd.Name)
			return ReconcileResult{}, err
		}

		preserveExistingDCDState(dcd, observedDCD, rolloutPhase)
		_, syncedDCD, err := commoncontroller.SyncObservedResource(
			ctx,
			&r.syncer,
			dgd,
			observedDCD,
			dcd,
			commoncontroller.WithPreservedListOrder(compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations)),
		)
		if err != nil {
			logger.Error(err, "failed to sync the DynamoComponentDeployment", "name", dcd.Name)
			return ReconcileResult{}, fmt.Errorf("failed to sync the DynamoComponentDeployment: %w", err)
		}
		resources = append(resources, syncedDCD)
		syncedDCDs = append(syncedDCDs, syncedDCD)
	}

	// A failed pass must not write old replica counts from a stale snapshot.
	if rolloutPhase != nvidiacomv1beta1.RollingUpdatePhaseFailed && rollingUpdateCtx.InProgress() {
		if err := r.rollout.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx); err != nil {
			logger.Error(err, "failed to scale old worker DCDs")
			return ReconcileResult{}, fmt.Errorf("failed to scale old worker DCDs: %w", err)
		}
	}

	result := applyComponentCrashLoops(checkResourcesReadiness(resources), syncedDCDs)
	result.RetuneTargetsAcknowledged = retuneDCDTargetsAcknowledged(dgd, syncedDCDs)
	if rollingUpdateCtx.InProgress() {
		oldWorkerStatuses, err := r.rollout.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		if err != nil {
			logger.Error(err, "failed to aggregate old worker component statuses")
		} else if len(oldWorkerStatuses) > 0 {
			mergeWorkerComponentStatuses(result.ComponentStatus, oldWorkerStatuses)
		}
	}

	return result, nil
}

func (r *componentWorkloadsReconciler) getExistingRestartAnnotationsDCD(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) (map[string]string, error) {
	return getExistingRestartAnnotationsDCD(ctx, r.syncer, dgd)
}

func getExistingRestartAnnotationsDCD(
	ctx context.Context,
	reader client.Reader,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) (map[string]string, error) {
	logger := log.FromContext(ctx)
	hashes, err := desiredWorkerHashes(dgd)
	if err != nil {
		return nil, err
	}
	workerHashes := activeWorkerHashCandidates(dgd, hashes)

	restartAnnotations := make(map[string]string)
	for i := range dgd.Spec.Components {
		componentName := dgd.Spec.Components[i].ComponentName
		existingDCD := &nvidiacomv1beta1.DynamoComponentDeployment{}
		for _, workerHash := range workerHashes {
			dcdName := dynamo.GetDCDResourceName(dgd, componentName, workerHash)
			err := reader.Get(
				ctx,
				types.NamespacedName{Name: dcdName, Namespace: dgd.Namespace},
				existingDCD,
			)
			if err == nil {
				break
			}
			if !apierrors.IsNotFound(err) {
				return nil, fmt.Errorf("failed to get DynamoComponentDeployment: %w", err)
			}
			logger.Info("DynamoComponentDeployment not found", "dcdName", dcdName)
		}
		if existingDCD.Name == "" {
			continue
		}
		for _, podTemplate := range dynamo.ComponentPodTemplates(&existingDCD.Spec.DynamoComponentDeploymentSharedSpec) {
			if restartAt := podTemplate.Annotations[consts.RestartAnnotation]; restartAt != "" {
				restartAnnotations[componentName] = restartAt
				break
			}
		}
	}
	return restartAnnotations, nil
}

func (r *componentWorkloadsReconciler) applyCheckpointStartupPolicy(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	checkpointInfo *checkpoint.CheckpointInfo,
) error {
	if dcd == nil {
		return nil
	}
	return applyCheckpointStartupPolicy(&dcd.Spec.DynamoComponentDeploymentSharedSpec, checkpointInfo)
}

func applyCheckpointStartupPolicy(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	checkpointInfo *checkpoint.CheckpointInfo,
) error {
	if component == nil || checkpointInfo == nil || !checkpointInfo.Enabled {
		return nil
	}

	if checkpointInfo.Exists && checkpointInfo.CheckpointName != "" {
		if component.Experimental == nil {
			component.Experimental = &nvidiacomv1beta1.ExperimentalSpec{}
		}
		if component.Experimental.Checkpoint == nil {
			component.Experimental.Checkpoint = &nvidiacomv1beta1.ComponentCheckpointConfig{}
		}
		checkpointName := checkpointInfo.CheckpointName
		component.Experimental.Checkpoint.Enabled = true
		component.Experimental.Checkpoint.CheckpointRef = &checkpointName
		component.Experimental.Checkpoint.Identity = nil
		component.Experimental.Checkpoint.Job = nil
		startupPolicy := checkpointInfo.StartupPolicy
		if startupPolicy == "" {
			startupPolicy = nvidiacomv1alpha1.CheckpointStartupPolicyImmediate
		}
		component.Experimental.Checkpoint.StartupPolicy = nvidiacomv1beta1.CheckpointStartupPolicy(startupPolicy)
	}

	// Artifact identity is independent of startup policy: stamp the compatibility
	// hash and any Ready candidate pin even while WaitForCheckpoint gates replicas.
	if err := applyRestoreCandidateMetadataToComponent(component, checkpointInfo); err != nil {
		return err
	}

	if checkpointInfo.StartupPolicy == nvidiacomv1alpha1.CheckpointStartupPolicyWaitForCheckpoint && !checkpointInfo.Ready {
		component.Replicas = new(int32(0))
	}
	return nil
}

func applyRestoreCandidateMetadataToComponent(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	checkpointInfo *checkpoint.CheckpointInfo,
) error {
	for _, podTemplate := range dynamo.EnsureComponentPodTemplates(component) {
		if err := checkpoint.ApplyRestoreCandidateMetadata(podTemplate.Annotations, checkpointInfo); err != nil {
			return err
		}
	}
	return nil
}

// preserveExistingDCDState carries forward the immutable backend and keeps workers
// at their observed scale during failed rollouts. desired must be non-nil; observed
// is nil when the DCD does not exist and a failed worker must start at zero.
func preserveExistingDCDState(
	desired, observed *nvidiacomv1beta1.DynamoComponentDeployment,
	rolloutPhase nvidiacomv1beta1.RollingUpdatePhase,
) {
	if observed != nil {
		desired.Spec.BackendFramework = observed.Spec.BackendFramework
	}
	if rolloutPhase != nvidiacomv1beta1.RollingUpdatePhaseFailed || !dynamo.IsWorkerComponent(string(desired.Spec.ComponentType)) {
		return
	}

	switch {
	case observed == nil:
		desired.Spec.Replicas = new(int32(0))
	case observed.Spec.Replicas != nil:
		desired.Spec.Replicas = new(*observed.Spec.Replicas)
	default:
		desired.Spec.Replicas = nil
	}
}

// preserveExistingBackendFramework keeps the stored backend on auxiliary DCDs.
// reader and desired must be non-nil.
func preserveExistingBackendFramework(
	ctx context.Context,
	reader client.Reader,
	desired *nvidiacomv1beta1.DynamoComponentDeployment,
) error {
	observed, err := observeExistingDCD(ctx, reader, desired)
	if observed != nil {
		desired.Spec.BackendFramework = observed.Spec.BackendFramework
	}
	return err
}

// observeExistingDCD reads the object at the desired DCD's key, returning nil
// without an error when it does not exist. reader and desired must be non-nil.
func observeExistingDCD(
	ctx context.Context,
	reader client.Reader,
	desired *nvidiacomv1beta1.DynamoComponentDeployment,
) (*nvidiacomv1beta1.DynamoComponentDeployment, error) {
	observed := &nvidiacomv1beta1.DynamoComponentDeployment{}
	err := reader.Get(ctx, client.ObjectKeyFromObject(desired), observed)
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf(
			"failed to get existing DynamoComponentDeployment %s/%s: %w",
			desired.Namespace,
			desired.Name,
			err,
		)
	}

	return observed, nil
}
