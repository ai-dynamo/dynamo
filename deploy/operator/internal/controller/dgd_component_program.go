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
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
)

type componentProgram struct {
	sharedResources *dgdSharedResourcesReconciler
	rollout         *dgdWorkerRolloutReconciler
	restart         *dgdRestartReconciler
	restartProgress *componentRestartProgressResolver
	workloads       *componentWorkloadsReconciler
	scalingAdapters *dgdScalingAdaptersReconciler
	lwsEnabled      bool
}

// newComponentProgram wires the DCD pathway at the DGD composition root.
func (r *DynamoGraphDeploymentReconciler) newComponentProgram() *componentProgram {
	rollout := newDGDWorkerRolloutReconciler(r.Client, r.Recorder)
	return &componentProgram{
		sharedResources: newDGDSharedResourcesReconciler(
			r.Client,
			r.Recorder,
			r.Config,
			r.RuntimeConfig,
			r.RestConfig,
			r.DockerSecretRetriever,
			r.SSHKeyManager,
		),
		rollout:         rollout,
		restart:         newDGDRestartReconciler(),
		restartProgress: newComponentRestartProgressResolver(r.Client),
		workloads:       newComponentWorkloadsReconciler(r.Client, r.Recorder, rollout),
		scalingAdapters: newDGDScalingAdaptersReconciler(r.Client, r.Recorder),
		lwsEnabled:      r.RuntimeConfig.Gate.Enabled(features.LWS),
	}
}

// Reconcile composes the complete component pathway. Each earlier operation
// returns a typed value consumed by later operations. Non-status DGD changes
// are persisted through req.DGD; status accumulates in the returned result.
func (p *componentProgram) Reconcile(
	ctx context.Context,
	req workloadProgramRequest,
) (programResult workloadProgramResult, retErr error) {
	programResult = newWorkloadProgramResult(req.DGD)
	clearComponentGPUShapes(programResult.Status.Components)
	clearComponentRuntimeStatuses(programResult.Status.Components)

	// Admission prevents this combination; guard previously stored or admission-bypassed objects.
	for i := range req.DGD.Spec.Components {
		component := &req.DGD.Spec.Components[i]
		if !component.ManagedByExternalController() {
			continue
		}
		err := fmt.Errorf(
			"component %q of type %q requires the Grove workload provider",
			component.ComponentName,
			component.ComponentType,
		)
		programResult.Fail(req.DGD.Generation, "UnsupportedComponent", err)
		return programResult, reconcile.TerminalError(err)
	}

	// Classify failures from normal component reconciliation.
	defer func() {
		if retErr == nil {
			return
		}
		reason := reasonFailedToReconcileResources
		if classified, ok := workloadProgramFailureReason(retErr); ok {
			reason = classified
		}
		programResult.Fail(req.DGD.Generation, reason, retErr)
	}()

	log.FromContext(ctx).Info(
		"Reconciling Dynamo components deployments",
		"hasMultinode", req.DGD.HasAnyMultinodeComponent(),
		"lwsEnabled", p.lwsEnabled,
	)

	// Wake up for a quiet rollout's deadline without replacing an earlier requeue.
	previousRolloutPhase := rollingUpdatePhase(programResult.Status.RollingUpdate)
	requeueAfter, err := p.reconcileWorkerRollout(ctx, req.DGD, &programResult.Status)
	if err != nil {
		return programResult, err
	}
	if requeueAfter > 0 && (programResult.RequeueAfter == 0 || requeueAfter < programResult.RequeueAfter) {
		programResult.RequeueAfter = requeueAfter
	}
	p.recordRollingUpdateTransition(req.DGD, previousRolloutPhase, &programResult)

	checkpoints, err := p.sharedResources.Reconcile(ctx, req.DGD)
	if checkpoints.Statuses != nil {
		programResult.Status.Checkpoints = checkpoints.Statuses
	}
	if err != nil {
		return programResult, err
	}
	hasMultinode := req.DGD.HasAnyMultinodeComponent()
	if hasMultinode && !p.lwsEnabled {
		err := fmt.Errorf("no multinode orchestrator available")
		log.FromContext(ctx).Error(
			err,
			err.Error(),
			"hasMultinode", hasMultinode,
			"lwsEnabled", p.lwsEnabled,
		)
		return programResult, failWorkloadProgram(reasonNoMultinodeOrchestrator, err)
	}
	previousRestart := programResult.Status.Restart
	restart := p.restart.Resolve(
		ctx,
		req.DGD,
		&programResult.Status,
		p.restartProgress.Resolve,
	)
	recordRestartTransition(previousRestart, restart.Status, &programResult)
	programResult.Status.Restart = restart.Status

	// Render against the newly computed phase before the outer controller persists it.
	result, err := p.workloads.Reconcile(
		ctx,
		req.DGD,
		rollingUpdatePhase(programResult.Status.RollingUpdate),
		restart.State,
		checkpoints.Infos,
	)
	if err != nil {
		// Preserve newly observed component status while leaving the generation unobserved.
		if result.ComponentStatus != nil {
			programResult.Status.Components = result.ComponentStatus
		}
		return programResult, fmt.Errorf("failed to reconcile Dynamo components deployments: %w", err)
	}
	result = applyCheckpointStartupReadiness(result, checkpoints.Infos)
	if result.State != nvidiacomv1beta1.DGDStatePending || result.Reason != reasonWaitingForCheckpoint {
		if err := p.scalingAdapters.Reconcile(ctx, req.DGD); err != nil {
			log.FromContext(ctx).Error(err, "Failed to reconcile scaling adapters")
			return programResult, fmt.Errorf("failed to reconcile scaling adapters: %w", err)
		}
	}
	programResult.applyReconcileResult(req.DGD.Generation, result)
	programResult.applyRetuneStatus(req.DGD, result.RetuneTargetsAcknowledged)
	return programResult, nil
}

// reconcileWorkerRollout selects the provider-specific rollout. dgd and status must be non-nil.
func (p *componentProgram) reconcileWorkerRollout(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
) (time.Duration, error) {
	// Migrate compatibility metadata before selecting the rollout path.
	if err := p.rollout.migrateCurrentWorkerHashIfNeeded(ctx, dgd); err != nil {
		log.FromContext(ctx).Error(err, "Failed to migrate worker hash")
		return 0, failWorkloadProgram(reasonFailedToMigrateWorkerHash, err)
	}

	// Only the managed path schedules a progress deadline.
	if supportsManagedRollingUpdate(dgd) {
		return p.reconcileManagedWorkerRollout(ctx, dgd, status)
	}
	return 0, p.reconcileMultinodeWorkerRollout(ctx, dgd)
}

// reconcileMultinodeWorkerRollout retires drained old DCDs once replacements are ready,
// then advances the worker hash after their deletion is observed. Requires non-nil dgd.
func (p *componentProgram) reconcileMultinodeWorkerRollout(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) error {
	// Plan the hash transition without marking an unfinished generation as current.
	transition, err := p.rollout.planUnsupportedWorkerHashTransition(dgd)
	if err != nil {
		return failWorkloadProgram(reasonRollingUpdateFailed, err)
	}

	// Cleanup remains level-based after the hash annotation has already advanced.
	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return failWorkloadProgram(reasonRollingUpdateFailed, err)
	}
	newWorkerHash := activeWorkerHashForDCDGeneration(dgd, desired)
	oldDCDs, err := p.rollout.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return failWorkloadProgram(reasonRollingUpdateFailed, err)
	}

	// Require each replacement's full DGD desired count, not its temporary rollout target.
	if len(oldDCDs) > 0 || transition.hashChanged {
		newInfo, err := p.rollout.getWorkerInfoForWorkerHash(ctx, dgd, newWorkerHash)
		if err != nil {
			return failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
		updatedComponents, totalWorkerComponents := completedWorkerComponents(dgd, nil, newInfo)
		if len(updatedComponents) != totalWorkerComponents {
			return nil
		}
	}

	// Wait for scale-to-zero observation and all old pods to terminate before deletion.
	if len(oldDCDs) > 0 {
		drained, err := p.rollout.oldWorkerDCDsDrained(ctx, dgd, oldDCDs)
		if err != nil {
			return failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
		if !drained {
			return nil
		}
		if err := p.rollout.deleteWorkerDCDs(ctx, oldDCDs); err != nil {
			return failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
		return nil
	}

	// Commit only after old deletions are observed; first deployment only needs DCD visibility.
	if transition.needsCommit() {
		observed, err := p.rollout.dcdObservesWorkerHash(ctx, dgd, transition.next.v2)
		if err != nil {
			return failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
		if !observed {
			return nil
		}
		if err := p.rollout.commitUnsupportedWorkerHashTransition(ctx, dgd, transition, false); err != nil {
			return failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
	}
	return nil
}

// supportsManagedRollingUpdate checks whether the component pathway can use
// operator-managed rolling updates. Multinode component workloads rely on
// external orchestration and retain the compatibility hash behavior instead.
func supportsManagedRollingUpdate(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) bool {
	return !dgd.HasAnyMultinodeComponent()
}

// reconcileManagedWorkerRollout advances ongoing attempts and detects new targets. dgd and status must be non-nil.
func (p *componentProgram) reconcileManagedWorkerRollout(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
) (time.Duration, error) {
	logger := log.FromContext(ctx)

	// Make sure the old generation has an identity before attempting a rollout.
	if err := p.rollout.initializeWorkerHashIfNeeded(ctx, dgd); err != nil {
		logger.Error(err, "Failed to initialize worker hash")
		return 0, failWorkloadProgram(reasonFailedToInitializeWorkerHash, err)
	}

	// Failed rollouts can recover even when the desired hash matches the current generation.
	reconcilingAttempt := isRollingUpdateInProgress(status) || rollingUpdateFailed(status.RollingUpdate)
	triggerRollingUpdate := false
	if !reconcilingAttempt {
		var err error
		triggerRollingUpdate, err = p.rollout.shouldTriggerRollingUpdate(dgd)
		if err != nil {
			logger.Error(err, "Failed to check rolling update trigger")
			return 0, failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
	}

	// Carry the state machine's deadline requeue to the caller.
	if reconcilingAttempt || triggerRollingUpdate {
		requeueAfter, err := p.rollout.reconcileRollingUpdate(ctx, dgd, status)
		if err != nil {
			logger.Error(err, "Failed to reconcile rolling update")
			return 0, failWorkloadProgram(reasonRollingUpdateFailed, err)
		}
		return requeueAfter, nil
	}
	return 0, nil
}

func (p *componentProgram) recordRollingUpdateTransition(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	previous nvidiacomv1beta1.RollingUpdatePhase,
	result *workloadProgramResult,
) {
	current := rollingUpdatePhase(result.Status.RollingUpdate)
	switch {
	case current == nvidiacomv1beta1.RollingUpdatePhasePending && previous != current:
		desired, err := desiredWorkerHashes(dgd)
		if err != nil {
			return
		}
		result.Eventf(
			corev1.EventTypeNormal,
			"RollingUpdateStarted",
			"Starting rolling update to worker hash %s",
			activeWorkerHashForDCDGeneration(dgd, desired),
		)
	case current == nvidiacomv1beta1.RollingUpdatePhaseFailed && previous != current:
		// Queue a warning only for the durable transition into the failed phase.
		desired, err := desiredWorkerHashes(dgd)
		if err != nil {
			return
		}
		deadline, _, err := dynamo.ResolveRollingUpdateProgressDeadline(dgd)
		if err != nil {
			return
		}
		result.Eventf(
			corev1.EventTypeWarning,
			"RollingUpdateFailed",
			"Rolling update to worker hash %s exceeded its progress deadline of %s",
			activeWorkerHashForDCDGeneration(dgd, desired),
			deadline,
		)

	case current == nvidiacomv1beta1.RollingUpdatePhaseCompleted && previous != current:
		currentHashes := currentWorkerHashes(dgd)
		workerHash := currentHashes.v2
		if workerHash == "" {
			workerHash = currentHashes.v1
		}
		result.Eventf(
			corev1.EventTypeNormal,
			"RollingUpdateCompleted",
			"Rolling update completed, worker hash %s",
			workerHash,
		)
	}
}
