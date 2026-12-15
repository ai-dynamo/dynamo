/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
	"maps"
	"slices"
	"sort"
	"strings"
	"time"

	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
)

// Store the attempted generation and its deadline state in the same condition.
const (
	rollingUpdateDeadlineExceededCondition = "RollingUpdateDeadlineExceeded"

	// Keep the start time in both messages so extending a failed deadline retains precision.
	rollingUpdateTrackingMessage         = "Tracking worker generation %s"
	rollingUpdateDeadlineExceededMessage = "Worker generation %s exceeded its progress deadline"
	rollingUpdateStartTimeSeparator      = "; attempt started at "
)

type workerGenerationHashes struct {
	v1 string
	v2 string
}

// unsupportedWorkerHashTransition is the next DGD worker-hash state for a
// pathway that cannot use managed rolling updates. Planning it is read-only;
// callers commit it only after they have reconciled the workload carrying the
// corresponding generation.
type unsupportedWorkerHashTransition struct {
	next                workerGenerationHashes
	noCurrentAnnotation bool // DGD carries no current worker hash annotation
	hashChanged         bool // hash annotation exists but does not match desired
}

func (t unsupportedWorkerHashTransition) needsCommit() bool {
	return t.noCurrentAnnotation || t.hashChanged
}

// dgdWorkerRolloutReconciler owns worker-generation metadata and the managed
// rolling-update state machine. It carries the Kubernetes read/write access
// required by that state machine and event recording, never the complete DGD
// controller.
type dgdWorkerRolloutReconciler struct {
	dgdResourceSyncer
	now func() time.Time
}

func newDGDWorkerRolloutReconciler(
	kubeClient client.Client,
	recorder events.EventRecorder,
) *dgdWorkerRolloutReconciler {
	return &dgdWorkerRolloutReconciler{
		dgdResourceSyncer: newDGDResourceSyncer(kubeClient, recorder),
		now:               time.Now,
	}
}

func (r *dgdWorkerRolloutReconciler) planUnsupportedWorkerHashTransition(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) (unsupportedWorkerHashTransition, error) {
	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return unsupportedWorkerHashTransition{}, err
	}

	current := r.currentWorkerHashes(dgd)
	if current.empty() {
		return unsupportedWorkerHashTransition{
			next:                workerHashesForCompletedGeneration(desired.v2, desired),
			noCurrentAnnotation: true,
		}, nil
	}
	if currentWorkerHashesMatchDesired(current, desired) {
		return unsupportedWorkerHashTransition{}, nil
	}
	return unsupportedWorkerHashTransition{
		next:        r.workerHashesForUnsupportedPathway(dgd, desired),
		hashChanged: true,
	}, nil
}

// commitUnsupportedWorkerHashTransition records a transition planned from the
// DGD observation used to render the workload. An optimistic-update conflict
// must be retried from a fresh DGD and PCS observation.
func (r *dgdWorkerRolloutReconciler) commitUnsupportedWorkerHashTransition(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	transition unsupportedWorkerHashTransition,
	isGrove bool,
) error {
	if !transition.needsCommit() {
		return nil
	}

	r.setCurrentWorkerHashes(dgd, transition.next)
	if err := r.Update(ctx, dgd); err != nil {
		return err
	}
	if !transition.hashChanged {
		return nil
	}

	log.FromContext(ctx).Info(
		"Worker spec change detected but rolling update not supported for this pathway",
		"isGrove", isGrove,
		"hasMultinode", dgd.HasAnyMultinodeComponent(),
	)
	if r.recorder != nil {
		r.recorder.Eventf(
			dgd,
			nil,
			corev1.EventTypeWarning,
			"RollingUpdateNotSupported",
			"Update",
			"%s",
			"Worker spec changed but custom rolling updates are not supported for Grove/multinode deployments",
		)
	}
	return nil
}

func (h workerGenerationHashes) empty() bool {
	return h.v1 == "" && h.v2 == ""
}

func (h workerGenerationHashes) v1Only() bool {
	return h.v1 != "" && h.v2 == ""
}

func (h workerGenerationHashes) contains(hash string) bool {
	if hash == "" {
		return false
	}
	return hash == h.v1 || hash == h.v2
}

func desiredWorkerHashes(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) (workerGenerationHashes, error) {
	v2Hash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	if err != nil {
		return workerGenerationHashes{}, fmt.Errorf("failed to compute v2 worker hash: %w", err)
	}

	// Preserve v1 as the opaque suffix of an existing worker generation.
	current := currentWorkerHashes(dgd)
	v1Hash := current.v1
	if v1Hash == consts.LegacyWorkerHash {
		v1Hash = v2Hash
	}

	return workerGenerationHashes{v1: v1Hash, v2: v2Hash}, nil
}

func (r *dgdWorkerRolloutReconciler) currentWorkerHashes(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) workerGenerationHashes {
	return currentWorkerHashes(dgd)
}

func currentWorkerHashes(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) workerGenerationHashes {
	return workerGenerationHashes{
		v1: currentWorkerHash(dgd),
		v2: currentWorkerHashV2(dgd),
	}
}

func currentWorkerHashesMatchDesired(current, desired workerGenerationHashes) bool {
	if current.empty() {
		return true
	}
	if current.v1 != "" {
		if current.v1 != desired.v1 {
			return false
		}
		return current.v2 == "" || current.v2 == desired.v2
	}
	return current.v2 == desired.v2
}

func workerHashForDCDGeneration(current, desired workerGenerationHashes) string {
	if current.v1 != "" {
		if current.v1 == desired.v1 {
			if current.v2 == "" || current.v2 == desired.v2 {
				return desired.v1
			}
			return desired.v2
		}
		return desired.v1
	}
	if current.v2 != "" {
		return desired.v2
	}
	return desired.v2
}

func workerHashesForCompletedGeneration(newWorkerHash string, desired workerGenerationHashes) workerGenerationHashes {
	if newWorkerHash == desired.v2 {
		return workerGenerationHashes{v2: desired.v2}
	}
	return desired
}

func (r *dgdWorkerRolloutReconciler) workerHashesForUnsupportedPathway(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	desired workerGenerationHashes,
) workerGenerationHashes {
	newWorkerHash := r.activeWorkerHashForDCDGeneration(dgd, desired)
	return workerHashesForCompletedGeneration(newWorkerHash, desired)
}

// shouldTriggerRollingUpdate compares desired worker hashes with the active
// generation recorded on the DGD.
//
// During v1/v2 compatibility a worker DCD is current if its worker-hash label
// matches either current-worker-hash (v1) or current-worker-hash-v2. This keeps
// the existing annotation/label meaning downgrade-safe while allowing the
// controller to record the v2 hash that will become primary later.
func (r *dgdWorkerRolloutReconciler) shouldTriggerRollingUpdate(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) (bool, error) {
	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return false, err
	}

	current := r.currentWorkerHashes(dgd)
	return !currentWorkerHashesMatchDesired(current, desired), nil
}

// initializeWorkerHashIfNeeded establishes the DGD's active worker generation.
// New DGDs store only the canonical v2 worker hash. DGDs created before
// managed rolling updates may already have worker DCDs without a hash label; in
// that case we label those DCDs with the legacy sentinel and let the normal
// rolling update path migrate from that sentinel to the desired compatibility hash.
func (r *dgdWorkerRolloutReconciler) initializeWorkerHashIfNeeded(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) error {
	logger := log.FromContext(ctx)

	if !r.currentWorkerHashes(dgd).empty() {
		return r.migrateCurrentWorkerHashIfNeeded(ctx, dgd)
	}

	// Check for legacy (pre-rolling-update) worker DCDs
	legacyDCDs, err := r.findLegacyWorkerDCDs(ctx, dgd)
	if err != nil {
		return fmt.Errorf("failed to check for legacy worker DCDs: %w", err)
	}

	if len(legacyDCDs) > 0 {
		logger.Info("Found legacy worker DCDs without hash label, initiating migration",
			"count", len(legacyDCDs))

		// Backfill hash label on legacy DCDs so they're manageable by the rolling update machinery
		for i := range legacyDCDs {
			dcd := &legacyDCDs[i]
			patch := client.MergeFrom(dcd.DeepCopy())
			if dcd.Labels == nil {
				dcd.Labels = make(map[string]string)
			}
			dcd.Labels[consts.KubeLabelDynamoWorkerHash] = consts.LegacyWorkerHash
			if err := r.Patch(ctx, dcd, patch); err != nil {
				return fmt.Errorf("failed to backfill hash label on legacy DCD %s: %w", dcd.Name, err)
			}
			logger.Info("Backfilled worker hash label on legacy DCD",
				"dcdName", dcd.Name, "hash", consts.LegacyWorkerHash)
		}

		// Set sentinel hash — next reconcile triggers a real rolling update from "legacy" -> computed hash
		r.setLegacyWorkerHash(dgd)
		if err := r.Update(ctx, dgd); err != nil {
			return fmt.Errorf("failed to set legacy worker hash: %w", err)
		}

		if r.recorder != nil {
			r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, "LegacyMigrationStarted", "Update",
				"Detected %d legacy worker DCDs, initiating rolling update migration", len(legacyDCDs))
		}
		return nil
	}

	// Normal first deploy — set the canonical v2 hash.
	hashes, err := desiredWorkerHashes(dgd)
	if err != nil {
		return err
	}
	r.setCurrentWorkerHashes(dgd, workerHashesForCompletedGeneration(hashes.v2, hashes))

	if err := r.Update(ctx, dgd); err != nil {
		return fmt.Errorf("failed to initialize worker hash: %w", err)
	}

	logger.Info("Initialized current worker hashes", "v1Hash", hashes.v1, "v2Hash", hashes.v2)

	return nil
}

// migrateCurrentWorkerHashIfNeeded fills in additive v2 worker-hash state while
// the v1 hash still represents the active worker generation.
func (r *dgdWorkerRolloutReconciler) migrateCurrentWorkerHashIfNeeded(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) error {
	logger := log.FromContext(ctx)

	current := r.currentWorkerHashes(dgd)
	if !current.v1Only() || current.v1 == consts.LegacyWorkerHash {
		return nil
	}

	// Keep the active v1 generation until its replacement rollout succeeds.
	if isRollingUpdateInProgress(&dgd.Status) || rollingUpdateFailed(dgd.Status.RollingUpdate) {
		return nil
	}

	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return err
	}

	// Record the current desired state as v2 without changing the active v1 suffix.
	next := workerGenerationHashes{v1: current.v1, v2: desired.v2}
	r.setCurrentWorkerHashes(dgd, next)
	if err := r.Update(ctx, dgd); err != nil {
		return fmt.Errorf("failed to migrate worker hash annotations: %w", err)
	}
	logger.Info("Migrated worker hash annotations",
		"v1Hash", next.v1,
		"v2Hash", next.v2)
	if r.recorder != nil {
		r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, "WorkerHashMigrated", "Update",
			"Recorded v2 worker hash annotation without rolling workers")
	}

	return nil
}

// activeWorkerHashForDCDGeneration returns the hash used for generated worker
// DCD names and worker-hash labels in this reconcile. Existing bridge generations
// keep their v1 identity until a worker change selects v2. Already v2-labeled
// generations preserve that value.
func (r *dgdWorkerRolloutReconciler) activeWorkerHashForDCDGeneration(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	desired workerGenerationHashes,
) string {
	return activeWorkerHashForDCDGeneration(dgd, desired)
}

func activeWorkerHashForDCDGeneration(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	desired workerGenerationHashes,
) string {
	return activeWorkerHashCandidates(dgd, desired)[0]
}

func activeWorkerHashCandidates(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	desired workerGenerationHashes,
) []string {
	current := currentWorkerHashes(dgd)
	candidates := make([]string, 0, 2)
	generated := workerHashForDCDGeneration(current, desired)

	// Keep tracking the canonical target of a v1-only rollout, including after timeout.
	if current.v1Only() && (isRollingUpdateInProgress(&dgd.Status) || rollingUpdateFailed(dgd.Status.RollingUpdate)) {
		generated = desired.v2
	}

	candidates = append(candidates, generated)
	if desired.v1 != "" && current.v1 == desired.v1 &&
		(current.v2 == "" || current.v2 == desired.v2) && desired.v1 != generated {
		candidates = append(candidates, desired.v1)
	}
	if current.contains(desired.v2) && desired.v2 != generated && desired.v2 != desired.v1 {
		candidates = append(candidates, desired.v2)
	}
	return candidates
}

// findLegacyWorkerDCDs returns worker DCDs owned by this DGD that lack the worker hash label.
// These are DCDs created by a pre-rolling-update operator version.
func (r *dgdWorkerRolloutReconciler) findLegacyWorkerDCDs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) ([]nvidiacomv1beta1.DynamoComponentDeployment, error) {
	// List all DCDs for this DGD
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	listOpts := []client.ListOption{
		client.InNamespace(dgd.Namespace),
		client.MatchingLabels{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		},
	}

	if err := r.List(ctx, dcdList, listOpts...); err != nil {
		return nil, fmt.Errorf("failed to list DCDs for DGD %s: %w", dgd.Name, err)
	}

	var legacyDCDs []nvidiacomv1beta1.DynamoComponentDeployment
	for _, dcd := range dcdList.Items {
		if !metav1.IsControlledBy(&dcd, dgd) {
			continue
		}
		if !dynamo.IsWorkerComponent(string(dcd.Spec.ComponentType)) {
			continue
		}
		// Legacy DCDs lack the worker hash label
		if dcd.Labels[consts.KubeLabelDynamoWorkerHash] == "" {
			legacyDCDs = append(legacyDCDs, dcd)
		}
	}

	return legacyDCDs, nil
}

func currentWorkerHash(dgd *nvidiacomv1beta1.DynamoGraphDeployment) string {
	if dgd.Annotations == nil {
		return ""
	}
	return dgd.Annotations[consts.AnnotationCurrentWorkerHash]
}

func currentWorkerHashV2(dgd *nvidiacomv1beta1.DynamoGraphDeployment) string {
	if dgd.Annotations == nil {
		return ""
	}
	return dgd.Annotations[consts.AnnotationCurrentWorkerHashV2]
}

// setCurrentWorkerHashes stores the active worker hashes for one generation.
// Empty fields are deleted, which is how v2-only generations intentionally drop
// the downgrade-compatible v1 annotation.
func (r *dgdWorkerRolloutReconciler) setCurrentWorkerHashes(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	hashes workerGenerationHashes,
) {
	if dgd.Annotations == nil {
		dgd.Annotations = make(map[string]string)
	}
	if hashes.v1 != "" {
		dgd.Annotations[consts.AnnotationCurrentWorkerHash] = hashes.v1
	} else {
		delete(dgd.Annotations, consts.AnnotationCurrentWorkerHash)
	}
	if hashes.v2 != "" {
		dgd.Annotations[consts.AnnotationCurrentWorkerHashV2] = hashes.v2
	} else {
		delete(dgd.Annotations, consts.AnnotationCurrentWorkerHashV2)
	}
}

// setLegacyWorkerHash marks pre-rolling-update worker DCDs as the active
// generation so the next reconcile can migrate them with the normal rolling
// update lifecycle.
func (r *dgdWorkerRolloutReconciler) setLegacyWorkerHash(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) {
	if dgd.Annotations == nil {
		dgd.Annotations = make(map[string]string)
	}
	dgd.Annotations[consts.AnnotationCurrentWorkerHash] = consts.LegacyWorkerHash
	delete(dgd.Annotations, consts.AnnotationCurrentWorkerHashV2)
}

// getOrCreateRollingUpdateStatus returns the existing rolling update status or creates a new one.
func (r *dgdWorkerRolloutReconciler) getOrCreateRollingUpdateStatus(
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
) *nvidiacomv1beta1.RollingUpdateStatus {
	if status.RollingUpdate == nil {
		status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
			Phase: nvidiacomv1beta1.RollingUpdatePhaseNone,
		}
	}
	return status.RollingUpdate
}

// isRollingUpdateInProgress returns true if a rolling update is currently active.
func isRollingUpdateInProgress(
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
) bool {
	if status.RollingUpdate == nil {
		return false
	}
	phase := status.RollingUpdate.Phase
	return phase == nvidiacomv1beta1.RollingUpdatePhasePending ||
		phase == nvidiacomv1beta1.RollingUpdatePhaseInProgress
}

// reconcileRollingUpdate advances the rollout and schedules its deadline. dgd and status must be non-nil.
func (r *dgdWorkerRolloutReconciler) reconcileRollingUpdate(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
) (time.Duration, error) {
	logger := log.FromContext(ctx)

	// Use one clock reading and ignore malformed annotations on objects that bypassed admission.
	now := r.now()
	deadline, _, err := dynamo.ResolveRollingUpdateProgressDeadline(dgd)
	if err != nil {
		logger.Error(err, "Ignoring invalid rolling update progress deadline annotation", "annotation", consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds)
	}

	// Resolve the generated target independently of the active worker generation.
	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(status)
	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return 0, err
	}
	newWorkerHash := r.activeWorkerHashForDCDGeneration(dgd, desired)
	current := r.currentWorkerHashes(dgd)

	logger.Info("Reconciling rolling update",
		"phase", rollingUpdateStatus.Phase,
		"currentV1WorkerHash", current.v1,
		"currentV2WorkerHash", current.v2,
		"newWorkerHash", newWorkerHash,
		"desiredV1WorkerHash", desired.v1,
		"desiredV2WorkerHash", desired.v2)

	if rollingUpdateStatus.Phase == nvidiacomv1beta1.RollingUpdatePhaseCompleted && !current.contains(newWorkerHash) {
		// Target generation is ahead of current: drain old DCDs before projecting.
		newInfo, err := r.getWorkerInfoForWorkerHash(ctx, dgd, newWorkerHash)
		oldInfo, oldErr := r.getOldWorkerInfo(ctx, dgd, newWorkerHash)
		if err == nil && oldErr == nil && workerGenerationComplete(dgd, oldInfo, newInfo) {
			logger.Info("Resuming rolling update from observed target generation",
				"currentV1WorkerHash", current.v1,
				"currentV2WorkerHash", current.v2,
				"newHash", newWorkerHash)
			rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseInProgress
			rollingUpdateStatus.EndTime = nil
			if deadline > 0 || rollingUpdateStatus.StartTime == nil {
				rollingUpdateStatus.StartTime = &metav1.Time{Time: now}
			}
		}
		if rollingUpdateStatus.Phase == nvidiacomv1beta1.RollingUpdatePhaseCompleted {
			// New spec change: reset to start a proper rolling update cycle with surge/drain.
			logger.Info("New worker spec change detected, starting new rolling update cycle",
				"currentV1WorkerHash", current.v1,
				"currentV2WorkerHash", current.v2,
				"newHash", newWorkerHash,
				"previousPhase", rollingUpdateStatus.Phase)
			rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseNone
			rollingUpdateStatus.StartTime = nil
			rollingUpdateStatus.EndTime = nil
			rollingUpdateStatus.UpdatedComponents = nil
		}
	}

	// Only a different tracked worker generation resets the clock of an active attempt.
	target, start := trackedRollingUpdateAttempt(status)
	if isRollingUpdateInProgress(status) {
		if deadline > 0 && target != "" && target != newWorkerHash {
			r.startRollingUpdate(ctx, dgd, rollingUpdateStatus, newWorkerHash, now)
			setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, now, deadline)
			return rollingUpdateDeadlineRequeue(now, now, deadline), nil
		}
		setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, start, deadline)
	}

	// Initial transitions still proceed, even when the next deadline check is already due.
	switch rollingUpdateStatus.Phase {
	case nvidiacomv1beta1.RollingUpdatePhaseNone:
		// Persist tracking from the first pass so a target change while Pending gets a fresh clock.
		r.startRollingUpdate(ctx, dgd, rollingUpdateStatus, newWorkerHash, now)
		setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, now, deadline)
		return rollingUpdateDeadlineRequeue(now, now, deadline), nil

	case nvidiacomv1beta1.RollingUpdatePhasePending:
		rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseInProgress
		return rollingUpdateDeadlineRequeue(start, now, deadline), nil

	case nvidiacomv1beta1.RollingUpdatePhaseInProgress:
		return r.continueRollingUpdate(ctx, dgd, status, newWorkerHash, now, deadline)

	case nvidiacomv1beta1.RollingUpdatePhaseFailed:
		return r.reconcileFailedRollingUpdate(ctx, dgd, status, current, newWorkerHash, now, deadline)

	case nvidiacomv1beta1.RollingUpdatePhaseCompleted:
		// Completed rollouts carry no deadline condition.
		meta.RemoveStatusCondition(&status.Conditions, rollingUpdateDeadlineExceededCondition)
		logger.Info("Rolling update already completed")
	}

	return 0, nil
}

// trackedRollingUpdateAttempt returns the worker hash and precise start from a non-nil status.
// An empty hash or zero start means that value was not recorded.
func trackedRollingUpdateAttempt(status *nvidiacomv1beta1.DynamoGraphDeploymentStatus) (string, time.Time) {
	// Older attempts only have the whole-second start in rollout status.
	var start time.Time
	if status.RollingUpdate != nil && status.RollingUpdate.StartTime != nil {
		start = status.RollingUpdate.StartTime.Time
	}
	condition := meta.FindStatusCondition(status.Conditions, rollingUpdateDeadlineExceededCondition)
	if condition == nil {
		return "", start
	}

	// The condition preserves precision that metav1.Time loses during serialization.
	message, timestamp, _ := strings.Cut(condition.Message, rollingUpdateStartTimeSeparator)
	for _, format := range []string{rollingUpdateTrackingMessage, rollingUpdateDeadlineExceededMessage} {
		prefix, suffix, _ := strings.Cut(format, "%s")
		hash, matches := strings.CutPrefix(message, prefix)
		if !matches {
			continue
		}
		if hash, matches = strings.CutSuffix(hash, suffix); matches && hash != "" {
			if preciseStart, err := time.Parse(time.RFC3339Nano, timestamp); err == nil {
				start = preciseStart
			}
			return hash, start
		}
	}
	return "", start
}

// setRollingUpdateTargetTracking records an active target or clears tracking for an untimed attempt.
// dgd and status must be non-nil.
func setRollingUpdateTargetTracking(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
	newWorkerHash string,
	now, start time.Time,
	deadline time.Duration,
) {
	// Untimed rollouts do not carry this condition.
	if deadline == 0 {
		meta.RemoveStatusCondition(&status.Conditions, rollingUpdateDeadlineExceededCondition)
		return
	}

	// Record the target without changing the attempt's start time.
	message := fmt.Sprintf(rollingUpdateTrackingMessage, newWorkerHash)
	if !start.IsZero() {
		message += rollingUpdateStartTimeSeparator + start.UTC().Format(time.RFC3339Nano)
	}
	meta.SetStatusCondition(&status.Conditions, metav1.Condition{
		Type:               rollingUpdateDeadlineExceededCondition,
		Status:             metav1.ConditionFalse,
		ObservedGeneration: dgd.Generation,
		LastTransitionTime: metav1.NewTime(now),
		Reason:             "rolling_update_in_progress",
		Message:            message,
	})
}

// rollingUpdateDeadlineRequeue schedules the next deadline check when a start time is known.
func rollingUpdateDeadlineRequeue(start, now time.Time, deadline time.Duration) time.Duration {
	// An elapsed deadline still needs a positive requeue to wake the controller.
	if deadline == 0 || start.IsZero() {
		return 0
	}
	return max(time.Nanosecond, start.Add(deadline).Sub(now))
}

// startRollingUpdate initializes a fresh attempt. dgd and rollingUpdateStatus must be non-nil.
func (r *dgdWorkerRolloutReconciler) startRollingUpdate(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rollingUpdateStatus *nvidiacomv1beta1.RollingUpdateStatus,
	newWorkerHash string,
	now time.Time,
) {
	// Record the attempt and leave the active worker generation unchanged.
	current := r.currentWorkerHashes(dgd)
	log.FromContext(ctx).Info("Starting rolling update",
		"currentV1Hash", current.v1,
		"currentV2Hash", current.v2,
		"newHash", newWorkerHash)

	// A fresh attempt carries no progress or end time from the previous target.
	rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhasePending
	rollingUpdateStatus.StartTime = &metav1.Time{Time: now}
	rollingUpdateStatus.EndTime = nil
	rollingUpdateStatus.UpdatedComponents = nil
}

// reconcileFailedRollingUpdate distinguishes a new target from the persisted failed generation.
// dgd, status, and status.RollingUpdate must be non-nil.
func (r *dgdWorkerRolloutReconciler) reconcileFailedRollingUpdate(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
	current workerGenerationHashes,
	newWorkerHash string,
	now time.Time,
	deadline time.Duration,
) (time.Duration, error) {
	// Observe recovery without restarting an unchanged or unrecorded target.
	if target, _ := trackedRollingUpdateAttempt(status); target == "" || target == newWorkerHash {
		return r.continueRollingUpdate(ctx, dgd, status, newWorkerHash, now, deadline)
	}

	// A revert restores the active generation and drains any abandoned replacements.
	rollingUpdateStatus := status.RollingUpdate
	if current.contains(newWorkerHash) {
		oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
		if err != nil {
			return 0, err
		}

		// Finalize immediately if nothing remains from the abandoned attempt.
		if len(oldDCDs) == 0 {
			if err := r.completeRollingUpdate(ctx, dgd, status, newWorkerHash); err != nil {
				return 0, err
			}
			if status.RollingUpdate.Phase == nvidiacomv1beta1.RollingUpdatePhaseCompleted {
				meta.RemoveStatusCondition(&status.Conditions, rollingUpdateDeadlineExceededCondition)
			}
			return 0, nil
		}

		// Give the reverted generation its own drain window.
		rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseInProgress
		rollingUpdateStatus.StartTime = &metav1.Time{Time: now}
		rollingUpdateStatus.EndTime = nil
		rollingUpdateStatus.UpdatedComponents = nil
		setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, now, deadline)
		return r.continueRollingUpdate(ctx, dgd, status, newWorkerHash, now, deadline)
	}

	// A different generation gets a fresh attempt, even if a previous rollout created its DCDs.
	r.startRollingUpdate(ctx, dgd, rollingUpdateStatus, newWorkerHash, now)
	setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, now, deadline)
	return rollingUpdateDeadlineRequeue(now, now, deadline), nil
}

// continueRollingUpdate reconciles progress for an attempted target. dgd and status must be non-nil.
func (r *dgdWorkerRolloutReconciler) continueRollingUpdate(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
	newWorkerHash string,
	now time.Time,
	deadline time.Duration,
) (time.Duration, error) {
	logger := log.FromContext(ctx)

	newInfo, err := r.getWorkerInfoForWorkerHash(ctx, dgd, newWorkerHash)
	if err != nil {
		if deadline > 0 {
			return 0, err
		}
		logger.Error(err, "Failed to get new worker hash status")
		newInfo = &dynamoNamespaceWorkerInfo{}
	}

	oldInfo, err := r.getOldWorkerInfo(ctx, dgd, newWorkerHash)
	if err != nil {
		if deadline > 0 {
			return 0, err
		}
		logger.Error(err, "Failed to get old worker info")
		oldInfo = &dynamoNamespaceWorkerInfo{}
	}

	logger.Info("Rolling update progress",
		"oldReadyWorkers", oldInfo.TotalReadyWorkers(),
		"newReadyWorkers", newInfo.TotalReadyWorkers(),
		"desiredReplicas", r.getDesiredWorkerReplicas(dgd),
		"newWorkerHash", newWorkerHash)

	// Convergence takes precedence over expiration, including after a failure.
	updatedComponents, totalWorkerComponents := completedWorkerComponents(dgd, oldInfo, newInfo)
	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(status)
	rollingUpdateStatus.UpdatedComponents = updatedComponents

	// Preserve the existing untimed cleanup when the spec no longer declares workers.
	allWorkersUpdated := totalWorkerComponents > 0 && len(updatedComponents) == totalWorkerComponents
	if totalWorkerComponents == 0 && deadline > 0 {
		// A timed removal-only rollout converges when its old DCDs are drained, not when replacements are ready.
		oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
		if err != nil {
			return 0, err
		}
		allWorkersUpdated, err = r.oldWorkerDCDsDrained(ctx, dgd, oldDCDs)
		if err != nil {
			return 0, err
		}
	}

	// Cleanup is part of the timed attempt until the old DCDs are gone.
	if allWorkersUpdated || (deadline == 0 && totalWorkerComponents == 0) {
		if err := r.completeRollingUpdate(ctx, dgd, status, newWorkerHash); err != nil {
			return 0, err
		}
		if status.RollingUpdate.Phase == nvidiacomv1beta1.RollingUpdatePhaseCompleted {
			meta.RemoveStatusCondition(&status.Conditions, rollingUpdateDeadlineExceededCondition)
			return 0, nil
		}
	}

	// Fully ready replacements can resume draining old DCDs even when none of the old replicas are ready.
	if rollingUpdateFailed(rollingUpdateStatus) && totalWorkerComponents > 0 && replacementsReady(dgd, newInfo) {
		unscaled, err := r.hasUnscaledOldWorkerDCDs(ctx, dgd, newWorkerHash)
		if err != nil {
			if deadline > 0 {
				return 0, err
			}
			logger.Error(err, "Failed to check old worker replicas for rollout recovery")
		}

		// Grant a fresh drain window only if old replicas are still requested.
		if unscaled {
			rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseInProgress
			rollingUpdateStatus.StartTime = &metav1.Time{Time: now}
			rollingUpdateStatus.EndTime = nil
			setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, now, deadline)
			return rollingUpdateDeadlineRequeue(now, now, deadline), nil
		}
	}

	// On expiry, preserve the original failure time on subsequent reconciles.
	_, start := trackedRollingUpdateAttempt(status)
	if deadline > 0 && !start.IsZero() && !now.Before(start.Add(deadline)) {
		if !rollingUpdateFailed(rollingUpdateStatus) {
			rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseFailed
			rollingUpdateStatus.EndTime = &metav1.Time{Time: now}
		}

		// Flip tracking to failure, or adopt an older attempt that has no record yet.
		meta.SetStatusCondition(&status.Conditions, metav1.Condition{
			Type:               rollingUpdateDeadlineExceededCondition,
			Status:             metav1.ConditionTrue,
			ObservedGeneration: dgd.Generation,
			LastTransitionTime: ptr.Deref(rollingUpdateStatus.EndTime, metav1.NewTime(now)),
			Reason:             string(reasonRollingUpdateDeadlineExceeded),
			Message: fmt.Sprintf(rollingUpdateDeadlineExceededMessage, newWorkerHash) +
				rollingUpdateStartTimeSeparator + start.UTC().Format(time.RFC3339Nano),
		})
		return 0, nil
	}

	// Removing or extending the deadline lets a failed target resume without resetting its start time.
	if rollingUpdateFailed(rollingUpdateStatus) {
		rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseInProgress
		rollingUpdateStatus.EndTime = nil
		setRollingUpdateTargetTracking(dgd, status, newWorkerHash, now, start, deadline)
	}
	return rollingUpdateDeadlineRequeue(start, now, deadline), nil
}

// replacementsReady reports whether all worker components with nonzero desired replicas are ready.
// dgd and newInfo must be non-nil.
func replacementsReady(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newInfo *dynamoNamespaceWorkerInfo) bool {
	// A worker scaled to zero does not need a replacement to serve.
	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		desired := ptr.Deref(spec.Replicas, 1)
		if desired == 0 || !dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			continue
		}

		// Every other worker role must be at full desired capacity before draining resumes.
		newComponent := newInfo.components[spec.ComponentName]
		if newComponent == nil || newComponent.readyReplicas < desired {
			return false
		}
	}
	return true
}

// hasUnscaledOldWorkerDCDs reports whether any old DCD still requests replicas. dgd must be non-nil.
func (r *dgdWorkerRolloutReconciler) hasUnscaledOldWorkerDCDs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	newWorkerHash string,
) (bool, error) {
	// Check declared replicas rather than stale readiness during scale-down.
	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return false, fmt.Errorf("list old worker DCDs before resuming drain: %w", err)
	}
	return slices.ContainsFunc(oldDCDs, func(dcd nvidiacomv1beta1.DynamoComponentDeployment) bool {
		return ptr.Deref(dcd.Spec.Replicas, 1) > 0
	}), nil
}

func completedWorkerComponents(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	oldInfo *dynamoNamespaceWorkerInfo,
	newInfo *dynamoNamespaceWorkerInfo,
) ([]string, int) {
	if oldInfo == nil {
		oldInfo = &dynamoNamespaceWorkerInfo{}
	}
	if newInfo == nil {
		newInfo = &dynamoNamespaceWorkerInfo{}
	}

	var updatedComponents []string
	totalWorkerComponents := 0
	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		componentName := spec.ComponentName
		if !dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			continue
		}
		totalWorkerComponents++

		desired := int32(1)
		if spec.Replicas != nil {
			desired = *spec.Replicas
		}

		newComponent := newInfo.components[componentName]
		oldComponent := oldInfo.components[componentName]

		newReady := newComponent != nil && newComponent.readyReplicas >= desired
		oldGone := oldComponent == nil || oldComponent.readyReplicas == 0

		if newReady && oldGone {
			updatedComponents = append(updatedComponents, componentName)
		}
	}
	sort.Strings(updatedComponents)
	return updatedComponents, totalWorkerComponents
}

func workerGenerationComplete(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	oldInfo *dynamoNamespaceWorkerInfo,
	newInfo *dynamoNamespaceWorkerInfo,
) bool {
	updatedComponents, totalWorkerComponents := completedWorkerComponents(dgd, oldInfo, newInfo)
	return totalWorkerComponents > 0 && len(updatedComponents) == totalWorkerComponents
}

// completeRollingUpdate drains and deletes old DCDs once the target is ready,
// then records completion after the deletes disappear from the cache. dgd and status must be non-nil.
func (r *dgdWorkerRolloutReconciler) completeRollingUpdate(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	status *nvidiacomv1beta1.DynamoGraphDeploymentStatus,
	newWorkerHash string,
) error {
	logger := log.FromContext(ctx)

	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return fmt.Errorf("list old worker DCDs before completion: %w", err)
	}
	if len(oldDCDs) > 0 {
		drained, err := r.oldWorkerDCDsDrained(ctx, dgd, oldDCDs)
		if err != nil {
			return fmt.Errorf("check old worker drain before deletion: %w", err)
		}
		if !drained {
			logger.V(1).Info("Waiting for old worker DCDs to drain before deletion",
				"oldWorkerDCDs", len(oldDCDs),
				"newWorkerHash", newWorkerHash)
			return nil
		}

		if err := r.deleteWorkerDCDs(ctx, oldDCDs); err != nil {
			return fmt.Errorf("delete drained old worker DCDs: %w", err)
		}
		logger.Info("Deleted drained old worker DCDs; waiting for cache observation before completion",
			"oldWorkerDCDs", len(oldDCDs),
			"newWorkerHash", newWorkerHash)
		return nil
	}

	desired, err := desiredWorkerHashes(dgd)
	if err != nil {
		return err
	}

	r.setCurrentWorkerHashes(dgd, workerHashesForCompletedGeneration(newWorkerHash, desired))
	if err := r.Update(ctx, dgd); err != nil {
		return fmt.Errorf("failed to update current worker hash: %w", err)
	}

	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(status)
	rollingUpdateStatus.Phase = nvidiacomv1beta1.RollingUpdatePhaseCompleted
	rollingUpdateStatus.EndTime = &metav1.Time{Time: r.now()}

	// Mark all worker components as updated.
	var allWorkerComponents []string
	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		componentName := spec.ComponentName
		if dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			allWorkerComponents = append(allWorkerComponents, componentName)
		}
	}
	sort.Strings(allWorkerComponents)
	rollingUpdateStatus.UpdatedComponents = allWorkerComponents

	logger.Info("Rolling update finalized", "newWorkerHash", newWorkerHash)

	return nil
}

func (r *dgdWorkerRolloutReconciler) oldWorkerDCDsDrained(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	oldDCDs []nvidiacomv1beta1.DynamoComponentDeployment,
) (bool, error) {
	byComponent := make(map[string][]*nvidiacomv1beta1.DynamoComponentDeployment)
	for i := range oldDCDs {
		componentName := dynamo.GetDCDComponentName(&oldDCDs[i])
		byComponent[componentName] = append(byComponent[componentName], &oldDCDs[i])
	}
	for componentName, dcds := range byComponent {
		drained, err := r.oldWorkerComponentDrained(ctx, dgd, componentName, dcds)
		if err != nil || !drained {
			return drained, err
		}
	}
	return true, nil
}

// dcdComponentState holds replica signals extracted from a DCD's Spec and Status.
type dcdComponentState struct {
	Spec      int32 `json:"spec"`      // DCD Spec.Replicas (declared intent)
	Available int32 `json:"available"` // AvailableReplicas, or ReadyReplicas when availability is not reported
	Actual    int32 `json:"actual"`    // Status.Component.Replicas (non-terminated pods, excludes Terminating)
}

// dcdComponentStateFromDCD extracts replica signals from a non-nil DCD.
func dcdComponentStateFromDCD(dcd *nvidiacomv1beta1.DynamoComponentDeployment) dcdComponentState {
	s := dcdComponentState{Spec: 1}
	if dcd.Spec.Replicas != nil {
		s.Spec = *dcd.Spec.Replicas
	}
	if dcd.Status.Component != nil {
		s.Actual = dcd.Status.Component.Replicas
		if dcd.Status.Component.AvailableReplicas != nil {
			s.Available = *dcd.Status.Component.AvailableReplicas
		} else if dcd.Status.Component.ReadyReplicas != nil {
			// LWS only reports readiness; an explicit availability count, including zero, wins.
			s.Available = *dcd.Status.Component.ReadyReplicas
		}
	}
	return s
}

// workerComponentInfo holds ready replica count for a worker component.
type workerComponentInfo struct {
	readyReplicas int32
}

// dynamoNamespaceWorkerInfo holds aggregated worker status for a single dynamo namespace.
type dynamoNamespaceWorkerInfo struct {
	// totalReadyWorkers is the sum of ready replicas across all worker components.
	totalReadyWorkers int32
	// components contains per-component status (e.g., "prefill", "decode", "worker").
	components map[string]*workerComponentInfo
}

func (s *dynamoNamespaceWorkerInfo) TotalReadyWorkers() int32 {
	return s.totalReadyWorkers
}

// getWorkerInfoForWorkerHash queries DCDs for a specific worker hash and returns
// aggregated worker info.
func (r *dgdWorkerRolloutReconciler) getWorkerInfoForWorkerHash(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	workerHash string,
) (*dynamoNamespaceWorkerInfo, error) {
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	listOpts := []client.ListOption{
		client.InNamespace(dgd.Namespace),
		client.MatchingLabels{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			consts.KubeLabelDynamoWorkerHash:          workerHash,
		},
	}

	if err := r.List(ctx, dcdList, listOpts...); err != nil {
		return nil, fmt.Errorf("failed to list DCDs: %w", err)
	}

	status := &dynamoNamespaceWorkerInfo{
		components: make(map[string]*workerComponentInfo),
	}

	for _, dcd := range dcdList.Items {
		if !metav1.IsControlledBy(&dcd, dgd) || dcd.DeletionTimestamp != nil {
			continue
		}
		if !dynamo.IsWorkerComponent(string(dcd.Spec.ComponentType)) {
			continue
		}
		componentName := dynamo.GetDCDComponentName(&dcd)

		// Add ready replicas
		readyReplicas := int32(0)
		if dcd.Status.Component != nil && dcd.Status.Component.ReadyReplicas != nil {
			readyReplicas = *dcd.Status.Component.ReadyReplicas
		}

		status.components[componentName] = &workerComponentInfo{
			readyReplicas: readyReplicas,
		}

		status.totalReadyWorkers += readyReplicas
	}

	return status, nil
}

// getOldWorkerInfo aggregates ready replicas across ALL non-current worker DCDs.
func (r *dgdWorkerRolloutReconciler) getOldWorkerInfo(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	newWorkerHash string,
) (*dynamoNamespaceWorkerInfo, error) {
	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return nil, fmt.Errorf("failed to list non-current worker DCDs: %w", err)
	}

	status := &dynamoNamespaceWorkerInfo{
		components: make(map[string]*workerComponentInfo),
	}

	for _, dcd := range oldDCDs {
		componentName := dynamo.GetDCDComponentName(&dcd)
		readyReplicas := int32(0)
		if dcd.Status.Component != nil && dcd.Status.Component.ReadyReplicas != nil {
			readyReplicas = *dcd.Status.Component.ReadyReplicas
		}

		if existing, ok := status.components[componentName]; ok {
			existing.readyReplicas += readyReplicas
		} else {
			status.components[componentName] = &workerComponentInfo{
				readyReplicas: readyReplicas,
			}
		}

		status.totalReadyWorkers += readyReplicas
	}

	return status, nil
}

// getOldWorkerDCDsByComponent returns old DCDs grouped by component and per-component state
// aggregated across all old generations.
func (r *dgdWorkerRolloutReconciler) getOldWorkerDCDsByComponent(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	newWorkerHash string,
) (map[string][]*nvidiacomv1beta1.DynamoComponentDeployment, map[string]dcdComponentState, error) {
	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return nil, nil, err
	}

	dcdsByComponent := make(map[string][]*nvidiacomv1beta1.DynamoComponentDeployment)
	states := make(map[string]dcdComponentState)
	for i := range oldDCDs {
		componentName := dynamo.GetDCDComponentName(&oldDCDs[i])
		dcdsByComponent[componentName] = append(dcdsByComponent[componentName], &oldDCDs[i])
		s := dcdComponentStateFromDCD(&oldDCDs[i])
		agg := states[componentName]
		agg.Spec += s.Spec
		agg.Available += s.Available
		agg.Actual += s.Actual
		states[componentName] = agg
	}

	return dcdsByComponent, states, nil
}

// oldWorkerDCDsAtZero reports whether every old DCD has observed its desired
// scale-to-zero state and reports no non-terminated replicas. This is the
// controller-status half of the Recreate barrier. Callers must also inspect
// the old workload pods because Deployment status excludes terminating pods.
func oldWorkerDCDsAtZero(dcds []*nvidiacomv1beta1.DynamoComponentDeployment) bool {
	for _, dcd := range dcds {
		if dcd == nil || dcd.Spec.Replicas == nil || *dcd.Spec.Replicas != 0 {
			return false
		}

		// Deletion can advance generation after the drain was observed, but the
		// DCD controller only finalizes deleting objects and cannot acknowledge it.
		if dcd.DeletionTimestamp.IsZero() && dcd.Status.ObservedGeneration < dcd.Generation {
			return false
		}

		if dcd.Status.Component == nil || dcd.Status.Component.Replicas != 0 {
			return false
		}
	}
	return true
}

// oldWorkerPodsTerminated reports whether every pod belonging to an old DCD
// is in a terminal phase. A deletion timestamp does not make a pod terminal:
// Pending, Running, and Unknown pods continue to block cleanup until they
// reach Failed or Succeeded, or disappear from the informer cache.
// Pods must already be scoped to the same DGD component as the old DCDs.
func oldWorkerPodsTerminated(dcds []*nvidiacomv1beta1.DynamoComponentDeployment, pods []corev1.Pod) bool {
	// Native LWS pods omit the DCD selector, so retain both generation identities.
	oldDCDNames := make(map[string]struct{}, len(dcds))
	oldWorkerHashes := make(map[string]struct{}, len(dcds))
	for _, dcd := range dcds {
		if dcd == nil {
			continue
		}
		if dcd.Name != "" {
			oldDCDNames[dcd.Name] = struct{}{}
		}
		if workerHash := dcd.Labels[consts.KubeLabelDynamoWorkerHash]; workerHash != "" {
			oldWorkerHashes[workerHash] = struct{}{}
		}
	}

	// Wait for serving pods; checkpoint captures can share the hash without being workers.
	for i := range pods {
		pod := &pods[i]
		_, oldSelector := oldDCDNames[pod.Labels[consts.KubeLabelDynamoSelector]]
		_, oldHash := oldWorkerHashes[pod.Labels[consts.KubeLabelDynamoWorkerHash]]
		if !oldSelector && !(oldHash && isDGDManagedWorkerPod(pod)) {
			continue
		}
		if !isTerminalPhase(pod.Status.Phase) {
			return false
		}
	}
	return true
}

// oldWorkerComponentDrained reports whether componentName's old worker DCDs
// are at zero replicas and all their Pods are terminal.
func (r *dgdWorkerRolloutReconciler) oldWorkerComponentDrained(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	componentName string,
	oldDCDs []*nvidiacomv1beta1.DynamoComponentDeployment,
) (bool, error) {
	if !oldWorkerDCDsAtZero(oldDCDs) {
		return false, nil
	}
	pods, err := podcontroller.ListComponentPods(ctx, r, dgd.Namespace, dgd.Name, componentName)
	if err != nil {
		return false, err
	}
	return oldWorkerPodsTerminated(oldDCDs, pods), nil
}

// getDesiredWorkerReplicas returns the total desired replicas across all worker components.
func (r *dgdWorkerRolloutReconciler) getDesiredWorkerReplicas(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) int32 {
	var total int32
	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		if dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			if spec.Replicas != nil {
				total += *spec.Replicas
			} else {
				total += 1 // Default to 1 if not specified
			}
		}
	}
	return total
}

type oldWorkerReplicaPlan struct {
	name      string
	createdAt metav1.Time
	spec      int32 // declared intent for this DCD
	target    int32 // desired replica count for this DCD
	retained  bool  // this hash is kept serving or able to recover after a pod outage
}

func allocateOldWorkerDCDReplicas(
	dcds []*nvidiacomv1beta1.DynamoComponentDeployment,
	oldTarget int32,
	retainedOldHashes map[string]bool,
) map[string]int32 {
	plans := buildOldWorkerReplicaPlans(dcds, retainedOldHashes)
	var assignedTarget int32
	for i := range plans {
		assignedTarget += plans[i].target
	}

	// Remove surplus targets while retiring other hashes before retained hashes.
	if assignedTarget > oldTarget {
		removeAvailableReplicasOldestFirst(plans, assignedTarget-oldTarget)
		// Fill any remaining target from the newest declared replicas.
	} else if assignedTarget < oldTarget {
		addUnavailableReplicasNewestFirst(plans, oldTarget-assignedTarget)
	}

	return replicaTargetsByDCDName(plans)
}

// buildOldWorkerReplicaPlans starts with available replicas and reserves one per retained hash.
// Each DCD in dcds must be non-nil.
func buildOldWorkerReplicaPlans(
	dcds []*nvidiacomv1beta1.DynamoComponentDeployment,
	retainedOldHashes map[string]bool,
) []oldWorkerReplicaPlan {
	plans := make([]oldWorkerReplicaPlan, 0, len(dcds))

	for _, dcd := range dcds {
		state := dcdComponentStateFromDCD(dcd)
		retained := retainedOldHashes[dynamo.GetDCDEffectiveWorkerHash(dcd)]
		target := min(state.Spec, state.Available)
		if retained {
			// Keep a restarting role deployed so the retained hash can recover.
			target = max(target, min(state.Spec, int32(1)))
		}

		plans = append(plans, oldWorkerReplicaPlan{
			name:      dcd.Name,
			createdAt: dcd.CreationTimestamp,
			spec:      state.Spec,
			target:    target,
			retained:  retained,
		})
	}

	return plans
}

func removeAvailableReplicasOldestFirst(plans []oldWorkerReplicaPlan, replicasToRemove int32) {
	// Retire other hashes before taking replicas from a hash kept serving or recovering.
	sort.Slice(plans, func(i, j int) bool {
		if plans[i].retained != plans[j].retained {
			return !plans[i].retained
		}
		if plans[i].createdAt.Time.Equal(plans[j].createdAt.Time) {
			return plans[i].name < plans[j].name
		}
		return plans[i].createdAt.Time.Before(plans[j].createdAt.Time)
	})

	for i := range plans {
		if replicasToRemove <= 0 {
			break
		}
		removed := min(plans[i].target, replicasToRemove)
		plans[i].target -= removed
		replicasToRemove -= removed
	}
}

func addUnavailableReplicasNewestFirst(plans []oldWorkerReplicaPlan, replicasToAdd int32) {
	sort.Slice(plans, func(i, j int) bool {
		if plans[i].createdAt.Time.Equal(plans[j].createdAt.Time) {
			return plans[i].name < plans[j].name
		}
		return plans[i].createdAt.Time.After(plans[j].createdAt.Time)
	})

	for i := range plans {
		if replicasToAdd <= 0 {
			break
		}
		unavailable := plans[i].spec - plans[i].target
		added := min(unavailable, replicasToAdd)
		plans[i].target += added
		replicasToAdd -= added
	}
}

func replicaTargetsByDCDName(plans []oldWorkerReplicaPlan) map[string]int32 {
	targets := make(map[string]int32, len(plans))
	for i := range plans {
		targets[plans[i].name] = plans[i].target
	}
	return targets
}

// scaleOldWorkerDCDs patches the replicas field on old worker DCDs during a rolling update.
// When multiple old generations exist for the same component, unavailable replicas are removed
// before reducing old generations that are still serving traffic.
func (r *dgdWorkerRolloutReconciler) scaleOldWorkerDCDs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rollingUpdateCtx dynamo.RollingUpdateContext,
) error {
	logger := log.FromContext(ctx)

	if !rollingUpdateCtx.InProgress() {
		return nil
	}

	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, rollingUpdateCtx.NewWorkerHash)
	if err != nil {
		return fmt.Errorf("failed to list old worker DCDs: %w", err)
	}

	for i := range oldDCDs {
		dcd := &oldDCDs[i]
		componentName := dynamo.GetDCDComponentName(dcd)
		if _, ok := rollingUpdateCtx.OldWorkerReplicaTargetsByComponent[componentName]; !ok {
			continue
		}

		desiredReplicas, ok := rollingUpdateCtx.OldWorkerReplicaTargetsByDCD[dcd.Name]
		if !ok {
			return fmt.Errorf("missing old worker DCD replica target for %s", dcd.Name)
		}

		currentReplicas := int32(1)
		if dcd.Spec.Replicas != nil {
			currentReplicas = *dcd.Spec.Replicas
		}

		if currentReplicas == desiredReplicas {
			logger.V(1).Info("Old worker DCD replicas already at desired value",
				"dcdName", dcd.Name, "replicas", desiredReplicas)
			continue
		}

		patch := client.MergeFrom(dcd.DeepCopy())
		dcd.Spec.Replicas = &desiredReplicas

		if err := r.Patch(ctx, dcd, patch); err != nil {
			return fmt.Errorf("failed to patch old worker DCD %s replicas: %w", dcd.Name, err)
		}

		logger.Info("Scaled old worker DCD",
			"dcdName", dcd.Name,
			"component", componentName,
			"oldReplicas", currentReplicas,
			"newReplicas", desiredReplicas)
	}

	return nil
}

// listOldWorkerDCDs returns all worker DCDs for this DGD whose worker hash label
// does NOT match the given newWorkerHash. This captures all old generations (including legacy).
func (r *dgdWorkerRolloutReconciler) listOldWorkerDCDs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	newWorkerHash string,
) ([]nvidiacomv1beta1.DynamoComponentDeployment, error) {
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	listOpts := []client.ListOption{
		client.InNamespace(dgd.Namespace),
		client.MatchingLabels{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		},
	}

	if err := r.List(ctx, dcdList, listOpts...); err != nil {
		return nil, err
	}

	var workers []nvidiacomv1beta1.DynamoComponentDeployment
	for _, dcd := range dcdList.Items {
		if !metav1.IsControlledBy(&dcd, dgd) {
			continue
		}
		if !dynamo.IsWorkerComponent(string(dcd.Spec.ComponentType)) {
			continue
		}
		if dcd.Labels[consts.KubeLabelDynamoWorkerHash] != newWorkerHash {
			workers = append(workers, dcd)
		}
	}
	return workers, nil
}

// dcdObservesWorkerHash reports whether a worker DCD owned by dgd with
// the given targetHash is visible in the informer cache for every worker component.
func (r *dgdWorkerRolloutReconciler) dcdObservesWorkerHash(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	targetHash string,
) (bool, error) {
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	if err := r.List(ctx, dcdList,
		client.InNamespace(dgd.Namespace),
		client.MatchingLabels{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			consts.KubeLabelDynamoWorkerHash:          targetHash,
		},
	); err != nil {
		return false, err
	}

	observed := make(map[string]struct{}, len(dcdList.Items))
	for i := range dcdList.Items {
		dcd := &dcdList.Items[i]
		if !metav1.IsControlledBy(dcd, dgd) || dcd.DeletionTimestamp != nil {
			continue
		}
		if dynamo.IsWorkerComponent(string(dcd.Spec.ComponentType)) {
			observed[dynamo.GetDCDComponentName(dcd)] = struct{}{}
		}
	}

	// Every DGD worker component must appear in the cache before the hash is projected.
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(component.ComponentType)) {
			continue
		}
		if _, ok := observed[component.ComponentName]; !ok {
			return false, nil
		}
	}
	return true, nil
}

// deleteWorkerDCDs deletes the given worker DCDs with a UID precondition on each.
func (r *dgdWorkerRolloutReconciler) deleteWorkerDCDs(
	ctx context.Context,
	dcds []nvidiacomv1beta1.DynamoComponentDeployment,
) error {
	logger := log.FromContext(ctx)

	if len(dcds) == 0 {
		logger.Info("No non-current worker DCDs found to delete")
		return nil
	}

	logger.Info("Deleting non-current worker DCDs", "count", len(dcds))

	var deleteErrors []error
	for i := range dcds {
		dcd := &dcds[i]
		logger.Info("Deleting non-current worker DCD", "name", dcd.Name, "hash", dcd.Labels[consts.KubeLabelDynamoWorkerHash])

		uid := dcd.UID
		if err := r.Delete(ctx, dcd, client.Preconditions{UID: &uid}); err != nil {
			if !apierrors.IsNotFound(err) {
				deleteErrors = append(deleteErrors, fmt.Errorf("failed to delete DCD %s: %w", dcd.Name, err))
			}
		}
	}

	if len(deleteErrors) > 0 {
		return fmt.Errorf("failed to delete %d DCDs: %v", len(deleteErrors), deleteErrors)
	}

	return nil
}

// aggregateOldWorkerComponentStatuses fetches all non-current worker DCDs and returns their
// aggregated component statuses keyed by component name. Accumulates across multiple old generations.
func (r *dgdWorkerRolloutReconciler) aggregateOldWorkerComponentStatuses(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rollingUpdateCtx dynamo.RollingUpdateContext,
) (map[string]nvidiacomv1beta1.ComponentReplicaStatus, error) {
	oldStatuses := make(map[string]nvidiacomv1beta1.ComponentReplicaStatus)
	oldDCDsByComponent := make(map[string][]nvidiacomv1beta1.DynamoComponentDeployment)

	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, rollingUpdateCtx.NewWorkerHash)
	if err != nil {
		return nil, fmt.Errorf("failed to list old worker DCDs for status aggregation: %w", err)
	}

	for _, dcd := range oldDCDs {
		componentName := dynamo.GetDCDComponentName(&dcd)
		if _, inRollout := rollingUpdateCtx.OldWorkerReplicaTargetsByComponent[componentName]; !inRollout {
			continue
		}
		if dcd.Status.Component == nil {
			continue
		}
		oldDCDsByComponent[componentName] = append(oldDCDsByComponent[componentName], dcd)
	}

	for componentName, dcds := range oldDCDsByComponent {
		sortOldWorkerDCDsNewestFirst(dcds)
		status := aggregateOldWorkerDCDStatuses(dcds)
		activeDCD := selectActiveOldWorkerDCD(
			dcds,
			rollingUpdateCtx.OldWorkerReplicaTargetsByDCD,
		)
		if activeDCD != nil {
			copyActiveWorkerProjection(&status, activeDCD.Status.Component)
			status.RuntimeNamespace = oldWorkerRuntimeNamespace(*activeDCD)
		}
		oldStatuses[componentName] = status
	}

	return oldStatuses, nil
}

func sortOldWorkerDCDsNewestFirst(dcds []nvidiacomv1beta1.DynamoComponentDeployment) {
	sort.Slice(dcds, func(i, j int) bool {
		if dcds[i].CreationTimestamp.Time.Equal(dcds[j].CreationTimestamp.Time) {
			return dcds[i].Name > dcds[j].Name
		}
		return dcds[i].CreationTimestamp.Time.After(dcds[j].CreationTimestamp.Time)
	})
}

func aggregateOldWorkerDCDStatuses(
	dcds []nvidiacomv1beta1.DynamoComponentDeployment,
) nvidiacomv1beta1.ComponentReplicaStatus {
	var status nvidiacomv1beta1.ComponentReplicaStatus
	for i, dcd := range dcds {
		componentStatus := dcd.Status.Component
		if i == 0 {
			status = *componentStatus
			status.ComponentNames = componentReplicaResourceNames(componentStatus, dcd.Name)
			status.RuntimeNamespace = ""
			continue
		}

		status.Replicas += componentStatus.Replicas
		status.ReadyReplicas = addOptionalInt32(status.ReadyReplicas, componentStatus.ReadyReplicas)
		status.AvailableReplicas = addOptionalInt32(status.AvailableReplicas, componentStatus.AvailableReplicas)
		status.ComponentNames = append(status.ComponentNames, componentReplicaResourceNames(componentStatus, dcd.Name)...)
	}
	return status
}

func selectActiveOldWorkerDCD(
	dcds []nvidiacomv1beta1.DynamoComponentDeployment,
	replicaTargets map[string]int32,
) *nvidiacomv1beta1.DynamoComponentDeployment {
	for i := range dcds {
		dcd := &dcds[i]
		if replicaTargets[dcd.Name] > 0 {
			return dcd
		}
	}

	if len(dcds) == 0 {
		return nil
	}
	return &dcds[0]
}

func oldWorkerRuntimeNamespace(dcd nvidiacomv1beta1.DynamoComponentDeployment) string {
	if dcd.Status.Component != nil && dcd.Status.Component.RuntimeNamespace != "" {
		return dcd.Status.Component.RuntimeNamespace
	}
	return dynamo.GetDCDRuntimeNamespace(&dcd)
}

// resolveRollingUpdateParams resolves maxSurge and maxUnavailable to concrete
// replica counts for a RollingUpdate component. Recreate components bypass
// this calculation.
// Defaults: maxSurge=25%, maxUnavailable=25% (matches Kubernetes Deployment defaults).
func resolveRollingUpdateParams(annotations map[string]string, desiredReplicas int32) (maxSurge int32, maxUnavailable int32) {
	surgeValue := intstr.FromString("25%")
	unavailValue := intstr.FromString("25%")

	if v := annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge]; v != "" {
		surgeValue = intstr.Parse(v)
	}
	if v := annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable]; v != "" {
		unavailValue = intstr.Parse(v)
	}

	// Resolve percentages against desiredReplicas. Round up for surge (more aggressive scale-up),
	// round down for unavailable (more conservative, matches Kubernetes deployment controller behavior).
	// https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#max-unavailable
	surge, _ := intstr.GetScaledValueFromIntOrPercent(&surgeValue, int(desiredReplicas), true)
	unavail, _ := intstr.GetScaledValueFromIntOrPercent(&unavailValue, int(desiredReplicas), false)

	// Ensure at least one of surge/unavailable is > 0 to guarantee progress
	if surge == 0 && unavail == 0 {
		surge = 1
	}

	return int32(surge), int32(unavail)
}

// oldWorkerHashesToRetain prefers serving hashes, or one complete deployed hash that can recover.
func oldWorkerHashesToRetain(deployedRoles, availableRoles map[string]int, requiredRoles int) map[string]bool {
	// Choose the same fallback for every component regardless of map iteration order.
	retained := make(map[string]bool)
	fallbackHash := ""
	for hash, roles := range deployedRoles {
		if roles != requiredRoles {
			continue
		}
		if fallbackHash == "" || hash < fallbackHash {
			fallbackHash = hash
		}
		if availableRoles[hash] == requiredRoles {
			retained[hash] = true
		}
	}

	// Preserve one recoverable generation when no old generation is fully available.
	if len(retained) == 0 && fallbackHash != "" {
		retained[fallbackHash] = true
	}
	return retained
}

// buildRollingUpdateContext calculates replica targets, retaining old workers while
// a complete old worker hash remains deployed and the new generation cannot serve.
// dgd must be non-nil.
func (r *dgdWorkerRolloutReconciler) buildRollingUpdateContext(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	rolloutPhase nvidiacomv1beta1.RollingUpdatePhase,
) (dynamo.RollingUpdateContext, error) {
	logger := log.FromContext(ctx)

	desiredHashes, err := desiredWorkerHashes(dgd)
	if err != nil {
		return dynamo.RollingUpdateContext{}, err
	}
	newWorkerHash := r.activeWorkerHashForDCDGeneration(dgd, desiredHashes)

	oldDCDsByComponent, oldStates, err := r.getOldWorkerDCDsByComponent(ctx, dgd, newWorkerHash)
	if err != nil {
		return dynamo.RollingUpdateContext{}, fmt.Errorf("failed to get old worker component states: %w", err)
	}

	// Return a complete context even when no old workers remain.
	oldWorkerComponentReplicas := make(map[string]int32)
	oldWorkerDCDReplicas := make(map[string]int32)
	newWorkerReplicas := make(map[string]int32)
	rollout := dynamo.RollingUpdateContext{
		NewWorkerHash:                      newWorkerHash,
		OldWorkerReplicaTargetsByComponent: oldWorkerComponentReplicas,
		OldWorkerReplicaTargetsByDCD:       oldWorkerDCDReplicas,
		NewWorkerReplicaTargetsByComponent: newWorkerReplicas,
	}

	if len(oldDCDsByComponent) == 0 {
		return rollout, nil
	}

	// Workers pair within one hash, so unmatched old roles must not hold up the rollout.
	newStates := make(map[string]dcdComponentState)
	newGenerationServes := true
	oldDeployedRolesByHash := make(map[string]int)
	oldAvailableRolesByHash := make(map[string]int)
	requiredOldWorkerComponents := 0
	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			continue
		}
		componentName := spec.ComponentName

		var newState dcdComponentState
		newDCDName := dynamo.GetDCDResourceName(dgd, componentName, newWorkerHash)
		newDCD := &nvidiacomv1beta1.DynamoComponentDeployment{}
		if err := r.Get(ctx, types.NamespacedName{Name: newDCDName, Namespace: dgd.Namespace}, newDCD); err == nil {
			if metav1.IsControlledBy(newDCD, dgd) && newDCD.DeletionTimestamp == nil {
				newState = dcdComponentStateFromDCD(newDCD)
			}
		} else if !apierrors.IsNotFound(err) {
			return dynamo.RollingUpdateContext{}, fmt.Errorf("failed to get new worker DCD %s: %w", newDCDName, err)
		}
		newStates[componentName] = newState

		if ptr.Deref(spec.Replicas, 1) == 0 {
			continue
		}
		if newState.Available == 0 {
			newGenerationServes = false
		}

		// Newly added roles were never required by the old generation.
		oldDCDs := oldDCDsByComponent[componentName]
		if len(oldDCDs) > 0 {
			requiredOldWorkerComponents++
		}

		// Declared replicas survive temporary pod outages; availability chooses retirement order.
		for _, oldDCD := range oldDCDs {
			state := dcdComponentStateFromDCD(oldDCD)
			hash := dynamo.GetDCDEffectiveWorkerHash(oldDCD)
			if state.Spec > 0 {
				oldDeployedRolesByHash[hash]++
			}
			if state.Available > 0 {
				oldAvailableRolesByHash[hash]++
			}
		}
	}

	// Freeze per-DCD targets, including removed roles, without redistributing old replicas.
	if rolloutPhase == nvidiacomv1beta1.RollingUpdatePhaseFailed {
		freezeRollingUpdateTargets(rollout, oldDCDsByComponent, oldStates, newStates)
		return rollout, nil
	}

	// Keep a complete old hash deployed until all new roles are available.
	retainedOldHashes := oldWorkerHashesToRetain(oldDeployedRolesByHash, oldAvailableRolesByHash, requiredOldWorkerComponents)
	holdOldGeneration := len(retainedOldHashes) > 0 && !newGenerationServes
	if !holdOldGeneration {
		retainedOldHashes = nil
	}

	for i := range dgd.Spec.Components {
		spec := &dgd.Spec.Components[i]
		componentName := spec.ComponentName
		if !dynamo.IsWorkerComponent(string(spec.ComponentType)) {
			continue
		}

		oldDCDs := oldDCDsByComponent[componentName]
		if len(oldDCDs) == 0 {
			continue
		}

		desired := ptr.Deref(spec.Replicas, 1)

		newState := newStates[componentName]
		oldState := oldStates[componentName]
		annotations := dynamo.GetDGDComponentResourceAnnotations(dgd, componentName, spec)
		strategy := deploymentStrategyFromAnnotations(annotations)

		var oldTarget, newTarget, maxSurge, maxUnavailable, minAvailable int32
		switch strategy {
		case common.DeploymentStrategyRecreate:
			// Recreate deliberately permits the full component to be unavailable.
			// Keep declaring every old generation at zero until their controllers
			// have observed the drain and every old workload pod is terminal; only
			// then start the replacement generation.
			maxUnavailable = desired
			drained, err := r.oldWorkerComponentDrained(ctx, dgd, componentName, oldDCDs)
			if err != nil {
				return dynamo.RollingUpdateContext{}, err
			}
			if drained {
				newTarget = desired
			}
		default:
			maxSurge, maxUnavailable = resolveRollingUpdateParams(annotations, desired)
			minAvailable = desired - maxUnavailable

			newUnavailable := max(int32(0), newState.Spec-newState.Available)
			// maxScaledDown is the maximum number of old replicas that can be scaled down
			maxScaledDown := max(int32(0), (oldState.Spec+newState.Spec)-minAvailable-newUnavailable)
			oldUnhealthy := max(int32(0), oldState.Spec-oldState.Available)
			// availableSurplus is how many extra available replicas we have above minAvailable (min 0)
			availableSurplus := max(int32(0), (oldState.Available+newState.Available)-minAvailable)
			oldTarget = max(int32(0), oldState.Spec-min(maxScaledDown, oldUnhealthy+availableSurplus))
			if holdOldGeneration {
				// Keep the old generation at the user's floor while the new one cannot serve.
				oldTarget = max(int32(0), min(oldState.Spec, minAvailable))
			}

			// Surge budget uses Spec (declared intent) like K8s Deployment controller; scheduler enforces actual resource constraints.
			scaleUpBudget := max(int32(0), desired+maxSurge-oldState.Spec-newState.Spec)
			newTarget = min(desired, newState.Spec+scaleUpBudget)
		}

		oldWorkerComponentReplicas[componentName] = oldTarget
		newWorkerReplicas[componentName] = newTarget

		maps.Copy(oldWorkerDCDReplicas, allocateOldWorkerDCDReplicas(oldDCDs, oldTarget, retainedOldHashes))

		logger.V(1).Info("Worker update replica calculation",
			"component", componentName,
			"strategy", strategy,
			"desired", desired,
			"maxSurge", maxSurge,
			"maxUnavailable", maxUnavailable,
			"minAvailable", minAvailable,
			"old", oldState,
			"new", newState,
			"holdOldGeneration", holdOldGeneration,
			"oldTarget", oldTarget,
			"newTarget", newTarget)
	}

	// Components removed from the spec still have old DCDs that must be drained.
	for componentName, oldDCDs := range oldDCDsByComponent {
		if _, ok := oldWorkerComponentReplicas[componentName]; ok {
			continue
		}
		oldWorkerComponentReplicas[componentName] = 0
		maps.Copy(oldWorkerDCDReplicas, allocateOldWorkerDCDReplicas(oldDCDs, 0, nil))
	}

	return rollout, nil
}

// freezeRollingUpdateTargets fills the initialized maps in rollout from observed replica counts.
func freezeRollingUpdateTargets(
	rollout dynamo.RollingUpdateContext,
	oldDCDsByComponent map[string][]*nvidiacomv1beta1.DynamoComponentDeployment,
	oldStates, newStates map[string]dcdComponentState,
) {
	// Newly added workers have no old DCD, but their targets must also stay fixed.
	for componentName, newState := range newStates {
		rollout.NewWorkerReplicaTargetsByComponent[componentName] = newState.Spec
	}

	// Keep old components in the context so status still includes both generations.
	for componentName, oldDCDs := range oldDCDsByComponent {
		rollout.OldWorkerReplicaTargetsByComponent[componentName] = oldStates[componentName].Spec

		// Preserve each old DCD's own replica count without reallocating it.
		for _, oldDCD := range oldDCDs {
			rollout.OldWorkerReplicaTargetsByDCD[oldDCD.Name] = ptr.Deref(oldDCD.Spec.Replicas, 1)
		}
	}
}

// mergeWorkerComponentStatuses merges old worker component statuses into the existing component statuses.
// For each worker component present in both maps, it aggregates replica counts so that the status
// reflects the total across old and new worker DCDs during a rolling update.
func mergeWorkerComponentStatuses(
	componentStatuses map[string]nvidiacomv1beta1.ComponentReplicaStatus,
	oldWorkerStatuses map[string]nvidiacomv1beta1.ComponentReplicaStatus,
) {
	for componentName, oldStatus := range oldWorkerStatuses {
		newStatus, exists := componentStatuses[componentName]
		if !exists {
			oldStatus.UpdatedReplicas = 0
			componentStatuses[componentName] = oldStatus
			continue
		}

		// Keep consumers on the old active worker projection until rollout cutover.
		copyActiveWorkerProjection(&newStatus, &oldStatus)

		// Build sorted ComponentNames from old and new DCD names.
		componentNames := append(slices.Clone(oldStatus.ComponentNames), newStatus.ComponentNames...)
		slices.Sort(componentNames)
		newStatus.ComponentNames = componentNames

		// Aggregate replica counts
		newStatus.Replicas += oldStatus.Replicas
		// UpdatedReplicas stays as-is (only new are "updated")
		newStatus.ReadyReplicas = addOptionalInt32(newStatus.ReadyReplicas, oldStatus.ReadyReplicas)
		newStatus.AvailableReplicas = addOptionalInt32(newStatus.AvailableReplicas, oldStatus.AvailableReplicas)

		componentStatuses[componentName] = newStatus
	}
}

func copyActiveWorkerProjection(
	dst *nvidiacomv1beta1.ComponentReplicaStatus,
	src *nvidiacomv1beta1.ComponentReplicaStatus,
) {
	if dst == nil || src == nil {
		return
	}
	dst.RuntimeNamespace = src.RuntimeNamespace
	dst.ServedModelName = src.ServedModelName
	dst.RuntimeComponentName = src.RuntimeComponentName
	dst.GPUPowerLimitWatts = cloneInt64(src.GPUPowerLimitWatts)
	dst.GPUsPerEngine = cloneInt64(src.GPUsPerEngine)
	dst.GPUsPerReplica = cloneInt64(src.GPUsPerReplica)
}

func cloneInt64(value *int64) *int64 {
	if value == nil {
		return nil
	}
	return new(*value)
}

func componentReplicaResourceNames(status *nvidiacomv1beta1.ComponentReplicaStatus, fallback string) []string {
	if status == nil {
		return nil
	}
	if len(status.ComponentNames) > 0 {
		return slices.Clone(status.ComponentNames)
	}
	if fallback == "" {
		return nil
	}
	return []string{fallback}
}

// addOptionalInt32 adds two optional int32 pointers. Returns nil only if both are nil.
func addOptionalInt32(a, b *int32) *int32 {
	if a == nil && b == nil {
		return nil
	}
	var sum int32
	if a != nil {
		sum += *a
	}
	if b != nil {
		sum += *b
	}
	return &sum
}
