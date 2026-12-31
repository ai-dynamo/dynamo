/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
)

var emptyCheckpointDigest = downloadDigest(nil, (*lpx.Checkpoint).Key)

const checkpointDownloadPendingMessage = "Waiting for checkpoint downloads to complete"

func (r *graphReconciler) reconcileCheckpointDownloads(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	checkpoints []*lpx.Checkpoint,
	refresh bool,
) (ctrl.Result, error) {
	var (
		lastCheckedAt *metav1.Time
		existing      []string
	)

	if checkpointDownload := deployment.Status.CheckpointDownload; checkpointDownload != nil {
		lastCheckedAt = checkpointDownload.LastCheckedAt
		if lastCheckedAt != nil && time.Since(lastCheckedAt.Time) < modelDownloadRefreshInterval {
			existing = checkpointDownload.Checkpoints
		}
	}

	started := metav1.Now()
	downloaded, pending, err := ensureCheckpointsDownloaded(ctx, checkpoints, r.modelRegistry, existing)
	lastCheckedAt = confirmationTime(downloaded, existing, lastCheckedAt, started)

	if err != nil || len(pending) > 0 {
		if !refresh || len(downloaded) > 0 {
			deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: downloaded, LastCheckedAt: lastCheckedAt}
		}
		return waitForDownload(deployment, refresh, checkpointDownloadPendingMessage+": "+strings.Join(pending, ", "), err)
	}

	if len(downloaded) == 0 {
		// Retain an adoption record without checkpoints; see markBuildCheckpointAdoption.
		if deployment.Status.CheckpointDownload != nil {
			deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
		}
		return ctrl.Result{}, nil
	}

	deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: downloaded, LastCheckedAt: lastCheckedAt}
	return ctrl.Result{}, nil
}

// ensureCheckpointsDownloaded checks the checkpoints whose keys are not in
// existing within one shared budget. It returns the downloaded keys and the
// keys still in progress, both sorted. registry may be nil when checkpoints is
// empty.
func ensureCheckpointsDownloaded(
	ctx context.Context,
	checkpoints []*lpx.Checkpoint,
	registry lpx.ModelRegistry,
	existing []string,
) ([]string, []string, error) {
	if len(checkpoints) == 0 {
		return nil, nil, nil
	}

	return ensureDownloaded(ctx, checkpoints, existing, "checkpoint", (*lpx.Checkpoint).Key, registry.EnsureCheckpointDownloaded)
}

// workloadCheckpoints returns the distinct hybrid build checkpoints in key
// order, including those currently omitted from the rendered workloads.
func workloadCheckpoints(workloads []*lpx.Workload) []*lpx.Checkpoint {
	checkpointsByKey := make(map[string]*lpx.Checkpoint)
	for _, workload := range workloads {
		for _, projection := range workload.ModelProjections() {
			if checkpoint := projection.HybridBuildCheckpoint(); checkpoint != nil {
				checkpointsByKey[checkpoint.Key()] = checkpoint
			}
		}
	}

	keys := slices.Sorted(maps.Keys(checkpointsByKey))
	checkpoints := make([]*lpx.Checkpoint, len(keys))
	for index, key := range keys {
		checkpoints[index] = checkpointsByKey[key]
	}
	return checkpoints
}
