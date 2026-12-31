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

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	ctrl "sigs.k8s.io/controller-runtime"
)

var emptyCheckpointDigest = downloadDigest(nil, (*lpx.Checkpoint).Key)

const checkpointDownloadPendingMessage = "Waiting for checkpoint downloads to complete"

func (r *graphReconciler) downloadCheckpoints(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, checkpoints []*lpx.Checkpoint) downloadResult {
	if len(checkpoints) == 0 {
		return downloadResult{}
	}
	previous := deployment.Status.CheckpointDownload
	if previous == nil {
		previous = &v1alpha1.CheckpointDownloadStatus{}
	}
	return ensureDownloaded(ctx, checkpoints, previous.Checkpoints, previous.LastCheckedAt, "checkpoint", (*lpx.Checkpoint).Key, r.modelRegistry.EnsureCheckpointDownloaded)
}

func (d downloadResult) applyCheckpoints(deployment *v1alpha1.LPXGraphDeployment, refresh bool) (ctrl.Result, error) {
	if d.complete() && len(d.downloaded) == 0 {
		// Retain the adoption marker for a build without checkpoints.
		if deployment.Status.CheckpointDownload != nil {
			deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
		}
	} else if !refresh || len(d.downloaded) > 0 {
		deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{Checkpoints: d.downloaded, LastCheckedAt: d.lastCheckedAt}
	}
	pending := make([]string, len(d.pending))
	for i, item := range d.pending {
		pending[i] = item.key
	}
	return d.outcome(deployment, refresh, checkpointDownloadPendingMessage+": "+strings.Join(pending, ", "))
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
