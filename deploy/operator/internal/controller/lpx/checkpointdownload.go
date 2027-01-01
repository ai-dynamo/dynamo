/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"maps"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
)

const (
	noCheckpoints                    = "none"
	explicitWeights                  = "explicit"
	checkpointDownloadPendingMessage = "Waiting for checkpoint downloads to complete"
)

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
