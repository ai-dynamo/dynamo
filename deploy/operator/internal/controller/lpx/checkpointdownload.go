/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"maps"
	"slices"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const checkpointDownloadPendingMessage = "Waiting for checkpoint downloads to complete"

// workloadCheckpoints returns the distinct checkpoints of the resolved
// workloads' model projections, sorted by key.
func workloadCheckpoints(byComponent map[string]string, workloads []*lpx.Workload, sources map[string][]string) []*lpx.Checkpoint {
	checkpointsByKey := make(map[string]*lpx.Checkpoint)
	for _, workload := range workloads {
		for _, projection := range workload.ModelProjections() {
			if checkpoint := projection.Checkpoint(); checkpoint != nil {
				key := checkpoint.Key()
				checkpointsByKey[key] = checkpoint
				buildID := byComponent[projection.ComponentName()]
				if !slices.Contains(sources[key], buildID) {
					sources[key] = append(sources[key], buildID)
				}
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

// During partial discovery, include confirmations for unchanged builds whose
// manifests could not be read, even if no new checkpoint job was registered.
func (q *downloadQueue) checkpointStatus(sources map[string][]string) *v1alpha1.CheckpointDownloadStatus {
	status := &v1alpha1.CheckpointDownloadStatus{}
	keys := slices.Sorted(maps.Keys(sources))
	q.mu.Lock()
	defer q.mu.Unlock()
	for _, key := range keys {
		job := q.jobs[key]
		if job == nil || time.Since(job.completed) >= modelDownloadRefreshInterval {
			continue
		}
		status.Checkpoints = append(status.Checkpoints, key)
		if status.LastCheckedAt == nil || job.completed.Before(status.LastCheckedAt.Time) {
			status.LastCheckedAt = &metav1.Time{Time: job.completed.Truncate(time.Second)}
		}
	}
	return status
}
