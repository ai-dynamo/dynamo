/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"maps"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
)

const checkpointDownloadPendingMessage = "Waiting for checkpoint downloads to complete"

// workloadCheckpoints returns the distinct checkpoints of the resolved
// workloads' model projections, sorted by key.
func workloadCheckpoints(byComponent map[string]string, workloads []*lpx.Workload) ([]*lpx.Checkpoint, map[string][]string) {
	sources := make(map[string][]string)
	checkpointsByKey := make(map[string]*lpx.Checkpoint)
	for _, workload := range workloads {
		for _, projection := range workload.ModelProjections() {
			if checkpoint := projection.Checkpoint(); checkpoint != nil {
				key := checkpoint.Key()
				checkpointsByKey[key] = checkpoint
				buildID := byComponent[projection.ComponentName()]
				sources[key] = append(sources[key], buildID)
			}
		}
	}

	keys := slices.Sorted(maps.Keys(checkpointsByKey))
	checkpoints := make([]*lpx.Checkpoint, len(keys))
	for index, key := range keys {
		checkpoints[index] = checkpointsByKey[key]
	}
	return checkpoints, sources
}
