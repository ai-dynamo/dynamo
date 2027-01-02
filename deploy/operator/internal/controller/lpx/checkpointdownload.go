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
