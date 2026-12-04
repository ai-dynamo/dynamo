// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"strconv"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

// DesiredWorkerPowerCaps returns the runtime power limit for each opted-in worker. dgd must be non-nil.
func DesiredWorkerPowerCaps(dgd *v1beta1.DynamoGraphDeployment) map[string]string {
	var caps map[string]string
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !IsWorkerComponent(string(component.ComponentType)) || component.Experimental == nil || component.Experimental.Power == nil {
			continue
		}
		if caps == nil {
			caps = make(map[string]string)
		}
		caps[component.ComponentName] = strconv.FormatInt(int64(component.Experimental.Power.LimitWattsPerGPU), 10)
	}
	return caps
}
