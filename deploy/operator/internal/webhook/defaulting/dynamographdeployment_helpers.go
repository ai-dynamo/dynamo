/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package defaulting

import (
	"encoding/json"
	"fmt"
	"strings"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	admissionv1 "k8s.io/api/admission/v1"
)

// storedComponentReplicas returns the stored DynamoGraphDeployment's replica
// counts by component name on UPDATE. It returns nil on any other operation or
// when the request carries no stored object.
func storedComponentReplicas(operation admissionv1.Operation, oldObject []byte) (map[string]int32, error) {
	// Only an UPDATE carries a stored object whose counts can be kept.
	if operation != admissionv1.Update || len(oldObject) == 0 {
		return nil, nil
	}

	// Decode the stored object from the admission request.
	var old nvidiacomv1beta1.DynamoGraphDeployment
	if err := json.Unmarshal(oldObject, &old); err != nil {
		return nil, fmt.Errorf("decode old object: %w", err)
	}

	// Components without a stored count, such as LPX components, have no entry.
	replicas := make(map[string]int32, len(old.Spec.Components))
	for i := range old.Spec.Components {
		if count := old.Spec.Components[i].Replicas; count != nil {
			replicas[old.Spec.Components[i].ComponentName] = *count
		}
	}

	return replicas, nil
}

func workloadProviderForDynamoGraphDeployment(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	opts dynamoGraphDeploymentDefaultOptions,
) (string, bool) {
	if opts.operation != admissionv1.Create {
		provider, exists := dgd.Annotations[consts.KubeAnnotationWorkloadProvider]
		return provider, exists
	}

	provider := consts.WorkloadProviderComponent
	if opts.groveEnabled &&
		strings.ToLower(dgd.Annotations[consts.KubeAnnotationEnableGrove]) != consts.KubeLabelValueFalse {
		provider = consts.WorkloadProviderGrove
	}
	if provider == consts.WorkloadProviderComponent &&
		strings.ToLower(dgd.Annotations[consts.KubeAnnotationEnableDisaggregatedSet]) == consts.KubeLabelValueTrue {
		provider = consts.WorkloadProviderDisaggregatedSet
	}
	return provider, true
}
