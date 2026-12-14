// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package features

import (
	"context"
	"errors"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"k8s.io/client-go/rest"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// MultiClusterExport exports the PoolRelay and frontend Services of each DGD
// that is a Global Router pool through the Multi-Cluster Services (MCS) API.
//
// Owner: @atchernych
// Experimental since: v1.7.0
// Beta since: N/A
// GA since: N/A
// Configuration: spec.export of each DynamoPoolRelay; the deprecated
// multiCluster.mcsImplementation exports the relays that leave it unset
// Auto-detection: multicluster.x-k8s.io ServiceExport resources at v1beta1 or v1alpha1
// Requires: an MCS implementation serving multicluster.x-k8s.io ServiceExport resources
// Default: true when the ServiceExport API is detected; false otherwise
const MultiClusterExport Name = "multiClusterExport"

// serviceExportVersions are the multicluster.x-k8s.io versions of ServiceExport
// that the operator can read and write, most preferred first.
var serviceExportVersions = []string{"v1beta1", "v1alpha1"}

// resolveMultiClusterExport returns the most preferred version at which the
// cluster serves ServiceExports, or "" when it serves none. The deprecated
// setting multiCluster.mcsImplementation, when set, requires one. A nil config
// retains the native discovery-unavailable error.
func resolveMultiClusterExport(
	ctx context.Context,
	config *rest.Config,
	implementation configv1alpha1.MCSImplementation,
) (string, error) {
	// The deprecated setting still works, and the operator says so once as it starts.
	if implementation != configv1alpha1.MCSImplementationNone {
		log.FromContext(ctx).Info("multiCluster.mcsImplementation is deprecated and will be removed: set spec.export "+
			"to ServiceExport on each DynamoPoolRelay that is to stay exported, then clear the setting",
			"mcsImplementation", implementation)
	}

	// Every MCS implementation reads the SIG Multicluster ServiceExport, at a version the cluster serves.
	for _, version := range serviceExportVersions {
		available, err := detectAPIAvailability(ctx, config, "multicluster.x-k8s.io", version, "serviceexports")
		if err != nil {
			return "", err
		}
		if available {
			return version, nil
		}
	}

	// The deprecated setting asks for exports, which need the API.
	if implementation != configv1alpha1.MCSImplementationNone {
		return "", errors.New("multiCluster.mcsImplementation is set but the multicluster.x-k8s.io " +
			"ServiceExport API was not detected in the cluster at v1beta1 or v1alpha1")
	}
	return "", nil
}
