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

// clusterPropertyVersions are the about.k8s.io versions of ClusterProperty that
// the operator can read, most preferred first.
var clusterPropertyVersions = []string{"v1beta1", "v1alpha1"}

// resolveMultiClusterExport returns the most preferred versions at which the
// cluster serves ServiceExports and, where it does, ClusterProperties: "" for
// one it does not serve. The deprecated setting multiCluster.mcsImplementation,
// when set, requires ServiceExports. A nil config retains the native
// discovery-unavailable error.
func resolveMultiClusterExport(
	ctx context.Context,
	config *rest.Config,
	implementation configv1alpha1.MCSImplementation,
) (serviceExport, clusterProperty string, err error) {
	// The deprecated setting still works, and the operator says so once as it starts.
	if implementation != configv1alpha1.MCSImplementationNone {
		log.FromContext(ctx).Info("multiCluster.mcsImplementation is deprecated and will be removed: set spec.export "+
			"to ServiceExport on each DynamoPoolRelay that is to stay exported, then clear the setting",
			"mcsImplementation", implementation)
	}

	// Every MCS implementation reads the SIG Multicluster ServiceExport, at a version the cluster serves.
	serviceExport, err = servedVersion(ctx, config, "multicluster.x-k8s.io", "serviceexports", serviceExportVersions)
	if err != nil {
		return "", "", err
	}

	// The deprecated setting asks for exports, which need the API.
	if serviceExport == "" {
		if implementation != configv1alpha1.MCSImplementationNone {
			return "", "", errors.New("multiCluster.mcsImplementation is set but the multicluster.x-k8s.io " +
				"ServiceExport API was not detected in the cluster at v1beta1 or v1alpha1")
		}
		return "", "", nil
	}

	// The About API's ClusterProperty holds the cluster's ID in its ClusterSet, where it has one.
	clusterProperty, err = servedVersion(ctx, config, "about.k8s.io", "clusterproperties", clusterPropertyVersions)
	if err != nil {
		return "", "", err
	}
	return serviceExport, clusterProperty, nil
}

// servedVersion returns the first of versions at which the cluster serves
// resource in group, or "" when it serves it at none.
func servedVersion(ctx context.Context, config *rest.Config, group, resource string, versions []string) (string, error) {
	for _, version := range versions {
		available, err := detectAPIAvailability(ctx, config, group, version, resource)
		if err != nil {
			return "", err
		}
		if available {
			return version, nil
		}
	}
	return "", nil
}
