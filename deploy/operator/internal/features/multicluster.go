// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package features

import (
	"context"
	"errors"
	"fmt"
	"slices"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/discovery"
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

// resolveMultiClusterExport returns the most preferred versions of ServiceExport
// and, where the cluster serves that, of ClusterProperty, among the versions its
// group index advertises: "" for an API it does not serve. The deprecated setting
// multiCluster.mcsImplementation, when set, requires ServiceExports. A nil config
// returns the discovery-unavailable error.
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

	// One discovery client reads the group index once, for both APIs.
	if config == nil {
		return "", "", errors.New("API detection failed, no discovery client available")
	}
	client, err := discovery.NewDiscoveryClientForConfig(config)
	if err != nil {
		return "", "", fmt.Errorf("create API discovery client: %w", err)
	}
	groups, err := client.ServerGroupsWithContext(ctx)
	if err != nil {
		return "", "", fmt.Errorf("list server API groups: %w", err)
	}

	// Every MCS implementation reads the SIG Multicluster ServiceExport, at a version the cluster serves.
	serviceExport, err = servedVersion(ctx, client, groups, "multicluster.x-k8s.io", "serviceexports", serviceExportVersions)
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
	clusterProperty, err = servedVersion(ctx, client, groups, "about.k8s.io", "clusterproperties", clusterPropertyVersions)
	if err != nil {
		return "", "", err
	}
	return serviceExport, clusterProperty, nil
}

// servedVersion returns the first of versions that groups advertises for group
// and whose discovery lists resource, or "" for none. It never asks about a
// version that groups does not advertise: some clusters refuse that with 403
// Forbidden, because authorization runs before the server finds no such API.
func servedVersion(
	ctx context.Context,
	client discovery.ServerResourcesInterfaceWithContext,
	groups *metav1.APIGroupList,
	group, resource string,
	versions []string,
) (string, error) {
	served := ""
	for _, version := range versions {
		// Only a version that the group index advertises is asked about.
		if !apiGroupServesVersion(groups, group, version) {
			continue
		}

		// An advertised version that is gone by the time it is read is not served.
		groupVersion := group + "/" + version
		list, err := client.ServerResourcesForGroupVersionWithContext(ctx, groupVersion)
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return "", fmt.Errorf("discover %s API resources: %w", groupVersion, err)
		}

		// A version can serve other resources of the group without this one.
		if slices.ContainsFunc(list.APIResources, func(candidate metav1.APIResource) bool {
			return candidate.Name == resource
		}) {
			served = version
			break
		}
	}
	log.FromContext(ctx).Info("API availability detected",
		"group", group, "resource", resource, "available", served != "", "version", served)
	return served, nil
}
