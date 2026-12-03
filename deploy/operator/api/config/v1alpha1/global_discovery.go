// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package v1alpha1

// GlobalDiscoveryConfiguration is the Global Discovery Service of the
// DynamoPoolRelays with spec.globalDiscovery. Set the region only with the URL.
type GlobalDiscoveryConfiguration struct {
	// URL is the Global Discovery Service's root, such as
	// `http://global-discovery.global-router.svc:8080/`.
	// +optional
	URL string `json:"url,omitempty"`

	// Region is this cluster's region, which the pools register in. Only a Global
	// Discovery Service run with --pool-discovery registrations needs it.
	// +optional
	Region string `json:"region,omitempty"`
}
