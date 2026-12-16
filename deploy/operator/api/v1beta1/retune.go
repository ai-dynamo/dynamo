// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package v1beta1

// RetuneSpec requests operator-owned semantic startup configuration for one Planner.
// Search domains, intervals, scoring, and replica scaling remain Planner configuration.
type RetuneSpec struct {
	// enabled configures the frontend selected by type in the same DGD and the
	// Planner with shared trace storage, a reachable frontend admin listener, and
	// KV routing with replica synchronization and the supplied startup values.
	// An enabled DGD must contain exactly one frontend and one Planner component.
	// It does not enable replica scaling or choose an optimization strategy.
	// Omission or false leaves ordinary component rendering unchanged. Enabling,
	// disabling, or changing semantic settings changes the affected Pod templates.
	// +optional
	Enabled bool `json:"enabled,omitempty"`

	// traceStorage references the user-provided trace PVC. Required when enabled.
	// The operator owns the mounts, trace layout, and associated environment
	// bindings. Component status acknowledges the semantic target contract's hash.
	// +optional
	TraceStorage *RetuneTraceStorageSpec `json:"traceStorage,omitempty"`

	// router supplies initial serving values, not Planner search domains. The
	// operator injects these through the frontend environment variables
	// DYN_ROUTER_CACHE_THRESHOLD, DYN_ROUTER_BALANCE_ABS_THRESHOLD, and
	// DYN_ROUTER_BALANCE_REL_THRESHOLD.
	// Explicit CLI arguments and router-policy configuration retain their normal
	// precedence; effective runtime validation is not provided by this setting.
	// Omission uses cacheThreshold 0.5, balanceAbsThreshold 32, and balanceRelThreshold 1.1.
	// +optional
	Router *RetuneRouterSpec `json:"router,omitempty"`
}

// RetuneRouterSpec supplies the supported startup settings for Retune: the
// thresholds of the router's two-tier worker selection. When both load gates
// hold, the router selects the least-loaded worker. Otherwise, when the cache
// gate holds, it selects the least-loaded of the workers with the largest
// cached overlap. When neither applies, it selects the least-loaded worker.
type RetuneRouterSpec struct {
	// cacheThreshold is the cache gate, a fraction from 0 to 1. The gate holds
	// when the largest fraction of the request's blocks that any worker has
	// cached is strictly greater than this value. Defaults to 0.5.
	// +optional
	// +kubebuilder:default=0.5
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=1
	CacheThreshold *float64 `json:"cacheThreshold,omitempty"`

	// balanceAbsThreshold is the absolute load gate, a non-negative integer.
	// The gate holds when the active request counts of the most and the least
	// loaded workers differ by more than this value. Defaults to 32.
	// +optional
	// +kubebuilder:default=32
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:MultipleOf=1
	BalanceAbsThreshold *float64 `json:"balanceAbsThreshold,omitempty"`

	// balanceRelThreshold is the relative load gate, at least 1. The gate holds
	// when the largest active request count among the workers is greater than
	// this multiple of the smallest. Defaults to 1.1.
	// +optional
	// +kubebuilder:default=1.1
	// +kubebuilder:validation:Minimum=1
	BalanceRelThreshold *float64 `json:"balanceRelThreshold,omitempty"`
}

// RetuneTraceStorageSpec references storage shared by the frontend and Planner.
type RetuneTraceStorageSpec struct {
	// claimName is an existing writable ReadWriteMany PVC in the DGD namespace.
	// The operator does not create the claim or wait for it during admission.
	// +required
	// +kubebuilder:validation:MinLength=1
	ClaimName string `json:"claimName"`
}

// RetuneStatus acknowledges synchronized semantic target configuration for a Planner.
// It is associated with the resource's status.observedGeneration and does not
// assert runtime readiness or the effective configuration of running processes.
type RetuneStatus struct {
	// configHash is the opaque binding of the operator-generated launch contract.
	// Publication acknowledges that the frontend and Planner target lowerings
	// have been applied, independently of readiness or optional role projections.
	// The Planner also matches its immutable launch binding before starting
	// tuning windows; this hash does not acknowledge effective runtime settings.
	// +required
	// +kubebuilder:validation:MinLength=1
	ConfigHash string `json:"configHash"`
}
