/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Package features defines operator feature gates.
package features

import (
	"context"
	"errors"
	"fmt"
	"reflect"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/discovery"
	"k8s.io/client-go/rest"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// Name identifies an operator feature gate.
type Name string

const (
	// Checkpoint enables checkpoint creation and restore.
	//
	// Owner: @galletas1712
	// Experimental since: v1.0.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: checkpoint.enabled
	// Auto-detection: nvidia.com/v1alpha1 PodSnapshot and SnapshotJob resources
	// Requires: Snapshot operator serving nvidia.com/v1alpha1 PodSnapshot and SnapshotJob resources
	// Default: false
	Checkpoint Name = "checkpoint"

	// Grove enables Grove-backed workload orchestration.
	//
	// Owner: @julienmancuso
	// Experimental since: v0.4.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: orchestrators.grove.enabled
	// Auto-detection: grove.io API group
	// Requires: Grove serving grove.io/v1alpha1
	// Default: true when the grove.io API group is detected; false otherwise
	Grove Name = "grove"

	// LWS enables LeaderWorkerSet-backed workload orchestration.
	//
	// Owner: @julienmancuso
	// Experimental since: v0.3.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: orchestrators.lws.enabled
	// Auto-detection: leaderworkerset.x-k8s.io API group
	// Requires: LWS serving leaderworkerset.x-k8s.io/v1
	// Default: true when the LWS API group is detected; false otherwise
	LWS Name = "lws"

	// DisaggregatedSet enables the opt-in DisaggregatedSet workload pathway.
	//
	// Owner: @yankay
	// Experimental since: v1.4.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: nvidia.com/enable-disaggregatedset annotation
	// Auto-detection: disaggregatedset.x-k8s.io/v1 API
	// Requires: LWS serving disaggregatedset.x-k8s.io/v1
	// Default: true when the API is detected; false otherwise
	DisaggregatedSet Name = "disaggregatedSet"

	// KaiScheduler enables Kai Scheduler integration.
	//
	// Owner: @julienmancuso
	// Experimental since: v0.5.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: orchestrators.kaiScheduler.enabled
	// Auto-detection: scheduling.run.ai API group
	// Requires: Kai Scheduler serving scheduling.run.ai/v2 Queue resources
	// Default: true when the scheduling.run.ai API group is detected; false otherwise
	KaiScheduler Name = "kaiScheduler"

	// VolcanoScheduler injects Volcano scheduler settings into Grove PodCliqueSets.
	//
	// Owner: @xianlubird
	// Experimental since: v1.4.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: orchestrators.volcanoScheduler.enabled
	// Auto-detection: N/A; API availability is verified when explicitly enabled
	// Requires: Volcano serving scheduling.volcano.sh/v1beta1
	// Default: false
	VolcanoScheduler Name = "volcanoScheduler"

	// DRA enables Dynamic Resource Allocation using resource.k8s.io/v1.
	//
	// Owner: @julienmancuso
	// Experimental since: v1.2.0
	// Beta since: N/A
	// GA since: N/A
	// Configuration: dra.enabled
	// Auto-detection: resource.k8s.io/v1 API
	// Requires: Kubernetes 1.34 or later
	// Default: true when resource.k8s.io/v1 is detected; false otherwise
	DRA Name = "dra"

	// Istio enables Istio DestinationRule reconciliation.
	//
	// Owner: @atchernych
	// Experimental since: N/A
	// Beta since: N/A
	// GA since: v1.2.0
	// Configuration: serviceMesh.provider=istio and serviceMesh.enabled
	// Auto-detection: networking.istio.io/v1beta1 DestinationRule resource
	// Requires: Istio serving networking.istio.io/v1beta1 DestinationRule resources
	// Default: true when provider is istio and DestinationRule is detected; false otherwise
	Istio Name = "istio"

	// GPUDiscovery enables automatic GPU hardware discovery.
	//
	// Owner: @hhzhang16
	// Experimental since: N/A
	// Beta since: N/A
	// GA since: v1.0.0
	// Configuration: gpu.discoveryEnabled in namespace-restricted mode;
	// cluster-wide mode always enables the gate
	// Auto-detection: N/A
	// Requires: N/A
	// Default: true, since v1.0.0
	GPUDiscovery Name = "gpuDiscovery"
)

var allNames = [...]Name{
	Checkpoint,
	Grove,
	LPX,
	LWS,
	DisaggregatedSet,
	KaiScheduler,
	VolcanoScheduler,
	DRA,
	Istio,
	MultiClusterExport,
	GPUDiscovery,
}

// Gate reports whether operator features are enabled.
type Gate interface {
	Enabled(Name) bool
}

// Gates is the complete set of operator feature gates, with the API version
// that a gate resolved where its consumers depend on it.
type Gates struct {
	Checkpoint         bool `json:"checkpoint"`
	Grove              bool `json:"grove"`
	LPX                bool `json:"lpx"`
	LWS                bool `json:"lws"`
	DisaggregatedSet   bool `json:"disaggregatedSet"`
	KaiScheduler       bool `json:"kaiScheduler"`
	VolcanoScheduler   bool `json:"volcanoScheduler"`
	DRA                bool `json:"dra"`
	Istio              bool `json:"istio"`
	MultiClusterExport bool `json:"multiClusterExport"`
	GPUDiscovery       bool `json:"gpuDiscovery"`

	// ServiceExportVersion and ClusterPropertyVersion are not gates. They are
	// the versions at which the operator reads and writes ServiceExports, set
	// whenever MultiClusterExport is enabled, and reads ClusterProperties, set
	// when MultiClusterExport is enabled and the cluster serves the About API.
	ServiceExportVersion   string `json:"-"`
	ClusterPropertyVersion string `json:"-"`
}

// Defaults returns the default feature gates.
func Defaults() Gates {
	return Gates{
		GPUDiscovery: true,
	}
}

// New detects cluster capabilities and resolves them with operator configuration.
func New(
	ctx context.Context,
	mgr ctrl.Manager,
	config *configv1alpha1.OperatorConfiguration,
) (Gates, error) {
	gates := Defaults()
	gates.GPUDiscovery = config.Namespace.Restricted == "" || ptr.Deref(config.GPU.DiscoveryEnabled, true)

	var err error
	// Enable Checkpoint only when explicitly configured and both standalone
	// Snapshot APIs used by capture and restore are available.
	if config.Checkpoint.Enabled {
		snapshotAPIsAvailable, detectErr := detectAPIResourcesAvailability(
			ctx,
			mgr.GetConfig(),
			snapshotv1alpha1.GroupVersion.Group,
			snapshotv1alpha1.GroupVersion.Version,
			"podsnapshots",
			"snapshotjobs",
		)
		if detectErr != nil {
			return Gates{}, detectErr
		}
		if gates.Checkpoint, err = resolve(new(true), snapshotAPIsAvailable,
			"checkpoint is explicitly enabled in config but the nvidia.com/v1alpha1 PodSnapshot and SnapshotJob APIs were not both detected in the cluster"); err != nil {
			return Gates{}, err
		}
	}
	groveAvailable, err := detectAPIAvailability(ctx, mgr.GetConfig(), "grove.io", "", "")
	if err != nil {
		return Gates{}, err
	}
	if gates.Grove, err = resolve(config.Orchestrators.Grove.Enabled, groveAvailable,
		"Grove is explicitly enabled in config but the Grove API group was not detected in the cluster"); err != nil {
		return Gates{}, err
	}

	// Enable LPX only when explicitly configured and its external API dependency is available.
	if config.LPX.Enabled {
		if gates.LPX, err = resolveLPX(ctx, mgr.GetConfig()); err != nil {
			return Gates{}, err
		}
	}

	lwsAvailable, err := detectAPIAvailability(ctx, mgr.GetConfig(), "leaderworkerset.x-k8s.io", "", "")
	if err != nil {
		return Gates{}, err
	}
	disaggregatedSetAvailable, err := detectAPIAvailability(ctx, mgr.GetConfig(), "disaggregatedset.x-k8s.io", "v1", "")
	if err != nil {
		return Gates{}, err
	}
	// The DS pathway lists and watches the LWS children created by the DS
	// controller. Do not register those watches when the LWS API is absent.
	lwsOptedOut := config.Orchestrators.LWS.Enabled != nil && !*config.Orchestrators.LWS.Enabled
	gates.DisaggregatedSet = !lwsOptedOut && lwsAvailable && disaggregatedSetAvailable
	if gates.LWS, err = resolve(config.Orchestrators.LWS.Enabled, lwsAvailable,
		"LWS is explicitly enabled in config but the LWS API group was not detected in the cluster"); err != nil {
		return Gates{}, err
	}

	// Volcano is a prerequisite only for the opt-in Grove scheduler integration.
	if ptr.Deref(config.Orchestrators.VolcanoScheduler.Enabled, false) {
		volcanoAvailable, detectErr := detectAPIAvailability(ctx, mgr.GetConfig(), "scheduling.volcano.sh", "", "")
		if detectErr != nil {
			return Gates{}, detectErr
		}
		if gates.VolcanoScheduler, err = resolve(new(true), volcanoAvailable,
			"Volcano scheduler integration is explicitly enabled in config but the Volcano API group was not detected in the cluster"); err != nil {
			return Gates{}, err
		}
	}

	kaiSchedulerAvailable, err := detectAPIAvailability(ctx, mgr.GetConfig(), "scheduling.run.ai", "", "")
	if err != nil {
		return Gates{}, err
	}
	if gates.KaiScheduler, err = resolve(config.Orchestrators.KaiScheduler.Enabled, kaiSchedulerAvailable,
		"Kai-scheduler is explicitly enabled in config but the scheduling.run.ai API group was not detected in the cluster"); err != nil {
		return Gates{}, err
	}
	draAvailable, err := detectAPIAvailability(
		ctx,
		mgr.GetConfig(),
		resourcev1.SchemeGroupVersion.Group,
		resourcev1.SchemeGroupVersion.Version,
		"",
	)
	if err != nil {
		return Gates{}, err
	}
	if gates.DRA, err = resolve(config.DRA.Enabled, draAvailable,
		"DRA is explicitly enabled in config but the resource.k8s.io/v1 API was not detected in the cluster (requires Kubernetes 1.34+)"); err != nil {
		return Gates{}, err
	}
	if config.ServiceMesh.IsEnabled() {
		istioAvailable, detectErr := DetectIstioDestinationRuleAvailability(ctx, mgr.GetConfig())
		if detectErr != nil {
			return Gates{}, detectErr
		}
		if gates.Istio, err = resolve(config.ServiceMesh.Enabled, istioAvailable,
			"service mesh is explicitly enabled in config but the networking.istio.io DestinationRule API was not detected in the cluster"); err != nil {
			return Gates{}, err
		}
	}

	// Export Global Router pools wherever the cluster serves the ServiceExport API, at
	// the version it serves: each DynamoPoolRelay says whether its pool is exported.
	if gates.ServiceExportVersion, gates.ClusterPropertyVersion, err = resolveMultiClusterExport(
		ctx, mgr.GetConfig(), config.MultiCluster.MCSImplementation,
	); err != nil {
		return Gates{}, err
	}
	gates.MultiClusterExport = gates.ServiceExportVersion != ""

	logValues := make([]any, 0, 2*len(allNames))
	for _, name := range allNames {
		logValues = append(logValues, string(name), gates.Enabled(name))
	}
	log.FromContext(ctx).Info("Resolved operator feature gates", logValues...)
	return gates, nil
}

// DetectInferencePoolAvailability checks whether the Gateway API Inference Extension is registered.
func DetectInferencePoolAvailability(ctx context.Context, mgr ctrl.Manager) (bool, error) {
	return detectAPIAvailability(ctx, mgr.GetConfig(), "inference.networking.k8s.io", "", "")
}

// detectAPIAvailability reports whether an API group, version, or resource is discoverable.
// An empty version checks only the group. An empty resource checks the group and optional version.
// A nil cfg is supported and returns an error because discovery is unavailable.
func detectAPIAvailability(ctx context.Context, cfg *rest.Config, group, version, resource string) (bool, error) {
	if resource != "" {
		return detectAPIResourcesAvailability(ctx, cfg, group, version, resource)
	}

	logger := log.FromContext(ctx)
	logValues := []any{"group", group}
	if version != "" {
		logValues = append(logValues, "version", version)
	}
	if cfg == nil {
		return false, errors.New("API detection failed, no discovery client available")
	}

	// Create a client for direct API resource discovery.
	discoveryClient, err := discovery.NewDiscoveryClientForConfig(cfg)
	if err != nil {
		return false, fmt.Errorf("create API discovery client: %w", err)
	}

	// Group-only detection uses the server group index and optionally matches a served version.
	apiGroups, err := discoveryClient.ServerGroups()
	if err != nil {
		return false, fmt.Errorf("list server API groups: %w", err)
	}
	available := apiGroupServesVersion(apiGroups, group, version)
	logger.Info("API availability detected", append(logValues, "available", available)...)
	return available, nil
}

// detectAPIResourcesAvailability reports whether every named resource is
// discoverable from one group-version response.
func detectAPIResourcesAvailability(
	ctx context.Context,
	cfg *rest.Config,
	group string,
	version string,
	resources ...string,
) (bool, error) {
	logger := log.FromContext(ctx)
	logValues := []any{"group", group, "version", version, "resources", resources}
	if cfg == nil {
		return false, errors.New("API detection failed, no discovery client available")
	}
	if version == "" {
		return false, errors.New("API resource detection requires a version")
	}
	if len(resources) == 0 {
		return false, errors.New("API resource detection requires at least one resource")
	}

	// Query the group version once so related feature prerequisites are observed atomically.
	discoveryClient, err := discovery.NewDiscoveryClientForConfig(cfg)
	if err != nil {
		return false, fmt.Errorf("create API discovery client: %w", err)
	}
	// Query the exact group version and distinguish absence from discovery failures.
	groupVersion := group + "/" + version
	apiResourceList, err := discoveryClient.ServerResourcesForGroupVersion(groupVersion)
	if apierrors.IsNotFound(err) {
		logger.Info("API availability detected", append(logValues, "available", false)...)
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("discover %s API resources: %w", groupVersion, err)
	}

	// Require every requested resource from the same discovery observation.
	found := make(map[string]struct{}, len(apiResourceList.APIResources))
	for _, candidate := range apiResourceList.APIResources {
		found[candidate.Name] = struct{}{}
	}
	for _, resource := range resources {
		if _, ok := found[resource]; !ok {
			logger.Info("API availability detected", append(logValues, "available", false)...)
			return false, nil
		}
	}
	logger.Info("API availability detected", append(logValues, "available", true)...)
	return true, nil
}

// resolve uses auto-detection when unset, disables on false, and requires availability on true.
func resolve(configured *bool, available bool, unavailableMessage string) (bool, error) {
	if configured == nil {
		return available, nil
	}
	if !*configured {
		return false, nil
	}
	if !available {
		return false, errors.New(unavailableMessage)
	}
	return true, nil
}

// DetectIstioDestinationRuleAvailability checks whether DestinationRule is registered.
func DetectIstioDestinationRuleAvailability(ctx context.Context, cfg *rest.Config) (bool, error) {
	return detectAPIAvailability(ctx, cfg, "networking.istio.io", "v1beta1", "destinationrules")
}

func apiGroupServesVersion(apiGroups *metav1.APIGroupList, groupName, version string) bool {
	if apiGroups == nil {
		return false
	}
	for _, group := range apiGroups.Groups {
		if group.Name != groupName {
			continue
		}
		if version == "" {
			return true
		}
		for _, served := range group.Versions {
			if served.Version == version {
				return true
			}
		}
		return false
	}
	return false
}

// Enabled reports whether name is enabled.
func (g Gates) Enabled(name Name) bool {
	value := reflect.ValueOf(g)
	typeOfGates := value.Type()
	for i := 0; i < value.NumField(); i++ {
		if typeOfGates.Field(i).Tag.Get("json") == string(name) {
			return value.Field(i).Bool()
		}
	}
	panic(fmt.Sprintf("unknown feature gate %q", name))
}

type gateContextKey struct{}

// WithGate attaches the effective feature gates to a request context.
func WithGate(ctx context.Context, gate Gate) context.Context {
	if gate == nil {
		panic("feature gate must not be nil")
	}
	return context.WithValue(ctx, gateContextKey{}, gate)
}

// GateFrom returns the effective feature gates from a request context.
func GateFrom(ctx context.Context) (Gate, bool) {
	gate, ok := ctx.Value(gateContextKey{}).(Gate)
	return gate, ok
}

// MustGateFrom returns the effective feature gates or panics when none are attached.
// Prefer it when a gate is required so broken context plumbing fails immediately.
func MustGateFrom(ctx context.Context) Gate {
	gate, ok := GateFrom(ctx)
	if !ok {
		panic("feature gate missing from context")
	}
	return gate
}
