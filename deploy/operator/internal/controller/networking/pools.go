// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/component-helpers/scheduling/corev1/nodeaffinity"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	gpu           = "nvidia.com/gpu"
	product       = "nvidia.com/gpu.product"
	efa           = "vpc.amazonaws.com/efa"
	ib            = "rdma/ib"
	sharedIB      = "rdma/shared_ib"
	gke           = "networking.gke.io.networks/"
	awsDriver     = "dra.networking.k8s.aws"
	pcieRoot      = "resource.kubernetes.io/pcieRoot"
	transportRoCE = "ucx-roce"
	transportEFA  = "libfabric-efa"
	transportIB   = "ucx-ib"
)

// inventory caches class observations for the duration of one reconciliation.
type inventory struct {
	reader          client.Reader
	nodes           []corev1.Node
	profiles        []config.NetworkProfile
	dra             bool
	preferredClique string
	requestedIB     string
	counts          map[string]map[string]deviceInventory
}

type pool struct {
	profile       config.NetworkProfile
	gpus, devices int64
	pairable      bool
}

// Require complete, one-to-one PCIe roots on this host before replacing a scalar GPU request.
func matchingRoots(gpus, nics deviceInventory) bool {
	return gpus.count > 0 && gpus.count == nics.count && int64(len(gpus.roots)) == gpus.count && maps.Equal(gpus.roots, nics.roots)
}

// poolLabels returns stable pool labels, never a host or a transient readiness label.
// node must be non-nil.
func poolLabels(node *corev1.Node) map[string]string {
	selector := map[string]string{}
	for _, key := range []string{"eks.amazonaws.com/nodegroup", "karpenter.sh/nodepool", "cloud.google.com/gke-nodepool", "cloud.google.com/gke-accelerator", "kubernetes.azure.com/agentpool", "nscale.com/nodepool", corev1.LabelInstanceTypeStable, product} {
		if value := node.Labels[key]; value != "" {
			selector[key] = value
		}
	}
	return selector
}

// builtinProfile uses the provider as a hint and requires matching advertised devices below.
// node must be non-nil.
func builtinProfile(node *corev1.Node, dedicatedIBRequested bool) (config.NetworkProfile, error) {
	selector := poolLabels(node)
	provider, _, _ := strings.Cut(strings.ToLower(node.Spec.ProviderID), ":")
	aws := provider == "aws" || selector["eks.amazonaws.com/nodegroup"] != "" || node.Labels["eks.amazonaws.com/compute-type"] != ""
	gcp := provider == "gce" || selector["cloud.google.com/gke-nodepool"] != "" || selector["cloud.google.com/gke-accelerator"] != ""
	sku := strings.ToUpper(selector[product] + selector["cloud.google.com/gke-accelerator"])
	profile := config.NetworkProfile{ClassName: "high-speed", NodeSelector: selector}
	resources := node.Status.Allocatable

	// Do not resolve a node with conflicting provider or fabric signals.
	if aws && gcp {
		return profile, fmt.Errorf("missing or ambiguous GPU pool labels, configure a network profile")
	}
	var matches int
	if aws && (strings.Contains(sku, "GB300") || strings.HasPrefix(selector[corev1.LabelInstanceTypeStable], "p6e-gb300")) {
		profile.Name, profile.Transport, profile.DeviceClassName, profile.Driver = "aws-roce", transportRoCE, awsRoCEClass, awsDriver
		matches++
	}
	if resources.Name(efa, "").Sign() > 0 {
		profile.Name, profile.Transport, profile.ResourceName = "aws-efa", transportEFA, efa
		matches++
	}
	if gcp && strings.Contains(sku, "GB200") {
		// Identical GB200 pools may span separate cliques. Keep the hardware constraint
		// and let the graph select its clique after validating each host's capacity.
		if selector["cloud.google.com/gke-accelerator"] != "" {
			delete(selector, "cloud.google.com/gke-nodepool")
		}
		profile.Name, profile.Transport, profile.Networks = "gke-roce", transportRoCE, []string{"rdma-0", "rdma-1", "rdma-2", "rdma-3"}
		matches++
	}
	// The two IB plugins can expose the same rails. Other fabrics still conflict.
	shared := resources.Name(sharedIB, "").Sign() > 0
	dedicated := resources.Name(ib, "").Sign() > 0
	if shared && !(dedicated && dedicatedIBRequested) {
		profile.Name, profile.Transport, profile.ResourceName = "shared-ib", transportIB, sharedIB
		matches++
	} else if dedicated {
		profile.Name, profile.Transport, profile.ResourceName = "infiniband", transportIB, ib
		matches++
	}
	if matches == 0 {
		return profile, ErrNoFabric
	}
	if len(selector) == 0 || matches != 1 {
		return profile, fmt.Errorf("found %d candidate fabrics, narrow placement or configure a network profile", matches)
	}
	return profile, nil
}

// resolvePool intersects the worker's required placement with the operator's allowed pools.
// pod must be non-nil and have a main container.
func (inv *inventory) resolvePool(ctx context.Context, pod *corev1.PodSpec, gpus int64) (pool, error) {
	// Apply an explicit graph-wide fabric constraint before comparing candidate pools.
	var minIB int64
	if inv.requestedIB != "" {
		main := dynamo.GetMainContainerFromPodSpec(pod)
		explicit, err := explicitCount(main.Resources, config.NetworkProfile{Name: inv.requestedIB, ResourceName: inv.requestedIB})
		if err != nil {
			return pool{}, err
		}
		minIB = max(1, explicit)
	}

	// Consider all hosts which satisfy the worker's placement and allocation.
	required := nodeaffinity.GetRequiredNodeAffinity(&corev1.Pod{Spec: *pod})
	var selected pool
	var unsupported bool
	for i := range inv.nodes {
		node := &inv.nodes[i]
		scalarGPUs := node.Status.Allocatable.Name(gpu, "").Value()
		matches, err := inv.nodeFitsPool(node, pod, required, minIB)
		if err != nil {
			return pool{}, err
		}
		if !matches {
			continue
		}

		// An administrator allowlist disables automatic selection on unlisted nodes.
		profiles := inv.profiles
		if len(profiles) == 0 {
			if scalarGPUs < gpus {
				continue
			}
			p, err := builtinProfile(node, inv.requestedIB == ib)
			if err == ErrNoFabric {
				unsupported = true
				continue
			}
			if err != nil {
				return pool{}, fmt.Errorf("GPU node %s: %w", node.Name, err)
			}
			profiles = []config.NetworkProfile{p}
		}
		for _, p := range profiles {
			if !labels.SelectorFromSet(p.NodeSelector).Matches(labels.Set(node.Labels)) {
				continue
			}
			capacity, bridged, err := inv.gpuCapacity(ctx, node.Name, scalarGPUs, p.DeviceClassName)
			if err != nil {
				return pool{}, err
			}
			if capacity < gpus {
				continue
			}
			// Keep the default shared-IB image confined to the hardware that qualified it.
			if p.ResourceName == sharedIB && standardSharedIBRuntime(node.Labels) {
				p.NodeSelector = maps.Clone(p.NodeSelector)
				p.NodeSelector[product] = node.Labels[product]
				p.NodeSelector[corev1.LabelArchStable] = node.Labels[corev1.LabelArchStable]
			}
			if selected.profile.Name != "" && (selected.profile.Name != p.Name || !maps.Equal(selected.profile.NodeSelector, p.NodeSelector)) {
				return pool{}, fmt.Errorf("multiple matching GPU pools (%s and %s), narrow the worker nodeSelector or affinity", selected.profile.Name, p.Name)
			}
			count, err := inv.capacity(ctx, node, p)
			if err != nil {
				return pool{}, fmt.Errorf("pool %s, node %s: %w", p.Name, node.Name, err)
			}
			paired := bridged.count > 0 && matchingRoots(bridged, inv.counts[p.Name+"/"+p.DeviceClassName][node.Name])
			if selected.profile.Name != "" && (selected.gpus != capacity || selected.devices != count || selected.pairable != paired) {
				return pool{}, fmt.Errorf("inconsistent GPU or network capacity in pool %s, narrow placement", p.Name)
			}
			selected = pool{profile: p, gpus: capacity, devices: count, pairable: paired}
		}
	}
	if unsupported && selected.profile.Name != "" {
		return pool{}, fmt.Errorf("GPU pools with and without high-speed devices match, narrow worker placement")
	}
	if unsupported {
		return pool{}, ErrNoFabric
	}
	if selected.profile.Name == "" {
		if minIB > 0 {
			return pool{}, fmt.Errorf("no eligible host provides %d GPUs and at least %d %s", gpus, minIB, inv.requestedIB)
		}
		return pool{}, fmt.Errorf("no GPU pool matches required placement, %d GPUs and the configured profiles", gpus)
	}
	return selected, nil
}

// nodeFitsPool rejects hosts that cannot supply placement or explicitly selected IB.
// node and pod must be non-nil. minIB is zero for automatic fabric selection.
func (inv *inventory) nodeFitsPool(node *corev1.Node, pod *corev1.PodSpec, required nodeaffinity.RequiredNodeAffinity, minIB int64) (bool, error) {
	if node.Spec.Unschedulable || !node.DeletionTimestamp.IsZero() || (pod.NodeName != "" && node.Name != pod.NodeName) {
		return false, nil
	}
	matches, err := required.Match(node)
	if err != nil {
		return false, fmt.Errorf("invalid required node affinity: %w", err)
	}
	if minIB > 0 && node.Status.Allocatable.Name(corev1.ResourceName(inv.requestedIB), "").CmpInt64(minIB) < 0 {
		return false, nil
	}
	return matches, nil
}

// gpuCapacity inspects the DeviceClass bridge only when scalar capacity is absent.
func (inv *inventory) gpuCapacity(ctx context.Context, node string, scalar int64, class string) (int64, deviceInventory, error) {
	if scalar != 0 || class != nscaleIBClass || !inv.dra {
		return scalar, deviceInventory{}, nil
	}

	// Some Nscale pools expose the scalar GPU request through a DRA DeviceClass.
	if inv.counts[legacyGPUClass] == nil {
		counts, err := legacyGPUCounts(ctx, inv.reader)
		if err != nil {
			return 0, deviceInventory{}, err
		}
		inv.counts[legacyGPUClass] = counts
	}
	bridged := inv.counts[legacyGPUClass][node]
	return bridged.count, bridged, nil
}

func standardSharedIBRuntime(selector map[string]string) bool {
	return selector[corev1.LabelArchStable] == "amd64" && selector[product] == "NVIDIA-H200"
}

// capacity reads allocatable resources or proves per-node DRA capacity. node must be non-nil.
func (inv *inventory) capacity(ctx context.Context, node *corev1.Node, p config.NetworkProfile) (int64, error) {
	alloc := node.Status.Allocatable
	switch {
	case p.ResourceName != "":
		count := alloc.Name(corev1.ResourceName(p.ResourceName), "").Value()
		if count <= 0 {
			return 0, fmt.Errorf("missing allocatable resource %s", p.ResourceName)
		}
		return count, nil
	case len(p.Networks) > 0:
		for _, network := range p.Networks {
			for _, suffix := range []string{"", ".IP"} {
				key := corev1.ResourceName(gke + network + suffix)
				if alloc.Name(key, "").Sign() <= 0 {
					return 0, fmt.Errorf("missing allocatable resource %s", key)
				}
			}
		}
		return int64(len(p.Networks)), nil
	default:
		if !inv.dra {
			return 0, fmt.Errorf("DeviceClass %s requires resource.k8s.io/v1 and DRA enabled", p.DeviceClassName)
		}
		if p.DeviceClassName == awsRoCEClass {
			p.Driver = awsDriver
		}
		key := p.Name + "/" + p.DeviceClassName
		if _, ok := inv.counts[key]; !ok {
			counts, err := deviceCounts(ctx, inv.reader, p.DeviceClassName, p.Driver, p.Interfaces)
			if err != nil {
				return 0, err
			}
			inv.counts[key] = counts
		}
		count := inv.counts[key][node.Name].count
		if count == 0 {
			return 0, fmt.Errorf("no complete matching ResourceSlices for DeviceClass %s", p.DeviceClassName)
		}
		return count, nil
	}
}

// validateProfiles restricts the preview to the allocation and transport pairs it can render.
func validateProfiles(profiles []config.NetworkProfile) error {
	names := map[string]bool{}
	for _, p := range profiles {
		if p.Name == "" || names[p.Name] || p.ClassName != "high-speed" || len(p.NodeSelector) == 0 || p.DevicesPerPod < 0 {
			return fmt.Errorf("network profile %q requires a unique name, className high-speed, nodeSelector and nonnegative sizing", p.Name)
		}
		names[p.Name] = true
		if p.CreateComputeDomain && (p.ComputeDomainName != "" || p.VerifiedIMEX || p.Transport != transportRoCE || p.NodeSelector["nvidia.com/gpu.clique"] == "") {
			return fmt.Errorf("profile %q requires ucx-roce, one nvidia.com/gpu.clique and no computeDomainName or verifiedIMEX for createComputeDomain", p.Name)
		}
		if p.VerifiedIMEX && (p.ComputeDomainName != "" || p.ResourceName != sharedIB || p.NodeSelector["nvidia.com/gpu.clique"] == "") {
			return fmt.Errorf("profile %q requires one nvidia.com/gpu.clique and rdma/shared_ib without a ComputeDomain for verifiedIMEX", p.Name)
		}
		if (p.DeviceClassName == nscaleIBClass) != (len(p.Interfaces) > 0) || slices.Contains(p.Interfaces, "") {
			return fmt.Errorf("profile %q must limit rdma.nscale.com to approved interfaces, other classes cannot set interfaces", p.Name)
		}

		// Reject contradictory declarations even when a worker supplies an override.
		if !supportsProfileAllocation(p) {
			return fmt.Errorf("network profile %q has unsupported or conflicting allocation and transport", p.Name)
		}
	}
	return nil
}

// supportsProfileAllocation recognizes each supported fabric's allocation and transport pair.
func supportsProfileAllocation(p config.NetworkProfile) bool {
	switch {
	case p.DeviceClassName != "" && p.ResourceName == "" && len(p.Networks) == 0:
		return p.DeviceClassName == awsRoCEClass && p.Transport == transportRoCE && (p.Driver == "" || p.Driver == awsDriver) ||
			p.DeviceClassName == nscaleIBClass && p.Transport == transportIB
	case p.DeviceClassName == "" && p.Driver == "" && len(p.Networks) == 0:
		return p.ResourceName == efa && p.Transport == transportEFA && p.GIDIndex == nil ||
			(p.ResourceName == ib || p.ResourceName == sharedIB) && p.Transport == transportIB
	case p.DeviceClassName == "" && p.Driver == "" && p.ResourceName == "" && p.Transport == transportRoCE:
		return len(p.Networks) > 0 && !slices.Contains(p.Networks, "") && len(slices.Compact(slices.Sorted(slices.Values(p.Networks)))) == len(p.Networks)
	default:
		return false
	}
}
