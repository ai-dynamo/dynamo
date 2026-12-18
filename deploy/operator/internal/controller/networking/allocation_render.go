// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

const (
	claimName        = "dynamo-network"
	interfaces       = "networking.gke.io/interfaces"
	defaultInterface = "networking.gke.io/default-interface"
)

// domainName keeps a stable channel across replica changes. dgd must be non-nil and persisted.
func domainName(dgd *v1beta1.DynamoGraphDeployment) string {
	hash := sha256.Sum256([]byte(dgd.UID))
	return fmt.Sprintf("dynamo-nvlink-%x", hash[:10])
}

// renderDomain isolates recreated DGDs. dgd must be non-nil and persisted.
func renderDomain(dgd *v1beta1.DynamoGraphDeployment, clique string) *unstructured.Unstructured {
	// The driver owns the channel template. Kubernetes collects the domain with its graph.
	name := domainName(dgd)
	domain := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": computeDomainAPIVersion, "kind": computeDomainKind,
		"metadata": map[string]any{"namespace": dgd.Namespace, "name": name},
		"spec": map[string]any{
			"numNodes": int64(0),
			"channel": map[string]any{
				"allocationMode":        "Single",
				"resourceClaimTemplate": map[string]any{"name": name + "-channel"},
			},
		},
	}}
	domain.SetAnnotations(map[string]string{domainClique: clique})
	domain.SetOwnerReferences([]metav1.OwnerReference{*metav1.NewControllerRef(dgd, v1beta1.DynamoGraphDeploymentGVK)})
	return domain
}

// renderTemplate gives immutable requests distinct names across rollouts. The
// template is shared, but Kubernetes creates a separate claim per Pod. dgd must be non-nil.
func renderTemplate(dgd *v1beta1.DynamoGraphDeployment, profile config.NetworkProfile, count int64, paired bool) *resourcev1.ResourceClaimTemplate {
	t := &resourcev1.ResourceClaimTemplate{}
	t.Namespace = dgd.Namespace
	t.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(dgd, v1beta1.DynamoGraphDeploymentGVK)}
	devices := &t.Spec.Spec.Devices
	nic := resourcev1.ExactDeviceRequest{
		DeviceClassName: profile.DeviceClassName, Selectors: interfaceSelector(profile.Interfaces), AllocationMode: resourcev1.DeviceAllocationModeExactCount, Count: count,
	}
	if paired {
		// One constraint per pair lets different GPUs use different roots.
		root := resourcev1.FullyQualifiedName(pcieRoot)
		nic.Count = 1
		for i := range count {
			gpuName, nicName := fmt.Sprintf("gpu-%d", i), fmt.Sprintf("nic-%d", i)
			devices.Requests = append(devices.Requests,
				resourcev1.DeviceRequest{Name: gpuName, Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: legacyGPUClass, AllocationMode: resourcev1.DeviceAllocationModeExactCount, Count: 1}},
				resourcev1.DeviceRequest{Name: nicName, Exactly: nic.DeepCopy()},
			)
			devices.Constraints = append(devices.Constraints, resourcev1.DeviceConstraint{Requests: []string{gpuName, nicName}, MatchAttribute: &root})
		}
	} else {
		devices.Requests = []resourcev1.DeviceRequest{{Name: "network", Exactly: &nic}}
	}
	encoded, _ := json.Marshal(devices)
	hash := sha256.Sum256(append([]byte(dgd.UID), encoded...))
	t.Name = fmt.Sprintf("dynamo-net-%x", hash[:10])
	return t
}

// explicitCount validates the existing scalar allocation, including both halves of GKE networks.
func explicitCount(resources corev1.ResourceRequirements, profile config.NetworkProfile) (int64, error) {
	explicit := map[corev1.ResourceName]int64{}
	for _, list := range []corev1.ResourceList{resources.Limits, resources.Requests} {
		for key, quantity := range list {
			name := string(key)
			if name != efa && !strings.HasPrefix(name, "rdma/") && !strings.HasPrefix(name, gke) && !strings.HasPrefix(name, "rdma_shared_device") && !strings.HasPrefix(name, "nvidia.com/rdma") {
				continue
			}
			count, ok := quantity.AsInt64()
			if !ok || count <= 0 || explicit[key] != 0 && explicit[key] != count {
				return 0, fmt.Errorf("invalid or conflicting requests and limits for %s", key)
			}
			if name != profile.ResourceName && !(strings.HasPrefix(name, gke) && len(profile.Networks) > 0 && count == 1) {
				return 0, fmt.Errorf("resource %s conflicts with network profile %s", key, profile.Name)
			}
			explicit[key] = count
		}
	}
	if len(profile.Networks) == 0 {
		return explicit[corev1.ResourceName(profile.ResourceName)], nil
	}

	// Only an exact prefix of the ordered network list has an unambiguous mapping.
	count := len(explicit) / 2
	if count > len(profile.Networks) || len(explicit)%2 != 0 {
		return 0, fmt.Errorf("GKE requires matching network and IP resources")
	}
	for _, network := range profile.Networks[:count] {
		if explicit[corev1.ResourceName(gke+network)] != 1 || explicit[corev1.ResourceName(gke+network+".IP")] != 1 {
			return 0, fmt.Errorf("GKE allocation conflicts with network %s or its IP resource", network)
		}
	}
	return int64(count), nil
}

// size chooses an explicit count before applying pool policy. component must be non-nil.
func (p pool) size(component *v1beta1.DynamoComponentDeploymentSharedSpec, gpus, explicit int64, nvlink bool) (int64, error) {
	if gpus <= 0 || gpus > p.gpus || p.devices <= 0 {
		return 0, fmt.Errorf("cannot size %d GPUs against %d GPUs and %d network devices per host in %s", gpus, p.gpus, p.devices, p.profile.Name)
	}
	count := explicit
	if component.Experimental != nil && component.Experimental.Networking != nil {
		override := int64(component.Experimental.Networking.DevicesPerPod)
		if override <= 0 || count != 0 && count != override {
			return 0, fmt.Errorf("devicesPerPod %d conflicts with explicit allocation %d", override, count)
		}
		count = override
	}
	if count == 0 {
		count = int64(p.profile.DevicesPerPod)
	}

	// Named networks attach in pairs. Scalar IB capacity counts the selected plugin's units.
	if count == 0 {
		switch {
		case len(p.profile.Networks) > 0:
			if gpus != p.gpus {
				return 0, fmt.Errorf("set devicesPerPod for named networks with %d of %d GPUs in %s", gpus, p.gpus, p.profile.Name)
			}
			count = p.devices
		case nvlink:
			count = 1
		default:
			// One template serves every replica. Rounding up can overbook a host.
			if p.devices > math.MaxInt64/gpus {
				return 0, fmt.Errorf("network capacity in %s is too large to calculate a device count", p.profile.Name)
			}
			count = gpus * p.devices / p.gpus
			if count == 0 {
				return 0, fmt.Errorf("share below one device for %d of %d GPUs and %d eligible devices in %s, set devicesPerPod or request more GPUs", gpus, p.gpus, p.devices, p.profile.Name)
			}
		}
	}
	if count <= 0 || count > p.devices {
		return 0, fmt.Errorf("requested %d devices per Pod but pool %s advertises %d", count, p.profile.Name, p.devices)
	}
	return count, nil
}

// applyAllocation mutates only the private rendering copy. template and main must be non-nil.
// An empty claim reference means scalar allocation or a validated user-managed claim.
func applyAllocation(template *corev1.PodTemplateSpec, main *corev1.Container, annotations map[string]string, p config.NetworkProfile, count int64, claim string) error {
	pod := &template.Spec
	if pod.NodeSelector == nil {
		pod.NodeSelector = map[string]string{}
	}
	maps.Copy(pod.NodeSelector, p.NodeSelector)

	// Do not mix an explicit interface attachment with a different fabric.
	for _, key := range []string{interfaces, defaultInterface, "k8s.v1.cni.cncf.io/networks"} {
		if (template.Annotations[key] != "" || annotations[key] != "") && (len(p.Networks) == 0 || key == "k8s.v1.cni.cncf.io/networks") {
			return fmt.Errorf("explicit network annotation %s conflicts with %s", key, p.Name)
		}
	}
	if claim != "" {
		pod.ResourceClaims = append(pod.ResourceClaims, corev1.PodResourceClaim{Name: claimName, ResourceClaimTemplateName: &claim})
		main.Resources.Claims = append(main.Resources.Claims, corev1.ResourceClaim{Name: claimName})
	}
	if p.DeviceClassName != "" {
		return nil
	}

	// GKE binds a named interface and its IP resource together.
	for _, list := range []*corev1.ResourceList{&main.Resources.Requests, &main.Resources.Limits} {
		if *list == nil {
			*list = corev1.ResourceList{}
		}
		if p.ResourceName != "" {
			(*list)[corev1.ResourceName(p.ResourceName)] = *resource.NewQuantity(count, resource.DecimalSI)
			continue
		}
		for _, network := range p.Networks[:count] {
			(*list)[corev1.ResourceName(gke+network)] = resource.MustParse("1")
			(*list)[corev1.ResourceName(gke+network+".IP")] = resource.MustParse("1")
		}
	}
	if len(p.Networks) == 0 {
		return nil
	}

	// Preserve an equivalent explicit binding, including nondefault RDMA interface names.
	type attachment struct {
		InterfaceName string `json:"interfaceName"`
		Network       string `json:"network"`
	}
	want := []attachment{{"eth0", "default"}}
	for i, network := range p.Networks[:count] {
		want = append(want, attachment{fmt.Sprintf("rdma%d", i), network})
	}
	if template.Annotations == nil {
		template.Annotations = map[string]string{}
	}
	existing := maps.Clone(annotations)
	if existing == nil {
		existing = map[string]string{}
	}
	maps.Copy(existing, template.Annotations)
	if value, ok := existing[defaultInterface]; ok && value != "eth0" {
		return fmt.Errorf("GKE default interface must be eth0")
	}
	if raw, ok := existing[interfaces]; ok {
		var actual []attachment
		if json.Unmarshal([]byte(raw), &actual) != nil || len(actual) != len(want) || actual[0] != want[0] {
			return fmt.Errorf("explicit GKE interfaces do not match the requested networks")
		}
		var names []string
		for i, a := range actual {
			if a.Network != want[i].Network || a.InterfaceName == "" || slices.Contains(names, a.InterfaceName) {
				return fmt.Errorf("conflicting GKE interface for %s", want[i].Network)
			}
			names = append(names, a.InterfaceName)
		}
	} else {
		encoded, _ := json.Marshal(want)
		template.Annotations[interfaces] = string(encoded)
	}
	template.Annotations[defaultInterface] = "eth0"
	return nil
}
