// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	awsRoCEClass            = "roce.networking.k8s.aws"
	nscaleIBClass           = "rdma.nscale.com"
	draNetDriver            = "dra.net"
	draNetIfName            = "dra.net/ifName"
	legacyGPUClass          = "gpu-legacy.nvidia.com"
	legacyGPUResource       = "nvidia.com/gpu"
	legacyGPUDriver         = "gpu.nvidia.com"
	computeDomainAPIVersion = "resource.nvidia.com/v1beta1"
	computeDomainClass      = "compute-domain-default-channel.nvidia.com"
	computeDomainDriver     = "compute-domain.nvidia.com"
	computeDomainKind       = "ComputeDomain"
	computeDomainClaimAlias = "compute-domain-channel"
	mnnvlEnv                = "UCX_CUDA_IPC_ENABLE_MNNVL"
	cudaTransport           = "cuda"
)

// Compile only the selector forms used to establish driver and device identity.
var (
	driverEquality = regexp.MustCompile(`^device\.driver\s*==\s*("[a-z0-9.-]+"|'[a-z0-9.-]+')$`)
	deviceEquality = regexp.MustCompile(`^device\.attributes\[("[a-z0-9.-]+"|'[a-z0-9.-]+')\]\.([A-Za-z_][A-Za-z0-9_]*)\s*==\s*("[A-Za-z0-9_ ./:-]*"|'[A-Za-z0-9_ ./:-]*'|true|false|-?(0|[1-9][0-9]*))$`)
)

type deviceAttributeMatch struct {
	key   resourcev1.QualifiedName
	value string
}

type deviceInventory struct {
	count int64
	roots map[string]int64
}

// deviceCounts returns advertised, not free, devices from complete node-local
// driver pools. An empty driver is inferred only from a DeviceClass selector.
// An empty interface list accepts all devices that match the DeviceClass.
// The Kubernetes reader must be non-nil.
func deviceCounts(ctx context.Context, reader client.Reader, className, driver string, interfaces []string) (map[string]deviceInventory, error) {
	// Match the class before counting devices from a driver that may publish more than one fabric.
	var class resourcev1.DeviceClass
	if err := reader.Get(ctx, client.ObjectKey{Name: className}, &class); err != nil {
		return nil, fmt.Errorf("read network DeviceClass %q: %w", className, err)
	}
	return advertisedDeviceCounts(ctx, reader, &class, driver, interfaces)
}

// legacyGPUCounts checks for the Nscale extended resource bridge without
// changing the worker's scalar GPU request. reader must be non-nil.
func legacyGPUCounts(ctx context.Context, reader client.Reader) (map[string]deviceInventory, error) {
	// An ambiguous mapping can allocate from a different class than the one inspected.
	var classes resourcev1.DeviceClassList
	if err := reader.List(ctx, &classes); err != nil {
		return nil, fmt.Errorf("list DeviceClasses for legacy GPU requests: %w", err)
	}
	var mapping *resourcev1.DeviceClass
	for i := range classes.Items {
		class := &classes.Items[i]
		if ptr.Deref(class.Spec.ExtendedResourceName, "") != legacyGPUResource {
			continue
		}
		if mapping != nil || class.Name != legacyGPUClass {
			return nil, fmt.Errorf("DeviceClass %q conflicts with the expected %q mapping for %s", class.Name, legacyGPUClass, legacyGPUResource)
		}
		mapping = class
	}
	if mapping == nil {
		return nil, fmt.Errorf("DeviceClass %q must map extended resource %s", legacyGPUClass, legacyGPUResource)
	}
	return advertisedDeviceCounts(ctx, reader, mapping, legacyGPUDriver, nil)
}

// advertisedDeviceCounts uses a previously read DeviceClass. reader and class must be non-nil.
func advertisedDeviceCounts(ctx context.Context, reader client.Reader, class *resourcev1.DeviceClass, driver string, interfaces []string) (map[string]deviceInventory, error) {
	if !class.DeletionTimestamp.IsZero() {
		return nil, fmt.Errorf("DeviceClass %q is being deleted", class.Name)
	}
	classDriver, attributes, err := networkClassSelectors(class)
	if err != nil {
		return nil, err
	}
	if driver != "" && driver != classDriver {
		return nil, fmt.Errorf("DeviceClass %q selects driver %q, expected %q", class.Name, classDriver, driver)
	}
	if len(interfaces) != 0 && classDriver != draNetDriver {
		return nil, fmt.Errorf("interface selection requires DeviceClass %q to use driver %s", class.Name, draNetDriver)
	}

	// Retain only the newest generation of each pool, regardless of informer order.
	var resources resourcev1.ResourceSliceList
	if err := reader.List(ctx, &resources); err != nil {
		return nil, fmt.Errorf("list ResourceSlices for driver %q: %w", classDriver, err)
	}
	pools := map[string][]*resourcev1.ResourceSlice{}
	for i := range resources.Items {
		item := &resources.Items[i]
		spec := &item.Spec
		if spec.Driver != classDriver {
			continue
		}
		current := pools[spec.Pool.Name]
		if len(current) == 0 || spec.Pool.Generation > current[0].Spec.Pool.Generation {
			current = nil
		}
		if len(current) == 0 || spec.Pool.Generation == current[0].Spec.Pool.Generation {
			pools[spec.Pool.Name] = append(current, item)
		}
	}

	// A partially observed pool does not contribute to node capacity.
	counts := map[string]deviceInventory{}
	seenInterfaces := map[[2]string]bool{}
	duplicateInterfaces := map[string]string{}
	for _, pool := range pools {
		node, inventory, approved := countNetworkPool(pool, classDriver, attributes, interfaces)
		for _, name := range approved {
			key := [2]string{node, name}
			if seenInterfaces[key] {
				if previous := duplicateInterfaces[node]; previous == "" || name < previous {
					duplicateInterfaces[node] = name
				}
			}
			seenInterfaces[key] = true
		}
		if inventory.count == 0 {
			continue
		}

		// Merge distinct pools on the same node, keeping root counts tied to eligible devices.
		current := counts[node]
		if current.roots == nil {
			inventory.count += current.count
			counts[node] = inventory
			continue
		}
		current.count += inventory.count
		for root, count := range inventory.roots {
			current.roots[root] += count
		}
		counts[node] = current
	}

	// The claim selector would match both records for the same physical interface.
	for node := range duplicateInterfaces {
		delete(counts, node)
	}
	if len(counts) == 0 {
		if len(duplicateInterfaces) > 0 {
			node := slices.Min(slices.Collect(maps.Keys(duplicateInterfaces)))
			return nil, fmt.Errorf("DeviceClass %q matches duplicate approved interface %q on node %q", class.Name, duplicateInterfaces[node], node)
		}
		return nil, fmt.Errorf("DeviceClass %q has no matching devices in complete node-local ResourceSlice pools for driver %q", class.Name, classDriver)
	}
	return counts, nil
}

// networkClassSelectors supports conjunctions of simple driver and scalar
// attribute comparisons. Unsupported CEL cannot be used as capacity evidence.
// class must be non-nil.
func networkClassSelectors(class *resourcev1.DeviceClass) (string, []deviceAttributeMatch, error) {
	var driver string
	var attributes []deviceAttributeMatch

	// Require a positive driver equality so the claim cannot select another driver's devices.
	for _, selector := range class.Spec.Selectors {
		if selector.CEL == nil {
			return "", nil, fmt.Errorf("network DeviceClass %q has an unsupported selector", class.Name)
		}
		for part := range strings.SplitSeq(selector.CEL.Expression, "&&") {
			part = strings.TrimSpace(part)
			switch {
			case driverEquality.MatchString(part):
				name := strings.Trim(driverEquality.FindStringSubmatch(part)[1], `"'`)
				if driver != "" && driver != name {
					return "", nil, fmt.Errorf("network DeviceClass %q selects conflicting drivers", class.Name)
				}
				driver = name
			case deviceEquality.MatchString(part):
				fields := deviceEquality.FindStringSubmatch(part)
				key := resourcev1.QualifiedName(strings.Trim(fields[1], `"'`) + "/" + fields[2])
				attributes = append(attributes, deviceAttributeMatch{key: key, value: fields[3]})
			default:
				return "", nil, fmt.Errorf("network DeviceClass %q has an unsupported device selector %q", class.Name, part)
			}
		}
	}
	if driver == "" {
		return "", nil, fmt.Errorf("network DeviceClass %q does not select a specific driver", class.Name)
	}

	// The AWS driver publishes different device types under the same driver name.
	required := map[string]deviceAttributeMatch{
		awsRoCEClass:   {key: "dra.vpc.amazonaws.com/deviceType", value: "roce"},
		legacyGPUClass: {key: "gpu.nvidia.com/type", value: "gpu"},
	}
	if want, exists := required[class.Name]; exists && !slices.ContainsFunc(attributes, func(match deviceAttributeMatch) bool {
		return match.key == want.key && strings.Trim(match.value, `"'`) == want.value
	}) {
		if class.Name == awsRoCEClass {
			return "", nil, fmt.Errorf("network DeviceClass %q must select the AWS RoCE device type", class.Name)
		}
		return "", nil, fmt.Errorf("DeviceClass %q must select full %s devices", class.Name, legacyGPUDriver)
	}
	return driver, attributes, nil
}

// countNetworkPool accepts the single-node pools used by the supported drivers.
// The pool must contain one or more slices from the same driver and generation.
func countNetworkPool(pool []*resourcev1.ResourceSlice, driver string, attributes []deviceAttributeMatch, interfaces []string) (string, deviceInventory, []string) {
	// Skip pool transitions and node selectors that cannot prove node-local capacity.
	node := ptr.Deref(pool[0].Spec.NodeName, "")
	if node == "" || int64(len(pool)) != pool[0].Spec.Pool.ResourceSliceCount {
		return "", deviceInventory{}, nil
	}

	// Count exclusive devices once. Exclude shared, tainted, or partitioned devices.
	seen := map[string]bool{}
	var inventory deviceInventory
	var approved []string
	for _, slice := range pool {
		if !slice.DeletionTimestamp.IsZero() || ptr.Deref(slice.Spec.NodeName, "") != node || slice.Spec.Pool.ResourceSliceCount != int64(len(pool)) {
			return "", deviceInventory{}, nil
		}
		for _, device := range slice.Spec.Devices {
			if device.Name == "" || seen[device.Name] {
				return "", deviceInventory{}, nil
			}
			seen[device.Name] = true
			if !matchesNetworkDevice(device, driver, attributes) {
				continue
			}
			if len(interfaces) != 0 {
				ifName := deviceAttribute(device, driver, draNetIfName).StringValue
				if ifName == nil || !slices.Contains(interfaces, *ifName) {
					continue
				}
				approved = append(approved, *ifName)
			}
			if len(device.Taints) != 0 || len(device.ConsumesCounters) != 0 || ptr.Deref(device.AllowMultipleAllocations, false) {
				continue
			}
			inventory.count++

			// Unqualified attributes are driver-specific and cannot prove a shared PCIe root.
			if root := device.Attributes[pcieRoot].StringValue; root != nil && strings.TrimSpace(*root) != "" {
				if inventory.roots == nil {
					inventory.roots = map[string]int64{}
				}
				inventory.roots[*root]++
			}
		}
	}
	return node, inventory, approved
}

func matchesNetworkDevice(device resourcev1.Device, driver string, attributes []deviceAttributeMatch) bool {
	for _, match := range attributes {
		attr := deviceAttribute(device, driver, match.key)
		switch match.value[0] {
		case '"', '\'':
			if attr.StringValue == nil || *attr.StringValue != match.value[1:len(match.value)-1] {
				return false
			}
		case 't', 'f':
			if attr.BoolValue == nil || strconv.FormatBool(*attr.BoolValue) != match.value {
				return false
			}
		default:
			if attr.IntValue == nil || strconv.FormatInt(*attr.IntValue, 10) != match.value {
				return false
			}
		}
	}
	return true
}

// deviceAttribute resolves unqualified ResourceSlice attributes under the driver prefix.
func deviceAttribute(device resourcev1.Device, driver string, key resourcev1.QualifiedName) resourcev1.DeviceAttribute {
	attr, found := device.Attributes[key]
	if !found {
		if field, local := strings.CutPrefix(string(key), driver+"/"); local {
			return device.Attributes[resourcev1.QualifiedName(field)]
		}
	}
	return attr
}

// interfaceSelector restricts allocation to the same interfaces used to count
// capacity. An empty or nil list leaves the request unrestricted.
func interfaceSelector(interfaces []string) []resourcev1.DeviceSelector {
	if len(interfaces) == 0 {
		return nil
	}
	quoted := slices.Clone(interfaces)
	slices.Sort(quoted)
	quoted = slices.Compact(quoted)
	for i, name := range quoted {
		quoted[i] = strconv.Quote(name)
	}
	const attr = `device.attributes["dra.net"].ifName`
	expression := fmt.Sprintf("has(%s) && %s in [%s]", attr, attr, strings.Join(quoted, ", "))
	return []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{Expression: expression}}}
}

// collectiveWorker recognizes a multinode aggregate worker with a shared
// leader/follower template. c must be non-nil.
func collectiveWorker(c *v1beta1.DynamoComponentDeploymentSharedSpec) bool {
	return c.ComponentType == v1beta1.ComponentTypeWorker && c.IsMultinode() && len(c.Roles) == 0
}

// sharedKVDomain resolves only the KV peers. Each collective group checks its
// own domain separately. reader and dgd must be non-nil.
func sharedKVDomain(ctx context.Context, reader client.Reader, dgd *v1beta1.DynamoGraphDeployment, profile config.NetworkProfile) (bool, error) {
	// A compatible explicit opt-out keeps full RDMA sizing for every KV peer.
	var workers []*v1beta1.DynamoComponentDeploymentSharedSpec
	var enabled, disabled bool
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if component.ComponentType != v1beta1.ComponentTypePrefill && component.ComponentType != v1beta1.ComponentTypeDecode {
			continue
		}
		workers = append(workers, component)
		value, set, err := workerMNNVL(dgd.Spec.Env, component)
		if err != nil {
			return false, err
		}
		enabled = enabled || value
		disabled = disabled || (set && !value)
	}
	if enabled && disabled {
		return false, fmt.Errorf("configure %s consistently on all prefill and decode workers", mnnvlEnv)
	}
	if disabled || len(workers) == 0 {
		return false, nil
	}
	// Elastic domains have no global readiness barrier. DRA starts each Pod after its local IMEX daemon.
	if profile.VerifiedIMEX || profile.CreateComputeDomain {
		return true, nil
	}

	// Only a matching channel on every worker can constrain the whole graph.
	var sharedTemplate string
	var domainID types.UID
	for _, component := range workers {
		template, uid, err := computeDomainChannel(ctx, reader, dgd.Namespace, component)
		if err != nil {
			return false, err
		}
		if template == "" {
			if enabled {
				return false, fmt.Errorf("worker %q must mount a ComputeDomain channel ResourceClaimTemplate in its main container", component.ComponentName)
			}
			return false, nil
		}
		if domainID != "" && (uid != domainID || template != sharedTemplate) {
			return false, fmt.Errorf("all workers must mount the same ComputeDomain channel ResourceClaimTemplate")
		}
		sharedTemplate, domainID = template, uid
	}

	// User-forced CUDA IPC cannot be deferred safely on a pending domain.
	ready, err := activeDomain(ctx, reader, dgd.Namespace, sharedTemplate, domainID)
	if err == nil && !ready && enabled {
		return false, fmt.Errorf("remove explicit %s while the ComputeDomain is pending so workers can join with RDMA", mnnvlEnv)
	}
	return ready, err
}

// activeDomain verifies a mounted channel against its live owner. It returns
// false without error when the channel is valid and the domain is pending.
// reader must be non-nil.
func activeDomain(ctx context.Context, reader client.Reader, namespace, sharedTemplate string, domainID types.UID) (bool, error) {
	// The driver embeds the ComputeDomain UID in the workload claim configuration.
	list := &unstructured.UnstructuredList{}
	list.SetAPIVersion(computeDomainAPIVersion)
	list.SetKind(computeDomainKind + "List")
	if err := reader.List(ctx, list, client.InNamespace(namespace)); err != nil {
		return false, fmt.Errorf("list ComputeDomains in namespace %q: %w", namespace, err)
	}
	for _, domain := range list.Items {
		if domain.GetUID() != domainID {
			continue
		}
		template, ready, err := domainTemplate(&domain)
		if err != nil {
			return false, err
		}
		if template == sharedTemplate {
			return ready, nil
		}
	}
	return false, fmt.Errorf("ResourceClaimTemplate %q does not match an active ComputeDomain in namespace %q", sharedTemplate, namespace)
}

// applyDomain binds an administrator-selected domain to participating workers on
// the rendering copy and reports readiness. reader and graph must be non-nil.
func applyDomain(ctx context.Context, reader client.Reader, graph *v1beta1.DynamoGraphDeployment, name string) (bool, error) {
	// Workers need the channel before a driver-managed domain can become Ready.
	domain := &unstructured.Unstructured{}
	domain.SetAPIVersion(computeDomainAPIVersion)
	domain.SetKind(computeDomainKind)
	key := client.ObjectKey{Namespace: graph.Namespace, Name: name}
	if err := reader.Get(ctx, key, domain); err != nil {
		return false, fmt.Errorf("read ComputeDomain %q: %w", key, err)
	}
	return bindDomain(ctx, reader, graph, domain)
}

// bindDomain validates the driver's UID binding before attaching it to a private graph copy.
// reader, graph and domain must be non-nil.
func bindDomain(ctx context.Context, reader client.Reader, graph *v1beta1.DynamoGraphDeployment, domain *unstructured.Unstructured) (bool, error) {
	templateName, ready, err := domainTemplate(domain)
	if err != nil {
		return false, err
	}

	// The selected channel must exist and refer to the live ComputeDomain UID.
	var template resourcev1.ResourceClaimTemplate
	key := client.ObjectKey{Namespace: graph.Namespace, Name: templateName}
	if err := reader.Get(ctx, key, &template); err != nil {
		return false, fmt.Errorf("read ComputeDomain channel template %q: %w", key, err)
	}
	requests := template.Spec.Spec.Devices.Requests
	if !template.DeletionTimestamp.IsZero() || len(requests) != 1 || requests[0].Exactly == nil ||
		requests[0].Exactly.DeviceClassName != computeDomainClass {
		return false, fmt.Errorf("ComputeDomain channel template %q needs one active channel request", key)
	}
	if ptr.Deref(requests[0].Exactly.AdminAccess, false) {
		return false, fmt.Errorf("ComputeDomain channel template %q requests AdminAccess", key)
	}
	uid, err := computeDomainUID(&template, requests[0].Name)
	if err != nil {
		return false, err
	}
	if uid != domain.GetUID() {
		return false, fmt.Errorf("ComputeDomain channel template %q refers to a different domain UID", key)
	}

	// Retain an explicitly mounted compatible channel and reject other domain choices.
	for i := range graph.Spec.Components {
		component := &graph.Spec.Components[i]
		collective := collectiveWorker(component)
		if !collective && component.ComponentType != v1beta1.ComponentTypePrefill && component.ComponentType != v1beta1.ComponentTypeDecode {
			continue
		}
		mounted, _, err := computeDomainChannel(ctx, reader, graph.Namespace, component)
		if err != nil {
			return false, err
		}
		if mounted != "" && mounted != templateName {
			return false, fmt.Errorf("worker %q mounts a different ComputeDomain channel", component.ComponentName)
		}
		if mounted != "" {
			continue
		}

		// Do not overwrite a Pod or container binding that uses the same alias.
		main := dynamo.GetMainContainer(component)
		pod := &component.PodTemplate.Spec
		if slices.ContainsFunc(pod.ResourceClaims, func(claim corev1.PodResourceClaim) bool {
			return claim.Name == computeDomainClaimAlias || ptr.Deref(claim.ResourceClaimTemplateName, "") == templateName
		}) || slices.ContainsFunc(main.Resources.Claims, func(claim corev1.ResourceClaim) bool {
			return claim.Name == computeDomainClaimAlias
		}) {
			return false, fmt.Errorf("worker %q has a conflicting ComputeDomain channel claim binding", component.ComponentName)
		}
		pod.ResourceClaims = append(pod.ResourceClaims, corev1.PodResourceClaim{
			Name: computeDomainClaimAlias, ResourceClaimTemplateName: new(templateName),
		})
		main.Resources.Claims = append(main.Resources.Claims, corev1.ResourceClaim{Name: computeDomainClaimAlias})
	}
	return ready, nil
}

// domainTemplate reads the channel definition and readiness of a non-deleting
// NVIDIA ComputeDomain v1beta1. domain must be non-nil.
func domainTemplate(domain *unstructured.Unstructured) (string, bool, error) {
	template, _, err := unstructured.NestedString(domain.Object, "spec", "channel", "resourceClaimTemplate", "name")
	if domain.GetUID() == "" || domain.GetDeletionTimestamp() != nil || err != nil || template == "" {
		return "", false, fmt.Errorf("ComputeDomain %q needs an active channel ResourceClaimTemplate", client.ObjectKeyFromObject(domain))
	}
	status, _, err := unstructured.NestedString(domain.Object, "status", "status")
	if err != nil || (status != "" && status != "NotReady" && status != "Ready") {
		return "", false, fmt.Errorf("ComputeDomain %q reports invalid status", client.ObjectKeyFromObject(domain))
	}
	return template, status == "Ready", nil
}

// workerMNNVL reads explicit global and main-container settings. It returns
// whether MNNVL is enabled and whether the user set it. component must be non-nil.
func workerMNNVL(graphEnv []corev1.EnvVar, component *v1beta1.DynamoComponentDeploymentSharedSpec) (bool, bool, error) {
	// Find the final value in the layers that Dynamo passes to the main container.
	layers := [][]corev1.EnvVar{graphEnv}
	if main := dynamo.GetMainContainer(component); main != nil {
		layers = append(layers, main.Env)
	}
	var setting, tls corev1.EnvVar
	for _, layer := range layers {
		for _, env := range layer {
			switch env.Name {
			case mnnvlEnv:
				setting = env
			case "UCX_TLS":
				tls = env
			}
		}
	}

	// Accept only opt-in or opt-out values with a known boolean meaning.
	if setting.ValueFrom == nil {
		switch strings.ToLower(setting.Value) {
		case "y", "yes":
			// The injected UCX defaults include CUDA IPC. A worker override must still enable it for NVLink.
			if tls.Name != "" && (tls.ValueFrom != nil || !slices.ContainsFunc(strings.Split(tls.Value, ","), func(transport string) bool {
				return transport == "cuda_ipc" || transport == cudaTransport
			})) {
				return false, true, fmt.Errorf("worker %q must include cuda_ipc or cuda in UCX_TLS to use %s", component.ComponentName, mnnvlEnv)
			}
			return true, true, nil
		case "", "n", "no":
			return false, setting.Name != "", nil
		}
	}
	return false, true, fmt.Errorf("worker %q must use a literal yes or no for %s", component.ComponentName, mnnvlEnv)
}

// computeDomainChannel returns the template name and referenced domain UID from
// the main container's workload channel claim, or empty values if none is
// mounted. reader and component must be non-nil.
func computeDomainChannel(ctx context.Context, reader client.Reader, namespace string, component *v1beta1.DynamoComponentDeploymentSharedSpec) (string, types.UID, error) {
	main := dynamo.GetMainContainer(component)
	if main == nil {
		return "", "", fmt.Errorf("worker %q has no main container for its ComputeDomain channel", component.ComponentName)
	}
	pod := &component.PodTemplate.Spec

	// Identify the driver's workload channel template through its exact device request.
	var channelTemplate string
	var channelUID types.UID
	for _, claim := range pod.ResourceClaims {
		index := slices.IndexFunc(main.Resources.Claims, func(item corev1.ResourceClaim) bool {
			return item.Name == claim.Name
		})
		if index < 0 || claim.ResourceClaimTemplateName == nil {
			continue
		}
		ref := client.ObjectKey{Namespace: namespace, Name: *claim.ResourceClaimTemplateName}
		var template resourcev1.ResourceClaimTemplate
		if err := reader.Get(ctx, ref, &template); err != nil {
			return "", "", fmt.Errorf("read worker %q ResourceClaimTemplate %q: %w", component.ComponentName, ref.Name, err)
		}
		for _, req := range template.Spec.Spec.Devices.Requests {
			containerRequest := main.Resources.Claims[index].Request
			if req.Exactly == nil || req.Exactly.DeviceClassName != computeDomainClass {
				continue
			}
			if ptr.Deref(req.Exactly.AdminAccess, false) {
				return "", "", fmt.Errorf("ComputeDomain channel template %q requests AdminAccess", ref)
			}
			if channelTemplate != "" || !template.DeletionTimestamp.IsZero() ||
				(containerRequest != "" && containerRequest != req.Name) {
				return "", "", fmt.Errorf("worker %q must mount exactly one active ComputeDomain channel", component.ComponentName)
			}
			uid, err := computeDomainUID(&template, req.Name)
			if err != nil {
				return "", "", err
			}
			channelTemplate, channelUID = ref.Name, uid
		}
	}
	return channelTemplate, channelUID, nil
}

// computeDomainUID parses the workload channel configuration generated by the
// NVIDIA driver. template must be non-nil.
func computeDomainUID(template *resourcev1.ResourceClaimTemplate, request string) (types.UID, error) {
	var uid types.UID
	for _, config := range template.Spec.Spec.Devices.Config {
		opaque := config.Opaque
		if opaque == nil || opaque.Driver != computeDomainDriver || (len(config.Requests) > 0 && !slices.Contains(config.Requests, request)) {
			continue
		}
		var params struct {
			APIVersion string    `json:"apiVersion"`
			Kind       string    `json:"kind"`
			DomainID   types.UID `json:"domainID"`
		}
		if err := json.Unmarshal(opaque.Parameters.Raw, &params); err != nil || params.APIVersion != computeDomainAPIVersion || params.Kind != "ComputeDomainChannelConfig" || params.DomainID == "" || uid != "" {
			return "", fmt.Errorf("ResourceClaimTemplate %q has invalid or ambiguous ComputeDomain channel parameters", template.Name)
		}
		uid = params.DomainID
	}
	if uid == "" {
		return "", fmt.Errorf("ResourceClaimTemplate %q has no ComputeDomain channel parameters", template.Name)
	}
	return uid, nil
}
