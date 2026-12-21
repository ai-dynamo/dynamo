// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"path"
	"slices"
	"strings"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	runtimeAlias    = "runtime.dynamo.invalid/vllm:1.8.0"
	standardRuntime = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0"
)

// ErrNoFabric distinguishes absence of a fabric from a broken or ambiguous one.
var ErrNoFabric = errors.New("no supported high-speed networking devices advertised")

// AutomaticCandidate limits new automatic enrollment to direct vLLM disaggregation
// or an implicit multinode GPU worker. dgd must be non-nil.
func AutomaticCandidate(dgd *v1beta1.DynamoGraphDeployment) bool {
	var prefill, decode, collective bool
	for i := range dgd.Spec.Components {
		c := &dgd.Spec.Components[i]
		if collectiveWorker(c) {
			collective = true
		} else if c.ComponentType == v1beta1.ComponentTypePrefill {
			prefill = true
		} else if c.ComponentType == v1beta1.ComponentTypeDecode {
			decode = true
		} else {
			continue
		}
		main := dynamo.GetMainContainer(c)
		if main == nil || len(main.Command) == 0 || main.Resources.Limits.Name(gpu, "").Sign() <= 0 || dynamo.GetComponentDynamoSidecar(c) != nil {
			return false
		}
		argv := slices.Concat(main.Command, main.Args)
		if len(argv) < 3 || (path.Base(argv[0]) != "python3" && path.Base(argv[0]) != "python") || argv[1] != "-m" || argv[2] != "dynamo.vllm" {
			return false
		}
		if !collectiveWorker(c) {
			role, err := disaggregationRole(c, argv)
			if err != nil {
				return false
			}
			if _, _, err := parseConnector(argv, role, false); err != nil {
				return false
			}
		}
	}
	return collective && !prefill && !decode || prefill && decode && !collective
}

// OrdinaryWorkers expands the reserved runtime alias only. All literal images
// retain the original rendering path. dgd must be non-nil.
func OrdinaryWorkers(dgd *v1beta1.DynamoGraphDeployment) *v1beta1.DynamoGraphDeployment {
	graph := dgd
	for i := range dgd.Spec.Components {
		c := &dgd.Spec.Components[i]
		if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(c) {
			continue
		}
		main := dynamo.GetMainContainer(c)
		if main == nil || main.Image != runtimeAlias {
			continue
		}
		if graph == dgd {
			graph = dgd.DeepCopy()
		}
		main = dynamo.GetMainContainer(&graph.Spec.Components[i])
		main.Image = standardRuntime

		// vLLM disaggregation still requires a connector when the operator selects no fabric.
		if !collectiveWorker(c) {
			argv := slices.Concat(main.Command, main.Args)
			if _, idx, err := runtimeFlag(argv, kvTransferConfigFlag); err == nil && idx < 0 {
				role := "kv_producer"
				if c.ComponentType == v1beta1.ComponentTypeDecode {
					role = "kv_consumer"
				}
				main.Args = append(main.Args, kvTransferConfigFlag, fmt.Sprintf(`{"kv_connector":"NixlConnector","kv_role":%q}`, role))
			}
		}
	}
	return graph
}

// Reconciler resolves the whole graph before writing any claim template.
type Reconciler struct {
	Reader   client.Reader
	Writer   client.Writer
	Profiles []config.NetworkProfile
	DRA      bool
	Auto     bool
}

// Reconcile returns a rendering copy and a summary for NetworkingResolved.
// The input DGD and both clients must be non-nil.
func (r Reconciler) Reconcile(ctx context.Context, dgd *v1beta1.DynamoGraphDeployment) (*v1beta1.DynamoGraphDeployment, string, error) {
	if dgd.Spec.Experimental != nil && dgd.Spec.Experimental.Networking != nil && dgd.Spec.Experimental.Networking.ClassName != "high-speed" {
		return nil, "", fmt.Errorf("only networking class high-speed is supported")
	}
	if err := validateProfiles(r.Profiles); err != nil {
		return nil, "", err
	}

	// A profile selects eligible nodes. It cannot substitute for actual devices.
	var nodes corev1.NodeList
	if err := r.Reader.List(ctx, &nodes); err != nil {
		return nil, "", fmt.Errorf("list GPU nodes for networking: %w", err)
	}
	if len(nodes.Items) == 0 {
		return nil, "", fmt.Errorf("waiting for GPU nodes to establish networking capabilities")
	}
	inv := inventory{reader: r.Reader, nodes: nodes.Items, profiles: r.Profiles, dra: r.DRA, counts: map[string]map[string]deviceInventory{}}
	if err := inv.selectIB(dgd); err != nil {
		return nil, "", err
	}
	// The graph must share one fabric, even when worker placement differs.
	selected, err := inv.graphPool(ctx, dgd)
	if err != nil {
		return nil, "", err
	}
	// Domain placement and channel bindings belong only to the rendered workers.
	graph := dgd.DeepCopy()
	if len(r.Profiles) == 0 && selected.profile.Name == "gke-roce" {
		applyGKEWorkerTolerations(graph, nodes.Items, selected.profile.NodeSelector)
	}
	selected, err = r.reconcileDomain(ctx, &inv, graph, selected)
	if err != nil {
		return nil, "", err
	}
	profile := selected.profile
	nvlink, domainStatus, err := r.prepareKVDomain(ctx, graph, profile)
	if err != nil {
		return nil, "", err
	}
	var summary []string
	templates := map[string]*resourcev1.ResourceClaimTemplate{}
	kv := "none"
	for i := range graph.Spec.Components {
		component := &graph.Spec.Components[i]
		if component.ComponentType != v1beta1.ComponentTypePrefill && component.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(component) {
			continue
		}
		localKV := nvlink && !collectiveWorker(component)
		if !collectiveWorker(component) {
			kv = profile.Transport
			if localKV {
				kv = "NVLink eligible + " + profile.Transport
			}
		}

		// Local expert traffic never reduces the RDMA budget for remote KV peers.
		if component.IsMultinode() {
			eligible, err := inv.collectiveDomain(ctx, graph.Namespace, component, profile)
			if err != nil {
				return nil, "", fmt.Errorf("worker %s collectives: %w", component.ComponentName, err)
			}
			mode := "unchanged"
			if eligible {
				mode, err = applyCollectiveDefaults(graph.Spec.Env, dynamo.GetMainContainer(component))
				if err != nil {
					return nil, "", fmt.Errorf("worker %s collectives: %w", component.ComponentName, err)
				}
			}
			summary = append(summary, component.ComponentName+" collectives="+mode)
		}
		count, template, err := inv.prepareWorker(ctx, graph, component, selected, localKV)
		if err != nil {
			return nil, "", fmt.Errorf("worker %s: %w", component.ComponentName, err)
		}
		allocation := fmt.Sprintf("%s=%d", component.ComponentName, count)
		if template != nil {
			templates[template.Name] = template
			if len(template.Spec.Spec.Devices.Constraints) > 0 {
				allocation += " (PCIe root pairing requested)"
			}
		}
		summary = append(summary, allocation)
	}

	if err := r.ensureTemplates(ctx, dgd, templates); err != nil {
		return nil, "", err
	}
	return graph, fmt.Sprintf("%s (%s), KV=%s%s, devices per Pod: %s", profile.Name, profile.Transport, kv, domainStatus, strings.Join(summary, ", ")), nil
}

// selectIB applies an explicit resource on either peer to the whole graph. dgd must be non-nil.
func (inv *inventory) selectIB(dgd *v1beta1.DynamoGraphDeployment) error {
	for i := range dgd.Spec.Components {
		c := &dgd.Spec.Components[i]
		if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(c) {
			continue
		}
		main := dynamo.GetMainContainer(c)
		if main == nil {
			continue // graphPool reports invalid worker templates.
		}
		for _, key := range []corev1.ResourceName{ib, sharedIB} {
			_, requested := main.Resources.Requests[key]
			_, limited := main.Resources.Limits[key]
			if !requested && !limited {
				continue
			}
			if inv.requestedIB != "" && inv.requestedIB != string(key) {
				return fmt.Errorf("conflicting InfiniBand resources %s and %s", inv.requestedIB, key)
			}
			inv.requestedIB = string(key)
		}
	}
	return nil
}

// prepareKVDomain validates placement before sizing any worker. graph must be a non-nil rendering copy.
func (r Reconciler) prepareKVDomain(ctx context.Context, graph *v1beta1.DynamoGraphDeployment, profile config.NetworkProfile) (bool, string, error) {
	var domainStatus string
	if profile.ComputeDomainName != "" {
		if !r.DRA {
			return false, "", fmt.Errorf("computeDomainName requires DRA")
		}
		ready, err := applyDomain(ctx, r.Reader, graph, profile.ComputeDomainName)
		if err != nil {
			return false, "", err
		}
		if !ready {
			domainStatus = ", ComputeDomain " + profile.ComputeDomainName + " pending"
		}
	} else if profile.CreateComputeDomain {
		domainStatus = ", elastic ComputeDomain " + domainName(graph)
	} else if profile.VerifiedIMEX {
		domainStatus = ", administrator-verified IMEX"
	}
	nvlink, err := sharedKVDomain(ctx, r.Reader, graph, profile)
	if err != nil {
		return false, "", err
	}
	if nvlink && ((!r.DRA && !profile.VerifiedIMEX) || profile.Transport == transportEFA) {
		return false, "", fmt.Errorf("multi-node NVLink KV requires UCX and a ComputeDomain or verified IMEX")
	}

	// KV peers span the graph. Collectives are scoped to each multinode worker group.
	if (nvlink || profile.ComputeDomainName != "") && !confinedToClique(graph, profile.NodeSelector) {
		return false, "", fmt.Errorf("multi-node NVLink requires graph-local workers pinned to the same nvidia.com/gpu.clique")
	}
	return nvlink, domainStatus, nil
}

// ensureTemplates writes claims only after every worker resolved. dgd must be non-nil.
func (r Reconciler) ensureTemplates(ctx context.Context, dgd *v1beta1.DynamoGraphDeployment, templates map[string]*resourcev1.ResourceClaimTemplate) error {
	// Never adopt or replace another owner's immutable claim. Old revisions stay valid for draining Pods.
	for _, name := range slices.Sorted(maps.Keys(templates)) {
		desired := templates[name]
		var current resourcev1.ResourceClaimTemplate
		err := r.Reader.Get(ctx, client.ObjectKeyFromObject(desired), &current)
		switch {
		case apierrors.IsNotFound(err):
			if err := r.Writer.Create(ctx, desired); err != nil {
				return fmt.Errorf("create network ResourceClaimTemplate %s: %w", name, err)
			}
		case err != nil:
			return fmt.Errorf("read network ResourceClaimTemplate %s: %w", name, err)
		case !current.DeletionTimestamp.IsZero() || !metav1.IsControlledBy(&current, dgd) || !equality.Semantic.DeepEqual(current.Spec, desired.Spec):
			return fmt.Errorf("conflicting owner or allocation on network ResourceClaimTemplate %s", name)
		}
	}
	return nil
}

// collectiveDomain checks the channel of one multinode group independently of KV peers.
// component must be non-nil and have a shared Pod template.
func (inv *inventory) collectiveDomain(ctx context.Context, namespace string, component *v1beta1.DynamoComponentDeploymentSharedSpec, profile config.NetworkProfile) (bool, error) {
	if profile.VerifiedIMEX || profile.CreateComputeDomain {
		return true, nil
	}
	template, uid, err := computeDomainChannel(ctx, inv.reader, namespace, component)
	if err != nil || template == "" {
		return false, err
	}
	const clique = "nvidia.com/gpu.clique"
	if !inv.dra || component.PodTemplate.Spec.NodeSelector[clique] == "" && profile.NodeSelector[clique] == "" {
		return false, fmt.Errorf("a mounted channel requires DRA and a group pinned to one %s", clique)
	}
	return activeDomain(ctx, inv.reader, namespace, template, uid)
}

// graphPool intersects the eligible placement of every participant. dgd must be non-nil.
func (inv *inventory) graphPool(ctx context.Context, dgd *v1beta1.DynamoGraphDeployment) (pool, error) {
	var selected pool
	var prefill, decode, collective, withoutFabric bool
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		switch component.ComponentType {
		case v1beta1.ComponentTypePrefill:
			prefill = true
		case v1beta1.ComponentTypeDecode:
			decode = true
		case v1beta1.ComponentTypeWorker:
			if !collectiveWorker(component) {
				continue
			}
			collective = true
		default:
			if component.Experimental != nil && component.Experimental.Networking != nil {
				return pool{}, fmt.Errorf("only prefill and decode support devicesPerPod")
			}
			continue
		}
		gpus, err := workerGPUCount(component)
		if err != nil {
			return pool{}, err
		}
		p, err := inv.resolvePool(ctx, &component.PodTemplate.Spec, gpus)
		if errors.Is(err, ErrNoFabric) {
			withoutFabric = true
			continue
		}
		if err != nil {
			return pool{}, fmt.Errorf("worker %s: %w", component.ComponentName, err)
		}
		if selected.profile.Name != "" && (p.profile.Name != selected.profile.Name || !maps.Equal(p.profile.NodeSelector, selected.profile.NodeSelector) || p.gpus != selected.gpus || p.devices != selected.devices || p.pairable != selected.pairable) {
			return pool{}, fmt.Errorf("prefill and decode require one compatible GPU pool, found %s and %s", selected.profile.Name, p.profile.Name)
		}
		selected = p
	}
	if withoutFabric {
		if selected.profile.Name != "" {
			return pool{}, fmt.Errorf("workers match incompatible pools with and without high-speed networking")
		}
		return pool{}, ErrNoFabric
	}
	if collective && (prefill || decode) {
		return pool{}, fmt.Errorf("configure collective and disaggregated groups in separate graphs")
	}
	if !collective && (!prefill || !decode) {
		return pool{}, fmt.Errorf("high-speed requires both prefill and decode workers")
	}
	return selected, nil
}

// workerGPUCount validates the scalar per-host GPU budget. component must be non-nil.
func workerGPUCount(component *v1beta1.DynamoComponentDeploymentSharedSpec) (int64, error) {
	main := dynamo.GetMainContainer(component)
	if main == nil || len(component.Roles) != 0 || component.Experimental != nil && (component.Experimental.GPUMemoryService != nil || component.Experimental.Checkpoint != nil && component.Experimental.Checkpoint.Enabled) {
		return 0, fmt.Errorf("worker %s requires one shared Pod template with main, without GPU sharing or checkpointing", component.ComponentName)
	}

	// Only standard scalar GPUs have a tested sizing rule here.
	gpus, err := dra.ExtractGPUCountFromResourceRequirements(main.Resources)
	request, declared := main.Resources.Requests[gpu]
	if err != nil || gpus <= 0 || main.Resources.Limits.Name(gpu, "").Value() != int64(gpus) || declared && request.CmpInt64(int64(gpus)) != 0 {
		return 0, fmt.Errorf("worker %s requires a positive integer nvidia.com/gpu limit and matching request", component.ComponentName)
	}
	return int64(gpus), nil
}

// confinedToClique requires a hard constraint on all graph-local peers. graph must be non-nil.
func confinedToClique(graph *v1beta1.DynamoGraphDeployment, selector map[string]string) bool {
	const key = "nvidia.com/gpu.clique"
	clique := selector[key]
	for _, c := range graph.Spec.Components {
		if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(&c) {
			continue
		}
		value := c.PodTemplate.Spec.NodeSelector[key]
		if value == "" {
			value = selector[key]
		}
		if c.GlobalDynamoNamespace || value == "" || clique != "" && value != clique {
			return false
		}
		clique = value
	}
	return clique != ""
}

// prepareWorker mutates a private rendering copy. graph and component must be non-nil.
// A nil template means this worker does not need an operator-managed claim.
func (inv *inventory) prepareWorker(ctx context.Context, graph *v1beta1.DynamoGraphDeployment, component *v1beta1.DynamoComponentDeploymentSharedSpec, p pool, localKV bool) (int64, *resourcev1.ResourceClaimTemplate, error) {
	profile := p.profile
	main := dynamo.GetMainContainer(component)
	pod := &component.PodTemplate.Spec
	gpus := main.Resources.Limits.Name(gpu, "").Value()
	explicit, err := explicitCount(main.Resources, profile)
	if err != nil {
		return 0, nil, err
	}
	claimed, err := inv.explicitClaim(ctx, graph.Namespace, pod, main, profile)
	if err != nil {
		return 0, nil, err
	}
	count, err := p.size(component, gpus, max(explicit, claimed), localKV)
	if err != nil {
		return 0, nil, err
	}

	// Resolve only the reserved opt-in alias. An explicit image is never rewritten.
	standardAllowed := profile.ResourceName != sharedIB || standardSharedIBRuntime(profile.NodeSelector)
	if main.Image == runtimeAlias {
		if component.RuntimeVersionOverride != "" {
			return 0, nil, fmt.Errorf("the pool runtime alias cannot use runtimeVersionOverride")
		}
		main.Image = profile.WorkerImage
		if main.Image == "" && standardAllowed {
			main.Image = standardRuntime
			if profile.ResourceName == efa {
				main.Image += "-efa"
			}
		}
		tag, trusted := strings.CutPrefix(main.Image, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:")
		if !trusted || tag == "" || strings.ContainsAny(tag, "/:@ \t\n\r") {
			return 0, nil, fmt.Errorf("configure a pinned NVIDIA vllm-runtime workerImage for profile %s", profile.Name)
		}
		if _, err := runtimeversion.ParseImageVersion(main.Image); err != nil {
			return 0, nil, err
		}
	}
	if !standardAllowed && main.Image == standardRuntime {
		return 0, nil, fmt.Errorf("the default runtime is unverified on shared IB, select a compatible worker image")
	}

	// Keep the user's claim alias and allocation when both layers already agree.
	var template *resourcev1.ResourceClaimTemplate
	var ref string
	if profile.DeviceClassName != "" && claimed == 0 {
		paired := p.pairable && !localKV && !collectiveWorker(component) && len(pod.ResourceClaims) == 0 &&
			count == gpus && count <= resourcev1.DeviceRequestsMaxSize/2 && count <= resourcev1.DeviceConstraintsMaxSize
		template = renderTemplate(graph, profile, count, paired)
		if paired {
			// The joint claim replaces only the rendering copy's scalar GPU allocation.
			delete(main.Resources.Requests, gpu)
			delete(main.Resources.Limits, gpu)
		}
		ref = template.Name
	}
	if err := applyAllocation(component.PodTemplate, main, graph.Spec.Annotations, profile, count, ref); err != nil {
		return 0, nil, err
	}
	// A standalone model-parallel group needs no KV connector.
	if !collectiveWorker(component) {
		if err := applyRuntime(graph, component, profile.Transport, profile.GIDIndex, localKV); err != nil {
			return 0, nil, err
		}
	}
	return count, template, nil
}

// explicitClaim accepts a mounted, exact network request or a separate ComputeDomain channel.
// pod and main must be non-nil.
func (inv *inventory) explicitClaim(ctx context.Context, namespace string, pod *corev1.PodSpec, main *corev1.Container, profile config.NetworkProfile) (int64, error) {
	class := profile.DeviceClassName
	var count int64
	if len(pod.ResourceClaims) != len(main.Resources.Claims) {
		return 0, fmt.Errorf("declare matching Pod and main container claims")
	}
	for _, claim := range pod.ResourceClaims {
		index := slices.IndexFunc(main.Resources.Claims, func(c corev1.ResourceClaim) bool { return c.Name == claim.Name })
		if index < 0 || claim.ResourceClaimTemplateName == nil {
			return 0, fmt.Errorf("claim %s needs a mounted per-Pod ResourceClaimTemplate", claim.Name)
		}
		var t resourcev1.ResourceClaimTemplate
		if err := inv.reader.Get(ctx, client.ObjectKey{Namespace: namespace, Name: *claim.ResourceClaimTemplateName}, &t); err != nil {
			return 0, fmt.Errorf("read claim %s: %w", claim.Name, err)
		}
		requests := t.Spec.Spec.Devices.Requests
		if !t.DeletionTimestamp.IsZero() || len(requests) != 1 || requests[0].Exactly == nil {
			return 0, fmt.Errorf("claim %s requires one active exact device request", claim.Name)
		}
		request := requests[0].Exactly
		if request.AdminAccess != nil && *request.AdminAccess {
			return 0, fmt.Errorf("claim %s requests AdminAccess", claim.Name)
		}
		if request.DeviceClassName == computeDomainClass && claim.Name != claimName {
			if !inv.dra || profile.VerifiedIMEX {
				return 0, fmt.Errorf("claim %s conflicts with the selected IMEX policy or missing DRA", claim.Name)
			}
			continue
		}
		if class == "" || class != request.DeviceClassName || count != 0 || main.Resources.Claims[index].Request != "" && main.Resources.Claims[index].Request != requests[0].Name {
			return 0, fmt.Errorf("claim %s conflicts with the selected fabric", claim.Name)
		}
		expected := resourcev1.ExactDeviceRequest{DeviceClassName: class, Selectors: interfaceSelector(profile.Interfaces), AllocationMode: resourcev1.DeviceAllocationModeExactCount, Count: request.Count}
		if request.Count <= 0 || !equality.Semantic.DeepEqual(request, &expected) || len(t.Spec.Spec.Devices.Config) > 0 || len(t.Spec.Spec.Devices.Constraints) > 0 {
			return 0, fmt.Errorf("claim %s requires a plain ExactCount allocation", claim.Name)
		}
		count = request.Count
	}
	return count, nil
}
