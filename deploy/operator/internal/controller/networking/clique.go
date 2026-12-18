// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/labels"
	corehelpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/component-helpers/scheduling/corev1/nodeaffinity"
	"k8s.io/klog/v2"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const gpuCliqueLabel = "nvidia.com/gpu.clique"

type cliqueWorker struct {
	replicas, hostsPerReplica int64
	hosts                     map[string][]string
}

// preferNVLink narrows built-in RoCE placement when a single clique can fit the graph.
// An owned domain pins the deployment to its recorded clique. graph must be non-nil.
func (inv *inventory) preferNVLink(ctx context.Context, graph *v1beta1.DynamoGraphDeployment, selected pool) (pool, error) {
	unavailable := func() (pool, error) {
		if inv.preferredClique != "" {
			return selected, fmt.Errorf("cannot keep automatic NVLink placement in ComputeDomain clique %q", inv.preferredClique)
		}
		return selected, nil
	}
	p := selected.profile
	if len(inv.profiles) != 0 || !inv.dra || p.Transport != transportRoCE ||
		(p.Name != "aws-roce" && p.Name != "gke-roce") {
		return unavailable()
	}

	// The NVIDIA DeviceClass must select this driver's channels.
	var class resourcev1.DeviceClass
	if err := inv.reader.Get(ctx, client.ObjectKey{Name: computeDomainClass}, &class); err != nil {
		if apierrors.IsNotFound(err) || apierrors.IsForbidden(err) || meta.IsNoMatchError(err) {
			return unavailable()
		}
		return selected, fmt.Errorf("read ComputeDomain DeviceClass: %w", err)
	}
	driver, _, err := networkClassSelectors(&class)
	if err != nil || driver != computeDomainDriver || !class.DeletionTimestamp.IsZero() {
		return unavailable()
	}

	// Count only hosts in the resolved fabric pool. Existing claims and graph-external
	// peers retain their original scheduling behavior.
	cliques := map[string]map[string]int64{}
	for i := range inv.nodes {
		n := &inv.nodes[i]
		clique := n.Labels[gpuCliqueLabel]
		gpus := n.Status.Allocatable.Name(gpu, "").Value()
		if clique == "" || (inv.preferredClique != "" && clique != inv.preferredClique) ||
			gpus <= 0 || n.Spec.Unschedulable || !n.DeletionTimestamp.IsZero() ||
			!labels.SelectorFromSet(p.NodeSelector).Matches(labels.Set(n.Labels)) ||
			slices.ContainsFunc(n.Status.Conditions, func(c corev1.NodeCondition) bool {
				return c.Type == corev1.NodeReady && c.Status != corev1.ConditionTrue
			}) {
			continue
		}
		if cliques[clique] == nil {
			cliques[clique] = map[string]int64{}
		}
		cliques[clique][n.Name] = gpus
	}
	if len(cliques) == 0 {
		return unavailable()
	}

	// Reject graphs whose constraints we cannot prove safely from node inventory.
	workers := make([]cliqueWorker, 0, len(graph.Spec.Components))

	for i := range graph.Spec.Components {
		c := &graph.Spec.Components[i]
		if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(c) {
			continue
		}
		pod := &c.PodTemplate.Spec
		if c.GlobalDynamoNamespace || podUsesUnresolvedPlacement(pod) {
			return unavailable()
		}
		channel, _, err := computeDomainChannel(ctx, inv.reader, graph.Namespace, c)
		if err != nil {
			return selected, err
		}
		main := dynamo.GetMainContainer(c)
		if channel != "" || slices.ContainsFunc(pod.ResourceClaims, func(claim corev1.PodResourceClaim) bool {
			return claim.ResourceClaimName != nil && slices.ContainsFunc(main.Resources.Claims, func(mounted corev1.ResourceClaim) bool {
				return claim.Name == mounted.Name
			})
		}) {
			return unavailable()
		}
		if !collectiveWorker(c) {
			enabled, set, err := workerMNNVL(graph.Spec.Env, c)
			if err != nil || set && !enabled {
				return unavailable()
			}
			if _, err := requireCuMemAllocator(slices.Concat(main.Command, main.Args)); err != nil {
				return unavailable()
			}
			defaults, err := ucxRuntimeDefaults(p.Transport, p.GIDIndex, true)
			if err != nil {
				return unavailable()
			}
			if _, err := resolveRuntimeEnv(graph.Spec.Env, main.Env, defaults); err != nil {
				return unavailable()
			}
		}

		gpus, err := workerGPUCount(c)
		if err != nil {
			return selected, err
		}
		worker := cliqueWorker{replicas: 1, hostsPerReplica: int64(c.GetNumberOfNodes()), hosts: map[string][]string{}}
		if c.Replicas != nil {
			worker.replicas = int64(*c.Replicas)
		}
		required := nodeaffinity.GetRequiredNodeAffinity(&corev1.Pod{Spec: *pod})
		for i := range inv.nodes {
			node := &inv.nodes[i]
			clique := node.Labels[gpuCliqueLabel]
			if cliques[clique][node.Name] < gpus {
				continue
			}
			matches, err := inv.nodeFitsPool(node, pod, required, 0)
			if err != nil {
				return selected, err
			}
			if _, untolerated := corehelpers.FindMatchingUntoleratedTaint(klog.Background(), node.Spec.Taints, pod.Tolerations, func(t *corev1.Taint) bool {
				return t.Effect == corev1.TaintEffectNoSchedule || t.Effect == corev1.TaintEffectNoExecute
			}, false); matches && !untolerated {
				worker.hosts[clique] = append(worker.hosts[clique], node.Name)
			}
		}
		workers = append(workers, worker)
	}

	// Sort the cliques so informer order cannot change the initial choice.
	for _, clique := range slices.Sorted(maps.Keys(cliques)) {
		if cliqueFitsWorkers(clique, workers, inv.preferredClique != "") {
			selected.profile.NodeSelector = maps.Clone(p.NodeSelector)
			if selected.profile.NodeSelector == nil {
				selected.profile.NodeSelector = map[string]string{}
			}
			selected.profile.NodeSelector[gpuCliqueLabel] = clique
			selected.profile.CreateComputeDomain = true
			return selected, nil
		}
	}
	return unavailable()
}

// podUsesUnresolvedPlacement rejects hard topology that requires looking at existing Pods.
// pod must be non-nil.
func podUsesUnresolvedPlacement(pod *corev1.PodSpec) bool {
	if slices.ContainsFunc(pod.TopologySpreadConstraints, func(c corev1.TopologySpreadConstraint) bool {
		return c.WhenUnsatisfiable == corev1.DoNotSchedule
	}) {
		return true
	}
	if pod.Affinity == nil {
		return false
	}
	if a := pod.Affinity.PodAffinity; a != nil && len(a.RequiredDuringSchedulingIgnoredDuringExecution) > 0 {
		return true
	}
	a := pod.Affinity.PodAntiAffinity
	return a != nil && slices.ContainsFunc(a.RequiredDuringSchedulingIgnoredDuringExecution, func(t corev1.PodAffinityTerm) bool {
		return t.TopologyKey != corev1.LabelHostname
	})
}

// cliqueFitsWorkers reserves a distinct matching host per default channel claim.
// The scheduler decides actual availability. No channel shares a host in this estimate.
func cliqueFitsWorkers(clique string, workers []cliqueWorker, alreadyPinned bool) bool {
	// Assign hosts to the most constrained workers first, independent of API list order.
	ordered := slices.Clone(workers)
	slices.SortStableFunc(ordered, func(a, b cliqueWorker) int {
		return len(a.hosts[clique]) - len(b.hosts[clique])
	})
	// A constrained worker can displace an earlier assignment to another eligible host.
	matched := map[string]int{}
	var assign func(int, map[string]bool) bool
	assign = func(index int, seen map[string]bool) bool {
		for _, host := range ordered[index].hosts[clique] {
			if seen[host] {
				continue
			}
			seen[host] = true
			if previous, used := matched[host]; !used || assign(previous, seen) {
				matched[host] = index
				return true
			}
		}
		return false
	}

	// Bound the matching work by physical hosts, even for a very large requested replica count.
	for i, worker := range ordered {
		hosts := worker.hosts[clique]
		if len(hosts) == 0 || worker.replicas < 0 || worker.hostsPerReplica <= 0 || worker.replicas > int64(len(hosts))/worker.hostsPerReplica {
			return false
		}
		for range worker.replicas * worker.hostsPerReplica {
			if !assign(i, map[string]bool{}) {
				return false
			}
		}
	}
	return alreadyPinned || len(matched) >= 2
}

// applyGKEWorkerTolerations matches only standard GPU and ARM scheduling taints on GB200.
// graph must be a non-nil rendering copy. Never tolerate unrelated pool reservations.
func applyGKEWorkerTolerations(graph *v1beta1.DynamoGraphDeployment, nodes []corev1.Node, selector map[string]string) {
	pool := labels.SelectorFromSet(selector)
	for _, allowed := range []corev1.Taint{
		{Key: gpu, Value: "present", Effect: corev1.TaintEffectNoSchedule},
		{Key: corev1.LabelArchStable, Value: "arm64", Effect: corev1.TaintEffectNoSchedule},
	} {
		if !slices.ContainsFunc(nodes, func(node corev1.Node) bool {
			return pool.Matches(labels.Set(node.Labels)) && slices.ContainsFunc(node.Spec.Taints, func(t corev1.Taint) bool {
				return t.Key == allowed.Key && t.Effect == allowed.Effect && t.Value == allowed.Value
			})
		}) {
			continue
		}

		// Keep authored tolerations intact, including narrower explicit choices.
		for i := range graph.Spec.Components {
			c := &graph.Spec.Components[i]
			if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(c) {
				continue
			}
			pod := &c.PodTemplate.Spec
			if !slices.ContainsFunc(pod.Tolerations, func(t corev1.Toleration) bool { return t.Key == allowed.Key || t.Key == "" }) {
				pod.Tolerations = append(pod.Tolerations, corev1.Toleration{
					Key: allowed.Key, Operator: corev1.TolerationOpEqual, Value: allowed.Value, Effect: allowed.Effect,
				})
			}
		}
	}
}
