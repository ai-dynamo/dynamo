// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/component-helpers/scheduling/corev1/nodeaffinity"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	// cyborgPlacementAnnotation on the Pod template of a hybrid conductor role selects
	// how this controller distributes the Cyborg Pods of the role. Its only mode,
	// cyborgPlacementPerFabricPod, keeps the replica count of the role in each LPU
	// fabric pod that holds LPUs of the workload replica. The annotation is not in
	// the user documentation: it needs a Grove that keeps the scheduling gates of a
	// Pod template (ai-dynamo/grove#1019).
	cyborgPlacementAnnotation   = "lpx.nvidia.com/cyborg-placement"
	cyborgPlacementPerFabricPod = "per-fabric-pod"
	// cyborgPlacementLabel is on the Cyborg PodCliques and Pods that this controller
	// places. Its value is the placement mode.
	cyborgPlacementLabel = "lpx.nvidia.com/cyborg-placement"
	// cyborgPlacementGate is the scheduling gate that holds a placed Cyborg Pod until
	// its pin. It is in the Cyborg Pod template, and Grove must copy the gates of a
	// template to the Pods that it creates. A Pod without the gate gets no placement.
	cyborgPlacementGate = "lpx.nvidia.com/fabric-pod-pending"
	// fabricPodLabel is the Node label that names the LPU fabric pod of a Node.
	fabricPodLabel = "network.topology.nvidia.com/lpu-fabric-pod"

	// The pin records the placement of a Cyborg Pod in these labels, and a DGD binds
	// Cyborg variables to them. The rank is unique in the fabric pod. The replica
	// index is unique in the PodClique and congruent to the rank modulo the replica
	// count, so that the Pods of a fabric pod use each I/O FPGA route equally.
	cyborgFabricPodLabel     = "lpx.nvidia.com/fabric-pod"
	cyborgFabricPodRankLabel = "lpx.nvidia.com/fabric-pod-rank"
	cyborgReplicaIndexLabel  = "lpx.nvidia.com/replica-index"

	// cyborgPartitionsAnnotation on a placed Cyborg PodClique has, for each Cyborg
	// partition of the build in pipeline order, the number of partitions that the
	// request of the workload replica has for it. A partition that runs on the
	// Cyborg GPU has none. The render writes it, and the placement reads it there:
	// the placement does not wait for the desired workload.
	cyborgPartitionsAnnotation = "lpx.nvidia.com/cyborg-partitions"

	// These annotations of a placed Cyborg Pod are the shape of its Cyborg pipeline,
	// and a DGD binds Cyborg and sidecar variables to them. The Pods of one rank,
	// one in each fabric pod of the plan, are one pipeline. The stage of a Pod is
	// the position of its fabric pod in the plan, the stage count is the number of
	// fabric pods of the plan, and the stages value is the number of Cyborg
	// partitions in each stage, in stage order. The values exist only after the plan
	// is final, so they are annotations: Kubernetes updates the downward API volume
	// of a running Pod, and a label value cannot hold the comma of the stages value.
	cyborgPipelineStageAnnotation      = "lpx.nvidia.com/pipeline-stage"
	cyborgPipelineStageCountAnnotation = "lpx.nvidia.com/pipeline-stage-count"
	cyborgPipelineStagesAnnotation     = "lpx.nvidia.com/pipeline-stages"

	// grovePodGangGate is the scheduling gate that Grove sets on each Pod it creates.
	grovePodGangGate = "grove.io/podgang-pending-creation"
)

// cyborgPlacementApplies reports whether the conductor role of the non-nil serving
// component selects fabric-pod placement for a resolved workload that has a Cyborg
// and LPU Agents. An unknown mode is an error.
func cyborgPlacementApplies(component *v1beta1.DynamoComponentDeploymentSharedSpec, workload *lpx.Workload) (bool, error) {
	role := component.ComponentRole(v1beta1.ComponentRoleLPXConductor)
	if role == nil || role.PodTemplate == nil {
		return false, nil
	}
	switch mode := role.PodTemplate.Annotations[cyborgPlacementAnnotation]; mode {
	case "":
		return false, nil
	case cyborgPlacementPerFabricPod:
	default:
		return false, fmt.Errorf("component %q: annotation %s must be %q, not %q",
			component.ComponentName, cyborgPlacementAnnotation, cyborgPlacementPerFabricPod, mode)
	}

	// A Cyborg that runs every partition on its GPU has no LPU fabric pod.
	hasAgents := slices.ContainsFunc(workload.ModelProjections(), func(projection *lpx.ModelProjection) bool { return projection.AgentReplicas() > 0 })
	return workload.Pipeline() == lpx.PipelineHybrid && hasAgents, nil
}

// reconcileCyborgPlacement keeps the template replica count of Cyborg Pods in each
// LPU fabric pod of every observed Cyborg PodClique that has the placement label.
// Until every LPUPipelineRequest of the workload replica is Bound or Degraded on a
// committed NodeLocal plan, the fabric pods are all those that the PodClique can
// select: the LPX scheduler places LPUs only where a Cyborg Pod is bound. Then
// they are the fabric pods of the committed plans.
//
// Every input is an observation. The Pods of an observed PodClique have the
// placement gate of its template and only this function removes it, so it must
// not wait for a download or for the desired workload. pcs is nil before the PodCliqueSet
// exists; otherwise pcsgs holds every configured group. One PodClique that fails
// does not stop the others.
func (r *graphReconciler) reconcileCyborgPlacement(
	ctx context.Context,
	pcs *grovev1alpha1.PodCliqueSet,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
) error {
	if pcs == nil {
		return nil
	}
	if !slices.ContainsFunc(slices.Collect(maps.Values(pclqs)), func(clique *grovev1alpha1.PodClique) bool { return hasCyborgPlacement(clique) }) {
		return nil
	}

	// The Node cache holds metadata only. Namespace-restricted mode cannot read Nodes,
	// and renderPodCliqueSet rejects the placement there.
	nodes := &metav1.PartialObjectMetadataList{}
	nodes.SetGroupVersionKind(corev1.SchemeGroupVersion.WithKind("NodeList"))
	if err := r.List(ctx, nodes, client.HasLabels{fabricPodLabel}); err != nil {
		return fmt.Errorf("list Nodes with label %s: %w", fabricPodLabel, err)
	}

	var errs []error
	for _, group := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		pcsg := pcsgs[grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 0}, group.Name)]
		for _, template := range pcs.Spec.Template.Cliques {
			if !slices.Contains(group.CliqueNames, template.Name) {
				continue
			}
			for replica := range pcsg.Spec.Replicas {
				clique := pclqs[grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replica)}, template.Name)]
				if clique == nil || !hasCyborgPlacement(clique) {
					continue
				}

				plans, settled := committedPlans(requests, pcsg.Name, replica)
				fabricPods := planFabricPods(plans)
				if !settled {
					var err error
					if fabricPods, err = eligibleFabricPods(nodes.Items, clique); err != nil {
						errs = append(errs, err)
						continue
					}
				}

				// A plan without valid stages keeps its Cyborg Pods: their count and their
				// positions are correct, and they get no pipeline shape.
				var pipeline map[string]map[string]string
				if layout, annotated := clique.Annotations[cyborgPartitionsAnnotation]; settled && annotated {
					var err error
					if pipeline, err = pipelineStages(layout, plans); err != nil {
						errs = append(errs, fmt.Errorf("Cyborg PodClique %q gets no pipeline stages: %w", clique.Name, err))
					}
				}
				if err := r.placeCyborgPods(ctx, clique, fabricPods, template.Spec.Replicas, pipeline); err != nil {
					errs = append(errs, err)
				}
			}
		}
	}
	return errors.Join(errs...)
}

// committedPlans returns the partitions of the committed plan of each request of
// one workload replica, by request name and in the order of the plan. The rows
// of a partition name its fabric pod, so the plans keep how many partitions each
// fabric pod holds and in which order, which a set of fabric pods does not.
// settled is false until every request of that replica is Bound or Degraded on a
// committed NodeLocal plan for its current generation, with no release in
// progress and a fabric pod in each selected row.
func committedPlans(
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
	scalingGroup string,
	replica int32,
) (plans map[string][]lpxv1alpha1.NodeLocalPartitionSelection, settled bool) {
	plans = make(map[string][]lpxv1alpha1.NodeLocalPartitionSelection)
	for name, request := range requests {
		target := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		if target == nil || target.Name != scalingGroup || target.ReplicaIndex != int64(replica) {
			continue
		}

		// A plan that the scheduler has not realized, or is releasing, can still move.
		// So can the plan of an earlier generation of the request.
		status := request.Status
		if !request.DeletionTimestamp.IsZero() || status == nil || status.Committed == nil || status.Committed.Plan.Placement.NodeLocal == nil ||
			status.Committed.Execution.Release != nil ||
			(status.Phase != lpxv1alpha1.RequestPhaseBound && status.Phase != lpxv1alpha1.RequestPhaseDegraded) ||
			!isPipelineRequestDeadlineExempt(request) {
			return nil, false
		}
		for _, partition := range status.Committed.Plan.Placement.NodeLocal.PartitionSelections {
			for _, row := range partition.SelectedRows {
				// A row without a fabric pod names no position for a Pod.
				if row.Endpoint.FabricID == "" {
					return nil, false
				}
			}
		}
		plans[name] = status.Committed.Plan.Placement.NodeLocal.PartitionSelections
	}
	return plans, len(planFabricPods(plans)) > 0
}

// planFabricPods returns the sorted fabric pods of the rows of plans. The order
// by value gives a stable list and has no meaning for the pipeline.
func planFabricPods(plans map[string][]lpxv1alpha1.NodeLocalPartitionSelection) []string {
	selected := make(map[string]struct{})
	for _, plan := range plans {
		for _, partition := range plan {
			for _, row := range partition.SelectedRows {
				selected[row.Endpoint.FabricID] = struct{}{}
			}
		}
	}
	return slices.Sorted(maps.Keys(selected))
}

// pipelineStages returns the pipeline annotations of a Cyborg Pod in each fabric
// pod of the committed plan of one workload replica. layout is the value of
// cyborgPartitionsAnnotation.
//
// A fabric ID is a name without an order, so the stage order comes from the plan:
// the stage of a fabric pod is the position of its first partition. A stage is one
// range of Cyborg partitions, so a plan that returns to a fabric pod has no valid
// stages. A local partition is in the stage of the LPU partition before it, and
// the local partitions before the first LPU partition are in the first stage. The
// partition after a border between two stages is thus an LPU partition.
func pipelineStages(layout string, plans map[string][]lpxv1alpha1.NodeLocalPartitionSelection) (map[string]map[string]string, error) {
	// The stages are those of one plan. A hybrid workload has one model and one request.
	if len(plans) != 1 {
		return nil, fmt.Errorf("the workload replica has %d committed plans, and a pipeline has one", len(plans))
	}
	var plan []lpxv1alpha1.NodeLocalPartitionSelection
	for _, plan = range plans {
	}

	// The request names its partitions by their position, which is the order of the
	// LPU partitions in the build. The solver puts each partition in one fabric pod.
	fabricPods := make([]string, len(plan))
	for position, partition := range plan {
		if partition.ModelPartitionID != int64(position) {
			return nil, fmt.Errorf("partition %d of the plan has model partition ID %d", position, partition.ModelPartitionID)
		}
		for _, row := range partition.SelectedRows {
			if fabricPods[position] != "" && row.Endpoint.FabricID != fabricPods[position] {
				return nil, fmt.Errorf("partition %d of the plan is in fabric pods %q and %q", position, fabricPods[position], row.Endpoint.FabricID)
			}
			fabricPods[position] = row.Endpoint.FabricID
		}
		if fabricPods[position] == "" {
			return nil, fmt.Errorf("partition %d of the plan has no fabric pod", position)
		}
	}

	var (
		order []string
		split []string
		count int
		next  int
	)
	for position, entry := range strings.Split(layout, ",") {
		partitions, err := strconv.Atoi(entry)
		if err != nil || partitions < 0 || next+partitions > len(plan) {
			return nil, fmt.Errorf("annotation %s value %q does not agree with a plan of %d partitions", cyborgPartitionsAnnotation, layout, len(plan))
		}
		if partitions > 0 {
			fabricPod := fabricPods[next]
			// One Cyborg partition is in one stage.
			if other := slices.IndexFunc(fabricPods[next:next+partitions], func(candidate string) bool { return candidate != fabricPod }); other >= 0 {
				return nil, fmt.Errorf("Cyborg partition %d is in fabric pods %q and %q", position, fabricPod, fabricPods[next+other])
			}
			next += partitions
			switch {
			case len(order) == 0:
				order = append(order, fabricPod)
			case order[len(order)-1] != fabricPod:
				if slices.Contains(order, fabricPod) {
					return nil, fmt.Errorf("the plan returns to fabric pod %q at Cyborg partition %d, so the partitions of that fabric pod are not one range", fabricPod, position)
				}
				order, split, count = append(order, fabricPod), append(split, strconv.Itoa(count)), 0
			}
		}
		count++
	}
	if next != len(plan) {
		return nil, fmt.Errorf("annotation %s value %q does not agree with a plan of %d partitions", cyborgPartitionsAnnotation, layout, len(plan))
	}
	split = append(split, strconv.Itoa(count))

	pipeline := make(map[string]map[string]string, len(order))
	for stage, fabricPod := range order {
		pipeline[fabricPod] = map[string]string{
			cyborgPipelineStageAnnotation:      strconv.Itoa(stage),
			cyborgPipelineStageCountAnnotation: strconv.Itoa(len(order)),
			cyborgPipelineStagesAnnotation:     strings.Join(split, ","),
		}
	}
	return pipeline, nil
}

// eligibleFabricPods returns the sorted fabric pods with a Node that the node
// selector and required node affinity of the Cyborg PodClique can select. Taints
// and free capacity are not evaluated: a Pod in a fabric pod without capacity
// stays Pending and gives the LPX scheduler no evidence for that fabric pod.
func eligibleFabricPods(nodes []metav1.PartialObjectMetadata, clique *grovev1alpha1.PodClique) ([]string, error) {
	required := nodeaffinity.GetRequiredNodeAffinity(&corev1.Pod{Spec: clique.Spec.PodSpec})
	eligible := make(map[string]struct{})
	for i := range nodes {
		selectable, err := required.Match(&corev1.Node{ObjectMeta: nodes[i].ObjectMeta})
		if err != nil {
			return nil, fmt.Errorf("evaluate the node affinity of Cyborg PodClique %q: %w", clique.Name, err)
		}
		if selectable && nodes[i].Labels[fabricPodLabel] != "" {
			eligible[nodes[i].Labels[fabricPodLabel]] = struct{}{}
		}
	}
	if len(eligible) == 0 {
		return nil, fmt.Errorf("no Node with label %s matches the node selector and affinity of Cyborg PodClique %q", fabricPodLabel, clique.Name)
	}
	return slices.Sorted(maps.Keys(eligible)), nil
}

// placeCyborgPods converges one owned Cyborg PodClique on replicas Pods in each of
// the sorted fabricPods: it pins each new Pod to a fabric pod with an open
// position, after it removes the Pods that have no position, and then sets the capacity.
// A step that fails for one Pod does not stop the steps for the other Pods.
//
// pipeline has the pipeline annotations of a Pod in each fabric pod, and is nil
// while no plan gives valid stages. Each Pod with a position then gets the
// annotations of its fabric pod: a Pod that waits for them in a write of its own,
// and a new Pod in its pin, because its containers start immediately after it.
//
//nolint:gocyclo // Keep the steps of one placement in order: positions, removals, pins, capacity.
func (r *graphReconciler) placeCyborgPods(
	ctx context.Context,
	clique *grovev1alpha1.PodClique,
	fabricPods []string,
	replicas int32,
	pipeline map[string]map[string]string,
) error {
	logger := log.FromContext(ctx).WithValues("podClique", clique.Name)
	capacity := replicas * int32(len(fabricPods))

	list := &corev1.PodList{}
	if err := r.List(ctx, list, client.InNamespace(clique.Namespace), client.MatchingLabels{grovecommon.LabelPodClique: clique.Name}); err != nil {
		return fmt.Errorf("list the Cyborg Pods of PodClique %q: %w", clique.Name, err)
	}

	var (
		live                                int32
		placed, unplaced, surplus, unstaged []*corev1.Pod
	)
	for i := range list.Items {
		pod := &list.Items[i]
		// A Pod of an earlier PodClique with the same name is not a Pod of this one.
		if !metav1.IsControlledBy(pod, clique) || !pod.DeletionTimestamp.IsZero() {
			continue
		}
		live++
		if pod.Labels[cyborgFabricPodLabel] != "" {
			placed = append(placed, pod)
		} else {
			unplaced = append(unplaced, pod)
		}
	}

	number := func(pod *corev1.Pod, label string) int {
		value, _ := strconv.Atoi(pod.Labels[label])
		return value
	}
	byGroveIndex := func(a, b *corev1.Pod) int {
		return cmp.Or(cmp.Compare(number(a, grovecommon.LabelPodCliquePodIndex), number(b, grovecommon.LabelPodCliquePodIndex)), cmp.Compare(a.Name, b.Name))
	}

	slices.SortFunc(placed, byGroveIndex)
	slices.SortFunc(unplaced, byGroveIndex)

	// Each fabric pod has replicas positions. A rank is used one time in a fabric
	// pod, and a replica index one time in the PodClique.
	open := make(map[string]int32, len(fabricPods))
	for _, fabricPod := range fabricPods {
		open[fabricPod] = replicas
	}
	ranks, indexes := make(map[string]map[int]bool), make(map[int]bool)
	hold := func(fabricPod string, rank, index int) {
		if ranks[fabricPod] == nil {
			ranks[fabricPod] = make(map[int]bool)
		}
		ranks[fabricPod][rank], indexes[index] = true, true
		open[fabricPod]--
	}

	// A placed Pod keeps its position and its numbers for its life. A Pod without
	// its own numbers has no position: two passes can give one number to two Pods
	// when the second pass does not observe the write of the first one, and the
	// containers of a Pod read its labels only when they start. A change of the
	// count also takes the position of a Pod whose rank is not below the count or
	// whose replica index is not congruent to its rank. A new Pod then takes the
	// free numbers.
	//
	// The containers of a Pod also read its pipeline annotations only when they
	// start. A Pod with the shape of an earlier plan thus has no position in a plan
	// with a different shape, and a new Pod takes its numbers with the new shape.
	for _, pod := range placed {
		fabricPod := pod.Labels[cyborgFabricPodLabel]
		rank, rankErr := strconv.Atoi(pod.Labels[cyborgFabricPodRankLabel])
		index, indexErr := strconv.Atoi(pod.Labels[cyborgReplicaIndexLabel])
		valid := rankErr == nil && indexErr == nil && rank >= 0 && rank < int(replicas) && index >= 0 && index%int(replicas) == rank
		staged := pod.Annotations[cyborgPipelineStageAnnotation] != ""
		for annotation, value := range pipeline[fabricPod] {
			valid = valid && (!staged || pod.Annotations[annotation] == value)
		}
		if !valid || open[fabricPod] == 0 || ranks[fabricPod][rank] || indexes[index] {
			surplus = append(surplus, pod)
			continue
		}
		hold(fabricPod, rank, index)
		if !staged && pipeline[fabricPod] != nil {
			unstaged = append(unstaged, pod)
		}
	}

	// The removals come before the pins, because a Pod without a position runs with
	// its rank and its replica index until it is gone, and the pins give those
	// numbers to new Pods.
	//
	// The removal is only for the Pod version that this pass classified. A conflict
	// or a missing Pod is not an error, because the next version of the Pod starts a
	// new pass: a pass can observe a Pod before the cache has its deletion mark.
	//
	// unknown reports a Pod whose numbers this pass does not know: a Pod without a
	// position that stays, or a Pod with a version that this pass did not observe.
	// The pass then pins no more Pods and does not change the capacity.
	var (
		errs    []error
		unknown bool
	)
	for _, pod := range surplus {
		err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID, ResourceVersion: &pod.ResourceVersion})
		switch {
		case err == nil:
			logger.Info("Deleted surplus Cyborg Pod", "pod", pod.Name, "fabricPod", pod.Labels[cyborgFabricPodLabel], "node", pod.Spec.NodeName, "fabricPods", fabricPods)
		case apierrors.IsNotFound(err):
		case apierrors.IsConflict(err):
			unknown = true
		default:
			unknown = true
			errs = append(errs, fmt.Errorf("delete Cyborg Pod %q outside its placement: %w", pod.Name, err))
		}
	}

	// The sidecar and Cyborg of a Pod that the first plan found wait for these
	// values. A conflict or a missing Pod is not an error, as for a removal.
	for _, pod := range unstaged {
		staged := pod.DeepCopy()
		if staged.Annotations == nil {
			staged.Annotations = make(map[string]string)
		}
		maps.Copy(staged.Annotations, pipeline[pod.Labels[cyborgFabricPodLabel]])
		err := r.Patch(ctx, staged, client.MergeFromWithOptions(pod, client.MergeFromWithOptimisticLock{}))
		switch {
		case err == nil:
			logger.Info("Recorded the pipeline stage of Cyborg Pod", "pod", pod.Name, "fabricPod", pod.Labels[cyborgFabricPodLabel], "pipeline", pipeline[pod.Labels[cyborgFabricPodLabel]])
		case apierrors.IsNotFound(err), apierrors.IsConflict(err):
		default:
			errs = append(errs, fmt.Errorf("record the pipeline stage of Cyborg Pod %q: %w", pod.Name, err))
		}
	}

	for _, pod := range unplaced {
		switch {
		// Kubernetes accepts a gate only at Pod creation, and a node selector only on a
		// gated Pod. A Grove that replaces the gates of the template thus makes Pods
		// that nothing can place, and the placement has no substitute for the gate.
		case !slices.Contains(pod.Spec.SchedulingGates, corev1.PodSchedulingGate{Name: cyborgPlacementGate}):
			errs = append(errs, fmt.Errorf("place Cyborg Pod %q: it has no placement gate %s; Grove must keep the scheduling gates of a Pod template (ai-dynamo/grove#1019)",
				pod.Name, cyborgPlacementGate))
			continue
		// Grove removes its gate with a list of the gates that stay, and Kubernetes
		// refuses that write when a listed gate is gone. The placement gate leaves last.
		case slices.Contains(pod.Spec.SchedulingGates, corev1.PodSchedulingGate{Name: grovePodGangGate}):
			continue
		// A gate cannot go back on a Pod, so no Pod takes a position that a Pod with
		// unknown numbers can hold.
		case unknown:
			continue
		}

		// The Pod with Grove index i takes fabric pod number i / replicas, and
		// otherwise the first fabric pod with an open position. A provision thus gives
		// each Pod a position from its index alone, in whatever order the Pods appear.
		// Grove's scale-in removes a Pod that finds no open position.
		podIndex := number(pod, grovecommon.LabelPodCliquePodIndex)
		candidates := fabricPods
		if block := podIndex / max(int(replicas), 1); block < len(fabricPods) {
			candidates = append([]string{fabricPods[block]}, fabricPods...)
		}
		candidate := slices.IndexFunc(candidates, func(fabricPod string) bool { return open[fabricPod] > 0 })
		if candidate < 0 {
			continue
		}
		fabricPod := candidates[candidate]

		// The Pod takes the rank and the replica index of its Grove index when they
		// are free, and otherwise the lowest free rank and the lowest free replica
		// index of that rank. A replacement Pod thus takes the rank that was lost.
		rank := podIndex % int(replicas)
		for candidate := 0; ranks[fabricPod][rank]; candidate++ {
			rank = candidate
		}
		index := podIndex
		for candidate := rank; indexes[index] || index%int(replicas) != rank; candidate += int(replicas) {
			index = candidate
		}

		// A Pod with a version conflict can have a position from an earlier pass, which
		// this pass does not know. A missing Pod holds nothing. Each other refusal keeps
		// the position in this pass, and the pins of the other Pods continue.
		err := r.pinCyborgPod(ctx, pod, fabricPod, rank, index, pipeline[fabricPod])
		switch {
		case apierrors.IsNotFound(err):
			continue
		case apierrors.IsConflict(err):
			unknown = true
			continue
		case err != nil:
			errs = append(errs, err)
		}
		hold(fabricPod, rank, index)
	}

	// Grove reads Pods and PodCliques through different watches. When it observes a
	// lower capacity before the removals, it selects a Pod to remove by itself, which
	// can be the last Cyborg Pod of a fabric pod. Grove creates a Pod for a removed
	// one only after it observed the removal. So lower the capacity only in a pass
	// that removes no Pod and finds the capacity of live Pods; Grove's scale-in then
	// removes the Pods that it created, which have no Node.
	//
	// A pass with an error or with unknown numbers does not change the capacity. A
	// lower capacity can remove a Pod that the next pass places, and a higher capacity
	// for a Grove that does not keep the placement gate makes more Pods that nothing
	// can place.
	if len(errs) > 0 || unknown || clique.Spec.Replicas == capacity || (clique.Spec.Replicas > capacity && (len(surplus) > 0 || live != clique.Spec.Replicas)) {
		return errors.Join(errs...)
	}

	// Grove can replace this PodClique with one of the same name that the placement
	// does not own. The resource version refuses a write from an old observation.
	// A conflict is an error: not every new version of a PodClique starts a pass.
	switch err := updateScale(ctx, r.Client, clique, capacity); {
	case apierrors.IsNotFound(err):
		return nil
	case err != nil:
		return fmt.Errorf("scale Cyborg PodClique %q: %w", clique.Name, err)
	}
	logger.Info("Scaled Cyborg PodClique for its placement", "replicas", capacity, "fabricPods", fabricPods)
	return nil
}

// pinCyborgPod records fabricPod, rank and index on the cached Pod that the
// placement gate holds, and the pipeline annotations when the plan is final. The
// same write sets the node selector and removes the placement gate: the Pod is
// never schedulable without its pin, and its containers never start without the
// labels. A conflict or a missing Pod is the wrapped error of the API server, for
// the caller to select.
func (r *graphReconciler) pinCyborgPod(ctx context.Context, pod *corev1.Pod, fabricPod string, rank, index int, pipeline map[string]string) error {
	pinned := pod.DeepCopy()
	if pinned.Labels == nil {
		pinned.Labels = make(map[string]string)
	}
	if pinned.Annotations == nil && pipeline != nil {
		pinned.Annotations = make(map[string]string)
	}
	maps.Copy(pinned.Annotations, pipeline)
	pinned.Labels[cyborgFabricPodLabel] = fabricPod
	pinned.Labels[cyborgFabricPodRankLabel] = strconv.Itoa(rank)
	pinned.Labels[cyborgReplicaIndexLabel] = strconv.Itoa(index)
	if pinned.Spec.NodeSelector == nil {
		pinned.Spec.NodeSelector = make(map[string]string)
	}
	pinned.Spec.NodeSelector[fabricPodLabel] = fabricPod
	pinned.Spec.SchedulingGates = slices.DeleteFunc(pinned.Spec.SchedulingGates, func(gate corev1.PodSchedulingGate) bool {
		return gate.Name == cyborgPlacementGate
	})

	// The cached Pod is a projection, so the write is a patch. A strategic merge
	// patch removes one gate by name and keeps the gates of other owners, and the
	// resource version refuses a pin from an old observation.
	if err := r.Patch(ctx, pinned, client.StrategicMergeFrom(pod, client.MergeFromWithOptimisticLock{})); err != nil {
		return fmt.Errorf("place Cyborg Pod %q in fabric pod %q: %w", pod.Name, fabricPod, err)
	}
	log.FromContext(ctx).Info("Placed Cyborg Pod in fabric pod", "pod", pod.Name, "fabricPod", fabricPod, "rank", rank, "replicaIndex", index)
	return nil
}
