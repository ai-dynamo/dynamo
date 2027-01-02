// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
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
	cyborgPlacementPerFabricPod = lpx.CyborgPlacementPerFabricPod
	// cyborgPlacementLabel is on the Cyborg PodCliques and Pods that this controller
	// places. Its value is the placement mode.
	cyborgPlacementLabel = lpx.CyborgPlacementLabel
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
	cyborgPinWidth           = "lpx.nvidia.com/pin-width"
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
// not wait for a download or for the desired workload. pcs is the observed
// PodCliqueSet, and pcsgs holds every configured group. One PodClique that fails
// does not stop the others.
//
// refused reports each final plan that has no valid pipeline stages. A retry
// cannot change such a plan, so it is not an error: the caller reports it. The
// scheduler does not plan a committed request again, so the report stays until
// the user changes the workload.
func (r *graphReconciler) reconcileCyborgPlacement(
	ctx context.Context,
	pcs *grovev1alpha1.PodCliqueSet,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
) (pending map[string]bool, refused, err error) {
	if !slices.ContainsFunc(slices.Collect(maps.Values(pclqs)), func(clique *grovev1alpha1.PodClique) bool { return hasCyborgPlacement(clique) }) {
		return nil, nil, nil
	}

	// nodes has the Nodes with a fabric pod. The pass tries the read one time, for
	// the first PodClique whose plans are not final: a read that fails gives one
	// error, and each later PodClique that needs the Nodes waits for the next pass.
	pending = make(map[string]bool)
	var (
		errs, refusals []error
		nodes          *metav1.PartialObjectMetadataList
		nodesRead      bool
	)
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

				fabricPods, plans := committedFabricPods(requests, pcsg.Name, replica, clique.Annotations[lpx.WorkloadDigestAnnotation])
				settled := len(fabricPods) > 0

				// pipeline is nil until a plan of the build of this PodClique is final: in a
				// roll, the plan of the earlier build stays committed until its release, and
				// its partitions are not those of this layout. A final plan without valid
				// stages gives a pipeline with no stage: no Pod gets a pipeline shape, and a
				// Pod with the shape of an earlier plan has no position. A final plan with a
				// row that has no fabric pod is such a plan, and its Pods without a stage
				// stay in each fabric pod. A layout that this version cannot read is no
				// decision about the plan, so pipeline stays nil and each Pod with a stage
				// stays: the layout is read first, and its error is the one in the report.
				//
				// In a roll, a PodClique of the earlier build stays until Grove replaces it.
				// The report of a refusal is only for a PodClique of the build that the
				// observed PodCliqueSet has: the refusal of an earlier build is not the
				// result of the build that rolls out. The refusal comes from the plan, so
				// it is recorded before the Node read, which can fail.
				var pipeline *cyborgPipeline
				if layout, annotated := clique.Annotations[cyborgPartitionsAnnotation]; annotated && len(plans) > 0 {
					var err error
					if pipeline, err = pipelineStages(layout, plans); !errors.Is(err, errUnreadableLayout) {
						if !settled {
							err = errors.New("a row of the final plan has no fabric pod")
						}
						if err != nil {
							pipeline = &cyborgPipeline{}
						}
					}
					if err != nil && clique.Annotations[lpx.WorkloadDigestAnnotation] == template.Annotations[lpx.WorkloadDigestAnnotation] {
						pending[pcsg.Name] = true
						refusals = append(refusals, fmt.Errorf("Cyborg PodClique %q gets no pipeline stages: %w", clique.Name, err))
					}
				}

				// Before the plans are final, the fabric pods are those of the Nodes that
				// the PodClique can select. The Node cache holds metadata only.
				// Namespace-restricted mode cannot read Nodes, and renderPodCliqueSet
				// rejects the placement there.
				if !settled {
					if !nodesRead {
						nodesRead = true
						list := &metav1.PartialObjectMetadataList{}
						list.SetGroupVersionKind(corev1.SchemeGroupVersion.WithKind("NodeList"))
						if err := r.List(ctx, list, client.HasLabels{fabricPodLabel}); err != nil {
							errs = append(errs, fmt.Errorf("list Nodes with label %s: %w", fabricPodLabel, err))
						} else {
							nodes = list
						}
					}
					if nodes == nil {
						continue
					}
					var err error
					if fabricPods, err = eligibleFabricPods(nodes.Items, clique); err != nil {
						errs = append(errs, err)
						continue
					}
				}
				width := template.Spec.Replicas
				if template.Labels[cyborgPlacementLabel] != cyborgPlacementPerFabricPod || template.Annotations[lpx.WorkloadDigestAnnotation] != clique.Annotations[lpx.WorkloadDigestAnnotation] {
					// The replacement template cannot supply the old clique's width.
					width = 0
				}
				settling, err := r.placeCyborgPods(ctx, clique, fabricPods, width, pipeline)
				if settling {
					pending[pcsg.Name] = true
				}
				if err != nil {
					errs = append(errs, err)
				}
			}
		}
	}
	return pending, errors.Join(refusals...), errors.Join(errs...)
}

// finalNodeLocalPlan returns the partitions of the committed NodeLocal plan of
// the non-nil request, in the order of the plan. final is false while the plan
// can still move: the scheduler has not realized it or is releasing it, or it is
// the plan of an earlier generation of the request.
func finalNodeLocalPlan(request *lpxv1alpha1.LPUPipelineRequest) (plan []lpxv1alpha1.NodeLocalPartitionSelection, final bool) {
	status := request.Status
	if !request.DeletionTimestamp.IsZero() || status == nil || status.Committed == nil || status.Committed.Plan.Placement.NodeLocal == nil {
		return nil, false
	}
	if status.Committed.Execution.Release != nil || !isPipelineRequestDeadlineExempt(request) {
		return nil, false
	}
	if status.Phase != lpxv1alpha1.RequestPhaseBound && status.Phase != lpxv1alpha1.RequestPhaseDegraded {
		return nil, false
	}
	return status.Committed.Plan.Placement.NodeLocal.PartitionSelections, true
}

// committedFabricPods returns the sorted fabric pods that hold the LPUs of one
// workload replica, and the final plan of each of its requests that has the
// workload digest of the PodClique. The order of fabricPods by value gives a
// stable list and has no meaning for the pipeline: the plans keep how many
// partitions each fabric pod holds and in which order. fabricPods is empty until
// every request of that replica has a final plan with a fabric pod in each
// selected row. When each plan is final and a selected row has no fabric pod,
// fabricPods is empty and plans is not: such a plan names no position for a Pod.
func committedFabricPods(
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
	scalingGroup string,
	replica int32,
	digest string,
) (fabricPods []string, plans [][]lpxv1alpha1.NodeLocalPartitionSelection) {
	selected := make(map[string]struct{})
	named := true
	for _, request := range requests {
		target := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		if target == nil || target.Name != scalingGroup || target.ReplicaIndex != int64(replica) {
			continue
		}

		plan, final := finalNodeLocalPlan(request)
		if !final {
			return nil, nil
		}
		for _, partition := range plan {
			for _, row := range partition.SelectedRows {
				named = named && row.Endpoint.FabricID != ""
				selected[row.Endpoint.FabricID] = struct{}{}
			}
		}
		if request.Annotations[lpx.WorkloadDigestAnnotation] == digest {
			plans = append(plans, plan)
		}
	}
	if !named {
		return nil, plans
	}
	return slices.Sorted(maps.Keys(selected)), plans
}

// pipelineStage is the pipeline shape of the Cyborg Pods in one fabric pod: the
// position of the fabric pod in the plan, the number of stages, and the number of
// Cyborg partitions in each stage, in stage order.
type pipelineStage struct {
	index, count int
	split        string
}

// annotations returns the stage as the annotations of a Pod.
func (stage pipelineStage) annotations() map[string]string {
	return map[string]string{
		cyborgPipelineStageAnnotation:      strconv.Itoa(stage.index),
		cyborgPipelineStageCountAnnotation: strconv.Itoa(stage.count),
		cyborgPipelineStagesAnnotation:     stage.split,
	}
}

// cyborgPipeline is the decision of a final plan about the Cyborg pipelines of
// one workload replica. stages has the stage of each fabric pod of the plan, and
// is empty for a plan that has no valid stages. A nil *cyborgPipeline is no
// decision.
type cyborgPipeline struct {
	stages map[string]pipelineStage
}

// errUnreadableLayout reports a value of cyborgPartitionsAnnotation that this
// version cannot read.
var errUnreadableLayout = errors.New("the layout is not a list of partition counts")

// pipelineStages returns the stage of each fabric pod of the committed plan of
// one workload replica. layout is the value of
// cyborgPartitionsAnnotation: for each Cyborg partition of the build in its
// order, the number of scheduler partitions that the request has for it. The
// error wraps errUnreadableLayout when layout has an other format.
//
// A fabric ID is a name without an order, so the stage order comes from the plan:
// the stages are the fabric pods in the order in which the plan first uses them.
// A stage is one range of Cyborg partitions, so a plan that returns to a fabric
// pod has no valid stages. A local partition is in the stage of the LPU partition
// before it, and the local partitions before the first LPU partition are in the
// first stage. The partition after a border between two stages is thus an LPU
// partition.
//
// The last Cyborg stage of two stages or more must hold a layer partition and
// each terminal partition of the build, so it needs two Cyborg partitions or
// more. The count of terminal partitions, one or two, is in the execution file of
// the build, which the operator does not read: a last stage of two is valid for a
// build with one terminal partition, and each Cyborg stage of a build with two
// terminal partitions refuses it at its start.
//
// Cyborg has more limits that the operator cannot read, and a plan with two stages
// or more then gets stages that each Cyborg stage refuses at its start: that last
// stage of two, a model with SWA state and local partitions, and the Cyborg
// options --local-fallback, --dual-batch-overlap and --async-scheduling.
func pipelineStages(layout string, plans [][]lpxv1alpha1.NodeLocalPartitionSelection) (*cyborgPipeline, error) {
	// Read the complete layout before each check of the plans: a layout of an other
	// format must not look like a plan without valid stages.
	entries := strings.Split(layout, ",")
	counts := make([]int, len(entries))
	for position, entry := range entries {
		partitions, err := strconv.Atoi(entry)
		if err != nil || partitions < 0 {
			return nil, fmt.Errorf("annotation %s value %q: %w", cyborgPartitionsAnnotation, layout, errUnreadableLayout)
		}
		counts[position] = partitions
	}

	// The stages are those of one plan. A hybrid workload has one model and one request.
	if len(plans) != 1 {
		return nil, fmt.Errorf("the workload replica has %d committed plans, and a pipeline has one", len(plans))
	}
	plan := plans[0]
	mismatch := fmt.Errorf("annotation %s value %q does not agree with a plan of %d partitions", cyborgPartitionsAnnotation, layout, len(plan))

	// Walk the Cyborg partitions in the order of the build. order has the stages,
	// split has the size of each complete stage, count is the size of the open
	// stage, and next is the first plan partition that no Cyborg partition has.
	var (
		order       []string
		split       []string
		count, next int
	)
	for position, partitions := range counts {
		if partitions > len(plan)-next {
			return nil, mismatch
		}
		if partitions > 0 {
			// One Cyborg partition is in one stage, so each row of its plan partitions
			// is in one fabric pod. The request names its partitions by their position,
			// which is the order of the LPU partitions in the build, so the plan must
			// keep that order.
			var fabricPod string
			for ; partitions > 0; partitions, next = partitions-1, next+1 {
				if plan[next].ModelPartitionID != int64(next) {
					return nil, fmt.Errorf("plan partition %d has model partition ID %d, and the plan must keep the order of the request", next, plan[next].ModelPartitionID)
				}
				for _, row := range plan[next].SelectedRows {
					if fabricPod == "" {
						fabricPod = row.Endpoint.FabricID
					}
					if row.Endpoint.FabricID != fabricPod {
						return nil, fmt.Errorf("Cyborg partition %d is in fabric pods %q and %q", position, fabricPod, row.Endpoint.FabricID)
					}
				}
			}

			// The scheduler gives each partition a row. A stage without a name would
			// give its values to no Pod and would count as a stage.
			if fabricPod == "" {
				return nil, fmt.Errorf("Cyborg partition %d has no fabric pod in the plan", position)
			}

			// A new fabric pod starts a stage, and a fabric pod of an earlier stage
			// cannot start a second one.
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

	// Each plan partition must have a Cyborg partition.
	if next != len(plan) {
		return nil, mismatch
	}

	// The last stage of a pipeline needs a layer partition and a terminal partition.
	if len(order) > 1 && count < 2 {
		return nil, fmt.Errorf("the last stage, in fabric pod %q, has %d Cyborg partitions, and it needs 2: a layer partition and a terminal partition",
			order[len(order)-1], count)
	}
	split = append(split, strconv.Itoa(count))

	// Each Pod of a stage gets the stage number, the stage count and the split.
	pipeline := &cyborgPipeline{stages: make(map[string]pipelineStage, len(order))}
	for index, fabricPod := range order {
		pipeline.stages[fabricPod] = pipelineStage{index: index, count: len(order), split: strings.Join(split, ",")}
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
// A zero width identifies a retiring clique. Keep its live positions and capacity.
//
// pipeline has the stage of the Pods in each fabric pod. It is nil while no
// final plan gives a decision about the stages: each Pod with a stage then
// stays, and no Pod gets one. It has no stage for a refused plan: each Pod with
// a stage is then surplus. Each Pod with a position gets the annotations of its
// fabric pod in a write of its own. A new Pod gets them in a pass after its pin,
// and its containers wait for them. A Pod in a terminal phase has no position,
// and a pass with unknown numbers writes none after it finds them. In a pipeline of
// two stages or more, a Pod also gets none while an other Pod with a stage and
// the same rank is not gone.
//
//nolint:gocyclo // Keep the steps of one placement in order: positions, removals, stages, pins, capacity.
func (r *graphReconciler) placeCyborgPods(
	ctx context.Context,
	clique *grovev1alpha1.PodClique,
	fabricPods []string,
	replicas int32,
	pipeline *cyborgPipeline,
) (bool, error) {
	logger := log.FromContext(ctx).WithValues("podClique", clique.Name)
	retiring := replicas == 0
	capacity := replicas * int32(len(fabricPods))

	list := &corev1.PodList{}
	if err := r.List(ctx, list, client.InNamespace(clique.Namespace), client.MatchingLabels{grovecommon.LabelPodClique: clique.Name}); err != nil {
		return true, fmt.Errorf("list the Cyborg Pods of PodClique %q: %w", clique.Name, err)
	}

	var (
		live                                int32
		placed, unplaced, surplus, unstaged []*corev1.Pod
		// leaving has the name of one Pod for each rank label value of the Pods with
		// a stage that hold no position and whose Cyborg can run: a Pod with a
		// deletion mark, a Pod of an earlier PodClique with the same name, and a
		// surplus Pod. The key is the label text, which the operator writes as a
		// decimal number.
		leaving = make(map[string]string)
	)
	for i := range list.Items {
		pod := &list.Items[i]
		staged := pod.Annotations[cyborgPipelineStageAnnotation] != ""
		running := pod.Status.Phase != corev1.PodSucceeded && pod.Status.Phase != corev1.PodFailed

		// A Pod of an earlier PodClique with the same name is not a Pod of this one,
		// and a Pod with a deletion mark holds no position. The Cyborg of each runs
		// with its stage until the Pod is gone, and the headless Service publishes
		// its address until then.
		if !metav1.IsControlledBy(pod, clique) || !pod.DeletionTimestamp.IsZero() {
			if staged && running {
				leaving[pod.Labels[cyborgFabricPodRankLabel]] = pod.Name
			}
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
	if retiring {
		if clique.Spec.Replicas == 0 {
			return true, nil
		}
		replicas = clique.Spec.Replicas
	}
	open := make(map[string]int32, len(fabricPods))
	for _, fabricPod := range fabricPods {
		open[fabricPod] = replicas
	}
	ranks, indexes := make(map[string]map[int]bool), make(map[int]bool)
	maxRank, stride := 0, 0
	var knownWidth int
	var survivors []*corev1.Pod
	hold := func(fabricPod string, rank, index int) {
		maxRank = max(maxRank, rank)
		if retiring && index > rank {
			for delta := index - rank; delta != 0; {
				stride, delta = delta, stride%delta
			}
		}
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
	// start. A Pod with the shape of an earlier plan thus has no position in a final
	// plan with a different shape or with no valid stages, and a new Pod takes its
	// numbers.
	//
	// The containers of a Pod in a terminal phase do not start again, so such a Pod
	// has no position, and a new Pod takes its numbers.
	for _, pod := range placed {
		fabricPod := pod.Labels[cyborgFabricPodLabel]
		rank, rankErr := strconv.Atoi(pod.Labels[cyborgFabricPodRankLabel])
		index, indexErr := strconv.Atoi(pod.Labels[cyborgReplicaIndexLabel])
		valid := rankErr == nil && indexErr == nil && rank >= 0 && index >= 0 && (retiring || rank < int(replicas) && index%int(replicas) == rank)
		staged := pod.Annotations[cyborgPipelineStageAnnotation] != ""
		stage, planned := pipelineStage{}, false
		if pipeline != nil {
			stage, planned = pipeline.stages[fabricPod]
			if staged {
				valid = valid && planned
				for annotation, value := range stage.annotations() {
					valid = valid && pod.Annotations[annotation] == value
				}
			}
		}
		running := pod.Status.Phase != corev1.PodSucceeded && pod.Status.Phase != corev1.PodFailed

		// A surplus Pod with a stage runs with that stage until it is gone.
		if !valid || !running || open[fabricPod] <= 0 || ranks[fabricPod][rank] || indexes[index] {
			surplus = append(surplus, pod)
			if staged && running {
				leaving[pod.Labels[cyborgFabricPodRankLabel]] = pod.Name
			}
			continue
		}
		if retiring {
			recorded, err := strconv.Atoi(pod.Labels[cyborgPinWidth])
			if err != nil || recorded <= rank || recorded > math.MaxInt32 || index%recorded != rank || knownWidth != 0 && knownWidth != recorded {
				knownWidth = -1
			} else {
				knownWidth = recorded
			}
		} else if pod.Labels[cyborgPinWidth] != "" && pod.Labels[cyborgPinWidth] != strconv.Itoa(int(replicas)) {
			survivors = append(survivors, pod)
		}
		hold(fabricPod, rank, index)
		if !staged && planned {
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
	// From that point the pass writes no stage, pins no Pod and does not change the
	// capacity: one flag for the three steps is the safe rule, and each write
	// that it stops comes in the pass after the write succeeds.
	var (
		errs    []error
		unknown bool
	)
	for _, pod := range surplus {
		err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID, ResourceVersion: &pod.ResourceVersion})
		switch {
		case err == nil:
			logger.Info("Deleted surplus Cyborg Pod", "pod", pod.Name, "fabricPod", pod.Labels[cyborgFabricPodLabel], "node", pod.Spec.NodeName, "fabricPods", fabricPods,
				"rank", pod.Labels[cyborgFabricPodRankLabel], "replicaIndex", pod.Labels[cyborgReplicaIndexLabel],
				"stages", pod.Annotations[cyborgPipelineStagesAnnotation], "phase", pod.Status.Phase, "planDecided", pipeline != nil)
		case apierrors.IsNotFound(err):
		case apierrors.IsConflict(err):
			unknown = true
		default:
			unknown = true
			errs = append(errs, fmt.Errorf("delete Cyborg Pod %q outside its placement: %w", pod.Name, err))
		}
	}

	// The sidecar and Cyborg of a placed Pod wait for these values. A Pod without a
	// position can run with the stage of an earlier plan until it is gone, so the
	// pass writes no more values after it finds unknown numbers. A missing Pod is
	// not an error, and a conflict gives unknown numbers, as for a removal.
	//
	// The Pods of one pipeline have the same rank, and a stage of two or more looks
	// for its peers behind the headless Service, which also has the Pods that are
	// not gone. So a Pod of such a pipeline gets no values while an other Pod with
	// a stage and the same rank is not gone: two Pods must not answer as one stage
	// of one pipeline. The rank is the key, because the leaving Pod can have a stage
	// of an earlier plan. The event of the Pod that is gone starts the pass that
	// writes the values. A Pod on a failed Node stays until a person removes it or
	// puts the out-of-service taint on the Node, as for a StatefulSet Pod, so the
	// log names the Pod that the hold waits for.
	for _, pod := range unstaged {
		if unknown {
			break
		}
		if other, held := leaving[pod.Labels[cyborgFabricPodRankLabel]]; held && len(pipeline.stages) > 1 {
			logger.Info("Cyborg Pod gets its pipeline stage after an other Pod with a stage and the same rank is gone",
				"pod", pod.Name, "rank", pod.Labels[cyborgFabricPodRankLabel], "waitsFor", other)
			continue
		}

		staged := pod.DeepCopy()
		if staged.Annotations == nil {
			staged.Annotations = make(map[string]string)
		}
		stage := pipeline.stages[pod.Labels[cyborgFabricPodLabel]]
		maps.Copy(staged.Annotations, stage.annotations())
		err := r.Patch(ctx, staged, client.MergeFromWithOptions(pod, client.MergeFromWithOptimisticLock{}))
		switch {
		case err == nil:
			logger.Info("Recorded the pipeline stage of Cyborg Pod", "pod", pod.Name, "fabricPod", pod.Labels[cyborgFabricPodLabel], "stage", stage.index, "stageCount", stage.count, "stages", stage.split)
		case apierrors.IsNotFound(err):
		case apierrors.IsConflict(err):
			unknown = true
		default:
			errs = append(errs, fmt.Errorf("record the pipeline stage of Cyborg Pod %q: %w", pod.Name, err))
		}
	}

	if !unknown && len(surplus) == 0 {
		for _, pod := range survivors {
			updated := pod.DeepCopy()
			updated.Labels[cyborgPinWidth] = strconv.Itoa(int(replicas))
			if err := r.Patch(ctx, updated, client.MergeFromWithOptions(pod, client.MergeFromWithOptimisticLock{})); client.IgnoreNotFound(err) != nil {
				errs = append(errs, err)
				unknown = true
			}
		}
	}
	width := int(replicas)
	if retiring {
		width = retiringRankLimit(stride, maxRank)
		if knownWidth > 0 {
			width, stride = knownWidth, knownWidth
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
		fabricPod, rank, index := "", 0, 0
		if retiring {
			fabricPod, rank, index = retiringPosition(fabricPods, ranks, indexes, width, stride, int(replicas))
			if fabricPod == "" {
				continue
			}
		} else {
			candidates := fabricPods
			if block := podIndex / max(int(replicas), 1); block < len(fabricPods) {
				candidates = append([]string{fabricPods[block]}, fabricPods...)
			}
			candidate := slices.IndexFunc(candidates, func(fabricPod string) bool { return open[fabricPod] > 0 })
			if candidate < 0 {
				continue
			}
			fabricPod = candidates[candidate]

			// The Pod takes the rank and the replica index of its Grove index when they
			// are free, and otherwise the lowest free rank and the lowest free replica
			// index of that rank. A replacement Pod thus takes the rank that was lost.
			rank = podIndex % int(replicas)
			for candidate := 0; ranks[fabricPod][rank]; candidate++ {
				rank = candidate
			}
			index = podIndex
			for candidate := rank; indexes[index] || index%int(replicas) != rank; candidate += int(replicas) {
				index = candidate
			}

		}
		// A Pod with a version conflict can have a position from an earlier pass, which
		// this pass does not know. A missing Pod holds nothing. Each other refusal keeps
		// the position in this pass, and the pins of the other Pods continue.
		pinWidth := int(replicas)
		if retiring {
			pinWidth = knownWidth
		}
		err := r.pinCyborgPod(ctx, pod, fabricPod, rank, index, pinWidth)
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
	// removes Pods without a Node. A Pod that this pass pinned also has no Node at
	// that time, and the next pass pins the replacement of such a Pod.
	//
	// A pass with an error or with unknown numbers does not change the capacity. A
	// lower capacity can remove a Pod that the next pass places, and a higher capacity
	// for a Grove that does not keep the placement gate makes more Pods that nothing
	// can place.
	if retiring {
		return true, errors.Join(errs...)
	}
	if len(errs) > 0 || unknown || clique.Spec.Replicas == capacity || (clique.Spec.Replicas > capacity && (len(surplus) > 0 || live != clique.Spec.Replicas)) {
		pending := unknown || len(errs) > 0 || clique.Spec.Replicas != capacity || len(indexes) != int(capacity) || len(surplus)+len(unplaced)+len(unstaged) > 0 || len(leaving) > 0 && pipeline != nil && len(pipeline.stages) > 1
		return pending, errors.Join(errs...)
	}

	// Grove can replace this PodClique with one of the same name that the placement
	// does not own. The resource version refuses a write from an old observation.
	// A conflict is an error: not every new version of a PodClique starts a pass.
	switch err := updateScale(ctx, r.Client, clique, capacity); {
	case apierrors.IsNotFound(err):
		return true, nil
	case err != nil:
		return true, fmt.Errorf("scale Cyborg PodClique %q: %w", clique.Name, err)
	}
	logger.Info("Scaled Cyborg PodClique for its placement", "replicas", capacity, "fabricPods", fabricPods)
	return true, nil
}

// pinCyborgPod records fabricPod, rank and index on the cached Pod that the
// placement gate holds. The same write sets the node selector and removes the
// placement gate: the Pod is never schedulable without its pin, and its
// containers never start without the labels. A conflict or a missing Pod is the
// wrapped error of the API server, for the caller to select.
func (r *graphReconciler) pinCyborgPod(ctx context.Context, pod *corev1.Pod, fabricPod string, rank, index, width int) error {
	pinned := pod.DeepCopy()
	if pinned.Labels == nil {
		pinned.Labels = make(map[string]string)
	}
	pinned.Labels[cyborgFabricPodLabel] = fabricPod
	pinned.Labels[cyborgFabricPodRankLabel] = strconv.Itoa(rank)
	pinned.Labels[cyborgReplicaIndexLabel] = strconv.Itoa(index)
	if width > 0 {
		pinned.Labels[cyborgPinWidth] = strconv.Itoa(width)
	}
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

// Every possible old width divides the common stride of index minus rank,
// and exceeds every occupied rank. With no nonzero difference only the
// first block of ranks is known.
func retiringRankLimit(stride, highest int) int {
	if stride == 0 {
		return highest + 1
	}
	if stride <= highest || stride > math.MaxInt32 {
		return 0
	}
	smallest := stride
	for d := 1; d <= stride/d; d++ {
		if stride%d == 0 {
			if d > highest {
				return d
			}
			if stride/d > highest {
				smallest = stride / d
			}
		}
	}
	return smallest
}

func retiringPosition(fabrics []string, ranks map[string]map[int]bool, indexes map[int]bool, width, stride, total int) (string, int, int) {
	for rank := 0; rank < width && rank < total; rank++ {
		index := rank
		for indexes[index] && stride > 0 {
			index += stride
		}
		if index > math.MaxInt32 || indexes[index] {
			continue
		}
		for _, fabric := range fabrics {
			if !ranks[fabric][rank] {
				return fabric, rank, index
			}
		}
	}
	return "", 0, 0
}
