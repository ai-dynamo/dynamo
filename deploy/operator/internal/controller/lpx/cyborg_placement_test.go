// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"fmt"
	"maps"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

func TestLPXCyborgFabricPodPlacement(t *testing.T) {
	ctx := t.Context()

	t.Log("Select per-fabric-pod placement for one hybrid workload in a cluster with three fabric pods")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	conductor := dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor)
	conductor.PodTemplate.Annotations = map[string]string{cyborgPlacementAnnotation: cyborgPlacementPerFabricPod}
	r := newLPXTestReconciler(t, registry, child, dgd,
		newTestFabricPodNode("gpu-a", "a"), newTestFabricPodNode("gpu-b", "b"), newTestFabricPodNode("gpu-c", "c"),
		&corev1.Node{Name: "unlabeled"},
	)
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	createLPXTestObjects(t, ctx, r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2})...)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	cliqueKey := client.ObjectKey{Namespace: pcs.Namespace, Name: workloads[0].ConductorCliqueName(0)}

	t.Log("Provision: before the scheduler commits a plan, keep one Cyborg position in every fabric pod")
	for range 3 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	clique := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, cyborgPlacementPerFabricPod, clique.Labels[cyborgPlacementLabel], "Pods inherit the label that the Pod watch and the placement select")
	require.Equal(t, int32(3), clique.Spec.Replicas)
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 1, "placement does not delay request publication")

	t.Log("Hold each new Pod while Grove's gate is on it: Grove removes its gate with a list of the gates that stay")
	createLPXTestObjects(t, ctx, r.Client, newTestCyborgPod(clique, 0), newTestCyborgPod(clique, 1), newTestCyborgPod(clique, 2))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods := listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"", "", ""}, testCyborgFabricPods(pods))

	t.Log("After Grove releases the Pods, pin each one to the fabric pod of its Grove index and remove the last gate in the same write")
	for _, pod := range pods {
		pod.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: cyborgPlacementGate}}
		require.NoError(t, r.Update(ctx, pod))
	}
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods = listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"a", "b", "c"}, testCyborgFabricPods(pods))
	require.Equal(t, []string{"0/0", "0/1", "0/2"}, testCyborgRanks(pods), "one Pod for each fabric pod has rank 0, and its Grove index is its replica index")
	for _, pod := range pods {
		require.Equal(t, map[string]string{fabricPodLabel: pod.Labels[cyborgFabricPodLabel]}, pod.Spec.NodeSelector)
		require.Empty(t, pod.Spec.SchedulingGates)
	}

	t.Log("A converged provision writes nothing")
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Equal(t, pods, listTestCyborgPods(t, ctx, r.Client, clique))

	t.Log("Prune: after the scheduler binds the LPUs in fabric pod b, delete the other Cyborg Pods before lowering capacity")
	for _, pod := range pods {
		pod.Spec.NodeName = "gpu-" + pod.Labels[cyborgFabricPodLabel]
		require.NoError(t, r.Update(ctx, pod))
	}
	placeTestPipelineRequests(t, ctx, r, pcs, workloads[0].ScalingGroup(), lpxv1alpha1.RequestPhaseBound, "b")
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods = listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"b"}, testCyborgFabricPods(pods))
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(3), clique.Spec.Replicas)

	t.Log("The same pass gives the Pod that stays its pipeline shape: one stage with the one Cyborg partition of the build")
	shape := map[string]string{cyborgPipelineStageAnnotation: "0", cyborgPipelineStageCountAnnotation: "1", cyborgPipelineStagesAnnotation: "1"}
	require.Equal(t, "2", clique.Annotations[cyborgPartitionsAnnotation], "the render records that the one Cyborg partition has the two partitions of the request")
	require.Subset(t, pods[0].Annotations, shape)

	t.Log("The capacity stays while Grove has not created a Pod for each removed one: Grove must not observe the lower capacity before the removals")
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(3), clique.Spec.Replicas)

	t.Log("When Grove has created those Pods, lower the capacity; Grove then removes its Pods, which have no Node")
	replaceTestCyborgPods(t, ctx, r.Client, clique)
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(1), clique.Spec.Replicas)
	removeTestExcessCyborgPods(t, ctx, r.Client, clique)

	t.Log("The Pod that stays keeps its rank and its replica index: the controller adds and removes no Pod for it")
	for range 2 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	pods = listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"1 b 0/1"}, describeTestCyborgPods(pods))
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(1), clique.Spec.Replicas)

	t.Log("Scale: two replicas mean two Cyborg Pods in each occupied fabric pod; the Pod with replica index 1 and rank 0 loses its position, and Grove creates a Pod in its place")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(2))
	updateTestDGD(t, r, child, dgd)
	for range 3 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(2), clique.Spec.Replicas)
	require.Empty(t, listTestCyborgPods(t, ctx, r.Client, clique))
	createLPXTestObjects(t, ctx, r.Client, newTestReleasedCyborgPod(clique, 0), newTestReleasedCyborgPod(clique, 1))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods = listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"b", "b"}, testCyborgFabricPods(pods))
	require.Equal(t, []string{"0/0", "1/1"}, testCyborgRanks(pods), "each replica index is congruent to its rank modulo the new count")
	for _, pod := range pods {
		require.Subset(t, pod.Annotations, shape, "the pin of %s has the pipeline shape", pod.Name)
	}

	t.Log("Provision again when the scheduler releases the plan, and keep the Pods that are in place")
	requests, err = r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	for _, request := range requests {
		request.Status.Phase = lpxv1alpha1.RequestPhaseReleasing
		require.NoError(t, r.Update(ctx, request))
	}
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(6), clique.Spec.Replicas)
	createLPXTestObjects(t, ctx, r.Client,
		newTestReleasedCyborgPod(clique, 2), newTestReleasedCyborgPod(clique, 3), newTestReleasedCyborgPod(clique, 4), newTestReleasedCyborgPod(clique, 5))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods = listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"b", "b", "a", "a", "c", "c"}, testCyborgFabricPods(pods))
	require.Equal(t, []string{"0/0", "1/1", "0/2", "1/3", "0/4", "1/5"}, testCyborgRanks(pods), "each fabric pod has the ranks 0 and 1, and no replica index occurs two times")
}

func TestLPXCyborgPlacementDoesNotWaitForDesiredState(t *testing.T) {
	ctx := t.Context()

	t.Log("Run one hybrid workload with per-fabric-pod placement in a cluster with one fabric pod")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	conductor := dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor)
	conductor.PodTemplate.Annotations = map[string]string{cyborgPlacementAnnotation: cyborgPlacementPerFabricPod}
	r := newLPXTestReconciler(t, registry, child, dgd, newTestFabricPodNode("gpu-a", "a"))
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	createLPXTestObjects(t, ctx, r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2})...)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 3 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	clique := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: pcs.Namespace, Name: workloads[0].ConductorCliqueName(0)}, clique))

	t.Log("A build download for a new revision holds every pass before the desired workload is resolved")
	r.modelRegistry = &downloadOrderedLPXRegistry{ModelRegistry: registry, buildURL: url.URL{Scheme: lpx.BuildSchemeGCS, Host: "bucket", Path: "/build"}}

	t.Log("Grove replaces a Cyborg Pod of the running workload, and the new Pod has the placement gate of its template")
	createLPXTestObjects(t, ctx, r.Client, newTestReleasedCyborgPod(clique, 0))
	result, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Positive(t, result.RequeueAfter, "the pass waits for the download")

	t.Log("The placement does not wait: it is known from observed objects")
	pods := listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"a"}, testCyborgFabricPods(pods))
	require.Empty(t, pods[0].Spec.SchedulingGates)

	t.Log("The API server refuses the pin of the next Pod: the pass reports it, also when it stops before the workloads")
	require.NoError(t, r.Delete(ctx, pods[0]))
	createLPXTestObjects(t, ctx, r.Client, newTestReleasedCyborgPod(clique, 0))
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Patch: func(ctx context.Context, delegated client.WithWatch, object client.Object, patch client.Patch, opts ...client.PatchOption) error {
			if _, pod := object.(*corev1.Pod); pod {
				return apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, object.GetName(), fmt.Errorf("denied"))
			}
			return delegated.Patch(ctx, object, patch, opts...)
		},
	})
	_, err = r.Reconcile(ctx, key)
	require.ErrorContains(t, err, "place Cyborg Pod")
}

func TestLPXCyborgPlacementErrorDoesNotStopItsCorrection(t *testing.T) {
	ctx := t.Context()

	t.Log("Select per-fabric-pod placement with a Cyborg node selector that matches no Node")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	conductor := dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor)
	conductor.PodTemplate.Annotations = map[string]string{cyborgPlacementAnnotation: cyborgPlacementPerFabricPod}
	conductor.PodTemplate.Spec.NodeSelector = map[string]string{"pool": "wrong"}
	r := newLPXTestReconciler(t, registry, child, dgd, newTestFabricPodNode("gpu-a", "a", "pool", "gpu"))
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	createLPXTestObjects(t, ctx, r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2})...)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	cliqueKey := client.ObjectKey{Namespace: pcs.Namespace, Name: workloads[0].ConductorCliqueName(0)}

	t.Log("Report the PodClique that has no selectable Node")
	_, err = r.Reconcile(ctx, key)
	require.ErrorContains(t, err, "no Node with label")
	require.ErrorContains(t, err, cliqueKey.Name)

	t.Log("The user corrects the selector: the error must not stop the PodCliqueSet write")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.NodeSelector = map[string]string{"pool": "gpu"}
	updateTestDGD(t, r, child, dgd)
	_, err = r.Reconcile(ctx, key)
	require.ErrorContains(t, err, "no Node with label", "Grove has not replaced the PodClique yet")
	live := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), live))
	index := slices.IndexFunc(live.Spec.Template.Cliques, func(template *grovev1alpha1.PodCliqueTemplateSpec) bool {
		return template.Name == workloads[0].ConductorTemplate()
	})
	require.Equal(t, map[string]string{"pool": "gpu"}, live.Spec.Template.Cliques[index].Spec.PodSpec.NodeSelector)

	t.Log("The PodClique still has the old selector, so the placement still has no Node: it reads the PodClique, not the template")
	_, err = r.Reconcile(ctx, key)
	require.ErrorContains(t, err, "no Node with label")

	t.Log("After Grove gives the PodClique the corrected template, the placement provisions")
	clique := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	clique.Spec.PodSpec.NodeSelector = map[string]string{"pool": "gpu"}
	require.NoError(t, r.Update(ctx, clique))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
}

func TestLPXCyborgPlacementOutlivesItsAnnotation(t *testing.T) {
	ctx := t.Context()

	t.Log("Run one hybrid workload with one explicit Cyborg replica for each of three fabric pods")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	conductor := dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor)
	conductor.PodTemplate.Annotations = map[string]string{cyborgPlacementAnnotation: cyborgPlacementPerFabricPod}
	conductor.Replicas = new(int32(1))
	r := newLPXTestReconciler(t, registry, child, dgd,
		newTestFabricPodNode("gpu-a", "a"), newTestFabricPodNode("gpu-b", "b"), newTestFabricPodNode("gpu-c", "c"))
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	createLPXTestObjects(t, ctx, r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2})...)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	cliqueKey := client.ObjectKey{Namespace: pcs.Namespace, Name: workloads[0].ConductorCliqueName(0)}
	for range 3 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	clique := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(3), clique.Spec.Replicas)

	t.Log("The user removes the annotation; Grove has not replaced this PodClique yet, so it keeps the placement label")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Annotations = nil
	updateTestDGD(t, r, child, dgd)
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"), "the explicit replica count is not a pending capacity change for a placed PodClique")
	for range 2 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, cyborgPlacementPerFabricPod, clique.Labels[cyborgPlacementLabel])

	t.Log("The template of that PodClique still gates its Pods, so the placement keeps its capacity and pins them")
	require.Equal(t, int32(3), clique.Spec.Replicas, "the explicit replica count does not replace the placement capacity")
	createLPXTestObjects(t, ctx, r.Client, newTestReleasedCyborgPod(clique, 0))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pods := listTestCyborgPods(t, ctx, r.Client, clique)
	require.Equal(t, []string{"a"}, testCyborgFabricPods(pods))
	require.Empty(t, pods[0].Spec.SchedulingGates)

	t.Log("After Grove replaces the PodClique without the label, the explicit replica count applies")
	delete(clique.Labels, cyborgPlacementLabel)
	require.NoError(t, r.Update(ctx, clique))
	for range 2 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, cliqueKey, clique))
	require.Equal(t, int32(1), clique.Spec.Replicas)
}

func TestLPXCyborgPlacementOfPods(t *testing.T) {
	placement, grove := corev1.PodSchedulingGate{Name: cyborgPlacementGate}, corev1.PodSchedulingGate{Name: grovePodGangGate}
	quota := corev1.PodSchedulingGate{Name: "example.com/quota"}
	bound, degraded := lpxv1alpha1.RequestPhaseBound, lpxv1alpha1.RequestPhaseDegraded

	// The Cyborg PodClique of workload replica 0, with the placement label of its template.
	clique := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-0-cond", Namespace: "default", UID: "clique-uid", ResourceVersion: "1",
		Labels:      map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker},
	}
	// A Pod that no Node has, with these scheduling gates.
	gated := func(index int, gates ...corev1.PodSchedulingGate) *corev1.Pod {
		pod := newTestCyborgPod(clique, index)
		pod.Spec.SchedulingGates = gates
		return pod
	}
	// A Pod without a gate that the scheduler bound to node.
	scheduled := func(index int, node string) *corev1.Pod {
		pod := gated(index)
		pod.Spec.NodeName = node
		return pod
	}
	// A Pod that the controller pinned and the scheduler bound in fabricPod. Its replica index is its Grove index.
	placed := func(index int, fabricPod string, rank int) *corev1.Pod {
		pod := scheduled(index, "gpu-"+fabricPod)
		pod.Labels[cyborgFabricPodLabel], pod.Spec.NodeSelector = fabricPod, map[string]string{fabricPodLabel: fabricPod}
		pod.Labels[cyborgFabricPodRankLabel], pod.Labels[cyborgReplicaIndexLabel] = strconv.Itoa(rank), strconv.Itoa(index)
		return pod
	}
	unranked := placed(2, "a", 0)
	delete(unranked.Labels, cyborgFabricPodRankLabel)
	delete(unranked.Labels, cyborgReplicaIndexLabel)
	// One GPU Node in each fabric pod.
	nodes := func(fabricPods ...string) (nodes []*corev1.Node) {
		for _, fabricPod := range fabricPods {
			nodes = append(nodes, newTestFabricPodNode("gpu-"+fabricPod, fabricPod))
		}
		return nodes
	}
	// The request of workload replica 0, with a committed plan in fabricPods. A hybrid workload has one model.
	request := func(phase lpxv1alpha1.RequestPhase, fabricPods ...string) *lpxv1alpha1.LPUPipelineRequest {
		return newTestPlacedPipelineRequest("default", "pcs-0-lpx", 0, phase, fabricPods...)
	}
	// The request of workload replica 0, with a committed plan of one partition in each of fabricPods, in that order.
	planned := func(fabricPods ...string) *lpxv1alpha1.LPUPipelineRequest {
		request := request(bound)
		selections := make([]lpxv1alpha1.NodeLocalPartitionSelection, len(fabricPods))
		for position, fabricPod := range fabricPods {
			selections[position] = lpxv1alpha1.NodeLocalPartitionSelection{
				ModelPartitionID: int64(position),
				SelectedRows:     []lpxv1alpha1.NodeLocalSelectedRow{{Endpoint: lpxv1alpha1.NodeLocalEndpoint{FabricID: fabricPod}}},
			}
		}
		request.Status.Committed.Plan.Placement.NodeLocal.PartitionSelections = selections
		return request
	}
	// A placed Pod with the pipeline shape that its containers read at their start.
	staged := func(pod *corev1.Pod, stage, count, stages string) *corev1.Pod {
		pod.Annotations[cyborgPipelineStageAnnotation], pod.Annotations[cyborgPipelineStageCountAnnotation] = stage, count
		pod.Annotations[cyborgPipelineStagesAnnotation] = stages
		return pod
	}
	changed := request(bound, "b")
	changed.Generation++
	releasing := request(degraded, "b")
	releasing.Status.Committed.Execution.Release = &lpxv1alpha1.ReleaseJournal{RequestedAtGeneration: 1}

	for _, tc := range []struct {
		name string
		// replicas is the Cyborg count of the PodCliqueSet template: the count for each fabric pod.
		replicas int32
		// capacity is the replica count of the PodClique before the pass.
		capacity     int32
		nodes        []*corev1.Node
		nodeSelector map[string]string
		requests     []*lpxv1alpha1.LPUPipelineRequest
		pods         []*corev1.Pod
		// want describes each Pod that stays, in Grove index order (see describeTestCyborgPods).
		want []string
		// wantGates are the scheduling gates of the first Pod that stays, when not nil.
		wantGates    []corev1.PodSchedulingGate
		wantCapacity int32
		// denied are the Pods, as positions in pods, whose pin or removal the API server refuses.
		denied []int
		// changed are the Pods, as positions in pods, whose pin or removal has a version conflict.
		changed []int
		// wantErr is a part of the error of the pass, when not empty.
		wantErr string
		// wantErrPods are the Pods, as positions in pods, that the error names.
		wantErrPods []int
		// layout is the partition layout annotation of the PodClique, when not empty.
		layout string
		// wantStages is "<stage>/<stage count> <stages>" for each Pod that stays, in
		// Grove index order, and "-" for a Pod without a pipeline shape. Nil is no shape on each Pod.
		wantStages []string
	}{
		{
			name:     "in a provision, a Pod takes the fabric pod, the rank and the replica index of its Grove index, also before the Pods with lower indexes exist",
			replicas: 2, capacity: 6, nodes: nodes("a", "b", "c"),
			pods:         []*corev1.Pod{gated(4, placement), gated(1, placement), gated(3, placement)},
			want:         []string{"1 a 1/1", "3 b 1/3", "4 c 0/4"},
			wantCapacity: 6,
		},
		{
			name:     "a Pod that Grove has not released keeps the placement gate: Grove removes its gate with a list of the gates that stay",
			replicas: 1, capacity: 1, nodes: nodes("a"),
			pods: []*corev1.Pod{gated(0, placement, grove)},
			want: []string{"0 -"}, wantGates: []corev1.PodSchedulingGate{placement, grove}, wantCapacity: 1,
		},
		{
			name:     "the pin keeps the gate of another owner",
			replicas: 1, capacity: 1, nodes: nodes("a"),
			pods: []*corev1.Pod{gated(0, quota, placement)},
			want: []string{"0 a 0/0"}, wantGates: []corev1.PodSchedulingGate{quota}, wantCapacity: 1,
		},
		{
			name:     "a Pod without the placement gate gets no placement, in whatever state, and does not stop the Pod after it: Grove must keep the gates of the template",
			replicas: 1, capacity: 4, nodes: nodes("a", "b", "c", "d"),
			pods: []*corev1.Pod{gated(0, grove), gated(1), scheduled(2, "gpu-c"), gated(3, placement)},
			want: []string{"0 -", "1 -", "2 -", "3 d 0/3"}, wantCapacity: 4,
			wantErr: "ai-dynamo/grove#1019", wantErrPods: []int{0, 1, 2},
		},
		{
			name:     "a Pod without the placement gate holds the capacity: a Grove that drops the gate would create more Pods that nothing can place",
			replicas: 1, capacity: 1, nodes: nodes("a", "b", "c"),
			pods: []*corev1.Pod{gated(0)},
			want: []string{"0 -"}, wantCapacity: 1,
			wantErr: "ai-dynamo/grove#1019", wantErrPods: []int{0},
		},
		{
			name:     "a refused pin does not stop the pin of the next Pod, and holds the capacity: a scale-in could remove the Pod that the next pass places",
			replicas: 1, capacity: 3, nodes: nodes("a", "b"),
			pods: []*corev1.Pod{gated(0, placement), gated(1, placement), gated(2, placement)}, denied: []int{0},
			want: []string{"0 -", "1 b 0/1", "2 -"}, wantCapacity: 3,
			wantErr: "place Cyborg Pod", wantErrPods: []int{0},
		},
		{
			name:     "a refused removal does not stop the removal of the next Pod",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)}, denied: []int{0},
			want: []string{"0 a 0/0", "1 b 0/1"}, wantCapacity: 3,
			wantErr: "delete Cyborg Pod", wantErrPods: []int{0},
		},
		{
			name:     "only the fabric pods that the node selector of the PodClique can select get Pods",
			replicas: 1, capacity: 2,
			nodes:        []*corev1.Node{newTestFabricPodNode("gpu-a", "a", "pool", "gpu"), newTestFabricPodNode("gpu-b", "b", "pool", "cpu")},
			nodeSelector: map[string]string{"pool": "gpu"},
			pods:         []*corev1.Pod{gated(0, placement), gated(1, placement)},
			want:         []string{"0 a 0/0", "1 -"}, wantCapacity: 1,
		},
		{
			name:     "a request without a bound plan keeps the provision in every fabric pod",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(lpxv1alpha1.RequestPhaseBinding, "b")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1", "2 c 0/2"}, wantCapacity: 3,
		},
		{
			name:     "when the request is Degraded, only the fabric pods of its plan keep their Pods; the capacity waits until Grove has observed the removals",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(degraded, "b")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)},
			want:     []string{"1 b 0/1"}, wantCapacity: 3,
		},
		{
			name:     "a Degraded request that the scheduler releases keeps the provision in every fabric pod",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{releasing},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1", "2 c 0/2"}, wantCapacity: 3,
		},
		{
			name:     "a bound plan with a selected row that has no fabric pod keeps the provision in every fabric pod",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b", "")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1", "2 c 0/2"}, wantCapacity: 3,
		},
		{
			name:     "the capacity follows when Grove has created a Pod for each removed one",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{gated(0, placement), placed(1, "b", 0), gated(2, placement)},
			want:     []string{"0 -", "1 b 0/1", "2 -"}, wantCapacity: 1,
		},
		{
			name:     "a replacement Pod takes the rank that its fabric pod lost, and the lowest free replica index of that rank",
			replicas: 2, capacity: 4, nodes: nodes("a", "b", "c", "d"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b", "d")},
			pods:     []*corev1.Pod{gated(0, placement), placed(2, "b", 0), placed(3, "b", 1), placed(6, "d", 0)},
			want:     []string{"0 d 1/1", "2 b 0/2", "3 b 1/3", "6 d 0/6"}, wantCapacity: 4,
		},
		{
			name:     "a scale-in keeps the Pod with the lower rank in each fabric pod",
			replicas: 1, capacity: 4, nodes: nodes("a", "b", "c", "d"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b", "d")},
			pods:     []*corev1.Pod{placed(2, "b", 0), placed(3, "b", 1), placed(6, "d", 0), placed(7, "d", 1)},
			want:     []string{"2 b 0/2", "6 d 0/6"}, wantCapacity: 4,
		},
		{
			name:     "a scale-in does not keep a rank that is not below the new count: the new Pod takes rank 0",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{gated(2, placement), placed(3, "b", 1)},
			want:     []string{"2 b 0/2"}, wantCapacity: 2,
		},
		{
			name:     "a scale-out does not keep a replica index that is not congruent to its rank",
			replicas: 2, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{gated(0, placement), placed(1, "b", 0)},
			want:     []string{"0 b 0/0"}, wantCapacity: 2,
		},
		{
			name:     "a refused removal stops the pins of the pass: the Pod that stays runs with the rank that a new Pod would take",
			replicas: 2, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{gated(0, placement), placed(1, "b", 0)}, denied: []int{1},
			want: []string{"0 -", "1 b 0/1"}, wantCapacity: 2,
			wantErr: "delete Cyborg Pod", wantErrPods: []int{1},
		},
		{
			name:     "a removal with a version conflict stops the pins of the pass and is not an error: the next version of the Pod starts a new pass",
			replicas: 2, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{request(bound, "b")},
			pods:     []*corev1.Pod{gated(0, placement), placed(1, "b", 0)}, changed: []int{1},
			want: []string{"0 -", "1 b 0/1"}, wantCapacity: 2,
		},
		{
			name:     "a pin with a version conflict stops the next pins and holds the capacity: that Pod can have a position from an earlier pass",
			replicas: 1, capacity: 1, nodes: nodes("a", "b"),
			pods: []*corev1.Pod{gated(0, placement), gated(1, placement)}, changed: []int{0},
			want: []string{"0 -", "1 -"}, wantCapacity: 1,
		},
		{
			name:     "a placed Pod without its own rank and replica index has no position",
			replicas: 2, capacity: 2, nodes: nodes("a"),
			pods: []*corev1.Pod{placed(0, "a", 0), placed(1, "a", 0), unranked},
			want: []string{"0 a 0/0"}, wantCapacity: 2,
		},
		{
			name:     "a final plan gives each Pod that waits the stage of its fabric pod: the position of the fabric pod in the plan, not the order of its name",
			replicas: 1, capacity: 3, nodes: nodes("a", "b", "c"), layout: "0,1,1,0,0",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("b", "a")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), placed(2, "c", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1"}, wantStages: []string{"1/2 2,3", "0/2 2,3"}, wantCapacity: 3,
		},
		{
			name:     "a replacement Pod gets the pipeline shape in its pin: its containers start immediately",
			replicas: 2, capacity: 4, nodes: nodes("a", "b"), layout: "1,1",
			requests:   []*lpxv1alpha1.LPUPipelineRequest{planned("a", "b")},
			pods:       []*corev1.Pod{staged(placed(0, "a", 0), "0", "2", "1,1"), staged(placed(1, "a", 1), "0", "2", "1,1"), staged(placed(2, "b", 0), "1", "2", "1,1"), gated(3, placement)},
			want:       []string{"0 a 0/0", "1 a 1/1", "2 b 0/2", "3 b 1/3"},
			wantStages: []string{"0/2 1,1", "0/2 1,1", "1/2 1,1", "1/2 1,1"}, wantCapacity: 4,
		},
		{
			name:     "a plan in one fabric pod gives one stage with each Cyborg partition",
			replicas: 1, capacity: 1, nodes: nodes("a"), layout: "0,1,1,0",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a", "a")},
			pods:     []*corev1.Pod{placed(0, "a", 0)},
			want:     []string{"0 a 0/0"}, wantStages: []string{"0/1 4"}, wantCapacity: 1,
		},
		{
			name:     "a Pod with the shape of an earlier plan has no position: its containers read the shape only when they start",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"), layout: "1,1,1",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a", "b", "b")},
			pods:     []*corev1.Pod{staged(placed(0, "a", 0), "0", "2", "2,1"), staged(placed(1, "b", 0), "1", "2", "1,2")},
			want:     []string{"1 b 0/1"}, wantStages: []string{"1/2 1,2"}, wantCapacity: 2,
		},
		{
			name:     "a plan that returns to a fabric pod keeps its Pods and gives them no stages: the partitions of that fabric pod are not one range",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"), layout: "1,1,1",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a", "b", "a")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0), gated(2, placement)},
			want:     []string{"0 a 0/0", "1 b 0/1", "2 -"}, wantCapacity: 2,
			wantErr: "returns to fabric pod \"a\"",
		},
		{
			name:     "before a plan is final, no Pod gets a pipeline shape and a Pod keeps the shape that it has",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"), layout: "1,1",
			requests: []*lpxv1alpha1.LPUPipelineRequest{releasing},
			pods:     []*corev1.Pod{staged(placed(0, "a", 0), "0", "2", "1,1"), gated(1, placement)},
			want:     []string{"0 a 0/0", "1 b 0/1"}, wantStages: []string{"0/2 1,1", "-"}, wantCapacity: 2,
		},
		{
			name:     "a PodClique without the partition layout gets no pipeline shape",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a", "b")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1"}, wantCapacity: 2,
		},
		{
			name:     "a refused write of the pipeline shape is an error and does not stop the write for the next Pod",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"), layout: "1,1",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a", "b")},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0)}, denied: []int{0},
			want: []string{"0 a 0/0", "1 b 0/1"}, wantStages: []string{"-", "1/2 1,1"}, wantCapacity: 2,
			wantErr: "record the pipeline stage of Cyborg Pod", wantErrPods: []int{0},
		},
		{
			name:     "a version conflict of the pipeline shape write is not an error: the next Pod version starts a new pass",
			replicas: 1, capacity: 1, nodes: nodes("a"), layout: "1",
			requests: []*lpxv1alpha1.LPUPipelineRequest{planned("a")},
			pods:     []*corev1.Pod{placed(0, "a", 0)}, changed: []int{0},
			want: []string{"0 a 0/0"}, wantStages: []string{"-"}, wantCapacity: 1,
		},
		{
			name:     "the plan of an earlier generation of a request selects no fabric pods",
			replicas: 1, capacity: 2, nodes: nodes("a", "b"),
			requests: []*lpxv1alpha1.LPUPipelineRequest{changed},
			pods:     []*corev1.Pod{placed(0, "a", 0), placed(1, "b", 0)},
			want:     []string{"0 a 0/0", "1 b 0/1"}, wantCapacity: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			t.Log("Given the observed PodCliqueSet, PodClique, Nodes, requests and Cyborg Pods of one workload replica")
			pcs := &grovev1alpha1.PodCliqueSet{Name: "pcs", Namespace: "default", Generation: 1}
			pcs.Spec.Template.Cliques = []*grovev1alpha1.PodCliqueTemplateSpec{{Name: "cond", Spec: grovev1alpha1.PodCliqueSpec{Replicas: tc.replicas}}}
			pcs.Spec.Template.PodCliqueScalingGroupConfigs = []grovev1alpha1.PodCliqueScalingGroupConfig{{Name: "lpx", CliqueNames: []string{"cond"}}}
			pcsg := &grovev1alpha1.PodCliqueScalingGroup{Name: "pcs-0-lpx", Namespace: "default"}
			pcsg.Spec.Replicas = 1
			observed := clique.DeepCopy()
			observed.Spec.Replicas, observed.Spec.PodSpec.NodeSelector = tc.capacity, tc.nodeSelector
			if tc.layout != "" {
				observed.Annotations[cyborgPartitionsAnnotation] = tc.layout
			}
			objects := []client.Object{observed}
			for _, node := range tc.nodes {
				objects = append(objects, node)
			}
			for _, pod := range tc.pods {
				objects = append(objects, pod)
			}
			requests := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
			for _, request := range tc.requests {
				requests[request.Name] = request
			}
			refuse := func(object client.Object) error {
				if slices.ContainsFunc(tc.denied, func(position int) bool { return tc.pods[position].Name == object.GetName() }) {
					return apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, object.GetName(), fmt.Errorf("denied"))
				}
				if slices.ContainsFunc(tc.changed, func(position int) bool { return tc.pods[position].Name == object.GetName() }) {
					return apierrors.NewConflict(schema.GroupResource{Resource: "pods"}, object.GetName(), fmt.Errorf("changed"))
				}
				return nil
			}
			r := &graphReconciler{config: &configv1alpha1.OperatorConfiguration{}, Client: interceptor.NewClient(newLPXTestClient(t, objects...), interceptor.Funcs{
				Patch: func(ctx context.Context, delegated client.WithWatch, object client.Object, patch client.Patch, opts ...client.PatchOption) error {
					if err := refuse(object); err != nil {
						return err
					}
					return delegated.Patch(ctx, object, patch, opts...)
				},
				Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
					if err := refuse(object); err != nil {
						return err
					}
					return delegated.Delete(ctx, object, opts...)
				},
			})}

			t.Log("When the controller reconciles the placement")
			err := r.reconcileCyborgPlacement(ctx,
				pcs, map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg}, map[string]*grovev1alpha1.PodClique{observed.Name: observed}, requests)
			if tc.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tc.wantErr)
			}
			for _, position := range tc.wantErrPods {
				require.ErrorContains(t, err, tc.pods[position].Name)
			}

			t.Log("Then the Pods and the capacity of the PodClique are these")
			pods := listTestCyborgPods(t, ctx, r.Client, observed)
			require.Equal(t, tc.want, describeTestCyborgPods(pods))
			for _, pod := range pods {
				if pod.Labels[cyborgFabricPodLabel] != "" && pod.Spec.NodeName == "" {
					require.Equal(t, map[string]string{fabricPodLabel: pod.Labels[cyborgFabricPodLabel]}, pod.Spec.NodeSelector, "the pin of %s", pod.Name)
					require.NotContains(t, pod.Spec.SchedulingGates, placement, "the pin of %s removes the placement gate in the same write", pod.Name)
				}
			}
			if tc.wantGates != nil {
				require.Equal(t, tc.wantGates, pods[0].Spec.SchedulingGates)
			}
			wantStages := tc.wantStages
			if wantStages == nil {
				wantStages = slices.Repeat([]string{"-"}, len(pods))
			}
			var stages []string
			for _, pod := range pods {
				stage := "-"
				if pod.Annotations[cyborgPipelineStageAnnotation] != "" {
					stage = pod.Annotations[cyborgPipelineStageAnnotation] + "/" + pod.Annotations[cyborgPipelineStageCountAnnotation] + " " + pod.Annotations[cyborgPipelineStagesAnnotation]
				}
				stages = append(stages, stage)
			}
			require.Equal(t, wantStages, stages, "the sidecar and Cyborg of each Pod read this pipeline shape when they start")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(observed), observed))
			require.Equal(t, tc.wantCapacity, observed.Spec.Replicas)
		})
	}
}

func TestLPXCyborgPipelineStages(t *testing.T) {
	// A plan with one partition in each of fabricPods, in that order. A fabric pod
	// "x+y" is a partition with rows in x and in y.
	plan := func(fabricPods ...string) []lpxv1alpha1.NodeLocalPartitionSelection {
		selections := make([]lpxv1alpha1.NodeLocalPartitionSelection, len(fabricPods))
		for position, fabricPod := range fabricPods {
			selections[position].ModelPartitionID = int64(position)
			for row := range strings.SplitSeq(fabricPod, "+") {
				selections[position].SelectedRows = append(selections[position].SelectedRows, lpxv1alpha1.NodeLocalSelectedRow{Endpoint: lpxv1alpha1.NodeLocalEndpoint{FabricID: row}})
			}
		}
		return selections
	}
	renumbered := plan("x", "y")
	renumbered[0].ModelPartitionID, renumbered[1].ModelPartitionID = 1, 0

	for _, tc := range []struct {
		name string
		// layout has the number of plan partitions of each Cyborg partition: 0 is a local partition.
		layout string
		plans  [][]lpxv1alpha1.NodeLocalPartitionSelection
		// want is "<fabric pod>=<stage>" for each fabric pod in stage order, then the stages value.
		want    string
		wantErr string
	}{
		{name: "the fabric pod of the first partition is stage 0", layout: "1,1,1,1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "x", "y", "y", "y")}, want: "x=0 y=1 2,3"},
		{name: "the stage order is the order of the plan, not the order of the fabric pod names", layout: "1,1,1,1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("y", "y", "x", "x", "x")}, want: "y=0 x=1 2,3"},
		{name: "a plan that returns to a fabric pod has no stages", layout: "1,1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y", "x")}, wantErr: `returns to fabric pod "x" at Cyborg partition 2`},
		{name: "a plan in one fabric pod is one stage", layout: "1,1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "x", "x")}, want: "x=0 3"},
		{name: "the local partitions before the first LPU partition are in stage 0, and each other one is in the stage of the LPU partition before it", layout: "0,1,1,0,0", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y")}, want: "x=0 y=1 2,3"},
		{name: "the border between two stages is directly before an LPU partition", layout: "1,0,0,1,0", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y")}, want: "x=0 y=1 3,2"},
		{name: "local partitions do not hide a return to a fabric pod", layout: "1,0,1,0,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y", "x")}, wantErr: `returns to fabric pod "x" at Cyborg partition 4`},
		{name: "three fabric pods are three stages", layout: "0,1,1,1,0,0", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("b", "c", "a")}, want: "b=0 c=1 a=2 2,1,3"},
		{name: "a Cyborg partition with two plan partitions is one entry of its stage", layout: "2,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "x", "y")}, want: "x=0 y=1 1,1"},
		{name: "a Cyborg partition in two fabric pods has no stage", layout: "2,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y", "y")}, wantErr: `Cyborg partition 0 is in fabric pods "x" and "y"`},
		{name: "a plan partition with rows in two fabric pods has no stage", layout: "1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "x+y")}, wantErr: `partition 1 of the plan is in fabric pods "x" and "y"`},
		{name: "the partition IDs of the plan are their positions", layout: "1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{renumbered}, wantErr: "partition 0 of the plan has model partition ID 1"},
		{name: "a layout with fewer plan partitions than the plan is refused", layout: "1,0", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y")}, wantErr: "does not agree with a plan of 2 partitions"},
		{name: "a layout with more plan partitions than the plan is refused", layout: "1,1,1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y")}, wantErr: "does not agree with a plan of 2 partitions"},
		{name: "a layout that is not a list of counts is refused", layout: "1,x", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x", "y")}, wantErr: "does not agree with a plan of 2 partitions"},
		{name: "a workload replica with two plans has no stages: the stages are those of one plan", layout: "1", plans: [][]lpxv1alpha1.NodeLocalPartitionSelection{plan("x"), plan("x")}, wantErr: "2 committed plans"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plans := make(map[string][]lpxv1alpha1.NodeLocalPartitionSelection)
			for index, plan := range tc.plans {
				plans[strconv.Itoa(index)] = plan
			}

			pipeline, err := pipelineStages(tc.layout, plans)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				require.Nil(t, pipeline)
				return
			}
			require.NoError(t, err)

			stages := make([]string, len(pipeline))
			var split string
			for fabricPod, annotations := range pipeline {
				stage, err := strconv.Atoi(annotations[cyborgPipelineStageAnnotation])
				require.NoError(t, err)
				require.Equal(t, strconv.Itoa(len(pipeline)), annotations[cyborgPipelineStageCountAnnotation], "the stage count is the number of fabric pods of the plan")
				stages[stage], split = fabricPod+"="+annotations[cyborgPipelineStageAnnotation], annotations[cyborgPipelineStagesAnnotation]
			}
			require.Equal(t, tc.want, strings.Join(append(stages, split), " "))
		})
	}
}

func TestLPXCyborgPlacementContinuesPastOnePodClique(t *testing.T) {
	ctx := t.Context()

	t.Log("Two workload replicas have a placed PodClique: the first one selects no Node, the second one selects fabric pod a")
	pcs := &grovev1alpha1.PodCliqueSet{Name: "pcs", Namespace: "default"}
	pcs.Spec.Template.Cliques = []*grovev1alpha1.PodCliqueTemplateSpec{{Name: "cond", Spec: grovev1alpha1.PodCliqueSpec{Replicas: 1}}}
	pcs.Spec.Template.PodCliqueScalingGroupConfigs = []grovev1alpha1.PodCliqueScalingGroupConfig{{Name: "lpx", CliqueNames: []string{"cond"}}}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{Name: "pcs-0-lpx", Namespace: "default"}
	pcsg.Spec.Replicas = 2
	placed, role := map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod}, map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker}
	unselectable := &grovev1alpha1.PodClique{Name: "pcs-0-lpx-0-cond", Namespace: "default", UID: "clique-0", ResourceVersion: "1", Labels: placed, Annotations: role}
	unselectable.Spec.Replicas, unselectable.Spec.PodSpec.NodeSelector = 1, map[string]string{"pool": "wrong"}
	selectable := &grovev1alpha1.PodClique{Name: "pcs-0-lpx-1-cond", Namespace: "default", UID: "clique-1", ResourceVersion: "1", Labels: placed, Annotations: role}
	selectable.Spec.Replicas = 1
	r := &graphReconciler{
		Client: newLPXTestClient(t, unselectable, selectable, newTestReleasedCyborgPod(selectable, 0), newTestFabricPodNode("gpu-a", "a", "pool", "gpu")),
		config: &configv1alpha1.OperatorConfiguration{},
	}

	t.Log("Name the PodClique without a Node, and still pin the Pod of the other PodClique")
	err := r.reconcileCyborgPlacement(ctx, pcs,
		map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg},
		map[string]*grovev1alpha1.PodClique{unselectable.Name: unselectable, selectable.Name: selectable}, nil)
	require.ErrorContains(t, err, unselectable.Name)
	require.Equal(t, []string{"0 a 0/0"}, describeTestCyborgPods(listTestCyborgPods(t, ctx, r.Client, selectable)))
}

func TestLPXCyborgPlacementSelectsOnlyCyborgPodCliques(t *testing.T) {
	ctx := t.Context()

	t.Log("An operator before the placement let a user set the placement label on an Agent role, and on a Cyborg role with a different value")
	pcs := &grovev1alpha1.PodCliqueSet{Name: "pcs", Namespace: "default"}
	pcs.Spec.Template.Cliques = []*grovev1alpha1.PodCliqueTemplateSpec{{Name: "cond", Spec: grovev1alpha1.PodCliqueSpec{Replicas: 1}}}
	pcs.Spec.Template.PodCliqueScalingGroupConfigs = []grovev1alpha1.PodCliqueScalingGroupConfig{{Name: "lpx", CliqueNames: []string{"cond"}}}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{Name: "pcs-0-lpx", Namespace: "default"}
	pcsg.Spec.Replicas = 2
	agent := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-0-cond", Namespace: "default", UID: "clique-0", ResourceVersion: "1",
		Labels:      map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleAgent},
	}
	otherMode := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-1-cond", Namespace: "default", UID: "clique-1", ResourceVersion: "1",
		Labels:      map[string]string{cyborgPlacementLabel: "false"},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker},
	}
	agent.Spec.Replicas, otherMode.Spec.Replicas = 3, 3
	r := &graphReconciler{
		Client: newLPXTestClient(t, agent, otherMode, newTestReleasedCyborgPod(agent, 0), newTestReleasedCyborgPod(otherMode, 0), newTestFabricPodNode("gpu-a", "a")),
		config: &configv1alpha1.OperatorConfiguration{},
	}

	t.Log("The placement changes no Pod and no capacity of these PodCliques")
	require.NoError(t, r.reconcileCyborgPlacement(ctx, pcs,
		map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg}, map[string]*grovev1alpha1.PodClique{agent.Name: agent, otherMode.Name: otherMode}, nil))
	for _, clique := range []*grovev1alpha1.PodClique{agent, otherMode} {
		require.Equal(t, []string{"0 -"}, describeTestCyborgPods(listTestCyborgPods(t, ctx, r.Client, clique)), clique.Name)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(clique), clique))
		require.Equal(t, int32(3), clique.Spec.Replicas, clique.Name)
	}
}

func TestLPXCyborgPlacementDoesNotScaleFromAnOldObservation(t *testing.T) {
	ctx := t.Context()

	t.Log("The pass observes a placed PodClique with capacity for one of two fabric pods")
	pcs := &grovev1alpha1.PodCliqueSet{Name: "pcs", Namespace: "default"}
	pcs.Spec.Template.Cliques = []*grovev1alpha1.PodCliqueTemplateSpec{{Name: "cond", Spec: grovev1alpha1.PodCliqueSpec{Replicas: 1}}}
	pcs.Spec.Template.PodCliqueScalingGroupConfigs = []grovev1alpha1.PodCliqueScalingGroupConfig{{Name: "lpx", CliqueNames: []string{"cond"}}}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{Name: "pcs-0-lpx", Namespace: "default"}
	pcsg.Spec.Replicas = 1
	observed := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-0-cond", Namespace: "default", UID: "clique-uid", ResourceVersion: "1",
		Labels:      map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker},
	}
	observed.Spec.Replicas = 1
	r := &graphReconciler{
		Client: newLPXTestClient(t, observed.DeepCopy(), newTestFabricPodNode("gpu-a", "a"), newTestFabricPodNode("gpu-b", "b")),
		config: &configv1alpha1.OperatorConfiguration{},
	}

	t.Log("The role drops the placement, and the PodClique of that name no longer has the label")
	current := observed.DeepCopy()
	current.Labels = nil
	require.NoError(t, r.Update(ctx, current))

	t.Log("The placement does not scale the PodClique that it no longer owns, and the conflict starts a new pass")
	err := r.reconcileCyborgPlacement(ctx, pcs,
		map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg}, map[string]*grovev1alpha1.PodClique{observed.Name: observed}, nil)
	require.True(t, apierrors.IsConflict(err), "%v", err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(current), current))
	require.Equal(t, int32(1), current.Spec.Replicas)
}

// newTestPlacedPipelineRequest returns one model's request for a workload replica, with a
// committed NodeLocal plan that has one selected row in each of fabricPods.
func newTestPlacedPipelineRequest(name, scalingGroup string, replica int64, phase lpxv1alpha1.RequestPhase, fabricPods ...string) *lpxv1alpha1.LPUPipelineRequest {
	rows := make([]lpxv1alpha1.NodeLocalSelectedRow, 0, len(fabricPods))
	for _, fabricPod := range fabricPods {
		rows = append(rows, lpxv1alpha1.NodeLocalSelectedRow{Endpoint: lpxv1alpha1.NodeLocalEndpoint{FabricID: fabricPod}})
	}
	generation := int64(1)
	return &lpxv1alpha1.LPUPipelineRequest{
		Name: name, Namespace: "default", Generation: generation,
		Spec: lpxv1alpha1.LPUPipelineRequestSpec{
			ExecutionBackend: lpxv1alpha1.ExecutionBackendNodeLocal,
			MaterializationTarget: lpxv1alpha1.MaterializationTarget{
				PodCliqueScalingGroupRef: &lpxv1alpha1.PodCliqueScalingGroupReference{Name: scalingGroup, ReplicaIndex: replica},
			},
		},
		Status: &lpxv1alpha1.LPUPipelineRequestStatus{
			Phase: phase, ObservedGeneration: &generation, LastPlanRevision: 1,
			Committed: &lpxv1alpha1.Committed{
				Execution: lpxv1alpha1.CommittedExecution{AcceptedGeneration: &generation, NodeLocal: &lpxv1alpha1.NodeLocalExecution{}},
				Plan: lpxv1alpha1.CommittedPlan{
					PlannedFromGeneration: generation, Revision: 1, PlanDigest: "sha256:plan",
					Placement: lpxv1alpha1.PlanPlacement{
						ExecutionBackend: lpxv1alpha1.ExecutionBackendNodeLocal,
						NodeLocal:        &lpxv1alpha1.NodeLocalPlacement{PartitionSelections: []lpxv1alpha1.NodeLocalPartitionSelection{{SelectedRows: rows}}},
					},
				},
			},
		},
	}
}

func newTestFabricPodNode(name, fabricPod string, labels ...string) *corev1.Node {
	node := &corev1.Node{Name: name, Labels: map[string]string{fabricPodLabel: fabricPod}}
	for index := 0; index+1 < len(labels); index += 2 {
		node.Labels[labels[index]] = labels[index+1]
	}
	return node
}

// newTestCyborgPod returns the Pod that Grove creates for clique at index: held by
// Grove's scheduling gate, unbound, without a placement, and younger at a higher
// index. For a clique with the placement label, the Pod also has that label and,
// before Grove's gate, the placement gate that the template of such a clique has.
func newTestCyborgPod(clique *grovev1alpha1.PodClique, index int) *corev1.Pod {
	created := time.Date(2026, time.November, 11, 0, 0, index, 0, time.UTC)
	pod := &corev1.Pod{
		Name: fmt.Sprintf("%s-%d-%d", clique.Name, index, created.Unix()), Namespace: clique.Namespace,
		UID:               types.UID(fmt.Sprintf("%s-pod-%d-%d", clique.Name, index, created.Unix())),
		CreationTimestamp: metav1.NewTime(created),
		Labels: map[string]string{
			grovecommon.LabelPodClique:         clique.Name,
			grovecommon.LabelPodCliquePodIndex: strconv.Itoa(index),
		},
		Annotations:     maps.Clone(clique.Annotations),
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(clique, grovev1alpha1.SchemeGroupVersion.WithKind("PodClique"))},
	}
	if pod.Annotations == nil {
		pod.Annotations = map[string]string{}
	}
	if mode := clique.Labels[cyborgPlacementLabel]; mode != "" {
		pod.Labels[cyborgPlacementLabel] = mode
		pod.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: cyborgPlacementGate}}
	}
	pod.Spec.SchedulingGates = append(pod.Spec.SchedulingGates, corev1.PodSchedulingGate{Name: grovePodGangGate})
	return pod
}

func newTestReleasedCyborgPod(clique *grovev1alpha1.PodClique, index int) *corev1.Pod {
	pod := newTestCyborgPod(clique, index)
	pod.Spec.SchedulingGates = slices.DeleteFunc(pod.Spec.SchedulingGates, func(gate corev1.PodSchedulingGate) bool { return gate.Name == grovePodGangGate })
	return pod
}

var testCyborgPodSerial atomic.Int64

// replaceTestCyborgPods plays the part of Grove while clique has fewer live Pods
// than its capacity: for each missing Pod it creates a Pod with the lowest index
// that no live Pod has. Grove has released the new Pod, so only the placement
// gate of its template holds it, and it is newer than each earlier Pod.
func replaceTestCyborgPods(t *testing.T, ctx context.Context, c client.Client, clique *grovev1alpha1.PodClique) {
	t.Helper()
	require.NoError(t, c.Get(ctx, client.ObjectKeyFromObject(clique), clique))
	live := listTestCyborgPods(t, ctx, c, clique)
	for index := 0; len(live) < int(clique.Spec.Replicas); index++ {
		if slices.ContainsFunc(live, func(pod *corev1.Pod) bool {
			return pod.Labels[grovecommon.LabelPodCliquePodIndex] == strconv.Itoa(index)
		}) {
			continue
		}
		pod, serial := newTestReleasedCyborgPod(clique, index), testCyborgPodSerial.Add(1)
		pod.Name, pod.UID = fmt.Sprintf("%s-%d", pod.Name, serial), types.UID(fmt.Sprintf("%s-%d", pod.UID, serial))
		pod.CreationTimestamp = metav1.NewTime(pod.CreationTimestamp.Add(time.Duration(serial) * time.Hour))
		require.NoError(t, c.Create(ctx, pod))
		live = append(live, pod)
	}
}

// removeTestExcessCyborgPods plays the part of Grove after a lower capacity: it
// removes the newest Pods of clique that have no Node until clique has its
// capacity of live Pods. Grove selects a Pod without a Node first; the test fails
// when Grove would have to select a bound Pod.
func removeTestExcessCyborgPods(t *testing.T, ctx context.Context, c client.Client, clique *grovev1alpha1.PodClique) {
	t.Helper()
	require.NoError(t, c.Get(ctx, client.ObjectKeyFromObject(clique), clique))
	live := listTestCyborgPods(t, ctx, c, clique)
	excess := len(live) - int(clique.Spec.Replicas)
	for _, pod := range slices.Backward(live) {
		if excess > 0 && pod.Spec.NodeName == "" {
			require.NoError(t, c.Delete(ctx, pod))
			excess--
		}
	}
	require.LessOrEqual(t, excess, 0, "Grove would remove a bound Cyborg Pod")
}

// placeTestPipelineRequests plays the part of the LPX scheduler: it gives every
// request of the PodCliqueSet the phase and a committed plan in fabricPods for
// replica 0 of the scaling group.
func placeTestPipelineRequests(
	t *testing.T,
	ctx context.Context,
	r *graphReconciler,
	pcs *grovev1alpha1.PodCliqueSet,
	scalingGroup string,
	phase lpxv1alpha1.RequestPhase,
	fabricPods ...string,
) {
	t.Helper()
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	for _, request := range requests {
		request.Status = newTestPlacedPipelineRequest(request.Name, scalingGroup, 0, phase, fabricPods...).Status
		// The plan has one partition for each partition of the request, in its order.
		placement := request.Status.Committed.Plan.Placement.NodeLocal
		selection := placement.PartitionSelections[0]
		placement.PartitionSelections = nil
		for position := range request.Spec.Partitions {
			selection.ModelPartitionID = int64(position)
			placement.PartitionSelections = append(placement.PartitionSelections, selection)
		}
		require.NoError(t, r.Update(ctx, request))
	}
}

// listTestCyborgPods returns the Pods of clique that are not being deleted, oldest first.
func listTestCyborgPods(t *testing.T, ctx context.Context, reader client.Reader, clique *grovev1alpha1.PodClique) []*corev1.Pod {
	t.Helper()
	list := &corev1.PodList{}
	require.NoError(t, reader.List(ctx, list, client.InNamespace(clique.Namespace), client.MatchingLabels{grovecommon.LabelPodClique: clique.Name}))
	var pods []*corev1.Pod
	for index := range list.Items {
		if list.Items[index].DeletionTimestamp.IsZero() {
			pods = append(pods, &list.Items[index])
		}
	}
	slices.SortFunc(pods, func(a, b *corev1.Pod) int { return a.CreationTimestamp.Compare(b.CreationTimestamp.Time) })
	return pods
}

// describeTestCyborgPods returns "<Grove index> <fabric pod> <rank>/<replica index>"
// for each Pod that has a placement and "<Grove index> -" for each other Pod, in
// the given order.
func describeTestCyborgPods(pods []*corev1.Pod) (described []string) {
	for _, pod := range pods {
		placement := "-"
		if fabricPod := pod.Labels[cyborgFabricPodLabel]; fabricPod != "" {
			placement = fabricPod + " " + pod.Labels[cyborgFabricPodRankLabel] + "/" + pod.Labels[cyborgReplicaIndexLabel]
		}
		described = append(described, pod.Labels[grovecommon.LabelPodCliquePodIndex]+" "+placement)
	}
	return described
}

// testCyborgRanks returns the recorded rank and replica index of every Pod as
// "rank/index", in the given order. A Pod without a record gives "/".
func testCyborgRanks(pods []*corev1.Pod) []string {
	ranks := make([]string, 0, len(pods))
	for _, pod := range pods {
		ranks = append(ranks, pod.Labels[cyborgFabricPodRankLabel]+"/"+pod.Labels[cyborgReplicaIndexLabel])
	}
	return ranks
}

func testCyborgFabricPods(pods []*corev1.Pod) []string {
	fabricPods := make([]string, 0, len(pods))
	for _, pod := range pods {
		fabricPods = append(fabricPods, pod.Labels[cyborgFabricPodLabel])
	}
	return fabricPods
}
