// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	commoncapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/common/v1"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	autoscalingv1 "k8s.io/api/autoscaling/v1"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/yaml"
)

const (
	releaseDownloadPending = "download pending"

	releaseSnapshotFailure     = "snapshot failure"
	releaseConfigurationUpdate = "configuration update"
	releaseStatusFailure       = "status failure"
)

func TestLPXControllerRemovesOnlyJournaledAgentPods(t *testing.T) {
	t.Log("Publish a workload and journal one of its Agent Pods for release")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	agentClique := getResource[*grovev1alpha1.PodClique](t, objects, lpxTestAgentCliqueName(selected.workload, 0, 0))
	pod := &corev1.Pod{
		Namespace: child.Namespace, Name: "released", UID: "released-uid",
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(agentClique, grovev1alpha1.SchemeGroupVersion.WithKind("PodClique"))}}
	sibling := pod.DeepCopy()
	sibling.Name, sibling.UID = "sibling", "sibling-uid"
	createLPXTestObjects(t, ctx, r.Client, pod, sibling)
	request := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
	request.Status = newLPXTestReleaseRequest(pod).Status
	require.NoError(t, r.Update(ctx, request))
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))

	t.Log("Delete the journaled Pod while preserving its sibling, request and scaling group")
	_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(sibling), &corev1.Pod{}))
	require.Equal(t, request, getTestPipelineRequest(t, ctx, r, child.Namespace, request.Name))
	after := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), after))
	require.Equal(t, pcsg, after)

	t.Log("Retry missing Pod observations until the LPX scheduler advances its release journal")
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "not found")
}

func TestLPXAgentReleaseBeforeWorkloadResolution(t *testing.T) {
	for _, tc := range []struct {
		name, wantError string
	}{
		{name: releaseDownloadPending},

		{name: releaseSnapshotFailure, wantError: "snapshot unavailable"},
		{name: "changed request"},
		{name: "removed replica"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish two replicas and journal the second replica's Agent for release")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(int32(2))
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			pod, request := journalLPXTestAgent(t, r, child, selected, objects, 1)

			t.Log("Change desired intent or make its acquisition unavailable")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			switch tc.name {
			case releaseDownloadPending:
				dgd.Spec.Components[0].LPX.BuildID = "gs://test-bucket/next-build"
				downloads := newModelDownloadRegistry(t)
				r.modelRegistry = downloads
			case releaseSnapshotFailure:
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New(tc.wantError)}
			case "changed request":
				request.Annotations[lpx.WorkloadDigestAnnotation] = "previous-build"
				require.NoError(t, r.Update(ctx, request))
			case "removed replica":
				dgd.Spec.Components[0].Replicas = new(int32(1))
			}
			require.NoError(t, r.Update(ctx, dgd))
			child.Spec.InputRevision = mustLPXInputRevision(t, dgd)
			require.NoError(t, r.Update(ctx, child))

			t.Log("Remove the observed journaled Pod even when new intent cannot reach cleanup")
			result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			if tc.wantError == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tc.wantError)
			}
			if tc.name == releaseDownloadPending {
				require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
			}
			require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
			require.Equal(t, request, getTestPipelineRequest(t, ctx, r, request.Namespace, request.Name), "release remains scheduler-owned, even for retiring requests")
		})
	}
}

func TestLPXAgentReleaseErrorsDoNotBlockReconciliation(t *testing.T) {
	for _, tc := range []struct {
		name     string
		deadline int64
	}{
		{name: releaseConfigurationUpdate},
		{name: releaseDownloadPending},
		{name: releaseSnapshotFailure},
		{name: "long deadline", deadline: 60},
		{name: "earlier deadline", deadline: 3},
		{name: releaseStatusFailure},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Observe a releasing replica beside a pending replica in a new child generation")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			child.Generation, child.Status.ObservedGeneration = 2, 1
			dgd.Spec.Components[0].Replicas = new(int32(2))
			if tc.deadline > 0 {
				dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(tc.deadline)}
			}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			pod, request := journalLPXTestAgent(t, r, child, selected, objects, 0)
			pcs := findLPXTestPodCliqueSet(t, objects)

			t.Log("Fail Agent deletion while allowing other reconciliation work to proceed")
			cleanupErr, workloadErr, statusErr := errors.New("Agent deletion unavailable"), errors.New("build unavailable"), errors.New("status write unavailable")
			failCleanup, failStatus := true, tc.name == releaseStatusFailure
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
					if _, ok := object.(*corev1.Pod); ok && failCleanup {
						return cleanupErr
					}
					return delegated.Delete(ctx, object, opts...)
				},
				SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
					if subresource == "status" && failStatus { //nolint:goconst // Keep API subresource names inline in tests.
						return statusErr
					}
					return delegated.SubResource(subresource).Update(ctx, object, opts...)
				},
			})
			var downloads *fakeModelDownloadRegistry
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			switch tc.name {
			case releaseConfigurationUpdate, releaseStatusFailure:
				if dgd.Spec.Labels == nil {
					dgd.Spec.Labels = make(map[string]string)
				}
				dgd.Spec.Labels["example.com/revision"] = "next"
			case releaseDownloadPending:
				dgd.Spec.Components[0].LPX.BuildID = "gs://test-bucket/next-build"
				downloads = newModelDownloadRegistry(t)
				r.modelRegistry = downloads
			case releaseSnapshotFailure:
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: workloadErr}
			}
			require.NoError(t, r.Update(ctx, dgd))
			child.Spec.InputRevision = mustLPXInputRevision(t, dgd)
			require.NoError(t, r.Update(ctx, child))
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(ctx, key)

			t.Log("Retain cleanup failure, retries and generation accounting despite later progress")
			if tc.deadline > 0 || tc.name == releaseDownloadPending {
				require.NoError(t, err, "a persisted failure can use a bounded retry")
				require.Positive(t, result.RequeueAfter)
				require.LessOrEqual(t, result.RequeueAfter, pipelineRequestDeadlineRetryInterval)
				if tc.name == "earlier deadline" {
					require.LessOrEqual(t, result.RequeueAfter, time.Duration(tc.deadline)*time.Second)
				}
			} else {
				require.ErrorIs(t, err, cleanupErr)
				require.Zero(t, result)
			}
			if tc.name == releaseSnapshotFailure {
				require.ErrorIs(t, err, workloadErr)
			}
			if failStatus {
				require.ErrorIs(t, err, statusErr)
			}
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.EqualValues(t, 1, child.Status.ObservedGeneration)
			if !failStatus {
				ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
				require.NotNil(t, ready)
				require.Equal(t, metav1.ConditionFalse, ready.Status)
				require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
				require.Contains(t, ready.Message, cleanupErr.Error())
				if tc.name == releaseSnapshotFailure {
					require.Contains(t, ready.Message, workloadErr.Error())
				}
			}
			require.Equal(t, request, getTestPipelineRequest(t, ctx, r, request.Namespace, request.Name))
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
			if downloads != nil {
				processDownloads(t, r.downloads)
				require.Equal(t, []string{dgd.Spec.Components[0].LPX.BuildID}, downloads.calls)
			}
			if tc.name == releaseConfigurationUpdate || tc.name == releaseStatusFailure {
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
				require.NotEmpty(t, pcs.Spec.Template.Cliques)
				for _, clique := range pcs.Spec.Template.Cliques {
					require.Equal(t, "next", clique.Labels["example.com/revision"])
				}

				t.Log("Recover cleanup without reverting the configuration update or replacing its request")
				failCleanup, failStatus = false, false
				_, err = r.Reconcile(ctx, key)
				require.NoError(t, err)
				require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
				require.Equal(t, request, getTestPipelineRequest(t, ctx, r, request.Namespace, request.Name))
				require.NoError(t, r.Get(ctx, key.NamespacedName, child))
				require.Equal(t, child.Generation, child.Status.ObservedGeneration)
			}
		})
	}
}

func TestIndependentLPXRoleScalingAndReadiness(t *testing.T) {
	t.Log("Materialize two hybrid workloads, each with two backbones")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	dgd.Spec.Components[0].Replicas = new(int32(2))
	second := dgd.Spec.Components[0].DeepCopy()
	second.ComponentName = "second"
	second.ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
	dgd.Spec.Components = append(dgd.Spec.Components, *second)
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
	require.NoError(t, err)
	objects := materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2, workloads[1].ScalingGroup(): 2})
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 3 {
		_, err = r.Reconcile(t.Context(), key)
		require.NoError(t, err)
	}

	t.Log("Accept scheduler requests and observe each workload's initial Cyborg capacity")
	requests, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 4)
	requestUIDs := make(map[string]types.UID)
	for _, request := range requests {
		requestUIDs[request.Name] = request.UID
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(t.Context(), request))
	}
	for _, object := range objects {
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(object), object))
		if clique, ok := object.(*grovev1alpha1.PodClique); ok && clique.Annotations[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleCyborgWorker {
			want := int32(1)
			if clique.Labels[consts.KubeLabelDynamoComponent] == second.ComponentName {
				want = 3
			}
			require.Equal(t, want, clique.Spec.Replicas)
			clique.Status.ObservedGeneration = new(clique.Generation)
			clique.Status.Replicas, clique.Status.UpdatedReplicas = want, want
			clique.Status.ReadyReplicas, clique.Status.ScheduledReplicas = want, want
			require.NoError(t, r.Update(t.Context(), clique))
		}
	}
	result, err := r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.Zero(t, result, "ready local builds need no download refresh")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	require.Nil(t, child.Status.ModelDownload)

	t.Log("A worker per fabric pod permits three live workers only under placement")
	groups, err := getPodCliqueScalingGroups(t.Context(), r.Client, pcs)
	require.NoError(t, err)
	cliques, err := getPodCliques(t.Context(), r.Client, pcs, groups)
	require.NoError(t, err)
	serving := lpxTestWorkloadByName(t, workloads, "lpx")
	placed := cliques[serving.ConductorCliqueName(0)]
	placed.Spec.Replicas, placed.Status.Replicas, placed.Status.UpdatedReplicas = 3, 3, 3
	placed.Status.ReadyReplicas, placed.Status.ScheduledReplicas = 3, 3
	for _, placement := range []bool{false, true} {
		if placement {
			placed.Labels[cyborgPlacementLabel] = cyborgPlacementPerFabricPod
		}
		observed := dynamo.EvaluateLPXGroveReadiness(t.Context(), dgd, "lpx", []string{"lpx"}, pcs, groups[serving.ScalingGroup()], cliques, requests)
		require.Equal(t, placement, observed.Ready, observed.Message)
		if placement {
			edited := dgd.DeepCopy()
			edited.GetComponentByName("lpx").ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
			held := dynamo.EvaluateLPXGroveReadiness(t.Context(), edited, "lpx", []string{"lpx"}, pcs, groups[serving.ScalingGroup()], cliques, requests)
			require.False(t, held.Ready)
			require.Contains(t, held.Message, "worker count")
			require.Contains(t, held.Message, placed.Name)
		}
	}

	placed.Labels[cyborgPlacementLabel] = ""
	placed.Spec.Replicas = 8
	placed.Status.Replicas, placed.Status.UpdatedReplicas, placed.Status.ScheduledReplicas, placed.Status.ReadyReplicas = 4, 4, 4, 4
	partial := dynamo.EvaluateLPXGroveReadiness(t.Context(), dgd, "lpx", []string{"lpx"}, pcs, groups[serving.ScalingGroup()], cliques, requests)
	require.EqualValues(t, 2, partial.ComponentStatuses["lpx"].UpdatedReplicas)
	require.False(t, partial.Ready)
	placed.Status.CurrentPodCliqueSetGenerationHash = new("old")
	stale := dynamo.EvaluateLPXGroveReadiness(t.Context(), dgd, "lpx", []string{"lpx"}, pcs, groups[serving.ScalingGroup()], cliques, requests)
	require.Contains(t, stale.Message, "has not applied the desired revision")
	require.EqualValues(t, 1, stale.ComponentStatuses["lpx"].UpdatedReplicas)

	t.Log("Operator configuration drift must wait for confirmation without changing live readiness")
	r.config.Orchestrators.Grove.TerminationDelay.Duration = time.Minute
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/refresh"}}
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	r.config.Orchestrators.Grove.TerminationDelay.Duration = 0
	t.Log("A manifest outage must not hide a missing request or the other workload's readiness")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "manifest unavailable")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	var request *lpxv1alpha1.LPUPipelineRequest
	for _, candidate := range requests {
		if candidate.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name == workloads[0].ScalingGroup() {
			request = candidate
			break
		}
	}
	require.NotNil(t, request)
	t.Log("Only a rejection for the applied model can fail the graph")
	rejected := request.DeepCopy()
	rejected.Status.Phase = lpxv1alpha1.RequestPhaseUnsupported
	require.NoError(t, r.Update(t.Context(), rejected))
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "manifest unavailable")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	rejected.Annotations[lpx.WorkloadDigestAnnotation] = "previous-build"
	require.NoError(t, r.Update(t.Context(), rejected))
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "manifest unavailable")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, new(int32(1)), child.Status.Components[workloads[0].ServingComponentName()].AvailableReplicas)
	require.EqualValues(t, 2, child.Status.Components[workloads[0].ServingComponentName()].UpdatedReplicas)
	require.NoError(t, r.Delete(t.Context(), request))
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "manifest unavailable")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, new(int32(1)), child.Status.Components[workloads[0].ServingComponentName()].AvailableReplicas)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components[workloads[1].ServingComponentName()].Conditions, v1alpha1.LPXReadyCondition))
	t.Log("Report a refused request write while the sibling stays ready")
	r.modelRegistry = registry
	original := r.Client
	r.Client = interceptor.NewClient(original.(client.WithWatch), interceptor.Funcs{
		Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
			if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
				return errors.New("request quota exceeded")
			}
			return delegated.Create(ctx, object, opts...)
		},
	})
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "request quota exceeded")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	failure := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, failure.Reason)
	require.Contains(t, failure.Message, "request quota exceeded")
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components[workloads[1].ServingComponentName()].Conditions, v1alpha1.LPXReadyCondition))
	r.Client = original
	request.ResourceVersion = ""
	require.NoError(t, r.Create(t.Context(), request))

	for _, replicas := range []*int32{new(int32(3)), new(int32(1)), nil} {
		t.Log("Change only the first workload's Cyborg count, then wait for its workers")
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
		dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = replicas
		require.NoError(t, r.Update(t.Context(), dgd))
		child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
		require.NoError(t, err)
		child.Generation++
		require.NoError(t, r.Update(t.Context(), child))
		want := ptr.Deref(replicas, 4)
		if replicas == nil {
			t.Log("With an omitted count, external scaling may choose a different capacity on each backbone")
			for ordinal := range int32(2) {
				clique := &grovev1alpha1.PodClique{}
				require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: pcs.Namespace, Name: lpxTestWorkloadByName(t, workloads, "lpx").ConductorCliqueName(ordinal)}, clique))
				clique.Spec.Replicas = want + ordinal
				clique.Generation++
				require.NoError(t, r.Update(t.Context(), clique))
			}
		}
		_, err = r.Reconcile(t.Context(), key)
		require.NoError(t, err)

		t.Log("Observe the PCS template before scaling existing workers")
		_, err = r.Reconcile(t.Context(), key)
		require.NoError(t, err)

		t.Log("Observe the capacity write before calculating each workload's readiness")
		reconcileAndReload(t, r, child)
		require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
		require.True(t, meta.IsStatusConditionTrue(child.Status.Components[second.ComponentName].Conditions, v1alpha1.LPXReadyCondition))

		t.Log("Persist the Cyborg template count without changing PCS identity or the other templates")
		expectedPCS := pcs.DeepCopy()
		for _, template := range expectedPCS.Spec.Template.Cliques {
			if template.Name == lpxTestWorkloadByName(t, workloads, "lpx").ConductorTemplate() {
				template.Spec.Replicas = ptr.Deref(replicas, 1)
			}
		}
		actualPCS := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), actualPCS))
		require.Equal(t, pcs.UID, actualPCS.UID)
		require.True(t, actualPCS.DeletionTimestamp.IsZero())
		require.Equal(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Annotations, actualPCS.Spec.Template.PodCliqueScalingGroupConfigs[0].Annotations)
		require.Equal(t, expectedPCS.Spec, actualPCS.Spec)

		t.Log("Preserve both groups, all Agents, the other workload's workers and scheduler requests")
		for _, original := range objects {
			if _, ok := original.(*grovev1alpha1.PodCliqueSet); ok {
				continue
			}
			if clique, ok := original.(*grovev1alpha1.PodClique); ok && clique.Annotations[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleCyborgWorker && clique.Labels[consts.KubeLabelDynamoComponent] == "lpx" {
				continue
			}
			actual := original.DeepCopyObject().(client.Object)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(original), actual))
			require.Equal(t, original, actual)
		}
		requests, err = r.getPipelineRequests(t.Context(), pcs)
		require.NoError(t, err)
		require.Len(t, requests, 4)
		for _, request := range requests {
			require.Equal(t, requestUIDs[request.Name], request.UID)
		}

		t.Log("Observe the requested live capacity and prove Ready without repeating scale writes")
		var workers []*grovev1alpha1.PodClique
		for ordinal := range int32(2) {
			clique := &grovev1alpha1.PodClique{}
			require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: pcs.Namespace, Name: lpxTestWorkloadByName(t, workloads, "lpx").ConductorCliqueName(ordinal)}, clique))
			expected := want
			if replicas == nil {
				expected += ordinal
			}
			require.Equal(t, expected, clique.Spec.Replicas)
			require.Equal(t, new(int32(1)), clique.Spec.MinAvailable)
			clique.Status.ObservedGeneration = new(clique.Generation)
			clique.Status.Replicas, clique.Status.UpdatedReplicas = expected, expected
			clique.Status.ReadyReplicas, clique.Status.ScheduledReplicas = expected, expected
			require.NoError(t, r.Update(t.Context(), clique))
			workers = append(workers, clique)
		}
		reconcileAndReload(t, r, child)
		require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
		for _, worker := range workers {
			actual := &grovev1alpha1.PodClique{}
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(worker), actual))
			require.Equal(t, worker, actual, "converged capacity must not write again")
		}
	}

	t.Log("Allow a user to resize an Agent clique while its new pods become ready")
	agent := &grovev1alpha1.PodClique{}
	agentKey := client.ObjectKey{Namespace: pcs.Namespace, Name: lpxTestAgentCliqueName(lpxTestWorkloadByName(t, workloads, "lpx"), 0, 1)}
	require.NoError(t, r.Get(t.Context(), agentKey, agent))
	agent.Spec.Replicas++
	agent.Generation++
	require.NoError(t, r.Update(t.Context(), agent))
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components[second.ComponentName].Conditions, v1alpha1.LPXReadyCondition))
	observedAgent := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(t.Context(), agentKey, observedAgent))
	require.Equal(t, agent, observedAgent, "reconciliation must preserve user-managed Agent capacity")

	t.Log("Accept the edited Agent capacity once Grove reports its live replica count ready")
	agent.Status.ObservedGeneration = new(agent.Generation)
	agent.Status.Replicas, agent.Status.UpdatedReplicas = agent.Spec.Replicas, agent.Spec.Replicas
	agent.Status.ReadyReplicas, agent.Status.ScheduledReplicas = agent.Spec.Replicas, agent.Spec.Replicas
	require.NoError(t, r.Update(t.Context(), agent))
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	require.NoError(t, r.Get(t.Context(), agentKey, observedAgent))
	require.Equal(t, agent, observedAgent)

	t.Log("An explicit worker count is pending until the live cliques match")
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(1))
	updateTestDGD(t, r, child, dgd)
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/pending"}}
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components[second.ComponentName].Conditions, v1alpha1.LPXReadyCondition))
	require.Contains(t, meta.FindStatusCondition(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition).Message, "requested worker count")
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))

	worker := &grovev1alpha1.PodClique{}
	workerKey := client.ObjectKey{Namespace: pcs.Namespace, Name: lpxTestWorkloadByName(t, workloads, "lpx").ConductorCliqueName(0)}
	require.NoError(t, r.Get(t.Context(), workerKey, worker))
	require.EqualValues(t, 1, worker.Spec.Replicas)
	for ordinal := range int32(2) {
		workerKey.Name = serving.ConductorCliqueName(ordinal)
		require.NoError(t, r.Get(t.Context(), workerKey, worker))
		worker.Spec.Replicas = 2
		worker.Status.ObservedGeneration = new(worker.Generation)
		markLPXTestObjectsReady([]client.Object{worker})
		require.NoError(t, r.Update(t.Context(), worker))
	}
	t.Log("Keep a current deadline failure and observe the healthy sibling while the new queue waits")
	setSchedulingFailedCondition(child, true)
	require.NoError(t, r.Status().Update(t.Context(), child))
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/cold"}}
	require.NoError(t, r.Delete(t.Context(), agent))
	result, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.True(t, isSchedulingFailedConditionCurrent(child))
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
	require.Contains(t, meta.FindStatusCondition(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition).Message, agent.Name)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components[second.ComponentName].Conditions, v1alpha1.LPXReadyCondition))
}

func TestWorkerCapacityDuringDownload(t *testing.T) {
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	component := dgd.GetComponentByName("lpx")
	component.Replicas = new(int32(2))
	component.ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
	r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/pending"}, ready: map[string]bool{"gs://bucket/pending": true}}
	t.Log("Only the reduction can run while the workload waits for confirmation")
	keys := make([]client.ObjectKey, 2)
	for index, count := range []int32{1, 5} {
		keys[index] = client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ConductorCliqueName(int32(index))}
		live := &grovev1alpha1.PodClique{}
		require.NoError(t, r.Get(t.Context(), keys[index], live))
		live.Spec.Replicas = count
		require.NoError(t, r.Update(t.Context(), live))
	}
	for _, counts := range [][]int32{{1, 3}, {3, 3}} {
		reconcileAndReload(t, r, child)
		for index, count := range counts {
			live := &grovev1alpha1.PodClique{}
			require.NoError(t, r.Get(t.Context(), keys[index], live))
			require.Equal(t, count, live.Spec.Replicas)
		}
		processDownloads(t, r.downloads)
	}
}

func TestLPXDeviceClassOutage(t *testing.T) {
	ctx := t.Context()
	_, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	pod := &dgd.Spec.Components[0].Roles[0].PodTemplate.Spec
	pod.ResourceClaims = []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimTemplateName: new("decode-gpu")}}
	pod.Containers[0].Resources = corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "gpu"}}}
	child := newLPXTestDeployment(t, dgd)
	r := newLPXTestReconciler(t, registry, child, dgd)
	gpu := newLPXGPUClient(t)
	class := &resourcev1.DeviceClass{}
	template := &resourcev1.ResourceClaimTemplate{}
	require.NoError(t, gpu.Get(ctx, client.ObjectKey{Name: "gpu.nvidia.com"}, class))
	require.NoError(t, gpu.Get(ctx, client.ObjectKey{Namespace: "test", Name: "decode-gpu"}, template))
	template.Namespace = child.Namespace
	class.ResourceVersion, template.ResourceVersion = "", ""
	createLPXTestObjects(t, ctx, r.Client, class, template)
	selected := resolveLPXTestWorkload(t, r, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishBoundLPXForTest(t, r, child, selected, findLPXTestPodCliqueSet(t, objects))
	reconcileAndReload(t, r, child)
	require.True(t, workloadApplied(child))
	require.NoError(t, r.Delete(ctx, class))
	_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "DeviceClass")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	status := child.Status.Components["lpx"]
	require.Positive(t, status.UpdatedReplicas)
	require.True(t, meta.IsStatusConditionTrue(status.Conditions, v1alpha1.LPXReadyCondition))
	require.Equal(t, lpxv1alpha1.RequestPhaseBound, getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name).Status.Phase)
}

func TestLPXPartialManifestWorkerValidation(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	fixture := testXTGraphManifestFixture{partitionCount: 1, devicesPerNode: 8, units: connectedXTUnits(1, 0), nonLPUDeviceTypes: []commoncapnpv1.DeviceType{commoncapnpv1.DeviceType_cuda}, ioFPGACount: 2, ioFanoutFactor: 2}
	for i, id := range []string{"first", "second"} {
		fixture.ioFanoutFactor = uint32(i + 2)
		writeTestGraphBuild(t, root, id, testXTGraphManifestCapnp(t, fixture))
	}
	dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = nil
	other := dgd.Spec.Components[0].DeepCopy()
	other.ComponentName = "second"
	other.LPX.BuildID = filepath.Join(root, "second")
	dgd.Spec.Components = append(dgd.Spec.Components, *other)
	child := newLPXTestDeployment(t, dgd)
	registry := newModelDownloadRegistry(t)
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	objects := materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 1, workloads[1].ScalingGroup(): 1})
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	for range 2 {
		reconcileAndReload(t, r, child)
	}
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 2)
	for _, request := range requests {
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(ctx, request))
	}
	reconcileAndReload(t, r, child)
	require.True(t, workloadApplied(child))
	for i, w := range workloads {
		for _, missing := range []int{1 - i, i, -1} {
			if missing >= 0 {
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest offline"), id: dgd.Spec.Components[missing].LPX.BuildID}
			} else {
				r.config.Orchestrators.Grove.TerminationDelay.Duration = time.Minute
				r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, distinct: true, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/refresh"}}
			}
			worker := &grovev1alpha1.PodClique{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: w.ConductorCliqueName(0)}, worker))
			invalid, valid := int32(6), int32(8)
			if i == 1 {
				invalid, valid = 8, 6
			}
			for _, width := range []int32{invalid, valid} {
				worker.Spec.Replicas = width
				markLPXTestObjectsReady([]client.Object{worker})
				if missing == i && width == invalid {
					hash := worker.Status.CurrentPodCliqueSetGenerationHash
					worker.Status.CurrentPodCliqueSetGenerationHash = new("old")
					require.NoError(t, r.Update(ctx, worker))
					_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
					require.ErrorContains(t, err, "manifest offline")
					require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
					require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Components[w.ServingComponentName()].Conditions, v1alpha1.LPXReadyCondition).Reason)
					worker.Status.CurrentPodCliqueSetGenerationHash = hash
				}
				require.NoError(t, r.Update(ctx, worker))
				_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
				if missing >= 0 {
					require.ErrorContains(t, err, "manifest offline")
				} else if width == valid {
					require.NoError(t, err)
				}
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
				ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
				require.True(t, meta.IsStatusConditionTrue(child.Status.Components[workloads[1-i].ServingComponentName()].Conditions, v1alpha1.LPXReadyCondition))
				require.Equal(t, ready.Reason, meta.FindStatusCondition(child.Status.Components[w.ServingComponentName()].Conditions, v1alpha1.LPXReadyCondition).Reason)
				if width == invalid {
					require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
					if missing == i {
						require.Contains(t, ready.Message, fmt.Sprintf("multiple of %d", 4+i*2))
					} else {
						require.Contains(t, ready.Message, "fanoutFactor")
					}
				} else {
					require.Equal(t, metav1.ConditionTrue, ready.Status)
				}
			}
		}
		r.config.Orchestrators.Grove.TerminationDelay.Duration = 0
	}
}

func TestLPXExternalCyborgCapacityValidation(t *testing.T) {
	t.Log("Use two explicitly managed backbones with externally managed workers in groups of four")
	root := t.TempDir()
	const buildID = "split-io"
	fixture := testXTGraphManifestFixture{
		partitionCount: 1, devicesPerNode: 8, units: connectedXTUnits(1, 0),
		nonLPUDeviceTypes: []commoncapnpv1.DeviceType{commoncapnpv1.DeviceType_cuda},
		ioFPGACount:       2, ioFanoutFactor: 2,
	}
	writeTestGraphBuild(t, root, buildID, testXTGraphManifestCapnp(t, fixture))
	registry, err := lpx.NewModelRegistry(root, nil)
	require.NoError(t, err)
	dgd := loadTestDGD(t, lpx.PipelineHybrid, buildID)
	dgd.Spec.Components[0].Replicas = new(int32(2))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = nil
	child := newLPXTestDeployment(t, dgd)
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
	require.NoError(t, err)
	objects := materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2})
	markLPXTestObjectsReady(objects)

	t.Log("Leave the second backbone's worker clique missing while scheduler requests become bound")
	worker := getResource[*grovev1alpha1.PodClique](t, objects, lpxTestWorkloadByName(t, workloads, "lpx").ConductorCliqueName(1))
	objects = slices.DeleteFunc(objects, func(object client.Object) bool { return object.GetName() == worker.Name })
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	publishSelectedLPXForTest(t, t.Context(), r, child, resolveLPXTestWorkload(t, r, t.Context(), child, dgd))
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 2 {
		_, err = r.Reconcile(t.Context(), key)
		require.NoError(t, err)
	}
	requests, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 2)
	for _, request := range requests {
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(t.Context(), request))
	}
	result, err := r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.Zero(t, result, "a missing clique waits for its watch")
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.NotNil(t, ready)
	require.Equal(t, metav1.ConditionFalse, ready.Status)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, ready.Reason)
	require.Contains(t, ready.Message, worker.Name)

	t.Log("Observe the missing clique and preserve the first backbone's independent worker capacity")
	require.NoError(t, r.Create(t.Context(), worker))
	firstWorker := &grovev1alpha1.PodClique{}
	firstWorkerKey := client.ObjectKey{Namespace: pcs.Namespace, Name: lpxTestWorkloadByName(t, workloads, "lpx").ConductorCliqueName(0)}
	require.NoError(t, r.Get(t.Context(), firstWorkerKey, firstWorker))
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/offline"}, err: map[string]error{"gs://bucket/offline": errors.New("offline")}}
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	exhaustDownload(t, r.downloads, "gs://bucket/offline")
	for _, step := range []struct {
		replicas  int32
		wantError string
	}{
		{replicas: 8},
		{replicas: 5, wantError: "must be divisible by ioFpgaCount 2"},
		{replicas: 6, wantError: "must provide fanoutFactor 2 clients"},
		{replicas: 12},
	} {
		t.Logf("Externally scale the second backbone to %d workers and report all of them ready", step.replicas)
		worker.Spec.Replicas = step.replicas
		worker.Generation++
		worker.Status.ObservedGeneration = new(worker.Generation)
		worker.Status.Replicas, worker.Status.UpdatedReplicas = step.replicas, step.replicas
		worker.Status.ReadyReplicas, worker.Status.ScheduledReplicas = step.replicas, step.replicas
		require.NoError(t, r.Update(t.Context(), worker))
		_, err = r.Reconcile(t.Context(), key)
		if step.wantError != "" {
			require.ErrorContains(t, err, step.wantError)
		} else {
			require.NoError(t, err)
		}
		require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
		ready = meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
		require.NotNil(t, ready)
		if step.wantError != "" {
			require.Equal(t, metav1.ConditionFalse, ready.Status)
			require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
			require.Contains(t, ready.Message, step.wantError)
		} else {
			require.Equal(t, metav1.ConditionTrue, ready.Status)
		}

		t.Log("Validation must not write either externally managed worker clique")
		observed := &grovev1alpha1.PodClique{}
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(worker), observed))
		require.Equal(t, worker, observed)
		require.NoError(t, r.Get(t.Context(), firstWorkerKey, observed))
		require.Equal(t, firstWorker, observed)
	}
	digest := firstWorker.Annotations[lpx.WorkloadDigestAnnotation]
	firstWorker.Spec.Replicas = 6
	firstWorker.Annotations[lpx.WorkloadDigestAnnotation] = "old"
	require.NoError(t, r.Update(t.Context(), firstWorker))
	reconcileAndReload(t, r, child)
	firstWorker.Annotations[lpx.WorkloadDigestAnnotation] = digest
	require.NoError(t, r.Update(t.Context(), firstWorker))
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "fanoutFactor")
	firstWorker.Spec.Replicas = 4
	require.NoError(t, r.Update(t.Context(), firstWorker))
	t.Log("An explicit count still has to fit the compiler group")
	invalid := dgd.DeepCopy()
	invalid.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(6))
	updateTestDGD(t, r, child, invalid)
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "fanoutFactor")
	require.Equal(t, 1, strings.Count(err.Error(), "fanoutFactor"))
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition).Reason)
	t.Log("A departing width of six cannot block reduction to the valid first backbone")
	worker.Spec.Replicas = 6
	require.NoError(t, r.Update(t.Context(), worker))
	dgd.Spec.Components[0].Replicas = new(int32(1))
	updateTestDGD(t, r, child, dgd)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
	pcs.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{Type: grovev1alpha1.CoherentStrategy}
	pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
	require.NoError(t, r.Update(t.Context(), pcs))
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
	firstWorker.Spec.Replicas = 6
	require.NoError(t, r.Update(t.Context(), firstWorker))
	_, err = r.Reconcile(t.Context(), key)
	require.ErrorContains(t, err, "fanoutFactor")
	firstWorker.Spec.Replicas = 4
	require.NoError(t, r.Update(t.Context(), firstWorker))
	pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
	require.NoError(t, r.Update(t.Context(), pcs))
	reconcileAndReload(t, r, child)
	group := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: child.Namespace, Name: workloads[0].ScalingGroup()}, group))
	require.EqualValues(t, 1, group.Spec.Replicas)

	t.Log("A new fanout must not validate the four old workers against the new width of six")
	fixture.ioFanoutFactor = 3
	writeTestGraphBuild(t, root, "next", testXTGraphManifestCapnp(t, fixture))
	r.modelRegistry = registry
	dgd.Spec.Components[0].LPX.BuildID = "next"
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
	var widths []int32
	for _, template := range pcs.Spec.Template.Cliques {
		if template.Name == workloads[0].ConductorTemplate() {
			widths = append(widths, template.Spec.Replicas)
		}
	}
	require.Equal(t, []int32{6}, widths)
}

func TestLPXWorkloadErrorDoesNotAcknowledgeGeneration(t *testing.T) {
	for _, tc := range []struct {
		name             string
		deadline         bool
		failStatus       bool
		workloadSucceeds bool
	}{
		{name: "ordinary error"},
		{name: "bounded deadline retry", deadline: true},
		{name: "status failure keeps both errors", deadline: true, failStatus: true},
		{name: "status failure after a pending pass", deadline: true, failStatus: true, workloadSucceeds: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Retain a pending request while processing a new child generation")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			child.Generation, child.Status.ObservedGeneration = 2, 1
			dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
			if tc.deadline {
				dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](60)}
			}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			pcs := findLPXTestPodCliqueSet(t, objects)
			pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
			pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now(), lpxv1alpha1.RequestPhasePending).Status
			require.NoError(t, r.Update(ctx, pending))

			t.Log("Fail runtime synchronization after the scheduling deadline is derived")
			readErr, statusErr := errors.New("Service read unavailable"), errors.New("status write unavailable")
			failReads, failStatus := !tc.workloadSucceeds, tc.failStatus
			reads := 0
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Get: func(ctx context.Context, delegated client.WithWatch, key client.ObjectKey, object client.Object, opts ...client.GetOption) error {
					if _, ok := object.(*corev1.Service); ok && failReads {
						reads++
						return readErr
					}
					return delegated.Get(ctx, key, object, opts...)
				},
				SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
					if subresource == "status" && failStatus {
						return statusErr
					}
					return delegated.SubResource(subresource).Update(ctx, object, opts...)
				},
			})
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(ctx, key)
			if !tc.workloadSucceeds {
				require.Positive(t, reads)
			}
			if tc.deadline && !tc.failStatus {
				require.NoError(t, err)
				require.Equal(t, pipelineRequestDeadlineRetryInterval, result.RequeueAfter)
			} else {
				if !tc.workloadSucceeds {
					require.ErrorIs(t, err, readErr)
				}
				require.Zero(t, result)
				if tc.failStatus {
					require.ErrorIs(t, err, statusErr)
				}
			}
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.EqualValues(t, 1, child.Status.ObservedGeneration)
			if !tc.failStatus {
				ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
				require.NotNil(t, ready)
				require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
				require.EqualValues(t, 2, ready.ObservedGeneration)
				require.Contains(t, ready.Message, readErr.Error())
			}

			t.Log("A successful pending pass acknowledges the generation and preserves its deadline wake")
			failReads, failStatus = false, false
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.EqualValues(t, 2, child.Status.ObservedGeneration)
			if tc.deadline {
				require.Positive(t, result.RequeueAfter)
				require.LessOrEqual(t, result.RequeueAfter, time.Minute)
			}
		})
	}
}

func TestLPXSharedWorkloadComponentDeadlines(t *testing.T) {
	for _, tc := range []struct {
		name          string
		target, draft *int64
		wantSeconds   int64
		wantFailed    bool
		onlyDraft     string
	}{
		{name: "target wakes first", target: new(int64(120)), draft: new(int64(300)), wantSeconds: 120},
		{name: "expanded drafts wake first", target: new(int64(300)), draft: new(int64(120)), wantSeconds: 120},
		{name: "unlimited target", draft: new(int64(120)), wantSeconds: 120},
		{name: "unlimited drafts", target: new(int64(120)), wantSeconds: 120},
		{name: "all unlimited"},
		{name: "only target expired", target: new(int64(30)), draft: new(int64(300)), wantFailed: true},
		{name: "only second draft expired", draft: new(int64(30)), wantFailed: true, onlyDraft: "draft1"},
		{name: "only first draft expired", draft: new(int64(30)), wantFailed: true, onlyDraft: "draft0"},
		{name: "only drafts expired", target: new(int64(300)), draft: new(int64(30)), wantFailed: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish target and two draft requests")
			child, dgd, registry := newLPXSpecDecodeTestDGD(t)
			r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, t.Context(), r.Client, objects...)
			publishSelectedLPXForTest(t, t.Context(), r, child, selected)
			pcs := findLPXTestPodCliqueSet(t, objects)
			started := time.Now().UTC().Truncate(time.Second).Add(-time.Minute)
			requests, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Len(t, requests, 3)
			for _, request := range requests {
				start := started
				if tc.onlyDraft != "" && request.Annotations[pipelineRequestModelAnnotation] != tc.onlyDraft {
					start = time.Now()
				}
				request.Status = newTestPipelineRequest(child, pcs, request.Name, start, lpxv1alpha1.RequestPhasePending).Status
				require.NoError(t, r.Update(t.Context(), request))
			}

			t.Log("Edit component policies without replacing requests or resetting their clocks")
			dgd.GetComponentByName("lpx").LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: tc.target}
			dgd.GetComponentByName("draft").LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: tc.draft}
			dgd.Spec.Components[0], dgd.Spec.Components[1] = dgd.Spec.Components[1], dgd.Spec.Components[0]
			updateTestDGD(t, r, child, dgd)
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
			require.Equal(t, tc.wantFailed, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))
			if tc.onlyDraft != "" {
				require.Equal(t, map[string][]int64{selected.workload.ScalingGroup() + "/" + tc.onlyDraft: {started.Unix()}}, child.Status.FailedSchedulingStarts)
			}
			if tc.wantFailed {
				require.Positive(t, result.RequeueAfter)
			} else if tc.wantSeconds != 0 {
				require.WithinDuration(t, started.Add(time.Duration(tc.wantSeconds)*time.Second), time.Now().Add(result.RequeueAfter), time.Second)
			} else {
				require.Zero(t, result.RequeueAfter)
			}
			after, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.True(t, apiequality.Semantic.DeepEqual(requests, after), "deadline edits must preserve requests and their scheduling clocks")
		})
	}
}

func TestLPXDeadlineEditsPreserveOnlyExpiredCycles(t *testing.T) {
	for _, tc := range []struct {
		name        string
		stagger     time.Duration
		expireDraft bool
		bound       bool
	}{
		{name: "retained target"},
		{name: "bound during refresh", bound: true},
		{name: "new draft deadline", expireDraft: true},
		{name: "staggered draft", stagger: 10 * time.Second, expireDraft: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			child, dgd, registry := newLPXSpecDecodeTestDGD(t)
			target := dgd.GetComponentByName("lpx").LPX
			target.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(30))}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			pcs := findLPXTestPodCliqueSet(t, objects)
			started := time.Now().Add(-90 * time.Second)
			for i, desired := range selected.requests {
				req := getTestPipelineRequest(t, ctx, r, child.Namespace, desired.Name)
				start := started
				if i < 2 {
					start = start.Add(tc.stagger)
				}
				req.Status = newTestPipelineRequest(child, pcs, req.Name, start, lpxv1alpha1.RequestPhasePending).Status
				require.NoError(t, r.Update(ctx, req))
			}
			reconcileAndReload(t, r, child)
			original := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
			require.NotNil(t, original)
			if tc.bound {
				for _, desired := range selected.requests {
					req := getTestPipelineRequest(t, ctx, r, child.Namespace, desired.Name)
					req.Status = newTestPipelineRequest(child, pcs, req.Name, started, lpxv1alpha1.RequestPhaseBound).Status
					require.NoError(t, r.Update(ctx, req))
				}
				r.modelRegistry = &fakeModelDownloadRegistry{distinct: true, ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/refresh"}}
			}
			target.Scheduling.AttemptDeadlineSeconds = new(int64(300))
			updateTestDGD(t, r, child, dgd)
			reconcileAndReload(t, r, child)
			if tc.bound {
				require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, schedulingFailedCondition))
				require.Empty(t, child.Status.FailedSchedulingStarts)
				return
			}
			require.Equal(t, original, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
			if !tc.expireDraft {
				target.Scheduling.AttemptDeadlineSeconds = new(int64(40))
				updateTestDGD(t, r, child, dgd)
				reconcileAndReload(t, r, child)
				require.Equal(t, original, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
				requirePipelineRequestNotFound(t, ctx, r.Client, child.Namespace, selected.requests[2].Name)
				return
			}
			dgd.GetComponentByName("draft").LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(60))}
			updateTestDGD(t, r, child, dgd)
			base := r.Client.(client.WithWatch)
			r.Client = interceptor.NewClient(base, interceptor.Funcs{SubResourceUpdate: func(ctx context.Context, cl client.Client, sub string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
				if sub == "status" {
					return errors.New("renewal conflict")
				}
				return cl.SubResource(sub).Update(ctx, obj, opts...)
			}})
			_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			require.ErrorContains(t, err, "renewal conflict")
			r.Client = base
			reconcileAndReload(t, r, child)
			require.True(t, isSchedulingFailedConditionCurrent(child))
			requests, err := r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.Len(t, requests, 3)
			for _, id := range []string{"draft0", "draft1"} {
				require.Equal(t, []int64{started.Add(tc.stagger).Unix()}, child.Status.FailedSchedulingStarts[selected.workload.ScalingGroup()+"/"+id])
			}
			reconcileAndReload(t, r, child)
			requirePipelineRequestNotFound(t, ctx, r.Client, child.Namespace, selected.requests[2].Name)
		})
	}
}

func TestLPXExpiredTargetRetiresReplacedDrafts(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	dgd.GetComponentByName("lpx").LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(30))}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	target := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[2].Name)
	target.Status = newTestPipelineRequest(child, pcs, target.Name, time.Now().Add(-time.Minute), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, target))
	dgd.GetComponentByName("draft").LPX.BuildID = "target-build"
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	group := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
	group.Spec.Replicas = 0
	require.NoError(t, r.Update(ctx, group))
	base := r.Client.(client.WithWatch)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	conflict := errors.New("status conflict")
	r.Client = interceptor.NewClient(base, interceptor.Funcs{SubResourceUpdate: func(ctx context.Context, cl client.Client, subresource string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
		if subresource == "status" {
			return conflict
		}
		return cl.SubResource(subresource).Update(ctx, obj, opts...)
	}})
	draft := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
	for _, committed := range []bool{false, true} {
		if committed {
			draft.Status = newTestPipelineRequest(child, pcs, draft.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
			require.NoError(t, r.Update(ctx, draft))
		}
		_, err := r.Reconcile(ctx, key)
		require.ErrorIs(t, err, conflict)
		kept, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		require.Len(t, kept, 3)
	}
	r.Client = base
	reconcileAndReload(t, r, child)
	require.True(t, isSchedulingFailedConditionCurrent(child))
	failure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
	t.Log("A committed draft holds both replacements after the target becomes exempt")
	target.Status.Phase = lpxv1alpha1.RequestPhaseNoFit
	require.NoError(t, r.Update(ctx, target))
	reconcileAndReload(t, r, child)
	for _, original := range selected.requests[:2] {
		retained := getTestPipelineRequest(t, ctx, r, child.Namespace, original.Name)
		require.True(t, retained.DeletionTimestamp.IsZero())
	}
	target.Status.Phase = lpxv1alpha1.RequestPhasePending
	require.NoError(t, r.Update(ctx, target))
	t.Log("A temporary replacement cannot acknowledge the original target cycle before Grove rolls")
	for _, build := range []string{"draft-build", "target-build"} {
		dgd.GetComponentByName("lpx").LPX.BuildID = build
		updateTestDGD(t, r, child, dgd)
		reconcileAndReload(t, r, child)
		if build == "draft-build" {
			reconcileAndReload(t, r, child)
		}
		require.Equal(t, failure, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
	}
	conflict = errors.New("delete conflict")
	blocked := draft.Name
	r.Client = interceptor.NewClient(base, interceptor.Funcs{Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
		if obj.GetName() == blocked {
			return conflict
		}
		return cl.Delete(ctx, obj, opts...)
	}})
	_, err := r.Reconcile(ctx, key)
	require.ErrorIs(t, err, conflict)
	require.True(t, getTestPipelineRequest(t, ctx, r, child.Namespace, target.Name).DeletionTimestamp.IsZero())
	blocked = target.Name
	_, err = r.Reconcile(ctx, key)
	require.ErrorIs(t, err, conflict)
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 1)
	require.Contains(t, requests, target.Name)
	r.Client = base
	reconcileAndReload(t, r, child)
	requirePipelineRequestNotFound(t, ctx, r, child.Namespace, target.Name)
}

func TestPipelineRequestDeadlineContinuesDuringRequestDeletion(t *testing.T) {
	t.Log("Publish two pending replicas and expire the tail first")
	ctx := t.Context()
	started := time.Now().UTC().Truncate(time.Second).Add(-time.Minute)
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	prefix := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
	prefix.Status = newTestPipelineRequest(child, pcs, prefix.Name, time.Now(), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, prefix))
	tail := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name)
	tail.Status = newTestPipelineRequest(child, pcs, tail.Name, started, lpxv1alpha1.RequestPhasePending).Status
	tail.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
	require.NoError(t, r.Update(ctx, tail))

	t.Log("Retire the expired tail while its scheduler finalizer holds deletion")
	reconcileRequest := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 2 {
		_, err := r.Reconcile(ctx, reconcileRequest)
		require.NoError(t, err)
	}
	tail = getTestPipelineRequest(t, ctx, r.Client, child.Namespace, tail.Name)
	require.False(t, tail.DeletionTimestamp.IsZero())

	t.Log("Restore the recorded failure after a transient error without losing the surviving deadline")
	require.NoError(t, r.Get(ctx, reconcileRequest.NamespacedName, child))
	failure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("registry unavailable")}
	_, err := r.Reconcile(ctx, reconcileRequest)
	require.ErrorContains(t, err, "registry unavailable")
	r.modelRegistry = registry
	result, err := r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	require.Positive(t, result.RequeueAfter)
	require.LessOrEqual(t, result.RequeueAfter, 30*time.Second)
	require.NoError(t, r.Get(ctx, reconcileRequest.NamespacedName, child))
	require.Equal(t, failure, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
	ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
	require.Equal(t, failure.Message, ready.Message)

	t.Log("Continue enforcing the surviving request's independent deadline")
	prefix = getTestPipelineRequest(t, ctx, r.Client, child.Namespace, prefix.Name)
	prefix.Status = newTestPipelineRequest(child, pcs, prefix.Name, started, lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, prefix))
	require.Equal(t, time.Nanosecond, reconcileAndReload(t, r, child).RequeueAfter)
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	requirePipelineRequestNotFound(t, ctx, r.Client, child.Namespace, prefix.Name)
}

func TestPipelineRequestDeadlineFailureMustPersistBeforeCleanup(t *testing.T) {
	t.Log("Publish an expired request without a persisted deadline failure")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
	pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now().Add(-time.Hour), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, pending))

	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/pending"}, ready: map[string]bool{"gs://bucket/pending": true}}
	t.Log("Reject the status write and forbid cleanup until the failure becomes durable")
	statusErr := errors.New("status write unavailable")
	failStatus := true
	statusWrites, scaleWrites, deletes := 0, 0, 0
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
			if subresource == "status" {
				statusWrites++
				if failStatus {
					return statusErr
				}
			}
			if subresource == "scale" { //nolint:goconst // Keep API subresource names inline in tests.
				scaleWrites++
			}
			return delegated.SubResource(subresource).Update(ctx, object, opts...)
		},
		Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
			deletes++
			return delegated.Delete(ctx, object, opts...)
		},
	})
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	result, err := r.Reconcile(ctx, request)
	require.ErrorIs(t, err, statusErr)
	require.Zero(t, result, "status errors use controller-runtime backoff, not the expiry requeue")
	require.Equal(t, 1, statusWrites)
	require.Zero(t, scaleWrites)
	require.Zero(t, deletes)
	require.NoError(t, r.Get(ctx, request.NamespacedName, child))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))

	stale := child.DeepCopy()
	t.Log("Persist the failure while leaving capacity and requests intact for this pass")
	failStatus = false
	result, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Equal(t, time.Nanosecond, result.RequeueAfter, "status-only updates need an explicit follow-up")
	require.Equal(t, 2, statusWrites)
	require.Zero(t, scaleWrites)
	require.Zero(t, deletes)
	require.NoError(t, r.Get(ctx, request.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))
	failed := meta.FindStatusCondition(child.Status.Conditions, "Ready").DeepCopy()

	require.True(t, apiequality.Semantic.DeepEqual(pending, getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name)))

	t.Log("Observing the persisted failure allows expired-replica cleanup")
	result, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Equal(t, 1, scaleWrites)
	require.Equal(t, 1, deletes)
	requirePipelineRequestNotFound(t, ctx, r.Client, pending.Namespace, pending.Name)
	require.NoError(t, r.Get(ctx, request.NamespacedName, child))
	require.Equal(t, failed, meta.FindStatusCondition(child.Status.Conditions, "Ready"))

	processDownloads(t, r.downloads)
	_, err = r.reconcileDeployment(ctx, stale)
	require.True(t, apierrors.IsConflict(err), err)
	require.Equal(t, 1, scaleWrites)
	requirePipelineRequestNotFound(t, ctx, r.Client, pending.Namespace, pending.Name)
	t.Log("A sticky failure neither polls nor restores the expired capacity")
	result, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Equal(t, 1, scaleWrites)
	require.Equal(t, 1, deletes)
	requirePipelineRequestNotFound(t, ctx, r.Client, pending.Namespace, pending.Name)
}

func TestLPXPublicationChecksLiveChild(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].Replicas = nil
	dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = "Coherent"
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pcs.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{Type: grovev1alpha1.CoherentStrategy}
	pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
	createLPXTestObjects(t, ctx, r.Client, objects...)
	base := r.apiReader.(client.WithWatch)
	for _, change := range []string{"failed", "replaced", "edited", "deleting", "current"} {
		r.apiReader = interceptor.NewClient(base, interceptor.Funcs{Get: func(ctx context.Context, cl client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
			if err := cl.Get(ctx, key, obj, opts...); err != nil {
				return err
			}
			if latest, ok := obj.(*v1alpha1.LPXGraphDeployment); ok {
				switch change {
				case "failed":
					meta.SetStatusCondition(&latest.Status.Conditions, metav1.Condition{Type: schedulingFailedCondition, Reason: pipelineRequestDeadlineExceededReason, Status: metav1.ConditionTrue, ObservedGeneration: latest.Generation})
				case "replaced":
					latest.UID = "other"
				case "edited":
					latest.Generation++
				case "deleting":
					latest.DeletionTimestamp = new(metav1.Now())
				}
			}
			return nil
		}})
		reconcileAndReload(t, r, child)
		requests, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		if change == "current" {
			require.Len(t, requests, 1)
		} else {
			require.Empty(t, requests, change)
		}
	}
}

func TestLPXDeadlineWaitsForScalingGroup(t *testing.T) {
	t.Log("Publish an expired request and hide its scaling group from the cache")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, desired := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, desired)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, desired)
	pcs := findLPXTestPodCliqueSet(t, objects)
	expired := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, desired.requests[0].Name)
	expired.Status = newTestPipelineRequest(child, pcs, expired.Name, time.Now().Add(-time.Minute), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, expired))
	expired = getTestPipelineRequest(t, ctx, r.Client, expired.Namespace, expired.Name)
	base := r.Client
	r.Client = interceptor.NewClient(base.(client.WithWatch), interceptor.Funcs{
		List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if pcsgs, ok := list.(*grovev1alpha1.PodCliqueScalingGroupList); ok {
				pcsgs.Items = nil
				return nil
			}
			return delegated.List(ctx, list, opts...)
		},
	})

	t.Log("Wait for the group watch without evaluating deadlines or removing requests")
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	result, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Zero(t, result)
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))
	require.Equal(t, expired, getTestPipelineRequest(t, ctx, r.Client, expired.Namespace, expired.Name))

	t.Log("Once the group is observed, persist scheduling failure before cleanup")
	r.Client = base
	result, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Positive(t, result.RequeueAfter)
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))
	require.Equal(t, expired, getTestPipelineRequest(t, ctx, r.Client, expired.Namespace, expired.Name))

	t.Log("A later pass lowers capacity and removes the expired request")
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: desired.workload.ScalingGroup()}, pcsg))
	require.Zero(t, pcsg.Spec.Replicas)
	requirePipelineRequestNotFound(t, ctx, r.Client, expired.Namespace, expired.Name)
}

func TestLPXInterruptedScaleIn(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].Replicas = new(int32(4))
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(30))}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	group := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishBoundLPXForTest(t, r, child, selected, pcs)
	readable := &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/cold"}}
	r.modelRegistry = readable
	dgd.Spec.Components[0].Replicas = new(int32(2))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	require.EqualValues(t, 2, group.Spec.Replicas)
	group.Status.ObservedGeneration = new(group.Generation)
	require.NoError(t, r.Update(ctx, group))
	tail := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[3].Name)
	tail.Status = newTestPipelineRequest(child, pcs, tail.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
	require.NoError(t, r.Update(ctx, tail))
	dgd.Spec.Components[0].Replicas = new(int32(4))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "cannot support")

	t.Log("Keep the restored rejection when the manifest becomes unavailable")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: readable, err: errors.New("manifest offline")}
	reconcileAndReload(t, r, child)
	component := child.Status.Components["lpx"]
	for _, conditions := range [][]metav1.Condition{child.Status.Conditions, component.Conditions} {
		ready := meta.FindStatusCondition(conditions, v1alpha1.LPXReadyCondition)
		require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
		require.Contains(t, ready.Message, "cannot support")
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	require.EqualValues(t, 2, group.Spec.Replicas)
	require.Equal(t, new(int32(2)), component.AvailableReplicas)
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 4)
	r.modelRegistry = readable

	interior := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[1].Name)
	interior.Status = newTestPipelineRequest(child, pcs, interior.Name, time.Now().Add(-time.Minute), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, interior))
	reconcileAndReload(t, r, child)
	require.True(t, isSchedulingFailedConditionCurrent(child))
	tail.Status = newTestPipelineRequest(child, pcs, tail.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
	require.NoError(t, r.Update(ctx, tail))
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	require.EqualValues(t, 2, group.Spec.Replicas)
	requests, err = r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 4)

	t.Log("Obsolete requests above live capacity cannot block the expired suffix")
	for i := 2; i <= 3; i++ {
		old := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[i].Name)
		old.Annotations[lpx.WorkloadDigestAnnotation] = "previous"
		if i == 2 {
			old.Status = nil
		}
		require.NoError(t, r.Update(ctx, old))
	}
	reconcileAndReload(t, r, child)
	requirePipelineRequestNotFound(t, ctx, r, child.Namespace, selected.requests[2].Name)
	requirePipelineRequestNotFound(t, ctx, r, child.Namespace, interior.Name)
	committed := getTestPipelineRequest(t, ctx, r, child.Namespace, tail.Name)
	require.True(t, committed.DeletionTimestamp.IsZero())
	committed.Status = nil
	require.NoError(t, r.Update(ctx, committed))
	reconcileAndReload(t, r, child)
	requirePipelineRequestNotFound(t, ctx, r, child.Namespace, tail.Name)
}

func TestPipelineRequestDeadlineHoleWaitsForSchedulingChange(t *testing.T) {
	t.Log("Expire an interior workload while a higher ordinal is still Bound")
	ctx := t.Context()
	started := time.Now().UTC().Truncate(time.Second).Add(-time.Minute)
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	r, desired := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, desired)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, desired)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, desired.workload.ScalingGroup())
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	for _, request := range requests {
		phase := lpxv1alpha1.RequestPhasePending
		if request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex == 1 {
			phase = lpxv1alpha1.RequestPhaseBound
		}
		request.Status = newTestPipelineRequest(child, pcs, request.Name, started, phase).Status
		require.NoError(t, r.Update(ctx, request))
	}

	t.Log("Persist the failure once, then leave the hole unchanged without polling")
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	result, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Equal(t, time.Nanosecond, result.RequeueAfter)
	for range 2 {
		result, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
		require.Zero(t, result)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.Equal(t, int32(2), pcsg.Spec.Replicas)
		current, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		require.True(t, apiequality.Semantic.DeepEqual(requests, current), "interior failures must not mutate requests")
	}

	t.Log("A scheduler update that expires the higher ordinal unblocks complete-suffix cleanup")
	higher := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, desired.requests[1].Name)
	higher.Status.Phase = lpxv1alpha1.RequestPhasePending
	require.NoError(t, r.Update(ctx, higher))
	require.Equal(t, time.Nanosecond, reconcileAndReload(t, r, child).RequeueAfter)
	result, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Zero(t, result)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.Zero(t, pcsg.Spec.Replicas)
	current, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Empty(t, current)
}

func TestLPXDownloadsBeforePublication(t *testing.T) {
	for _, scenario := range []struct {
		name, componentName string
		sharedDraft         bool
		messages            []string
	}{
		{name: "disabled Grove", messages: []string{"Grove is disabled"}},
		{name: "long serving name", componentName: strings.Repeat("serving-", 7) + "engine"},
		{name: "reordered shared draft with long serving name", componentName: strings.Repeat("serving-", 7) + "engine", sharedDraft: true},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			t.Log("Reconcile authored LPX intent against cold remote builds")
			dgd := loadTestDGD(t, lpx.PipelineSingle, modelDownloadTestBuildID)
			if scenario.sharedDraft {
				dgd = loadTestSpecDecodeDGD(t)
				dgd.Spec.Components[0].LPX.BuildID = modelDownloadTestBuildID
				dgd.Spec.Components[1].LPX.BuildID = modelDownloadTestSecondBuildID
				dgd.Spec.Components[1].ComponentName = "shared-draft-name-is-not-materialized"
				dgd.Spec.Components = []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
					dgd.Spec.Components[1], dgd.Spec.Components[0],
				}
			}
			component := dgd.GetComponentByName("lpx")
			if scenario.componentName != "" {
				component.ComponentName = scenario.componentName
			}
			registry, err := lpx.NewModelRegistry("", nil)
			require.NoError(t, err)
			observedRegistry := &fakeModelDownloadRegistry{ModelRegistry: registry}
			child := newLPXTestDeployment(t, dgd)
			r := newLPXTestReconciler(t, observedRegistry, child, dgd)
			if scenario.name == "disabled Grove" {
				r.runtimeConfig.Gate.Grove = false
			}

			t.Log("Block downloads when Grove is disabled and wait for cold builds otherwise")
			_, err = r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			require.NoError(t, err)
			stored := &v1alpha1.LPXGraphDeployment{}
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), stored))
			failed := meta.FindStatusCondition(stored.Status.Conditions, "Ready")
			require.NotNil(t, failed)
			if len(scenario.messages) == 0 {
				require.Equal(t, metav1.ConditionFalse, failed.Status)
				require.Equal(t, v1alpha1.LPXReadyReasonPending, failed.Reason)
				wantCalls := []string{modelDownloadTestBuildID}
				if scenario.sharedDraft {
					wantCalls = append(wantCalls, modelDownloadTestSecondBuildID)
				}
				processDownloads(t, r.downloads)
				require.Equal(t, wantCalls, observedRegistry.calls)
			} else {
				require.Equal(t, metav1.ConditionFalse, failed.Status)
				require.Equal(t, v1alpha1.LPXReadyReasonFailed, failed.Reason)
				for _, message := range scenario.messages {
					require.Contains(t, failed.Message, message)
				}
				require.Empty(t, observedRegistry.calls)
			}
			require.NotContains(t, observedRegistry.order, "snapshot")
			pcs := &grovev1alpha1.PodCliqueSetList{}
			requests := &lpxv1alpha1.LPUPipelineRequestList{}
			require.NoError(t, r.List(t.Context(), pcs))
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, pcs.Items)
			require.Empty(t, requests.Items)
		})
	}
}

func TestLPXEditBeforeDeadlineFailureDoesNotAuthorizeRetry(t *testing.T) {
	t.Log("Publish a request, then advance the deployment before that request expires")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now().Add(-time.Minute), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, pending))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	child.Generation++
	require.NoError(t, r.Update(ctx, child))
	failureGeneration := child.Generation

	t.Log("Expire and remove the request at the already-edited generation")
	reconcileRequest := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pending), &lpxv1alpha1.LPUPipelineRequest{}))

	t.Log("After the failure fence is durable, scale down and remove the expired request")
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	requirePipelineRequestNotFound(t, ctx, r.Client, pending.Namespace, pending.Name)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	failed := meta.FindStatusCondition(child.Status.Conditions, "Ready")
	require.NotNil(t, failed)
	require.Equal(t, metav1.ConditionFalse, failed.Status)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, failed.Reason)
	require.Equal(t, failureGeneration, failed.ObservedGeneration)
	schedulingFailed := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition)
	require.NotNil(t, schedulingFailed)
	require.Equal(t, metav1.ConditionTrue, schedulingFailed.Status)
	require.Equal(t, failureGeneration, schedulingFailed.ObservedGeneration)

	t.Log("Reconciliation at the failure generation does not recreate scheduler intent")
	for range 3 {
		_, err = r.Reconcile(ctx, reconcileRequest)
		require.NoError(t, err)
		requirePipelineRequestNotFound(t, ctx, r.Client, pending.Namespace, pending.Name)
	}

	t.Log("An edit after the failure permits a fresh request")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	child.Generation++
	require.NoError(t, r.Update(ctx, child))
	for range 3 {
		_, err = r.Reconcile(ctx, reconcileRequest)
		require.NoError(t, err)
	}
	replacement := getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name)
	require.NotEqual(t, pending.UID, replacement.UID)
}

func TestLPXServiceReconciliation(t *testing.T) {
	const uppercaseComponentName = "LPX"
	t.Log("Configure an uppercase LPX component and independently named materialization using Kubernetes discovery")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].ComponentName = uppercaseComponentName
	dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
	dgd.Spec.Components[0].ModelRef = &v1beta1.ModelReference{Name: "test/model"}
	child.Name = "independent-materialization"
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
	require.NoError(t, err)

	t.Log("Keep the ordinary model Service under the source DGD's ownership")
	modelService := &corev1.Service{
		Name: dynamo.GenerateServiceName("test/model"), Namespace: dgd.Namespace,
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(dgd, v1beta1.DynamoGraphDeploymentGVK)},
		Labels:          map[string]string{consts.KubeLabelDynamoGraphDeploymentName: dgd.Name},
		Spec: corev1.ServiceSpec{ClusterIP: corev1.ClusterIPNone,
			Selector: map[string]string{consts.KubeLabelDynamoBaseModelHash: dynamo.HashModelName("test/model")}},
	}
	require.NoError(t, r.Create(t.Context(), modelService))
	modelKey := client.ObjectKeyFromObject(modelService)
	require.NoError(t, r.Get(t.Context(), modelKey, modelService))
	beforeModelService := modelService.DeepCopy()

	t.Log("Publish the LPX-owned endpoint with its serving-role selector")
	_, resources, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
	require.NoError(t, err)
	require.NoError(t, r.reconcileRuntimeResources(t.Context(), child, resources))
	service := &corev1.Service{}
	key := client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.PCSNameForLPX(child) + "-serve"}
	require.NoError(t, r.Get(t.Context(), key, service))
	require.True(t, metav1.IsControlledBy(service, child))
	require.Equal(t, consts.KubeLabelValueTrue, service.Spec.Selector[dynamo.LPXServingLabel])
	require.Equal(t, dynamo.PCSNameForLPX(child), service.Spec.Selector[grovecommon.LabelPartOfKey])

	t.Log("Update the endpoint selector when the component's Dynamo namespace changes")
	require.NoError(t, r.Get(t.Context(), key, service))
	expected := service.DeepCopy()
	for _, global := range []bool{true, false} {
		dgd.Spec.Components[0].GlobalDynamoNamespace = global
		_, resources, err = r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
		require.NoError(t, err)
		require.NoError(t, r.reconcileRuntimeResources(t.Context(), child, resources))
		require.NoError(t, r.Get(t.Context(), key, service))
		expected.Spec.Selector[consts.KubeLabelDynamoNamespace] = dgd.GetDynamoNamespaceForComponent(&dgd.Spec.Components[0])
		require.Equal(t, expected.Spec, service.Spec)
		require.Equal(t, expected.OwnerReferences, service.OwnerReferences)

		t.Log("Reconcile the unchanged endpoint without another write")
		version := service.ResourceVersion
		require.NoError(t, r.reconcileRuntimeResources(t.Context(), child, resources))
		require.NoError(t, r.Get(t.Context(), key, service))
		require.Equal(t, version, service.ResourceVersion)
	}

	t.Log("Service reconciliation leaves the ordinary DGD model Service unchanged")
	require.NoError(t, r.Get(t.Context(), modelKey, modelService))
	require.Equal(t, beforeModelService, modelService)
}

func TestLPXRollingEngineHandoff(t *testing.T) {
	const initialBuildID = "draft-build"
	t.Log("Publish a speculative workload using its frozen child identity")
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	dgd.GetComponentByName("draft").LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(1))}
	dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend,
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "frontend:old"}}}},
	}, v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "prefill", ComponentType: v1beta1.ComponentTypePrefill,
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "prefill:old"}}}},
	})
	r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	publishSelectedLPXForTest(t, t.Context(), r, child, selected)
	beforeRequests := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, r.List(t.Context(), beforeRequests))
	require.NotEmpty(t, beforeRequests.Items)
	beforePCS := renderLPXTestPodCliqueSet(t, t.Context(), r, child, dgd, selected)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	beforeChild := child.DeepCopy()

	t.Log("Reorder workloads and update the frontend without changing LPX")
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
	components := dgd.Spec.Components
	components[0], components[1] = components[1], components[0]
	dgd.GetComponentByName("frontend").PodTemplate.Spec.Containers[0].Image = "frontend:next"
	dgd.Generation++
	require.NoError(t, r.Update(t.Context(), dgd))
	beforeDGD := dgd.DeepCopy()
	observedDGD, err := getDynamoGraphDeployment(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.Equal(t, dgd, observedDGD)
	require.Equal(t, beforeChild.Spec.InputRevision, mustLPXInputRevision(t, observedDGD))
	afterSelected := resolveLPXTestWorkload(t, r, t.Context(), child, dgd)
	afterPCS := renderLPXTestPodCliqueSet(t, t.Context(), r, child, dgd, afterSelected)
	require.Equal(t, beforePCS, afterPCS)
	observed := make(map[string]*lpxv1alpha1.LPUPipelineRequest, len(beforeRequests.Items))
	for i := range beforeRequests.Items {
		request := &beforeRequests.Items[i]
		observed[request.Name] = request
	}
	resolved, missing := resolvePipelineRequests(child, observed, afterSelected.workload, afterSelected.replicas)
	require.Equal(t, observed, resolved)
	require.Empty(t, missing)
	afterRequests := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, r.List(t.Context(), afterRequests))
	require.Equal(t, beforeRequests, afterRequests)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	require.Equal(t, beforeChild, child)
	require.Equal(t, beforeDGD, dgd)

	pcs := findLPXTestPodCliqueSet(t, objects)
	pcsUID := pcs.UID
	initialHash := pcs.Spec.Template.Cliques[0].Labels[consts.KubeLabelDynamoWorkerHash]
	initialCliques := &grovev1alpha1.PodCliqueList{}
	require.NoError(t, r.List(t.Context(), initialCliques))
	staleCliques := false
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if cliques, ok := list.(*grovev1alpha1.PodCliqueList); ok && staleCliques {
				*cliques = *initialCliques.DeepCopy()
				return nil
			}
			return delegated.List(ctx, list, opts...)
		},
	})
	reconcile := func() {
		_, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
		require.NoError(t, err)
	}
	wide := dgd.DeepCopy()
	wide.GetComponentByName("draft").LPX.BuildID = "draft-wide"
	wideWorkload := resolveLPXTestWorkload(t, r, t.Context(), child, wide)
	require.False(t, podCliqueSetLayoutMatches(pcs, renderLPXTestPodCliqueSet(t, t.Context(), r, child, wide, wideWorkload)))

	for _, build := range []string{"target-build", initialBuildID} {
		t.Logf("Roll to %s, replacing only engine zero", build)
		before, err := r.getPipelineRequests(t.Context(), pcs)
		require.NoError(t, err)
		for _, request := range before {
			request.CreationTimestamp = metav1.NewTime(time.Now().Add(-time.Hour).Truncate(time.Second))
			request.Finalizers = []string{"test.scheduler/release"}
			if build != initialBuildID && strings.HasPrefix(request.Annotations[pipelineRequestModelAnnotation], "draft") {
				request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
			}
			if build == initialBuildID {
				request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
			}
			require.NoError(t, r.Update(t.Context(), request))
		}
		dgd.GetComponentByName("draft").LPX.BuildID = build
		if build == initialBuildID {
			dgd.GetComponentByName("draft").LPX.Scheduling = nil
		}
		updateTestDGD(t, r, child, dgd)
		next := resolveLPXTestWorkload(t, r, t.Context(), child, dgd)
		desiredPCS := renderLPXTestPodCliqueSet(t, t.Context(), r, child, dgd, next)
		if build != initialBuildID {
			r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/next"}}
			reconcileAndReload(t, r, child)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
			r.modelRegistry = registry
		}
		reconcile()
		reconcile()
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
		require.Equal(t, desiredPCS.Spec.Template.PodCliqueScalingGroupConfigs, pcs.Spec.Template.PodCliqueScalingGroupConfigs)
		require.Equal(t, pcsUID, pcs.UID)
		require.True(t, pcs.DeletionTimestamp.IsZero())
		for _, stale := range []bool{false, build == initialBuildID} {
			staleCliques = stale
			reconcile()
			current, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.True(t, apiequality.Semantic.DeepEqual(before, current), "incomplete or stale Grove roles cannot retire requests")
		}
		staleCliques = false

		var replacement []*grovev1alpha1.PodClique
		for _, object := range materializeLPXTestPCS(t, child, desiredPCS, map[string]int32{next.workload.ScalingGroup(): next.replicas}) {
			if clique, ok := object.(*grovev1alpha1.PodClique); ok && clique.Labels[grovecommon.LabelPodCliqueScalingGroupReplicaIndex] == "0" {
				replacement = append(replacement, clique)
				require.NoError(t, r.Delete(t.Context(), clique))
			}
		}
		reconcile()
		for index, clique := range replacement {
			clique.UID += "-" + types.UID(build)
			require.NoError(t, r.Create(t.Context(), clique))
			reconcile()
			retiring := getTestPipelineRequest(t, t.Context(), r, child.Namespace, selected.requests[0].Name)
			require.Equal(t, build == "target-build" && index == len(replacement)-1, !retiring.DeletionTimestamp.IsZero(), "wait for every role and scheduler release")
		}
		if build == initialBuildID {
			t.Log("Wait for every old allocation in the engine to release before retirement")
			for index, previous := range selected.requests[:2] {
				released := getTestPipelineRequest(t, t.Context(), r, child.Namespace, previous.Name)
				released.Status.Committed = nil
				released.Status.Phase = lpxv1alpha1.RequestPhasePending
				require.NoError(t, r.Update(t.Context(), released))
				reconcile()
				retiring := getTestPipelineRequest(t, t.Context(), r, child.Namespace, selected.requests[0].Name)
				require.Equal(t, index == 1, !retiring.DeletionTimestamp.IsZero())
			}
		}
		for index, previous := range selected.requests {
			current := getTestPipelineRequest(t, t.Context(), r, child.Namespace, previous.Name)
			require.Equal(t, before[previous.Name].UID, current.UID)
			require.Equal(t, index < 2, !current.DeletionTimestamp.IsZero())
			if index < 2 {
				current.Finalizers = nil
				require.NoError(t, r.Update(t.Context(), current))
				if index == 0 {
					reconcile()
					requirePipelineRequestNotFound(t, t.Context(), r, child.Namespace, previous.Name)
				}
			}
		}
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
		dgd.Generation++
		dgd.GetComponentByName("prefill").Replicas = new(int32(4))
		require.NoError(t, r.Update(t.Context(), dgd))
		reconcile()
		for index, expected := range next.requests {
			current := getTestPipelineRequest(t, t.Context(), r, child.Namespace, expected.Name)
			require.Equal(t, index < 2, before[expected.Name].UID != current.UID)
			if index < 2 {
				require.Equal(t, expected.Annotations, current.Annotations)
			}
			require.True(t, metav1.IsControlledBy(current, pcs))
		}
	}
	require.Equal(t, initialHash, pcs.Spec.Template.Cliques[0].Labels[consts.KubeLabelDynamoWorkerHash])

	t.Log("Scheduler commitment conflicts with stale retirement; weights and images preserve allocations")
	retained := getTestPipelineRequest(t, t.Context(), r, child.Namespace, selected.requests[0].Name)
	captured := retained.DeepCopy()
	retained.Status = newTestPipelineRequest(child, pcs, retained.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
	require.NoError(t, r.Update(t.Context(), retained))
	groups, err := getPodCliqueScalingGroups(t.Context(), r, pcs)
	require.NoError(t, err)
	cliques, err := getPodCliques(t.Context(), r, pcs, groups)
	require.NoError(t, err)
	desired := captured.DeepCopy()
	desired.Annotations[lpx.WorkloadDigestAnnotation] = "next-build"
	require.True(t, apierrors.IsConflict(r.reconcilePipelineRequests(t.Context(), child, pcs, groups, cliques,
		map[string]*lpxv1alpha1.LPUPipelineRequest{captured.Name: captured}, []*lpxv1alpha1.LPUPipelineRequest{desired})))
	allocations, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	for _, role := range []string{"weights", v1beta1.ComponentRoleLPXAgent} {
		if role == "weights" {
			dgd.GetComponentByName("draft").LPX.BuildID = "draft-weights"
		} else {
			dgd.GetComponentByName("lpx").ComponentRole(role).PodTemplate.Spec.Containers[0].Image = "runtime:new"
		}
		updateTestDGD(t, r, child, dgd)
		reconcile()
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
		require.True(t, pcs.DeletionTimestamp.IsZero())
		require.NotEqual(t, initialHash, pcs.Spec.Template.Cliques[0].Labels[consts.KubeLabelDynamoWorkerHash])
		current, err := r.getPipelineRequests(t.Context(), pcs)
		require.NoError(t, err)
		require.Equal(t, allocations, current)
	}
}

func TestLPXFailedScaleOutPreservesServingWorkloads(t *testing.T) {
	t.Run("deadline", func(t *testing.T) {
		t.Log("Observe a completed workload and a newer pending request in their shared PCS")
		ctx := t.Context()
		child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
		dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
		dgd.GetComponentByName("lpx").Replicas = new(int32(2))
		r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
		objects := lpxMaterializedObjects(t, r, child, dgd, selected)
		createLPXTestObjects(t, ctx, r.Client, objects...)
		publishSelectedLPXForTest(t, ctx, r, child, selected)
		pcs := findLPXTestPodCliqueSet(t, objects)
		serving := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
		serving.Status = newTestPipelineRequest(child, pcs, serving.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(ctx, serving))
		pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name)
		pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now().Add(-time.Minute), lpxv1alpha1.RequestPhasePending).Status
		pending.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
		require.NoError(t, r.Update(ctx, pending))

		t.Log("Persist failure before changing Grove or deleting scheduler intent")
		request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
		pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
		_, err := r.Reconcile(ctx, request)
		require.NoError(t, err)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.Equal(t, int32(2), pcsg.Spec.Replicas)
		pending = getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name)
		require.True(t, pending.DeletionTimestamp.IsZero())

		t.Log("Retire only the failed scale-out and keep Grove below the authored scale while cleanup is pending")
		for range 3 {
			_, err = r.Reconcile(ctx, request)
			require.NoError(t, err)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), &grovev1alpha1.PodCliqueSet{}))
			require.True(t, apiequality.Semantic.DeepEqual(serving, getTestPipelineRequest(t, ctx, r.Client, serving.Namespace, serving.Name)), "serving request changed")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
			require.Equal(t, int32(1), pcsg.Spec.Replicas)
		}
		t.Log("A later edit still waits for the failed request's scheduler finalizer")
		pending = getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name)
		require.False(t, pending.DeletionTimestamp.IsZero())
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
		child.Generation++
		require.NoError(t, r.Update(ctx, child))
		_, err = r.Reconcile(ctx, request)
		require.NoError(t, err)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.Equal(t, int32(1), pcsg.Spec.Replicas)

		t.Log("After cleanup the later edit can retry without replacing the serving workload")
		retiredUID := pending.UID
		pending.Finalizers = nil
		require.NoError(t, r.Update(ctx, pending))
		for range 5 {
			_, err = r.Reconcile(ctx, request)
			require.NoError(t, err)
		}
		replacement := getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name)
		require.NotEqual(t, retiredUID, replacement.UID)
		require.True(t, replacement.DeletionTimestamp.IsZero())
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.Equal(t, int32(2), pcsg.Spec.Replicas)
		require.True(t, apiequality.Semantic.DeepEqual(serving, getTestPipelineRequest(t, ctx, r.Client, serving.Namespace, serving.Name)), "serving request changed")
	})
}

func TestLPXInvalidReplacementPreservesExistingWorkload(t *testing.T) {
	t.Log("Publish a speculative workload with two draft models")
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := observedLPXTestPodCliqueSet(t, ctx, r, child, selected)
	beforeRequests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)

	t.Log("Change immutable composition and remove required runtime storage in the same edit")
	draft := dgd.GetComponentByName("draft")
	draft.Replicas = new(int32(1))
	agent := draft.ComponentRole(v1beta1.ComponentRoleLPXAgent)
	mounts := agent.PodTemplate.Spec.Containers[0].VolumeMounts
	agent.PodTemplate.Spec.Containers[0].VolumeMounts = nil
	replacementWorkloads, _, failures := lpx.ResolveWorkloadGroups(ctx, fake.NewClientBuilder().Build(), dgd, dynamo.PCSNameForLPX(child), registry)
	require.Empty(t, failures)
	require.NotEqual(t, selected.workload.Digest(), replacementWorkloads[0].Digest())
	updateTestDGD(t, r, child, dgd)

	t.Log("Reject the replacement without deleting the serving PCS or its requests")
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 2 {
		_, err := r.Reconcile(ctx, request)
		require.ErrorContains(t, err, "model storage volume mount")
		observed, err := getPodCliqueSet(ctx, r.Client, child)
		require.NoError(t, err)
		require.Equal(t, pcs, observed)
		requests, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		require.Equal(t, beforeRequests, requests)
	}

	t.Log("Authorize replacement once the same desired composition can render successfully")
	agent.PodTemplate.Spec.Containers[0].VolumeMounts = mounts
	updateTestDGD(t, r, child, dgd)
	_, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pcs), &grovev1alpha1.PodCliqueSet{})))
}

func TestLPXRefusedRequestPreservesExistingWorkload(t *testing.T) {
	t.Log("Publish a speculative workload")
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := observedLPXTestPodCliqueSet(t, ctx, r, child, selected)
	beforeRequests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)

	t.Log("Answer each dry-run create of a request with the selected API error")
	var refusal error
	probes := 0
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Create: func(ctx context.Context, delegated client.WithWatch, obj client.Object, opts ...client.CreateOption) error {
			if _, ok := obj.(*lpxv1alpha1.LPUPipelineRequest); ok && isDryRunCreate(opts) {
				probes++
				require.Empty(t, obj.GetName(), "a dry run with the name of a live request fails as AlreadyExists")
				require.NotEmpty(t, obj.GetGenerateName())
				if refusal != nil {
					return refusal
				}
			}
			return delegated.Create(ctx, obj, opts...)
		},
	})

	t.Log("Change the draft build without changing the PCS layout")
	dgd.GetComponentByName("draft").LPX.BuildID = "target-build"
	updateTestDGD(t, r, child, dgd)

	t.Log("Stop before the PCS update when the request is invalid, keeping the serving PCS and its requests")
	refusal = apierrors.NewInvalid(schema.GroupKind{Group: lpxv1alpha1.APIGroup, Kind: "LPUPipelineRequest"}, "", nil)
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for range 2 {
		_, err := r.Reconcile(ctx, request)
		require.ErrorContains(t, err, "validate LPX request")
		require.True(t, apierrors.IsInvalid(err))
		observed, err := getPodCliqueSet(ctx, r.Client, child)
		require.NoError(t, err)
		require.Equal(t, pcs, observed)
		requests, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		require.Equal(t, beforeRequests, requests)
	}

	t.Log("Update the PCS when the dry run fails for a reason other than the request, such as a full quota")
	refusal = apierrors.NewForbidden(schema.GroupResource{Group: lpxv1alpha1.APIGroup, Resource: "lpupipelinerequests"}, "", errors.New("exceeded quota"))
	probes = 0
	_, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	observed, err := getPodCliqueSet(ctx, r.Client, child)
	require.NoError(t, err)
	require.NotEqual(t, pcs.Spec, observed.Spec)
	require.Positive(t, probes)

	t.Log("Probe no request again after the PCS has the desired spec")
	probes = 0
	_, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Zero(t, probes)
}

func TestLPXExplicitScaleInDuringSchedulingFailure(t *testing.T) {
	t.Log("Publish four replicas with an expired interior request and a finalizer on the healthy tail")
	ctx := t.Context()
	started := time.Now().UTC().Truncate(time.Second).Add(-time.Minute)
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	dgd.GetComponentByName("lpx").Replicas = new(int32(4))
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	before := make([]*lpxv1alpha1.LPUPipelineRequest, len(selected.requests))
	for index, request := range selected.requests {
		observed := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, request.Name)
		phase := lpxv1alpha1.RequestPhaseBound
		if index == 1 {
			phase = lpxv1alpha1.RequestPhasePending
		}
		observed.Status = newTestPipelineRequest(child, pcs, request.Name, started, phase).Status
		if index == 3 {
			observed.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
		}
		require.NoError(t, r.Update(ctx, observed))
		before[index] = observed
	}

	t.Log("Apply a four-to-three replica edit despite the retained interior expiry")
	dgd.GetComponentByName("lpx").Replicas = new(int32(3))
	updateTestDGD(t, r, child, dgd)
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(ctx, request)
	require.NoError(t, err)
	tail := getTestPipelineRequest(t, ctx, r, child.Namespace, before[3].Name)
	require.True(t, tail.DeletionTimestamp.IsZero(), "scale-in waits for scheduler release")
	require.NotNil(t, tail.Status.Committed)

	t.Log("Retire the removed request after the scheduler releases its allocation")
	tail.Status.Committed = nil
	require.NoError(t, r.Update(ctx, tail))
	for range 3 {
		_, err := r.Reconcile(ctx, request)
		require.NoError(t, err)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.EqualValues(t, 3, pcsg.Spec.Replicas)
		tail := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, before[3].Name)
		require.False(t, tail.DeletionTimestamp.IsZero())
		for _, original := range before[:3] {
			observed := getTestPipelineRequest(t, ctx, r.Client, original.Namespace, original.Name)
			require.True(t, apiequality.Semantic.DeepEqual(original, observed))
		}
	}
	require.NoError(t, r.Get(ctx, request.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))

	t.Log("Expire the remaining tail and clean its suffix while the removed request still awaits finalization")
	remainingTail := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, before[2].Name)
	remainingTail.Status = newTestPipelineRequest(child, pcs, remainingTail.Name, started, lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, remainingTail))
	require.Equal(t, time.Nanosecond, reconcileAndReload(t, r, child).RequeueAfter)
	_, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.EqualValues(t, 1, pcsg.Spec.Replicas)
	for _, original := range before[1:3] {
		requirePipelineRequestNotFound(t, ctx, r.Client, original.Namespace, original.Name)
	}
	observed := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, before[0].Name)
	require.True(t, apiequality.Semantic.DeepEqual(before[0], observed))
	tail = getTestPipelineRequest(t, ctx, r.Client, child.Namespace, before[3].Name)
	require.False(t, tail.DeletionTimestamp.IsZero())
	observedPCS, err := getPodCliqueSet(ctx, r.Client, child)
	require.NoError(t, err)
	require.Equal(t, pcs.UID, observedPCS.UID)
}

func TestLPXNativeMinimumValidatedBeforePublishingPCS(t *testing.T) {
	for _, tc := range []struct {
		name    string
		shared  bool
		minimum int32
	}{
		{name: "single minimum", minimum: 2},
		{name: "single maximum", minimum: 2496},
		{name: "single oversized", minimum: 2497},
		{name: "shared minimum", shared: true, minimum: 2},
		{name: "shared maximum", shared: true, minimum: 2496},
		{name: "shared oversized", shared: true, minimum: 2497},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Start an externally managed workload at the conductor component's minimum")
			var (
				child    *v1alpha1.LPXGraphDeployment
				dgd      *v1beta1.DynamoGraphDeployment
				registry lpx.ModelRegistry
			)
			if tc.shared {
				child, dgd, registry = newLPXSpecDecodeTestDGD(t)
			} else {
				child, dgd, registry = newLPXTestDGD(t, lpx.PipelineSingle)
			}
			component := dgd.GetComponentByName("lpx")
			component.Replicas, component.MinAvailable = nil, new(tc.minimum)
			r := newLPXTestReconciler(t, registry, child, dgd)

			t.Log("Apply the existing replica bound before creating any Grove workload")
			_, reconcileErr := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			pcs, err := getPodCliqueSet(t.Context(), r.Client, child)
			if tc.minimum > 2496 {
				require.ErrorContains(t, reconcileErr, "between 0 and 2496")
				require.True(t, apierrors.IsNotFound(err), "no PodCliqueSet: %v", err)
			} else {
				require.NoError(t, reconcileErr)
				require.NoError(t, err)
				require.True(t, metav1.IsControlledBy(pcs, child))
				require.Equal(t, new(tc.minimum), pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Replicas)
			}
			requests := &lpxv1alpha1.LPUPipelineRequestList{}
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, requests.Items, "requests wait for an observed Grove scaling group")
		})
	}
}

func TestLPXExternalScaleRejectsInvalidReplicaCount(t *testing.T) {
	t.Log("Observe externally managed capacity above the materialization limit")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.GetComponentByName("lpx").Replicas = nil
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	pcsg.Spec.Replicas = 2497
	createLPXTestObjects(t, ctx, r.Client, objects...)
	_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "between 0 and 2496")
	empty := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, r.List(ctx, empty))
	require.Empty(t, empty.Items)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	pcsg.Spec.Replicas = 1<<31 - 1
	require.NoError(t, r.Update(ctx, pcsg))

	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pod, seed := journalLPXTestAgent(t, r, child, selected, objects, 0)
	r.downloads.ensure(dgd, modelDownloadTestBuildID, func(context.Context) (bool, error) { return true, nil })
	t.Log("Reject the invalid count but still release the Pod and obsolete build")
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "between 0 and 2496")
	requests := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, r.List(ctx, requests))
	require.Len(t, requests.Items, 1)
	require.Equal(t, seed.UID, requests.Items[0].UID)
	require.True(t, requests.Items[0].DeletionTimestamp.IsZero())
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
	require.NotContains(t, r.downloads.jobs, modelDownloadTestBuildID)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.EqualValues(t, 1<<31-1, pcsg.Spec.Replicas)
}

func TestLPXExternalScaleInAfterSchedulingFailure(t *testing.T) {
	for _, tc := range []struct {
		name     string
		replicas int32
		expired  int
		retained []int
	}{
		{name: "scale to zero", replicas: 0, expired: 0},
		{name: "remove failed suffix", replicas: 2, expired: 2, retained: []int{0, 1}},
		{name: "retain an interior failure", replicas: 2, expired: 0, retained: []int{0, 1}},
		{name: "scale-in and remaining expired suffix", replicas: 1, expired: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish four externally managed replicas with one expired request")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
			dgd.GetComponentByName("lpx").Replicas = nil
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			selected.replicas = 4
			_, missing := resolvePipelineRequests(child, nil, selected.workload, selected.replicas)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			pcs := findLPXTestPodCliqueSet(t, objects)
			pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
			for _, request := range missing {
				request.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(pcs, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueSet"))}
				require.NoError(t, r.Create(ctx, request))
			}
			before := make([]*lpxv1alpha1.LPUPipelineRequest, len(missing))
			for index, request := range missing {
				observed := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, request.Name)
				phase := lpxv1alpha1.RequestPhaseBound
				if index == tc.expired {
					phase = lpxv1alpha1.RequestPhasePending
				}
				observed.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now().Add(-time.Hour), phase).Status
				require.NoError(t, r.Update(ctx, observed))
				before[index] = observed
			}
			request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(ctx, request)
			require.NoError(t, err)
			require.Equal(t, time.Nanosecond, result.RequeueAfter)
			require.NoError(t, r.Get(ctx, request.NamespacedName, child))
			failure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
			require.Equal(t, metav1.ConditionTrue, failure.Status)

			t.Log("A stale lower capacity observation preserves committed requests")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
			pcsg.Spec.Replicas = tc.replicas
			staleCapacity := true
			deleted := make(map[client.ObjectKey]bool)
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if groups, ok := list.(*grovev1alpha1.PodCliqueScalingGroupList); ok && staleCapacity {
						groups.Items = []grovev1alpha1.PodCliqueScalingGroup{*pcsg.DeepCopy()}
						return nil
					}
					return delegated.List(ctx, list, opts...)
				},
				Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
					key := client.ObjectKeyFromObject(object)
					require.False(t, deleted[key], "scale-in and deadline cleanup must not repeat a deletion in one pass")
					deleted[key] = true
					return delegated.Delete(ctx, object, opts...)
				},
			})
			_, err = r.Reconcile(ctx, request)
			require.NoError(t, err)
			for _, original := range before[tc.replicas:] {
				if original.Status.Committed != nil {
					require.True(t, apiequality.Semantic.DeepEqual(original, getTestPipelineRequest(t, ctx, r, original.Namespace, original.Name)))
				}
			}

			t.Log("Lower capacity externally while keeping the same failed input revision")
			staleCapacity = false
			require.NoError(t, r.Update(ctx, pcsg))
			beforeGroup := pcsg.DeepCopy()
			for pass := range 3 {
				clear(deleted)
				result, err = r.Reconcile(ctx, request)
				require.NoError(t, err)
				require.Zero(t, result)
				if pass == 0 {
					t.Log("Wait for scheduler release before retiring committed removed requests")
					for _, original := range before[tc.replicas:] {
						if original.Status.Committed != nil {
							removed := getTestPipelineRequest(t, ctx, r, original.Namespace, original.Name)
							require.True(t, removed.DeletionTimestamp.IsZero())
							removed.Status.Committed = nil
							require.NoError(t, r.Update(ctx, removed))
						}
					}
				}
			}

			t.Log("Finish scale-in and any eligible deadline suffix without scaling or replacing retained requests")
			for index, original := range before {
				if slices.Contains(tc.retained, index) {
					observed := getTestPipelineRequest(t, ctx, r.Client, original.Namespace, original.Name)
					require.True(t, apiequality.Semantic.DeepEqual(original, observed))
				} else {
					requirePipelineRequestNotFound(t, ctx, r.Client, original.Namespace, original.Name)
				}
			}
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
			require.Equal(t, beforeGroup, pcsg)
			require.NoError(t, r.Get(ctx, request.NamespacedName, child))
			require.Equal(t, failure, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
			require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)

			t.Log("A later external scale-out does not bypass the failed generation's publication gate")
			pcsg.Spec.Replicas = 4
			require.NoError(t, r.Update(ctx, pcsg))
			_, err = r.Reconcile(ctx, request)
			require.NoError(t, err)
			for _, retired := range before[tc.replicas:] {
				requirePipelineRequestNotFound(t, ctx, r.Client, retired.Namespace, retired.Name)
			}
		})
	}
}

func TestLPXInvalidEditsPreserveExistingWorkload(t *testing.T) {
	for _, scenario := range []struct {
		name, message string
		preserve      bool
	}{
		{name: "render", message: "model storage volume mount"},
		{name: "invalid source", message: "source"},
		{name: "transient snapshot", message: "temporary snapshot timeout", preserve: true},
		{name: "unavailable snapshot", message: "immutable LPX build snapshot"},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			t.Log("Create a PCS, its scaling groups, and a discovery endpoint before publishing requests")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
			r := newLPXTestReconciler(t, registry, child, dgd)
			request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			_, err := r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			pcs := &grovev1alpha1.PodCliqueSet{}
			pcsKey := client.ObjectKey{Namespace: child.Namespace, Name: dynamo.PCSNameForLPX(child)}
			require.NoError(t, r.Get(t.Context(), pcsKey, pcs))
			pcs.UID = "staged-pcs"
			require.NoError(t, r.Update(t.Context(), pcs))
			createLPXTestScalingGroups(t, r.Client, pcs)
			endpoint := &corev1.Service{}
			endpointKey := client.ObjectKey{Namespace: child.Namespace, Name: pcsKey.Name + "-serve"}
			require.NoError(t, r.Get(t.Context(), endpointKey, endpoint))
			endpoint.UID = "staged-endpoint"
			require.NoError(t, r.Update(t.Context(), endpoint))
			requests := &lpxv1alpha1.LPUPipelineRequestList{}
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, requests.Items)

			beforePCS, beforeEndpoint := pcs.DeepCopy(), endpoint.DeepCopy()

			t.Log("Introduce a current terminal input failure, or a transient snapshot outage")
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			require.NoError(t, r.Get(t.Context(), request.NamespacedName, child))
			component := dgd.GetComponentByName("lpx")
			switch scenario.name {
			case "render":
				component.ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers[0].VolumeMounts = nil
			case "invalid source":
				child.OwnerReferences[0].UID = "replaced-source"
			case "transient snapshot", "unavailable snapshot":
				cause := errors.New("temporary snapshot timeout")
				if !scenario.preserve {
					cause = errors.New("build source unavailable")
				}
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: cause}
			}
			dgd.Generation++
			require.NoError(t, r.Update(t.Context(), dgd))
			child.Generation++
			child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
			require.NoError(t, err)
			require.NoError(t, r.Update(t.Context(), child))

			t.Log("Report the actionable failure without destroying existing resources")
			for range 3 {
				_, err = r.Reconcile(t.Context(), request)
				require.ErrorContains(t, err, scenario.message)
				require.NoError(t, r.Get(t.Context(), request.NamespacedName, child))
				require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, "Ready").Message, scenario.message)
			}
			require.NoError(t, r.Get(t.Context(), request.NamespacedName, child))
			failure := meta.FindStatusCondition(child.Status.Conditions, "Ready")
			require.NotNil(t, failure)
			require.Equal(t, metav1.ConditionFalse, failure.Status)
			require.Equal(t, v1alpha1.LPXReadyReasonFailed, failure.Reason)
			require.Contains(t, failure.Message, scenario.message)
			require.NoError(t, r.Get(t.Context(), pcsKey, pcs))
			require.NoError(t, r.Get(t.Context(), endpointKey, endpoint))
			require.Equal(t, beforePCS, pcs)
			require.Equal(t, beforeEndpoint, endpoint)
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, requests.Items)
		})
	}
}

func TestLPXMaterializationUsesDGDAndChildIdentity(t *testing.T) {
	t.Log("Render a materialization with a different name from its source DGD")
	_, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
	child := newLPXTestDeployment(t, dgd)
	child.Name = "independent-materialization"
	child.UID = "independent-materialization-uid"
	r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	publishSelectedLPXForTest(t, t.Context(), r, child, selected)

	t.Log("Route Grove objects to the materialization while retaining the source provenance")
	pcs := objects[0].(*grovev1alpha1.PodCliqueSet)
	require.Equal(t, dgd.Name, pcs.Labels[consts.KubeLabelDynamoGraphDeploymentName])
	for _, object := range objects[1:] {
		require.Equal(t, []ctrl.Request{{NamespacedName: client.ObjectKeyFromObject(child)}}, mapChildToLPXGraphDeployment(t.Context(), object))
	}

	t.Log("Publish the workload and endpoint under the exact LGD owner")
	_, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)

	root := dynamo.PCSNameForLPX(child)
	for _, object := range []client.Object{
		&grovev1alpha1.PodCliqueSet{Name: root, Namespace: child.Namespace},
		&corev1.Service{Name: root + "-serve", Namespace: child.Namespace},
	} {
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(object), object))
		require.True(t, metav1.IsControlledBy(object, child))
	}

	t.Log("Keep scheduler-request provenance rooted in the source DGD, not the independently named child")
	requests, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.NotEmpty(t, requests)
	for _, request := range requests {
		require.Equal(t, dgd.Name, request.Labels[consts.KubeLabelDynamoGraphDeploymentName])
	}
}

func TestLPXMissingRequestGetsANewIndependentDeadline(t *testing.T) {
	t.Log("Publish two requests and remove one without a terminal deadline decision")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	findLPXTestPodCliqueSet(t, objects).Annotations = nil
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)

	t.Log("Advance the deployment and remove one request before it fails")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	child.Generation++
	require.NoError(t, r.Update(ctx, child))

	missing := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name)
	previousUID := missing.UID
	require.NoError(t, r.Delete(ctx, missing))

	t.Log("Reconcile the PCS for the new generation before publishing the missing request")
	result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.Positive(t, result.RequeueAfter, "the surviving request's creation-time deadline remains active")
	require.LessOrEqual(t, result.RequeueAfter, 30*time.Second)
	requirePipelineRequestNotFound(t, ctx, r.Client, missing.Namespace, missing.Name)

	t.Log("Reconciliation recreates deterministic scheduler intent without inheriting a scheduling clock")
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	replacement := getTestPipelineRequest(t, ctx, r.Client, missing.Namespace, missing.Name)
	require.NotEqual(t, previousUID, replacement.UID)
	require.Nil(t, replacement.Status)
}

func TestLPXModelScaleDownRecreatesPodCliqueSet(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)

	scaledDGD := dgd.DeepCopy()
	require.Len(t, scaledDGD.Spec.Components, 2)
	scaledDGD.Spec.Components[1].Replicas = new(int32(1))
	scaled := resolveLPXTestWorkload(t, r, ctx, child, scaledDGD)
	require.Len(t, scaled.requests, 2)

	desiredNames := make(map[string]struct{}, len(scaled.requests))
	for _, request := range scaled.requests {
		desiredNames[request.Name] = struct{}{}
	}
	var stale *lpxv1alpha1.LPUPipelineRequest
	for _, request := range selected.requests {
		if _, retained := desiredNames[request.Name]; retained {
			continue
		}
		stale = getTestPipelineRequest(t, ctx, r.Client, child.Namespace, request.Name)
		break
	}
	require.NotNil(t, stale)
	stale.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
	require.NoError(t, r.Update(ctx, stale))

	pcs := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(findLPXTestPodCliqueSet(t, objects)), pcs))
	pcs.Finalizers = []string{"test.example/observe-retirement"}
	require.NoError(t, r.Update(ctx, pcs))
	retiredTemplate := "agt1"
	originalCliqueCount := len(pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].CliqueNames)
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, pcsg))
	require.Contains(t, pcsg.Spec.CliqueNames, retiredTemplate)

	t.Log("Retire the immutable PCS without mutating Grove membership or directly deleting its LPRs")
	pcsDeleteObserved := false
	requestDeleteObserved := false
	wrapped := interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
			switch object.(type) {
			case *grovev1alpha1.PodCliqueSet:
				pcsDeleteObserved = true
			case *lpxv1alpha1.LPUPipelineRequest:
				requestDeleteObserved = true
			}
			return delegated.Delete(ctx, object, opts...)
		},
	})
	r.Client = wrapped
	updateTestDGD(t, r, child, scaledDGD)
	_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)
	require.True(t, pcsDeleteObserved)
	require.False(t, requestDeleteObserved)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.False(t, pcs.DeletionTimestamp.IsZero())
	require.Contains(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].CliqueNames, retiredTemplate)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.Contains(t, pcsg.Spec.CliqueNames, retiredTemplate)
	stale = getTestPipelineRequest(t, ctx, r.Client, stale.Namespace, stale.Name)
	require.True(t, stale.DeletionTimestamp.IsZero())

	t.Log("Wait while foreground deletion keeps the PCS present")
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)

	t.Log("Simulate foreground GC removing dependent requests before the PCS")
	requests := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, r.List(ctx, requests))
	for index := range requests.Items {
		request := &requests.Items[index]
		request.Finalizers = nil
		require.NoError(t, r.Update(ctx, request))
		require.NoError(t, r.Delete(ctx, request))
	}
	pcs.Finalizers = nil
	require.NoError(t, r.Update(ctx, pcs))
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pcs), &grovev1alpha1.PodCliqueSet{})))

	t.Log("Create the replacement PCS with the scaled-in immutable shape")
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	synced, err := getPodCliqueSet(ctx, r.Client, child)
	require.NoError(t, err)
	require.NotNil(t, synced)
	require.Equal(t, []string{"agt0", "agt1"}, synced.Spec.Template.PodCliqueScalingGroupConfigs[0].CliqueNames)
	require.Len(t, synced.Spec.Template.Cliques, 2)
	require.NotEqual(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Annotations, synced.Spec.Template.PodCliqueScalingGroupConfigs[0].Annotations)
	require.Less(t, len(synced.Spec.Template.PodCliqueScalingGroupConfigs[0].CliqueNames), originalCliqueCount)
}

func TestLPXExternalAgentRetirementDuringOutage(t *testing.T) {
	for _, outage := range []string{"manifest", "exhausted refresh", "identity timeout", "invalid URL"} {
		t.Run(outage, func(t *testing.T) {
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			component := &dgd.Spec.Components[0]
			component.Replicas = nil
			component.Roles[0].PodTemplate.Spec.InitContainers = nil
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			pcs := findLPXTestPodCliqueSet(t, objects)
			markLPXTestObjectsReady(objects)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishBoundLPXForTest(t, r, child, selected, pcs)
			reconcileAndReload(t, r, child)
			require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
			if outage == "invalid URL" {
				r.modelRegistry = newModelDownloadRegistry(t)
			} else if outage == "manifest" {
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest offline")}
			} else {
				r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/cold"}, err: map[string]error{"gs://bucket/cold": errors.New("offline")}}
				reconcileAndReload(t, r, child)
				exhaustDownload(t, r.downloads, "gs://bucket/cold")
				if outage == "identity timeout" {
					r.Client = withoutCachedIdentity(r.Client)
					r.apiReader = interceptor.NewClient(r.apiReader.(client.WithWatch), interceptor.Funcs{Get: func(context.Context, client.WithWatch, client.ObjectKey, client.Object, ...client.GetOption) error {
						return context.DeadlineExceeded
					}})
				}
			}
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			group.Spec.Replicas = 0
			require.NoError(t, r.Update(ctx, group))
			request := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
			request.Finalizers = []string{"test.scheduler/release"}
			require.NoError(t, r.Update(ctx, request))
			for _, released := range []bool{false, true} {
				if released {
					request.Status.Committed = nil
					request.Status.Phase = lpxv1alpha1.RequestPhaseReleased
					require.NoError(t, r.Update(ctx, request))
				}
				_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
				if outage == "manifest" {
					require.ErrorContains(t, err, "manifest offline")
				} else if outage == "invalid URL" {
					require.ErrorContains(t, err, "build URL")
				} else if outage == "identity timeout" {
					require.ErrorIs(t, err, context.DeadlineExceeded)
				} else {
					require.NoError(t, err)
				}
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(request), request))
				require.Equal(t, released, !request.DeletionTimestamp.IsZero())
			}
			stored := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), stored))
			require.Equal(t, group.ResourceVersion, stored.ResourceVersion)
		})
	}
}

func TestLPXNativeScaleToZeroPreservesPodCliqueSetTemplate(t *testing.T) {
	t.Log("Publish one workload whose capacity is owned by the native Grove scaling group")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	component := dgd.GetComponentByName("lpx")
	component.Replicas = nil
	component.ProviderOverride = &v1beta1.ProviderOverride{APIVersion: "grove.io/v1alpha1", Target: "PodCliqueScalingGroupConfig", Value: apiextensionsv1.JSON{Raw: []byte(`{"rollingUpdate":{"maxUnavailable":2}}`)}}
	r, initial := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, initial)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, initial)
	pcs := observedLPXTestPodCliqueSet(t, ctx, r, child, initial)
	pcsUID := pcs.UID
	templateReplicas := ptr.Deref(pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Replicas, 0)
	require.Positive(t, templateReplicas)
	require.Equal(t, int32(2), *pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate.MaxUnavailable)
	request := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, initial.requests[0].Name)
	requestUID := request.UID
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(ctx, key)
	require.NoError(t, err)

	t.Log("Scale the native Grove group to zero and derive empty scheduler intent")
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: initial.workload.ScalingGroup()}, pcsg))
	pcsg.Spec.Replicas = 0
	require.NoError(t, r.Update(ctx, pcsg))

	t.Log("Hold readiness until the scheduler finalizes the excess request during a manifest outage")
	request.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
	request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
	require.NoError(t, r.Update(ctx, request))
	cold := &fakeModelDownloadRegistry{buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/cold"}, ModelRegistry: registry, err: map[string]error{"gs://bucket/cold": errors.New("offline")}}
	r.modelRegistry = cold
	identity := &corev1.Secret{}
	identityKey := client.ObjectKey{Namespace: dgd.Namespace, Name: "lpx-id-" + string(dgd.UID)}
	require.NoError(t, r.Get(ctx, identityKey, identity))
	require.NoError(t, r.Delete(ctx, identity))
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(request), request))
	require.Nil(t, request.DeletionTimestamp)
	request.Status.Committed = nil
	request.Status.Phase = lpxv1alpha1.RequestPhaseReleased
	require.NoError(t, r.Update(ctx, request))
	result, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(request), request))
	require.NotNil(t, request.DeletionTimestamp)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, identityKey, &corev1.Secret{})))
	identity.ResourceVersion = ""
	require.NoError(t, r.Create(ctx, identity))
	cold.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}
	processDownloads(t, r.downloads)
	exhaustDownload(t, r.downloads, "gs://bucket/cold")
	for range 2 {
		_, err := r.Reconcile(ctx, key)
		require.ErrorContains(t, err, "manifest unavailable")
		require.NoError(t, r.Get(ctx, key.NamespacedName, child))
		require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "finish deletion")
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(request), request))
	require.NotNil(t, request.DeletionTimestamp)
	request.Finalizers = nil
	require.NoError(t, r.Update(ctx, request))
	r.modelRegistry = registry
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(request), &lpxv1alpha1.LPUPipelineRequest{})))
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.Zero(t, pcsg.Spec.Replicas)
	storedPCS := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), storedPCS))
	require.Equal(t, pcsUID, storedPCS.UID)
	require.Equal(t, templateReplicas, ptr.Deref(storedPCS.Spec.Template.PodCliqueScalingGroupConfigs[0].Replicas, 0))
	require.Equal(t, int32(2), *storedPCS.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate.MaxUnavailable, "external scale-to-zero retains the rollout policy")

	t.Log("Scale the native group back up and publish a fresh request through the same PCS")
	pcsg.Spec.Replicas = 1
	require.NoError(t, r.Update(ctx, pcsg))
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	replacement := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, initial.requests[0].Name)
	require.NotEqual(t, requestUID, replacement.UID)
	require.Equal(t, pcsUID, metav1.GetControllerOf(replacement).UID)
}

func withoutCachedIdentity(c client.Client) client.Client {
	return interceptor.NewClient(c.(client.WithWatch), interceptor.Funcs{Get: func(ctx context.Context, cl client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
		if _, ok := obj.(*corev1.Secret); ok {
			return apierrors.NewNotFound(corev1.Resource("secrets"), key.Name)
		}
		return cl.Get(ctx, key, obj, opts...)
	}})
}

func TestExhaustedRefreshAllowsScaleIn(t *testing.T) {
	for _, tc := range []struct {
		name, artifact string
		cold, external bool
	}{
		{"build refresh", modelDownloadTestBuildID, false, false},
		{"checkpoint refresh", checkpointTestKey, false, true},
		{"cold checkpoint", checkpointTestKey, true, false},
		{"cold build", modelDownloadTestBuildID, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			artifact := tc.artifact
			ctx := t.Context()
			child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
			dgd.GetComponentByName("lpx").Replicas = new(int32(2))
			registry := &fakeModelDownloadRegistry{ModelRegistry: base, ready: map[string]bool{artifact: true, checkpointTestKey: true}}
			if artifact == modelDownloadTestBuildID {
				registry.buildURL = &url.URL{Scheme: "gs", Host: "bucket", Path: "/model/build"}
			}
			r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
			selected := resolveLPXTestWorkload(t, r, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			for _, object := range objects {
				if clique, ok := object.(*grovev1alpha1.PodClique); ok {
					clique.Status.Replicas, clique.Status.UpdatedReplicas = clique.Spec.Replicas, clique.Spec.Replicas
					clique.Status.ReadyReplicas, clique.Status.ScheduledReplicas = clique.Spec.Replicas, clique.Spec.Replicas
				}
			}
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			req := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			for range 4 {
				_, err := r.Reconcile(ctx, req)
				require.NoError(t, err)
				processDownloads(t, r.downloads)
			}
			if tc.cold {
				r.downloads = newDownloadQueue(r.recorder)
				t.Cleanup(r.downloads.queue.ShutDown)
			} else {
				r.downloads.jobs[artifact].completed = time.Now().Add(-modelDownloadRefreshInterval)
				registry.err = map[string]error{artifact: errors.New("offline")}
				exhaustDownload(t, r.downloads, artifact)
				registry.err = nil
			}
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			t.Log("Hold scale-in during template changes with readable manifests")
			pcs := findLPXTestPodCliqueSet(t, objects)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			edited := dgd.DeepCopy()
			edited.GetComponentByName("lpx").Replicas = new(int32(1))
			edited.Spec.Labels = map[string]string{"example.com/edit": "new"}
			updateTestDGD(t, r, child, edited)
			_, err := r.Reconcile(ctx, req)
			require.NoError(t, err)
			live := &grovev1alpha1.PodCliqueSet{}
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), live))
			require.Equal(t, pcs.Spec, live.Spec)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
			require.EqualValues(t, 2, group.Spec.Replicas)
			t.Log("Keep the first request and remove only the released second request")
			first := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
			first.Status = newTestPipelineRequest(child, pcs, first.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
			require.NoError(t, r.Update(ctx, first))
			tail := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[1].Name)
			tail.Finalizers = []string{"test.scheduler/release"}
			require.NoError(t, r.Update(ctx, tail))
			group.Status.Replicas = 2
			require.NoError(t, r.Update(ctx, group))
			dgd.GetComponentByName("lpx").Replicas = new(int32(1))
			updateTestDGD(t, r, child, dgd)
			if tc.cold && artifact == modelDownloadTestBuildID {
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}
				reconcileAndReload(t, r, child)
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
				require.EqualValues(t, 2, group.Spec.Replicas)
				require.True(t, getTestPipelineRequest(t, ctx, r, child.Namespace, tail.Name).DeletionTimestamp.IsZero())
				require.True(t, getTestPipelineRequest(t, ctx, r, child.Namespace, first.Name).DeletionTimestamp.IsZero())
				r.modelRegistry = registry
			}
			baseClient := r.Client.(client.WithWatch)
			r.Client = withoutCachedIdentity(baseClient)
			if tc.cold && artifact == checkpointTestKey {
				for _, failure := range []string{"timeout", "foreign", "rotated"} {
					r.apiReader = interceptor.NewClient(baseClient, interceptor.Funcs{Get: func(ctx context.Context, cl client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
						if failure == "timeout" {
							return context.DeadlineExceeded
						}
						if err := cl.Get(ctx, key, obj, opts...); err != nil {
							return err
						}
						secret := obj.(*corev1.Secret)
						if failure == "foreign" {
							secret.OwnerReferences = nil
						} else {
							replacement, err := newClientIdentitySecret(secret.Namespace, secret.Name)
							require.NoError(t, err)
							secret.Data = replacement.Data
						}
						return nil
					}})
					result := reconcileAndReload(t, r, child)
					ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
					switch failure {
					case "timeout":
						require.Contains(t, ready.Message, context.DeadlineExceeded.Error())
					case "foreign":
						require.Contains(t, ready.Message, "not controlled")
					default:
						require.Equal(t, v1alpha1.LPXReadyReasonPending, ready.Reason)
					}
					require.Positive(t, result.RequeueAfter)
					require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
					require.EqualValues(t, 2, group.Spec.Replicas)
					liveTail := getTestPipelineRequest(t, ctx, r, child.Namespace, tail.Name)
					require.Equal(t, tail.UID, liveTail.UID)
					require.True(t, liveTail.DeletionTimestamp.IsZero())
				}
				r.apiReader = baseClient
			}
			reconcileAndReload(t, r, child)
			r.Client = baseClient
			require.EqualValues(t, 2, child.Status.Components["lpx"].Replicas)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
			require.EqualValues(t, 1, group.Spec.Replicas)
			group.Status.Replicas, group.Status.UpdatedReplicas, group.Status.AvailableReplicas = 1, 1, 1
			group.Status.ScheduledReplicas = 1
			group.Status.ObservedGeneration = new(group.Generation)
			require.NoError(t, r.Update(ctx, group))
			reconcileAndReload(t, r, child)
			require.EqualValues(t, 1, child.Status.Components["lpx"].Replicas)
			require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "finish deletion")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(tail), tail))
			require.NotNil(t, tail.DeletionTimestamp)
			r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}
			result, err := r.Reconcile(ctx, req)
			if tc.cold && artifact == modelDownloadTestBuildID {
				require.NoError(t, err)
				require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
			} else {
				require.ErrorContains(t, err, "manifest unavailable")
				require.Zero(t, result)
			}
			require.NoError(t, r.Get(ctx, req.NamespacedName, child))
			ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, ready.Reason)
			require.Contains(t, ready.Message, "finish deletion")
			tail.Finalizers = nil
			require.NoError(t, r.Update(ctx, tail))
			r.modelRegistry = registry
			dgd.GetComponentByName("lpx").Replicas = new(int32(2))
			if tc.external {
				dgd.GetComponentByName("lpx").Replicas = nil
				group.Spec.Replicas = 2
				group.Generation++
				require.NoError(t, r.Update(ctx, group))
			}
			updateTestDGD(t, r, child, dgd)
			result = reconcileAndReload(t, r, child)
			if tc.cold {
				require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
			} else {
				require.Zero(t, result.RequeueAfter)
			}
			require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "before publishing")
			require.EqualValues(t, 1, child.Status.Components["lpx"].UpdatedReplicas)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
			if tc.external {
				require.EqualValues(t, 2, group.Spec.Replicas)
			} else {
				require.EqualValues(t, 1, group.Spec.Replicas)
			}
			requirePipelineRequestNotFound(t, ctx, r, child.Namespace, selected.requests[1].Name)
			if !tc.cold {
				r.downloads = newDownloadQueue(r.recorder)
				t.Cleanup(r.downloads.queue.ShutDown)
				reconcileAndReload(t, r, child)
			}
			processDownloads(t, r.downloads)
			reconcileAndReload(t, r, child)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
			require.EqualValues(t, 2, group.Spec.Replicas)
			reconcileAndReload(t, r, child)
			require.Equal(t, first.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, first.Name).UID)
			require.NotEqual(t, tail.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[1].Name).UID)
		})
	}
}

func TestLPXReconcileUsesOneInputSnapshot(t *testing.T) {
	for _, editDGD := range []bool{true, false} {
		name := "child metadata edit"
		if editDGD {
			name = "source scale-down"
		}
		t.Run(name, func(t *testing.T) {
			t.Log("Materialize Grove for two replicas before publishing scheduler intent")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.GetComponentByName("lpx").Replicas = new(int32(2))
			r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			findLPXTestPodCliqueSet(t, objects).Annotations = nil
			createLPXTestObjects(t, t.Context(), r.Client, objects...)

			t.Log("Persist the PCS update and re-reconcile before testing LPR publication")
			request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			require.Zero(t, result, "the PCS update drives the next reconcile")
			requests := &lpxv1alpha1.LPUPipelineRequestList{}
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, requests.Items)

			t.Log("Edit live input after the first LPR write without changing the reconcile snapshot")
			dgdReads, childReads, creates := 0, 0, 0
			wrapped := interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Get: func(ctx context.Context, delegated client.WithWatch, key client.ObjectKey, object client.Object, opts ...client.GetOption) error {
					switch object.(type) {
					case *v1beta1.DynamoGraphDeployment:
						dgdReads++
					case *v1alpha1.LPXGraphDeployment:
						childReads++
					}
					return delegated.Get(ctx, key, object, opts...)
				},
				Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
					if err := delegated.Create(ctx, object, opts...); err != nil {
						return err
					}
					if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
						creates++
						if creates == 1 {
							if editDGD {
								require.NoError(t, delegated.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
								dgd.GetComponentByName("lpx").Replicas = new(int32(1))
								dgd.Generation++
								return delegated.Update(ctx, dgd)
							}
							require.NoError(t, delegated.Get(ctx, client.ObjectKeyFromObject(child), child))
							metav1.SetMetaDataAnnotation(&child.ObjectMeta, "example.com/concurrent-edit", "changed")
							return delegated.Update(ctx, child)
						}
					}
					return nil
				},
			})
			r.Client = wrapped
			_, err = r.Reconcile(t.Context(), request)
			if editDGD {
				require.NoError(t, err)
			} else {
				require.True(t, apierrors.IsConflict(err), "status writes still reject a changed child: %v", err)
			}
			require.Equal(t, 1, dgdReads)
			require.Equal(t, 1, childReads)
			require.Equal(t, 2, creates, "both requests use the validated two-replica snapshot")
			retained := getTestPipelineRequest(t, t.Context(), r.Client, child.Namespace, selected.requests[0].Name)

			t.Log("A subsequent reconcile waits for the updated handoff before retiring any LPR")
			_, err = r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			require.NoError(t, r.List(t.Context(), requests))
			require.Len(t, requests.Items, 2)
			pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcsg), pcsg))
			require.Equal(t, int32(2), pcsg.Spec.Replicas, "an incomplete handoff must not scale Grove")
			require.NoError(t, r.Get(t.Context(), request.NamespacedName, child))
			if editDGD {
				require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)
				child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
				require.NoError(t, err)
				child.Generation++
				require.NoError(t, r.Update(t.Context(), child))
			}

			t.Log("Converge the new inputs without replacing the retained replica's request")
			_, err = r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcsg), pcsg))
			require.Equal(t, *dgd.GetComponentByName("lpx").Replicas, pcsg.Spec.Replicas)
			require.NoError(t, r.List(t.Context(), requests))
			require.Len(t, requests.Items, int(pcsg.Spec.Replicas))
			require.Equal(t, retained.UID, getTestPipelineRequest(t, t.Context(), r.Client, retained.Namespace, retained.Name).UID)
		})
	}
}

func TestLPXReconcileWaitsForMatchingDGDRevision(t *testing.T) {
	for _, dgdAhead := range []bool{true, false} {
		name := "child ahead"
		if dgdAhead {
			name = "source ahead"
		}
		t.Run(name, func(t *testing.T) {
			t.Log("Observe the source and child at different handoff revisions")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			child.Status.ObservedGeneration = child.Generation
			child.Status.Components = map[string]v1alpha1.LPXComponentStatus{"lpx": {ComponentReplicaStatus: v1beta1.ComponentReplicaStatus{Replicas: 1, UpdatedReplicas: 1, AvailableReplicas: new(int32(1))}}}
			r := newLPXTestReconciler(t, registry, child, dgd)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			dgd.GetComponentByName("lpx").Replicas = new(int32(2))
			dgd.Generation++
			if dgdAhead {
				require.NoError(t, r.Update(t.Context(), dgd))
			} else {
				var err error
				child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
				require.NoError(t, err)
				child.Generation++
				require.NoError(t, r.Update(t.Context(), child))
			}

			t.Log("Wait without failing or publishing any workload from mismatched inputs")
			request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			require.Zero(t, result, "source and child watches resume the handoff")
			require.NoError(t, r.Get(t.Context(), request.NamespacedName, child))
			row := child.Status.Components["lpx"]
			require.EqualValues(t, 1, row.Replicas)
			require.Equal(t, new(int32(1)), row.AvailableReplicas)
			require.Equal(t, dgdAhead, row.UpdatedReplicas == 1)
			require.Len(t, child.Status.Conditions, 1)
			observed := meta.FindStatusCondition(child.Status.Conditions, "Ready")
			require.NotNil(t, observed)
			require.Equal(t, metav1.ConditionFalse, observed.Status)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, observed.Reason)
			allPCS := &grovev1alpha1.PodCliqueSetList{}
			require.NoError(t, r.List(t.Context(), allPCS))
			require.Empty(t, allPCS.Items)
			requests := &lpxv1alpha1.LPUPipelineRequestList{}
			require.NoError(t, r.List(t.Context(), requests))
			require.Empty(t, requests.Items)

			t.Log("Resume publication when the matching source or child reaches the cache")
			if dgdAhead {
				child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
				require.NoError(t, err)
				child.Generation++
				require.NoError(t, r.Update(t.Context(), child))
				reconcileAndReload(t, r, child)
				require.Zero(t, child.Status.Components["lpx"].UpdatedReplicas)
			} else {
				require.NoError(t, r.Update(t.Context(), dgd))
			}
			_, err = r.Reconcile(t.Context(), request)
			require.NoError(t, err)
			require.NoError(t, r.List(t.Context(), allPCS))
			require.Len(t, allPCS.Items, 1)
		})
	}
}

func TestLPXRequestListFailureUsesControllerBackoff(t *testing.T) {
	t.Log("A request-list failure prevents deriving any active deadline")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, desired := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	createLPXTestObjects(t, t.Context(), r.Client, lpxMaterializedObjects(t, r, child, dgd, desired)...)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	readError := errors.New("temporary request observation failure")
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if _, requests := list.(*lpxv1alpha1.LPUPipelineRequestList); requests {
				return readError
			}
			return delegated.List(ctx, list, opts...)
		},
	})
	result, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorIs(t, err, readError)
	require.Zero(t, result)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	require.NotEqual(t, child.Generation, child.Status.ObservedGeneration)
	require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, "Ready").Message, readError.Error())
}

func TestLPXGroveDefaultedRollingUpdatePreservesPodCliqueSet(t *testing.T) {
	t.Log("Observe the rendered workload with Grove's admission-defaulted rolling update policy")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	r, desired := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, desired)
	pcs := findLPXTestPodCliqueSet(t, objects)
	hash, err := commoncontroller.GetSpecHash(pcs, commoncontroller.WithPreservedListOrder(true))
	require.NoError(t, err)
	metav1.SetMetaDataAnnotation(&pcs.ObjectMeta, commoncontroller.NvidiaAnnotationHashKey, hash)
	metav1.SetMetaDataAnnotation(&pcs.ObjectMeta, commoncontroller.NvidiaAnnotationGenerationKey, "1")
	require.Len(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs, 1)
	require.Nil(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate)
	rollingUpdate := &grovev1alpha1.RollingUpdateConfiguration{MaxUnavailable: new(int32(1))}
	pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate = rollingUpdate
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	pcsUID := pcs.UID
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}

	t.Log("Preserve the admitted PCS and publish its expected scheduler requests")
	result, err := r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.Zero(t, result)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
	require.Equal(t, pcsUID, pcs.UID)
	require.True(t, pcs.DeletionTimestamp.IsZero())
	require.Equal(t, rollingUpdate, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate)
	requests, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.NotEmpty(t, desired.requests)
	require.Len(t, requests, len(desired.requests))
	for _, expected := range desired.requests {
		require.Contains(t, requests, expected.Name)
		current := requests[expected.Name]
		require.Equal(t, expected.Spec, current.Spec)
		require.True(t, metav1.IsControlledBy(current, pcs))
	}

	t.Log("Repeated reconciliation retains both the defaulted PCS and its published requests")
	result, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.Zero(t, result)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
	require.Equal(t, pcsUID, pcs.UID)
	require.True(t, pcs.DeletionTimestamp.IsZero())
	require.Equal(t, rollingUpdate, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate)
	retained, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Equal(t, requests, retained)
}

func TestLPXCorrectsTopLevelReplicaDrift(t *testing.T) {
	t.Log("Materialize an extra PCS ordinal after the top-level replica count drifts to two")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	r, desired := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, desired)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pcs.Spec.Replicas = 2
	pcs.Generation++
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, desired.workload.ScalingGroup())
	extraGroup := pcsg.DeepCopy()
	extraGroup.Name = grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 1}, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Name)
	extraGroup.UID = types.UID(extraGroup.Name + "-uid")
	extraGroup.Labels[grovecommon.LabelPodCliqueSetReplicaIndex] = "1"
	servingName := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: 0}, desired.workload.ServingTemplate())
	extraClique := getResource[*grovev1alpha1.PodClique](t, objects, servingName).DeepCopy()
	extraClique.Name = grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: extraGroup.Name, Replica: 0}, desired.workload.ServingTemplate())
	extraClique.UID = types.UID(extraClique.Name + "-uid")
	extraClique.Labels[grovecommon.LabelPodCliqueSetReplicaIndex] = "1"
	extraClique.Labels[grovecommon.LabelPodCliqueScalingGroup] = extraGroup.Name
	extraClique.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(extraGroup, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueScalingGroup"))}
	objects = append(objects, extraGroup, extraClique)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(extraClique), extraClique))

	t.Log("Ignore extra PCS ordinals so normal synchronization can restore one top-level replica")
	result, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.Zero(t, result)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
	require.EqualValues(t, 1, pcs.Spec.Replicas)
	observed := &grovev1alpha1.PodClique{}
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(extraClique), observed))
	require.Equal(t, extraClique, observed, "Grove owns cleanup of the extra ordinal")
}

func TestLPXReconcileRejectsForeignPodClique(t *testing.T) {
	t.Log("Materialize a workload whose workers need scaling")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	dgd.GetComponentByName("lpx").ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
	r, desired := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, desired)
	worker := getResource[*grovev1alpha1.PodClique](t, objects, desired.workload.ConductorCliqueName(0))
	worker.OwnerReferences[0].UID = "foreign"
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	writes := 0
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
			if subresource == "scale" {
				writes++
				return errors.New("unexpected capacity write")
			}
			return delegated.SubResource(subresource).Update(ctx, object, opts...)
		},
		Create: func(context.Context, client.WithWatch, client.Object, ...client.CreateOption) error {
			writes++
			return errors.New("unexpected resource publication")
		},
	})

	t.Log("Reject foreign cliques before scaling or publishing requests")
	_, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "is not controlled by")
	require.Zero(t, writes)
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	condition := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.NotNil(t, condition)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, condition.Reason)
}

func TestLPXScalingWaitsForObservedCapacity(t *testing.T) {
	for _, tc := range []struct {
		name             string
		groupReplicas    int32
		wantGroupUpdates int
	}{
		{name: "group scale down", groupReplicas: 9, wantGroupUpdates: 1},
		{name: "group scale up", groupReplicas: 1, wantGroupUpdates: 1},
		{name: "clique scale", groupReplicas: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Observe a hybrid workload with group or clique capacity still to apply")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
			dgd.GetComponentByName("lpx").Replicas = new(int32(2))
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
			pcsg.Spec.Replicas = tc.groupReplicas
			markLPXTestObjectsReady(objects)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			pcs := findLPXTestPodCliqueSet(t, objects)
			publishBoundLPXForTest(t, r, child, selected, pcs)

			t.Log("Request three Cyborg replicas while the PCS template and live cliques still have one")
			dgd.GetComponentByName("lpx").ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
			updateTestDGD(t, r, child, dgd)
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			cachedPclqs := &grovev1alpha1.PodCliqueList{}
			require.NoError(t, r.List(ctx, cachedPclqs, client.InNamespace(pcs.Namespace), client.MatchingLabels{grovecommon.LabelPartOfKey: pcs.Name}))
			cacheStale := true
			groupUpdates, cliqueUpdates, cliqueLists := 0, 0, 0
			base := r.Client.(client.WithWatch)
			r.Client = interceptor.NewClient(base, interceptor.Funcs{
				Get: func(ctx context.Context, delegated client.WithWatch, key client.ObjectKey, object client.Object, opts ...client.GetOption) error {
					if _, ok := object.(*grovev1alpha1.PodClique); ok {
						t.Fatal("PodCliques must be listed once at the observation boundary")
					}
					return delegated.Get(ctx, key, object, opts...)
				},
				List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if observed, ok := list.(*grovev1alpha1.PodCliqueList); ok {
						cliqueLists++
						options := (&client.ListOptions{}).ApplyOptions(opts)
						require.Equal(t, pcs.Namespace, options.Namespace)
						require.Equal(t, grovecommon.LabelPartOfKey+"="+pcs.Name+","+grovecommon.LabelPodCliqueSetReplicaIndex+"=0", options.LabelSelector.String())
						if cacheStale {
							*observed = *cachedPclqs.DeepCopy()
							return nil
						}
					}
					return delegated.List(ctx, list, opts...)
				},
				SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
					if subresource == "scale" {
						switch object.(type) {
						case *grovev1alpha1.PodCliqueScalingGroup:
							groupUpdates++
						case *grovev1alpha1.PodClique:
							cliqueUpdates++
						}
					}
					return delegated.SubResource(subresource).Update(ctx, object, opts...)
				},
				Patch: func(ctx context.Context, delegated client.WithWatch, object client.Object, patch client.Patch, opts ...client.PatchOption) error {
					switch object.(type) {
					case *grovev1alpha1.PodCliqueScalingGroup, *grovev1alpha1.PodClique:
						t.Fatal("capacity writes must use the scale subresource")
					}
					return delegated.Patch(ctx, object, patch, opts...)
				},
			})

			t.Log("Persist the PCS worker template before scaling existing cliques")
			cliqueLists = 0
			result, err := r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result, "PCS observations resume reconciliation through watches")
			require.Zero(t, cliqueUpdates)
			require.Equal(t, 1, cliqueLists)
			require.NoError(t, base.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			cyborgIndex := slices.IndexFunc(pcs.Spec.Template.Cliques, func(clique *grovev1alpha1.PodCliqueTemplateSpec) bool {
				return clique.Name == selected.workload.ConductorTemplate()
			})
			require.NotEqual(t, -1, cyborgIndex)
			require.EqualValues(t, 3, pcs.Spec.Template.Cliques[cyborgIndex].Spec.Replicas)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
			if tc.groupReplicas != 2 {
				t.Log("Apply group scale-up or scale-down only after observing the updated PCS")
				_, err = r.Reconcile(ctx, key)
				require.NoError(t, err)
				require.Equal(t, 1, groupUpdates)
				require.Zero(t, cliqueUpdates)
			}

			t.Log("Scaling the workers stops reconciliation before the cached ready 1/1 state can be reported")
			cliqueLists = 0
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result, "capacity observations resume reconciliation through watches")
			require.Equal(t, 1, cliqueLists)
			require.Equal(t, tc.wantGroupUpdates, groupUpdates)
			require.Equal(t, 2, cliqueUpdates)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))

			t.Log("Once the cache observes capacity, wait for the new pods without repeating writes")
			cacheStale = false
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Equal(t, tc.wantGroupUpdates, groupUpdates)
			require.Equal(t, 2, cliqueUpdates)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
			require.Equal(t, new(int32(0)), child.Status.Components["lpx"].AvailableReplicas)

			t.Log("Report readiness only after Grove observes the new generation and all requested replicas")
			require.NoError(t, base.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
			pcsg.Status.ObservedGeneration = new(pcsg.Generation)
			pcsg.Status.Replicas, pcsg.Status.UpdatedReplicas = 2, 2
			pcsg.Status.AvailableReplicas, pcsg.Status.ScheduledReplicas = 2, 2
			require.NoError(t, base.Update(ctx, pcsg))
			liveCliques := &grovev1alpha1.PodCliqueList{}
			require.NoError(t, base.List(ctx, liveCliques))
			for i := range liveCliques.Items {
				clique := &liveCliques.Items[i]
				clique.Status.ObservedGeneration = new(clique.Generation)
				clique.Status.Replicas, clique.Status.UpdatedReplicas = clique.Spec.Replicas, clique.Spec.Replicas
				clique.Status.ReadyReplicas, clique.Status.ScheduledReplicas = clique.Spec.Replicas, clique.Spec.Replicas
				require.NoError(t, base.Update(ctx, clique))
			}
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
		})
	}
}

func TestLPXScaleDownUpdatesGroveBeforeDeletingStaleRequest(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)

	stale := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name)
	stale.Finalizers = []string{"scheduling.lpu.nvidia.com/plan-protection"}
	require.NoError(t, r.Update(ctx, stale))

	liveDGD := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), liveDGD))
	liveDGD.GetComponentByName("lpx").Replicas = new(int32(1))
	liveDGD.Generation++
	require.NoError(t, r.Update(ctx, liveDGD))
	liveChild := &v1alpha1.LPXGraphDeployment{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), liveChild))
	liveChild.Generation++
	var err error
	liveChild.Spec.InputRevision, err = dynamo.LPXInputRevision(liveDGD, "")
	require.NoError(t, err)
	require.NoError(t, r.Update(ctx, liveChild))

	t.Log("A missing PCSG observation blocks scale-in without deleting existing requests")
	base := r.Client
	r.Client = interceptor.NewClient(base.(client.WithWatch), interceptor.Funcs{
		List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if pcsgs, ok := list.(*grovev1alpha1.PodCliqueScalingGroupList); ok {
				pcsgs.Items = nil
				return nil
			}
			return delegated.List(ctx, list, opts...)
		},
	})
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	result, err := r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Zero(t, result, "the PCSG watch resumes scale-in")
	require.Equal(t, stale, getTestPipelineRequest(t, ctx, r.Client, stale.Namespace, stale.Name))
	r.Client = base

	t.Log("Persist the lower Grove scale before request retirement can block reconciliation")
	result, err = r.Reconcile(ctx, request)
	require.NoError(t, err)
	require.Zero(t, result, "request deletion progresses through watches")
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, pcsg))
	require.Equal(t, int32(1), pcsg.Spec.Replicas)
	t.Log("Let request finalization proceed asynchronously after the lower scale is persisted")
	stale = getTestPipelineRequest(t, ctx, r.Client, stale.Namespace, stale.Name)
	require.False(t, stale.DeletionTimestamp.IsZero())
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.Equal(t, int32(1), pcsg.Spec.Replicas)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(findLPXTestPodCliqueSet(t, objects)), &grovev1alpha1.PodCliqueSet{}))

	t.Log("Reverse the scale-down while the old request still protects its pods")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), liveDGD))
	liveDGD.GetComponentByName("lpx").Replicas = new(int32(2))
	liveDGD.Generation++
	require.NoError(t, r.Update(ctx, liveDGD))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), liveChild))
	liveChild.Generation++
	liveChild.Spec.InputRevision, err = dynamo.LPXInputRevision(liveDGD, "")
	require.NoError(t, err)
	require.NoError(t, r.Update(ctx, liveChild))
	for range 2 {
		result, err = r.Reconcile(ctx, request)
		require.NoError(t, err)
		require.Zero(t, result, "terminating current names stop scale-out without polling")
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
		require.Equal(t, int32(1), pcsg.Spec.Replicas, "Grove must not recreate pods protected by the retiring request")
	}

	t.Log("Allow scale-up and a fresh request once the scheduler finishes cleanup")
	stale = getTestPipelineRequest(t, ctx, r.Client, stale.Namespace, stale.Name)
	retiredUID := stale.UID
	stale.Finalizers = nil
	require.NoError(t, r.Update(ctx, stale))
	for range 4 {
		_, err = r.Reconcile(ctx, request)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
	require.Equal(t, int32(2), pcsg.Spec.Replicas)
	replacement := getTestPipelineRequest(t, ctx, r.Client, stale.Namespace, stale.Name)
	require.NotEqual(t, retiredUID, replacement.UID)
	require.True(t, replacement.DeletionTimestamp.IsZero())
}

func TestLPXStartupScalesMinimumSeedBeforePublishingRequests(t *testing.T) {
	for _, tc := range []struct {
		name             string
		native, coherent bool
		minimum          *int32
	}{
		{name: "default minimum"},
		{name: "explicit minimum", minimum: new(int32(2))},
		{name: "provider-native minimum", minimum: new(int32(2)), native: true},
		{name: "Coherent startup", coherent: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Start without Grove resources and create the owned PCS at its immutable minimum")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			component := dgd.GetComponentByName("lpx")
			component.Replicas, component.MinAvailable = new(int32(3)), tc.minimum
			if tc.native {
				component.MinAvailable = nil
				component.ProviderOverride = &v1beta1.ProviderOverride{APIVersion: "grove.io/v1alpha1", Target: "PodCliqueScalingGroupConfig", Value: apiextensionsv1.JSON{Raw: []byte(`{"minAvailable":2,"rollingUpdate":{"maxUnavailable":3}}`)}}
			}
			if tc.coherent {
				if dgd.Annotations == nil {
					dgd.Annotations = make(map[string]string)
				}
				dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = string(grovev1alpha1.CoherentStrategy)
			}
			r := newLPXTestReconciler(t, registry, child, dgd)
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Zero(t, result, "Grove watches resume reconciliation")
			pcs, err := getPodCliqueSet(t.Context(), r.Client, child)
			require.NoError(t, err)
			require.NotNil(t, pcs)
			require.True(t, metav1.IsControlledBy(pcs, child))
			if tc.coherent {
				require.Equal(t, grovev1alpha1.CoherentStrategy, pcs.Spec.UpdateStrategy.Type)
			} else {
				require.Nil(t, pcs.Spec.UpdateStrategy, "minimum availability does not opt into Coherent")
			}
			seed := ptr.Deref(tc.minimum, 1)
			groupTemplate := pcs.Spec.Template.PodCliqueScalingGroupConfigs[0]
			require.Equal(t, seed, *groupTemplate.Replicas)
			if tc.native {
				require.Equal(t, int32(3), *groupTemplate.RollingUpdate.MaxUnavailable, "the budget may exceed the immutable seed")
			}

			t.Log("Wait without publishing requests while Grove has not created its scaling group")
			result, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Zero(t, result)
			requests, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Empty(t, requests)

			t.Log("Observe Grove's group initialized from the PCS template")
			pcsg := &grovev1alpha1.PodCliqueScalingGroup{
				Name:            grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 0}, groupTemplate.Name),
				Namespace:       pcs.Namespace,
				Labels:          map[string]string{grovecommon.LabelPartOfKey: pcs.Name},
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(pcs, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueSet"))},
				Spec:            grovev1alpha1.PodCliqueScalingGroupSpec{Replicas: seed},
			}
			require.NoError(t, r.Create(t.Context(), pcsg))

			t.Log("Observe the minimum group before Grove acknowledges the initial configuration")
			require.Nil(t, pcs.Status.ObservedGeneration)
			if tc.coherent {
				t.Log("Coherent waits for initial configuration acknowledgement, preserving the unready seed")
				for range 2 {
					result, err = r.Reconcile(t.Context(), key)
					require.NoError(t, err)
					require.Zero(t, result)
				}
				require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcsg), pcsg))
				require.Equal(t, seed, pcsg.Spec.Replicas)
				requests, err = r.getPipelineRequests(t.Context(), pcs)
				require.NoError(t, err)
				require.Empty(t, requests)

				t.Log("Grove acknowledges the initial configuration before any scheduler request or ready replica")
				require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
				pcs.Status.ObservedGeneration = new(pcs.Generation)
				require.Nil(t, pcs.Status.UpdateProgress, "initial deployment has no rollout to complete")
				require.Zero(t, pcsg.Status.AvailableReplicas)
				require.NoError(t, r.Update(t.Context(), pcs))
			}

			t.Log("Publish requests in ordinal order only after live capacity reaches the explicit desired count")
			var published []int64
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
					if request, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
						require.NoError(t, delegated.Get(ctx, client.ObjectKeyFromObject(pcsg), pcsg))
						require.Equal(t, int32(3), pcsg.Spec.Replicas)
						require.True(t, metav1.IsControlledBy(request, pcs))
						require.True(t, ptr.Deref(metav1.GetControllerOf(request).BlockOwnerDeletion, false))
						published = append(published, request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex)
					}
					return delegated.Create(ctx, object, opts...)
				},
			})
			result, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Zero(t, result, "the PCSG watch resumes reconciliation")
			require.Empty(t, published, "the scale response cannot be used as a complete PCSG observation")

			t.Log("Publish after Grove materializes the complete cliques at the observed capacity")
			selected := resolveLPXTestWorkload(t, r, t.Context(), child, dgd)
			for _, object := range materializeLPXTestPCS(t, child, pcs.DeepCopy(), map[string]int32{selected.workload.ScalingGroup(): selected.replicas}) {
				if clique, ok := object.(*grovev1alpha1.PodClique); ok {
					clique.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(pcsg, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueScalingGroup"))}
					require.NoError(t, r.Create(t.Context(), clique))
				}
			}
			_, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Equal(t, []int64{0, 1, 2}, published)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
			require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)

			t.Log("A later observation neither recreates requests nor copies live replicas into the template")
			_, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Equal(t, []int64{0, 1, 2}, published)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
			require.Equal(t, seed, *pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Replicas)
		})
	}
}

func TestLPXTerminatingGroveResourcesBlockPublication(t *testing.T) {
	t.Log("Publish a workload whose PCS and scaling group are both terminating")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := observedLPXTestPodCliqueSet(t, ctx, r, child, selected)
	pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
	pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now().Add(-time.Hour), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, pending))
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, pcsg))
	for _, object := range []client.Object{pcs, pcsg} {
		object.SetFinalizers([]string{"example.com/cleanup"})
		require.NoError(t, r.Update(ctx, object))
		require.NoError(t, r.Delete(ctx, object))
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.False(t, pcs.DeletionTimestamp.IsZero())

	t.Log("Let the publication fence report retirement before attempting scale")
	result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)
	require.Zero(t, result, "PCS deletion is observed through its watch")

	t.Log("Whole-workload retirement does not expire or delete surviving requests")
	for range 2 {
		_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
		require.NoError(t, err)
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
		require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)
		require.Nil(t, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
		require.True(t, getTestPipelineRequest(t, ctx, r.Client, pending.Namespace, pending.Name).DeletionTimestamp.IsZero())
	}
}

// isDryRunCreate reports a create that the API server validates and does not store.
func isDryRunCreate(opts []client.CreateOption) bool {
	options := &client.CreateOptions{}
	options.ApplyOptions(opts)
	return len(options.DryRun) > 0
}

func reconcileAndReload(t *testing.T, r *graphReconciler, child *v1alpha1.LPXGraphDeployment) ctrl.Result {
	t.Helper()
	key := client.ObjectKeyFromObject(child)
	result, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: key})
	require.NoError(t, err)
	require.NoError(t, r.Get(t.Context(), key, child))
	return result
}

// updateTestDGD emulates the DGD controller publishing a new child revision.
func updateTestDGD(t *testing.T, r *graphReconciler, child *v1alpha1.LPXGraphDeployment, desired *v1beta1.DynamoGraphDeployment) {
	t.Helper()
	dgd := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(desired), dgd))
	dgd.Spec = *desired.Spec.DeepCopy()
	dgd.Annotations = desired.DeepCopy().Annotations
	dgd.Generation++
	require.NoError(t, r.Update(t.Context(), dgd))
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
	child.Generation++
	var err error
	child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, child.Annotations[dynamo.LPXRestartAnnotation])
	require.NoError(t, err)
	require.NoError(t, r.Update(t.Context(), child))
}

func publishBoundLPXForTest(t *testing.T, r *graphReconciler, child *v1alpha1.LPXGraphDeployment, selected *lpxTestWorkload, pcs *grovev1alpha1.PodCliqueSet) {
	t.Helper()
	ctx := t.Context()
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	for _, seed := range selected.requests {
		request := getTestPipelineRequest(t, ctx, r, child.Namespace, seed.Name)
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(ctx, request))
	}
}

func markLPXTestObjectsReady(objects []client.Object) {
	for _, object := range objects {
		switch live := object.(type) {
		case *grovev1alpha1.PodCliqueScalingGroup:
			live.Status.Replicas, live.Status.UpdatedReplicas = live.Spec.Replicas, live.Spec.Replicas
			live.Status.AvailableReplicas, live.Status.ScheduledReplicas = live.Spec.Replicas, live.Spec.Replicas
		case *grovev1alpha1.PodClique:
			live.Status.Replicas, live.Status.UpdatedReplicas = live.Spec.Replicas, live.Spec.Replicas
			live.Status.ReadyReplicas, live.Status.ScheduledReplicas = live.Spec.Replicas, live.Spec.Replicas
		}
	}
}

func TestLPXPartialManifestReadiness(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	writeLPXTestBuild(t, root, "old", []int{7, 8}, lpx.PipelineSingle)
	writeLPXTestBuild(t, root, "new", []int{9, 10}, lpx.PipelineSingle)
	dgd := loadTestDGD(t, lpx.PipelineSingle, filepath.Join(root, "old"))
	dgd.Spec.Components[0].Replicas = new(int32(2))
	other := dgd.Spec.Components[0].DeepCopy()
	other.ComponentName = "second"
	dgd.Spec.Components = append(dgd.Spec.Components, *other)
	child := newLPXTestDeployment(t, dgd)
	registry := newModelDownloadRegistry(t)
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(ctx, child, dgd)
	require.NoError(t, err)
	pcs, _, err := r.renderPodCliqueSet(ctx, child, dgd, workloads, nil)
	require.NoError(t, err)
	objects := materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 2, workloads[1].ScalingGroup(): 2})
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	for range 2 {
		reconcileAndReload(t, r, child)
	}
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 4)
	for _, request := range requests {
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
		require.NoError(t, r.Update(ctx, request))
	}
	for _, name := range []string{"lpx", "second"} {
		edited := dgd.DeepCopy()
		edited.GetComponentByName(name).LPX.BuildID = modelDownloadTestBuildID
		updateTestDGD(t, r, child, edited)
		reconcileAndReload(t, r, child)
		require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
		require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Components[name].Conditions, v1alpha1.LPXReadyCondition).Reason)
		for i := range edited.Spec.Components {
			component := &edited.Spec.Components[i]
			if component.ComponentName != name {
				component.LPX.BuildID = filepath.Join(root, "new")
			}
		}
		updateTestDGD(t, r, child, edited)
		reconcileAndReload(t, r, child)
		require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
		require.Len(t, child.Status.Components, 2)
		for _, component := range child.Status.Components {
			require.Equal(t, new(int32(2)), component.AvailableReplicas)
		}
	}
	t.Log("A former serving component must wait to join the shared group as a draft")
	oldGroup := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: lpxTestWorkloadByName(t, workloads, "second").ScalingGroup()}, oldGroup))
	oldGroup.Status.AvailableReplicas = 0
	require.NoError(t, r.Update(ctx, oldGroup))
	dgd.GetComponentByName("lpx").Replicas = new(int32(1))
	dgd.GetComponentByName("second").Roles[0].PodTemplate.Spec.InitContainers = nil
	dgd.GetComponentByName("second").LPX.BuildID = modelDownloadTestBuildID
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.EqualValues(t, 2, child.Status.Components["second"].Replicas)
	require.Equal(t, new(int32(0)), child.Status.Components["second"].AvailableReplicas)
	require.Equal(t, metav1.ConditionUnknown, meta.FindStatusCondition(child.Status.Components["second"].Conditions, v1alpha1.LPXReadyCondition).Status)
}

func TestLPXTemplateChangeDuringDownload(t *testing.T) {
	for _, change := range []string{"policy", "image", "restart", "priority", "authored restart", "equal restart", "graph restart", "legacy restart"} {
		t.Run(change, func(t *testing.T) {
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			if change == "graph restart" || change == "legacy restart" {
				dgd.Spec.Annotations = map[string]string{consts.RestartAnnotation: "manual", dynamo.LPXRestartAnnotation: "authored"}
				if change == "legacy restart" {
					child.Annotations = map[string]string{dynamo.LPXRestartAnnotation: "manual"}
				}
			}
			if change == "authored restart" || change == "equal restart" {
				dgd.Spec.Components[0].Roles[0].PodTemplate.Annotations = map[string]string{consts.RestartAnnotation: "manual"}
			}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			markLPXTestObjectsReady(objects)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			pcs := findLPXTestPodCliqueSet(t, objects)
			publishBoundLPXForTest(t, r, child, selected, pcs)
			reconcileAndReload(t, r, child)
			switch change {
			case "graph restart", "legacy restart":
				require.Equal(t, "authored", pcs.Spec.Template.Cliques[0].Annotations[dynamo.LPXRestartAnnotation])
				require.Equal(t, "manual", pcs.Spec.Template.Cliques[0].Annotations[consts.RestartAnnotation])
				require.NotContains(t, pcs.Spec.Template.Cliques[0].Annotations, dynamo.LPXRestartRevisionAnnotation)
			case "equal restart":
				require.Equal(t, "manual", pcs.Spec.Template.Cliques[0].Annotations[consts.RestartAnnotation])
				child.Annotations = map[string]string{dynamo.LPXRestartAnnotation: "manual", dynamo.LPXRestartRevisionAnnotation: dynamo.NewLPXRestartRevision("manual")}
				require.NoError(t, r.Update(ctx, child))
			case "restart":
				child.Annotations = map[string]string{dynamo.LPXRestartAnnotation: "2026-11-15T12:00:00Z"}
				require.NoError(t, r.Update(ctx, child))
			case "priority":
				dgd.Spec.PriorityClassName = "high"
			case "image":
				dgd.Spec.Components[0].Roles[0].PodTemplate.Spec.Containers[0].Image = "runtime:next"
			case "policy":
				dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(60))}
			}
			updateTestDGD(t, r, child, dgd)
			cold := &fakeModelDownloadRegistry{ModelRegistry: &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/refresh"}}
			r.modelRegistry = cold
			reconcileAndReload(t, r, child)
			status := child.Status.Components["lpx"]
			if change == "policy" || change == "graph restart" || change == "legacy restart" || change == "authored restart" {
				require.EqualValues(t, 1, status.UpdatedReplicas)
			} else {
				require.Zero(t, status.UpdatedReplicas)
			}
			if change == "policy" {
				require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(status.Conditions, v1alpha1.LPXReadyCondition).Reason)
			}
			cold.ModelRegistry = registry
			reconcileAndReload(t, r, child)
			if change == "policy" || change == "graph restart" || change == "legacy restart" || change == "authored restart" {
				require.True(t, meta.IsStatusConditionTrue(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
				return
			}
			for range 2 {
				status := child.Status.Components["lpx"]
				require.Equal(t, new(int32(1)), status.AvailableReplicas)
				require.Zero(t, status.UpdatedReplicas)
				require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(status.Conditions, v1alpha1.LPXReadyCondition).Reason)
				r.modelRegistry = registry
				reconcileAndReload(t, r, child)
			}
			if change == "equal restart" {
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
				require.NotEmpty(t, dynamo.LPXRestartRevision(child.Annotations))
				require.Equal(t, dynamo.LPXRestartRevision(child.Annotations), pcs.Spec.Template.Cliques[0].Annotations[dynamo.LPXRestartRevisionAnnotation])
				rv := pcs.ResourceVersion
				reconcileAndReload(t, r, child)
				require.EqualValues(t, 1, child.Status.Components["lpx"].UpdatedReplicas)
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
				require.Equal(t, rv, pcs.ResourceVersion)
				for _, template := range pcs.Spec.Template.Cliques {
					delete(template.Annotations, dynamo.LPXRestartRevisionAnnotation)
				}
				require.NoError(t, r.Update(ctx, pcs))
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
				dgd.Status.Restart = &v1beta1.RestartStatus{ObservedID: "manual", Phase: v1beta1.RestartPhaseCompleted}
				require.NoError(t, r.Status().Update(ctx, dgd))
				for range 2 {
					reconcileAndReload(t, r, child)
					require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
					require.NotContains(t, pcs.Spec.Template.Cliques[0].Annotations, dynamo.LPXRestartRevisionAnnotation)
				}
				dgd.Status.Restart.Phase = v1beta1.RestartPhaseRestarting
				require.NoError(t, r.Status().Update(ctx, dgd))
				child.Annotations[dynamo.LPXRestartRevisionAnnotation] = dynamo.NewLPXRestartRevision("manual")
				child.Generation++
				require.NoError(t, r.Update(ctx, child))
				reconcileAndReload(t, r, child)
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
				require.Equal(t, dynamo.LPXRestartRevision(child.Annotations), pcs.Spec.Template.Cliques[0].Annotations[dynamo.LPXRestartRevisionAnnotation])
			}
		})
	}
}

func TestLPXPartialRegistryChange(t *testing.T) {
	for _, missing := range []string{"draft-build", "target-build"} {
		t.Run(missing, func(t *testing.T) {
			ctx := t.Context()
			child, dgd, registry := newLPXSpecDecodeTestDGD(t)
			dgd.GetComponentByName("lpx").Replicas = nil
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			markLPXTestObjectsReady(objects)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			pcs := findLPXTestPodCliqueSet(t, objects)
			publishBoundLPXForTest(t, r, child, selected, pcs)
			reconcileAndReload(t, r, child)
			require.True(t, workloadApplied(child))
			if missing == "draft-build" {
				invalid := t.TempDir()
				writeLPXTestBuild(t, invalid, "target-build", []int{9, 10}, lpx.PipelineSingle)
				writeLPXTestBuild(t, invalid, "draft-build", []int{7, 8}, lpx.PipelineHybrid)
				replacement, err := lpx.NewModelRegistry(invalid, nil)
				require.NoError(t, err)
				r.modelRegistry = replacement
				_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
				require.ErrorContains(t, err, "LPU-only")
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
				for _, name := range []string{"draft", "lpx"} {
					require.Zero(t, child.Status.Components[name].UpdatedReplicas)
				}
				require.Equal(t, new(int32(1)), child.Status.Components["lpx"].AvailableReplicas)
			}
			root := t.TempDir()
			readable, index := "target-build", 2
			if missing == "target-build" {
				readable, index = "draft-build", 0
			}
			observe := func(source lpx.ModelRegistry) *metav1.Condition {
				t.Helper()
				r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: source, id: missing, err: errors.New("offline")}
				_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
				require.ErrorContains(t, err, "offline")
				require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
				return meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
			}
			unresolved := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[2-index].Name)
			unresolved.Status = newTestPipelineRequest(child, pcs, unresolved.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
			unresolved.Status.Diagnostics = []lpxv1alpha1.StatusDiagnostic{{Detail: missing}}
			require.NoError(t, r.Update(ctx, unresolved))
			require.Contains(t, observe(registry).Message, missing)
			for _, name := range []string{"lpx", "draft"} {
				require.Contains(t, meta.FindStatusCondition(child.Status.Components[name].Conditions, v1alpha1.LPXReadyCondition).Message, missing)
			}
			unresolved.Status = newTestPipelineRequest(child, pcs, unresolved.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
			require.NoError(t, r.Update(ctx, unresolved))
			require.Equal(t, metav1.ConditionTrue, observe(registry).Status)
			for _, name := range []string{"lpx", "draft"} {
				require.True(t, meta.IsStatusConditionTrue(child.Status.Components[name].Conditions, v1alpha1.LPXReadyCondition))
			}
			writeLPXTestBuild(t, root, readable, []int{11, 12}, lpx.PipelineSingle)
			changed, err := lpx.NewModelRegistry(root, nil)
			require.NoError(t, err)

			for _, phase := range []lpxv1alpha1.RequestPhase{lpxv1alpha1.RequestPhaseBound, lpxv1alpha1.RequestPhaseUnsupported} {
				old := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[index].Name)
				old.Status = newTestPipelineRequest(child, pcs, old.Name, time.Now(), phase).Status
				require.NoError(t, r.Update(ctx, old))
				require.Equal(t, v1alpha1.LPXReadyReasonPending, observe(changed).Reason)
				require.Equal(t, new(int32(1)), child.Status.Components["lpx"].AvailableReplicas)
			}
			writeTestGraphBuild(t, root, missing, []byte("invalid"))
			r.modelRegistry = changed
			_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			require.Error(t, err)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
			for _, name := range []string{"lpx", "draft"} {
				require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Components[name].Conditions, v1alpha1.LPXReadyCondition).Reason)
			}
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			group.Spec.Replicas = 0
			markLPXTestObjectsReady([]client.Object{group})
			require.NoError(t, r.Update(ctx, group))
			for _, req := range selected.requests {
				require.NoError(t, r.Delete(ctx, getTestPipelineRequest(t, ctx, r, child.Namespace, req.Name)))
			}
			require.Equal(t, metav1.ConditionTrue, observe(registry).Status)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, observe(changed).Reason)
		})
	}
}

func TestLPXTargetPositionDuringDraftOutage(t *testing.T) {
	for _, count := range []*int32{nil, new(int32(3))} {
		ctx := t.Context()
		child, dgd, registry := newLPXSpecDecodeTestDGD(t)
		dgd.GetComponentByName("draft").Replicas = count
		r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
		objects := lpxMaterializedObjects(t, r, child, dgd, selected)
		pcs := findLPXTestPodCliqueSet(t, objects)
		markLPXTestObjectsReady(objects)
		createLPXTestObjects(t, ctx, r.Client, objects...)
		publishBoundLPXForTest(t, r, child, selected, pcs)
		target := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[ptr.Deref(count, 1)].Name)
		target.Status = newTestPipelineRequest(child, pcs, target.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
		require.NoError(t, r.Update(ctx, target))
		dgd.GetComponentByName("draft").LPX.BuildID = "draft-weights"
		updateTestDGD(t, r, child, dgd)
		cold := &fakeModelDownloadRegistry{distinct: true, ModelRegistry: &snapshotFailureRegistry{ModelRegistry: registry, id: "draft-weights", err: errors.New("offline")}, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/draft"}}
		r.modelRegistry = cold
		reconcileAndReload(t, r, child)
		require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "cannot support")
		dgd.GetComponentByName("draft").Replicas = new(int32(2))
		updateTestDGD(t, r, child, dgd)
		reconcileAndReload(t, r, child)
		for _, name := range []string{"lpx", "draft"} {
			require.Zero(t, child.Status.Components[name].UpdatedReplicas)
		}
		dgd.GetComponentByName("lpx").LPX.BuildID = "./draft-weights"
		updateTestDGD(t, r, child, dgd)
		cold.order = nil
		reconcileAndReload(t, r, child)
		require.Equal(t, []string{"snapshot"}, cold.order)
		require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	}
}

func TestLPXServingRoleChangesDuringDownload(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	dgd.GetComponentByName("lpx").Replicas = nil
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	group := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	pcs.Finalizers = []string{"test.nvidia.com/hold"}
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishBoundLPXForTest(t, r, child, selected, pcs)
	reconcileAndReload(t, r, child)
	before := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), before))
	checkSet := func() {
		t.Helper()
		live := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), live))
		require.Equal(t, before.UID, live.UID)
		require.Equal(t, before.Spec.Template, live.Spec.Template)
		require.True(t, live.DeletionTimestamp.IsZero())
	}
	draft := child.Status.Components["draft"].ComponentReplicaStatus
	require.EqualValues(t, 2, draft.Replicas)
	draft.UpdatedReplicas = 0
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))

	t.Log("Moving the target to a different Agent supersedes its old refusal")
	target := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[2].Name)
	target.Status = newTestPipelineRequest(child, pcs, target.Name, time.Now(), lpxv1alpha1.RequestPhaseUnsupported).Status
	require.NoError(t, r.Update(ctx, target))
	cold := &fakeModelDownloadRegistry{distinct: true, ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/build"}}
	r.modelRegistry = cold
	edited := dgd.DeepCopy()
	edited.GetComponentByName("draft").Replicas = new(int32(1))
	updateTestDGD(t, r, child, edited)
	reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, new(int32(1)), child.Status.Components["lpx"].AvailableReplicas)

	require.False(t, workloadApplied(child))
	cold.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("offline")}
	reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	checkSet()
	t.Log("A readable sibling retains its rejection at the same Agent position")
	for _, tc := range []struct {
		missing    string
		count      *int32
		rejected   int
		diagnostic string
	}{
		{"draft", nil, 2, ""}, {"draft", new(int32(3)), 2, ""}, {"draft", new(int32(2)), 2, "target rejected"}, {"lpx", new(int32(2)), 0, "draft rejected"},
	} {
		edited = dgd.DeepCopy()
		edited.GetComponentByName("draft").Replicas = tc.count
		edited.GetComponentByName(tc.missing).LPX.BuildID = "draft-weights"
		cold.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, id: "draft-weights", err: errors.New("unavailable")}
		for _, i := range []int{0, 2} {
			req := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[i].Name)
			phase := lpxv1alpha1.RequestPhaseBound
			if i == tc.rejected {
				phase = lpxv1alpha1.RequestPhaseUnsupported
			}
			req.Status = newTestPipelineRequest(child, pcs, req.Name, time.Now(), phase).Status
			req.Status.Diagnostics = []lpxv1alpha1.StatusDiagnostic{{Detail: []string{"draft rejected", "", "target rejected"}[i]}}
			require.NoError(t, r.Update(ctx, req))
		}
		updateTestDGD(t, r, child, edited)
		reconcileAndReload(t, r, child)
		for _, conditions := range [][]metav1.Condition{child.Status.Conditions, child.Status.Components["lpx"].Conditions} {
			ready := meta.FindStatusCondition(conditions, v1alpha1.LPXReadyCondition)
			if tc.diagnostic == "" {
				require.Equal(t, v1alpha1.LPXReadyReasonPending, ready.Reason)
			} else {
				require.Equal(t, v1alpha1.LPXReadyReasonFailed, ready.Reason)
				require.Contains(t, ready.Message, tc.diagnostic)
			}
		}
		checkSet()
	}
	t.Log("The promoted draft must wait for its own group")
	cold.ModelRegistry = registry
	split := dgd.DeepCopy()
	split.GetComponentByName("draft").Roles = dgd.GetComponentByName("lpx").DeepCopy().Roles
	split.GetComponentByName("draft").Replicas = nil
	split.GetComponentByName("lpx").Replicas = new(int32(1))
	for _, swap := range []bool{false, true} {
		edited = split.DeepCopy()
		if swap {
			edited.GetComponentByName("draft").Replicas = new(int32(1))
			edited.GetComponentByName("lpx").Replicas = new(int32(2))
			edited.GetComponentByName("lpx").Roles = dgd.GetComponentByName("draft").DeepCopy().Roles
		}
		updateTestDGD(t, r, child, edited)
		reconcileAndReload(t, r, child)
		require.Equal(t, draft, child.Status.Components["draft"].ComponentReplicaStatus)
		require.Equal(t, metav1.ConditionUnknown, meta.FindStatusCondition(child.Status.Components["draft"].Conditions, v1alpha1.LPXReadyCondition).Status)
		require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
		checkSet()
	}
	t.Log("Swapping builds with the roles keeps the original scheduler identities")
	serving, other := edited.GetComponentByName("draft"), edited.GetComponentByName("lpx")
	serving.LPX.BuildID, other.LPX.BuildID = other.LPX.BuildID, serving.LPX.BuildID
	updateTestDGD(t, r, child, edited)
	reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	checkSet()
	cold.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest unavailable")}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	group.Spec.Replicas = 0
	require.NoError(t, r.Update(ctx, group))
	released := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
	released.Status = nil
	require.NoError(t, r.Update(ctx, released))
	updateTestDGD(t, r, child, split)
	reconcileAndReload(t, r, child)
	require.Equal(t, target.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, target.Name).UID)
	require.Equal(t, released.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, released.Name).UID)
	checkSet()
	serving.Replicas = nil
	updateTestDGD(t, r, child, edited)
	reconcileAndReload(t, r, child)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(released), released)))
	updateTestDGD(t, r, child, split)
	cold.ModelRegistry = registry
	cold.ready = map[string]bool{}
	for _, component := range split.Spec.Components {
		u, err := cold.BuildURL(component.LPX.BuildID)
		require.NoError(t, err)
		cold.ready[u.String()] = true
	}
	processDownloads(t, r.downloads)
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.False(t, pcs.DeletionTimestamp.IsZero())
}

func TestLPXPromotedDraftReusesGroupName(t *testing.T) {
	ctx := t.Context()
	_, dgd, registry := newLPXSpecDecodeTestDGD(t)
	dgd.GetComponentByName("lpx").ComponentName = "a"
	dgd.GetComponentByName("draft").ComponentName = "lpx"
	child := newLPXTestDeployment(t, dgd)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishBoundLPXForTest(t, r, child, selected, findLPXTestPodCliqueSet(t, objects))

	t.Log("The new all-local workload uses the shared group name while the original target is unreadable")
	_, hybrid, builds := newLPXTestDGD(t, lpx.PipelineHybrid)
	promoted := hybrid.GetComponentByName("lpx")
	promoted.LPX.Experimental = &v1beta1.LPXExperimentalSpec{LocalPartitions: &v1beta1.LPXLocalPartitions{Mode: v1beta1.LPXLocalPartitionsModeAll}}
	*dgd.GetComponentByName("lpx") = *promoted
	dgd.GetComponentByName("a").LPX.BuildID = "unavailable"
	r.modelRegistry = &fakeModelDownloadRegistry{distinct: true, ModelRegistry: &snapshotFailureRegistry{ModelRegistry: builds, id: "unavailable", err: errors.New("unavailable")}, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/build"}}
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Equal(t, v1beta1.ComponentKindPodClique, child.Status.Components["lpx"].ComponentKind)
	require.EqualValues(t, 2, child.Status.Components["lpx"].Replicas)
	require.Equal(t, metav1.ConditionUnknown, meta.FindStatusCondition(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition).Status)
	current := child.Status.Components["a"]
	require.Equal(t, new(int32(1)), current.AvailableReplicas)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(current.Conditions, v1alpha1.LPXReadyCondition).Reason)
}

func TestSpecDecodeStatusCountsCompleteDraftInstances(t *testing.T) {
	t.Log("Materialize two draft instances and one target in their single shared scaling group")
	deployment, dgd, registry := newLPXSpecDecodeTestDGD(t)
	prepare, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), deployment, dgd)
	objects := lpxMaterializedObjects(t, prepare, deployment, dgd, selected)
	markLPXTestObjectsReady(objects)
	pcs := findLPXTestPodCliqueSet(t, objects)
	dgd.Status.Components = map[string]v1beta1.ComponentReplicaStatus{
		"draft": {RuntimeNamespace: "previous"}, "lpx": {RuntimeNamespace: "previous"},
	}

	t.Log("Observe each draft condition against an independent copy of the ready baseline")
	for _, scenario := range []string{"ready", "partial", "missing", "old revision", "unobserved", "updating", "absent request", "deleting request"} {
		t.Run(scenario, func(t *testing.T) {
			t.Log("Copy the observed cliques and select the first draft")
			pclqs := make(map[string]*grovev1alpha1.PodClique)
			for _, object := range objects {
				if pclq, ok := object.(*grovev1alpha1.PodClique); ok {
					pclqs[pclq.Name] = pclq.DeepCopy()
				}
			}
			firstDraft := pclqs[lpxTestAgentCliqueName(selected.workload, 0, 0)]
			require.Equal(t, "draft", firstDraft.Labels[consts.KubeLabelDynamoComponent])

			t.Log("Make only the first draft incomplete while retaining a fully ready second draft and target")
			switch scenario {
			case "updating":
				firstDraft.Status.UpdateProgress = &grovev1alpha1.PodCliqueUpdateProgress{}
			case "partial":
				firstDraft.Status.ReadyReplicas--
			case "old revision":
				firstDraft.Status.CurrentPodCliqueSetGenerationHash = new("old")
			case "unobserved":
				firstDraft.Status.ObservedGeneration = new(firstDraft.Generation - 1)
			}
			if scenario == "missing" {
				delete(pclqs, firstDraft.Name)
			}

			t.Log("Report logical draft counts and make both authored components await the complete pair")
			pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
			pcsgs := map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg}
			_, rendered := resolvePipelineRequests(deployment, nil, selected.workload, 1)
			requests := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
			for _, request := range rendered {
				requests[request.Name] = request
			}
			requestMissing := scenario == "absent request" || scenario == "deleting request"
			for name, request := range requests {
				if request.Spec.NodeLocal.AgentPodCliqueRef.Name == firstDraft.Name {
					switch scenario {
					case "absent request":
						delete(requests, name)
					case "deleting request":
						request.DeletionTimestamp = new(metav1.Now())
					}
				}
				request.UID = types.UID(request.Name)
				request.Status = newTestPipelineRequest(deployment, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
				request.Generation = *request.Status.ObservedGeneration
			}
			observed := deployment.DeepCopy()
			prepare.reconcileReadiness(t.Context(), observed, dgd, pcs, pcsgs, pclqs, appliedPipelineRequests(pcs, pcsgs, requests), nil, nil, nil, true)
			require.Len(t, observed.Status.Components, 2)
			draft, target := observed.Status.Components["draft"], observed.Status.Components["lpx"]
			wantNamespace := "previous"
			if scenario == "ready" || scenario == "partial" || requestMissing {
				wantNamespace = firstDraft.Labels[consts.KubeLabelDynamoNamespace] + "-" + firstDraft.Labels[consts.KubeLabelDynamoWorkerHash]
			}
			require.Equal(t, wantNamespace, draft.RuntimeNamespace)
			require.Equal(t, wantNamespace, target.RuntimeNamespace)
			require.Equal(t, v1beta1.ComponentKindPodClique, draft.ComponentKind)
			require.Len(t, draft.ComponentNames, 2)
			require.Equal(t, int32(1), target.Replicas)
			if scenario == "ready" || scenario == "updating" {
				require.True(t, meta.IsStatusConditionTrue(draft.Conditions, v1alpha1.LPXReadyCondition))
				require.True(t, meta.IsStatusConditionTrue(target.Conditions, v1alpha1.LPXReadyCondition))
				require.Equal(t, int32(2), draft.Replicas)
				require.Equal(t, int32(2), draft.UpdatedReplicas)
				if scenario == "updating" {
					require.Zero(t, target.UpdatedReplicas)
					completed := observed.DeepCopy()
					firstDraft.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
					prepare.reconcileReadiness(t.Context(), completed, dgd, pcs, pcsgs, pclqs, appliedPipelineRequests(pcs, pcsgs, requests), nil, nil, nil, true)
					require.EqualValues(t, 1, completed.Status.Components["lpx"].UpdatedReplicas)
					require.EqualValues(t, 2, completed.Status.Components["draft"].UpdatedReplicas)
					firstDraft.Status.UpdateProgress.UpdateEndedAt = nil
				}
				require.Equal(t, new(int32(2)), draft.ReadyReplicas)
				require.Equal(t, new(int32(2)), draft.ScheduledReplicas)
				require.Equal(t, new(int32(1)), target.AvailableReplicas)
				unaccepted := pcs.DeepCopy()
				unaccepted.Generation++
				for _, template := range unaccepted.Spec.Template.Cliques {
					template.Labels[consts.KubeLabelDynamoWorkerHash] = "next"
				}
				scaling := dgd.DeepCopy()
				scaling.Status.Components = nil
				pending := observed.DeepCopy()
				prepare.reconcileReadiness(t.Context(), pending, scaling, unaccepted, pcsgs, pclqs, appliedPipelineRequests(unaccepted, pcsgs, requests), nil, nil, nil, true)
				require.Equal(t, wantNamespace, pending.Status.Components["draft"].RuntimeNamespace)
				require.Equal(t, wantNamespace, pending.Status.Components["lpx"].RuntimeNamespace)
				scaling.GetComponentByName("lpx").Replicas = new(int32(1))
				zeroPCS := pcs.DeepCopy()
				for _, template := range zeroPCS.Spec.Template.Cliques {
					template.Labels[consts.KubeLabelDynamoWorkerHash] = "next"
				}
				zero := pcsg.DeepCopy()
				zero.Spec.Replicas, zero.Status.Replicas, zero.Status.UpdatedReplicas = 0, 0, 0
				pcsgs[zero.Name] = zero
				prepare.reconcileReadiness(t.Context(), pending, scaling, zeroPCS, pcsgs, nil, nil, nil, nil, nil, true)
				require.Equal(t, wantNamespace, pending.Status.Components["lpx"].RuntimeNamespace)
			} else {
				require.True(t, meta.IsStatusConditionFalse(draft.Conditions, v1alpha1.LPXReadyCondition))
				require.True(t, meta.IsStatusConditionFalse(target.Conditions, v1alpha1.LPXReadyCondition))
				wantReady := int32(1)
				if requestMissing {
					wantReady = 2
				}
				require.Equal(t, &wantReady, draft.ReadyReplicas)
				require.Equal(t, new(int32(0)), target.AvailableReplicas)
			}
		})
	}
}

func newLPXTestScheme(t testing.TB) *k8sruntime.Scheme {
	t.Helper()
	scheme := k8sruntime.NewScheme()
	for _, add := range []func(*k8sruntime.Scheme) error{
		corev1.AddToScheme, resourcev1.AddToScheme, v1alpha1.AddToScheme, v1beta1.AddToScheme,
		grovev1alpha1.AddToScheme, lpxv1alpha1.AddToScheme, apiextensionsv1.AddToScheme,
	} {
		require.NoError(t, add(scheme))
	}
	return scheme
}

type snapshotFailureRegistry struct {
	lpx.ModelRegistry
	id  string
	err error
}

func (r *snapshotFailureRegistry) AcquireBuild(ctx context.Context, id string) (*lpx.Build, error) {
	if r.id != "" && r.id != id {
		return r.ModelRegistry.AcquireBuild(ctx, id)
	}
	return nil, r.err
}

func TestSelectedLPXColdCacheDownloadsBeforeSnapshot(t *testing.T) {
	t.Log("Build a selected LPX deployment backed by an initially cold Model Express cache")
	child, dgd, baseRegistry := newLPXTestDGD(t, lpx.PipelineSingle)
	registry := &fakeModelDownloadRegistry{
		ModelRegistry: baseRegistry, ready: map[string]bool{"gs://test-bucket/build-v2": true},
		buildURL: &url.URL{
			Scheme: lpx.BuildSchemeGCS,
			Host:   "test-bucket",
			Path:   "/build-v2",
		},
	}
	reconciler := newLPXTestReconciler(t, registry, child, dgd)
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}

	t.Log("Check Model Express before acquiring the initial build snapshot")
	result, err := reconciler.Reconcile(t.Context(), request)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Empty(t, registry.calls)
	require.NoError(t, reconciler.Get(t.Context(), request.NamespacedName, child))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, "Ready"))
	require.NotNil(t, child.Status.ModelDownload)
	require.Empty(t, child.Status.ModelDownload.Builds)
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Empty(t, sets.Items)

	t.Log("Complete the download and reconcile the selected deployment again")
	processDownloads(t, reconciler.downloads)
	registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: baseRegistry, err: errors.New("transient read")}
	_, err = reconciler.Reconcile(t.Context(), request)
	require.ErrorContains(t, err, "transient read")
	registry.ModelRegistry = baseRegistry
	reconcileAndReload(t, reconciler, child)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, []string{"download", "snapshot", "snapshot"}, registry.order)
	require.NotNil(t, child.Status.ModelDownload)
	require.Equal(t, []string{registry.buildURL.String()}, child.Status.ModelDownload.Builds)
}

func TestLPXPublishedWorkloadCleanupAfterFailure(t *testing.T) {
	for _, test := range []struct {
		name          string
		snapshotError error
	}{
		{name: "unavailable snapshot", snapshotError: fmt.Errorf("%w: compiler contract could not be read", errors.New("build source unavailable"))},
		{name: "transient snapshot", snapshotError: errors.New("temporary object-store timeout")},
		{name: "render failure"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Publish a request backed by the rendered LPX workload")
			ctx := t.Context()
			deployment, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			reconciler, desired := newPreparedLPXTestReconciler(t, registry, ctx, deployment, dgd)
			createLPXTestObjects(t, ctx, reconciler.Client, lpxMaterializedObjects(t, reconciler, deployment, dgd, desired)...)
			condition := publishSelectedLPXForTest(t, ctx, reconciler, deployment, desired)
			require.NotNil(t, condition)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, condition.Reason)
			requestBefore := getTestPipelineRequest(t, ctx, reconciler.Client, deployment.Namespace, desired.requests[0].Name)
			key := client.ObjectKeyFromObject(deployment)
			pcsKey := client.ObjectKey{Namespace: deployment.Namespace, Name: dynamo.PCSNameForLPX(deployment)}
			pcsBefore := &grovev1alpha1.PodCliqueSet{}
			require.NoError(t, reconciler.Get(ctx, pcsKey, pcsBefore))

			t.Log("Fail the actual snapshot dependency or remove the Agent's model storage mount")
			message := "requires model storage volume mount"
			if test.snapshotError != nil {
				reconciler.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: test.snapshotError}
				message = test.snapshotError.Error()
			} else {
				require.NoError(t, reconciler.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
				main := &dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers[0]
				main.VolumeMounts = slices.DeleteFunc(main.VolumeMounts, func(mount corev1.VolumeMount) bool {
					return mount.Name == v1alpha1.ModelStorageVolumeName
				})
				require.NoError(t, reconciler.Update(ctx, dgd))
				require.NoError(t, reconciler.Get(ctx, key, deployment))
				revision, revisionErr := dynamo.LPXInputRevision(dgd, "")
				require.NoError(t, revisionErr)
				deployment.Spec.InputRevision = revision
				require.NoError(t, reconciler.Update(ctx, deployment))
			}
			_, err := reconciler.Reconcile(ctx, ctrl.Request{NamespacedName: key})
			pcs := &grovev1alpha1.PodCliqueSet{}
			t.Log("Failed desired input must preserve the exact published request and PCS")
			require.Equal(t, requestBefore, getTestPipelineRequest(t, ctx, reconciler.Client, deployment.Namespace, requestBefore.Name))
			require.NoError(t, reconciler.Get(ctx, pcsKey, pcs))
			require.Equal(t, pcsBefore, pcs)

			t.Log("Persist the actual actionable failure and retain its wrapped cause")
			require.ErrorContains(t, err, message)
			if test.snapshotError != nil {
				require.ErrorIs(t, err, test.snapshotError)
				require.ErrorIs(t, err, lpx.ErrBuildSnapshotAcquisition)
			}
			require.NoError(t, reconciler.Get(ctx, key, deployment))
			failed := meta.FindStatusCondition(deployment.Status.Conditions, "Ready")
			require.NotNil(t, failed)
			require.Equal(t, metav1.ConditionFalse, failed.Status)
			require.Equal(t, deployment.Generation, failed.ObservedGeneration)
			require.Equal(t, err.Error(), failed.Message)
		})
	}
}

func TestLPXPodCliqueSetListOrder(t *testing.T) {
	t.Log("Create a PCS through the controller with ordered Agent init containers")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	agent := dgd.GetComponentByName("lpx").ComponentRole(v1beta1.ComponentRoleLPXAgent)
	agent.PodTemplate.Spec.InitContainers = []corev1.Container{
		{Name: "setup", Image: "busybox"}, {Name: "migrate", Image: "busybox"},
	}
	r := newLPXTestReconciler(t, registry, child, dgd)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	pcs, err := getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.NotNil(t, pcs)
	originalUID := pcs.UID
	createLPXTestScalingGroups(t, r.Client, pcs)

	t.Log("Reverse authored init order and verify the controller opts into order-sensitive synchronization")
	slices.Reverse(agent.PodTemplate.Spec.InitContainers)
	updateTestDGD(t, r, child, dgd)
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	pcs, err = getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.Equal(t, originalUID, pcs.UID)

	t.Log("Preserve the complete authored init containers with the model path prepended")
	expectedInit := agent.PodTemplate.Spec.DeepCopy().InitContainers
	for i := range expectedInit {
		expectedInit[i].Env = append([]corev1.EnvVar{{Name: "LPX_MODEL_PATH", Value: "/models/build-v2"}}, expectedInit[i].Env...)
	}
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique.Annotations[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleAgent {
			require.Equal(t, expectedInit, clique.Spec.PodSpec.InitContainers)
		}
	}

	t.Log("Unchanged desired input does not write the PCS again")
	before := pcs.DeepCopy()
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	pcs, err = getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.Equal(t, before, pcs)
}

func TestLPXDisabledPreservesPublishedWorkloadUntilReenabled(t *testing.T) {
	for _, scenario := range []struct{ name, message string }{
		{"Grove", "Grove is disabled"},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			t.Log("Publish a complete workload, discovery service and scheduling request")
			ctx := t.Context()
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
			dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			createLPXTestObjects(t, ctx, r.Client, lpxMaterializedObjects(t, r, child, dgd, selected)...)
			key := client.ObjectKeyFromObject(child)
			for range 4 {
				_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
				require.NoError(t, err)
			}
			before := []client.ObjectList{
				&grovev1alpha1.PodCliqueSetList{},
				&corev1.ServiceList{}, &lpxv1alpha1.LPUPipelineRequestList{},
			}
			for _, list := range before {
				require.NoError(t, r.List(ctx, list))
				require.Positive(t, meta.LenList(list))
			}

			t.Log("Disable the provider before an input edit and an expired deadline can retire the workload")
			r.runtimeConfig.Gate.Grove = false
			r.modelRegistry = nil
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			originalBuildID := dgd.Spec.Components[0].LPX.BuildID
			dgd.Spec.Components[0].LPX.BuildID = "edited-while-disabled"
			require.NoError(t, r.Update(ctx, dgd))
			for range 2 {
				result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
				require.NoError(t, err)
				require.Zero(t, result)
			}
			require.NoError(t, r.Get(ctx, key, child))
			failed := meta.FindStatusCondition(child.Status.Conditions, "Ready")
			require.NotNil(t, failed)
			require.Equal(t, metav1.ConditionFalse, failed.Status)
			require.Equal(t, v1alpha1.LPXReadyReasonFailed, failed.Reason)
			require.Equal(t, scenario.message, failed.Message)
			require.Equal(t, child.Generation, failed.ObservedGeneration)
			for _, list := range before {
				current := list.DeepCopyObject().(client.ObjectList)
				require.NoError(t, r.List(ctx, current))
				require.Equal(t, list, current)
			}

			t.Log("Re-enable unchanged intent and resume the original PCS and request identities")
			dgd.Spec.Components[0].LPX.BuildID = originalBuildID
			require.NoError(t, r.Update(ctx, dgd))
			r.runtimeConfig.Gate.Grove = true
			r.modelRegistry = registry
			_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
			require.NoError(t, err)
			require.NoError(t, r.Get(ctx, key, child))
			require.NotEqual(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, "Ready").Reason)
			for _, list := range before {
				current := list.DeepCopyObject().(client.ObjectList)
				require.NoError(t, r.List(ctx, current))
				require.Equal(t, list, current)
			}

			require.Empty(t, child.Finalizers)
		})
	}
}

// lpxTestWorkload is a fixture DSL, not reconciliation state.
type lpxTestWorkload struct {
	workload *lpx.Workload
	replicas int32
	requests []lpxv1alpha1.LPUPipelineRequest
}

func resolveLPXTestWorkload(t *testing.T, reconciler *graphReconciler, ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment,
) *lpxTestWorkload {
	t.Helper()
	workloads, _, failures := lpx.ResolveWorkloadGroups(ctx, reconciler.Client, dgd, dynamo.PCSNameForLPX(deployment), reconciler.modelRegistry)
	require.Empty(t, failures)
	require.Len(t, workloads, 1)
	workload := workloads[0]

	// Grove creates the group at the rendered seed; explicit DGD capacity replaces it.
	pcs, _, err := reconciler.renderPodCliqueSet(ctx, deployment, dgd, workloads, nil)
	require.NoError(t, err)
	seed := ptr.Deref(pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].Replicas, 1)
	replicas := ptr.Deref(dgd.GetComponentByName(workload.ServingComponentName()).Replicas, seed)
	_, missing := resolvePipelineRequests(deployment, nil, workload, replicas)
	fixture := &lpxTestWorkload{workload: workload, replicas: replicas}
	for _, request := range missing {
		fixture.requests = append(fixture.requests, *request)
	}
	return fixture
}

func newPreparedLPXTestReconciler(
	t *testing.T,
	registry lpx.ModelRegistry,
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
) (*graphReconciler, *lpxTestWorkload) {
	t.Helper()

	// Construct the fake client before resolving the selected LPX workload.
	reconciler := newLPXTestReconciler(t, registry, deployment, dgd)
	desired := resolveLPXTestWorkload(t, reconciler, ctx, deployment, dgd)
	return reconciler, desired
}

func findLPXTestPodCliqueSet(t *testing.T, objects []client.Object) *grovev1alpha1.PodCliqueSet {
	t.Helper()
	for _, object := range objects {
		if pcs, ok := object.(*grovev1alpha1.PodCliqueSet); ok {
			return pcs
		}
	}
	t.Fatal("PodCliqueSet not found")
	return nil
}

func newLPXTestDGD(t *testing.T, pipeline lpx.Pipeline) (*v1alpha1.LPXGraphDeployment, *v1beta1.DynamoGraphDeployment, lpx.ModelRegistry) {
	t.Helper()
	const buildID = "build-v2"
	registry := newLPXTestRegistryWithPartitionsAndPipeline(t, buildID, []int{7, 8}, pipeline)
	dgd := loadTestDGD(t, pipeline, buildID)
	return newLPXTestDeployment(t, dgd), dgd, registry
}

func newLPXTestDeployment(t *testing.T, dgd *v1beta1.DynamoGraphDeployment) *v1alpha1.LPXGraphDeployment {
	t.Helper()
	revision, err := dynamo.LPXInputRevision(dgd, "")
	require.NoError(t, err)
	return &v1alpha1.LPXGraphDeployment{
		APIVersion: v1alpha1.GroupVersion.String(), Kind: "LPXGraphDeployment",
		Name: dgd.Name, Namespace: dgd.Namespace, UID: types.UID("lpx-" + string(dgd.UID)), Generation: 1,
		Annotations:     map[string]string{},
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(dgd, v1beta1.DynamoGraphDeploymentGVK)},
		Spec:            v1alpha1.LPXGraphDeploymentSpec{InputRevision: revision},
	}
}

func loadTestDGD(t testing.TB, pipeline lpx.Pipeline, buildID string) *v1beta1.DynamoGraphDeployment {
	t.Helper()
	payload, err := os.ReadFile("testdata/dgd.yaml")
	require.NoError(t, err)
	dgd := &v1beta1.DynamoGraphDeployment{Annotations: map[string]string{}}
	require.NoError(t, yaml.UnmarshalStrict(payload, dgd))
	dgd.Spec.Components[0].LPX.BuildID = buildID

	// A hybrid pipeline serves through a GPU conductor, so its Agent template has no runtime sidecar.
	if pipeline == lpx.PipelineHybrid {
		payload, err = os.ReadFile("testdata/hybrid-conductor.yaml")
		require.NoError(t, err)
		component := &dgd.Spec.Components[0]
		component.Roles[0].PodTemplate.Spec.InitContainers = nil
		component.Roles = append([]v1beta1.ComponentRoleSpec{{}}, component.Roles...)
		require.NoError(t, yaml.UnmarshalStrict(payload, &component.Roles[0]))
	}
	return dgd
}

func newLPXSpecDecodeTestDGD(t *testing.T) (*v1alpha1.LPXGraphDeployment, *v1beta1.DynamoGraphDeployment, lpx.ModelRegistry) {
	t.Helper()
	dgd := loadTestSpecDecodeDGD(t)
	root := t.TempDir()
	writeLPXTestBuild(t, root, "draft-build", []int{7, 8}, lpx.PipelineSingle)
	writeLPXTestBuild(t, root, "draft-weights", []int{7, 8}, lpx.PipelineSingle)
	writeLPXTestBuild(t, root, "draft-wide", []int{7, 8, 9}, lpx.PipelineSingle)
	writeLPXTestBuild(t, root, "target-build", []int{9, 10}, lpx.PipelineSingle)
	registryURL := (&url.URL{Scheme: lpx.BuildSchemeFile, Path: root}).String()
	registry, err := lpx.NewModelRegistry(registryURL, nil)
	require.NoError(t, err)
	return newLPXTestDeployment(t, dgd), dgd, registry
}

func loadTestSpecDecodeDGD(t testing.TB) *v1beta1.DynamoGraphDeployment {
	dgd := loadTestDGD(t, lpx.PipelineSingle, "target-build")
	target := &dgd.Spec.Components[0]
	draft := target.DeepCopy()
	draft.ComponentName, draft.LPX.BuildID, draft.Replicas = "draft", "draft-build", new(int32(2))

	// Only the target serves, so the draft's Agent template has no runtime sidecar.
	draft.Roles[0].PodTemplate.Spec.InitContainers = nil
	dgd.Spec.Components = append(dgd.Spec.Components, *draft)
	return dgd
}

// newLPXTestClient shares schemes, indexes and the fake client's missing API-server behavior.
func newLPXTestClient(t testing.TB, objects ...client.Object) client.WithWatch {
	t.Helper()
	scheme := newLPXTestScheme(t)
	base := fake.NewClientBuilder().
		WithScheme(scheme).
		WithIndex(&lpxv1alpha1.LPUPipelineRequest{}, pipelineRequestPCSOwnerUIDIndex, pipelineRequestOwnerUID).
		WithIndex(&v1alpha1.LPXGraphDeployment{}, dgdControllerOwnerIndex, dgdControllerOwnerKey).
		WithStatusSubresource(&v1beta1.DynamoGraphDeployment{}, &v1alpha1.LPXGraphDeployment{}, &corev1.Pod{}).
		WithObjects(objects...).
		Build()
	nextLPRUID := 0
	return interceptor.NewClient(base, interceptor.Funcs{
		// The fake client implements /scale only for built-in Kubernetes workloads.
		SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
			if subresource != "scale" {
				return delegated.SubResource(subresource).Update(ctx, object, opts...)
			}
			scale := (&client.SubResourceUpdateOptions{}).ApplyOptions(opts).SubResourceBody.(*autoscalingv1.Scale)
			live := object.DeepCopyObject().(client.Object)
			if err := delegated.Get(ctx, client.ObjectKeyFromObject(object), live); err != nil {
				return err
			}
			switch resource := live.(type) {
			case *grovev1alpha1.PodCliqueScalingGroup:
				resource.Spec.Replicas = scale.Spec.Replicas
			case *grovev1alpha1.PodClique:
				resource.Spec.Replicas = scale.Spec.Replicas
			default:
				return fmt.Errorf("unsupported test scale resource %T", object)
			}
			live.SetResourceVersion(scale.ResourceVersion)
			live.SetGeneration(live.GetGeneration() + 1)
			if err := delegated.Update(ctx, live); err != nil {
				return err
			}
			scale.ResourceVersion = live.GetResourceVersion()
			return nil
		},
		// The fake client checks resource versions but does not enforce Delete UID preconditions.
		Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
			options := (&client.DeleteOptions{}).ApplyOptions(opts)
			if options.Preconditions != nil && options.Preconditions.UID != nil {
				observed := object.DeepCopyObject().(client.Object)
				if err := delegated.Get(ctx, client.ObjectKeyFromObject(object), observed); err != nil {
					return err
				}
				if observed.GetUID() != *options.Preconditions.UID {
					return apierrors.NewConflict(schema.GroupResource{Resource: object.GetObjectKind().GroupVersionKind().Kind}, object.GetName(), errors.New("UID precondition failed"))
				}
			}
			return delegated.Delete(ctx, object, opts...)
		},
		Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
			if pcs, ok := object.(*grovev1alpha1.PodCliqueSet); ok && pcs.UID == "" {
				pcs.UID = types.UID(pcs.Name + "-uid")
				pcs.Generation = 1
			}
			if request, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
				if request.UID == "" {
					nextLPRUID++
					request.UID = types.UID(fmt.Sprintf("lpr-%s-%d", request.Name, nextLPRUID))
				}
				if request.Generation == 0 {
					request.Generation = 1
				}
				if request.CreationTimestamp.IsZero() {
					request.CreationTimestamp = metav1.NewTime(time.Now().UTC().Truncate(time.Second))
				}
			}
			return delegated.Create(ctx, object, opts...)
		},
	})
}

func newLPXTestReconciler(
	t *testing.T,
	registry lpx.ModelRegistry,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	objects ...client.Object,
) *graphReconciler {
	t.Helper()
	revision, err := dynamo.LPXInputRevision(dgd, "")
	require.NoError(t, err)
	deployment.Spec.InputRevision = revision
	if deployment.ResourceVersion == "" {
		deployment.ResourceVersion = "1"
	}
	seed := append([]client.Object{deployment.DeepCopy(), dgd.DeepCopy()}, objects...)
	recorder := events.NewFakeRecorder(100)
	config := &configv1alpha1.OperatorConfiguration{
		LPX: configv1alpha1.LPXConfiguration{Enabled: true},
	}
	runtimeConfig := &commoncontroller.RuntimeConfig{Gate: features.Gates{Grove: true, DRA: true, LPX: true}}
	kubeClient := newLPXTestClient(t, seed...)
	downloads := newDownloadQueue(recorder)
	t.Cleanup(downloads.queue.ShutDown)
	return &graphReconciler{
		Client:        kubeClient,
		apiReader:     kubeClient,
		downloads:     downloads,
		recorder:      recorder,
		runtimeConfig: runtimeConfig,
		modelRegistry: registry,
		config:        config,
	}
}

func lpxMaterializedObjects(
	t *testing.T,
	reconciler *graphReconciler,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	desired *lpxTestWorkload,
) []client.Object {
	t.Helper()
	t.Log("Render LPX intent once and emulate the API-server and Grove observations")
	pcs := renderLPXTestPodCliqueSet(t, t.Context(), reconciler, deployment, dgd, desired)
	return materializeLPXTestPCS(t, deployment, pcs, map[string]int32{desired.workload.ScalingGroup(): desired.replicas})
}

// materializeLPXTestPCS constructs native Grove observations for each independent workload.
func materializeLPXTestPCS(t *testing.T, deployment *v1alpha1.LPXGraphDeployment, pcs *grovev1alpha1.PodCliqueSet, replicas map[string]int32) []client.Object {
	t.Helper()
	pcs.TypeMeta = metav1.TypeMeta{APIVersion: grovev1alpha1.SchemeGroupVersion.String(), Kind: "PodCliqueSet"}
	pcs.UID, pcs.Generation = "pcs-uid", 1
	pcs.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(deployment, v1alpha1.LPXGraphDeploymentGVK)}
	const generationHash = "pcs-generation-hash"
	pcs.Status = grovev1alpha1.PodCliqueSetStatus{
		ObservedGeneration: new(pcs.Generation), CurrentGenerationHash: ptr.To(generationHash),
	}

	// Include the operator bookkeeping on a materialized, acknowledged PCS.
	hash, err := commoncontroller.GetSpecHash(pcs, commoncontroller.WithPreservedListOrder(true))
	require.NoError(t, err)
	if pcs.Annotations == nil {
		pcs.Annotations = make(map[string]string)
	}
	pcs.Annotations[commoncontroller.NvidiaAnnotationHashKey] = hash
	pcs.Annotations[commoncontroller.NvidiaAnnotationGenerationKey] = fmt.Sprint(pcs.Generation)

	// Emulate Grove materialization after the controller applies the desired live scale.
	objects := []client.Object{pcs}
	for _, config := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		groupName := grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 0}, config.Name)
		count, selected := replicas[groupName]
		if !selected {
			continue
		}
		groupTemplate := config.DeepCopy()
		pcsg := &grovev1alpha1.PodCliqueScalingGroup{
			APIVersion: grovev1alpha1.SchemeGroupVersion.String(), Kind: "PodCliqueScalingGroup",
			Name: groupName, Namespace: pcs.Namespace, UID: types.UID(groupName + "-uid"),
			Generation: 1, Labels: grovecommon.GetDefaultLabelsForPodCliqueSetManagedResources(pcs.Name), Annotations: groupTemplate.Annotations,
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(pcs, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueSet"))},
			Spec: grovev1alpha1.PodCliqueScalingGroupSpec{
				Replicas: count, MinAvailable: groupTemplate.MinAvailable,
				CliqueNames: groupTemplate.CliqueNames,
			},
			Status: grovev1alpha1.PodCliqueScalingGroupStatus{
				ObservedGeneration: new(int64(1)), CurrentPodCliqueSetGenerationHash: ptr.To(generationHash),
			},
		}
		pcsg.Labels[grovecommon.LabelPartOfKey] = pcs.Name
		pcsg.Labels[grovecommon.LabelPodCliqueSetReplicaIndex] = "0"
		objects = append(objects, pcsg)

		// Each Grove replica owns independent cliques.
		for replicaIndex := range pcsg.Spec.Replicas {
			parent := grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replicaIndex)}
			for _, template := range pcs.Spec.Template.Cliques {
				if !slices.Contains(groupTemplate.CliqueNames, template.Name) {
					continue
				}
				rendered := template.DeepCopy()
				name := grovecommon.GeneratePodCliqueName(parent, rendered.Name)
				clique := &grovev1alpha1.PodClique{
					APIVersion: grovev1alpha1.SchemeGroupVersion.String(), Kind: "PodClique",
					Name: name, Namespace: pcs.Namespace, UID: types.UID(name + "-uid"), Generation: 1,
					Labels: rendered.Labels, Annotations: rendered.Annotations,
					OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(pcsg, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueScalingGroup"))},
					Spec:            rendered.Spec,
					Status: grovev1alpha1.PodCliqueStatus{
						ObservedGeneration: new(int64(1)), CurrentPodCliqueSetGenerationHash: ptr.To(generationHash),
						CurrentPodTemplateHash: new(rendered.Name + "-pod-template-hash"),
					},
				}
				clique.Labels[grovecommon.LabelPartOfKey] = pcs.Name
				clique.Labels[grovecommon.LabelPodCliqueSetReplicaIndex] = "0"
				clique.Labels[grovecommon.LabelPodCliqueScalingGroup] = pcsg.Name
				clique.Labels[grovecommon.LabelPodCliqueScalingGroupReplicaIndex] = strconv.FormatInt(int64(replicaIndex), 10)
				for index, dependency := range clique.Spec.StartsAfter {
					clique.Spec.StartsAfter[index] = grovecommon.GeneratePodCliqueName(parent, dependency)
				}
				objects = append(objects, clique)
			}
		}
	}
	return objects
}

// createLPXTestScalingGroups emulates Grove creating each group at its template seed.
func createLPXTestScalingGroups(t *testing.T, kubeClient client.Client, pcs *grovev1alpha1.PodCliqueSet) {
	t.Helper()
	for _, config := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		pcsg := &grovev1alpha1.PodCliqueScalingGroup{
			Name:            grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 0}, config.Name),
			Namespace:       pcs.Namespace,
			Labels:          map[string]string{grovecommon.LabelPartOfKey: pcs.Name},
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(pcs, grovev1alpha1.SchemeGroupVersion.WithKind("PodCliqueSet"))},
			Spec: grovev1alpha1.PodCliqueScalingGroupSpec{
				Replicas: ptr.Deref(config.Replicas, 1), MinAvailable: config.MinAvailable, CliqueNames: config.CliqueNames,
			},
		}
		require.NoError(t, kubeClient.Create(t.Context(), pcsg))
	}
}

func createLPXTestObjects(t *testing.T, ctx context.Context, kubeClient client.Client, objects ...client.Object) {
	t.Helper()
	for _, object := range objects {
		require.NoError(t, kubeClient.Create(ctx, object.DeepCopyObject().(client.Object)))
	}
}

func observedLPXTestPodCliqueSet(
	t *testing.T,
	ctx context.Context,
	reconciler *graphReconciler,
	deployment *v1alpha1.LPXGraphDeployment,
	desired *lpxTestWorkload,
) *grovev1alpha1.PodCliqueSet {
	t.Helper()
	if desired.workload == nil {
		return nil
	}
	pcs := &grovev1alpha1.PodCliqueSet{}
	err := reconciler.Get(ctx, client.ObjectKey{Namespace: deployment.Namespace, Name: dynamo.PCSNameForLPX(deployment)}, pcs)
	if apierrors.IsNotFound(err) {
		return nil
	}
	require.NoError(t, err)
	return pcs
}

func TestLPXEditBetweenFailureAndCleanupPreservesRetry(t *testing.T) {
	t.Log("Persist a deadline failure before the user edits the input to retry")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, selected := newPreparedLPXTestReconciler(t, registry, t.Context(), child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)
	publishSelectedLPXForTest(t, t.Context(), r, child, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	pending := getTestPipelineRequest(t, t.Context(), r.Client, child.Namespace, selected.requests[0].Name)
	pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now().Add(-time.Hour), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(t.Context(), pending))
	req := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(t.Context(), req)
	require.NoError(t, err)
	require.NoError(t, r.Get(t.Context(), req.NamespacedName, child))
	oldFailure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
	require.True(t, isSchedulingFailedConditionCurrent(child))

	t.Log("The edited generation uses the old failure to retire the already-expired cycle")
	dgd.Spec.Components[0].LPX.Scheduling.AttemptDeadlineSeconds = ptr.To[int64](31)
	updateTestDGD(t, r, child, dgd)
	_, err = r.Reconcile(t.Context(), req)
	require.NoError(t, err)
	require.NoError(t, r.Get(t.Context(), req.NamespacedName, child))
	newFailure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition)
	require.Equal(t, oldFailure, newFailure)
	require.Greater(t, child.Generation, newFailure.ObservedGeneration)
	requirePipelineRequestNotFound(t, t.Context(), r.Client, pending.Namespace, pending.Name)
	t.Log("The same single edit permits republication after cleanup")
	for range 3 {
		_, err = r.Reconcile(t.Context(), req)
		require.NoError(t, err)
	}
	replacement := getTestPipelineRequest(t, t.Context(), r.Client, pending.Namespace, pending.Name)
	require.NotEqual(t, pending.UID, replacement.UID)
}

func TestLPXCommittedDeadlineCleanupPreservesExternalCapacity(t *testing.T) {
	t.Log("Publish an externally scaled request with a committed Pod and scheduler finalizer")
	ctx := t.Context()
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].Replicas = nil
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: ptr.To[int64](30)}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	request := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
	request.Finalizers = []string{"test.example/scheduler-release"}
	request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now().Add(-time.Hour), lpxv1alpha1.RequestPhaseBinding).Status
	pod := &corev1.Pod{Namespace: child.Namespace, Name: "committed-agent", UID: "agent-uid"}
	request.Status.Committed = committedLPXTestPod(pod)
	require.NoError(t, r.Update(ctx, request))
	require.NoError(t, r.Create(ctx, pod))
	reconcileRequest := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}

	t.Log("Persist failure without deleting the request or its Pod")
	_, err := r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	request = getTestPipelineRequest(t, ctx, r.Client, request.Namespace, request.Name)
	require.True(t, request.DeletionTimestamp.IsZero())

	t.Log("Request deletion never authorizes direct Pod or PodClique deletion")
	failRequestDelete := true
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
			switch object.(type) {
			case *corev1.Pod, *grovev1alpha1.PodClique:
				t.Fatalf("graph reconciliation must not delete %T", object)
			}
			if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok && failRequestDelete {
				return errors.New("request deletion temporarily unavailable")
			}
			return delegated.Delete(ctx, object, opts...)
		},
	})
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.ErrorContains(t, err, "request deletion temporarily unavailable")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	request = getTestPipelineRequest(t, ctx, r.Client, request.Namespace, request.Name)
	require.True(t, request.DeletionTimestamp.IsZero())

	t.Log("Start request deletion and leave Pod cleanup to Grove and garbage collection")
	failRequestDelete = false
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	request = getTestPipelineRequest(t, ctx, r.Client, request.Namespace, request.Name)
	require.False(t, request.DeletionTimestamp.IsZero())
	require.NotEmpty(t, request.Finalizers)

	t.Log("Registry failure does not authorize Pod cleanup for a terminating request")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("registry unavailable")}
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.ErrorContains(t, err, "registry unavailable")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, pcsg))
	require.Equal(t, selected.replicas, pcsg.Spec.Replicas)
	request = getTestPipelineRequest(t, ctx, r.Client, request.Namespace, request.Name)
	require.NotEmpty(t, request.Finalizers)

	t.Log("Wait for scheduler finalization without escalating cleanup or republishing")
	r.modelRegistry = registry
	_, err = r.Reconcile(ctx, reconcileRequest)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	request = getTestPipelineRequest(t, ctx, r.Client, request.Namespace, request.Name)
	require.False(t, request.DeletionTimestamp.IsZero())
	require.NotEmpty(t, request.Finalizers)
}

func committedLPXTestPod(pod *corev1.Pod) *lpxv1alpha1.Committed {
	return &lpxv1alpha1.Committed{
		Plan: lpxv1alpha1.CommittedPlan{Placement: lpxv1alpha1.PlanPlacement{ExecutionBackend: lpxv1alpha1.ExecutionBackendNodeLocal}},
		Execution: lpxv1alpha1.CommittedExecution{AcceptedGeneration: ptr.To[int64](1), NodeLocal: &lpxv1alpha1.NodeLocalExecution{
			PartitionSelections: []lpxv1alpha1.NodeLocalPartitionExecution{{SelectedRows: []lpxv1alpha1.NodeLocalRowExecution{{
				Current: &lpxv1alpha1.CurrentBinding{PodRef: lpxv1alpha1.ObjectReference{Namespace: pod.Namespace, Name: pod.Name, UID: string(pod.UID)}},
			}}}},
		}},
	}
}

func TestLPXUnobservedDraftReplicas(t *testing.T) {
	ctx := t.Context()
	child, dgd, registry := newLPXSpecDecodeTestDGD(t)
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	pcs := findLPXTestPodCliqueSet(t, lpxMaterializedObjects(t, r, child, dgd, selected))
	pcs.Finalizers = []string{"test.example/hold"}
	createLPXTestObjects(t, ctx, r.Client, pcs)
	priority := dgd.Spec.PriorityClassName
	dgd.Spec.PriorityClassName = "changed"
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Empty(t, child.Status.Components)
	child.Status.Components = map[string]v1alpha1.LPXComponentStatus{"draft": {ComponentReplicaStatus: v1beta1.ComponentReplicaStatus{Replicas: 2, UpdatedReplicas: 2}}}
	require.NoError(t, r.Status().Update(ctx, child))
	dgd.Spec.PriorityClassName = priority
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.EqualValues(t, 2, child.Status.Components["draft"].UpdatedReplicas)
	prior := child.Status.DeepCopy()
	dgd.Spec.PriorityClassName = "changed"
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Zero(t, child.Status.Components["draft"].UpdatedReplicas)
	child.Status = *prior.DeepCopy()
	require.NoError(t, r.Status().Update(ctx, child))
	dgd.Spec.PriorityClassName = priority
	require.NoError(t, r.Delete(ctx, pcs))
	dgd.GetComponentByName("draft").Replicas = new(int32(1))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.EqualValues(t, 2, child.Status.Components["draft"].Replicas)
	require.Zero(t, child.Status.Components["draft"].UpdatedReplicas)
	child.Status = *prior
	require.NoError(t, r.Status().Update(ctx, child))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	pcs.Finalizers = nil
	require.NoError(t, r.Update(ctx, pcs))
	offline := &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/obsolete"}, err: map[string]error{"gs://bucket/obsolete": errors.New("offline")}}
	r.downloads.ensure(dgd, offline.buildURL.String(), func(ctx context.Context) (bool, error) { return offline.EnsureDownloaded(ctx, *offline.buildURL) })
	exhaustDownload(t, r.downloads, offline.buildURL.String())
	before := child.DeepCopy()
	reconcileAndReload(t, r, child)
	require.NotContains(t, r.downloads.jobs, offline.buildURL.String())
	require.True(t, lpxGraphDeploymentPredicate().Update(event.UpdateEvent{ObjectOld: before, ObjectNew: child}))
	require.Zero(t, child.Status.Components["draft"].UpdatedReplicas)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs)))
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
}

func TestLPXWaitsForAllScalingGroups(t *testing.T) {
	for _, tc := range []struct {
		name     string
		pcsg     string
		deleting bool
	}{
		{name: "missing explicit group", pcsg: "lpx"},
		{name: "missing external group", pcsg: "external"},
		{name: "deleting group", pcsg: "external", deleting: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Create a PCS with explicit and externally managed workloads")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(int32(1))
			second := dgd.Spec.Components[0].DeepCopy()
			second.ComponentName, second.Replicas = "external", nil
			dgd.Spec.Components = append(dgd.Spec.Components, *second)
			child.Status.Components = map[string]v1alpha1.LPXComponentStatus{
				"lpx":      {Conditions: []metav1.Condition{readyCondition(child.Generation, v1beta1.DGDStateSuccessful, "Previous observation")}},
				"external": {Conditions: []metav1.Condition{readyCondition(child.Generation, v1beta1.DGDStateSuccessful, "Previous observation")}},
			}
			r := newLPXTestReconciler(t, registry, child, dgd)
			workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
			require.NoError(t, err)
			pcs, _, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
			require.NoError(t, err)
			createLPXTestObjects(t, t.Context(), r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{workloads[0].ScalingGroup(): 1, workloads[1].ScalingGroup(): 1})...)
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
			before := pcs.DeepCopy()

			t.Log("Observe one configured group as missing or deleting")
			base := r.Client
			r.Client = interceptor.NewClient(base.(client.WithWatch), interceptor.Funcs{
				List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if err := delegated.List(ctx, list, opts...); err != nil {
						return err
					}
					if pcsgs, ok := list.(*grovev1alpha1.PodCliqueScalingGroupList); ok {
						for i := range pcsgs.Items {
							if pcsgs.Items[i].Name == lpxTestWorkloadByName(t, workloads, tc.pcsg).ScalingGroup() {
								if tc.deleting {
									pcsgs.Items[i].DeletionTimestamp = new(metav1.Now())
								} else {
									pcsgs.Items = slices.Delete(pcsgs.Items, i, i+1)
								}
								break
							}
						}
					}
					return nil
				},
			})
			r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("workload resolution must wait for all groups")}

			t.Log("Return Pending before resolving workloads, updating the PCS, or publishing requests")
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Zero(t, result, "the PCSG watch resumes reconciliation")
			require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
			ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
			require.NotNil(t, ready)
			require.Equal(t, v1alpha1.LPXReadyReasonPending, ready.Reason)
			require.Equal(t, "Waiting for all LPX scaling groups", ready.Message)
			require.Len(t, child.Status.Components, 2)
			for _, component := range child.Status.Components {
				condition := meta.FindStatusCondition(component.Conditions, v1alpha1.LPXReadyCondition)
				require.NotNil(t, condition)
				require.Equal(t, metav1.ConditionUnknown, condition.Status)
				require.Equal(t, "NotObserved", condition.Reason)
				require.Equal(t, "Component readiness has not been observed", condition.Message)
				require.Equal(t, child.Generation, condition.ObservedGeneration)
			}
			require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
			require.Equal(t, before, pcs)
			requests, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Empty(t, requests)

			t.Log("Observing every group allows PCS synchronization and request publication")
			r.Client, r.modelRegistry = base, registry
			for range 2 {
				_, err = r.Reconcile(t.Context(), key)
				require.NoError(t, err)
			}
			requests, err = r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Len(t, requests, 2)
		})
	}
}

func TestIndependentLPXWorkloadsScaleAndReportReadiness(t *testing.T) {
	t.Log("Author two independent workloads with explicit and external replica ownership")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].Replicas = new(int32(2))
	second := dgd.Spec.Components[0].DeepCopy()
	second.ComponentName, second.Replicas = "second-engine", nil
	dgd.Spec.Components = append(dgd.Spec.Components, *second)
	dgd.Annotations[consts.KubeAnnotationDynamoDiscoveryBackend] = string(configv1alpha1.DiscoveryBackendKubernetes)
	r := newLPXTestReconciler(t, registry, child, dgd)
	workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
	require.NoError(t, err)
	require.Len(t, workloads, 2)
	pcs, resources, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
	require.NoError(t, err)
	require.Len(t, resources, 2)
	names := make(map[string]bool)
	for _, resource := range resources {
		require.NotContains(t, names, resource.GetName())
		names[resource.GetName()] = true
	}

	t.Log("Reordering authored components preserves rendering and immutable identities")
	reordered := dgd.DeepCopy()
	slices.Reverse(reordered.Spec.Components)
	reorderedWorkloads, err := r.resolveWorkloads(t.Context(), child, reordered)
	require.NoError(t, err)
	reorderedPCS, reorderedResources, err := r.renderPodCliqueSet(t.Context(), child, reordered, reorderedWorkloads, nil)
	require.NoError(t, err)
	require.Equal(t, pcs, reorderedPCS)
	require.Equal(t, resources, reorderedResources)
	require.Equal(t, workloads, reorderedWorkloads)

	t.Log("Observe two explicit replicas and three externally managed replicas in Grove")
	require.NoError(t, r.stampClientIdentity(t.Context(), dgd, pcs, true))
	firstWorkload, secondWorkload := lpxTestWorkloadByName(t, workloads, "lpx"), lpxTestWorkloadByName(t, workloads, "second-engine")
	replicas := map[string]int32{firstWorkload.ScalingGroup(): 2, secondWorkload.ScalingGroup(): 3}
	objects := materializeLPXTestPCS(t, child, pcs, replicas)
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, t.Context(), r.Client, objects...)

	t.Log("Record request publication order across both workloads")
	var publishedTargets []lpxv1alpha1.PodCliqueScalingGroupReference
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
			if request, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
				publishedTargets = append(publishedTargets, *request.Spec.MaterializationTarget.PodCliqueScalingGroupRef)
			}
			return delegated.Create(ctx, object, opts...)
		},
	})
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	t.Log("Observe the synchronized PCS before publishing scheduler requests")
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	requests, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 5)
	require.Equal(t, []lpxv1alpha1.PodCliqueScalingGroupReference{
		{Name: firstWorkload.ScalingGroup(), ReplicaIndex: 0},
		{Name: firstWorkload.ScalingGroup(), ReplicaIndex: 1},
		{Name: secondWorkload.ScalingGroup(), ReplicaIndex: 0},
		{Name: secondWorkload.ScalingGroup(), ReplicaIndex: 1},
		{Name: secondWorkload.ScalingGroup(), ReplicaIndex: 2},
	}, publishedTargets)
	original := make(map[string]types.UID)
	for _, request := range requests {
		original[request.Name] = request.UID
		require.Equal(t, "default", request.Annotations[pipelineRequestModelAnnotation])
		request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
		require.NoError(t, r.Update(t.Context(), request))
	}

	t.Log("Publish disjoint Services and aggregate both workloads' readiness")
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	for _, workload := range workloads {
		status := child.Status.Components[workload.ServingComponentName()]
		require.True(t, meta.IsStatusConditionTrue(status.Conditions, v1alpha1.LPXReadyCondition))
		ready := meta.FindStatusCondition(status.Conditions, v1alpha1.LPXReadyCondition)
		require.Equal(t, v1alpha1.LPXReadyReasonReady, ready.Reason)
		require.Equal(t, child.Generation, ready.ObservedGeneration)
		require.Equal(t, replicas[workload.ScalingGroup()], status.Replicas)
		require.Equal(t, []string{workload.ScalingGroup()}, status.ComponentNames)
		service := &corev1.Service{}
		require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: child.Namespace, Name: workload.ResourcePrefix() + "-serve"}, service))
		require.Equal(t, workload.ServingComponentName(), service.Spec.Selector[consts.KubeLabelDynamoComponent])
		require.Equal(t, consts.KubeLabelValueTrue, service.Spec.Selector[dynamo.LPXServingLabel])
	}

	t.Log("Scheduler progress and failure affect only their own workload, preserving its healthy neighbor")
	healthy := child.Status.Components["lpx"]
	bound := meta.FindStatusCondition(child.Status.Components["second-engine"].Conditions, v1alpha1.LPXReadyCondition).DeepCopy()
	var secondRequest *lpxv1alpha1.LPUPipelineRequest
	for _, request := range requests {
		if target := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef; target.Name == secondWorkload.ScalingGroup() && target.ReplicaIndex == 0 {
			secondRequest = request
		}
	}
	require.NotNil(t, secondRequest)
	for _, observation := range []struct {
		phase   lpxv1alpha1.RequestPhase
		status  metav1.ConditionStatus
		reason  string
		message string
	}{
		{lpxv1alpha1.RequestPhasePending, metav1.ConditionFalse, v1alpha1.LPXReadyReasonPending, "LPX scheduler is waiting to plan the current request"},
		{lpxv1alpha1.RequestPhaseUnsupported, metav1.ConditionFalse, v1alpha1.LPXReadyReasonFailed, "LPX scheduler cannot support the current request"},
		{lpxv1alpha1.RequestPhaseBound, metav1.ConditionTrue, v1alpha1.LPXReadyReasonReady, bound.Message},
	} {
		secondRequest.Status.Phase = observation.phase
		require.NoError(t, r.Update(t.Context(), secondRequest))
		_, err = r.Reconcile(t.Context(), key)
		require.NoError(t, err)
		require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
		condition := meta.FindStatusCondition(child.Status.Components["second-engine"].Conditions, v1alpha1.LPXReadyCondition)
		require.NotNil(t, condition)
		require.Equal(t, observation.status, condition.Status)
		require.Equal(t, observation.reason, condition.Reason)
		require.Equal(t, observation.message, condition.Message)
		require.Equal(t, child.Generation, condition.ObservedGeneration)
		require.Equal(t, healthy, child.Status.Components["lpx"])
		require.Equal(t, observation.status, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Status)
	}

	t.Log("A missing role in the second workload leaves the first workload's readiness intact")
	clique := &grovev1alpha1.PodClique{}
	roleName := lpxTestAgentCliqueName(secondWorkload, 0, 0)
	require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: child.Namespace, Name: roleName}, clique))
	require.NoError(t, r.Delete(t.Context(), clique))
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
	require.True(t, meta.IsStatusConditionFalse(child.Status.Components["second-engine"].Conditions, v1alpha1.LPXReadyCondition))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))

	t.Log("Scale down the explicit workload without replacing the PCS or its neighbor's requests")
	require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
	dgd.Spec.Components[0].Replicas = new(int32(1))
	require.NoError(t, r.Update(t.Context(), dgd))
	child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
	require.NoError(t, err)
	require.NoError(t, r.Update(t.Context(), child))
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	pcsgs, err := getPodCliqueScalingGroups(t.Context(), r.Client, pcs)
	require.NoError(t, err)
	require.EqualValues(t, 1, pcsgs[firstWorkload.ScalingGroup()].Spec.Replicas)
	require.EqualValues(t, 3, pcsgs[secondWorkload.ScalingGroup()].Spec.Replicas)
	requests, err = r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 5, "committed removed requests wait for scheduler release")
	for _, request := range requests {
		if target := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef; target.Name == firstWorkload.ScalingGroup() && target.ReplicaIndex == 1 {
			require.True(t, request.DeletionTimestamp.IsZero())
			request.Status.Committed = nil
			require.NoError(t, r.Update(t.Context(), request))
		}
	}
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	requests, err = r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 4)
	for _, request := range requests {
		require.Equal(t, original[request.Name], request.UID)
	}
	observedPCS, err := getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.Equal(t, pcs.UID, observedPCS.UID)
	require.Equal(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs, observedPCS.Spec.Template.PodCliqueScalingGroupConfigs)

	t.Log("External scale-out publishes only the new ordinal and preserves the explicit workload")
	pcsg := pcsgs[secondWorkload.ScalingGroup()]
	pcsg.Spec.Replicas = 4
	require.NoError(t, r.Update(t.Context(), pcsg))
	for _, object := range materializeLPXTestPCS(t, child, pcs.DeepCopy(), map[string]int32{secondWorkload.ScalingGroup(): 4}) {
		if clique, ok := object.(*grovev1alpha1.PodClique); ok && clique.Labels[grovecommon.LabelPodCliqueScalingGroupReplicaIndex] == "3" {
			require.NoError(t, r.Create(t.Context(), clique))
		}
	}
	_, err = r.Reconcile(t.Context(), key)
	require.NoError(t, err)
	requests, err = r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	require.Len(t, requests, 5)
	for _, request := range requests {
		if uid, exists := original[request.Name]; exists {
			require.Equal(t, uid, request.UID)
		} else {
			require.Equal(t, secondWorkload.ScalingGroup(), request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name)
			require.EqualValues(t, 3, request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex)
		}
	}
}

func TestIndependentLPXDeadlineCleanup(t *testing.T) {
	for _, tc := range []struct {
		name           string
		firstExpired   int64
		failWrite      string
		reduce         bool
		secondDeadline *int64
		secondExternal bool
		secondHealthy  bool
		coherent       bool
		pending        bool
		completed      bool
		wantFirst      int32
		wantSecond     int32
		wantRequests   int
	}{
		{name: "interior failure leaves the other engine's suffix removable", firstExpired: 0, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 1, wantRequests: 4},
		{name: "healthy neighbor survives failure cleanup", firstExpired: 2, secondHealthy: true, secondDeadline: new(int64(60)), wantFirst: 2, wantSecond: 2, wantRequests: 4},
		{name: "independent explicit reductions", reduce: true, firstExpired: 2, failWrite: "scale", wantFirst: 3, wantSecond: 1, wantRequests: 4},
		{name: "scale conflict during reduction", reduce: true, failWrite: "scale", firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 1, wantRequests: 4},
		{name: "scale conflict after external reduction", reduce: true, failWrite: "scale", secondExternal: true, firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 1, wantRequests: 4},
		{name: "delete conflict after external reduction", reduce: true, failWrite: "delete", secondExternal: true, firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 2, wantSecond: 1, wantRequests: 4},
		{name: "scale conflict", failWrite: "scale", firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 1, wantRequests: 4},
		{name: "delete conflict", failWrite: "delete", firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 2, wantSecond: 1, wantRequests: 4},
		{name: "independent expired suffixes", firstExpired: 2, secondDeadline: new(int64(60)), wantFirst: 2, wantSecond: 1, wantRequests: 3},
		{name: "external engine retains capacity ownership", firstExpired: 2, secondExternal: true, secondDeadline: new(int64(60)), wantFirst: 2, wantSecond: 2, wantRequests: 3},
		{name: "coherent update holds owned cleanup while external cleanup proceeds", firstExpired: 2, secondExternal: true, coherent: true, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 2, wantRequests: 4},
		{name: "unacknowledged coherent spec holds owned cleanup with missing progress", firstExpired: 2, secondExternal: true, coherent: true, pending: true, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 2, wantRequests: 4},
		{name: "unacknowledged coherent spec holds owned cleanup with completed old progress", firstExpired: 2, secondExternal: true, coherent: true, pending: true, completed: true, secondDeadline: new(int64(60)), wantFirst: 3, wantSecond: 2, wantRequests: 4},
		{name: "pending neighbor has a longer deadline", firstExpired: 2, secondDeadline: new(int64(300)), wantFirst: 2, wantSecond: 2, wantRequests: 4},
		{name: "pending neighbor has no deadline", firstExpired: 2, wantFirst: 2, wantSecond: 2, wantRequests: 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish two workloads with different replica axes and active scheduling clocks")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(int32(3))
			second := dgd.Spec.Components[0].DeepCopy()
			second.ComponentName, second.Replicas = "timeout-engine", new(int32(2))
			second.LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: tc.secondDeadline}
			if tc.secondExternal {
				second.Replicas = nil
			}
			dgd.Spec.Components = append(dgd.Spec.Components, *second)
			dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(60))}
			r := newLPXTestReconciler(t, registry, child, dgd)
			workloads, err := r.resolveWorkloads(t.Context(), child, dgd)
			require.NoError(t, err)
			pcs, _, err := r.renderPodCliqueSet(t.Context(), child, dgd, workloads, nil)
			require.NoError(t, err)
			firstWorkload, secondWorkload := lpxTestWorkloadByName(t, workloads, "lpx"), lpxTestWorkloadByName(t, workloads, "timeout-engine")
			createLPXTestObjects(t, t.Context(), r.Client, materializeLPXTestPCS(t, child, pcs, map[string]int32{firstWorkload.ScalingGroup(): 3, secondWorkload.ScalingGroup(): 2})...)
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			_, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			t.Log("Observe the synchronized PCS before publishing scheduler requests")
			_, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			requests, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Len(t, requests, 5)
			for _, request := range requests {
				target := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
				phase := lpxv1alpha1.RequestPhaseBound
				if target.Name == firstWorkload.ScalingGroup() && target.ReplicaIndex == tc.firstExpired || !tc.secondHealthy && target.Name == secondWorkload.ScalingGroup() && target.ReplicaIndex == 1 {
					phase = lpxv1alpha1.RequestPhasePending
				}
				request.Status = newTestPipelineRequest(child, pcs, request.Name, time.Now().Add(-2*time.Minute), phase).Status
				require.NoError(t, r.Update(t.Context(), request))
			}

			scaleWrites := 0
			if tc.coherent {
				t.Log("Opt in to Coherent and observe its new PCS generation before acknowledgement")
				require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
				if dgd.Annotations == nil {
					dgd.Annotations = make(map[string]string)
				}
				dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = string(grovev1alpha1.CoherentStrategy)
				require.NoError(t, r.Update(t.Context(), dgd))
				require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
				child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
				require.NoError(t, err)
				child.Generation++
				require.NoError(t, r.Update(t.Context(), child))
				require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
				pcs.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{Type: grovev1alpha1.CoherentStrategy}
				pcs.Generation = 2
				pcs.Status.ObservedGeneration = new(int64(1))
				pcs.Annotations[commoncontroller.NvidiaAnnotationGenerationKey] = "2"
				if !tc.pending || tc.completed {
					pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
					if tc.completed {
						pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
					}
				}
				require.NoError(t, r.Update(t.Context(), pcs))
				t.Log("Observe the strategy bookkeeping write before deadline cleanup")
				_, err = r.Reconcile(t.Context(), key)
				require.NoError(t, err)
				r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
					SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
						if subresource == "scale" {
							scaleWrites++
						}
						return delegated.SubResource(subresource).Update(ctx, object, opts...)
					},
					Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
						if request, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok && request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name == firstWorkload.ScalingGroup() {
							group := &grovev1alpha1.PodCliqueScalingGroup{}
							require.NoError(t, delegated.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: firstWorkload.ScalingGroup()}, group))
							require.LessOrEqual(t, int64(group.Spec.Replicas), request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex, "owned capacity must be reduced before deleting an expired request")
						}
						return delegated.Delete(ctx, object, opts...)
					},
				})
			}

			t.Log("Persist scheduling failure before deleting either workload's requests")
			result, err := r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			require.Positive(t, result.RequeueAfter)
			requests, err = r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Len(t, requests, 5)

			t.Log("Apply each workload's suffix rule and capacity ownership independently")
			base := r.Client
			original := requests
			if tc.reduce {
				require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
				dgd.Spec.Components[0].Replicas = new(int32(2))
				if tc.secondDeadline == nil {
					dgd.Spec.Components[1].Replicas = new(int32(1))
				}
				updateTestDGD(t, r, child, dgd)
				if tc.secondExternal {
					group := &grovev1alpha1.PodCliqueScalingGroup{}
					require.NoError(t, r.Get(t.Context(), client.ObjectKey{Namespace: pcs.Namespace, Name: secondWorkload.ScalingGroup()}, group))
					group.Spec.Replicas = 1
					require.NoError(t, r.Update(t.Context(), group))
				}
			}
			if tc.failWrite != "" {
				r.Client = failLPXGroupWrite(t, r.Client.(client.WithWatch), firstWorkload.ScalingGroup(), tc.failWrite, original)
			}
			_, err = r.Reconcile(t.Context(), key)
			if tc.failWrite != "" {
				require.ErrorContains(t, err, tc.failWrite+" conflict")
			} else {
				require.NoError(t, err)
			}
			pcsgs, err := getPodCliqueScalingGroups(t.Context(), r.Client, pcs)
			require.NoError(t, err)
			require.Equal(t, tc.wantFirst, pcsgs[firstWorkload.ScalingGroup()].Spec.Replicas)
			require.Equal(t, tc.wantSecond, pcsgs[secondWorkload.ScalingGroup()].Spec.Replicas)
			requests, err = r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Len(t, requests, tc.wantRequests)
			if tc.failWrite != "" {
				checkLPXConflictSurvivors(t, requests, original, secondWorkload.ScalingGroup())
			}
			if tc.coherent {
				t.Log("Retain owned expiry evidence and resume scale-down after rollout completion")
				require.Zero(t, scaleWrites)
				require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
				require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
				require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, schedulingFailedCondition))
				deferred := meta.FindStatusCondition(child.Status.Conditions, "ScalingDeferred").DeepCopy()
				_, err = r.Reconcile(t.Context(), key)
				require.NoError(t, err)
				require.NoError(t, r.Get(t.Context(), key.NamespacedName, child))
				require.Equal(t, deferred, meta.FindStatusCondition(child.Status.Conditions, "ScalingDeferred"), "the wait condition must remain stable across reconciliations")
				for _, request := range requests {
					require.True(t, request.DeletionTimestamp.IsZero())
				}
				require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs))
				if tc.pending {
					t.Log("Starting the current rollout still cannot retire owned capacity or requests")
					pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
					require.NoError(t, r.Update(t.Context(), pcs))
					_, err = r.Reconcile(t.Context(), key)
					require.NoError(t, err)
					require.Zero(t, scaleWrites)
					requests, err = r.getPipelineRequests(t.Context(), pcs)
					require.NoError(t, err)
					require.Len(t, requests, tc.wantRequests)
				}
				pcs.Status.ObservedGeneration = new(pcs.Generation)
				pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
				require.NoError(t, r.Update(t.Context(), pcs))
				t.Log("Apply the expired owned suffix after Grove acknowledges completion")
				_, err = r.Reconcile(t.Context(), key)
				require.NoError(t, err)
				_, err = r.Reconcile(t.Context(), key)
				require.NoError(t, err)
				pcsgs, err = getPodCliqueScalingGroups(t.Context(), r.Client, pcs)
				require.NoError(t, err)
				require.EqualValues(t, 2, pcsgs[firstWorkload.ScalingGroup()].Spec.Replicas)
				require.EqualValues(t, 2, pcsgs[secondWorkload.ScalingGroup()].Spec.Replicas)
				require.Equal(t, 1, scaleWrites)
				requests, err = r.getPipelineRequests(t.Context(), pcs)
				require.NoError(t, err)
				require.Len(t, requests, 3)
			}

			if tc.failWrite != "" {
				r.Client = base
				reconcileAndReload(t, r, child)
				requests, err = r.getPipelineRequests(t.Context(), pcs)
				require.NoError(t, err)
				require.Len(t, requests, 3)
				for name, request := range requests {
					require.Equal(t, original[name].UID, request.UID)
				}
				pcsgs, err = getPodCliqueScalingGroups(t.Context(), r.Client, pcs)
				require.NoError(t, err)
				require.EqualValues(t, 2, pcsgs[firstWorkload.ScalingGroup()].Spec.Replicas)
				require.EqualValues(t, 1, pcsgs[secondWorkload.ScalingGroup()].Spec.Replicas)
			}
			t.Log("A failed generation must not republish either workload's retired requests")
			_, err = r.Reconcile(t.Context(), key)
			require.NoError(t, err)
			again, err := r.getPipelineRequests(t.Context(), pcs)
			require.NoError(t, err)
			require.Equal(t, requests, again)
			if tc.reduce {
				verifyLPXRegrowth(t, r, child, dgd, pcs, requests, original)
			}
		})
	}
}

func verifyLPXRegrowth(t *testing.T, r *graphReconciler, child *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet, requests, original map[string]*lpxv1alpha1.LPUPipelineRequest) {
	t.Helper()
	if ptr.Deref(dgd.Spec.Components[1].Replicas, 1) == 2 {
		require.NoError(t, r.Get(t.Context(), client.ObjectKeyFromObject(child), child))
		require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, schedulingFailedCondition))
		require.Equal(t, child.Generation, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).ObservedGeneration)
		for range 3 {
			reconcileAndReload(t, r, child)
		}
		live, err := r.getPipelineRequests(t.Context(), pcs)
		require.NoError(t, err)
		require.Len(t, live, 4)
		for name, request := range live {
			if requests[name] == nil {
				require.NotEqual(t, original[name].UID, request.UID)
				require.Nil(t, request.Status)
			}
		}
		requests = live
	}
	dgd.Spec.Components[0].Replicas = new(int32(3))
	updateTestDGD(t, r, child, dgd)
	for range 3 {
		reconcileAndReload(t, r, child)
	}
	restored, err := r.getPipelineRequests(t.Context(), pcs)
	require.NoError(t, err)
	expected := 3 + int(ptr.Deref(dgd.Spec.Components[1].Replicas, 1))
	require.Len(t, restored, expected)
	for name, request := range requests {
		require.Equal(t, request.UID, restored[name].UID)
	}
	for name, request := range restored {
		if requests[name] == nil {
			require.NotEqual(t, original[name].UID, request.UID)
		}
	}
}

func TestLPXRollingRecreateScalesWithLaggingObservedGeneration(t *testing.T) {
	for _, tc := range []struct {
		name             string
		initial, desired int32
	}{
		{name: "scale out and publish missing requests", initial: 1, desired: 2},
		{name: "scale in and retire removed requests", initial: 2, desired: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			t.Log("Publish the initial LPX workload under the default RollingRecreate strategy")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(tc.initial)
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			retained := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)

			t.Log("Observe an active rollout whose generation has not completed resource synchronization")
			pcs := findLPXTestPodCliqueSet(t, objects)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			require.Nil(t, pcs.Spec.UpdateStrategy)
			pcs.Generation = 2
			pcs.Status.ObservedGeneration = new(int64(1))
			pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
			pcs.Annotations[commoncontroller.NvidiaAnnotationGenerationKey] = fmt.Sprint(pcs.Generation)
			require.NoError(t, r.Update(ctx, pcs))

			t.Log("Apply a replica-only DGD edit while the RollingRecreate rollout remains active")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			dgd.Spec.Components[0].Replicas = new(tc.desired)
			require.NoError(t, r.Update(ctx, dgd))
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
			var err error
			child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
			require.NoError(t, err)
			child.Generation++
			require.NoError(t, r.Update(ctx, child))
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			require.Equal(t, tc.desired, group.Spec.Replicas)

			t.Log("Observe any new Grove cliques before publishing requests at the new capacity")
			selected.replicas = tc.desired
			for _, object := range materializeLPXTestPCS(t, child, pcs.DeepCopy(), map[string]int32{selected.workload.ScalingGroup(): selected.replicas}) {
				if clique, ok := object.(*grovev1alpha1.PodClique); ok {
					err := r.Get(ctx, client.ObjectKeyFromObject(clique), &grovev1alpha1.PodClique{})
					if apierrors.IsNotFound(err) {
						require.NoError(t, r.Create(ctx, clique))
					} else {
						require.NoError(t, err)
					}
				}
			}
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			requests, err := r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.Len(t, requests, int(tc.desired))
			require.Equal(t, retained.UID, requests[retained.Name].UID)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))

			t.Log("Scaling does not advance Grove's generation observation or complete its rollout")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			require.EqualValues(t, 2, pcs.Generation)
			require.EqualValues(t, 1, *pcs.Status.ObservedGeneration)
			require.Nil(t, pcs.Status.UpdateProgress.UpdateEndedAt)
		})
	}
}

func TestLPXCoherentUpdateDefersScaleAndRequestRetirement(t *testing.T) {
	ctx := t.Context()
	t.Log("Start with two published LPX replicas and an active coherent PCS")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.GetComponentByName("lpx").Replicas = new(int32(2))
	dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: new(int64(30))}
	dgd.Annotations = map[string]string{consts.KubeAnnotationGroveUpdateStrategy: "Coherent"}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)

	pcs := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(findLPXTestPodCliqueSet(t, objects)), pcs))
	pcs.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{Type: grovev1alpha1.CoherentStrategy}
	pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
	require.NoError(t, r.Update(ctx, pcs))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.NotNil(t, pcs.Status.UpdateProgress, "persist the active Grove update")

	departing := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[1].Name)
	departing.Status = newTestPipelineRequest(child, pcs, departing.Name, time.Now().Add(-time.Hour), lpxv1alpha1.RequestPhasePending).Status
	require.NoError(t, r.Update(ctx, departing))
	survivor := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
	survivor.Status = newTestPipelineRequest(child, pcs, survivor.Name, time.Now(), lpxv1alpha1.RequestPhaseBound).Status
	require.NoError(t, r.Update(ctx, survivor))
	t.Log("Request scale-in and keep the annotation change pending until rollout completion")
	dgd.Spec.Components[0].Replicas = new(int32(1))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Nil(t, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
	dgd.Spec.Components[0].Replicas = new(int32(2))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	failure := meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition).DeepCopy()
	require.NotNil(t, failure, "%v", child.Status.Conditions)
	for _, replicas := range []int32{1, 2} {
		dgd.Spec.Components[0].Replicas = new(replicas)
		updateTestDGD(t, r, child, dgd)
		reconcileAndReload(t, r, child)
		require.Equal(t, failure, meta.FindStatusCondition(child.Status.Conditions, schedulingFailedCondition))
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	dgd.Spec.Components[0].Replicas = new(int32(1))
	dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = "RollingRecreate"
	updateTestDGD(t, r, child, dgd)
	r.modelRegistry = &fakeModelDownloadRegistry{ModelRegistry: registry, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/cold"}}
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	for _, generation := range []int64{pcs.Generation - 1, pcs.Generation} {
		pcs.Status.ObservedGeneration = new(generation)
		require.NoError(t, r.Update(ctx, pcs))
		result := reconcileAndReload(t, r, child)
		require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
		require.False(t, isSchedulingFailedConditionCurrent(child))
		require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
		t.Logf("Observed PCS progress after reconcile: %+v", pcs.Status.UpdateProgress)
	}
	group := &grovev1alpha1.PodCliqueScalingGroup{}
	require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
	require.Equal(t, int32(2), group.Spec.Replicas)
	retained := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name)
	require.True(t, retained.DeletionTimestamp.IsZero())
	require.Equal(t, grovev1alpha1.CoherentStrategy, pcs.Spec.UpdateStrategy.Type)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))

	t.Log("A restored ordinal recovers its rejection until the next reduction")
	departing.Status.Phase = lpxv1alpha1.RequestPhaseUnsupported
	require.NoError(t, r.Update(ctx, departing))
	dgd.Spec.Components[0].Replicas = new(int32(2))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	dgd.Spec.Components[0].Replicas = new(int32(1))
	updateTestDGD(t, r, child, dgd)
	reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, departing.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, departing.Name).UID)
	r.modelRegistry = registry
	reconcileAndReload(t, r, child)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.Equal(t, grovev1alpha1.CoherentStrategy, pcs.Spec.UpdateStrategy.Type)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	require.EqualValues(t, 2, group.Spec.Replicas)
	require.True(t, getTestPipelineRequest(t, ctx, r, child.Namespace, departing.Name).DeletionTimestamp.IsZero())
	t.Log("Complete the rollout and allow the queued scale-in and strategy edit")
	pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
	require.NoError(t, r.Update(ctx, pcs))
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: errors.New("manifest offline")}
	_, err := r.Reconcile(ctx, request)
	require.ErrorContains(t, err, "manifest offline")
	require.NoError(t, r.Get(ctx, request.NamespacedName, child))
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, "ScalingDeferred"))
	r.modelRegistry = registry
	for range 3 {
		_, err := r.Reconcile(ctx, request)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	require.Equal(t, int32(1), group.Spec.Replicas)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	require.Equal(t, grovev1alpha1.RollingRecreateStrategy, pcs.Spec.UpdateStrategy.Type)
	require.Equal(t, survivor.UID, getTestPipelineRequest(t, ctx, r, child.Namespace, survivor.Name).UID)
	requirePipelineRequestNotFound(t, ctx, r, child.Namespace, departing.Name)
}

func TestLPXScaleFailureRetainsRetry(t *testing.T) {
	for _, tc := range []struct {
		name     string
		deadline *int64
	}{
		{name: "controller backoff"},
		{name: "active deadline retry", deadline: new(int64(60))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			t.Log("Observe acknowledged workload configuration before an unexpected admission failure")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(int32(2))
			dgd.Spec.Components[0].LPX.Scheduling = &v1beta1.SchedulingSpec{AttemptDeadlineSeconds: tc.deadline}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			t.Log("Synchronize PCS bookkeeping before introducing the scale failure")
			_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			require.NoError(t, err)
			pcs := findLPXTestPodCliqueSet(t, objects)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			pending := getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[0].Name)
			pending.Status = newTestPipelineRequest(child, pcs, pending.Name, time.Now(), lpxv1alpha1.RequestPhasePending).Status
			require.NoError(t, r.Update(ctx, pending))
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			dgd.Spec.Components[0].Replicas = new(int32(1))
			require.NoError(t, r.Update(ctx, dgd))
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
			observedGeneration := child.Status.ObservedGeneration
			child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
			require.NoError(t, err)
			child.Generation++
			require.NoError(t, r.Update(ctx, child))
			guardErr := apierrors.NewForbidden(schema.GroupResource{Group: grovev1alpha1.SchemeGroupVersion.Group, Resource: "podcliquescalinggroups"}, selected.workload.ScalingGroup(), errors.New("admission rejected scaling"))
			rejectScale := true
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
					if subresource == "scale" && rejectScale {
						return guardErr
					}
					return delegated.SubResource(subresource).Update(ctx, object, opts...)
				},
			})

			t.Log("Report the API failure and retain a retry even without another Grove event")
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			result, err := r.Reconcile(ctx, key)
			if tc.deadline == nil {
				require.ErrorIs(t, err, guardErr)
				require.Zero(t, result)
			} else {
				require.NoError(t, err)
				require.Positive(t, result.RequeueAfter)
				require.LessOrEqual(t, result.RequeueAfter, pipelineRequestDeadlineRetryInterval)
			}
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.Equal(t, observedGeneration, child.Status.ObservedGeneration)
			require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
			require.Equal(t, v1alpha1.LPXReadyReasonFailed, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
			require.Contains(t, child.Status.Components, "lpx", "a failed scale write retains observed component status")
			require.True(t, getTestPipelineRequest(t, ctx, r.Client, child.Namespace, selected.requests[1].Name).DeletionTimestamp.IsZero())

			t.Log("The retained retry applies the scale once Grove's admission cache catches up")
			rejectScale = false
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			require.EqualValues(t, 1, group.Spec.Replicas)
		})
	}
}

func TestLPXCoherentUpdateDefersCyborgScaleUntilLiveCapacityMatches(t *testing.T) {
	ctx := t.Context()
	t.Log("Publish a ready hybrid workload with two backbones and one Cyborg per backbone")
	child, dgd, registry := newLPXTestDGD(t, lpx.PipelineHybrid)
	dgd.Spec.Components[0].Replicas = new(int32(2))
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	pcsg := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	pcs := findLPXTestPodCliqueSet(t, objects)
	publishBoundLPXForTest(t, r, child, selected, pcs)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	pcs.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{Type: grovev1alpha1.CoherentStrategy}
	pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
	require.NoError(t, r.Update(ctx, pcs))
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(3))
	dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = string(grovev1alpha1.CoherentStrategy)
	updateTestDGD(t, r, child, dgd)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	scaleWrites := 0
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
			if subresource == "scale" {
				scaleWrites++
			}
			return delegated.SubResource(subresource).Update(ctx, object, opts...)
		},
	})

	t.Log("The updated template does not satisfy the deferred live Cyborg replica change")
	for range 2 {
		_, err := r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique.Name == selected.workload.ConductorTemplate() {
			require.EqualValues(t, 3, clique.Spec.Replicas)
		}
	}
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	cliques, err := getPodCliques(ctx, r.Client, pcs, map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg})
	require.NoError(t, err)
	for index := range pcsg.Spec.Replicas {
		require.EqualValues(t, 1, cliques[selected.workload.ConductorCliqueName(index)].Spec.Replicas)
	}
	require.Zero(t, scaleWrites)

	t.Log("Neither missing nor completed old progress acknowledges the updated Cyborg template")
	pcs.Generation = 2
	pcs.Status.ObservedGeneration = new(int64(1))
	pcs.Annotations[commoncontroller.NvidiaAnnotationGenerationKey] = "2"
	for _, progress := range []*grovev1alpha1.PodCliqueSetUpdateProgress{
		nil,
		{UpdateStartedAt: metav1.Now(), UpdateEndedAt: new(metav1.Now())},
	} {
		pcs.Status.UpdateProgress = progress
		require.NoError(t, r.Update(ctx, pcs))
		for range 2 {
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, scaleWrites)
		}
	}

	t.Log("Grove starts the current Coherent rollout while live Cyborg capacity still differs")
	pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
	require.NoError(t, r.Update(ctx, pcs))

	t.Log("One observed Cyborg change cannot clear the wait for another backbone")
	firstCyborg := cliques[selected.workload.ConductorCliqueName(0)]
	firstCyborg.Spec.Replicas = 3
	require.NoError(t, r.Update(ctx, firstCyborg))
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))

	t.Log("A missing Cyborg observation also leaves the requested scaling deferred")
	base := r.Client.(client.WithWatch)
	r.Client = interceptor.NewClient(base, interceptor.Funcs{
		List: func(ctx context.Context, delegated client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if err := delegated.List(ctx, list, opts...); err != nil {
				return err
			}
			if cliques, ok := list.(*grovev1alpha1.PodCliqueList); ok {
				cliques.Items = slices.DeleteFunc(cliques.Items, func(clique grovev1alpha1.PodClique) bool {
					return clique.Name == selected.workload.ConductorCliqueName(1)
				})
			}
			return nil
		},
	})
	_, err = r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
	r.Client = base

	t.Log("After completion, apply live capacity and wait for Grove readiness")
	pcs.Status.ObservedGeneration = new(pcs.Generation)
	pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
	require.NoError(t, r.Update(ctx, pcs))
	live := r.apiReader.(client.WithWatch)
	r.apiReader = interceptor.NewClient(live, interceptor.Funcs{Get: func(ctx context.Context, cl client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
		if err := cl.Get(ctx, key, obj, opts...); err != nil {
			return err
		}
		if latest, ok := obj.(*v1alpha1.LPXGraphDeployment); ok {
			latest.Generation++
		}
		return nil
	}})
	reconcileAndReload(t, r, child)
	require.Zero(t, scaleWrites)
	r.apiReader = live
	for range 2 {
		_, err = r.Reconcile(ctx, key)
		require.NoError(t, err)
	}
	cliques, err = getPodCliques(ctx, r.Client, pcs, map[string]*grovev1alpha1.PodCliqueScalingGroup{pcsg.Name: pcsg})
	require.NoError(t, err)
	for index := range pcsg.Spec.Replicas {
		require.EqualValues(t, 3, cliques[selected.workload.ConductorCliqueName(index)].Spec.Replicas)
	}
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, "ScalingDeferred"))
	require.False(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	for _, clique := range cliques {
		clique.Status.ObservedGeneration = new(clique.Generation)
		clique.Status.Replicas, clique.Status.UpdatedReplicas = clique.Spec.Replicas, clique.Spec.Replicas
		clique.Status.ReadyReplicas, clique.Status.ScheduledReplicas = clique.Spec.Replicas, clique.Spec.Replicas
		require.NoError(t, r.Update(ctx, clique))
	}
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
}

func TestLPXScalingWaitsForCachedConfigurationAndCoherentCompletion(t *testing.T) {
	for _, test := range []struct {
		replicas          int32
		completedProgress bool
	}{
		{replicas: 1},
		{replicas: 3},
		{replicas: 1, completedProgress: true},
		{replicas: 3, completedProgress: true},
	} {
		t.Run(fmt.Sprintf("replicas=%d/completedProgress=%t", test.replicas, test.completedProgress), func(t *testing.T) {
			desiredReplicas := test.replicas
			ctx := t.Context()
			t.Log("Publish two replicas from the observed PCS configuration")
			child, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			dgd.Spec.Components[0].Replicas = new(int32(2))
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)

			pcs := findLPXTestPodCliqueSet(t, objects)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			if test.completedProgress {
				pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now(), UpdateEndedAt: new(metav1.Now())}
				require.NoError(t, r.Update(ctx, pcs))
			}
			previousPCS := pcs.DeepCopy()
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			scaleWrites := 0
			staleCache := false
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Get: func(ctx context.Context, delegated client.WithWatch, key client.ObjectKey, object client.Object, opts ...client.GetOption) error {
					if cached, ok := object.(*grovev1alpha1.PodCliqueSet); ok && staleCache {
						previousPCS.DeepCopyInto(cached)
						return nil
					}
					return delegated.Get(ctx, key, object, opts...)
				},
				Update: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.UpdateOption) error {
					// Emulate API-server generation increments without advancing observedGeneration.
					if desired, ok := object.(*grovev1alpha1.PodCliqueSet); ok {
						current := &grovev1alpha1.PodCliqueSet{}
						require.NoError(t, delegated.Get(ctx, client.ObjectKeyFromObject(desired), current))
						if !apiequality.Semantic.DeepEqual(current.Spec, desired.Spec) {
							desired.Generation = current.Generation + 1
						}
					}
					return delegated.Update(ctx, object, opts...)
				},
				SubResourceUpdate: func(ctx context.Context, delegated client.Client, subresource string, object client.Object, opts ...client.SubResourceUpdateOption) error {
					if subresource == "scale" {
						scaleWrites++
					}
					return delegated.SubResource(subresource).Update(ctx, object, opts...)
				},
			})

			t.Log("Request a new PCS strategy and replica count in the same input revision")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
			if dgd.Annotations == nil {
				dgd.Annotations = make(map[string]string)
			}
			dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = string(grovev1alpha1.CoherentStrategy)
			dgd.Spec.Components[0].Replicas = new(desiredReplicas)
			require.NoError(t, r.Update(ctx, dgd))
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			var err error
			child.Spec.InputRevision, err = dynamo.LPXInputRevision(dgd, "")
			require.NoError(t, err)
			child.Generation++
			require.NoError(t, r.Update(ctx, child))

			t.Log("A PCS write waits for the cache before changing capacity or retiring requests")
			result, err := r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result)
			require.Zero(t, scaleWrites)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			require.EqualValues(t, 2, pcs.Generation)
			require.EqualValues(t, 1, *pcs.Status.ObservedGeneration)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
			require.Contains(t, child.Status.Components, "lpx")
			requests, err := r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.Len(t, requests, 2, "no published request is retired before an allowed scale-down")

			t.Log("A stale cached PCS with equal generation fields still cannot authorize scaling")
			staleCache = true
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result)
			require.Zero(t, scaleWrites)
			staleCache = false

			t.Log("Observe the new spec before Grove replaces missing or completed old progress")
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result)
			require.Zero(t, scaleWrites)
			require.NoError(t, r.Get(ctx, key.NamespacedName, child))
			require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ScalingDeferred"))
			requests, err = r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.Len(t, requests, 2, "pending Coherent acknowledgement preserves existing capacity and requests")

			t.Log("Restart the reconciler without carrying transient scaling state")
			r = &graphReconciler{Client: r.Client, apiReader: r.apiReader, downloads: r.downloads, recorder: r.recorder, config: r.config, runtimeConfig: r.runtimeConfig, modelRegistry: r.modelRegistry, dockerSecretRetriever: r.dockerSecretRetriever}
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result)
			require.Zero(t, scaleWrites)

			t.Log("Observe the new PCS configuration with an active Coherent rollout")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			require.EqualValues(t, 1, *pcs.Status.ObservedGeneration)
			pcs.Status.UpdateProgress = &grovev1alpha1.PodCliqueSetUpdateProgress{UpdateStartedAt: metav1.Now()}
			require.NoError(t, r.Update(ctx, pcs))
			result, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, result)
			require.Zero(t, scaleWrites)

			requests, err = r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.Len(t, requests, 2, "active Coherent progress preserves the existing requests")

			t.Log("Completed progress does not acknowledge the current PCS generation")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			pcs.Status.UpdateProgress.UpdateEndedAt = new(metav1.Now())
			require.NoError(t, r.Update(ctx, pcs))
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Zero(t, scaleWrites)

			t.Log("Acknowledgement and completion together permit the requested capacity change")
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			pcs.Status.ObservedGeneration = new(pcs.Generation)
			require.NoError(t, r.Update(ctx, pcs))
			_, err = r.Reconcile(ctx, key)
			require.NoError(t, err)
			require.Equal(t, 1, scaleWrites)
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			require.NoError(t, r.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: selected.workload.ScalingGroup()}, group))
			require.Equal(t, desiredReplicas, group.Spec.Replicas)
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(pcs), pcs))
			require.EqualValues(t, pcs.Generation, *pcs.Status.ObservedGeneration)
		})
	}
}

func TestLPXRolloutBudgetEditsPreservePodCliqueSetAndRequests(t *testing.T) {
	for _, strategy := range []grovev1alpha1.UpdateStrategyType{grovev1alpha1.RollingRecreateStrategy, grovev1alpha1.CoherentStrategy} {
		t.Run(string(strategy), func(t *testing.T) {
			ctx := t.Context()
			t.Log("Publish a workload with a two-replica seed and three live replicas")
			_, dgd, registry := newLPXTestDGD(t, lpx.PipelineSingle)
			component := dgd.GetComponentByName("lpx")
			component.Replicas = new(int32(3))
			component.MinAvailable = nil
			component.ProviderOverride = &v1beta1.ProviderOverride{APIVersion: "grove.io/v1alpha1", Target: "PodCliqueScalingGroupConfig", Value: apiextensionsv1.JSON{Raw: []byte(`{"minAvailable":2}`)}}
			if dgd.Annotations == nil {
				dgd.Annotations = map[string]string{}
			}
			dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy] = string(strategy)
			child := newLPXTestDeployment(t, dgd)
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)
			pcs := observedLPXTestPodCliqueSet(t, ctx, r, child, selected)
			initialTemplates := pcs.Spec.Template.DeepCopy()
			requests, err := r.getPipelineRequests(ctx, pcs)
			require.NoError(t, err)
			require.NotEmpty(t, requests)
			expectedDefault := int32(1)
			if strategy == grovev1alpha1.CoherentStrategy {
				expectedDefault = 2
			}
			requestWrites := 0
			r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
				Create: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.CreateOption) error {
					if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
						requestWrites++
					}
					return delegated.Create(ctx, object, opts...)
				},
				Delete: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.DeleteOption) error {
					if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
						requestWrites++
					}
					return delegated.Delete(ctx, object, opts...)
				},
				Update: func(ctx context.Context, delegated client.WithWatch, object client.Object, opts ...client.UpdateOption) error {
					if _, ok := object.(*lpxv1alpha1.LPUPipelineRequest); ok {
						requestWrites++
					}
					if desired, ok := object.(*grovev1alpha1.PodCliqueSet); ok {
						// Model Grove's defaulted response without reproducing its validation.
						for i := range desired.Spec.Template.PodCliqueScalingGroupConfigs {
							group := &desired.Spec.Template.PodCliqueScalingGroupConfigs[i]
							if group.RollingUpdate == nil {
								group.RollingUpdate = &grovev1alpha1.RollingUpdateConfiguration{MaxUnavailable: new(expectedDefault)}
							}
						}
					}
					return delegated.Update(ctx, object, opts...)
				},
			})
			pcsUID := pcs.UID
			key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
			for _, step := range []struct {
				name, fragment string
				want           int32
			}{
				{name: "add a budget above the template seed", fragment: `{"minAvailable":2,"rollingUpdate":{"maxUnavailable":4}}`, want: 4},
				{name: "change an existing budget", fragment: `{"minAvailable":2,"rollingUpdate":{"maxUnavailable":3}}`, want: 3},
				{name: "remove the budget while retaining the minimum", fragment: `{"minAvailable":2}`, want: expectedDefault},
			} {
				t.Log(step.name)
				previousRevision := child.Spec.InputRevision
				component.ProviderOverride.Value.Raw = []byte(step.fragment)
				updateTestDGD(t, r, child, dgd)
				require.NotEqual(t, previousRevision, child.Spec.InputRevision)
				for range 2 {
					result, err := r.Reconcile(ctx, key)
					require.NoError(t, err)
					require.Zero(t, result)
				}
				current, err := getPodCliqueSet(ctx, r.Client, child)
				require.NoError(t, err)
				require.NotNil(t, current)
				require.Equal(t, pcsUID, current.UID)
				require.True(t, current.DeletionTimestamp.IsZero())
				require.Equal(t, step.want, *current.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate.MaxUnavailable)
				templates := current.Spec.Template.DeepCopy()
				for i := range templates.PodCliqueScalingGroupConfigs {
					templates.PodCliqueScalingGroupConfigs[i].RollingUpdate = nil
				}
				require.Equal(t, initialTemplates, templates)
				retained, err := r.getPipelineRequests(ctx, current)
				require.NoError(t, err)
				require.Equal(t, requests, retained)
				require.Zero(t, requestWrites, "policy changes preserve all published scheduler requests")
			}
		})
	}
}

func journalLPXTestAgent(t *testing.T, r *graphReconciler, child *v1alpha1.LPXGraphDeployment, selected *lpxTestWorkload, objects []client.Object, replica int32) (*corev1.Pod, *lpxv1alpha1.LPUPipelineRequest) {
	t.Helper()
	clique := getResource[*grovev1alpha1.PodClique](t, objects, lpxTestAgentCliqueName(selected.workload, 0, replica))
	pod := &corev1.Pod{
		Namespace: child.Namespace, Name: fmt.Sprintf("released-%d", replica), UID: types.UID(fmt.Sprintf("released-%d-uid", replica)),
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(clique, grovev1alpha1.SchemeGroupVersion.WithKind("PodClique"))}}
	require.NoError(t, r.Create(t.Context(), pod))
	request := getTestPipelineRequest(t, t.Context(), r, child.Namespace, selected.requests[replica].Name)
	request.Status = newLPXTestReleaseRequest(pod).Status
	request.Status.ObservedGeneration = new(request.Generation)
	require.NoError(t, r.Update(t.Context(), request))
	return pod, request
}

func mustLPXInputRevision(t *testing.T, dgd *v1beta1.DynamoGraphDeployment) string {
	t.Helper()
	revision, err := dynamo.LPXInputRevision(dgd, "")
	require.NoError(t, err)
	return revision
}

func lpxTestWorkloadByName(t *testing.T, workloads []*lpx.Workload, name string) *lpx.Workload {
	t.Helper()
	index := slices.IndexFunc(workloads, func(workload *lpx.Workload) bool { return workload.ServingComponentName() == name })
	require.GreaterOrEqual(t, index, 0)
	return workloads[index]
}

func lpxTestAgentCliqueName(workload *lpx.Workload, model int, replica int32) string {
	return workload.RequestSpec(model, replica).NodeLocal.AgentPodCliqueRef.Name
}

func failLPXGroupWrite(t *testing.T, base client.WithWatch, group, write string, original map[string]*lpxv1alpha1.LPUPipelineRequest) client.Client {
	t.Helper()
	return interceptor.NewClient(base, interceptor.Funcs{
		SubResourceUpdate: func(ctx context.Context, cl client.Client, sub string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
			if write == "scale" && sub == "scale" && obj.GetName() == group {
				return errors.New("scale conflict")
			}
			return cl.SubResource(sub).Update(ctx, obj, opts...)
		},
		Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
			if req, ok := obj.(*lpxv1alpha1.LPUPipelineRequest); ok && req.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name == group {
				require.Equal(t, "delete", write, "failed capacity reduction must prevent deletion")
				require.EqualValues(t, 2, req.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex)
				require.Contains(t, original, req.Name)
				require.Equal(t, original[req.Name].UID, req.UID)
				return errors.New("delete conflict")
			}
			return cl.Delete(ctx, obj, opts...)
		},
	})
}

func checkLPXConflictSurvivors(t *testing.T, requests, original map[string]*lpxv1alpha1.LPUPipelineRequest, second string) {
	t.Helper()
	for _, req := range requests {
		require.Equal(t, original[req.Name].UID, req.UID)
		require.True(t, req.DeletionTimestamp.IsZero())
		ref := req.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		if ref.Name == second {
			require.Zero(t, ref.ReplicaIndex)
		}
	}
}
